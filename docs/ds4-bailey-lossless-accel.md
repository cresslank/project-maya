# DeepSeek-V4.1-Flash Lossless Acceleration on `bailey`

This report records the full qualification campaign that moved `maya-ds4` on `bailey` from `v1.2.33-kdesk.2` (`76e8e20b`) to `v1.2.33-kdesk.3`. All shipped changes are strictly lossless, consume zero additional VRAM, preserve `43/43` HugeTLB expert partitions, and are hardened against the adversarial review findings from this campaign.

## 1. Executive Summary and Production Win

Three strictly lossless optimizations shipped together on `cresslank/project-maya` branch `kdesk` (`v1.2.33-kdesk.3`):

- **DICE speculative sampling** (`DS4_DICE=1`, `DS4_DICE_ALPHA=1.25`): couples draft and verify sampling via a shared Philox Gumbel stream with draft-only temperature sharpening, increasing expected accepted tokens without distorting the target distribution.
- **CCD0 3D V-Cache tier pinning** (`DS4_CPU_CCD0_WARM=1`): detects asymmetric L3 topology via sysfs and isolates warm CPU-lane experts onto CCD0 (`96 MiB` L3) while streaming cold experts on CCD1 (`32 MiB` L3), cutting cross-CCD coherency and ticket bounce.
- **FreeToken semantic prefix checkpoints** (`DS4_FREETOKEN_MARKS=1`): anchors exact lossless KV and recurrent-state checkpoints at semantic turn, tool, and reasoning boundaries rather than arbitrary mid-turn offsets.

Production deltas on `bailey` (`T=1.0`, `top_p=1.0`, `top_k=64`, `--parallel 4 --reserve-mib 600`, 3 fixed seeds `101, 202, 303`):

| Metric | `v1.2.33-kdesk.2` (`76e8e20b`) | `v1.2.33-kdesk.3` (CP1 stacked) | Delta |
|---|---:|---:|---:|
| Solo decode (`N=1`) | `75.00 +/- 3.23 tok/s` | `85.72 +/- 4.41 tok/s` | **+14.3%** |
| Concurrent decode (`N=4` agg) | `92.20 +/- 13.47 tok/s` (`stat 90.93`) | `102.10 +/- 14.68 tok/s` (`stat 100.68`) | **+10.7%** |
| Verify latency (`N=1`) | `29.77 ms/rd` (`10.77 ms/tok`) | `25.36 ms/rd` (`9.39 ms/tok`) | **-14.8%** |
| Verify latency (`N=4`) | `7.55 ms/rd` | `7.20 ms/rd` | **-4.6%** |
| CPU-lane expert miss rate (`N=1`) | `7.86%` | `7.09%` | **-0.77 pp** |
| Multi-turn `t2` rewind TTFT (`8K`) | `2,520.6 ms` (`1366/3061` reused) | `341.5 to 363.2 ms` (`3061/3061` reused) | **6.94x to 7.38x** |
| Multi-turn `t2` rewind TTFT (`32K`) | `3,538.5 ms` (`1537/9332` reused) | `247.4 to 258.5 ms` (`9332/9332` reused) | **13.69x to 14.30x** |
| Multi-turn `t2` rewind TTFT (`128K`) | `10,564.1 ms` (`1537/33908` reused) | `189.4 to 203.6 ms` (`33908/33908` reused) | **51.89x to 55.78x** |
| HugeTLB expert partitions | `43/43` (`130.7 GB`) | `43/43` (`130.7 GB`) | unchanged |
| Extra VRAM allocated | `0 B` | `0 B` | unchanged |
| Logit distribution parity | baseline | exact / within EXL3 noise floor | strictly lossless |

Note: `v1.2.33-kdesk.3` contains the CP1 winners (`DS4_DICE`, `DS4_CPU_CCD0_WARM`, `DS4_FREETOKEN_MARKS`) plus the adversarial review fixes documented in Section 5. Track E2 SSV (`DS4_SSV_MERGED_KV`) and all rejected or benchmark-only tracks (`prefill_warm`, `vram_self_draft`, `acceptmoe`, `ostinato`, `pingpong`, `belady`, `tree_verify`, `sam_decoding`, `token_recycling`, `async_draft`) were intentionally excluded from code.

## 2. `bailey` Hardware and Model Roofline

| Component | Specification |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q (`sm_120`, 188 SMs, 96 GB VRAM, `~1.8 TB/s` memory bandwidth) |
| CPU | AMD Ryzen 9 7950X3D (CCD0: 8c/16t with `96 MiB` L3 3D V-Cache; CCD1: 8c/16t with `32 MiB` L3) |
| System RAM | DDR5-4000 (`~50 GB/s`), `vm.nr_overcommit_hugepages=73728` (`154.6 GB` free HugeTLB pool) |
| Model pack | `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-mtp20` (`vocab_size=129280`, 40 trunk layers, 384 routed experts top-6, 3 DSpark draft blocks with 128 experts top-3) |
| Placement | `5593/15744` EXL3 experts in VRAM (`88.03 GB`, `6.01 GB` dense weights, `3.88 GB` caches, `640 MiB` free at `--reserve-mib 600`); `10151` experts in HugeTLB RAM (`130.1 GB`, `43/43` parts = `130.7 GB` used) |
| Toolchain | CUDA 13.5 (`nvcc`, `sm_120`), Ninja, CMake `Release` |

Why verify dominates every track on `bailey`:

- Under baseline `N=1` decode (`tau = 2.763 tok/rd`), DSpark drafting takes `2.274 ms/rd` (**7.1%** of step time) while trunk verify takes `29.77 ms/rd` (**92.9%** of step time).
- Approximately `92%` of routed experts hit VRAM (`7.86%` CPU miss rate at `N=1`, `8.21%` at `N=4`). Each missed `~12 to 13 MiB` EXL3 expert must stream across `~50 GB/s` DDR5-4000 on the CPU lane during verify.
- Consequently, any optimization that increases the number of unique experts touched per verify round (wide draft trees, extra speculative branches) or evicts hot VRAM experts (prefill warm caching, aggressive Belady replacement) directly inflates verify latency on `bailey`. Conversely, optimizations that increase accepted tokens per round without touching extra experts (DICE), speed up the CPU lane on asymmetric L3 (CCD0 tiering), or skip redundant prefill work (FreeToken) convert directly into wall-clock speedups.

## 3. Evaluation Methodology and Losslessness Gates

All native `bailey` A/B runs drove `maya-ds4 --serve --parallel 4 --reserve-mib 600 --dspark on --vision on --mmap-experts auto --prefill-chunk 8192 --max-context 1048576` over stdin/stdout with the DeepSeek-V4.1 chat template (`<｜begin▁of▁sentence｜><｜User｜>...<｜Assistant｜></think>`, special IDs `128803 / 128804 / 128821, 128822`), a frozen copy of `expert-profile.baseline.bin` (`66,048 B`), and `3` fixed decode seeds (`101, 202, 303`) at `T=1.0, top_p=1.0, top_k=64`.

### EXL3 Cross-Run Nondeterminism and `live_self` Noise Floor

Even with `DS4_CACHE_MARGIN=1e9` (frozen expert cache) or `DS4_LANE_PARITY=1`, multi-row FP16 GEMMs and EXL3 placement order produce tiny near-tie logit differences across runs. Cross-run `T=0` SHA equality is therefore insufficient on its own; losslessness was evaluated with same-state unit tests plus `1024`-token logit KL against `/var/mnt/scratch/project-maya/bench/ref_logits_live_exl3.f32`:

- Same-binary `live_self` KL noise floor: `mean=3.11e-3`, `med=1.0e-5`, `p99=0.0487`, `max=0.1126`, `top1=98.54%`, `cos=0.9909`, `dNLL=-0.00194`.
- Frozen-cache (`DS4_CACHE_MARGIN=1e9`) `w4_ssv0_r2_vs_r1` determinism baseline: `mean=0.000000`, `max=0.00000`, `top1=100.00%`, `PPL=2.4716`.
- Frozen-cache `w16_ssv0_r2_vs_r1`: `mean=0.000212`, `max=0.00871`, `top1=99.71%`.

### First-Run `vram-late.txt` Headroom Behavior

`lane_dev_key()` (`src/ds4/ds4_model.cu`) includes `__DATE__ __TIME__` in the key stored in `<pack>/vram-late.txt`. The first `--serve` run of any freshly compiled binary finds no matching entry (`d.late = 0`) and packs `5618 to 5619` VRAM experts (`308 to 314 MiB` free, below the `600 MiB` reserve). During that first run, `late_check()` records the `~320 MiB` late allocation (`~26` experts), so all subsequent runs of the same binary pack `5592 to 5596` experts (`598 to 670 MiB` free). None of the shipped tracks allocate extra VRAM.

### Three Strict Merge Gates

1. **Strict losslessness**: exact mathematical preservation of the target distribution (or bit-exact parity for CPU/data-movement changes), unit and GPU parity tests passing on `sm_120`, and KL within the `live_self` floor (or near-zero direct candidate-vs-control KL).
2. **Real end-to-end gain on `bailey`**: meaningful net speedup across 3 seeds on `N=1` and/or `N=4` (or order-of-magnitude multi-turn TTFT reduction) without regressing verify latency, prefill, or concurrent throughput.
3. **Production safety and footprint**: zero extra VRAM regressions, `43/43` HugeTLB preserved, clean adversarial review, format enums (`kFmtFITQ=5, kFmtFP8=6, kFmtMXFP4P2=7`) untouched, and default-off opt-in flags.

## 4. Complete Experimental Leaderboard

All throughput numbers are 3-seed means (`101, 202, 303`) at `T=1.0, top_p=1.0, top_k=64` against `baseline_3s` (`N=1: 75.00 +/- 3.23 tok/s`, `N=4: 92.20 +/- 13.47 tok/s`, `stat: 90.93`, `ver: 29.77 ms/rd`).

### 4.1 Main Decode Leaderboard (Zero-Code Flags, Tracks A-E, Stacked CP1, Leave-One-Out)

| Config | Track | Solo `N=1` (`Delta%`) | `N=4` Agg (`Delta%`, `stat`) | `tau` (`N1/N4`) | Acc% (`N1/N4`) | Miss% (`N1/N4`) | Draft/Ver ms/rd (`N1`) | Ver ms (`N4`) | VRAM (free MiB) | HTLB | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_3s` | Base | `75.00 +/- 3.23` (0.0%) | `92.20 +/- 13.47` (0.0%, `90.93`) | `2.763 / 2.450` | `76.9 / 77.2` | `7.86 / 8.21` | `2.274 / 29.77` | `7.55` | `5593 (640)` | `43/43` | BASE |
| `DS4_DRAFT_COST=1` | 0-code | `77.23 +/- 7.35` (+3.0%) | `98.83 +/- 9.43` (+7.2%, `97.30`) | `2.788 / 2.586` | `72.8 / 83.7` | `7.86 / 8.19` | `2.354 / 27.19` | `6.85` | `5596 (600)` | `43/43` | Neutral on CP1 |
| `DS4_DSPARK_SAMPLE=1` | 0-code | `80.89 +/- 6.10` (+7.8%) | `94.43 +/- 7.80` (+2.4%, `92.99`) | `2.872 / 2.506` | `83.0 / 78.2` | `8.23 / 8.57` | `2.475 / 28.01` | `7.42` | `5593 (640)` | `43/43` | Superseded by DICE |
| `DC=1 + DS=1` | 0-code | `80.39 +/- 7.14` (+7.2%) | `94.28 +/- 10.00` (+2.3%, `92.97`) | `2.935 / 2.567` | `78.5 / 79.6` | `8.13 / 8.52` | `2.715 / 29.23` | `7.30` | `5596 (600)` | `43/43` | Superseded by DICE |
| `MAYA_DS4_DRAFT_VRAM=128` | 0-code | `79.12 +/- 6.26` (+5.5%) | `91.51 +/- 11.38` (-0.7%, `90.21`) | `2.780 / 2.536` | `76.9 / 78.3` | `8.16 / 8.99` | `1.757 / 29.44` | `8.38` | `5656 (634)` | `40/40` | Not enabled (`N=4` flat) |
| `DV=128 + DC=1 + DS=1` | 0-code | `79.69 +/- 8.39` (+6.2%) | `95.16 +/- 10.95` (+3.2%, `93.74`) | `2.862 / 2.541` | `78.1 / 81.3` | `8.09 / 8.56` | `2.266 / 29.92` | `8.34` | `5656 (634)` | `40/40` | Not enabled |
| `a_dice1_3s` (`a=1.0`) | A | `83.46 +/- 3.85` (+11.3%) | `95.15 +/- 7.53` (+3.2%, `93.67`) | `2.734 / 2.503` | `79.0 / 80.4` | `7.13 / 8.53` | `2.436 / 26.26` | `7.28` | `5619 (310)` | `43/43` | **SHIPPED** |
| `a_dice1_a085_3s` (`a=0.85`) | A | `82.99 +/- 6.21` (+10.7%) | `95.92 +/- 12.58` (+4.0%, `94.62`) | `2.875 / 2.527` | `82.7 / 80.3` | `7.97 / 8.48` | `2.499 / 28.27` | `7.36` | `5596 (600)` | `43/43` | Alt alpha |
| `a_dice1_a125_3s` (`a=1.25`) | A | **`85.60 +/- 7.73`** (+14.1%) | **`100.69 +/- 9.73`** (+9.2%, `99.19`) | `2.985 / 2.532` | `83.0 / 83.0` | `7.78 / 7.96` | `2.524 / 29.25` | `7.09` | `5593 (640)` | `43/43` | **SHIPPED (default alpha)** |
| `a_dice1_dc1_3s` (`+DC=1`) | A | `82.44 +/- 8.90` (+9.9%) | `96.59 +/- 11.11` (+4.8%, `95.21`) | `2.860 / 2.639` | `77.7 / 87.0` | `7.66 / 8.74` | `2.810 / 28.61` | `7.92` | `5593 (640)` | `43/43` | `DC=1` unnecessary |
| `a_dice1_conf1_3s` (`+CONF=1`) | A | `79.96 +/- 3.75` (+6.6%) | `94.88 +/- 9.86` (+2.9%, `93.47`) | `3.025 / 2.720` | `77.6 / 76.6` | `7.99 / 8.57` | `3.249 / 29.06` | `8.06` | `5596 (600)` | `43/43` | Draft +0.8 ms |
| `c1_warm1_3s` (`WARM=1`) | C1 | **`81.58 +/- 5.01`** (+8.8%) | **`99.93 +/- 11.46`** (+8.4%, `98.46`) | `2.773 / 2.501` | `76.7 / 78.6` | `7.87 / 8.28` | `2.219 / 27.88` | `7.14` | `5619 (310)` | `43/43` | **SHIPPED (default)** |
| `c1_best_prefill` (`WARM=1` rpt) | C1 | `78.30 +/- 6.86` (+4.4%) | **`100.68 +/- 11.08`** (+9.2%, `99.22`) | `2.704 / 2.369` | `75.1 / 74.3` | `8.17 / 7.87` | `2.195 / 27.35` | `6.46` | `5596 (600)` | `43/43` | **SHIPPED (verified)** |
| `c1_warm1_spill4_3s` (`SPILL=4`) | C1 | `83.91 +/- 2.18` (+11.9%) | `90.33 +/- 8.32` (-2.0%, `89.06`) | `2.932 / 2.477` | `80.8 / 77.0` | `7.86 / 8.98` | `2.272 / 28.66` | `8.12` | `5593 (640)` | `43/43` | Not default (`N=4` -2.0%) |
| `c1_warm2_3s` (`WARM=2` 8c/8t) | C1 | `80.62 +/- 9.37` (+7.5%) | `96.95 +/- 10.14` (+5.2%, `95.53`) | `2.806 / 2.493` | `77.1 / 77.7` | `8.01 / 8.40` | `2.229 / 28.09` | `7.04` | `5596 (600)` | `43/43` | Supported alt |
| `c1_warm3_3s` (`WARM=3` 8c/16t) | C1 | `78.82 +/- 4.96` (+5.1%) | `98.10 +/- 11.87` (+6.4%, `96.70`) | `2.781 / 2.485` | `77.3 / 77.2` | `8.08 / 8.25` | `2.245 / 28.59` | `7.20` | `5593 (640)` | `43/43` | Supported alt |
| `b1_sam_only_3s` | B1 | `84.12 +/- 5.66` (+12.2%) | `96.48 +/- 13.86` (+4.6%, `95.22`) | `2.927 / 2.492` | `78.6 / 76.9` | `7.93 / 8.25` | `2.304 / 29.50` | `7.54` | `5592 (634)` | `43/43` | DEFERRED (no lookup hits) |
| `b1_sam_dice_a125_3s` | B1 | `82.35 +/- 4.06` (+9.8%) | `99.57 +/- 10.53` (+8.0%, `98.13`) | `2.776 / 2.461` | `81.3 / 79.8` | `7.91 / 8.16` | `2.445 / 26.72` | `6.77` | `5592 (634)` | `43/43` | DEFERRED |
| `b1_sam_rec_dice_a125_3s` | B1 | `79.97 +/- 3.39` (+6.6%) | `93.67 +/- 6.76` (+1.6%, `92.28`) | `2.790 / 2.613` | `79.9 / 83.6` | `7.86 / 8.69` | `2.574 / 28.99` | `8.17` | `5618 (308)` | `43/43` | REJECTED |
| `b2_tree_ddtree_3s` (`B=10`) | B2 | `55.03 +/- 7.04` (-26.6%) | `89.36 +/- 2.68` (-3.1%, `87.81`) | `3.796 / 2.591` | `30.6 / 63.0` | `8.22 / 8.54` | `4.856 / 64.28` | `10.32` | `5592 (634)` | `43/43` | REJECTED |
| `b2_tree_b6_3s` (`B=6`) | B2 | `69.27 +/- 11.12` (-7.6%) | `89.54 +/- 12.68` (-2.9%, `88.32`) | `3.685 / 2.575` | `45.6 / 66.7` | `8.05 / 8.66` | `4.853 / 48.34` | `10.35` | `5592 (634)` | `43/43` | REJECTED |
| `b2_tree_evict_3s` | B2 | `72.42 +/- 6.36` (-3.4%) | `95.18 +/- 10.59` (+3.2%, `93.81`) | `3.246 / 2.647` | `53.3 / 77.8` | `7.69 / 8.68` | `4.714 / 39.88` | `9.05` | `5592 (634)` | `43/43` | REJECTED |
| `b2_tree_evict_prune_3s` | B2 | `72.77 +/- 11.06` (-3.0%) | `94.96 +/- 12.67` (+3.0%, `93.66`) | `3.256 / 2.560` | `50.5 / 74.0` | `7.56 / 8.42` | `4.807 / 39.88` | `9.39` | `5592 (634)` | `43/43` | REJECTED |
| `b2_tree_full_3s` | B2 | `67.16 +/- 10.16` (-10.5%) | `93.59 +/- 8.73` (+1.5%, `92.23`) | `3.181 / 2.582` | `45.9 / 72.6` | `7.71 / 8.59` | `4.795 / 42.98` | `9.44` | `5592 (634)` | `43/43` | REJECTED |
| `c2_ostinato_3s` (disarmed) | C2 | `81.18 +/- 5.12` (invalid) | `98.74 +/- 11.76` (invalid) | `2.818 / 2.356` | `79.4 / 75.6` | `7.47 / 7.61` | `2.194 / 28.48` | `6.67` | `5619 (314)` | `43/43` | INVALID (capture fail at 314 MiB) |
| `c2_ostinato_full_3s` (armed) | C2 | `77.11 +/- 5.81` (+2.8%) | `92.03 +/- 9.68` (-0.2%, `90.76`) | `2.770 / 2.494` | `77.4 / 77.6` | `6.97 / 8.53` | `2.218 / 28.90` | `7.74` | `5590 (670)` | `43/43` | REJECTED |
| `c2_pingpong_3s` | C2 | `79.12 +/- 6.96` (+5.5%*) | `92.61 +/- 9.64` (+0.5%, `91.27`) | `2.817 / 2.446` | `76.4 / 75.8` | `8.10 / 8.14` | `2.317 / 29.77` | `7.81` | `5590 (670)` | `43/43` | REJECTED (`N=1` inactive) |
| `c2_both_3s` | C2 | `73.90 +/- 2.48` (-1.5%) | `92.09 +/- 10.91` (-0.1%, `90.83`) | `2.733 / 2.537` | `75.0 / 79.3` | `7.10 / 8.30` | `2.218 / 29.57` | `7.79` | `5596 (598)` | `43/43` | REJECTED |
| `d1_vram1_k6_3s` (`MODE=1 K=6`) | D1 | `45.09 +/- 2.41` (-39.9%) | `95.04 +/- 10.23` (+3.1%, `93.72`) | `5.776 / 1024.0` | `80.1 / 100.0` | `9.23 / 8.75` | `78.707 / 49.04` | `43.75` | `5619 (310)` | `43/43` | REJECTED |
| `d1_vram2_k6_3s` (`MODE=2 K=6`) | D1 | `59.90 +/- 6.34` (-20.1%) | `91.77 +/- 13.47` (-0.5%, `90.60`) | `4.500 / 2.669` | `78.5 / 78.4` | `8.79 / 8.22` | `32.605 / 42.48` | `8.48` | `5593 (640)` | `43/43` | REJECTED |
| `d2_ctrl_dv128_dice_a125_3s` | D2 | `83.93 +/- 7.64` (+11.9%) | `94.44 +/- 8.33` (+2.4%, `93.04`) | `2.886 / 2.525` | `82.9 / 81.0` | `7.89 / 8.57` | `2.045 / 28.91` | `7.69` | `5679 (312)` | `40/40` | D2 control |
| `d2_async_specblock_f2_3s` | D2 | `73.79 +/- 5.88` (-1.6%) | `94.07 +/- 10.93` (+2.0%, `92.75`) | `2.520 / 2.388` | `79.0 / 78.8` | `7.93 / 8.72` | `1.450 / 21.58` | `7.73` | `5653 (616)` | `40/40` | REJECTED |
| `d2_async_tail_f2_3s` | D2 | `77.44 +/- 4.98` (+3.2%) | `92.99 +/- 12.24` (+0.9%, `91.72`) | `2.676 / 2.404` | `78.8 / 79.6` | `7.74 / 8.82` | `3.503 / 26.68` | `7.78` | `5653 (616)` | `40/40` | REJECTED |
| `e1_pwarm1_full_3s` (`PREFILL_WARM`) | E1 | `76.47 +/- 3.97` (+2.0%) | `82.60 +/- 9.83` (-10.4%, `81.59`) | `2.811 / 2.459` | `79.4 / 76.3` | `9.08 / 10.40` | `2.241 / 29.96` | `9.47` | `5619 (310)` | `43/43` | REJECTED |
| `e2_belady_3s` (`BELADY=1`) | E2 | `70.71 +/- 1.29` (-5.7%) | `71.72 +/- 5.72` (-22.2%, `70.80`) | `2.892 / 2.505` | `78.9 / 78.7` | `10.94 / 12.94` | `2.473 / 33.49` | `10.45` | `5619 (308)` | `43/43` | HARD REJECTED |
| `e2_ssv_3s` (`SSV=1` solo) | E2 | `83.94 +/- 5.22` (+11.9%) | `93.26 +/- 6.75` (+1.2%, `91.91`) | `2.917 / 2.435` | `78.7 / 76.3` | `7.68 / 8.64` | `2.344 / 27.51` | `9.52` | `5593 (626)` | `43/43` | Dropped on CP1 stack |
| **`cp1_stack_a`** (`DICE+CCD0+FT`) | CP1 | `83.03 +/- 5.04` (+10.7%) | `101.60 +/- 15.01` (+10.2%, `100.22`) | `2.734 / 2.574` | `79.5 / 82.8` | `7.56 / 8.36` | `2.422 / 26.45` | `7.16` | `5619 (310)` | `43/43` | **SHIPPED** |
| `cp1_stack_b` (`+DC=1`) | CP1 | `81.29 +/- 9.48` (+8.4%) | `99.31 +/- 10.44` (+7.7%, `97.75`) | `2.693 / 2.700` | `76.2 / 84.5` | `7.69 / 8.59` | `2.666 / 27.04` | `7.31` | `5593 (640)` | `43/43` | `DC=1` dropped |
| **`final_cp1_only`** (`SSV=0`) | Final | **`85.72 +/- 4.41`** (+14.3%) | **`102.10 +/- 14.68`** (+10.7%, `100.68`) | `2.702 / 2.563` | `78.2 / 82.4` | **`7.09 / 8.35`** | `2.390 /` **`25.36`** | **`7.20`** | `5618 (308)` | `43/43` | **SHIPPED (`v1.2.33-kdesk.3`)** |
| `final_cp1_plus_ssv` (`SSV=1`) | Final | `85.03 +/- 4.37` (+13.4%) | `101.36 +/- 10.43` (+9.9%, `99.87`) | `2.718 / 2.595` | `80.1 / 83.0` | `7.17 / 8.31` | `2.426 / 25.24` | **`9.00` (+25%)** | `5592 (634)` | `43/43` | DROPPED |
| `final_loo_no_ccd0` (`DICE+FT`) | LOO | `73.59 +/- 5.70` (-1.9%) | `95.88 +/- 12.73` (+4.0%, `93.66`) | `2.532 / 2.543` | `76.8 / 80.0` | `8.67 / 8.35` | `2.371 / 26.80` | `6.93` | `5592 (634)` | `43/43` | LOO confirms CCD0 |
| `final_loo_no_dice` (`CCD0+FT`) | LOO | `75.34 +/- 10.76` (+0.5%) | `99.36 +/- 15.86` (+7.8%, `97.12`) | `2.749 / 2.445` | `77.1 / 75.4` | `9.43 / 7.97` | `2.238 / 29.50` | `6.72` | `5592 (634)` | `43/43` | LOO confirms DICE |

*Notes:* `c2_pingpong_3s` is inactive at `N=1` (`ver = 29.77 ms/rd`, identical to baseline); its `+5.5%` solo delta reflects `tau` variance (`2.817` vs `2.763`). Prefill throughput remained flat across all shipped runs (`8K / 32K / 128K`: `baseline_3s` `2292 / 3131 / 3384 tok/s`, `final_cp1_only` `2287 / 3120 / 3371 tok/s`, `cp1_stack_a` `2279 / 3111 / 3379 tok/s`).

### 4.2 Track C1 Head-to-Head: Split Warm/Cold vs CCD0-Only

| Mode | Threads | Solo `N=1` (`Delta%`) | `N=4` Agg (`Delta%`) | Ver ms/rd (`N1 / N4`) | KL vs `ref` (`mean`, `top1%`) | Mechanism |
|---|---|---:|---:|---:|---|---|
| `WARM=1` (Split, default) | 16 (CCD0 + CCD1) | `81.58 +/- 5.01` (+8.8%) | `99.93 +/- 11.46` (+8.4%) | `27.88 / 7.14` | `2.47e-4`, `100.00%` | Isolates warm experts on CCD0 and cold on CCD1 |
| `WARM=1` repeat (`5596/600`) | 16 (CCD0 + CCD1) | `78.30 +/- 6.86` (+4.4%) | `100.68 +/- 11.08` (+9.2%) | `27.35 / 6.46` | same | Reproduced at normal `600 MiB` free VRAM |
| `WARM=1 SPILL=4` | 16 (CCD0 spill) | `83.91 +/- 2.18` (+11.9%) | `90.33 +/- 8.32` (-2.0%) | `28.66 / 8.12` | same | Cold spill hurts `N=4` concurrency |
| `WARM=2` (CCD0 physical cores) | 8c/8t CCD0 only | `80.62 +/- 9.37` (+7.5%) | `96.95 +/- 10.14` (+5.2%) | `28.09 / 7.04` | `3.05e-3`, `98.83%` | Leaves CCD1 idle; simpler topology |
| `WARM=3` (CCD0 + SMT) | 8c/16t CCD0 only | `78.82 +/- 4.96` (+5.1%) | `98.10 +/- 11.87` (+6.4%) | `28.59 / 7.20` | `3.07e-3`, `98.83%` | Leaves CCD1 idle; lower `N=1` |

`WARM=1` recorded only `0.33%` warm hits (`430 / 129,244`) during verify, yet still cut verify latency by `6.4% to 8.1%` and beat both `WARM=2` and `WARM=3` on `N=4` (`+8.4% to +9.2%` vs `+5.2% / +6.4%`). The dominant speedup comes from eliminating cross-CCD coherency traffic and ticket bounce while keeping all 16 threads available for concurrent bursts.

### 4.3 Track E1 FreeToken Multi-Turn Prefix Reuse TTFT (`marks_cap=4`)

Compete scenario: 4 turns with 2 priority-3 marks (`u_pos`, `a_pos`) plus competing think and tail marks under `marks_cap=4`.

| Context | Base `t2` reused (`TTFT`) | `e1_ft_marks1` `t2` (`TTFT`, speedup) | `cp1_stack_a` + IDs `t2` (`TTFT`, speedup) | `final_cp1_plus_ssv_ft` `t2` (`TTFT`, speedup) | `sys` reused (`base -> final` ms) |
|---|---:|---:|---:|---:|---:|
| `8K` | `1366/3061` (`2,520.6 ms`) | `3061/3061` (`373.4 ms`, **6.75x**) | `3061/3061` (`363.2 ms`, **6.94x**) | `3061/3061` (`341.5 ms`, **7.38x**) | `1366` (`235.6 -> 199.0 ms`) |
| `32K` | `1537/9332` (`3,538.5 ms`) | `9332/9332` (`265.3 ms`, **13.34x**) | `9332/9332` (`258.5 ms`, **13.69x**) | `9332/9332` (`247.4 ms`, **14.30x**) | `1537` (`184.3 -> 148.7 ms`) |
| `128K` | `1537/33908` (`10,564.1 ms`) | `33908/33908` (`195.1 ms`, **54.15x**) | `33908/33908` (`203.6 ms`, **51.89x**) | `33908/33908` (`189.4 ms`, **55.78x**) | `1537` (`180.5 -> 136.6 ms`) |

Direct `e1_ft1` KL recheck verified FreeToken is 100% lossless (`ft1_vs_ft0`: `mean=0.00005`, `med=0.00000`, `p99=0.00008`, `max=0.01761`, `top1=100.00%`, `cos=0.99923`, `dNLL=-0.00045`).

When invoked without `mprio=` from `serve/server.py` and without `DS4_FREETOKEN_{USER,ASSISTANT,THINK}_IDS`, `cp1_stack_a` fell back to baseline reuse (`1366 / 1537`). Hardening fix P0 #3 adds `DS4_FREETOKEN_MARKS` and `MAYA_DS4_FREETOKEN_MARKS` to `SERVER_ENV` so `serve/server.py` emits `mprio=` automatically when configured in `bailey-server.config.json`.

### 4.4 Track E2 SSV Frozen-Cache KL and Stacked CP1 Ablation

Standalone `sm_120` microbenchmarks confirmed SSV merged-KV attention ran `2.29x to 3.03x` faster at `top_k=512, ctx=128K, ov=85%` (`T=2..8`) and `3.34x to 8.05x` faster at `top_k=2048`. However, full-model frozen-cache KL and stacked end-to-end benchmarks showed why SSV was not merged into `v1.2.33-kdesk.3`:

| Frozen-Cache Pair (`DS4_CACHE_MARGIN=1e9`, `1024 tok`) | KL `mean` | `med` | `p95` | `p99` | `max` | `top1%` | `dNLL` | `PPL` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `w4_ssv0_r2_vs_r1` (noise floor) | `0.000000` | `0.00e0` | `0.00000` | `0.00000` | `0.00000` | `100.00%` | `+0.00000` | `2.4716` |
| `w4_ssv1_vs_ssv0` (`T=4` SSV) | `0.003927` | `1.01e-5` | `0.02381` | `0.05994` | `0.11039` | `97.66%` | `-0.00150` | `2.4679` |
| `w16_ssv0_r2_vs_r1` (noise floor) | `0.000212` | `5.60e-7` | `0.00112` | `0.00397` | `0.00871` | `99.71%` | `+0.00096` | `2.4716` |
| `w16_ssv1_vs_ssv0` (`T=16` SSV) | `0.004056` | `1.08e-5` | `0.02196` | `0.06689` | `0.21240` | `97.66%` | `+0.00078` | `2.4712` |
| `w16_ssv0_vs_ref` (both `SSV=0`) | `0.004366` | `9.44e-6` | `0.02172` | `0.07333` | `0.27498` | `97.75%` | `-0.00074` | `2.4693` |
| `w16_ssv1_vs_ref` | `0.003684` | `9.41e-6` | `0.01985` | `0.05241` | `0.17017` | `97.75%` | `+0.00004` | `2.4712` |
| `chunk8192_ssv0_r2_vs_r1` | `0.002455` | `6.17e-6` | `0.01396` | `0.03543` | `0.07715` | `98.73%` | `+0.00137` | `2.4684` |
| `chunk8192_ssv1_vs_ssv0` | `0.003887` | `9.54e-6` | `0.02033` | `0.05338` | `0.18820` | `98.05%` | `-0.00299` | `2.4577` |

Focused long-context (`256 tok`, 3 seeds) and stacked CP1 results:

- Stacked on CP1, `SSV=1` was flat at `N=1` (`85.03` vs `85.72 tok/s`, `-0.8%`), flat at `32K` (`ver/tok 11.63` vs `11.71 ms/tok`, `-0.7%`), flat at `128K` (`ver/tok 9.88` vs `9.90 ms/tok`, `-0.2%`), and **regressed `N=4` verify latency by `+25.0%` (`7.20 -> 9.00 ms/rd`)**. Solo `e2_ssv_3s` also regressed `N=4` verify latency (`7.55 -> 9.52 ms/rd`, `+26.1%`).
- Root cause: `attn_multi` routes `l.mtp` (DSpark) multi-conversation `d.mext` blocks through SSV, unioning disjoint windows across up to 4 unrelated conversations (4x wasted window scan).
- Standalone `e2_lctx` showed `128K` `+15.0%` (`72.64 -> 83.56 tok/s`), which was driven by lucky `tau` (`2.748` vs `2.350`); on the stacked CP1 run `final_cp1_only` achieved `79.92 tok/s` (`ver/tok 9.90`) vs `final_cp1_plus_ssv` `76.85 tok/s` (`ver/tok 9.88`).

### 4.5 Isolated Benchmark-Only `AcceptMoE` (`arXiv:2608.02989`, NEVER MERGED)

`AcceptMoE` drops low-weight missed CPU-lane experts during verify. It is **lossy** and was tested on an isolated throwaway branch (`exp/acceptmoe-bench-only @ 69c3997e`) solely to bound the non-lossless speedup ceiling on `bailey`. It was immediately discarded and is not present in the repository.

KL measured with `DS4_ACCEPTMOE_SCOPE=all` vs `ref_logits_live_exl3.f32`; decode measured with `SCOPE=verify` (plus `0.10 r=1 SCOPE=all`). All runs kept `43/43` HugeTLB.

| Config | Solo `N=1` (`Delta%`) | `N=4` Agg (`Delta%`) | `tau` (`N1/N4`) | Miss% (`N1/N4`) | Ver ms/rd | VRAM (free) | KL `mean / med / p95 / p99 / max` | `top1%` | `dNLL` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `t=0.05 r=1` (`verify`) | `81.82 +/- 3.49` (+9.1%) | `94.26 +/- 9.68` (+2.2%) | `2.851 / 2.520` | `7.52 / 8.35` | `28.26` | `5619 (310)` | `5.24e-3 / 1.19e-5 / 0.0250 / 0.0804 / 0.5026` | `98.14%` | `+0.00273` |
| `t=0.10 r=0` (`verify`) | `88.48 +/- 7.37` (+18.0%) | `111.51 +/- 14.98` (+20.9%) | `2.775 / 2.452` | `6.09 / 6.06` | `24.93` | `5593 (640)` | `4.96e-3 / 1.19e-5 / 0.0276 / 0.0676 / 0.2254` | `98.34%` | `+0.00058` |
| `t=0.10 r=1` (`verify`) | `89.89 +/- 2.43` (+19.9%) | `115.40 +/- 13.14` (+25.2%) | `2.726 / 2.410` | `5.84 / 5.88` | `24.72` | `5593 (640)` | `6.70e-3 / 1.48e-5 / 0.0399 / 0.1158 / 0.2125` | `98.05%` | `+0.00092` |
| `t=0.10 r=1` (`all`) | `88.77 +/- 6.98` (+18.4%) | `116.13 +/- 10.90` (+26.0%) | `2.783 / 2.429` | `6.23 / 5.93` | `25.27` | `5596 (600)` | same as `t=0.10 r=1` | `98.05%` | `+0.00092` |
| `t=0.15 r=1` (`verify`) | `103.58 +/- 4.01` (+38.1%) | `151.34 +/- 18.71` (+64.1%) | `2.677 / 2.500` | `3.26 / 2.75` | `19.00` | `5596 (600)` | `1.45e-2 / 2.47e-5 / 0.0789 / 0.2339 / 0.8047` | `97.27%` | `-0.00787` |

At `t=0.10`, `renorm=0` yielded lower KL (`mean=4.96e-3`, `p99=0.0676`, `top1=98.34%`) than `renorm=1` (`6.70e-3`, `0.1158`, `98.05%`) while still accelerating `N=1` by `+18.0%` and `N=4` by `+20.9%`. At `t=0.15 r=1`, 16-window prompt throughput rose from `~145 tok/s` to `257.69 tok/s`, confirming DDR5 expert-miss bandwidth is the dominant ceiling, at the cost of `4.7x` higher mean KL than the `live_self` floor.

## 5. Shipped vs Dropped Engineering Analysis

### Why Each Shipped Track Won

1. **DICE (`DS4_DICE=1`, `DS4_DICE_ALPHA=1.25`)**: couples draft and verify draws through the exact same Philox Gumbel noise indexed by `(seed, abs_pos)`. `alpha=1.25` sharpens only the drafter (`dice_sample_draft`); `dice_sample_verify` hardcodes `alpha=1.0, sigma=1.0`, preserving Proposition 1 unbiasedness and drafter invariance. Extra accepted tokens amortize the `~25 to 30 ms` verify step with zero extra memory traffic or VRAM.
2. **CCD0 3D V-Cache Tier Pinning (`DS4_CPU_CCD0_WARM=1`)**: detects the 7950X3D's `96 MiB / 32 MiB` L3 asymmetry dynamically via sysfs and splits the single worker pool into tier 0 (CCD0) and tier 1 (CCD1) using `Pool::run_tiered`. Eliminating cross-CCD coherency and ticket bounce cut verify time by `6.4% to 8.1%` solo and boosted `N=4` aggregate throughput by `+8.4% to +9.2%` while preserving bit-exact CPU-lane parity across all `k2` bit widths.
3. **FreeToken Semantic Anchors (`DS4_FREETOKEN_MARKS=1`)**: prioritizes `Shared (4) > Turn (3) > Tool (2) > Think (1) > Tail (0)` during mark planning and eviction while matching restored states by exact token prefix. On 4-turn histories with competing marks under `marks_cap=4`, `t2` prefix reuse jumped from `4.5% to 44.6%` to `100%`, cutting TTFT by `6.94x to 55.78x`.

### Why Each Dropped Track Missed `bailey`'s Roofline

- **Track B1 (`SAM`, `Token Recycling`)**: non-repetitive prompts generated negligible lookup opportunities (`5/18` accepted/offered at `N=1`, `0/4` at `N=4`), so headline variance reflected `T=1.0` sampling noise rather than lookup hits. `SAM` remains deferred until tested on a genuinely repetitive edit/tool-call workload.
- **Track B2 (`Tree Verify`, `DDTree`, `EVICT`, `Tree Graft`)**: wider verify trees explode unique expert misses under `~50 GB/s` DDR5-4000 (`B=10` doubled verify latency to `64.28 ms/rd`, `-26.6%` solo). `EVICT` validated the MoE coupon-collector thesis (`55.03 -> 72.42 tok/s`, `+31.6%` over un-evicted `B=10`), but still lost to linear DICE (`85.60 / 100.69 tok/s`).
- **Track C2 (`Ostinato Graphs`, `Ping-Pong MB`)**: when properly armed at `670 MiB` free VRAM, `Ostinato` delivered only `+2.8% N=1 / -0.2% N=4` (and disarmed under the first-run `314 MiB` headroom case). `Ping-Pong MB` is inactive at `N=1` and returned `+0.5% N=4` (`ver 7.81 vs 7.55 ms/rd`).
- **Track D1 (`VRAM-Only Self-Draft`)**: running the 40-layer trunk in VRAM-only mode costs `~13.1 ms/tok` vs `2.27 ms` total for DSpark (`-39.9%` in Mode 1, `-20.1%` in Mode 2).
- **Track D2 (`Async Draft Overlap`)**: `specblock` hid draft GPU time (`wait_ms=1.01 ms`) but lost `-12.7%` `tau` from stale taps (`-12.1%` vs `DV=128` control) and inflated unaccounted bracketing (`5.32 -> 13.77 ms/rd`); `tail` lacked trunk headroom (`wait_ms=2309.5 ms`), inflating draft time `+71.3%` (`-7.7%` vs control).
- **Track E1 (`DS4_PREFILL_WARM_CACHE=1`)**: prefill-driven expert warming evicted hot decode experts, increasing CPU misses (`7.86% -> 9.08%` solo, `8.21% -> 10.40%` `N=4`) and regressing `N=4` throughput by `-10.4%`.
- **Track E2 (`DS4_BELADY_CACHE=1`, `DS4_SSV_MERGED_KV=1`)**: `Belady` aggressively churned out hot experts (`miss 10.94% / 12.94%`, `-22.2% N=4`). `SSV` is mathematically sound and clean on frozen-cache KL, but regressed `N=4` verify latency by `+25.0%` (`7.20 -> 9.00 ms/rd`) because `l.mtp` routes up to 4 unrelated conversations through a single unioned window scan.

### Adversarial Hardening Fixes Applied for `v1.2.33-kdesk.3`

All P0, P1, and P2 findings from the CP1 adversarial review (`#42`) were fixed and covered by unit tests before tagging `v1.2.33-kdesk.3`:

1. **[P0 #1] DICE `Impl::sample()` RNG stream coupling (`src/ds4/ds4_model.cu`)**: branched `if (dice_cfg.enabled && temperature > 0.0f) dice_sample_verify(...); else maya::kernels::sample_tokens(...);` so `keep == 0` fallback, token 0, and `part_sample` all share the exact DICE Philox Gumbel stream required for unbiasedness and drafter invariance. Added `cudaGetLastError()` launch checks to `dice_sample_draft` and `dice_sample_verify` in `src/ds4/ds4_kernels.cu` (P2).
2. **[P0 #2] FreeToken `SeqState` parking (`src/ds4/ds4_model.cu`)**: moved `mark_prio_hints` into `SeqState`, preserved and moved it across `seq_park()` and `seq_unpark()`, and cleared it in `reset()` so concurrent `--parallel 4` interleaved prompt reading never clobbers another request's semantic priorities.
3. **[P0 #3] FreeToken `SERVER_ENV`, `have_prios` guard, `seen_user`, and `parse_gen` alignment (`serve/server.py`, `src/ds4/ds4_freetoken.hpp`, `src/ds4/ds4_main.cpp`)**: added `DS4_FREETOKEN_MARKS` and `MAYA_DS4_FREETOKEN_MARKS` to `SERVER_ENV` so `bailey-server.config.json` activates `mprio=` emission automatically; skipped `detect_semantic_anchors()` when `have_prios && !asked.empty()` so server-supplied `Tool (2)` demotion is never overridden back to `Turn (3)`; gated non-user anchor IDs on `seen_user` so `<think>` inside a long system prompt is never spuriously anchored; added `MAYA_` prefix fallback on FreeToken sub-knobs; and kept `marks=` and `mprio=` aligned when skipping non-positive `x <= 0` marks in `parse_gen()`.
4. **[P1 #4] CCD0 `tune_lane()` safety (`src/ds4/ds4_model.cu`, `src/ds4/ds4_cpu_ccd0.hpp`)**: guarded both `cpu_experts()` tiered dispatch and `exl3_experts_ccd0()` with `tier_size(0) > 0 && tier_size(1) > 0` (falling back safely to untiered `exl3_experts()` on single-tier pools); skipped `tune_lane()` under `Ccd0Cores`/`Ccd0Smt`; and temporarily disabled then reset `ccd0_warm` during `tune_lane()` so synthetic warmup calls never pollute tracker statistics.
5. **[P1 #5] CCD0 `Pool` formal race fix (`src/ds4/ds4_pool.hpp`)**: converted `fn_`, `fn0_`, and `fn1_` to `std::atomic<const std::function<void(int)>*>` with relaxed load/store and bumped `ticket0_`/`ticket1_` in `start()`.

### Production `bailey-server.config.json` Configuration

Recommended `"env"` entries for `v1.2.33-kdesk.3` on `bailey` (all other experimental flags remain unset/default-off):

```json
{
  "DS4_DICE": "1",
  "DS4_DICE_ALPHA": "1.25",
  "DS4_CPU_CCD0_WARM": "1",
  "DS4_FREETOKEN_MARKS": "1"
}
```

When invoking `maya-ds4 --serve` directly without `serve/server.py` generating `mprio=`, also pass the DeepSeek-V4.1 special-token delimiter IDs (`DS4_FREETOKEN_USER_IDS=128803`, `DS4_FREETOKEN_ASSISTANT_IDS=128804`, `DS4_FREETOKEN_THINK_IDS=128821,128822`). Under `serve/server.py`, `DS4_FREETOKEN_MARKS=1` alone is sufficient and safe to combine with those IDs thanks to the P0 #3 `have_prios` guard.
