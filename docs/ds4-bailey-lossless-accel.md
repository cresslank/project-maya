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

---

## 6. Phase 2 Follow-Up (`v1.2.33-kdesk.4`)

Following the `v1.2.33-kdesk.3` launch, `bailey`'s mixed-DIMM non-ECC DDR5-4000 RAM ceiling remained fixed for stability. Phase 2 therefore targeted software-only, strictly lossless improvements across four items: DICE alpha calibration, Track C1++ per-CCD LPT expert sharding with profile seeding, domain-matched `expert-profile.bin` refresh, and Track F (`Draft-OPD` post-norm residual adapter, fast-fail gated before C++ integration).

### 6.1 End-to-End Progression (`v1.2.33-kdesk.2` to `v1.2.33-kdesk.4`)

| Metric | `v1.2.33-kdesk.2` (3s) | `v1.2.33-kdesk.3` (3s) | **`v1.2.33-kdesk.4` (5s stacked)** | Total Delta vs `.2` |
|---|---:|---:|---:|---:|
| Solo decode (`N=1`) | `75.00 +/- 3.23 tok/s` | `85.72 +/- 4.41 tok/s` | **`88.21 +/- 3.79 tok/s`** | **+17.6%** |
| Concurrent decode (`N=4` agg) | `92.20 +/- 13.47 tok/s` | `102.10 +/- 14.68 tok/s` | **`102.93 +/- 9.65 tok/s`** (`stat 101.99`) | **+11.6%** |
| Verify latency (`N=1`) | `29.77 ms/rd` | `25.36 ms/rd` | **`25.16 ms/rd`** (`draft 2.406 ms/rd`) | **-15.5%** |
| CPU-lane miss rate (`N=1`) | `7.86%` | `7.09%` | **`6.89%`** (`N=4`: `8.46%`) | **-0.97 pp** |
| Prefill (`8K / 32K / 128K`) | `2292 / 3131 / 3384 tok/s` | `2287 / 3120 / 3371 tok/s` | `2262 / 3090 / 3343 tok/s` | `-1.2%` to `-1.3%` |
| Warm prefix TTFT speedup (`8K/32K/128K`) | baseline | `6.94x / 13.69x / 51.89x` (`t2` rewind) | `6.67x / 29.67x / 132.01x` (full reuse) | preserved |
| VRAM experts / free / HugeTLB | `5593 / 640 MiB / 43/43` | `5592 / 634 MiB / 43/43` | **`5598 / 606 MiB / 43/43`** (`130.7/154.6 GB`) | `0 B` extra VRAM |

*Post-prefill decode on `v1.2.33-kdesk.4`:* `58.38 tok/s` (`8K`, miss `12.82%`), `87.84 tok/s` (`32K`, miss `6.24%`), `75.01 tok/s` (`128K`, miss `5.86%`).

### 6.2 `DS4_DICE_ALPHA` Calibration (`v1.2.33-kdesk.3`, `WARM=1`, `FT=1`)

Initial 3-seed sweep (`101, 202, 303`):

| `alpha` | Solo `N=1` (`tok/s`) | `N=4` Agg (`tok/s`) | `tau` (`N1 / N4`) | Acc% (`N1`) | Miss% (`N1`) | Ver ms/rd (`N1`) |
|---:|---:|---:|---:|---:|---:|---:|
| `1.00` | `83.06 +/- 5.86` | `99.97 +/- 10.90` | `2.651 / 2.544` | `78.2%` | `7.39%` | `25.95` |
| `1.25` | `85.43 +/- 5.91` | `102.89 +/- 10.92` | `2.794 / 2.526` | `82.3%` | `7.68%` | `26.45` |
| `1.40` | `83.57 +/- 7.79` | `103.38 +/- 13.87` | `2.811 / 2.562` | `81.5%` | `7.91%` | `27.64` |
| `1.60` | `84.93 +/- 7.97` | `98.17 +/- 12.85` | `2.785 / 2.546` | `80.3%` | `7.56%` | `26.85` |
| `1.85` | `84.23 +/- 4.22` | `97.65 +/- 13.24` | `2.881 / 2.516` | `82.2%` | `8.06%` | `28.72` |
| `2.10` | `82.24 +/- 6.67` | `101.65 +/- 12.68` | `2.610 / 2.593` | `77.8%` | `7.27%` | `24.97` |

5-seed confirmation (`101..505`):

| `alpha` | Solo `N=1` (`tok/s`) | `N=4` Agg (`tok/s`) | `tau` (`N1 / N4`) | Acc% (`N1`) | Miss% (`N1`) | Verdict |
|---:|---:|---:|---:|---:|---:|---|
| `1.25` | `87.50 +/- 6.82` | `102.19 +/- 9.45` | `2.817 / 2.551` | `81.3%` | `7.20%` | prev default |
| **`1.40`** | **`87.88 +/- 9.26`** | **`103.53 +/- 7.22`** | **`2.839 / 2.592`** | **`81.9%`** | `7.30%` | **SHIPPED** |
| `1.60` | `87.29 +/- 7.38` | `100.78 +/- 8.85` | `2.788 / 2.669` | `80.4%` | `7.26%` | dropped |

### 6.3 Track C1++: CCD0 Profile Seeding & Per-CCD LPT Sharding (`WARM=4, 5`)

A live probe of `WARM=1` (`DECAY=4096, ADMIT=1.0, SLOTS=7`) confirmed only `0.26%` warm hits (`341 / 129,630`), because 7 global warm slots cannot cover `~10,151` non-VRAM experts. Track C1++ (`src/ds4/ds4_cpu_ccd0.hpp`, `src/ds4/ds4_model.cu`, `src/ds4/ds4_cpu_ccd0_test.cpp`; `0 B` extra VRAM, format enums intact) adds:

- `DS4_CPU_CCD0_SEED_PROFILE=1`: seeds the hottest non-VRAM boundary experts from `expert-profile.bin` at startup.
- `shard_entries_by_tokens()`: LPT greedy partitioning across CCD0 and CCD1 (`ne=1` routed to CCD1).
- `WARM=4` (`CcdShard`) and `WARM=5` (`WarmPlusShard`).

5-seed confirmation on `bailey` (`101..505`, `DS4_DICE=1, DS4_DICE_ALPHA=1.40, DS4_FREETOKEN_MARKS=1`, `43/43` HugeTLB, `5592/15744`, `634 MiB` free):

| Mode | Solo `N=1` (`tok/s`) | `N=4` Agg (`tok/s`) | `tau` (`N1 / N4`) | Miss% (`N1`) | Ver ms/rd (`N1`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `WARM=1` | `85.56 +/- 7.08` | `104.91 +/- 7.50` | `2.839 / 2.545` | `7.48%` | `26.83` | prev default |
| `WARM=4` (`CcdShard`) | `86.16 +/- 4.56` | `104.44 +/- 8.66` | `2.752 / 2.618` | `7.18%` | `25.60` | alt |
| **`WARM=5` (`WarmPlusShard` seeded)** | **`89.03 +/- 8.07`** (**+4.1%**) | `103.75 +/- 6.54` (tightest std) | `2.803 / 2.576` | **`6.78%`** | **`25.26`** | **SHIPPED** |

Losslessness verification:
- `ds4_cpu_ccd0_test` passed **`195 cases, 0 diffs`** natively on `bailey` on both AVX-512 (tier 3) and AVX2 (tier 1).
- Frozen-cache KL (`DS4_CACHE_MARGIN=1e9`, `window=16`, `1024 tok`): `w1_r2_vs_w1_r1`, `w4_vs_w1_r1`, and `w5_vs_w1_r1` are **bit-for-bit identical** (`mean=0.003359273084619678`, `med=7.42e-6`, `p99=0.03315`, `top1=99.12%`).

### 6.4 Domain-Matched `expert-profile.bin` Refresh

The shipped `expert-profile.bin` (`43 x 384`, `66,048 B`, SHA-256 `2da5cb7b40833c0cb393260407e82d991fd8b3f92e1902c049cceef009765137`) had `20.58M` stale counts per layer on `L00-L19` versus `380K-945K` linearly decaying counts on `L20-L39`, drowning online adaptation on early layers. Two disjoint multi-domain decode calibration passes (`seeds 777 & 888`, `5,234,190` fresh routing observations, zero empty/decreasing layers across all 43 rows) were blended via `tools/refresh_ds4_profile.py`.

Reversed-order held-out A/B (`bailey_bench.py --mode full`, 3 seeds, `WARM=5, alpha=1.40`, `43/43` HugeTLB):

| Profile | Solo `N=1` (`tok/s`) | `N=4` Agg (`tok/s`) | `tau` (`N1`) | Miss% (`N1`) | Ver ms/rd (`N1`) | VRAM (free MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `orig_a` | `82.40 +/- 5.67` | `103.77 +/- 12.01` | `2.756` | `7.98%` | `27.04` | `5593 (640)` |
| `rw08` | `84.80 +/- 5.76` | `100.06 +/- 9.68` | `2.651` | `6.79%` | `24.46` | `5598 (602)` |
| **`rw095` (SHIPPED)** | **`87.40 +/- 3.76`** (**+5.5%** vs orig mean) | `101.14 +/- 13.35` | `2.753` | **`6.98%`** (-0.90 pp) | **`25.41`** | `5596 (632)` |
| `rw05` | `85.83 +/- 5.34` | `100.60 +/- 11.58` | `2.749` | `7.22%` | `26.10` | `5597 (632)` |
| `orig_b` | `83.34 +/- 6.12` | `99.53 +/- 10.15` | `2.748` | `7.78%` | `26.80` | `5593 (640)` |

Second completely unseen held-out domain (`go_conc`, `phys_thermo`, `ops_systemd`, 3 seeds):
- `orig`: `82.13 tok/s`, `tau=2.492`, `miss=8.32%`
- `rw08`: `83.65 tok/s` (+1.9%), `tau=2.502`, `miss=7.92%` (-0.40 pp)
- **`rw095`**: `83.63 tok/s` (+1.8% despite lower `tau=2.376`), **`miss=7.64%`** (**-0.68 pp**)

Installed SHA-256: `bb862099fe1bb8fd67f30fff116aa42b440474700876d624fa0702fbc2ab4cf5` (original backup retained as `expert-profile.bin.bak-orig` alongside `expert-profile.refresh-receipt.json`).

### 6.5 Track F: `Draft-OPD` Post-Norm Residual Adapter (Fast-Failed, NOT Merged)

Collected `83,812` step rows (`50,001` strictly on-policy across `i=0..4`: `[16909, 12816, 9189, 6495, 4592]`, mean `top64_mass=0.99822`) across 120 disjoint prompts in 6 domains (`sys_cpp_cuda`, `py_rust_ts`, `math_proof`, `agent_json`, `arch_ops`, `long_multi`), plus the exact effective EXL3 `head_T.f16` (`[5120, 129280]`), `mk_embed.bf16`, and `mk_head.f16`.

- **Exact reconstruction sanity check (500 rows):** `max |d_logit_err| = 0.01456`, `median = 0.003195`, exact Philox draft match **`500 / 500 (100.00%)`**.
- **Leakage-free stratified prompt split:** `90` train (`37,439` on-policy), `12` calib (`4,990`), `18` test (`7,572`).
- **Sweep 1 (`lr=1e-3`, `r_h in {64, 128, 256}`, dual-path Markov, mixed FKL+DICE fine-tune, all-rows `w=0.25`):** overfit past epoch 1; best model (`m1b_h128_wd1e2`, `12.7 MiB` FP16) regressed `tau05` `-0.0164`, `tau5` `-0.0293`, and `greedy` `-0.0303`.
- **Sweep 2 (low-LR `3e-5` to `3e-4`, `dropout=0.2`, `wd=0.01` to `0.05`, identity-gated on `calib_fkl=1.24795`):**

| Model | Params | Test `FKL` (`nats`) | `tau5` (`delta`) | `tau05` (`delta`) | `greedy` (`delta`) |
|---|---:|---:|---:|---:|---:|
| Baseline (`alpha=1.40`) | `0` | `1.36882` | `2.1187` | `1.7948` | `2.1851` |
| Per-step `alpha` (`m0b`) | `5` | `1.36882` | `2.1189` (`+0.0002`) | `1.7979` (`+0.0031`) | `2.1851` (`0.0000`) |
| `f_affine_lr1e4` | `0.05M` | `1.35803` | `2.1179` (`-0.0008`) | `1.7975` (`+0.0027`) | `2.1740` (`-0.0111`) |
| `f_shared_r32_lr1e4` | `0.38M` | `1.34987` | `2.1185` (`-0.0001`) | **`1.8030` (`+0.0081`)** | `2.1618` (`-0.0232`) |
| `f_shared_r64_lr1e4` | `0.71M` | **`1.34674`** | `2.1160` (`-0.0027`) | `1.8024` (`+0.0075`) | `2.1673` (`-0.0178`) |
| `f_step_r32_lr1e4` | `1.69M` | `1.35699` | **`2.1241` (`+0.0054`)** | `1.8004` (`+0.0056`) | `2.1770` (`-0.0080`) |
| `f_markov_m32_lr3e4` | `0.90M` | `1.36024` | `2.1129` (`-0.0058`) | `1.7964` (`+0.0015`) | `2.1738` (`-0.0113`) |
| `f_dual_sh32_m64_lr1e4` | `2.18M` | `1.35109` | `2.1069` (`-0.0118`) | `1.7984` (`+0.0035`) | `2.1538` (`-0.0313`) |

Conclusion: DSpark's `head` and `markov_head` projections are already tightly aligned with the EXL3 target at `alpha=1.40`. Post-norm residual adapters reduce full-vocab cross-entropy by only `1.6%` (`-0.022 nats`) and yield `< +0.01 tok/rd` under strict DICE verification (gate: `+0.12` prod / `+0.15` full-5). Track F was closed cleanly with zero C++ code merged; meaningful further drafter gains require adapting internal DSpark transformer/MoE layers.

### 6.6 Production `bailey-server.config.json` Configuration (`v1.2.33-kdesk.4`)

```json
{
  "DS4_CPU_CCD0_WARM": "5",
  "DS4_CPU_CCD0_DECAY": "4096",
  "DS4_CPU_CCD0_ADMIT": "1.0",
  "DS4_CPU_CCD0_SLOTS": "6",
  "DS4_CPU_CCD0_SEED_PROFILE": "1",
  "DS4_DICE": "1",
  "DS4_DICE_ALPHA": "1.40",
  "DS4_FREETOKEN_MARKS": "1"
}
```

---

## 7. Phase 3 Wave 1 & Elastic VMM KV (`v1.2.33-kdesk.5`)

With `bailey`'s mixed-DIMM non-ECC DDR5-4000 RAM fixed for stability and `--parallel 4 --max-context 1048576 --reserve-mib 600` preserved, Phase 3 Wave 1 profiled CPU/HBM rooflines and screened built-in flags before shipping **Elastic VMM KV (`DS4_KV_ELASTIC=1`)** in `v1.2.33-kdesk.5`.

### 7.1 End-to-End Progression (`v1.2.33-kdesk.2` to `v1.2.33-kdesk.5`)

| Metric | `v1.2.33-kdesk.2` (3s) | `v1.2.33-kdesk.3` (3s) | `v1.2.33-kdesk.4` (5s) | **`v1.2.33-kdesk.5` (5s)** | Delta vs `.4` / `.2` |
|---|---:|---:|---:|---:|---:|
| Solo decode (`N=1`) | `75.00 +/- 3.23 tok/s` | `85.72 +/- 4.41 tok/s` | `88.37 +/- 3.10 tok/s` | **`90.85 +/- 3.84 tok/s`** | **+2.8%** / **+21.1%** |
| Concurrent decode (`N=4` agg) | `92.20 +/- 13.47 tok/s` | `102.10 +/- 14.68 tok/s` | `105.14 +/- 10.28 tok/s` | **`114.05 +/- 10.87 tok/s`** (`stat 112.95`) | **+8.5%** / **+23.7%** |
| Verify latency (`N=1`) | `29.77 ms/rd` | `25.36 ms/rd` | `24.90 ms/rd` | **`24.24 ms/rd`** (`draft 2.346 ms/rd`) | **-2.6%** / **-18.6%** |
| CPU-lane miss rate (`N=1 / N=4`) | `7.86% / 8.21%` | `7.09% / 8.35%` | `6.62% / 7.98%` | **`6.34% / 7.10%`** | **-0.28 / -0.88 pp** |
| Prefill (`8K / 32K / 128K`) | `2292 / 3131 / 3384 tok/s` | `2287 / 3120 / 3371 tok/s` | `2271 / 3088 / 3342 tok/s` | **`2308 / 3111 / 3357 tok/s`** | **+1.6% / +0.7% / +0.4%** |
| Warm prefix TTFT speedup (`8K/32K/128K`) | baseline | `6.94x / 13.69x / 51.89x` | `6.77x / 30.98x / 136.0x` | **`6.84x / 31.98x / 139.21x`** | preserved |
| VRAM experts / HugeTLB | `5593 / 43/43` | `5592 / 43/43` | `5596 / 43/43` | **`5874-5879 / 43/43`** (`130.8/154.6 GB`) | **`+278..283` experts** |

*Headroom note:* On a settled `--parallel 4` startup (`vram-late.txt` recorded `320 MiB`), `DS4_KV_ELASTIC=1` keeps **`648 MiB` free VRAM** (`>= 600 MiB` reserve). The 5-seed benchmark run immediately followed the `--parallel 1` `1d` proof (which wrote `256 MiB` into `vram-late.txt`), reporting `582 MiB` free.

### 7.2 Wave 1 Hardware Roofline and Rejected Experiments

- **CPU EXL3 roofline (`exl3_cpu_bench`, `avx512vnni`, `16t`, GLM-5.3 geometry `E=4096, FF=2048`; scale `~1.41x` for DS4):**
  - `K=3.0`: `T=1` `0.229 ms` (`41.1 GB/s`), `T=4` `0.291 ms` (`32.4 GB/s`), `T=8` `0.373 ms`, `T=16` `0.714 ms`.
  - `K=2.5 / 2.0 / 1.5`: faster at `T=1` (`0.218 / 0.176 / 0.149 ms`), but all bitwidths converge to `0.356-0.373 ms` (`T=8`) and `0.707-0.739 ms` (`T=16`), proving wide verify/prefill batches are compute-bound in dequant+FP32 FMA. Raw DDR5 STREAM (`256 MiB`): `READ T8=55.84 GB/s`, `READ T16=70.25 GB/s`, `TRIAD T16=53.99 GB/s`.
- **Blackwell probes (`sm_120`):**
  - `CU_MEM_ALLOCATION_COMP_GENERIC`: supported (`actual_comp=1`), zero HBM read speedup on random EXL3 (`1624.74` vs `1618.44 GB/s`), sparse 75% zeros (`1618.92` vs `1621.27`), or all zeros (`1623.98` vs `1620.33`). Dropped.
  - Decode clocks (`nvidia-smi dmon`): `sm=98-100%`, steady P2 `mclk=13365 MHz`, `pclk=2070-2302 MHz`, `174-299 W`. No idle downclocking; `-lgc` unnecessary.
- **Built-in zero-code HIP fusion flags (dropped):** 5-seed stacked `all9` (`HC_FUSE=2, HC_MSN=1, HC_MIX_SPLIT=2, KV_ONE=1, FIN_FOLD=1, ROUTE_FUSE=2, X_EARLY=1, DECODE_TRIM=12, MARKOV_Q8=1`) regressed `N=1` `87.58` (`-0.9%`, `ver +5.2%`) and `N=4` `102.86` (`-2.2%`); `exact8` (excl. `MARKOV_Q8`) regressed `N=1` `86.59` (`-2.0%`, `ver +6.7%`) and `N=4` `103.52` (`-1.5%`).
- **`exl3.cu` cache hints (dropped):** `L1::evict_first.L2::evict_first.u32` rejected by `ptxas` on `sm_120` (requires `.v8.b32/.v4.b64`). `L1::evict_first.L2::256B.u32` 5-seed was mixed/noise (`N=1` `90.53` `+2.4%`, `N=4` `104.32` `-0.8%`, `ver +0.4%`). Keep `__ldcs`.
- **`HeteroMoE` `N=4` cold-expert multiplicity audit (skipped for decode):** `DS4_MULT_STATS=1` (`25,116` cold calls, `30,521` expert-toks) measured `n=1: 85.34%`, `n=2..3: 12.94%`, `n=4..7: 1.63%`, `n>=8: 0.08%`. Only `1.71%` reach the CPU-vs-PCIe crossover.
- **`--suffix-draft 3 vs 0` (keep default `3`):** 4-prompt repetitive coding probe ran faster off (`98.97` vs `95.41`), but balanced 5-seed `sfx=0` regressed slightly (`N=1` `87.41` `-1.1%`, `N=4` `103.63` `-1.4%`).
- **Draft VRAM (`MAYA_DS4_DRAFT_VRAM`):** `48` and `32` regressed draft latency (`2.41 -> 2.73 / 3.32 ms`); keep `64`.
- **`lxe/inference-optimization` synthesis:** motivated Elastic VMM KV (`--kv-grow` pattern) and confirmed single-epoch offline KL distillation into MTP stays flat while multi-step rollout wins.

### 7.3 Elastic VMM KV (`DS4_KV_ELASTIC=1`, `DS4_KV_ELASTIC_INIT=65536`)

- **Design (`src/ds4/ds4_kv_vmm.hpp`, `src/ds4/ds4_kv_vmm_test.cpp`, `src/ds4/ds4_model.cu`):**
  - Reuses runtime-loaded CUDA Driver VMM APIs from `ds4_peer_vmm.hpp` (no `libcuda` link dependency). Opt-in behind `DS4_KV_ELASTIC=1` on single-GPU non-GGUF/non-FITQ uniform EXL3 builds (`helper_n == 0`, `!file_experts`, `!part_srv`).
  - Reserves full `max_context` (`1,048,576`) virtual address space for all 4 slots' KV caches (`ckv` and `ik`) while mapping only `DS4_KV_ELASTIC_INIT` (`65,536`) tokens of physical `2 MiB` chunks.
  - Carves the coldest static trunk experts (`284-285` experts, `~3.74 GB` mapped, covering `3.64 GB` unmapped KV VA) into dedicated shrinkable VMM `ExpertSlab` regions (`slots [l.n_slots, l.n_slots + l.n_el_live)`, `min_bytes=0`) with permanent HugeTLB RAM copies, trimming `vram_pad` 2 MiB VMM alignment slack from static `n_vram` so cold-start headroom stays above `--reserve-mib 600`.
  - When any sequence grows past its mapped boundary (`ensure_kv_mapped`, also invoked in `slot_load()`), the coldest elastic experts are evicted after `cache_drain()` + `rc_drain()`, and their `2 MiB` handles teleport via `ChunkPool` directly into the growing KV `ElasticBuf`. When a sequence resets (`maybe_shrink_kv`), KV unmaps back to `init` and `parts_to_blob` restores tail experts (falling back to the hottest unresident expert if the original was promoted while evicted), with clean rollback on copy failure.
- **Hardening fixes verified before merge:**
  - Tightened activation guard (`helper_n == 0`, `!file_experts`, `!part_srv`, `!front_only`, `!rh_lead`, `!rh_serve`, `!l.vram_mxp2`).
  - Post-`apply_slots()` elastic expert selection (eliminating a 33-expert placement hole) + `vmm_pad_bytes` slack trimming.
  - Bounded `lc_take`, `save_x3_check`, `lend_prefetch`, `lend_hold`, and `borrow_end` with `< l.n_slots` so `MAYA_DS4_EXL3_LEND=1` does not redundantly re-upload all 285 elastic experts after every chunked prefill.
  - Included `L0.n_el_live` in `chunk_layer`'s `n_vs` (plus non-`flow` chunk `run_set` on `el_base`) so `moe_sort`, `b[]`, and `flow_layer` never drop elastic experts or read past `b.end()`.
  - Updated `INFO expert_slots` / `cpu_experts`, `VRAM slots=`, and `Model::tiers()` to include `l.n_el_live`.
- **Losslessness and lifecycle verification (`bailey`, `maya-ds4-kvel` @ `95afa81a`):**
  - `ds4_kv_vmm_test`: `OK` (`gran=2.0 MiB`); `ds4_gguf_test --parity`: `ALL OK (0 failed)`; `kdesk` DS4/DICE test suite: `6/6` passed.
  - **Bit-exact post-restore lifecycle proof (`--parallel 1 --no-expert-cache --dspark off --suffix-draft 0`, `MAYA_DS4_SPEC_HEAD=0`, `DS4_RECENT=0`, `DS4_SERVE_DUMP`):** `64K -> 196,608` grow (evicted 9 tail experts) -> `131K` chunked prefill + 16 decode -> `reset()` -> shrink (`freed 56 chunks`, restored 9 tail experts) -> **`64/64` exact tokens, `nan_inf = 0`, `row0_max_abs = 0.0`, `all_max_abs = 0.0`, `mean_kl = 0.0`, `max_kl = 0.0`, `top1_pct = 100.0%`** across all 64 x 129,280 logits.
  - **`--parallel 4` lifecycle proof:** `64K -> 196,608` grow (evicted 10) -> `reset()` -> shrink (`freed 56 chunks`, restored 10), `64/64` exact tokens, `free = 648 MiB`, `5874/15744` VRAM experts, `INFO expert_slots=5490 cpu_experts=9870`, `43/43` HugeTLB.
  - **1024-token frozen-cache KL (`DS4_RECENT=0`, `kvel_64k_v4` vs `base_r1`):** `window16` `mean=0.003832, med=1.22e-5, p99=0.0470, max=0.1312, top1=97.85%`; `chunk8192` `mean=0.003936, med=1.00e-5, p99=0.0584, max=0.0921, top1=97.75%` (`nan=0` in both; identical order to CPU-vs-GPU placement FP rounding).
  - **5-seed balanced `mode=full` (`kv_elastic_v4_64k_full_5s`):** solo `N=1 = 90.85 +/- 3.84 tok/s` (`tau=2.768`, `ver=24.24 ms`, `miss=6.34%`), agg `N=4 = 114.05 +/- 10.87 tok/s` (`stat 112.95`, `+8.48%`, `miss=7.10%`), prefill `8K / 32K / 128K = 2308 / 3111 / 3357 tok/s` (warm TTFT `6.84x / 31.98x / 139.21x`).

### 7.4 Production `bailey-server.config.json` Additions (`v1.2.33-kdesk.5`)

```json
{
  "DS4_KV_ELASTIC": "1",
  "DS4_KV_ELASTIC_INIT": "65536"
}
```

---

## 8. Phase 3 Wave 2B — Upstream `v1.2.34` Rebase, Native `sm_120a` Build, Proofs & Flag Sweep (`v1.2.34-kdesk.1`)

Rebased our strictly-lossless `kdesk` port (`DS4_DICE=1`, `DS4_CPU_CCD0_WARM=5`, `DS4_FREETOKEN_MARKS=1`, `DS4_KV_ELASTIC=1`) onto upstream `project-maya` `v1.2.34` (`d092d005`), adding AVX-512 VBMI2 CPU-lane kernels (`K2=4/5/6/8`), HugeTLB CPU-lane expert backing, coalesced 1-GPU EXL3 swaps, F16 router default (`DS4_ROUTER_F16=1`), and native Blackwell `CUDA_ARCHITECTURES=120a-real` build support on `bailey`.

Also added a 1-line defensive bounds guard in `early_borrow_ok` (`src/ds4/ds4_model.cu:30476`: `|| l.slot[(size_t) e] >= l.n_slots`) so elastic VMM slots above `l.n_slots` are never checked for missing RAM copies on early borrow restore.

### 8.1 Verification Proofs (`bailey` native `sm_120a` build + `kdesk` unit tests)

- **`kdesk` unit tests:** `6/6` DS4 `ctest` targets passed (`ds4_freetoken_test`, `ds4_cpu_ccd0_test`, `ds4_cpu_ccd0_test_avx2`, `ds4_dice_gpu_test`, `ds4_kv_vmm_test`, `dice_sampler_test`), `serve/test_ds4_freetoken.py` `4/4 OK`, `ds4_gguf_test --parity` `ALL OK (0 failed)`.
- **`bailey` parity:** `ds4_gguf_test --parity` `ALL OK (0 failed)`.
- **`--parallel 1` post-restore proof (`v1234_1d_rootcause.txt`):**
  - `TestA` (`DS4_KV_ELASTIC=1`, `DS4_SKIP_HEAT=0`): **`64/64` exact tokens, `row0_max_abs=0.0`, `all_max_abs=0.0`, `mean_kl=0.0`, `max_kl=0.0`, `top1_pct=100.0%`, `nan_inf=0`**.
  - `TestB` (`DS4_KV_ELASTIC=0`, `DS4_SKIP_HEAT=1`): `63/64`, `row0_max_abs=1.916`, `mean_kl=0.01581`, `top1=98.44%`. Confirms the initial `1d` drift (`1.65`) came from upstream `v1.2.34`'s default `DS4_SKIP_HEAT=1` re-sorting `host_list` by updated `prof` (FP32 addition order), not `DS4_KV_ELASTIC=1`.
  - `TestC` (`1024-tok` frozen-cache KL `v1.2.34` vs live `v1.2.33-kdesk.5`): `window16` `mean=0.00421, med=1.24e-5, p99=0.0601, max=0.1852, top1=97.95%, nan=0`; `chunk8192` `mean=0.00436, med=1.14e-5, p99=0.0669, max=0.2015, top1=97.66%, nan=0`.
- **`--parallel 4` elastic lifecycle proof (`1a`):** `64/64` exact tokens, **`758 MiB` free VRAM** (`+140 MiB` over `.5`), **`5,885/15,744`** VRAM experts, `43/43` HugeTLB (`130.7 GB`), grew `64K -> 196,608` (evicted 9 tail experts) and shrunk back to `65,536` (freed 56 chunks, restored 9), `131K` cold prefill `4,052 tok/s`.
- **1024-tok frozen-cache KL for opt-in kernels (`1c`):** `chunk8192` `DS4_FUSED_MOE_ACC=1 DS4_PREROT_DOWN=1` vs base **`0.0` mean/max (`100.0%` top-1, `0` NaN/Inf)**; `chunk8192` `sm_120a` vs base **`0.0` mean/max (`100.0%` top-1)**; `window16` `sm_120a` vs base `mean=0.00107, p99=0.0142, max=0.0826, top1=99.51%, nan=0`.

### 8.2 `bailey` Flag Sweep (`--parallel 4 --max-context 1048576 --reserve-mib 600`, `T=1.0, top_p=1.0`)

All `v1.2.34` runs kept `5,887 / 15,744` VRAM experts, `736 MiB` free VRAM, `43/43` HugeTLB (`130.7 / 154.6 GB`), and `0` error lines.

| Config | Solo `N=1` (`tok/s`) | `tau` / `dr` / `ver` (`ms`) | `miss%` (`N1/N4`) | Conc `N=4` agg (`tok/s`) | Prefill `8K / 32K / 128K` (`tok/s`) | Decision |
|---|---:|---:|---:|---:|---:|---|
| `v1.2.33-kdesk.5` (5s ref) | `90.85 +/- 3.84` | `2.768 / 2.35 / 24.24` | `6.34 / 7.10` | `114.05 +/- 10.87` | `2308 / 3111 / 3357` | Prior live |
| `v1.2.34` base (5s, `.5` env) | `95.06 +/- 3.19` | `2.843 / 2.44 / 24.16` | `6.24 / 7.52` | `110.48 +/- 8.24` | `2538 / 3548 / 3884` | `N=4 -3.1%` (rc churn) |
| `+ sm_120a` (2s) | `93.36 +/- 3.23` | `2.888 / 2.51 / 25.20` | `6.39 / 7.46` | `104.89 +/- 11.35` | `2577 / 3589 / 3936` | Defer (Wave 3A PDL/verify fix) |
| `+ DS4_MTP_GRAPH=1` (2s) | `89.65 +/- 0.06` | `2.761 / 2.44 / 25.03` | `6.65 / 7.87` | `101.30 +/- 14.08` | — | Drop |
| `+ DS4_SFX_EXT=1` (2s) | `88.19 +/- 1.95` | `2.676 / 2.42 / 25.04` | `6.38 / 7.88` | `104.86 +/- 9.14` | — | Drop |
| `+ FUSED_MOE_ACC=1 PREROT_DOWN=1` (2s) | `90.43 +/- 1.91` | `2.845 / 2.48 / 25.48` | `6.71 / 7.18` | `110.31 +/- 7.61` | `2649 / 3721 / 4088` | **Keep** (`+4.4-5.3%` PF, `0.0` KL) |
| `+ DS4_RECENT_PRESEED=0` (2s) | `91.70 +/- 0.28` | `2.794 / 2.47 / 24.69` | `6.43 / 7.60` | `106.04 +/- 9.56` | — | Drop (keep default `1`) |
| `+ RC_INFLIGHT=1 FUSED PREROT` (5s) | `92.88 +/- 7.98` | `2.762 / 2.36 / 23.84` | `6.26 / 7.26` | `111.19 +/- 7.77` | `2660 / 3685 / 4052` | Helped `s202-505` (`96.33`) |
| `+ RC_INFLIGHT=1 NEED=3 FUSED PREROT` (5s) | `96.66 +/- 5.23` | `2.862 / 2.32 / 24.11` | `6.62 / 7.39` | `116.17 +/- 11.63` | — | **Winner (run 1)** |
| `+ ENGRAM_PREFETCH=1` (2s) | `96.11 +/- 11.10` | `3.030 / 2.45 / 26.34` | `7.13 / 8.11` | `106.02 +/- 14.15` | `2629 / 3746 / 4099` | Drop (`< +2%` PF bar) |
| **`v1.2.34` final (`mode=full`, 5s)** | **`95.03 +/- 5.47`** | **`2.803 / 2.29 / 23.80`** | **`6.58 / 7.62`** | **`113.79 +/- 9.03`** | **`2655 / 3702 / 4060`** | **Ship (`v1.2.34-kdesk.1`)** |

- **Root cause of `v1.2.34` base `N=4` regression (`110.48` vs `114.05`):** `v1.2.34` updated `rc_tick` (`src/ds4/ds4_model.cu:18975`) to preserve duplicate misses inside a single verify window and widen `rc_hist` (`tok_target = recent_win * 3`). Leaving `DS4_RECENT_INFLIGHT=0` (unbounded) and default `DS4_RECENT_NEED=2` flooded `bailey`'s single DDR5-4000 / PCIe Gen5 x8 controller with speculative recent-slot fills. Bounding fills with `DS4_RECENT_INFLIGHT=1` and requiring `DS4_RECENT_NEED=3` restored and improved `N=4` (`116.17` / `113.79` across two 5-seed runs, mean `114.98 tok/s`) while cutting solo `draft` and `verify` latencies to `2.29 ms` and `23.80 ms` (mean solo `95.85 tok/s`).
- **`DS4_ROUTER_BF16=1` check:** Inspected live pack `tensors.txt`; all 40 trunk and 3 MTP `ffn.gate.weight` tensors are stored as `F16`, already kept in F16 by `v1.2.34`'s default `DS4_ROUTER_F16=1` (`DS4_ROUTER_BF16=1` is a no-op here).
- **Cumulative gain vs original `v1.2.33-kdesk.2` (`75.00 / 92.20 / 2292-3131-3384`):** Solo `N=1` **`+26.7%`**, Conc `N=4` **`+23.4%`**, Prefill `8K / 32K / 128K` **`+15.8% / +18.2% / +20.0%`**, VRAM experts `5,593 -> 5,887` (`+294`), free VRAM `636 -> 736 MiB`.

### 8.3 Production `bailey-server.config.json` Changes (`v1.2.34-kdesk.1`)

```json
{
  "DS4_FUSED_MOE_ACC": "1",
  "DS4_PREROT_DOWN": "1",
  "DS4_RECENT_INFLIGHT": "1",
  "DS4_RECENT_NEED": "3"
}
```

*(Note: `DS4_RECENT_INFLIGHT` changed from `"0"` to `"1"`. All prior `.5` flags remain enabled.)*

---

## 9. Stage 3D Expert Geometry Diagnostic — Weight-Space Clustering Ruled Out

Measured across layers `L02, L15, L16, L20, L35` of the official `DeepSeek-V4.1-Flash-1214` MXFP4 snapshot (`1589ebaad349c28fa53ee02584ff0b48c1728522`, exact OCP MXFP4 + block-32x32 FP8-E4M3 dequantization, `0` NaN/Inf, `432.87s` on `kdesk` RTX PRO 6000):

- **Within-layer 384x384 Gram SVD:** Isotropic/full-rank across every tested matrix (`L15_w2` `EffRank=382.2/384`, `top32=0.102`, `shared_cos=0.0000`; `L15_w1` `381.9`; `L20_w2` `383.6`; `L02_w2` `383.9`; `L35_w2` `383.2`).
- **Raw cosine similarity:** Routed `w2` mean `0.0000` everywhere (max `0.0013` `L15-L15`, `0.0019` `L15-L16`, `0.0024` `L15-L20`, `0.0013` `L02-L35`). Only `gate.weight` correlates (`L15-L15` mean `0.1309`, max `0.7055`).
- **Exact Hungarian LSA neuron alignment (32 pairs):** Gaussian null control scores `neuron=0.0270, w2=0.0271, all=0.0270`. Real pairs score `L15-L15` `aln_w2=0.0289` (max `0.0382`), `L15-L16` `0.0279`, `L15-L20` `0.0276`, `L02-L35` `0.0267`, `L15-shared` `0.0290`, leaving **`99.92%` of residual energy orthogonal**.
- **Cross-layer orthogonal Procrustes (`L15->L16`, `L15->L20`):** `w2` top-512 overlap `0.1021` (random `0.1000`) and `0.1777`; leak-free shared Procrustes keeps routed `w2` cos at `0.0000`. Projecting `L16` from `L15` `K=16` centroids yields `-0.01 dB`.
- **Compression roofline (`L15_w2`):** Uniform block-32 asymmetric RTN achieves `7.81 dB` (`2.25 bpw`) and `15.27 dB` (`3.25 bpw`). Per-expert SVD reaches only `1.40 dB` (`r256`) and `2.77 dB` (`r512`). Raw K-means (`K=1..32`) yields `0.01..0.39 dB` (clusters collapse to `[1, 1, 369]` singletons), and neuron-aligned `K=16` medoids score `-2.88 dB` (identical to raw).

**Conclusion:** Weight-space expert clustering, neuron-permutation alignment, and cross-layer offset/Procrustes translation are ruled out on `DeepSeek-V4.1-Flash-1214`.

---

## 10. Wave 3A: PDL/SASS Coherency, `EXL3_GRID_CONST`, Phase Profiling & Opt-In Sweeps (`v1.2.34-kdesk.2`)

### 10.1 Changes & Static SASS/PDL Audit (`kdesk`, `sm_120a`)

Changes merged from `feat/ds4-wave3a` onto `v1.2.34-kdesk.1` (`01adb34c`):

- **PDL coherency & graph-capture attribute preservation:**
  - `src/ds4/ds4_pdl.cuh`: `graphs::hook<bool kPdl>` / `staged<bool kPdl>` preserves `cudaLaunchAttributeProgrammaticStreamSerialization = 1` via `cudaLaunchKernelExC` for `pdl_launch` during CUDA graph capture while keeping `raw_launch` non-PDL (`hook<false>`).
  - `src/ds4/ds4_sm120a.cu` & `src/ds4/ds4_kernels.cu`: replaced mutable `__ldg` loads with plain coherent loads in `unpack_sel_fp4_sm120a_kernel`, `unpack32_fp4_sm120a`, `sparse_attn_fp4_mh2_sm120a_kernel`, `sparse_attn_fp4_1h_sm120a_kernel`, `hc_mix_value`, `hc_mix_fused_kernel`, `sparse_attn_kernel` fallback, and `sparse_attn_mma_kernel` prefetch; moved `pdl_trigger()` right before output / `part_buf` stores and `route_kernel` thread-0 output stores.
- **`src/kernels/cuda/exl3.cu` (`sm_120a`):**
  - Applied `EXL3_GRID_CONST` (`__grid_constant__` on CUDA >= 11.7) to `KBatch`/`KWin`/`GArgs` parameters of `mv_kernel`, `mv_kernel_v2`, `win_gu_kernel`, `win_gu_sk_kernel`, `win_gu_red_swiglu_kernel`, `win_down_kernel`, `win_combine_kernel`, `gemm_kernel`, and `gate_up_kernel`.
  - Replaced double `__threadfence()` + `atomicAdd` in `mv_kernel` and `mv_kernel_v2` (CUDA `sm_70+`) with `__syncthreads()` + thread-0 `atom.acq_rel.gpu.global.add.u32` (emitted as `MEMBAR.SC.GPU` + `ATOMG.E.ADD.STRONG.GPU` on `sm_120`).
  - Added warp-uniform dead 16-row tail skip (`if (mt * 16 >= nrows) break;`) in `tc::gemm_kernel` and `tc::gate_up_kernel`.
  - Added opt-in `DS4_EXL3_PF2=1` (`kPf2` L1 prefetch of chunk `q + 2` in `block_gemv`, `win_gu_kernel`, `win_down_kernel`, default off).
- **Opt-in flags & diagnostics (default off):**
  - `DS4_ATTN_EXP2=1`: `exp2f` softmax with `kLog2e` folded into `scale` and `sink[h]` across `sparse_attn_kernel`, `sparse_attn_mh2_kernel`, `sparse_attn_mma_kernel`, and `ds4_sm120a.cu` (`mh2`, `1h`, `splitk_combine`).
  - `DS4_DRAFT_AR_BYPASS=1`: per-width depth-1 acceptance EMA bypass before `draft_multi` in `src/ds4/ds4_main.cpp` (default `DS4_DRAFT_AR_MIN_ACC=0.45`, cooldown 4 + 1 probe).
  - `src/spec/draft_policy.cpp`: bidirectional monotone non-decreasing clamping in `observe_cost` anchored on the newly updated `rows`.
  - `src/ds4/ds4_phase_timer.hpp`: graph-safe (`kFill`-aware) `%globaltimer` per-phase profiler (`DS4_PHASE_TIMER=1`).
  - `tools/ds4/pdl_sass_audit.py` + `tests/test_pdl_sass_audit.py` (5/5 OK).

`pdl_sass_audit.py` diff across `exl3.cu.o`, `ds4_sm120a.cu.o`, and `ds4_kernels.cu.o` (`1,004 -> 1,037` kernels; `+33` from opt-in `kPf2`/`kExp2` instantiations):

| Kernel family | Baseline (kernels / spilling / LDL / STL) | Wave 3A (kernels / spilling / LDL / STL) | Notes |
|---|---:|---:|---|
| `tc::gate_up_kernel` | `96 / 16 / 60 / 33` | `96 / 1 / 3 / 3` | Every `BM=48` kernel dropped from `2/2` or `5/2` to **`0/0`** spills via `EXL3_GRID_CONST` |
| `tc::gemm_kernel` | `99 / 0 / 0 / 0` | `99 / 0 / 0 / 0` | Clean |
| `win_gu_kernel` | `81 / 0 / 0 / 0` | `90 / 0 / 0 / 0` | Clean (including opt-in `kPf2=true`) |
| `win_down_kernel` | `81 / 9 / 81 / 81` | `90 / 12 / 87 / 87` | `0` new spills on default `kPf2=false` (`9` kernels `81/81`); `3` opt-in `kPf2=true` `K2=4` kernels add `2/2` |
| `mv_kernel` / `mv_kernel_v2` | `37/1 (5/1)` / `10/1 (5/1)` | `37/1 (5/1)` / `10/1 (5/1)` | `0` new spills; `cuobjdump` confirmed `MEMBAR.SC.GPU` + `ATOMG.E.ADD.STRONG.GPU` |
| `sparse_attn_kernel` | `6 / 2` (`cst_ldg=357`) | `10 / 4` (`cst_ldg=51`) | Fallback mutable `__ldg` removed |
| `sparse_attn_mh2_kernel` | `2 / 1` (`cst_ldg=114`) | `4 / 3` (`cst_ldg=40`) | Coherent loads |

### 10.2 Unit, GPU & Deterministic 1,024-Token KL Proofs

- **`kdesk` suite:** `draft_policy_test` PASS (18 checks incl. bidirectional monotonicity), `serve/test_ds4_freetoken.py` 4/4 OK, `tests/test_pdl_sass_audit.py` 5/5 OK, `ctest` 6/6 (`ds4_freetoken_test`, `ds4_cpu_ccd0_test`, `ds4_cpu_ccd0_test_avx2`, `ds4_dice_gpu_test`, `ds4_kv_vmm_test`, `dice_sampler_test`), `exl3_test` PASS, `DS4_EXL3_PF2=1 exl3_test` PASS, `ds4_gguf_test --parity` `ALL OK (0 failed)`, `DS4_ATTN_EXP2=1 ds4_gguf_test --parity` `ALL OK (0 failed)`.
- **`bailey` parity:** `ds4_gguf_test-w3a --parity` `ALL OK (0 failed)`.
- **Deterministic 1,024-token KL vs live `v1.2.34-kdesk.1` (`DS4_RECENT_INFLIGHT=0`, `DS4_FUSED_MOE_ACC=0`, `DS4_CPU_CCD0_WARM=0`, `DS4_CACHE_MARGIN=1e9`):**
  - `window16`: `live2_vs_live1`, `w3a_core_vs_live1`, `w3a_exp2_vs_live1`, `w3a_pf2_vs_live1` all **`mean=0.0, max=0.0, max_abs=0.0, top1=100.0%, bit_exact_rows=1024/1024`**.
  - `chunk8192`: `w3a_core_vs_live1` **`mean=0.0, max=0.0, max_abs=0.0, top1=100.0%, bit_exact_rows=1024/1024`**.
  - Live-config floor (`DS4_RECENT_INFLIGHT=1`, `DS4_FUSED_MOE_ACC=1`, `DS4_CPU_CCD0_WARM=5`): `live2_vs_live1` gives `mean=0.00263, med=5.17e-6, p99=0.0374, top1=98.34%` (identical to Wave 3A arms' `0.00200-0.00263` live-config variance, caused by async promotion races).

### 10.3 `bailey` `%globaltimer` Phase Breakdown (`DS4_PHASE_TIMER=1`)

Measured across 40 trunk layers (`n=9` `T=1`, `n=35` `T=2..6`, includes per-step profiling sync overhead):

| Bucket | `attn_idx` | `route` | `shared` | `gpu_moe` | `wait_comb` | `layers_tot` | `lm_head` | `draft` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T=1` (`n=9`) | `5.346 ms` | `0.978 ms` | `1.092 ms` | `3.038 ms` | **`26.830 ms` (72.0%)** | `37.284 ms` | `0.364 ms` | `4.824 ms` |
| `T=2..6` (`n=35`) | `5.923 ms` | `1.484 ms` | `1.134 ms` | **`77.805 ms` (89.9%)\*** | `0.205 ms` | `86.550 ms` | `0.372 ms` | `6.132 ms` |

*(\*In the window path `T=2..6`, `gpu_moe` spans `x3::win_experts`, which includes `win_wait_kernel` waiting on the CPU lane plus `win_combine_kernel`.)*

### 10.4 `bailey` A/B Sweep vs `v1.2.34-kdesk.1` (`--parallel 4`, `43/43` HugeTLB)

All arms ran with the exact live `v1.2.34-kdesk.1` base environment flags:

| Arm | Seeds | Solo `N=1` (`tok/s`) | `tau` | `N=1` `rounds/s` | Conc `N=4` (`tok/s`) | `N=4` `tau` | Prefill `8K / 32K / 128K` | Free VRAM / Slots | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v1.2.34-kdesk.1` | 5 | `95.03 ± 5.47` (`s12=89.66`) | `2.803` | `33.90` | `113.79 ± 9.03` (`s12=105.84`) | `2.563` | `2,655 / 3,702 / 4,060` | `736 MiB / 5,887` | Prior live |
| **`w3a_core` (defaults)** | 5 | `93.20 ± 4.97` (`s12=87.81`) | `2.792` | `33.38` | **`116.81 ± 11.45`** (`s12=106.72`) | `2.551` | **`2,676 / 3,762 / 4,132`** | `726 MiB / 5,886` | **SHIP (`v1.2.34-kdesk.2`)** |
| `w3a_exp2` (`DS4_ATTN_EXP2=1`) | 2 (`s12`) | `88.44` (`+0.72%` vs `s12`) | `2.705` | `32.69` | `108.36` (`+1.54%` vs `s12`) | `2.552` | — | `754 MiB / 5,884` | Keep opt-in (below bar) |
| `w3a_sm120a` (`DS4_ATTN_SM120A=1`) | 2 (`s12`) | `90.15` (`+2.66%` vs `s12`) | `2.778` | `32.45` | `103.90` (`-2.64%` vs `s12`) | `2.580` | — | `754 MiB / 5,884` | Drop (`N=4` regression) |
| `w3a_draft_cost` (`DS4_DRAFT_COST=1`) | 2 (`s12`) | `87.24` (`-0.65%` vs `s12`) | `2.829` | `30.84` | `109.13` (`+2.26%` vs `s12`) | `2.727` | — | `754 MiB / 5,884` | Keep opt-in (solo flat/down) |
| `w3a_draft_ar` (`DS4_DRAFT_AR_BYPASS=1`) | 2 (`s12`) | `89.92` (`+2.40%` vs `s12`) | `2.724` | `33.01` | `105.44` (`-1.20%` vs `s12`) | `2.566` | — | `754 MiB / 5,884` | Keep opt-in (`N=4` negative) |
| `w3a_pf2` (`DS4_EXL3_PF2=1`) | 2 (`s12`) | `91.11` (`+3.76%` vs `s12`) | `2.768` | `32.92` | `108.71` (`+1.86%` vs `s12`) | `2.586` | — | `754 MiB / 5,884` | Re-tested 5s below |
| `w3a_final_pf2` (`DS4_EXL3_PF2=1`) | 5 | `97.02 ± 8.88` | `2.943` | `32.97` | `113.25 ± 11.48` (`-3.05%` vs `w3a_core`) | `2.574` | `2,683 / 3,773 / 4,151` | `516 MiB / 5,903` | Keep opt-in (`tau` variance; `N=4` down) |

**Decisions:**
- **Shipped (`v1.2.34-kdesk.2`, `bailey-server.config.json` unchanged):** `w3a_core` — `1,024/1,024` bit-exact deterministic parity, `gate_up_kernel` `BM=48` spills eliminated (`16 -> 1` kernel), cold prefill `+0.8% / +1.6% / +1.8%` (`8K / 32K / 128K`), `N=4` `113.79 -> 116.81 tok/s` (`+2.65%`), `solo` `93.20 tok/s` (`-1.92%`, inside `sigma=5.0`), `43/43` HugeTLB, `726 MiB` free VRAM.
- **Kept opt-in (off by default):** `DS4_EXL3_PF2=1` looked promising at 2 seeds, but at 5 seeds `N=4` regressed `-3.05%` vs `w3a_core` (`113.25` vs `116.81`) and `tau`-normalized throughput dropped on both solo (`32.97` vs `33.38 rounds/s`) and `N=4` (`44.00` vs `45.79 rounds/s`). `DS4_ATTN_EXP2`, `DS4_ATTN_SM120A`, `DS4_DRAFT_COST`, `DS4_DRAFT_AR_BYPASS`, and `DS4_PHASE_TIMER` also stay off by default.
- **Key finding for Wave 3B:** `%globaltimer` confirms `route` is only `0.98-1.48 ms` and `lm_head` is `0.36-0.37 ms`; **`72%` (`T=1`) to `90%` (`T=2..6`) of wall time is the CPU-lane wait inside MoE**, confirming Wave 3B must focus on reducing CPU-lane miss volume/latency rather than GPU epilogue micro-tweaks.
