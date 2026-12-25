# DeepSeek-V4.1-Flash-1214 Hybrid FP8 Dense + Lossless MXFP4-P2

Dormant runtime and packer support for loading official bit-exact `F8_E4M3` / `BF16` dense weights alongside uniform lossless palette-compressed `MXFP4-P2` VRAM experts (`18.15 MB/expert`) and `2.9 bpw` EXL3 RAM experts on single-GPU systems.

All new paths are **completely inert** on standard EXL3, GGUF, and FITQ packs.

## Formats and Formats Tags

- `gg::kFmtFP8 = 6` (`src/ds4/ds4_gguf.cuh`): native 32x32 block-scaled `F8_E4M3` weights with `F8_E8M0` scales (`2^(e-127)`).
- `gg::kFmtMXFP4P2 = 7` (`src/ds4/ds4_gguf.cuh`): lossless 2-bit `E8M0` palette plus sorted `uint32_t` escape table over split-half `E2M1` nibbles (`18,154,240 B` uniform expert blob for DS4.1-1214). Note `fitq::kFmtFITQ = 5`.
- `tools/ds4/pack_hybrid.py`:
  - `--export-official`: exports official `dense-official.safetensors` (`8.52 GB`, 1,813 tensors, includes `engram.wkv` in FP8 and `head.weight` in BF16) plus `mxfp4p2-L00..L39.bin` (`278.85 GB`, global max 43,120 escapes at `L39 e7`, verified byte-for-byte against official checkpoint).
  - `--assemble-hybrid`: overlays official dense + `MXFP4P2` layer sidecars onto an existing EXL3 pack while preserving `mtp.*`, `head.*` (EXL3 K6 alongside official BF16), `embed`, `vision`, `aligner`, `engram.embed.*`, and routed EXL3 experts. Rewrites `model_dir` in `ds4.txt`.

## Runtime Environment Toggles

| Variable | Effect |
|---|---|
| `DS4_HYBRID_MXP2_LAYERS` | Layer selector for `MXFP4-P2` VRAM experts: unset/`all` (all layers), `""`/`none` (FP8 dense only), or comma/range list such as `20-23` or `18-25` or `0-3,36-39`. |
| `DS4_HYBRID_EXL3_HEAD` | When `1`, keeps `head.weight` in `EXL3 K6` (`496 MB`) instead of official `BF16` (`1,324 MB`), saving `827 MB` VRAM and HBM bandwidth per token. |
| `DS4_HYBRID_FORCE_ALL_MXP2` | When `1`, routes chunked prompt prefills through `MXFP4-P2` on GPU for all experts (used to dump lossless teacher logits without a CPU-lane `MXFP4-P2` kernel). |
| `DS4_HYBRID_FORCE_EXL3_EXPERTS` | When `1`, disables `MXFP4-P2` VRAM experts while keeping official FP8/BF16 dense weights (Option 1 ablation). |

## Measured Results on `bailey`

Hardware: 1x RTX PRO 6000 Blackwell Max-Q (96 GB), Ryzen 9 7950X3D, 192 GiB RAM (`144 GiB` / `154.6 GB` `2 MiB` HugeTLB cap). Base pack: `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-mtp20` (`L00-17,26-39` at `3.0 bpw`, `L18-25` at `2.5 bpw`, dense at `5.0 bpw`, `head` at `6.0 bpw`).

### KL and Tail Divergence vs 100% Lossless Official Weights

Measured via `maya-ds4 --dump-logits --window 1024 --prefill-chunk 2048` (`T=1024`, `V=129280`, `DS4_YOCO_CONE=0`, `CPU lane 0`, `43/43` HugeTLB parts).

#### Full Option 2 Run (`PPL_ref = 3.5597`)

| Config | VRAM Experts | Mean KL | Median | P95 | Max | Rev KL | Top-1 | Top-5 | Cos Sim | PPL (`dNLL`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live_exl3` (2.9 bpw) | `6,227` | `0.03036` | `0.00705` | `0.10188` | `3.88050` | `0.03191` | `93.46%` | `87.58%` | `0.986605` | `3.5744` (`+0.00412`) |
| `opt1_dense_fp8` (FP8 dense + BF16 head) | `5,996` | `0.02699` | `0.00670` | `0.09077` | `1.34767` | `0.02815` | `93.65%` | `88.32%` | `0.987141` | `3.6402` (`+0.02237`) |
| `opt2_hybrid` (all 40L MXFP4-P2 + BF16 head) | `4,096` | `0.02233` | `0.00443` | `0.06634` | `3.02532` | `0.02315` | `94.04%` | `89.94%` | `0.990514` | `3.5949` (`+0.00984`) |

#### Selective Layer and Head Ablation (`PPL_ref = 3.5632`)

| Config | VRAM Experts | Mean KL | Median | P95 | P99 | P99.9 | Max | Top-1 | Top-5 | PPL (`dNLL`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live_exl3` (2.9 bpw) | `6,227` | `0.03133` | `0.00687` | `0.10588` | `0.26667` | `0.76070` | `3.98388` | `92.87%` | `87.75%` | `3.6035` (`+0.01126`) |
| `opt1_bf16_head` (FP8 dense + BF16 head) | `5,996` | `0.02935` | `0.00676` | `0.10190` | `0.29197` | `0.53047` | `2.22530` | `93.65%` | `88.30%` | `3.6382` (`+0.02084`) |
| `opt1_k6_head` (FP8 dense + EXL3 K6 head) | `6,064` | `0.02876` | `0.00685` | `0.09689` | `0.27610` | `0.78208` | `2.41272` | `93.26%` | `88.20%` | `3.6333` (`+0.01949`) |
| `opt2_mid4_k6` (`L20-23` + K6 head) | `5,802` | `0.02579` | `0.00618` | `0.09663` | `0.26750` | `0.58798` | `1.53430` | `94.04%` | `88.50%` | `3.6155` (`+0.01459`) |
| `opt2_mid8_k6` (`L18-25` + K6 head) | `5,514` | `0.02574` | `0.00573` | `0.08624` | `0.24760` | `0.55659` | `2.30743` | `93.75%` | `88.91%` | `3.6418` (`+0.02183`) |
| `opt2_edge8_k6` (`L0-3,36-39` + K6 head) | `5,704` | `0.03011` | `0.00729` | `0.10262` | `0.29143` | `1.00696` | `2.18510` | `93.07%` | `88.28%` | `3.5864` (`+0.00651`) |

### Throughput Sweep (`serve/server.py`, `43/43` HugeTLB on every run)

#### Selective Sweep (`~8.6-9.0K` and `~34.3-36.0K` prefills, default `DS4_RECENT=32`)

| Config | `P` | Host EXL3 HugeTLB | Solo Decode | Prefill `~9K` | Prefill `~35K` | Agg (`N=P`) | Sum Stream |
|---|---:|---:|---:|---:|---:|---:|---:|
| `live_exl3` | 1 | `127.4 GB (43/43)` | `74.00` | `1,882.68` | `3,042.60` | - | - |
| `live_exl3` | 4 | `130.7 GB (43/43)` | `69.97` | `1,871.08` | `2,991.46` | `120.42` | `137.31` |
| `opt1_k6_head` | 1 | `129.2 GB (43/43)` | `65.22` | `1,907.05` | `3,014.30` | - | - |
| `opt1_k6_head` | 4 | `132.5 GB (43/43)` | `63.16` | `1,864.47` | `2,990.48` | `92.67` | `105.22` |
| `opt1_bf16_head` | 4 | `133.3 GB (43/43)` | `60.17` | `1,880.29` | `2,984.99` | `84.52` | `95.03` |
| `opt2_mid4_k6` | 1 | `132.4 GB (43/43)` | `57.00` | `1,905.47` | `3,027.78` | - | - |
| `opt2_mid4_k6` | 2 | `133.3 GB (43/43)` | `58.89` | `1,887.88` | `3,031.67` | `61.15` | `66.13` |
| `opt2_mid4_k6` | 3 | `134.3 GB (43/43)` | `56.86` | `1,872.87` | `3,019.08` | `70.83` | `79.31` |
| `opt2_mid4_k6` | 4 | `135.2 GB (43/43)` | `55.48` | `1,867.67` | `2,998.26` | `73.09` | `82.81` |
| `opt2_mid8_k6` | 1 | `135.8 GB (43/43)` | `50.20` | `1,841.48` | `2,961.99` | - | - |
| `opt2_mid8_k6` | 2 | `136.6 GB (43/43)` | `51.41` | `1,845.96` | `2,953.02` | `57.10` | `60.46` |
| `opt2_mid8_k6` | 3 | `137.5 GB (43/43)` | `45.95` | `1,805.06` | `2,932.22` | `52.45` | `58.37` |
| `opt2_mid8_k6` | 4 | `138.4 GB (43/43)` | `47.36` | `1,797.65` | `2,933.75` | `60.00` | `66.50` |

#### Full Option 2 Reference (`~24.8K` and `~99.3K` prefills, `DS4_RECENT=16` / `8`)

| Config | `P` | Host EXL3 HugeTLB | Solo Decode | Prefill `~24.8K` | Prefill `~99.3K` | Agg (`N=P`) |
|---|---:|---:|---:|---:|---:|---:|
| `live_exl3` | 1 | `~127 GB (43/43)` | `76.28` | `2,816.74` | `3,356.23` | - |
| `live_exl3` | 4 | `130.4 GB (43/43)` | `73.56` | `2,770.20` | `3,311.78` | `115.63` |
| `opt2_r16` (40L, `R=16`) | 1 | `147.0 GB (43/43)` | `28.36` | `1,975.38` | `2,880.16` | - |
| `opt2_r16` (40L, `R=16`) | 4 | `149.3 GB (43/43)` | `26.86` | `2,021.32` | `2,801.10` | `26.58` |
| `opt2_r8` (40L, `R=8`) | 4 | `145.2 GB (43/43)` | `29.14` | `1,979.81` | `2,784.46` | `29.48` |

## Key Findings and Lessons

1. **CPU-lane cliff drives decode loss.** On `bailey`, each `MXFP4-P2` expert uses `18.15 MB` vs `13.32 MB` for `2.9 bpw` EXL3. Replacing all 40 layers drops VRAM residency from `5,594` to `4,439` (`R=8`) / `4,117` (`R=16`), more than doubling CPU-lane misses (`16.4% -> 36.2%`, `12.37 -> 30.40 ms/tok` on 16 cores) and flattening concurrent scaling (`23.5 -> 25.5 -> 26.6 tok/s`).
2. **Target `2.5 bpw` middle layers (`L18-25`), not edges (`L0-3,36-39`).** `opt2_mid4_k6` (`L20-23`) captures essentially all of `opt2_mid8_k6`'s mean KL gain (`-17.7%` vs `live_exl3`, max KL `1.53` vs `3.98`, top-1 `+1.17 pp`) while staying at `55.5` solo / `73.1` agg `N=4` (`~2.1x-2.75x` faster than full Option 2) and matching `live_exl3` prefill (`2,998` vs `2,991 tok/s` at `~35K`). Edge layers (`L0-3,36-39`) barely moved KL (`-3.9%`).
3. **Keep `head.weight` at `EXL3 K6`.** Keeping `head.weight` in `6.0 bpw` EXL3 instead of official `BF16` saves `827 MB` VRAM and HBM read per decode token (`+3.0 tok/s` solo, `+8.15 tok/s` agg `N=4`) while slightly improving mean KL (`0.02876` vs `0.02935`).
4. **Next lever if revisiting:** `w2`-only (`down_proj`) selective `MXFP4-P2` on `L18-25` + `EXL3 K6` head costs `+1.61 MB/expert` instead of `+4.83 MB/expert` (3x the lossless coverage per GB of VRAM), or adopting a calibrated mixed-width trellis quant (`EXLR8 cal2x` / `TrellisMX`) that compresses cold experts to `K2/K2.5` to fund higher precision on sensitive experts without losing VRAM slots.
