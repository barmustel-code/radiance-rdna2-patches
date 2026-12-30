# RDNA2 (`gfx1030`) Single-GPU Patches for Radiance (`Qwen4-35B-A3B IQ4R-V4`)

**Author:** BarMustel ([@barmustel-code](https://github.com/barmustel-code))

> **Notice:** Experimental patches, tested on one RX 6900 XT. Not affiliated with or endorsed by the Radiance project. Developed with AI assistance.
>
> On held-out prompts against a clean [`eff4f5a`](https://github.com/opengfx1030/radiance/commit/eff4f5a) build, the `01+02+04+05+08` stack gained about 5% at `temp=1.0`. Cold-boot greedy gained about 30%, on a slightly different output trajectory.
>
> **Warning:** The benchmark scripts in `configs/` stop running `radiance` processes (`pkill` / process termination), and `configs/tune-os.sh` modifies Linux system settings (memlock limits, swappiness, CPU energy preference, and AMD GPU power profile) using `sudo` — review all scripts before running them.

With matched draft settings, patches 01, 02, 04, 05 and 08 decoded **14.3% faster** in greedy (`169.6 → 193.9 t/s` on clean rounds across 2 prompts; **+18.5%** across all 4 rounds including a noisy baseline round-3 outlier, `163.7 → 194.0 t/s` — note that arms including Patch 05 follow a slightly different greedy phrasing trajectory from baseline starting at tokens 37/42, whereas Patch 08's **+5.9%** over `01–05` runs an identical trajectory on the tested prompts) and **9.7% faster** at `temp=1.0` (`159.2 → 174.6 t/s` clean rounds across 4 prompts; **+12.0%** median, **+16.4%** all-round mean `150.8 → 175.5 t/s`; `FUSE256` alone scored `175.8 t/s` at `temp=1.0` vs `190.8 t/s` greedy) on short coding prompts (`benchmarks/exp5_hcf_fuse256_norm_split.json`, produced directly by `configs/run_exp5_ab.py`). Baseline is the same build with all patch switches off; patched arms use a persisted heat cache. Three of the four `exp5` prompts overlap the heat-cache seeding prompts; the fourth prompt (C++20 SPSC ring buffer) was unseen by the heat cache and gained **+6.4% at `temp=1.0`** (`+11.8%` with `FUSE256`) on first sight, and **+13.6% greedy** (`151.3 → 171.9 t/s` clean; `+16.6%` all 4 rounds) when run later in the same boot after `temp=1.0`.

Standalone, opt-in patches against [`opengfx1030/radiance`](https://github.com/opengfx1030/radiance) ([`eff4f5a`](https://github.com/opengfx1030/radiance/commit/eff4f5a)) for **Qwen4-35B-A3B (`IQ4R-V4` + DFlash2 + Vision, `256K` configured context, zero disk weight tiering)** on a **16 GiB RX 6900 XT**, with matched-config A/B logs (`exp3`, `exp5`, `exp6`), a **genuine clean-tree `eff4f5a` A/B + zero-contamination held-out prompt test (`exp8`)**, a per-patch parity & divergence audit (`exp7`), a 2×2 factorial + LOO ablation (`exp1`), **raw `gfx1030` ISA disassembly (`benchmarks/isa_patch02_gfx1030_objdump.txt`)**, **raw `rocprofv3` kernel timing summaries (`benchmarks/rocprofv3_kernel_summaries.txt`)**, a 7,500-draw sampling consistency test (`2 arms × 1,500` on `story_cont` + `3 arms × 1,500` on `color_list`, `exp2`), a 364-problem capability check (`exp4`), the exact configs and scripts (`configs/qwen4-256k-vision.yaml`, `configs/qwen4-256k-vision-bench-10g.yaml`, `configs/run_ablation.py`, `configs/run_exp3_ab.py`, `configs/run_exp5_ab.py`, `configs/run_exp6_longctx_ab.py`, `configs/run_exp8_clean_tree_ab.py`, `configs/verify_parity.py`), and raw JSON logs.

## Headline Numbers — Full Stack Including Patch 08 (`benchmarks/exp5_hcf_fuse256_norm_split.json`, 4 Interleaved Rounds, 16 Boots)

Produced directly by `configs/run_exp5_ab.py` using `configs/qwen4-256k-vision-bench-10g.yaml` (`host-pool-mib: 10240`, `checkpoint-slots: 4`) across 4 interleaved rounds on **4 short coding prompts** (all arms run the same compiled binary and share identical upstream `adaptive` draft config: `window: fixed / traversal / depth: adaptive [min: 2, stop: 0.50]`, `RING_SCALE=1.0`, `q_temp=0.60`, Patch 03 OFF, steady `6,147–6,178` VRAM slots; `UPSTREAM_ADAPT` has all patch switches off):

| Arm (all share upstream `adaptive` config) | `temp=1.0` Mean | `temp=1.0` Median | `temp=1.0` Agg | `temp=0.0` Greedy (Det.) | Swaps | Slots |
|---|---:|---:|---:|---:|---:|---:|
| `UPSTREAM_ADAPT` (same build, patch switches off)* | 150.8 *(clean 159.2)* | 157.5 | 148.0 | 163.7 *(clean 169.6)* | 5,684 | 6,147 |
| `STACK_01_05` (`P01+02+04+05`) | 169.4 (+12.3%) | 171.4 (+8.8%) | 168.3 (+13.7%) | 183.1 (+11.9% / clean +8.0%) | 4,817 | 6,177 |
| `STACK_01_05_08_FUSE` (`+ P08 FUSE256=1`) | **175.8 (▲ +16.6%)** | **176.8 (▲ +12.3%)** | **174.5 (▲ +17.9%)** | **190.8 (▲ +16.6% / clean +12.5%)** | **4,764 (▼ -16.2%)** | 6,178 |
| **`STACK_01_05_08_FULL`** (`+ P08 FUSE256 + NORM_SPLIT`, recommended) | **175.5 (▲ +16.4% / clean +9.7%)** | **176.4 (▲ +12.0%)** | **173.1 (▲ +17.0%)** | **194.0 (▲ +18.5% / clean +14.3%)** | 4,812 (▼ -15.3%) | 6,178 |
| *4th prompt (`ringbuf`: unseen by heat cache on `temp=1.0`; greedy ran after `temp=1.0` in same boot)* | *155.0 →* **164.9 (+6.4%)** | — | — | *147.7 →* **172.3 (▲ +16.6% / clean +13.6%)** | — | — |

*\*Outlier disclosure: `UPSTREAM_ADAPT` round 3 hit a swap/page-fault dip (`125.8 t/s` `temp=1.0`, `145.8 t/s` greedy). Clean rounds 1, 2, 4 give `+14.3%` greedy (`169.6 → 193.9 t/s`) and `+9.7%` `temp=1.0` (`159.2 → 174.6 t/s`). None of the patched arms had an outlier (`STACK_01_05_08_FULL` greedy stayed within `193.47–194.34 t/s` across all 4 rounds = `±0.4 t/s`).*

- **Patch 08 (`08-rdna2-hcf-fuse256-and-norm-split.patch`) incremental gain over `STACK_01_05` (`P01+02+04+05`, zero outliers on all 4 rounds):**
  - **`FUSE256` alone (`RADIANCE_R2D_HCF_FUSE256=1`):** **`+4.2%`** greedy (`183.1 → 190.8 t/s`) and **`+3.8%`** `temp=1.0` (`169.4 → 175.8 t/s`). Replaces the 16-block 48-KiB-LDS `hcf_upmix_kernel` (which left 24/40 WGPs idle) with a fused 128-block (1,024-wave, 2.5–5 KiB LDS) `hcf_up_mix_quant_dec1_256_kernel` reading `Nf` directly; `rocprofv3` drops `31.02 → 16.82 µs/call` (**`-45.8%`**).
  - **`FUSE256 + NORM_SPLIT` (`+ RADIANCE_R2D_HCF_NORM_SPLIT=1`):** **`+5.9%`** greedy (`183.1 → 194.0 t/s`, unseen ring buffer `+6.0%`: `162.6 → 172.3 t/s`) and **`+3.6%`** `temp=1.0` (`169.4 → 175.5 t/s`, winning 4/4 rounds over `STACK_01_05`). Splits `hcf_normdec_kernel` from `rows × 1024` threads (`4–8` blocks) to `rows × 4` blocks × `256` threads (`16–32` blocks, `HN_CH=1`, single LDS barrier), reducing `inj` wave partials in exact `(cs=0..3, wv=0..7)` order inside `hcf_down_dec1_kernel`; `rocprofv3` drops `15.36 → 13.52 µs/call` (**`-12.0%`**).
  - **Greedy output divergence & parity audit (`configs/verify_parity.py` → `benchmarks/exp7_parity_and_divergence_audit.json`, 600 tokens across Dijkstra + ring buffer):**
    - Notice in `exp5` that `UPSTREAM_ADAPT` matched its round-1 greedy text `4/4` while `STACK_01_05` and `+ Patch 08` showed `exact: false` (`0/4`) against `UPSTREAM_ADAPT`.
    - Single-patch isolation in `exp7` shows **Patches 01, 02, 04, and 08 (`FUSE256 + NORM_SPLIT`) are each identical to `UPSTREAM_ADAPT` on the tested prompts (`max_d_lp = 0.000000`, `600/600` identical tokens)**, and Patch 08 (`FUSE256` and `FUSE256 + NORM_SPLIT`) is likewise **identical on the tested prompts (`0.000000`) against `STACK_01_05`** — making Patch 08's **+5.9% greedy** gain over `STACK_01_05` a like-for-like comparison.
    - **Patch 05 (`RADIANCE_R2D_MOE_IQR_TILE=1`) alone** causes the `exp5` greedy text divergence (first split at token 37 on `dijkstra`: `' with'` vs `'.'`; token 42 on `ringbuf`: `' Power'` vs `' Separate'`, `max_d_lp = 0.088–0.098` at the tie-break). Switching `moe_iqr_kernel` from `KW=2/RTB=1` to upstream's `KW=1/RTB=4` single-pass tile path changes FP32 K-accumulation order and passes **57/57 `r2d_selftest --case moe_gemm_iqr`** FP64 oracle tests, consistent with accumulation-order drift. Greedy `exp5` speeds for arms including Patch 05 should not be read as executing an identical token trajectory to `UPSTREAM_ADAPT`.

## Clean-Tree `eff4f5a` Verification & Strictly Held-Out Prompts (`benchmarks/exp8_clean_tree_baseline_ab.json`, 3 Interleaved Rounds, 12 Boots)

To directly test against a **genuine unpatched clean-tree `eff4f5a` binary** (built from a detached `git worktree` at `eff4f5a`), isolate **Patch 08 standalone** as the #1 upstream PR candidate, eliminate prompt-order contamination, and verify Patch 04's hardened **`# radiance-heat-v2`** fingerprint validation, `configs/run_exp8_clean_tree_ab.py` ran 3 interleaved rounds across 4 arms (`configs/qwen4-256k-vision-bench-10g.yaml`). Each boot executes in strict non-overlapping order: (1) math warmup, (2) **2 genuinely held-out greedy prompts** (Rust red-black tree + C++20 Merkle tree — never in heat seeding, never in `temp=1.0`, with logprobs compared directly against `CLEAN_TREE_EFF4F5A`), (3) **2 genuinely held-out `temp=1.0` prompts** (SPSC ring buffer + Python B-tree — never in heat seeding or greedy), and (4) 2 domain-matched `temp=1.0` prompts (`dijkstra`, `lru`, reported separately):

| Arm (all share upstream `adaptive` config) | Binary | Held-Out Greedy Mean / Med (`T0_HO`) | Held-Out `temp=1.0` Mean / Med (`T1_HO`) | Domain `temp=1.0` Mean | Parity vs Clean Tree (`max_d_lp`) | Swaps | Slots |
|---|---|---:|---:|---:|---:|---:|---:|
| `CLEAN_TREE_EFF4F5A` *(unpatched upstream)*\* | clean `eff4f5a` | 106.65 *(r1–r2 117.37)* / **114.55** | 150.45 *(r1–r2 165.67)* / **164.66** | 194.68 | ref (`0.000000`) | 6,770 | 6,086 |
| `PATCHED_SWITCHES_OFF` *(all env switches off)* | patched | 119.00 / **118.10** | 153.27 / **158.91** | 188.31 | **exact (`0.000000`)** | 6,682 | 6,161 |
| **`PATCH08_ONLY`** *(standalone `FUSE256 + NORM_SPLIT`)* | patched | **123.66 / 123.47 (▲ +7.8% med)** | **178.21 / 188.37** | 179.25 | **exact (`0.000000`)** | 6,586 | 6,162 |
| **`PATCHED_STACK_01_08`** *(`P01+02+04+05+08` + `heat-v2`)* | patched | **152.84 / 152.98 (▲ +28–30%)**† | **175.42 / 173.37 (▲ +5–9%)** | **195.93** | diverges† (`0.339828`) | **3,082 (▼ -54.5%)** | 6,225 |

*\*Outlier disclosure: `CLEAN_TREE_EFF4F5A` round 3 booted with fewer free VRAM slots (`5,928` vs `6,082–6,249`) and dipped on cold turns (`85.21` `T0_HO` / `120.02` `T1_HO`). Reporting medians (`114.55` / `164.66`) and clean rounds 1–2 (`117.37` / `165.67`) avoids inflating gains from that boot.*
*†Trajectory note: `PATCHED_SWITCHES_OFF` and `PATCH08_ONLY` matched `CLEAN_TREE_EFF4F5A` byte-for-byte in tokens and logprobs (`max_d_lp = 0.000000`) across all 3/3 rounds. `PATCHED_STACK_01_08` includes Patch 05, so its greedy trajectory diverges from clean-tree (as isolated in `exp7`); its large cold-boot first-sight `T0_HO` gain (`118.10 → 152.98`, `+29.5%` median; `+30.2%` vs clean-tree r1–r2) combines Patches 01+02+05+08 with `radiance-heat-v2` eliminating cold-start swap thrash (`6,770 → 3,082` swaps, `-54.5%`).*

- **Key clean-tree findings from `exp8`:**
  - **Zero default regression:** `PATCHED_SWITCHES_OFF` matches clean-tree `eff4f5a` identically (`max_d_lp = 0.000000`, `3/3` rounds) with no throughput loss (`T0_HO` median `118.10` vs `114.55 t/s`, r1–r2 `119.00` vs `117.37 t/s`).
  - **Standalone Patch 08 vs clean-tree `eff4f5a` (#1 upstream PR):** Identical tokens & logprobs (`max_d_lp = 0.000000`, `3/3` rounds), **`+7.8%` median** (`+5.4%` vs clean-tree r1–r2, `+3.9%` mean / `+4.5%` median vs `PATCHED_SWITCHES_OFF`, winning 3/3 rounds, clustered `122.00–125.50 t/s`) on genuinely held-out greedy prompts with zero heat cache and zero other patches enabled.
  - **Patch 04 `radiance-heat-v2` negative control:** Verified `# radiance-heat-v2 layers=131 experts=10216 fp=cdb2c36b5189d6e4 per_layer_fp=a827a045e8ea75e6` (`9,007` entries) loads cleanly and rejects a 1-bit mutated `fp` (`mutated_fp_rejected: true`).

## Optional Long-Context QSA Decode Companion — Patch 09 (`benchmarks/exp6_qsa_longctx_decode.json`, Interleaved AB/BA)

Above `2,048` tokens (`qsa_exact_to`), Qwen4-35B-A3B switches its 10 full-attention layers to QSA sparse decode. Patch 09 (`09-rdna2-qsa-longctx-decode.patch`, **disabled by default in `configs/run.sh`**) targets three RDNA2 bottlenecks in that regime (zero impact under `2K` context):
1. **Native `GQA=8, q_len=1` `v_dot2c_f32_f16` (`fdot2`) split-KV decode + chaining (`RADIANCE_R2D_GQA8_FDOT2_DECODE=1`):** Upstream enabled `fdot2` split-KV decode only for `GQA=4/6` and left `attn_decode_ghq_h256_gqa8_bs4_i6r` unchained. Adding an 8-wave (`1` wave/Q-head, `1` row/wave) `fdot2` kernel cuts QSA decode attention in half in `rocprofv3` (**`79.36 → 38.74 µs/call`**, `-51.2%` / `2.05×`), plus removes two `~11 µs` AQL barrier gaps per layer (`~-0.60 ms/step`). Passes all `r2d_selftest` FP64 numeric oracle and byte-identity checks (`attn_decode_h256_gqa8_bs4_i6r` and `attn_decode_ghq_h256_gqa8_bs4_i6r`).
2. **Unlock `qsa_score_mx_kernel` for DFlash2 decode (`RADIANCE_R2D_QSA_SCORE_MX=1`):** Upstream gated the `fdot2` matrix scorer behind `M >= 16`. Unlocking it for `M >= 5, nb >= 8192` (`32K+`) and `M >= 3, nb >= 16384` (`64K+`) yields (`r2d_selftest --perfqsa`, `rel_l2 = 3.96e-8`, `0 -inf mismatches`): **`36.99 → 24.46 µs`** (`1.51×`) at `64K`, **`65.88 → 30.37 µs`** (`2.17×`) at `128K`, and **`98.54 → 36.64 µs`** (**`2.69×`**, `349 GB/s`) at `200K`.
3. **Chain `qsa_local_kernel` + `qsa_merge_kernel` (`RADIANCE_R2D_QSA_SELECT_CHAIN=1`):** Bit-exact (`max_d_lp = 0.000000`), eliminates two `3.8 µs` AQL barrier gaps per layer (`31.9 → 23.6 µs/layer`, `-0.08 ms/step`).

Produced directly by `configs/run_exp6_longctx_ab.py` using `configs/qwen4-256k-vision-bench-10g.yaml` across 2 interleaved rounds (AB/BA, 4 boots, zero outliers, `temp=0.0`, `300` completion tokens, identical `adaptive` draft config and frozen heat cache):

| Context (Prompts) | `STACK_01_08` (`P01+02+04+05+08`) | `STACK_01_09` (`+ Patch 09`) | Step Latency Delta | Throughput Delta |
|---|---|---|---:|---:|
| **41.6K** *(3 prompts, 100% VRAM-resident KV, n=6)* | `132.16 t/s` (`20.04 ms/step`, `2.636 tok/step`) | `142.37 t/s` (`19.85 ms/step`, `2.814 tok/step`) | `-0.19 ms/step` (`-0.95%`) | `+7.73%`* *(mostly `tok/step`)* |
| **168K** *(2 prompts, host-RAM KV streaming, n=4)* | `117.34 t/s` (`21.35 ms/step`, `2.513 tok/step`) | `119.36 t/s` (**`20.22 ms/step`**, `2.419 tok/step`) | **`-1.125 ms/step` (▼ `-5.27%`)** | `+1.72%` |

*Attribution & accuracy note on Patch 09: At `41.6K`, the `+7.73%` throughput delta comes mostly from higher accepted `tok/step` (`2.636 → 2.814`) on a slightly shifted greedy trajectory, while kernel step latency improved only `0.95%` (`-0.19 ms/step`) — do not read `+7.7%` as a kernel speedup. The real kernel win is at **`168K` (`-1.125 ms/step` / `-5.27%` step latency**, throughput `+1.72%`), matching the kernel sum (`-0.60 - 0.45 - 0.08 = -1.13 ms/step`). Because `GQA8_FDOT2` uses FP16 `fdot2` and `exp4` (364-problem suite) only tested Patches `01–06`, Patch 09 is left disabled by default in `configs/run.sh`; `exp7` verified **4/4 exact Needle-in-a-Haystack retrievals** at `41.6K` (early/mid/late) and `168K` (`168,083` tokens) alongside `r2d_selftest` FP64 oracle passes, which confirms planted-string retrieval at those lengths but does not establish general long-context quality.*

## Earlier Matched-Config A/B — Patches 05 & 06 (`benchmarks/exp3_moe_iqr_tile_and_rowcache.json`, 4 Interleaved Rounds, 16 Boots)

Measured across 4 interleaved rounds on **4 short coding prompts** (all arms run the same compiled binary and share identical upstream `adaptive` draft config: `window: fixed / traversal / depth: adaptive [min: 2, stop: 0.50]`, `RING_SCALE=1.0`, `q_temp=0.60`, Patch 03 OFF; `UPSTREAM_ADAPT` has all patch switches off; raw data in `benchmarks/exp3_moe_iqr_tile_and_rowcache.json`):

| Arm (all share upstream `adaptive` config) | `temp=1.0` Mean | `temp=1.0` Median | `temp=1.0` Agg | `temp=0.0` Greedy (Det.) | Swaps | Slots |
|---|---:|---:|---:|---:|---:|---:|
| `UPSTREAM_ADAPT` (same build, patch switches off) | 153.9 | 151.2 | 152.3 | 168.6 | 4,460 | 6,358 |
| `OLD_PATCHED` (`P01+02+04`) | 163.9 (+6.5%) | 172.9 (+14.4%) | 162.4 (+6.6%) | 174.2 (+3.3%, clean 179.7) | 3,912 | 6,386 |
| **`NEW_NO_NGC`** (`P01+02+04 + P05`, recommended) | **180.0 (▲ +17.0%)** | **181.5 (▲ +20.1%)** | **178.2 (▲ +17.0%)** | **184.7 (▲ +9.6%)** | **3,860 (▼ -13.5%)** | 6,398 |
| `NEW_FULL` (`+ P06 persistent ngram RowCache`) | 177.8 (+15.6%) | 178.3 (+17.9%) | 176.8 (+16.1%) | **185.1 (▲ +9.8%)** | 3,943 | 6,397 |
| *4th prompt only (unseen by both caches, `UPSTREAM_ADAPT → NEW_NO_NGC`)* | *153.8 →* **183.6 (▲ +19.4%)** | — | — | *149.5 →* **163.9 (▲ +9.6%)** | — | — |

- **Attribution (`exp3_moe_iqr_tile_and_rowcache.json` — all arms use identical upstream `adaptive` draft settings):**
  - **Combined stack (`P01+02+04+05`, `UPSTREAM_ADAPT → NEW_NO_NGC`):** **`+9.6%`** deterministic greedy (`168.6 → 184.7 t/s`, ±0.5 t/s across all 4 rounds) and **`+17.0%`** mean / **`+20.1%`** median at `temp=1.0` (`153.9 → 180.0 t/s`, 4/4 rounds won).
  - **Patch 05 (`moe_iqr_tile`) incremental gain over `P01+02+04` (`OLD_PATCHED → NEW_NO_NGC`):** `+6.0%` greedy / `+9.8%` `temp=1.0` across all 4 rounds (where `OLD_PATCHED r1` was a `124.5 t/s` outlier); on **rounds 2–4**, **`+2.8%`** greedy (`179.7 → 184.7`) and **`+1.4%`** `temp=1.0` (`177.0 → 179.4`), backed by `rocprofv3` showing `moe_iqr_kernel` dropping **`131.0 → 112.5 µs/call` (`-14%`)**.
  - **Patch 06 (`persistent PLE RowCache`, `NEW_NO_NGC → NEW_FULL`):** **No clear end-to-end throughput gain** in `exp3` (`184.7 → 185.1` greedy, `180.0 → 177.8` `temp=1.0`, tighter `±1.7 t/s` spread). Its measured benefit is cutting the `rocprofv3` Layer-1 PLE NVMe GPU idle stall by **`-29.3%`** (`738 → 522 µs` median, `1,012 → 721 µs` p90) on unseen prompts on QLC NVMe; treat as optional unless you see NVMe PLE stalls. **Privacy note:** the `.ngc` cache records which n-gram table rows your prompts touched — treat it as private and do not share it.
  - **Build & cache-seeding disclosure:** Both `run_ablation.py` and `run_exp3_ab.py` invoke a single `RADIANCE_BIN` with all patch switches turned off for the baseline arm (`UPSTREAM_ADAPT` / `UPSTREAM_BASE`) rather than a separate clean-tree build (for upstream PRs, a clean-tree baseline run is recommended). In `exp3`, 3 of the 4 coding prompts (Dijkstra, LRU, RoPE) overlap `seed_v1_heat_cache()` (reflecting a warmed single-domain state that likely flatters swap reductions); the 4th, unseen prompt (C++20 SPSC ring buffer) still gained **+9.6% greedy** (`149.5 → 163.9 t/s`) and **+19.4% at `temp=1.0`** (`153.8 → 183.6 t/s`, `NEW_NO_NGC` vs `UPSTREAM_ADAPT`). All 4 `exp3` prompts were unseen by Patch 06's `.ngc` cache (seeded from 12 disjoint prompts in `configs/run_exp3_ab.py`).
- **Earlier 2×2 Factorial (`benchmarks/exp1_2x2_factorial_loo.json`, 28 boots):** Separated upstream's `adaptive` draft config (`146.5 → 166.8 t/s`, `+13.9%`) from `P01+02+04` (`+8.0%` on baseline `block`, `+3.2%–4.3%` on `adaptive`). *(Not combined with `exp3` across different prompt sets.)*
- **Test platform:** AMD Radeon RX 6900 XT (16 GiB RDNA2, `gfx1030`, 128 MB MALL) over **PCIe 4.0 x16** (`16.0 GT/s`), **Ryzen 5 7600X**, **32 GiB DDR5**, Linux.
- **Memory layout & benchmark scope:** `weights-disk-tier: false` (0 B disk weight tiering); ~62% of experts (`~6,350 / 10,240`) sit in 16 GiB VRAM and ~38% in pinned host RAM (`host-pool-mib: 16896`). Controlled benchmarks use 4 short coding prompts (300 completion tokens) and do not directly measure deep-256K vision decode; `140–180 t/s` deep in `256K` sessions and `227 t/s` bursts are uncontrolled live observations.
- **Upstream `eff4f5a` credit:** `~5,200 t/s` `5.6K` prefill and `5.1×` faster multi-turn prefix cache hits vs older builds belong to upstream `eff4f5a`, not these patches.
- **Sampling consistency check (`benchmarks/exp2_sampling_consistency.json`):** Code-path review (`core/engine_draft.cpp:1375-1397`, `core/sched/draft_depth.h`) plus `1,500` draws/arm across 2 fully populated prompts (`story_cont` & `color_list`, `0` `NONE`s on positions 1–4; `4.32` avg drafts/step vs `7` max). All 5 `story_cont` word positions passed vs `DRAFT_OFF` (`p = 0.13–0.77`); on `color_list`, `PATCHED_ADAPT` **failed** the comparison against `DRAFT_OFF` at `item3` (`p = 0.0015`, ~5% shift), whereas it agreed with the `UPSTREAM_BASE` drafting control (`p = 0.60 / 0.90 / 0.86`, `TV = 0.019–0.026`). Agreement with `UPSTREAM_BASE` suggests these patches did not introduce the shift; the cause of the `DRAFT_OFF` vs drafting shift is not identified, and `N=1,500` does not rule out small biases. *(Script provenance note: the `UPSTREAM_BASE` control was originally run in a follow-up script and appended to `exp2_sampling_consistency.json` under key `batched_verify_control_UPSTREAM_BASE_vs_PATCHED_ADAPT` with `__tail__` binning and without `UPSTREAM_BASE` in `draft_stats`; it was later consolidated into `configs/run_ablation.py` without re-running `exp2`.)*
- **364-Problem Capability Parity Check (`benchmarks/exp4_364_problem_capability_suite.json`, `temp=0.0`, `seed=42`):** Summary-only quality check across HumanEval+ (164), MATH-500 (50), GSM8K (50), MMLU-Pro (50), and IFEval (50). At `max_tokens=4096`: HumanEval+ `95.1%` (`260.4 t/s`), MATH-500 `80.0%` (`279.2 t/s`), GSM8K `98.0%` (`288.1 t/s`), MMLU-Pro `88.0%` (`182.4 t/s`), IFEval `64.0%` (`136.0 t/s`), `8` truncations (vs `13` on an earlier unpatched build). A hybrid `max_tokens=16384` rerun (full MATH-500 at `256.4 t/s`, MMLU-Pro at `180.2 t/s`, IFEval at `127.2 t/s`, plus `HumanEval/145`; HumanEval+ and GSM8K timings carried over from `4K`, no matched `16K` baseline for the earlier build) dropped truncations `8 → 2` and recovered IFEval `64.0% → 68.0%` (`0` trunc). *(Compares against an older build, so speed deltas are not attributed to these patches.)*

## Possible Explanation *(Hypothesis + ISA Diff)*

- **Bandwidth & cache geometry:** Sparse 3B-active MoE decode is largely memory-bandwidth/cache limited (RDNA4's 32 GB R9700 pulls far ahead on prefill, `~7,000–8,500` vs `~5,200 t/s`, while both use a 256-bit GDDR6 bus: `640` vs `512 GB/s`). The RX 6900 XT also carries a 128 MB memory-attached last-level cache (MALL / Infinity Cache) in front of GPU VRAM.
- **Verified raw `gfx1030` ISA diff for Patch 02 (`benchmarks/isa_patch02_gfx1030_objdump.txt`, `llvm-objdump --mcpu=gfx1030` on `r2d_moe_gemv.hip.o`):**
  - Upstream (`NT = true`, `__builtin_nontemporal_load`) emits `slc` on all `25/38` (`<1u,4u,r4dchain,true>` and `<1u,8u,r4dchain,true>`), `50/65` (`<2u,8u,r4dchain,true>`), and `50/67` (`<4u,8u,r4dchain,true>`) weight/scale `global_load_dwordx4` / `global_load_ubyte` instructions.
  - Patch 02 (`NT = false`, `RADIANCE_R2D_CACHED_MOE_DOWN=1`) clears `slc` on all `25` / `50` loads (`slc=0`, identical instruction count and total load count, `glc=2, dlc=2` chain sync loads untouched). Raw `rocprofv3` captures (`benchmarks/rocprofv3_kernel_summaries.txt`) show `moe_w4nl_gemv_2lpr_kernel<2u,8u>` dropping **`212.57 → 107.08 µs/call` (`-49.6%`)** and `<4u,8u>` dropping **`1,815.98 → 827.36 µs/call` (`-54.4%`)**.
  - **Cache-policy note:** Clearing `slc` changes cache policy (L0/L1 `HIT_EVICT` and L2 `STREAM` under `slc=1` per LLVM AMDGPU docs). Which cache level (L2 vs VRAM-attached MALL) produces the measured gain has not been profiled with hardware counters (`rocprof`).
- **Expert residency:** With `~6,350 / 10,240` experts resident in VRAM and hardened persistent heat seeding (`Patch 04`), software routing counters report ~95% VRAM hit rates during single-domain sessions (VRAM experts sit behind L2 + 128 MB MALL; coarse pinned host reads can cache in L2, whereas MALL is VRAM-attached and should not be expected to cache host RAM experts).

## Contents

- `patches/` — 9 standalone unified diffs verified with `git apply --check` individually and stacked on `eff4f5a` (all opt-in via env vars; default behavior unchanged when unset):
  1. `01-tp1-prefetch-and-shared-first.patch` — Unlock TP=1 GDN/Attn out-projection cache prefetch + tunable `kSharedFirstRows`
  2. `02-rdna2-cached-moe-down.patch` — Opt-in temporal cached loads (`slc=0`) in `r2d_moe_gemv.hip`
  3. `03-dflash2-per-position-qtemp.patch` — Per-position coupled draft temperature (`q_temp + q_slope * pos`). Helps under fixed-depth `block`, hurts under `draft-depth: adaptive (stop=0.50)`; left unset in recommended config
  4. `04-persistent-heat-cache-and-prefetch-off.patch` — Persistent cross-restart expert heat cache (`RADIANCE_HEAT_CACHE`, hardened with `# radiance-heat-v2 layers=... experts=... fp=<64-bit> per_layer_fp=<64-bit>` FNV-1a validation over model metadata, quant descriptor, routed weight geometry, and per-layer expert counts, `Plan::heat_cache_loaded` guard, non-zeroing partial load, shutdown-only atomic save; negative-control rejection verified in `exp8`) + `RADIANCE_EXPERT_PREFETCH=0` (`+80 MiB` VRAM, `-13–54%` swaps)
  5. `05-rdna2-moe-iqr-tile.patch` — 9-line opt-in `RADIANCE_R2D_MOE_IQR_TILE=1` in `r2d_moe_iqr.hip` (`KW=1, RTB=4, DOT_ONLY=false`, zero new kernel instantiations): eliminates LDS/`__syncthreads()` for `nrows<=4` and uses single-pass `sdot4` tile path for `nrows>=5` instead of re-reading 4-bit trellis weights twice (`-14%` on `moe_iqr_kernel` in `rocprofv3`)
  6. `06-persistent-ngram-rowcache.patch` — Opt-in `RADIANCE_NGRAM_CACHE` in `libavx/avx_ngram.cpp`: model-fingerprinted (`RADNGC01` + `file_size`, `file_mtime`, `row_bytes`, bounds-checked), shutdown-only atomic save of hot PLE n-gram rows (up to `RADIANCE_NGRAM_CACHE_MAX`, default 512K rows / ~68–88 MiB). Cuts `rocprofv3` Layer-1 PLE NVMe GPU stalls by `-29.3%` on unseen prompts; no clear end-to-end throughput gain in `exp3` (optional; treat `.ngc` as private)
  7. `07-avx512-iq4r-v4-w4nl64-cputail.patch` *(RFC / draft)* — AVX-512 VNNI `IQ4R-V4` (`kTrellisMad`) + `W4NL64` CPU tail (`RADIANCE_CPU_TAIL_CHECK=1` verified at `9.5e-3` rel L2, `0` timeouts). Measured slower than GPU-only on 16 GiB Qwen4-35B; untested on larger models
  8. `08-rdna2-hcf-fuse256-and-norm-split.patch` — Opt-in `RADIANCE_R2D_HCF_FUSE256=1` (fused 128-block `hcf_up_mix_quant_dec1_256_kernel` replacing 16-block `hcf_upmix_kernel` for `lr == 256`, `-45.8%` in `rocprofv3`) + `RADIANCE_R2D_HCF_NORM_SPLIT=1` (split-stream `rows × 4` block `hcf_normdec_split_kernel` with exact `inj` fold in `hcf_down_dec1_kernel`, `-12.0%` in `rocprofv3`). Identical tokens and logprobs on the tested prompts (`max_d_lp = 0.000000` over 600 tokens); `+5.9%` greedy / `+3.6%` `temp=1.0` incremental over `P01+02+04+05`
  9. `09-rdna2-qsa-longctx-decode.patch` — Opt-in long-context (`>2K..256K`) QSA decode stack: native `GQA=8, q_len=1` `fdot2` split-KV decode + chaining (`RADIANCE_R2D_GQA8_FDOT2_DECODE=1`, `79.4 → 38.7 µs`, `r2d_selftest` FP64 oracle PASS), `qsa_score_mx_kernel` unlocked for DFlash2 (`RADIANCE_R2D_QSA_SCORE_MX=1`, `2.69×` faster at `200K`), and `r4dchain` on `qsa_local`/`qsa_merge` (`RADIANCE_R2D_QSA_SELECT_CHAIN=1`, bit-exact). Cuts `168K` decode step latency by **`-1.125 ms/step` (`-5.27%`)** over `P01–08`
- `benchmarks/` — Raw JSON logs (`exp1_2x2_factorial_loo.json`, `exp2_sampling_consistency.json`, `exp3_moe_iqr_tile_and_rowcache.json`, `exp4_364_problem_capability_suite.json`, `exp5_hcf_fuse256_norm_split.json`, `exp6_qsa_longctx_decode.json`, `exp7_parity_and_divergence_audit.json`, `exp8_clean_tree_baseline_ab.json`) plus raw hardware evidence (`isa_patch02_gfx1030_objdump.txt`, `rocprofv3_kernel_summaries.txt`)
- `configs/` — `run.sh`, `qwen4-256k-vision.yaml` (`host-pool-mib: 16896`, daily/`exp1–4`), `qwen4-256k-vision-bench-10g.yaml` (`host-pool-mib: 10240`, exact config used for `exp5–8`), `tune-os.sh`, `bench.py`, `run_ablation.py`, `run_exp3_ab.py`, `run_exp5_ab.py`, `run_exp6_longctx_ab.py`, `run_exp8_clean_tree_ab.py`, and `verify_parity.py`
- `LICENSE` & `NOTICE` — Verbatim upstream Apache-2.0 license and attribution notices from `opengfx1030/radiance` (`eff4f5a`)

## Detailed Technical Reference

### 2×2 Factorial + Single-Factor LOO (`benchmarks/exp1_2x2_factorial_loo.json`, 28 Boots, `temp=1.0`, `RING_SCALE=1.0`)

All 7 arms ran the same binary (switches off for `UPSTREAM_*`) across 4 interleaved rounds (8×300-token coding generations/boot, cloned frozen v1 heat cache for patched arms, Patch 03 OFF):

| Arm (raw log key) | Mean `t/s` | Median `t/s` | Agg `t/s` | `ms/Step` (Med) | `Tok/Step` | `Drf/Step` | Swaps | Mean Slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `UPSTREAM_BASE` (switches off, `window: adaptive / block / fixed`) | 146.5 | 147.4 | 141.2 | 20.46 (20.61) | 2.871 | 4.21 | 4,470 | 6,350 |
| `PATCHED_BASE` (P01+02+04, `window: adaptive / block / fixed`) | 158.2 (▲ +8.0%) | 161.3 (+9.5%) | 155.3 (+10.0%) | 18.87 (18.49) | 2.913 | 4.05 | 3,625 (▼ -19%) | 6,370 |
| `UPSTREAM_ADAPT` (switches off, `window: fixed / traversal / adaptive`) | 166.8 (▲ +13.9%) | 166.7 (+13.1%) | 162.4 (+15.0%) | 18.07 (18.12) | 2.934 | 3.44 | 4,206 | 6,346 |
| **`PATCHED_ADAPT`** (P01+02+04 + `adaptive`) | **172.0 (▲ +17.5%)** | **173.9 (▲ +18.0%)** | **168.1 (▲ +19.0%)** | 18.15 (**17.38**) | **3.040** | 3.52 | **3,474 (▼ -22%)** | 6,363 |
| `NO_P01` *(minus Patch 01 only)* | 149.2* | 142.6* | 144.5* | 20.33 (21.07)* | 2.905 | 3.32 | 3,364 | 6,371 |
| `NO_P02` *(minus Patch 02 only)* | 156.3 | 157.0 | 152.3 | 19.26 (19.30) | 2.916 | 3.40 | 3,390 | 6,370 |
| `NO_P04` *(minus Patch 04 only)* | 162.3 | 167.7 | 158.4 | 18.58 (17.48) | 2.916 | 3.42 | 4,224 (+22%) | 6,340 |

*\*Boot-noise caveat: Occasional boots across several arms (`NO_P01` r2–r4, `PATCHED_ADAPT` r3, `PATCHED_BASE` r4, `UPSTREAM_BASE` r1/r3) ran slower (`20–22 ms/step`). One plausible contributor is Linux's default `RLIMIT_MEMLOCK=8 MiB` while swap was non-empty, though this has not been confirmed by re-running the harness with `RLIMIT_MEMLOCK=unlimited`. `NO_P01`'s raw drop is therefore likely inflated by noise (`NO_P01 r1` was `17.00 ms/step`), whereas `NO_P02` slowed every round vs `PATCHED_ADAPT`'s median and `NO_P04` raised swaps +22% on every round.*

### Sampling Distribution Check (`benchmarks/exp2_sampling_consistency.json`, `N = 1,500`/arm)

| Test Position (`N = 1,500`/arm) | `DRAFT_OFF` (`T=1`) vs `PATCHED_ADAPT` | `UPSTREAM_BASE` (switches off, drafting) vs `PATCHED_ADAPT` |
|---|---|---|
| `story_word1_prefill` (`0` `NONE`) | `χ²=30.62 (df=23), p=0.132` | — |
| `story_word2_drafted` (`0` `NONE`) | `χ²=32.09 (df=28), p=0.271` | — |
| `story_word3_drafted` (`0` `NONE`) | `χ²=9.30 (df=9), p=0.410` | — |
| `story_word4_drafted` (`0` `NONE`) | `χ²=14.36 (df=14), p=0.423` | — |
| `story_word5_drafted` | `χ²=13.40 (df=18), p=0.768` | — |
| `color_item1_drafted` (`0` `NONE`) | `χ²=2.46 (df=7), p=0.930, TV=0.015` | `χ²=6.43 (df=8), p=0.599, TV=0.019` |
| `color_item2_drafted` (`0` `NONE`) | `χ²=17.60 (df=10), p=0.062, TV=0.071` | `χ²=3.47 (df=8), p=0.901, TV=0.026` |
| `color_item3_drafted` (`3`/`0` `NONE`) | `χ²=25.13 (df=8), p=0.0015*, TV=0.077` | **`χ²=3.99 (df=8), p=0.858, TV=0.025`** |

### 364-Problem Capability Parity Check (`benchmarks/exp4_364_problem_capability_suite.json`, Summary-Only)

| Benchmark (`n`) | Earlier Build (`4K`, Acc / `t/s`) | Patched Stack (`4K`, Acc / `t/s`) | Patched Hybrid `16K` (Acc / `t/s`) |
|---|---:|---:|---:|
| HumanEval+ (164) | 95.1% / 201.0 (1 trunc) | 95.1% / 260.4 (1 trunc) | 95.1% / *4K carried over* (**0 trunc**)* |
| MATH-500 (50) | 82.0% / 238.3 (1 trunc) | 80.0% / 279.2 (1 trunc) | 80.0% / 256.4 (1 trunc) |
| GSM8K (50) | 98.0% / 238.3 (0 trunc) | 98.0% / 288.1 (0 trunc) | 98.0% / *4K carried over* (0 trunc)* |
| MMLU-Pro (50) | 88.0% / 163.4 (3 trunc) | 88.0% / 182.4 (2 trunc) | 88.0% / 180.2 (**1 trunc**) |
| IFEval (50, strict) | 68.0% / 129.3 (8 trunc) | 64.0% / 136.0 (4 trunc) | **68.0%** / 127.2 (**0 trunc**) |
| **Total Trunc / 5-Suite Avg Acc** | 13 / 86.2% (194.1 t/s) | 8 / 85.0% (229.2 t/s) | **2 trunc** / 85.8% *(hybrid; fresh `16K` speeds above)* |

### Negative Results (What Lost)

- **Patch 07 (`AVX-512 IQ4R-V4 + W4NL64 CPU tail`, RFC/draft):** Verified live parity (`rel l2 = 9.51e-3`, `0` timeouts), but slower on 16 GiB Qwen4-35B (`167–186` vs `190.3 t/s` greedy) because only `~1.34` experts/layer miss VRAM.
- **Rock D3F 3-kernel split on `lr == 256` (`r2d_hc_read.hip`):** Added 2 `r4dchain` barriers + global `Sg` round-trip (`30.2 → 45.5 µs/call`). Reverted.
- **Lowering `MAX_DR < 4` in `moe_iqr_kernel` (`r2d_moe_iqr.hip`):** Re-reading 4-bit trellis weights outweighed lower VGPRs (`129.7 → 135–190 µs/call`). Reverted.
- **Dense `iqr_gemv_max` (`4 → 6/8`) and `I8V_WAVES` (`576 → 320/640`):** Flat/slower in `rocprofv3`. Reverted.
- **Patch 03 (`q_temp=0.70, q_slope=0.03`) combined with `draft-depth: adaptive (stop=0.50)`:** Hurts `tok/step`. Left unset.
- **`state-cache-dtype: f16`:** Dropped draft acceptance `49.3% → 39.6%` (`-4.5%` decode). Kept `f32`.
- **Cached HyperConn (`r2d_hc_read.hip`) alone:** Regressed (`150.0` vs `151.5 t/s`). Excluded.
- **Cached BF16 GEMV (`r2d_gemm_bf16_nt_m16.hip`, `CACHED=true`):** Slightly slower (`17.13 → 17.26 µs/call` in `rocprofv3`). Reverted.
- **Splitting `r2d_moegather::gather_kernel` (`NTHR = 256 → 64 / 32`):** Flat (`19.09 → 18.90 / 19.36 µs/call`) because `rocprofv3` wall time on chained `gather_kernel` is dominated by `r2d_chain_wait()` spin behind `moe_w4nl_gemv_2lpr_kernel`, not WGP starvation. Reverted.
- **Split-KV QSA union decode (`rows = 2..8`, `r2d_attn_paged_gqa8.hip`):** Slower (`150.8` vs `87.2 µs/layer` in `rocprofv3`, `-6.5%` at 64K) due to union bloat across diverging QSA selections plus 3 unchained launches (`g8_union_plan` + split + merge). Reverted in favor of `GQA=8, q_len=1` `fdot2` split-KV decode (Patch 09).
- **Custom persistent `qsa_score_dec8_kernel` (`r2d_qsa_score_bf16.hip`):** Register form hit `168` VGPRs (`1` wave/SIMD) and LDS form ran `113.2 µs` at `200K` vs `98.5 µs` scalar and `36.6 µs` for upstream's `qsa_score_mx_kernel`. Reverted in favor of unlocking `qsa_score_mx_kernel` (Patch 09).
- **Prefill-immune heat / higher hysteresis (`2.5–3.5`):** Hurt post-prefill decode. Excluded.

## Quick Apply & Build

```bash
cd /path/to/radiance-gfx1030
git apply /path/to/patches/01-tp1-prefetch-and-shared-first.patch
git apply /path/to/patches/02-rdna2-cached-moe-down.patch
git apply /path/to/patches/04-persistent-heat-cache-and-prefetch-off.patch
git apply /path/to/patches/05-rdna2-moe-iqr-tile.patch
git apply /path/to/patches/08-rdna2-hcf-fuse256-and-norm-split.patch
git apply /path/to/patches/09-rdna2-qsa-longctx-decode.patch
# Optional (only if you see NVMe PLE stalls; treat .ngc cache as private):
# git apply /path/to/patches/06-persistent-ngram-rowcache.patch
# Optional (fixed-depth block verify only; do not combine with draft-depth: adaptive):
# git apply /path/to/patches/03-dflash2-per-position-qtemp.patch
# RFC/draft (untested speedup on larger RAM-spilled IQ4R-V4 models):
# git apply /path/to/patches/07-avx512-iq4r-v4-w4nl64-cputail.patch

cmake --build build --parallel --target radiance qwen4exp_fp8 libgfx1030 libavx spechub
```

## License & Attribution

- **Author:** BarMustel ([@barmustel-code](https://github.com/barmustel-code))
- **License:** [Apache License 2.0](LICENSE) — matching upstream [`opengfx1030/radiance`](https://github.com/opengfx1030/radiance) ([`eff4f5a`](https://github.com/opengfx1030/radiance/commit/eff4f5a), copyright Deadcode and the radiance contributors). All patches, scripts, configs, and write-ups in this bundle are provided under Apache-2.0 so they can be used, modified, and submitted upstream without license friction.
- **Upstream notices:** Upstream's verbatim [`NOTICE`](NOTICE) file is included as required by Apache-2.0 Section 4(d). All modifications to upstream files are isolated in `patches/01–09` and clearly marked as opt-in changes against [`eff4f5a`](https://github.com/opengfx1030/radiance/commit/eff4f5a).
- **Model weights & third-party assets:** No model weights, compiled binaries, or benchmark datasets are redistributed in this bundle. Model weights retain their respective upstream licenses.
