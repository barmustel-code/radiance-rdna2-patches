#!/usr/bin/env bash
set -euo pipefail

# Adjust these paths to match your local build & model locations
RADIANCE_DIR="${RADIANCE_DIR:-/path/to/radiance-gfx1030/build}"
CONFIG_PATH="${CONFIG_PATH:-/path/to/qwen4-256k-vision.yaml}"
HEAT_CACHE="${HEAT_CACHE:-/path/to/qwen4-35b-a3b.heat}"
NGRAM_CACHE="${NGRAM_CACHE:-/path/to/qwen4-35b-a3b.ngc}"

export RADIANCE_HOME="${RADIANCE_DIR}/radiance_home"
export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Upstream RDNA2 / VRAM budget settings (RING_SCALE=1.0 is the upstream default;
# avoid 1.5-2.0 on 16 GiB cards as it steals ~140 MiB of permanent VRAM expert slots)
export RADIANCE_HOST_POOL_COARSE=1
export RADIANCE_PREFILL_RING_SCALE=1.0

# Patch 04: Persistent expert heat cache + reclaim ~80 MiB VRAM from xprefetch
export RADIANCE_EXPERT_PREFETCH=0
export RADIANCE_HEAT_CACHE="${HEAT_CACHE}"

# Patch 02: Temporal cached loads for w4nl64 MoE down weights (NT=false; slc=0 on gfx1030)
export RADIANCE_R2D_CACHED_MOE_DOWN=1

# Patch 05: Single-pass sdot4 tile path + KW=1/RTB=4 for IQ4R-V4 MoE gate_up (moe_iqr_kernel)
export RADIANCE_R2D_MOE_IQR_TILE=1

# Patch 08: Fused 128-block HyperConn upmix + bit-exact split-stream normdec for lr == 256
# (-45.8% on hcf_upmix_kernel, -12.0% on hcf_normdec_kernel; 0.000000 logprob diff)
export RADIANCE_R2D_HCF_FUSE256=1
export RADIANCE_R2D_HCF_NORM_SPLIT=1

# Patch 09 (EXPERIMENTAL / LONG-CONTEXT >2K..256K ONLY — disabled by default):
# Verified by r2d_selftest FP64 oracle + 4/4 NIAH (41.6K/168K), but not yet run through
# the 364-problem capability suite (exp4) and FP16 fdot2 / qsa_score_mx can shift greedy ties.
# Uncomment if you run long-context (32K-256K) sessions and want -5.3% step latency at 168K:
# export RADIANCE_R2D_GQA8_FDOT2_DECODE=1
# export RADIANCE_R2D_QSA_SCORE_MX=1
# export RADIANCE_R2D_QSA_SELECT_CHAIN=1

# Patch 06 (OPTIONAL — only if you see NVMe PLE stalls; treat .ngc cache as private)
# export RADIANCE_NGRAM_CACHE="${NGRAM_CACHE}"

# Patch 01: Single-GPU (TP=1) mixer-out prefetch + shared-first MoE trellis overlap
# (Largest gain in greedy + prefill; ~1% step-latency win at temp=1.0)
export RADIANCE_Q4_TP1_PREFETCH=1
export RADIANCE_Q4_PF_BLOCKS=32
export RADIANCE_MOE_SHARED_FIRST_ROWS=32

# Patch 03 (OPTIONAL — ONLY for fixed-depth / draft-verify: block!):
# Do NOT set q_temp > 0.60 when using `draft-depth: adaptive` (stop=0.50):
# Leave-one-out ablation showed higher q_temp flattens max_x Q_i(x) and causes
# adaptive depth to truncate too early (2.88 vs 3.04 tok/step).
# export RADIANCE_DFLASH_Q_TEMP=0.70
# export RADIANCE_DFLASH_Q_SLOPE=0.03

exec "${RADIANCE_DIR}/bin/radiance" --config "${CONFIG_PATH}"
