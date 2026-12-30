#!/usr/bin/env python3
"""
Matched-config 4-round interleaved A/B harness for exp3_moe_iqr_tile_and_rowcache.json.

All 4 arms share identical upstream adaptive speculative-decoding settings
(draft-window: fixed, draft-verify: traversal, draft-depth: adaptive [min: 2, stop: 0.50],
RADIANCE_PREFILL_RING_SCALE=1.0, q_temp=0.60, Patch 03 OFF):
  1. UPSTREAM_ADAPT : 0 custom patches
  2. OLD_PATCHED    : Patches 01 + 02 + 04
  3. NEW_NO_NGC     : Patches 01 + 02 + 04 + 05 (RADIANCE_R2D_MOE_IQR_TILE=1)
  4. NEW_FULL       : Patches 01 + 02 + 04 + 05 + 06 (RADIANCE_NGRAM_CACHE)

Note on build, environment, and cache seeding:
  - Baseline (UPSTREAM_ADAPT) runs the same compiled RADIANCE_BIN with all patch switches off
    rather than a separate clean-tree build; CONFIG_YAML must point to configs/qwen4-256k-vision.yaml
    (adaptive draft settings). Stray parent RADIANCE_* env vars are stripped before each launch.
  - Uses pkill -x radiance and /tmp scratch files; do not run while another Radiance server matters.
  - Patched arms clone a frozen expert heat cache (FROZEN_HEAT, seeded from run_ablation.py's
    seed_v1_heat_cache()). Three of the four PROMPTS_T1 (Dijkstra, LRU, RoPE) overlap those
    seeding prompts; the fourth (C++20 SPSC ring buffer) is unseen by both caches.
  - NEW_FULL clones a frozen PLE n-gram cache (FROZEN_NGC) seeded from 12 completely disjoint
    prompts (WARMUP_NGC below). Delete FROZEN_NGC manually before re-seeding for a different model.
"""
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RADIANCE_BIN = os.environ.get("RADIANCE_BIN", "/path/to/radiance-gfx1030/build/bin/radiance")
RADIANCE_HOME = os.environ.get("RADIANCE_HOME_DIR", "/path/to/radiance-gfx1030/build/radiance_home")
CONFIG_YAML = os.environ.get("RADIANCE_CONFIG_YAML", "/path/to/qwen4-256k-vision.yaml")
FROZEN_HEAT = Path(os.environ.get("FROZEN_HEAT_PATH", "/tmp/val_heat_v1_frozen.heat"))
FROZEN_NGC = Path(os.environ.get("FROZEN_NGC_PATH", "/tmp/val_ngram_v1_frozen.ngc"))
PORT = int(os.environ.get("BENCH_PORT", "8080"))
MODEL_ID = os.environ.get("BENCH_MODEL_ID", "qwen4-35b-a3b")
OUT_JSON = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/exp3_moe_iqr_tile_and_rowcache.json")
ROUNDS = int(os.environ.get("BENCH_ROUNDS", "4"))

WARMUP_NGC = [
    "Write a Python binary search tree with insert, delete, and inorder traversal.",
    "Explain how TCP congestion control (CUBIC and BBR) works in Linux.",
    "Write a Rust implementation of a min-heap priority queue.",
    "Explain the mathematics of FlashAttention-2 and why tiling saves HBM bandwidth.",
    "Write a clean Bash script to monitor disk I/O and alert when latency exceeds 10ms.",
    "Explain how RDNA2 Infinity Cache and L2 cache policies work on AMD GPUs.",
    "Write a TypeScript debounce and throttle utility with full generic types.",
    "Compare B-trees and LSM-trees for write-heavy database workloads.",
    "Write a Python async HTTP client using asyncio with exponential backoff retries.",
    "Explain virtual memory page tables, TLB shootdowns, and huge pages in Linux.",
    "Write a Go worker pool with graceful shutdown using context and WaitGroup.",
    "Explain how Transformer KV caching and grouped-query attention reduce memory bandwidth.",
]

PROMPTS_T1 = [
    "Write a clean Python implementation of Dijkstra shortest path using heapq with type hints.",
    "Implement a thread-safe O(1) LRU cache in Python using doubly linked list and dict.",
    "Explain Rotary Position Embeddings (RoPE) mathematically and provide a concise PyTorch implementation.",
    "Write a concise C++20 lock-free SPSC ring buffer with memory ordering comments.",
]

PROMPTS_T0 = [
    "Write a clean Python implementation of Dijkstra shortest path using heapq with type hints.",
    "Write a concise C++20 lock-free SPSC ring buffer with memory ordering comments.",
]

ARMS = [
    ("UPSTREAM_ADAPT", {
        "RADIANCE_EXPERT_PREFETCH": "1",
        "RADIANCE_HEAT_CACHE": "",
        "RADIANCE_R2D_CACHED_MOE_DOWN": "0",
        "RADIANCE_Q4_TP1_PREFETCH": "0",
        "RADIANCE_MOE_SHARED_FIRST_ROWS": "0",
        "RADIANCE_R2D_MOE_IQR_TILE": "0",
        "RADIANCE_NGRAM_CACHE": "",
    }),
    ("OLD_PATCHED", {
        "RADIANCE_EXPERT_PREFETCH": "0",
        "RADIANCE_HEAT_CACHE": "/tmp/ab_heat.heat",
        "RADIANCE_R2D_CACHED_MOE_DOWN": "1",
        "RADIANCE_Q4_TP1_PREFETCH": "1",
        "RADIANCE_Q4_PF_BLOCKS": "32",
        "RADIANCE_MOE_SHARED_FIRST_ROWS": "32",
        "RADIANCE_R2D_MOE_IQR_TILE": "0",
        "RADIANCE_NGRAM_CACHE": "",
    }),
    ("NEW_NO_NGC", {
        "RADIANCE_EXPERT_PREFETCH": "0",
        "RADIANCE_HEAT_CACHE": "/tmp/ab_heat.heat",
        "RADIANCE_R2D_CACHED_MOE_DOWN": "1",
        "RADIANCE_Q4_TP1_PREFETCH": "1",
        "RADIANCE_Q4_PF_BLOCKS": "32",
        "RADIANCE_MOE_SHARED_FIRST_ROWS": "32",
        "RADIANCE_R2D_MOE_IQR_TILE": "1",
        "RADIANCE_NGRAM_CACHE": "",
    }),
    ("NEW_FULL", {
        "RADIANCE_EXPERT_PREFETCH": "0",
        "RADIANCE_HEAT_CACHE": "/tmp/ab_heat.heat",
        "RADIANCE_R2D_CACHED_MOE_DOWN": "1",
        "RADIANCE_Q4_TP1_PREFETCH": "1",
        "RADIANCE_Q4_PF_BLOCKS": "32",
        "RADIANCE_MOE_SHARED_FIRST_ROWS": "32",
        "RADIANCE_R2D_MOE_IQR_TILE": "1",
        "RADIANCE_NGRAM_CACHE": "/tmp/ab_ngc.ngc",
    }),
]


def wait_ready(proc):
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"radiance exited early with {proc.returncode}")
        try:
            r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read().decode())
            if r.get("data"):
                return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("radiance boot timeout")


def build_clean_env(extra):
    """Strip stray parent RADIANCE_* vars so only explicit arm settings take effect."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RADIANCE_")}
    env["RADIANCE_HOME"] = RADIANCE_HOME
    env["LD_LIBRARY_PATH"] = "/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["RADIANCE_HOST_POOL_COARSE"] = "1"
    env["RADIANCE_PREFILL_RING_SCALE"] = "1.0"
    for k, v in extra.items():
        if v == "":
            env.pop(k, None)
        else:
            env[k] = v
    return env


def seed_disjoint_ngram_cache():
    if FROZEN_NGC.exists():
        return
    tmp_ngc = Path("/tmp/val_ngram_v1_seed.ngc")
    if tmp_ngc.exists():
        tmp_ngc.unlink()
    shutil.copy2(FROZEN_HEAT, "/tmp/ab_heat.heat")
    seed_extra = dict(dict(ARMS)["NEW_NO_NGC"])
    seed_extra["RADIANCE_NGRAM_CACHE"] = str(tmp_ngc)
    env = build_clean_env(seed_extra)
    with open("/tmp/ab_seed_ngc.log", "w") as log_f:
        proc = subprocess.Popen([RADIANCE_BIN, "--config", CONFIG_YAML], env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            wait_ready(proc)
            for p in WARMUP_NGC:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{PORT}/v1/chat/completions",
                    data=json.dumps({"model": MODEL_ID, "messages": [{"role": "user", "content": p}], "temperature": 0.8, "max_tokens": 260}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=60).read()
        finally:
            proc.terminate()
            proc.wait(timeout=20)
    shutil.copy2(tmp_ngc, FROZEN_NGC)


def main():
    seed_disjoint_ngram_cache()
    results = {a[0]: [] for a in ARMS}
    for rd in range(ROUNDS):
        order = ARMS if rd % 2 == 0 else list(reversed(ARMS))
        print(f"=== ROUND {rd + 1}/{ROUNDS} ===", flush=True)
        for name, extra in order:
            subprocess.run(["pkill", "-TERM", "-x", "radiance"], stderr=subprocess.DEVNULL)
            time.sleep(0.8)
            shutil.copy2(FROZEN_HEAT, "/tmp/ab_heat.heat")
            shutil.copy2(FROZEN_NGC, "/tmp/ab_ngc.ngc")
            env = build_clean_env(extra)
            log_path = f"/tmp/ab_{name}_r{rd}.log"
            with open(log_path, "w") as log_f:
                proc = subprocess.Popen([RADIANCE_BIN, "--config", CONFIG_YAML], env=env, stdout=log_f, stderr=subprocess.STDOUT)
                try:
                    wait_ready(proc)
                    req0 = urllib.request.Request(
                        f"http://127.0.0.1:{PORT}/v1/chat/completions",
                        data=json.dumps({"model": MODEL_ID, "messages": [{"role": "user", "content": "Compute 17 * 23 and reply with only the number."}], "temperature": 0.0, "max_tokens": 64}).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    ans = json.loads(urllib.request.urlopen(req0, timeout=30).read().decode())["choices"][0]["message"].get("content", "").strip()
                    t1_tps, t1_toks, t1_secs = [], 0, 0.0
                    for p in PROMPTS_T1:
                        t0 = time.monotonic()
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{PORT}/v1/chat/completions",
                            data=json.dumps({"model": MODEL_ID, "messages": [{"role": "user", "content": p}], "temperature": 1.0, "top_p": 0.95, "max_tokens": 300}).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
                        dt = time.monotonic() - t0
                        nt = resp["usage"]["completion_tokens"]
                        t1_tps.append(nt / dt)
                        t1_toks += nt
                        t1_secs += dt
                    t0_tps = []
                    for p in PROMPTS_T0:
                        t0 = time.monotonic()
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{PORT}/v1/chat/completions",
                            data=json.dumps({"model": MODEL_ID, "messages": [{"role": "user", "content": p}], "temperature": 0.0, "max_tokens": 260}).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
                        t0_tps.append(resp["usage"]["completion_tokens"] / (time.monotonic() - t0))
                finally:
                    proc.terminate()
                    proc.wait(timeout=20)
                    subprocess.run(["pkill", "-KILL", "-x", "radiance"], stderr=subprocess.DEVNULL)
                    time.sleep(0.4)

            txt = Path(log_path).read_text(errors="replace")
            m_sl = re.search(r"mover:\s+(\d+)\s+slab slots", txt)
            m_sw = re.search(r"mover:\s+(\d+)\s+dispatches,\s+(\d+)\s+promotions", txt)
            m_ng = re.search(r"ngram cache loaded (\d+) rows", txt)
            rec = {
                "round": rd + 1,
                "math": ans,
                "slots": int(m_sl.group(1)) if m_sl else 0,
                "swaps": int(m_sw.group(2)) if m_sw else 0,
                "ng_loaded": int(m_ng.group(1)) if m_ng else 0,
                "t1_mean": sum(t1_tps) / len(t1_tps),
                "t1_agg": t1_toks / t1_secs,
                "t1_per": [round(x, 2) for x in t1_tps],
                "t0_mean": sum(t0_tps) / len(t0_tps),
                "t0_per": [round(x, 2) for x in t0_tps],
            }
            results[name].append(rec)
            print(f"  {name:15s} r{rd + 1}: math={ans!r:5s} | slots={rec['slots']} swaps={rec['swaps']:4d} ngc={rec['ng_loaded']:5d} | T1={rec['t1_mean']:6.2f} | T0={rec['t0_mean']:6.2f}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
