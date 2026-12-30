#!/usr/bin/env python3
"""
Matched-config 4-round interleaved A/B harness for exp5_hcf_fuse256_norm_split.json.

All 4 arms run the same compiled RADIANCE_BIN and share identical upstream adaptive
speculative-decoding settings (draft-window: fixed, draft-verify: traversal,
draft-depth: adaptive [min: 2, stop: 0.50], RADIANCE_PREFILL_RING_SCALE=1.0,
q_temp=0.60, Patch 03 OFF):
  1. UPSTREAM_ADAPT      : all patch switches off
  2. STACK_01_05         : Patches 01 + 02 + 04 + 05
  3. STACK_01_05_08_FUSE : Patches 01 + 02 + 04 + 05 + 08 (RADIANCE_R2D_HCF_FUSE256=1)
  4. STACK_01_05_08_FULL : Patches 01 + 02 + 04 + 05 + 08 (FUSE256=1 + NORM_SPLIT=1)

Notes:
  - Stray parent RADIANCE_* env vars are stripped before each launch.
  - Patched arms clone a frozen expert heat cache (FROZEN_HEAT). Three of the four
    PROMPTS_T1 (Dijkstra, LRU, RoPE) overlap the heat-cache seeding prompts; the fourth
    prompt (C++20 SPSC ring buffer) is unseen by the heat cache.
  - Verifies exact greedy text/reasoning parity against UPSTREAM_ADAPT on every boot.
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
CONFIG_YAML = os.environ.get("RADIANCE_CONFIG_YAML", "/path/to/qwen4-256k-vision-bench-10g.yaml")
FROZEN_HEAT = Path(os.environ.get("FROZEN_HEAT_PATH", "/tmp/val_heat_v1_frozen.heat"))
PORT = int(os.environ.get("BENCH_PORT", "8080"))
OUT_JSON = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/exp5_hcf_fuse256_norm_split.json")
ROUNDS = int(os.environ.get("BENCH_ROUNDS", "4"))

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

BASE_PATCHED = {
    "RADIANCE_EXPERT_PREFETCH": "0",
    "RADIANCE_HEAT_CACHE": "/tmp/exp5_heat.heat",
    "RADIANCE_R2D_CACHED_MOE_DOWN": "1",
    "RADIANCE_Q4_TP1_PREFETCH": "1",
    "RADIANCE_Q4_PF_BLOCKS": "32",
    "RADIANCE_MOE_SHARED_FIRST_ROWS": "32",
    "RADIANCE_R2D_MOE_IQR_TILE": "1",
    "RADIANCE_NGRAM_CACHE": "",
}

ARMS = [
    ("UPSTREAM_ADAPT", {
        "RADIANCE_EXPERT_PREFETCH": "1",
        "RADIANCE_HEAT_CACHE": "",
        "RADIANCE_R2D_CACHED_MOE_DOWN": "0",
        "RADIANCE_Q4_TP1_PREFETCH": "0",
        "RADIANCE_MOE_SHARED_FIRST_ROWS": "0",
        "RADIANCE_R2D_MOE_IQR_TILE": "0",
        "RADIANCE_R2D_HCF_FUSE256": "0",
        "RADIANCE_R2D_HCF_NORM_SPLIT": "0",
        "RADIANCE_NGRAM_CACHE": "",
    }),
    ("STACK_01_05", {
        **BASE_PATCHED,
        "RADIANCE_R2D_HCF_FUSE256": "0",
        "RADIANCE_R2D_HCF_NORM_SPLIT": "0",
    }),
    ("STACK_01_05_08_FUSE", {
        **BASE_PATCHED,
        "RADIANCE_R2D_HCF_FUSE256": "1",
        "RADIANCE_R2D_HCF_NORM_SPLIT": "0",
    }),
    ("STACK_01_05_08_FULL", {
        **BASE_PATCHED,
        "RADIANCE_R2D_HCF_FUSE256": "1",
        "RADIANCE_R2D_HCF_NORM_SPLIT": "1",
    }),
]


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


def wait_ready(proc):
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"radiance exited early with {proc.returncode}")
        try:
            r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read().decode())
            if r.get("data"):
                return r["data"][0]["id"]
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("radiance boot timeout")


def main():
    results = {a[0]: [] for a in ARMS}
    ref_texts = None
    for rd in range(ROUNDS):
        order = ARMS if rd % 2 == 0 else list(reversed(ARMS))
        print(f"=== ROUND {rd + 1}/{ROUNDS} ===", flush=True)
        for name, extra in order:
            shutil.copy2(FROZEN_HEAT, "/tmp/exp5_heat.heat")
            env = build_clean_env(extra)
            log_path = f"/tmp/exp5_{name}_r{rd}.log"
            with open(log_path, "w") as log_f:
                proc = subprocess.Popen([RADIANCE_BIN, "--config", CONFIG_YAML], env=env, stdout=log_f, stderr=subprocess.STDOUT)
                try:
                    model_id = wait_ready(proc)
                    req0 = urllib.request.Request(
                        f"http://127.0.0.1:{PORT}/v1/chat/completions",
                        data=json.dumps({
                            "model": model_id,
                            "messages": [{"role": "user", "content": "Compute 17 * 23 and reply with only the number."}],
                            "temperature": 0.0,
                            "max_tokens": 64,
                        }).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    ans = json.loads(urllib.request.urlopen(req0, timeout=30).read().decode())["choices"][0]["message"].get("content", "").strip()

                    t1_tps, t1_toks, t1_secs = [], 0, 0.0
                    for p in PROMPTS_T1:
                        t0 = time.monotonic()
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{PORT}/v1/chat/completions",
                            data=json.dumps({
                                "model": model_id,
                                "messages": [{"role": "user", "content": p}],
                                "temperature": 1.0,
                                "top_p": 0.95,
                                "max_tokens": 300,
                            }).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
                        dt = time.monotonic() - t0
                        nt = resp["usage"]["completion_tokens"]
                        t1_tps.append(nt / dt)
                        t1_toks += nt
                        t1_secs += dt

                    t0_tps, texts = [], []
                    for p in PROMPTS_T0:
                        t0 = time.monotonic()
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{PORT}/v1/chat/completions",
                            data=json.dumps({
                                "model": model_id,
                                "messages": [{"role": "user", "content": p}],
                                "temperature": 0.0,
                                "max_tokens": 260,
                            }).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
                        t0_tps.append(resp["usage"]["completion_tokens"] / (time.monotonic() - t0))
                        msg = resp["choices"][0]["message"]
                        texts.append((msg.get("reasoning_content", "") + msg.get("content", ""))[:500])
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    time.sleep(0.5)

            if ref_texts is None:
                ref_texts = texts
            txt = Path(log_path).read_text(errors="replace")
            m_sl = re.search(r"mover:\s+(\d+)\s+slab slots", txt)
            m_sw = re.search(r"mover:\s+(\d+)\s+dispatches,\s+(\d+)\s+promotions", txt)
            rec = {
                "round": rd + 1,
                "math": ans,
                "exact": (texts == ref_texts),
                "slots": int(m_sl.group(1)) if m_sl else 0,
                "swaps": int(m_sw.group(2)) if m_sw else 0,
                "t1_mean": sum(t1_tps) / len(t1_tps),
                "t1_agg": t1_toks / t1_secs,
                "t1_per": [round(x, 2) for x in t1_tps],
                "t0_mean": sum(t0_tps) / len(t0_tps),
                "t0_per": [round(x, 2) for x in t0_tps],
            }
            results[name].append(rec)
            print(f"  {name:20s} r{rd + 1}: math={ans!r:5s} exact={rec['exact']} | slots={rec['slots']} swaps={rec['swaps']:4d} | T1={rec['t1_mean']:6.2f} | T0={rec['t0_mean']:6.2f}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
