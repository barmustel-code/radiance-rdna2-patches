#!/usr/bin/env python3
"""
Clean-tree eff4f5a vs patched build A/B harness for exp8_clean_tree_baseline_ab.json.

Compares 4 arms across 2 separate compiled binaries (clean-tree upstream eff4f5a vs
patched eff4f5a + Patches 01-09), interleaved across ROUNDS (default 3) with identical
upstream adaptive speculative-decoding settings (draft-window: fixed, draft-verify:
traversal, draft-depth: adaptive [min: 2, stop: 0.50], RADIANCE_PREFILL_RING_SCALE=1.0):

  1. CLEAN_TREE_EFF4F5A   : genuine unpatched upstream eff4f5a binary
  2. PATCHED_SWITCHES_OFF : patched binary with all patch env switches disabled
  3. PATCH08_ONLY         : patched binary with ONLY Patch 08 (FUSE256=1, NORM_SPLIT=1)
  4. PATCHED_STACK_01_08  : patched binary with Patches 01+02+04+05+08 + heat-v2 cache

Design guarantees (addressing prior audit feedback):
  - Clean-tree upstream binary vs patched switches-off proves zero default regression.
  - Patch 08 is benchmarked standalone against clean-tree eff4f5a with token + logprob
    parity verification (max_d_lp) on every boot.
  - Strict prompt separation (zero prompt-order contamination):
      * Heat cache (radiance-heat-v2) is seeded ONLY on SEED_PROMPTS.
      * PROMPTS_GREEDY_HELD_OUT (2 prompts) NEVER appear in SEED_PROMPTS or T1 and run
        FIRST in each boot (genuinely unseen first-sight greedy).
      * PROMPTS_T1_HELD_OUT (2 prompts) NEVER appear in SEED_PROMPTS or greedy.
      * PROMPTS_T1_DOMAIN (2 prompts) overlap SEED_PROMPTS and are reported separately.
  - Includes a negative control verifying Patch 04's radiance-heat-v2 header rejects a
    mutated fingerprint cleanly before running the A/B rounds.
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

CLEAN_BIN = os.environ.get("CLEAN_RADIANCE_BIN", "/path/to/clean-eff4f5a/build/bin/radiance")
CLEAN_HOME = os.environ.get("CLEAN_RADIANCE_HOME", "/path/to/clean-eff4f5a/build/radiance_home")
PATCHED_BIN = os.environ.get("PATCHED_RADIANCE_BIN", "/path/to/radiance-gfx1030/build/bin/radiance")
PATCHED_HOME = os.environ.get("PATCHED_RADIANCE_HOME", "/path/to/radiance-gfx1030/build/radiance_home")
CONFIG_YAML = os.environ.get("RADIANCE_CONFIG_YAML", "/path/to/qwen4-256k-vision-bench-10g.yaml")
FROZEN_HEAT_V2 = Path(os.environ.get("FROZEN_HEAT_V2_PATH", "/tmp/exp8_heat_v2_frozen.heat"))
PORT = int(os.environ.get("BENCH_PORT", "8080"))
OUT_JSON = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/exp8_clean_tree_baseline_ab.json")
ROUNDS = int(os.environ.get("BENCH_ROUNDS", "3"))

SEED_PROMPTS = [
    "Write a clean Python implementation of Dijkstra shortest path using heapq with type hints.",
    "Implement a thread-safe O(1) LRU cache in Python using doubly linked list and dict.",
    "Explain Rotary Position Embeddings (RoPE) mathematically and provide a concise PyTorch implementation.",
    "Write a compact recursive-descent JSON parser in Python with clean error messages.",
]

# Genuinely held-out greedy prompts: never in SEED_PROMPTS, never in T1, run FIRST per boot.
PROMPTS_GREEDY_HELD_OUT = [
    "Write a concise Rust implementation of a generic red-black tree insertion with clear invariant comments.",
    "Implement a compact C++20 Merkle tree with SHA-256 leaf hashing and inclusion proof verification.",
]

# Genuinely held-out temp=1.0 prompts: never in SEED_PROMPTS, never in greedy.
PROMPTS_T1_HELD_OUT = [
    "Write a concise C++20 lock-free SPSC ring buffer with memory ordering comments.",
    "Write a clean Python B-tree of order 4 supporting search and insertion with type hints.",
]

# Domain-matched temp=1.0 prompts (overlap SEED_PROMPTS; reported separately).
PROMPTS_T1_DOMAIN = [
    "Write a clean Python implementation of Dijkstra shortest path using heapq with type hints.",
    "Implement a thread-safe O(1) LRU cache in Python using doubly linked list and dict.",
]

SWITCHES_OFF = {
    "RADIANCE_EXPERT_PREFETCH": "1",
    "RADIANCE_HEAT_CACHE": "",
    "RADIANCE_R2D_CACHED_MOE_DOWN": "0",
    "RADIANCE_Q4_TP1_PREFETCH": "0",
    "RADIANCE_MOE_SHARED_FIRST_ROWS": "0",
    "RADIANCE_R2D_MOE_IQR_TILE": "0",
    "RADIANCE_R2D_HCF_FUSE256": "0",
    "RADIANCE_R2D_HCF_NORM_SPLIT": "0",
    "RADIANCE_R2D_GQA8_FDOT2_DECODE": "0",
    "RADIANCE_R2D_QSA_SCORE_MX": "0",
    "RADIANCE_R2D_QSA_SELECT_CHAIN": "0",
    "RADIANCE_NGRAM_CACHE": "",
}

ARMS = [
    ("CLEAN_TREE_EFF4F5A", "clean", {}),
    ("PATCHED_SWITCHES_OFF", "patched", SWITCHES_OFF),
    ("PATCH08_ONLY", "patched", {
        **SWITCHES_OFF,
        "RADIANCE_R2D_HCF_FUSE256": "1",
        "RADIANCE_R2D_HCF_NORM_SPLIT": "1",
    }),
    ("PATCHED_STACK_01_08", "patched", {
        **SWITCHES_OFF,
        "RADIANCE_EXPERT_PREFETCH": "0",
        "RADIANCE_HEAT_CACHE": "/tmp/exp8_heat_active.heat",
        "RADIANCE_R2D_CACHED_MOE_DOWN": "1",
        "RADIANCE_Q4_TP1_PREFETCH": "1",
        "RADIANCE_Q4_PF_BLOCKS": "32",
        "RADIANCE_MOE_SHARED_FIRST_ROWS": "32",
        "RADIANCE_R2D_MOE_IQR_TILE": "1",
        "RADIANCE_R2D_HCF_FUSE256": "1",
        "RADIANCE_R2D_HCF_NORM_SPLIT": "1",
    }),
]


def build_clean_env(which_bin, extra):
    """Strip stray parent RADIANCE_* vars so only explicit arm settings take effect."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RADIANCE_")}
    env["RADIANCE_HOME"] = CLEAN_HOME if which_bin == "clean" else PATCHED_HOME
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
    for _ in range(360):
        if proc.poll() is not None:
            raise RuntimeError(f"radiance exited early with {proc.returncode}")
        try:
            r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read().decode())
            if r.get("data"):
                return r["data"][0]["id"]
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("radiance boot timeout")


def post_chat(model_id, prompt, temperature, max_tokens, top_p=None, logprobs=False):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 1
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
    dt = time.monotonic() - t0
    return resp, dt


def seed_and_verify_heat_v2():
    """Seed a fresh radiance-heat-v2 cache on SEED_PROMPTS and verify fingerprint rejection."""
    if FROZEN_HEAT_V2.exists():
        FROZEN_HEAT_V2.unlink()
    env = build_clean_env("patched", {
        **SWITCHES_OFF,
        "RADIANCE_EXPERT_PREFETCH": "0",
        "RADIANCE_HEAT_CACHE": str(FROZEN_HEAT_V2),
        "RADIANCE_R2D_CACHED_MOE_DOWN": "1",
        "RADIANCE_Q4_TP1_PREFETCH": "1",
        "RADIANCE_Q4_PF_BLOCKS": "32",
        "RADIANCE_MOE_SHARED_FIRST_ROWS": "32",
        "RADIANCE_R2D_MOE_IQR_TILE": "1",
        "RADIANCE_R2D_HCF_FUSE256": "1",
        "RADIANCE_R2D_HCF_NORM_SPLIT": "1",
    })
    seed_log = Path("/tmp/exp8_seed_heat_v2.log")
    with open(seed_log, "w") as lf:
        proc = subprocess.Popen([PATCHED_BIN, "--config", CONFIG_YAML], env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            mid = wait_ready(proc)
            for p in SEED_PROMPTS:
                post_chat(mid, p, temperature=0.0, max_tokens=220)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
            time.sleep(0.5)
    assert FROZEN_HEAT_V2.exists(), "radiance-heat-v2 file was not created"
    lines = FROZEN_HEAT_V2.read_text().splitlines()
    hdr = lines[0]
    assert hdr.startswith("# radiance-heat-v2 "), f"unexpected header: {hdr}"
    m = re.search(r"fp=([0-9a-f]{16})\s+per_layer_fp=([0-9a-f]{16})", hdr)
    assert m, f"missing fingerprints in header: {hdr}"

    # Negative control: flip one bit in fp and confirm Planner rejects the file cleanly.
    bad_path = Path("/tmp/exp8_heat_v2_badfp.heat")
    bad_fp = f"{int(m.group(1), 16) ^ 1:016x}"
    bad_hdr = hdr.replace(f"fp={m.group(1)}", f"fp={bad_fp}")
    bad_path.write_text("\n".join([bad_hdr] + lines[1:]) + "\n")
    neg_log = Path("/tmp/exp8_negctl_heat_v2.log")
    env_neg = build_clean_env("patched", {
        **SWITCHES_OFF,
        "RADIANCE_EXPERT_PREFETCH": "0",
        "RADIANCE_HEAT_CACHE": str(bad_path),
    })
    with open(neg_log, "w") as lf:
        proc = subprocess.Popen([PATCHED_BIN, "--config", CONFIG_YAML], env=env_neg, stdout=lf, stderr=subprocess.STDOUT)
        try:
            wait_ready(proc)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
            time.sleep(0.5)
    neg_txt = neg_log.read_text(errors="replace")
    rejected = ("heat cache: ignoring" in neg_txt) and ("heat cache: warm-seeded" not in neg_txt)
    bad_path.unlink(missing_ok=True)
    return {
        "header": hdr,
        "entries": len(lines) - 1,
        "mutated_fp_rejected": rejected,
    }


def extract_tok_lps(resp):
    ch = resp["choices"][0]
    lp = ch.get("logprobs") or {}
    content = lp.get("content") or []
    toks = [x.get("token", "") for x in content]
    lps = [float(x.get("logprob", 0.0)) for x in content]
    msg = ch["message"]
    txt = (msg.get("reasoning_content", "") + msg.get("content", ""))
    return toks, lps, txt


def compare_parity(ref_list, cur_list):
    all_exact = True
    max_d_lp = 0.0
    first_diffs = []
    for (rtoks, rlps, rtxt), (ctoks, clps, ctxt) in zip(ref_list, cur_list):
        if rtxt != ctxt or rtoks != ctoks:
            all_exact = False
        n = min(len(rtoks), len(ctoks))
        fd = None
        for i in range(n):
            if rtoks[i] != ctoks[i]:
                fd = i
                break
            d = abs(rlps[i] - clps[i])
            if d > max_d_lp:
                max_d_lp = d
        if fd is None and len(rtoks) != len(ctoks):
            fd = n
        first_diffs.append(fd)
    return all_exact, round(max_d_lp, 6), first_diffs


def main():
    print("=== PHASE 0: Seeding radiance-heat-v2 & verifying fingerprint rejection ===", flush=True)
    heat_v2_check = seed_and_verify_heat_v2()
    print(f"  heat_v2_check: {heat_v2_check}", flush=True)
    assert heat_v2_check["mutated_fp_rejected"], "Mutated heat-v2 fingerprint was NOT rejected!"

    results = {a[0]: [] for a in ARMS}
    ref_clean_greedy = None

    for rd in range(ROUNDS):
        order = ARMS if rd % 2 == 0 else list(reversed(ARMS))
        print(f"=== ROUND {rd + 1}/{ROUNDS} ===", flush=True)
        for name, which_bin, extra in order:
            if extra.get("RADIANCE_HEAT_CACHE"):
                shutil.copy2(FROZEN_HEAT_V2, extra["RADIANCE_HEAT_CACHE"])
            bin_path = CLEAN_BIN if which_bin == "clean" else PATCHED_BIN
            env = build_clean_env(which_bin, extra)
            log_path = f"/tmp/exp8_{name}_r{rd}.log"
            with open(log_path, "w") as lf:
                proc = subprocess.Popen([bin_path, "--config", CONFIG_YAML], env=env, stdout=lf, stderr=subprocess.STDOUT)
                try:
                    mid = wait_ready(proc)
                    r0, _ = post_chat(mid, "Compute 17 * 23 and reply with only the number.", 0.0, 64)
                    math_ans = r0["choices"][0]["message"].get("content", "").strip()

                    # 1) Held-out greedy FIRST (zero prompt-order contamination, logprobs enabled)
                    t0_tps, cur_greedy = [], []
                    for p in PROMPTS_GREEDY_HELD_OUT:
                        resp, dt = post_chat(mid, p, temperature=0.0, max_tokens=260, logprobs=True)
                        t0_tps.append(resp["usage"]["completion_tokens"] / dt)
                        cur_greedy.append(extract_tok_lps(resp))

                    # 2) Held-out temp=1.0 SECOND (never in seed or greedy)
                    t1_ho_tps, t1_ho_toks, t1_ho_secs = [], 0, 0.0
                    for p in PROMPTS_T1_HELD_OUT:
                        resp, dt = post_chat(mid, p, temperature=1.0, top_p=0.95, max_tokens=300)
                        nt = resp["usage"]["completion_tokens"]
                        t1_ho_tps.append(nt / dt)
                        t1_ho_toks += nt
                        t1_ho_secs += dt

                    # 3) Domain-matched temp=1.0 THIRD (overlaps seed prompts; reported separately)
                    t1_dom_tps, t1_dom_toks, t1_dom_secs = [], 0, 0.0
                    for p in PROMPTS_T1_DOMAIN:
                        resp, dt = post_chat(mid, p, temperature=1.0, top_p=0.95, max_tokens=300)
                        nt = resp["usage"]["completion_tokens"]
                        t1_dom_tps.append(nt / dt)
                        t1_dom_toks += nt
                        t1_dom_secs += dt
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    time.sleep(0.5)

            if name == "CLEAN_TREE_EFF4F5A" and ref_clean_greedy is None:
                ref_clean_greedy = cur_greedy
            exact, max_d_lp, first_diffs = (
                compare_parity(ref_clean_greedy, cur_greedy)
                if ref_clean_greedy is not None
                else (True, 0.0, [None, None])
            )
            txt = Path(log_path).read_text(errors="replace")
            m_sl = re.search(r"mover:\s+(\d+)\s+slab slots", txt)
            m_sw = re.search(r"mover:\s+(\d+)\s+dispatches,\s+(\d+)\s+promotions", txt)
            m_hc = re.search(r"heat cache: warm-seeded (\d+)/(\d+)", txt)
            t1_all = t1_ho_tps + t1_dom_tps
            rec = {
                "round": rd + 1,
                "binary": which_bin,
                "math": math_ans,
                "slots": int(m_sl.group(1)) if m_sl else 0,
                "swaps": int(m_sw.group(2)) if m_sw else 0,
                "heat_v2_warm_seeded": int(m_hc.group(1)) if m_hc else 0,
                "greedy_held_out_exact_vs_clean": exact,
                "greedy_held_out_max_d_lp_vs_clean": max_d_lp,
                "greedy_held_out_first_diff": first_diffs,
                "t0_held_out_mean": round(sum(t0_tps) / len(t0_tps), 3),
                "t0_held_out_per": [round(x, 2) for x in t0_tps],
                "t1_held_out_mean": round(sum(t1_ho_tps) / len(t1_ho_tps), 3),
                "t1_held_out_per": [round(x, 2) for x in t1_ho_tps],
                "t1_domain_mean": round(sum(t1_dom_tps) / len(t1_dom_tps), 3),
                "t1_domain_per": [round(x, 2) for x in t1_dom_tps],
                "t1_all_mean": round(sum(t1_all) / len(t1_all), 3),
                "t1_all_agg": round((t1_ho_toks + t1_dom_toks) / (t1_ho_secs + t1_dom_secs), 3),
            }
            results[name].append(rec)
            print(
                f"  {name:22s} r{rd + 1}: math={math_ans!r:5s} exact={str(exact):5s} max_d_lp={max_d_lp:.6f} "
                f"| slots={rec['slots']} swaps={rec['swaps']:4d} hc={rec['heat_v2_warm_seeded']:4d} "
                f"| T0_HO={rec['t0_held_out_mean']:6.2f} | T1_HO={rec['t1_held_out_mean']:6.2f} | T1_DOM={rec['t1_domain_mean']:6.2f}",
                flush=True,
            )

    # Compute summary
    summary = {}
    for name, rows in results.items():
        summary[name] = {
            "rounds": len(rows),
            "t0_held_out_mean": round(statistics.mean(r["t0_held_out_mean"] for r in rows), 2),
            "t0_held_out_median": round(statistics.median(r["t0_held_out_mean"] for r in rows), 2),
            "t1_held_out_mean": round(statistics.mean(r["t1_held_out_mean"] for r in rows), 2),
            "t1_held_out_median": round(statistics.median(r["t1_held_out_mean"] for r in rows), 2),
            "t1_domain_mean": round(statistics.mean(r["t1_domain_mean"] for r in rows), 2),
            "t1_all_mean": round(statistics.mean(r["t1_all_mean"] for r in rows), 2),
            "t1_all_median": round(statistics.median(r["t1_all_mean"] for r in rows), 2),
            "mean_slots": round(statistics.mean(r["slots"] for r in rows), 1),
            "mean_swaps": round(statistics.mean(r["swaps"] for r in rows), 1),
            "all_exact_vs_clean": all(r["greedy_held_out_exact_vs_clean"] for r in rows),
            "max_d_lp_vs_clean": max(r["greedy_held_out_max_d_lp_vs_clean"] for r in rows),
        }

    payload = {
        "experiment": "exp8_clean_tree_baseline_ab",
        "base_commit": "eff4f5a",
        "config_yaml": "qwen4-256k-vision-bench-10g.yaml",
        "rounds": ROUNDS,
        "heat_v2_verification": heat_v2_check,
        "prompt_separation": {
            "seed_prompts": len(SEED_PROMPTS),
            "greedy_held_out_prompts": len(PROMPTS_GREEDY_HELD_OUT),
            "t1_held_out_prompts": len(PROMPTS_T1_HELD_OUT),
            "t1_domain_prompts": len(PROMPTS_T1_DOMAIN),
            "overlap_seed_vs_held_out": 0,
            "overlap_greedy_vs_t1": 0,
            "execution_order_per_boot": ["math_warmup", "greedy_held_out", "t1_held_out", "t1_domain"],
        },
        "summary": summary,
        "rounds_data": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
