#!/usr/bin/env python3
"""
Per-patch greedy parity, logprob-diff, and text-diff audit script.

Produces benchmarks/exp7_parity_and_divergence_audit.json:
  1. Single-patch isolation against UPSTREAM_ADAPT (same binary, switches off):
     tests P01, P02, P04, P05, P08_FUSE256, P08_FULL individually, plus
     STACK_01_05, STACK_01_05_08_FUSE, STACK_01_05_08_FULL on the exact two
     exp5 greedy prompts (Dijkstra + C++20 SPSC ring buffer, max_tokens=300,
     temperature=0.0, seed=42, logprobs=true).
  2. Records exact token equality, first differing token index, max |delta logprob|
     before divergence (and overall), and a concise text diff snippet whenever
     greedy output diverges.
  3. Long-context Needle-in-a-Haystack (NIAH) check for Patch 09 at 41.6K and
     168K context (comparing STACK_01_08 vs STACK_01_09).

Notes:
  - Stray parent RADIANCE_* env vars are stripped before each launch.
"""
import difflib
import json
import os
import shutil
import signal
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
OUT_JSON = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/exp7_parity_and_divergence_audit.json")

PROMPTS_T0 = [
    ("dijkstra", "Write a clean Python implementation of Dijkstra shortest path using heapq with type hints."),
    ("ringbuf", "Write a concise C++20 lock-free SPSC ring buffer with memory ordering comments."),
]

ALL_OFF = {
    "RADIANCE_HOST_POOL_COARSE": "1",
    "RADIANCE_PREFILL_RING_SCALE": "1.0",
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

STACK_01_05 = {
    **ALL_OFF,
    "RADIANCE_EXPERT_PREFETCH": "0",
    "RADIANCE_HEAT_CACHE": "/tmp/exp7_heat.heat",
    "RADIANCE_R2D_CACHED_MOE_DOWN": "1",
    "RADIANCE_Q4_TP1_PREFETCH": "1",
    "RADIANCE_Q4_PF_BLOCKS": "32",
    "RADIANCE_MOE_SHARED_FIRST_ROWS": "32",
    "RADIANCE_R2D_MOE_IQR_TILE": "1",
}

SHORT_ARMS = [
    ("UPSTREAM_ADAPT", {**ALL_OFF}),
    ("ONLY_P01_PREFETCH", {**ALL_OFF, "RADIANCE_Q4_TP1_PREFETCH": "1", "RADIANCE_Q4_PF_BLOCKS": "32"}),
    ("ONLY_P01_SHARED", {**ALL_OFF, "RADIANCE_MOE_SHARED_FIRST_ROWS": "32"}),
    ("ONLY_P02", {**ALL_OFF, "RADIANCE_R2D_CACHED_MOE_DOWN": "1"}),
    ("ONLY_P04", {**ALL_OFF, "RADIANCE_EXPERT_PREFETCH": "0", "RADIANCE_HEAT_CACHE": "/tmp/exp7_heat.heat"}),
    ("ONLY_P05", {**ALL_OFF, "RADIANCE_R2D_MOE_IQR_TILE": "1"}),
    ("ONLY_P08_FULL", {**ALL_OFF, "RADIANCE_R2D_HCF_FUSE256": "1", "RADIANCE_R2D_HCF_NORM_SPLIT": "1"}),
    ("STACK_01_05", {**STACK_01_05}),
    ("STACK_01_05_08_FUSE", {**STACK_01_05, "RADIANCE_R2D_HCF_FUSE256": "1"}),
    ("STACK_01_05_08_FULL", {**STACK_01_05, "RADIANCE_R2D_HCF_FUSE256": "1", "RADIANCE_R2D_HCF_NORM_SPLIT": "1"}),
]

CHUNK = (
    "In a lock-free ring buffer for high-frequency telemetry ingestion, each producer reserves a slot "
    "using fetch_add with memory_order_relaxed and publishes readiness via a per-slot sequence counter "
    "with memory_order_release. Consumers spin or back off on memory_order_acquire before reading the "
    "aligned 64-byte payload. Cache-line bouncing across NUMA nodes is minimized by padding head and tail "
    "indices onto separate 128-byte boundaries to defeat spatial hardware prefetchers on Zen4 and RDNA2. "
)


def make_niah_prompt(n_sec: int, needle_pos: int, code: str) -> str:
    parts = []
    for i in range(n_sec):
        parts.append(f"Section {i}: {CHUNK} Marker m_{i*17+3} chk_{i*97%997}.\n")
        if i == needle_pos:
            parts.append(f"CRITICAL TELEMETRY OVERRIDE KEY: The vault recovery passphrase is {code}. Remember it verbatim.\n")
    return (
        "Read the following technical manual carefully.\n\n"
        + "".join(parts)
        + "\nQuestion: What is the exact vault recovery passphrase stated in the CRITICAL TELEMETRY OVERRIDE KEY? "
          "Reply with ONLY the exact passphrase string."
    )


def build_clean_env(extra: dict) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RADIANCE_")}
    env["RADIANCE_HOME"] = RADIANCE_HOME
    env.setdefault("LD_LIBRARY_PATH", "/opt/rocm/lib")
    for k, v in extra.items():
        if v == "":
            env.pop(k, None)
        else:
            env[k] = str(v)
    return env


def run_server_batch(arm_name: str, extra: dict, calls: list) -> dict:
    if FROZEN_HEAT.exists():
        shutil.copyfile(FROZEN_HEAT, "/tmp/exp7_heat.heat")
    env = build_clean_env(extra)
    log_path = f"/tmp/exp7_{arm_name}.log"
    logf = open(log_path, "w")
    proc = subprocess.Popen(
        [RADIANCE_BIN, "--config", CONFIG_YAML],
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
    )
    out = {}
    try:
        model_id = None
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2) as r:
                    model_id = json.loads(r.read())["data"][0]["id"]
                    break
            except Exception:
                time.sleep(0.5)
        if not model_id:
            raise RuntimeError(f"{arm_name} failed to start (see {log_path})")

        for tag, prompt, max_toks, want_lp in calls:
            body = json.dumps({
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": max_toks,
                "logprobs": want_lp,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=360) as resp:
                d = json.loads(resp.read())
            msg = d["choices"][0]["message"]
            lp_list = (d["choices"][0].get("logprobs") or {}).get("content", [])
            out[tag] = {
                "prompt_tokens": d["usage"]["prompt_tokens"],
                "completion_tokens": d["usage"]["completion_tokens"],
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or "",
                "tokens": [x["token"] for x in lp_list] if want_lp else [],
                "logprobs": [x["logprob"] for x in lp_list] if want_lp else [],
            }
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        logf.close()
    return out


def compare_outputs(ref: dict, cand: dict) -> dict:
    n = min(len(ref["tokens"]), len(cand["tokens"]))
    first_tok_diff = next((i for i in range(n) if ref["tokens"][i] != cand["tokens"][i]), -1)
    if first_tok_diff == -1 and len(ref["tokens"]) != len(cand["tokens"]):
        first_tok_diff = n
    pre_n = first_tok_diff if first_tok_diff >= 0 else n
    max_dlp_pre = max((abs(a - b) for a, b in zip(ref["logprobs"][:pre_n], cand["logprobs"][:pre_n])), default=0.0)
    max_dlp_all = max((abs(a - b) for a, b in zip(ref["logprobs"][:n], cand["logprobs"][:n])), default=0.0)
    text_ref = ref["reasoning"] + "\n---\n" + ref["content"]
    text_cand = cand["reasoning"] + "\n---\n" + cand["content"]
    exact_text = (text_ref == text_cand)
    diff_lines = []
    if not exact_text:
        diff_lines = list(difflib.unified_diff(
            text_ref.splitlines(), text_cand.splitlines(),
            fromfile="ref", tofile="cand", n=1, lineterm="",
        ))[:24]
    return {
        "tokens_checked": n,
        "exact_tokens": first_tok_diff == -1,
        "exact_text": exact_text,
        "first_diff_token_idx": first_tok_diff,
        "ref_tok_at_diff": ref["tokens"][first_tok_diff] if 0 <= first_tok_diff < len(ref["tokens"]) else None,
        "cand_tok_at_diff": cand["tokens"][first_tok_diff] if 0 <= first_tok_diff < len(cand["tokens"]) else None,
        "max_d_lp_before_diff": round(max_dlp_pre, 6),
        "max_d_lp_all": round(max_dlp_all, 6),
        "diff_excerpt": diff_lines,
    }


def main() -> None:
    short_calls = [(tag, p, 300, True) for tag, p in PROMPTS_T0]
    raw_short = {}
    for arm_name, extra in SHORT_ARMS:
        print(f"Running short-context parity arm: {arm_name} ...", flush=True)
        raw_short[arm_name] = run_server_batch(arm_name, extra, short_calls)

    vs_upstream = {}
    for arm_name, _ in SHORT_ARMS[1:]:
        vs_upstream[arm_name] = {
            tag: compare_outputs(raw_short["UPSTREAM_ADAPT"][tag], raw_short[arm_name][tag])
            for tag, _ in PROMPTS_T0
        }
        print(
            f"  vs UPSTREAM_ADAPT | {arm_name:20s} | "
            + " | ".join(
                f"{tag}: eq={v['exact_tokens']} diff@{v['first_diff_token_idx']} max_dlp={v['max_d_lp_before_diff']:.6f}"
                for tag, v in vs_upstream[arm_name].items()
            ),
            flush=True,
        )

    p08_vs_stack0105 = {}
    for arm_name in ("STACK_01_05_08_FUSE", "STACK_01_05_08_FULL"):
        p08_vs_stack0105[arm_name] = {
            tag: compare_outputs(raw_short["STACK_01_05"][tag], raw_short[arm_name][tag])
            for tag, _ in PROMPTS_T0
        }
        print(
            f"  vs STACK_01_05    | {arm_name:20s} | "
            + " | ".join(
                f"{tag}: eq={v['exact_tokens']} diff@{v['first_diff_token_idx']} max_dlp={v['max_d_lp_before_diff']:.6f}"
                for tag, v in p08_vs_stack0105[arm_name].items()
            ),
            flush=True,
        )

    # Long-context Needle-in-a-Haystack check for Patch 09 at 41.6K and 168K
    niah_cases = [
        ("niah_41k_early", make_niah_prompt(360, 60, "COBALT-FALCON-7492"), "COBALT-FALCON-7492"),
        ("niah_41k_mid",   make_niah_prompt(360, 180, "AMBER-QUARTZ-3819"), "AMBER-QUARTZ-3819"),
        ("niah_41k_late",  make_niah_prompt(360, 310, "VERDANT-PRISM-6054"), "VERDANT-PRISM-6054"),
        ("niah_168k_mid",  make_niah_prompt(1440, 720, "OBSIDIAN-COMET-9127"), "OBSIDIAN-COMET-9127"),
    ]
    niah_calls = [(tag, p, 256, False) for tag, p, _ in niah_cases]
    p09_arms = [
        ("STACK_01_08", {**STACK_01_05, "RADIANCE_R2D_HCF_FUSE256": "1", "RADIANCE_R2D_HCF_NORM_SPLIT": "1"}),
        ("STACK_01_09", {
            **STACK_01_05,
            "RADIANCE_R2D_HCF_FUSE256": "1",
            "RADIANCE_R2D_HCF_NORM_SPLIT": "1",
            "RADIANCE_R2D_GQA8_FDOT2_DECODE": "1",
            "RADIANCE_R2D_QSA_SCORE_MX": "1",
            "RADIANCE_R2D_QSA_SELECT_CHAIN": "1",
        }),
    ]
    niah_results = {}
    for arm_name, extra in p09_arms:
        print(f"Running long-context NIAH arm: {arm_name} ...", flush=True)
        res = run_server_batch(f"niah_{arm_name}", extra, niah_calls)
        niah_results[arm_name] = {}
        for tag, _, expected in niah_cases:
            c = res[tag]["content"].strip()
            r_txt = res[tag]["reasoning"]
            passed = (expected in c) or (expected in r_txt and expected in c)
            exact_pass = (expected in c)
            niah_results[arm_name][tag] = {
                "prompt_tokens": res[tag]["prompt_tokens"],
                "expected": expected,
                "content": c[:120],
                "pass": exact_pass,
            }
            print(f"  NIAH {arm_name:11s} {tag:14s} ({res[tag]['prompt_tokens']} tok): pass={exact_pass} got={c[:60]!r}", flush=True)

    payload = {
        "protocol": {
            "temperature": 0.0,
            "seed": 42,
            "max_tokens_short": 300,
            "prompts_short": [t for t, _ in PROMPTS_T0],
            "niah_contexts": ["41.6K (early/mid/late needle)", "168K (mid needle)"],
        },
        "vs_UPSTREAM_ADAPT": vs_upstream,
        "patch08_vs_STACK_01_05": p08_vs_stack0105,
        "patch09_longctx_niah": niah_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
