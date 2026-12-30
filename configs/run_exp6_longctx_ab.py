#!/usr/bin/env python3
"""
Matched-config interleaved long-context A/B harness for exp6_qsa_longctx_decode.json.

Compares the already-patched stack (Patches 01+02+04+05+08) against adding Patch 09
(RADIANCE_R2D_GQA8_FDOT2_DECODE=1, RADIANCE_R2D_QSA_SCORE_MX=1,
RADIANCE_R2D_QSA_SELECT_CHAIN=1) on long-context QSA sparse decode:
  - 41.6K context (3 prompts, 100% VRAM-resident inside kv-resident: 49152)
  - 168K context  (2 prompts, deep long context with host-RAM KV streaming)

Also records r2d_selftest --perfqsa scalar vs matrix timings at 64K / 128K / 200K
when SELFTEST_BIN is provided.

Notes:
  - Both arms run the same compiled RADIANCE_BIN with identical adaptive draft config
    and identical cloned frozen expert heat cache (FROZEN_HEAT_PATH).
  - Stray parent RADIANCE_* env vars are stripped before each launch.
"""
import json
import os
import re
import shutil
import signal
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
SELFTEST_BIN = os.environ.get("SELFTEST_BIN", "")
LIBGFX_SO = os.environ.get("LIBGFX_SO", "")
PORT = int(os.environ.get("BENCH_PORT", "8080"))
ROUNDS = int(os.environ.get("BENCH_ROUNDS", "2"))
OUT_JSON = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/exp6_qsa_longctx_decode.json")

CHUNK = (
    "In a lock-free ring buffer for high-frequency telemetry ingestion, each producer reserves a slot "
    "using fetch_add with memory_order_relaxed and publishes readiness via a per-slot sequence counter "
    "with memory_order_release. Consumers spin or back off on memory_order_acquire before reading the "
    "aligned 64-byte payload. Cache-line bouncing across NUMA nodes is minimized by padding head and tail "
    "indices onto separate 128-byte boundaries to defeat spatial hardware prefetchers on Zen4 and RDNA2. "
)

DOC_40K = "Read the following systems reference manual carefully.\n\n" + "".join(
    f"Section {i}: {CHUNK} Marker m_{i*17+3} chk_{i*97%997}.\n" for i in range(360)
)
DOC_160K = "Read the following systems reference manual carefully.\n\n" + "".join(
    f"Section {i}: {CHUNK} Marker m_{i*17+3} chk_{i*97%997}.\n" for i in range(1440)
)

QUESTIONS = [
    ("ringbuf", "Write a production C++20 lock-free SPSC ring buffer with cache-line padding and batch drain."),
    ("dijkstra", "Write an optimized C++20 Dijkstra shortest-path solver using a custom binary heap and flat adjacency array."),
    ("lru", "Write a thread-safe C++20 sharded LRU cache with O(1) lookup, intrusive list, and unit tests."),
]

BASE_STACK = {
    "RADIANCE_HOST_POOL_COARSE": "1",
    "RADIANCE_PREFILL_RING_SCALE": "1.0",
    "RADIANCE_EXPERT_PREFETCH": "0",
    "RADIANCE_HEAT_CACHE": "/tmp/exp6_heat.heat",
    "RADIANCE_R2D_CACHED_MOE_DOWN": "1",
    "RADIANCE_Q4_TP1_PREFETCH": "1",
    "RADIANCE_Q4_PF_BLOCKS": "32",
    "RADIANCE_MOE_SHARED_FIRST_ROWS": "32",
    "RADIANCE_R2D_MOE_IQR_TILE": "1",
    "RADIANCE_R2D_HCF_FUSE256": "1",
    "RADIANCE_R2D_HCF_NORM_SPLIT": "1",
    "RADIANCE_NGRAM_CACHE": "",
}

ARMS = [
    ("STACK_01_08", {
        **BASE_STACK,
        "RADIANCE_R2D_GQA8_FDOT2_DECODE": "0",
        "RADIANCE_R2D_QSA_SCORE_MX": "0",
        "RADIANCE_R2D_QSA_SELECT_CHAIN": "0",
    }),
    ("STACK_01_09", {
        **BASE_STACK,
        "RADIANCE_R2D_GQA8_FDOT2_DECODE": "1",
        "RADIANCE_R2D_QSA_SCORE_MX": "1",
        "RADIANCE_R2D_QSA_SELECT_CHAIN": "1",
    }),
]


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


def run_boot(arm_name: str, extra: dict, rd: int) -> dict:
    if FROZEN_HEAT.exists():
        shutil.copyfile(FROZEN_HEAT, "/tmp/exp6_heat.heat")
    env = build_clean_env(extra)
    log_path = f"/tmp/exp6_{arm_name}_r{rd}.log"
    logf = open(log_path, "w")
    proc = subprocess.Popen(
        [RADIANCE_BIN, "--config", CONFIG_YAML],
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
    )
    rec = {"round": rd, "arm": arm_name, "40K": [], "160K": []}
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
            raise RuntimeError(f"{arm_name} r{rd} failed to start (see {log_path})")

        def call(prompt: str, max_tokens: int) -> dict:
            body = json.dumps({
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "seed": 42 + rd,
                "max_tokens": max_tokens,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=360) as resp:
                return json.loads(resp.read())

        call(DOC_40K + "\nSummarize section 0 in one word.", 1)
        for qname, q in QUESTIONS:
            d = call(DOC_40K + "\n" + q, 300)
            t = d["timings"]
            steps = max(1, t["predicted_n"] - (t.get("draft_n_accepted") or 0))
            row = {
                "prompt": qname,
                "prompt_tokens": d["usage"]["prompt_tokens"],
                "completion_tokens": t["predicted_n"],
                "predicted_ms": round(t["predicted_ms"], 2),
                "tps": round(t["predicted_per_second"], 2),
                "ms_step": round(t["predicted_ms"] / steps, 3),
                "tok_step": round(t["predicted_n"] / steps, 3),
                "draft_n": t.get("draft_n"),
                "draft_n_accepted": t.get("draft_n_accepted"),
            }
            rec["40K"].append(row)
            print(
                f"  r{rd} [{arm_name:11s}] 40K  {qname:8s} ({row['prompt_tokens']}): "
                f"{row['tps']:6.2f} t/s ({row['ms_step']:.2f} ms/step, {row['tok_step']:.3f} tok/step)",
                flush=True,
            )

        call(DOC_160K + "\nSummarize section 0 in one word.", 1)
        for qname, q in QUESTIONS[:2]:
            d = call(DOC_160K + "\n" + q, 300)
            t = d["timings"]
            steps = max(1, t["predicted_n"] - (t.get("draft_n_accepted") or 0))
            row = {
                "prompt": qname,
                "prompt_tokens": d["usage"]["prompt_tokens"],
                "completion_tokens": t["predicted_n"],
                "predicted_ms": round(t["predicted_ms"], 2),
                "tps": round(t["predicted_per_second"], 2),
                "ms_step": round(t["predicted_ms"] / steps, 3),
                "tok_step": round(t["predicted_n"] / steps, 3),
                "draft_n": t.get("draft_n"),
                "draft_n_accepted": t.get("draft_n_accepted"),
            }
            rec["160K"].append(row)
            print(
                f"  r{rd} [{arm_name:11s}] 160K {qname:8s} ({row['prompt_tokens']}): "
                f"{row['tps']:6.2f} t/s ({row['ms_step']:.2f} ms/step, {row['tok_step']:.3f} tok/step)",
                flush=True,
            )
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        logf.close()
    return rec


def run_perfqsa() -> dict:
    if not SELFTEST_BIN or not LIBGFX_SO:
        return {}
    env = {k: v for k, v in os.environ.items() if not k.startswith("RADIANCE_")}
    env.setdefault("LD_LIBRARY_PATH", "/opt/rocm/lib")
    out = {}
    for ctx in (21000, 64000, 128000, 200000):
        for m in (4, 8):
            r = subprocess.run(
                [SELFTEST_BIN, LIBGFX_SO, "--perfqsa", str(ctx), str(m), "30"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            sc_m = re.search(r"scalar form\s+([0-9.]+)\s+us\s+([0-9.]+)\s+GB/s", r.stdout)
            mx_m = re.search(r"matrix form\s+([0-9.]+)\s+us\s+([0-9.]+)\s+GB/s", r.stdout)
            ag_m = re.search(r"rel_l2\s+([0-9.eE+-]+)", r.stdout)
            if sc_m and mx_m:
                sc_us, mx_us = float(sc_m.group(1)), float(mx_m.group(1))
                out[f"ctx{ctx}_M{m}"] = {
                    "scalar_us": sc_us,
                    "scalar_gbs": float(sc_m.group(2)),
                    "matrix_us": mx_us,
                    "matrix_gbs": float(mx_m.group(2)),
                    "speedup": round(sc_us / mx_us, 3),
                    "rel_l2": ag_m.group(1) if ag_m else None,
                }
    return out


def main() -> None:
    per_arm = {name: [] for name, _ in ARMS}
    for rd in range(1, ROUNDS + 1):
        order = ARMS if (rd % 2 == 1) else list(reversed(ARMS))
        for arm_name, extra in order:
            per_arm[arm_name].append(run_boot(arm_name, extra, rd))

    summary = {}
    for ctx in ("40K", "160K"):
        summary[ctx] = {}
        for arm_name, _ in ARMS:
            rows = [x for r in per_arm[arm_name] for x in r[ctx]]
            summary[ctx][arm_name] = {
                "n": len(rows),
                "mean_tps": round(statistics.mean(x["tps"] for x in rows), 2),
                "mean_ms_step": round(statistics.mean(x["ms_step"] for x in rows), 3),
                "mean_tok_step": round(statistics.mean(x["tok_step"] for x in rows), 3),
            }
        b = summary[ctx]["STACK_01_08"]
        p = summary[ctx]["STACK_01_09"]
        summary[ctx]["delta_pct_tps"] = round((p["mean_tps"] / b["mean_tps"] - 1.0) * 100.0, 2)
        summary[ctx]["delta_ms_step"] = round(p["mean_ms_step"] - b["mean_ms_step"], 3)
        summary[ctx]["delta_pct_step_lat"] = round((1.0 - p["mean_ms_step"] / b["mean_ms_step"]) * 100.0, 2)

    payload = {
        "protocol": {
            "rounds": ROUNDS,
            "order": "interleaved AB/BA",
            "temperature": 0.0,
            "max_tokens": 300,
            "same_binary_switches_off_baseline": True,
            "contexts": ["40K (~41.6K tok, 100% VRAM-resident KV)", "168K (~168K tok, host-RAM KV streaming)"],
        },
        "summary": summary,
        "perfqsa_kernel_sweep": run_perfqsa(),
        "rounds": per_arm,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print("\n=== EXP6 SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
