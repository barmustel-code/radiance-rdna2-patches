#!/usr/bin/env python3
"""
Clean 2x2 Factorial + True Single-Factor LOO Ablation (Patch 03 OFF in all arms)
and Fixed 0%-NONE Sampling Consistency Check for radiance-gfx1030.

All arms share:
  - RADIANCE_HOST_POOL_COARSE=1
  - RADIANCE_PREFILL_RING_SCALE=1.0
  - Default q_temp=0.60, q_slope=0.0 (Patch 03 OFF everywhere)

2x2 Factorial + Single-Factor LOO Arms (all run the same RADIANCE_BIN; UPSTREAM_* arms
disable all patch switches via env vars rather than building a separate clean-tree binary):
  1. UPSTREAM_BASE  : switches off   + baseline draft (window:adaptive, block, depth:fixed)
  2. UPSTREAM_ADAPT : switches off   + adaptive draft (window:fixed, traversal, depth:adaptive)
  3. PATCHED_BASE   : P01+P02+P04    + baseline draft (window:adaptive, block, depth:fixed)
  4. PATCHED_ADAPT  : P01+P02+P04    + adaptive draft (window:fixed, traversal, depth:adaptive)
  5. NO_P01         : PATCHED_ADAPT minus Patch 01 only
  6. NO_P02         : PATCHED_ADAPT minus Patch 02 only
  7. NO_P04         : PATCHED_ADAPT minus Patch 04 only

Note on exp2_sampling_consistency.json provenance:
  The shipped exp2 JSON was produced before the UPSTREAM_BASE batched-verify control was
  consolidated into run_sampling() below (the control was originally run in a follow-up
  script and appended under key 'batched_verify_control_UPSTREAM_BASE_vs_PATCHED_ADAPT'
  with '__tail__' tail binning and without UPSTREAM_BASE in 'draft_stats'). Re-running
  this consolidated script writes 'batched_control_tests', includes UPSTREAM_BASE in
  'draft_stats', and uses '__OTHER__' for pooled tail bins.
"""
import collections
import json
import math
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
MODEL_PATH = os.environ.get("RADIANCE_MODEL_PATH", "/path/to/models/swift-qwen4-heretic-iq4r-v4-df2.rad")
FROZEN_HEAT = Path(os.environ.get("FROZEN_HEAT_PATH", "/tmp/val_heat_v1_frozen.heat"))
RUN_HEAT = Path("/tmp/val_heat_v1_run.heat")
PORT = int(os.environ.get("BENCH_PORT", "8080"))
URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/radiance_clean_val")
MODE = sys.argv[2] if len(sys.argv) > 2 else "all"

PROMPTS = [
    ("dijk", "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints and a brief complexity note."),
    ("lru", "Implement a thread-safe O(1) LRU cache in Python using a doubly linked list and hash map, without using OrderedDict."),
    ("rope", "Explain Rotary Position Embeddings (RoPE) mathematically and provide a concise PyTorch implementation."),
    ("btree", "Write a concise Python implementation of an in-memory B-Tree supporting search and insert with node splitting."),
]


def make_yaml(cfg: dict) -> str:
    if cfg.get("num_spec") == 0:
        draft_block = "    num-speculative-tokens: 0\n"
    else:
        draft_window = cfg.get("draft_window", "fixed")
        draft_verify = cfg.get("draft_verify", "traversal")
        draft_depth = cfg.get("draft_depth", "adaptive")
        depth_extra = ""
        if draft_depth == "adaptive":
            depth_extra = f"    draft-depth-min: {cfg.get('draft_depth_min', 2)}\n    draft-depth-stop: {cfg.get('draft_depth_stop', 0.50)}\n"
        draft_block = (
            f"    draft-window: {draft_window}\n"
            f"    draft-coupling: on\n"
            f"    draft-verify: {draft_verify}\n"
            f"    draft-depth: {draft_depth}\n"
            f"{depth_extra}"
        )
    return f"""server:
  host: 127.0.0.1
  port: {PORT}
memory:
  gpu-headroom-mib: 512
  host-headroom-mib: 1024
  queue-reserve: 2
models:
  qwen4-35b-a3b:
    model: {MODEL_PATH}
    tp: 1
    placement: expert_tiered
    weights-disk-tier: false
    host-pool-mib: 16896
    copyless-residents: true
    ngram-placement: disk
    vision-tower-placement: ram
    vision-cache-mib: 512
    kv-cache-dtype: i6r
    max-num-seqs: 1
    max-model-len: 262144
    kv-resident: 49152
    kv-host-tokens: 262144
    checkpoint-slots: 16
    checkpoint-dtype: bf16
    checkpoint-draft-window: true
    prefill-tail-snapshot: off
{draft_block}"""


def kill_radiance():
    subprocess.run(["pkill", "-TERM", "-x", "radiance"], stderr=subprocess.DEVNULL)
    for _ in range(30):
        r = subprocess.run(["pgrep", "-x", "radiance"], capture_output=True)
        if r.returncode != 0:
            break
        time.sleep(0.25)
    subprocess.run(["pkill", "-KILL", "-x", "radiance"], stderr=subprocess.DEVNULL)
    time.sleep(0.5)


def http_json(path: str, payload: dict | None = None, timeout: float = 180.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        URL + path,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_text(path: str, timeout: float = 15.0) -> str:
    with urllib.request.urlopen(URL + path, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_metrics(txt: str) -> dict:
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 2:
            k = parts[0].split("{")[0]
            try:
                out[k] = float(parts[-1])
            except ValueError:
                pass
    return out


def start_server(cfg: dict, tag: str):
    kill_radiance()
    if RUN_HEAT.exists():
        RUN_HEAT.unlink()
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("RADIANCE_"):
            del env[k]
    env["RADIANCE_HOME"] = RADIANCE_HOME
    env["LD_LIBRARY_PATH"] = "/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["RADIANCE_HOST_POOL_COARSE"] = "1"
    env["RADIANCE_PREFILL_RING_SCALE"] = "1.0"
    for k, v in cfg.get("env", {}).items():
        if k == "RADIANCE_HEAT_CACHE" and v == "FROZEN":
            shutil.copy2(FROZEN_HEAT, RUN_HEAT)
            env[k] = str(RUN_HEAT)
        else:
            env[k] = str(v)

    yaml_path = Path(f"/tmp/clean_{tag}.yaml")
    yaml_path.write_text(make_yaml(cfg), encoding="utf-8")
    log_path = Path(f"/tmp/clean_{tag}.log")
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [RADIANCE_BIN, "--config", str(yaml_path)],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    t0 = time.monotonic()
    while time.monotonic() - t0 < 120.0:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"Server {tag} died during boot:\n" + log_path.read_text()[-1500:])
        try:
            r = http_json("/v1/models", timeout=2.0)
            if r.get("data"):
                time.sleep(0.5)
                return proc, log_f, log_path
        except Exception:
            time.sleep(0.4)
    proc.terminate()
    log_f.close()
    raise RuntimeError(f"Server {tag} timed out waiting for /v1/models")


def stop_server(proc, log_f):
    try:
        proc.terminate()
        proc.wait(timeout=12)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        log_f.close()
    except Exception:
        pass
    kill_radiance()


def run_boot(cfg_name: str, cfg: dict, round_idx: int) -> dict:
    tag = f"{cfg_name}_r{round_idx}"
    proc, log_f, log_path = start_server(cfg, tag)
    res = None
    try:
        m0 = parse_metrics(http_text("/metrics"))
        runs = []
        for rep in range(2):
            for pname, prompt in PROMPTS:
                msg = f"[Run {round_idx}.{rep}] {prompt}"
                t0 = time.monotonic()
                resp = http_json("/v1/chat/completions", {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": msg}],
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "max_tokens": 300,
                })
                dt = time.monotonic() - t0
                u = resp.get("usage", {})
                comp = u.get("completion_tokens", 0)
                ptoks = u.get("prompt_tokens", 0)
                runs.append({
                    "rep": rep,
                    "prompt": pname,
                    "prompt_tokens": ptoks,
                    "completion_tokens": comp,
                    "wall_s": round(dt, 4),
                    "e2e_tps": round(comp / dt, 2) if dt > 0 else 0.0,
                })
        m1 = parse_metrics(http_text("/metrics"))
        d_acc = int(round(m1.get("radiance:draft_accepted_total", 0) - m0.get("radiance:draft_accepted_total", 0)))
        d_tot = int(round(m1.get("radiance:draft_tokens_total", 0) - m0.get("radiance:draft_tokens_total", 0)))
        tot_comp = sum(r["completion_tokens"] for r in runs)
        tot_wall = sum(r["wall_s"] for r in runs)
        res = {
            "config": cfg_name,
            "round": round_idx,
            "mean_e2e_tps": round(statistics.mean(r["e2e_tps"] for r in runs), 2),
            "agg_tps": round(tot_comp / tot_wall, 2) if tot_wall > 0 else 0.0,
            "total_comp_tokens": tot_comp,
            "total_wall_s": round(tot_wall, 3),
            "draft_acc": d_acc,
            "draft_tot": d_tot,
            "draft_acc_pct": round(100.0 * d_acc / d_tot, 2) if d_tot > 0 else 0.0,
            "boot_info": {},
            "per_prompt": runs,
        }
    finally:
        stop_server(proc, log_f)
        if res is not None:
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            m_slab = re.search(r"mover:\s*(\d+)\s+slab slots", txt)
            m_held = re.search(r"already held\s+([\d.]+)\s*(MiB|GiB)", txt)
            m_wt = re.search(r"vram_weights\s+([\d.]+)\s*GiB", txt)
            m_hc = re.search(r"heat cache:\s*warm-seeded\s*(\d+)/(\d+)", txt)
            m_disp = re.search(r"heat engine:\s*(\d+)\s+dispatches,\s*(\d+)\s+swaps proposed", txt)
            if m_slab:
                res["boot_info"]["vram_slots"] = int(m_slab.group(1))
            if m_held:
                val = float(m_held.group(1))
                res["boot_info"]["already_held_mib"] = round(val * 1024.0 if m_held.group(2) == "GiB" else val, 1)
            if m_wt:
                res["boot_info"]["vram_weights_gib"] = float(m_wt.group(1))
            if m_hc:
                res["boot_info"]["heat_seeded"] = int(m_hc.group(1))
            if m_disp:
                steps = int(m_disp.group(1)) / 40.0
                res["verify_steps"] = round(steps, 1)
                res["swaps"] = int(m_disp.group(2))
                res["tok_per_step"] = round(res["total_comp_tokens"] / steps, 3) if steps else None
                res["ms_per_step"] = round((res["total_wall_s"] * 1000.0) / steps, 2) if steps else None
                res["drafts_per_step"] = round(res["draft_tot"] / steps, 2) if steps else None
            print(
                f"[{cfg_name:14s} r{round_idx}] mean={res['mean_e2e_tps']:6.2f} agg={res['agg_tps']:6.2f} | "
                f"tok/s={res.get('tok_per_step',0):.3f} ms={res.get('ms_per_step',0):5.2f} | "
                f"drf/s={res.get('drafts_per_step',0):.2f} acc={res['draft_acc_pct']:5.2f}% | "
                f"swp={res.get('swaps',0):4d} slt={res['boot_info'].get('vram_slots','?')} held={res['boot_info'].get('already_held_mib','?')}",
                flush=True,
            )
    return res


PATCHED_ENV = {
    "RADIANCE_EXPERT_PREFETCH": "0",
    "RADIANCE_HEAT_CACHE": "FROZEN",
    "RADIANCE_R2D_CACHED_MOE_DOWN": "1",
    "RADIANCE_Q4_TP1_PREFETCH": "1",
    "RADIANCE_Q4_PF_BLOCKS": "32",
    "RADIANCE_MOE_SHARED_FIRST_ROWS": "32",
}

BASE_DRAFT = {"draft_window": "adaptive", "draft_verify": "block", "draft_depth": "fixed"}
ADAPT_DRAFT = {"draft_window": "fixed", "draft_verify": "traversal", "draft_depth": "adaptive", "draft_depth_min": 2, "draft_depth_stop": 0.50}

def make_cfg(env_dict, draft_dict):
    c = {"env": dict(env_dict)}
    c.update(draft_dict)
    return c

ARMS = {
    "UPSTREAM_BASE":  make_cfg({}, BASE_DRAFT),
    "UPSTREAM_ADAPT": make_cfg({}, ADAPT_DRAFT),
    "PATCHED_BASE":   make_cfg(PATCHED_ENV, BASE_DRAFT),
    "PATCHED_ADAPT":  make_cfg(PATCHED_ENV, ADAPT_DRAFT),
    "NO_P01":         make_cfg({k: v for k, v in PATCHED_ENV.items() if k not in ("RADIANCE_Q4_TP1_PREFETCH", "RADIANCE_Q4_PF_BLOCKS", "RADIANCE_MOE_SHARED_FIRST_ROWS")}, ADAPT_DRAFT),
    "NO_P02":         make_cfg({k: v for k, v in PATCHED_ENV.items() if k != "RADIANCE_R2D_CACHED_MOE_DOWN"}, ADAPT_DRAFT),
    "NO_P04":         make_cfg({k: v for k, v in PATCHED_ENV.items() if k not in ("RADIANCE_EXPERT_PREFETCH", "RADIANCE_HEAT_CACHE")}, ADAPT_DRAFT),
}


def chi2_two_sample(counts_a: dict, counts_b: dict, min_expected: float = 5.0):
    na = sum(counts_a.values())
    nb = sum(counts_b.values())
    ntot = na + nb
    keys = set(counts_a) | set(counts_b)
    tv = 0.5 * sum(abs(counts_a.get(k, 0) / na - counts_b.get(k, 0) / nb) for k in keys)
    main_a, main_b = {}, {}
    other_a = other_b = 0
    for k in sorted(keys):
        ca, cb = counts_a.get(k, 0), counts_b.get(k, 0)
        tot_k = ca + cb
        if (tot_k * na / ntot) >= min_expected and (tot_k * nb / ntot) >= min_expected:
            main_a[k] = ca
            main_b[k] = cb
        else:
            other_a += ca
            other_b += cb
    if other_a + other_b > 0:
        main_a["__OTHER__"] = other_a
        main_b["__OTHER__"] = other_b
    chi2 = 0.0
    for k in main_a:
        ca, cb = main_a[k], main_b[k]
        tot_k = ca + cb
        if tot_k == 0:
            continue
        ea = tot_k * na / ntot
        eb = tot_k * nb / ntot
        chi2 += (ca - ea) ** 2 / ea + (cb - eb) ** 2 / eb
    df = max(1, len(main_a) - 1)

    def gamma_q(a, x):
        if x <= 0:
            return 1.0
        if x < a + 1.0:
            ap, term, s = a, 1.0 / a, 1.0 / a
            for _ in range(500):
                ap += 1.0
                term *= x / ap
                s += term
                if abs(term) < abs(s) * 1e-13:
                    break
            return max(0.0, min(1.0, 1.0 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))))
        b, c, d = x + 1.0 - a, 1.0 / 1e-30, 1.0 / (x + 1.0 - a)
        h = d
        for i in range(1, 500):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-30:
                d = 1e-30
            c = b + an / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            del_ = d * c
            h *= del_
            if abs(del_ - 1.0) < 1e-13:
                break
        return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h))

    return {
        "n_a": na,
        "n_b": nb,
        "bins": len(main_a),
        "df": df,
        "chi2": round(chi2, 4),
        "p_value": round(gamma_q(df / 2.0, chi2 / 2.0), 4),
        "tv_distance": round(tv, 4),
        "top_a": sorted(counts_a.items(), key=lambda kv: -kv[1])[:12],
        "top_b": sorted(counts_b.items(), key=lambda kv: -kv[1])[:12],
    }


def run_sampling(n_samples: int = 1500):
    print(f"\n=== CLEAN SAMPLING CONSISTENCY TEST ({n_samples} draws/arm x 2 populated prompts) ===", flush=True)
    prompts = [
        ("story_cont", "Once upon a time, in a quiet village beside the", 8),
        ("color_list", "List of twenty colors:\n1. red\n2. blue\n3. green\n4. yellow\n5. purple\n6.", 10),
    ]
    s_arms = {
        "DRAFT_OFF": make_cfg(PATCHED_ENV, {"num_spec": 0}),
        "UPSTREAM_BASE": ARMS["UPSTREAM_BASE"],
        "PATCHED_ADAPT": ARMS["PATCHED_ADAPT"],
    }
    arm_data = {}
    for arm_name, cfg in s_arms.items():
        proc, log_f, log_path = start_server(cfg, f"samp_{arm_name}")
        try:
            m0 = parse_metrics(http_text("/metrics"))
            arm_data[arm_name] = {}
            for pname, prompt, max_toks in prompts:
                t0 = time.monotonic()
                samples = []
                for idx in range(n_samples):
                    resp = http_json("/v1/completions", {
                        "model": "qwen4-35b-a3b",
                        "prompt": prompt,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": 0,
                        "max_tokens": max_toks,
                    })
                    samples.append(resp["choices"][0]["text"])
                    if (idx + 1) % 500 == 0:
                        dt = time.monotonic() - t0
                        print(f"  [{arm_name:14s} {pname:10s}] {idx+1}/{n_samples} ({(idx+1)/dt:.1f} req/s)", flush=True)
                arm_data[arm_name][pname] = {"samples": samples, "elapsed_s": round(time.monotonic() - t0, 2)}
            m1 = parse_metrics(http_text("/metrics"))
            d_acc = int(round(m1.get("radiance:draft_accepted_total", 0) - m0.get("radiance:draft_accepted_total", 0)))
            d_tot = int(round(m1.get("radiance:draft_tokens_total", 0) - m0.get("radiance:draft_tokens_total", 0)))
            arm_data[arm_name]["draft_stats"] = {
                "draft_accepted": d_acc,
                "draft_tokens": d_tot,
                "accept_pct": round(100.0 * d_acc / d_tot, 2) if d_tot > 0 else 0.0,
            }
        finally:
            stop_server(proc, log_f)
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            m_d = re.search(r"heat engine:\s*(\d+)\s+dispatches", txt)
            if m_d:
                tot_steps = int(m_d.group(1)) / 40.0
                v_steps = max(1.0, tot_steps - (2 * n_samples))
                arm_data[arm_name]["draft_stats"]["verify_steps"] = round(v_steps, 1)
                arm_data[arm_name]["draft_stats"]["avg_drafts_per_step"] = round(arm_data[arm_name]["draft_stats"]["draft_tokens"] / v_steps, 2)
            print(f"  [{arm_name}] stats: {arm_data[arm_name]['draft_stats']}", flush=True)

    def word_counts(samples, idx):
        c = collections.Counter()
        for s in samples:
            ws = re.findall(r"[A-Za-z']+|[^\sA-Za-z']", s)
            c[ws[idx] if len(ws) > idx else "NONE"] += 1
        return dict(c)

    def color_counts(samples, item_idx):
        c = collections.Counter()
        for s in samples:
            # Extract alpha words (each color item)
            ws = re.findall(r"[A-Za-z]+", s)
            c[ws[item_idx].lower() if len(ws) > item_idx else "NONE"] += 1
        return dict(c)

    summary = {
        "n_samples_per_arm": n_samples,
        "draft_stats": {k: arm_data[k]["draft_stats"] for k in s_arms},
        "tests": {},
    }
    for pos, label in [(0, "story_word1_prefill"), (1, "story_word2_drafted"), (2, "story_word3_drafted"), (3, "story_word4_drafted"), (4, "story_word5_drafted")]:
        r = chi2_two_sample(word_counts(arm_data["DRAFT_OFF"]["story_cont"]["samples"], pos),
                            word_counts(arm_data["PATCHED_ADAPT"]["story_cont"]["samples"], pos))
        summary["tests"][label] = r
        print(f"  {label:24s}: chi2={r['chi2']:7.3f} (df={r['df']:2d}), p={r['p_value']:.4f}, TV={r['tv_distance']:.4f} | NONE_off={dict(r['top_a']).get('NONE',0)} NONE_on={dict(r['top_b']).get('NONE',0)}", flush=True)
    for pos, label in [(0, "color_item1_drafted"), (1, "color_item2_drafted"), (2, "color_item3_drafted")]:
        r = chi2_two_sample(color_counts(arm_data["DRAFT_OFF"]["color_list"]["samples"], pos),
                            color_counts(arm_data["PATCHED_ADAPT"]["color_list"]["samples"], pos))
        summary["tests"][label] = r
        print(f"  {label:24s}: chi2={r['chi2']:7.3f} (df={r['df']:2d}), p={r['p_value']:.4f}, TV={r['tv_distance']:.4f} | NONE_off={dict(r['top_a']).get('NONE',0)} NONE_on={dict(r['top_b']).get('NONE',0)}", flush=True)
    summary["batched_control_tests"] = {}
    for pos, label in [(0, "color_item1_drafted"), (1, "color_item2_drafted"), (2, "color_item3_drafted")]:
        r = chi2_two_sample(color_counts(arm_data["UPSTREAM_BASE"]["color_list"]["samples"], pos),
                            color_counts(arm_data["PATCHED_ADAPT"]["color_list"]["samples"], pos))
        summary["batched_control_tests"][label] = r
        print(f"  [batched ctrl] {label:20s}: chi2={r['chi2']:7.3f} (df={r['df']:2d}), p={r['p_value']:.4f}, TV={r['tv_distance']:.4f}", flush=True)
    return summary


def seed_v1_heat_cache():
    """Run one short warmup boot to produce a valid v1-headered heat cache snapshot."""
    print("=== SEEDING v1-HEADERED HEAT CACHE SNAPSHOT ===", flush=True)
    if RUN_HEAT.exists():
        RUN_HEAT.unlink()
    cfg = make_cfg({k: (str(RUN_HEAT) if k == "RADIANCE_HEAT_CACHE" else v) for k, v in PATCHED_ENV.items()}, ADAPT_DRAFT)
    proc, log_f, log_path = start_server(cfg, "seed_v1")
    try:
        for pname, prompt in PROMPTS:
            http_json("/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": 200,
            })
    finally:
        stop_server(proc, log_f)
    if not RUN_HEAT.exists():
        raise RuntimeError("Failed to generate v1 heat cache on shutdown!")
    shutil.copy2(RUN_HEAT, FROZEN_HEAT)
    first_line = FROZEN_HEAT.read_text().splitlines()[0]
    n_lines = len(FROZEN_HEAT.read_text().splitlines()) - 1
    print(f"Seeded {FROZEN_HEAT}: header='{first_line}', {n_lines} experts", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if MODE in ("all", "seed") or not FROZEN_HEAT.exists():
        seed_v1_heat_cache()

    if MODE in ("all", "ablation"):
        print("\n=== CLEAN 2x2 FACTORIAL + SINGLE-FACTOR LOO (4 ROUNDS x 7 ARMS, PATCH 03 OFF) ===", flush=True)
        names = list(ARMS.keys())
        runs = []
        for r in range(1, 5):
            rot = names[(r - 1) % len(names):] + names[:(r - 1) % len(names)]
            for name in rot:
                res = run_boot(name, ARMS[name], r)
                runs.append(res)
                (OUT_DIR / "clean_2x2_loo.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")

    if MODE in ("all", "sampling"):
        samp = run_sampling(n_samples=1500)
        (OUT_DIR / "clean_sampling.json").write_text(json.dumps(samp, indent=2), encoding="utf-8")

    print("\n=== CLEAN VALIDATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
