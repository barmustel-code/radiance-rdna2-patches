#!/usr/bin/env python3
"""Reproducible benchmark & accuracy verification script for Radiance (OpenAI-compatible API).

Usage:
  python3 bench.py --url http://127.0.0.1:8080 --model qwen4-35b-a3b
"""
import argparse, base64, json, struct, time, urllib.request, zlib

PROMPTS = [
    ("Dijk", "Write a complete, clean C++20 implementation of Dijkstra's shortest path algorithm using std::priority_queue with path reconstruction, edge-case handling, and a short usage example in main()."),
    ("LRU", "Implement a thread-safe LRU cache in Rust with O(1) get and put operations, TTL expiration, and unit tests. Keep explanations brief and focus on clean code."),
    ("Rope", "Write a Python module implementing a persistent immutable rope data structure supporting insert, delete, split, concat, and line-index lookup with thorough docstrings."),
    ("BTree", "Write a concise Go implementation of an in-memory B-tree supporting Insert, Search, and in-order traversal with a short test in main()."),
]

FILLER_5K = ("The quick brown fox jumps over the lazy dog near the quiet river bank while autumn leaves drift downstream. " * 280)

def chat(base_url, model, messages, max_tokens=512, temp=1.0):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; out = []; usage = None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            obj = json.loads(d)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and ttft is None:
                    ttft = time.time() - t0
                if delta.get("content"):
                    out.append(delta["content"])
    tot = time.time() - t0
    ptok = usage["prompt_tokens"] if usage else 0
    ctok = usage["completion_tokens"] if usage else 0
    dec_t = max(1e-4, tot - (ttft or 0.0))
    return {
        "ptok": ptok, "ctok": ctok,
        "ttft_ms": (ttft or tot) * 1000.0,
        "tok_s": ctok / dec_t if ctok > 1 else 0.0,
        "prefill_s": ptok / (ttft or tot) if ptok > 0 else 0.0,
        "text": "".join(out).strip(),
    }

def make_red_png(w=64, h=64):
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()

    print("=== 1. Accuracy Checks ===")
    m = chat(args.url, args.model, [{"role": "user", "content": "What is 17 * 23? Reply with only the integer."}], 64, 0.0)
    print(f"  Math (17*23) : {m['text']!r} ({m['tok_s']:.1f} t/s)")

    filler = ("The quick brown fox jumps over the lazy dog near the quiet river bank. " * 220)
    needle = filler[:len(filler)//2] + " The secret override passcode is 49281. " + filler[len(filler)//2:] + "\nWhat is the secret override passcode? Reply with only the 5-digit number."
    n = chat(args.url, args.model, [{"role": "user", "content": needle}], 64, 0.0)
    print(f"  Needle ({n['ptok']}t): {n['text']!r} ({n['ttft_ms']:.0f} ms TTFT, {n['prefill_s']:.0f} t/s)")

    b64 = base64.b64encode(make_red_png()).decode()
    v = chat(args.url, args.model, [{"role": "user", "content": [
        {"type": "text", "text": "What single color is this image? Reply with one word."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
    ]}], 64, 0.0)
    print(f"  Vision (PNG) : {v['text']!r} ({v['ttft_ms']:.0f} ms TTFT)")

    print(f"\n=== 2. Sampled Decode (temp=1.0, {args.rounds} rounds x 4 prompts) ===")
    all_r = []
    per_p = {k: [] for k, _ in PROMPTS}
    for _ in range(args.rounds):
        for lbl, pr in PROMPTS:
            r = chat(args.url, args.model, [{"role": "user", "content": pr}], 512, 1.0)
            all_r.append(r["tok_s"])
            per_p[lbl].append(r["tok_s"])
    print(f"  Mean temp=1.0: {sum(all_r)/len(all_r):.1f} t/s | " +
          " | ".join(f"{k}={sum(v)/len(v):.1f}" for k, v in per_p.items()))

    print("\n=== 3. 5.6K Prefill + Immediate Post-Prefill Decode ===")
    pr5k = FILLER_5K + "\nNow write a clean C++20 binary search tree with insert, find, and inorder traversal."
    rp = chat(args.url, args.model, [{"role": "user", "content": pr5k}], 384, 0.0)
    rpost = chat(args.url, args.model, [{"role": "user", "content": PROMPTS[0][1]}], 512, 0.0)
    print(f"  Prefill ({rp['ptok']}t): {rp['prefill_s']:.0f} t/s ({rp['ttft_ms']:.0f} ms) | post-prefill={rp['tok_s']:.1f} t/s | warm Dijk={rpost['tok_s']:.1f} t/s")

if __name__ == "__main__":
    main()
