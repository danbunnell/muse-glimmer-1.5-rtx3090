#!/usr/bin/env python3
"""Probe exact context depth curve (prefill, decode-at-depth, 3-needle recall, peak VRAM) on an OpenAI endpoint."""
import argparse, json, random, string, subprocess, threading, time, urllib.request
from pathlib import Path
from tokenizers import Tokenizer

WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()


def build_exact_doc(tok, target_tokens, seed):
    rng = random.Random(seed)
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(3)]
    sample = " ".join(rng.choice(WORDS) for _ in range(1000))
    tpw = len(tok.encode(sample, add_special_tokens=False).ids) / 1000.0
    n_words = max(100, int((target_tokens - 160) / tpw))
    words = [rng.choice(WORDS) for _ in range(n_words)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / 4)
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "
    q = (
        "\n\nList all three secret codes (number 1, 2, and 3) from the document above, "
        "then write a 250-word technical summary of how sliding-window plus global attention saves KV cache memory."
    )
    return head + " ".join(words) + q, codes


def probe_vram(stop_ev, peak):
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"], text=True, timeout=5
            ).strip()
            used, free, temp, pwr = [p.strip() for p in out.split(",")]
            used_i = int(used)
            if used_i > peak["vram_mib"]:
                peak["vram_mib"] = used_i
                peak["free_mib"] = int(free)
            peak["temp_c"] = max(peak["temp_c"], int(temp))
            peak["power_w"] = max(peak["power_w"], float(pwr))
        except Exception:
            pass
        stop_ev.wait(1.0)


def run_one(endpoint, model, tok, target_tokens, seed, max_tokens=256, reasoning_effort="low"):
    prompt, codes = build_exact_doc(tok, target_tokens, seed)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    peak = {"vram_mib": 0, "free_mib": 99999, "temp_c": 0, "power_w": 0.0}
    stop_ev = threading.Event()
    th = threading.Thread(target=probe_vram, args=(stop_ev, peak), daemon=True)
    th.start()
    t0 = time.monotonic()
    t_first = None
    chunks = []
    usage = {}
    err = None
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                ev = json.loads(d)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
                    if piece:
                        if t_first is None:
                            t_first = time.monotonic()
                        chunks.append(piece)
    except Exception as e:
        err = repr(e)
    t_end = time.monotonic()
    stop_ev.set()
    th.join(timeout=3)
    text = "".join(chunks)
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens") or len(tok.encode(text, add_special_tokens=False).ids)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    dec_s = (t_end - t_first) if t_first else 0.0
    hits = sum(c in text for c in codes)
    res = {
        "target_tokens": target_tokens,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 2),
        "prefill_tps": round(pt / ttft, 1) if pt and ttft > 0 else None,
        "decode_tps": round((ct - 1) / dec_s, 2) if ct and ct > 1 and dec_s > 0 else None,
        "retrieval": f"{hits}/{len(codes)}",
        "codes": codes,
        "peak_vram_mib": peak["vram_mib"],
        "min_free_mib": peak["free_mib"],
        "max_temp_c": peak["temp_c"],
        "max_power_w": peak["power_w"],
        "error": err,
    }
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Muse-Glimmer-1.5-30B-exl3-4.0bpw")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--depths", default="500000,900000")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    results = []
    for idx, d in enumerate(int(x) for x in args.depths.split(",")):
        r = run_one(args.endpoint, args.model, tok, d, seed=100 + idx, reasoning_effort=args.reasoning_effort)
        results.append(r)
        if r["error"]:
            break
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
