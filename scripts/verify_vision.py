#!/usr/bin/env python3
"""Generate a clean test image with a random code + color shapes and verify OpenAI vision inference."""
import argparse, base64, io, json, time, urllib.request
from PIL import Image, ImageDraw, ImageFont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    img = Image.new("RGB", (640, 240), color=(245, 248, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 140, 140], fill=(220, 40, 40))
    draw.ellipse([170, 20, 290, 140], fill=(30, 160, 60))
    draw.rectangle([20, 165, 620, 225], fill=(20, 30, 60))
    try:
        font = ImageFont.load_default(size=42)
        draw.text((40, 172), "PORTAL-7391", fill=(255, 255, 255), font=font)
    except Exception:
        txt_img = Image.new("RGB", (120, 20), color=(20, 30, 60))
        ImageDraw.Draw(txt_img).text((4, 4), "PORTAL-7391", fill=(255, 255, 255))
        img.paste(txt_img.resize((480, 56), Image.NEAREST), (40, 168))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    endpoint = args.endpoint.rstrip("/")
    mid = args.model
    if not mid:
        models = json.loads(urllib.request.urlopen(f"{endpoint}/v1/models", timeout=15).read())["data"]
        mid = models[0]["id"]

    payload = {
        "model": mid,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What shapes and colors are at the top, and what exact code is printed in white at the bottom?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        "max_tokens": 512,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        f"{endpoint}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        out = json.loads(r.read())
    dt = time.perf_counter() - t0
    msg = out["choices"][0]["message"]
    content = msg.get("content") or ""
    ok = ("7391" in content) and ("red" in content.lower()) and ("green" in content.lower())
    print(json.dumps({
        "ok": ok,
        "wall_s": round(dt, 2),
        "usage": out.get("usage"),
        "reasoning_chars": len(msg.get("reasoning_content") or ""),
        "content": content,
    }, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
