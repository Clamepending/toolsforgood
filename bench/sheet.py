"""Contact sheet with timestamps, for annotating done times.

    uv run python -m bench.sheet VIDEO T0 T1 [--n 16] [--cols 8] [--out sheet.jpg]
"""
import argparse
import subprocess

from PIL import Image, ImageDraw, ImageFont


def frames(path, times, width=320):
    for t in times:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
             "-vf", f"scale={width}:-2", "-f", "image2pipe", "-vcodec", "png", "-"],
            capture_output=True, check=True).stdout
        import io
        yield t, Image.open(io.BytesIO(out)).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("t0", type=float)
    ap.add_argument("t1", type=float)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--out", default="sheet.jpg")
    a = ap.parse_args()
    times = [a.t0 + (a.t1 - a.t0) * i / max(1, a.n - 1) for i in range(a.n)]
    ims = list(frames(a.video, times, a.width))
    w, h = ims[0][1].size
    rows = (len(ims) + a.cols - 1) // a.cols
    sheet = Image.new("RGB", (w * a.cols, h * rows), "black")
    font = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", 20)
    for i, (t, im) in enumerate(ims):
        x, y = (i % a.cols) * w, (i // a.cols) * h
        sheet.paste(im, (x, y))
        d = ImageDraw.Draw(sheet)
        d.rectangle([x, y, x + 84, y + 26], fill="black")
        d.text((x + 4, y + 2), f"{t:6.1f}s", font=font, fill="yellow")
    sheet.save(a.out, quality=88)


if __name__ == "__main__":
    main()
