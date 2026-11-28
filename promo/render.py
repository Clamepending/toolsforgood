"""Render a 1080p promo video: real sped-up footage with the Checklist sidebar ticking off steps.

    uv run python promo/render.py                    # -> out/checklist-promo.mp4
    uv run python promo/render.py --still 9.0        # one frame as PNG, for checking layout

Check-off times are hand-marked (like the landing page), so the on-screen note says so.
"""
import argparse
import math
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "site/public/clips/sandwich.mp4"
OUT = ROOT / "out"

W, H, FPS = 1920, 1080, 30
T0 = 2.4                                   # footage starts after the chat/checklist intro
STEPS = [(2.9, "Peel the cucumber"), (5.4, "Slice the cucumber"), (6.8, "Lay out two slices of bread"),
         (9.7, "Add the cheese"), (12.5, "Add the cucumber slices"), (14.4, "Close the sandwich")]
CLIP_DUR = 14.79
END_CARD = T0 + CLIP_DUR + 1.7             # crossfade to the end card
TOTAL = END_CARD + 3.6
USER_MSG = "I'm making a cheese and cucumber sandwich"
BOT_MSG = "Here's your checklist. I'll tick steps off as I see them."

# palette (matches the app/site in dark mode)
BG = (0, 0, 0)
WINDOW = (28, 28, 30)
BAR = (44, 44, 46)
SEP = (56, 56, 60)
TEXT = (245, 245, 247)
SECONDARY = (161, 161, 166)
TERTIARY = (99, 99, 102)
BLUE = (41, 151, 255)
GREEN = (48, 209, 88)
BUBBLE = (44, 44, 46)

# layout
WIN = (80, 150, 1840, 925)                 # window box
VID = (100, 214, 1300, 889)                # 1200x675 footage box
SIDE = (1320, 214, 1820, 889)              # sidebar
ROW_Y0, ROW_H = SIDE[1] + 96, 62

SFNS = "/System/Library/Fonts/SFNS.ttf"


@lru_cache(None)
def font(size, weight=400):
    f = ImageFont.truetype(SFNS, size)
    f.set_variation_by_axes([100, max(17, min(size, 96)), 400, weight])
    return f


@lru_cache(None)
def rrect_mask(w, h, r, ss=4):
    m = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], r * ss, fill=255)
    return m.resize((w, h), Image.LANCZOS)


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_back(x, k=1.9):
    x = clamp(x)
    return 1 + (k + 1) * (x - 1) ** 3 + k * (x - 1) ** 2


def fill_rrect(img, box, r, color, alpha=1.0):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    w, h = x1 - x0, y1 - y0
    if alpha <= 0 or w <= 0 or h <= 0:
        return
    mask = rrect_mask(w, h, r)
    if alpha < 1:
        mask = mask.point(lambda v: int(v * alpha))
    img.paste(Image.new("RGB", (w, h), color), (x0, y0), mask)


def text(img, xy, s, size, weight=400, color=TEXT, alpha=1.0, anchor="la"):
    if alpha <= 0:
        return
    if alpha >= 1:
        ImageDraw.Draw(img).text(xy, s, font=font(size, weight), fill=color, anchor=anchor)
        return
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text(xy, s, font=font(size, weight), fill=color + (int(255 * alpha),), anchor=anchor)
    img.paste(layer, (0, 0), layer)


def wrap(s, size, weight, max_w):
    words, lines, cur = s.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if font(size, weight).getlength(trial) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def glass(img, box, r):
    """Frosted pill over the footage: blur + darken what's underneath."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    region = img.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(14))
    region = Image.blend(region, Image.new("RGB", region.size, (30, 30, 32)), 0.58)
    img.paste(region, (x0, y0), rrect_mask(x1 - x0, y1 - y0, r))


@lru_cache(4096)
def check_icon(size, fill_scale, tick, ring):
    """Circle check, drawn at 4x and downsampled. fill_scale/tick are 0..1 (quantized by caller)."""
    ss = 4
    S = size * ss
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = S / 2
    if fill_scale < 1:
        col, wdt = ((BLUE, 2.6) if ring == "blue" else (TERTIARY, 2.0))
        rr = S / 2 - wdt * ss / 2 - 1
        d.ellipse([c - rr, c - rr, c + rr, c + rr], outline=col, width=int(wdt * ss))
    if fill_scale > 0:
        rr = (S / 2) * fill_scale
        d.ellipse([c - rr, c - rr, c + rr, c + rr], fill=GREEN)
    if tick > 0:
        pts = [(6.8, 11.3), (9.7, 14.2), (15.3, 8.2)]
        pts = [(x / 22 * S, y / 22 * S) for x, y in pts]
        segs = [math.dist(pts[0], pts[1]), math.dist(pts[1], pts[2])]
        left = tick * sum(segs)
        path = [pts[0]]
        for (a, b), L in zip(zip(pts, pts[1:]), segs):
            if left <= 0:
                break
            f = min(1, left / L)
            path.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
            left -= L
        lw = int(2.4 / 22 * S)
        d.line(path, fill="white", width=lw, joint="curve")
        for p in (path[0], path[-1]):
            d.ellipse([p[0] - lw / 2, p[1] - lw / 2, p[0] + lw / 2, p[1] + lw / 2], fill="white")
    return im.resize((size, size), Image.LANCZOS)


def static_base():
    img = Image.new("RGB", (W, H), BG)
    text(img, (W // 2, 88), "A checklist that watches you finish.", 58, 700, anchor="mm")
    fill_rrect(img, WIN, 22, WINDOW)
    # title bar
    bar = Image.new("RGB", (WIN[2] - WIN[0], 46), BAR)
    mask = Image.new("L", bar.size, 0)
    mask.paste(rrect_mask(bar.size[0], 46 + 30, 22).crop((0, 0, bar.size[0], 46)))
    img.paste(bar, (WIN[0], WIN[1]), mask)
    d = ImageDraw.Draw(img)
    d.line([(WIN[0], WIN[1] + 46), (WIN[2], WIN[1] + 46)], fill=(20, 20, 22), width=1)
    for i, col in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
        cx, cy = WIN[0] + 26 + i * 22, WIN[1] + 23
        fill_rrect(img, (cx - 7, cy - 7, cx + 7, cy + 7), 7, col)
    # sidebar panel
    fill_rrect(img, SIDE, 18, SEP)
    fill_rrect(img, (SIDE[0] + 1, SIDE[1] + 1, SIDE[2] - 1, SIDE[3] - 1), 17, (0, 0, 0))
    text(img, (SIDE[0] + 26, SIDE[1] + 52), "Steps", 40, 700, anchor="ls")
    text(img, (W // 2, 975), "checklist.vibe-research.net", 30, 500, color=TEXT, anchor="mm")
    text(img, (W // 2, 1018), "Real footage at 32× speed · check-off timing illustrated", 21, 400, color=TERTIARY, anchor="mm")
    return img


class Footage:
    def __init__(self, path, w, h):
        self.w, self.h = w, h
        self.p = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
             f"fps={FPS},scale={w}:{h}:flags=lanczos,unsharp=5:5:0.7:5:5:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE)
        self.idx, self.frame = -1, None

    def get(self, i):
        while self.idx < i:
            buf = self.p.stdout.read(self.w * self.h * 3)
            if len(buf) < self.w * self.h * 3:
                break  # past the end: hold the last frame
            self.frame = Image.frombytes("RGB", (self.w, self.h), buf)
            self.idx += 1
        return self.frame


def done_times():
    return [T0 + s for s, _ in STEPS]


def draw_sidebar(img, t):
    dts = done_times()
    n_done = sum(t >= x for x in dts)
    x0, x1 = SIDE[0] + 12, SIDE[2] - 12
    # count
    text(img, (SIDE[2] - 26, SIDE[1] + 52), f"{n_done} of {len(STEPS)}", 24, 400, SECONDARY, anchor="rs")
    for k, (_, label) in enumerate(STEPS):
        appear = ease_out((t - (1.35 + k * 0.08)) / 0.45)
        if appear <= 0:
            continue
        y = ROW_Y0 + k * ROW_H + (1 - appear) * 14
        # current-row highlight fades in once the previous step is done
        start_cur = 2.1 if k == 0 else dts[k - 1] + 0.15
        cur_a = ease_out((t - start_cur) / 0.3) * (1 - ease_out((t - dts[k]) / 0.25)) * appear
        if cur_a > 0.01:
            fill_rrect(img, (x0, y, x1, y + ROW_H - 6), 14, tuple(int(c * 0.14) for c in BLUE), cur_a)
        p = t - dts[k]
        if 0 <= p < 1.2:  # green glow on check-off
            fill_rrect(img, (x0, y, x1, y + ROW_H - 6), 14, tuple(int(c * 0.26) for c in GREEN), (1 - p / 1.2) ** 1.5)
        if k > 0 and cur_a < 0.5:
            ImageDraw.Draw(img).line([(SIDE[0] + 72, y - 3), (SIDE[2] - 24, y - 3)], fill=(28, 28, 30), width=1)
        ring = "blue" if cur_a > 0.5 else "gray"
        if p >= 0:  # fill springs in (overshoots past full size), then the tick draws
            s_ = ease_back(p / 0.42)
            tk = round(clamp((p - 0.16) / 0.26), 2)
            icon = check_icon(30 if s_ <= 1 else int(round(30 * s_)), round(min(s_, 1.0), 2), tk, ring)
        else:
            icon = check_icon(30, 0.0, 0.0, ring)
        ix = SIDE[0] + 26 + 15 - icon.size[0] // 2
        iy = int(y + (ROW_H - 6) / 2 - icon.size[1] / 2)
        if appear < 1:
            icon = icon.copy()
            icon.putalpha(icon.getchannel("A").point(lambda v: int(v * appear)))
        img.paste(icon, (ix, iy), icon)
        # label + strike-through
        dim = ease_out((p - 0.1) / 0.4) if p >= 0 else 0
        col = tuple(int(TEXT[i] * (1 - dim) + SECONDARY[i] * dim) for i in range(3))
        ty = y + (ROW_H - 6) / 2
        text(img, (SIDE[0] + 72, ty), label, 25, 500 if cur_a > 0.5 else 400, col, alpha=appear * (1 - 0.35 * dim), anchor="lm")
        if p > 0.12:
            L = font(25, 400).getlength(label) + 6
            f = ease_out((p - 0.12) / 0.38)
            ImageDraw.Draw(img).line([(SIDE[0] + 69, ty + 1), (SIDE[0] + 69 + L * f, ty + 1)], fill=SECONDARY, width=2)
    # chat bubbles, anchored to the bottom
    pad, maxw = 18, 330
    by = SIDE[3] - 22
    bubbles = [(BOT_MSG, False, 0.95), (USER_MSG, True, 0.25)]
    for msg, mine, at in bubbles:
        lines = wrap(msg, 22, 400, maxw)
        lh = 29
        bw = int(max(font(22).getlength(l) for l in lines)) + pad * 2
        bh = lh * len(lines) + 24
        a = ease_out((t - at) / 0.4)
        off = (1 - a) * 16
        bx = SIDE[2] - 20 - bw if mine else SIDE[0] + 20
        top = by - bh + off
        if a > 0:
            fill_rrect(img, (bx, top, bx + bw, top + bh), 20, BLUE if mine else BUBBLE, a)
            for i, l in enumerate(lines):
                text(img, (bx + pad, top + 12 + i * lh), l, 22, 400, (255, 255, 255) if mine else TEXT, alpha=a)
        by = by - bh - 12


def draw_video_overlays(img, t):
    dts = done_times()
    n_done = sum(t >= x for x in dts)
    # top pills
    glass(img, (VID[0] + 18, VID[1] + 18, VID[0] + 178, VID[1] + 60), 21)
    fill_rrect(img, (VID[0] + 34, VID[1] + 33, VID[0] + 46, VID[1] + 45), 6, GREEN)
    text(img, (VID[0] + 58, VID[1] + 39), "Watching", 22, 500, anchor="lm")
    glass(img, (VID[2] - 168, VID[1] + 18, VID[2] - 18, VID[1] + 60), 21)
    text(img, (VID[2] - 93, VID[1] + 39), "32× speed", 22, 500, (230, 230, 235), anchor="mm")
    # caption: current step
    cap_a = ease_out((t - 2.0) / 0.4) * (1 - ease_out((t - dts[-1]) / 0.3))
    if cap_a > 0.01 and n_done < len(STEPS):
        label = STEPS[n_done][1]
        w = int(max(font(32, 600).getlength(label), 140)) + 64
        cx, by = (VID[0] + VID[2]) // 2, VID[3] - 26
        box = (cx - w // 2, by - 92, cx + w // 2, by)
        if cap_a >= 0.99:
            glass(img, box, 22)
            text(img, (cx, by - 64), f"Step {n_done + 1} of {len(STEPS)}", 19, 500, (200, 200, 205), anchor="mm")
            text(img, (cx, by - 30), label, 32, 600, anchor="mm")
        else:
            layer = img.copy()
            glass(layer, box, 22)
            text(layer, (cx, by - 64), f"Step {n_done + 1} of {len(STEPS)}", 19, 500, (200, 200, 205), anchor="mm")
            text(layer, (cx, by - 30), label, 32, 600, anchor="mm")
            img.paste(Image.blend(img, layer, cap_a))
    # all-done seal
    p = t - (dts[-1] + 0.45)
    if 0 <= p < 1.9:
        s = ease_back(p / 0.5, 1.6)
        a = 1 - ease_out((p - 1.4) / 0.5)
        size = max(2, int(170 * s))
        icon = check_icon(size, 1.0, round(clamp((p - 0.22) / 0.3), 2), "gray")
        if a < 1:
            icon = icon.copy()
            icon.putalpha(icon.getchannel("A").point(lambda v: int(v * a)))
        cx, cy = (VID[0] + VID[2]) // 2, (VID[1] + VID[3]) // 2
        shadow = Image.new("RGBA", (size + 80, size + 80), (0, 0, 0, 0))
        ImageDraw.Draw(shadow).ellipse([40, 52, size + 40, size + 52], fill=(0, 0, 0, int(110 * a)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(18))
        img.paste(shadow, (cx - size // 2 - 40, cy - size // 2 - 40), shadow)
        img.paste(icon, (cx - size // 2, cy - size // 2), icon)


@lru_cache(1)
def end_card():
    img = Image.new("RGB", (W, H), BG)
    # app icon: white rounded square with a green check
    S = 200
    icon = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    icon.paste(Image.new("RGB", (S, S), (255, 255, 255)), (0, 0), rrect_mask(S, S, 46))
    chk = check_icon(118, 1.0, 1.0, "gray")
    icon.paste(chk, ((S - 118) // 2, (S - 118) // 2), chk)
    img.paste(icon, (W // 2 - S // 2, 250), icon)
    text(img, (W // 2, 560), "Checklist", 92, 700, anchor="mm")
    text(img, (W // 2, 645), "Tell it what you're doing. Your camera ticks off each step.", 34, 400, SECONDARY, anchor="mm")
    text(img, (W // 2, 760), "checklist.vibe-research.net", 40, 600, BLUE, anchor="mm")
    text(img, (W // 2, 815), "Free for Mac · the vision model runs on-device", 26, 400, TERTIARY, anchor="mm")
    return img


def render_frame(base, footage, t):
    if t >= END_CARD + 0.5:
        return end_card()
    img = base.copy()
    vt = clamp(t - T0, 0, CLIP_DUR)
    frame = footage.get(int(vt * FPS))
    img.paste(frame, VID[:2], rrect_mask(VID[2] - VID[0], VID[3] - VID[1], 16))
    draw_video_overlays(img, t)
    draw_sidebar(img, t)
    if t >= END_CARD:
        img = Image.blend(img, end_card(), ease_out((t - END_CARD) / 0.5))
    return img


def chime_track(path):
    sr = 48000
    n = int(TOTAL * sr)
    out = np.zeros(n, np.float32)

    def ding(at, freqs, gain=0.22, decay=5.5):
        i0 = int(at * sr)
        ln = int(1.2 * sr)
        tt = np.arange(ln) / sr
        env = np.exp(-decay * tt) * np.clip(tt / 0.004, 0, 1)
        tone = sum(np.sin(2 * np.pi * f * tt) * (0.6 ** j) for j, f in enumerate(freqs))
        seg = (gain * env * tone).astype(np.float32)
        end = min(n, i0 + ln)
        out[i0:end] += seg[: end - i0]

    for x in done_times():
        ding(x + 0.05, [1318.5, 2637.0, 3955.5])          # E6 with overtones
    seal = done_times()[-1] + 0.5
    for j, f in enumerate([1046.5, 1318.5, 1568.0, 2093.0]):  # C6 E6 G6 C7
        ding(seal + j * 0.07, [f, f * 2], gain=0.16, decay=4.0)
    out = np.clip(out, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((out * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", type=float, nargs="*", help="render these times as PNGs instead of a video")
    ap.add_argument("--out", default=str(OUT / "checklist-promo.mp4"))
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    base = static_base()
    if a.still:
        for t in a.still:
            footage = Footage(CLIP, VID[2] - VID[0], VID[3] - VID[1])
            render_frame(base, footage, t).save(OUT / f"promo-{t:05.2f}.png")
            footage.p.kill()
        return
    wav = OUT / "promo-audio.wav"
    chime_track(wav)
    footage = Footage(CLIP, VID[2] - VID[0], VID[3] - VID[1])
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-i", str(wav), "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-profile:v", "high",
         "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", a.out],
        stdin=subprocess.PIPE)
    frames = int(TOTAL * FPS)
    for f in range(frames):
        enc.stdin.write(render_frame(base, footage, f / FPS).tobytes())
        if f % 60 == 0:
            print(f"{f}/{frames}", flush=True)
    enc.stdin.close()
    enc.wait()
    footage.p.kill()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
