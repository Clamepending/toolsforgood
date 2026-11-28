"""Run the step checker over a video and render an annotated copy.

The model is sampled every --sample seconds (for the probability curves); the
checklist HUD only updates on --tick second boundaries, i.e. exactly what the
live dashboard would have decided at one check every --tick seconds.

    uv run python -m stepcheck.annotate VIDEO.MP4 out/annotated.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .checker import DEFAULT_MODEL, StepChecker, Tracker

GREEN = (90, 200, 90)
YELLOW = (40, 200, 255)
GREY = (150, 150, 150)
WHITE = (240, 240, 240)
SIG_COLORS = [(255, 170, 60), (60, 120, 255), (200, 90, 220)]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_frame_at(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    return frame if ok else None


def analyze(video, sample, model):
    checker = StepChecker(model)
    # read sequentially: seeking in HEVC files snaps to keyframes
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(sample * fps))
    samples = []
    fi = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if fi % step == 0:
            t = fi / fps
            r = checker.check(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            samples.append({"t": round(t, 3), **r})
            print(f"t={t:5.1f}s " + " ".join(f"{k}={v:.2f}" for k, v in r["signals"].items())
                  + f"  ({r['latency']:.1f}s)", flush=True)
        fi += 1
    return samples


def draw_check(img, x, y, s, color):
    cv2.line(img, (x, y + s // 2), (x + s // 3, y + s), color, 4, cv2.LINE_AA)
    cv2.line(img, (x + s // 3, y + s), (x + s, y), color, 4, cv2.LINE_AA)


def render(video, out, samples, tick):
    tracker = Tracker()
    # replay tracker on tick boundaries using the nearest sample
    ticks = []
    for s in samples:
        if abs((s["t"] / tick) - round(s["t"] / tick)) < 1e-6:
            sc = tracker.update(s["signals"], s["t"])
            ticks.append({"t": s["t"], "scores": sc, **{k: list(v) for k, v in
                          {"done_at": tracker.done_at, "armed_at": tracker.armed_at}.items()}})
    labels = [st.label for st in tracker.steps]
    sig_names = list(samples[0]["signals"].keys())

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    W, H = 1280, 720
    PW = 460  # side panel width
    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W + PW, H))

    for fi in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        t = fi / fps
        frame = cv2.resize(frame, (W, H))
        canvas = np.zeros((H, W + PW, 3), np.uint8)
        canvas[:, :W] = frame
        canvas[:, W:] = (28, 28, 28)
        px = W + 24

        # latest tick state
        tk = [k for k in ticks if k["t"] <= t]
        st = tk[-1] if tk else {"done_at": [None] * len(labels), "armed_at": [None] * len(labels), "scores": None}
        cur = next((i for i, d in enumerate(st["done_at"]) if d is None), None)

        cv2.putText(canvas, "TASK CHECKLIST", (px, 44), FONT, 0.8, WHITE, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"t = {t:5.1f}s   check every {tick:g}s", (px, 74), FONT, 0.55, GREY, 1, cv2.LINE_AA)
        y = 120
        for i, lab in enumerate(labels):
            done = st["done_at"][i] is not None
            if i == cur:
                cv2.rectangle(canvas, (px - 10, y - 30), (W + PW - 14, y + 22), (60, 60, 20), -1)
                cv2.rectangle(canvas, (px - 10, y - 30), (W + PW - 14, y + 22), YELLOW, 2)
            if done:
                draw_check(canvas, px, y - 22, 30, GREEN)
                cv2.putText(canvas, lab, (px + 44, y), FONT, 0.75, GREY, 2, cv2.LINE_AA)
                (tw, _), _ = cv2.getTextSize(lab, FONT, 0.75, 2)
                cv2.line(canvas, (px + 44, y - 8), (px + 44 + tw, y - 8), GREY, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"{st['done_at'][i]:.1f}s", (W + PW - 80, y), FONT, 0.55, GREEN, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(canvas, (px, y - 22), (px + 30, y + 8), YELLOW if i == cur else GREY, 2)
                cv2.putText(canvas, lab, (px + 44, y), FONT, 0.75, WHITE if i == cur else GREY, 2, cv2.LINE_AA)
                if i == cur and st["armed_at"][i] is None:
                    cv2.putText(canvas, "waiting for start", (px + 44, y + 18), FONT, 0.45, GREY, 1, cv2.LINE_AA)
            y += 70

        # latest sampled signal values (bars)
        smp = [s for s in samples if s["t"] <= t]
        y = 290
        cv2.putText(canvas, "model P(yes)", (px, y), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
        y += 14
        if smp:
            sig = smp[-1]["signals"]
            for k, name in enumerate(sig_names):
                y += 30
                v = sig[name]
                cv2.putText(canvas, name, (px, y), FONT, 0.5, SIG_COLORS[k], 1, cv2.LINE_AA)
                bx = px + 150
                cv2.rectangle(canvas, (bx, y - 14), (bx + 220, y + 2), (60, 60, 60), -1)
                cv2.rectangle(canvas, (bx, y - 14), (bx + int(220 * v), y + 2), SIG_COLORS[k], -1)
                cv2.putText(canvas, f"{v:.2f}", (bx + 228, y), FONT, 0.5, WHITE, 1, cv2.LINE_AA)

        # timeline plot
        gx0, gy0, gw, gh = px, 470, PW - 50, 200
        cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (50, 50, 50), 1)
        cv2.line(canvas, (gx0, gy0 + gh // 2), (gx0 + gw, gy0 + gh // 2), (55, 55, 55), 1)
        X = lambda tt: gx0 + int(gw * tt / dur)
        Y = lambda v: gy0 + gh - int(gh * v)
        for tt in np.arange(0, dur, max(tick, 1.0)):
            cv2.line(canvas, (X(tt), gy0 + gh), (X(tt), gy0 + gh + 5), GREY, 1)
        for k, name in enumerate(sig_names):
            pts = [(X(s["t"]), Y(s["signals"][name])) for s in samples]
            cv2.polylines(canvas, [np.array(pts, np.int32)], False, SIG_COLORS[k], 2, cv2.LINE_AA)
        for i, d in enumerate(st["done_at"]):
            if d is not None:
                cv2.line(canvas, (X(d), gy0), (X(d), gy0 + gh), GREEN, 2)
        cv2.line(canvas, (X(t), gy0), (X(t), gy0 + gh), WHITE, 1)
        cv2.putText(canvas, "0s", (gx0, gy0 + gh + 22), FONT, 0.45, GREY, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{dur:.0f}s", (gx0 + gw - 26, gy0 + gh + 22), FONT, 0.45, GREY, 1, cv2.LINE_AA)

        vw.write(canvas)
    vw.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "22", str(out)], check=True)
    return ticks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--sample", type=float, default=1.0)
    ap.add_argument("--tick", type=float, default=3.0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--cache", help="json file to reuse/save model outputs")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache) if a.cache else out.with_suffix(".json")
    if cache.exists():
        samples = json.loads(cache.read_text())
    else:
        samples = analyze(a.video, a.sample, a.model)
        cache.write_text(json.dumps(samples, indent=1))
    ticks = render(a.video, out, samples, a.tick)
    for k in ticks:
        print(f"tick t={k['t']:4.1f}s done_at={k['done_at']} armed_at={k['armed_at']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
