"""Run a decision model over every benchmark item and record P(yes) over time.

    uv run python -m bench.run qwen7b-1f            # -> out/bench/runs/qwen7b-1f.json (resumes if present)
    uv run python -m bench.score out/bench/runs/qwen7b-1f.json

Each item is scored on its own: the step becomes active at `from`, and the model is asked about it at
every sampled frame until the window ends (done_hi + TAIL seconds for positives, the clip's end for
negatives). Frames are sampled at the clip's `fps` in video time, which is real time for these clips.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

from PIL import Image

from bench import models

ROOT = Path(__file__).resolve().parents[1]
TASKS = Path(__file__).with_name("tasks.json")
RUNS = ROOT / "out/bench/runs"
TAIL = 20.0          # seconds after done_hi that positives keep being checked (to see late triggers)
CACHE_SIDE = 672     # frames are decoded once at this size; models downsize further


def clip_path(p: str) -> Path:
    p = Path(os.path.expanduser(p))
    return p if p.is_absolute() else ROOT / p


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out)


def decode(path: Path, fps: float) -> list[tuple[float, Image.Image]]:
    """All frames at `fps`, as (t, image). Frame k is the video at t = k / fps."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    w, h = map(int, probe.strip().split(",")[:2])
    s = min(1.0, CACHE_SIDE / max(w, h))
    W, H = round(w * s / 2) * 2, round(h * s / 2) * 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps}:start_time=0,scale={W}:{H}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (W * H * 3)
    return [(k / fps, Image.frombytes("RGB", (W, H), raw[k * W * H * 3:(k + 1) * W * H * 3])) for k in range(n)]


def window(item, dur):
    end = dur if item["done"] is None else min(dur, item["done"][1] + TAIL)
    return item["from"], end


def history_for(frames, k, model, fps):
    """The current frame plus model.context - 1 earlier ones, model.stride seconds apart."""
    step = max(1, round(model.stride * fps))
    idx = [k - i * step for i in range(model.context)][::-1]
    return [frames[max(0, i)] for i in idx]


def throughput(model, frames, question, n=30):
    """Steady-state latency on one frame, after warm-up."""
    hist = frames[-model.context:] if len(frames) >= model.context else frames
    for _ in range(3):
        model.score(hist, question)
    lat = []
    for _ in range(n):
        t = time.perf_counter()
        model.score(hist, question)
        lat.append(time.perf_counter() - t)
    lat.sort()
    return {"n": n, "mean_ms": round(1000 * statistics.mean(lat), 1), "p50_ms": round(1000 * lat[n // 2], 1),
            "p90_ms": round(1000 * lat[int(n * 0.9)], 1), "checks_per_s": round(1 / statistics.mean(lat), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(models.REGISTRY))
    ap.add_argument("--clips", nargs="*", help="only these clip ids")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out or RUNS / f"{a.model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(TASKS.read_text())
    result = json.loads(out.read_text()) if out.exists() else {"items": {}}

    model = models.get(a.model)
    result["model"] = model.info()
    result["machine"] = {"platform": platform.platform(), "chip": subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()}

    for clip in tasks["clips"]:
        if a.clips and clip["id"] not in a.clips:
            continue
        todo = [it for it in clip["items"] if f'{clip["id"]}/{it["step"]}' not in result["items"]]
        if not todo:
            continue
        path = clip_path(clip["path"])
        dur = duration(path)
        t = time.time()
        frames = decode(path, clip["fps"])
        print(f'{clip["id"]}: {len(frames)} frames at {clip["fps"]} fps ({time.time() - t:.0f}s to decode)', flush=True)
        if "throughput" not in result:
            result["throughput"] = throughput(model, frames[:max(1, model.context)], clip["items"][0]["question"])
            print("throughput", result["throughput"], flush=True)
        for it in todo:
            t0, t1 = window(it, dur)
            ts, ps, lat = [], [], []
            for k, (tk, _) in enumerate(frames):
                if tk < t0 or tk > t1:
                    continue
                s = time.perf_counter()
                p = model.score(history_for(frames, k, model, clip["fps"]), it["question"])
                lat.append(round(1000 * (time.perf_counter() - s), 1))
                ts.append(round(tk, 3))
                ps.append(round(p, 5))
            key = f'{clip["id"]}/{it["step"]}'
            result["items"][key] = {**it, "clip": clip["id"], "fps": clip["fps"], "window": [t0, t1],
                                    "t": ts, "p": ps, "latency_ms": lat}
            print(f"  {key}: {len(ts)} checks, median {statistics.median(lat):.0f} ms", flush=True)
            result["model"] = model.info()
            out.write_text(json.dumps(result))
    print("wrote", out)


if __name__ == "__main__":
    main()
