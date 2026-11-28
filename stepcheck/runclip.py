"""Run the full pipeline on a recorded video, offline:
the agent (big model) writes the checklist from the first frame + a task
description, then the local vision checker scores the video and the tracker
ticks steps off exactly as in the live app (no timeouts / re-planning).

    uv run python -m stepcheck.runclip VIDEO "make a cheese sandwich" out.json --every 1.0
"""

from __future__ import annotations

import argparse
import io
import json
import time

import cv2
from PIL import Image

from . import agent
from .checker import StepChecker

CLIP_NOTE = (
    "This is a recorded video from a head-mounted camera looking down at the person's hands and work surface, "
    "not a live webcam. Nobody can tap Done, so every step must be a camera step with a done_question "
    "(and a start_question if its end state could already be true before the step). "
    "Use 3 to 6 steps covering the whole task. Call do_steps now."
)


def frame_jpeg(frame, side=960) -> bytes:
    im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def plan(task: str, first_frame: bytes, steps: list[str] | None = None) -> list[dict]:
    fixed = ("" if not steps else " Use exactly these steps, in this order, as the instructions: "
             + "; ".join(f'"{x}"' for x in steps) + ".")
    msgs = [{"role": "system", "content": agent.SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "text", "text": f"Help me {task}. {CLIP_NOTE}{fixed}"},
                                         {"type": "text", "text": "(Current camera frame:)"}, agent._img_part(first_frame)]}]
    msg = agent._call_llm(msgs)
    calls = [c for c in (msg.get("tool_calls") or []) if c["function"]["name"] == "do_steps"]
    if not calls:
        raise RuntimeError(f"agent did not call do_steps: {msg.get('content')!r}")
    return json.loads(calls[0]["function"]["arguments"])["steps"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("task")
    ap.add_argument("out")
    ap.add_argument("--every", type=float, default=1.0, help="seconds of video between checks")
    ap.add_argument("--steps", help="'|'-separated step instructions in the order they happen in the video")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok, first = cap.read()
    spec = plan(a.task, frame_jpeg(first), a.steps.split("|") if a.steps else None)
    run = agent.build_run("offline", spec)
    print("checklist:", json.dumps([(s["instruction"], s["check"], s.get("done_question"), s.get("start_question")) for s in spec], indent=1), flush=True)

    checker = StepChecker()
    checker.signals = run.signals
    tr = run.tracker
    step = max(1, round(a.every * fps))
    trace, fi = [], 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    t0 = time.time()
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if fi % step == 0 and tr.current is not None:
            t = fi / fps
            needed = tr.needed()
            if needed:
                r = checker.check(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), needed)
                sc = tr.update(r["signals"], t)
                trace.append({"t": round(t, 2), "signals": {k: round(v, 3) for k, v in r["signals"].items()},
                              "current": tr.current})
                if int(t) % 20 == 0:
                    print(f"t={t:6.1f}s done_at={tr.done_at} ({time.time() - t0:.0f}s elapsed)", flush=True)
        fi += 1
    result = {"video": a.video, "task": a.task, "fps": fps, "duration": fi / fps, "every": a.every,
              "steps": [{"instruction": s["instruction"], "done_question": s.get("done_question"),
                         "start_question": s.get("start_question"), "done_at": tr.done_at[i], "armed_at": tr.armed_at[i]}
                        for i, s in enumerate(spec)],
              "trace": trace}
    json.dump(result, open(a.out, "w"), indent=1)
    print("RESULT", json.dumps([(s["instruction"], s["done_at"]) for s in result["steps"]]), flush=True)


if __name__ == "__main__":
    main()
