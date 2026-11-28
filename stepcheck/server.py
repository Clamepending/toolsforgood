"""Live dashboard server. The browser grabs a webcam frame, POSTs it here,
and gets back the model's signal probabilities and the checklist state.

    uv run python -m stepcheck.server        # then open http://localhost:8000
"""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from .checker import SIGNALS, StepChecker, Tracker

app = FastAPI()
checker: StepChecker | None = None
tracker = Tracker()
lock = threading.Lock()
t_start = time.time()


@app.on_event("startup")
def _load():
    global checker
    checker = StepChecker()


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/config")
def get_config():
    return {"model": checker.model_path if checker else None, "signals": checker.signals if checker else SIGNALS,
            "threshold": tracker.threshold, "arm_threshold": tracker.arm_threshold,
            "gated": [s.armed is not None for s in tracker.steps], **tracker.state()}


@app.post("/config")
async def set_config(req: Request):
    body = await req.json()
    with lock:
        for k, q in body.get("signals", {}).items():
            if k in checker.signals and q.strip():
                checker.signals[k] = q.strip()
        if "threshold" in body:
            tracker.threshold = float(body["threshold"])
        if "arm_threshold" in body:
            tracker.arm_threshold = float(body["arm_threshold"])
    return get_config()


@app.post("/reset")
def reset():
    global t_start
    with lock:
        tracker.reset()
        t_start = time.time()
    return tracker.state()


@app.post("/check")
async def check(req: Request):
    img = Image.open(io.BytesIO(await req.body()))

    def run():  # off the event loop, so /config and /reset stay responsive
        with lock:
            r = checker.check(img, tracker.needed())
            t = round(time.time() - t_start, 1)
            scores = tracker.update(r["signals"], t)
            return {"t": t, "latency": r["latency"], "signals": r["signals"], "scores": scores, **tracker.state()}

    return JSONResponse(await run_in_threadpool(run))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
