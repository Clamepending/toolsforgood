"""Server for the guided-task app.

  /        camera + checklist sidebar + chat with the agent (Groq) that calls do_steps
  /debug   the probability dashboard for the hand-tuned pen demo

The browser POSTs webcam frames to /check (~1 per second). While an agent
do_steps list is open, each frame is scored by the local vision model and the
checklist advances; completion / timeout hands control back to the agent.

    uv run python -m stepcheck.server        # then open http://localhost:8000
"""

from __future__ import annotations

import io
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from .agent import Session
from .checker import SIGNALS, StepChecker, Tracker

STATIC = Path(__file__).parent / "static"
checker: StepChecker | None = None
model_lock = threading.Lock()  # one model call at a time
session = Session()
last_frame: bytes | None = None

# pen demo for /debug
demo_signals = dict(SIGNALS)
demo = Tracker()
demo_t0 = time.time()


@asynccontextmanager
async def lifespan(app):
    global checker
    checker = StepChecker()
    yield


app = FastAPI(lifespan=lifespan)


# ---------------------------------------------------------------- agent app
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/session")
def get_session():
    # timeouts also fire while no frames arrive (e.g. camera covered)
    session.on_tick(last_frame)
    return session.view()


@app.post("/chat")
async def chat(req: Request):
    text = (await req.json()).get("text", "").strip()
    if text:
        await run_in_threadpool(session.user_message, text, last_frame)
    return session.view()


@app.post("/step_done")
async def step_done():
    await run_in_threadpool(session.mark_done, last_frame)
    return session.view()


@app.post("/session/reset")
def reset_session():
    session.reset()
    return session.view()


@app.post("/check")
async def check(req: Request):
    global last_frame
    frame = await req.body()
    last_frame = frame
    run = session.run
    if run is None:  # nothing to check; frame is kept for the agent
        return {"checked": False, **session.view()}

    def work():
        if not run.tracker.needed():  # manual step: nothing for the camera to check
            session.on_tick(frame)
            return {"checked": False}
        img = Image.open(io.BytesIO(frame))
        with model_lock:
            checker.signals = run.signals
            r = checker.check(img, run.tracker.needed())
        with session.lock:
            if session.run is not run:  # run ended while we were scoring
                return {"checked": False}
            scores = run.tracker.update(r["signals"], run.t)
        session.on_tick(frame)
        return {"checked": True, "latency": r["latency"], "signals": r["signals"], "scores": scores}

    out = await run_in_threadpool(work)
    return {**out, **session.view()}


# ---------------------------------------------------------------- pen demo (/debug)
@app.get("/debug")
def debug():
    return FileResponse(STATIC / "debug.html")


@app.get("/debug/config")
def get_config():
    return {"model": checker.model_path if checker else None, "signals": demo_signals,
            "threshold": demo.threshold, "arm_threshold": demo.arm_threshold, **demo.state()}


@app.post("/debug/config")
async def set_config(req: Request):
    body = await req.json()
    for k, q in body.get("signals", {}).items():
        if k in demo_signals and q.strip():
            demo_signals[k] = q.strip()
    if "threshold" in body:
        demo.threshold = float(body["threshold"])
    if "arm_threshold" in body:
        demo.arm_threshold = float(body["arm_threshold"])
    return get_config()


@app.post("/debug/reset")
def reset_demo():
    global demo_t0
    demo.reset()
    demo_t0 = time.time()
    return demo.state()


@app.post("/debug/check")
async def debug_check(req: Request):
    img = Image.open(io.BytesIO(await req.body()))

    def work():
        with model_lock:
            checker.signals = demo_signals
            r = checker.check(img, demo.needed())
        t = round(time.time() - demo_t0, 1)
        scores = demo.update(r["signals"], t)
        return {"t": t, "latency": r["latency"], "signals": r["signals"], "scores": scores, **demo.state()}

    return JSONResponse(await run_in_threadpool(work))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
