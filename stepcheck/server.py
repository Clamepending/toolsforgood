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


# Model loads in the background so the UI is up immediately (first run downloads ~5.6 GB).
status = {"stage": "starting", "done_bytes": 0, "total_bytes": 0, "error": None}


def _repo_bytes(repo: str) -> int:
    from huggingface_hub.constants import HF_HUB_CACHE
    blobs = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "blobs"
    return sum(f.stat().st_size for f in blobs.glob("*")) if blobs.exists() else 0


def _load_model():
    global checker
    from huggingface_hub import HfApi, snapshot_download
    from .checker import DEFAULT_MODEL
    try:
        status["stage"] = "downloading"
        try:
            info = HfApi().model_info(DEFAULT_MODEL, files_metadata=True)
            status["total_bytes"] = sum(f.size or 0 for f in info.siblings)
        except Exception:  # offline but cached is fine
            pass
        stop = threading.Event()

        def watch():
            while not stop.wait(0.5):
                status["done_bytes"] = _repo_bytes(DEFAULT_MODEL)
        threading.Thread(target=watch, daemon=True).start()
        snapshot_download(DEFAULT_MODEL)
        stop.set()
        status["done_bytes"] = status["total_bytes"] or _repo_bytes(DEFAULT_MODEL)
        status["stage"] = "loading"
        checker = StepChecker()
        status["stage"] = "ready"
    except Exception as e:
        status.update(stage="error", error=str(e))


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=_load_model, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)


# ---------------------------------------------------------------- agent app
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/status")
def get_status():
    return status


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
    if run is None or checker is None:  # nothing to check (or model still loading); frame is kept for the agent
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
    if checker is None:
        return JSONResponse({"error": "vision model is still loading"}, status_code=503)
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
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--exit-with-parent", action="store_true", help="quit if the launching app goes away")
    a = ap.parse_args()
    if a.exit_with_parent:
        import os

        parent = os.getppid()

        def watch_parent():
            while True:
                time.sleep(2)
                if os.getppid() != parent:  # reparented: the app (or uv) died; don't leave the model running
                    os._exit(0)
        threading.Thread(target=watch_parent, daemon=True).start()
    print(f"STEPCHECK_READY http://127.0.0.1:{a.port}", flush=True)  # the Mac app waits for /status instead
    uvicorn.run(app, host="127.0.0.1", port=a.port)
