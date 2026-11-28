"""Conversational agent (big model on Groq) that guides the user through
physical tasks with one tool:

    do_steps(steps) -> step_summaries

The tool call stays open while the local vision checker watches the camera.
It returns when every step is completed, the current step times out, or the
user sends a message. The result lists each step as completed / timed_out /
in_progress / not_attempted, with the camera frame at that moment.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from PIL import Image

from .checker import Step, Tracker

# Any OpenAI-compatible chat API with vision + tool calling works.
# Default: Groq. OpenRouter: set OPENROUTER_API_KEY (and optionally STEPCHECK_AGENT_MODEL).
if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("STEPCHECK_AGENT_URL"):
    API_URL = "https://openrouter.ai/api/v1/chat/completions"
    API_KEY_ENV = "OPENROUTER_API_KEY"
    _default_model = "qwen/qwen3.8-27b"
else:
    API_URL = os.environ.get("STEPCHECK_AGENT_URL", "https://api.groq.com/openai/v1/chat/completions")
    API_KEY_ENV = os.environ.get("STEPCHECK_AGENT_KEY_ENV", "GROQ_API_KEY")
    _default_model = "qwen/qwen3.8-27b"
AGENT_MODEL = os.environ.get("STEPCHECK_AGENT_MODEL", _default_model)

SYSTEM_PROMPT = """You are a hands-on assistant that guides a person through physical tasks while watching them through their laptop's front-facing webcam.

You can talk with the person normally. When they should do something physical, call do_steps with a short ordered checklist. The checklist appears next to their camera feed. A small local vision model watches the camera about once per second and ticks off the current step when it sees it completed.

do_steps returns when (a) all steps are completed, (b) the current step runs past its timeout, or (c) the person sends you a message. The result says, for every step, whether it was completed (with how long it took), timed out, was in progress, or was not attempted, followed by camera frames from those moments. Look at the frames yourself: the vision model can be wrong. Then decide: congratulate and move on, call do_steps again (e.g. re-issue the remaining steps, rephrase, split a step, change timeouts), or just talk.

Writing steps:
- Only checklist steps whose FINISHED state is clearly visible in the webcam frame. The checker sees one frame at a time, so anything that ends out of view (putting something away, throwing it out, carrying it to another room, setting it aside off-camera) cannot be checked. Rephrase such steps so they end in view (e.g. "Put the bag on the desk in front of you" instead of "Put the bag away"), or leave them out of do_steps and simply ask the person in your reply to tell you when they have done them.
- Never put "set aside", "put away", "remove", "off the desk", "throw out" or any other step whose done_question asks whether something is gone / no longer visible into do_steps. Absence is not checkable. Example: "tidy my desk, put away the chip bag and soda can" -> do_steps only the visible part (e.g. "Hold up the chip bag" with done_question "Is the person holding a chip bag up in front of the camera?"), and in your reply ask them to put the items away and tell you when done.
- One small, clearly visible physical action per step, in the order they must happen. Keep lists short (1 to 5 steps).
- instruction: what the person sees in their checklist, imperative and short (e.g. "Put the cap on the pen").
- timeout_s: a generous but realistic time for that one step, in seconds.
- done_question: a yes/no question about a SINGLE webcam frame whose answer is "yes" only once the step is done. Describe the visible end state concretely (objects, hands, positions), not the action. Webcam view: the person is facing the camera; their desk may be partly visible at the bottom. The checker only waits for "no" then "yes", so the end state must be visible.
- start_question (optional): a yes/no question that is "yes" while the step is clearly underway or not yet done, and that you only need when the end state might already be true before the step starts (e.g. the pen is already capped before the user uncaps and recaps it). Otherwise omit it.
- Avoid relying on small details (whether a cap is on, text, colors that may differ). Prefer big, obvious states like "two separate pieces in two hands" or "an object on the desk with no hand touching it".
- Example that works well: uncap a marker -> done_question "Is the person holding two separate pieces: a marker in one hand and its cap in the other?". Recap it -> done_question "Is the person holding a marker as one single piece, with no separate cap in either hand?". (Asking "is the cap on?" works badly: the cap is too small to judge.)

Keep your spoken replies brief: a sentence or two. Do not repeat the checklist in text, the person can see it."""

DO_STEPS_TOOL = {
    "type": "function",
    "function": {
        "name": "do_steps",
        "description": "Show an ordered checklist of physical steps next to the user's camera and wait while a vision model checks them off. Returns step summaries when all steps are done, a step times out, or the user sends a message.",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "instruction": {"type": "string", "description": "Short imperative shown to the user."},
                            "timeout_s": {"type": "number", "description": "Seconds the step may take once it becomes current."},
                            "done_question": {"type": "string", "description": "Yes/no question about one webcam frame; yes once the step is done."},
                            "start_question": {"type": "string", "description": "Optional yes/no question that is yes before/while the step is underway."},
                        },
                        "required": ["instruction", "timeout_s", "done_question"],
                    },
                }
            },
            "required": ["steps"],
        },
    },
}


def _call_llm(messages: list) -> dict:
    body = {
        "model": AGENT_MODEL,
        "messages": messages,
        "tools": [DO_STEPS_TOOL],
        "tool_choice": "auto",
        "temperature": 0.3,
    }
    req = urllib.request.Request(
        API_URL,
        json.dumps(body).encode(),
        {
            "Authorization": "Bearer " + os.environ[API_KEY_ENV],
            "Content-Type": "application/json",
            "User-Agent": "stepcheck/0.1",
        },
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["choices"][0]["message"]
        except urllib.error.HTTPError as e:
            msg = e.read().decode()
            if e.code != 429 or attempt == 4:
                raise RuntimeError(f"Agent API {e.code}: {msg[:300]}") from None
            # rate limited (tokens per minute): wait as long as the API asks, then retry
            m = re.search(r"try again in ([\d.]+)(ms|s)", msg)
            wait = (float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)) if m else 2.0 * (attempt + 1)
            time.sleep(min(wait + 0.3, 30))


AGENT_IMG_SIDE = 512  # frames sent to the big model are downscaled: ~4x fewer input tokens


def _img_part(jpeg: bytes) -> dict:
    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    im.thumbnail((AGENT_IMG_SIDE, AGENT_IMG_SIDE))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


def _strip_think(text: str | None) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


@dataclass
class Run:
    """One open do_steps call."""

    tool_call_id: str
    spec: list[dict]
    tracker: Tracker
    signals: dict[str, str]
    t0: float = field(default_factory=time.time)
    frames: dict[int, bytes] = field(default_factory=dict)  # step index -> frame at completion/timeout

    @property
    def t(self) -> float:
        return round(time.time() - self.t0, 1)


def build_run(tool_call_id: str, spec: list[dict]) -> Run:
    steps, signals = [], {}
    for i, s in enumerate(spec):
        dk, sk = f"s{i + 1}_done", f"s{i + 1}_start"
        signals[dk] = s["done_question"]
        uses = [dk]
        armed = None
        if s.get("start_question"):
            signals[sk] = s["start_question"]
            uses.append(sk)
            armed = (lambda k: lambda sig: sig[k])(sk)
        steps.append(Step(
            s["instruction"],
            done=(lambda k: lambda sig: sig[k])(dk),
            armed=armed,
            uses=tuple(uses),
            timeout_s=float(s.get("timeout_s") or 60),
        ))
    return Run(tool_call_id, spec, Tracker(steps=steps), signals)


class Session:
    def __init__(self):
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        with getattr(self, "lock", threading.RLock()):
            self.messages: list = [{"role": "system", "content": SYSTEM_PROMPT}]
            self.log: list[dict] = []  # what the UI shows: {role, text}
            self.run: Run | None = None
            self.thinking = False
            self.error: str | None = None
            self.queue: list[tuple[str, bytes | None]] = []  # user messages that arrived while thinking
            self.version = 0

    # ---- events -------------------------------------------------------
    def user_message(self, text: str, frame: bytes | None):
        with self.lock:
            self.log.append({"role": "user", "text": text})
            self.version += 1
            if self.thinking:  # deliver after the in-flight reply, to keep message order valid
                self.queue.append((text, frame))
                return
            self._deliver(text, frame)
        self._think_async()

    def _deliver(self, text: str, frame: bytes | None):
        if self.run is not None:
            self._end_run("user_message", frame, user_text=text)
        else:
            content = [{"type": "text", "text": text}]
            if frame:
                content += [{"type": "text", "text": "(Current camera frame:)"}, _img_part(frame)]
            self.messages.append({"role": "user", "content": content})

    def on_tick(self, frame: bytes | None):
        """Called after each vision check: end the run on completion / timeout."""
        with self.lock:
            run = self.run
            if run is None:
                return
            t = run.t
            # save completion frames
            for i, d in enumerate(run.tracker.done_at):
                if d is not None and i not in run.frames and frame:
                    run.frames[i] = frame
            if run.tracker.all_done:
                self._end_run("all_steps_completed", frame)
            elif run.tracker.timed_out(t) is not None:
                self._end_run("step_timed_out", frame)
            else:
                return
        self._think_async()

    # ---- internals ----------------------------------------------------
    def _end_run(self, reason: str, frame: bytes | None, user_text: str | None = None):
        run, self.run = self.run, None
        tr, t = run.tracker, run.t
        summaries, images = [], []
        cur = tr.current
        for i, s in enumerate(run.spec):
            item = {"step": i + 1, "instruction": s["instruction"]}
            if tr.done_at[i] is not None:
                item.update(status="completed", time_taken_s=round(tr.done_at[i] - tr.started_at[i], 1))
                img = run.frames.get(i)
            elif i == cur:
                elapsed = round(t - (tr.started_at[i] or 0), 1)
                if reason == "step_timed_out":
                    item.update(status="timed_out", timeout_s=s["timeout_s"], elapsed_s=elapsed)
                else:
                    item.update(status="in_progress", elapsed_s=elapsed, timeout_s=s["timeout_s"],
                                start_seen=tr.armed_at[i] is not None)
                img = frame
            else:
                item.update(status="not_attempted")
                img = None
            if img:
                images.append((i + 1, item["status"], img))
                item["frame"] = f"image {len(images)} below"
            summaries.append(item)
        result = {"ended_because": reason, "steps": summaries}
        self.messages.append({"role": "tool", "tool_call_id": run.tool_call_id, "content": json.dumps(result)})
        content = []
        if images:
            content.append({"type": "text", "text": "Camera frames for the do_steps result:"})
            for n, (step, status, img) in enumerate(images, 1):
                content += [{"type": "text", "text": f"image {n}: step {step} ({status})"}, _img_part(img)]
        if user_text is not None:
            content.append({"type": "text", "text": f"The user says: {user_text}"})
        if content:
            self.messages.append({"role": "user", "content": content})
        note = {"all_steps_completed": "All steps completed", "step_timed_out": "A step timed out",
                "user_message": "Checklist interrupted by your message"}[reason]
        self.log.append({"role": "event", "text": note, "steps": summaries})
        self.version += 1

    def _think_async(self):
        with self.lock:
            if self.thinking:
                return
            self.thinking = True
            self.version += 1
        threading.Thread(target=self._think, daemon=True).start()

    def _payload(self) -> list:
        """Messages for the API, keeping only the most recent images (older ones -> placeholder)."""
        last_img = max((i for i, m in enumerate(self.messages)
                        if isinstance(m.get("content"), list)
                        and any(p.get("type") == "image_url" for p in m["content"])), default=-1)
        out = []
        for i, m in enumerate(self.messages):
            if i != last_img and isinstance(m.get("content"), list):
                parts = [p if p.get("type") != "image_url" else {"type": "text", "text": "[image omitted]"}
                         for p in m["content"]]
                m = {**m, "content": parts}
            out.append(m)
        return out

    def _think(self):
        try:
            with self.lock:
                payload = self._payload()
            msg = _call_llm(payload)
            with self.lock:
                text = _strip_think(msg.get("content"))
                calls = msg.get("tool_calls") or []
                self.messages.append({k: v for k, v in
                                      {"role": "assistant", "content": text or None, "tool_calls": calls or None}.items()
                                      if v is not None})
                if text:
                    self.log.append({"role": "assistant", "text": text})
                started = False
                for c in calls:
                    fn = c["function"]
                    err = None
                    if fn["name"] != "do_steps":
                        err = f"unknown tool {fn['name']}"
                    elif started:
                        err = "only one do_steps list can run at a time; this call was ignored"
                    else:
                        try:
                            steps = json.loads(fn["arguments"])["steps"]
                            assert steps and all("instruction" in s and "done_question" in s for s in steps)
                            self.run = build_run(c["id"], steps)
                            started = True
                        except Exception as e:  # malformed arguments
                            err = f"invalid arguments: {e}"
                    if err:
                        self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps({"error": err})})
                self.error = None
                needs_followup = bool(calls) and not started  # every call errored -> let the model retry
        except Exception as e:
            with self.lock:
                self.error = str(e)
            needs_followup = False
        finally:
            with self.lock:
                self.thinking = False
                self.version += 1
                queued, self.queue = self.queue, []
                for text, frame in queued:
                    self._deliver(text, frame)
        if needs_followup or queued:
            self._think_async()

    # ---- view -----------------------------------------------------------
    def view(self) -> dict:
        with self.lock:
            run = self.run
            return {
                "version": self.version,
                "thinking": self.thinking,
                "error": self.error,
                "log": self.log,
                "run": None if run is None else {
                    "t": run.t,
                    "spec": run.spec,
                    **run.tracker.state(),
                },
            }
