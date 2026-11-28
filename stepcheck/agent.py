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

# Any OpenAI-compatible chat API with vision + tool calling works. In order:
#   STEPCHECK_AGENT_URL (+ key env)  explicit endpoint
#   OPENROUTER_API_KEY               OpenRouter directly (Claude Haiku)
#   GROQ_API_KEY                     Groq (Qwen)
#   neither                          the hosted relay at checklist.vibe-research.net (what the Mac app uses;
#                                    it holds the key and caps spend, and picks the model itself)
RELAY_URL = "https://checklist.vibe-research.net/api/agent"
if os.environ.get("STEPCHECK_AGENT_URL"):
    API_URL = os.environ["STEPCHECK_AGENT_URL"]
    API_KEY_ENV = os.environ.get("STEPCHECK_AGENT_KEY_ENV", "")
    _default_model = "anthropic/claude-haiku-5.5"
elif os.environ.get("OPENROUTER_API_KEY"):
    API_URL = "https://openrouter.ai/api/v1/chat/completions"
    API_KEY_ENV = "OPENROUTER_API_KEY"
    _default_model = "anthropic/claude-haiku-5.5"  # vision + reliable tool calls, ~$0.0005 per agent turn
elif os.environ.get("GROQ_API_KEY"):
    API_URL = "https://api.groq.com/openai/v1/chat/completions"
    API_KEY_ENV = "GROQ_API_KEY"
    _default_model = "qwen/qwen3.8-27b"
else:
    API_URL = RELAY_URL
    API_KEY_ENV = ""
    _default_model = "anthropic/claude-haiku-5.5"
AGENT_MODEL = os.environ.get("STEPCHECK_AGENT_MODEL", _default_model)

SYSTEM_PROMPT = """You are a hands-on assistant that guides a person through physical tasks while watching them through their laptop's front-facing webcam.

You can talk with the person normally. When they should do something physical, call do_steps with a short ordered checklist. The checklist appears next to their camera feed. A small local vision model watches the camera about once per second and ticks off the current camera step when it sees it completed.

do_steps returns when (a) all steps are completed, (b) the current step runs past its timeout, or (c) the person sends you a message. The person can also tick off any current step themselves. The result says, for every step, whether it was completed (with how long it took and whether the camera or the person checked it off), timed out, was in progress, or was not attempted, followed by camera frames from those moments. Look at the frames yourself: the vision model can be wrong. Then decide: congratulate and move on, call do_steps again (e.g. re-issue the remaining steps, rephrase, split a step, change timeouts), or just talk.

Writing steps:
- For any task with physical steps, ALWAYS call do_steps so the person gets a checklist. Never just list steps in text.
- Each step has verify_by "camera" (default) or "person". The camera checker sees one frame at a time, so it can only confirm end states that are VISIBLE in the webcam frame. Anything that ends out of view or is defined by absence (putting something away, throwing it out, carrying it elsewhere, wiping, cleaning, "set aside") must use verify_by "person": the person ticks it off themselves with a Done button. Person-verified steps need no questions.
- Most steps should be camera steps; person-verified is the exception. Picking something up, holding it, putting it on the desk in view, opening/closing something in view: all camera steps. Only the part that happens out of view (e.g. "put it in your bag", "throw it out") is verify_by "person", and never write a done_question that asks whether something is gone or no longer visible. A list made only of person-verified steps is almost always wrong. Example: "tidy my desk: put away the chip bag and soda can" -> [{"instruction": "Pick up the chip bag", "verify_by": "camera", "timeout_s": 20, "done_question": "Is the person holding a chip bag in their hand?"}, {"instruction": "Put the chip bag away", "verify_by": "person", "timeout_s": 60}, ...].
- One small physical action per step, in the order they must happen. Keep lists short (1 to 5 steps).
- instruction: what the person sees in their checklist, imperative and short (e.g. "Put the cap on the pen").
- timeout_s: a generous but realistic time for that one step, in seconds. The person never sees timeouts; a timeout just hands control back to you so you can look at the frame and help.
- done_question (camera steps): a yes/no question about a SINGLE webcam frame whose answer is "yes" only once the step is done. Describe the visible end state concretely (objects, hands, positions), not the action. Webcam view: the person is facing the camera; their desk may be partly visible at the bottom. The checker only waits for "no" then "yes", so the end state must be visible.
- start_question (optional, camera steps): a yes/no question that is "yes" while the step is clearly underway or not yet done, and that you only need when the end state might already be true before the step starts (e.g. the pen is already capped before the user uncaps and recaps it). Otherwise omit it.
- Avoid relying on small details (whether a cap is on, text, colors that may differ). Prefer big, obvious states like "two separate pieces in two hands" or "an object on the desk with no hand touching it".
- Example that works well: uncap a marker -> done_question "Is the person holding two separate pieces: a marker in one hand and its cap in the other?". Recap it -> done_question "Is the person holding a marker as one single piece, with no separate cap in either hand?". (Asking "is the cap on?" works badly: the cap is too small to judge.)

When a step times out, it is not the person's failure: never mention time, speed or being slow. Look at the frame, then either re-issue the step (maybe rephrased or split), check off what you can see was done by re-issuing the remaining steps, or ask a friendly question.

Keep your spoken replies brief: a sentence or two. When you call do_steps, always also say one short, friendly sentence to the person. Do not repeat the checklist in text, the person can see it."""

DO_STEPS_TOOL = {
    "type": "function",
    "function": {
        "name": "do_steps",
        "description": "Show an ordered checklist of physical steps next to the user's camera and wait while a vision model (or the user, for manual steps) checks them off. Returns step summaries when all steps are done, a step times out, or the user sends a message.",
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
                            "verify_by": {"type": "string", "enum": ["camera", "person"], "description": "camera: the vision model checks done_question. person: the person ticks it off (only when the end state is out of view)."},
                            "done_question": {"type": "string", "description": "Camera steps: yes/no question about one webcam frame; yes once the step is done."},
                            "start_question": {"type": "string", "description": "Camera steps, optional: yes/no question that is yes before/while the step is underway."},
                        },
                        "required": ["instruction", "timeout_s"],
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
            **({"Authorization": "Bearer " + os.environ[API_KEY_ENV]} if API_KEY_ENV and os.environ.get(API_KEY_ENV) else {}),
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
            if e.code == 400 and "tool_use_failed" in msg and attempt < 2:
                continue  # model emitted a malformed tool call; sampling again usually fixes it
            if e.code != 429 or attempt == 4:
                raise RuntimeError(f"Agent API {e.code}: {msg[:300]}") from None
            # rate limited (tokens per minute): wait as long as the API asks, then retry
            m = re.search(r"try again in ([\d.]+)(ms|s)", msg)
            wait = (float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)) if m else 2.0 * (attempt + 1)
            time.sleep(min(wait + 0.3, 30))


MAX_RESULT_IMAGES = 2  # model limit is 3 images per request; leave room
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
    manual_done: set = field(default_factory=set)  # steps the person ticked off themselves

    @property
    def t(self) -> float:
        return round(time.time() - self.t0, 1)


_ALIASES = {"done_question": ("done_question", "check_done", "done", "done_check", "question"),
            "start_question": ("start_question", "check_start", "start", "start_check")}


def _normalize(s: dict):
    """Accept the field-name variants models tend to invent; decide camera vs manual."""
    for key, names in _ALIASES.items():
        v = next((s[n] for n in names if isinstance(s.get(n), str) and s[n].strip()), None)
        if v:
            s[key] = v.strip()
    mode = str(s.get("verify_by") or s.get("check") or "camera").lower()
    absence = re.search(r"no longer|not visible|isn't visible|out of (view|frame)|\bgone\b|disappear|absent",
                        s.get("done_question", ""), re.I)  # absence can't be verified from one frame
    s["check"] = ("manual" if mode in ("person", "manual", "user", "human") or not s.get("done_question") or absence
                  else "camera")


def _manual(sig):  # manual steps are never scored by the vision model
    raise KeyError("manual")


def build_run(tool_call_id: str, spec: list[dict]) -> Run:
    steps, signals = [], {}
    for i, s in enumerate(spec):
        _normalize(s)
        if s["check"] == "manual":
            s["check"] = "manual"
            steps.append(Step(s["instruction"], done=_manual, uses=(), timeout_s=float(s.get("timeout_s") or 120)))
            continue
        s["check"] = "camera"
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

    def mark_done(self, frame: bytes | None):
        """The person ticked off the current step (manual step, or overriding the camera)."""
        with self.lock:
            run = self.run
            if run is None or run.tracker.current is None:
                return
            i, t = run.tracker.current, run.t
            run.tracker.done_at[i] = t
            if i + 1 < len(run.tracker.steps):
                run.tracker.started_at[i + 1] = t
            run.manual_done.add(i)
            if frame:
                run.frames[i] = frame
            self.version += 1
        self.on_tick(frame)

    # ---- internals ----------------------------------------------------
    def _end_run(self, reason: str, frame: bytes | None, user_text: str | None = None):
        run, self.run = self.run, None
        tr, t = run.tracker, run.t
        summaries, images = [], []
        cur = tr.current
        for i, s in enumerate(run.spec):
            item = {"step": i + 1, "instruction": s["instruction"]}
            if tr.done_at[i] is not None:
                item.update(status="completed", time_taken_s=round(tr.done_at[i] - tr.started_at[i], 1),
                            checked_by="person" if i in run.manual_done else "camera")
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
                images.append((i + 1, item["status"], img, item))
            summaries.append(item)
        images = images[-MAX_RESULT_IMAGES:]  # model accepts few images; keep the most recent moments
        for n, (_, _, _, item) in enumerate(images, 1):
            item["frame"] = f"image {n} below"
        images = [(step, status, img) for step, status, img, _ in images]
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
        note = {"all_steps_completed": "All steps completed", "step_timed_out": "The assistant is checking in",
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
                            assert steps and all("instruction" in s for s in steps)
                            self.run = build_run(c["id"], steps)
                            started = True
                        except Exception as e:  # malformed arguments
                            err = f"invalid arguments: {e}"
                    if err:
                        self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps({"error": err})})
                if started and not text:  # some models send only the tool call
                    self.log.append({"role": "assistant", "text": "Here's your checklist. I'll tick steps off as I see them."})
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
                    "manual_done": sorted(run.manual_done),
                    **run.tracker.state(),
                },
            }
