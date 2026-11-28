"""Local vision step-checker.

A VLM (Qwen2.5-VL via MLX, runs on Apple Silicon) is asked a few yes/no
"signal" questions about each frame. P(yes) is read straight from the model's
next-token distribution, so one forward pass per question, no text parsing.

Steps are defined on top of those signals:
  - `armed`: a precondition that must be seen first (the "not done yet" state),
  - `done`:  the completion score, checked only once the step is armed and
             all earlier steps are complete.
That gives the "no before, yes after, at the right time" behaviour even when a
state (e.g. "cap on") is also true before the task starts.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable

import mlx.core as mx
from PIL import Image
from mlx_vlm import load, stream_generate
from mlx_vlm.prompt_utils import apply_chat_template

DEFAULT_MODEL = os.environ.get("STEPCHECK_MODEL", "mlx-community/Qwen2.5-VL-7B-Instruct-4bit")
MAX_SIDE = int(os.environ.get("STEPCHECK_MAX_SIDE", "336"))
# "joint": one model call answers all questions (fast). "separate": one call per question.
MODE = os.environ.get("STEPCHECK_MODE", "joint")

# Yes/no questions asked on every frame.
# (Wordings picked by comparing variants on the FPV clip and a webcam frame.
# "Two separate pieces" separates open/closed far better than asking "is the
# cap on/off"; whether a marker is capped is not reliably visible end-on, so
# step 1 completes on "two pieces seen" -> "one marker in hand, not two pieces".)
SIGNALS: dict[str, str] = {
    "marker_in_hand": "Is someone holding a marker pen in their hand?",
    "uncapped": "Is the person holding two separate pieces: an uncapped marker in one hand and its cap in the other hand?",
    "on_table": "Is there a marker pen standing or lying on a table or desk surface by itself, with no hand touching it?",
}

Signals = dict[str, float]


@dataclass
class Step:
    label: str
    done: Callable[[Signals], float]  # completion score in [0, 1]
    armed: Callable[[Signals], float] | None = None  # precondition score; None = armed immediately
    uses: tuple[str, ...] = ()  # signals this step reads; only these are asked while it is current
    timeout_s: float | None = None  # how long the step may take once it becomes current


DEFAULT_STEPS = [
    Step(
        "Put cap on pen",
        armed=lambda s: s["uncapped"],
        done=lambda s: s["marker_in_hand"] * (1 - s["uncapped"]),
        uses=("marker_in_hand", "uncapped"),
    ),
    Step(
        "Put pen on table",
        done=lambda s: s["on_table"] * (1 - s["marker_in_hand"]),
        uses=("on_table", "marker_in_hand"),
    ),
]


class StepChecker:
    def __init__(self, model_path: str = DEFAULT_MODEL, signals: dict[str, str] = SIGNALS):
        self.model_path = model_path
        self.signals = signals
        self.model, self.processor = load(model_path)
        self.config = self.model.config
        tok = getattr(self.processor, "tokenizer", self.processor)
        self.yes_ids = mx.array(self._ids(tok, ["Yes", "yes", " Yes", " yes", "YES"]))
        self.no_ids = mx.array(self._ids(tok, ["No", "no", " No", " no", "NO"]))

    @staticmethod
    def _ids(tok, words):
        ids = set()
        for w in words:
            enc = tok.encode(w, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        return sorted(ids)

    def p_yes(self, img: Image.Image, question: str) -> float:
        prompt = apply_chat_template(
            self.processor, self.config, question + " Answer with only Yes or No.", num_images=1
        )
        lp = None
        for res in stream_generate(
            self.model, self.processor, prompt, image=[img], max_tokens=1, temperature=0.0
        ):
            lp = mx.array(res.logprobs).reshape(-1)
            break
        y = mx.logsumexp(lp[self.yes_ids])
        n = mx.logsumexp(lp[self.no_ids])
        return float(mx.sigmoid(y - n))

    def p_yes_joint(self, img: Image.Image, questions: list[str]) -> list[float]:
        """Ask all questions in one prompt; the model answers "Yes, No, ..." and
        P(yes) is read at each answer token. One image encode + prefill per frame."""
        if len(questions) == 1:
            return [self.p_yes(img, questions[0])]
        lines = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
        prompt = apply_chat_template(
            self.processor, self.config,
            "Answer each question about the image with Yes or No.\n" + lines
            + f"\nReply with exactly {len(questions)} words separated by commas, like \"Yes, No\".",
            num_images=1,
        )
        yes, no = set(self.yes_ids.tolist()), set(self.no_ids.tolist())
        out = []
        for res in stream_generate(
            self.model, self.processor, prompt, image=[img], max_tokens=3 * len(questions) + 2, temperature=0.0
        ):
            if res.token in yes or res.token in no:
                lp = mx.array(res.logprobs).reshape(-1)
                out.append(float(mx.sigmoid(mx.logsumexp(lp[self.yes_ids]) - mx.logsumexp(lp[self.no_ids]))))
                if len(out) == len(questions):
                    break
        if len(out) != len(questions):  # model went off-format; fall back to one call per question
            return [self.p_yes(img, q) for q in questions]
        return out

    def check(self, img: Image.Image, keys: list[str] | None = None) -> dict:
        """keys: which signals to ask (default all). Unasked signals are omitted."""
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        keys = list(self.signals) if keys is None else keys
        t0 = time.time()
        qs = [self.signals[k] for k in keys]
        if not qs:
            probs = []
        elif MODE == "joint":
            probs = self.p_yes_joint(img, qs)
        else:
            probs = [self.p_yes(img, q) for q in qs]
        return {"signals": dict(zip(keys, probs)), "latency": time.time() - t0}


@dataclass
class Tracker:
    """Sequential checklist over a timeline t (seconds since the list started).

    The current step must first be seen "not done yet" (armed), then "done":
      - with an `armed` signal: armed once armed() >= arm_threshold,
      - without one: armed once done() < threshold (an explicit "no" first).
    It completes once done() >= threshold for `hits` consecutive checks.
    """

    steps: list[Step] = field(default_factory=lambda: list(DEFAULT_STEPS))
    threshold: float = 0.5
    arm_threshold: float = 0.5
    hits: int = 1

    def __post_init__(self):
        self.reset()

    def reset(self, t: float = 0.0):
        n = len(self.steps)
        self.done_at: list[float | None] = [None] * n
        self.armed_at: list[float | None] = [None] * n
        self.started_at: list[float | None] = [None] * n
        if n:
            self.started_at[0] = t
        self._streak = 0

    @property
    def current(self) -> int | None:
        return next((i for i, d in enumerate(self.done_at) if d is None), None)

    @property
    def all_done(self) -> bool:
        return bool(self.steps) and self.current is None

    def needed(self) -> list[str] | None:
        """Signals the current step needs (None = all, if a step doesn't declare `uses`)."""
        i = self.current
        if i is None:
            return []
        return list(self.steps[i].uses) or None

    def timed_out(self, t: float) -> int | None:
        """Index of the current step if it has run past its timeout."""
        i = self.current
        if i is None or self.steps[i].timeout_s is None or self.started_at[i] is None:
            return None
        return i if t - self.started_at[i] > self.steps[i].timeout_s else None

    def scores(self, sig: Signals) -> list[dict]:
        out = []
        for s in self.steps:
            try:
                out.append({"done": s.done(sig), "armed": None if s.armed is None else s.armed(sig)})
            except KeyError:  # a signal this step needs wasn't asked this tick
                out.append({"done": None, "armed": None})
        return out

    def update(self, sig: Signals, t: float) -> list[dict]:
        sc = self.scores(sig)
        i = self.current
        if i is None or sc[i]["done"] is None:
            return sc
        step = self.steps[i]
        if self.armed_at[i] is None:
            gate = sc[i]["armed"] >= self.arm_threshold if step.armed else sc[i]["done"] < self.threshold
            if gate:
                self.armed_at[i] = t
        elif sc[i]["done"] >= self.threshold:
            self._streak += 1
            if self._streak >= self.hits:
                self.done_at[i] = t
                self._streak = 0
                if i + 1 < len(self.steps):
                    self.started_at[i + 1] = t
        else:
            self._streak = 0
        return sc

    def state(self) -> dict:
        return {
            "steps": [s.label for s in self.steps],
            "timeouts": [s.timeout_s for s in self.steps],
            "gated": [s.armed is not None for s in self.steps],
            "done_at": self.done_at,
            "armed_at": self.armed_at,
            "started_at": self.started_at,
            "current": self.current,
        }
