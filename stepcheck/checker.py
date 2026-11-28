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
MAX_SIDE = int(os.environ.get("STEPCHECK_MAX_SIDE", "640"))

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


DEFAULT_STEPS = [
    Step(
        "Put cap on pen",
        armed=lambda s: s["uncapped"],
        done=lambda s: s["marker_in_hand"] * (1 - s["uncapped"]),
    ),
    Step(
        "Put pen on table",
        done=lambda s: s["on_table"] * (1 - s["marker_in_hand"]),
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

    def check(self, img: Image.Image) -> dict:
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        t0 = time.time()
        sig = {k: self.p_yes(img, q) for k, q in self.signals.items()}
        return {"signals": sig, "latency": time.time() - t0}


@dataclass
class Tracker:
    """Sequential checklist. The current step arms once armed() >= arm_threshold,
    then completes once done() >= threshold for `hits` consecutive checks."""

    steps: list[Step] = field(default_factory=lambda: list(DEFAULT_STEPS))
    threshold: float = 0.5
    arm_threshold: float = 0.6
    hits: int = 1

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.done_at: list[float | None] = [None] * len(self.steps)
        self.armed_at: list[float | None] = [None] * len(self.steps)
        self._streak = 0

    @property
    def current(self) -> int | None:
        return next((i for i, d in enumerate(self.done_at) if d is None), None)

    def scores(self, sig: Signals) -> list[dict]:
        return [
            {"done": s.done(sig), "armed": None if s.armed is None else s.armed(sig)}
            for s in self.steps
        ]

    def update(self, sig: Signals, t: float) -> list[dict]:
        sc = self.scores(sig)
        i = self.current
        if i is not None:
            step = self.steps[i]
            if self.armed_at[i] is None and (step.armed is None or sc[i]["armed"] >= self.arm_threshold):
                self.armed_at[i] = t
            elif self.armed_at[i] is not None:
                if sc[i]["done"] >= self.threshold:
                    self._streak += 1
                    if self._streak >= self.hits:
                        self.done_at[i] = t
                        self._streak = 0
                        # next step may be armed immediately if it has no precondition
                        j = self.current
                        if j is not None and self.steps[j].armed is None:
                            self.armed_at[j] = t
                else:
                    self._streak = 0
        return sc

    def state(self) -> dict:
        return {
            "steps": [s.label for s in self.steps],
            "done_at": self.done_at,
            "armed_at": self.armed_at,
            "current": self.current,
        }
