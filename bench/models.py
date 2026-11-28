"""Decision models under test.

A model answers one question about the recent past of a camera stream:

    score(history, question) -> P(yes)

`history` is a list of (t_seconds, PIL.Image), oldest first, ending at the current frame. A model
declares how much of it it wants via `context` (frames) and `stride` (seconds between them); the
runner hands it exactly that. Single-frame models use context=1.
"""
from __future__ import annotations

import time

from PIL import Image


def fit(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    s = max_side / max(w, h)
    return img if s >= 1 else img.resize((round(w * s), round(h * s)), Image.BICUBIC)


class Model:
    name = "base"
    context = 1          # frames of history the model sees (including the current one)
    stride = 1.0         # seconds between those frames

    def score(self, history, question: str) -> float:
        raise NotImplementedError

    def info(self) -> dict:
        return {"name": self.name, "context": self.context, "stride": self.stride}


class QwenVL(Model):
    """Qwen2.5-VL via mlx-vlm. P(yes) = sigmoid(logsumexp(yes tokens) - logsumexp(no tokens)) at the
    first answer token. With context > 1 the frames go in as several images, oldest first."""

    def __init__(self, model_path="mlx-community/Qwen2.5-VL-7B-Instruct-4bit", max_side=336, context=1, stride=1.0,
                 name=None):
        import mlx.core as mx
        from mlx_vlm import load, stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        self.mx, self._template, self._generate = mx, apply_chat_template, stream_generate
        t = time.time()
        self.model, self.processor = load(model_path)
        self.load_s = time.time() - t
        self.config = self.model.config
        tok = getattr(self.processor, "tokenizer", self.processor)

        def ids(words):
            out = set()
            for w in words:
                enc = tok.encode(w, add_special_tokens=False)
                if len(enc) == 1:
                    out.add(enc[0])
            return mx.array(sorted(out))

        self.yes = ids(["Yes", "yes", " Yes", " yes", "YES"])
        self.no = ids(["No", "no", " No", " no", "NO"])
        self.model_path, self.max_side, self.context, self.stride = model_path, max_side, context, stride
        short = model_path.split("/")[-1]
        self.name = name or f"{short}@{max_side}px-{context}f"

    def _prompt(self, question, n):
        if n == 1:
            text = question + " Answer with only Yes or No."
        else:
            text = (f"These are {n} frames from a live camera, oldest first, {self.stride:g} s apart. "
                    f"The last one is now. {question} Consider all the frames. Answer with only Yes or No.")
        return self._template(self.processor, self.config, text, num_images=n)

    def score(self, history, question):
        imgs = [fit(im, self.max_side) for _, im in history[-self.context:]]
        prompt = self._prompt(question, len(imgs))
        for res in self._generate(self.model, self.processor, prompt, image=imgs, max_tokens=1, temperature=0.0):
            lp = self.mx.array(res.logprobs).reshape(-1)
            break
        y = self.mx.logsumexp(lp[self.yes])
        n = self.mx.logsumexp(lp[self.no])
        return float(self.mx.sigmoid(y - n))

    def info(self):
        d = super().info()
        d.update(model_path=self.model_path, max_side=self.max_side, load_s=round(self.load_s, 1))
        try:
            d["peak_mem_gb"] = round(self.mx.get_peak_memory() / 1e9, 2)
        except Exception:
            pass
        return d


REGISTRY = {
    # the shipped checker: one frame, 336 px
    "qwen7b-1f": lambda: QwenVL(context=1),
    # same model, last 4 frames 1 s apart as separate images (does past context help on events?)
    "qwen7b-4f": lambda: QwenVL(context=4, stride=1.0, max_side=280),
    "qwen3b-1f": lambda: QwenVL("mlx-community/Qwen2.5-VL-3B-Instruct-4bit", context=1),
}


def get(name: str) -> Model:
    return REGISTRY[name]()
