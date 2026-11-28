# stepcheck

Local vision checker for task steps ("put cap on pen" → "put pen on table").
Qwen2.5-VL-7B (4-bit, MLX) runs on the Mac; each check asks a few yes/no
questions about a frame and reads P(yes) from the model's next-token logits.

- Annotate a video: `uv run python -m stepcheck.annotate VIDEO.MP4 out/annotated.mp4 --sample 0.5 --tick 3`
- Live webcam dashboard: `uv run python -m stepcheck.server`, then open http://localhost:8000 in Chrome/Safari

Steps, questions, and gating logic live in `stepcheck/checker.py`.
