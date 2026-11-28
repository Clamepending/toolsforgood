# stepcheck

Local vision checker for task steps ("put cap on pen" → "put pen on table").
Qwen2.5-VL-7B (4-bit, MLX) runs on the Mac; each check asks a few yes/no
questions about a frame and reads P(yes) from the model's next-token logits.

- Annotate a video: `uv run python -m stepcheck.annotate VIDEO.MP4 out/annotated.mp4 --sample 0.5 --tick 3`
- Guided-task app (agent + checklist + camera): `GROQ_API_KEY=... uv run python -m stepcheck.server`, then open http://localhost:8000 in Chrome/Safari
- Probability dashboard for the pen demo: http://localhost:8000/debug

Steps, questions, and gating logic live in `stepcheck/checker.py`.

## Agent loop
A big model (default Groq `qwen/qwen3.8-27b`, vision + tools; set `OPENROUTER_API_KEY`
to use OpenRouter instead; override the model with
`STEPCHECK_AGENT_MODEL`) chats with the user and calls
`do_steps(steps) -> step_summaries`. Each step has an instruction, a timeout
and yes/no questions for the local checker. The call returns when all steps
are done, a step times out, or the user sends a message; each step is reported
as completed / timed_out / in_progress / not_attempted with the camera frame.
See `stepcheck/agent.py`.
