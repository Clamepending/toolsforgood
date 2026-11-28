# Step-completion benchmark (v0)

Measures how well a **decision model** tells, from a live camera, the moment a specific step is done,
so a checklist ticks it off **once, at the right time**.

```
uv run python -m bench.run qwen7b-1f          # P(yes) over time for every item -> out/bench/runs/qwen7b-1f.json
uv run python -m bench.score out/bench/runs/*.json --md out/bench/report.md
```

## Task

Each **item** is a (video, step) pair: the step becomes active at `from`. The model is asked about it at every
sampled frame (2 fps for the short clips, 1 fps for the long cooking ones) and returns P(yes). A model sees
`history`: the current frame plus up to `context - 1` earlier frames, `stride` seconds apart. Single-frame
models use context 1. Plug a new model into [models.py](models.py) by implementing `score(history, question)`.

Labels ([tasks.json](tasks.json)) are an **acceptable done interval** `[lo, hi]` per positive item, or `null` for
negatives (the step never happens). Intervals absorb genuine ambiguity, e.g. "add the cheese" spans a minute
of putting cheese on several slices. Every item is also tagged:

- **state**: stays visible once done (cap off, slices on the board). One frame is enough in principle.
- **event**: transient, the scene looks like before once it's over (raised a pen, took glasses off, stirred).
  Needs either a check that happens *during* it or memory of past frames.

## Metric

The app ticks a step off at the **first** trigger, so the benchmark scores the first trigger, under the same
policy the app uses: the step must first be **armed** (one sample with p < θ, the camera saw it not done),
then the first p ≥ θ triggers.

| outcome | when |
|---|---|
| early | trigger < lo − 1 s (worst: ticked off something not done) |
| on time | lo − 1 s ≤ trigger ≤ hi + τ (τ = 3 s latency allowance) |
| late / missed | after hi + τ / never |
| false trigger | any trigger on a negative |

**Timely accuracy** = (on-time positives + untriggered negatives) / items. Also reported: early, missed, and
false-trigger rates, median delay after `lo`, the on-time rate as τ grows, and a policy-free **frame-level
AUROC** of raw P(yes). States count frames from `lo` on as positive; events count frames inside `[lo, hi]`.
Frames before `lo − 1 s` are negative, as are all frames of negatives.

**Throughput**: steady-state latency of one check (one question, after warm-up), checks/s, and peak memory.
To keep up with a live camera the model needs checks/s ≥ (active steps) × (sample rate).

## Data (v0)

6 clips, 31 items (24 positive, 7 negative), all hand-annotated from contact sheets with timestamps
(`python -m bench.sheet VIDEO T0 T1`). The videos stay local and are not in git (one shows a coworker).

| clip | length | items | what |
|---|---|---|---|
| marker | 21 s | 4 | first-person, uncap / recap / set down a marker |
| holding1 | 85 s | 9 | front camera: hold up a pen and a case, glasses off and on, write, fold paper, raise hands |
| holding2 | 61 s | 3 | room camera: read a booklet, cut with scissors |
| sandwich | 8 min | 7 | first-person: peel and slice cucumber, bread, cheese, cucumber, close |
| tea | 3 min | 4 | first-person: stir, set out 12 cups, fill them |
| mango | 51 s | 4 | top-down: mango into a glass, pour milk, muddle |

Known limits: small (θ is picked on the test set, so the best-θ numbers are optimistic); single annotator; done
times read at 1–5 s granularity; the negatives are "never happens" only. Next: more clips, near-miss negatives
(half circle, wrong object), already-done-at-start items, and a held-out split for picking θ.
