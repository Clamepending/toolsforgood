"""Score a run: when does the checklist tick each step off, and is that the right moment?

    uv run python -m bench.score out/bench/runs/qwen7b-1f.json [more runs...] [--md report.md]

Trigger policy (what the app does): walk the samples in order; the step must first be *armed*
(a sample with p < theta: the camera saw it not done), then the first sample with p >= theta
ticks it off. `--no-arm` drops the arming rule.

Per item, with done interval [lo, hi], annotation slack EPS and latency allowance TAU:
  positive: early    trigger < lo - EPS                (worst: ticked off before it happened)
            on time  lo - EPS <= trigger <= hi + TAU
            late     trigger > hi + TAU
            missed   never triggered
  negative: false    triggered at all
            correct  never triggered

Headline: timely accuracy = (on-time positives + correct negatives) / all items.
Also: early rate, miss rate, false-trigger rate, median delay after lo, and frame-level AUROC
of the raw P(yes) (threshold- and policy-free).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

EPS = 1.0
TAU = 3.0
THETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def trigger(ts, ps, theta, arm=True):
    armed = not arm
    for t, p in zip(ts, ps):
        if not armed:
            armed = p < theta
            continue
        if p >= theta:
            return t
    return None


def outcome(item, trig, tau=TAU):
    if item["done"] is None:
        return "false" if trig is not None else "correct"
    lo, hi = item["done"]
    if trig is None:
        return "missed"
    if trig < lo - EPS:
        return "early"
    return "on_time" if trig <= hi + tau else "late"


def auroc(pos, neg):
    """P(score of a random positive frame > random negative frame), ties count half."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, rsum = 1, 0, 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (rank + rank + (j - i) - 1) / 2
        rsum += avg * sum(1 for k in range(i, j) if allv[k][1])
        rank += j - i
        i = j
    n1, n0 = len(pos), len(neg)
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


def frame_labels(item):
    """Frame-level labels for AUROC. Negatives: all 0. Positives: before lo-EPS -> 0; states: from lo on -> 1;
    events: inside [lo, hi] -> 1 (afterwards it looks like before, so those frames are left out)."""
    out = []
    for t, p in zip(item["t"], item["p"]):
        if item["done"] is None:
            out.append((p, 0))
            continue
        lo, hi = item["done"]
        if t < lo - EPS:
            out.append((p, 0))
        elif item["kind"] == "state" and t >= lo:
            out.append((p, 1))
        elif item["kind"] == "event" and lo <= t <= hi:
            out.append((p, 1))
    return out


def evaluate(items, theta, arm=True, tau=TAU):
    rows = []
    for key, it in items.items():
        trig = trigger(it["t"], it["p"], theta, arm)
        o = outcome(it, trig, tau)
        delay = None if (trig is None or it["done"] is None) else trig - it["done"][0]
        rows.append({"key": key, "kind": it["kind"], "pos": it["done"] is not None, "trigger": trig,
                     "outcome": o, "delay": delay, "done": it["done"]})
    return rows


def summarize(rows):
    pos = [r for r in rows if r["pos"]]
    neg = [r for r in rows if not r["pos"]]
    good = sum(r["outcome"] == "on_time" for r in pos) + sum(r["outcome"] == "correct" for r in neg)
    delays = [r["delay"] for r in pos if r["outcome"] == "on_time"]
    f = lambda o, rs: (sum(r["outcome"] == o for r in rs) / len(rs)) if rs else None
    return {"n": len(rows), "n_pos": len(pos), "n_neg": len(neg),
            "timely_acc": good / len(rows) if rows else None,
            "on_time": f("on_time", pos), "early": f("early", pos), "late": f("late", pos), "missed": f("missed", pos),
            "false_trigger": f("false", neg),
            "median_delay_s": statistics.median(delays) if delays else None}


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def report(run_path: Path, arm=True) -> str:
    run = json.loads(run_path.read_text())
    items = run["items"]
    m = run.get("model", {})
    lines = [f"## {m.get('name', run_path.stem)}", ""]
    tp = run.get("throughput", {})
    lat = [x for it in items.values() for x in it["latency_ms"]]
    lines.append(f"Throughput: **{tp.get('checks_per_s', '?')} checks/s** steady state "
                 f"({tp.get('p50_ms', '?')} ms p50, {tp.get('p90_ms', '?')} ms p90, one question per check); "
                 f"median {statistics.median(lat):.0f} ms over all {len(lat)} benchmark checks. "
                 f"Context {m.get('context')} frame(s), {m.get('max_side', '?')} px. "
                 f"Peak memory {m.get('peak_mem_gb', '?')} GB. {run.get('machine', {}).get('chip', '')}")
    lines.append("")

    # frame-level AUROC
    fl = [x for it in items.values() for x in frame_labels(it)]
    by_kind = {}
    for it in items.values():
        by_kind.setdefault(it["kind"], []).extend(frame_labels(it))
    au = lambda L: auroc([p for p, y in L if y], [p for p, y in L if not y])
    a_all = au(fl)
    lines.append("Frame-level AUROC of raw P(yes): " + ", ".join(
        [f"all **{a_all:.3f}**"] + [f"{k} {au(v):.3f}" for k, v in sorted(by_kind.items()) if au(v) is not None]))
    lines.append("")

    # threshold sweep
    lines += [f"Trigger policy: {'armed (must see not-done first)' if arm else 'first yes'}; EPS={EPS}s, TAU={TAU}s.", "",
              "| θ | timely acc | on time | early | late | missed | false trig (neg) | median delay |",
              "|---|---|---|---|---|---|---|---|"]
    best = None
    for th in THETAS:
        s = summarize(evaluate(items, th, arm))
        if best is None or s["timely_acc"] > best[1]["timely_acc"]:
            best = (th, s)
        md = "–" if s["median_delay_s"] is None else f"{s['median_delay_s']:+.1f}s"
        lines.append(f"| {th} | **{pct(s['timely_acc'])}** | {pct(s['on_time'])} | {pct(s['early'])} | {pct(s['late'])} "
                     f"| {pct(s['missed'])} | {pct(s['false_trigger'])} | {md} |")
    th, s = best
    lines += ["", f"Best θ = {th}: timely accuracy {pct(s['timely_acc'])} over {s['n']} items "
              f"({s['n_pos']} positive, {s['n_neg']} negative). (θ picked on the test set, so optimistic.)", ""]

    # by kind at best theta
    rows = evaluate(items, th, arm)
    lines += ["| subset | n | timely acc | early | missed/late | false trig |", "|---|---|---|---|---|---|"]
    for name, sel in [("state steps", lambda r: r["pos"] and r["kind"] == "state"),
                      ("event steps", lambda r: r["pos"] and r["kind"] == "event"),
                      ("negatives", lambda r: not r["pos"])]:
        sub = [r for r in rows if sel(r)]
        ss = summarize(sub)
        ml = None if ss["n_pos"] == 0 else (ss["missed"] + ss["late"])
        lines.append(f"| {name} | {len(sub)} | {pct(ss['timely_acc'])} | {pct(ss['early'])} | {pct(ml)} | {pct(ss['false_trigger'])} |")

    # tolerance curve at best theta
    lines += ["", "On-time rate of positives vs latency allowance TAU (θ = %s): " % th + ", ".join(
        f"{tau:g}s {pct(summarize(evaluate(items, th, arm, tau))['on_time'])}" for tau in (1, 3, 5, 10, 20))]

    # per item
    lines += ["", "<details><summary>Per item at θ = %s</summary>" % th, "",
              "| item | kind | done | trigger | outcome |", "|---|---|---|---|---|"]
    for r in rows:
        d = "never" if r["done"] is None else f"{r['done'][0]:g}–{r['done'][1]:g}s"
        tr = "–" if r["trigger"] is None else f"{r['trigger']:g}s"
        lines.append(f"| {r['key']} | {r['kind']} | {d} | {tr} | {r['outcome'].replace('_', ' ')} |")
    lines += ["", "</details>", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--no-arm", action="store_true")
    ap.add_argument("--md", help="also write the report here")
    a = ap.parse_args()
    text = "\n".join(report(Path(r), arm=not a.no_arm) for r in a.runs)
    print(text)
    if a.md:
        Path(a.md).write_text(text)


if __name__ == "__main__":
    main()
