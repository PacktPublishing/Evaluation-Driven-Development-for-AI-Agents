"""The nightly gate: is the agent still as reliable as it is on main?

    uv run python -m stats.gate runs/nightly/trial-*.jsonl --baseline baselines/main.json
    uv run python -m stats.gate runs/X.jsonl --baseline baselines/main.json --summary "$GITHUB_STEP_SUMMARY"
    uv run python -m stats.gate runs/X.jsonl --write-baseline baselines/main.json     # set a new baseline

The nightly workflow runs 5 jobs, one trial of every task each, and hands all 5 run files to
this script. It merges them (5 trials per task), then works out:

  pass^k per task      C(c, k) / C(n, k): the chance all k tries pass. With n = k = 5 it is 1 if
                       the task passed all 5 trials and 0 otherwise.
  pass^k overall       the mean over tasks: the share of tasks the agent gets right every time.
  the lower bound      the low end of the 95% Wilson interval on that share, over the number of
                       tasks. "We're 95% sure the true pass^k is at least this."

The gate FAILS (exit 1) if tonight's lower bound is below the baseline's lower bound (minus
--tolerance). Both sides use the same formula on the same tasks, so the comparison is fair: if
the agent is exactly as reliable as on main, the bounds are equal and the gate passes. One task
that stops being reliable lowers the bound and fails it.

A task with fewer than k finished trials (because trials errored) counts as not reliable, so a
broken night can't pass by leaving tasks out. The baseline is a small JSON file committed to main
(baselines/main.json); a person updates it on purpose, through a pull request.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from stats.metrics import pass_hat_k, wilson
from stats.report import DEFAULT_K, TaskCounts, load_run

BASELINE = Path(__file__).resolve().parents[1] / "baselines" / "main.json"


def merge_runs(paths: list[str | Path]) -> dict[str, TaskCounts]:
    """Add up trials per task across several run files (the 5 nightly jobs)."""
    merged: dict[str, TaskCounts] = {}
    for p in paths:
        for tid, t in load_run(p).items():
            m = merged.setdefault(tid, TaskCounts(tid))
            m.n, m.c, m.errors = m.n + t.n, m.c + t.c, m.errors + t.errors
            m.starts = m.starts | t.starts
    return merged


def write_merged(paths: list[str | Path], out: Path) -> Path:
    """One run file with every trial, renumbered 0..N-1 per task, for reports and charts."""
    seen: dict[str, int] = {}
    lines = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                r["trial"] = seen.get(r["task_id"], 0)
                seen[r["task_id"]] = r["trial"] + 1
                lines.append(json.dumps(r))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


def score(counts: dict[str, TaskCounts], k: int = DEFAULT_K) -> dict:
    """pass^k per task and overall, with the Wilson interval on the overall share."""
    tasks = {}
    for tid, t in sorted(counts.items()):
        enough = t.n >= k
        tasks[tid] = {"n": t.n, "c": t.c, "errors": t.errors, "enough_trials": enough,
                      "pass^k": pass_hat_k(t.n, t.c, k) if enough else 0.0}
    m = len(tasks)
    reliable = sum(r["pass^k"] for r in tasks.values())
    lo, hi = wilson(reliable, m) if m else (0.0, 1.0)
    return {"k": k, "tasks": tasks, "pass^k": reliable / m if m else 0.0, "wilson_low": lo, "wilson_high": hi}


def decide(current: dict, baseline: dict | None, tolerance: float = 0.0) -> dict:
    """Pass or fail, and why."""
    if baseline is None:
        return {"passed": True, "reason": "No baseline yet, so nothing to compare with. Set one with --write-baseline."}
    if baseline["k"] != current["k"]:
        return {"passed": False, "reason": f"The baseline uses k = {baseline['k']} but this run uses k = {current['k']}."}
    floor = baseline["wilson_low"] - tolerance
    ok = current["wilson_low"] >= floor - 1e-9
    word = "at or above" if ok else "below"
    return {"passed": ok, "floor": floor,
            "reason": f"Lower bound on pass^{current['k']} is {current['wilson_low']:.1%}, {word} the main-branch "
                      f"baseline of {baseline['wilson_low']:.1%}" + (f" (minus a {tolerance:.1%} tolerance)" if tolerance else "") + "."}


def baseline_record(current: dict, source: str) -> dict:
    return {**current, "source": source, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.0f}%"


def markdown(current: dict, baseline: dict | None, verdict: dict, title: str = "Nightly pass^k gate") -> str:
    """The job-summary table (GitHub renders it on the workflow run page)."""
    k = current["k"]
    base_tasks = (baseline or {}).get("tasks", {})
    icon = "✅" if verdict["passed"] else "❌"
    lines = [f"## {icon} {title}: {'passed' if verdict['passed'] else 'FAILED'}", "", verdict["reason"], "",
             f"| Task | Passed | pass^{k} | Main baseline | Change |", "| --- | ---: | ---: | ---: | :---: |"]
    for tid, r in current["tasks"].items():
        b = base_tasks.get(tid)
        bv = b["pass^k"] if b else None
        change = "new" if b is None else "▲ better" if r["pass^k"] > bv + 1e-9 else "▼ worse" if r["pass^k"] < bv - 1e-9 else "same"
        passed = f"{r['c']}/{r['n']}" + (f" ({r['errors']} errored)" if r["errors"] else "")
        if not r["enough_trials"]:
            passed += f" ⚠️ fewer than {k}"
        lines.append(f"| `{tid}` | {passed} | {_pct(r['pass^k'])} | {_pct(bv)} | {change} |")
    lines.append(f"| **Overall** | | **{_pct(current['pass^k'])}** | **{_pct((baseline or {}).get('pass^k'))}** | |")
    lines += ["",
              f"**95% Wilson interval on pass^{k}** (over {len(current['tasks'])} tasks): "
              f"tonight {_pct(current['wilson_low'])} to {_pct(current['wilson_high'])}"
              + (f"; main {_pct(baseline['wilson_low'])} to {_pct(baseline['wilson_high'])}." if baseline else "."),
              "", f"<sub>pass^{k} is the chance all {k} tries of a task pass. The gate compares the low ends of the "
              "intervals. A task with fewer than k finished trials counts as 0."
              + (f" Baseline: {baseline.get('source', '?')}, {baseline.get('created', '?')}." if baseline else "")
              + "</sub>"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail if the lower Wilson bound on pass^k drops below the baseline.")
    parser.add_argument("runs", nargs="+", type=Path, help="Run files to merge (e.g. the 5 nightly jobs).")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--tolerance", type=float, default=0.0, help="Allowed drop, e.g. 0.05 for 5 points.")
    parser.add_argument("--summary", type=Path, help="Append the markdown table here ($GITHUB_STEP_SUMMARY).")
    parser.add_argument("--merged-out", type=Path, help="Also write all trials as one run file.")
    parser.add_argument("--write-baseline", type=Path, help="Save this run as a baseline file (no gate check).")
    args = parser.parse_args(argv)

    current = score(merge_runs(args.runs), args.k)
    if args.merged_out:
        write_merged(args.runs, args.merged_out)
    if args.write_baseline:
        args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
        source = ", ".join(p.name for p in args.runs)
        args.write_baseline.write_text(json.dumps(baseline_record(current, source), indent=1) + "\n")
        print(f"Saved baseline to {args.write_baseline}: pass^{args.k} {current['pass^k']:.0%}, "
              f"lower bound {current['wilson_low']:.1%}.")
        return 0
    baseline = json.loads(args.baseline.read_text()) if args.baseline.exists() else None
    verdict = decide(current, baseline, args.tolerance)
    text = markdown(current, baseline, verdict)
    print(text)
    if args.summary:
        with args.summary.open("a") as f:
            f.write(text)
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
