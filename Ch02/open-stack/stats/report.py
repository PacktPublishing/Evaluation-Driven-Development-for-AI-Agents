"""Turn a run file (runs/*.jsonl) into pass@1, pass@k and pass^k, and compare two runs.

    uv run python -m stats.report runs/v0-sim-20261201T215533Z.jsonl          # k = 5
    uv run python -m stats.report runs/NEW.jsonl --k 3
    uv run python -m stats.report runs/NEW.jsonl --baseline previous          # vs the run before it
    uv run python -m stats.report runs/NEW.jsonl --baseline runs/OLD.jsonl

Trials that errored (a crash or timeout, not the agent's answer) are left out of n and counted
separately, because they say nothing about the agent. Overall numbers are the mean over tasks,
so every task counts the same however many trials it had.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from stats.metrics import pass_at_1, pass_at_k, pass_hat_k, sign_test, wilson

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"
DEFAULT_K = 5


@dataclass
class TaskCounts:
    task_id: str
    n: int = 0            # trials that ran to the end (errored ones left out)
    c: int = 0            # of those, how many passed
    errors: int = 0
    starts: frozenset = frozenset()  # distinct starting-database fingerprints seen


def load_run(path: str | Path) -> dict[str, TaskCounts]:
    """Count trials and passes per task, in the order tasks first appear in the file."""
    counts: dict[str, TaskCounts] = {}
    starts: dict[str, set] = defaultdict(set)
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        t = counts.setdefault(r["task_id"], TaskCounts(r["task_id"]))
        if r.get("start_state"):
            starts[r["task_id"]].add(r["start_state"])
        if r.get("error"):
            t.errors += 1
        else:
            t.n += 1
            t.c += bool(r["passed"])
    for task_id, s in starts.items():
        counts[task_id].starts = frozenset(s)
    return counts


def task_row(t: TaskCounts, k: int) -> dict:
    """pass@1 with its Wilson interval, and pass@k / pass^k (None if fewer than k trials)."""
    row = {"task_id": t.task_id, "n": t.n, "c": t.c, "errors": t.errors,
           "pass@1": pass_at_1(t.n, t.c) if t.n else None, "wilson": wilson(t.c, t.n),
           f"pass@{k}": None, f"pass^{k}": None}
    if t.n >= k:
        row[f"pass@{k}"] = pass_at_k(t.n, t.c, k)
        row[f"pass^{k}"] = pass_hat_k(t.n, t.c, k)
    return row


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def overall(counts: dict[str, TaskCounts], k: int) -> dict:
    """Mean over tasks. The interval is Wilson on all trials pooled; it treats trials as
    independent, which they aren't quite (trials of one task tend to agree), so read it as
    a lower bound on the uncertainty."""
    rows = [task_row(t, k) for t in counts.values()]
    usable = [r for r in rows if r[f"pass@{k}"] is not None]
    n, c = sum(t.n for t in counts.values()), sum(t.c for t in counts.values())
    return {"tasks": len(rows), "tasks_with_k": len(usable), "n": n, "c": c,
            "errors": sum(t.errors for t in counts.values()),
            "pass@1": _mean([r["pass@1"] for r in rows if r["pass@1"] is not None]),
            "wilson": wilson(c, n),
            f"pass@{k}": _mean([r[f"pass@{k}"] for r in usable]),
            f"pass^{k}": _mean([r[f"pass^{k}"] for r in usable])}


def curve(counts: dict[str, TaskCounts], k_max: int = DEFAULT_K) -> list[dict]:
    """Overall pass@k and pass^k for k = 1..k_max, over the tasks with at least k_max trials."""
    usable = [t for t in counts.values() if t.n >= k_max]
    return [{"k": k,
             "pass@k": _mean([pass_at_k(t.n, t.c, k) for t in usable]),
             "pass^k": _mean([pass_hat_k(t.n, t.c, k) for t in usable])}
            for k in range(1, k_max + 1)]


def clean_start(counts: dict[str, TaskCounts]) -> list[str]:
    """Tasks whose trials did NOT all start from the same database (should be none)."""
    return [t.task_id for t in counts.values() if len(t.starts) > 1]


def compare(before: dict[str, TaskCounts], after: dict[str, TaskCounts], k: int) -> dict:
    """Paired comparison: the same tasks, before and after a change.

    Each task is a pair. A task is better if its pass@1 went up, worse if it went down.
    Trials aren't paired (trial 3 before has nothing to do with trial 3 after); tasks are.
    """
    shared = [tid for tid in after if tid in before and before[tid].n and after[tid].n]
    rows = []
    for tid in shared:
        b, a = task_row(before[tid], k), task_row(after[tid], k)
        delta = a["pass@1"] - b["pass@1"]
        hat = (a[f"pass^{k}"] - b[f"pass^{k}"]) if a[f"pass^{k}"] is not None and b[f"pass^{k}"] is not None else None
        rows.append({"task_id": tid, "before": b, "after": a, "delta": delta, f"delta^{k}": hat,
                     "verdict": "better" if delta > 0 else "worse" if delta < 0 else "same"})
    better = sum(r["verdict"] == "better" for r in rows)
    worse = sum(r["verdict"] == "worse" for r in rows)
    hats = [r[f"delta^{k}"] for r in rows if r[f"delta^{k}"] is not None]
    return {"rows": rows, "better": better, "worse": worse, "same": len(rows) - better - worse,
            "mean_delta": _mean([r["delta"] for r in rows]), f"mean_delta^{k}": _mean(hats),
            "p_value": sign_test(better, worse),
            "only_before": sorted(set(before) - set(after)), "only_after": sorted(set(after) - set(before))}


def _is_simulated(path: Path) -> bool:
    first = next((l for l in path.read_text().splitlines() if l.strip()), "{}")
    return "simulator" in json.loads(first)


def previous_run(path: str | Path, runs_dir: Path | None = None) -> Path | None:
    """The newest run file older than `path`, of the same kind (simulated or scripted), that
    shares at least one task with it."""
    path = Path(path).resolve()
    runs_dir = runs_dir or path.parent
    mine, sim = set(load_run(path)), _is_simulated(path)
    older = sorted((p for p in runs_dir.glob("*.jsonl")
                    if p.resolve() != path and p.stat().st_mtime < path.stat().st_mtime),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    for p in older:
        if _is_simulated(p) == sim and mine & set(load_run(p)):
            return p
    return None


def latest_run(k: int = DEFAULT_K, runs_dir: Path = RUNS_DIR, simulated: bool | None = None) -> Path | None:
    """The newest run file in which every task has at least k finished trials."""
    for p in sorted(runs_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        counts = load_run(p)
        if counts and all(t.n >= k for t in counts.values()) and simulated in (None, _is_simulated(p)):
            return p
    return None


# ---------- printing ----------

def _pct(x: float | None) -> str:
    return "   -" if x is None else f"{x * 100:4.0f}%"


def _ci(ci: tuple[float, float]) -> str:
    return f"[{ci[0] * 100:3.0f}%, {ci[1] * 100:3.0f}%]"


def format_report(counts: dict[str, TaskCounts], k: int = DEFAULT_K) -> str:
    width = max([len(t) for t in counts] + [7])
    head = f"{'task':<{width}}  passed  pass@1  95% Wilson    pass@{k}  pass^{k}"
    lines = [head, "-" * len(head)]
    for t in counts.values():
        r = task_row(t, k)
        err = f"  ({t.errors} errored)" if t.errors else ""
        lines.append(f"{t.task_id:<{width}}  {t.c:>2}/{t.n:<3}  {_pct(r['pass@1'])}  {_ci(r['wilson'])}  "
                     f"{_pct(r[f'pass@{k}'])}   {_pct(r[f'pass^{k}'])}{err}")
    o = overall(counts, k)
    lines += ["-" * len(head),
              f"{'overall':<{width}}  {o['c']:>2}/{o['n']:<3}  {_pct(o['pass@1'])}  {_ci(o['wilson'])}  "
              f"{_pct(o[f'pass@{k}'])}   {_pct(o[f'pass^{k}'])}"]
    notes = []
    if o["tasks_with_k"] < o["tasks"]:
        notes.append(f"pass@{k} and pass^{k} need at least {k} finished trials per task: "
                     f"{o['tasks'] - o['tasks_with_k']} task(s) left out. Run with --trials {k}.")
    if o["errors"]:
        notes.append(f"{o['errors']} trial(s) errored and are left out of n.")
    dirty = clean_start(counts)
    if dirty:
        notes.append(f"WARNING: trials did not all start from the same database: {', '.join(dirty)}")
    elif any(t.starts for t in counts.values()):
        notes.append("Clean start: every trial of each task began from an identical database.")
    return "\n".join(lines + [""] + notes if notes else lines)


def format_comparison(cmp: dict, k: int = DEFAULT_K, before_name: str = "before",
                      after_name: str = "after") -> str:
    rows = cmp["rows"]
    width = max([len(r["task_id"]) for r in rows] + [7])
    head = f"{'task':<{width}}  before          after           change  verdict"
    lines = [f"Paired comparison by task: {before_name} -> {after_name}", head, "-" * len(head)]
    for r in rows:
        b, a = r["before"], r["after"]
        lines.append(f"{r['task_id']:<{width}}  {b['c']:>2}/{b['n']:<3} {_pct(b['pass@1'])}     "
                     f"{a['c']:>2}/{a['n']:<3} {_pct(a['pass@1'])}     {r['delta'] * 100:+5.0f}   {r['verdict']}")
    p = cmp["p_value"]
    verdict = ("Better overall" if cmp["better"] > cmp["worse"] else "Worse overall") if p < 0.05 else "No clear change"
    lines += ["-" * len(head),
              f"{cmp['better']} better, {cmp['worse']} worse, {cmp['same']} same. "
              f"Mean change in pass@1: {cmp['mean_delta'] * 100:+.1f} points"
              + (f"; in pass^{k}: {cmp[f'mean_delta^{k}'] * 100:+.1f} points." if cmp[f"mean_delta^{k}"] is not None else "."),
              f"Sign test p = {p:.3f}: {verdict}" + (" (p < 0.05)." if p < 0.05 else " (p >= 0.05; could be noise).")]
    if cmp["only_before"] or cmp["only_after"]:
        lines.append(f"Not paired (in one run only): {', '.join(cmp['only_before'] + cmp['only_after'])}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="pass@1, pass@k and pass^k for a run, and a paired comparison.")
    parser.add_argument("run", type=Path, help="A runs/*.jsonl file.")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--baseline", help="'previous' (the run before this one) or a runs/*.jsonl path.")
    args = parser.parse_args()

    counts = load_run(args.run)
    print(f"Run: {args.run}\n")
    print(format_report(counts, args.k))
    if args.baseline:
        base = previous_run(args.run) if args.baseline == "previous" else Path(args.baseline)
        if base is None:
            print("\nNo earlier run of the same kind to compare with.")
            return
        print()
        print(format_comparison(compare(load_run(base), counts, args.k), args.k, base.name, args.run.name))


if __name__ == "__main__":
    main()
