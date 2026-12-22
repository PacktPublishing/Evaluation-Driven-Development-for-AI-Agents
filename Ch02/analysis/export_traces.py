"""Export a sample of traces to a CSV for open coding in a spreadsheet.

Usage (from the repo root):
    python3 analysis/export_traces.py open-stack/runs/v0-sim-20261201T215533Z.jsonl
    python3 analysis/export_traces.py <traces.jsonl> --per-task 5 --out analysis/open_coding.csv

Takes the same number of trials from every task (passing and failing), so you see what the
grader misses as well as what it catches. The last three columns are blank for you to fill in.
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

RESULT_CHARS = 300  # tool results are long JSON; this is enough to see what came back


def transcript(trace: dict) -> str:
    lines = []
    for m in trace["messages"]:
        if m["role"] == "user":
            lines.append(f"CUSTOMER: {m['content']}")
        elif m["role"] == "assistant":
            if m.get("content"):
                lines.append(f"AGENT: {m['content']}")
            for call in m.get("tool_calls") or []:
                fn = call["function"]
                lines.append(f"  -> {fn['name']}({fn['arguments']})")
        elif m["role"] == "tool":
            result = m["content"]
            lines.append(f"     = {result[:RESULT_CHARS]}{' ...' if len(result) > RESULT_CHARS else ''}")
    closing = (trace.get("simulator") or {}).get("closing")
    if closing:
        lines.append(f"CUSTOMER (closing, not sent): {closing}")
    return "\n".join(lines)


def row(trace: dict) -> dict:
    sim = trace.get("simulator") or {}
    failed = [c["check"] if "check" in c else json.dumps(c) for c in trace["checks"] if not c["passed"]]
    return {
        "trace_id": f"{trace['task_id']}#{trace['trial']}",
        "task_id": trace["task_id"],
        "trial": trace["trial"],
        "passed": trace["passed"],
        "failed_checks": "\n".join(failed) or ("ERROR: " + trace["error"] if trace.get("error") else ""),
        "tools_called": ", ".join(c["tool"] for c in trace["tool_calls"]),
        "customer_turns": sim.get("customer_turns", ""),
        "end_reason": sim.get("end_reason", ""),
        "transcript": transcript(trace),
        "first_failure_note": "",  # open coding: the first thing that went wrong, in your words
        "failure_mode": "",        # axial coding: the group this note belongs to
        "new_task_idea": "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("traces", type=Path)
    parser.add_argument("--per-task", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("analysis/open_coding.csv"))
    args = parser.parse_args()

    by_task = defaultdict(list)
    for line in args.traces.read_text().splitlines():
        if line.strip():
            trace = json.loads(line)
            by_task[trace["task_id"]].append(trace)

    rng = random.Random(args.seed)
    sample = []
    for task_id in sorted(by_task):
        trials = by_task[task_id]
        sample += sorted(rng.sample(trials, min(args.per_task, len(trials))), key=lambda t: t["trial"])

    rows = [row(t) for t in sample]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(r["passed"] for r in rows)
    print(f"Wrote {len(rows)} traces from {len(by_task)} tasks to {args.out} ({passed} passed, {len(rows) - passed} failed).")


if __name__ == "__main__":
    main()
