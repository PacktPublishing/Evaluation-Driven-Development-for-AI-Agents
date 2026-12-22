"""Open coding in Jupyter: read one trace at a time and write a note on the first thing that went wrong.

In a notebook under open-stack/notebooks/, run a cell with:
    %run -i ../../analysis/open_coding_widget.py
It codes the newest run; to pick another, set CODE_RUN = "v0-sim-<stamp>.jsonl" in the same cell first. Notes are saved to
analysis/open_coding_<run>.csv after every click, and reloaded when you run the cell again.
"""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import ipywidgets as W
from IPython.display import display

RUNS_DIR = Path.cwd().parent / "runs"
TRACE_FILE = (RUNS_DIR / CODE_RUN) if globals().get("CODE_RUN") else max(
    (p for p in RUNS_DIR.glob("*.jsonl") if p.stat().st_size > 0), key=lambda p: p.stat().st_mtime)
PER_TASK = 5                   # 5 trials x 10 tasks = 50 traces
NOTES = Path.cwd().parent.parent / "analysis" / f"open_coding_{TRACE_FILE.stem}.csv"

by_task = defaultdict(list)
for line in TRACE_FILE.read_text().splitlines():
    if line.strip():
        t = json.loads(line); by_task[t["task_id"]].append(t)
rng = random.Random(0)
sample = [t for tid in sorted(by_task)
          for t in sorted(rng.sample(by_task[tid], min(PER_TASK, len(by_task[tid]))), key=lambda t: t["trial"])]
ids = [f"{t['task_id']}#{t['trial']}" for t in sample]

notes = {i: {"first_failure_note": "", "failure_mode": ""} for i in ids}
if NOTES.exists():             # pick up where you left off
    for r in csv.DictReader(NOTES.open()):
        if r["trace_id"] in notes:
            notes[r["trace_id"]] = {"first_failure_note": r["first_failure_note"], "failure_mode": r["failure_mode"]}

def save():
    NOTES.parent.mkdir(parents=True, exist_ok=True)
    with NOTES.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trace_id", "task_id", "trial", "passed", "first_failure_note", "failure_mode"])
        for t, i in zip(sample, ids):
            w.writerow([i, t["task_id"], t["trial"], t["passed"], notes[i]["first_failure_note"], notes[i]["failure_mode"]])

def show(t):
    sim = t.get("simulator") or {}
    print(f"{t['task_id']}  trial {t['trial']}   {'PASSED' if t['passed'] else 'FAILED'}   "
          f"customer turns {sim.get('customer_turns', '-')}, ended by {sim.get('end_reason', '-')}\n")
    for m in t["messages"]:
        if m["role"] == "user":
            print("CUSTOMER:", m["content"], "\n")
        elif m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                print("  ->", tc["function"]["name"], tc["function"]["arguments"])
            if m["content"]:
                print("AGENT:", m["content"], "\n")
        elif m["role"] == "tool":
            print("     =", m["content"][:300] + (" ..." if len(m["content"]) > 300 else ""))
    if sim.get("closing"):
        print("\nCUSTOMER (closing, not sent):", sim["closing"])
    print("\nChecks:")
    for c in t["checks"]:
        print(" ", "PASS" if c["passed"] else "FAIL", c["check"], " actual:", c["actual"])

pos = 0
view = W.Output(layout=W.Layout(height="520px", overflow="auto", border="1px solid #ccc", padding="8px"))
note = W.Textarea(placeholder="First thing that went wrong (or 'clean')", layout=W.Layout(width="100%", height="60px"))
mode = W.Text(placeholder="Failure mode (fill in later, during axial coding)", layout=W.Layout(width="100%"))
where = W.Label()
prev, nxt = W.Button(description="◀ Previous"), W.Button(description="Save + next ▶", button_style="primary")

def render():
    i = ids[pos]
    note.value, mode.value = notes[i]["first_failure_note"], notes[i]["failure_mode"]
    done = sum(1 for n in notes.values() if n["first_failure_note"].strip())
    where.value = f"Trace {pos + 1} of {len(ids)}   ({done} noted, saved to {NOTES.name})"
    view.clear_output()
    with view:
        show(sample[pos])

def keep():
    notes[ids[pos]] = {"first_failure_note": note.value.strip(), "failure_mode": mode.value.strip()}
    save()

def go(step):
    global pos
    keep()
    pos = max(0, min(len(ids) - 1, pos + step))
    render()

prev.on_click(lambda _: go(-1)); nxt.on_click(lambda _: go(1))
render()
print(f"Coding {len(ids)} traces from {TRACE_FILE.name}")
display(W.VBox([where, view, note, mode, W.HBox([prev, nxt])]))
