"""Builds demo_v2.ipynb (Week 3). Edit here, then: uv run --group demo python notebooks/build_demo_v2.py"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def note(kind, text):
    """A coloured callout box, the same style as the Week 1 and 2 notebooks. kind: check | tip | warn."""
    colour, bg, label = {"check": ("#1f883d", "#dafbe1", "✅ Checkpoint"), "tip": ("#257de0", "#ddf4ff", "💡 In plain words"),
                         "warn": ("#9a6700", "#fff8c5", "⚠️ If something goes wrong")}[kind]
    return md(f"<div style='border-left:4px solid {colour};background:{bg};padding:8px 12px;border-radius:4px'>"
              f"\n\n**{label}.** {text}\n\n</div>")


cells = [
md("""# Week 3 capstone: is the agent reliable, or just lucky?

Week 1 ran each test once. Week 2 added a simulated customer and 100 conversations.
**This week's question:** if we run the same test 5 times, do we get the same answer? And how sure can we be?

It's still **agent v0**. What's new is how we measure it.

## The capstone, task by task
| # | Capstone task | Where | ✅ You're done when |
| --- | --- | --- | --- |
| 1 | **Run k = 5 trials per task, each from a clean environment** | Steps 1 and 2 | Step 1 shows identical fingerprints and refund `REF-A0001` on every clean try; step 2 shows a 10 × 5 grid |
| 2 | **Compute pass@1, pass@k and pass^k**, per task and overall | Step 3 | The per-test table has all three columns, plus an overall row |
| 3 | **Add Wilson intervals and a paired comparison** with another run | Step 4 | A range bar for every test, and a before → after chart with a sign-test p-value |
| 4 | **Plot pass@k against pass^k for k = 1 to 5** (Chapter 2's lead figure) | Step 3 | `3-pass-k-vs-pass-hat-k.png` and `.svg` in the figures folder |
| 5 | **Check you can trust the numbers** | Step 5 | Every line of the checklist is ✅ or ➖ (not applicable), none ❌ |

## What you'll learn
- Why every try needs a **clean start**, and how a **fingerprint** proves it.
- The difference between **pass@k** (can it do it?) and **pass^k** (does it do it every time?), with marbles.
- Why 5 out of 5 isn't proof, and what a **Wilson range** says instead.
- How to tell whether a change **really** helped: compare per test, then a **sign test**.

## Words you'll see
| Word | Meaning here |
| --- | --- |
| **Try / trial** | One full run of one test: a conversation, then the grade. |
| **n, c, k** | n = tries run, c = tries passed, k = how many tries you imagine drawing. |
| **Flaky** | A test that sometimes passes and sometimes fails. Only flaky tests open a gap between pass@k and pass^k. |
| **Fingerprint** | A short code computed from every row of a database. Same data, same code. |
| **95% range (Wilson interval)** | Where the true pass rate probably is, given only n tries. |
| **p-value (sign test)** | The chance a before-vs-after split this lopsided happens by luck. Below 0.05 = a real change. |

## How to use this notebook
- Choose what to run in the **settings** cell below, then use **Run → Run All Cells**. Cells run top to bottom,
  and each waits for the one before it.
- By default it **spends nothing**: it uses a run you've already saved. Change `WHAT_TO_RUN` to run the agent live.
- To keep the results, use **File → Save**. Every chart is also saved as a PNG file (step 5 lists where).
- To start over: **Kernel → Restart Kernel**, then run all cells again.

| `WHAT_TO_RUN` | What it does | Cost |
| --- | --- | --- |
| `"saved"` (default) | Uses a run you already have, e.g. Week 2's 100 traces | Free |
| `"rehearsal"` | 1 test × 5 tries, live: check it all works | About $0.75 |
| `"full"` | 10 tests × 5 tries, live: the real capstone run | About $7.50, about 10 minutes |

**Tip:** read it through on `"saved"` first. Then do a `"rehearsal"`, and only then a `"full"` run."""),
code("""# Settings: the only cell you need to change.

WHAT_TO_RUN = "saved"   # "saved":     use a run you already have (free)
                        # "rehearsal": 1 test x 5 tries, live (about $0.75)
                        # "full":      all 10 tests x 5 tries, live (about $7.50)
REHEARSAL_TASK = "no-duplicate-refund"   # the test used for "rehearsal"
TRIALS = 5              # tries per test (k). pass@k and pass^k need at least k tries.
SIMULATE = True         # True: a simulated customer chats with the agent (as in Week 2)
AGENT_MODEL = None      # None = claude-opus-5-5. Try "claude-haiku-5-5" for a less consistent agent.
RUN_NAME = None         # e.g. "v0-haiku-sim" to label a run; None = a timestamped name
CONCURRENCY = 4         # tries at once. Set 1 to run them one after another.
SAVED_RUN = None        # for "saved": None = the newest run with 5+ tries per test, or a file name in runs/
BACKEND = "gateway"     # Claude Code's gateway; "litellm" needs ANTHROPIC_API_KEY"""),
code("""# Setup: make open-stack/ importable. Nothing here calls a model.
import sys, json, tempfile
from pathlib import Path
OPEN_STACK = Path.cwd().parent
sys.path.insert(0, str(OPEN_STACK))

import matplotlib.pyplot as plt
from IPython.display import HTML, display
import ipywidgets as W

from agent import v0
from agent.backends import make_completion
from evals.harness import load_tasks, state_fingerprint
from evals.run import DEFAULT_SIM_MODELS, RUNS_DIR, new_trace_path, run_suite, summarize
from mcp_servers.db import build_database
from stats.report import (clean_start, compare, curve, format_comparison, format_report, latest_run, load_run,
                          overall, previous_run, task_row, _is_simulated)
from stats.visuals import (LiveGrid, checklist_html, html_table, load_trials, plot_comparison, plot_interval_shrinks,
                           plot_marbles, plot_pass_k, pass_k_headline, plot_results_grid, plot_wilson, save)

TASKS = {t["id"]: t for t in load_tasks()}
FIGURES = OPEN_STACK.parent / "analysis" / "figures"
assert WHAT_TO_RUN in ("saved", "rehearsal", "full"), "WHAT_TO_RUN must be 'saved', 'rehearsal' or 'full'"
print(f"{len(TASKS)} tests loaded. Mode: {WHAT_TO_RUN}.")"""),
note("warn", """- `ModuleNotFoundError: matplotlib`: open Jupyter with the demo group: `uv run --group demo jupyter lab`.
- `AssertionError: WHAT_TO_RUN must be…`: check the spelling in the settings cell.
- `NameError` in a later cell: a cell above it didn't run. Use **Run → Run All Cells**."""),

md("""## Step 1. A clean start for every try

Think of a driving test. Every candidate gets the same car, reset to the same state: same fuel, same mirrors.
If one candidate left the car in reverse, the next one's result would say more about them than about the
next driver.

Our "car" is the store's database: customers, orders, refunds and cases. Every try gets a **brand-new
copy**, built from the test's starting data and thrown away afterwards.

### 1a. Proof: a fingerprint of the starting data
A **fingerprint** is a short code computed from every row in the database. Same data gives the same code;
change one row and the code changes. Every try saves its starting fingerprint, so we can check that all
tries of a test began identically."""),
code("""task = TASKS["refund-over-500-requires-approval"]
tmp = Path(tempfile.mkdtemp())
db_a = str(build_database(tmp / "a.sqlite", task.get("fixtures")))
db_b = str(build_database(tmp / "b.sqlite", task.get("fixtures")))
fa, fb = state_fingerprint(db_a), state_fingerprint(db_b)

import sqlite3
conn = sqlite3.connect(db_b)
conn.execute("UPDATE cases SET status = 'resolved' WHERE id = 'CASE-T005'")  # change a single field
conn.commit(); conn.close()
fc = state_fingerprint(db_b)

display(HTML(html_table(["database", "fingerprint", "same as copy #1?", "what we expect"], [
    ["fresh copy #1", fa, "–", "–"],
    ["fresh copy #2", fb, "yes" if fb == fa else "no", "✅ the same: identical data" if fb == fa else "❌ should match"],
    ["copy #2 after changing one case's status", fc, "yes" if fc == fa else "no",
     "✅ different: the change shows" if fc != fa else "❌ should differ"],
], "Fingerprints of the starting database")))"""),
note("check", "Both rows in the last column should be ✅: two fresh copies match, and changing one field changes the fingerprint."),
md("""### 1b. What a clean start protects you from (free: a fake agent, no model)
A pretend agent that always does the same thing: refund the full $742.50 on order ORD-T005. It runs 3 times.

- **Left: one shared store.** Each try sees the refunds the earlier tries made. Agent v0's refund tool doesn't
  stop it, so the "same" try gives a different result each time, and the store refunds $2,227.50 on a $742.50 order.
- **Right: a clean store per try** (what the runner does). Every try gets refund `REF-A0001`, the first refund
  ever made in its own store. Every try sees exactly the same world."""),
code("""async def always_refunds(messages, tools):
    \"\"\"A pretend agent: issue the full refund, then say so. No model involved.\"\"\"
    usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    if messages[-1]["role"] == "tool":
        return {"role": "assistant", "content": "Refunded."}, usage
    args = {"order_id": "ORD-T005", "amount": 742.5, "reason": "changed_mind", "refund_method": "card", "return_channel": "mail"}
    call = {"id": "c1", "type": "function", "function": {"name": "issue_refund", "arguments": json.dumps(args)}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}, usage

ctx = task["context"]
shared_db = str(build_database(tmp / "shared.sqlite", task.get("fixtures")))
shared_rows, total = [], 0.0
for i in range(3):
    start = state_fingerprint(shared_db)
    state = await v0.run_conversation(shared_db, ctx["customer_id"], ctx["case_id"], ["Refund please."], always_refunds)
    refund = json.loads(state["tool_calls"][0]["result"])
    total += refund["amount"]
    shared_rows.append([f"#{i}", start, refund["id"], f"${total:,.2f}"])

clean = await run_suite([task], 3, always_refunds, "fake", tmp / "clean.jsonl", on_result=lambda r: None)
clean_rows = [[f"#{r['trial']}", r["start_state"], json.loads(r["tool_calls"][0]["result"])["id"], "$742.50"] for r in clean]

head = ["try", "starting fingerprint", "refund id", "refunded so far"]
display(HTML("<div style='display:flex;gap:40px;flex-wrap:wrap'>"
             f"<div>{html_table(head, shared_rows, '❌ One shared store')}</div>"
             f"<div>{html_table(head, clean_rows, '✅ A clean store per try')}</div></div>"))"""),
note("check", "On the left the refund id climbs (`REF-A0001`, `A0002`, `A0003`) and the total reaches $2,227.50. "
              "On the right every try gets `REF-A0001` and the same fingerprint. That's capstone task 1's clean start. "
              "It's also tested automatically: `uv run pytest -q tests/test_stats.py -k clean`."),

md("""## Step 2. Run every test 5 times

Each try is one full conversation: the customer (scripted or simulated) asks for something, the agent uses
its tools, and then the database is graded, exactly as in Weeks 1 and 2.

- In **"saved"** mode, this step loads an existing run (free).
- In **"rehearsal"** or **"full"** mode, it runs the agent live. The grid fills in as tries finish, so you can
  watch it. A full run takes about 10 minutes, and later cells wait for it to finish."""),
note("tip", "Why 5? One try tells you what happened once. Five tries of every test tell you how **often** it happens. "
            "That's the only way to spot a flaky test, and k = 5 is the largest k we can compute pass@k and pass^k for."),
code("""if WHAT_TO_RUN == "saved":
    RUN_FILE = (RUNS_DIR / SAVED_RUN) if SAVED_RUN else latest_run(TRIALS)
    assert RUN_FILE and RUN_FILE.exists(), "No saved run with enough tries. Set WHAT_TO_RUN = 'rehearsal'."
    print(f"Using the saved run {RUN_FILE.name} (no model calls).")
else:
    chosen = [TASKS[REHEARSAL_TASK]] if WHAT_TO_RUN == "rehearsal" else list(TASKS.values())
    complete, MODEL = make_completion(BACKEND, AGENT_MODEL)
    sim_complete = SIM_MODEL = None
    if SIMULATE:
        sim_complete, SIM_MODEL = make_completion(BACKEND, DEFAULT_SIM_MODELS[BACKEND])
    RUN_FILE = RUNS_DIR / f"{RUN_NAME}.jsonl" if RUN_NAME else new_trace_path(SIMULATE)
    print(f"{len(chosen)} tests x {TRIALS} tries = {len(chosen) * TRIALS} tries, each on a fresh database.")
    print(f"Agent: {MODEL}" + (f" · simulated customer: {SIM_MODEL}" if SIM_MODEL else "") + f" · saving to {RUN_FILE.name}")
    grid = LiveGrid([t["id"] for t in chosen], TRIALS).show()
    results = await run_suite(chosen, TRIALS, complete, MODEL, RUN_FILE, CONCURRENCY, grid.on_result,
                              sim_complete, SIM_MODEL)
    print(summarize(results, RUN_FILE))

counts = load_run(RUN_FILE)
trials = load_trials(RUN_FILE)
OUT = FIGURES / RUN_FILE.stem
print(f"{len(counts)} tests, {len(trials)} tries. Charts will be saved in {OUT}")"""),
code("""fig = plot_results_grid(trials, "Every try of every test", f"{RUN_FILE.name} · ✓ passed · ✗ failed · E errored")
save(fig, OUT, "1-results-grid")
plt.show()"""),
md("""**How to read it.** One row per test, one square per try. A row that's all ✓ or all ✗ is **consistent**.
A row with both is **flaky**: the agent sometimes gets it right. Flaky rows are the ones that make
the two lines in step 3 split apart."""),
note("check", "You should see one row per test, at least 5 squares each, and a score such as `10/10` on the right. "
              "With the saved Week 2 run (10 tries per test): 6 rows all ✓ and 4 rows all ✗, no flaky rows. "
              "If a live run shows grey **E** squares, those tries errored (a timeout or rate limit) and aren't counted. "
              "Lower `CONCURRENCY` and rerun."),

md("""## Step 3. pass@k and pass^k

For one test, we ran **n** tries and **c** passed. Put n marbles in a bag: c green (✓ passed) and the rest
red (✗ failed). Now draw k of them without looking.

- **pass@k**: the chance that **at least one** marble you draw is green. "Can the agent do it if it gets k
  chances?" It goes **up** as k grows.
- **pass^k**: the chance that **every** marble you draw is green. "Does it do it every time, k times in a row?"
  It goes **down** as k grows.
- **pass@1** is simply c / n, the pass rate. At k = 1 the two are the same.

Here's a test that passed 3 of 5 tries, drawing 2. Count the draws yourself:"""),
code("""fig = plot_marbles(n=5, c=3, k=2)
save(fig, OUT, "2-marbles")
plt.show()"""),
md("""**Try other numbers** with the sliders: n tries, c passes, k draws. (They only change the numbers below,
not your results.)"""),
code("""from stats.metrics import pass_at_k, pass_hat_k

def explore(n=5, c=3, k=2):
    if c > n or k > n:
        print("Need c ≤ n and k ≤ n."); return
    print(f"{c} of {n} tries passed.  pass@1 = {c / n:.0%}")
    print(f"pass@{k} = {pass_at_k(n, c, k):.0%}   (at least one of {k} passes)")
    print(f"pass^{k} = {pass_hat_k(n, c, k):.0%}   (all {k} pass)")

W.interact(explore, n=W.IntSlider(5, 1, 20), c=W.IntSlider(3, 0, 20), k=W.IntSlider(2, 1, 20));"""),
md("""### Your run, test by test
The same idea for every test in your run, at k = 5. The 95% range is explained in step 4."""),
code("""K = min(TRIALS, 5)
rows = []
for t in counts.values():
    r = task_row(t, K)
    pct = lambda x: "–" if x is None else f"{x:.0%}"
    kind = "flaky" if 0 < t.c < t.n else "always ✓" if t.c == t.n and t.n else "always ✗" if t.n else "–"
    rows.append([t.task_id, f"{t.c}/{t.n}", kind, pct(r["pass@1"]), f"{r['wilson'][0]:.0%} to {r['wilson'][1]:.0%}",
                 pct(r[f"pass@{K}"]), pct(r[f"pass^{K}"])])
o = overall(counts, K)
rows.append(["<b>overall (mean over tests)</b>", f"{o['c']}/{o['n']}", "", f"<b>{o['pass@1']:.0%}</b>", "",
             f"<b>{o[f'pass@{K}']:.0%}</b>" if o[f"pass@{K}"] is not None else "–",
             f"<b>{o[f'pass^{K}']:.0%}</b>" if o[f"pass^{K}"] is not None else "–"])
display(HTML(html_table(["test", "passed", "kind", "pass@1", "95% range", f"pass@{K}", f"pass^{K}"], rows)))
(OUT / "report.txt").parent.mkdir(parents=True, exist_ok=True)
(OUT / "report.txt").write_text(format_report(counts, K) + "\\n")"""),
note("check", "Check one row by hand with the marbles. A test with 3/5 should show pass@5 = 100% and pass^5 = 0%: "
              "with all 5 marbles drawn, at least one is green, but not all of them are. For an always-✓ test all "
              "three numbers are 100%; for an always-✗ test, all 0%. This table is capstone task 2; it's also saved as `report.txt`."),
md("""### Chapter 2's lead figure: pass@k against pass^k for k = 1 to 5
Each point is the average over all tests. The shaded space between the lines is the **reliability gap**:
how much of what the agent *can* do it doesn't do *every time*.

**If the lines are flat and on top of each other**, every test always passed or always failed. That's a
consistent agent (even when it's consistently wrong), not a bug. To see a gap, run a less consistent agent:
set `AGENT_MODEL = "claude-haiku-5-5"` and `RUN_NAME = "v0-haiku-sim"`, and run again."""),
code("""points = curve(counts, K)
if not points or points[0]["pass@k"] is None:
    print(f"Not enough tries: every test needs at least {K}. Run with TRIALS = {K}.")
else:
    flaky = sum(0 < t.c < t.n for t in counts.values())
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    plot_pass_k(points, pass_k_headline(points), f"{RUN_FILE.name} · {len(counts)} tests · {flaky} flaky", ax)
    fig.tight_layout()
    save(fig, OUT, "3-pass-k-vs-pass-hat-k")
    fig.savefig(OUT / "3-pass-k-vs-pass-hat-k.svg", bbox_inches="tight")
    plt.show()
    print(f"{'k':>2}  {'pass@k':>7}  {'pass^k':>7}")
    for p in points:
        print(f"{p['k']:>2}  {p['pass@k']:7.0%}  {p['pass^k']:7.0%}")"""),
note("check", "Capstone task 4 is done when the figure is saved as PNG and SVG (step 5 lists the files). Both lines start at "
              "the same point at k = 1. Then the blue line (pass@k) goes up or stays flat, and the orange one (pass^k) goes "
              "down or stays flat. If blue ever goes **down**, something is wrong with the run file."),

md("""## Step 4. How sure are we?

### 4a. A range, not just a number
5 passes out of 5 doesn't prove the agent always passes. An agent that passes 80% of the time gets 5 of 5
about a third of the time. The **95% Wilson range** is where the true pass rate probably is. With few tries,
the range is wide, and that's the honest answer."""),
code("""fig = plot_wilson(counts, "Each test's pass rate, with its 95% range", f"{RUN_FILE.name} · dot = measured · bar = probably somewhere here")
save(fig, OUT, "4-wilson-ranges")
plt.show()"""),
note("tip", "Read each bar as: *the true pass rate is probably somewhere in here*. For 10/10 the bar runs from "
            "72% to 100%, so even a perfect score leaves room for a 1-in-4 failure rate. Two tests whose bars overlap a "
            "lot might not really differ. The next chart shows why more tries narrow the bar."),
code("""fig = plot_interval_shrinks(0.6)
save(fig, OUT, "5-ranges-shrink-with-more-tries")
plt.show()"""),
md("""### 4b. Did a change help? Before vs after, test by test
To compare two runs fairly, compare the **same tests**. Each test is a pair: its pass rate before and
after. Count the tests that got better and the ones that got worse.

If the change did nothing, each changed test is like a coin flip: equally likely to go up or down. The
**sign test** gives the chance of a split this lopsided from a fair coin:

- 8 better, 0 worse: p = 0.008. Very unlikely to be luck.
- 3 better, 0 worse: p = 0.25. Could easily be luck.

Below 0.05, we call it a real change.

`BASELINE` picks the "before" run: `"previous"` (the run before this one) or a file name in `runs/`.
To **test the test** (an A/A test), run the same agent twice and compare. It should say *no clear change*."""),
code("""BASELINE = "previous"

if BASELINE == "previous":
    base = previous_run(RUN_FILE)
    if base is None:  # nothing older: use the other run of the same kind that shares the most tests
        others = [p for p in RUNS_DIR.glob("*.jsonl")
                  if p.resolve() != RUN_FILE.resolve() and _is_simulated(p) == _is_simulated(RUN_FILE)]
        shared = {p: len(set(load_run(p)) & set(counts)) for p in others}
        others = sorted((p for p in others if shared[p]), key=lambda p: (shared[p], p.stat().st_mtime), reverse=True)
        base = others[0] if others else None
        if base:
            print(f"No older run to compare with, so using the one that shares the most tests: {base.name}")
else:
    base = RUNS_DIR / BASELINE

if base is None:
    print("No other run of the same kind to compare with. Run the suite twice, then rerun this cell.")
else:
    cmp = compare(load_run(base), counts, K)
    fig = plot_comparison(cmp, base.name, RUN_FILE.name)
    save(fig, OUT, "6-before-after")
    plt.show()
    print(format_comparison(cmp, K, base.name, RUN_FILE.name))"""),
note("check", "Capstone task 3 is done when you see a before → after chart and a line ending in `sign test p = …`. "
              "Comparing two runs of the **same** agent should say *no clear change*. That's the A/A test in step 5. "
              "If it says better or worse, the noise is bigger than you think: run more tries."),

md("""## Step 5. Can we trust these results?"""),
code("""recorded = any(t.starts for t in counts.values())
dirty = clean_start(counts)
errors = sum(t.errors for t in counts.values())
enough = all(t.n >= K for t in counts.values())
meet = bool(points) and points[0]["pass@k"] is not None and abs(points[0]["pass@k"] - points[0]["pass^k"]) < 1e-9
display(HTML(checklist_html([
    ("Clean start", (not dirty) if recorded else None,
     "Every try of each test began from an identical database." if recorded and not dirty
     else f"Tries leaked into each other: {', '.join(dirty)}. Don't use this run." if dirty
     else "Not recorded: this run is older than the fingerprint. A new run will record it."),
    (f"At least {K} finished tries per test", enough, "Needed for pass@k and pass^k." if enough else f"Run with TRIALS = {K}."),
    ("No errored tries", errors == 0, "Errored tries (timeouts, rate limits) are left out of the counts." if not errors
     else f"{errors} tries errored and were left out. Fix the cause and rerun."),
    ("The two lines meet at k = 1", meet if points else None, "pass@1 and pass^1 are both the pass rate."),
    ("A/A test", None, "Run the same agent twice and compare in step 4b: it should say no clear change."),
])))
print("Saved files:")
for p in sorted(OUT.iterdir()):
    print("  ", p)
print("Run file:", RUN_FILE)"""),
md("""## Keep a copy of everything
- **This notebook with all its outputs:** File → Save. To share it as one web page, run this in a terminal:
  `uv run --group demo jupyter nbconvert --to html notebooks/demo_v2.ipynb`
- **The charts and the text report:** the folder printed above, in `analysis/figures/<run name>/`.
- **Every conversation:** the run file in `open-stack/runs/`. `demo_v1.ipynb` step 6 replays any of them.

What each number means, with worked examples: `open-stack/stats/README.md`.

## Week 3 capstone checklist
- [ ] **1. Clean start, k = 5:** step 1's tables look right, and step 2's grid has at least 5 tries for every test.
      For the full capstone, do one `"full"` live run so the fingerprints are recorded (older runs don't have them).
- [ ] **2. pass@1, pass@k, pass^k:** the per-test table and the overall row in step 3, saved as `report.txt`.
- [ ] **3. Wilson ranges and a paired comparison:** both charts in step 4, with a sign-test p-value.
- [ ] **4. The lead figure:** `3-pass-k-vs-pass-hat-k.png` and `.svg` saved in `analysis/figures/<run>/`.
- [ ] **5. Trust:** the step 5 checklist has no ❌. Ideally, also run an A/A test (two runs of the same agent).

**To see a real gap between the two lines**, run a less consistent agent: `WHAT_TO_RUN = "full"`,
`AGENT_MODEL = "claude-haiku-5-5"`, `RUN_NAME = "v0-haiku-sim"`. Then set `BASELINE` in step 4 to your v0
run file to compare the two.

## Next
v0 fails the same 4 policy tests every time, consistently. The next step is to **teach the agent the
rules** (agent v1), then use step 4's paired comparison to prove it got better without breaking the 6 tests
it already passes."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = Path(__file__).with_name("demo_v2.ipynb")
nbf.write(nb, out)
print("wrote", out)
