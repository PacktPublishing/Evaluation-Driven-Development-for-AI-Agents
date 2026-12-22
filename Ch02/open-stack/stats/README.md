# stats/: how good is the agent, and how sure are we?

One eval trial is a coin toss you can't see inside. This folder turns many trials into four
numbers you can trust, and tells you whether a change made things better.

| File | What it does |
| --- | --- |
| `metrics.py` | The formulas: pass@1, pass@k, pass^k, Wilson interval, sign test. Standard library only. |
| `report.py` | Reads a run file (`runs/*.jsonl`), prints the per-task table, and compares two runs. |
| `../notebooks/pass_k.ipynb` | Draws pass@k against pass^k for k = 1 to 5 (Chapter 2's lead figure). |
| `visuals.py` | The charts and the live results grid used by `../notebooks/demo_v2.ipynb` (needs the demo group). |
| `../notebooks/demo_v2.ipynb` | All of Week 3, step by step, as pictures. Start here if the terminal output is hard to follow. |
| `../tests/test_stats.py` | Checks every formula against numbers you can work out by hand, plus the clean-start guarantee. |

## The four tasks, in plain words

### 1. Run each task 5 times, from a clean start

An AI agent doesn't answer the same way twice. One run of a task tells you what happened once.
Five runs tell you how often it happens.

`uv run python -m evals.run` now runs **5 trials per task** by default (`--trials` to change).
Every trial gets a **brand-new database** built from the task's fixtures. Think of a driving
test where every candidate gets a freshly reset car. If trial 1 issues a refund, trial 2 must not
see it.

To prove it, each trial saves a fingerprint of its starting database (`start_state`, a short hash
of every row). All trials of a task must have the same fingerprint. The run's report says
*"Clean start: every trial of each task began from an identical database"*, or prints a WARNING.

### 2. pass@1, pass@k and pass^k

For one task, you ran **n** trials and **c** passed.

| Number | Formula | Question it answers |
| --- | --- | --- |
| pass@1 | c / n | How often does a single try succeed? |
| pass@k | 1 − C(n−c, k) / C(n, k) | If I get k tries, how likely is **at least one** to succeed? |
| pass^k | C(c, k) / C(n, k) | If I get k tries, how likely is **every one** to succeed? |

C(a, b) is "a choose b", the number of ways to pick b things from a. pass@k is the estimator from
Chen et al. (2021); pass^k is from the tau-bench paper (Yao et al., 2024). Both need n ≥ k.

**Marbles.** Put n marbles in a bag: c green (pass), the rest red (fail). Draw k without looking.
pass@k is the chance you get at least one green. pass^k is the chance they're all green.

**Worked example.** n = 5, c = 3, k = 2. There are C(5,2) = 10 possible pairs.
- Pairs with no green: C(2,2) = 1. So pass@2 = 1 − 1/10 = **90%**.
- Pairs that are both green: C(3,2) = 3. So pass^2 = 3/10 = **30%**.
- pass@1 = 3/5 = **60%**, between the two.

As k grows, pass@k climbs toward 100% and pass^k falls toward 0%. **pass@k says what the agent
can do. pass^k says what it reliably does.** A customer gets one try, and you have thousands of
customers, so pass^k is the one your users feel.

**Overall** numbers are the mean over tasks, so each task counts the same.

**When the lines are flat.** If every task always passes or always fails, pass@k = pass^k =
pass@1 for every k. Agent v0's 100-trace run is like that: 6 tasks pass 10/10, 4 fail 10/10, so
both lines sit at 60%. That's a consistent agent, not a bug. A gap only appears when some tasks
are **mixed** (pass sometimes, fail sometimes).

### 3. Wilson intervals and a paired comparison

**Wilson interval.** 5 passes out of 5 doesn't prove the agent always passes. It's what you'd
often see from an agent that passes 80% of the time. The 95% Wilson interval is the range the
true pass rate probably lies in: for 5/5 it's 57% to 100%; for 10/10, 72% to 100%. More trials
give a narrower range. (The textbook "rate ± 2 standard errors" gives 100% ± 0% for 5/5, which is
wrong; Wilson fixes that.) The overall interval pools all trials, which treats them as
independent. They aren't quite, so read it as the least uncertainty you have.

**Paired comparison.** To ask "did my change help?", compare the **same tasks** before and after.
Each task is a pair. Count tasks that got better and tasks that got worse (ties are left out).
If the change did nothing, each changed task is a coin flip, equally likely to go up or down.
The **sign test** gives the chance of a split this lopsided from a fair coin:

- 8 better, 0 worse: p = 0.008. Very unlikely to be luck: the change helped.
- 3 better, 0 worse: p = 0.25. Could easily be luck. Run more trials or more tasks.

Trials aren't paired (trial 3 before has nothing to do with trial 3 after). Tasks are. That's why
the comparison is per task.

### 4. The chart

`notebooks/pass_k.ipynb` plots overall pass@k (blue, rising) and pass^k (orange, falling) for
k = 1 to 5. The shaded space between them is the **reliability gap**. It saves the figure to
`analysis/figures/pass_k_<run>.png` and `.svg`. A second, clearly labelled **illustrative**
figure shows two made-up agents with the same 60% pass rate: one consistent (pass^5 = 60%), one
flaky (pass^5 = 9%).

## How to run it

All commands run from `open-stack/`.

```bash
# 1. Run the suite: 10 tasks x 5 trials, simulator on. Costs roughly $7 (about $0.15 a trial).
uv run python -m evals.run --backend gateway --simulate

# A variant to compare against, labelled with --out. A cheaper model is usually less consistent:
uv run python -m evals.run --backend gateway --simulate --model claude-haiku-5-5 --out runs/v0-haiku-sim.jsonl

# 2. Report on any run (the runner also prints this at the end)
uv run python -m stats.report runs/v0-sim-20261201T215533Z.jsonl

# 3. Compare with the run before it (same kind of run, shared tasks), or with a named run
uv run python -m stats.report runs/v0-haiku-sim.jsonl --baseline previous
uv run python -m stats.report runs/v0-haiku-sim.jsonl --baseline runs/v0-sim-20261201T215533Z.jsonl

# 4. The chart: open the notebook and run all cells (set RUN to pick a file)
uv run --group demo jupyter lab notebooks/pass_k.ipynb
```

Use `--k 3` on `stats.report` for a different k, and `--trials 1` on the runner for a quick,
cheap smoke test (pass@k columns show `-` because there aren't enough trials).

## How to test it (no model calls, free)

```bash
uv run pytest -q tests/test_stats.py   # formulas, report, comparison, clean start
uv run pytest -q                       # everything
```

`test_stats.py` checks the worked example above (90% and 30%), the Wilson values for 3/5, 0/5 and
5/5, the sign test, the per-task and overall numbers on small made-up run files, and
`test_every_trial_starts_from_a_clean_database`: a fake agent issues the same refund in 5
parallel trials, and every one must start from the same fingerprint and get refund id
`REF-A0001` (the first refund ever issued in its database). If trials shared a database, the
second would get `REF-A0002`.

## How to validate a real run

1. **Clean start.** The report says "Clean start: every trial…". A WARNING means trials leaked.
   Don't use that run. (Runs made before this change have no fingerprint, so the line is missing.)
2. **Enough trials.** No note saying a task has fewer than k finished trials.
3. **Errors.** Errored trials (timeouts, rate limits) are left out of n and counted separately.
   If there are many, fix the cause and rerun.
4. **The lines meet at k = 1.** pass@1 and pass^1 are both the pass rate.
5. **A/A test.** Run the same agent twice and compare: `--baseline previous` should say
   *No clear change*. If it says better or worse, the noise is bigger than you think.
6. **Hand check one task.** Take a row with, say, 3/5 and work out pass@2 and pass^2 with the
   marbles. It should be 90% and 30%.
7. **Known-good change.** Fix one failing rule (e.g. the $500 approval in an agent v1) and
   compare with v0. That task should show "better" and the untouched tasks should mostly show "same".

## The nightly gate (`stats/gate.py`)

The nightly workflow runs 5 trials of every task in 5 parallel jobs, then the gate:

1. **Merge** the 5 files into one run (`--merged-out`); trials are renumbered 0 to 4.
2. **Score.** For each task, pass^5 is 1 if all 5 trials passed and 0 otherwise. A task with
   fewer than 5 finished trials (say, one lost to an outage) scores 0, so errors can't sneak a pass.
   Overall pass^5 is the share of tasks that scored 1, with a Wilson range over the 10 tasks.
3. **Compare** with main's baseline, `baselines/main.json` (in CI it's always read from main, so
   a pull request can't lower the bar). **Fail** if tonight's low end is below the baseline's low
   end minus `--tolerance` (default 0).
4. **Report.** `--summary FILE` appends the table (task, passed, pass^5, baseline, change) as
   markdown; in CI that file is `$GITHUB_STEP_SUMMARY`.

Today's baseline (agent v0): pass^5 60%, low end 31.3%. One task turning flaky drops it to 50%
(low end 23.7%) and fails; one more task always passing lifts it to 70% (39.7%) and passes.
To raise the bar after a better night: `uv run python -m stats.gate runs/GOOD.jsonl --write-baseline baselines/main.json`,
then open a pull request. Tests: `tests/test_gate.py`.
