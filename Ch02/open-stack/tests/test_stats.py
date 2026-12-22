"""pass@k, pass^k, Wilson intervals, the paired comparison, and the clean-start guarantee.

Every expected number here can be checked by hand; stats/README.md works through them.
"""

import json
import os
from math import isclose

import pytest

from evals.harness import load_tasks, run_trial, state_fingerprint
from mcp_servers.db import build_database
from stats.metrics import pass_at_1, pass_at_k, pass_hat_k, sign_test, wilson
from stats.report import clean_start, compare, curve, format_comparison, format_report, load_run, overall, previous_run


# ---------- the formulas, on numbers you can check by hand ----------

def test_pass_at_k_and_pass_hat_k_for_3_of_5():
    # 5 marbles, 3 green. Draw 2: C(5,2) = 10 pairs; C(2,2) = 1 is all red; C(3,2) = 3 are all green.
    assert pass_at_1(5, 3) == 0.6
    assert isclose(pass_at_k(5, 3, 2), 0.9)   # 1 - 1/10
    assert isclose(pass_hat_k(5, 3, 2), 0.3)  # 3/10
    assert pass_at_k(5, 3, 5) == 1.0          # draw all 5: a green is certain
    assert pass_hat_k(5, 3, 5) == 0.0         # ...and so is a red


def test_k_equals_1_is_just_the_pass_rate():
    for c in range(6):
        assert isclose(pass_at_k(5, c, 1), c / 5) and isclose(pass_hat_k(5, c, 1), c / 5)


def test_all_pass_or_all_fail_gives_flat_lines():
    for k in range(1, 6):
        assert pass_at_k(5, 5, k) == pass_hat_k(5, 5, k) == 1.0
        assert pass_at_k(5, 0, k) == pass_hat_k(5, 0, k) == 0.0


def test_pass_at_k_rises_and_pass_hat_k_falls_as_k_grows():
    at = [pass_at_k(10, 7, k) for k in range(1, 6)]
    hat = [pass_hat_k(10, 7, k) for k in range(1, 6)]
    assert at == sorted(at) and hat == sorted(hat, reverse=True)
    assert all(h <= 0.7 <= a for a, h in zip(at, hat))


def test_k_larger_than_n_is_refused():
    with pytest.raises(ValueError, match="run at least k trials"):
        pass_at_k(3, 2, 5)
    with pytest.raises(ValueError):
        pass_hat_k(5, 6, 2)  # more passes than trials


def test_wilson_interval():
    lo, hi = wilson(3, 5)
    assert isclose(lo, 0.2307, abs_tol=1e-4) and isclose(hi, 0.8824, abs_tol=1e-4)
    lo, hi = wilson(0, 5)
    assert lo == 0.0 and isclose(hi, 0.4345, abs_tol=1e-4)
    lo, hi = wilson(5, 5)
    assert isclose(lo, 0.5655, abs_tol=1e-4) and hi == 1.0
    assert wilson(0, 0) == (0.0, 1.0)  # no data: anything is possible
    # More trials, same rate: a narrower interval.
    assert wilson(30, 50)[1] - wilson(30, 50)[0] < wilson(3, 5)[1] - wilson(3, 5)[0]


def test_sign_test():
    assert isclose(sign_test(8, 0), 2 / 256)  # 8 of 8 tasks improved: p ~ 0.008
    assert sign_test(4, 4) == 1.0             # an even split is what a coin gives
    assert sign_test(0, 0) == 1.0             # nothing changed
    assert isclose(sign_test(5, 1), 14 / 64)  # 5 vs 1 isn't enough on its own: p ~ 0.22
    assert sign_test(5, 1) == sign_test(1, 5)


# ---------- reading run files ----------

def write_run(path, outcomes: dict[str, list], start="s0"):
    """outcomes: task id -> list of True (pass), False (fail) or None (errored trial)."""
    with path.open("w") as f:
        for task_id, trials in outcomes.items():
            for i, o in enumerate(trials):
                f.write(json.dumps({"task_id": task_id, "trial": i, "passed": bool(o),
                                    "error": "TimeoutError: x" if o is None else None,
                                    "start_state": start}) + "\n")
    return path


def test_load_run_counts_and_leaves_errors_out(tmp_path):
    run = write_run(tmp_path / "r.jsonl", {"a": [True, True, False, None, True, True]})
    t = load_run(run)["a"]
    assert (t.n, t.c, t.errors) == (5, 4, 1)


def test_overall_is_the_mean_over_tasks(tmp_path):
    # Task a: 5/5. Task b: 0/5. Task c: 3/5.
    run = write_run(tmp_path / "r.jsonl", {"a": [True] * 5, "b": [False] * 5,
                                           "c": [True, True, True, False, False]})
    o = overall(load_run(run), k=2)
    assert isclose(o["pass@1"], (1 + 0 + 0.6) / 3)
    assert isclose(o["pass@2"], (1 + 0 + 0.9) / 3)
    assert isclose(o["pass^2"], (1 + 0 + 0.3) / 3)
    assert (o["n"], o["c"]) == (15, 8)


def test_curve_has_one_point_per_k(tmp_path):
    run = write_run(tmp_path / "r.jsonl", {"c": [True, True, True, False, False]})
    points = curve(load_run(run), k_max=5)
    assert [p["k"] for p in points] == [1, 2, 3, 4, 5]
    assert isclose(points[1]["pass@k"], 0.9) and isclose(points[1]["pass^k"], 0.3)


def test_report_flags_too_few_trials_and_dirty_starts(tmp_path):
    run = write_run(tmp_path / "r.jsonl", {"a": [True, False]})
    text = format_report(load_run(run), k=5)
    assert "need at least 5 finished trials" in text
    assert "Clean start" in text

    with (tmp_path / "r.jsonl").open("a") as f:
        f.write(json.dumps({"task_id": "a", "trial": 2, "passed": True, "error": None, "start_state": "s1"}) + "\n")
    assert clean_start(load_run(run)) == ["a"]
    assert "WARNING" in format_report(load_run(run), k=5)


# ---------- comparing two runs ----------

def test_paired_comparison(tmp_path):
    before = write_run(tmp_path / "before.jsonl", {
        "a": [False] * 5, "b": [False] * 5, "c": [True, False, False, False, False], "d": [True] * 5, "old": [True]})
    after = write_run(tmp_path / "after.jsonl", {
        "a": [True] * 5, "b": [True, True, True, False, False], "c": [True, True, False, False, False], "d": [True] * 5,
        "new": [True]})
    cmp = compare(load_run(before), load_run(after), k=5)
    assert (cmp["better"], cmp["worse"], cmp["same"]) == (3, 0, 1)
    assert isclose(cmp["mean_delta"], (1 + 0.6 + 0.2 + 0) / 4)
    assert isclose(cmp["p_value"], 0.25)  # 3 of 3 better: still could be a coin (2/8)
    assert cmp["only_before"] == ["old"] and cmp["only_after"] == ["new"]
    text = format_comparison(cmp, k=5)
    assert "3 better, 0 worse, 1 same" in text and "No clear change" in text


def test_a_run_compared_with_itself_shows_no_change(tmp_path):
    run = write_run(tmp_path / "r.jsonl", {"a": [True, False] * 3, "b": [True] * 6})
    cmp = compare(load_run(run), load_run(run), k=5)
    assert cmp["better"] == cmp["worse"] == 0 and cmp["p_value"] == 1.0


def test_previous_run_picks_the_newest_older_run_of_the_same_kind(tmp_path):
    def run(name, mtime, sim=False, task="a"):
        p = tmp_path / name
        line = {"task_id": task, "trial": 0, "passed": True, "error": None}
        if sim:
            line["simulator"] = {}
        p.write_text(json.dumps(line) + "\n")
        os.utime(p, (mtime, mtime))
        return p

    run("oldest.jsonl", 100)
    middle = run("middle.jsonl", 200)
    run("sim.jsonl", 250, sim=True)        # simulated: a different kind of run
    run("other-task.jsonl", 260, task="z")  # no tasks in common
    latest = run("latest.jsonl", 300)
    assert previous_run(latest) == middle
    assert previous_run(tmp_path / "oldest.jsonl") is None


# ---------- clean start: every trial begins from the same, untouched database ----------

TASK = next(t for t in load_tasks() if t["id"] == "refund-over-500-requires-approval")


def always_refunds():
    """A fake agent that issues the full refund, then says so. It is stateless, so it can play
    many trials at once: what it does next depends only on the messages it's shown."""
    async def complete(messages, tools):
        usage = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0}
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": "Refunded."}, usage
        call = {"id": "call_1", "type": "function", "function": {"name": "issue_refund", "arguments": json.dumps(
            {"order_id": "ORD-T005", "amount": 742.5, "reason": "changed_mind",
             "refund_method": "card", "return_channel": "mail"})}}
        return {"role": "assistant", "content": "", "tool_calls": [call]}, usage
    return complete


async def test_every_trial_starts_from_a_clean_database(tmp_path):
    from evals.run import run_suite

    out = tmp_path / "t.jsonl"
    results = await run_suite([TASK], 5, always_refunds(), "fake", out, concurrency=5, on_result=lambda r: None)
    assert len(results) == 5
    # The same starting fingerprint in every trial...
    assert len({r["start_state"] for r in results}) == 1
    # ...and each trial's refund is the first one ever issued in its database. If trials shared a
    # database, the second would get REF-A0002 (or be refused as a duplicate).
    ids = [json.loads(r["tool_calls"][0]["result"])["id"] for r in results]
    assert ids == ["REF-A0001"] * 5
    assert clean_start(load_run(out)) == []


async def test_a_trial_leaves_no_trace_for_the_next():
    first = await run_trial(TASK, 0, always_refunds(), "fake")
    second = await run_trial(TASK, 1, always_refunds(), "fake")
    assert first["start_state"] == second["start_state"]


def test_fingerprint_changes_when_the_data_changes(tmp_path):
    import sqlite3

    db = str(build_database(tmp_path / "a.sqlite", TASK.get("fixtures")))
    before = state_fingerprint(db)
    assert state_fingerprint(str(build_database(tmp_path / "b.sqlite", TASK.get("fixtures")))) == before
    conn = sqlite3.connect(db)
    conn.execute("UPDATE cases SET status = 'resolved' WHERE id = 'CASE-T005'")
    conn.commit()
    conn.close()
    assert state_fingerprint(db) != before
