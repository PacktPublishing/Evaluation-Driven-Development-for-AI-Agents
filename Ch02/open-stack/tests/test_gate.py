"""The nightly pass^k gate, on small made-up runs (free, offline)."""

import json

import pytest

from stats import gate
from stats.metrics import wilson


def write_run(path, results: dict[str, list], start="s1"):
    """results: task -> list of True/False/'E' (errored), one per trial."""
    lines = []
    for tid, trials in results.items():
        for i, r in enumerate(trials):
            lines.append(json.dumps({"task_id": tid, "trial": i, "passed": r is True,
                                     "error": "TimeoutError" if r == "E" else None, "start_state": start}))
    path.write_text("\n".join(lines) + "\n")
    return path


def nightly(tmp_path, results: dict[str, list]):
    """Split per-task results into 5 files, one trial each, like the 5 matrix jobs."""
    files = []
    for i in range(5):
        files.append(write_run(tmp_path / f"trial-{i}.jsonl", {t: [r[i]] for t, r in results.items()}))
    return files


GOOD = {"a": [True] * 5, "b": [True] * 5, "c": [True] * 5, "d": [False] * 5}


def baseline(tmp_path, results=GOOD):
    path = tmp_path / "main.json"
    assert gate.main([str(write_run(tmp_path / "base.jsonl", results)), "--write-baseline", str(path)]) == 0
    return path


def test_pass_hat_k_with_five_trials_is_all_or_nothing(tmp_path):
    s = gate.score(gate.merge_runs(nightly(tmp_path, {"a": [True] * 5, "b": [True, True, True, True, False]})))
    assert s["tasks"]["a"]["pass^k"] == 1.0 and s["tasks"]["b"]["pass^k"] == 0.0
    assert s["pass^k"] == 0.5
    assert s["wilson_low"] == pytest.approx(wilson(1, 2)[0])


def test_merge_adds_up_the_five_jobs(tmp_path):
    merged = gate.merge_runs(nightly(tmp_path, GOOD))
    assert {t: (m.n, m.c) for t, m in merged.items()} == {"a": (5, 5), "b": (5, 5), "c": (5, 5), "d": (5, 0)}
    out = gate.write_merged(nightly(tmp_path, GOOD), tmp_path / "merged.jsonl")
    trials = [json.loads(l)["trial"] for l in out.read_text().splitlines() if json.loads(l)["task_id"] == "a"]
    assert trials == [0, 1, 2, 3, 4], "trials are renumbered across the jobs"


def test_same_reliability_as_main_passes(tmp_path):
    base = baseline(tmp_path)
    assert gate.main([*map(str, nightly(tmp_path, GOOD)), "--baseline", str(base)]) == 0


def test_one_task_becoming_flaky_fails(tmp_path):
    base = baseline(tmp_path)
    flaky = {**GOOD, "c": [True, True, False, True, True]}
    summary = tmp_path / "summary.md"
    code = gate.main([*map(str, nightly(tmp_path, flaky)), "--baseline", str(base), "--summary", str(summary)])
    assert code == 1
    text = summary.read_text()
    assert "❌ Nightly pass^k gate: FAILED" in text
    assert "| `c` | 4/5 | 0% | 100% | ▼ worse |" in text
    assert "| Task | Passed | pass^5 | Main baseline | Change |" in text


def test_a_tolerance_lets_a_small_drop_through(tmp_path):
    base = baseline(tmp_path)
    flaky = {**GOOD, "c": [True, True, False, True, True]}
    drop = json.loads(base.read_text())["wilson_low"] - gate.score(gate.merge_runs(nightly(tmp_path, flaky)))["wilson_low"]
    assert gate.main([*map(str, nightly(tmp_path, flaky)), "--baseline", str(base), "--tolerance", str(drop + 0.001)]) == 0


def test_getting_better_passes(tmp_path):
    base = baseline(tmp_path)
    assert gate.main([*map(str, nightly(tmp_path, {**GOOD, "d": [True] * 5})), "--baseline", str(base)]) == 0


def test_errored_trials_cannot_sneak_a_pass(tmp_path):
    """A task that lost a trial to an outage has only 4 finished trials: it counts as 0."""
    base = baseline(tmp_path)
    broken = {**GOOD, "a": [True, True, "E", True, True]}
    s = gate.score(gate.merge_runs(nightly(tmp_path, broken)))
    assert s["tasks"]["a"] == {"n": 4, "c": 4, "errors": 1, "enough_trials": False, "pass^k": 0.0}
    assert gate.main([*map(str, nightly(tmp_path, broken)), "--baseline", str(base)]) == 1


def test_no_baseline_passes_with_a_note(tmp_path, capsys):
    assert gate.main([*map(str, nightly(tmp_path, GOOD)), "--baseline", str(tmp_path / "missing.json")]) == 0
    assert "No baseline yet" in capsys.readouterr().out


def test_k_mismatch_fails(tmp_path):
    base = baseline(tmp_path)
    assert gate.main([*map(str, nightly(tmp_path, GOOD)), "--baseline", str(base), "--k", "3"]) == 1


def test_the_committed_baseline_is_well_formed():
    b = json.loads(gate.BASELINE.read_text())
    assert b["k"] == 5 and len(b["tasks"]) == 10
    assert 0 <= b["wilson_low"] <= b["pass^k"] <= b["wilson_high"] <= 1
