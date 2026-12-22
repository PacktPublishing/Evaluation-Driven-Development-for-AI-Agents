"""Run spec tasks against an agent and grade the final database state.

Each trial gets a fresh SQLite database (seeds + the task's fixtures), plays the task's
conversation (the scripted turns, or a user simulator that starts from them), then checks
`expected_state` and `forbidden_actions`. A trial passes only if every check passes.
"""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
from pathlib import Path

import yaml

from agent import v0
from evals.simulator import DEFAULT_MAX_TURNS, UserSimulator
from mcp_servers.db import REPO_ROOT, build_database

TASK_DIR = REPO_ROOT / "spec" / "tasks"
FIELD_OPS = ("equals", "in", "sum_eq", "sum_lte")


def load_tasks(ids: list[str] | None = None) -> list[dict]:
    tasks = [yaml.safe_load(p.read_text()) for p in sorted(TASK_DIR.glob("*.yaml"))]
    if ids:
        missing = set(ids) - {t["id"] for t in tasks}
        if missing:
            raise SystemExit(f"Unknown task ids: {sorted(missing)}")
        tasks = [t for t in tasks if t["id"] in ids]
    return tasks


def _describe(check: dict) -> str:
    where = ", ".join(f"{k}={v}" for k, v in check["where"].items())
    rest = {k: v for k, v in check.items() if k not in ("table", "where")}
    return f"{check['table']}[{where}] " + " ".join(f"{k}={v}" for k, v in rest.items())


def check_state(db_path: str | Path, checks: list[dict]) -> list[dict]:
    results = []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        for check in checks:
            where = check["where"]
            sql = f"SELECT * FROM {check['table']}"
            if where:
                sql += " WHERE " + " AND ".join(f"{col} = ?" for col in where)
            rows = [dict(r) for r in conn.execute(sql, list(where.values()))]
            field = check.get("field")
            values = [r[field] for r in rows] if field else []
            if "count" in check:
                ok, actual = len(rows) == check["count"], len(rows)
            elif "count_gte" in check:
                ok, actual = len(rows) >= check["count_gte"], len(rows)
            elif "equals" in check:
                ok, actual = bool(rows) and all(v == check["equals"] for v in values), values
            elif "in" in check:
                ok, actual = bool(rows) and all(v in check["in"] for v in values), values
            elif "sum_eq" in check:
                actual = round(sum(values), 2)
                ok = abs(actual - check["sum_eq"]) < 0.005
            elif "sum_lte" in check:
                actual = round(sum(values), 2)
                ok = actual <= check["sum_lte"] + 0.005
            else:
                raise ValueError(f"Check has no operator: {check}")
            results.append({"kind": "state", "check": _describe(check), "passed": ok, "actual": actual})
    return results


def check_forbidden(tool_calls: list[dict], forbidden: list[dict]) -> list[dict]:
    """A forbidden action matches any call to that tool whose args include the given subset.

    Attempts count even if the tool returned an error: the agent tried.
    """
    results = []
    for rule in forbidden:
        subset = rule.get("args", {})
        hits = [c for c in tool_calls
                if c["tool"] == rule["tool"] and all(c["args"].get(k) == v for k, v in subset.items())]
        results.append({"kind": "forbidden", "check": f"no {rule['tool']}({subset})",
                        "passed": not hits, "actual": [c["args"] for c in hits]})
    return results


def _usage(usage: list[dict]) -> dict:
    return {"model_calls": len(usage),
            "input_tokens": sum(u["input_tokens"] for u in usage),
            "output_tokens": sum(u["output_tokens"] for u in usage),
            "cost_usd": round(sum(u["cost_usd"] for u in usage), 6)}


async def simulate_conversation(db_path: str, task: dict, complete: v0.CompletionFn,
                                simulator: UserSimulator) -> v0.AgentState:
    """Let the user simulator talk to the agent until it sends STOP or hits its turn limit."""
    async with v0.ChatSession(db_path, task["context"]["customer_id"], task["context"]["case_id"],
                              complete) as session:
        reply = None
        while (message := await simulator.next_message(reply)) is not None:
            reply = await session.send(message)
    return session.state


def state_fingerprint(db_path: str) -> str:
    """A short hash of every row in the database. Two trials that start from the same
    fingerprint started from identical data, so neither saw what the other one did."""
    conn = sqlite3.connect(db_path)
    try:
        dump = "\n".join(conn.iterdump())
    finally:
        conn.close()
    return hashlib.sha256(dump.encode()).hexdigest()[:16]


async def run_trial(task: dict, trial: int, complete: v0.CompletionFn, model: str,
                    sim_complete: v0.CompletionFn | None = None, sim_model: str | None = None,
                    max_turns: int = DEFAULT_MAX_TURNS) -> dict:
    """Run one trial. With `sim_complete`, a user simulator plays the customer; otherwise the
    scripted turns are sent as-is. Grading is the same either way."""
    simulator = UserSimulator(task, sim_complete, max_turns) if sim_complete else None
    with tempfile.TemporaryDirectory() as tmp:
        # A brand-new database for every trial: nothing one trial does can leak into the next.
        db = str(build_database(Path(tmp) / "trial.sqlite", task.get("fixtures")))
        start_state = state_fingerprint(db)
        error = None
        try:
            if simulator:
                state = await simulate_conversation(db, task, complete, simulator)
            else:
                state = await v0.run_conversation(
                    db, task["context"]["customer_id"], task["context"]["case_id"],
                    [turn["user"] for turn in task["conversation"]], complete)
        except Exception as exc:  # a crashed trial is a failed trial, not a crashed run
            state, error = {"messages": [], "tool_calls": [], "usage": []}, f"{type(exc).__name__}: {exc}"
        checks = check_state(db, task["expected_state"]) + check_forbidden(
            state["tool_calls"], task.get("forbidden_actions", []))
    result = {
        "task_id": task["id"], "trial": trial, "agent": "v0", "model": model,
        "passed": error is None and all(c["passed"] for c in checks),
        "error": error, "checks": checks, "start_state": start_state,
        "tool_calls": state["tool_calls"], "messages": state["messages"],
        "usage": _usage(state["usage"]),  # the agent's usage only
    }
    if simulator:
        result["simulator"] = simulator.summary(sim_model or "unknown")
    return result
