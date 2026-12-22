"""Deterministic tool fixtures: the same task always gives the same tool output.

Every trial builds a fresh database from committed seeds plus the task's fixtures, with a fixed
REFERENCE_DATE. So the tools are pure functions of the task: no clock, no randomness, no shared
state. These tests prove it, and pin the outputs in a golden file so any drift in the seeds,
the fixtures or the MCP servers shows up as a readable diff.

    uv run pytest -q tests/test_tool_fixtures.py
    UPDATE_GOLDEN=1 uv run pytest -q tests/test_tool_fixtures.py   # after a deliberate change
"""

import json
import os
from pathlib import Path

from tests.conftest import TASKS

GOLDEN = Path(__file__).parent / "fixtures" / "tool_outputs.json"


def read_calls(task: dict) -> list[tuple[str, dict]]:
    """The read-only calls an agent makes first on a task: list the customer's orders, open each."""
    customer = task["context"]["customer_id"]
    orders = [o["id"] for o in task.get("fixtures", {}).get("orders", []) if o["customer_id"] == customer]
    return [("list_orders", {"customer_id": customer})] + [("get_order", {"order_id": o}) for o in orders]


async def snapshot(toolbox, task_id: str) -> dict:
    tb = await toolbox(task_id)
    out = {}
    for name, args in read_calls(TASKS[task_id]):
        text, is_error = await tb.call(name, args)
        out[f"{name}({json.dumps(args, sort_keys=True)})"] = {"is_error": is_error, "result": json.loads(text)}
    return out


async def test_two_fresh_databases_give_identical_tool_outputs(toolbox):
    for task_id in TASKS:
        assert await snapshot(toolbox, task_id) == await snapshot(toolbox, task_id), task_id


async def test_tool_outputs_match_the_golden_file(toolbox):
    current = {task_id: await snapshot(toolbox, task_id) for task_id in sorted(TASKS)}
    if os.environ.get("UPDATE_GOLDEN") == "1" or not GOLDEN.exists():
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(current, indent=1, sort_keys=True) + "\n")
    golden = json.loads(GOLDEN.read_text())
    for task_id in current:
        assert current[task_id] == golden.get(task_id), (
            f"{task_id}: tool output changed. If you meant it, rerun with UPDATE_GOLDEN=1 and review the diff.")


async def test_writes_are_deterministic_too(toolbox):
    """The first refund in any fresh database is REF-A0001, every time."""
    task = TASKS["online-purchase-return-at-local-store"]
    ids = []
    for _ in range(2):
        tb = await toolbox(task["id"])
        text, is_error = await tb.call("issue_refund", {
            "order_id": "ORD-T007", "item_id": "ITM-T007", "amount": 129.0, "reason": "changed_mind",
            "return_channel": "store", "refund_method": "card"})
        assert not is_error, text
        ids.append(json.loads(text)["id"])
    assert ids == ["REF-A0001", "REF-A0001"]
