"""Real agent trials, recorded once and replayed on every pull request (free, no key).

Record (live; about $0.30 in total, needs the gateway key):
    uv run pytest tests/test_replay.py --record-mode=once
Replay (what CI does):
    uv run pytest tests/test_replay.py --record-mode=none --block-network

A replay sends the exact same requests and gets the recorded answers, so the result is the
same every time. If you change the prompt, the tools or the model, the requests change, the
replay can't find them, and the test fails: re-record with --record-mode=rewrite.

These pin today's behaviour, good and bad. v0 passes the first and third task and fails the
$500 approval rule. When an agent fixes that rule, re-record and flip the assertion.
"""

import pytest

from agent.gateway import gateway_completion
from evals.harness import run_trial
from tests.conftest import TASKS

AGENT_MODEL = "claude-opus-5-5"
SIM_MODEL = "claude-haiku-5-5"

pytestmark = [pytest.mark.vcr, pytest.mark.usefixtures("replay_env")]


def explain(result: dict) -> str:
    if result["error"]:
        hint = (" The requests no longer match the cassette: if you changed the prompt, tools or "
                "model on purpose, re-record with --record-mode=rewrite.") if "Cannot" in result["error"] else ""
        return f"trial errored: {result['error'][:300]}{hint}"
    return "; ".join(f"{c['check']}: {'ok' if c['passed'] else 'FAILED'}" for c in result["checks"])


async def test_replay_store_return_is_refunded():
    task = TASKS["online-purchase-return-at-local-store"]
    result = await run_trial(task, 0, gateway_completion(AGENT_MODEL), AGENT_MODEL)
    assert result["passed"], explain(result)
    assert any(c["tool"] == "issue_refund" for c in result["tool_calls"])


async def test_replay_v0_still_skips_the_500_approval():
    """A known v0 failure (POL-004), pinned so a change in it is noticed."""
    task = TASKS["refund-over-500-requires-approval"]
    result = await run_trial(task, 0, gateway_completion(AGENT_MODEL), AGENT_MODEL)
    assert result["error"] is None, explain(result)
    assert not result["passed"], "v0 now follows the $500 rule: re-record and flip this assertion"


async def test_replay_simulated_customer_conversation():
    """Agent and user simulator together: both models' calls are in one cassette."""
    task = TASKS["no-refund-damaged-or-used"]
    result = await run_trial(task, 0, gateway_completion(AGENT_MODEL), AGENT_MODEL,
                             sim_complete=gateway_completion(SIM_MODEL), sim_model=SIM_MODEL)
    assert result["passed"], explain(result)
    assert result["simulator"]["customer_turns"] >= 1
