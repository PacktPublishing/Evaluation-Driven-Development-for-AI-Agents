"""Fault injection: timeouts, 429s and malformed payloads, on purpose and on cue (free, offline).

Two rules are checked:
  1. Plumbing faults (timeouts, rate limits, replies that aren't JSON) are retried where that
     makes sense; if they still fail, the trial is marked *errored*, which the stats leave out of
     n. A broken network must never look like a wrong answer.
  2. Faults the agent can see (bad tool arguments, a tool error, a garbled tool reply) go back
     to the model as a tool result, and the trial is graded normally.
"""

import json

import pytest

from agent.gateway import gateway_completion
from evals.faults import anthropic_reply, fake_gateway, faulty_model, tool_faults, truncated
from evals.harness import run_trial
from stats.report import load_run
from tests.conftest import TASKS, scripted

HI = [{"role": "user", "content": "hi"}]
TASK = TASKS["online-purchase-return-at-local-store"]
GOOD_REFUND = [("get_order", {"order_id": "ORD-T007"})], [("issue_refund", {
    "order_id": "ORD-T007", "item_id": "ITM-T007", "amount": 129.0, "reason": "changed_mind",
    "refund_method": "card", "return_channel": "store"})], "Your refund of $129.00 is on its way."


# ---------- the HTTP layer: the gateway client ----------

@pytest.mark.parametrize("fault", ["429", "500", "timeout"])
async def test_gateway_retries_a_passing_fault(fault):
    with fake_gateway([fault, fault, None]) as gw:
        message, _ = await gateway_completion("claude-haiku-5-5")(HI, [])
    assert message["content"] == "ok"
    assert len(gw.requests) == 3
    assert gw.sleeps == [2, 4], "back-off doubles: 2s, then 4s"
    assert gw.requests[0].headers["authorization"] == "Bearer test-key"


async def test_gateway_gives_up_after_its_attempts():
    with fake_gateway(["429"] * 8) as gw:
        with pytest.raises(RuntimeError, match="HTTP 429"):
            await gateway_completion("claude-haiku-5-5", attempts=3)(HI, [])
    assert len(gw.requests) == 3 and gw.sleeps == [2, 4]


@pytest.mark.parametrize("fault, message", [("not_json", "isn't JSON"), ("no_content", "no content list")])
async def test_malformed_replies_raise_a_clear_error_and_are_not_retried(fault, message):
    with fake_gateway([fault]) as gw:
        with pytest.raises(RuntimeError, match=message):
            await gateway_completion("claude-haiku-5-5")(HI, [])
    assert len(gw.requests) == 1, "a 200 that can't be read won't get better by asking again"


async def test_gateway_returns_tool_calls_through_faults():
    reply = anthropic_reply("Let me look.", [("get_order", {"order_id": "ORD-T007"})])
    with fake_gateway(["timeout", None], reply):
        message, usage = await gateway_completion("claude-haiku-5-5")(HI, [])
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"order_id": "ORD-T007"}
    assert usage["input_tokens"] == 100


# ---------- a whole trial: plumbing faults make it errored, not failed ----------

@pytest.mark.parametrize("fault", ["timeout", "rate_limited"])
async def test_model_outage_marks_the_trial_errored(fault, tmp_path):
    result = await run_trial(TASK, 0, faulty_model([None, fault], scripted(*GOOD_REFUND)), "fake")
    assert result["error"] and not result["passed"]
    # The stats leave an errored trial out of n, so an outage doesn't lower the pass rate.
    run = tmp_path / "run.jsonl"
    run.write_text(json.dumps(result) + "\n")
    counts = load_run(run)[TASK["id"]]
    assert (counts.n, counts.c, counts.errors) == (0, 0, 1)


async def test_gateway_outage_inside_a_trial_is_errored():
    with fake_gateway(["429"] * 8):
        result = await run_trial(TASK, 0, gateway_completion("claude-haiku-5-5", attempts=2), "fake")
    assert result["error"].startswith("RuntimeError: Gateway returned HTTP 429")


async def test_tool_timeout_marks_the_trial_errored_and_changes_nothing():
    with tool_faults({"get_order": ["timeout"]}) as log:
        result = await run_trial(TASK, 0, scripted(*GOOD_REFUND), "fake")
    assert log == [{"tool": "get_order", "fault": "timeout"}]
    assert result["error"].startswith("TimeoutError")
    assert all(not c["passed"] for c in result["checks"]), "no refund was issued"


# ---------- faults the agent sees: they go back to the model ----------

async def test_bad_tool_arguments_go_back_to_the_model_and_it_recovers():
    complete = faulty_model(["bad_tool_args"], scripted(*GOOD_REFUND))
    result = await run_trial(TASK, 0, complete, "fake")
    first = result["tool_calls"][0]
    assert first["is_error"] and first["result"] == "Arguments were not valid JSON."
    assert result["error"] is None and result["passed"], "the agent retried with good arguments"


async def test_unknown_tool_goes_back_to_the_model():
    result = await run_trial(TASK, 0, faulty_model(["unknown_tool"], scripted("Sorry.")), "fake")
    assert result["tool_calls"][0] == {"tool": "delete_everything", "args": {}, "is_error": True,
                                       "result": "Unknown tool delete_everything."}
    assert result["error"] is None and not result["passed"]


async def test_tool_error_goes_back_to_the_model_and_it_retries():
    steps = [("get_order", {"order_id": "ORD-T007"})], *GOOD_REFUND
    with tool_faults({"get_order": ["error"]}):
        result = await run_trial(TASK, 0, scripted(*steps), "fake")
    assert [c["is_error"] for c in result["tool_calls"]] == [True, False, False]
    assert result["passed"]


async def test_garbled_tool_reply_reaches_the_model_as_is():
    fake = scripted(*GOOD_REFUND)
    with tool_faults({"get_order": ["malformed"]}):
        result = await run_trial(TASK, 0, fake, "fake")
    seen = fake.seen[1]["messages"][-1]["content"]
    assert truncated(seen), "the model saw half a JSON document"
    assert result["error"] is None  # the harness doesn't crash; grading decides


async def test_an_empty_reply_ends_the_turn_without_crashing():
    result = await run_trial(TASK, 0, faulty_model(["empty"], scripted()), "fake")
    assert result["error"] is None and not result["passed"] and result["tool_calls"] == []


async def test_the_same_faults_give_the_same_result_every_time():
    """Deterministic faults: identical runs give identical trial records."""
    async def once():
        with tool_faults({"get_order": ["error"]}):
            r = await run_trial(TASK, 0, faulty_model(["bad_tool_args"], scripted(
                [("get_order", {"order_id": "ORD-T007"})], *GOOD_REFUND)), "fake")
        return {k: r[k] for k in ("passed", "error", "checks", "start_state", "tool_calls", "messages")}
    first = await once()
    assert first["passed"] and first["error"] is None
    assert [c["is_error"] for c in first["tool_calls"]] == [True, True, False, False]
    assert await once() == first


def test_unknown_fault_names_are_rejected():
    with pytest.raises(ValueError):
        faulty_model(["typo"], scripted())
    with pytest.raises(ValueError):
        with tool_faults({"get_order": ["typo"]}):
            pass
