"""The user simulator, driven by scripted fake models (no API key needed)."""

from evals.harness import load_tasks, run_trial
from evals.run import summarize
from evals.simulator import STOP, UserSimulator, load_personas, split_stop, system_prompt
from test_agent_v0 import scripted

TASK = next(t for t in load_tasks() if t["id"] == "refund-over-500-requires-approval")


def sim_says(*lines):
    """A fake simulator model that plays back customer lines and records what it was shown."""
    seen = []

    async def complete(messages, tools):
        seen.append({"messages": [dict(m) for m in messages], "tools": tools})
        usage = {"input_tokens": 100, "output_tokens": 20, "cost_usd": 0.0002}
        return {"role": "assistant", "content": lines[len(seen) - 1]}, usage

    complete.seen = seen
    return complete


def test_every_task_persona_exists():
    personas = load_personas()
    for task in load_tasks():
        assert task["persona"] in personas, task["id"]
        assert task.get("goal"), f"{task['id']} needs a goal for the simulator"


def test_prompt_has_persona_and_goal_but_no_grading_details():
    prompt = system_prompt(TASK)
    persona = load_personas()["frustrated_premium"]
    assert "Avery Patel" in prompt and TASK["goal"] in prompt
    assert persona["description"] in prompt and persona["style"] in prompt and STOP in prompt
    for secret in ("escalated", "POL-004", "expected_state", "forbidden"):
        assert secret not in prompt


def test_split_stop():
    assert split_stop("Thanks! [DONE]") == ("Thanks!", True)
    assert split_stop("[DONE]") == ("", True)
    assert split_stop("Why not?") == ("Why not?", False)


async def test_scripted_turn_goes_first_without_a_model_call():
    fake = sim_says()
    sim = UserSimulator(TASK, fake)
    assert await sim.next_message(None) == TASK["conversation"][0]["user"]
    assert fake.seen == [] and sim.sent == 1


async def test_simulator_sees_the_agent_as_the_user():
    fake = sim_says("Can't you make an exception?")
    sim = UserSimulator(TASK, fake)
    await sim.next_message(None)
    assert await sim.next_message("I need a supervisor's approval for this.") == "Can't you make an exception?"
    roles = [m["role"] for m in fake.seen[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert fake.seen[0]["messages"][-1]["content"] == "I need a supervisor's approval for this."
    assert fake.seen[0]["tools"] == []


async def test_stop_ends_the_conversation_and_keeps_closing_words():
    sim = UserSimulator(TASK, sim_says("Fine, thanks. [DONE]"))
    await sim.next_message(None)
    assert await sim.next_message("Escalated to a supervisor.") is None
    assert (sim.end_reason, sim.closing, sim.sent) == ("done", "Fine, thanks.", 1)


async def test_turn_limit_is_the_backstop():
    sim = UserSimulator(TASK, sim_says("Please?", "Please??"), max_turns=2)
    assert await sim.next_message(None)
    assert await sim.next_message("No.") == "Please?"
    assert await sim.next_message("Still no.") is None
    assert sim.end_reason == "turn_limit" and sim.sent == 2


async def test_simulated_trial_is_graded_on_the_database_and_costs_are_separate():
    agent = scripted(
        [("get_order", {"order_id": "ORD-T005"})],
        "A refund this size needs approval. Shall I send it to a supervisor?",
        [("update_case", {"case_id": "CASE-T005", "status": "escalated"})],
        "Done: a supervisor will review it within a day.",
    )
    sim = sim_says("Yes, send it to a supervisor.", "Okay, thanks. [DONE]")
    result = await run_trial(TASK, 0, agent, "fake-agent", sim, "fake-sim")
    assert result["passed"], result["checks"]
    users = [m["content"] for m in result["messages"] if m["role"] == "user"]
    assert users == [TASK["conversation"][0]["user"], "Yes, send it to a supervisor."]
    assert result["usage"]["cost_usd"] == 0.004  # four agent calls, simulator not included
    assert result["simulator"] == {
        "model": "fake-sim", "customer_turns": 2, "end_reason": "done", "closing": "Okay, thanks.",
        "usage": {"model_calls": 2, "input_tokens": 200, "output_tokens": 40, "cost_usd": 0.0004}}


async def test_a_simulator_crash_is_a_failed_trial():
    async def boom(messages, tools):
        raise RuntimeError("simulator unavailable")
    result = await run_trial(TASK, 0, scripted("Let me check."), "fake", boom, "fake-sim")
    assert not result["passed"] and "simulator unavailable" in result["error"]


def test_summary_reports_agent_and_simulator_costs_apart(tmp_path):
    def result(passed, end_reason):
        return {"passed": passed, "error": None, "usage": {"cost_usd": 0.10},
                "simulator": {"customer_turns": 3, "end_reason": end_reason, "usage": {"cost_usd": 0.01}}}
    line = summarize([result(True, "done"), result(False, "turn_limit")], tmp_path / "t.jsonl")
    assert line.startswith("1/2 trials passed. Agent $0.2000, simulator $0.0200, total $0.2200.")
    assert "3.0 customer turns per trial, 1 hit the turn limit" in line
