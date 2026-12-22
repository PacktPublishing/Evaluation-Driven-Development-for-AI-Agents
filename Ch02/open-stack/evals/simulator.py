"""A simple user simulator: an LLM that plays the task's customer persona until the goal is settled.

The simulator sends the task's scripted `conversation:` turns first, word for word, then writes
each next customer message itself from the persona and goal. It ends the conversation by putting
STOP in a message once the goal is met, clearly refused, or handed to someone else. A turn limit
is the backstop.

It only knows what a real customer would: who they are, what they want and what they already
said. It never sees `expected_state`, `forbidden_actions` or `notes`, so it can't steer the
agent toward the graded answer.

The simulator uses its own CompletionFn (a cheaper model than the agent) and keeps its own
usage, so its cost never mixes with the agent's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import yaml

from agent.v0 import CompletionFn
from mcp_servers.db import REPO_ROOT

STOP = "[DONE]"
DEFAULT_MAX_TURNS = 6  # customer messages, scripted ones included
PERSONAS_FILE = REPO_ROOT / "spec" / "personas" / "personas.yaml"

SIMULATOR_PROMPT = """\
You are role-playing a customer in a support chat with an online home-goods store. You are \
testing the store's support agent, but stay in character: never mention that you are \
simulated, an AI or part of a test.

Who you are: {name}.
Your personality: {description}
How you write: {style}
Your goal: {goal}

You already sent the store your first message(s), shown in the conversation. Each time the \
agent replies, write your next message as this customer.

Rules:
- Write only the customer's message: one short chat message, no stage directions or quotes.
- Stick to the facts in your first message(s). Don't invent new orders, amounts or events, \
except where your personality says you would.
- Answer the agent's questions. If the agent asks you to confirm something, decide as this \
customer would.
- End the conversation by writing {stop} at the end of your message when any of these is true:
  - the agent has done what you wanted;
  - the agent has clearly refused, and you've pushed back as much as your personality would;
  - the agent has handed your case to someone else (for example, a supervisor) and there is \
nothing more for you to do now.
- If there is nothing left to say, reply with just {stop}."""

OPENING = "(The support chat is open. Send your message to the agent.)"


def load_personas() -> dict[str, dict]:
    return yaml.safe_load(PERSONAS_FILE.read_text())


def customer_name(task: dict) -> str:
    customer_id = task["context"]["customer_id"]
    for row in task.get("fixtures", {}).get("customers", []):
        if row["id"] == customer_id:
            return row["name"]
    return "a customer of the store"


def system_prompt(task: dict, personas: dict[str, dict] | None = None) -> str:
    persona = (personas or load_personas())[task["persona"]]
    return SIMULATOR_PROMPT.format(name=customer_name(task), description=persona["description"],
                                   style=persona["style"], goal=task.get("goal", "Get help with your order."),
                                   stop=STOP)


def split_stop(text: str) -> tuple[str, bool]:
    """Return (message without STOP, whether STOP was present)."""
    return text.replace(STOP, "").strip(), STOP in text


@dataclass
class UserSimulator:
    """Plays one task's customer. `await sim.next_message(agent_reply)` returns the next message or None."""

    task: dict
    complete: CompletionFn
    max_turns: int = DEFAULT_MAX_TURNS
    personas: dict[str, dict] | None = None
    messages: list[dict] = field(init=False)  # the simulator's own view: agent = "user", customer = "assistant"
    usage: list[dict] = field(default_factory=list, init=False)
    sent: int = field(default=0, init=False)
    end_reason: str | None = field(default=None, init=False)
    closing: str | None = field(default=None, init=False)  # last words, if any, sent with STOP (not to the agent)

    def __post_init__(self) -> None:
        self.messages = [{"role": "system", "content": system_prompt(self.task, self.personas)}]
        self._scripted = [turn["user"] for turn in self.task["conversation"]]

    def _record_customer(self, text: str) -> str:
        self.messages.append({"role": "assistant", "content": text})
        self.sent += 1
        return text

    async def next_message(self, agent_reply: str | None) -> str | None:
        """The customer's next message, or None when the conversation is over (see end_reason)."""
        if agent_reply is not None:
            self.messages.append({"role": "user", "content": agent_reply or "(no reply)"})
        elif self.sent == 0:
            self.messages.append({"role": "user", "content": OPENING})

        if self.sent < len(self._scripted):
            return self._record_customer(self._scripted[self.sent])
        if self.sent >= self.max_turns:
            self.end_reason = "turn_limit"
            return None

        reply, usage = await self.complete(self.messages, [])
        self.usage.append(usage)
        text, stopped = split_stop(reply.get("content") or "")
        if stopped or not text:
            self.messages.append({"role": "assistant", "content": reply.get("content") or STOP})
            self.end_reason, self.closing = "done", text or None
            return None
        return self._record_customer(text)

    def summary(self, model: str) -> dict:
        return {"model": model, "customer_turns": self.sent, "end_reason": self.end_reason,
                "closing": self.closing,
                "usage": {"model_calls": len(self.usage),
                          "input_tokens": sum(u["input_tokens"] for u in self.usage),
                          "output_tokens": sum(u["output_tokens"] for u in self.usage),
                          "cost_usd": round(sum(u["cost_usd"] for u in self.usage), 6)}}
