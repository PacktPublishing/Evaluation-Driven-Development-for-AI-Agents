"""Break things on purpose, the same way every time: timeouts, 429s and malformed payloads.

Real models and networks fail in a handful of ways. Waiting for them to fail by chance makes
for flaky tests; these helpers make each failure happen on a chosen call, so a test can check
what the agent and the harness do about it.

Three places to inject a fault:

  fake_gateway(plan)        the HTTP layer. Each entry answers one request to the gateway:
                            "timeout", "429", "500", "not_json", "no_content", or None for a
                            normal reply. Tests the gateway's retries and error messages.
  faulty_model(plan, ...)   the model's answer. "bad_tool_args" (arguments that aren't JSON),
                            "unknown_tool", "empty", "timeout", "rate_limited".
  tool_faults({tool: plan}) the MCP tools. "timeout", "error", "malformed", or None to call
                            the real tool.

The rule they check: a fault in the plumbing (timeout, rate limit, a reply that isn't JSON)
must make the trial *errored*, which is left out of pass rates; a fault the agent can see and
handle (a tool error, bad arguments) goes back to the model, and the trial is graded as usual.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from typing import Iterator
from unittest import mock

import httpx

from agent import v0

GATEWAY_FAULTS = ("timeout", "429", "500", "not_json", "no_content")
MODEL_FAULTS = ("bad_tool_args", "unknown_tool", "empty", "timeout", "rate_limited")
TOOL_FAULTS = ("timeout", "error", "malformed")


def anthropic_reply(text: str = "ok", tool_calls: list[tuple[str, dict]] | None = None) -> dict:
    """A well-formed Anthropic Messages reply, as the gateway would send it."""
    content = [{"type": "text", "text": text}] if text else []
    content += [{"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args}
                for i, (name, args) in enumerate(tool_calls or [])]
    return {"content": content, "usage": {"input_tokens": 100, "output_tokens": 10}}


class FakeGateway:
    """An httpx transport that plays a plan of faults, then normal replies.

    `requests` keeps every request it saw (headers included, so tests can check the key was
    sent), and `sleeps` every back-off the gateway client waited."""

    def __init__(self, plan: list[str | None], reply: dict | None = None):
        unknown = [f for f in plan if f is not None and f not in GATEWAY_FAULTS]
        if unknown:
            raise ValueError(f"unknown gateway faults {unknown}; use {GATEWAY_FAULTS}")
        self.plan, self.reply = list(plan), reply or anthropic_reply()
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        fault = self.plan.pop(0) if self.plan else None
        if fault == "timeout":
            raise httpx.ReadTimeout("injected timeout", request=request)
        if fault in ("429", "500"):
            return httpx.Response(int(fault), text=f"injected {fault}")
        if fault == "not_json":
            return httpx.Response(200, text="<html>Bad gateway page</html>")
        if fault == "no_content":
            return httpx.Response(200, json={"usage": {}})
        return httpx.Response(200, json=self.reply)


@contextmanager
def fake_gateway(plan: list[str | None], reply: dict | None = None,
                 base_url: str = "https://gateway.test", key: str = "test-key",
                 custom_headers: str = "") -> Iterator[FakeGateway]:
    """Point agent.gateway at a FakeGateway, with no real waiting between retries.

        with fake_gateway(["429", "timeout", None]) as gw:
            message, usage = await gateway_completion("claude-haiku-5-5")(messages, [])
        assert len(gw.requests) == 3 and gw.sleeps == [2, 4]
    """
    from agent import gateway
    fake = FakeGateway(plan, reply)
    real_client = httpx.AsyncClient

    async def no_wait(seconds):
        fake.sleeps.append(seconds)

    env = {"ANTHROPIC_BEDROCK_BASE_URL": base_url, "GATEWAY_API_KEY": key, "ANTHROPIC_CUSTOM_HEADERS": custom_headers}
    with mock.patch.dict("os.environ", env), \
         mock.patch.object(gateway.httpx, "AsyncClient",
                           lambda **kw: real_client(transport=httpx.MockTransport(fake.handle))), \
         mock.patch.object(gateway.asyncio, "sleep", no_wait):
        yield fake


def faulty_model(plan: list[str | None], complete: v0.CompletionFn) -> v0.CompletionFn:
    """Wrap a completion function: call i plays plan[i] instead of asking the model (None, or
    past the end of the plan, asks the real `complete`)."""
    unknown = [f for f in plan if f is not None and f not in MODEL_FAULTS]
    if unknown:
        raise ValueError(f"unknown model faults {unknown}; use {MODEL_FAULTS}")
    calls = {"n": 0}
    usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}

    async def wrapped(messages, tools):
        i = calls["n"]
        calls["n"] += 1
        fault = plan[i] if i < len(plan) else None
        if fault is None:
            return await complete(messages, tools)
        if fault == "timeout":
            raise httpx.ReadTimeout("injected model timeout")
        if fault == "rate_limited":
            raise RuntimeError("Gateway returned HTTP 429: injected rate limit, retries used up")
        if fault == "empty":
            return {"role": "assistant", "content": ""}, usage
        name, arguments = ("get_order", '{"order_id": "ORD-') if fault == "bad_tool_args" else ("delete_everything", "{}")
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"fault_{i}", "type": "function", "function": {"name": name, "arguments": arguments}}]}, usage

    wrapped.calls = calls
    return wrapped


@contextmanager
def tool_faults(plan: dict[str, list[str | None]]) -> Iterator[list[dict]]:
    """Make named MCP tools misbehave. Each tool's list is used up one call at a time; after
    that (or for None) the real tool runs. Yields a log of every injected fault.

        with tool_faults({"get_order": ["timeout"]}):
            result = await run_trial(task, 0, complete, "model")   # result["error"] is set
    """
    for tool, faults in plan.items():
        unknown = [f for f in faults if f is not None and f not in TOOL_FAULTS]
        if unknown:
            raise ValueError(f"unknown tool faults {unknown} for {tool}; use {TOOL_FAULTS}")
    remaining = {tool: list(faults) for tool, faults in plan.items()}
    log: list[dict] = []
    real_call = v0.Toolbox.call

    async def call(self, name, args):
        queue = remaining.get(name) or []
        fault = queue.pop(0) if queue else None
        if fault is None:
            return await real_call(self, name, args)
        log.append({"tool": name, "fault": fault})
        if fault == "timeout":
            raise asyncio.TimeoutError(f"injected: {name} timed out")
        if fault == "error":
            return f"Error calling tool '{name}': the service is unavailable (injected).", True
        text, is_error = await real_call(self, name, args)
        return text[: max(1, len(text) // 2)], is_error  # "malformed": the reply is cut in half

    with mock.patch.object(v0.Toolbox, "call", call):
        yield log


def truncated(text: str) -> bool:
    """True if `text` is not valid JSON (what a 'malformed' tool reply looks like)."""
    try:
        json.loads(text)
    except ValueError:
        return True
    return False
