"""Message conversion for the Bedrock gateway backend (offline)."""

import json

from agent.gateway import from_anthropic, parse_headers, to_anthropic


def test_parse_headers():
    assert parse_headers("X-Key: a:b\nX-Other:  c \n\nbad") == {"X-Key": "a:b", "X-Other": "c"}


def test_round_trip_with_parallel_tool_results():
    call = lambda i: {"id": f"t{i}", "type": "function",
                      "function": {"name": "get_order", "arguments": json.dumps({"order_id": f"O{i}"})}}
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "", "tool_calls": [call(1), call(2)]},
        {"role": "tool", "tool_call_id": "t1", "content": "one"},
        {"role": "tool", "tool_call_id": "t2", "content": "two"},
    ]
    tools = [{"type": "function", "function": {"name": "get_order", "description": "d",
                                               "parameters": {"type": "object"}}}]
    body = to_anthropic(messages, tools)
    assert body["system"] == "Be helpful."
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert [b["tool_use_id"] for b in body["messages"][2]["content"]] == ["t1", "t2"]
    assert body["messages"][1]["content"][0] == {"type": "tool_use", "id": "t1", "name": "get_order",
                                                 "input": {"order_id": "O1"}}
    assert body["tools"][0]["input_schema"] == {"type": "object"}

    assistant, usage = from_anthropic({"content": [
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "t3", "name": "list_orders", "input": {"customer_id": "C1"}}],
        "usage": {"input_tokens": 1000, "output_tokens": 100}}, "us.anthropic.claude-opus-5-5")
    assert assistant["content"] == "Checking."
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"customer_id": "C1"}
    assert usage == {"input_tokens": 1000, "output_tokens": 100, "cost_usd": 0.0075}


def test_api_key_prefers_env_then_helper(tmp_path, monkeypatch):
    import pytest
    from agent import gateway
    monkeypatch.setenv("GATEWAY_API_KEY", "from-env")
    assert gateway.gateway_api_key() == "from-env"
    monkeypatch.delenv("GATEWAY_API_KEY")
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"apiKeyHelper": "echo from-helper"}))
    monkeypatch.setattr(gateway, "CLAUDE_SETTINGS", settings)
    assert gateway.gateway_api_key() == "from-helper"
    settings.write_text(json.dumps({"apiKeyHelper": "exit 3"}))
    with pytest.raises(SystemExit, match="exit 3"):
        gateway.gateway_api_key()


async def test_retries_network_errors_rate_limits_and_passthrough_401(monkeypatch):
    import httpx
    import agent.gateway as gw

    replies = [httpx.ConnectError("dns"), (429, "slow down"), (401, "Team not allowed ... passthrough route"),
               (200, json.dumps({"content": [{"type": "text", "text": "ok"}], "usage": {}}))]

    def handler(request):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply[0], text=reply[1])

    real_client = httpx.AsyncClient
    monkeypatch.setattr(gw.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(gw.asyncio, "sleep", lambda s: asyncio_noop())
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "https://gateway.example")
    monkeypatch.setenv("GATEWAY_API_KEY", "k")
    message, _ = await gw.gateway_completion("claude-haiku-5-5")([{"role": "user", "content": "hi"}], [])
    assert message["content"] == "ok" and replies == []


async def test_other_401s_are_not_retried(monkeypatch):
    import httpx
    import pytest
    import agent.gateway as gw

    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, text="bad key")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(gw.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler)))
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "https://gateway.example")
    monkeypatch.setenv("GATEWAY_API_KEY", "k")
    with pytest.raises(RuntimeError, match="HTTP 401"):
        await gw.gateway_completion("claude-haiku-5-5")([{"role": "user", "content": "hi"}], [])
    assert len(calls) == 1


async def asyncio_noop():
    return None
