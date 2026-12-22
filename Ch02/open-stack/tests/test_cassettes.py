"""Cassettes never hold a secret, and replay needs no key (free, offline).

The first tests record against a fake gateway that uses secret-looking values, so the whole
record -> redact -> replay path is checked without a real model. The last test scans every
committed cassette, so a leaked key fails the build before it reaches GitHub.
"""

from pathlib import Path

import pytest
import vcr
from vcr.errors import CannotOverwriteExistingCassetteException

from agent.gateway import gateway_completion
from evals import cassettes
from evals.faults import anthropic_reply, fake_gateway

SECRET_KEY = "sk-live-0123456789abcdefSECRET"
SECRET_HOST = "llm-gw.internal-corp.example"
SECRET_BASE = f"https://{SECRET_HOST}/bedrock"
SECRET_HEADERS = "X-Team-Token: team-token-9f8e7d6c5b\nX-Client-Name: claude-code"
HI = [{"role": "user", "content": "hi"}]
CASSETTE_DIR = Path(__file__).parent / "cassettes"


def recorder():
    return vcr.VCR(**cassettes.vcr_config())


async def record(path: Path):
    reply = anthropic_reply(f"Sure. (served by {SECRET_HOST})")
    with fake_gateway([None], reply, base_url=SECRET_BASE, key=SECRET_KEY, custom_headers=SECRET_HEADERS) as gw:
        with recorder().use_cassette(str(path), record_mode="once"):
            message, _ = await gateway_completion("claude-haiku-5-5")(HI, [])
    assert gw.requests[0].headers["authorization"] == f"Bearer {SECRET_KEY}", "the real request carried the key"
    assert gw.requests[0].headers["x-team-token"] == "team-token-9f8e7d6c5b"
    return message


async def test_recording_strips_keys_headers_and_the_gateway_address(tmp_path):
    path = tmp_path / "c.yaml"
    await record(path)
    text = path.read_text()
    for secret in (SECRET_KEY, "team-token-9f8e7d6c5b", SECRET_HOST, "X-Team-Token", "Bearer"):
        assert secret not in text, f"{secret!r} leaked into the cassette"
    assert cassettes.REPLAY_BASE_URL + "/model/claude-haiku-5-5/invoke" in text
    assert cassettes.REDACTED in text, "the host in the bodies was scrubbed"
    assert "x-client-name" not in text.lower(), "every custom header is dropped"
    assert "/model/claude-haiku-5-5/invoke" in text, "a plain header value (claude-code) doesn't mangle model names"
    assert cassettes.check_cassette(path, extra=[SECRET_KEY, SECRET_HOST]) == []


async def test_replay_needs_no_key_and_no_network(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    recorded = await record(path)
    # Replay: a different address and a dummy key. The fake gateway must not be reached.
    with fake_gateway([], base_url=cassettes.REPLAY_BASE_URL, key=cassettes.REPLAY_API_KEY) as gw:
        with recorder().use_cassette(str(path), record_mode="none"):
            replayed, _ = await gateway_completion("claude-haiku-5-5")(HI, [])
    assert gw.requests == [], "nothing went over the (fake) network"
    assert replayed["content"] == recorded["content"].replace(SECRET_HOST, cassettes.REDACTED)


async def test_a_changed_prompt_cannot_reuse_an_old_answer(tmp_path):
    path = tmp_path / "c.yaml"
    await record(path)
    with fake_gateway([], base_url=cassettes.REPLAY_BASE_URL, key=cassettes.REPLAY_API_KEY):
        with recorder().use_cassette(str(path), record_mode="none"):
            with pytest.raises(CannotOverwriteExistingCassetteException):
                await gateway_completion("claude-haiku-5-5")([{"role": "user", "content": "a new prompt"}], [])


def test_only_secret_looking_header_values_are_scrubbed(monkeypatch):
    """A credential-named header, or a long value, is a secret; a short client name is not, because
    scrubbing "claude" would rewrite every model name. Either way the header never reaches a cassette."""
    monkeypatch.setenv("GATEWAY_API_KEY", SECRET_KEY)
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-Team-Token: abc123\nx-client-id: claude\nX-Trace: 0123456789abcdef0123")
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", SECRET_BASE)
    found = cassettes.live_secrets()
    assert {SECRET_KEY, "abc123", "0123456789abcdef0123", SECRET_HOST, SECRET_BASE} <= set(found)
    assert "claude" not in found


def test_check_cassette_catches_a_leak(tmp_path):
    leaky = tmp_path / "leaky.yaml"
    leaky.write_text(
        "interactions:\n- request:\n    uri: https://real-gateway.example/model/x/invoke\n"
        "    headers:\n      authorization: [Bearer abcdefghijklmnop]\n    body: '{}'\n"
        "  response:\n    headers: {Set-Cookie: [s=1]}\n    body: {string: '{}'}\n")
    problems = cassettes.check_cassette(leaky, extra=[])
    assert any("bearer" in p.lower() for p in problems)
    assert any("request headers ['authorization']" in p for p in problems)
    assert any("response headers ['set-cookie']" in p for p in problems)
    assert any("real gateway address" in p for p in problems)


@pytest.mark.parametrize("path", cassettes.cassette_files(CASSETTE_DIR) or [None],
                         ids=lambda p: p.name if p else "no-cassettes-yet")
def test_committed_cassettes_hold_no_secrets(path):
    if path is None:
        pytest.skip("No cassettes recorded yet.")
    assert cassettes.check_cassette(path) == []
