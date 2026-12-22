"""Record model calls once, replay them for free: the VCR settings and the redaction rules.

A cassette is a YAML file holding the HTTP requests the agent sent to the model and the
replies it got. Record once with a real key; after that, tests replay the cassette instead of
calling the model. Replay is free, needs no key, and gives the same answer every time.

A cassette is committed to git, so it must never hold a secret. Before anything is written:

  * every request header is dropped except content-type (this removes `authorization:
    Bearer ...` and every ANTHROPIC_CUSTOM_HEADERS header, whatever its name),
  * every response header is dropped except content-type (cookies, request ids, hostnames),
  * the gateway's real address is replaced by REPLAY_BASE_URL, and
  * the key, the custom header values and the real host are scrubbed from every body.

`find_secrets` checks a cassette after the fact; tests/test_cassettes.py runs it on every
committed cassette, so a leak fails the build.

    uv run pytest tests/test_replay.py --record-mode=once   # record (live, costs a few cents)
    uv run pytest tests/test_replay.py                      # replay (free, no key)
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from agent.gateway import parse_headers

# Where replayed requests "go". .invalid is reserved: it can never resolve to a real server.
REPLAY_BASE_URL = "https://llm-gateway.invalid"
REPLAY_API_KEY = "replay-no-key-needed"
REDACTED = "<REDACTED>"
KEEP_HEADERS = {"content-type"}

# Strings that look like credentials, whatever the environment: checked in every cassette.
SECRET_PATTERNS = [
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\b(x-api-key|api[_-]key)\b\s*[:=]"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key id
]


SECRET_HEADER_WORDS = ("token", "key", "secret", "auth", "session", "password", "signature", "cookie", "credential")


def secret_header_values(headers: dict[str, str]) -> list[str]:
    """The custom header values to treat as secrets: any header whose name sounds like a credential,
    and any long value. A short plain value such as a client name ("claude") is left alone, because
    scrubbing it would also rewrite every model name in the bodies (claude-opus-5-5 -> <REDACTED>-opus-5-5).
    The header itself is still dropped from every cassette."""
    return [v for k, v in headers.items() if any(w in k.lower() for w in SECRET_HEADER_WORDS) or len(v) >= 16]


def live_secrets() -> list[str]:
    """The secret strings in this environment: the keys, secret-looking custom header values, the real host.

    Empty in CI, where none of them are set; the generic SECRET_PATTERNS still apply."""
    secrets = [os.environ.get("GATEWAY_API_KEY", ""), os.environ.get("ANTHROPIC_API_KEY", "")]
    secrets += secret_header_values(parse_headers(os.environ.get("ANTHROPIC_CUSTOM_HEADERS", "")))
    base = os.environ.get("ANTHROPIC_BEDROCK_BASE_URL", "")
    if base and not base.startswith(REPLAY_BASE_URL):
        secrets += [base.rstrip("/"), urlsplit(base).hostname or ""]
    return sorted({s for s in secrets if len(s) >= 6 and s != REPLAY_API_KEY}, key=len, reverse=True)


def _scrub(text: str, secrets: list[str]) -> str:
    for s in secrets:
        text = text.replace(s, REDACTED)
    return text


def _scrub_body(body, secrets: list[str]):
    if not body or not secrets:
        return body
    if isinstance(body, bytes):
        return _scrub(body.decode("utf-8", "replace"), secrets).encode()
    return _scrub(body, secrets)


def scrub_request(request):
    """Called by VCR on every request before it is saved."""
    base = os.environ.get("ANTHROPIC_BEDROCK_BASE_URL", "").rstrip("/")
    if base and request.uri.startswith(base):
        request.uri = REPLAY_BASE_URL + request.uri[len(base):]
    request.headers = {k: v for k, v in request.headers.items() if k.lower() in KEEP_HEADERS}
    request.body = _scrub_body(request.body, live_secrets())
    return request


def scrub_response(response: dict) -> dict:
    """Called by VCR on every response before it is saved."""
    response["headers"] = {k: v for k, v in response.get("headers", {}).items() if k.lower() in KEEP_HEADERS}
    body = response.get("body", {})
    if "string" in body:
        body["string"] = _scrub_body(body["string"], live_secrets())
    return response


def vcr_config() -> dict:
    """Settings shared by tests/conftest.py and the Week 4 notebook."""
    return {
        "filter_headers": ["authorization", "x-api-key", "api-key", "cookie", "set-cookie"],
        "before_record_request": scrub_request,
        "before_record_response": scrub_response,
        "decode_compressed_response": True,
        # Match on the path (which names the model) and the full request body. The host is left
        # out so a replay works whatever ANTHROPIC_BEDROCK_BASE_URL says. Matching the body
        # means a changed prompt, tool or model can't silently reuse an old answer: the test
        # fails and tells you to re-record.
        "match_on": ["method", "path", "body"],
    }


def find_secrets(text: str, extra: list[str] | None = None) -> list[str]:
    """What in `text` looks like a credential. Empty means the cassette is clean."""
    found = [p.pattern for p in SECRET_PATTERNS if p.search(text)]
    found += [f"a live secret ({len(s)} chars)" for s in (extra if extra is not None else live_secrets()) if s in text]
    return found


def check_cassette(path: str | Path, extra: list[str] | None = None) -> list[str]:
    """Problems with one cassette file: secret-looking text, or a header that should be gone."""
    import yaml
    text = Path(path).read_text()
    problems = find_secrets(text, extra)
    for i, ix in enumerate((yaml.safe_load(text) or {}).get("interactions", [])):
        for side in ("request", "response"):
            kept = {k.lower() for k in (ix.get(side, {}).get("headers") or {})} - KEEP_HEADERS
            if kept:
                problems.append(f"interaction {i}: {side} headers {sorted(kept)} should have been dropped")
        if not ix["request"]["uri"].startswith(REPLAY_BASE_URL):
            problems.append(f"interaction {i}: the real gateway address was saved")
    return problems


def cassette_files(root: str | Path) -> list[Path]:
    return sorted(Path(root).rglob("*.yaml"))
