"""Shared test fixtures: deterministic tools, a scripted model, and record/replay settings.

Record/replay (pytest-recording). Tests marked @pytest.mark.vcr use a cassette in
tests/cassettes/<test file>/<test name>.yaml.

    uv run pytest tests/test_replay.py --record-mode=once   # record missing cassettes (live)
    uv run pytest tests/test_replay.py                      # replay; the default mode is "none"

In replay, the gateway address and key are fake (see evals/cassettes.py), so no secret is
needed. A test whose cassette doesn't exist yet is skipped locally, and fails when
REQUIRE_CASSETTES=1 (set in CI, so a missing cassette can't hide).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent import v0
from evals import cassettes
from evals.harness import load_tasks
from mcp_servers.db import build_database

TASKS = {t["id"]: t for t in load_tasks()}


# ---------- record / replay ----------

@pytest.fixture
def vcr_config():
    return cassettes.vcr_config()


@pytest.fixture
def replay_env(request, record_mode, vcr_cassette_dir, default_cassette_name, monkeypatch):
    """Use with @pytest.mark.vcr. Replaying: fake gateway address and key, and a missing
    cassette is skipped (or fails under REQUIRE_CASSETTES=1). Recording: the real environment."""
    path = Path(vcr_cassette_dir) / f"{default_cassette_name}.yaml"
    if record_mode == "none":
        if not path.exists():
            message = (f"No cassette at {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}. "
                       "Record it once: uv run pytest tests/test_replay.py --record-mode=once")
            if os.environ.get("REQUIRE_CASSETTES") == "1":
                pytest.fail(message)
            pytest.skip(message)
        monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", cassettes.REPLAY_BASE_URL)
        monkeypatch.setenv("GATEWAY_API_KEY", cassettes.REPLAY_API_KEY)
        monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "")
    return path


# ---------- deterministic tools ----------

@pytest.fixture
def task():
    """Look up a spec task by id: task("refund-window-30-days")."""
    return TASKS.__getitem__


@pytest.fixture
def fresh_db(tmp_path):
    """Build a brand-new database for a task (seed data + the task's fixtures). Same input, same
    rows, every time: REFERENCE_DATE is fixed and the seeds are committed."""
    count = {"n": 0}

    def build(task_id: str) -> str:
        count["n"] += 1
        return str(build_database(tmp_path / f"db{count['n']}.sqlite", TASKS[task_id].get("fixtures")))

    return build


@pytest.fixture
async def toolbox(fresh_db):
    """Open the real MCP tools on a fresh database: `tb = await toolbox("task-id")`."""
    opened = []

    async def open_for(task_id: str) -> v0.Toolbox:
        tb = await v0.Toolbox(fresh_db(task_id)).__aenter__()
        opened.append(tb)
        return tb

    yield open_for
    for tb in opened:
        await tb.__aexit__(None, None, None)


# ---------- a scripted model ----------

def scripted(*steps):
    """A fake completion_fn that plays back steps: a list of (tool, args) calls, or a final reply."""
    seen = []

    async def complete(messages, tools):
        seen.append({"messages": list(messages), "tools": tools})
        step = steps[len(seen) - 1]
        usage = {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001}
        if isinstance(step, str):
            return {"role": "assistant", "content": step}, usage
        calls = [{"id": f"call_{len(seen)}_{i}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(args)}}
                 for i, (name, args) in enumerate(step)]
        return {"role": "assistant", "content": "", "tool_calls": calls}, usage

    complete.seen = seen
    return complete
