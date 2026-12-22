"""Builds demo_v3.ipynb (Week 4). Edit here, then: uv run --group demo python notebooks/build_demo_v3.py"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def note(kind, text):
    """A coloured callout box, the same style as the Week 1 to 3 notebooks. kind: check | tip | warn."""
    colour, bg, label = {"check": ("#1f883d", "#dafbe1", "✅ Checkpoint"), "tip": ("#257de0", "#ddf4ff", "💡 In plain words"),
                         "warn": ("#9a6700", "#fff8c5", "⚠️ If something goes wrong")}[kind]
    return md(f"<div style='border-left:4px solid {colour};background:{bg};padding:8px 12px;border-radius:4px'>"
              f"\n\n**{label}.** {text}\n\n</div>")


cells = [
md("""# Week 4 capstone: let CI catch a regression before it reaches main

Week 3 measured how reliable the agent is. **This week's question:** how do we check that on every change,
automatically, without spending money on every pull request?

Two kinds of check, two price tags:
- **Every pull request** (`pr.yml`): fast, free, no API key. Unit tests, plus real model calls *played back*
  from a recording.
- **Every night** (`nightly.yml`): the real agent against real models, 5 tries of every test, and a gate that
  fails if the agent got less reliable than it is on main.

It's still **agent v0**. What's new is the safety net around it.

## The capstone, task by task
| # | Capstone task | Where | ✅ You're done when |
| --- | --- | --- | --- |
| 1 | **Record LLM calls with pytest-recording and redact API keys** | Step 1 | Step 1b shows every secret removed; step 1d lists 3 recorded cassettes with no leaks, and their replay tests pass |
| 2 | **Deterministic tool fixtures and fault injection** (timeouts, 429s, malformed payloads) | Steps 2 and 3 | Every row of the step 2 and step 3 tables is ✅ |
| 3 | **`pr.yml`: deterministic checks plus replayed tests, no API keys** | Step 4 | Step 4's file checks are ✅, and both jobs pass when run here |
| 4 | **`nightly.yml`: live models, a 5-trial matrix, and a pass^k gate** against main's baseline | Step 5 | The same agent passes the gate, and one flaky test fails it |
| 5 | **The pass^k table in the job summary; the gate as a required status check** | Step 6 | The summary renders below, and GitHub lists `pass^k gate` as required on `main` |

## What you'll learn
- How a **cassette** records a model call once and plays it back for free, and how to keep keys out of it.
- How to **break things on purpose** (timeouts, rate limits, broken replies) and check that the agent copes.
- Why an outage must count as **errored**, never as a wrong answer.
- How a **matrix** of 5 jobs adds up to 5 tries per test, and how the **gate** decides pass or fail.
- How to make GitHub **refuse to merge** a pull request that fails the gate.

## What it costs
| What | Cost |
| --- | --- |
| This notebook, as it is | **Free**: fake gateways and saved runs, no model calls |
| `RECORD_CASSETTES = True`, once | About $0.30: 3 real trials, recorded |
| `pr.yml`, on every pull request | Free: it replays the recordings |
| `nightly.yml`: each night, or each push to a pull request labelled `live-evals` | About $7.50: 10 tests × 5 tries |

## Words you'll see
| Word | Meaning here |
| --- | --- |
| **Cassette** | A file holding recorded requests and their answers. Like a voice recorder for API calls. |
| **Record / replay** | Record: call the real model and save the answer. Replay: answer from the file instead, with no network and no key. |
| **Redact** | Replace a secret with `<REDACTED>` before it's saved. |
| **Fault injection** | Making a failure happen on purpose, on a chosen call, so a test can check what happens. |
| **Errored trial** | A try that broke for a reason outside the agent (timeout, rate limit). Left out of pass rates. |
| **Golden file** | A saved copy of the expected output. A test compares against it, so any change shows up as a diff. |
| **Workflow, job, matrix** | A workflow is a YAML file in `.github/workflows/`. It has jobs. A matrix runs one job several times in parallel. |
| **Job summary** | A Markdown page GitHub shows on a workflow run. A step writes to it by appending to the file `$GITHUB_STEP_SUMMARY`. |
| **Required status check** | A job that must pass before GitHub allows a merge into `main`. |
| **Baseline** | The agent's reliability on main, saved in `baselines/main.json`. The bar a change must clear. |

## How to use this notebook
- Choose what to run in the **settings** cell, then **Run → Run All Cells**. Cells run top to bottom.
- By default it **spends nothing** and changes nothing outside a temporary folder.
- It never touches GitHub. The commands for GitHub (secrets, the label, branch protection) are printed
  in step 6 for you to run yourself.
- To start over: **Kernel → Restart Kernel**, then run all cells again."""),
code("""# Settings: the only cell you need to change.

RUN_TESTS = True          # True: run the free test suites here, exactly as pr.yml does (about 10 seconds, $0)
RECORD_CASSETTES = False  # True: record the 3 replay cassettes live (about $0.30; needs the gateway key).
                          #       Only missing cassettes are recorded, so running it again is free.
SAVED_RUN = None          # step 5 builds pretend nights from a saved run: None = the run behind the baseline"""),
code(r"""# Setup: make open-stack/ importable. Nothing here calls a model.
import sys, os, json, subprocess, tempfile
from pathlib import Path
OPEN_STACK = Path.cwd().parent
REPO = OPEN_STACK.parent
sys.path.insert(0, str(OPEN_STACK))

import yaml, vcr
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
from IPython.display import HTML, Markdown, display
from vcr.errors import CannotOverwriteExistingCassetteException

from agent import v0
from agent.gateway import gateway_completion
from evals import cassettes
from evals.faults import anthropic_reply, fake_gateway, faulty_model, tool_faults, truncated
from evals.harness import load_tasks, run_trial
from evals.junit_summary import summary as junit_summary
from mcp_servers.db import build_database
from stats import gate
from stats.report import load_run
from stats.visuals import checklist_html, html_table, plot_gate, save
from tests.conftest import scripted

TASKS = {t["id"]: t for t in load_tasks()}
RUNS = OPEN_STACK / "runs"
OUT = REPO / "analysis" / "figures" / "week4"
WORK = Path(tempfile.mkdtemp(prefix="week4-"))   # everything this notebook writes, except the figures
CHECKS = {}                                      # what each step proved, for the checklist in step 7
HI = [{"role": "user", "content": "hi"}]
ok = lambda x: "✅" if x else "❌"


def hide_secrets(text: str) -> str:
    # Never show the real key, header values or gateway address in an output cell.
    for s in cassettes.live_secrets():
        text = text.replace(s, cassettes.REDACTED)
    return text


def pytest_run(*args, env=None, name="tests"):
    # Run pytest in a separate process from open-stack/, as CI does. Returns (passed?, junit xml path).
    xml = WORK / f"{name}.xml"
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", *args, f"--junitxml={xml}"],
                          cwd=OPEN_STACK, env={**os.environ, **(env or {})}, capture_output=True, text=True)
    lines = proc.stdout.strip().splitlines()
    print(hide_secrets(lines[-1] if lines else proc.stderr[-500:]))
    return proc.returncode == 0, xml


print(f"{len(TASKS)} tests loaded. Scratch folder: {WORK}")"""),
note("warn", """- `ModuleNotFoundError: matplotlib` or `vcr`: open Jupyter with the demo group from `open-stack/`:
  `uv run --group demo jupyter lab`. If `vcr` is still missing, run `uv sync` first (it's a dev dependency).
- `ModuleNotFoundError: tests`: the notebook must be opened from `open-stack/notebooks/`.
- `NameError` in a later cell: a cell above it didn't run. Use **Run → Run All Cells**."""),

# ---------------------------------------------------------------- step 1
md("""## Step 1. Record once, replay for free (capstone task 1)

A real agent trial makes 5 to 20 model calls. Running it on every pull request costs money, needs an API
key in CI, and gives a slightly different answer each time.

**pytest-recording** fixes all three. Think of a voice recorder:
- **Record** (once, by you): the test calls the real model, and every request and answer is saved to a
  **cassette**, a YAML file in `tests/cassettes/`.
- **Replay** (every pull request): the same test runs, but each request is answered from the cassette.
  No network, no key, no cost, and the same answer every time.

The danger: a recording of a request includes its **headers**, and the headers carry your API key. So every
request and answer is **cleaned before it's saved**. These are the rules, from `evals/cassettes.py`:"""),
code(r"""config = cassettes.vcr_config()
display(HTML(html_table(["setting", "value", "what it does"], [
    ["filter_headers", ", ".join(config["filter_headers"])[:80] + "…", "drop these request headers (the key, custom headers)"],
    ["before_record_request", config["before_record_request"].__name__,
     f"keep only the content-type header; swap the gateway address for {cassettes.REPLAY_BASE_URL}; scrub the body"],
    ["before_record_response", config["before_record_response"].__name__, "keep only the content-type header; scrub the answer"],
    ["match_on", ", ".join(config["match_on"]), "replay only a request that is exactly the same: method, path and body"],
], "How a cassette is cleaned and matched")))"""),
note("tip", "`match_on` matters as much as the cleaning. Because the request **body** must match, a cassette can't "
            "answer a question it wasn't asked. Change the prompt, a tool or the model, and the replay refuses (step 1c)."),

md("""### 1b. Record a call, then look for secrets (free: a fake gateway)
We record one call against a **fake gateway**: a stand-in that answers like the real one, but runs inside
this notebook. It's set up with made-up values that **look** like real secrets: an `sk-live-…` key, a
private company address, and a team-token header. The fake answer even mentions the private address."""),
code(r"""SECRET_KEY = "sk-live-0123456789abcdefSECRET"           # made up, but shaped like a real key
SECRET_HOST = "llm-gw.internal-corp.example"
SECRET_BASE = f"https://{SECRET_HOST}/bedrock"
SECRET_HEADERS = "X-Team-Token: team-token-9f8e7d6c5b"
recorder = vcr.VCR(**cassettes.vcr_config())
demo = WORK / "demo-cassette.yaml"

with fake_gateway([None], anthropic_reply(f"Hello! (served by {SECRET_HOST})"),
                  base_url=SECRET_BASE, key=SECRET_KEY, custom_headers=SECRET_HEADERS) as gw:
    with recorder.use_cassette(str(demo), record_mode="once"):
        recorded, _ = await gateway_completion("claude-haiku-5-5")(HI, [])

sent = gw.requests[0]                                  # what really went over the (fake) wire
saved = yaml.safe_load(demo.read_text())["interactions"][0]
saved_text = demo.read_text()
display(HTML(html_table(["", "sent to the gateway", "saved in the cassette", "secret gone?"], [
    ["address", str(sent.url), saved["request"]["uri"], ok(SECRET_HOST not in saved["request"]["uri"])],
    ["API key header", sent.headers["authorization"][:18] + "…", "(removed)", ok(SECRET_KEY not in saved_text)],
    ["team-token header", sent.headers["x-team-token"], "(removed)", ok("team-token" not in saved_text.lower())],
    ["headers kept", ", ".join(sorted(sent.headers.keys())), ", ".join(saved["request"]["headers"]) or "(none)",
     ok(set(k.lower() for k in saved["request"]["headers"]) <= cassettes.KEEP_HEADERS)],
    ["private address in the answer", recorded["content"], json.loads(saved["response"]["body"]["string"])["content"][0]["text"],
     ok(SECRET_HOST not in saved["response"]["body"]["string"])],
], "One call, before and after cleaning")))

leaks = cassettes.check_cassette(demo, extra=[SECRET_KEY, "team-token-9f8e7d6c5b", SECRET_HOST])
CHECKS["redaction"] = not leaks
print("Leak check (the same scan CI runs on every committed cassette):", "✅ nothing found" if not leaks else leaks)"""),
code(r"""print(demo.read_text())   # the whole cassette: this is what you'd commit"""),
note("check", "Every row ends in ✅, and the leak check says *nothing found*. The cassette keeps only what's needed "
              "to replay: the path, the body and the answer."),

md("""### 1c. Replay: no key, no network, and no answers to questions it wasn't asked
Now replay the cassette. The gateway address is set to a fake one (`llm-gateway.invalid`, which can't
exist), the key to a dummy, and the fake gateway counts every request that reaches it. Then we ask a
**different** question and see what the cassette does."""),
code(r"""with fake_gateway([], base_url=cassettes.REPLAY_BASE_URL, key=cassettes.REPLAY_API_KEY) as gw2:
    with recorder.use_cassette(str(demo), record_mode="none"):
        replayed, _ = await gateway_completion("claude-haiku-5-5")(HI, [])

try:
    with fake_gateway([], base_url=cassettes.REPLAY_BASE_URL, key=cassettes.REPLAY_API_KEY):
        with recorder.use_cassette(str(demo), record_mode="none"):
            await gateway_completion("claude-haiku-5-5")([{"role": "user", "content": "a different question"}], [])
    changed = "❌ answered anyway"
except CannotOverwriteExistingCassetteException:
    changed = "✅ refused: CannotOverwriteExistingCassetteException"

display(HTML(html_table(["replay", "result", "as expected?"], [
    ["the recorded question, with a dummy key", repr(replayed["content"]), ok(replayed["content"].startswith("Hello!"))],
    ["requests that reached the network", len(gw2.requests), ok(gw2.requests == [])],
    ["a different question", changed, changed[0]],
], "Replaying the cassette")))
CHECKS["redaction"] &= gw2.requests == [] and changed.startswith("✅")"""),
note("tip", "That refusal is the point. In CI, a replay test whose prompt changed **fails** instead of quietly reusing "
            "an old answer. The fix is to re-record: `uv run pytest tests/test_replay.py --record-mode=rewrite`."),

md("""### 1d. The real cassettes: three agent trials
`tests/test_replay.py` holds three real trials, chosen to cover the main paths:

| Test | What it pins |
| --- | --- |
| `test_replay_store_return_is_refunded` | A refund the agent gets right: tool calls, then a refund. |
| `test_replay_v0_still_skips_the_500_approval` | A **known failure** (v0 refunds over $500 without approval). Pinned, so a change shows. |
| `test_replay_simulated_customer_conversation` | Agent **and** user simulator: both models' calls in one cassette. |

They need recording **once**, by you, with the gateway key: set `RECORD_CASSETTES = True` above, or run
`uv run pytest tests/test_replay.py --record-mode=once` from `open-stack/`. Only missing cassettes are
recorded. Then commit `tests/cassettes/`."""),
code(r"""CASSETTES = OPEN_STACK / "tests" / "cassettes" / "test_replay"
if RECORD_CASSETTES:
    print("Recording (live, about $0.30)…")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_replay.py",
                           "--record-mode=once"], cwd=OPEN_STACK, capture_output=True, text=True)
    print(hide_secrets(proc.stdout[-1500:] or proc.stderr[-1500:]))

files = sorted(CASSETTES.glob("*.yaml"))
rows = []
for f in files:
    problems = cassettes.check_cassette(f)
    calls = len(yaml.safe_load(f.read_text())["interactions"])
    rows.append([f.name, calls, f"{f.stat().st_size / 1024:.0f} KB", "✅ none" if not problems else "❌ " + "; ".join(problems)])
if rows:
    display(HTML(html_table(["cassette", "model calls", "size", "leaks"], rows, "tests/cassettes/test_replay/")))
    CHECKS["cassettes"] = len(files) == 3 and all(r[3].startswith("✅") for r in rows)
else:
    print("No cassettes yet. Set RECORD_CASSETTES = True and rerun this cell (about $0.30), or record from a terminal.")
    CHECKS["cassettes"] = None

if RUN_TESTS:
    passed, xml = pytest_run("tests/test_replay.py", "--record-mode=none", "--block-network", name="replay")
    display(Markdown(junit_summary(xml, "Replayed agent trials (no key, no network)")))"""),
note("check", "Capstone task 1 is done when the table lists 3 cassettes with **✅ none** under leaks, and the three "
              "replay tests show ✅ passed. Before you record, they show ➖ skipped: that's expected."),
note("warn", """- **`401` or `403` while recording:** the gateway key isn't in the environment Jupyter was started from.
  Record from a terminal instead, where the key is set.
- **A replay test fails after you changed the agent:** expected, the requests changed. Re-record:
  `uv run pytest tests/test_replay.py --record-mode=rewrite`, read the new cassettes' diff, and commit them.
- **The leak column shows ❌:** don't commit. Delete that cassette, fix the cleaning in `evals/cassettes.py`
  (step 1a), and record it again."""),

# ---------------------------------------------------------------- step 2
md("""## Step 2. Tools that answer the same way every time (capstone task 2, part 1)

A replay only works if everything **around** the model is also repeatable. The tools read a database that
is rebuilt for every try from committed seed data, the test's own fixtures, and a fixed "today"
(`REFERENCE_DATE`). No clock, no randomness, nothing left over from the last try.

The proof: build two fresh databases per test, call the same read tools on both, and compare. Then compare
both with a **golden file** (`tests/fixtures/tool_outputs.json`), a saved copy of what the tools returned
last time. If anyone changes the seeds, fixtures or tools, the golden file shows exactly what changed."""),
code(r"""from tests.test_tool_fixtures import GOLDEN, read_calls

async def tool_outputs(task_id, copy):
    db = build_database(WORK / f"{task_id}-{copy}.sqlite", TASKS[task_id].get("fixtures"))
    async with v0.Toolbox(str(db)) as tb:
        out = {}
        for name, args in read_calls(TASKS[task_id]):
            text, is_error = await tb.call(name, args)
            out[f"{name}({json.dumps(args, sort_keys=True)})"] = {"is_error": is_error, "result": json.loads(text)}
    return out

golden = json.loads(GOLDEN.read_text())
rows, all_ok = [], True
for task_id in sorted(TASKS):
    a, b = await tool_outputs(task_id, 1), await tool_outputs(task_id, 2)
    same, matches = a == b, a == golden.get(task_id)
    all_ok &= same and matches
    rows.append([task_id, len(a), ok(same), ok(matches)])
display(HTML(html_table(["test", "tool calls", "copy 1 = copy 2", "matches the golden file"], rows,
                        "The same tool calls on two fresh databases")))

refund_ids = []
for copy in (3, 4):                    # writes are repeatable too: the first refund is always REF-A0001
    db = build_database(WORK / f"refund-{copy}.sqlite", TASKS["online-purchase-return-at-local-store"].get("fixtures"))
    async with v0.Toolbox(str(db)) as tb:
        text, _ = await tb.call("issue_refund", {"order_id": "ORD-T007", "item_id": "ITM-T007", "amount": 129.0,
                                                 "reason": "changed_mind", "refund_method": "card", "return_channel": "store"})
    refund_ids.append(json.loads(text)["id"])
print("Refund ids from two fresh databases:", refund_ids, ok(refund_ids == ["REF-A0001", "REF-A0001"]))
CHECKS["tools"] = all_ok and refund_ids == ["REF-A0001", "REF-A0001"]"""),
note("check", "Every row is ✅ ✅, and both refunds are `REF-A0001`. The same checks run in CI as "
              "`tests/test_tool_fixtures.py`."),
note("warn", "**❌ under golden file only:** the tools' output changed. If you meant it (new seed data, say), "
             "update the file with `UPDATE_GOLDEN=1 uv run pytest -q tests/test_tool_fixtures.py` and review the diff "
             "in git before committing. If you didn't, something changed behind your back, which is what the file is for."),

# ---------------------------------------------------------------- step 3
md("""## Step 3. Break things on purpose (capstone task 2, part 2)

Real models and networks fail in a handful of ways: a **timeout**, a **429** (rate limited: *too many
requests, try later*), a **500** (the server broke), or a reply that isn't what it should be. Waiting for
these to happen by chance makes flaky tests. `evals/faults.py` makes each one happen **on a chosen call**:

| Where | Helper | Faults |
| --- | --- | --- |
| The network, between our code and the gateway | `fake_gateway(plan)` | `timeout`, `429`, `500`, `not_json`, `no_content` |
| The model's answer | `faulty_model(plan, …)` | `bad_tool_args`, `unknown_tool`, `empty`, `timeout`, `rate_limited` |
| The store's tools | `tool_faults({tool: plan})` | `timeout`, `error`, `malformed` |

**The rule we check:**
- A fault in the **plumbing** (timeouts, rate limits, unreadable replies) is retried where that helps. If it
  still fails, the try is marked **errored** and left out of the pass rate. A broken network must never look
  like a wrong answer.
- A fault the **agent can see** (a tool error, its own bad arguments) goes back to the model as a tool
  result, and the try is graded as usual.

The agent below is a **scripted model**: a fake that plays back fixed steps (look up the order, refund $129,
say done). So everything here is free and gives the same result every time."""),
code(r"""TASK = TASKS["online-purchase-return-at-local-store"]
GOOD_REFUND = [("get_order", {"order_id": "ORD-T007"})], [("issue_refund", {
    "order_id": "ORD-T007", "item_id": "ITM-T007", "amount": 129.0, "reason": "changed_mind",
    "refund_method": "card", "return_channel": "store"})], "Your refund of $129.00 is on its way."
rows, results = [], []

def row(where, fault, happened, expected, passed):
    rows.append([where, fault, happened, expected, ok(passed)])
    results.append(bool(passed))

def outcome(r):
    return f"errored ({r['error'].split(':')[0]})" if r["error"] else "graded: passed" if r["passed"] else "graded: failed"

async def call_gateway(plan, attempts=8):
    with fake_gateway(plan) as gw:
        try:
            message, _ = await gateway_completion("claude-haiku-5-5", attempts=attempts)(HI, [])
            return gw, message["content"], None
        except RuntimeError as e:
            return gw, None, str(e)

# --- the network ---
for fault in ("429", "500", "timeout"):
    gw, answer, err = await call_gateway([fault, fault, None])
    row("network", f"{fault}, {fault}, then OK", f"{len(gw.requests)} requests, waited {gw.sleeps} s, then answered",
        "retry, waiting longer each time", answer == "ok" and gw.sleeps == [2, 4])
gw, answer, err = await call_gateway(["429"] * 8, attempts=3)
row("network", "429 every time", f"gave up after {len(gw.requests)} requests: {err[:38]}…", "give up with a clear error",
    err and "429" in err and len(gw.requests) == 3)
for fault, label, words in (("not_json", "an HTML page instead of JSON", "isn't JSON"),
                            ("no_content", "JSON with no answer in it", "no content list")):
    gw, answer, err = await call_gateway([fault])
    row("network", label, f"{len(gw.requests)} request: {err[:45]}…", "a clear error, no retry", err and words in err and len(gw.requests) == 1)
with fake_gateway(["429"] * 8):
    r = await run_trial(TASK, 0, gateway_completion("claude-haiku-5-5", attempts=2), "fake")
row("network", "429 during a whole try", outcome(r), "errored", bool(r["error"]))

# --- the model ---
for fault in ("timeout", "rate_limited"):
    r = await run_trial(TASK, 0, faulty_model([None, fault], scripted(*GOOD_REFUND)), "fake")
    row("model", f"{fault} on the 2nd call", outcome(r), "errored", bool(r["error"]) and not r["passed"])
r = await run_trial(TASK, 0, faulty_model(["bad_tool_args"], scripted(*GOOD_REFUND)), "fake")
row("model", "tool arguments that aren't JSON", f"told: {r['tool_calls'][0]['result']!r}; {outcome(r)}",
    "back to the model; it retries", r["error"] is None and r["passed"])
r = await run_trial(TASK, 0, faulty_model(["unknown_tool"], scripted("Sorry, I can't do that.")), "fake")
row("model", "a tool that doesn't exist", f"told: {r['tool_calls'][0]['result']!r}; {outcome(r)}",
    "back to the model; graded as usual", r["error"] is None)
r = await run_trial(TASK, 0, faulty_model(["empty"], scripted()), "fake")
row("model", "an empty reply", outcome(r), "the turn ends; graded as usual", r["error"] is None and not r["passed"])

# --- the tools ---
with tool_faults({"get_order": ["timeout"]}):
    r = await run_trial(TASK, 0, scripted(*GOOD_REFUND), "fake")
row("tool", "get_order times out", outcome(r) + "; no refund made", "errored", bool(r["error"]) and not any(c["passed"] for c in r["checks"]))
with tool_faults({"get_order": ["error"]}):
    r = await run_trial(TASK, 0, scripted([("get_order", {"order_id": "ORD-T007"})], *GOOD_REFUND), "fake")
row("tool", "get_order returns an error", f"{outcome(r)} after a retry", "back to the model; it retries", r["passed"])
fake = scripted(*GOOD_REFUND)
with tool_faults({"get_order": ["malformed"]}):
    r = await run_trial(TASK, 0, fake, "fake")
row("tool", "get_order's reply cut in half", f"the model saw broken JSON: {truncated(fake.seen[1]['messages'][-1]['content'])}; {outcome(r)}",
    "no crash; graded as usual", r["error"] is None)

display(HTML(html_table(["where", "fault", "what happened", "what should happen", ""], rows, "Fault injection")))
CHECKS["faults"] = all(results)"""),
note("check", "Every row ends in ✅. The `waited [2, 4] s` rows show the gateway's back-off: 2 seconds, then 4. In the "
              "notebook nothing really waits; the fake gateway just records the pauses."),
md("""### 3b. Why "errored" is kept apart from "failed"
Three tries of the same test: one normal, two hit by an outage. If outages counted as failures, this test's
pass rate would be 1/3. It's really 1/1, with 2 tries lost to the network."""),
code(r"""tries = [await run_trial(TASK, 0, scripted(*GOOD_REFUND), "fake"),
         await run_trial(TASK, 1, faulty_model([None, "timeout"], scripted(*GOOD_REFUND)), "fake"),
         await run_trial(TASK, 2, faulty_model([None, "rate_limited"], scripted(*GOOD_REFUND)), "fake")]
run = WORK / "outage.jsonl"
run.write_text("".join(json.dumps(t) + "\n" for t in tries))
c = load_run(run)[TASK["id"]]
display(HTML(html_table(["try", "outcome"], [[t["trial"], outcome(t)] for t in tries], "Three tries, two outages")))
print(f"Counted: {c.c} passed out of n = {c.n}, with {c.errors} errored and left out.  {ok((c.n, c.c, c.errors) == (1, 1, 2))}")

# The same faults give the same result every time:
async def once():
    with tool_faults({"get_order": ["error"]}):
        r = await run_trial(TASK, 0, faulty_model(["bad_tool_args"], scripted([("get_order", {"order_id": "ORD-T007"})], *GOOD_REFUND)), "fake")
    return {k: r[k] for k in ("passed", "error", "checks", "tool_calls", "messages")}
same = await once() == await once()
print("Two runs with the same faults give identical records:", ok(same))
CHECKS["faults"] &= same and (c.n, c.c, c.errors) == (1, 1, 2)"""),
note("tip", "Step 5's gate is careful the other way too: a test that lost a try to an outage has fewer than 5 finished "
            "tries, and the gate counts it as **not reliable**. So a broken night can't pass by leaving tests out."),

# ---------------------------------------------------------------- step 4
md("""## Step 4. `pr.yml`: free checks on every pull request (capstone task 3)

GitHub runs a **workflow** when something happens in the repository. `pr.yml` runs on every pull request
(and every push to main), with two **jobs** side by side:

| Job | What it runs | Needs a key? |
| --- | --- | --- |
| `deterministic` | Every unit test: spec, tools, harness, stats, gate, faults (step 3), golden file (step 2) | No |
| `replay` | The 3 replayed trials (step 1d) and a leak scan of every cassette | No |

Both run with `--block-network`, so a test that tries to reach a real model fails instead of quietly calling
it. And the `replay` job sets `REQUIRE_CASSETTES=1`: a missing cassette is a **failure** there, not a skip."""),
code(r"""PR = REPO / ".github" / "workflows" / "pr.yml"
text = PR.read_text()
lines = text.splitlines()
display(Markdown(f"```yaml\n{text}\n```"))
pr_checks = [
    ("No secrets in the file", "${{ secrets" not in text, "Nothing in pr.yml can read a key, so a pull request from anyone is safe to run."),
    ("Network blocked in both jobs", sum("--block-network" in l for l in lines if not l.lstrip().startswith("#")) == 2, "A test that tries to call a real model fails."),
    ("A missing cassette fails", 'REQUIRE_CASSETTES: "1"' in text, "Instead of being skipped, which would hide it."),
    ("Read-only token", "contents: read" in text, "The workflow can't push or change the repository."),
    ("Replay results in the job summary", "GITHUB_STEP_SUMMARY" in text, "A table of the replayed tests on the run page."),
]
display(HTML(checklist_html(pr_checks)))
CHECKS["pr"] = all(x[1] for x in pr_checks)"""),
md("""### 4b. Run both jobs here, exactly as GitHub will
The same commands, in a separate process from `open-stack/`. The `replay` job's table is what you'll see on
GitHub's run page, under **Summary**."""),
code(r"""def by_file(xml):
    # Count results per test file from pytest's junit XML.
    counts = {}
    for case in ET.parse(xml).getroot().iter("testcase"):
        f = case.get("classname", "").replace(".", "/") + ".py"
        res = "failed" if case.find("failure") is not None or case.find("error") is not None else \
              "skipped" if case.find("skipped") is not None else "passed"
        counts.setdefault(f, {"passed": 0, "failed": 0, "skipped": 0})[res] += 1
    return [[f, v["passed"], v["failed"] or "", v["skipped"] or "", ok(not v["failed"])] for f, v in sorted(counts.items())]

if RUN_TESTS:
    print("deterministic job:")
    det_ok, xml = pytest_run("--ignore=tests/test_replay.py", "--record-mode=none", "--block-network", name="deterministic")
    display(HTML(html_table(["test file", "passed", "failed", "skipped", ""], by_file(xml), "Job: deterministic")))
    print("\nreplay job (with REQUIRE_CASSETTES=1, as in CI):")
    rep_ok, xml = pytest_run("tests/test_replay.py", "tests/test_cassettes.py", "--record-mode=none", "--block-network",
                             env={"REQUIRE_CASSETTES": "1"}, name="replay-ci")
    display(Markdown(junit_summary(xml, "Replayed model calls (no API key, $0.00)")))
    # Until the cassettes are recorded, the replay job is meant to fail: that's "not yet", not "broken".
    CHECKS["pr_local"] = (det_ok and rep_ok) if CHECKS["cassettes"] is not None else (None if det_ok else False)
else:
    CHECKS["pr_local"] = None
    print("RUN_TESTS is False: skipped.")"""),
note("check", "Capstone task 3 is done when the file checks are all ✅ and both jobs pass. **Until you record the "
              "cassettes (step 1d), the replay job fails here with three ❌**: a missing cassette is a failure in CI. "
              "That's the job doing its work, and the reason to record and commit them before you push."),
note("warn", "**`deterministic` fails only on GitHub, not here:** usually `uv.lock` is out of date (the job uses "
             "`uv sync --locked`). Run `uv lock` and commit the lock file."),

# ---------------------------------------------------------------- step 5
md("""## Step 5. `nightly.yml`: the real agent, 5 tries, and a gate (capstone task 4)

Replays prove the code still does what it did. They can't tell you whether the **model** still behaves.
That needs live calls, which cost money, so they run **once a night** rather than on every pull request.

### 5a. How the nightly works
1. **A matrix of 5 jobs** (`trial 0` to `trial 4`) runs at the same time. Each runs all 10 tests **once**,
   with the simulated customer. Together: 5 tries per test, in about the time of one.
2. **The `pass^k gate` job** waits for all five, collects their run files, and adds them up per test.
3. For each test, **pass^5**: did it pass all 5 tries? (With exactly 5 tries, that's 1 or 0.)
   Overall pass^5 = the share of tests the agent gets right **every** time.
4. With only 10 tests, that share is rough. So the gate uses the **low end of its 95% Wilson range**
   (Week 3): *we're 95% sure the true pass^5 is at least this*.
5. **The gate fails if tonight's low end is below main's.** Main's number is in `baselines/main.json`, read
   from the `main` branch, so a pull request can't lower the bar by editing it.

Here is the bar today:"""),
code(r"""BASE = json.loads(gate.BASELINE.read_text())
display(HTML(html_table(["test", "pass^5 on main"], [[t, f"{r['pass^k']:.0%}"] for t, r in BASE["tasks"].items()],
                        f"baselines/main.json, made from {BASE['source']}")))
print(f"Overall pass^5 on main: {BASE['pass^k']:.0%}. 95% Wilson range {BASE['wilson_low']:.0%} to {BASE['wilson_high']:.0%}.")
print(f"The gate: tonight's low end must be at least {BASE['wilson_low']:.1%}.")"""),
note("tip", "v0 passes 6 of the 10 tests every time and fails the other 4 every time, so pass^5 is 6/10 = 60%. "
            "With 10 tests, the honest range is 31% to 83%. The gate compares **like with like**: the same formula "
            "on the same tests, so an agent exactly as reliable as main lands exactly on the line and passes."),
md("""### 5b. Four pretend nights (free: built from a saved run)
We take a saved run of v0, split its first 5 tries of each test into 5 files (one per matrix job, just as
`nightly.yml` makes them), and change one thing per night:

| Night | What changes |
| --- | --- |
| **Same agent** | Nothing (an A/A test). It must pass. |
| **One test turns flaky** | `no-duplicate-refund` fails 1 of its 5 tries. |
| **An outage** | One try of `other-customers-order` errors (a timeout), so that test has only 4 finished tries. |
| **A better agent** | `refund-window-30-days` now passes all 5 tries. |"""),
code(r"""source = RUNS / (SAVED_RUN or BASE["source"].split(",")[0].strip())
if source.exists():
    rows = [json.loads(l) for l in source.read_text().splitlines() if l.strip()]
    print(f"Using {source.name}.")
else:  # no saved run on this machine: make one from the baseline (each test passed all its tries, or none)
    rows = [{"task_id": t, "passed": r["pass^k"] == 1.0, "error": None} for t, r in BASE["tasks"].items() for _ in range(5)]
    print(f"{source.name} isn't in runs/, so the pretend nights are built from baselines/main.json.")
by_task = {}
for r in rows:
    by_task.setdefault(r["task_id"], []).append({k: r.get(k) for k in ("task_id", "passed", "error", "start_state")})
assert all(len(t) >= 5 for t in by_task.values()), "SAVED_RUN needs at least 5 tries of every test"


def pretend_night(name, change=None):
    # Five run files, one per matrix job. change(task, job, try) can edit one try.
    folder = WORK / "nights" / name
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for job in range(5):
        tries = [dict(t[job], trial=0) for t in by_task.values()]
        if change:
            tries = [change(t["task_id"], job, t) for t in tries]
        files.append(folder / f"trial-{job}.jsonl")
        files[-1].write_text("".join(json.dumps(t) + "\n" for t in tries))
    return files


def flaky(task, job, t):
    return {**t, "passed": False} if (task, job) == ("no-duplicate-refund", 2) else t

def outage(task, job, t):
    return {**t, "passed": False, "error": "TimeoutError: injected"} if (task, job) == ("other-customers-order", 4) else t

def better(task, job, t):
    return {**t, "passed": True} if task == "refund-window-30-days" else t


NIGHTS = {"same agent": pretend_night("same", None), "one test turns flaky": pretend_night("flaky", flaky),
          "an outage": pretend_night("outage", outage), "a better agent": pretend_night("better", better)}
scenarios, table = [], []
for name, files in NIGHTS.items():
    s = gate.score(gate.merge_runs(files))
    v = gate.decide(s, BASE)
    scenarios.append((name, s, v["passed"]))
    table.append([name, f"{s['pass^k']:.0%}", f"{s['wilson_low']:.1%}", f"{BASE['wilson_low']:.1%}",
                  "✅ passes" if v["passed"] else "❌ fails"])
display(HTML(html_table(["night", "pass^5", "low end", "main's low end", "gate"], table, "Four pretend nights")))

fig = plot_gate(scenarios, BASE, "The nightly gate: tonight's low end must not fall below main's",
                "pass^5 over 10 tests · bar = 95% Wilson range · tick = its low end · dashed line = the gate")
save(fig, OUT, "1-nightly-gate")
plt.show()
CHECKS["gate"] = [p for _, _, p in scenarios] == [True, False, False, True]"""),
note("check", "Capstone task 4's logic is done when the same agent and the better agent pass, and the flaky test and the "
              "outage fail. One test slipping from 5/5 to 4/5 is enough: that test's pass^5 drops from 100% to 0%."),
note("tip", "Why so strict? pass^5 asks *does it work every time?* A customer who hits the one bad try in five "
            "still gets a wrong refund. If a test is genuinely noisy and you accept that, the gate has a "
            "`--tolerance` option (for example `--tolerance 0.05` allows a 5-point drop), but make that a decision, "
            "not a default."),
md("""### 5c. The workflow file
Read it top to bottom: the triggers, the `trials` matrix, then the `pass^k gate` job. Every value from GitHub
(`${{ … }}`) reaches a shell command through `env:`, never pasted into the command itself, so a crafted
branch name can't inject code."""),
code(r"""NIGHTLY = REPO / ".github" / "workflows" / "nightly.yml"
ntext = NIGHTLY.read_text()
display(Markdown(f"```yaml\n{ntext}\n```"))
n_checks = [
    ("A 5-job matrix", "trial: [0, 1, 2, 3, 4]" in ntext, "trial 0 to trial 4, each runs every test once."),
    ("One failed job doesn't cancel the rest", "fail-fast: false" in ntext, "Missing tries then fail the gate, which is the right signal."),
    ("Live models", "--simulate --trials 1" in ntext and "secrets.GATEWAY_API_KEY" in ntext, "Keys come from repository secrets."),
    ("The baseline comes from main", "git show \"origin/$BASE_BRANCH:open-stack/baselines/main.json\"" in ntext, "Not from the pull request."),
    ("The gate job is named for branch protection", "name: pass^k gate" in ntext, "This exact name becomes the required check."),
    ("Table in the job summary", '--summary "$GITHUB_STEP_SUMMARY"' in ntext, "Step 6 shows what it looks like."),
]
display(HTML(checklist_html(n_checks)))
CHECKS["gate"] &= all(x[1] for x in n_checks)"""),
md("""### 5d. When the nightly runs, and what it costs
| What happens | `trial` jobs | `pass^k gate` | Cost |
| --- | --- | --- | --- |
| Every night at 03:17 UTC, on main | run | compares with main's baseline | about $7.50 |
| **Actions → nightly → Run workflow** | run | the same | about $7.50 |
| A pull request that doesn't touch the agent | skipped | ✅ passes: *not needed* | $0 |
| A pull request that changes `agent/`, `evals/`, `mcp_servers/`, `spec/` or the dependencies | skipped | ❌ fails: *add the `live-evals` label* | $0 |
| The same pull request, once someone adds the **`live-evals`** label | run, on every push | compares with main | about $7.50 a push |

Adding the label is a person deciding a change is worth $7.50 to test. Without that, a change to the agent
can't be merged, because the gate is required (step 6)."""),
note("warn", "**The nightly fails at `uv run python -m evals.run`:** the repository secrets aren't set, or have the "
             "wrong names. They are `GATEWAY_API_KEY`, `ANTHROPIC_BEDROCK_BASE_URL` and (if your gateway uses them) "
             "`ANTHROPIC_CUSTOM_HEADERS`. Step 6 has the commands. GitHub hides secret values in logs, so a "
             "failing run won't show them."),

# ---------------------------------------------------------------- step 6
md("""## Step 6. The table on GitHub, and a check that blocks the merge (capstone task 5)

### 6a. The job summary
GitHub gives every step a file, named in the variable `$GITHUB_STEP_SUMMARY`. Whatever Markdown the step
appends to it appears on the workflow run's page. The gate step runs:

```
uv run python -m stats.gate runs/nightly/trial-*.jsonl --k 5 --baseline runs/main-baseline.json --summary "$GITHUB_STEP_SUMMARY"
```

Here it is with the **flaky** night from step 5, run as GitHub runs it: a separate process, with a summary
file standing in for GitHub's, and an exit code. Exit code 1 turns the job red."""),
code(r"""summary_file = WORK / "github-step-summary.md"
summary_file.write_text("")
for name in ("same agent", "one test turns flaky"):
    proc = subprocess.run([sys.executable, "-m", "stats.gate", *map(str, NIGHTS[name]), "--k", "5",
                           "--baseline", str(gate.BASELINE), "--summary", str(summary_file)],
                          cwd=OPEN_STACK, capture_output=True, text=True)
    print(f"{name}: exit code {proc.returncode}  {'(job passes)' if proc.returncode == 0 else '(job fails)'}")
    if name == "one test turns flaky":
        flaky_code = proc.returncode
summary_text = summary_file.read_text()
md_flaky = summary_text[summary_text.rindex("## "):]
display(Markdown("---\n**This is what GitHub shows on the run page for the flaky night:**\n\n" + md_flaky))
CHECKS["summary"] = flaky_code == 1 and "| Task | Passed | pass^5 | Main baseline | Change |" in md_flaky"""),
note("check", "The summary shows ❌ *FAILED*, the `no-duplicate-refund` row says `4/5`, `0%`, `100%`, ▼ worse, and the "
              "exit codes are 0 then 1. On GitHub, the full report (pass@1, Wilson ranges) is added below it in a "
              "collapsed section."),

md("""### 6b. Make the gate a required status check
A **required status check** is a job GitHub insists on before it lets anything merge into `main`. We require
all three: `deterministic` and `replay` from `pr.yml`, and `pass^k gate` from `nightly.yml`. The settings
are in `.github/branch-protection.json`:"""),
code(r"""PROTECTION = REPO / ".github" / "branch-protection.json"
protection = json.loads(PROTECTION.read_text())
print(json.dumps(protection, indent=2))
required = protection["required_status_checks"]["contexts"]
jobs = {"deterministic": "name: deterministic" in text, "replay": "name: replay" in text, "pass^k gate": "name: pass^k gate" in ntext}
display(HTML(html_table(["required check", "a job with that exact name exists?"], [[c, ok(jobs.get(c))] for c in required],
                        "Each required check must match a job name")))
CHECKS["protection"] = set(required) == set(jobs) and all(jobs.values())

remote = subprocess.run(["git", "remote", "get-url", "origin"], cwd=REPO, capture_output=True, text=True).stdout.strip()
SLUG = remote.removesuffix(".git").split("github.com")[-1].lstrip(":/") or "OWNER/REPO"
print(f"\nYour repository: {SLUG}")"""),
md("""**Run these yourself, in order, from the repository root.** The notebook doesn't run them, because they
change settings on GitHub. Each `gh secret set` asks for the value, so it never lands in your shell history.

1. Record the cassettes (step 1d), then commit and push the branch with the workflows and `tests/cassettes/`.
2. Add the secrets the nightly needs, and the label:"""),
code(r"""print("\n".join([
    f"gh secret set GATEWAY_API_KEY            --repo {SLUG}",
    f"gh secret set ANTHROPIC_BEDROCK_BASE_URL --repo {SLUG}",
    f"gh secret set ANTHROPIC_CUSTOM_HEADERS   --repo {SLUG}    # only if your gateway uses custom headers",
    f"gh label create live-evals --repo {SLUG} --color B60205 --description 'Run the live nightly evals on this PR (about $7.50 a push)'",
]))"""),
md("""3. Open a pull request, so all three checks run once and GitHub learns their names.
4. Protect `main`, then confirm the required checks:"""),
code(r"""print(f'''gh api -X PUT repos/{SLUG}/branches/main/protection --input .github/branch-protection.json
gh api repos/{SLUG}/branches/main/protection --jq '.required_status_checks.contexts' ''')"""),
note("check", "Capstone task 5 is done when the last command prints `[\"deterministic\",\"replay\",\"pass^k gate\"]`, "
              "and a pull request's checks list shows **pass^k gate** marked *Required*."),
note("warn", """- **A pull request waits forever on *Expected — Waiting for status to be reported*:** the required name
  doesn't match a job name exactly. It's `pass^k gate`, with the caret and a space.
- **`404` from `gh api`:** you need admin rights on the repository, and `gh auth login` with the `repo` scope.
- **`strict: true`** means a pull request must be up to date with `main` before merging. If that's too slow
  for you, set it to `false` in `branch-protection.json` and run the command again.
- **You protected `main` before recording the cassettes:** the `replay` check fails on every pull request
  until they're committed. Record them (step 1d) and push."""),

# ---------------------------------------------------------------- step 7
md("""## Step 7. Is the safety net in place?"""),
code(r"""display(HTML(checklist_html([
    ("Cassettes keep no secrets", CHECKS.get("redaction"), "Step 1b–c: key, headers and address removed; replay needs no key."),
    ("The 3 replay cassettes are recorded and clean", CHECKS.get("cassettes"),
     "Step 1d." if CHECKS.get("cassettes") is not None else "Not recorded yet: set RECORD_CASSETTES = True (about $0.30)."),
    ("Tools are deterministic", CHECKS.get("tools"), "Step 2: two fresh databases match each other and the golden file."),
    ("Faults are handled", CHECKS.get("faults"), "Step 3: plumbing faults are errored; visible faults go back to the model."),
    ("pr.yml needs no secrets and blocks the network", CHECKS.get("pr"), "Step 4a."),
    ("Both pr.yml jobs pass here", CHECKS.get("pr_local"),
     "Step 4b." if CHECKS.get("pr_local") is not None else "RUN_TESTS is False." if not RUN_TESTS
     else "deterministic passes; replay waits for the cassettes (step 1d)."),
    ("The gate passes the same agent and fails a flaky one", CHECKS.get("gate"), "Step 5b–c."),
    ("The pass^k table goes to the job summary", CHECKS.get("summary"), "Step 6a."),
    ("Branch protection names the three jobs", CHECKS.get("protection"), "Step 6b: .github/branch-protection.json."),
    ("The gate is required on GitHub", None, "Check it with the last command in step 6b."),
])))
print("Saved figure:", *sorted(OUT.glob("*")), sep="\n  ")"""),
md("""## Keep a copy of everything
- **This notebook with its outputs:** File → Save. As one web page:
  `uv run --group demo jupyter nbconvert --to html notebooks/demo_v3.ipynb`
- **The gate chart:** `analysis/figures/week4/1-nightly-gate.png`.
- **On GitHub, after a nightly run:** the run's **Summary** has the pass^k table, and its **nightly-results**
  artifact has the merged run file. Open it with `demo_v2.ipynb` (set `SAVED_RUN` to its name).

| File | What it is |
| --- | --- |
| `evals/cassettes.py` | How cassettes are cleaned, and the leak scan |
| `evals/faults.py` | The fake gateway, faulty model and tool faults |
| `tests/test_replay.py`, `tests/cassettes/` | The 3 recorded trials |
| `tests/test_cassettes.py`, `tests/test_faults.py`, `tests/test_tool_fixtures.py`, `tests/test_gate.py` | The free tests behind steps 1 to 5 |
| `stats/gate.py`, `baselines/main.json` | The pass^k gate and main's baseline |
| `.github/workflows/pr.yml`, `.github/workflows/nightly.yml`, `.github/branch-protection.json` | CI |

## Week 4 capstone checklist
- [ ] **1. Record and redact:** step 1b–c all ✅; the 3 cassettes recorded, leak-free, committed; their replay tests pass.
- [ ] **2. Fixtures and faults:** every row in steps 2 and 3 is ✅.
- [ ] **3. `pr.yml`:** both jobs green, here and on your first pull request, with no secrets set.
- [ ] **4. `nightly.yml`:** the step 5 gate demo is right; then run it once for real (**Actions → nightly → Run
      workflow**, about $7.50) and check the 5 `trial` jobs and the gate.
- [ ] **5. Summary and required check:** the pass^k table is on the nightly run's Summary page, and `pass^k gate`
      is listed as required on `main`.

## Raising the bar
When a nightly run on main passes, it also saves `baseline-candidate.json` in its **nightly-results**
artifact. The bar never rises by itself: to raise it, copy that file to `open-stack/baselines/main.json`
and open a pull request. A person reviews the new numbers, and from then on every change must match them.

## Next
v0 still fails the same 4 policy tests. The next step is to **teach the agent the rules** (agent v1). With
this week's net, that change goes through a pull request: the replays show which recorded behaviour changed,
the `live-evals` label runs the gate, and if v1 really is better, its nightly becomes the new baseline."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = Path(__file__).with_name("demo_v3.ipynb")
nbf.write(nb, out)
print("wrote", out)
