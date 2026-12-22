"""Charts and live widgets for the Week 3 notebook (notebooks/demo_v2.ipynb).

Needs the demo dependency group (matplotlib):  uv run --group demo jupyter lab
Colours: blue #257de0 and orange #f47230 for the two series (validated for colour-blind
readers); pass/fail use green/red with a ✓ or ✗ on every cell, never colour alone.
"""

from __future__ import annotations

import html
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.ticker import PercentFormatter

from stats.metrics import wilson
from stats.report import TaskCounts

BLUE, ORANGE = "#257de0", "#f47230"
PASS, FAIL, ERR = "#1f883d", "#cf222e", "#8c959f"
INK, MUTED, GRID = "#1f2328", "#5b6470", "#e6e8eb"


def _style(ax, y_percent=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)
    if y_percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def _title(ax, title, subtitle=None):
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9)


def load_trials(path: str | Path) -> list[dict]:
    """The few fields of each trace line the charts need."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({k: r.get(k) for k in ("task_id", "trial", "passed", "error", "start_state")})
    return rows


# ---------- step 1: clean start ----------

def html_table(header: list[str], rows: list[list], caption: str = "") -> str:
    cells = "".join(f"<th style='text-align:left;padding:4px 10px'>{html.escape(str(h))}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td style='padding:4px 10px;font-family:monospace'>{c}</td>" for c in row)
                   + "</tr>" for row in rows)
    cap = f"<caption style='caption-side:top;text-align:left;font-weight:bold'>{html.escape(caption)}</caption>" if caption else ""
    return f"<table style='border-collapse:collapse'>{cap}<tr style='border-bottom:1px solid #ccc'>{cells}</tr>{body}</table>"


# ---------- step 2: live progress while the suite runs ----------

class LiveGrid:
    """A task x trial grid that fills in as trials finish. Pass `grid.on_result` to run_suite.

    It's plain HTML updated in place (not a widget), so the finished grid is kept when you save
    the notebook or export it to HTML."""

    def __init__(self, task_ids: list[str], trials: int):
        self.task_ids, self.trials = task_ids, trials
        self.cells = {(t, i): "…" for t in task_ids for i in range(trials)}
        self.cost, self.done = 0.0, 0
        self.handle = None

    def show(self) -> "LiveGrid":
        from IPython.display import HTML, display
        self.handle = display(HTML(self.html()), display_id=True)
        return self

    def on_result(self, r: dict) -> None:
        mark = "E" if r["error"] else "✓" if r["passed"] else "✗"
        self.cells[(r["task_id"], r["trial"])] = mark
        self.cost += r["usage"]["cost_usd"] + (r.get("simulator") or {}).get("usage", {}).get("cost_usd", 0.0)
        self.done += 1
        if self.handle is not None:
            from IPython.display import HTML
            self.handle.update(HTML(self.html()))

    def html(self) -> str:
        colour = {"✓": PASS, "✗": FAIL, "E": ERR, "…": "#d0d7de"}
        total = len(self.cells)
        status = "finished" if self.done == total else "running"
        head = "".join(f"<th style='padding:2px 6px;color:{MUTED};font-weight:normal'>#{i}</th>" for i in range(self.trials))
        rows = []
        for t in self.task_ids:
            marks = [self.cells[(t, i)] for i in range(self.trials)]
            done = [m for m in marks if m in "✓✗"]
            score = f"{marks.count('✓')}/{len(done)}" if done else ""
            cells = "".join(f"<td style='background:{colour[m]};color:white;text-align:center;width:28px;height:24px;"
                            f"font-weight:bold;border:2px solid white;border-radius:5px'>{m}</td>" for m in marks)
            rows.append(f"<tr><td style='padding:2px 10px 2px 0;font-family:monospace'>{html.escape(t)}</td>"
                        f"{cells}<td style='padding-left:10px;font-family:monospace'>{score}</td></tr>")
        return (f"<div><progress value='{self.done}' max='{total}' style='width:260px'></progress> "
                f"<b>{self.done}/{total} tries {status}</b> · ${self.cost:.2f} so far</div>"
                f"<table style='border-collapse:separate'><tr><th></th>{head}<th></th></tr>{''.join(rows)}</table>"
                f"<p style='color:{MUTED}'>✓ passed · ✗ failed · E errored (not counted) · … waiting</p>")


# ---------- step 2: the results grid, as a figure ----------

def plot_results_grid(trials: list[dict], title: str, subtitle: str = ""):
    """One row per task, one square per trial: green ✓ passed, red ✗ failed, grey E errored."""
    tasks = list(dict.fromkeys(t["task_id"] for t in trials))
    n_trials = max(t["trial"] for t in trials) + 1
    fig, ax = plt.subplots(figsize=(2.8 + 0.55 * n_trials + 1.2, 0.5 * len(tasks) + 1.4))
    for r in trials:
        y = tasks.index(r["task_id"])
        colour, mark = (ERR, "E") if r["error"] else (PASS, "✓") if r["passed"] else (FAIL, "✗")
        ax.add_patch(FancyBboxPatch((r["trial"] + 0.08, y + 0.08), 0.84, 0.84, boxstyle="round,pad=0,rounding_size=0.12",
                                    color=colour, lw=0))
        ax.text(r["trial"] + 0.5, y + 0.5, mark, ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    for y, t in enumerate(tasks):
        mine = [r for r in trials if r["task_id"] == t and not r["error"]]
        ax.text(n_trials + 0.25, y + 0.5, f"{sum(r['passed'] for r in mine)}/{len(mine)}", va="center", color=INK,
                fontsize=10, family="monospace")
    ax.set_xlim(0, n_trials + 1.1)
    ax.set_ylim(len(tasks), 0)
    ax.set_yticks([i + 0.5 for i in range(len(tasks))], tasks, fontsize=9, color=INK)
    ax.set_xticks([i + 0.5 for i in range(n_trials)], [f"#{i}" for i in range(n_trials)], fontsize=9)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    # Title and subtitle sit above the trial numbers, which are drawn along the top.
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=42 if subtitle else 26)
    if subtitle:
        ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 24), textcoords="offset points",
                    color=MUTED, fontsize=9)
    fig.tight_layout()
    return fig


# ---------- step 3: marbles, and pass@k vs pass^k ----------

def plot_marbles(n: int = 5, c: int = 3, k: int = 2):
    """Every way to draw k of n marbles (c green = pass). Shows where pass@k and pass^k come from."""
    marbles = ["P"] * c + ["F"] * (n - c)
    draws = list(combinations(range(n), k))
    any_green = sum(any(marbles[i] == "P" for i in d) for d in draws)
    all_green = sum(all(marbles[i] == "P" for i in d) for d in draws)
    cols = min(len(draws), 5)
    rows = -(-len(draws) // cols)
    fig = plt.figure(figsize=(11, 1.5 + 1.05 * rows))
    bag = fig.add_axes([0.0, 0.0, 0.26, 0.86])
    grid = fig.add_axes([0.28, 0.0, 0.72, 0.86])
    for ax in (bag, grid):
        ax.set_aspect("equal")
        ax.set_anchor("N")
        ax.axis("off")

    def marble(ax, x, y, kind, r=0.36):
        ax.add_patch(Circle((x, y), r, color=PASS if kind == "P" else FAIL, ec="white", lw=2))
        ax.text(x, y, "✓" if kind == "P" else "✗", ha="center", va="center", color="white", fontsize=12, fontweight="bold")

    bag.add_patch(FancyBboxPatch((0.2, 0.2), n * 0.9 + 0.2, 1.4, boxstyle="round,pad=0.1,rounding_size=0.4",
                                 fc="#f6f8fa", ec=GRID, lw=2))
    for i, m in enumerate(marbles):
        marble(bag, 0.75 + i * 0.9, 0.9, m)
    bag.text(0.2, 2.1, f"The bag: {n} trials, {c} passed", color=INK, fontsize=11, fontweight="bold")
    bag.set_xlim(0, max(n * 0.9 + 0.8, 4.5))
    bag.set_ylim(0, 2.6)

    w = k * 0.85 + 0.9
    for j, d in enumerate(draws):
        x0, y0 = (j % cols) * w, -(j // cols) * 1.25
        for m_i, i in enumerate(d):
            marble(grid, x0 + 0.4 + m_i * 0.85, y0, marbles[i], r=0.33)
        tag = "all ✓" if all(marbles[i] == "P" for i in d) else "≥1 ✓" if any(marbles[i] == "P" for i in d) else "no ✓"
        grid.text(x0 + 0.4 + (k - 1) * 0.425, y0 - 0.58, tag, ha="center", va="top", fontsize=8,
                  color=ORANGE if tag == "all ✓" else BLUE if tag == "≥1 ✓" else MUTED, fontweight="bold")
    grid.set_xlim(-0.2, cols * w)
    grid.set_ylim(-(rows - 1) * 1.25 - 1.0, 0.7)
    fig.suptitle(f"Every way to draw {k} of {n}: {len(draws)} draws.   "
                 f"pass@{k} = {any_green}/{len(draws)} = {any_green / len(draws):.0%} have at least one ✓.   "
                 f"pass^{k} = {all_green}/{len(draws)} = {all_green / len(draws):.0%} are all ✓.",
                 x=0.01, ha="left", color=INK, fontsize=11, fontweight="bold")
    return fig


def plot_pass_k(points, title, subtitle, ax=None):
    """pass@k (rises) and pass^k (falls) against k, direct-labelled, with the gap shaded."""
    ax = ax or plt.subplots(figsize=(7.5, 4.6))[1]
    ks = [p["k"] for p in points]
    at = [p["pass@k"] for p in points]
    hat = [p["pass^k"] for p in points]
    ax.fill_between(ks, hat, at, color="#8c959f", alpha=0.12, linewidth=0)
    ax.plot(ks, at, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, label="pass@k: at least one of k tries passes")
    ax.plot(ks, hat, color=ORANGE, lw=2, ls="--", marker="s", ms=8, mec="white", mew=2, label="pass^k: all k tries pass")
    nudge = 9 if at[-1] - hat[-1] < 0.08 else 0  # keep close labels from overprinting
    for ys, name, dy in ((at, "pass@k", nudge), (hat, "pass^k", -nudge)):
        ax.annotate(f"{name} {ys[-1]:.0%}", (ks[-1], ys[-1]), xytext=(10, dy), textcoords="offset points",
                    va="center", color=INK, fontsize=10, fontweight="bold")
    gap = at[-1] - hat[-1]
    if gap >= 0.05:
        ax.annotate(f"gap\n{gap * 100:.0f} pts", (ks[-1] - 0.5, (at[-1] + hat[-1]) / 2), ha="center", va="center",
                    color=MUTED, fontsize=9)
    ax.set_xticks(ks)
    ax.set_xlim(0.8, ks[-1] + 1.0)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("k (number of tries)", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=1)
    _style(ax)
    _title(ax, title, subtitle)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)
    return ax


def pass_k_headline(points) -> str:
    at, hat, k = points[-1]["pass@k"], points[-1]["pass^k"], points[-1]["k"]
    if at - hat < 0.005:
        return f"No gap: pass@{k} and pass^{k} are both {at:.0%}"
    return f"Over {k} tries, \"at least once\" reaches {at:.0%}; \"every time\" falls to {hat:.0%}"


# ---------- step 4: Wilson intervals and the paired comparison ----------

def plot_wilson(counts: dict[str, TaskCounts], title: str, subtitle: str = ""):
    """Each task's pass rate (dot) and its 95% Wilson interval (bar): where the true rate probably is."""
    tasks = list(counts.values())
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(tasks) + 1.6))
    for y, t in enumerate(tasks):
        if not t.n:
            continue
        lo, hi = wilson(t.c, t.n)
        ax.plot([lo, hi], [y, y], color=BLUE, lw=6, alpha=0.25, solid_capstyle="round")
        ax.plot(t.c / t.n, y, "o", color=BLUE, ms=8, mec="white", mew=2)
        ax.text(1.03, y, f"{t.c}/{t.n}   {lo:.0%} to {hi:.0%}", va="center", color=INK, fontsize=9,
                family="monospace", transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(tasks)), [t.task_id for t in tasks], fontsize=9, color=INK)
    ax.set_ylim(len(tasks) - 0.5, -0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, lw=1)
    _style(ax, y_percent=False)
    ax.set_xlabel("pass rate (dot) and 95% Wilson interval (bar)", color=MUTED)
    _title(ax, title, subtitle)
    fig.tight_layout()
    return fig


def plot_interval_shrinks(rate: float = 0.6, sizes=(5, 10, 20, 50, 100, 500)):
    """Same pass rate, more trials: the interval narrows. Illustrative."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for y, n in enumerate(sizes):
        c = round(rate * n)
        lo, hi = wilson(c, n)
        ax.plot([lo, hi], [y, y], color=BLUE, lw=6, alpha=0.25, solid_capstyle="round")
        ax.plot(c / n, y, "o", color=BLUE, ms=8, mec="white", mew=2)
        ax.text(1.03, y, f"{lo:.0%} to {hi:.0%}", va="center", color=INK, fontsize=9, family="monospace",
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(sizes)), [f"{round(rate * n)}/{n}" for n in sizes], fontsize=9, color=INK)
    ax.set_ylim(len(sizes) - 0.5, -0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, lw=1)
    _style(ax, y_percent=False)
    _title(ax, f"The same {rate:.0%} pass rate, measured with more and more trials",
           "ILLUSTRATIVE · more trials, narrower interval, more certainty")
    fig.tight_layout()
    return fig


def plot_comparison(cmp: dict, before_name: str, after_name: str):
    """Before (hollow) to after (filled) pass rate per task, with each task's verdict."""
    rows = cmp["rows"]
    fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(rows) + 1.8))
    verdict_colour = {"better": PASS, "worse": FAIL, "same": MUTED}
    for y, r in enumerate(rows):
        b, a = r["before"]["pass@1"], r["after"]["pass@1"]
        ax.plot([b, a], [y, y], color=GRID, lw=3, zorder=1)
        ax.plot(b, y, "o", mfc="white", mec=MUTED, mew=2, ms=9, zorder=2)
        ax.plot(a, y, "o", color=BLUE, mec="white", mew=2, ms=9, zorder=3)
        sign = {"better": "▲", "worse": "▼", "same": "="}[r["verdict"]]
        ax.text(1.03, y, f"{sign} {r['verdict']}  {r['delta'] * 100:+.0f} pts", va="center", fontsize=9,
                color=verdict_colour[r["verdict"]], fontweight="bold", transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), [r["task_id"] for r in rows], fontsize=9, color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-0.03, 1.03)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, lw=1)
    _style(ax, y_percent=False)
    ax.set_xlabel("pass rate", color=MUTED)
    p = cmp["p_value"]
    verdict = ("better" if cmp["better"] > cmp["worse"] else "worse") if p < 0.05 else "no clear change"
    _title(ax, f"{cmp['better']} better, {cmp['worse']} worse, {cmp['same']} same: {verdict} (sign test p = {p:.2f})",
           f"○ before: {before_name}   →   ● after: {after_name}")
    fig.tight_layout()
    return fig


# ---------- step 5: validation checklist ----------

def checklist_html(items: list[tuple[str, bool | None, str]]) -> str:
    """items: (check, True/False/None for not applicable, detail)."""
    icon = {True: "✅", False: "❌", None: "➖"}
    rows = "".join(f"<tr><td style='padding:4px 8px;font-size:18px'>{icon[ok]}</td>"
                   f"<td style='padding:4px 8px'><b>{html.escape(name)}</b><br>"
                   f"<span style='color:#5b6470'>{html.escape(detail)}</span></td></tr>" for name, ok, detail in items)
    return f"<table>{rows}</table>"


def save(fig, folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path



# ---------- Week 4: the nightly gate ----------

def plot_gate(scenarios: list[tuple[str, dict, bool]], baseline: dict, title: str, subtitle: str = ""):
    """One row per night: pass^k overall (dot), its 95% Wilson interval (bar), and the gate line at
    the main-branch baseline's lower bound. scenarios: (label, gate.score(...), passed)."""
    rows = [("main baseline", baseline, None)] + scenarios
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(rows) + 1.8))
    floor = baseline["wilson_low"]
    for y, (label, s, ok) in enumerate(rows):
        colour = MUTED if ok is None else BLUE
        ax.plot([s["wilson_low"], s["wilson_high"]], [y, y], color=colour, lw=6, alpha=0.25, solid_capstyle="round")
        ax.plot(s["pass^k"], y, "o", color=colour, ms=8, mec="white", mew=2)
        ax.plot(s["wilson_low"], y, "|", color=INK if ok is None else PASS if ok else FAIL, ms=16, mew=2.5)
        verdict = "the bar to clear" if ok is None else "✓ passes" if ok else "✗ FAILS"
        ax.text(1.03, y, f"low end {s['wilson_low']:.0%}   {verdict}", va="center", fontsize=9, family="monospace",
                color=INK if ok is not False else FAIL, transform=ax.get_yaxis_transform())
    ax.axvline(floor, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(floor, -0.75, f" gate: {floor:.0%}", color=INK, fontsize=9, va="bottom")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9, color=INK)
    ax.set_ylim(len(rows) - 0.4, -0.9)
    ax.set_xlim(-0.02, 1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, lw=1)
    _style(ax, y_percent=False)
    ax.set_xlabel("pass^5 over all tasks (dot), its 95% Wilson interval (bar) and the interval's low end (tick)",
                  color=MUTED)
    _title(ax, title, subtitle)
    fig.tight_layout()
    return fig
