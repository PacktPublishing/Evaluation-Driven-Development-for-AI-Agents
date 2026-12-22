"""Turn a pytest --junitxml file into a markdown table for a GitHub job summary.

    uv run python -m evals.junit_summary replay.xml "Replayed model calls" >> "$GITHUB_STEP_SUMMARY"
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def summary(path: str | Path, title: str) -> str:
    path = Path(path)
    if not path.exists():
        return f"## ❌ {title}\n\nThe tests did not run.\n"
    rows, ok = [], True
    for case in ET.parse(path).getroot().iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            status, ok = "❌ failed", False
        elif case.find("skipped") is not None:
            status = "➖ skipped"
        else:
            status = "✅ passed"
        rows.append(f"| `{case.get('name')}` | {status} | {float(case.get('time', 0)):.2f}s |")
    return "\n".join([f"## {'✅' if ok else '❌'} {title}", "", "| Test | Result | Time |", "| --- | --- | ---: |",
                      *rows]) + "\n"


if __name__ == "__main__":
    print(summary(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "Tests"))
