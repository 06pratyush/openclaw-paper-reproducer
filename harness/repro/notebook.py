"""Convert a notebook to a script without changing its code.

Shell and magic lines are dropped: installs belong in the environment, not in the evaluation.
"""

from __future__ import annotations

import json


def to_script(text: str) -> tuple[str, list[str]]:
    """Return the script and the dropped lines, which the report lists."""
    parts, dropped = [], []
    for number, cell in enumerate(json.loads(text)["cells"]):
        if cell["cell_type"] != "code":
            continue
        kept = []
        for line in "".join(cell["source"]).splitlines():
            if line.lstrip().startswith(("!", "%")):
                dropped.append(line.strip())
            else:
                kept.append(line)
        if any(line.strip() for line in kept):
            parts.append(f"# cell {number}\n" + "\n".join(kept))
    return "\n\n".join(parts) + "\n", dropped
