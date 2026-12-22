"""Read the metric from raw output and compare it with the claim. No model is involved."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


def read_metric(output: str, metric: dict) -> Decimal:
    """The pattern must match exactly once, so an extra printed number cannot be picked up.

    Nobody has seen the output of an unknown paper before its claim is frozen. There the rule, frozen as well,
    is to take the last match: code that prints a result after every epoch prints the final one last.
    """
    found = re.findall(metric["pattern"], output, re.MULTILINE)
    if metric.get("pick") == "last":
        if not found:
            raise ValueError(f"the output has no number after {metric['label']!r}")
        found = found[-1:]
    if len(found) != 1:
        raise ValueError(f"the metric pattern matched {len(found)} times, expected exactly 1")
    try:
        value = Decimal(found[0]) * Decimal(str(metric.get("scale", 1)))
    except (InvalidOperation, TypeError) as err:
        raise ValueError(f"not a number: {found[0]!r}") from err
    # The paper says 81.5%, and the code prints 0.815.
    return value * 100 if metric.get("percent") and abs(value) <= 1 else value


def places(tolerance: str) -> int:
    """Decimals to show, so that a gap near the tolerance can be seen."""
    return max(2, 1 - Decimal(tolerance).normalize().as_tuple().exponent)


def judge(claim: dict, outputs: list[str]) -> dict:
    """`claim` needs value, tolerance, metric, runs and deterministic. Values are strings."""
    target, tolerance = Decimal(claim["value"]), Decimal(claim["tolerance"])
    if len(outputs) != claim["runs"]:
        return {"verdict": "failed", "reason": f"{len(outputs)} of {claim['runs']} runs finished", "values": []}
    try:
        values = [read_metric(text, claim["metric"]) for text in outputs]
    except ValueError as err:
        return {"verdict": "failed", "reason": str(err), "values": []}
    result = {"values": [str(v) for v in values], "claimed": str(target), "tolerance": str(tolerance)}
    if claim["deterministic"] and len(set(values)) > 1:
        return {"verdict": "did_not_match", "reason": "repeated runs of a deterministic evaluation disagree", **result}
    mean = sum(values) / len(values)
    gap = mean - target
    verdict = "reproduced" if abs(gap) <= tolerance else "did_not_match"
    show = places(claim["tolerance"])
    return {"verdict": verdict, "reason": f"measured {mean:.{show}f}, claimed {target}, gap {gap:+.{show}f}, allowed {tolerance}",
            "measured": str(mean), "gap": str(gap), **result}
