"""Read the metric from raw output and compare it with the claim. No model is involved."""

from __future__ import annotations

import re
from decimal import Decimal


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
        number, _, total = found[0].partition("/")  # 9835/10000 correct
        value = (round(Decimal(number) / Decimal(total), 6) if total else Decimal(number)) * Decimal(str(metric.get("scale", 1)))
    except (ArithmeticError, TypeError) as err:
        raise ValueError(f"not a number: {found[0]!r}") from err
    # The paper says 81.5%, and the code prints 0.815.
    return value * 100 if metric.get("percent") and abs(value) <= 1 else value


def shown(number, claim: dict, more: int = 0) -> str:
    """One decimal more than the tolerance has, and no zeros after those of the claimed number."""
    text = f"{Decimal(str(number)):.{max(2, 1 - Decimal(claim['tolerance']).normalize().as_tuple().exponent) + more}f}"
    least = max(1, -Decimal(claim["value"]).as_tuple().exponent)
    while text.endswith("0") and len(text.partition(".")[2]) > least:
        text = text[:-1]
    return text


def apart(gap, claim: dict) -> str:
    gap, limit = Decimal(str(gap)), Decimal(claim["tolerance"])
    # A gap just over the limit must not look as if it were on it, nor a small one as if there were none.
    sizes = (shown(abs(gap), claim, more) for more in range(12))
    size = next((text for text in sizes if Decimal(text) and (Decimal(text) <= limit) == (abs(gap) <= limit)), str(abs(gap)))
    return f"{size} {'higher' if gap > 0 else 'lower'}" if gap else "the same"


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
    # Not "gap 0.19, allowed 0.938": an agent made "an allowed gap of 0.19" out of that.
    reason = f"measured {shown(mean, claim)}, claimed {target}. That is {apart(gap, claim)}, and up to {tolerance} higher or lower is allowed"
    return {"verdict": verdict, "reason": reason,
            "measured": str(mean), "gap": str(gap), **result}
