"""The KL budget is the only RAPID runtime setting."""

import math
import os


def read_budget() -> float:
    try:
        value = float(os.environ.get("RAPID_DELTA", "0.4"))
    except ValueError as exc:
        raise ValueError("RAPID_DELTA must be a finite non-negative number") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("RAPID_DELTA must be a finite non-negative number")
    return value
