"""Float64 validation oracle; not intended for the decoding hot path."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FinalKLProjection:
    output: torch.Tensor
    lower: float
    upper: float
    kl: float
    overlap: float
    q_is_feasible: bool
    plateau: bool


def _kl(output: torch.Tensor, target: torch.Tensor) -> float:
    positive = output > 0.0
    if bool(torch.any(positive & (target == 0.0)).item()):
        return float("inf")
    return float(
        torch.sum(
            output[positive] * torch.log(output[positive] / target[positive])
        ).item()
    )


def _normalize(distribution: torch.Tensor, name: str) -> torch.Tensor:
    values = torch.as_tensor(distribution, dtype=torch.float64, device="cpu")
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not bool(torch.isfinite(values).all()) or bool(torch.any(values < 0.0)):
        raise ValueError(f"{name} must contain finite non-negative values")
    total = float(values.sum().item())
    if total <= 0.0:
        raise ValueError(f"{name} must have positive mass")
    return values / total


def exact_final_kl_projection(
    target: torch.Tensor,
    draft: torch.Tensor,
    kl_budget: float,
    *,
    root_iterations: int = 96,
) -> FinalKLProjection:
    """Solve the Final-KL TV projection in float64.

    Ratios are sorted once. For each candidate upper ratio, the exact lower
    normalization root is found from prefix sums, and an outer bisection uses
    the monotonic exact KL. This is a validation oracle, not a hot-path solver.
    """
    if not math.isfinite(kl_budget) or kl_budget < 0.0:
        raise ValueError("kl_budget must be finite and non-negative")
    if root_iterations < 32:
        raise ValueError("root_iterations must be at least 32")

    p = _normalize(target, "target")
    q = _normalize(draft, "draft")
    if p.shape != q.shape:
        raise ValueError("target and draft must have the same shape")

    support = p > 0.0
    support_mismatch = bool(torch.any((q > 0.0) & ~support).item())
    q_kl = _kl(q, p)
    if not support_mismatch and q_kl <= kl_budget:
        return FinalKLProjection(
            output=q,
            lower=float(torch.min(q[support] / p[support]).item()),
            upper=float(torch.max(q[support] / p[support]).item()),
            kl=q_kl,
            overlap=1.0,
            q_is_feasible=True,
            plateau=False,
        )
    if kl_budget == 0.0:
        return FinalKLProjection(
            output=p,
            lower=1.0,
            upper=1.0,
            kl=0.0,
            overlap=float(torch.minimum(p, q).sum().item()),
            q_is_feasible=False,
            plateau=False,
        )

    p_support = p[support]
    q_support = q[support]
    ratios = q_support / p_support
    ratios, order = torch.sort(ratios, stable=True)
    sorted_p = p_support[order]
    sorted_q = q_support[order]
    ratio_values = ratios.tolist()
    prefix_p = torch.cat(
        (torch.zeros(1, dtype=torch.float64), torch.cumsum(sorted_p, dim=0))
    ).tolist()
    prefix_q = torch.cat(
        (torch.zeros(1, dtype=torch.float64), torch.cumsum(sorted_q, dim=0))
    ).tolist()
    suffix_p = torch.cat(
        (
            torch.flip(torch.cumsum(torch.flip(sorted_p, dims=(0,)), dim=0), dims=(0,)),
            torch.zeros(1, dtype=torch.float64),
        )
    ).tolist()
    count = len(ratio_values)

    def lower_for_upper(upper: float) -> float:
        upper_index = bisect.bisect_right(ratio_values, upper)
        # The upper set can contain tiny P masses multiplied by a huge upper
        # ratio. A reverse cumulative sum avoids losing that tail to the
        # cancellation in total_P - prefix_P.
        upper_p_mass = suffix_p[upper_index]
        upper_mass = upper * upper_p_mass if upper_p_mass > 0.0 else 0.0
        lo = 0.0
        hi = 1.0
        for _ in range(root_iterations):
            lower = 0.5 * (lo + hi)
            lower_index = bisect.bisect_left(ratio_values, lower)
            mass = (
                lower * prefix_p[lower_index]
                + prefix_q[upper_index]
                - prefix_q[lower_index]
                + upper_mass
            )
            if mass < 1.0:
                lo = lower
            else:
                hi = lower

        lower = 0.5 * (lo + hi)
        lower_index = bisect.bisect_left(ratio_values, lower)
        lower_p_mass = prefix_p[lower_index]
        if lower_p_mass > 0.0:
            exact_lower = (
                1.0 - (prefix_q[upper_index] - prefix_q[lower_index]) - upper_mass
            ) / lower_p_mass
            left = ratio_values[lower_index - 1] if lower_index else 0.0
            right = ratio_values[lower_index] if lower_index < count else 1.0
            if left <= exact_lower <= right:
                lower = float(min(1.0, max(0.0, exact_lower)))
        return lower

    def projected_for_upper(upper: float) -> tuple[float, torch.Tensor, float]:
        lower = lower_for_upper(upper)
        output = torch.zeros_like(p)
        output[support] = torch.minimum(
            torch.maximum(q_support, lower * p_support), upper * p_support
        )
        return lower, output, _kl(output, p)

    max_ratio = max(ratio_values)
    high_log = max(0.0, math.log(max(max_ratio, 1.0)))
    high_upper = math.exp(high_log)
    high_lower, high_output, high_kl = projected_for_upper(high_upper)
    while high_kl < kl_budget and high_log < 700.0:
        high_log = min(700.0, max(1.0, high_log * 2.0))
        high_upper = math.exp(high_log)
        high_lower, high_output, high_kl = projected_for_upper(high_upper)

    if high_kl < kl_budget:
        return FinalKLProjection(
            output=high_output,
            lower=high_lower,
            upper=high_upper,
            kl=high_kl,
            overlap=float(torch.minimum(high_output, q).sum().item()),
            q_is_feasible=False,
            plateau=True,
        )

    low_log = 0.0
    low_lower = 1.0
    low_output = p
    low_kl = 0.0
    for _ in range(root_iterations):
        middle_log = 0.5 * (low_log + high_log)
        middle_upper = math.exp(middle_log)
        middle_lower, middle_output, middle_kl = projected_for_upper(middle_upper)
        if middle_kl <= kl_budget:
            low_log = middle_log
            low_lower = middle_lower
            low_output = middle_output
            low_kl = middle_kl
        else:
            high_log = middle_log

    upper = math.exp(low_log)
    return FinalKLProjection(
        output=low_output,
        lower=low_lower,
        upper=upper,
        kl=low_kl,
        overlap=float(torch.minimum(low_output, q).sum().item()),
        q_is_feasible=False,
        plateau=False,
    )
