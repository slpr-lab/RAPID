"""Fused RAPID solver, extracted from the research MRV2 verifier.

The scalar-off update, damping, settling and status codes are retained.
The plugin calls this row solver only from its fixed fused MRV2 kernel.
"""

import triton
import triton.language as tl


@triton.jit
def _refine(lower, upper, p, q, q_log_ratio, mask, BUDGET: tl.constexpr):
    upper_region = mask & (q > upper * p)
    lower_region = mask & (q < lower * p)
    middle_region = mask & (~upper_region) & (~lower_region)
    a_mass = tl.sum(tl.where(upper_region, p, 0.0), axis=0)
    b_mass = tl.sum(tl.where(lower_region, p, 0.0), axis=0)
    q_middle = tl.sum(tl.where(middle_region, q, 0.0), axis=0)
    kl_middle = tl.sum(tl.where(middle_region, q_log_ratio, 0.0), axis=0)
    eps = 1.0e-7
    normalized_lower = tl.minimum(
        tl.maximum(
            (1.0 - q_middle - a_mass * upper) / tl.maximum(b_mass, eps),
            eps,
        ),
        1.0,
    )
    current_kl = a_mass * upper * tl.log(tl.maximum(upper, eps))
    current_kl += b_mass * normalized_lower * tl.log(tl.maximum(normalized_lower, eps))
    current_kl += kl_middle
    derivative = a_mass * tl.log(tl.maximum(upper / normalized_lower, 1.0 + eps))
    step_valid = (
        (a_mass > eps)
        & (b_mass > eps)
        & (derivative > eps)
        & (current_kl == current_kl)
        & (tl.abs(current_kl) < float("inf"))
        & (derivative == derivative)
        & (tl.abs(derivative) < float("inf"))
    )
    max_upper = tl.maximum(
        (1.0 - q_middle - b_mass * eps) / tl.maximum(a_mass, eps), 1.0
    )
    new_upper = upper - (current_kl - BUDGET) / tl.maximum(derivative, eps)
    new_upper = tl.minimum(tl.maximum(new_upper, 1.0), max_upper)
    candidate_lower = tl.minimum(
        tl.maximum(
            (1.0 - q_middle - a_mass * new_upper) / tl.maximum(b_mass, eps),
            eps,
        ),
        1.0,
    )
    candidate_upper_region = mask & (q > new_upper * p)
    candidate_lower_region = mask & (q < candidate_lower * p)
    changes = (
        tl.sum(
            tl.where(
                (candidate_upper_region != upper_region)
                | (candidate_lower_region != lower_region),
                1,
                0,
            ),
            axis=0,
        )
        > 0
    )
    new_upper = tl.where(changes, 0.75 * upper + 0.25 * new_upper, new_upper)
    new_lower = tl.minimum(
        tl.maximum(
            (1.0 - q_middle - a_mass * new_upper) / tl.maximum(b_mass, eps),
            eps,
        ),
        1.0,
    )
    return tl.where(step_valid, new_lower, lower), tl.where(
        step_valid, new_upper, upper
    )


@triton.jit
def solve_row(
    p,
    q,
    log_p,
    log_q,
    mask,
    BUDGET: tl.constexpr,
    REFINE_STEPS: tl.constexpr,
    SETTLE_STEPS: tl.constexpr,
):
    common = mask & (p > 0.0) & (q > 0.0)
    q_log_ratio = tl.where(common, q * (log_q - log_p), 0.0)
    kl_q_p = tl.sum(q_log_ratio, axis=0)
    mismatch = tl.sum(tl.where(mask & (q > 0.0) & (p == 0.0), 1, 0), axis=0) > 0
    feasible = (~mismatch) & (kl_q_p <= BUDGET)
    a_mass = tl.sum(tl.where(mask & (q > p), p, 0.0), axis=0)
    b_mass = tl.sum(tl.where(mask & (q < p), p, 0.0), axis=0)
    active_mass = a_mass + b_mass
    eps = 1.0e-7
    valid = (~feasible) & (a_mass > eps) & (b_mass > eps) & (active_mass > eps)
    if valid:
        upper_increase = tl.sqrt(
            tl.maximum(
                2.0 * BUDGET * b_mass / tl.maximum(a_mass * active_mass, eps),
                0.0,
            )
        )
        lower_decrease = tl.sqrt(
            tl.maximum(
                2.0 * BUDGET * a_mass / tl.maximum(b_mass * active_mass, eps),
                0.0,
            )
        )
        lower = tl.maximum(1.0 - lower_decrease, eps)
        upper = 1.0 + upper_increase
        for _ in range(REFINE_STEPS):
            lower, upper = _refine(lower, upper, p, q, q_log_ratio, mask, BUDGET)

        normalized_lower = lower
        for _ in range(SETTLE_STEPS):
            upper_region = mask & (q > upper * p)
            lower_region = mask & (q < lower * p)
            middle_region = mask & (~upper_region) & (~lower_region)
            a_mass = tl.sum(tl.where(upper_region, p, 0.0), axis=0)
            b_mass = tl.sum(tl.where(lower_region, p, 0.0), axis=0)
            q_middle = tl.sum(tl.where(middle_region, q, 0.0), axis=0)
            normalized_lower = tl.minimum(
                tl.maximum(
                    (1.0 - q_middle - a_mass * upper) / tl.maximum(b_mass, eps),
                    eps,
                ),
                1.0,
            )
            lower = tl.where(b_mass > eps, normalized_lower, lower)
        can_normalize = b_mass > eps
        projected = tl.minimum(tl.maximum(q, normalized_lower * p), upper * p)
        projected = tl.where(mask, projected, 0.0)
        projected_sum = tl.sum(projected, axis=0)
        common_projected = mask & (projected > 0.0) & (p > 0.0)
        projected_kl = tl.sum(
            tl.where(
                common_projected,
                projected
                * tl.log(tl.maximum(projected, 1.0e-30) / tl.maximum(p, 1.0e-30)),
                0.0,
            ),
            axis=0,
        )
        support_violation = (
            tl.sum(tl.where(mask & (projected > 0.0) & (p == 0.0), 1, 0), axis=0) > 0
        )
        finite_kl = projected_kl == projected_kl
        normalized = tl.abs(projected_sum - 1.0) <= 5.0e-5
        in_budget = projected_kl <= BUDGET + 5.0e-5
        safe = can_normalize & (~support_violation) & normalized & in_budget & finite_kl
        status = tl.full((), 1, tl.int32)
        status = tl.where(~can_normalize, -1, status)
        status = tl.where(support_violation, -2, status)
        status = tl.where(~normalized, -3, status)
        status = tl.where(~in_budget, -4, status)
        status = tl.where(~finite_kl, -5, status)

        result_lower = tl.where(safe, normalized_lower, 1.0)
        result_upper = tl.where(safe, upper, 1.0)
        result_status = tl.where(safe, 1, status)
        result_kl = tl.where(safe, projected_kl, 0.0)
    else:
        result_lower = 1.0
        result_upper = 1.0
        result_status = tl.where(feasible, 0, 2)
        result_kl = tl.where(feasible, kl_q_p, 0.0)
    return result_lower, result_upper, feasible, result_status, result_kl
