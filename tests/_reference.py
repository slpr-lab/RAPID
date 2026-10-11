"""FP32 reference of the checked, scalar-off RAPID solver.

Extracted from the research verifier; no filtering, models, or vLLM imports.
"""

import torch


@torch.no_grad()
def solve(p: torch.Tensor, q: torch.Tensor, budget: float, refine: int, settle: int):
    eps = 1e-7
    common = (p > 0) & (q > 0)
    log_p = p.clamp_min(1e-30).log()
    log_q = q.clamp_min(1e-30).log()
    q_log_ratio = torch.where(common, q * (log_q - log_p), 0.0)
    mismatch = ((q > 0) & (p == 0)).any(-1)
    kl_q = q_log_ratio.sum(-1)
    feasible = ~mismatch & (kl_q <= budget)
    a = torch.where(q > p, p, 0.0).sum(-1)
    b = torch.where(q < p, p, 0.0).sum(-1)
    active = a + b
    valid = ~feasible & (a > eps) & (b > eps) & (active > eps)
    lower = (1 - (2 * budget * a / (b * active).clamp_min(eps)).sqrt()).clamp_min(eps)
    upper = 1 + (2 * budget * b / (a * active).clamp_min(eps)).sqrt()
    lower = torch.where(valid, lower, 1.0)
    upper = torch.where(valid, upper, 1.0)

    for _ in range(refine):
        upper_set = q > upper.unsqueeze(-1) * p
        lower_set = q < lower.unsqueeze(-1) * p
        middle = ~(upper_set | lower_set)
        a = torch.where(upper_set, p, 0.0).sum(-1)
        b = torch.where(lower_set, p, 0.0).sum(-1)
        q_middle = torch.where(middle, q, 0.0).sum(-1)
        k_middle = torch.where(middle, q_log_ratio, 0.0).sum(-1)
        normalized_lower = ((1 - q_middle - a * upper) / b.clamp_min(eps)).clamp(eps, 1)
        kl = a * upper * upper.clamp_min(eps).log()
        kl += b * normalized_lower * normalized_lower.log() + k_middle
        derivative = a * (upper / normalized_lower).clamp_min(1 + eps).log()
        step_valid = (
            valid
            & (a > eps)
            & (b > eps)
            & (derivative > eps)
            & torch.isfinite(kl)
            & torch.isfinite(derivative)
        )
        maximum = ((1 - q_middle - b * eps) / a.clamp_min(eps)).clamp_min(1)
        new_upper = torch.minimum(
            (upper - (kl - budget) / derivative.clamp_min(eps)).clamp_min(1), maximum
        )
        candidate_lower = ((1 - q_middle - a * new_upper) / b.clamp_min(eps)).clamp(
            eps, 1
        )
        changed = (
            ((q > new_upper.unsqueeze(-1) * p) != upper_set)
            | ((q < candidate_lower.unsqueeze(-1) * p) != lower_set)
        ).any(-1)
        new_upper = torch.where(changed, 0.75 * upper + 0.25 * new_upper, new_upper)
        new_lower = ((1 - q_middle - a * new_upper) / b.clamp_min(eps)).clamp(eps, 1)
        upper = torch.where(step_valid, new_upper, upper)
        lower = torch.where(step_valid, new_lower, lower)

    for _ in range(settle):
        upper_set = q > upper.unsqueeze(-1) * p
        lower_set = q < lower.unsqueeze(-1) * p
        middle = ~(upper_set | lower_set)
        a = torch.where(upper_set, p, 0.0).sum(-1)
        b = torch.where(lower_set, p, 0.0).sum(-1)
        q_middle = torch.where(middle, q, 0.0).sum(-1)
        normalized_lower = ((1 - q_middle - a * upper) / b.clamp_min(eps)).clamp(eps, 1)
        lower = torch.where(valid & (b > eps), normalized_lower, lower)

    candidate = torch.minimum(
        torch.maximum(q, normalized_lower.unsqueeze(-1) * p), upper.unsqueeze(-1) * p
    )
    supported = ~((candidate > 0) & (p == 0)).any(-1)
    kl = torch.where(
        (candidate > 0) & (p > 0),
        candidate * (candidate.clamp_min(1e-30) / p.clamp_min(1e-30)).log(),
        0.0,
    ).sum(-1)
    normalized = (candidate.sum(-1) - 1).abs() <= 5e-5
    in_budget = kl <= budget + 5e-5
    finite = torch.isfinite(kl) & torch.isfinite(candidate).all(-1)
    safe = valid & (b > eps) & supported & normalized & in_budget & finite
    status = torch.ones_like(kl, dtype=torch.int32)
    for passed, code in (
        (b > eps, -1),
        (supported, -2),
        (normalized, -3),
        (in_budget, -4),
        (finite, -5),
    ):
        status = torch.where(passed, status, code)
    status = torch.where(valid, status, 2)
    status = torch.where(feasible, 0, status)
    lower = torch.where(safe, normalized_lower, 1.0)
    upper = torch.where(safe, upper, 1.0)
    kl = torch.where(feasible, kl_q, torch.where(safe, kl, 0.0))
    return lower, upper, feasible, status, kl
