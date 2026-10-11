"""Test-only distribution tensor harness; never shipped in the plugin."""

import torch
import triton
import triton.language as tl

from rapid._triton import solve_row


@triton.jit
def _dense_kernel(
    P,
    Q,
    LOWER,
    UPPER,
    FEASIBLE,
    STATUS,
    KL,
    V: tl.constexpr,
    BUDGET: tl.constexpr,
    REFINE: tl.constexpr,
    SETTLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < V
    p = tl.load(P + row * V + offsets, mask=mask, other=0.0)
    q = tl.load(Q + row * V + offsets, mask=mask, other=0.0)
    lower, upper, feasible, status, kl = solve_row(
        p,
        q,
        tl.log(tl.maximum(p, 1e-30)),
        tl.log(tl.maximum(q, 1e-30)),
        mask,
        BUDGET,
        REFINE,
        SETTLE,
    )
    tl.store(LOWER + row, lower)
    tl.store(UPPER + row, upper)
    tl.store(FEASIBLE + row, feasible)
    tl.store(STATUS + row, status)
    tl.store(KL + row, kl)


def solve(p, q, budget, refine, settle):
    p, q = p.contiguous(), q.contiguous()
    shape = p.shape[:-1]
    rows = p.numel() // p.shape[-1]
    lower = torch.empty(shape, device=p.device, dtype=torch.float32)
    upper = torch.empty_like(lower)
    feasible = torch.empty(shape, device=p.device, dtype=torch.bool)
    status = torch.empty(shape, device=p.device, dtype=torch.int32)
    kl = torch.empty_like(lower)
    with torch.cuda.device(p.device):
        _dense_kernel[(rows,)](
            p,
            q,
            lower,
            upper,
            feasible,
            status,
            kl,
            V=p.shape[-1],
            BUDGET=budget,
            REFINE=refine,
            SETTLE=settle,
            BLOCK=triton.next_power_of_2(p.shape[-1]),
            num_warps=8,
        )
    return lower, upper, feasible, status, kl
