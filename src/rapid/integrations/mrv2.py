# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified from vLLM.

"""Project only real proposal rows in vLLM's packed verification layout."""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_max_and_sumexp,
    _is_bonus_logit,
)

from .._triton import solve_row


@triton.jit
def _log_softmax(logits):
    maximum, sumexp = _compute_max_and_sumexp(logits)
    return (logits - maximum) - tl.log(sumexp)


@triton.jit
def fused_projection_kernel(
    out,
    target,
    target_stride,
    draft,
    draft_stride0,
    draft_stride1,
    row_mapping,
    tokens,
    states,
    local_positions,
    temperatures,
    num_rows,
    vocab_size,
    BUDGET: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < vocab_size
    original = tl.load(
        target + row * target_stride + offsets, mask, other=-float("inf")
    ).to(tl.float32)
    dest = out + row * vocab_size + offsets
    if _is_bonus_logit(local_positions, row, num_rows):
        tl.store(dest, original, mask)
        return
    state = tl.load(states + row).to(tl.int64)
    step = tl.load(local_positions + row)
    proposal = tl.load(tokens + row + 1)
    temp = tl.load(temperatures + state).to(tl.float32)
    cache_row = draft_logits_row(state, row_mapping)
    if (temp == 0.0) | (proposal < 0) | (cache_row < 0):
        tl.store(dest, original, mask)
        return

    raw = (
        tl.load(
            draft + cache_row * draft_stride0 + step * draft_stride1 + offsets,
            mask,
            other=-float("inf"),
        ).to(tl.float32)
        / temp
    )
    log_p = _log_softmax(original)
    log_q = _log_softmax(raw)
    p, q = tl.exp(log_p), tl.exp(log_q)
    lower, upper, feasible, status, _ = solve_row(
        p, q, log_p, log_q, mask, BUDGET, 3, 3
    )
    log_r = tl.minimum(tl.maximum(log_q, log_p + tl.log(lower)), log_p + tl.log(upper))
    result = tl.where(feasible, raw, tl.where(status == 1, log_r, original))
    tl.store(dest, result, mask)


def project_logits(
    target, cache, tokens, states, local_positions, temperatures, budget
):
    draft = cache.values
    rows, vocab = target.shape
    projected = torch.empty((rows, vocab), device=target.device, dtype=torch.float32)
    if rows:
        fused_projection_kernel[(rows,)](
            projected,
            target,
            target.stride(0),
            draft,
            draft.stride(0),
            draft.stride(1),
            cache.row_mapping,
            tokens,
            states,
            local_positions,
            temperatures,
            rows,
            vocab,
            BUDGET=budget,
            BLOCK_SIZE=triton.next_power_of_2(vocab),
            num_warps=8,
        )
    return projected
