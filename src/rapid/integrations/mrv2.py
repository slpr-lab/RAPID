# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The plugin's fixed 3+3 fused MRV2 projection kernel and probability loader.

Adapted from vLLM 0.24.0 (https://github.com/vllm-project/vllm).
Changed: load MRV2 probabilities using vLLM's log-sum-exp helper and fuse
RAPID's projection into the probability-loading kernel.
"""

import triton
import triton.language as tl
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import _compute_global_lse

from .._triton import solve_row


@triton.jit
def _load_final_kl_probs(
    logit_idx,
    target_logits_ptr,
    target_logits_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    vocab_size,
    vocab_num_blocks,
    BLOCK_SIZE: tl.constexpr,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    draft_step = tl.load(expanded_local_pos_ptr + logit_idx)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < vocab_size
    target_lse = _compute_global_lse(
        target_local_max_ptr,
        target_local_max_stride,
        target_local_sumexp_ptr,
        target_local_sumexp_stride,
        logit_idx,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS,
    )
    draft_lse = _compute_global_lse(
        draft_local_max_ptr,
        draft_local_max_stride,
        draft_local_sumexp_ptr,
        draft_local_sumexp_stride,
        logit_idx,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS,
    )
    target_log_probs = (
        tl.load(
            target_logits_ptr + logit_idx * target_logits_stride + offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        - target_lse
    )
    draft_log_probs = (
        tl.load(
            draft_logits_ptr
            + req_state_idx * draft_logits_stride_0
            + draft_step * draft_logits_stride_1
            + offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        - draft_lse
    )
    target_probs = tl.where(mask, tl.exp(target_log_probs), 0.0)
    draft_probs = tl.where(mask, tl.exp(draft_log_probs), 0.0)
    return target_probs, draft_probs, target_log_probs, draft_log_probs, mask


@triton.jit
def fused_projection_kernel(
    lower_ptr,
    upper_ptr,
    feasible_ptr,
    valid_ptr,
    projected_kl_ptr,
    target_logits_ptr,
    target_logits_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    vocab_size,
    vocab_num_blocks,
    FINAL_KL_BUDGET: tl.constexpr,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    draft_step = tl.load(expanded_local_pos_ptr + row)
    state = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + state).to(tl.float32)
    if draft_step >= NUM_SPECULATIVE_STEPS or temp == 0.0 or FINAL_KL_BUDGET == 0.0:
        tl.store(lower_ptr + row, 1.0)
        tl.store(upper_ptr + row, 1.0)
        tl.store(feasible_ptr + row, 0)
        tl.store(valid_ptr + row, 0)
        tl.store(projected_kl_ptr + row, 0.0)
        return

    p, q, log_p, log_q, mask = _load_final_kl_probs(
        row,
        target_logits_ptr,
        target_logits_stride,
        target_local_max_ptr,
        target_local_max_stride,
        target_local_sumexp_ptr,
        target_local_sumexp_stride,
        draft_logits_ptr,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_local_max_ptr,
        draft_local_max_stride,
        draft_local_sumexp_ptr,
        draft_local_sumexp_stride,
        expanded_idx_mapping_ptr,
        expanded_local_pos_ptr,
        vocab_size,
        vocab_num_blocks,
        BLOCK_SIZE,
        PADDED_VOCAB_NUM_BLOCKS,
    )

    lower, upper, feasible, status, kl = solve_row(
        p,
        q,
        log_p,
        log_q,
        mask,
        FINAL_KL_BUDGET,
        3,
        3,
    )
    tl.store(lower_ptr + row, lower)
    tl.store(upper_ptr + row, upper)
    tl.store(feasible_ptr + row, feasible)
    tl.store(valid_ptr + row, status)
    tl.store(projected_kl_ptr + row, kl)
