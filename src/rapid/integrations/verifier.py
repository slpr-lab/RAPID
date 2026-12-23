"""Apply the RAPID projection before vLLM's native rejection sampler."""

import torch
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    rejection_sample as native_rejection_sample,
)

from ..config import read_budget
from .mrv2 import project_logits

BUDGET = read_budget()


def rejection_sample(
    target_logits: torch.Tensor,
    draft_logits_cache: DraftLogitsCache | None,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    synthetic_conditional_rates: torch.Tensor | None = None,
    use_fp64: bool = False,
    use_block_verification: bool = False,
    contexts: torch.Tensor | None = None,
    watermarking: torch.Tensor | None = None,
    watermarking_skip_mask: torch.Tensor | None = None,
    watermark_key: int | None = None,
    fly_window_size: int = 0,
    fly_entropy_threshold: float = 0.3,
    fly_entropy_top_k: int = 3,
    skip_masked_vocab_blocks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        synthetic_conditional_rates is not None
        or use_block_verification
        or fly_window_size
    ):
        raise ValueError(
            "RAPID requires standard verification without synthetic acceptance"
        )
    if draft_logits_cache is None:
        raise ValueError("RAPID requires draft_sample_method='probabilistic'")
    draft = draft_logits_cache.values
    if target_logits.device.type != "cuda" or draft.device != target_logits.device:
        raise ValueError(
            "RAPID requires target and draft logits on the same CUDA device"
        )
    if target_logits.ndim != 2 or draft.ndim != 3:
        raise ValueError("RAPID expects target [N,V] and draft [states,G,V] logits")
    if not 0 < target_logits.shape[-1] <= 8192:
        raise ValueError("RAPID fused Triton supports vocabulary sizes 1..8192")
    if draft.shape[1:] != (num_speculative_steps, target_logits.shape[-1]):
        raise ValueError("RAPID draft vocabulary/step count does not match target")
    if target_logits.stride(-1) != 1 or draft.stride(-1) != 1:
        raise ValueError("RAPID requires contiguous vocabulary dimensions")

    if BUDGET > 0:
        target_logits = project_logits(
            target_logits,
            draft_logits_cache,
            draft_sampled,
            expanded_idx_mapping,
            expanded_local_pos,
            temperature,
            BUDGET,
        )
    return native_rejection_sample(
        target_logits,
        draft_logits_cache,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seed,
        num_speculative_steps,
        use_fp64=use_fp64,
        contexts=contexts,
        watermarking=watermarking,
        watermarking_skip_mask=watermarking_skip_mask,
        watermark_key=watermark_key,
        skip_masked_vocab_blocks=skip_masked_vocab_blocks,
    )
