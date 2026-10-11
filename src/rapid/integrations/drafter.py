# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plain causal-LM draft support for vLLM 0.24.0's MRV2 execution loop.

Adapted from vLLM 0.24.0 (https://github.com/vllm-project/vllm).
Changed: load a plain causal LM without target hidden states.
"""

from copy import copy

import torch
from vllm.compilation.backends import set_model_tag
from vllm.config import replace
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    DecodeSpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)


def _decode_graph_config(config, num_speculative_steps):
    # Target capture sizes count gamma+1 tokens/request; draft decode needs one.
    # Do not mutate the shared target/prefill compilation config.
    sizes = config.compilation_config.cudagraph_capture_sizes or []
    width = num_speculative_steps + 1
    decode_sizes = sorted(
        {
            size // width
            for size in sizes
            if size % width == 0
            and 1 <= size // width <= config.scheduler_config.max_num_seqs
        }
    )
    if not decode_sizes:
        return None
    result = copy(config)
    result.compilation_config = copy(config.compilation_config)
    result.compilation_config.cudagraph_capture_sizes = decode_sizes
    result.compilation_config.max_cudagraph_capture_size = decode_sizes[-1]
    return result


class PlainDraftModelSpeculator(AutoRegressiveSpeculator):
    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self.speech_sampler = None
        self.speech_history = torch.full(
            (self.max_num_reqs, 10), -1, dtype=torch.long, device=device
        )

    @property
    def model_returns_tuple(self):
        return False

    def init_cudagraph_manager(self, cudagraph_mode):
        super().init_cudagraph_manager(cudagraph_mode)
        mode = self.decode_cudagraph_manager.cudagraph_mode
        if self.num_speculative_steps <= 1 or mode == CUDAGraphMode.NONE:
            return
        config = _decode_graph_config(self.vllm_config, self.num_speculative_steps)
        if config is None:
            return
        self.decode_cudagraph_manager = DecodeSpeculatorCudaGraphManager(
            config, self.device, mode, decode_query_len=1
        )
        init_logger("vllm.rapid").info(
            "RAPID draft decode CUDA graph sizes: %s",
            config.compilation_config.cudagraph_capture_sizes,
        )

    def load_draft_model(self, target_model, target_attn_layer_names):
        del target_model, target_attn_layer_names
        spec = self.speculative_config
        base = self.vllm_config
        if spec.moe_backend is not None:
            base = replace(
                base,
                kernel_config=replace(base.kernel_config, moe_backend=spec.moe_backend),
            )
        draft_config = replace(
            base,
            model_config=spec.draft_model_config,
            parallel_config=replace(
                spec.draft_parallel_config, rank=base.parallel_config.rank
            ),
            quant_config=None,
            attention_config=replace(
                base.attention_config, backend=spec.attention_backend
            ),
        )
        with set_model_tag("draft_model"):
            return get_model(
                vllm_config=draft_config,
                model_config=spec.draft_model_config,
                prefix="draft_model",
                load_config=spec.draft_load_config,
            )

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        num_tokens_across_dp=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
    ):
        # A plain LM never consumes target hidden states (sizes may differ).
        # The base loop still copies this buffer, so pass its own correctly sized view.
        del last_hidden_states, aux_hidden_states
        if self.speech_sampler is not None:
            from ..cosyvoice.runtime import committed_history

            self.speech_history[: input_batch.num_reqs].copy_(
                committed_history(
                    self.speech_sampler.req_states, input_batch.idx_mapping
                )
            )
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            self.hidden_states[: input_batch.num_tokens_after_padding],
            None,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            num_tokens_across_dp=num_tokens_across_dp,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
        )

    def sample_draft(
        self,
        hidden_states,
        positions,
        idx_mapping,
        temperature,
        seeds,
        draft_step,
        draft_logits,
    ):
        if self.speech_sampler is None:
            return super().sample_draft(
                hidden_states,
                positions,
                idx_mapping,
                temperature,
                seeds,
                draft_step,
                draft_logits,
            )
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

        from ..cosyvoice.runtime import draft_history, ras_logits

        count = hidden_states.shape[0]
        history = draft_history(
            self.speech_history[:count], self.draft_tokens[:count], draft_step
        )
        raw = self.model.compute_logits(hidden_states).float()
        raw = raw / temperature[idx_mapping, None].clamp_min(1e-5)
        states = self.speech_sampler.sampling_states
        processed = ras_logits(
            raw, states.top_k.gpu[idx_mapping], states.top_p.gpu[idx_mapping], history
        )
        return gumbel_sample(
            processed,
            idx_mapping,
            temperature,
            seeds,
            positions + 1,
            apply_temperature=False,
            output_processed_logits=draft_logits,
            output_processed_logits_col=draft_step,
            use_fp64=self.use_fp64_gumbel,
        )

    @torch.inference_mode()
    def _run_model(
        self,
        num_tokens,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        mm_inputs=None,
    ):
        if self.supports_mm_inputs or mm_inputs is not None:
            raise ValueError("RAPID plain drafter does not support multimodal inputs")
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
        ):
            inputs = dict(
                input_ids=self.input_buffers.input_ids[:num_tokens],
                positions=self.input_buffers.positions[:num_tokens],
                inputs_embeds=None,
            )
            if cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
                hidden = self.prefill_cudagraph_manager.run_pw_graph(self.model, inputs)
            else:
                hidden = self.model(**inputs)
        return hidden, hidden
