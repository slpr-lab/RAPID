# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified from vLLM.

"""CosyVoice3 speech head and sampling adapters for vLLM's Qwen2 attention."""

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM, use_qwen2_attention
from vllm.model_executor.models.utils import maybe_prefix
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.standalone_ar.config import (
    StandaloneARSpeculatorConfig,
)

from .runtime import ras_logits, target_history


class SpeechDraftConfig(StandaloneARSpeculatorConfig):
    prefer_dense_token_history = True
    speculator_class = "rapid.integrations.drafter.SpeechSpeculator"


class SpeechSampler(Sampler):
    """Keep vLLM's penalties, temperature, RNG and request bookkeeping."""

    def __init__(self, sampler, eager):
        vars(self).update(vars(sampler))
        self._ras_graphs = None if eager else {}

    def _ras(self, logits, top_k, top_p, history):
        if self._ras_graphs is None or torch.cuda.is_current_stream_capturing():
            return ras_logits(logits, top_k, top_p, history)
        key = logits.shape
        if key not in self._ras_graphs:
            inputs = tuple(x.clone() for x in (logits, top_k, top_p, history))
            self._ras_graphs[key] = torch.cuda.make_graphed_callables(
                ras_logits, inputs
            )
        return self._ras_graphs[key](logits, top_k, top_p, history)

    def apply_sampling_params(
        self,
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        input_ids,
        expanded_local_pos,
        seq_lens_upper_bound_np,
        skip_top_k_top_p=False,
    ):
        raw = super().apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            skip_top_k_top_p=True,
        )
        history = target_history(self.req_states, input_ids)
        return self._ras(
            raw.float(),
            self.sampling_states.top_k.gpu,
            self.sampling_states.top_p.gpu,
            history,
        )

    def _sample_random(
        self,
        processed_logits,
        expanded_idx_mapping,
        idx_mapping_np,
        pos,
        top_k,
        top_p,
        has_topp_only_rows,
        use_fused_sampler,
    ):
        return super()._sample_random(
            processed_logits,
            expanded_idx_mapping,
            idx_mapping_np,
            pos,
            None,
            None,
            False,
            False,
        )


class SpeechModelState(DefaultModelState):
    def custom_sampler(self, sampler):
        speech = SpeechSampler(sampler, self.model_config.enforce_eager)
        spec = self.vllm_config.speculative_config
        rejection = RejectionSampler(speech, spec, self.device) if spec else None
        return speech, rejection


class RapidCosyVoice3ForCausalLM(Qwen3ForCausalLM):
    speculator_config_class = SpeechDraftConfig

    @staticmethod
    def get_model_state_cls():
        return SpeechModelState

    def __init__(self, *, vllm_config, prefix=""):
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("CosyVoice3 inference requires one GPU")
        if vllm_config.scheduler_config.max_num_seqs != 1:
            raise ValueError("CosyVoice3 prompt conditioning requires max_num_seqs=1")
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Disable prefix caching for CosyVoice3 mixed embeddings")
        use_qwen2_attention(vllm_config.model_config.hf_config.get_text_config())
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if getattr(self.config, "use_bias", False):
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                bias=True,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states, self.lm_head.bias)
