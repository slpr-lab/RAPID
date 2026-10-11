# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen2 speech decoder with mixed text/speech prompt embeddings.

Adapted from vLLM 0.24.0 Qwen2ForCausalLM (https://github.com/vllm-project/vllm).
Changed: request-local prompt buffer and optional biased speech head.
Only serial, single-GPU inference is supported.
"""

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
from vllm.model_executor.models.utils import maybe_prefix


class RapidCosyVoice3ForCausalLM(Qwen2ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("CosyVoice3 inference requires one GPU")
        if vllm_config.scheduler_config.max_num_seqs != 1:
            raise ValueError("CosyVoice3 prompt conditioning requires max_num_seqs=1")
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Disable prefix caching for CosyVoice3 mixed embeddings")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if getattr(self.config, "use_bias", False):
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                bias=True,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        self.register_buffer(
            "rapid_prompt",
            torch.zeros(
                vllm_config.model_config.max_model_len,
                self.config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            ),
            persistent=False,
        )
        self.register_buffer(
            "rapid_prompt_length", torch.zeros((), dtype=torch.long), persistent=False
        )

    @torch.inference_mode()
    def set_rapid_prompt(self, embeddings):
        length, width = embeddings.shape
        if (
            width != self.config.hidden_size
            or not 0 < length < self.rapid_prompt.shape[0]
        ):
            raise ValueError("Invalid CosyVoice3 prompt shape")
        self.rapid_prompt[:length].copy_(embeddings)
        self.rapid_prompt_length.fill_(length)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        if inputs_embeds is None:
            speech = self.embed_input_ids(input_ids)
            prompt = self.rapid_prompt[
                positions.clamp(0, self.rapid_prompt.shape[0] - 1)
            ]
            inputs_embeds = torch.where(
                (positions < self.rapid_prompt_length)[:, None], prompt, speech
            )
        return self.model(None, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states, self.lm_head.bias)
