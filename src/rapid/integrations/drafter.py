"""CosyVoice3 extensions to vLLM's standalone draft model."""

import torch
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import (
    StandaloneARSpeculator,
)

from ..cosyvoice.runtime import WINDOW, committed_history, draft_history, ras_logits


class SpeechSpeculator(StandaloneARSpeculator):
    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self._prompt_batch = None
        self.history = torch.full(
            (self.max_num_reqs, WINDOW), -1, dtype=torch.long, device=device
        )
        self.top_k = torch.full_like(self.idx_mapping, self.vocab_size)
        self.top_p = torch.ones_like(self.temperature)

    def draft_logits_spec(self, vllm_config):
        return torch.float32, 0.0

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        params = new_req_data.sampling_params
        self.top_k.fill_(params.top_k if params.top_k > 0 else self.vocab_size)
        self.top_p.fill_(params.top_p)

    def prepare_propose(self, input_batch, num_sampled, num_rejected, sampler):
        super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)
        self.history.copy_(committed_history(sampler.req_states))
        self._prompt_batch = input_batch if input_batch.has_prefill else None

    def load_draft_model(self, target_model, target_attn_layer_names):
        model = super().load_draft_model(target_model, target_attn_layer_names)
        model.register_forward_pre_hook(self._embed_draft, with_kwargs=True)
        return model

    def _embed_draft(self, model, args, kwargs):
        embeddings = model.embed_input_ids(kwargs["input_ids"])
        batch, self._prompt_batch = self._prompt_batch, None
        if batch is not None and self.model_state.prompt_embeds_state is not None:
            self.model_state.prompt_embeds_state.apply(
                batch, kwargs["positions"][:1], embeddings
            )
        return args, dict(kwargs, input_ids=None, inputs_embeds=embeddings)

    def compute_draft_logits(self, hidden_states, spec_step_idx):
        raw = super().compute_draft_logits(hidden_states, spec_step_idx).float()
        count = hidden_states.shape[0]
        history = draft_history(
            self.history[:count], self.draft_tokens[:count], self.current_draft_step
        )
        scale = self.temperature[:count, None].clamp_min(1e-5)
        processed = ras_logits(
            raw / scale, self.top_k[:count], self.top_p[:count], history
        )
        return processed * scale
