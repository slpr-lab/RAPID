"""CosyVoice3 policies and single-request prompt conditioning for MRV2."""

from dataclasses import replace

import torch

WINDOW = 10
TAU = 0.1
ARCHITECTURE = "RapidCosyVoice3ForCausalLM"
SPEECH_TOKENS = 6561
STOP_IDS = [6561, 6562, 6563]
PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"
SAMPLING_DEFAULTS = dict(temperature=1.0, top_k=25, top_p=0.8)


def sampling_config():
    return dict(SAMPLING_DEFAULTS, ras_window=WINDOW, ras_tau=TAU)


def sampling_params(*, seed, min_tokens, max_tokens):
    from vllm import SamplingParams

    return SamplingParams(
        **SAMPLING_DEFAULTS,
        seed=seed,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        stop_token_ids=STOP_IDS,
        detokenize=False,
    )


def nucleus(logits, top_k, top_p):
    """CosyVoice uses full-softmax cumulative mass, not top-k renormalization."""
    values, indices = logits.sort(dim=-1, descending=True, stable=True)
    probabilities = values.softmax(dim=-1, dtype=torch.float32)
    before = probabilities.cumsum(dim=-1) - probabilities
    ranks = torch.arange(logits.shape[-1], device=logits.device)
    keep = (before < top_p[:, None]) & (ranks < top_k[:, None])
    keep[:, 0] = True
    return torch.empty_like(logits).scatter(
        1, indices, values.masked_fill(~keep, -torch.inf)
    )


def ras_logits(logits, top_k, top_p, history):
    """Marginalize the one-retry RAS rule used in the paper's inference code."""
    base = logits.softmax(dim=-1, dtype=torch.float32)
    first = nucleus(logits, top_k, top_p).softmax(dim=-1, dtype=torch.float32)
    vocab = logits.shape[-1]
    valid = (history >= 0) & (history < vocab)
    safe = history.clamp(0, vocab - 1)
    counts = torch.zeros_like(base).scatter_add(1, safe, valid.float())
    repeated = counts >= WINDOW * TAU
    retry = torch.where(repeated, first / (1 - base).clamp_min(1e-20), 0)
    marginal = base * (retry.sum(dim=-1, keepdim=True) - retry)
    marginal += first.masked_fill(repeated, 0)
    marginal = marginal.clamp_min(0)
    marginal /= marginal.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    # Keep the same numerical floor as the paper's MRV2 implementation.
    return marginal.clamp_min(1e-30).log()


def committed_history(states, rows):
    rows = rows.long()
    total = states.total_len.gpu[rows].long()
    prompt = states.prompt_len.gpu[rows].long()
    positions = total[:, None] - torch.arange(WINDOW, 0, -1, device=rows.device)
    history = states.all_token_ids.gpu[
        rows[:, None], positions.clamp(0, states.all_token_ids.gpu.shape[1] - 1)
    ].long()
    return torch.where(positions >= prompt[:, None], history, -1)


def target_history(states, rows, local_positions, input_ids):
    """Include only committed output and proposals preceding this target row."""
    rows, local = rows.long(), local_positions.long()
    total = states.total_len.gpu[rows].long()
    positions = (
        total[:, None]
        + local[:, None]
        - torch.arange(WINDOW, 0, -1, device=rows.device)
    )
    history = states.all_token_ids.gpu[
        rows[:, None], positions.clamp(0, states.all_token_ids.gpu.shape[1] - 1)
    ].long()
    start = torch.arange(rows.numel(), device=rows.device) - local
    draft_index = start[:, None] + 1 + (positions - total[:, None]).clamp_min(0)
    proposed = input_ids[draft_index.clamp(0, input_ids.numel() - 1)]
    history = torch.where(positions >= total[:, None], proposed, history)
    return torch.where(positions >= states.prompt_len.gpu[rows, None], history, -1)


def draft_history(base, proposals, step):
    combined = torch.cat((base, proposals), dim=1)
    indices = WINDOW + step.long() - torch.arange(WINDOW, 0, -1, device=base.device)
    return combined.gather(1, indices.expand(base.shape[0], -1))


def install():
    """Attach speech sampling only to explicitly exported CosyVoice3 models."""
    from vllm import ModelRegistry
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    ModelRegistry.register_model(
        ARCHITECTURE, "rapid.cosyvoice.model:RapidCosyVoice3ForCausalLM"
    )
    original_load = GPUModelRunner.load_model
    original_requests = GPUModelRunner.add_requests
    original_apply = Sampler.apply_sampling_params
    original_sample = Sampler.sample

    def load_model(self, *args, **kwargs):
        result = original_load(self, *args, **kwargs)
        if ARCHITECTURE in self.model_config.architectures:
            self.sampler.rapid_speech = True
            if self.speculator is not None:
                self.speculator.speech_sampler = self.sampler
        return result

    def add_requests(self, scheduler_output):
        if ARCHITECTURE not in self.model_config.architectures:
            return original_requests(self, scheduler_output)
        requests = []
        for request in scheduler_output.scheduled_new_reqs:
            embeddings = request.prompt_embeds
            models = [self.get_model()]
            if self.speculator is not None:
                models.append(self.speculator.model)
            if embeddings is None:
                for model in models:
                    model.rapid_prompt_length.zero_()
                requests.append(request)
                continue
            if request.prompt_is_token_ids is not None and any(
                request.prompt_is_token_ids
            ):
                raise ValueError("CosyVoice3 expects a dense prompt_embeds tensor")
            for model in models:
                model.set_rapid_prompt(embeddings)
            # Token IDs are only MRV2 bookkeeping; both decoders consume the
            # original embeddings at every prompt position, including draft prefill.
            requests.append(replace(request, prompt_token_ids=[0] * len(embeddings)))
        return original_requests(
            self, replace(scheduler_output, scheduled_new_reqs=requests)
        )

    def apply_params(
        self, logits, rows, rows_np, pos, input_ids, local, skip_top_k_top_p=False
    ):
        if not getattr(self, "rapid_speech", False):
            return original_apply(
                self, logits, rows, rows_np, pos, input_ids, local, skip_top_k_top_p
            )
        raw = original_apply(self, logits, rows, rows_np, pos, input_ids, local, True)
        history = target_history(self.req_states, rows, local, input_ids)
        return ras_logits(
            raw,
            self.sampling_states.top_k.gpu[rows],
            self.sampling_states.top_p.gpu[rows],
            history,
        )

    def sample(
        self, logits, rows, rows_np, pos, input_ids, local, return_logprobs=False
    ):
        if not getattr(self, "rapid_speech", False):
            return original_sample(
                self, logits, rows, rows_np, pos, input_ids, local, return_logprobs
            )
        processed = self.apply_sampling_params(
            logits, rows, rows_np, pos, input_ids, local
        )
        sampled = gumbel_sample(
            processed,
            rows,
            self.sampling_states.temperature.gpu,
            self.sampling_states.seeds.gpu,
            pos,
            apply_temperature=False,
            use_fp64=self.use_fp64_gumbel,
        )
        return sampled, processed

    GPUModelRunner.load_model = load_model
    GPUModelRunner.add_requests = add_requests
    Sampler.apply_sampling_params = apply_params
    Sampler.sample = sample
