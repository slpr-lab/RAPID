"""CosyVoice3 sampling policies and speech-token history."""

import torch

WINDOW = 10
TAU = 0.1
ARCHITECTURE = "RapidCosyVoice3ForCausalLM"
SPEECH_TOKENS = 6561
STOP_IDS = [6561, 6562, 6563]
PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"
SAMPLING_DEFAULTS = dict(temperature=1.0, top_k=25, top_p=0.8)


def speech_engine_options(max_model_len):
    """Shared batch-one settings for synthesis, trajectories and smoke tests."""
    return dict(
        enable_prompt_embeds=True,
        max_num_seqs=1,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        async_scheduling=False,
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY",
            prefill_cudagraph_capture_token_sizes=[],
            decode_cudagraph_capture_request_sizes=[1],
        ),
    )


def speech_engine(args, *, draft=None, gamma=3):
    from vllm import EngineArgs, LLMEngine

    spec = None
    if draft is not None:
        spec = dict(
            model=str(draft.resolve()),
            method="draft_model",
            draft_sample_method="probabilistic",
            num_speculative_tokens=gamma,
        )
    return LLMEngine.from_engine_args(
        EngineArgs(
            model=str(args.target.resolve()),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            speculative_config=spec,
            gpu_memory_utilization=args.gpu_memory_utilization,
            disable_log_stats=True,
            **speech_engine_options(args.max_model_len),
        )
    )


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
    return marginal.clamp_min(1e-30).log()


def committed_history(states):
    """Last WINDOW generated IDs for the single active CosyVoice3 request."""
    total = states.total_len.gpu.long()
    ids = states.all_token_ids.gpu
    positions = total[:, None] - torch.arange(WINDOW, 0, -1, device=ids.device)
    history = ids.gather(1, positions.clamp(0, ids.shape[1] - 1)).long()
    return torch.where(positions >= states.prompt_len.gpu[:, None], history, -1)


def target_history(states, input_ids):
    """Row j sees the committed prefix and the first j proposals."""
    base = committed_history(states)
    if input_ids.numel() == 1:
        return base
    return torch.cat((base[0], input_ids[1:])).unfold(0, WINDOW, 1)


def draft_history(base, proposals, step):
    combined = torch.cat((base, proposals), dim=1)
    indices = WINDOW + step.long() - torch.arange(WINDOW, 0, -1, device=base.device)
    return combined.gather(1, indices.expand(base.shape[0], -1))
