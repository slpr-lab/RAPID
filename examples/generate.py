"""Generate with compatible causal-LM checkpoints through the vLLM plugin."""

import argparse
import json
import math
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt", help="Text prompt for the target tokenizer")
    prompts.add_argument("--prompt-token-ids", type=int, nargs="+")
    parser.add_argument("--delta", type=float, default=0.4)
    parser.add_argument("--gamma", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not math.isfinite(args.delta) or args.delta < 0:
        parser.error("--delta must be finite and non-negative")
    if args.gamma < 1 or args.max_tokens < 1:
        parser.error("--gamma and --max-tokens must be positive")
    os.environ["RAPID_DELTA"] = str(args.delta)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    from vllm import LLM, SamplingParams

    token_input = args.prompt_token_ids is not None
    engine = LLM(
        model=args.target,
        skip_tokenizer_init=token_input,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len,
        max_num_seqs=1,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        speculative_config={
            "model": args.draft,
            "method": "draft_model",
            "num_speculative_tokens": args.gamma,
        },
    )
    try:
        if not engine.llm_engine.vllm_config.use_v2_model_runner:
            raise RuntimeError("RAPID plugin was not loaded with MRV2")
        prompt = (
            {"prompt_token_ids": args.prompt_token_ids} if token_input else args.prompt
        )
        result = engine.generate(
            [prompt],
            SamplingParams(
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed,
                detokenize=not token_input,
            ),
            use_tqdm=False,
        )[0].outputs[0]
        print(json.dumps({"text": result.text, "token_ids": list(result.token_ids)}))
    finally:
        engine.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
