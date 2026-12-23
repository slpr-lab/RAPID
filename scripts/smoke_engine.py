"""Offline vLLM plugin smoke test with randomly initialized checkpoints."""

import argparse
import json
import os
import tempfile
from importlib.metadata import entry_points
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM


def watch_prompts(worker):
    from rapid.cosyvoice.model import SpeechSampler
    from rapid.integrations.drafter import SpeechSpeculator

    runner = worker.model_runner
    assert isinstance(runner.sampler, SpeechSampler)
    assert runner.model_state.prompt_embeds_state is not None
    runner.observed_prompts = {}
    models = {"target": runner.get_model()}
    if runner.speculator is not None:
        assert isinstance(runner.speculator, SpeechSpeculator)
        models["draft"] = runner.speculator.model

    def record(name):
        def observe(model, args, kwargs):
            embeddings = kwargs.get("inputs_embeds")
            if embeddings is not None and name not in runner.observed_prompts:
                runner.observed_prompts[name] = embeddings.detach().clone()

        return observe

    for name, model in models.items():
        model.register_forward_pre_hook(record(name), with_kwargs=True)


def check_prompts(worker, expected):
    runner = worker.model_runner
    observed = runner.observed_prompts
    assert "target" in observed
    if runner.speculator is not None:
        assert "draft" in observed
    for value in observed.values():
        torch.testing.assert_close(value[: len(expected)].cpu(), expected)
    observed.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--speech", action="store_true", help="Exercise native prompt_embeds and RAS"
    )
    parser.add_argument("--target-only", action="store_true")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.target_only and not args.speech:
        parser.error("--target-only requires --speech")
    assert any(p.name == "rapid" for p in entry_points(group="vllm.general_plugins")), (
        "Install the plugin first with uv sync"
    )
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("RAPID_DELTA", "0.4")
    if args.speech:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams

    from rapid.cosyvoice.runtime import speech_engine_options

    with tempfile.TemporaryDirectory(prefix="rapid-smoke-") as directory:
        root = Path(directory)
        torch.manual_seed(31)
        for name, layers, width in (
            ("target", 2, 64),
            ("draft", 1, 64 if args.speech else 32),
        ):
            config = Qwen2Config(
                vocab_size=64,
                hidden_size=width,
                intermediate_size=width * 2,
                num_hidden_layers=layers,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=128,
                bos_token_id=1,
                eos_token_id=2,
                tie_word_embeddings=False,
            )
            Qwen2ForCausalLM(config).save_pretrained(root / name)
            if args.speech:
                path = root / name / "config.json"
                saved = json.loads(path.read_text())
                saved["architectures"] = ["RapidCosyVoice3ForCausalLM"]
                path.write_text(json.dumps(saved))

        engine = LLM(
            model=str(root / "target"),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            gpu_memory_utilization=0.15,
            enforce_eager=args.eager,
            speculative_config=None
            if args.target_only
            else {
                "model": str(root / "draft"),
                "method": "draft_model",
                "num_speculative_tokens": 3,
            },
            **(
                speech_engine_options(64)
                if args.speech
                else dict(
                    max_model_len=64,
                    max_num_batched_tokens=64,
                    max_num_seqs=2,
                    enable_prefix_caching=False,
                    compilation_config=dict(
                        prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8],
                        decode_cudagraph_capture_request_sizes=[1, 2],
                    ),
                )
            ),
        )
        config = engine.llm_engine.vllm_config
        if not args.target_only:
            assert config.speculative_config.draft_sample_method == "probabilistic"
        params = SamplingParams(
            temperature=0.8,
            top_k=25,
            top_p=0.8,
            seed=71,
            max_tokens=12,
            ignore_eos=True,
            detokenize=False,
        )
        if args.speech:
            engine.llm_engine.collective_rpc(watch_prompts)
            outputs = []
            for length in (4, 4, 2):
                prompt = torch.randn(length, 64, dtype=torch.bfloat16)
                outputs.extend(
                    engine.generate([{"prompt_embeds": prompt}], params, use_tqdm=False)
                )
                engine.llm_engine.collective_rpc(check_prompts, args=(prompt,))
        else:
            outputs = engine.generate(
                [{"prompt_token_ids": [1, 7, 11]}, {"prompt_token_ids": [1, 9, 4, 6]}],
                params,
                use_tqdm=False,
            )
        assert len(outputs) == (3 if args.speech else 2)
        assert all(len(result.outputs[0].token_ids) == 12 for result in outputs)
        from vllm.v1.worker.gpu.spec_decode import rejection_sampler

        from rapid.integrations import verifier

        assert rejection_sampler.rejection_sample is verifier.rejection_sample
        print(
            f"PASS: automatic plugin, {len(outputs)} x 12 tokens, speech={args.speech}, target_only={args.target_only}"
        )
        engine.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
