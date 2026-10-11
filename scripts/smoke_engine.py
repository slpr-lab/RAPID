"""Offline MRV2 plugin smoke test. Random weights, not a quality benchmark."""

import argparse
import json
import os
import tempfile
from importlib.metadata import entry_points
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM


def assert_prompt_in_both_models(worker, expected):
    runner = worker.model_runner
    assert runner.sampler.rapid_speech
    assert runner.speculator.speech_sampler is runner.sampler
    for model in (runner.get_model(), runner.speculator.model):
        assert int(model.rapid_prompt_length) == len(expected)
        torch.testing.assert_close(model.rapid_prompt[: len(expected)].cpu(), expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--speech", action="store_true", help="Exercise native prompt_embeds and RAS"
    )
    args = parser.parse_args()
    assert any(p.name == "rapid" for p in entry_points(group="vllm.general_plugins")), (
        "Install the plugin first with uv sync"
    )
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("RAPID_DELTA", "0.4")
    if args.speech:
        # Inspect both workers without enabling pickle-based RPC serialization.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams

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
            max_model_len=64,
            max_num_seqs=1 if args.speech else 2,
            enable_prompt_embeds=args.speech,
            enable_prefix_caching=False,
            max_num_batched_tokens=64,
            gpu_memory_utilization=0.15,
            speculative_config={
                "model": str(root / "draft"),
                "method": "draft_model",
                "num_speculative_tokens": 3,
            },
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8]},
        )
        config = engine.llm_engine.vllm_config
        assert config.use_v2_model_runner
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
            outputs = []
            for length in (4, 4, 2):
                prompt = torch.randn(length, 64, dtype=torch.bfloat16)
                outputs.extend(
                    engine.generate([{"prompt_embeds": prompt}], params, use_tqdm=False)
                )
                engine.llm_engine.collective_rpc(
                    assert_prompt_in_both_models, args=(prompt,)
                )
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
            f"PASS: automatic plugin, MRV2, {len(outputs)} x 12 tokens, speech={args.speech}"
        )
        engine.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
