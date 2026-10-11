"""Shared implementation for the CosyVoice3 and Seed-TTS command-line examples."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from .runtime import (
    ARCHITECTURE,
    PROMPT_PREFIX,
    SPEECH_TOKENS,
    sampling_config,
    sampling_params,
)


def load_meta(path, limit=0, start=0):
    path = Path(path).resolve()
    items, seen = [], set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) != 4:
            raise ValueError(
                f"{path.name}:{number}: expected utt|prompt_text|prompt_wav|text"
            )
        utt, prompt_text, prompt_wav, text = fields
        if not utt or Path(utt).name != utt or utt in {".", ".."} or utt in seen:
            raise ValueError(f"Invalid or duplicate utterance ID at line {number}")
        seen.add(utt)
        wav = Path(prompt_wav)
        if not wav.is_absolute():
            wav = path.parent / wav
        items.append(
            dict(utt=utt, prompt_text=prompt_text, prompt_wav=str(wav), text=text)
        )
    if start < 0 or limit < 0:
        raise ValueError("start and limit must be non-negative")
    items = items[start : start + limit if limit else None]
    if not items:
        raise ValueError("No utterances selected")
    for item in items:
        if not Path(item["prompt_wav"]).is_file():
            raise FileNotFoundError(item["prompt_wav"])
    return items


def add_arguments(parser):
    parser.add_argument(
        "--cosyvoice-root", type=Path, default=Path("third_party/CosyVoice")
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--target", type=Path, required=True, help="Exported speech target"
    )
    parser.add_argument("--draft", type=Path, help="Omit for target-only inference")
    parser.add_argument(
        "--delta", type=float, default=0.4, help="RAPID budget; 0 is strict SD"
    )
    parser.add_argument("--gamma", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--out", type=Path, required=True)


def validate_export(path):
    config = json.loads((path / "config.json").read_text())
    if config.get("architectures") != [ARCHITECTURE]:
        raise ValueError(f"Export {path} with scripts/export_cosyvoice3.py first")
    if config["vocab_size"] != 6761:
        raise ValueError("Expected the CosyVoice3 speech vocabulary (6761 entries)")
    return config


class SpeechRunner:
    def __init__(self, args):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CosyVoice3 RAPID inference requires CUDA")
        if args.gamma < 1 or args.max_model_len < 16:
            raise ValueError("Invalid gamma or context length")
        root = args.cosyvoice_root.resolve()
        for subdir in (root, root / "third_party" / "Matcha-TTS"):
            if not subdir.is_dir():
                raise FileNotFoundError(f"Missing CosyVoice dependency: {subdir}")
            sys.path.insert(0, str(subdir))
        target = validate_export(args.target)
        if args.draft:
            draft = validate_export(args.draft)
            if target["hidden_size"] != draft["hidden_size"]:
                raise ValueError(
                    "CosyVoice3 target and draft must share prompt embedding width"
                )
        os.environ["RAPID_DELTA"] = str(args.delta)
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
        from ..plugin import register

        register()
        from cosyvoice.cli.cosyvoice import CosyVoice3
        from vllm import EngineArgs, LLMEngine

        self.args = args
        self.cosy = CosyVoice3(str(args.model_dir.resolve()))
        # Only these two embedding tables are needed after prompt construction.
        # The decoder itself is loaded by vLLM, not retained twice on the GPU.
        lm = self.cosy.model.llm
        self.text_embedding = lm.llm.model.model.embed_tokens
        self.speech_embedding = lm.speech_embedding
        self.sos, self.task = lm.sos, lm.task_id
        del self.cosy.model.llm
        del lm
        torch.cuda.empty_cache()
        spec = (
            None
            if not args.draft
            else {
                "model": str(args.draft.resolve()),
                "method": "draft_model",
                "num_speculative_tokens": args.gamma,
            }
        )
        self.engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=str(args.target.resolve()),
                skip_tokenizer_init=True,
                enable_prompt_embeds=True,
                dtype="bfloat16",
                speculative_config=spec,
                max_num_seqs=1,
                max_model_len=args.max_model_len,
                max_num_batched_tokens=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enable_prefix_caching=False,
                enable_chunked_prefill=False,
                async_scheduling=False,
                disable_log_stats=True,
                compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8]},
            )
        )
        if not self.engine.vllm_config.use_v2_model_runner:
            raise RuntimeError("CosyVoice3 must run with MRV2")

    def _prompt(self, item):
        import torch

        frontend = self.cosy.frontend
        prompt_text = PROMPT_PREFIX + frontend.text_normalize(
            item["prompt_text"], split=False, text_frontend=True
        )
        text = frontend.text_normalize(item["text"], split=False, text_frontend=True)
        inputs = frontend.frontend_zero_shot(
            text, prompt_text, item["prompt_wav"], self.cosy.sample_rate, ""
        )
        device = self.speech_embedding.weight.device
        text_ids = torch.cat((inputs["prompt_text"], inputs["text"]), dim=1).to(device)
        prompt = torch.cat(
            (
                self.speech_embedding.weight[self.sos].view(1, 1, -1),
                self.text_embedding(text_ids),
                self.speech_embedding.weight[self.task].view(1, 1, -1),
                self.speech_embedding(inputs["llm_prompt_speech_token"].to(device)),
            ),
            dim=1,
        )
        return (
            inputs,
            prompt.squeeze(0).to(torch.bfloat16),
            int(inputs["text_len"].item()),
        )

    def infer(self, item, seed):
        import numpy as np
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            start = time.perf_counter()
            inputs, prompt, text_length = self._prompt(item)
            minimum, maximum = max(2, 2 * text_length), max(8, 20 * text_length)
            if prompt.shape[0] + maximum + self.args.gamma > self.args.max_model_len:
                raise ValueError(
                    f"{item['utt']}: increase --max-model-len for this prompt"
                )
            torch.cuda.synchronize()
            frontend_s = time.perf_counter() - start
            # LLM time includes sampling setup, prompt transfer/submission and
            # the generation loop; frontend and flow/HiFT are timed separately.
            generation_start = time.perf_counter()
            params = sampling_params(
                seed=seed,
                min_tokens=minimum,
                max_tokens=maximum,
            )
            self.engine.add_request(
                item["utt"], {"prompt_embeds": prompt.cpu()}, params
            )
            tokens, counts, finish_reason = [], [], None
            while self.engine.has_unfinished_requests():
                for result in self.engine.step():
                    if result.request_id != item["utt"]:
                        continue
                    output = result.outputs[0]
                    current = list(output.token_ids)
                    if len(current) > len(tokens):
                        counts.append(len(current) - len(tokens))
                    tokens = current
                    finish_reason = output.finish_reason
            torch.cuda.synchronize()
            generation_s = time.perf_counter() - generation_start
            speech = [token for token in tokens if 0 <= token < SPEECH_TOKENS]
            if not speech:
                raise RuntimeError(f"{item['utt']}: generated no speech tokens")
            synth_start = time.perf_counter()
            device = self.speech_embedding.weight.device
            tok = torch.tensor([speech], dtype=torch.int32, device=device)
            mel, _ = self.cosy.model.flow.inference(
                token=tok,
                token_len=torch.tensor([len(speech)], dtype=torch.int32, device=device),
                prompt_token=inputs["flow_prompt_speech_token"].to(device),
                prompt_token_len=inputs["flow_prompt_speech_token_len"].to(device),
                prompt_feat=inputs["prompt_speech_feat"].to(device),
                prompt_feat_len=inputs["prompt_speech_feat_len"].to(device),
                embedding=inputs["flow_embedding"].to(device),
                streaming=False,
                finalize=True,
            )
            wav, _ = self.cosy.model.hift.inference(speech_feat=mel, finalize=True)
            wav = wav.float().cpu()
            synth_s = time.perf_counter() - synth_start
        # RTF divides by this utterance's generated audio duration. E2E sums
        # frontend, LLM and flow/HiFT time (including waveform transfer to CPU).
        # Model loading and file writes are outside these intervals; run()
        # discards warmup results before aggregation.
        duration = wav.shape[-1] / self.cosy.sample_rate
        steps = len(counts)
        row = dict(
            item,
            seed=seed,
            token_ids=tokens,
            speech_tokens=len(speech),
            n_steps=steps,
            step_token_counts=counts,
            tokens_per_step=len(speech) / max(1, steps),
            vllm_generate_s=generation_s,
            frontend_s=frontend_s,
            synth_s=synth_s,
            audio_duration_s=duration,
            llm_rtf=generation_s / duration,
            e2e_rtf=(frontend_s + generation_s + synth_s) / duration,
            finish_reason=finish_reason,
        )
        return wav, row

    def close(self):
        self.engine.engine_core.shutdown()


def run(args, items, warmup=1, start_index=0):
    import soundfile as sf

    output = args.out.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "wavs").mkdir()
    runner = None
    rows = []
    error = None
    try:
        runner = SpeechRunner(args)
        for _ in range(warmup):
            runner.infer(dict(items[0], utt="rapid-warmup"), args.seed)
        for index, item in enumerate(items, start_index):
            wav, row = runner.infer(item, args.seed + index)
            path = output / "wavs" / f"{item['utt']}.wav"
            sf.write(
                path, wav.squeeze(0).numpy(), runner.cosy.sample_rate, subtype="PCM_16"
            )
            row["wav"] = str(path.relative_to(output))
            rows.append(row)
            print(
                f"[{len(rows)}/{len(items)}] {item['utt']}: "
                f"{row['tokens_per_step']:.3f} tok/step, LLM RTF={row['llm_rtf']:.4f}",
                flush=True,
            )
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        # One write at completion or a caught failure, never per utterance.
        try:
            aggregate = write_metrics(
                output, args, rows, len(items), warmup, start_index, error
            )
        finally:
            if runner is not None:
                runner.close()
    print(json.dumps(aggregate, indent=2))


def write_metrics(output, args, rows, requested, warmup, start_index, error):
    aggregate = {
        "tokens_per_step": (
            sum(row["tokens_per_step"] for row in rows) / len(rows) if rows else None
        ),
    }
    aggregate.update(
        utterances=len(rows),
        total_speech_tokens=sum(row["speech_tokens"] for row in rows),
        total_vllm_generate_s=sum(row["vllm_generate_s"] for row in rows),
        total_e2e_s=sum(
            row["frontend_s"] + row["vllm_generate_s"] + row["synth_s"]
            for row in rows
        ),
        total_audio_duration_s=sum(row["audio_duration_s"] for row in rows),
    )
    for metric, total in (
        ("llm_rtf", "total_vllm_generate_s"),
        ("e2e_rtf", "total_e2e_s"),
    ):
        aggregate[metric] = (
            aggregate[total] / aggregate["total_audio_duration_s"]
            if aggregate["total_audio_duration_s"] > 0
            else None
        )
    aggregate["llm_tokens_per_s"] = (
        aggregate["total_speech_tokens"] / aggregate["total_vllm_generate_s"]
        if aggregate["total_vllm_generate_s"] > 0
        else None
    )
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        batch_size=1,
        **sampling_config(),
        streaming=False,
        newton_steps=3,
        settling_steps=3,
        scalar_steps=0,
        warmup=warmup,
        start_index=start_index,
    )
    result = dict(
        status="complete" if error is None else "failed",
        requested_utterances=requested,
        config=config,
        aggregate=aggregate,
        utterances=rows,
    )
    if error is not None:
        result["error"] = error
    temporary = output / "metrics.json.tmp"
    try:
        temporary.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        temporary.replace(output / "metrics.json")
    finally:
        temporary.unlink(missing_ok=True)
    return aggregate


def seedtts_main():
    parser = argparse.ArgumentParser(
        description="CosyVoice3 + RAPID on Seed-TTS (batch 1)"
    )
    add_arguments(parser)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, default=0, help="0 processes the full manifest"
    )
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    run(args, load_meta(args.meta, args.limit, args.start), start_index=args.start)


def synthesize_main():
    parser = argparse.ArgumentParser(
        description="Zero-shot CosyVoice3 synthesis with RAPID"
    )
    add_arguments(parser)
    parser.add_argument("--prompt-wav", type=Path, required=True)
    parser.add_argument("--prompt-text", required=True)
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    if not args.prompt_wav.is_file():
        raise FileNotFoundError(args.prompt_wav)
    run(
        args,
        [
            dict(
                utt="sample",
                prompt_wav=str(args.prompt_wav.resolve()),
                prompt_text=args.prompt_text,
                text=args.text,
            )
        ],
        warmup=0,
    )
