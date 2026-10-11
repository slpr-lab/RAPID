"""Text-conditioned target trajectories, compatible with the paper's KD sidecars."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from .inference import validate_export
from .runtime import SPEECH_TOKENS, STOP_IDS, sampling_config, sampling_params

# Keep the training tokenizer's special-token order, including endofsystem.
SPECIAL_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endofprompt|>",
    "[breath]",
    "<strong>",
    "</strong>",
    "[noise]",
    "[laughter]",
    "[cough]",
    "[clucking]",
    "[accent]",
    "[quick_breath]",
    "<laughter>",
    "</laughter>",
    "[hissing]",
    "[sigh]",
    "[vocalized-noise]",
    "[lipsmack]",
    "[mn]",
    "<|endofsystem|>",
]
SCHEMA = pa.schema([("utt", pa.string()), ("speech_token", pa.list_(pa.int32()))])
METADATA_KEY = b"rapid.target_trajectory"


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stable_seed(seed, shard, utt):
    key = json.dumps([seed, str(shard), utt]).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def input_shards(data_list, data_root):
    root = data_root.resolve()
    shards, seen = [], set()
    for line in data_list.read_text().splitlines():
        if not line.strip():
            continue
        path = Path(line.strip())
        path = (path if path.is_absolute() else root / path).resolve()
        relative = path.relative_to(root)
        if path in seen:
            raise ValueError(f"Duplicate input shard: {relative}")
        if not path.is_file():
            raise FileNotFoundError(path)
        seen.add(path)
        shards.append((path, relative))
    if not shards:
        raise ValueError("Empty data.list")
    return shards


def input_rows(path, max_rows=0):
    source = pq.ParquetFile(path)
    columns = source.schema_arrow.names
    if not {"utt", "text"}.issubset(columns):
        raise ValueError(f"{path}: required columns are utt and text")
    rows = source.read(columns=[c for c in ("utt", "text", "instruct") if c in columns])
    if max_rows:
        rows = rows.slice(0, max_rows)
    selected, seen = [], set()
    for row in rows.to_pylist():
        utt = row["utt"]
        if utt is None or not str(utt) or str(utt) in seen:
            raise ValueError(f"{path}: empty or duplicate utterance ID")
        seen.add(str(utt))
        text, instruct = row["text"] or "", row.get("instruct") or ""
        if not isinstance(text, str) or not isinstance(instruct, str):
            raise ValueError(f"{path}: text and instruct must be strings")
        if text.strip():
            selected.append(dict(utt=str(utt), text=text, instruct=instruct))
    return selected


def shard_recipe(recipe, relative, rows):
    encoded = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    return dict(
        recipe,
        shard=relative.as_posix(),
        input_sha256=hashlib.sha256(encoded).hexdigest(),
    )


def check_sidecar(path, recipe, rows):
    table = pq.read_table(path)
    saved = (table.schema.metadata or {}).get(METADATA_KEY)
    if saved is None or json.loads(saved) != recipe:
        raise ValueError(
            f"{path}: resume configuration/input mismatch; use a new --out"
        )
    if table.column_names != SCHEMA.names or table["utt"].to_pylist() != [
        row["utt"] for row in rows
    ]:
        raise ValueError(f"{path}: incomplete or incompatible sidecar")
    for tokens in table["speech_token"].to_pylist():
        if (
            not tokens
            or len(tokens) > recipe["max_tokens"]
            or any(
                not isinstance(token, int) or not 0 <= token < SPEECH_TOKENS
                for token in tokens
            )
        ):
            raise ValueError(f"{path}: invalid speech tokens")


def write_sidecar(path, rows, recipe):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=SCHEMA).replace_schema_metadata(
        {METADATA_KEY: json.dumps(recipe, sort_keys=True).encode()}
    )
    # A killed process must not leave a partial parquet that resume would skip.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        pq.write_table(table, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prompt_embeddings(tokenizer, row, text_weight, sos, task):
    text = tokenizer.encode(row["text"], add_special_tokens=False)
    if not text:
        raise ValueError(f"{row['utt']}: text encodes to no tokens")
    instruction = tokenizer.encode(row["instruct"], add_special_tokens=False)
    ids = torch.tensor(instruction + text, dtype=torch.long, device=text_weight.device)
    return torch.cat((sos[None], F.embedding(ids, text_weight), task[None])).to(
        torch.bfloat16
    )


class TargetGenerator:
    def __init__(self, args, tokenizer):
        from vllm import EngineArgs, LLMEngine

        if not torch.cuda.is_available():
            raise RuntimeError("Target trajectory generation requires CUDA")
        self.tokenizer, self.args = tokenizer, args
        state = torch.load(
            args.model_dir / "llm.pt", map_location="cpu", weights_only=True, mmap=True
        )
        self.text_weight = state["llm.model.model.embed_tokens.weight"].cuda()
        self.sos = state["speech_embedding.weight"][STOP_IDS[0]].cuda()
        self.task = state["speech_embedding.weight"][STOP_IDS[2]].cuda()
        self.engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=str(args.target.resolve()),
                skip_tokenizer_init=True,
                enable_prompt_embeds=True,
                dtype="bfloat16",
                speculative_config=None,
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
        config = self.engine.vllm_config
        if not config.use_v2_model_runner or config.speculative_config is not None:
            self.close()
            raise RuntimeError("Trajectories must use the target alone on MRV2")

    @torch.inference_mode()
    def generate(self, row, seed):
        prompt = prompt_embeddings(
            self.tokenizer, row, self.text_weight, self.sos, self.task
        )
        if len(prompt) + self.args.max_tokens > self.args.max_model_len:
            raise ValueError(f"{row['utt']}: increase --max-model-len")
        self.engine.add_request(
            row["utt"],
            {"prompt_embeds": prompt.cpu()},
            sampling_params(
                min_tokens=2,
                max_tokens=self.args.max_tokens,
                seed=seed,
            ),
        )
        speech = None
        while self.engine.has_unfinished_requests():
            for result in self.engine.step():
                if result.finished:
                    speech = [
                        int(token)
                        for token in result.outputs[0].token_ids
                        if 0 <= token < SPEECH_TOKENS
                    ]
        if not speech:
            raise RuntimeError(f"{row['utt']}: target generated no speech tokens")
        return speech

    def close(self):
        self.engine.engine_core.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--data-list", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-shards", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_tokens < 2 or args.max_rows < 0 or args.limit_shards < 0:
        parser.error("Invalid token/row/shard limits")
    if args.out.resolve() == args.data_root.resolve():
        parser.error("--out must be separate from the input data root")
    config = validate_export(args.target)
    shards = input_shards(args.data_list, args.data_root)
    if args.limit_shards:
        shards = shards[: args.limit_shards]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "CosyVoice-BlankEN")
    tokenizer.add_special_tokens(
        {
            "eos_token": "<|endoftext|>",
            "pad_token": "<|endoftext|>",
            "additional_special_tokens": SPECIAL_TOKENS,
        }
    )
    print("Checking checkpoint fingerprints for resumable generation...", flush=True)
    recipe = dict(
        format_version=1,
        target_config_sha256=fingerprint(args.target / "config.json"),
        target_weights_sha256=fingerprint(args.target / "model.safetensors"),
        prompt_checkpoint_sha256=fingerprint(args.model_dir / "llm.pt"),
        tokenizer_sha256=hashlib.sha256(
            json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()
        ).hexdigest(),
        seed=args.seed,
        max_tokens=args.max_tokens,
        **sampling_config(),
        min_tokens=2,
        rope_theta=config["rope_theta"],
        dtype="bfloat16",
    )
    os.environ["RAPID_DELTA"] = "0"
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    generator = None
    try:
        for path, relative in shards:
            rows = input_rows(path, args.max_rows)
            current = shard_recipe(recipe, relative, rows)
            destination = args.out / (relative.as_posix() + ".ytok.parquet")
            if destination.exists():
                if not args.resume:
                    raise FileExistsError(f"{destination}: use --resume or a new --out")
                check_sidecar(destination, current, rows)
                print(f"Resume: {relative} ({len(rows)} utterances)", flush=True)
                continue
            results = []
            for row in rows:
                if generator is None:
                    generator = TargetGenerator(args, tokenizer)
                speech = generator.generate(
                    row, stable_seed(args.seed, relative, row["utt"])
                )
                results.append(dict(utt=row["utt"], speech_token=speech))
            write_sidecar(destination, results, current)
            print(f"Wrote {relative}: {len(results)} trajectories", flush=True)
    finally:
        if generator is not None:
            generator.close()


if __name__ == "__main__":
    main()
