"""Export original CosyVoice3 and trained draft weights for the RAPID plugin."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from rapid.cosyvoice.runtime import ARCHITECTURE


def export(checkpoint, config_path, output, draft=False):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = state.get("model", state)
    prefix = "llm." if draft else "llm.model."
    weights = {
        key.removeprefix(prefix): value.to(torch.bfloat16).contiguous()
        for key, value in state.items()
        if key.startswith(prefix + "model.") and not key.endswith("embed_tokens.weight")
    }
    weights["model.embed_tokens.weight"] = (
        state["speech_embedding.weight"].to(torch.bfloat16).contiguous()
    )
    weights["lm_head.weight"] = (
        state["llm_decoder.weight"].to(torch.bfloat16).contiguous()
    )
    if "llm_decoder.bias" in state:
        weights["lm_head.bias"] = (
            state["llm_decoder.bias"].to(torch.bfloat16).contiguous()
        )
    layers = sorted(
        {int(key.split(".")[2]) for key in weights if key.startswith("model.layers.")}
    )
    if not layers or layers != list(range(len(layers))):
        raise ValueError("Expected contiguous decoder layer indices")
    config = json.loads(config_path.read_text())
    config.update(
        architectures=[ARCHITECTURE],
        vocab_size=weights["lm_head.weight"].shape[0],
        num_hidden_layers=len(layers),
        max_window_layers=len(layers),
        tie_word_embeddings=False,
        use_bias="lm_head.bias" in weights,
        dtype="bfloat16",
        torch_dtype="bfloat16",
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        use_sliding_window=False,
        sliding_window=None,
        layer_types=["full_attention"] * len(layers),
        rope_theta=1_000_000.0,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    )
    if weights["model.embed_tokens.weight"].shape != weights["lm_head.weight"].shape:
        raise ValueError("Speech embedding and head shapes differ")
    if weights["lm_head.weight"].shape != (6761, config["hidden_size"]):
        raise ValueError("Expected a CosyVoice3 speech checkpoint")
    output.mkdir(parents=True)
    save_file(weights, output / "model.safetensors")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Exported {len(layers)} layers -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument(
        "--draft-checkpoint", type=Path, help="CE/KD/Target-Trajectory KD .pt"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = args.model_dir / "CosyVoice-BlankEN" / "config.json"
    export(args.model_dir / "llm.pt", config, args.out / "target")
    if args.draft_checkpoint:
        export(args.draft_checkpoint, config, args.out / "draft", draft=True)


if __name__ == "__main__":
    main()
