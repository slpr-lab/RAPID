<div align="center">

# RAPID

**Relaxed Acceptance for KL-Bounded Speculative Decoding with Target-Trajectory Distillation in Text-to-Speech**

Seungbeom Kim · Junwon Moon · Hoseong Ahn · Yoonji Park · Kyuhong Shim<br>
[SLPR Lab](https://sites.google.com/view/slpr)

[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/slpr-lab/RAPID)
[![arXiv Paper](https://img.shields.io/badge/arXiv-Paper-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.36890)
[![SLPR Lab on GitHub](https://img.shields.io/badge/GitHub-SLPR%20Lab-24292F?style=flat-square&logo=github&logoColor=white)](https://github.com/slpr-lab)

</div>

RAPID is a vLLM plugin for speculative decoding. It relaxes the acceptance rule while bounding the KL divergence between the output and target distributions.

## Installation

Use Linux x86-64, Python 3.12, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with BF16 support (Ampere or newer).
Install a C/C++ compiler, CUDA 13.0 headers and a [compatible driver](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/).

```bash
git clone --recurse-submodules https://github.com/slpr-lab/RAPID.git
cd RAPID
uv sync --locked
```

The environment pins vLLM 0.35.0, PyTorch 2.14.0 and Triton 3.8.0. vLLM loads RAPID automatically. If you set `VLLM_PLUGINS`, include `rapid`.

<details>
<summary>pip installation and GPU smoke tests</summary>

For pip, replace `uv sync --locked` with the commands below and omit `uv run` in the examples.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the smoke tests with randomly initialized models.

```bash
uv run python scripts/smoke_engine.py
uv run python scripts/smoke_engine.py --speech
uv run python scripts/smoke_engine.py --speech --target-only
```

</details>

## Example: CosyVoice3

Install FFmpeg. If you cloned without submodules, run `git submodule update --init --recursive`. The pinned environment already includes the CosyVoice dependencies.

### Checkpoints

We trained three 56.9M-parameter drafters on [LibriTTS](https://www.openslr.org/60/). For TT-KD, we used speech tokens that CosyVoice3 generated from the transcripts.

| Drafter | Training objective | Training trajectory |
|---|---|---|
| [TT-KD](https://huggingface.co/slpr-lab/RAPID/tree/main/tt-kd) | KL divergence | Target-generated |
| [KD](https://huggingface.co/slpr-lab/RAPID/tree/main/kd) | KL divergence | Ground-truth |
| [CE](https://huggingface.co/slpr-lab/RAPID/tree/main/ce) | Cross-entropy | Ground-truth |

Export the [CosyVoice3 target](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) once and download all three drafters (325 MiB).

```bash
MODEL_DIR=checkpoints/Fun-CosyVoice3-0.5B-2512
uv run hf download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --local-dir "$MODEL_DIR"
uv run python scripts/export_cosyvoice3.py --model-dir "$MODEL_DIR" --out models/cosyvoice3
uv run hf download slpr-lab/RAPID --local-dir checkpoints/RAPID
```

### Speech synthesis

Use a reference recording of up to 30 seconds and its exact transcript.

```bash
uv run python examples/cosyvoice3_inference.py \
  --model-dir "$MODEL_DIR" --target models/cosyvoice3/target \
  --draft checkpoints/RAPID/tt-kd --delta 0.4 --gamma 3 \
  --prompt-wav reference.wav --prompt-text "We left the house before sunrise." \
  --text "The next train will arrive in five minutes." \
  --out outputs/example
```

The example writes `outputs/example/wavs/sample.wav` at 24 kHz. By default, the draft proposes three tokens per step (`--gamma 3`) with a KL budget of `0.4`. Use `--delta 0` for strict speculative decoding.

### Seed-TTS inference

Extract the [Seed-TTS test set](https://github.com/BytedanceSpeech/seed-tts-eval) under `data/seedtts_testset/`.
Each `meta.lst` row has the form `utterance_id|prompt_text|prompt_wav|text_to_synthesize`. Relative WAV paths start at the manifest directory.

```bash
uv run python examples/seedtts_inference.py \
  --model-dir "$MODEL_DIR" --target models/cosyvoice3/target \
  --draft checkpoints/RAPID/tt-kd --delta 0.4 --gamma 3 --seed 42 \
  --meta data/seedtts_testset/en/meta.lst --out outputs/seedtts-rapid
```

Add `--limit 10` for a short run. The script processes one utterance at a time and excludes one warmup request from timing.

<details>
<summary>LibriSpeech-PC</summary>

We use the same 1,127 utterance pairs from LibriSpeech test-clean as [F5-TTS](https://github.com/SWivid/F5-TTS/blob/main/data/librispeech_pc_test_clean_cross_sentence.lst).

```bash
mkdir -p data/librispeech
curl -fL https://openslr.trmal.net/resources/12/test-clean.tar.gz -o data/librispeech/test-clean.tar.gz
tar -xzf data/librispeech/test-clean.tar.gz -C data/librispeech
curl -fL https://raw.githubusercontent.com/SWivid/F5-TTS/main/data/librispeech_pc_test_clean_cross_sentence.lst \
  -o data/librispeech/pairs.lst
uv run python scripts/prepare_librispeech_pc.py \
  --manifest data/librispeech/pairs.lst --test-clean data/librispeech/LibriSpeech/test-clean \
  --out data/librispeech/meta.lst
```

Run the Seed-TTS command with `--meta data/librispeech/meta.lst --out outputs/librispeech-pc-rapid`.

</details>

### Timing

Each run saves `wavs/<utterance_id>.wav` and `metrics.json` in an empty `--out` directory. For the target-only baseline, repeat the run with the same inputs and seed, omit `--draft` and choose a new directory.

| Metric | Calculation from `aggregate` |
|---|---|
| LLM RTF (`llm_rtf`) | `total_vllm_generate_s / total_audio_duration_s` |
| End-to-end RTF (`e2e_rtf`) | `total_e2e_s / total_audio_duration_s` |
| LLM speedup | Target-only `total_vllm_generate_s` divided by RAPID `total_vllm_generate_s` |

`vllm_generate_s` covers sampling setup, prompt transfer and token generation. End-to-end timing adds preprocessing, Flow and HiFT. Both exclude model loading and file writes.

<details>
<summary>Sampling defaults and interrupted runs</summary>

CosyVoice3 uses non-streaming synthesis, temperature 1, top-p 0.8, top-k 25 and marginalized repetition-aware sampling (window 10, threshold 0.1).

On Ctrl-C or a caught exception, `metrics.json` records completed utterances. To preserve the original seeds, resume in a new directory with `--start` set to `config.start_index + aggregate.utterances`.

</details>

## Additional examples

<details>
<summary>Export a locally trained draft</summary>

```bash
uv run python scripts/export_cosyvoice3.py \
  --model-dir "$MODEL_DIR" --draft-checkpoint path/to/draft.pt --out models/local
```

Use `--target models/local/target --draft models/local/draft` for inference.

</details>

<details>
<summary>Generate target trajectories for TT-KD</summary>

Place the [LibriTTS](https://www.openslr.org/60/) archives for `train-clean-100`, `train-clean-360` and `train-other-500` in `data/libritts/archives/` as `<split>.tar.gz`.

```bash
uv run python scripts/prepare_libritts.py --archives data/libritts/archives --out data/libritts/processed
uv run python scripts/generate_target_trajectories.py \
  --model-dir "$MODEL_DIR" --target models/cosyvoice3/target \
  --data-list data/libritts/processed/train-all/data.list --data-root data/libritts/processed \
  --out data/libritts/target_trajectories --resume
```

By default, the target generates between 2 and 200 tokens per utterance. Each `*.ytok.parquet` file contains `utt` and `speech_token`.
`--resume` checks the inputs, checkpoints and sampling settings before skipping completed shards.
For a small test, use `--limit-shards 1 --max-rows 2` with a separate output directory.

</details>

<details>
<summary>Run other causal language models offline or with vLLM serve</summary>

Use a target and draft with the same tokenizer and token IDs. The fused kernel supports vocabularies of up to 8,192 tokens.

```bash
uv run python examples/generate.py \
  --target /path/to/target --draft /path/to/draft \
  --prompt "The next step is" --delta 0.4 --gamma 3 --max-tokens 128
```

For serving, set `RAPID_DELTA` before starting vLLM. Restart the process to change the budget.

```bash
RAPID_DELTA=0.4 uv run vllm serve /path/to/target \
  --speculative-config '{"model":"/path/to/draft","method":"draft_model","draft_sample_method":"probabilistic","num_speculative_tokens":3}'
```

</details>

## Citation

```bibtex
@article{kim2026rapid,
  title={RAPID: Relaxed Acceptance for KL-Bounded Speculative Decoding with Target-Trajectory Distillation in Text-to-Speech},
  author={Kim, Seungbeom and Moon, Junwon and Ahn, Hoseong and Park, Yoonji and Shim, Kyuhong},
  journal={arXiv preprint arXiv:2612.36890},
  year={2026}
}
```

## License

RAPID code is licensed under the [Apache License 2.0](LICENSE).
