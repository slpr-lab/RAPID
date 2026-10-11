<div align="center">

# RAPID

### Relaxed Acceptance for KL-Bounded Speculative Decoding with Target-Trajectory Distillation in Text-to-Speech

**Anonymous submission**

<!-- Add href attributes when the public links are available. -->
<!--
<p align="center">
  <a><img src="https://img.shields.io/badge/Paper-PDF-2563EB?style=flat-square" alt="Paper PDF"></a>
  &nbsp;
  <a><img src="https://img.shields.io/badge/arXiv-Paper-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv Paper"></a>
  &nbsp;
  <a><img src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=flat-square&amp;logo=huggingface&amp;logoColor=black" alt="Hugging Face Models"></a>
</p>
-->

</div>

This repository provides RAPID as a **vLLM plugin**, with inference examples
and target-trajectory data generation for CosyVoice3.

## Installation

Requires Linux x86-64, Python 3.12, [uv](https://docs.astral.sh/uv/), and an
NVIDIA Ampere-or-newer GPU (BF16, compute capability 8.0+).

Tested with **vLLM 0.24.0, PyTorch 2.11.0 (CUDA 13.0), and Triton 3.6.0**.
Use a CUDA 13.0 development environment with a C/C++ compiler, CUDA headers,
and a compatible NVIDIA driver. See the vLLM
[installation requirements](https://docs.vllm.ai/en/v0.24.0/getting_started/installation/gpu/).

From the repository root:

```bash
uv sync
```

The RAPID plugin loads automatically in vLLM.

Alternatively, install with pip:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Using RAPID

Provide compatible vLLM target/draft checkpoints with the **same tokenizer and
token-ID mapping**.

### Offline Generation

```bash
uv run python examples/generate.py \
  --target /path/to/target --draft /path/to/draft \
  --prompt "The next step is" \
  --delta 0.4 --gamma 3 --max-tokens 128
```

### Serving

```bash
RAPID_DELTA=0.4 uv run vllm serve /path/to/target \
  --speculative-config '{"model":"/path/to/draft","method":"draft_model","num_speculative_tokens":3}'
```

If you use the `VLLM_PLUGINS` allowlist, include `rapid`.

Set the relaxation budget with `--delta` in the examples or `RAPID_DELTA`
when serving (default: `0.4`). Use `0` for strict SD.
Changing `RAPID_DELTA` requires a new Python process. `--gamma` sets the number
of draft tokens per step (default: `3`).

## Example: CosyVoice3

Install FFmpeg and initialize the submodules:

```bash
git submodule update --init --recursive
```

CosyVoice dependencies are included above; do not install its separate
requirements file, which pins a different PyTorch/vLLM stack.

### Models and Data

Prepare the model files and evaluation data locally:

```text
checkpoints/
  Fun-CosyVoice3-0.5B-2512/    # Official CosyVoice3 model directory
    cosyvoice3.yaml
    CosyVoice-BlankEN/
    llm.pt
    flow.pt
    hift.pt
    campplus.onnx
    speech_tokenizer_v3.onnx
  draft_tt_kd.pt              # Trained draft checkpoint
data/
  seedtts_testset/en/
    meta.lst
    prompt-wavs/             # Or the relative paths specified in meta.lst
```

The target is [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512).
Obtain the evaluation data from [Seed-TTS evaluation](https://github.com/BytedanceSpeech/seed-tts-eval).
CE, KD and Target-Trajectory KD draft checkpoint downloads are **coming soon**;
the commands below assume a trained draft checkpoint is already available.

Export the target and draft checkpoints for vLLM:

```bash
uv run python scripts/export_cosyvoice3.py \
  --model-dir checkpoints/Fun-CosyVoice3-0.5B-2512 \
  --draft-checkpoint checkpoints/draft_tt_kd.pt \
  --out models/cosyvoice3-ttkd
```

This writes `target/` and `draft/`. Omit `--draft-checkpoint` to export only the target.

### Single-Utterance Synthesis

```bash
uv run python examples/cosyvoice3_inference.py \
  --model-dir checkpoints/Fun-CosyVoice3-0.5B-2512 \
  --target models/cosyvoice3-ttkd/target \
  --draft models/cosyvoice3-ttkd/draft \
  --prompt-wav /path/to/reference.wav \
  --prompt-text "The exact transcript of the reference recording." \
  --text "This is the sentence to synthesize." \
  --delta 0.4 --out outputs/example
```

The output is `outputs/example/wavs/sample.wav` with timing and token statistics
in `outputs/example/metrics.json`. Reference audio must be at most 30 seconds.

### Seed-TTS Inference

Each manifest line has the official format:

```text
utterance_id|prompt_text|prompt_wav|text_to_synthesize
```

Relative prompt WAV paths are resolved against the directory containing
`meta.lst`.

```bash
uv run python examples/seedtts_inference.py \
  --model-dir checkpoints/Fun-CosyVoice3-0.5B-2512 \
  --target models/cosyvoice3-ttkd/target \
  --draft models/cosyvoice3-ttkd/draft \
  --meta data/seedtts_testset/en/meta.lst \
  --delta 0.4 --gamma 3 --seed 42 \
  --out outputs/seedtts-rapid
```

Use `--limit 10` for a short run; omit it for the full manifest.
Inference is sequential, with batch size 1.

For **strict SD**, keep the drafter and use `--delta 0`. For **target-only**,
omit `--draft`.

Sampling settings: temperature 1, top-p 0.8, top-k 25, marginalized RAS window
10 and threshold 0.1. The examples run on one GPU in non-streaming mode and
produce 24 kHz WAVs.

### LibriSpeech-PC Inference

Download the pair list used by
[F5-TTS](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/eval/eval_librispeech_test_clean.py)
and extract LibriSpeech `test-clean`:

```bash
mkdir -p data/librispeech
curl -fL https://openslr.trmal.net/resources/12/test-clean.tar.gz \
  -o data/librispeech/test-clean.tar.gz
tar -xzf data/librispeech/test-clean.tar.gz -C data/librispeech
curl -fL https://raw.githubusercontent.com/SWivid/F5-TTS/main/data/librispeech_pc_test_clean_cross_sentence.lst \
  -o data/librispeech/librispeech_pc_test_clean_cross_sentence.lst

uv run python scripts/prepare_librispeech_pc.py \
  --manifest data/librispeech/librispeech_pc_test_clean_cross_sentence.lst \
  --test-clean data/librispeech/LibriSpeech/test-clean \
  --out data/librispeech/meta.lst
```

Run inference with the converted manifest:

```bash
uv run python examples/seedtts_inference.py \
  --model-dir checkpoints/Fun-CosyVoice3-0.5B-2512 \
  --target models/cosyvoice3-ttkd/target \
  --draft models/cosyvoice3-ttkd/draft \
  --meta data/librispeech/meta.lst \
  --delta 0.4 --gamma 3 --seed 42 \
  --out outputs/librispeech-pc-rapid
```

Use the linked F5-TTS LibriSpeech evaluator to score the generated WAVs.

### Outputs

Each run uses an empty output directory. Generated audio is saved to
`wavs/<utterance_id>.wav`; `metrics.json` records configuration, token statistics,
`vllm_generate_s`, RTF and per-utterance results once at the end of the run.

Aggregate RTF is total elapsed time divided by total generated audio duration:
LLM-only uses `total_vllm_generate_s`, and end-to-end uses `total_e2e_s`.
For the same evaluation set and sampling configuration, target-relative speedup
is the target-only run's `total_vllm_generate_s` divided by the evaluated run's
`total_vllm_generate_s`, not the ratio of token throughputs.

On an exception or Ctrl-C, completed utterances are saved with `status: failed`.
To continue, use a new output directory and set `--start` to the saved
`config.start_index + aggregate.utterances`; the original per-utterance seeds
are preserved. Forced termination cannot save in-memory results.

Score Seed-TTS WAVs with the
[official evaluation tools](https://github.com/BytedanceSpeech/seed-tts-eval).

### Target-Trajectory KD Data

Place the [LibriTTS](https://www.openslr.org/60/) `train-clean-100`,
`train-clean-360` and `train-other-500` archives under
`data/libritts/archives/<split>.tar.gz`, then prepare the text shards:

```bash
uv run python scripts/prepare_libritts.py \
  --archives data/libritts/archives \
  --out data/libritts/processed
```

Using the exported target from above:

```bash
uv run python scripts/generate_target_trajectories.py \
  --model-dir checkpoints/Fun-CosyVoice3-0.5B-2512 \
  --target models/cosyvoice3-ttkd/target \
  --data-list data/libritts/processed/train-all/data.list \
  --data-root data/libritts/processed \
  --out data/libritts/target_trajectories --resume
```

Sampling defaults match the inference settings above, with a length cap of
200 tokens and at least 2 generated tokens.

Outputs mirror the input tree:
`<split>/parquet/<shard>.parquet.ytok.parquet`, with **`utt` and `speech_token`**
columns, ready for Target-Trajectory KD.

`--resume` skips completed shards after checking that inputs, checkpoints and
sampling settings match. An interrupted shard is regenerated with the same
per-utterance seeds. For a short run, use `--limit-shards 1 --max-rows 2` with
a separate output directory.

<!--
## Citation

**Coming soon.**
-->

## License

Original RAPID code is licensed under [MIT](LICENSE).
Code adapted from vLLM retains its [Apache-2.0](licenses/Apache-2.0.txt) license.
