import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rapid.cosyvoice import inference, runtime
from rapid.cosyvoice.inference import load_meta
from rapid.cosyvoice.runtime import (
    committed_history,
    draft_history,
    nucleus,
    ras_logits,
    target_history,
)


def reference_ras(logits, history, k=25, p=0.8):
    """Enumerate every first draw and conditional retry, independently of the port."""
    raw = logits.double().softmax(-1)
    indices = logits.argsort(descending=True, stable=True).tolist()
    selected, cumulative = [], 0.0
    for token in indices:
        if len(selected) == k or cumulative >= p:
            break
        selected.append(token)
        cumulative += float(raw[token])
    first = torch.zeros_like(raw)
    first[selected] = raw[selected] / raw[selected].sum()
    result = torch.zeros_like(raw)
    for token in selected:
        if history.count(token) >= 1:
            retry = raw.clone()
            retry[token] = 0
            retry /= retry.sum()
            result += first[token] * retry
        else:
            result[token] += first[token]
    return result


class SpeechPolicyTests(unittest.TestCase):
    def test_sampling_params_and_logged_config_use_same_defaults(self):
        defaults = dict(temperature=0.9, top_k=12, top_p=0.75)
        with patch.object(runtime, "SAMPLING_DEFAULTS", defaults):
            params = runtime.sampling_params(seed=42, min_tokens=2, max_tokens=200)
            config = runtime.sampling_config()
        for key, value in defaults.items():
            self.assertEqual(getattr(params, key), value)
            self.assertEqual(config[key], value)
        self.assertEqual(config["ras_window"], runtime.WINDOW)
        self.assertEqual(config["ras_tau"], runtime.TAU)
        self.assertEqual(params.stop_token_ids, runtime.STOP_IDS)

    def test_nucleus_uses_full_vocab_mass(self):
        logits = torch.tensor([[0.4, 0.3, 0.2, 0.1]]).log()
        filtered = nucleus(logits, torch.tensor([2]), torch.tensor([0.5]))
        self.assertEqual(filtered.isfinite().tolist(), [[True, True, False, False]])

    def test_marginal_matches_enumerated_ras(self):
        torch.manual_seed(17)
        logits = torch.randn(5, 64)
        history = torch.tensor(
            [
                [-1] * 10,
                [0] * 10,
                list(range(10)),
                [3, 3, 4, 4, 5, 5, -1, -1, -1, -1],
                list(range(54, 64)),
            ]
        )
        actual = ras_logits(
            logits, torch.full((5,), 25), torch.full((5,), 0.8), history
        ).exp()
        for row in range(5):
            expected = reference_ras(logits[row], history[row].tolist())
            torch.testing.assert_close(
                actual[row].double(), expected, atol=2e-7, rtol=2e-5
            )
        torch.testing.assert_close(actual.sum(-1), torch.ones(5))

    def test_histories_exclude_prompt_and_future_proposals(self):
        state = SimpleNamespace(
            total_len=SimpleNamespace(gpu=torch.tensor([5])),
            prompt_len=SimpleNamespace(gpu=torch.tensor([3])),
            all_token_ids=SimpleNamespace(
                gpu=torch.tensor([[50, 51, 52, 7, 8] + [0] * 16])
            ),
        )
        base = committed_history(state)
        self.assertEqual(base.tolist(), [[-1] * 8 + [7, 8]])
        target = target_history(state, torch.tensor([8, 9, 10, 11]))
        torch.testing.assert_close(target_history(state, torch.tensor([8])), base)
        proposals = torch.tensor([[9, 10, 11]])
        for step in range(4):
            expected = ([-1] * 10 + [7, 8] + [9, 10, 11][:step])[-10:]
            self.assertEqual(target[step].tolist(), expected)
            self.assertEqual(
                draft_history(base, proposals, torch.tensor(step))[0].tolist(), expected
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_target_ras_replay_refreshes_request_inputs(self):
        from rapid.cosyvoice.model import SpeechSampler

        sampler = SpeechSampler(SimpleNamespace(), eager=False)
        for rows, top_k, top_p in [(4, 25, 0.8), (1, 20, 0.75), (4, 8, 0.5)]:
            logits = torch.randn(rows, 64, device="cuda")
            history = torch.arange(10 + rows - 1, device="cuda").unfold(0, 10, 1)
            args = (
                logits,
                torch.tensor([top_k], dtype=torch.int32, device="cuda"),
                torch.tensor([top_p], device="cuda"),
                history,
            )
            torch.testing.assert_close(sampler._ras(*args), ras_logits(*args))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_ras_graph_replay_observes_new_history(self):
        logits = torch.randn(1, 64, device="cuda")
        history = torch.full((1, 10), -1, dtype=torch.long, device="cuda")
        top_k, top_p = (
            torch.tensor([25], device="cuda"),
            torch.tensor([0.8], device="cuda"),
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                ras_logits(logits, top_k, top_p, history)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = ras_logits(logits, top_k, top_p, history)
        history.fill_(int(logits.argmax()))
        graph.replay()
        torch.testing.assert_close(output, ras_logits(logits, top_k, top_p, history))


class ManifestTests(unittest.TestCase):
    def test_manifest_paths_and_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ref.wav").touch()
            meta = root / "meta.lst"
            meta.write_text(
                "one|reference|ref.wav|text one\ntwo|reference|ref.wav|text two\n"
            )
            items = load_meta(meta, limit=1, start=1)
            self.assertEqual(items[0]["utt"], "two")
            self.assertEqual(items[0]["prompt_wav"], str(root / "ref.wav"))

    def test_malformed_manifest_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            meta = Path(directory) / "meta.lst"
            for line in ("broken", "../escape|ref|ref.wav|text", "a|b|c|d|e"):
                meta.write_text(line)
                with self.assertRaises(ValueError):
                    load_meta(meta)


class MetricsTests(unittest.TestCase):
    def test_rtf_uses_total_time_and_audio_duration(self):
        rows = [
            dict(
                tokens_per_step=1.0,
                speech_tokens=25,
                frontend_s=0.5,
                vllm_generate_s=1.0,
                synth_s=1.5,
                audio_duration_s=1.0,
                llm_rtf=1.0,
                e2e_rtf=3.0,
            ),
            dict(
                tokens_per_step=2.0,
                speech_tokens=225,
                frontend_s=0.25,
                vllm_generate_s=1.0,
                synth_s=0.75,
                audio_duration_s=9.0,
                llm_rtf=1.0 / 9.0,
                e2e_rtf=2.0 / 9.0,
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            aggregate = inference.write_metrics(
                output, SimpleNamespace(), rows, 2, 0, 0, None
            )
            saved = json.loads((output / "metrics.json").read_text())
        self.assertEqual(saved["aggregate"], aggregate)
        self.assertEqual(aggregate["total_vllm_generate_s"], 2.0)
        self.assertEqual(aggregate["total_e2e_s"], 5.0)
        self.assertEqual(aggregate["total_audio_duration_s"], 10.0)
        self.assertAlmostEqual(aggregate["llm_rtf"], 0.2)
        self.assertAlmostEqual(aggregate["e2e_rtf"], 0.5)
        self.assertEqual(aggregate["tokens_per_step"], 1.5)
        self.assertEqual(aggregate["llm_tokens_per_s"], 125.0)

    def test_empty_results_have_no_rtf_or_throughput(self):
        with tempfile.TemporaryDirectory() as directory:
            aggregate = inference.write_metrics(
                Path(directory), SimpleNamespace(), [], 0, 0, 0, None
            )
        self.assertEqual(aggregate["total_e2e_s"], 0)
        self.assertEqual(aggregate["total_audio_duration_s"], 0)
        for metric in ("tokens_per_step", "llm_rtf", "e2e_rtf", "llm_tokens_per_s"):
            self.assertIsNone(aggregate[metric])


class InferenceResultsTests(unittest.TestCase):
    @staticmethod
    def runner():
        runner = Mock()
        runner.cosy.sample_rate = 24000

        def infer(item, seed):
            row = dict(
                item,
                seed=seed,
                tokens_per_step=2.0,
                llm_rtf=0.1,
                e2e_rtf=0.2,
                speech_tokens=4,
                frontend_s=0.04,
                vllm_generate_s=0.1,
                synth_s=0.06,
                audio_duration_s=1.0,
            )
            return torch.zeros(1, 24000), row

        runner.infer.side_effect = infer
        return runner

    def test_success_writes_once_and_excludes_warmup(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(out=Path(directory) / "out", seed=42)
            runner = self.runner()
            items = [dict(utt="one"), dict(utt="two")]
            with (
                patch.object(inference, "SpeechRunner", return_value=runner),
                patch.object(
                    inference, "write_metrics", wraps=inference.write_metrics
                ) as save,
                redirect_stdout(io.StringIO()),
            ):
                inference.run(args, items, warmup=1, start_index=7)
            save.assert_called_once()
            runner.close.assert_called_once()
            metrics = json.loads((args.out / "metrics.json").read_text())
            self.assertEqual(metrics["status"], "complete")
            self.assertNotIn("error", metrics)
            self.assertEqual(metrics["aggregate"]["utterances"], 2)
            self.assertEqual(metrics["aggregate"]["total_speech_tokens"], 8)
            self.assertEqual([row["seed"] for row in metrics["utterances"]], [49, 50])
            self.assertEqual(metrics["config"]["start_index"], 7)
            for key, value in runtime.sampling_config().items():
                self.assertEqual(metrics["config"][key], value)
            self.assertEqual(
                sorted(p.stem for p in (args.out / "wavs").iterdir()), ["one", "two"]
            )
            self.assertFalse((args.out / "metrics.json.tmp").exists())

    def test_exception_and_interrupt_preserve_completed_results(self):
        for error in (ValueError("prompt too long"), KeyboardInterrupt()):
            with (
                self.subTest(error=type(error).__name__),
                tempfile.TemporaryDirectory() as directory,
            ):
                args = SimpleNamespace(out=Path(directory) / "out", seed=42)
                runner = self.runner()
                first = runner.infer(dict(utt="one"), 42)
                runner.infer.side_effect = [first, error]
                with (
                    patch.object(inference, "SpeechRunner", return_value=runner),
                    patch.object(
                        inference, "write_metrics", wraps=inference.write_metrics
                    ) as save,
                    redirect_stdout(io.StringIO()),
                    self.assertRaises(type(error)),
                ):
                    inference.run(args, [dict(utt="one"), dict(utt="two")], warmup=0)
                save.assert_called_once()
                runner.close.assert_called_once()
                metrics = json.loads((args.out / "metrics.json").read_text())
                self.assertEqual(metrics["status"], "failed")
                self.assertEqual(metrics["error"]["type"], type(error).__name__)
                self.assertEqual(metrics["requested_utterances"], 2)
                self.assertEqual(metrics["aggregate"]["utterances"], 1)
                self.assertEqual(metrics["aggregate"]["total_speech_tokens"], 4)
                self.assertEqual([row["utt"] for row in metrics["utterances"]], ["one"])
                self.assertTrue((args.out / metrics["utterances"][0]["wav"]).is_file())
                self.assertFalse((args.out / "wavs/two.wav").exists())

    def test_failure_before_first_result_saves_empty_metrics(self):
        for during_init in (False, True):
            with (
                self.subTest(during_init=during_init),
                tempfile.TemporaryDirectory() as directory,
            ):
                args = SimpleNamespace(out=Path(directory) / "out", seed=42)
                runner = self.runner()
                error = RuntimeError("setup failed")
                runner.infer.side_effect = error
                with (
                    patch.object(
                        inference,
                        "SpeechRunner",
                        return_value=runner,
                        side_effect=error if during_init else None,
                    ),
                    self.assertRaisesRegex(RuntimeError, "setup failed"),
                ):
                    inference.run(args, [dict(utt="one")])
                metrics = json.loads((args.out / "metrics.json").read_text())
                self.assertEqual(metrics["status"], "failed")
                self.assertEqual(metrics["aggregate"]["utterances"], 0)
                self.assertIsNone(metrics["aggregate"]["llm_rtf"])
                self.assertIsNone(metrics["aggregate"]["llm_tokens_per_s"])
                self.assertEqual(runner.close.call_count, 0 if during_init else 1)

    def test_nonempty_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "metrics.json"
            path.write_text("existing results")
            with patch.object(inference, "SpeechRunner") as runner:
                with self.assertRaises(FileExistsError):
                    inference.run(SimpleNamespace(out=root), [dict(utt="one")])
            runner.assert_not_called()
            self.assertEqual(path.read_text(), "existing results")


class PromptTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_native_prompt_overlay_keeps_draft_correction_and_clears_tail(self):
        import numpy as np
        from vllm.v1.worker.gpu.model_states.prompt_embeds import PromptEmbedsState

        state = PromptEmbedsState(1, 4, torch.bfloat16, torch.device("cuda"))
        ids = torch.arange(4, device="cuda")
        speech = torch.nn.Embedding(5, 4, dtype=torch.bfloat16, device="cuda")
        for length in (3, 2):
            prompt = torch.randn(length, 4, dtype=torch.bfloat16)
            state.add_request(
                0,
                SimpleNamespace(
                    req_id="test", prompt_embeds=prompt, prompt_is_token_ids=None
                ),
            )
            state.apply_staged_writes()
            batch = SimpleNamespace(
                num_reqs=1,
                num_scheduled_tokens=np.array([length]),
                idx_mapping=torch.tensor([0], device="cuda", dtype=torch.int32),
                query_start_loc=torch.tensor(
                    [0, length], device="cuda", dtype=torch.int32
                ),
            )
            embedded = speech(ids)
            state.apply(batch, ids[:1], embedded)
            torch.testing.assert_close(embedded[:length].cpu(), prompt)
            torch.testing.assert_close(embedded[length:], speech(ids[length:]))
            state.remove_request("test")


if __name__ == "__main__":
    unittest.main()
