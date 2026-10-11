import io
import json
import runpy
import tarfile
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from rapid.cosyvoice.trajectories import (
    check_sidecar,
    input_rows,
    input_shards,
    prompt_embeddings,
    shard_recipe,
    stable_seed,
    write_sidecar,
)


class TrajectoryTests(unittest.TestCase):
    def test_prompt_has_training_order_without_reference_audio(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens):
                self.assert_no_special = not add_special_tokens
                return {"instruction": [1], "sentence": [2, 3]}[text]

        tokenizer = Tokenizer()
        weights = torch.arange(20).reshape(5, 4).float()
        sos, task = torch.full((4,), -1.0), torch.full((4,), -2.0)
        prompt = prompt_embeddings(
            tokenizer,
            dict(utt="sample", instruct="instruction", text="sentence"),
            weights,
            sos,
            task,
        )
        expected = torch.stack((sos, weights[1], weights[2], weights[3], task))
        torch.testing.assert_close(prompt, expected.bfloat16())
        self.assertTrue(tokenizer.assert_no_special)

    def test_shard_resolution_stays_under_data_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "train-clean-100" / "parquet" / "one.parquet"
            shard.parent.mkdir(parents=True)
            shard.touch()
            listing = root / "data.list"
            listing.write_text("train-clean-100/parquet/one.parquet\n")
            self.assertEqual(
                input_shards(listing, root), [(shard, shard.relative_to(root))]
            )
            listing.write_text("../outside.parquet\n")
            with self.assertRaises(ValueError):
                input_shards(listing, root)

    def test_read_text_only_and_skip_empty_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.parquet"
            pq.write_table(
                pa.table(
                    {
                        "utt": ["a", "b", "c"],
                        "text": ["text", "", "next"],
                        "instruct": ["prefix", None, ""],
                        "audio_data": [b"not audio"] * 3,
                    }
                ),
                path,
            )
            self.assertEqual(
                input_rows(path, 2), [dict(utt="a", text="text", instruct="prefix")]
            )
            self.assertEqual([row["utt"] for row in input_rows(path)], ["a", "c"])
            pq.write_table(pa.table({"utt": ["a", "a"], "text": ["x", "y"]}), path)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                input_rows(path)

    def test_sidecar_atomic_write_resume_and_config_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train-clean-100/parquet/one.parquet.ytok.parquet"
            source = [dict(utt="a", text="hello", instruct="prefix")]
            recipe = shard_recipe(
                dict(seed=42, max_tokens=200), Path("one.parquet"), source
            )
            rows = [dict(utt="a", speech_token=[1, 10, 6560])]
            write_sidecar(path, rows, recipe)
            check_sidecar(path, recipe, source)
            self.assertEqual(pq.read_table(path).to_pylist(), rows)
            self.assertEqual(list(root.rglob("*.tmp")), [])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check_sidecar(path, dict(recipe, seed=43), source)
            changed = shard_recipe(
                dict(seed=42, max_tokens=200),
                Path("one.parquet"),
                [dict(source[0], text="changed")],
            )
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check_sidecar(path, changed, source)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                check_sidecar(path, recipe, [dict(source[0], utt="b")])
            write_sidecar(path, [dict(utt="a", speech_token=[6561])], recipe)
            with self.assertRaisesRegex(ValueError, "invalid speech"):
                check_sidecar(path, recipe, source)

    def test_seed_is_independent_of_resume_position(self):
        original = stable_seed(42, "train-clean-100/parquet/one.parquet", "a")
        stable_seed(42, "train-clean-100/parquet/one.parquet", "b")
        self.assertEqual(
            original, stable_seed(42, "train-clean-100/parquet/one.parquet", "a")
        )
        self.assertNotEqual(
            original, stable_seed(43, "train-clean-100/parquet/one.parquet", "a")
        )
        self.assertNotEqual(
            original, stable_seed(42, "train-clean-360/parquet/one.parquet", "a")
        )

    def test_archive_preparation_keeps_test_split_out_of_training(self):
        module = runpy.run_path(
            str(Path(__file__).parents[1] / "scripts/prepare_libritts.py")
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train-clean-100", "test-clean"):
                with tarfile.open(root / f"{split}.tar.gz", "w:gz") as archive:
                    for name, content in (
                        (f"LibriTTS/{split}/1/2/1_2_3.normalized.txt", b"Hello world."),
                        (f"LibriTTS/{split}/1/2/1_2_3.wav", b"not audio"),
                    ):
                        member = tarfile.TarInfo(name)
                        member.size = len(content)
                        archive.addfile(member, io.BytesIO(content))
            out = root / "processed"
            module["prepare"](root, out, ("train-clean-100", "test-clean"), 1)
            shards = input_shards(out / "train-all/data.list", out)
            self.assertEqual(len(shards), 1)
            self.assertEqual(shards[0][1].parts[0], "train-clean-100")
            rows = input_rows(shards[0][0])
            self.assertEqual(rows[0]["text"], "Hello world.")
            self.assertIn("<|endofprompt|>", rows[0]["instruct"])
            self.assertFalse(list(out.rglob("*.wav")))
            json.dumps(rows)


if __name__ == "__main__":
    unittest.main()
