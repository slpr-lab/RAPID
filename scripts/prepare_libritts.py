"""Prepare LibriTTS text shards without extracting audio from its archives."""

import argparse
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rapid.cosyvoice.runtime import PROMPT_PREFIX

TRAIN_SPLITS = ("train-clean-100", "train-clean-360", "train-other-500")


def text_rows(archive, split):
    suffix = ".normalized.txt"
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            name = member.name.removeprefix("./")
            if (
                not member.isfile()
                or not name.startswith(f"LibriTTS/{split}/")
                or not name.endswith(suffix)
            ):
                continue
            with source.extractfile(member) as stream:
                text = stream.read().decode("utf-8").strip()
            if text:
                yield {
                    "utt": Path(name).name.removesuffix(suffix),
                    "text": text,
                    "instruct": PROMPT_PREFIX,
                }


def prepare(archives, output, splits=TRAIN_SPLITS, shard_size=1000):
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    if len(splits) != len(set(splits)):
        raise ValueError("Duplicate split names")
    for split in splits:
        if not (archives / f"{split}.tar.gz").is_file():
            raise FileNotFoundError(archives / f"{split}.tar.gz")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    training = []
    schema = pa.schema([(name, pa.string()) for name in ("utt", "text", "instruct")])
    for split in splits:
        folder = output / split / "parquet"
        folder.mkdir(parents=True)
        rows, shards, seen = [], [], set()

        def flush():
            path = folder / f"data_{len(shards):06d}.parquet"
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
            shards.append(path.relative_to(output).as_posix())
            rows.clear()

        for row in text_rows(archives / f"{split}.tar.gz", split):
            if row["utt"] in seen:
                raise ValueError(f"Duplicate utterance: {row['utt']}")
            seen.add(row["utt"])
            rows.append(row)
            if len(rows) == shard_size:
                flush()
        if rows:
            flush()
        if not shards:
            raise ValueError(f"No normalized transcripts found in {split}")
        (folder / "data.list").write_text("\n".join(shards) + "\n")
        if split in TRAIN_SPLITS:
            training.extend(shards)
        print(f"{split}: {len(seen)} utterances, {len(shards)} shards", flush=True)
    if training:
        folder = output / "train-all"
        folder.mkdir()
        (folder / "data.list").write_text("\n".join(training) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=TRAIN_SPLITS,
        choices=(*TRAIN_SPLITS, "dev-clean", "dev-other", "test-clean", "test-other"),
    )
    args = parser.parse_args()
    prepare(args.archives, args.out, args.splits, args.shard_size)


if __name__ == "__main__":
    main()
