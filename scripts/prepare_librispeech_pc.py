"""Prepare the official F5-TTS LibriSpeech-PC pairs for speech inference."""

import argparse
import os
import re
from pathlib import Path


def convert(manifest: Path, test_clean: Path, out: Path) -> int:
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    test_clean = test_clean.resolve()
    out = out.resolve()
    rows = []
    seen = set()
    for line_no, line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        fields = line.split("\t")
        context = f"{manifest}:{line_no}"
        if len(fields) != 6:
            raise ValueError(f"{context}: expected six tab-separated fields")
        ref_id, _, ref_text, target_id, _, target_text = fields
        if not all(
            re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", x) for x in (ref_id, target_id)
        ):
            raise ValueError(f"{context}: invalid LibriSpeech utterance ID")
        if ref_id == target_id or ref_id.split("-")[0] != target_id.split("-")[0]:
            raise ValueError(
                f"{context}: expected different utterances from one speaker"
            )
        if target_id in seen:
            raise ValueError(f"{context}: duplicate target ID {target_id}")
        if any(not text.strip() or "|" in text for text in (ref_text, target_text)):
            raise ValueError(f"{context}: empty transcript or reserved '|' delimiter")
        paths = []
        for utt in (ref_id, target_id):
            speaker, chapter, _ = utt.split("-")
            path = test_clean / speaker / chapter / f"{utt}.flac"
            if not path.is_file():
                raise FileNotFoundError(f"{context}: missing audio {path}")
            paths.append(path)
        reference = os.path.relpath(paths[0], out.parent)
        if "|" in reference:
            raise ValueError(f"{context}: audio path contains reserved '|' delimiter")
        rows.append("|".join((target_id, ref_text, reference, target_text)))
        seen.add(target_id)
    if len(rows) != 1127:
        raise ValueError(f"Expected the official 1127 pairs, found {len(rows)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(rows) + "\n")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--test-clean", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    count = convert(args.manifest, args.test_clean, args.out)
    print(f"Wrote {count} pairs to {args.out}")


if __name__ == "__main__":
    main()
