"""Heuristic pre-submission check; does not audit Git history or host identity."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {
    ".git",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    ".pytest_cache",
    ".ruff_cache",
    "third_party",
    "models",
    "data",
    "outputs",
}
PATTERNS = {
    "machine-specific path": re.compile(r"/(?:" + "workspace|root|home" + r")/"),
    "private key": re.compile("BEGIN " + "(?:RSA |OPENSSH |EC )?PRIVATE KEY"),
    "email address": re.compile(r"\b[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "service credential": re.compile(
        r"\b(?:" + "hf_|ghp_|github_pat_" + r")[A-Za-z0-9_]{20,}\b"
    ),
}


def source_files(root):
    for directory, subdirs, files in root.walk():
        # Prune before descending, especially on network-mounted data/model trees.
        subdirs[:] = sorted(
            name
            for name in subdirs
            if name not in SKIP and not name.endswith(".egg-info")
        )
        for name in sorted(files):
            if name not in SKIP and not name.endswith(".egg-info"):
                yield directory / name


def main():
    issues = []
    files = 0
    for path in source_files(ROOT):
        relative = path.relative_to(ROOT)
        if path.is_symlink():
            issues.append(
                f"{relative}: symlink may reference files outside the release"
            )
            continue
        if not path.is_file():
            continue
        files += 1
        if path.suffix.lower() in {
            ".pt",
            ".pth",
            ".safetensors",
            ".wav",
            ".zip",
            ".gz",
        } or path.name.startswith(".env"):
            issues.append(f"{relative}: excluded artifact type")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            issues.append(f"{relative}: binary file requires manual metadata review")
            continue
        for name, pattern in PATTERNS.items():
            if pattern.search(text):
                issues.append(f"{relative}: {name}")
    for name in ("README.md", "pyproject.toml", "LICENSE", "licenses/Apache-2.0.txt"):
        if not (ROOT / name).is_file():
            issues.append(f"missing required file: {name}")
    if issues:
        print("Release check failed:\n" + "\n".join(issues))
        sys.exit(1)
    print(
        f"Checked {files} source/documentation files: no flagged paths, credentials or email addresses."
    )
    print(
        "Manually review account identity, Git history and unrecognized identifiers before submission."
    )


if __name__ == "__main__":
    main()
