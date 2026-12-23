import io
import os
import runpy
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).parents[1] / "scripts/check_release.py"
REQUIRED_FILES = ("README.md", "pyproject.toml", "LICENSE")


class ReleaseCheckTests(unittest.TestCase):
    def test_apache_license_metadata(self):
        root = SCRIPT.parents[1]
        metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(metadata["project"]["license"], "Apache-2.0")
        self.assertEqual(metadata["project"]["license-files"], ["LICENSE"])
        license_text = (root / "LICENSE").read_text(encoding="utf-8")
        self.assertTrue(license_text.lstrip().startswith("Apache License"))
        self.assertIn("Version 2.0, January 2004", license_text)

    def test_required_release_files(self):
        main = runpy.run_path(str(SCRIPT))["main"]
        for missing in (None, *REQUIRED_FILES):
            with (
                self.subTest(missing=missing),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                for name in REQUIRED_FILES:
                    if name != missing:
                        (root / name).touch()
                output = io.StringIO()
                with patch.dict(main.__globals__, ROOT=root), redirect_stdout(output):
                    if missing:
                        with self.assertRaises(SystemExit):
                            main()
                    else:
                        main()
                if missing:
                    self.assertIn(
                        f"missing required file: {missing}", output.getvalue()
                    )

    def test_excluded_directories_are_not_traversed(self):
        source_files = runpy.run_path(str(SCRIPT))["source_files"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                ".venv",
                "data",
                "models",
                "outputs",
                "third_party",
                "rapid.egg-info",
            ):
                subtree = root / name / "nested"
                subtree.mkdir(parents=True)
                (subtree / "private.txt").touch()
            (root / "src").mkdir()
            (root / "src/code.py").touch()
            (root / "README.md").touch()
            scandir = os.scandir
            visited = []

            def record(path):
                visited.append(Path(path))
                return scandir(path)

            with patch("os.scandir", side_effect=record):
                files = list(source_files(root))
            self.assertEqual(set(visited), {root, root / "src"})
            self.assertEqual(set(files), {root / "README.md", root / "src/code.py"})

    def test_symlink_directory_is_flagged_without_traversal(self):
        main = runpy.run_path(str(SCRIPT))["main"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in REQUIRED_FILES:
                (root / name).touch()
            (root / "loop").symlink_to(root, target_is_directory=True)
            output = io.StringIO()
            with patch.dict(main.__globals__, ROOT=root), redirect_stdout(output):
                with self.assertRaises(SystemExit):
                    main()
            self.assertIn("loop: symlink", output.getvalue())
