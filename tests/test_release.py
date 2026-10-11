import io
import os
import runpy
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).parents[1] / "scripts/check_release.py"


class ReleaseCheckTests(unittest.TestCase):
    def test_required_license_files_without_notice(self):
        main = runpy.run_path(str(SCRIPT))["main"]
        for missing in (None, "LICENSE", "licenses/Apache-2.0.txt"):
            with (
                self.subTest(missing=missing),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                for name in (
                    "README.md",
                    "pyproject.toml",
                    "LICENSE",
                    "licenses/Apache-2.0.txt",
                ):
                    if name != missing:
                        path = root / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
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
                self.assertFalse((root / "NOTICE").exists())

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
            for name in (
                "README.md",
                "pyproject.toml",
                "LICENSE",
                "licenses/Apache-2.0.txt",
            ):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            (root / "loop").symlink_to(root, target_is_directory=True)
            output = io.StringIO()
            with patch.dict(main.__globals__, ROOT=root), redirect_stdout(output):
                with self.assertRaises(SystemExit):
                    main()
            self.assertIn("loop: symlink", output.getvalue())
