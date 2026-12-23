import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from rapid.config import read_budget


class PluginTests(unittest.TestCase):
    def test_budget_validation(self):
        for value in ("-1", "nan", "inf", "abc"):
            with (
                patch.dict(os.environ, RAPID_DELTA=value),
                self.assertRaises(ValueError),
            ):
                read_budget()
        with patch.dict(os.environ, RAPID_DELTA="0.4"):
            self.assertEqual(read_budget(), 0.4)

    def test_registration_is_idempotent_and_preserves_native_sampler(self):
        script = """
from rapid.plugin import register
from vllm.v1.worker.gpu.spec_decode import rejection_sampler as sampler
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as utils
register()
first = sampler.rejection_sample
register()
from rapid.integrations.verifier import rejection_sample
assert first is sampler.rejection_sample
assert sampler.rejection_sample is rejection_sample
from rapid.integrations.verifier import native_rejection_sample
assert utils.rejection_sample is native_rejection_sample
"""
        subprocess.run([sys.executable, "-c", script], check=True, timeout=120)

    def test_budget_change_requires_new_process(self):
        script = """
import os
from types import SimpleNamespace
from rapid.plugin import register
register()
from rapid.integrations import verifier
from vllm.config import VllmConfig
old_budget = float(os.environ['RAPID_DELTA'])
assert verifier.BUDGET == old_budget
os.environ['RAPID_DELTA'] = '0.8'
for call in (register, lambda: VllmConfig._validate_model_runner(SimpleNamespace())):
    try:
        call()
    except RuntimeError as exc:
        assert 'new Python process' in str(exc)
    else:
        raise AssertionError('changed budget was silently accepted')
assert verifier.BUDGET == old_budget
os.environ['RAPID_DELTA'] = str(old_budget)
register()
"""
        for budget in ("0", "0.1"):
            with self.subTest(budget=budget):
                subprocess.run(
                    [sys.executable, "-c", script],
                    env=os.environ | {"RAPID_DELTA": budget},
                    check=True,
                    timeout=120,
                )


if __name__ == "__main__":
    unittest.main()
