"""Tests for the packed vLLM draft cache and RAPID projection."""

import unittest

import torch
from _probability import project_triton


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PackedProjectionTests(unittest.TestCase):
    def test_projection_matches_dense_solver_with_temperature_and_mapped_rows(self):
        from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

        from rapid.integrations.mrv2 import project_logits

        for vocab in (64, 6761):
            rng = torch.Generator().manual_seed(27)
            target = torch.randn(7, vocab, generator=rng).cuda()
            target[1, vocab // 4 :] = -torch.inf
            cache = DraftLogitsCache(
                3, 3, vocab, dtype=torch.float32, fill=0, device="cuda"
            )
            cache.values.copy_(torch.randn(3, 3, vocab, generator=rng))
            cache.values[0, 1, vocab // 2 :] = -torch.inf
            cache.row_mapping = torch.tensor(
                [1, 2, 0], dtype=torch.int32, device="cuda"
            )
            states = torch.tensor(
                [2, 2, 2, 2, 0, 1, 1], dtype=torch.int32, device="cuda"
            )
            steps = torch.tensor(
                [0, 1, 2, 3, 0, 0, 1], dtype=torch.int32, device="cuda"
            )
            tokens = torch.zeros_like(states)
            temperatures = torch.tensor([1.0, 0.7, 1.3], device="cuda")
            active = torch.tensor([0, 1, 2, 5], device="cuda")
            bonus = torch.tensor([3, 4, 6], device="cuda")
            p = target[active].softmax(-1)
            raw = cache.values[cache.row_mapping[states[active]], steps[active]]
            q = (raw / temperatures[states[active], None]).softmax(-1)
            for budget in (0.05, 0.4, 2.0):
                result = project_logits(
                    target, cache, tokens, states, steps, temperatures, budget
                )
                expected = project_triton(p, q, budget).distribution(p, q)
                torch.testing.assert_close(
                    result[active].softmax(-1), expected, atol=2e-5, rtol=2e-4
                )
                torch.testing.assert_close(result[bonus], target[bonus], atol=0, rtol=0)

    def test_greedy_placeholder_and_missing_cache_rows_stay_strict(self):
        from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

        from rapid.integrations.mrv2 import project_logits

        cache = DraftLogitsCache(3, 1, 4, dtype=torch.float32, fill=0, device="cuda")
        cache.row_mapping = torch.tensor([0, 1, -1], dtype=torch.int32, device="cuda")
        target = torch.randn(6, 4, device="cuda")
        actual = project_logits(
            target,
            cache,
            torch.tensor([0, 1, 0, -1, 0, 1], device="cuda"),
            torch.arange(3, device="cuda").repeat_interleave(2),
            torch.arange(2, device="cuda").repeat(3),
            torch.tensor([0.0, 1.0, 1.0], device="cuda"),
            0.4,
        )
        torch.testing.assert_close(actual, target, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
