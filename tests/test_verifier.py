"""Exercise the actual vLLM-shaped acceptance AND recovery GPU path."""

import unittest
from unittest.mock import patch

import torch
from _probability import project_reference


def cache_for(values):
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    cache = DraftLogitsCache(
        *values.shape, dtype=values.dtype, fill=0, device=values.device
    )
    cache.values = values
    return cache


def verifier_inputs(states=24, vocab=8, gamma=3, p=None, q=None):
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(71)
    if p is None:
        p = torch.randn(
            states, gamma + 1, vocab, generator=generator, device=device
        ).softmax(-1)
    else:
        p = p.to(device).expand(states, gamma + 1, -1).contiguous()
    if q is None:
        q = torch.randn(
            states, gamma, vocab, generator=generator, device=device
        ).softmax(-1)
    else:
        q = q.to(device).expand(states, gamma, -1).contiguous()
    proposals = torch.multinomial(q.reshape(-1, vocab), 1, generator=generator).reshape(
        states, gamma
    )
    tokens = torch.zeros(states, gamma + 1, dtype=torch.int64, device=device)
    tokens[:, 1:] = proposals
    ids = torch.arange(states, device=device, dtype=torch.int32)
    local = torch.arange(gamma + 1, device=device, dtype=torch.int32).repeat(states)
    return dict(
        target_logits=p.log().reshape(-1, vocab),
        draft_logits_cache=cache_for(q.log()),
        draft_sampled=tokens.flatten(),
        cu_num_logits=torch.arange(states + 1, device=device, dtype=torch.int32)
        * (gamma + 1),
        pos=(local + 31).long(),
        idx_mapping=ids,
        expanded_idx_mapping=ids.repeat_interleave(gamma + 1),
        expanded_local_pos=local,
        temperature=torch.ones(states, device=device),
        seed=torch.arange(states, device=device, dtype=torch.int64) * 7919 + 357,
        num_speculative_steps=gamma,
    )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class VerifierTests(unittest.TestCase):
    def test_zero_budget_reproduces_upstream_strict(self):
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
            rejection_sample,
        )

        from rapid.integrations import verifier

        inputs = verifier_inputs()
        inputs["temperature"][::3] = 0
        with patch.object(verifier, "BUDGET", 0.0):
            actual, counts = verifier.rejection_sample(**inputs)
        expected, strict_counts = rejection_sample(**inputs)
        torch.testing.assert_close(counts, strict_counts, rtol=0, atol=0)
        used = torch.arange(4, device="cuda")[None, :] < counts[:, None]
        torch.testing.assert_close(actual[used], expected[used], rtol=0, atol=0)

    def test_all_accept_preserves_proposals_and_bonus(self):
        from rapid.integrations import verifier

        inputs = verifier_inputs(
            p=torch.tensor([0.5, 0.5]), q=torch.tensor([0.5, 0.5]), vocab=2
        )
        with patch.object(verifier, "BUDGET", 0.4):
            sampled, counts = verifier.rejection_sample(**inputs)
        self.assertTrue((counts == 4).all())
        torch.testing.assert_close(
            sampled[:, :3], inputs["draft_sampled"].reshape(-1, 4)[:, 1:]
        )
        self.assertTrue(((sampled[:, 3] >= 0) & (sampled[:, 3] < 2)).all())

    def test_empirical_output_matches_relaxed_distribution(self):
        from rapid.integrations import verifier

        p, q = torch.tensor([0.6, 0.3, 0.1]), torch.tensor([0.1, 0.3, 0.6])
        inputs = verifier_inputs(states=24000, vocab=3, gamma=1, p=p, q=q)
        bounds = project_reference(p, q, 0.1)
        self.assertFalse(bounds.fallback)
        with patch.object(verifier, "BUDGET", 0.1):
            sampled, counts = verifier.rejection_sample(**inputs)
        actual = torch.bincount(sampled[:, 0], minlength=3).float().cpu() / 24000
        expected = bounds.distribution(p, q)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0.015)
        expected_accept = torch.minimum(expected, q).sum().item()
        self.assertAlmostEqual(
            (counts == 2).float().mean().item(), expected_accept, delta=0.015
        )

    def test_graph_capture(self):
        from rapid.integrations import verifier

        inputs = verifier_inputs()
        for _ in range(3):
            expected, expected_counts = verifier.rejection_sample(**inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sampled, counts = verifier.rejection_sample(**inputs)
        graph.replay()
        torch.testing.assert_close(counts, expected_counts)
        used = torch.arange(4, device="cuda")[None, :] < counts[:, None]
        torch.testing.assert_close(sampled[used], expected[used])

    def test_no_cpu_or_onehot_fallback(self):
        from rapid.integrations import verifier

        inputs = verifier_inputs()
        with self.assertRaisesRegex(ValueError, "probabilistic"):
            verifier.rejection_sample(**(inputs | {"draft_logits_cache": None}))
        with self.assertRaisesRegex(ValueError, "synthetic"):
            verifier.rejection_sample(
                **(
                    inputs
                    | {"synthetic_conditional_rates": torch.ones(3, device="cuda")}
                )
            )
        with self.assertRaisesRegex(ValueError, "CUDA"):
            verifier.rejection_sample(
                **(
                    inputs
                    | {
                        "target_logits": inputs["target_logits"].cpu(),
                        "draft_logits_cache": cache_for(
                            inputs["draft_logits_cache"].values.cpu()
                        ),
                    }
                )
            )

    def test_invalid_layout_is_rejected_before_kernel_launch(self):
        from rapid.integrations import verifier

        inputs = verifier_inputs()
        cases = (
            ({"target_logits": inputs["target_logits"][None]}, "expects target"),
            (
                {
                    "draft_logits_cache": cache_for(
                        inputs["draft_logits_cache"].values[:, :-1]
                    )
                },
                "step count",
            ),
            (
                {
                    "draft_logits_cache": cache_for(
                        inputs["draft_logits_cache"].values[..., :-1]
                    )
                },
                "vocabulary",
            ),
            ({"target_logits": torch.zeros(96, 8193, device="cuda")}, "1..8192"),
            (
                {"target_logits": torch.zeros(96, 16, device="cuda")[:, ::2]},
                "contiguous",
            ),
        )
        for overrides, message in cases:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                verifier.rejection_sample(**(inputs | overrides))


if __name__ == "__main__":
    unittest.main()
