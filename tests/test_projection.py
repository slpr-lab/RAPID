import importlib.util
import unittest

import torch
from _oracle import exact_final_kl_projection
from _probability import project_reference, project_triton


def pairs(vocab=64):
    rng = torch.Generator().manual_seed(71)
    p = torch.softmax(torch.randn(16, vocab, generator=rng), -1)
    q = torch.softmax(torch.randn(16, vocab, generator=rng), -1)
    q[0] = p[0]
    p[1:5] = q[1:5] = 0
    p[1, 0] = q[1, 0] = 1
    p[2, 0] = q[2, 1] = 1
    p[3, :2], q[3, :2] = torch.tensor([0.8, 0.2]), torch.tensor([0.1, 0.9])
    p[4, :2], q[4, 1:3] = torch.tensor([0.5, 0.5]), torch.tensor([0.5, 0.5])
    return p, q


class ProjectionTests(unittest.TestCase):
    def test_feasible_draft_and_reported_kl(self):
        p = torch.tensor([0.5, 0.5])
        q = torch.tensor([0.51, 0.49])
        result = project_reference(p, q, 0.1)
        self.assertTrue(result.feasible.item())
        torch.testing.assert_close(result.distribution(p, q), q)
        torch.testing.assert_close(result.kl, (q * (q / p).log()).sum())
        self.assertEqual(result.residual(p, q).sum().item(), 0)

    def test_checked_constraints_and_true_sampler_marginal(self):
        p, q = pairs()
        for budget in (1e-6, 0.05, 0.4, 2.0):
            result = project_reference(p, q, budget)
            r = result.distribution(p, q)
            torch.testing.assert_close(
                r.sum(-1), torch.ones(p.shape[0]), atol=5e-5, rtol=0
            )
            self.assertTrue(torch.isfinite(r).all())
            self.assertTrue((r >= 0).all())
            self.assertFalse(((r > 0) & (p == 0)).any())
            kl = torch.where(
                r > 0, r * (r.clamp_min(1e-30) / p.clamp_min(1e-30)).log(), 0
            ).sum(-1)
            self.assertTrue((kl <= budget + 5e-5).all())
            torch.testing.assert_close(kl, result.kl, atol=2e-6, rtol=1e-5)
            accepted = torch.minimum(q, r)
            # Enumerate proposal outcomes, not full autoregressive paths.
            output = accepted + (1 - accepted.sum(-1, keepdim=True)) * result.residual(
                p, q
            )
            torch.testing.assert_close(output, r, atol=5e-5, rtol=0)
            selected = q.argmax(-1, keepdim=True)
            probability = result.acceptance(
                p.gather(-1, selected).squeeze(-1), q.gather(-1, selected).squeeze(-1)
            )
            expected = (
                (r.gather(-1, selected) / q.gather(-1, selected))
                .clamp(max=1)
                .squeeze(-1)
            )
            torch.testing.assert_close(probability, expected)
            torch.testing.assert_close(
                r[result.fallback], p[result.fallback], rtol=0, atol=0
            )

    def test_support_mismatch_is_not_all_accept(self):
        p = torch.tensor([1.0, 0.0])
        q = torch.tensor([0.0, 1.0])
        result = project_reference(p, q, 100)
        self.assertFalse(result.feasible.item())
        self.assertTrue(result.fallback.item())
        self.assertEqual(result.acceptance(p[1], q[1]).item(), 0)
        torch.testing.assert_close(result.residual(p, q), p)

    def test_arbitrary_batch_shape_and_noncontiguous_input(self):
        p, q = pairs(8)
        p, q = p.reshape(2, 8, 8).transpose(0, 1), q.reshape(2, 8, 8).transpose(0, 1)
        result = project_reference(p, q, 0.4)
        self.assertEqual(result.lower.shape, p.shape[:-1])
        self.assertEqual(result.distribution(p, q).shape, p.shape)

    def test_oracle_binary_case(self):
        result = exact_final_kl_projection(
            torch.tensor([0.5, 0.5]), torch.tensor([0.8, 0.2]), 0.1
        )
        self.assertAlmostEqual(result.kl, 0.1, places=10)
        self.assertAlmostEqual(result.output.sum().item(), 1, places=12)

    def test_oracle_bounds_reference_overlap(self):
        p, q = pairs(16)
        result = project_reference(p, q, 0.1)
        overlap = torch.minimum(result.distribution(p, q), q).sum(-1)
        for i in range(8):
            oracle = exact_final_kl_projection(p[i], q[i], 0.1)
            self.assertLessEqual(overlap[i].item(), oracle.overlap + 5e-5)


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("triton") is not None,
    "CUDA/Triton not available",
)
class CUDATests(unittest.TestCase):
    def test_triton_matches_reference(self):
        for vocab in (8, 64, 6761):
            p, q = (x.cuda() for x in pairs(vocab))
            for budget in (1e-6, 0.05, 0.4, 2.0):
                expected = project_reference(p, q, budget)
                actual = project_triton(p, q, budget)
                self.assertTrue(torch.equal(actual.feasible, expected.feasible))
                self.assertTrue(torch.equal(actual.fallback, expected.fallback))
                torch.testing.assert_close(
                    actual.distribution(p, q),
                    expected.distribution(p, q),
                    atol=5e-6,
                    rtol=2e-4,
                )
                torch.testing.assert_close(actual.kl, expected.kl, atol=5e-6, rtol=2e-4)

    def test_cuda_graph(self):
        p, q = (x.cuda() for x in pairs(64))
        for _ in range(3):
            expected = project_triton(p, q, 0.4)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = project_triton(p, q, 0.4)
        graph.replay()
        torch.testing.assert_close(actual.lower, expected.lower)
        torch.testing.assert_close(actual.upper, expected.upper)


if __name__ == "__main__":
    unittest.main()
