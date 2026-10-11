"""Synthetic MRV2 layout tests; these are not end-to-end engine benchmarks."""

import importlib.util
import unittest
from types import SimpleNamespace

import torch
from _probability import project_triton


class DraftGraphConfigTests(unittest.TestCase):
    def test_batch_one_decode_has_full_graph_without_mutating_target(self):
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

        from rapid.integrations.drafter import _decode_graph_config

        config = SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[4, 8], max_cudagraph_capture_size=8
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=1),
        )
        decode = _decode_graph_config(config, 3)
        self.assertEqual(decode.compilation_config.cudagraph_capture_sizes, [1])
        self.assertEqual(decode.compilation_config.max_cudagraph_capture_size, 1)
        self.assertEqual(config.compilation_config.cudagraph_capture_sizes, [4, 8])
        self.assertEqual(config.compilation_config.max_cudagraph_capture_size, 8)

        manager = CudaGraphManager.__new__(CudaGraphManager)
        manager.compilation_config = decode.compilation_config
        manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        manager.decode_query_len = 1
        manager.max_num_reqs = 1
        manager.lora_capture_cases = [0]
        manager._capture_descs = {}
        manager._candidates = {}
        manager._init_candidates()
        self.assertEqual(manager._capture_descs[CUDAGraphMode.FULL][0].num_tokens, 1)

    def test_decode_sizes_use_request_count_for_other_gammas(self):
        from rapid.integrations.drafter import _decode_graph_config

        for gamma in (2, 3, 6):
            width = gamma + 1
            config = SimpleNamespace(
                compilation_config=SimpleNamespace(
                    cudagraph_capture_sizes=[width, 2 * width, 4 * width],
                    max_cudagraph_capture_size=4 * width,
                ),
                scheduler_config=SimpleNamespace(max_num_seqs=2),
            )
            decode = _decode_graph_config(config, gamma)
            self.assertEqual(decode.compilation_config.cudagraph_capture_sizes, [1, 2])


def native_fixture(vocab=64, states=3, gamma=3):
    rng = torch.Generator().manual_seed(27)
    target = torch.randn(states * (gamma + 1), vocab, generator=rng).cuda()
    draft = torch.randn(states, gamma, vocab, generator=rng).cuda()
    target[1, vocab // 4 :] = -float("inf")
    draft[0, 1, vocab // 2 :] = -float("inf")
    mapping = torch.arange(states, device="cuda", dtype=torch.int32).repeat_interleave(
        gamma + 1
    )
    positions = torch.arange(gamma + 1, device="cuda", dtype=torch.int32).repeat(states)
    draft_rows = draft[mapping.long(), positions.clamp(max=gamma - 1).long()]
    # Exercise multiple vocabulary blocks and an all-masked partial block.
    blocks = 3
    width = (vocab + blocks - 1) // blocks

    def statistics(logits):
        padded = torch.nn.functional.pad(
            logits, (0, width * blocks - vocab), value=-float("inf")
        )
        grouped = padded.reshape(logits.shape[0], blocks, width)
        maximum = grouped.max(-1).values
        summed = torch.where(
            torch.isfinite(maximum),
            (grouped - maximum.unsqueeze(-1)).exp().sum(-1),
            0.0,
        )
        return maximum, summed

    target_max, target_sum = statistics(target)
    draft_max, draft_sum = statistics(draft_rows)
    temperature = torch.ones(states, device="cuda")
    return {
        "target": target,
        "draft": draft,
        "draft_rows": draft_rows,
        "mapping": mapping,
        "positions": positions,
        "temperature": temperature,
        "target_max": target_max,
        "target_sum": target_sum,
        "draft_max": draft_max,
        "draft_sum": draft_sum,
        "gamma": gamma,
        "blocks": blocks,
    }


def launch_native(inputs, budget, kernel=None):
    import triton

    if kernel is None:
        from rapid.integrations.mrv2 import fused_projection_kernel as kernel
    p, q = inputs["target"], inputs["draft"]
    rows, vocab = p.shape
    lower, upper, kl = (torch.empty(rows, device=p.device) for _ in range(3))
    feasible, status = (
        torch.empty(rows, device=p.device, dtype=torch.int32) for _ in range(2)
    )
    kernel[(rows,)](
        lower,
        upper,
        feasible,
        status,
        kl,
        p,
        p.stride(0),
        inputs["target_max"],
        inputs["target_max"].stride(0),
        inputs["target_sum"],
        inputs["target_sum"].stride(0),
        q,
        q.stride(0),
        q.stride(1),
        inputs["draft_max"],
        inputs["draft_max"].stride(0),
        inputs["draft_sum"],
        inputs["draft_sum"].stride(0),
        inputs["mapping"],
        inputs["positions"],
        inputs["temperature"],
        vocab,
        inputs["blocks"],
        FINAL_KL_BUDGET=budget,
        NUM_SPECULATIVE_STEPS=inputs["gamma"],
        BLOCK_SIZE=triton.next_power_of_2(vocab),
        PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(inputs["blocks"]),
        num_warps=8,
    )
    return lower, upper, feasible.bool(), status, kl


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("triton") is not None,
    "CUDA/Triton not available",
)
class MRV2Tests(unittest.TestCase):
    def test_native_logsumexp_and_dense_kernel_agree(self):
        for vocab in (64, 6761):
            inputs = native_fixture(vocab)
            p = inputs["target"].softmax(-1)
            q = inputs["draft_rows"].softmax(-1)
            active = inputs["positions"] < inputs["gamma"]
            for budget in (0.05, 0.4, 2.0):
                lower, upper, feasible, status, kl = launch_native(inputs, budget)
                expected = project_triton(p, q, budget)
                torch.testing.assert_close(
                    lower[active], expected.lower[active], atol=2e-4, rtol=2e-4
                )
                torch.testing.assert_close(
                    upper[active], expected.upper[active], atol=2e-4, rtol=2e-4
                )
                torch.testing.assert_close(
                    kl[active], expected.kl[active], atol=2e-5, rtol=2e-4
                )
                self.assertTrue(
                    torch.equal(feasible[active], expected.feasible[active])
                )
                self.assertTrue(torch.equal(status[active], expected.status[active]))
                self.assertTrue((lower[~active] == 1).all())
                self.assertTrue((upper[~active] == 1).all())
                self.assertFalse(feasible[~active].any())

    def test_zero_budget_and_greedy_bypass(self):
        inputs = native_fixture()
        lower, upper, feasible, status, kl = launch_native(inputs, 0)
        self.assertTrue((lower == 1).all() and (upper == 1).all())
        self.assertFalse(feasible.any())
        self.assertTrue((kl == 0).all())
        inputs["temperature"][1] = 0
        lower, upper, feasible, status, kl = launch_native(inputs, 0.4)
        rows = inputs["mapping"] == 1
        self.assertTrue((lower[rows] == 1).all() and (upper[rows] == 1).all())
        self.assertFalse(feasible[rows].any())
        self.assertTrue((status[rows] == 0).all())
        self.assertTrue((kl[rows] == 0).all())


if __name__ == "__main__":
    unittest.main()
