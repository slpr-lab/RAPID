"""Distribution reconstruction and fixed-setting solver helpers for tests."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Projection:
    lower: torch.Tensor
    upper: torch.Tensor
    feasible: torch.Tensor
    status: torch.Tensor
    kl: torch.Tensor

    @property
    def fallback(self) -> torch.Tensor:
        return (self.status < 0) | (self.status == 2)

    def distribution(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Reconstruct R for diagnostics, not the production accept path."""
        p, q = p.float(), q.float()
        result = torch.minimum(
            torch.maximum(q, self.lower.unsqueeze(-1) * p), self.upper.unsqueeze(-1) * p
        )
        return torch.where(self.feasible.unsqueeze(-1), q, result)

    def acceptance(self, p_x: torch.Tensor, q_x: torch.Tensor) -> torch.Tensor:
        """Selected-token acceptance; each input has the bounds' row shape."""
        p_x, q_x = p_x.float(), q_x.float()
        positive = q_x > 0
        denominator = torch.where(positive, q_x, 1.0)
        acceptance = (self.upper * p_x / denominator).clamp(0, 1)
        return torch.where(self.feasible | ~positive, 1.0, acceptance)

    def residual(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Normalized rejection residual; zero rows mean rejection is impossible.

        In a runtime, call only on rejected rows, using their lower bounds.
        """
        weights = (self.lower.unsqueeze(-1) * p.float() - q.float()).clamp_min(0)
        weights = torch.where(self.feasible.unsqueeze(-1), 0.0, weights)
        mass = weights.sum(-1, keepdim=True)
        return weights / torch.where(mass > 0, mass, 1.0)


def project_reference(p, q, budget):
    from _reference import solve

    return Projection(*solve(p.float(), q.float(), budget, 3, 3))


def project_triton(p, q, budget):
    from _dense import solve

    return Projection(*solve(p.float(), q.float(), budget, 3, 3))
