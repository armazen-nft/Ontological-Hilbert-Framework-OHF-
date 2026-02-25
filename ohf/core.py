from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import svd


@dataclass
class OHFSubspace:
    """Represents H_i = H_{i,perp} ⊕ H_{i,sim} for one agent.

    The first ``dim_perp`` coordinates are public (⊥) and the remaining
    ``dim_sim`` coordinates are private/correlated (∼).
    """

    dim_perp: int
    dim_sim: int
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.dim_perp < 0 or self.dim_sim <= 0:
            raise ValueError("dim_perp must be >= 0 and dim_sim must be > 0")
        self.dim_total = self.dim_perp + self.dim_sim

        rng = np.random.default_rng(self.seed)
        self.state = rng.normal(size=self.dim_total) + 1j * rng.normal(size=self.dim_total)
        self.state = self.state.astype(np.complex128)
        self.state /= np.linalg.norm(self.state)

    def get_perp(self) -> np.ndarray:
        """Return only the public component as a full-sized vector."""
        perp = np.zeros(self.dim_total, dtype=np.complex128)
        perp[: self.dim_perp] = self.state[: self.dim_perp]
        return perp

    def get_sim(self) -> np.ndarray:
        """Return a copy of the private component."""
        return self.state[self.dim_perp :].copy()

    def update_sim(self, new_sim: np.ndarray) -> None:
        """Update only H_∼, preserving the previous private norm.

        This guarantees public-layer invariance because H_⊥ is untouched,
        while keeping private-layer energy stable for each local update.
        """
        new_sim = np.asarray(new_sim, dtype=np.complex128)
        if new_sim.shape != (self.dim_sim,):
            raise ValueError(f"new_sim must have shape ({self.dim_sim},)")

        current_norm = np.linalg.norm(self.get_sim())
        norm_new = np.linalg.norm(new_sim)
        if norm_new > 1e-12:
            new_sim = (new_sim / norm_new) * current_norm
        self.state[self.dim_perp :] = new_sim


class OHFGovernance:
    """Implements fractal governance operator Φ_gov over private subspaces."""

    def __init__(
        self,
        num_agents: int,
        dim_sim: int,
        phi_inv: float = 0.618034,
        seed: int | None = None,
    ) -> None:
        if num_agents <= 0:
            raise ValueError("num_agents must be > 0")
        if dim_sim <= 0:
            raise ValueError("dim_sim must be > 0")

        self.num_agents = num_agents
        self.dim_sim = dim_sim
        self.phi_inv = phi_inv

        # Generic fractal matrix based on agent graph distance in a chain:
        # G_ij = phi_inv ** |i - j|.
        idx = np.arange(num_agents)
        self.G = phi_inv ** np.abs(idx[:, None] - idx[None, :])

        rng = np.random.default_rng(seed)
        self.Phi: dict[tuple[int, int], np.ndarray] = {}
        for i in range(num_agents):
            for j in range(num_agents):
                m = rng.normal(size=(dim_sim, dim_sim)) + 1j * rng.normal(size=(dim_sim, dim_sim))
                self.Phi[(i, j)] = project_operator_norm(m, max_norm=1.0)

    def apply_gov(self, agents: list[OHFSubspace]) -> list[OHFSubspace]:
        """Apply governance coupling over private channels only."""
        if len(agents) != self.num_agents:
            raise ValueError("agents length must equal num_agents")

        sims = [a.get_sim() for a in agents]
        new_sims: list[np.ndarray] = []

        for i in range(self.num_agents):
            new_sim_i = np.zeros(self.dim_sim, dtype=np.complex128)
            for j in range(self.num_agents):
                new_sim_i += self.G[i, j] * (self.Phi[(i, j)] @ sims[j])
            new_sims.append(new_sim_i)

        for i, ns in enumerate(new_sims):
            agents[i].update_sim(ns)

        return agents


LossFn = Callable[[dict[tuple[int, int], np.ndarray]], float]


def project_operator_norm(m: np.ndarray, max_norm: float = 1.0) -> np.ndarray:
    """Project a matrix onto operator norm ball via SVD clipping."""
    u, s, vt = svd(m, full_matrices=False)
    s = np.clip(s, 0.0, max_norm)
    return u @ np.diag(s) @ vt


def sgd_project_phi(
    phi_dict: dict[tuple[int, int], np.ndarray],
    loss_fn: LossFn,
    eta: float = 0.01,
    max_norm: float = 1.0,
    steps: int = 100,
    grad_fn: Callable[[dict[tuple[int, int], np.ndarray]], dict[tuple[int, int], np.ndarray]] | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Algorithm 1: SGD + proximal projection for Φ_ij matrices.

    ``grad_fn`` is optional to keep the function backend-agnostic. If omitted,
    the function still runs projection steps and evaluates ``loss_fn``.
    """
    for _ in range(steps):
        _ = loss_fn(phi_dict)
        grads = grad_fn(phi_dict) if grad_fn else {k: np.zeros_like(v) for k, v in phi_dict.items()}

        for key, m in phi_dict.items():
            updated = m - eta * grads[key]
            phi_dict[key] = project_operator_norm(updated, max_norm=max_norm)

    return phi_dict
