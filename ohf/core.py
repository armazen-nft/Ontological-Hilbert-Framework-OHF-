"""Core primitives for the Ontological Hilbert Framework (OHF)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import svd


@dataclass
class OHFSubspace:
    """Represents ``H_i = H_{i\perp} ⊕ H_{i\sim}`` for one agent."""

    dim_perp: int
    dim_sim: int
    seed: int = 42
    state: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.dim_total = self.dim_perp + self.dim_sim
        self.state = rng.normal(size=self.dim_total) + 1j * rng.normal(size=self.dim_total)
        self.state = self.state.astype(complex)
        self.state /= np.linalg.norm(self.state)

    def get_perp(self) -> np.ndarray:
        """Returns public vector with only the first ``dim_perp`` coefficients."""
        perp = np.zeros(self.dim_total, dtype=complex)
        perp[: self.dim_perp] = self.state[: self.dim_perp]
        return perp

    def get_sim(self) -> np.ndarray:
        """Returns a copy of private coordinates in ``H_sim``."""
        return self.state[self.dim_perp :].copy()

    def update_sim(self, new_sim: np.ndarray) -> None:
        """Updates private coordinates while preserving private norm."""
        old_norm = np.linalg.norm(self.get_sim())
        norm_new = np.linalg.norm(new_sim)
        if norm_new > 1e-12:
            new_sim = (new_sim / norm_new) * old_norm
        self.state[self.dim_perp :] = new_sim


@dataclass
class OHFGovernance:
    """Fractal governance operator over agent private subspaces."""

    num_agents: int
    dim_sim: int
    phi_inv: float = 0.618034
    seed: int = 7
    G: np.ndarray = field(init=False)
    Phi: Dict[Tuple[int, int], np.ndarray] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.G = self._build_fractal_matrix()
        self.Phi = self._initialize_phi()

    def _build_fractal_matrix(self) -> np.ndarray:
        """Builds G with coefficients ``phi^{-d(i,j)}`` using founder-at-zero distance."""
        G = np.ones((self.num_agents, self.num_agents), dtype=float)
        for i in range(self.num_agents):
            for j in range(self.num_agents):
                if i == 0 or j == 0:
                    G[i, j] = 1.0 if i == j else self.phi_inv
                else:
                    G[i, j] = 1.0
        return G

    def _initialize_phi(self) -> Dict[Tuple[int, int], np.ndarray]:
        rng = np.random.default_rng(self.seed)
        phi: Dict[Tuple[int, int], np.ndarray] = {}
        for i in range(self.num_agents):
            for j in range(self.num_agents):
                M = rng.normal(size=(self.dim_sim, self.dim_sim)) + 1j * rng.normal(
                    size=(self.dim_sim, self.dim_sim)
                )
                U, S, Vh = svd(M, full_matrices=False)
                S = np.clip(S, 0, 1.0)
                phi[(i, j)] = U @ np.diag(S) @ Vh
        return phi

    def apply_gov(self, agents: List[OHFSubspace]) -> List[OHFSubspace]:
        """Applies governance in private subspaces only, preserving public layer."""
        if len(agents) != self.num_agents:
            raise ValueError("Number of agents must match governance matrix size.")

        sims = [agent.get_sim() for agent in agents]
        new_sims = []

        for i in range(self.num_agents):
            new_sim_i = np.zeros(self.dim_sim, dtype=complex)
            for j in range(self.num_agents):
                new_sim_i += self.G[i, j] * (self.Phi[(i, j)] @ sims[j])
            new_sims.append(new_sim_i)

        for i, new_sim in enumerate(new_sims):
            agents[i].update_sim(new_sim)

        return agents

    def phi_operator_norms(self) -> np.ndarray:
        """Returns the largest singular value of each ``Phi_ij``."""
        return np.array([np.linalg.svdvals(M)[0] for M in self.Phi.values()])
