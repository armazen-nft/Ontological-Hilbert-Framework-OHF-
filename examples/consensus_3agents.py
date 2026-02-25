"""Minimal OHF multi-agent prototype (3 agents)."""

import numpy as np

from ohf import OHFGovernance, OHFSubspace


if __name__ == "__main__":
    agents = [OHFSubspace(4, 4, seed=100 + i) for i in range(3)]
    gov = OHFGovernance(3, 4, seed=123)

    initial_public = sum(np.sum(np.abs(a.get_perp()) ** 2) for a in agents)
    print(f"Energia pública inicial: {initial_public:.16f}")

    for _ in range(20):
        gov.apply_gov(agents)

    final_public = sum(np.sum(np.abs(a.get_perp()) ** 2) for a in agents)
    print(f"Energia pública final:   {final_public:.16f}")
    print(f"Variação pública: {abs(final_public - initial_public):.16f}")

    mean_phi_norm = np.mean([np.linalg.norm(m, ord=2) for m in gov.Phi.values()])
    print(f"Norma média dos Phi_ij: {mean_phi_norm:.16f}")
