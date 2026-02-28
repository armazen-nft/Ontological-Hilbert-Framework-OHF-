"""Simple 3-agent OHF consensus prototype."""

import numpy as np

from ohf import OHFGovernance, OHFSubspace


if __name__ == "__main__":
    agents = [OHFSubspace(4, 4, seed=42 + i) for i in range(3)]
    gov = OHFGovernance(3, 4)

    initial_public = sum(np.sum(np.abs(a.get_perp()) ** 2) for a in agents)
    print(f"Energia pública inicial: {initial_public:.16f}")

    for _ in range(20):
        gov.apply_gov(agents)

    final_public = sum(np.sum(np.abs(a.get_perp()) ** 2) for a in agents)
    delta = abs(final_public - initial_public)
    mean_phi_norm = gov.phi_operator_norms().mean()

    print(f"Energia pública final:   {final_public:.16f}")
    print(f"Variação pública:        {delta:.16e}")
    print(f"Norma média de Phi_ij:   {mean_phi_norm:.16f}")
