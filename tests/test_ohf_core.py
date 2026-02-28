import numpy as np

from ohf import OHFGovernance, OHFSubspace


def test_public_invariance_under_governance():
    agents = [OHFSubspace(4, 4, seed=10 + i) for i in range(3)]
    gov = OHFGovernance(3, 4, seed=11)

    initial = sum(np.sum(np.abs(a.get_perp()) ** 2) for a in agents)
    for _ in range(20):
        gov.apply_gov(agents)
    final = sum(np.sum(np.abs(a.get_perp()) ** 2) for a in agents)

    assert np.isclose(initial, final, atol=1e-12)


def test_phi_operator_norms_clipped_to_one():
    gov = OHFGovernance(3, 4, seed=11)
    norms = gov.phi_operator_norms()
    assert np.all(norms <= 1.0 + 1e-12)
