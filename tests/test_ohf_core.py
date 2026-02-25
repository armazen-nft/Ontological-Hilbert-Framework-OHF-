import numpy as np

from ohf import OHFGovernance, OHFSubspace, sgd_project_phi


def test_public_layer_invariance_under_governance():
    agents = [OHFSubspace(4, 4, seed=100 + i) for i in range(3)]
    gov = OHFGovernance(3, 4, seed=123)

    initial_public = sum(np.sum(np.abs(a.get_perp()) ** 2) for a in agents)
    for _ in range(20):
        gov.apply_gov(agents)
    final_public = sum(np.sum(np.abs(a.get_perp()) ** 2) for a in agents)

    assert abs(final_public - initial_public) < 1e-12


def test_operator_norm_projection_bound():
    gov = OHFGovernance(3, 4, seed=123)
    max_norm = max(np.linalg.norm(m, ord=2) for m in gov.Phi.values())
    assert max_norm <= 1.0 + 1e-10


def test_sgd_projection_keeps_bound():
    rng = np.random.default_rng(1)
    phi = {(0, 0): rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))}

    def loss_fn(_):
        return 0.0

    def grad_fn(current):
        return {(0, 0): np.ones_like(current[(0, 0)]) * (2.0 + 1j)}

    updated = sgd_project_phi(phi, loss_fn, eta=0.1, max_norm=1.0, steps=10, grad_fn=grad_fn)
    assert np.linalg.norm(updated[(0, 0)], ord=2) <= 1.0 + 1e-10
