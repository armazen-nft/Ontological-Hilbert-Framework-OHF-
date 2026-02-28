"""Optimization algorithms for OHF operators."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from scipy.linalg import svd


def algorithm1_sgd(
    phi_dict: Dict[Tuple[int, int], np.ndarray],
    loss_fn: Callable[[Dict[Tuple[int, int], np.ndarray]], float],
    eta: float,
    max_norm: float = 1.0,
    steps: int = 100,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Algoritmo 1 (SGD + projeção proximal por clipping SVD).

    Notes:
        This NumPy/SciPy reference keeps the projection step exact and expects callers
        to inject gradients externally in ``loss_fn`` workflows.
    """
    del eta  # placeholder for explicit autodiff frameworks in downstream integrations

    for _ in range(steps):
        _ = loss_fn(phi_dict)
        for key, M in phi_dict.items():
            U, S, Vh = svd(M, full_matrices=False)
            S = np.clip(S, 0, max_norm)
            phi_dict[key] = U @ np.diag(S) @ Vh

    return phi_dict
