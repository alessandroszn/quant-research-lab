r"""Bartlett-kernel long-run covariance, shared by the HAC tests (design note 13.1).

For centred rows :math:`y_t` (``n`` x ``k``) and ``L`` lags,
:math:`\hat\Psi=\hat\Gamma_0+\sum_{j=1}^{L}\big(1-\tfrac{j}{L+1}\big)(\hat\Gamma_j+\hat\Gamma_j^\top)`
with :math:`\hat\Gamma_j=\tfrac1n\sum_{t>j}y_t y_{t-j}^\top`: no small-sample scaling, as in
Ledoit and Wolf (2008). Callers check their inputs; this helper only computes.
"""

from __future__ import annotations

import numpy as np

__all__ = ["bartlett_covariance"]


def bartlett_covariance(centred: np.ndarray, *, lags: int) -> np.ndarray:
    """Return the Bartlett long-run covariance (``k`` x ``k``) of centred rows ``n`` x ``k``."""
    n = centred.shape[0]
    psi: np.ndarray = centred.T @ centred / n
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = centred[lag:].T @ centred[:-lag] / n
        psi = psi + weight * (gamma + gamma.T)
    return psi
