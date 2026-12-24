"""The bivariate normal distribution by Genz's (2004) algorithm, accurate to about 1e-15.

Compound options (17.4) and partial-time barriers (21.4) are written with it.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from qrlab.core.errors import ValidationError

__all__ = ["bivariate_normal"]

_GAUSS = {
    6: ((0.1713244923791705, 0.3607615730481384, 0.4679139345726904),
        (0.9324695142031522, 0.6612093864662647, 0.2386191860831970)),
    12: ((0.04717533638651177, 0.1069393259953183, 0.1600783285433464, 0.2031674267230659,
          0.2334925365383547, 0.2491470458134029),
         (0.9815606342467191, 0.9041172563704750, 0.7699026741943050, 0.5873179542866171,
          0.3678314989981802, 0.1252334085114692)),
    20: ((0.01761400713915212, 0.04060142980038694, 0.06267204833410906, 0.08327674157670475,
          0.1019301198172404, 0.1181945319615184, 0.1316886384491766, 0.1420961093183821,
          0.1491729864726037, 0.1527533871307259),
         (0.9931285991850949, 0.9639719272779138, 0.9122344282513259, 0.8391169718222188,
          0.7463319064601508, 0.6360536807265150, 0.5108670019508271, 0.3737060887154196,
          0.2277858511416451, 0.07652652113349733)),
}  # fmt: skip
"""Gauss-Legendre half-weights and half-points on [-1, 1], as Genz tabulates them."""


def _upper(h: float, k: float, rho: float) -> float:
    """Return P(X > h, Y > k) for standard normals with correlation ``rho`` (Genz's BVNU)."""
    if rho == 0.0:
        return float(ndtr(-h) * ndtr(-k))
    size = 6 if abs(rho) < 0.3 else 12 if abs(rho) < 0.75 else 20
    half_w, half_x = (np.array(v) for v in _GAUSS[size])
    w = np.concatenate([half_w, half_w])
    x = np.concatenate([1.0 - half_x, 1.0 + half_x])
    hk = h * k
    tp = 2.0 * math.pi
    if abs(rho) < 0.925:
        hs = (h * h + k * k) / 2.0
        asr = math.asin(rho) / 2.0
        sn = np.sin(asr * x)
        bvn = float(np.exp((sn * hk - hs) / (1.0 - sn * sn)) @ w)
        return bvn * asr / tp + float(ndtr(-h) * ndtr(-k))
    if rho < 0:
        k, hk = -k, -hk
    bvn = 0.0
    if abs(rho) < 1.0:
        a_s = 1.0 - rho * rho
        a = math.sqrt(a_s)
        bs = (h - k) ** 2
        asr = -(bs / a_s + hk) / 2.0
        c = (4.0 - hk) / 8.0
        d = (12.0 - hk) / 80.0
        if asr > -100.0:
            bvn = a * math.exp(asr) * (1 - c * (bs - a_s) * (1 - d * bs) / 3 + c * d * a_s * a_s)
        if hk > -100.0:
            b = math.sqrt(bs)
            sp = math.sqrt(tp) * float(ndtr(-b / a))
            bvn -= math.exp(-hk / 2.0) * sp * b * (1 - c * bs * (1 - d * bs) / 3)
        a /= 2.0
        xs = (a * x) ** 2
        asr_v = -(bs / xs + hk) / 2.0
        keep = asr_v > -100.0
        xs, asr_v, wk = xs[keep], asr_v[keep], w[keep]
        sp_v = 1.0 + c * xs * (1.0 + 5.0 * d * xs)
        rs = np.sqrt(1.0 - xs)
        ep = np.exp(-(hk / 2.0) * xs / (1.0 + rs) ** 2) / rs
        bvn = (a * float((np.exp(asr_v) * (sp_v - ep)) @ wk) - bvn) / tp
    if rho > 0:
        bvn += float(ndtr(-max(h, k)))
    elif h >= k:
        bvn = -bvn
    else:
        gap = float(ndtr(k) - ndtr(h)) if h < 0 else float(ndtr(-h) - ndtr(-k))
        bvn = gap - bvn
    return max(0.0, min(1.0, bvn))


def bivariate_normal(a: float, b: float, rho: float) -> float:
    """Return P(X <= a, Y <= b) for standard normals with correlation ``rho``.

    Genz's (2004) algorithm (Drezner and Wesolowsky's method with Gauss-Legendre points),
    accurate to about 1e-15; ``a`` and ``b`` may be infinite.
    """
    if not (math.isfinite(rho) and -1.0 <= rho <= 1.0):
        raise ValidationError(f"a correlation must be between -1 and 1, got {rho}")
    if a == -math.inf or b == -math.inf:
        return 0.0
    if a == math.inf:
        return float(ndtr(b))
    if b == math.inf:
        return float(ndtr(a))
    return _upper(-a, -b, rho)
