"""
eSSVI (extended SSVI) per-slice total implied variance.

Reference
---------
Gatheral, J. & Jacquier, A. (2014). "Arbitrage-free SVI volatility surfaces."
*Quantitative Finance*, 14(1), 59–71.

Formula
-------
For a single expiry slice with ATM total variance θ, correlation ρ, and
curvature φ:

    w(k) = ½θ · (1 + ρφk/√θ + √((φk/√θ + ρ)² + (1 − ρ²)))

This is the per-slice version of the Extended SSVI (eSSVI) parametrisation,
in which the curvature function ψ(θ) = φ is treated as a constant for each
slice independently.
"""

from __future__ import annotations

import numpy as np
from numpy import ndarray


def essvi_total_var(
    k: ndarray,
    theta: float,
    rho: float,
    phi: float,
) -> ndarray:
    """
    eSSVI total implied variance w(k) for a single expiry slice.

        w(k) = ½θ · (1 + ρφk/√θ + √((φk/√θ + ρ)² + (1 − ρ²)))

    Parameters
    ----------
    k : array_like
        Log-moneyness k = log(F/K).  Positive k corresponds to OTM calls.
    theta : float
        ATM total implied variance θ = σ_ATM² · T  (θ > 0).
    rho : float
        Correlation parameter |ρ| < 1.
    phi : float
        Smile curvature φ > 0  (controls the overall width of the smile).

    Returns
    -------
    ndarray
        Total implied variance w(k) ≥ 0 on the same shape as k.

    Raises
    ------
    ValueError
        If theta ≤ 0, |rho| ≥ 1, or phi ≤ 0.

    Notes
    -----
    The model reduces to the SVI raw parametrisation when φ and ρ are
    held fixed across all maturities.
    """
    if theta <= 0.0:
        raise ValueError(f"theta must be positive, got {theta!r}")
    if abs(rho) >= 1.0:
        raise ValueError(f"|rho| must be strictly less than 1, got {rho!r}")
    if phi <= 0.0:
        raise ValueError(f"phi must be positive, got {phi!r}")

    k = np.asarray(k, dtype=float)
    sqrt_theta = np.sqrt(theta)
    x = phi * k / sqrt_theta                     # dimensionless moneyness
    discriminant = (x + rho) ** 2 + (1.0 - rho ** 2)
    return 0.5 * theta * (1.0 + rho * x + np.sqrt(discriminant))
