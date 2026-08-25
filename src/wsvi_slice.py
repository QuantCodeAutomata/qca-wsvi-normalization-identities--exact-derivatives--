"""
WSVISlice: a single tenor slice of the WSVI (Weighted Smile Volatility
Interpolation) parametric implied-volatility surface.

Model structure
---------------
Given an ATM volatility σ₀ and expiry T, define:

    ϖ = σ₀√T    (ATM standard deviation in log-moneyness units)
    θ = ϖ²      (ATM total implied variance)
    z = k / ϖ   (standardised log-moneyness)

The shape function and total implied variance are:

    P(z) = 1 + s·z + Σⱼ aⱼ · φ_{nⱼ,εⱼ}(z/λⱼ)
    A(z) = P(z) / 2
    Q(z) = c·z² / 2
    B(z) = √(A(z)² + Q(z))
    f(z) = A(z) + B(z)
    w(k) = θ · f(k/ϖ)

Normalisation conditions at z = 0
-----------------------------------
    f(0) = 1,    f'(0) = s,    f''(0) = c + Σ_{j: nⱼ=1} aⱼ/λⱼ²

Derivatives (z-space)
---------------------
    A'  = P'/2
    B'  = (A·P' + c·z) / (2B)
    f'  = P'/2  +  (A·P' + c·z) / (2B)

    f'' = f/(2B) · P''  +  c·(P − z·P')² / (8B³)

k-space chain rule
------------------
    dw/dk   = (θ/ϖ)  · f'(z)
    d²w/dk² = (θ/ϖ²) · f''(z)
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
from numpy import ndarray

from basis import phi_n_eps, phi_n_eps_prime, phi_n_eps_double_prime


class WSVISlice:
    """
    A single tenor slice of the WSVI parametric implied-variance surface.

    Parameters
    ----------
    sigma_0 : float
        ATM volatility σ₀ > 0  (annualised, in consistent units with T).
    T : float
        Expiry in years, T > 0.
    s : float
        Skew coefficient.  f'(0) = s.
    c : float
        Convexity coefficient.  f''(0) ≈ c.  Should satisfy c ≥ 0 for
        butterfly-arbitrage freedom; a warning is raised if c < 0.
    m : int, optional
        Number of basis atoms.  Inferred from ``a`` when omitted.
    a : sequence of float, optional
        Amplitudes {aⱼ}ⱼ for each basis atom.
    n : sequence of int, optional
        Orders {nⱼ}ⱼ ≥ 1 for each basis atom.
    lam : sequence of float, optional
        Bandwidth scales {λⱼ}ⱼ > 0 for each basis atom.
    eps : sequence of float, optional
        Asymmetry parameters {εⱼ}ⱼ ∈ {−1, 0, +1} for each basis atom.

    Attributes
    ----------
    varsigma : float
        ϖ = σ₀√T.
    theta : float
        θ = ϖ².
    m : int
        Number of basis atoms.
    a, lam, eps : ndarray
        Per-atom amplitudes, scales, and asymmetry coefficients.
    n : list of int
        Per-atom orders.
    """

    def __init__(
        self,
        sigma_0: float,
        T: float,
        s: float,
        c: float,
        m: int = 0,
        a: Sequence[float] = (),
        n: Sequence[int] = (),
        lam: Sequence[float] = (),
        eps: Sequence[float] = (),
    ) -> None:
        if sigma_0 <= 0:
            raise ValueError(f"sigma_0 must be positive, got {sigma_0!r}")
        if T <= 0:
            raise ValueError(f"T must be positive, got {T!r}")
        if c < 0:
            warnings.warn(
                f"c = {c} < 0; this may introduce butterfly arbitrage.",
                UserWarning,
                stacklevel=2,
            )

        n_atoms = len(a)
        if not (len(lam) == len(n) == len(eps) == n_atoms):
            raise ValueError(
                "a, lam, n, and eps must all have the same length; "
                f"got lengths {len(a)}, {len(lam)}, {len(n)}, {len(eps)}."
            )

        self.sigma_0: float = float(sigma_0)
        self.T: float = float(T)
        self.s: float = float(s)
        self.c: float = float(c)

        # Primary short names matching the mathematical notation.
        self.a: ndarray = np.asarray(a, dtype=float)
        self.lam: ndarray = np.asarray(lam, dtype=float)
        self.n: list[int] = [int(ni) for ni in n]
        self.eps: ndarray = np.asarray(eps, dtype=float)
        self.m: int = n_atoms

        # Longer aliases kept for readability in docstrings / external code.
        self.amplitudes = self.a
        self.scales = self.lam
        self.orders = self.n
        self.sides = self.eps

        self.varsigma: float = float(sigma_0) * float(np.sqrt(T))
        self.theta: float = self.varsigma ** 2

    # ------------------------------------------------------------------
    # Log-moneyness normalisation
    # ------------------------------------------------------------------

    def z_from_k(self, k: ndarray) -> ndarray:
        """Standardised log-moneyness z = k / ϖ."""
        return np.asarray(k, dtype=float) / self.varsigma

    # ------------------------------------------------------------------
    # Shape-function building blocks  (z-space)
    # ------------------------------------------------------------------

    def P(self, z: ndarray) -> ndarray:
        """
        Shape polynomial P(z) = 1 + s·z + Σⱼ aⱼ · φ_{nⱼ,εⱼ}(z/λⱼ).

        P(0) = 1 by construction (every basis atom vanishes at the origin).
        """
        z = np.asarray(z, dtype=float)
        val = 1.0 + self.s * z
        for a_j, lam_j, n_j, eps_j in zip(self.a, self.lam, self.n, self.eps):
            val = val + a_j * phi_n_eps(z / lam_j, n_j, eps_j)
        return val

    def P_prime(self, z: ndarray) -> ndarray:
        """
        First z-derivative P'(z) = s + Σⱼ (aⱼ/λⱼ) · φ'_{nⱼ,εⱼ}(z/λⱼ).

        P'(0) = s  (all atom derivatives vanish at the origin).
        """
        z = np.asarray(z, dtype=float)
        val = np.full(np.shape(z), self.s)
        for a_j, lam_j, n_j, eps_j in zip(self.a, self.lam, self.n, self.eps):
            val = val + (a_j / lam_j) * phi_n_eps_prime(z / lam_j, n_j, eps_j)
        return val

    def P_double_prime(self, z: ndarray) -> ndarray:
        """
        Second z-derivative P''(z) = Σⱼ (aⱼ/λⱼ²) · φ''_{nⱼ,εⱼ}(z/λⱼ).

        P''(0) = Σ_{j: nⱼ=1} aⱼ/λⱼ².
        """
        z = np.asarray(z, dtype=float)
        val = np.zeros(np.shape(z))
        for a_j, lam_j, n_j, eps_j in zip(self.a, self.lam, self.n, self.eps):
            val = val + (a_j / lam_j ** 2) * phi_n_eps_double_prime(z / lam_j, n_j, eps_j)
        return val

    def Q(self, z: ndarray) -> ndarray:
        """Quadratic term Q(z) = ½c·z²."""
        z = np.asarray(z, dtype=float)
        return 0.5 * self.c * z * z

    def A(self, z: ndarray) -> ndarray:
        """Level function A(z) = P(z)/2."""
        return 0.5 * self.P(z)

    def radicand(self, z: ndarray) -> ndarray:
        """Radicand r(z) = A(z)² + Q(z)  (must be ≥ 0 for real B)."""
        Az = self.A(z)
        return Az * Az + self.Q(z)

    def B(self, z: ndarray) -> ndarray:
        """
        Square-root term B(z) = √(A(z)² + Q(z)).

        Returns NaN at any grid point where the radicand is negative,
        and emits a UserWarning.
        """
        rad = self.radicand(z)
        if np.any(rad < 0.0):
            warnings.warn(
                "Radicand A² + Q is negative at one or more grid points; "
                "returning NaN there.",
                UserWarning,
                stacklevel=2,
            )
        return np.where(rad >= 0.0, np.sqrt(np.maximum(rad, 0.0)), np.nan)

    def f(self, z: ndarray) -> ndarray:
        """Shape function f(z) = A(z) + B(z)."""
        return self.A(z) + self.B(z)

    # ------------------------------------------------------------------
    # z-space derivatives of f
    # ------------------------------------------------------------------

    def f_prime(self, z: ndarray) -> ndarray:
        """
        First z-derivative of the shape function.

        Derivation
        ----------
        A' = P'/2,  and from  B² = A² + Q:
          2B·B' = 2A·A' + Q' = A·P' + c·z
          B'   = (A·P' + c·z) / (2B)

        Hence:
          f'(z) = P'(z)/2  +  (A(z)·P'(z) + c·z) / (2·B(z))
        """
        z = np.asarray(z, dtype=float)
        Pp = self.P_prime(z)
        Az = self.A(z)
        Bz = self.B(z)
        return Pp / 2.0 + (Az * Pp + self.c * z) / (2.0 * Bz)

    def f_double_prime(self, z: ndarray) -> ndarray:
        """
        Second z-derivative of the shape function.

        Closed-form expression (equivalent to the full double derivative):

          f''(z) = f(z)/(2B(z)) · P''(z)
                 + c·(P(z) − z·P'(z))² / (8·B(z)³)

        This compact form is algebraically identical to the standard
        A'' + B'' expansion; see the module docstring derivation.
        """
        z = np.asarray(z, dtype=float)
        Pz = self.P(z)
        Pp = self.P_prime(z)
        Ppp = self.P_double_prime(z)
        fz = self.f(z)
        Bz = self.B(z)
        term1 = fz / (2.0 * Bz) * Ppp
        term2 = self.c * (Pz - z * Pp) ** 2 / (8.0 * Bz ** 3)
        return term1 + term2

    # ------------------------------------------------------------------
    # Total implied variance w(k) and k-space derivatives
    # ------------------------------------------------------------------

    def w(self, k: ndarray) -> ndarray:
        """Total implied variance w(k) = θ · f(k/ϖ)."""
        k = np.asarray(k, dtype=float)
        return self.theta * self.f(self.z_from_k(k))

    def w_prime(self, k: ndarray) -> ndarray:
        """
        First k-derivative dw/dk = (θ/ϖ) · f'(k/ϖ).

        Chain rule: dw/dk = θ · f'(z) · dz/dk = (θ/ϖ) · f'(z).
        """
        k = np.asarray(k, dtype=float)
        return (self.theta / self.varsigma) * self.f_prime(self.z_from_k(k))

    def w_double_prime(self, k: ndarray) -> ndarray:
        """
        Second k-derivative d²w/dk² = (θ/ϖ²) · f''(k/ϖ).

        Chain rule: d²w/dk² = (θ/ϖ²) · f''(z).
        """
        k = np.asarray(k, dtype=float)
        return (self.theta / self.varsigma ** 2) * self.f_double_prime(self.z_from_k(k))

    def R(self, z: ndarray) -> ndarray:
        """
        Lee-Roper factor R(z) = 1 − z·f'(z) / (2·f(z)).

        R(z) ≥ 0 everywhere is a necessary condition for the absence of
        butterfly arbitrage (the Durrleman condition in shape coordinates).
        At z = 0: R(0) = 1.
        """
        z = np.asarray(z, dtype=float)
        fz = self.f(z)
        fp = self.f_prime(z)
        return 1.0 - z * fp / (2.0 * fz)

    # ------------------------------------------------------------------
    # Convenience batch evaluator
    # ------------------------------------------------------------------

    def eval_slice(self, k_grid: ndarray) -> dict:
        """
        Evaluate all model quantities on a log-moneyness grid.

        Parameters
        ----------
        k_grid : array_like
            Log-moneyness values k = log(F/K).

        Returns
        -------
        dict with keys
            k, z, P, Q, A, B, f, radicand,
            w, w_prime, w_double_prime
        """
        k_grid = np.asarray(k_grid, dtype=float)
        z = self.z_from_k(k_grid)
        Pz = self.P(z)
        Qz = self.Q(z)
        Az = self.A(z)
        Bz = self.B(z)
        fz = Az + Bz
        fpp_z = self.f_double_prime(z)
        return {
            "k": k_grid,
            "z": z,
            "P": Pz,
            "Q": Qz,
            "A": Az,
            "B": Bz,
            "f": fz,
            "radicand": Az * Az + Qz,
            "R": self.R(z),
            "w": self.theta * fz,
            "w_prime": (self.theta / self.varsigma) * self.f_prime(z),
            "w_double_prime": (self.theta / self.varsigma ** 2) * fpp_z,
        }

    # ------------------------------------------------------------------
    # dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"WSVISlice(sigma_0={self.sigma_0}, T={self.T}, "
            f"s={self.s}, c={self.c}, m={self.m})"
        )
