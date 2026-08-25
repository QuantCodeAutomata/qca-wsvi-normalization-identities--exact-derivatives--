"""
Basis primitives for the WSVI (Weighted Smile Volatility Interpolation) model.

All functions operate in the standardised log-moneyness domain u = k / ϖ,
where ϖ = σ₀√T.  The central object is the weight Ω(u) = 1 + u².

Even kernel:  e(u) = u² / Ω
Odd  kernel:  t(u) = u  / √Ω

Basis atoms
-----------
  E_n(u)          = e(u)^n                      (even, n ≥ 1)
  O_n(u)          = t(u)^(2n+1)                 (odd,  n ≥ 1)
  φ_{n,ε}(u)      = ½(E_n(u) + ε · O_n(u))     (ε ∈ {-1, 0, +1})

Each atom together with its first and second u-derivatives is provided.

n=1 special case
----------------
For n = 1, the second-derivative formula for E_n involves the factor
  n(n-1) · e^(n-2) · (e')²  =  0 · e^{-1} · (e')²
which is 0/0 at u = 0 (since e(0) = 0).  The true limit is 0 because
the pre-factor n(n-1) = 0 kills the singularity, but a naïve numerical
evaluation produces NaN.  We therefore handle n = 1 as a special case
and return e''(u) directly, skipping the first term entirely.
"""

from __future__ import annotations

import numpy as np
from numpy import ndarray


# ---------------------------------------------------------------------------
# Fundamental weight and kernels
# ---------------------------------------------------------------------------

def omega(u: ndarray) -> ndarray:
    """Ω(u) = 1 + u²."""
    u = np.asarray(u, dtype=float)
    return 1.0 + u * u


def e(u: ndarray) -> ndarray:
    """Even kernel e(u) = u² / Ω(u)."""
    u = np.asarray(u, dtype=float)
    return u * u / omega(u)


def t(u: ndarray) -> ndarray:
    """Odd kernel t(u) = u / √Ω(u)."""
    u = np.asarray(u, dtype=float)
    return u / np.sqrt(omega(u))


# ---------------------------------------------------------------------------
# Derivatives of the kernels
# ---------------------------------------------------------------------------

def e_prime(u: ndarray) -> ndarray:
    """First derivative e'(u) = 2u / Ω²."""
    u = np.asarray(u, dtype=float)
    W = omega(u)
    return 2.0 * u / (W * W)


def e_double_prime(u: ndarray) -> ndarray:
    """Second derivative e''(u) = (2 − 6u²) / Ω³."""
    u = np.asarray(u, dtype=float)
    W = omega(u)
    return (2.0 - 6.0 * u * u) / (W * W * W)


def t_prime(u: ndarray) -> ndarray:
    """First derivative t'(u) = 1 / Ω^(3/2)."""
    u = np.asarray(u, dtype=float)
    W = omega(u)
    return 1.0 / W ** 1.5


def t_double_prime(u: ndarray) -> ndarray:
    """Second derivative t''(u) = −3u / Ω^(5/2)."""
    u = np.asarray(u, dtype=float)
    W = omega(u)
    return -3.0 * u / W ** 2.5


# ---------------------------------------------------------------------------
# Basis atoms E_n, O_n, φ_{n,ε}
# ---------------------------------------------------------------------------

def E_n(u: ndarray, n: int) -> ndarray:
    """Even basis atom E_n(u) = e(u)^n  (n ≥ 1)."""
    u = np.asarray(u, dtype=float)
    return e(u) ** n


def O_n(u: ndarray, n: int) -> ndarray:
    """Odd basis atom O_n(u) = t(u)^(2n+1)  (n ≥ 1)."""
    u = np.asarray(u, dtype=float)
    return t(u) ** (2 * n + 1)


def phi_n_eps(u: ndarray, n: int, eps: float) -> ndarray:
    """
    WSVI basis atom φ_{n,ε}(u) = ½(E_n(u) + ε · O_n(u)).

    Parameters
    ----------
    u : array_like
        Evaluation points.
    n : int
        Atom order (n ≥ 1).
    eps : float
        Asymmetry parameter ε ∈ {−1, 0, +1}.
    """
    u = np.asarray(u, dtype=float)
    return 0.5 * (E_n(u, n) + eps * O_n(u, n))


# ---------------------------------------------------------------------------
# Derivatives of E_n
# ---------------------------------------------------------------------------

def E_n_prime(u: ndarray, n: int) -> ndarray:
    """
    First derivative of E_n.

    E_n'(u) = n · e(u)^(n-1) · e'(u)

    For n = 1 this reduces to e'(u) since e^0 = 1 everywhere.
    """
    u = np.asarray(u, dtype=float)
    ep = e_prime(u)
    if n == 1:
        return ep.copy()
    return n * e(u) ** (n - 1) * ep


def E_n_double_prime(u: ndarray, n: int) -> ndarray:
    """
    Second derivative of E_n.

    General formula (n ≥ 2):
      E_n''(u) = n(n-1) · e^(n-2) · (e')²  +  n · e^(n-1) · e''

    Special case n = 1:
      E_1''(u) = e''(u)

    The n = 1 branch avoids computing e^(−1), which is numerically
    singular at u = 0 (where e(0) = 0).  The algebraic factor n(n−1) = 0
    eliminates this term analytically, but 0 · ∞ is not resolved by
    IEEE arithmetic.
    """
    u = np.asarray(u, dtype=float)
    epp = e_double_prime(u)
    if n == 1:
        return epp.copy()
    eu = e(u)
    ep = e_prime(u)
    return n * (n - 1) * eu ** (n - 2) * ep * ep + n * eu ** (n - 1) * epp


# ---------------------------------------------------------------------------
# Derivatives of O_n
# ---------------------------------------------------------------------------

def O_n_prime(u: ndarray, n: int) -> ndarray:
    """
    First derivative of O_n.

    O_n'(u) = q · t^(q-1) · t'    where q = 2n + 1.

    Since q ≥ 3, the exponent q − 1 ≥ 2, so t^(q-1) is smooth at u = 0.
    """
    u = np.asarray(u, dtype=float)
    q = 2 * n + 1
    return q * t(u) ** (q - 1) * t_prime(u)


def O_n_double_prime(u: ndarray, n: int) -> ndarray:
    """
    Second derivative of O_n.

    O_n''(u) = q(q-1) · t^(q-2) · (t')²  +  q · t^(q-1) · t''
    where q = 2n + 1.

    Since q ≥ 3 the exponents q − 2 ≥ 1 and q − 1 ≥ 2 are non-negative,
    so no singularity arises at u = 0.
    """
    u = np.asarray(u, dtype=float)
    q = 2 * n + 1
    tu = t(u)
    tp = t_prime(u)
    tpp = t_double_prime(u)
    return q * (q - 1) * tu ** (q - 2) * tp * tp + q * tu ** (q - 1) * tpp


# ---------------------------------------------------------------------------
# Derivatives of φ_{n,ε}
# ---------------------------------------------------------------------------

def phi_n_eps_prime(u: ndarray, n: int, eps: float) -> ndarray:
    """
    First derivative of the WSVI basis atom.

    φ'_{n,ε}(u) = ½(E_n'(u) + ε · O_n'(u))
    """
    u = np.asarray(u, dtype=float)
    return 0.5 * (E_n_prime(u, n) + eps * O_n_prime(u, n))


def phi_n_eps_double_prime(u: ndarray, n: int, eps: float) -> ndarray:
    """
    Second derivative of the WSVI basis atom.

    φ''_{n,ε}(u) = ½(E_n''(u) + ε · O_n''(u))
    """
    u = np.asarray(u, dtype=float)
    return 0.5 * (E_n_double_prime(u, n) + eps * O_n_double_prime(u, n))
