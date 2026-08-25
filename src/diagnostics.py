"""
Diagnostic checks for WSVI model slices.

All public functions accept a WSVISlice object (and optionally a z-grid)
and return a dict with at least the keys ``passed`` and ``max_error``.

Exports
-------
check_normalization(slice_, tol)
    Verify f(0)=1, f'(0)=s, f''(0)=c+...

check_algebraic_identity(slice_, z_grid, tol)
    Verify B²=A²+Q and f=A+B pointwise.

check_essvi_correspondence(vartheta, phi, rho_star, T, z_grid, tol)
    Verify WSVI base member == eSSVI formula.

check_base_member_recovery(slice_, z_grid, tol)
    Verify m=0 WSVISlice matches the closed-form base-member formula.

check_nesting(slice_, drop_idx, z_grid, tol)
    Verify zeroing one amplitude == removing that atom entirely.
"""

from __future__ import annotations

import numpy as np
from numpy import ndarray

from wsvi_slice import WSVISlice
from eSSVI import essvi_total_var

# Default z-grid for internal grid-based checks.
_Z_REF = np.linspace(-8.0, 8.0, 1601)


# ---------------------------------------------------------------------------
# 1. Normalisation at z = 0
# ---------------------------------------------------------------------------

def check_normalization(
    sigma_0: float,
    T: float,
    s: float,
    c: float,
    a: list = (),
    n: list = (),
    lam: list = (),
    eps: list = (),
    tol: float = 1e-10,
) -> dict:
    """
    Build a WSVISlice from the given raw parameters and verify the three
    normalisation conditions at z = 0::

        f(0)   = 1
        f'(0)  = s
        f''(0) = c + sum_{j: n_j=1} a_j / lam_j^2

    Parameters
    ----------
    sigma_0, T, s, c : float
        Core slice parameters (see WSVISlice).
    a, n, lam, eps : lists
        Per-atom amplitudes, orders, scales, and asymmetry values.
    tol : float
        Absolute tolerance for ``passed`` judgement on each condition.

    Returns
    -------
    dict
        Keys: passed, f_at_zero, f_at_zero_error, fp_at_zero_error,
              fpp_expected, fpp_at_zero_error, max_error, tol.
    """
    sl = WSVISlice(sigma_0=sigma_0, T=T, s=s, c=c, a=a, n=n, lam=lam, eps=eps)
    z0 = np.array([0.0])

    f0   = float(sl.f(z0)[0])
    fp0  = float(sl.f_prime(z0)[0])
    fpp0 = float(sl.f_double_prime(z0)[0])

    # Expected f''(0): c plus contributions from n=1 atoms only.
    fpp0_expected = float(c) + float(
        sum(
            float(a_j) / float(lam_j) ** 2
            for a_j, lam_j, n_j in zip(a, lam, n)
            if int(n_j) == 1
        )
    )

    err_f0   = abs(f0  - 1.0)
    err_fp0  = abs(fp0 - float(s))
    err_fpp0 = abs(fpp0 - fpp0_expected)
    max_error = max(err_f0, err_fp0, err_fpp0)

    return {
        "passed":            bool(max_error <= tol),
        "f_at_zero":         f0,
        "f_at_zero_error":   err_f0,
        "fp_at_zero":        fp0,
        "fp_at_zero_error":  err_fp0,
        "fpp_at_zero":       fpp0,
        "fpp_expected":      fpp0_expected,
        "fpp_at_zero_error": err_fpp0,
        "max_error":         max_error,
        "tol":               tol,
    }


# ---------------------------------------------------------------------------
# 2. Algebraic identity: B^2 = A^2 + Q  and  f = A + B
# ---------------------------------------------------------------------------

def check_algebraic_identity(
    slice_: WSVISlice, z_grid: ndarray, tol: float = 1e-12
) -> dict:
    """
    Verify the defining algebraic identity on a grid of z-values::

        B(z)^2 = A(z)^2 + Q(z)
        f(z)   = A(z) + B(z)

    Returns
    -------
    dict
        Keys: passed, max_error_B2, max_error_f, max_error, tol.
    """
    z  = np.asarray(z_grid, dtype=float)
    Az = slice_.A(z)
    Bz = slice_.B(z)
    Qz = slice_.Q(z)
    fz = slice_.f(z)

    err_B2    = float(np.max(np.abs(Bz ** 2 - (Az ** 2 + Qz))))
    err_f     = float(np.max(np.abs(fz - (Az + Bz))))
    max_error = max(err_B2, err_f)

    return {
        "passed":      bool(max_error <= tol),
        "max_error_B2": err_B2,
        "max_error_f":  err_f,
        "max_error":    max_error,
        "tol":          tol,
    }


# ---------------------------------------------------------------------------
# 3. eSSVI correspondence
# ---------------------------------------------------------------------------

def check_essvi_correspondence(
    vartheta:  float,
    phi:       float,
    rho_star:  float,
    T:         float,
    z_grid:    ndarray,
    tol:       float = 1e-10,
) -> dict:
    """
    Verify that the WSVI base member (m = 0) coincides with the eSSVI
    formula when parameters obey::

        sigma_0 = sqrt(vartheta / T)
        s       = rho_star * phi
        c       = phi^2 * (1 - rho_star^2) / 2

    The check is performed on k = z * sqrt(vartheta).

    Returns
    -------
    dict
        Keys: passed, max_error, tol, sigma_0, s, c,
              w_wsvi_sample, w_essvi_sample.
    """
    z             = np.asarray(z_grid, dtype=float)
    sqrt_vartheta = float(np.sqrt(vartheta))
    k             = z * sqrt_vartheta

    sigma_0 = sqrt_vartheta / float(np.sqrt(T))
    s       = rho_star * phi
    c       = 0.5 * phi ** 2 * (1.0 - rho_star ** 2)

    base_slice = WSVISlice(sigma_0=sigma_0, T=T, s=s, c=c)
    w_wsvi  = base_slice.w(k)
    w_essvi = essvi_total_var(k, theta=vartheta, rho=rho_star, phi=phi)

    max_error = float(np.max(np.abs(w_wsvi - w_essvi)))

    return {
        "passed":          bool(max_error <= tol),
        "max_error":       max_error,
        "tol":             tol,
        "sigma_0":         sigma_0,
        "s":               s,
        "c":               c,
        "w_wsvi_sample":   w_wsvi[:5].tolist(),
        "w_essvi_sample":  w_essvi[:5].tolist(),
    }


# ---------------------------------------------------------------------------
# 4. Base-member recovery
# ---------------------------------------------------------------------------

def check_base_member_recovery(
    slice_: WSVISlice,
    z_grid: ndarray,
    tol:    float = 1e-10,
) -> dict:
    """
    Verify that the m = 0 WSVISlice (same sigma_0, T, s, c) matches::

        f_base(z) = (1 + s*z)/2 + sqrt((1 + s*z)^2/4 + c*z^2/2)

    Returns
    -------
    dict
        Keys: passed, max_error, tol, f_wsvi_sample, f_direct_sample.
    """
    z      = np.asarray(z_grid, dtype=float)
    s, c   = slice_.s, slice_.c
    linear = 1.0 + s * z
    f_direct = 0.5 * linear + np.sqrt(0.25 * linear ** 2 + 0.5 * c * z ** 2)

    base    = WSVISlice(sigma_0=slice_.sigma_0, T=slice_.T, s=s, c=c)
    f_wsvi  = base.f(z)
    max_error = float(np.max(np.abs(f_wsvi - f_direct)))

    return {
        "passed":          bool(max_error <= tol),
        "max_error":       max_error,
        "tol":             tol,
        "f_wsvi_sample":   f_wsvi[:5].tolist(),
        "f_direct_sample": f_direct[:5].tolist(),
    }


# ---------------------------------------------------------------------------
# 5. Nesting: zeroing one amplitude == removing that atom
# ---------------------------------------------------------------------------

def check_nesting(
    slice_:   WSVISlice,
    drop_idx: int,
    z_grid:   ndarray,
    tol:      float = 1e-10,
) -> dict:
    """
    Verify that setting amplitude ``drop_idx`` to zero gives identical f
    to removing that atom from the slice entirely.

    Parameters
    ----------
    slice_ : WSVISlice
        Parent slice with m >= 1 atoms.
    drop_idx : int
        Index of the atom to drop.
    z_grid : array_like
        Evaluation grid in z-space.
    tol : float
        Absolute tolerance for the zeroed/excluded discrepancy.

    Returns
    -------
    dict
        Keys: passed, max_error_zeroed_vs_excluded, max_diff_from_original,
              max_error, tol.
    """
    z = np.asarray(z_grid, dtype=float)
    m = slice_.m
    if not (0 <= drop_idx < m):
        raise IndexError(f"drop_idx={drop_idx} out of range for m={m}.")

    # Zeroed slice: same atom list with amplitude at drop_idx = 0.
    a_zeroed              = slice_.a.copy()
    a_zeroed[drop_idx]    = 0.0
    zeroed = WSVISlice(
        sigma_0=slice_.sigma_0, T=slice_.T, s=slice_.s, c=slice_.c,
        a=a_zeroed,            n=list(slice_.n),
        lam=slice_.lam.copy(), eps=slice_.eps.copy(),
    )

    # Excluded slice: atom at drop_idx removed entirely.
    keep = [i for i in range(m) if i != drop_idx]
    excluded = WSVISlice(
        sigma_0=slice_.sigma_0, T=slice_.T, s=slice_.s, c=slice_.c,
        a=slice_.a[keep],            n=[slice_.n[i] for i in keep],
        lam=slice_.lam[keep],        eps=slice_.eps[keep],
    )

    f_orig     = slice_.f(z)
    f_zeroed   = zeroed.f(z)
    f_excluded = excluded.f(z)

    err_ze   = float(np.max(np.abs(f_zeroed - f_excluded)))
    max_diff = float(np.max(np.abs(f_orig - f_zeroed)))

    return {
        "passed":                      bool(err_ze <= tol),
        "max_error_zeroed_vs_excluded": err_ze,
        "max_diff_from_original":       max_diff,
        "max_error":                    err_ze,
        "tol":                          tol,
    }
