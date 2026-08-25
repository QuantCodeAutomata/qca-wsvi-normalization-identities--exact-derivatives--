"""
Pytest unit tests for basis.py.

Tests verify symmetry, boundary conditions, normalisation, and
derivative consistency for the WSVI basis functions:
  e(u), t(u), E_n(u, n), O_n(u, n), phi_n_eps(u, n, eps)
and their derivatives e_prime, e_double_prime, E_n_prime,
E_n_double_prime, O_n_prime.
"""

import numpy as np
import pytest

from basis import (
    e, e_prime, e_double_prime,
    t, t_prime,
    E_n, E_n_prime, E_n_double_prime,
    O_n, O_n_prime,
    phi_n_eps,
)

# ---------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------
RNG = np.random.default_rng(42)
U_RANDOM   = RNG.uniform(0.1, 5.0, size=20)    # positive test points
U_SIGNED   = RNG.uniform(-5.0, 5.0, size=30)   # signed test points (away from 0)
U_LARGE    = np.array([10.0, 20.0, 50.0, 100.0])
ORDERS     = [1, 2, 3]
FD_H       = 1e-5   # step for first-order (central) FD
FD_H2      = 1e-4   # step for second-order FD: balances O(h²) truncation vs 1/h² cancellation
FD_RTOL    = 1e-5   # relative tolerance for first-order FD
FD_RTOL2   = 1e-3   # relative tolerance for second-order FD


def fd_deriv(func, u, h=FD_H):
    """Central finite difference of scalar-compatible func at array u."""
    return (func(u + h) - func(u - h)) / (2.0 * h)


# ---------------------------------------------------------------
# Symmetry tests
# ---------------------------------------------------------------
class TestSymmetry:

    def test_e_even(self):
        """e(-u) == e(u) for random u."""
        np.testing.assert_allclose(e(-U_RANDOM), e(U_RANDOM), rtol=1e-14, atol=1e-14)

    def test_t_odd(self):
        """t(-u) == -t(u) for random u."""
        np.testing.assert_allclose(t(-U_RANDOM), -t(U_RANDOM), rtol=1e-14, atol=1e-14)

    @pytest.mark.parametrize("n", ORDERS)
    def test_E_n_even(self, n):
        """E_n(-u) == E_n(u) for order n."""
        np.testing.assert_allclose(
            E_n(-U_RANDOM, n), E_n(U_RANDOM, n), rtol=1e-14, atol=1e-14
        )

    @pytest.mark.parametrize("n", ORDERS)
    def test_O_n_odd(self, n):
        """O_n(-u) == -O_n(u) for order n."""
        np.testing.assert_allclose(
            O_n(-U_RANDOM, n), -O_n(U_RANDOM, n), rtol=1e-14, atol=1e-14
        )


# ---------------------------------------------------------------
# Values at zero
# ---------------------------------------------------------------
class TestAtZero:

    def test_basis_at_zero(self):
        """e(0)=0, t(0)=0, E_n(0)=0, O_n(0)=0 for all orders."""
        u0 = np.array([0.0])
        assert float(e(u0)) == pytest.approx(0.0, abs=1e-15)
        assert float(t(u0)) == pytest.approx(0.0, abs=1e-15)
        for n in ORDERS:
            assert float(E_n(u0, n)) == pytest.approx(0.0, abs=1e-15), f"E_{n}(0) != 0"
            assert float(O_n(u0, n)) == pytest.approx(0.0, abs=1e-15), f"O_{n}(0) != 0"

    def test_e_prime_at_zero(self):
        """e'(0) == 0 (even function, smooth at origin)."""
        u0 = np.array([0.0])
        assert float(e_prime(u0)) == pytest.approx(0.0, abs=1e-14)

    def test_e_double_prime_at_zero(self):
        """e''(0) == 2.0 (normalisation of curvature)."""
        u0 = np.array([0.0])
        assert float(e_double_prime(u0)) == pytest.approx(2.0, rel=1e-12)

    def test_n1_removable_singularity(self):
        """E_1''(0) == 2.0 exactly (removable singularity resolved)."""
        u0 = np.array([0.0])
        assert float(E_n_double_prime(u0, n=1)) == pytest.approx(2.0, rel=1e-12)


# ---------------------------------------------------------------
# Asymptotic / limit behaviour
# ---------------------------------------------------------------
class TestLimits:

    @pytest.mark.parametrize("n", ORDERS)
    def test_E_n_limits(self, n):
        """E_n(0)==0 and E_n(u)→ O(1) for large |u|."""
        u0 = np.array([0.0])
        assert float(E_n(u0, n)) == pytest.approx(0.0, abs=1e-15)
        # E_n should remain bounded (not grow without bound)
        vals_large = E_n(U_LARGE, n)
        assert np.all(np.isfinite(vals_large)), f"E_{n} not finite at large u"
        assert np.all(np.abs(vals_large) <= 2.0), (
            f"E_{n} appears unbounded at large u: {vals_large}"
        )

    @pytest.mark.parametrize("n", ORDERS)
    def test_O_n_limits(self, n):
        """O_n remains finite at large |u|."""
        vals_large = O_n(U_LARGE, n)
        assert np.all(np.isfinite(vals_large))


# ---------------------------------------------------------------
# phi_n_eps boundedness
# ---------------------------------------------------------------
class TestPhiBounded:

    @pytest.mark.parametrize("n", ORDERS)
    def test_phi_bounded_eps_plus(self, n):
        """0 <= phi_n_eps(u, n, eps=+1) <= 1 for u > 0."""
        phi_vals = phi_n_eps(U_RANDOM, n=n, eps=+1)
        assert np.all(phi_vals >= -1e-14), f"phi_{n}(+1) < 0 somewhere"
        assert np.all(phi_vals <= 1.0 + 1e-14), f"phi_{n}(+1) > 1 somewhere"

    @pytest.mark.parametrize("n", ORDERS)
    def test_phi_bounded_eps_minus(self, n):
        """0 <= phi_n_eps(u, n, eps=-1) <= 1 for u > 0."""
        phi_vals = phi_n_eps(U_RANDOM, n=n, eps=-1)
        assert np.all(phi_vals >= -1e-14), f"phi_{n}(-1) < 0 somewhere"
        assert np.all(phi_vals <= 1.0 + 1e-14), f"phi_{n}(-1) > 1 somewhere"


# ---------------------------------------------------------------
# E_1'' == e'' everywhere
# ---------------------------------------------------------------
class TestE1DoublePrimeConsistency:

    def test_E1_double_prime_consistency(self):
        """E_1''(u) == e''(u) for all u (including u=0)."""
        u_test = np.concatenate([[0.0], U_RANDOM, -U_RANDOM])
        np.testing.assert_allclose(
            E_n_double_prime(u_test, n=1),
            e_double_prime(u_test),
            rtol=1e-12, atol=1e-12,
        )


# ---------------------------------------------------------------
# Derivative consistency via finite differences
# ---------------------------------------------------------------
class TestDerivativesFiniteDiff:

    def test_e_prime_fd(self):
        """e'(u) matches central finite difference."""
        u = U_SIGNED[np.abs(U_SIGNED) > 0.1]
        analytic = e_prime(u)
        numerical = fd_deriv(e, u)
        np.testing.assert_allclose(analytic, numerical, rtol=FD_RTOL, atol=1e-10)

    def test_e_double_prime_fd(self):
        """e''(u) matches second central FD (step FD_H2 to avoid 1/h² cancellation)."""
        u = U_SIGNED[np.abs(U_SIGNED) > 0.2]
        analytic = e_double_prime(u)
        numerical = (e(u + FD_H2) - 2.0 * e(u) + e(u - FD_H2)) / FD_H2 ** 2
        np.testing.assert_allclose(analytic, numerical, rtol=FD_RTOL2, atol=1e-5)

    def test_t_prime_fd(self):
        """t'(u) matches central finite difference."""
        u = U_SIGNED[np.abs(U_SIGNED) > 0.1]
        analytic = t_prime(u)
        numerical = fd_deriv(t, u)
        np.testing.assert_allclose(analytic, numerical, rtol=FD_RTOL, atol=1e-10)

    @pytest.mark.parametrize("n", ORDERS)
    def test_E_n_prime_fd(self, n):
        """E_n'(u) matches central finite difference."""
        u = U_RANDOM
        analytic = E_n_prime(u, n)
        numerical = fd_deriv(lambda u_: E_n(u_, n), u)
        np.testing.assert_allclose(analytic, numerical, rtol=FD_RTOL, atol=1e-10)

    @pytest.mark.parametrize("n", ORDERS)
    def test_E_n_double_prime_fd(self, n):
        """E_n''(u) matches second central FD (step FD_H2 to avoid 1/h² cancellation)."""
        u = U_RANDOM
        analytic  = E_n_double_prime(u, n)
        numerical = (E_n(u + FD_H2, n) - 2.0 * E_n(u, n) + E_n(u - FD_H2, n)) / FD_H2 ** 2
        np.testing.assert_allclose(analytic, numerical, rtol=FD_RTOL2, atol=1e-5)

    @pytest.mark.parametrize("n", ORDERS)
    def test_O_n_prime_fd(self, n):
        """O_n'(u) matches central finite difference."""
        u = U_RANDOM
        analytic = O_n_prime(u, n)
        numerical = fd_deriv(lambda u_: O_n(u_, n), u)
        np.testing.assert_allclose(analytic, numerical, rtol=FD_RTOL, atol=1e-10)
