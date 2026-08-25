"""
Pytest unit tests for wsvi_slice.py.

Tests verify:
  - Shape-function normalisation at z=0
  - Algebraic identities B²=A²+Q and f=A+B
  - Derivative consistency via finite differences
  - Radicand A²+Q >= 0 for c>0 / < 0 for c<0 (Remark 3.7)
  - Nesting (zero amplitude recovery)
  - Base-member formula recovery
"""

import numpy as np
import pytest

from wsvi_slice import WSVISlice

# ---------------------------------------------------------------
# Shared constants and helpers
# ---------------------------------------------------------------
Z_GRID  = np.linspace(-10.0, 10.0, 1001)
Z_PROBE = np.array([-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0])
FD_H    = 1e-5   # step for first-order (central) FD
FD_H2   = 1e-4   # step for second-order FD: balances O(h²) truncation vs 1/h² cancellation
FD_RTOL = 1e-4   # relative tolerance for first-order FD
FD_RTOL2 = 1e-3  # relative tolerance for second-order FD

ALGEBRAIC_TOL = 1e-12
F_AT_ZERO_TOL = 1e-14
SLOPE_TOL     = 1e-12
CURV_TOL      = 1e-8    # looser for second derivative (analytic vs formula)
NESTING_TOL   = 1e-13


def make_slice(**kw):
    """Convenience wrapper with sensible defaults using correct WSVISlice kwargs."""
    defaults = dict(sigma_0=0.20, T=1.0, s=0.0, c=0.3,
                    a=[], n=[], lam=[], eps=[])
    defaults.update(kw)
    return WSVISlice(**defaults)


# ---------------------------------------------------------------
# Parametrised parameter sets used across multiple tests
# ---------------------------------------------------------------
PARAM_SETS = [
    ("base_m0",
     dict(sigma_0=0.20, T=1.0, s=0.0, c=0.3,
          a=[], n=[], lam=[], eps=[])),
    ("base_skew",
     dict(sigma_0=0.25, T=1.5, s=-0.2, c=0.4,
          a=[], n=[], lam=[], eps=[])),
    ("fig1_m2",
     dict(sigma_0=0.20, T=1.0, s=0.0, c=0.3,
          a=[-0.35, -0.35], n=[1, 1],
          lam=[1.0, 1.0], eps=[+1, -1])),
    ("m1_n2",
     dict(sigma_0=0.30, T=0.5, s=-0.2, c=0.4,
          a=[0.3], n=[2], lam=[2.0], eps=[+1])),
    ("m3_mixed",
     dict(sigma_0=0.15, T=2.0, s=0.1, c=0.2,
          a=[0.2, -0.3, 0.1], n=[1, 2, 3],
          lam=[1.5, 1.0, 2.0], eps=[+1, -1, +1])),
]

PARAM_IDS = [p[0] for p in PARAM_SETS]


# ---------------------------------------------------------------
# f(0) == 1
# ---------------------------------------------------------------
class TestFAtZero:

    @pytest.mark.parametrize("label,kw", PARAM_SETS, ids=PARAM_IDS)
    def test_f_at_zero(self, label, kw):
        """f(0) == 1 for every parameter set."""
        sl  = WSVISlice(**kw)
        val = float(sl.f(np.array([0.0]))[0])
        assert val == pytest.approx(1.0, abs=F_AT_ZERO_TOL), (
            f"{label}: f(0) = {val!r}, expected 1.0"
        )


# ---------------------------------------------------------------
# f'(0) == s
# ---------------------------------------------------------------
class TestFPrimeAtZero:

    @pytest.mark.parametrize("label,kw", PARAM_SETS, ids=PARAM_IDS)
    def test_f_prime_at_zero(self, label, kw):
        """f'(0) == s (slope parameter)."""
        sl  = WSVISlice(**kw)
        val = float(sl.f_prime(np.array([0.0]))[0])
        assert val == pytest.approx(kw["s"], abs=SLOPE_TOL), (
            f"{label}: f'(0) = {val!r}, expected s={kw['s']!r}"
        )


# ---------------------------------------------------------------
# f''(0) == c + sum_{n_j==1} a_j / lam_j²
# ---------------------------------------------------------------
class TestFDoublePrimeAtZero:

    @staticmethod
    def expected_f_dbl(kw):
        """Theoretical f''(0) = c + Σ_{n_j=1} a_j/λ_j²."""
        total = kw["c"]
        for a_j, n_j, lam_j in zip(kw["a"], kw["n"], kw["lam"]):
            if n_j == 1:
                total += a_j / lam_j ** 2
        return total

    @pytest.mark.parametrize("label,kw", PARAM_SETS, ids=PARAM_IDS)
    def test_f_double_prime_at_zero(self, label, kw):
        """f''(0) == c + Σ_{n_j=1} a_j / λ_j²."""
        sl       = WSVISlice(**kw)
        val      = float(sl.f_double_prime(np.array([0.0]))[0])
        expected = self.expected_f_dbl(kw)
        assert val == pytest.approx(expected, abs=CURV_TOL), (
            f"{label}: f''(0) = {val!r}, expected {expected!r}"
        )


# ---------------------------------------------------------------
# Algebraic identities: B² = A² + Q  and  f = A + B
# ---------------------------------------------------------------
class TestAlgebraicIdentities:

    @pytest.mark.parametrize("label,kw", PARAM_SETS, ids=PARAM_IDS)
    def test_algebraic_identity_BsqAQ(self, label, kw):
        """max|B(z)² - A(z)² - Q(z)| < 1e-12."""
        sl   = WSVISlice(**kw)
        A, B = sl.A(Z_GRID), sl.B(Z_GRID)
        Q    = sl.Q(Z_GRID)
        err  = float(np.max(np.abs(B ** 2 - A ** 2 - Q)))
        assert err < ALGEBRAIC_TOL, (
            f"{label}: B²-A²-Q max err = {err:.2e}"
        )

    @pytest.mark.parametrize("label,kw", PARAM_SETS, ids=PARAM_IDS)
    def test_algebraic_identity_fAB(self, label, kw):
        """max|f(z) - A(z) - B(z)| < 1e-12."""
        sl   = WSVISlice(**kw)
        f, A = sl.f(Z_GRID), sl.A(Z_GRID)
        B    = sl.B(Z_GRID)
        err  = float(np.max(np.abs(f - A - B)))
        assert err < ALGEBRAIC_TOL, (
            f"{label}: f-A-B max err = {err:.2e}"
        )


# ---------------------------------------------------------------
# Nesting: m=2 with a[0]=0 == m=1
# ---------------------------------------------------------------
class TestNestingZeroAmplitude:

    def test_nesting_zero_amplitude(self):
        """m=2 with first amplitude=0 reproduces m=1 exactly."""
        sl1 = WSVISlice(sigma_0=0.25, T=1.0, s=-0.1, c=0.3,
                        a=[0.4], n=[2],
                        lam=[1.5], eps=[+1])
        sl2 = WSVISlice(sigma_0=0.25, T=1.0, s=-0.1, c=0.3,
                        a=[0.0, 0.4], n=[1, 2],
                        lam=[1.0, 1.5], eps=[+1, +1])
        np.testing.assert_allclose(
            sl2.f(Z_GRID), sl1.f(Z_GRID), atol=NESTING_TOL,
            err_msg="m=2 (first amplitude zero) != m=1"
        )

    def test_nesting_last_zero_amplitude(self):
        """m=2 with last amplitude=0 reproduces m=1."""
        sl1 = WSVISlice(sigma_0=0.25, T=1.0, s=-0.1, c=0.3,
                        a=[0.4], n=[1],
                        lam=[1.5], eps=[+1])
        sl2 = WSVISlice(sigma_0=0.25, T=1.0, s=-0.1, c=0.3,
                        a=[0.4, 0.0], n=[1, 2],
                        lam=[1.5, 1.0], eps=[+1, -1])
        np.testing.assert_allclose(
            sl2.f(Z_GRID), sl1.f(Z_GRID), atol=NESTING_TOL,
            err_msg="m=2 (last amplitude zero) != m=1"
        )


# ---------------------------------------------------------------
# Base member recovery: m=0 matches explicit formula
# ---------------------------------------------------------------
class TestBaseMemberRecovery:

    @staticmethod
    def f_base_formula(z, s, c):
        """Explicit base-member formula: (1+sz)/2 + sqrt((1+sz)²/4 + cz²/2)."""
        inner = (1.0 + s * z) ** 2 / 4.0 + c * z ** 2 / 2.0
        return (1.0 + s * z) / 2.0 + np.sqrt(inner)

    @pytest.mark.parametrize("s,c", [
        (0.0,  0.3),
        (-0.2, 0.4),
        (0.1,  0.2),
        (0.3,  0.5),
    ])
    def test_base_member_recovery(self, s, c):
        """m=0 WSVISlice f(z) matches the analytic base-member formula."""
        sl       = make_slice(s=s, c=c)
        f_module = sl.f(Z_GRID)
        f_ref    = self.f_base_formula(Z_GRID, s, c)
        np.testing.assert_allclose(
            f_module, f_ref, rtol=1e-12, atol=1e-12,
            err_msg=f"Base member mismatch for s={s}, c={c}"
        )


# ---------------------------------------------------------------
# Radicand A²+Q (= B²) nonneg for admissible (c>0) / negative for c<0
# ---------------------------------------------------------------
class TestRadicandNonneg:

    @pytest.mark.parametrize("label,kw", PARAM_SETS, ids=PARAM_IDS)
    def test_radicand_nonneg_admissible(self, label, kw):
        """
        A(z)²+Q(z) >= 0 on the z-grid when c > 0.

        This is the radicand under the square root defining B(z).
        For c > 0 the model is admissible and B(z) is always real.
        """
        if kw["c"] <= 0:
            pytest.skip("c <= 0: admissibility not expected")
        sl  = WSVISlice(**kw)
        rad = sl.radicand(Z_GRID)
        assert float(rad.min()) >= -1e-12, (
            f"{label}: radicand A²+Q has min = {rad.min():.4e} < 0"
        )

    def test_radicand_negative_for_cneg(self):
        """
        For c < 0 (Remark 3.7 regime) there exist z at which A²+Q < 0,
        meaning B(z) is imaginary — the model is not globally well-defined.
        """
        # Remark 3.7: negative c causes the radicand to go negative at large |z|
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sl = WSVISlice(sigma_0=0.20, T=1.0, s=0.0, c=-0.10)
        z_probe_wide = np.linspace(-15.0, 15.0, 3001)
        rad = sl.radicand(z_probe_wide)
        assert np.any(rad < 0), (
            "Expected A²+Q < 0 somewhere for c=-0.10 (Remark 3.7 regime)"
        )


# ---------------------------------------------------------------
# w and derivative consistency
# ---------------------------------------------------------------
class TestWAndDerivativesConsistency:

    @pytest.mark.parametrize("label,kw", PARAM_SETS, ids=PARAM_IDS)
    def test_w_prime_fd(self, label, kw):
        """w'(k) ≈ central FD of w(k)."""
        sl = WSVISlice(**kw)
        k  = np.linspace(-1.5, 1.5, 201)
        analytic  = sl.w_prime(k)
        numerical = (sl.w(k + FD_H) - sl.w(k - FD_H)) / (2.0 * FD_H)
        np.testing.assert_allclose(
            analytic, numerical, rtol=FD_RTOL, atol=1e-9,
            err_msg=f"{label}: w' FD mismatch"
        )

    @pytest.mark.parametrize("label,kw", PARAM_SETS, ids=PARAM_IDS)
    def test_w_double_prime_fd(self, label, kw):
        """w''(k) ≈ second central FD of w(k) (step FD_H2 to avoid 1/h² cancellation)."""
        sl = WSVISlice(**kw)
        k  = np.linspace(-1.5, 1.5, 201)
        analytic  = sl.w_double_prime(k)
        numerical = (sl.w(k + FD_H2) - 2.0 * sl.w(k) + sl.w(k - FD_H2)) / FD_H2 ** 2
        np.testing.assert_allclose(
            analytic, numerical, rtol=FD_RTOL2, atol=1e-5,
            err_msg=f"{label}: w'' FD mismatch"
        )
