"""
Pytest unit tests for diagnostics.py.

Tests cover:
  - check_normalization: admissible and Figure-1 parameter sets
  - check_algebraic_identity: B²=A²+Q and f=A+B
  - check_essvi_correspondence: WSVI base member == eSSVI formula
  - check_base_member_recovery: m=0 slice matches analytic formula
  - check_nesting: dropping a zero-amplitude term reproduces lower-dim model
"""

import numpy as np
import pytest

from wsvi_slice import WSVISlice
from diagnostics import (
    check_normalization,
    check_algebraic_identity,
    check_essvi_correspondence,
    check_base_member_recovery,
    check_nesting,
)

# ---------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------
Z_GRID   = np.linspace(-8.0, 8.0, 801)
NEST_TOL = 1e-10
CORR_TOL = 1e-10

# Figure 1 slice
FIG1_SLICE = WSVISlice(
    sigma_0=0.20, T=1.0, s=0.0, c=0.3,
    a=[-0.35, -0.35], n=[1, 1], lam=[1.0, 1.0], eps=[+1, -1],
)

# Admissible base-member slices
BASE_SLICES = [
    WSVISlice(sigma_0=0.20, T=1.0,  s=0.0,  c=0.3),
    WSVISlice(sigma_0=0.25, T=1.5,  s=-0.2, c=0.4),
    WSVISlice(sigma_0=0.15, T=2.0,  s=0.1,  c=0.2),
]

# Full slices with amplitude atoms
FULL_SLICES = [
    WSVISlice(sigma_0=0.20, T=1.0, s=0.0, c=0.3,
              a=[-0.35, -0.35], n=[1, 1], lam=[1.0, 1.0], eps=[+1, -1]),
    WSVISlice(sigma_0=0.30, T=0.5, s=-0.2, c=0.4,
              a=[0.3], n=[2], lam=[2.0], eps=[+1]),
]

ALL_TEST_SLICES = BASE_SLICES + FULL_SLICES


def _norm_kwargs(sl: WSVISlice) -> dict:
    """Build the raw-param dict check_normalization expects."""
    return dict(
        sigma_0=sl.sigma_0, T=sl.T, s=sl.s, c=sl.c,
        a=list(sl.a), n=list(sl.n), lam=list(sl.lam), eps=list(sl.eps),
    )


# ---------------------------------------------------------------
# check_normalization
# ---------------------------------------------------------------
class TestCheckNormalization:

    @pytest.mark.parametrize("sl", ALL_TEST_SLICES)
    def test_check_normalization_passes(self, sl):
        """check_normalization returns passed=True for admissible slices."""
        result = check_normalization(**_norm_kwargs(sl))
        assert result["passed"], (
            f"Normalization failed: " + str(result)
        )

    def test_check_normalization_figure1(self):
        """check_normalization passes for Figure 1 parameters."""
        result = check_normalization(**_norm_kwargs(FIG1_SLICE))
        assert result["passed"], (
            "Normalization failed for Figure 1 params: " + str(result)
        )

    def test_check_normalization_f_at_zero(self):
        """check_normalization reports f(0)≈1 for Figure 1 params."""
        result = check_normalization(**_norm_kwargs(FIG1_SLICE))
        assert abs(result["f_at_zero"] - 1.0) < 1e-12

    def test_check_normalization_fp_error_near_zero(self):
        """check_normalization f'(0)-error is tiny for base member."""
        sl = WSVISlice(sigma_0=0.25, T=1.0, s=-0.2, c=0.4)
        result = check_normalization(**_norm_kwargs(sl))
        assert result["passed"]
        assert result["fp_at_zero_error"] < 1e-12

    def test_check_normalization_fpp_expected_base(self):
        """fpp_expected == c for base member (no amplitude atoms)."""
        sl = WSVISlice(sigma_0=0.20, T=1.0, s=0.0, c=0.3)
        result = check_normalization(**_norm_kwargs(sl))
        assert abs(result["fpp_expected"] - sl.c) < 1e-12

    def test_check_normalization_fpp_expected_figure1(self):
        """fpp_expected for Figure 1 == c + sum a_j/lam_j² for n_j==1."""
        result = check_normalization(**_norm_kwargs(FIG1_SLICE))
        expected_fpp = 0.3 + (-0.35) / 1.0 ** 2 + (-0.35) / 1.0 ** 2   # = -0.4
        assert abs(result["fpp_expected"] - expected_fpp) < 1e-10

    def test_check_normalization_fpp_error_near_zero_figure1(self):
        """fpp_at_zero_error is machine-precision small for Figure 1."""
        result = check_normalization(**_norm_kwargs(FIG1_SLICE))
        assert result["fpp_at_zero_error"] < 1e-9


# ---------------------------------------------------------------
# check_algebraic_identity
# ---------------------------------------------------------------
class TestCheckAlgebraicIdentity:

    @pytest.mark.parametrize("sl", ALL_TEST_SLICES)
    def test_algebraic_identity_passes(self, sl):
        """B²=A²+Q and f=A+B pass for all test slices."""
        result = check_algebraic_identity(sl, Z_GRID)
        assert result["passed"], (
            f"Algebraic identity failed: max_error={result['max_error']:.2e}"
        )

    def test_algebraic_identity_figure1(self):
        """Algebraic identity passes for Figure 1 parameters."""
        result = check_algebraic_identity(FIG1_SLICE, Z_GRID)
        assert result["passed"]
        assert result["max_error"] < 1e-12


# ---------------------------------------------------------------
# check_essvi_correspondence
# ---------------------------------------------------------------
class TestEssviCorrespondence:

    # (vartheta, phi, rho_star, T) test cases
    CASES = [
        (0.04, 1.0,  0.0,  1.0),
        (0.09, 0.5, -0.3,  0.5),
        (0.01, 2.0,  0.1,  2.0),
        (0.25, 0.8, -0.5,  1.5),
    ]

    @pytest.mark.parametrize("vartheta,phi,rho_star,T", CASES)
    def test_essvi_correspondence_passes(self, vartheta, phi, rho_star, T):
        """WSVI base member coincides with eSSVI formula."""
        result = check_essvi_correspondence(
            vartheta=vartheta, phi=phi, rho_star=rho_star, T=T,
            z_grid=Z_GRID,
        )
        assert result["passed"], (
            f"eSSVI correspondence failed for vartheta={vartheta}, "
            f"phi={phi}, rho={rho_star}, T={T}: max_err={result['max_error']:.2e}"
        )

    @pytest.mark.parametrize("vartheta,phi,rho_star,T", CASES)
    def test_essvi_correspondence_s_formula(self, vartheta, phi, rho_star, T):
        """s = rho_star * phi in the correspondence."""
        result = check_essvi_correspondence(
            vartheta=vartheta, phi=phi, rho_star=rho_star, T=T,
            z_grid=Z_GRID,
        )
        expected_s = rho_star * phi
        assert abs(result["s"] - expected_s) < CORR_TOL

    @pytest.mark.parametrize("vartheta,phi,rho_star,T", CASES)
    def test_essvi_correspondence_c_formula(self, vartheta, phi, rho_star, T):
        """c = phi²(1-rho_star²)/2 in the correspondence."""
        result = check_essvi_correspondence(
            vartheta=vartheta, phi=phi, rho_star=rho_star, T=T,
            z_grid=Z_GRID,
        )
        expected_c = 0.5 * phi ** 2 * (1.0 - rho_star ** 2)
        assert abs(result["c"] - expected_c) < CORR_TOL

    @pytest.mark.parametrize("vartheta,phi,rho_star,T", CASES)
    def test_essvi_skew_sign(self, vartheta, phi, rho_star, T):
        """Sign of s matches sign of rho_star."""
        result = check_essvi_correspondence(
            vartheta=vartheta, phi=phi, rho_star=rho_star, T=T,
            z_grid=Z_GRID,
        )
        s = result["s"]
        if rho_star < -1e-10:
            assert s < 0, f"s={s:.6f} should be < 0 for rho_star={rho_star}"
        elif rho_star > 1e-10:
            assert s > 0, f"s={s:.6f} should be > 0 for rho_star={rho_star}"
        else:
            assert abs(s) < CORR_TOL


# ---------------------------------------------------------------
# check_base_member_recovery
# ---------------------------------------------------------------
class TestBaseMemberRecovery:

    @pytest.mark.parametrize("sl", ALL_TEST_SLICES)
    def test_base_member_recovery(self, sl):
        """
        check_base_member_recovery passes: the base slice (m=0) built from
        (sigma_0, T, s, c) matches the closed-form formula.
        """
        result = check_base_member_recovery(sl, Z_GRID)
        assert result["passed"], (
            f"Base member mismatch: max_error={result['max_error']:.2e}"
        )

    def test_base_member_figure1_params(self):
        """Base member matches formula when using Figure 1 (s, c) values."""
        sl     = WSVISlice(sigma_0=0.20, T=1.0, s=0.0, c=0.3)
        result = check_base_member_recovery(sl, Z_GRID)
        assert result["passed"]
        assert result["max_error"] < 1e-12


# ---------------------------------------------------------------
# check_nesting
# ---------------------------------------------------------------
class TestNestingExact:

    @staticmethod
    def _make_parent():
        """Return a 2-amplitude slice suitable for nesting tests."""
        return WSVISlice(
            sigma_0=0.25, T=1.0, s=0.0, c=0.3,
            a=[0.4, 0.3], n=[2, 1], lam=[1.5, 1.0], eps=[+1, -1],
        )

    def test_nesting_passes_drop_first(self):
        """Dropping amplitude[0] leaves zeroed == excluded."""
        sl     = self._make_parent()
        result = check_nesting(sl, drop_idx=0, z_grid=Z_GRID)
        assert result["passed"], (
            f"Nesting failed dropping idx=0: err={result['max_error']:.2e}"
        )

    def test_nesting_passes_drop_last(self):
        """Dropping amplitude[1] leaves zeroed == excluded."""
        sl     = self._make_parent()
        result = check_nesting(sl, drop_idx=1, z_grid=Z_GRID)
        assert result["passed"], (
            f"Nesting failed dropping idx=1: err={result['max_error']:.2e}"
        )

    def test_nesting_error_near_zero(self):
        """Max error between zeroed and excluded slices is < 1e-10."""
        sl = self._make_parent()
        r0 = check_nesting(sl, drop_idx=0, z_grid=Z_GRID)
        r1 = check_nesting(sl, drop_idx=1, z_grid=Z_GRID)
        assert r0["max_error_zeroed_vs_excluded"] < NEST_TOL
        assert r1["max_error_zeroed_vs_excluded"] < NEST_TOL

    def test_nesting_figure1_drop_first(self):
        """Dropping first atom of Figure 1 slice gives consistent nesting."""
        result = check_nesting(FIG1_SLICE, drop_idx=0, z_grid=Z_GRID)
        assert result["passed"]
