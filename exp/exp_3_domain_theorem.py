"""
Experiment 3: Global Real-Domain Theorem and Admissibility Region Validation

Validates the paper's domain theorem:
  - c > 0  ⟹  R(z) > 0 for all z  (smooth, butterfly-admissible)
  - c = 0  ⟹  f = max(P, 0)  (boundary; kinks possible)
  - c < 0  ⟹  R(z) < 0 on some interval  (non-real-valued globally)

Reproduces Remark 3.7 counterexample exactly:
  s = -0.55, c = -0.05, m = 0
  chi ≈ 0.0506, negative-radicand interval ≈ (1.154, 4.278),
  minimum radicand ≈ -0.1235
"""

from __future__ import annotations

import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wsvi_slice import WSVISlice

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

Z_GRID = np.linspace(-20.0, 20.0, 40_001)
Z_FINE = np.linspace(0.0, 6.0, 60_001)   # finer grid for Remark 3.7 region


# ──────────────────────────────────────────────────────────────────────────────
# Admissible (c > 0) check
# ──────────────────────────────────────────────────────────────────────────────

def check_admissible(s: float, c: float, z_grid: np.ndarray) -> dict:
    """Verify R(z) = A^2 + Q >= 0 everywhere for c > 0 base member."""
    assert c > 0, "Expected c > 0 for admissible test"
    sl = WSVISlice(sigma_0=0.3, T=1.0, s=s, c=c)
    rad = sl.radicand(z_grid)
    min_rad = float(np.min(rad))
    return {
        "s": s, "c": c,
        "min_radicand": min_rad,
        "passed": bool(min_rad >= 0.0),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Boundary (c = 0) check
# ──────────────────────────────────────────────────────────────────────────────

def check_boundary(s: float, z_grid: np.ndarray) -> dict:
    """
    For c = 0: f(z) = A + |A| = max(P, 0).
    Verify numerically that f equals max(P, 0) within tolerance.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sl = WSVISlice(sigma_0=0.3, T=1.0, s=s, c=0.0)
        Pz = sl.P(z_grid)
        fz = sl.f(z_grid)

    f_expected = np.maximum(Pz, 0.0)
    max_err = float(np.max(np.abs(fz - f_expected)))
    # Detect kink locations (where P changes sign)
    sign_changes = int(np.sum(np.diff(np.sign(Pz)) != 0))
    return {
        "s": s, "c": 0.0,
        "max_error_vs_maxP0": max_err,
        "n_sign_changes_P": sign_changes,
        "passed": bool(max_err < 1e-12),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Remark 3.7 counterexample
# ──────────────────────────────────────────────────────────────────────────────

def _remark37_analytic() -> dict:
    """
    For s = -0.55, c = -0.05, m = 0:
      R(z) = (1 + s*z)^2 / 4  +  c*z^2 / 2

    This is a quadratic in z.  Solve R(z) = 0 analytically.
    """
    s, c = -0.55, -0.05
    # R(z) = (1 + sz)^2/4 + cz^2/2
    #      = (1/4)(1 + 2sz + s^2 z^2) + cz^2/2
    #      = (s^2/4 + c/2) z^2 + (s/2) z + 1/4
    A_coef = s ** 2 / 4.0 + c / 2.0   # chi
    B_coef = s / 2.0
    C_coef = 1.0 / 4.0

    chi = A_coef
    disc = B_coef ** 2 - 4.0 * A_coef * C_coef   # = s^2/4 - (s^2/4 + c/2) = -c/2

    # Roots of quadratic A_coef z^2 + B_coef z + C_coef = 0
    sqrt_disc = np.sqrt(disc) if disc >= 0 else None
    if sqrt_disc is not None and A_coef != 0.0:
        z1 = (-B_coef - sqrt_disc) / (2.0 * A_coef)
        z2 = (-B_coef + sqrt_disc) / (2.0 * A_coef)
        z_low, z_high = min(z1, z2), max(z1, z2)
    else:
        z_low = z_high = None

    # Vertex of the quadratic (min for A_coef > 0, max for A_coef < 0)
    z_vertex = -B_coef / (2.0 * A_coef) if A_coef != 0.0 else None
    R_vertex = (A_coef * z_vertex ** 2 + B_coef * z_vertex + C_coef
                if z_vertex is not None else None)

    return {
        "s": s, "c": c,
        "chi": chi,
        "z_roots": (z_low, z_high) if z_low is not None else None,
        "z_vertex": z_vertex,
        "R_vertex": R_vertex,
        "disc": disc,
    }


def reproduce_remark37(z_fine: np.ndarray) -> dict:
    """Numerical + analytic reproduction of Remark 3.7."""
    s, c = -0.55, -0.05

    analytic = _remark37_analytic()
    chi = analytic["chi"]
    z_roots = analytic["z_roots"]
    z_vertex = analytic["z_vertex"]
    R_vertex_analytic = analytic["R_vertex"]

    # Numerical radicand
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sl = WSVISlice(sigma_0=0.3, T=1.0, s=s, c=c)
        rad = sl.radicand(z_fine)

    min_rad_num = float(np.min(rad))
    z_min_num   = float(z_fine[np.argmin(rad)])

    neg_mask = rad < 0.0
    if np.any(neg_mask):
        z_neg_low  = float(z_fine[neg_mask][0])
        z_neg_high = float(z_fine[neg_mask][-1])
    else:
        z_neg_low = z_neg_high = None

    # Expected published values from paper
    published = {
        "chi":        0.0506,
        "z_neg_low":  1.154,
        "z_neg_high": 4.278,
        "R_vertex":  -0.1235,
    }

    # Comparison
    chi_err     = abs(chi - published["chi"])
    zlo_err     = abs(z_neg_low - published["z_neg_low"])  if z_neg_low  is not None else None
    zhi_err     = abs(z_neg_high - published["z_neg_high"]) if z_neg_high is not None else None
    vertex_err  = abs(R_vertex_analytic - published["R_vertex"]) if R_vertex_analytic is not None else None

    return {
        "s": s, "c": c,
        "chi_computed": chi,
        "chi_published": published["chi"],
        "chi_error": chi_err,
        "z_roots_analytic": z_roots,
        "z_neg_interval_numeric": (z_neg_low, z_neg_high),
        "z_neg_interval_published": (published["z_neg_low"], published["z_neg_high"]),
        "z_neg_low_error": zlo_err,
        "z_neg_high_error": zhi_err,
        "R_vertex_analytic": R_vertex_analytic,
        "R_vertex_published": published["R_vertex"],
        "R_vertex_error": vertex_err,
        "min_rad_numeric": min_rad_num,
        "z_at_min_rad_numeric": z_min_num,
        "passed_chi": bool(chi_err < 1e-4),
        "passed_interval": bool(
            zlo_err is not None and zhi_err is not None
            and zlo_err < 0.01 and zhi_err < 0.01
        ),
        "passed_vertex": bool(vertex_err is not None and vertex_err < 0.01),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────────────────────

def _make_plot(remark37: dict, z_fine: np.ndarray) -> None:
    """Plot radicand curves for c>0, c=0, and c<0 (Remark 3.7)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    # c > 0 example
    ax = axes[0]
    z_short = np.linspace(-8.0, 8.0, 2_001)
    for s_val, lw in zip([0.0, -0.3, 0.3], [2.0, 1.5, 1.5]):
        sl = WSVISlice(sigma_0=0.3, T=1.0, s=s_val, c=0.3)
        ax.plot(z_short, sl.radicand(z_short), lw=lw, label=f"s={s_val}, c=0.3")
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.set_title("c > 0 (admissible)")
    ax.set_xlabel("z"); ax.set_ylabel("Radicand R(z)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # c = 0 boundary
    ax = axes[1]
    for s_val in [0.0, -0.5, 0.5]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sl = WSVISlice(sigma_0=0.3, T=1.0, s=s_val, c=0.0)
        Pz = sl.P(z_short)
        ax.plot(z_short, np.maximum(Pz, 0.0), label=f"s={s_val}, c=0")
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.set_title("c = 0 (boundary: f = max(P,0))")
    ax.set_xlabel("z"); ax.set_ylabel("f(z)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # c < 0: Remark 3.7
    ax = axes[2]
    s37, c37 = -0.55, -0.05
    z_plot = np.linspace(0.0, 6.0, 3_001)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sl37 = WSVISlice(sigma_0=0.3, T=1.0, s=s37, c=c37)
    rad37 = sl37.radicand(z_plot)
    ax.plot(z_plot, rad37, "r-", lw=2.0, label=f"s={s37}, c={c37} (Rem 3.7)")
    ax.axhline(0, color="k", lw=0.7, ls="--")
    # Mark the roots
    z_roots = remark37.get("z_roots_analytic")
    if z_roots:
        for zr in z_roots:
            if zr is not None:
                ax.axvline(zr, color="gray", lw=1.0, ls=":")
    ax.set_title("c < 0 (Remark 3.7 counterexample)")
    ax.set_xlabel("z"); ax.set_ylabel("Radicand R(z)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    fig.suptitle("Exp 3: Domain theorem — Radicand across regimes", fontsize=13)
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp_3_domain_theorem.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def run() -> dict:
    """Run all Experiment 3 checks and persist results."""
    print("=" * 70)
    print("Experiment 3: Global Real-Domain Theorem Validation")
    print("=" * 70)

    results: dict = {}

    # --- c > 0 admissible cases ---
    print("\n--- c > 0 admissible checks ---")
    adm_cases = [
        (0.0,  0.3), (-0.3, 0.5), (0.3, 0.2),
        (-0.8, 0.1), (0.5,  1.0), (0.0, 0.05),
    ]
    adm_results = []
    for s, c in adm_cases:
        r = check_admissible(s, c, Z_GRID)
        adm_results.append(r)
        print(f"  s={s:>5}, c={c}: min_radicand={r['min_radicand']:.4e}  passed={r['passed']}")
    results["admissible"] = adm_results
    results["admissible_all_passed"] = all(r["passed"] for r in adm_results)

    # --- c = 0 boundary cases ---
    print("\n--- c = 0 boundary checks ---")
    bnd_cases = [0.0, -0.3, 0.5, -1.0, 1.0]
    bnd_results = []
    for s in bnd_cases:
        r = check_boundary(s, Z_GRID)
        bnd_results.append(r)
        print(
            f"  s={s:>5}: max_err_vs_maxP0={r['max_error_vs_maxP0']:.2e}"
            f"  sign_changes={r['n_sign_changes_P']}  passed={r['passed']}"
        )
    results["boundary"] = bnd_results
    results["boundary_all_passed"] = all(r["passed"] for r in bnd_results)

    # --- Remark 3.7 counterexample ---
    print("\n--- Remark 3.7 counterexample (s=-0.55, c=-0.05) ---")
    r37 = reproduce_remark37(Z_FINE)
    results["remark37"] = r37
    print(f"  chi:       computed={r37['chi_computed']:.6f}  published≈{r37['chi_published']}")
    print(f"  err(chi)   = {r37['chi_error']:.4e}  passed={r37['passed_chi']}")
    print(f"  neg-interval: {r37['z_neg_interval_numeric']}  published≈{r37['z_neg_interval_published']}")
    print(f"  err(z_low) = {r37['z_neg_low_error']:.4e}  err(z_high) = {r37['z_neg_high_error']:.4e}")
    print(f"  R_vertex:  analytic={r37['R_vertex_analytic']:.6f}  published≈{r37['R_vertex_published']}")
    print(f"  err(vertex) = {r37['R_vertex_error']:.4e}  passed={r37['passed_vertex']}")

    overall_passed = (
        results["admissible_all_passed"]
        and results["boundary_all_passed"]
        and r37["passed_chi"]
        and r37["passed_interval"]
        and r37["passed_vertex"]
    )
    results["overall_passed"] = overall_passed
    print(f"\nOverall: {'PASS' if overall_passed else 'FAIL'}")

    # Persist
    json_path = os.path.join(RESULTS_DIR, "exp_3_results.json")
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"  JSON saved to {json_path}")

    _make_plot(r37, Z_FINE)

    return results


if __name__ == "__main__":
    run()
