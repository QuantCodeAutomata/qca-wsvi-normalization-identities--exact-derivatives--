"""
Experiment 4: WSVI Expressiveness vs Base-Member Strict Convexity
             — Full Figure 1 Recreation

Published Figure 1 parameters:
    sigma_0 = 0.60,  T = 5/252
    s = 0,  c = 0.3,  m = 2
    n = [1,1],  lambda = [1,1],  eps = [+1,-1],  a = [-0.35,-0.35]

Expected diagnostics:
    f''(0) = -0.40
    g(0)   ≈  0.80
    varsigma * C_± ≈ 0.033
    wing limit g → 0.2499
    bimodal implied density with modes near k ≈ ±0.04
    base member (m=0) is strictly convex: f''_base(z) > 0 for c > 0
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
from scipy.stats import norm as _norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wsvi_slice import WSVISlice

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Published Figure 1 parameters
# ──────────────────────────────────────────────────────────────────────────────

FIG1 = dict(
    sigma_0=0.60, T=5 / 252,
    s=0.0, c=0.3,
    a=[-0.35, -0.35],
    n=[1, 1],
    lam=[1.0, 1.0],
    eps=[+1.0, -1.0],
)

# k-grids
K_CENTRAL = np.linspace(-0.25, 0.25, 5_001)    # central view, 1e-4 spacing
K_FINE    = np.linspace(-0.08, 0.08, 16_001)   # fine grid for density modes
K_WIDE    = np.linspace(-2.0,  2.0, 80_001)    # wing asymptotics


# ──────────────────────────────────────────────────────────────────────────────
# Butterfly factor, density, survival
# ──────────────────────────────────────────────────────────────────────────────

def butterfly_factor(sl: WSVISlice, k: np.ndarray) -> np.ndarray:
    """
    g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2

    This is the Durrleman-condition density factor in total-variance form.
    """
    w   = sl.w(k)
    wp  = sl.w_prime(k)
    wpp = sl.w_double_prime(k)
    term1 = (1.0 - k * wp / (2.0 * w)) ** 2
    term2 = (wp ** 2 / 4.0) * (1.0 / w + 0.25)
    term3 = wpp / 2.0
    return term1 - term2 + term3


def implied_density(sl: WSVISlice, k: np.ndarray) -> np.ndarray:
    """
    Implied risk-neutral density via the Breeden-Litzenberger formula
    in total-variance coordinates:

        varrho(k) = g(k) * phi(d2) / sqrt(w(k))

    where phi is the standard normal pdf and
        d2 = -k / sqrt(w) - sqrt(w)/2.
    """
    w   = sl.w(k)
    sqrt_w = np.sqrt(w)
    d2 = -k / sqrt_w - sqrt_w / 2.0
    g  = butterfly_factor(sl, k)
    return g * _norm.pdf(d2) / sqrt_w


def survival_function(sl: WSVISlice, k: np.ndarray) -> np.ndarray:
    """
    Implied survival function (vertical-spread condition):
        C(k) = N(d2) - n(d2) * w'(k) / (2 * sqrt(w(k)))
    must satisfy 0 <= C(k) <= 1.
    """
    w   = sl.w(k)
    wp  = sl.w_prime(k)
    sqrt_w = np.sqrt(w)
    d2  = -k / sqrt_w - sqrt_w / 2.0
    return _norm.cdf(d2) - _norm.pdf(d2) * wp / (2.0 * sqrt_w)


# ──────────────────────────────────────────────────────────────────────────────
# Wing diagnostics
# ──────────────────────────────────────────────────────────────────────────────

def _wing_diagnostics(sl: WSVISlice) -> dict:
    """
    chi, C_±, varsigma*C_±, wing limit for g.
    """
    s, c = sl.s, sl.c
    chi  = s ** 2 / 4.0 + c / 2.0
    sqrt_chi = np.sqrt(chi)
    C_plus  = sqrt_chi + s / 2.0
    C_minus = sqrt_chi - s / 2.0
    varsigma_Cpm = sl.varsigma * max(C_plus, C_minus)

    # Wing limit of g: 1/4 - (varsigma*C_±)^2/16
    wing_g_limit = 0.25 - (sl.varsigma * C_plus) ** 2 / 16.0

    return {
        "chi": chi,
        "C_plus": C_plus,
        "C_minus": C_minus,
        "varsigma": sl.varsigma,
        "varsigma_C_pm": varsigma_Cpm,
        "varsigma_C_plus": sl.varsigma * C_plus,
        "varsigma_C_minus": sl.varsigma * C_minus,
        "wing_g_limit": wing_g_limit,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Base-member strict convexity check
# ──────────────────────────────────────────────────────────────────────────────

def check_base_strict_convexity(
    sigma_0: float = 0.25,
    T: float = 1.0,
    s: float = 0.0,
    c: float = 0.3,
    z_grid: np.ndarray | None = None,
) -> dict:
    """
    For c > 0, verify f''_base(z) > 0 everywhere.

    Analytic result: f''_base(z) = c / (8 B_base(z)^3)  with B_base > 0.
    """
    if z_grid is None:
        z_grid = np.linspace(-10.0, 10.0, 20_001)
    base = WSVISlice(sigma_0=sigma_0, T=T, s=s, c=c)
    fpp  = base.f_double_prime(z_grid)
    Bz   = base.B(z_grid)
    # Analytic formula for base member
    fpp_analytic = c / (8.0 * Bz ** 3)
    max_err_formula = float(np.max(np.abs(fpp - fpp_analytic)))
    min_fpp = float(np.min(fpp))
    return {
        "sigma_0": sigma_0, "T": T, "s": s, "c": c,
        "min_fpp": min_fpp,
        "max_err_vs_analytic": max_err_formula,
        "strictly_convex": bool(min_fpp > 0.0),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1 full diagnostics
# ──────────────────────────────────────────────────────────────────────────────

def run_figure1() -> dict:
    """Run all diagnostics for the published Figure 1 parameter set."""
    sl = WSVISlice(**FIG1)

    # 1. f''(0)
    z0 = np.array([0.0])
    fpp0 = float(sl.f_double_prime(z0)[0])
    fpp0_expected = FIG1["c"] + sum(
        a_j / lam_j ** 2
        for a_j, lam_j, n_j in zip(FIG1["a"], FIG1["lam"], FIG1["n"])
        if n_j == 1
    )  # = 0.3 - 0.35 - 0.35 = -0.40

    # 2. Wing diagnostics
    wing = _wing_diagnostics(sl)

    # 3. g(0)
    g0 = float(butterfly_factor(sl, np.array([0.0]))[0])

    # 4. Butterfly factor over wide grid
    g_wide = butterfly_factor(sl, K_WIDE)
    min_g = float(np.min(g_wide))
    g_wing_right = float(np.mean(g_wide[-500:]))
    g_wing_left  = float(np.mean(g_wide[:500]))

    # 5. Implied density — locate modes
    varrho = implied_density(sl, K_FINE)
    # Find local maxima by sign change of gradient
    dvarrho = np.diff(varrho)
    peaks = np.where((dvarrho[:-1] > 0) & (dvarrho[1:] < 0))[0] + 1
    mode_ks = K_FINE[peaks].tolist()

    # 6. Survival function bounds
    C_central = survival_function(sl, K_CENTRAL)
    C_ok = bool(np.all(C_central >= -1e-8) and np.all(C_central <= 1.0 + 1e-8))

    return {
        "fpp0_computed": fpp0,
        "fpp0_expected": fpp0_expected,
        "fpp0_error": abs(fpp0 - fpp0_expected),
        "g0": g0,
        "g0_published": 0.80,
        "g0_error": abs(g0 - 0.80),
        "wing": wing,
        "varsigma_Cpm_published": 0.033,
        "varsigma_Cpm_error": abs(wing["varsigma_C_plus"] - 0.033),
        "wing_g_limit": wing["wing_g_limit"],
        "wing_g_limit_published": 0.2499,
        "wing_g_limit_error": abs(wing["wing_g_limit"] - 0.2499),
        "g_right_tail_mean": g_wing_right,
        "g_left_tail_mean":  g_wing_left,
        "min_g_wide": min_g,
        "density_modes": mode_ks,
        "n_density_modes": len(mode_ks),
        "bimodal": bool(len(mode_ks) >= 2),
        "survival_bounded": C_ok,
        "passed_fpp0": bool(abs(fpp0 - fpp0_expected) < 1e-10),
        "passed_g0":   bool(abs(g0 - 0.80) < 0.01),
        "passed_varsigma_Cpm": bool(abs(wing["varsigma_C_plus"] - 0.033) < 0.002),
        "passed_wing_g_limit": bool(abs(wing["wing_g_limit"] - 0.2499) < 0.001),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────────────────────

def _make_plots(fig1_res: dict) -> None:
    sl     = WSVISlice(**FIG1)
    s_base = WSVISlice(sigma_0=FIG1["sigma_0"], T=FIG1["T"], s=FIG1["s"], c=FIG1["c"])

    # ── Figure 1 recreation ─────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Panel 1: implied vol
    ax = axes[0, 0]
    sigma_iv   = np.sqrt(sl.w(K_CENTRAL) / FIG1["T"])
    sigma_base = np.sqrt(s_base.w(K_CENTRAL) / FIG1["T"])
    ax.plot(K_CENTRAL, sigma_iv * 100,   "b-",  lw=2.0, label="WSVI (m=2)")
    ax.plot(K_CENTRAL, sigma_base * 100, "r--", lw=1.5, label="Base (m=0)")
    ax.set_title("Implied volatility σ(k) [%]")
    ax.set_xlabel("Log-moneyness k"); ax.set_ylabel("σ [%]")
    ax.legend(); ax.grid(True, alpha=0.3)

    # Panel 2: butterfly factor g(k)
    ax = axes[0, 1]
    g_central = butterfly_factor(sl, K_CENTRAL)
    ax.plot(K_CENTRAL, g_central, "b-", lw=1.8)
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.axhline(fig1_res["wing_g_limit"], color="gray", lw=1.0, ls=":",
               label=f"Wing limit ≈ {fig1_res['wing_g_limit']:.4f}")
    ax.scatter([0.0], [fig1_res["g0"]], color="red", zorder=5,
               label=f"g(0) ≈ {fig1_res['g0']:.3f}")
    ax.set_title("Butterfly factor g(k)")
    ax.set_xlabel("k"); ax.set_ylabel("g(k)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Panel 3: implied density
    ax = axes[1, 0]
    varrho = implied_density(sl, K_FINE)
    ax.plot(K_FINE, varrho, "b-", lw=1.8, label="WSVI density")
    for mode_k in fig1_res["density_modes"]:
        ax.axvline(mode_k, color="gray", lw=0.8, ls=":", alpha=0.8)
    ax.set_title("Implied risk-neutral density")
    ax.set_xlabel("k"); ax.set_ylabel("Density")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Panel 4: shape f(z) vs z
    ax = axes[1, 1]
    z_grid = np.linspace(-8.0, 8.0, 2_001)
    ax.plot(z_grid, sl.f(z_grid),     "b-",  lw=2.0, label="WSVI f(z)")
    ax.plot(z_grid, s_base.f(z_grid), "r--", lw=1.5, label="Base f(z)")
    ax.axhline(1.0, color="gray", lw=0.7, ls=":")
    ax.set_title("Shape function f(z)")
    ax.set_xlabel("z"); ax.set_ylabel("f(z)")
    ax.legend(); ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Exp 4: Figure 1 Recreation — W-shape WSVI vs Convex Base Member",
        fontsize=12,
    )
    fig.tight_layout()
    out1 = os.path.join(RESULTS_DIR, "exp_4_figure1.png")
    fig.savefig(out1, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to {out1}")

    # ── Base-member convexity stress plot ───────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    z_stress = np.linspace(-8.0, 8.0, 2_001)
    stress_params = [
        (0.0,  0.3, "s=0, c=0.3"),
        (-0.5, 0.2, "s=-0.5, c=0.2"),
        (0.3,  0.5, "s=0.3, c=0.5"),
        (0.0,  0.05, "s=0, c=0.05"),
    ]
    for s_v, c_v, lbl in stress_params:
        b = WSVISlice(sigma_0=0.25, T=1.0, s=s_v, c=c_v)
        ax2.plot(z_stress, b.f_double_prime(z_stress), lw=1.5, label=lbl)
    ax2.axhline(0, color="k", lw=0.7, ls="--")
    ax2.set_title("Base member f''(z): always positive for c > 0")
    ax2.set_xlabel("z"); ax2.set_ylabel("f''(z)")
    ax2.legend(); ax2.grid(True, alpha=0.3)
    out2 = os.path.join(RESULTS_DIR, "exp_4_base_convexity.png")
    fig2.savefig(out2, dpi=150)
    plt.close(fig2)
    print(f"  Plot saved to {out2}")


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def run() -> dict:
    """Run all Experiment 4 checks and persist results."""
    print("=" * 70)
    print("Experiment 4: WSVI Expressiveness and Figure 1 Recreation")
    print("=" * 70)

    # Figure 1 diagnostics
    print("\n--- Figure 1 diagnostics ---")
    fig1 = run_figure1()
    print(f"  f''(0): computed={fig1['fpp0_computed']:.6f}  expected={fig1['fpp0_expected']:.6f}"
          f"  err={fig1['fpp0_error']:.2e}  passed={fig1['passed_fpp0']}")
    print(f"  g(0):   computed={fig1['g0']:.4f}  published≈0.80"
          f"  err={fig1['g0_error']:.4e}  passed={fig1['passed_g0']}")
    wd = fig1["wing"]
    print(f"  chi={wd['chi']:.6f}  C+={wd['C_plus']:.4f}  C-={wd['C_minus']:.4f}")
    print(f"  varsigma*C+ ={wd['varsigma_C_plus']:.4f}  published≈0.033"
          f"  passed={fig1['passed_varsigma_Cpm']}")
    print(f"  wing g limit={fig1['wing_g_limit']:.6f}  published≈0.2499"
          f"  passed={fig1['passed_wing_g_limit']}")
    print(f"  min g (wide grid)={fig1['min_g_wide']:.4f}")
    print(f"  density modes: {[f'{m:.4f}' for m in fig1['density_modes']]}  bimodal={fig1['bimodal']}")
    print(f"  survival bounded: {fig1['survival_bounded']}")

    # Base member strict convexity
    print("\n--- Base-member strict convexity stress test ---")
    stress_cases = [
        (0.0, 0.3, 0.25, 1.0),
        (-0.5, 0.2, 0.3, 0.5),
        (0.3, 0.5, 0.2, 2.0),
        (0.0, 0.05, 0.4, 0.25),
    ]
    base_results = []
    all_convex = True
    for s_v, c_v, sig, T_v in stress_cases:
        res = check_base_strict_convexity(sigma_0=sig, T=T_v, s=s_v, c=c_v)
        base_results.append(res)
        print(f"  s={s_v}, c={c_v}: min_fpp={res['min_fpp']:.4e}"
              f"  convex={res['strictly_convex']}")
        if not res["strictly_convex"]:
            all_convex = False

    # Also verify Figure 1 parameters base member
    fig1_base_res = check_base_strict_convexity(
        sigma_0=FIG1["sigma_0"], T=FIG1["T"], s=FIG1["s"], c=FIG1["c"],
    )
    print(f"  Figure 1 base: min_fpp={fig1_base_res['min_fpp']:.4e}"
          f"  convex={fig1_base_res['strictly_convex']}")
    if not fig1_base_res["strictly_convex"]:
        all_convex = False

    overall_passed = (
        fig1["passed_fpp0"]
        and fig1["passed_g0"]
        and fig1["passed_varsigma_Cpm"]
        and fig1["passed_wing_g_limit"]
        and fig1["bimodal"]
        and fig1["survival_bounded"]
        and all_convex
    )
    print(f"\nOverall: {'PASS' if overall_passed else 'FAIL'}")

    results = {
        "figure1": fig1,
        "base_convexity_stress": base_results,
        "fig1_base_convexity": fig1_base_res,
        "all_base_convex": all_convex,
        "overall_passed": overall_passed,
    }

    json_path = os.path.join(RESULTS_DIR, "exp_4_results.json")
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"  JSON saved to {json_path}")

    _make_plots(fig1)

    return results


if __name__ == "__main__":
    run()
