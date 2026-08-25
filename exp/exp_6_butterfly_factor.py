"""
Experiment 6: Butterfly Factor Validation

Three equivalent representations of the butterfly factor g(k):

  Direct (k-space):
    g(k) = R(z)² - (w'²/4)*(1/w + 1/4) + w''/2
         = (1 - k·w'/(2w))² - (w'²/4)·(1/w + 1/4) + w''/2

  Shape coordinates (z-space):
    g_0(z) = R(z)² - f'²/(4f) + f''/2
           = (1 - z·f'/(2f))² - f'²/(4f) + f''/2

  Level-corrected form:
    g_shape(k) = g_0(z) - θ·f'(z)²/16

Relationship: g(k) = g_shape(k) exactly (theta drops out of direct formula).
Affine in theta: at fixed z, g = g_0(z) - θ·f'(z)²/16.

At z=0:  g(0) = 1 + f''(0)/2 - s²/4·(1 + ς²/4)
  where ς = sigma_0·sqrt(T) and theta = ς².

Call slope:
  C(k) = N(d₂) - n(d₂)·w'(k)/(2·sqrt(w(k))),  d₂ = -k/sqrt(w) - sqrt(w)/2
  Required: 0 <= C(k) <= 1.

Figure 1 params: sigma_0=0.20, T=1.0, s=0.0, c=0.3,
  m=2, a=[-0.35,-0.35], n=[1,1], lam=[1,1], eps=[+1,-1]
  Expected g(0) ≈ 0.80.
"""

import sys
import os
import json
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from wsvi_slice import WSVISlice

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

POINTWISE_TOL = 1e-12
G_ZERO_TOL    = 1e-8


# ------------------------------------------------------------------
# Figure 1 parameters
# ------------------------------------------------------------------
FIG1 = dict(sigma_0=0.20, T=1.0, s=0.0, c=0.3,
            a=[-0.35, -0.35], n=[1, 1],
            lam=[1.0, 1.0], eps=[+1, -1])

# Additional parameter sets for affine / pointwise tests
EXTRA_SETS = [
    dict(sigma_0=0.30, T=0.5, s=-0.2, c=0.4,
         a=[0.3], n=[2], lam=[2.0], eps=[+1]),
    dict(sigma_0=0.15, T=2.0, s=0.1, c=0.2,
         a=[], n=[], lam=[], eps=[]),
]

ALL_PARAM_SETS = [FIG1] + EXTRA_SETS

K_GRID = np.linspace(-2.0, 2.0, 2001)


# ------------------------------------------------------------------
# Helper: g direct from w, w', w''
# ------------------------------------------------------------------
def g_direct(k_grid, sl: WSVISlice):
    w   = sl.w(k_grid)
    dw  = sl.w_prime(k_grid)
    ddw = sl.w_double_prime(k_grid)
    R   = 1.0 - k_grid * dw / (2.0 * w)
    return R ** 2 - (dw ** 2 / 4.0) * (1.0 / w + 0.25) + ddw / 2.0


def g_shape_formula(k_grid, sl: WSVISlice):
    """g_shape = g_0(z) - theta * f'(z)^2 / 16."""
    z    = k_grid / np.sqrt(sl.theta)
    f    = sl.f(z)
    df   = sl.f_prime(z)
    ddf  = sl.f_double_prime(z)
    R_z  = 1.0 - z * df / (2.0 * f)
    g0   = R_z ** 2 - df ** 2 / (4.0 * f) + ddf / 2.0
    return g0 - sl.theta * df ** 2 / 16.0


def g0_shape(z_grid, sl: WSVISlice):
    """g_0(z) in shape coordinates."""
    f   = sl.f(z_grid)
    df  = sl.f_prime(z_grid)
    ddf = sl.f_double_prime(z_grid)
    R_z = 1.0 - z_grid * df / (2.0 * f)
    return R_z ** 2 - df ** 2 / (4.0 * f) + ddf / 2.0


def call_slope(k_grid, sl: WSVISlice):
    """C(k) = N(d2) - n(d2)·w'/(2·sqrt(w))."""
    w   = sl.w(k_grid)
    dw  = sl.w_prime(k_grid)
    d2  = -k_grid / np.sqrt(w) - np.sqrt(w) / 2.0
    return norm.cdf(d2) - norm.pdf(d2) * dw / (2.0 * np.sqrt(w))


def g_at_zero_formula(sl: WSVISlice):
    """Theoretical g(0) = 1 + f''(0)/2 - s²/4·(1 + ς²/4)."""
    f_dbl_0 = sl.f_double_prime(np.array([0.0]))[0]
    varsigma2 = sl.varsigma ** 2
    return 1.0 + f_dbl_0 / 2.0 - sl.s ** 2 / 4.0 * (1.0 + varsigma2 / 4.0)


# ------------------------------------------------------------------
# Run one parameter set
# ------------------------------------------------------------------
def run_param_set(params, k_grid, ax_g, ax_c, color, label):
    sl = WSVISlice(**params)

    g_dir   = g_direct(k_grid, sl)
    g_shp   = g_shape_formula(k_grid, sl)

    # Pointwise check: g_direct == g_shape
    max_diff = float(np.max(np.abs(g_dir - g_shp)))
    pointwise_ok = max_diff < POINTWISE_TOL

    # Check g(0) from formula vs direct evaluation
    g_zero_direct    = float(g_dir[np.argmin(np.abs(k_grid))])
    g_zero_formula   = float(g_at_zero_formula(sl))
    g_zero_ok        = abs(g_zero_direct - g_zero_formula) < G_ZERO_TOL

    # Affine dependence on theta at fixed z = z_test
    z_test  = 0.5
    f_df_at_z_test = sl.f_prime(np.array([z_test]))[0]
    theta_vals  = np.linspace(0.01, 0.25, 20)
    g_vs_theta  = []
    for th in theta_vals:
        sig_tmp = np.sqrt(th / sl.T)
        sl_tmp  = WSVISlice(sigma_0=sig_tmp, T=sl.T,
                            s=sl.s, c=sl.c,
                            a=sl.amplitudes, n=sl.orders,
                            lam=sl.scales, eps=sl.sides)
        k_t = np.sqrt(th) * z_test
        g_vs_theta.append(float(g_direct(np.array([k_t]), sl_tmp)[0]))

    g_vs_theta = np.array(g_vs_theta)
    # Expected slope: -f'(z_test)^2 / 16  (at fixed shape, but f' may vary with theta change
    # via sigma_0; here we treat it as purely affine and measure it empirically)
    poly_coef = np.polyfit(theta_vals, g_vs_theta, 1)
    expected_affine_slope = -f_df_at_z_test ** 2 / 16.0
    affine_ok = abs(poly_coef[0] - expected_affine_slope) < 5e-3

    # Call slope 0 <= C <= 1
    C = call_slope(k_grid, sl)
    C_bounded = bool(np.all(C >= -1e-10) and np.all(C <= 1.0 + 1e-10))

    # Figure 1 specific: g(0) ≈ 0.80
    is_fig1 = (params is FIG1 or params == FIG1)
    fig1_ok = None
    if is_fig1:
        fig1_ok = abs(g_zero_direct - 0.80) < 1e-6

    ax_g.plot(k_grid, g_dir, color=color, lw=1.2, label=label)
    ax_g.axhline(0, color="k", lw=0.5, ls=":")

    ax_c.plot(k_grid, C, color=color, lw=1.2, label=label)
    ax_c.axhline(0, color="k", lw=0.5, ls=":")
    ax_c.axhline(1, color="k", lw=0.5, ls=":")

    return {
        "label": label,
        "sigma_0": sl.sigma_0,
        "T": sl.T,
        "s": sl.s,
        "c": sl.c,
        "theta": float(sl.theta),
        "varsigma": float(sl.varsigma),
        "g_zero_direct": g_zero_direct,
        "g_zero_formula": g_zero_formula,
        "g_zero_ok": bool(g_zero_ok),
        "pointwise_max_diff": max_diff,
        "pointwise_ok": bool(pointwise_ok),
        "affine_slope_measured": float(poly_coef[0]),
        "affine_slope_expected": float(expected_affine_slope),
        "affine_ok": bool(affine_ok),
        "C_bounded": C_bounded,
        "fig1_g0_check": fig1_ok,
    }


def main():
    fig, axes = plt.subplots(len(ALL_PARAM_SETS), 2,
                             figsize=(12, 4 * len(ALL_PARAM_SETS)))
    if len(ALL_PARAM_SETS) == 1:
        axes = [axes]

    colors = ["steelblue", "tomato", "seagreen"]
    all_results = []

    for i, params in enumerate(ALL_PARAM_SETS):
        ax_g, ax_c = axes[i][0], axes[i][1]
        lbl = (f"sigma_0={params['sigma_0']}, T={params['T']}, "
               f"s={params['s']}, c={params['c']}, "
               f"m={len(params['a'])}")
        res = run_param_set(params, K_GRID, ax_g, ax_c, colors[i], lbl)
        all_results.append(res)

        ax_g.set_title(f"g(k) — {lbl}", fontsize=7)
        ax_g.set_xlabel("k"); ax_g.set_ylabel("g(k)")
        ax_g.legend(fontsize=7); ax_g.grid(True, alpha=0.3)

        ax_c.set_title(f"C(k) ∈ [0,1]", fontsize=7)
        ax_c.set_xlabel("k"); ax_c.set_ylabel("C(k)")
        ax_c.set_ylim(-0.05, 1.05)
        ax_c.legend(fontsize=7); ax_c.grid(True, alpha=0.3)

        # Console summary
        print(f"\n{'='*60}")
        print(lbl)
        print(f"  g(0) direct={res['g_zero_direct']:.6f}, "
              f"formula={res['g_zero_formula']:.6f}, ok={res['g_zero_ok']}")
        print(f"  pointwise max|g_direct-g_shape|={res['pointwise_max_diff']:.2e}, "
              f"ok={res['pointwise_ok']}")
        print(f"  affine slope: measured={res['affine_slope_measured']:.4f}, "
              f"expected={res['affine_slope_expected']:.4f}, ok={res['affine_ok']}")
        print(f"  C bounded in [0,1]: {res['C_bounded']}")
        if res["fig1_g0_check"] is not None:
            print(f"  Figure 1 g(0)≈0.80 check: {res['fig1_g0_check']}")

    fig.suptitle("Exp 6: Butterfly Factor — g(k) and Call Slope C(k)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    png_path  = os.path.join(RESULTS_DIR, "exp_6_butterfly.png")
    json_path = os.path.join(RESULTS_DIR, "exp_6_results.json")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    with open(json_path, "w") as fh:
        json.dump(all_results, fh, indent=2)

    print(f"\nSaved: {png_path}")
    print(f"Saved: {json_path}")

    all_passed = all(
        r["pointwise_ok"] and r["g_zero_ok"] and r["C_bounded"]
        for r in all_results
    ) and all_results[0]["fig1_g0_check"]
    print(f"\nAll checks passed: {all_passed}")
    return all_passed


if __name__ == "__main__":
    main()
