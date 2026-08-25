"""
Experiment 7: Ray Factor Validation

Three equivalent representations of the ray factor R(z):

  R1(k) = 1 - k·w'(k) / (2·w(k))           [direct, in k-space]
  R2(z) = 1 - z·f'(z) / (2·f(z))           [shape coordinates]
  R3(z) = 0.5 + (P(z) - z·P'(z)) / (4·B(z)) [explicit via P, B components]

Identities verified:
  • R1 == R2 == R3  pointwise to 1e-12
  • Level-freeness: R(z) is unchanged when theta varies at fixed shape
  • ∂w/∂θ = f(z)·R(z)  (validated by finite differences)

Base member (m=0):
  B_base(z) = sqrt((1 + s·z)²/4 + c·z²/2)
  R_base(z) = 0.5 + 1 / (4·B_base(z)) > 0.5
"""

import sys
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from wsvi_slice import WSVISlice

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

TRIPLE_TOL      = 1e-12   # R1==R2==R3
LEVEL_FREE_TOL  = 1e-12   # R unchanged under theta variation
DERIV_FD_TOL    = 1e-6    # finite-difference dw/dtheta vs f·R
BASE_FORM_TOL   = 1e-12   # base member formula check

Z_GRID = np.linspace(-10.0, 10.0, 2001)

# ------------------------------------------------------------------
# Parameter sets
# ------------------------------------------------------------------
PARAM_SETS = [
    dict(sigma_0=0.20, T=1.0, s=0.0, c=0.3,
         a=[-0.35, -0.35], n=[1, 1],
         lam=[1.0, 1.0], eps=[+1, -1],
         label="Figure 1 params"),
    dict(sigma_0=0.30, T=0.5, s=-0.2, c=0.4,
         a=[0.3], n=[2], lam=[2.0], eps=[+1],
         label="Set 2"),
    dict(sigma_0=0.25, T=1.5, s=0.1, c=0.2,
         a=[], n=[], lam=[], eps=[],
         label="Base member"),
]


def R1_direct(k_grid, sl: WSVISlice):
    w  = sl.w(k_grid)
    dw = sl.w_prime(k_grid)
    return 1.0 - k_grid * dw / (2.0 * w)


def R2_shape(z_grid, sl: WSVISlice):
    f  = sl.f(z_grid)
    df = sl.f_prime(z_grid)
    return 1.0 - z_grid * df / (2.0 * f)


def R3_explicit(z_grid, sl: WSVISlice):
    """R(z) = 0.5 + (P(z) - z·P'(z)) / (4·B(z)) — analytic P' from slice."""
    P  = sl.P(z_grid)
    dP = sl.P_prime(z_grid)          # analytic P'(z), not finite differences
    B  = sl.B(z_grid)
    return 0.5 + (P - z_grid * dP) / (4.0 * B)


def B_base_formula(z, s, c):
    """Analytic B for the base member (m=0)."""
    return np.sqrt((1.0 + s * z) ** 2 / 4.0 + c * z ** 2 / 2.0)


def R_base_formula(z, s, c):
    """R_base = 0.5 + 1/(4·B_base) > 0.5."""
    return 0.5 + 1.0 / (4.0 * B_base_formula(z, s, c))


def partial_w_theta_fd(k, theta, s, c, amplitudes, scales, orders, sides, T_ref, h=1e-5):
    """Finite-difference ∂w/∂θ at fixed k."""
    def w_at_theta(th):
        sig = np.sqrt(th / T_ref)
        sl = WSVISlice(sigma_0=sig, T=T_ref, s=s, c=c,
                       a=amplitudes, lam=scales,
                       n=orders, eps=sides)
        return sl.w(np.atleast_1d(k))[0]

    return (w_at_theta(theta + h) - w_at_theta(theta - h)) / (2.0 * h)


def run_param_set(params, z_grid, ax, color):
    sl = WSVISlice(**{k: v for k, v in params.items() if k != "label"})
    k_grid = np.sqrt(sl.theta) * z_grid
    is_base = (len(sl.amplitudes) == 0)

    # --- Triple equivalence ---
    r1 = R1_direct(k_grid, sl)
    r2 = R2_shape(z_grid, sl)
    r3 = R3_explicit(z_grid, sl)

    diff_12 = float(np.max(np.abs(r1 - r2)))
    diff_23 = float(np.max(np.abs(r2 - r3)))
    triple_ok = (diff_12 < TRIPLE_TOL) and (diff_23 < TRIPLE_TOL)

    # --- Level-freeness ---
    theta_ref   = sl.theta
    T_ref       = sl.T
    theta_vals  = [theta_ref * 0.5, theta_ref, theta_ref * 2.0]
    r_at_z_half = []
    z_probe     = 1.0
    for th in theta_vals:
        sig_tmp = np.sqrt(th / T_ref)
        sl_tmp  = WSVISlice(sigma_0=sig_tmp, T=T_ref,
                            s=sl.s, c=sl.c,
                            a=sl.amplitudes, n=sl.orders,
                            lam=sl.scales, eps=sl.sides)
        r_at_z_half.append(R2_shape(np.array([z_probe]), sl_tmp)[0])

    level_spread = float(np.max(r_at_z_half) - np.min(r_at_z_half))
    level_free_ok = level_spread < LEVEL_FREE_TOL

    # --- ∂w/∂θ = f(z)·R(z) ---
    k_test   = np.sqrt(sl.theta) * z_probe
    dw_fd    = partial_w_theta_fd(k_test, sl.theta, sl.s, sl.c,
                                  sl.amplitudes, sl.scales,
                                  sl.orders, sl.sides, T_ref)
    f_R      = float(sl.f(np.array([z_probe]))[0]
                     * R2_shape(np.array([z_probe]), sl)[0])
    deriv_ok = abs(dw_fd - f_R) < DERIV_FD_TOL

    # --- Base member formula ---
    base_ok   = None
    if is_base:
        B_base   = B_base_formula(z_grid, sl.s, sl.c)
        R_base   = R_base_formula(z_grid, sl.s, sl.c)
        B_from_sl = sl.B(z_grid)
        base_ok  = bool(
            np.max(np.abs(B_from_sl - B_base)) < BASE_FORM_TOL
            and np.min(R_base) > 0.5 - 1e-12
        )

    # Plot
    ax.plot(z_grid, r2, color=color, lw=1.2, label=params["label"])
    if is_base:
        ax.plot(z_grid, R_base_formula(z_grid, sl.s, sl.c),
                color=color, lw=0.7, ls="--", label="R_base formula")
    ax.axhline(0.5, color="gray", lw=0.5, ls=":")

    return {
        "label": params["label"],
        "sigma_0": sl.sigma_0, "T": sl.T, "s": sl.s, "c": sl.c,
        "theta": float(sl.theta),
        "R1_R2_max_diff": diff_12,
        "R2_R3_max_diff": diff_23,
        "triple_ok": bool(triple_ok),
        "level_freeness_spread": level_spread,
        "level_free_ok": bool(level_free_ok),
        "dw_dtheta_fd": float(dw_fd),
        "f_times_R": float(f_R),
        "deriv_ok": bool(deriv_ok),
        "base_member_ok": base_ok,
    }


def main():
    n_sets = len(PARAM_SETS)
    fig, axes = plt.subplots(1, n_sets, figsize=(5 * n_sets, 5))
    if n_sets == 1:
        axes = [axes]

    colors = ["steelblue", "tomato", "seagreen"]
    all_results = []

    for i, params in enumerate(PARAM_SETS):
        res = run_param_set(params, Z_GRID, axes[i], colors[i])
        all_results.append(res)

        axes[i].set_title(params["label"], fontsize=8)
        axes[i].set_xlabel("z")
        axes[i].set_ylabel("R(z)")
        axes[i].legend(fontsize=7)
        axes[i].grid(True, alpha=0.3)

        print(f"\n{'='*60}")
        print(params["label"])
        print(f"  R1-R2 max diff: {res['R1_R2_max_diff']:.2e}, "
              f"R2-R3 max diff: {res['R2_R3_max_diff']:.2e}, "
              f"triple_ok: {res['triple_ok']}")
        print(f"  Level-freeness spread: {res['level_freeness_spread']:.2e}, "
              f"ok: {res['level_free_ok']}")
        print(f"  dw/dtheta FD={res['dw_dtheta_fd']:.6f}, "
              f"f·R={res['f_times_R']:.6f}, ok={res['deriv_ok']}")
        if res["base_member_ok"] is not None:
            print(f"  Base member formula ok: {res['base_member_ok']}")

    fig.suptitle("Exp 7: Ray Factor R(z) — Three Equivalent Forms",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    png_path  = os.path.join(RESULTS_DIR, "exp_7_ray_factor.png")
    json_path = os.path.join(RESULTS_DIR, "exp_7_results.json")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    with open(json_path, "w") as fh:
        json.dump(all_results, fh, indent=2)

    print(f"\nSaved: {png_path}")
    print(f"Saved: {json_path}")

    all_passed = all(
        r["triple_ok"] and r["level_free_ok"] and r["deriv_ok"]
        for r in all_results
    )
    print(f"\nAll checks passed: {all_passed}")
    return all_passed


if __name__ == "__main__":
    main()
