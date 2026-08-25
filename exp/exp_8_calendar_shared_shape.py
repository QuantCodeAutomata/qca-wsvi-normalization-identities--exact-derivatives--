"""
Experiment 8: Shared-Shape Calendar Spread Theorem

For a family of WSVI slices sharing the same shape function f(z)
(same s, c, amplitudes) and with theta(T) = sigma_0²·T:

  w(k; theta_i) = theta_i · f(k / sqrt(theta_i))

Theorems verified:
  1. R_f(z) >= 0  →  ∂w/∂θ = f·R >= 0  →  calendar monotonicity
  2. w(k; theta_2) >= w(k; theta_1)  for  theta_1 <= theta_2
  3. g_shape(k) = g_0(z) - θ·f'(z)²/16:  g is smallest at largest theta,
     so butterfly at theta_max implies butterfly everywhere
  4. g(k; theta_max) >= 0  for all k in the relevant range

Scenarios:
  (A) Base member:  sigma_0=0.25, T=[0.10, 0.50, 1.00, 2.00]
  (B) WSVI m=2:     sigma_0=0.20, T=[0.10, 0.50, 1.00],
                    s=0.0, c=0.3, a=[-0.35,-0.35], n=[1,1], lam=[1,1], eps=[+1,-1]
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

MONO_TOL      = 1e-12   # tolerance for w monotonicity
R_TOL         = 1e-12   # R >= 0 tolerance
G_TOL         = 1e-10   # g >= 0 tolerance
MONOTONE_FRAC = 1.0     # fraction of k-grid tested for monotonicity

K_GRID  = np.linspace(-2.0, 2.0, 1001)
Z_GRID  = np.linspace(-10.0, 10.0, 2001)

# ------------------------------------------------------------------
# Scenarios
# ------------------------------------------------------------------
SCENARIOS = [
    {
        "label": "Scenario A — Base member (m=0), sigma_0=0.25",
        "sigma_0": 0.25,
        "T_list": [0.10, 0.50, 1.00, 2.00],
        "s": 0.0, "c": 0.3,
        "amplitudes": [], "orders": [], "scales": [], "sides": [],
    },
    {
        "label": "Scenario B — WSVI m=2, sigma_0=0.20",
        "sigma_0": 0.20,
        "T_list": [0.10, 0.50, 1.00],
        "s": 0.0, "c": 0.3,
        "amplitudes": [-0.35, -0.35], "orders": [1, 1],
        "scales": [1.0, 1.0], "sides": [+1, -1],
    },
]


def g_factor(k_grid, sl: WSVISlice):
    """Butterfly factor g(k)."""
    w   = sl.w(k_grid)
    dw  = sl.w_prime(k_grid)
    ddw = sl.w_double_prime(k_grid)
    R   = 1.0 - k_grid * dw / (2.0 * w)
    return R ** 2 - (dw ** 2 / 4.0) * (1.0 / w + 0.25) + ddw / 2.0


def g_shape(k_grid, sl: WSVISlice):
    """g_shape = g_0(z) - θ·f'(z)²/16."""
    z    = k_grid / np.sqrt(sl.theta)
    f    = sl.f(z)
    df   = sl.f_prime(z)
    ddf  = sl.f_double_prime(z)
    R_z  = 1.0 - z * df / (2.0 * f)
    g0   = R_z ** 2 - df ** 2 / (4.0 * f) + ddf / 2.0
    return g0 - sl.theta * df ** 2 / 16.0


def ray_factor(z_grid, sl: WSVISlice):
    """Ray factor R(z) = 1 - z·f'(z)/(2·f(z))."""
    f  = sl.f(z_grid)
    df = sl.f_prime(z_grid)
    return 1.0 - z_grid * df / (2.0 * f)


def run_scenario(scen, ax_w, ax_g, ax_R, color_cycle):
    sigma_0 = scen["sigma_0"]
    T_list  = scen["T_list"]

    slices = [
        WSVISlice(sigma_0=sigma_0, T=T,
                  s=scen["s"], c=scen["c"],
                  a=scen["amplitudes"], n=scen["orders"],
                  lam=scen["scales"], eps=scen["sides"])
        for T in T_list
    ]

    # --- R_f(z) >= 0 ---
    sl_ref = slices[0]
    R_vals = ray_factor(Z_GRID, sl_ref)
    R_min  = float(R_vals.min())
    R_nonneg = R_min >= -R_TOL

    # --- w monotonicity ---
    w_matrices = [sl.w(K_GRID) for sl in slices]
    mono_ok = True
    mono_viol = 0
    for j in range(len(slices) - 1):
        diff = w_matrices[j + 1] - w_matrices[j]
        viol = int(np.sum(diff < -MONO_TOL))
        mono_viol += viol
        if viol > 0:
            mono_ok = False

    # --- g at each theta ---
    g_matrices    = [g_factor(K_GRID, sl) for sl in slices]
    g_shape_mats  = [g_shape(K_GRID, sl) for sl in slices]
    g_min_per_T   = [float(g.min()) for g in g_matrices]
    g_nonneg_all  = all(gm >= -G_TOL for gm in g_min_per_T)

    # Check: g is non-increasing in theta at FIXED z.
    # Identity: g(theta, z) = g_0(z) - theta * f'(z)^2/16  (shape-coordinate form)
    # Since f'(z)^2/16 >= 0 and theta_j increases, g_j(z) >= g_{j+1}(z) pointwise.
    # Evaluate via g_shape() using k = sqrt(theta)*z so that k/sqrt(theta) = z exactly.
    g_z_matrices = []
    for sl in slices:
        k_from_z = np.sqrt(sl.theta) * Z_GRID      # k values that map to Z_GRID
        g_z_matrices.append(g_shape(k_from_z, sl))

    g_mono_theta = True
    for j in range(len(slices) - 1):
        # g should decrease: g_j(z) - g_{j+1}(z) >= 0 at all z
        diff_g_z = g_z_matrices[j] - g_z_matrices[j + 1]
        if np.any(diff_g_z < -1e-10):
            g_mono_theta = False

    # --- Plots ---
    for sl, T, w_v, g_v, color in zip(slices, T_list, w_matrices,
                                       g_matrices, color_cycle):
        ax_w.plot(K_GRID, w_v, color=color, lw=1.2,
                  label=f"T={T:.2f}, θ={sl.theta:.4f}")
        ax_g.plot(K_GRID, g_v, color=color, lw=1.2, label=f"T={T:.2f}")

    ax_R.plot(Z_GRID, R_vals, color="steelblue", lw=1.2)
    ax_R.axhline(0, color="k", lw=0.5, ls=":")
    ax_g.axhline(0, color="k", lw=0.5, ls=":")

    results = {
        "label": scen["label"],
        "sigma_0": sigma_0,
        "T_list": T_list,
        "theta_list": [sl.theta for sl in slices],
        "s": scen["s"], "c": scen["c"],
        "R_min": R_min,
        "R_nonneg": bool(R_nonneg),
        "calendar_mono_ok": bool(mono_ok),
        "calendar_mono_violations": mono_viol,
        "g_min_per_T": g_min_per_T,
        "g_nonneg_all": bool(g_nonneg_all),
        "g_mono_in_theta": bool(g_mono_theta),
    }

    print(f"\n{'='*60}")
    print(scen["label"])
    print(f"  R_min={R_min:.6f}, R>=0: {R_nonneg}")
    print(f"  Calendar monotonicity: {mono_ok} (violations: {mono_viol})")
    print(f"  g>=0 at all T: {g_nonneg_all}")
    print(f"  g decreasing in theta: {g_mono_theta}")
    print(f"  g_min per T: {[f'{x:.4f}' for x in g_min_per_T]}")
    return results


def main():
    n_scen = len(SCENARIOS)
    fig, axes = plt.subplots(n_scen, 3, figsize=(15, 4 * n_scen))
    if n_scen == 1:
        axes = [axes]

    COLORS = [
        ["steelblue", "tomato", "seagreen", "mediumpurple"],
        ["darkorange", "royalblue", "crimson"],
    ]

    all_results = []
    for i, scen in enumerate(SCENARIOS):
        ax_w, ax_g, ax_R = axes[i][0], axes[i][1], axes[i][2]
        res = run_scenario(scen, ax_w, ax_g, ax_R, COLORS[i])
        all_results.append(res)

        ax_w.set_title(f"{scen['label']}\nTotal variance w(k)", fontsize=7)
        ax_w.set_xlabel("k"); ax_w.set_ylabel("w(k)")
        ax_w.legend(fontsize=7); ax_w.grid(True, alpha=0.3)

        ax_g.set_title("Butterfly factor g(k)", fontsize=7)
        ax_g.set_xlabel("k"); ax_g.set_ylabel("g(k)")
        ax_g.legend(fontsize=7); ax_g.grid(True, alpha=0.3)

        ax_R.set_title("Ray factor R(z)", fontsize=7)
        ax_R.set_xlabel("z"); ax_R.set_ylabel("R(z)")
        ax_R.grid(True, alpha=0.3)

    fig.suptitle("Exp 8: Shared-Shape Calendar Spread Theorem",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    png_path  = os.path.join(RESULTS_DIR, "exp_8_calendar.png")
    json_path = os.path.join(RESULTS_DIR, "exp_8_results.json")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    with open(json_path, "w") as fh:
        json.dump(all_results, fh, indent=2)

    print(f"\nSaved: {png_path}")
    print(f"Saved: {json_path}")

    all_passed = all(
        r["R_nonneg"] and r["calendar_mono_ok"] and r["g_nonneg_all"]
        and r["g_mono_in_theta"]
        for r in all_results
    )
    print(f"\nAll checks passed: {all_passed}")
    return all_passed


if __name__ == "__main__":
    main()
