"""
Experiment 5: Wing-Separation Theorem Validation

Validates that the asymptotic slopes of the WSVI shape function f(z) as z→±∞
depend only on (s, c) via C_± = sqrt(chi) ± s/2 with chi = s²/4 + c/2,
regardless of the amplitude structure.

Wing slopes of total variance:
  w(k)/k  → varsigma * C_+  as k → +∞
  w(k)/(-k) → varsigma * C_-  as k → -∞

Admissibility check: varsigma * max(C_+, C_-) <= 2.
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

# ------------------------------------------------------------------
# Wide z-grid for asymptotic estimation
# ------------------------------------------------------------------
Z_WIDE = np.linspace(-200.0, 200.0, 40001)
Z_TAIL_FRAC = 0.95   # use outer 5 % of z-grid for slope estimation


def theoretical_slopes(s, c):
    """Return (C_+, C_-) from the wing-separation formula."""
    chi = s ** 2 / 4.0 + c / 2.0
    sqrt_chi = np.sqrt(chi)
    C_plus = sqrt_chi + s / 2.0
    C_minus = sqrt_chi - s / 2.0
    return C_plus, C_minus


def estimate_slopes(sl: WSVISlice, z_grid: np.ndarray):
    """Estimate asymptotic slopes of f(z)/|z| at the tails of z_grid."""
    f_vals = sl.f(z_grid)

    # Use average over the outermost fraction for robustness
    n_pts = len(z_grid)
    n_tail = max(1, int(n_pts * (1.0 - Z_TAIL_FRAC)))

    slope_right = np.mean(f_vals[-n_tail:] / z_grid[-n_tail:])
    slope_left = np.mean(f_vals[:n_tail] / (-z_grid[:n_tail]))

    wing_slope_plus = sl.varsigma * slope_right    # w(k)/k → varsigma * C_+
    wing_slope_minus = sl.varsigma * slope_left    # w(k)/(-k) → varsigma * C_-
    return slope_right, slope_left, wing_slope_plus, wing_slope_minus


# ------------------------------------------------------------------
# Parameter scenarios
# ------------------------------------------------------------------
SCENARIOS = [
    {
        "label": "Set 1 — sigma_0=0.20, T=1.0, s=0.0, c=0.3",
        "sigma_0": 0.20, "T": 1.0, "s": 0.0, "c": 0.3,
        "configs": [
            {"tag": "(a) m=0 (base)",
             "amplitudes": [], "orders": [], "scales": [], "sides": []},
            {"tag": "(b) m=2",
             "amplitudes": [-0.35, -0.35], "orders": [1, 1],
             "scales": [1.0, 1.0], "sides": [+1, -1]},
        ],
    },
    {
        "label": "Set 2 — sigma_0=0.30, T=0.5, s=-0.2, c=0.4",
        "sigma_0": 0.30, "T": 0.5, "s": -0.2, "c": 0.4,
        "configs": [
            {"tag": "(a) m=0 (base)",
             "amplitudes": [], "orders": [], "scales": [], "sides": []},
            {"tag": "(b) m=1",
             "amplitudes": [0.3], "orders": [2], "scales": [2.0], "sides": [+1]},
        ],
    },
    {
        "label": "Set 3 — sigma_0=0.15, T=2.0, s=0.1, c=0.2",
        "sigma_0": 0.15, "T": 2.0, "s": 0.1, "c": 0.2,
        "configs": [
            {"tag": "(a) m=0 (base)",
             "amplitudes": [], "orders": [], "scales": [], "sides": []},
            {"tag": "(b) m=3",
             "amplitudes": [0.2, -0.3, 0.1], "orders": [1, 2, 3],
             "scales": [1.5, 1.0, 2.0], "sides": [+1, -1, +1]},
        ],
    },
]

SLOPE_TOL = 5e-3    # tolerance for slope convergence across configs
ADMIS_TOL = 1e-12   # strict inequality check margin


def run_scenario(scen, ax_f, ax_w, color_cycle):
    """Run one parameter scenario and return a result dict."""
    sigma_0 = scen["sigma_0"]
    T = scen["T"]
    s = scen["s"]
    c = scen["c"]

    C_plus_th, C_minus_th = theoretical_slopes(s, c)

    results_configs = []
    slope_rights, slope_lefts = [], []
    sl = None

    for cfg, color in zip(scen["configs"], color_cycle):
        sl = WSVISlice(
            sigma_0=sigma_0, T=T, s=s, c=c,
            a=cfg["amplitudes"], n=cfg["orders"],
            lam=cfg["scales"], eps=cfg["sides"],
        )

        sr, sl_left, ws_plus, ws_minus = estimate_slopes(sl, Z_WIDE)
        slope_rights.append(sr)
        slope_lefts.append(sl_left)

        # Plot f(z) / |z| to show convergence
        z_pos = Z_WIDE[Z_WIDE > 0]
        z_neg = Z_WIDE[Z_WIDE < 0]
        f_pos = sl.f(z_pos) / z_pos
        f_neg = sl.f(z_neg) / (-z_neg)

        ax_f.plot(z_pos, f_pos, color=color, lw=0.8, label=cfg["tag"])
        ax_f.plot(np.abs(z_neg), f_neg, color=color, lw=0.8, ls="--")

        # Plot w(k)/|k| on k-grid
        k_pos = sl.varsigma * z_pos
        k_neg = sl.varsigma * z_neg
        w_pos = sl.w(k_pos) / k_pos
        w_neg = sl.w(k_neg) / (-k_neg)
        ax_w.plot(k_pos, w_pos, color=color, lw=0.8, label=cfg["tag"])
        ax_w.plot(np.abs(k_neg), w_neg, color=color, lw=0.8, ls="--")

        results_configs.append({
            "tag": cfg["tag"],
            "slope_right_est": float(sr),
            "slope_left_est": float(sl_left),
            "wing_slope_plus_est": float(ws_plus),
            "wing_slope_minus_est": float(ws_minus),
        })

    # Theoretical asymptote lines
    ax_f.axhline(C_plus_th, color="k", lw=1.2, ls=":", label=f"C+ = {C_plus_th:.4f}")
    ax_f.axhline(C_minus_th, color="gray", lw=1.2, ls=":", label=f"C- = {C_minus_th:.4f}")
    ax_w.axhline(sl.varsigma * C_plus_th, color="k", lw=1.2, ls=":")
    ax_w.axhline(sl.varsigma * C_minus_th, color="gray", lw=1.2, ls=":")

    # Convergence check: all configs should give the same slopes
    slopes_agree_right = np.max(np.abs(np.array(slope_rights) - C_plus_th)) < SLOPE_TOL
    slopes_agree_left = np.max(np.abs(np.array(slope_lefts) - C_minus_th)) < SLOPE_TOL

    # Admissibility check
    varsigma = sigma_0 * np.sqrt(T)
    lee_bound = varsigma * max(C_plus_th, C_minus_th)
    admissible = lee_bound <= 2.0 + ADMIS_TOL

    return {
        "label": scen["label"],
        "sigma_0": sigma_0, "T": T, "s": s, "c": c,
        "chi": float(s ** 2 / 4 + c / 2),
        "C_plus_theoretical": float(C_plus_th),
        "C_minus_theoretical": float(C_minus_th),
        "varsigma": float(varsigma),
        "lee_bound": float(lee_bound),
        "admissible": bool(admissible),
        "slopes_agree_right": bool(slopes_agree_right),
        "slopes_agree_left": bool(slopes_agree_left),
        "configs": results_configs,
    }


def main():
    fig, axes = plt.subplots(len(SCENARIOS), 2,
                             figsize=(14, 4 * len(SCENARIOS)))
    if len(SCENARIOS) == 1:
        axes = [axes]

    all_results = []
    COLORS = [["steelblue", "tomato"], ["seagreen", "darkorange"],
              ["mediumpurple", "saddlebrown"]]

    for i, scen in enumerate(SCENARIOS):
        ax_f, ax_w = axes[i][0], axes[i][1]
        res = run_scenario(scen, ax_f, ax_w, COLORS[i])
        all_results.append(res)

        ax_f.set_title(f"{scen['label']}\nf(z)/|z|", fontsize=8)
        ax_f.set_xlabel("|z|")
        ax_f.set_ylabel("f(z)/|z|")
        ax_f.set_xlim(0, 200)
        ax_f.legend(fontsize=7)
        ax_f.grid(True, alpha=0.3)

        ax_w.set_title(f"w(k)/|k|", fontsize=8)
        ax_w.set_xlabel("|k|")
        ax_w.set_ylabel("w(k)/|k|")
        ax_w.set_xlim(0, None)
        ax_w.legend(fontsize=7)
        ax_w.grid(True, alpha=0.3)

        # Print summary
        print(f"\n{'='*60}")
        print(scen["label"])
        print(f"  chi={res['chi']:.4f}, C+={res['C_plus_theoretical']:.4f}, "
              f"C-={res['C_minus_theoretical']:.4f}")
        print(f"  varsigma={res['varsigma']:.4f}, "
              f"Lee bound={res['lee_bound']:.4f}, admissible={res['admissible']}")
        for cfg in res["configs"]:
            print(f"  {cfg['tag']}: est C+={cfg['slope_right_est']:.4f}, "
                  f"est C-={cfg['slope_left_est']:.4f}")
        print(f"  slopes_agree_right={res['slopes_agree_right']}, "
              f"slopes_agree_left={res['slopes_agree_left']}")

    fig.suptitle("Exp 5: Wing-Separation Theorem — f(z)/|z| and w(k)/|k|",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    png_path = os.path.join(RESULTS_DIR, "exp_5_wing_slopes.png")
    json_path = os.path.join(RESULTS_DIR, "exp_5_results.json")

    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    with open(json_path, "w") as fh:
        json.dump(all_results, fh, indent=2)

    print(f"\nSaved: {png_path}")
    print(f"Saved: {json_path}")

    # Final validation summary
    all_passed = all(
        r["admissible"] and r["slopes_agree_right"] and r["slopes_agree_left"]
        for r in all_results
    )
    print(f"\nAll checks passed: {all_passed}")
    return all_passed


if __name__ == "__main__":
    main()
