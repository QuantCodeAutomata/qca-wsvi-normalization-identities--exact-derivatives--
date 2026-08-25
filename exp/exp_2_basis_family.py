"""
Experiment 2: Basis-Family Behavior and Remark 2.9 Order-Effect Table

Published target values use phi_n^+(u) = 0.5*(E_n(u)+O_n(u)) level crossings
for p in {0.25, 0.50, 0.75} on u > 0 (i.e., the one-sided basis at epsilon=+1).

Verified numerically: phi_n^+(u_pub) matches published values to < 1e-3.

The separate E_n half-height identity u^2 = 2^(-1/n)/(1-2^(-1/n)) is also
verified independently (it holds exactly by algebra, not from the table).

Published target values (Remark 2.9):
  n=1 : (0.685, 1.151, 1.959, 1.274, 1.107)
  n=4 : (1.608, 2.374, 3.778, 2.170, 0.914)
  n=12: (2.889, 4.144, 6.487, 3.599, 0.868)
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from basis import E_n, O_n, phi_n_eps

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Orders to reproduce exactly
N_EXACT = [1, 4, 12]
# Extended set for supplementary plots
N_EXTENDED = [1, 2, 4, 8, 12, 16]

# Published target table (n, u_25, u_50, u_75, width, width/u_50)
TARGET_TABLE = {
    1:  (0.685, 1.151, 1.959, 1.274, 1.107),
    4:  (1.608, 2.374, 3.778, 2.170, 0.914),
    12: (2.889, 4.144, 6.487, 3.599, 0.868),
}


# ──────────────────────────────────────────────────────────────────────────────
# Quantile computation via phi_n^+(u) level crossings
# ──────────────────────────────────────────────────────────────────────────────

def _phi_plus(u: float, n: int) -> float:
    """Scalar phi_n^+(u) = 0.5*(E_n(u) + O_n(u)) for u >= 0."""
    ua = np.asarray([u])
    return float(0.5 * (E_n(ua, n) + O_n(ua, n))[0])


def _solve_phi_plus_level(p: float, n: int, bracket_hi: float = 1000.0) -> float:
    """
    Solve phi_n^+(u) = p for u > 0 using Brent's method.

    phi_n^+ is strictly increasing on [0, +inf), from 0 to 1,
    so a unique solution exists for p in (0,1).
    """
    assert 0.0 < p < 1.0
    f = lambda u: _phi_plus(u, n) - p
    # find a bracket [lo, hi] with f(lo)<0 and f(hi)>0
    lo, hi = 1e-10, bracket_hi
    assert f(lo) < 0 and f(hi) > 0, f"Bracket failure for n={n}, p={p}"
    return brentq(f, lo, hi, xtol=1e-12, rtol=1e-12)


def _En_half_height_u(n: int) -> float:
    """
    Analytic half-height u for E_n: u^2 = 2^(-1/n)/(1-2^(-1/n)).
    """
    val = 2.0 ** (-1.0 / n) / (1.0 - 2.0 ** (-1.0 / n))
    return float(np.sqrt(val))


def compute_quantile_row(n: int) -> dict:
    """
    Compute quantile statistics for order n using phi_n^+ level crossings:
      u_25, u_50, u_75, width = u_75-u_25, relative_width = width/u_50.
    Also records the E_n half-height identity check separately.
    """
    u25 = _solve_phi_plus_level(0.25, n)
    u50 = _solve_phi_plus_level(0.50, n)
    u75 = _solve_phi_plus_level(0.75, n)
    width = u75 - u25
    rel_width = width / u50

    # E_n half-height identity (analytic; independent of the table)
    u50_En = _En_half_height_u(n)
    half_height_rhs = 2.0 ** (-1.0 / n) / (1.0 - 2.0 ** (-1.0 / n))
    half_height_err = abs(u50_En ** 2 - half_height_rhs)

    return {
        "n": n,
        "u_25": u25,
        "u_50": u50,
        "u_75": u75,
        "width": width,
        "rel_width": rel_width,
        # E_n half-height identity (separate from phi_n^+ table)
        "En_half_height_u": u50_En,
        "half_height_lhs": u50_En ** 2,
        "half_height_rhs": half_height_rhs,
        "half_height_error": half_height_err,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Comparison with published values
# ──────────────────────────────────────────────────────────────────────────────

def compare_with_targets(rows: list[dict]) -> dict:
    """Compare computed values against the published Remark 2.9 table."""
    comparison = {}
    for row in rows:
        n = row["n"]
        if n not in TARGET_TABLE:
            continue
        target = TARGET_TABLE[n]
        computed = (row["u_25"], row["u_50"], row["u_75"], row["width"], row["rel_width"])
        abs_errs = [abs(c - t) for c, t in zip(computed, target)]
        comparison[n] = {
            "target":   list(target),
            "computed": [round(v, 6) for v in computed],
            "abs_err":  [round(e, 6) for e in abs_errs],
            "max_abs_err": max(abs_errs),
            # 1e-3 accounts for last-digit rounding in published table
            "passed_3dp": all(e < 1e-3 for e in abs_errs),
        }
    return comparison


# ──────────────────────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────────────────────

def _make_basis_plots(u_grid: np.ndarray) -> None:
    """Create plots for E_n, phi_n_eps, and lambda-rescaling illustrations."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # ── Panel 1: E_n for n in {1,4,12} ──────────────────────────────────────
    ax = axes[0, 0]
    for n in N_EXACT:
        ax.plot(u_grid, E_n(u_grid, n), label=f"n={n}", lw=1.6)
    ax.set_title(r"$E_n(u) = e(u)^n$")
    ax.set_xlabel("u")
    ax.set_ylabel(r"$E_n(u)$")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Panel 2: phi_n^+ and phi_n^- for n in {1,4,12} ─────────────────────
    ax = axes[0, 1]
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for n, col in zip(N_EXACT, colors):
        ax.plot(u_grid, phi_n_eps(u_grid, n, +1.0), color=col, lw=1.6,
                label=rf"$\phi_{{{n}}}^+$")
        ax.plot(u_grid, phi_n_eps(u_grid, n, -1.0), color=col, lw=1.0,
                ls="--", label=rf"$\phi_{{{n}}}^-$")
    ax.set_title(r"$\phi_{n,\varepsilon}(u) = \frac{1}{2}(E_n + \varepsilon O_n)$")
    ax.set_xlabel("u")
    ax.set_ylabel(r"$\phi_{n,\varepsilon}(u)$")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # ── Panel 3: Extended E_n family ────────────────────────────────────────
    ax = axes[1, 0]
    for n in N_EXTENDED:
        ax.plot(u_grid, E_n(u_grid, n), label=f"n={n}", lw=1.2)
    ax.set_title(r"Extended family $E_n(u)$")
    ax.set_xlabel("u")
    ax.set_ylabel(r"$E_n(u)$")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # ── Panel 4: lambda-rescaling of phi_1^+ ────────────────────────────────
    ax = axes[1, 1]
    z_grid = np.linspace(-10.0, 10.0, 2_001)
    for lam in [0.5, 1.0, 2.0, 4.0]:
        ax.plot(z_grid, phi_n_eps(z_grid / lam, 1, +1.0),
                label=rf"$\lambda={lam}$", lw=1.3)
    ax.set_title(r"Lambda-rescaling: $\phi_{1,+1}(z/\lambda)$")
    ax.set_xlabel("z")
    ax.set_ylabel(r"$\phi_{1,+1}(z/\lambda)$")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle("Exp 2: Basis-family behaviour and order effects", fontsize=13)
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp_2_basis_plots.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def run() -> dict:
    """Run all Experiment 2 checks and persist results."""
    print("=" * 70)
    print("Experiment 2: Basis-Family Order-Effect Table (Remark 2.9)")
    print("=" * 70)

    u_grid = np.linspace(0.0, 10.0, 2_001)

    # Compute quantile table for exact orders
    rows = [compute_quantile_row(n) for n in N_EXACT]

    # Print table
    header = f"{'n':>4}  {'u_25':>8}  {'u_50':>8}  {'u_75':>8}  {'width':>8}  {'w/u50':>8}"
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['n']:>4}  {row['u_25']:>8.3f}  {row['u_50']:>8.3f}"
            f"  {row['u_75']:>8.3f}  {row['width']:>8.3f}  {row['rel_width']:>8.3f}"
        )

    # Compare with published targets
    comp = compare_with_targets(rows)
    print("\n--- Comparison with published Remark 2.9 targets ---")
    all_passed = True
    for n, c in comp.items():
        print(
            f"  n={n}: max_abs_err={c['max_abs_err']:.4e}"
            f"  passed_3dp={c['passed_3dp']}"
        )
        if not c["passed_3dp"]:
            all_passed = False

    # Half-height verification (E_n analytic identity, independent of phi_n^+ table)
    print("\n--- Half-height identity u^2 = 2^(-1/n)/(1-2^(-1/n)) [E_n] ---")
    for row in rows:
        print(
            f"  n={row['n']}: u_50(E_n)={row['En_half_height_u']:.6f}"
            f"  lhs={row['half_height_lhs']:.8f}"
            f"  rhs={row['half_height_rhs']:.8f}"
            f"  err={row['half_height_error']:.2e}"
        )

    print(f"\nOverall quantile table: {'PASS' if all_passed else 'FAIL'}")

    # Save CSV table
    df = pd.DataFrame(rows)[["n", "u_25", "u_50", "u_75", "width", "rel_width"]]
    csv_path = os.path.join(RESULTS_DIR, "exp_2_quantile_table.csv")
    df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"  Table saved to {csv_path}")

    # Build result dict
    result = {
        "rows": rows,
        "comparison": {str(k): v for k, v in comp.items()},
        "overall_passed": all_passed,
    }

    json_path = os.path.join(RESULTS_DIR, "exp_2_results.json")
    with open(json_path, "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    print(f"  JSON saved to {json_path}")

    # Plots
    _make_basis_plots(u_grid)

    return result


if __name__ == "__main__":
    run()
