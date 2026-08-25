"""
Experiment 1: WSVI Normalization Identities, Exact Derivatives, and
Nesting/Base-Member Recovery

Numerically validates:
  1. f(0) = 1  and  f'(0) = s  and  f''(0) = c + sum_{j: n_j=1} a_j/lambda_j^2
  2. Algebraic identity  B^2 = A^2 + Q  and  f = A + B  on a dense grid
  3. Nesting exactness when one amplitude is zeroed
  4. Base-member recovery when all amplitudes are zero
  5. eSSVI correspondence under the stated parameter mapping
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from diagnostics import (
    check_algebraic_identity,
    check_base_member_recovery,
    check_essvi_correspondence,
    check_nesting,
    check_normalization,
)
from wsvi_slice import WSVISlice

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Parameter sets
# ──────────────────────────────────────────────────────────────────────────────

PARAM_SETS = [
    {
        "label": "Figure1",
        "sigma_0": 0.60,
        "T": 5 / 252,
        "s": 0.0,
        "c": 0.3,
        "a": [-0.35, -0.35],
        "n": [1, 1],
        "lam": [1.0, 1.0],
        "eps": [+1.0, -1.0],
    },
    {
        "label": "Symmetric_m0",
        "sigma_0": 0.2,
        "T": 1.0,
        "s": 0.0,
        "c": 0.5,
        "a": [],
        "n": [],
        "lam": [],
        "eps": [],
    },
    {
        "label": "Skewed_m1",
        "sigma_0": 0.3,
        "T": 0.5,
        "s": -0.3,
        "c": 0.2,
        "a": [0.2],
        "n": [1],
        "lam": [0.8],
        "eps": [+1.0],
    },
    {
        "label": "HigherOrder_m2",
        "sigma_0": 0.25,
        "T": 2.0,
        "s": 0.1,
        "c": 0.15,
        "a": [0.1, -0.05],
        "n": [2, 4],
        "lam": [1.5, 2.0],
        "eps": [-1.0, +1.0],
    },
]

# Dense grid for algebraic identity checks
Z_DENSE = np.linspace(-5.0, 5.0, 10_001)

# eSSVI test cases: (vartheta, phi, rho_star, T)
ESSVI_CASES = [
    (0.04, 1.5, -0.7, 1.0),
    (0.09, 2.0, 0.0, 0.5),
    (0.01, 3.0, 0.5, 2.0),
]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _build_slice(p: dict) -> WSVISlice:
    """Construct a WSVISlice from a parameter dict."""
    return WSVISlice(
        sigma_0=p["sigma_0"],
        T=p["T"],
        s=p["s"],
        c=p["c"],
        a=p["a"],
        n=p["n"],
        lam=p["lam"],
        eps=p["eps"],
    )


def _run_single(p: dict) -> dict:
    """Run all checks for one parameter set and collect results."""
    label = p["label"]
    sl = _build_slice(p)
    results: dict = {"label": label}

    # 1. Normalisation check
    norm = check_normalization(
        sigma_0=p["sigma_0"],
        T=p["T"],
        s=p["s"],
        c=p["c"],
        a=p["a"],
        n=p["n"],
        lam=p["lam"],
        eps=p["eps"],
        tol=1e-10,
    )
    results["normalization"] = norm
    print(
        f"  [{label}] Normalization | passed={norm['passed']}"
        f"  f(0)_err={norm['f_at_zero_error']:.2e}"
        f"  f'(0)_err={norm['fp_at_zero_error']:.2e}"
        f"  f''(0)_err={norm['fpp_at_zero_error']:.2e}"
        f"  f''(0)_expected={norm['fpp_expected']:.6f}"
    )

    # 2. Algebraic identity on dense grid
    alg = check_algebraic_identity(sl, Z_DENSE, tol=1e-12)
    results["algebraic_identity"] = alg
    print(
        f"  [{label}] Algebraic    | passed={alg['passed']}"
        f"  B2_err={alg['max_error_B2']:.2e}"
        f"  f_err={alg['max_error_f']:.2e}"
    )

    # 3. Nesting: zero the first amplitude if m >= 1
    if sl.m >= 1:
        nest = check_nesting(sl, drop_idx=0, z_grid=Z_DENSE, tol=1e-10)
        results["nesting"] = nest
        print(
            f"  [{label}] Nesting      | passed={nest['passed']}"
            f"  max_err={nest['max_error_zeroed_vs_excluded']:.2e}"
        )
    else:
        results["nesting"] = {"passed": True, "note": "m=0, nesting trivially satisfied"}

    # 4. Base-member recovery (always applicable)
    base_rec = check_base_member_recovery(sl, Z_DENSE, tol=1e-10)
    results["base_member_recovery"] = base_rec
    print(
        f"  [{label}] Base recover | passed={base_rec['passed']}"
        f"  max_err={base_rec['max_error']:.2e}"
    )

    return results


def _run_essvi_cases() -> list[dict]:
    """Validate eSSVI correspondence for the predefined tuples."""
    z_grid = np.linspace(-5.0, 5.0, 1_001)
    all_results = []
    for vartheta, phi, rho_star, T in ESSVI_CASES:
        res = check_essvi_correspondence(
            vartheta=vartheta, phi=phi, rho_star=rho_star,
            T=T, z_grid=z_grid, tol=1e-10,
        )
        res["vartheta"] = vartheta
        res["phi"] = phi
        res["rho_star"] = rho_star
        res["T"] = T
        all_results.append(res)
        print(
            f"  eSSVI | vartheta={vartheta} phi={phi} rho_star={rho_star} T={T}"
            f" | passed={res['passed']}  max_err={res['max_error']:.2e}"
        )
    return all_results


def _make_plot(param_sets: list[dict]) -> None:
    """Plot f(z) for each parameter set on a shared axis."""
    z = np.linspace(-5.0, 5.0, 2_001)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    for i, p in enumerate(param_sets):
        sl = _build_slice(p)
        axes[i].plot(z, sl.f(z), "b-", lw=1.5, label="f(z)")
        # Overlay base member in dashed red
        base = WSVISlice(sigma_0=p["sigma_0"], T=p["T"], s=p["s"], c=p["c"])
        axes[i].plot(z, base.f(z), "r--", lw=1.0, label="f_base(z)")
        axes[i].axhline(1.0, color="gray", lw=0.7, ls=":")
        axes[i].set_title(p["label"])
        axes[i].set_xlabel("z")
        axes[i].set_ylabel("f(z)")
        axes[i].legend(fontsize=8)
        axes[i].grid(True, alpha=0.3)

    fig.suptitle("Exp 1: WSVI shape function f(z) vs base member", fontsize=13)
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp_1_identities.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def run() -> dict:
    """Run all Experiment 1 checks and persist results."""
    print("=" * 70)
    print("Experiment 1: WSVI Normalization Identities & Structural Properties")
    print("=" * 70)

    all_results: dict = {"param_set_results": [], "essvi_results": []}

    print("\n--- Parameter-set checks ---")
    for p in PARAM_SETS:
        res = _run_single(p)
        all_results["param_set_results"].append(res)

    print("\n--- eSSVI correspondence checks ---")
    all_results["essvi_results"] = _run_essvi_cases()

    # Summary pass/fail
    param_pass = all(
        r["normalization"]["passed"]
        and r["algebraic_identity"]["passed"]
        and r["nesting"]["passed"]
        and r["base_member_recovery"]["passed"]
        for r in all_results["param_set_results"]
    )
    essvi_pass = all(r["passed"] for r in all_results["essvi_results"])
    all_results["overall_passed"] = param_pass and essvi_pass

    print(f"\nOverall: param_sets={'PASS' if param_pass else 'FAIL'}"
          f"  eSSVI={'PASS' if essvi_pass else 'FAIL'}")

    # Persist JSON
    json_path = os.path.join(RESULTS_DIR, "exp_1_results.json")
    with open(json_path, "w") as fh:
        json.dump(all_results, fh, indent=2, default=str)
    print(f"  JSON saved to {json_path}")

    # Plots
    _make_plot(PARAM_SETS)

    return all_results


if __name__ == "__main__":
    run()
