"""
Experiment 9: Drifting-Shape Calendar Decomposition

For smooth T-paths (theta(T), s(T), c(T), a_j(T)), the calendar derivative
of w(k; T) = theta(T)·f(k/sqrt(theta(T)); pi(T)) is:

  ∂_T w|_k = f(z)·R(z)·θ'(T)
            + θ(T)·[∂_s f(z)·s'(T) + ∂_c f(z)·c'(T)
                    + Σ_j ∂_{a_j} f(z)·a_j'(T)]

Analytic partial derivatives of f w.r.t. shape parameters (z fixed):
  ∂_s f   = z/2 · (1 + A(z)/B(z))   = z/2 · f(z)/B(z)
  ∂_c f   = z² / (4·B(z))
  ∂_{a_j} f = φ_j(z/λ_j)/2 · (1 + A(z)/B(z))

Sufficient drift budget (calendar monotonicity):
  θ'(T)·f(z)·R(z) ≥ θ(T)·[|z|·|s'| + Σ_j|φ_j|·|a_j'| + z²/(4B)·|c'|]

Three scenarios:
  1. Budget satisfied: θ=0.04T, s=0, c=0.3, a=[]
  2. Near boundary:   θ=0.04T, s=-0.1T, c=0.3, a=[-0.1·sin(T)]
  3. Violated:        θ=0.04 (const), s=-0.5T, c=0.3, a=[]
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
from basis import phi_n_eps

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

K_GRID    = np.linspace(-2.0, 2.0, 401)
T_EVAL    = 1.0       # evaluation time for detailed checks
FD_DT     = 1e-4      # finite-difference step in T
FD_DP     = 1e-6      # finite-difference step for shape params
FD_TOL    = 1e-5      # tolerance: analytic vs FD for ∂_T w


# ------------------------------------------------------------------
# T-path definitions for each scenario
# ------------------------------------------------------------------
def theta_of_T(T, scenario):
    return {1: 0.04 * T, 2: 0.04 * T, 3: 0.04}[scenario]

def s_of_T(T, scenario):
    return {1: 0.0, 2: -0.1 * T, 3: -0.5 * T}[scenario]

def c_of_T(T, scenario):
    return 0.3  # constant across all scenarios

def a_of_T(T, scenario):
    return {1: [], 2: [-0.1 * np.sin(T)], 3: []}[scenario]

def n_list(scenario):
    return {1: [], 2: [1], 3: []}[scenario]

def lam_list(scenario):
    return {1: [], 2: [1.0], 3: []}[scenario]

def eps_list(scenario):
    return {1: [], 2: [+1], 3: []}[scenario]

# Analytic derivatives of T-paths
def theta_prime(T, scenario):
    return {1: 0.04, 2: 0.04, 3: 0.0}[scenario]

def s_prime(T, scenario):
    return {1: 0.0, 2: -0.1, 3: -0.5}[scenario]

def c_prime(T, scenario):
    return 0.0

def a_prime_of_T(T, scenario):
    return {1: [], 2: [-0.1 * np.cos(T)], 3: []}[scenario]


def make_slice(T, scenario):
    th = theta_of_T(T, scenario)
    s  = s_of_T(T, scenario)
    c  = c_of_T(T, scenario)
    a  = a_of_T(T, scenario)
    T_val = max(T, 1e-8)
    sig = np.sqrt(th / T_val)
    return WSVISlice(
        sigma_0=sig, T=T_val, s=s, c=c,
        a=list(a),
        n=n_list(scenario), lam=lam_list(scenario), eps=eps_list(scenario),
    )


# ------------------------------------------------------------------
# Analytic shape-parameter partial derivatives using A(z), B(z)
# ------------------------------------------------------------------
def df_ds_analytic(z, sl: WSVISlice):
    """∂f/∂s = z/2·(1 + A/B) = z/2·f/B."""
    f = sl.f(z)
    B = sl.B(z)
    return (z / 2.0) * (f / B)


def df_dc_analytic(z, sl: WSVISlice):
    """∂f/∂c = z²/(4B)."""
    B = sl.B(z)
    return z ** 2 / (4.0 * B)


def df_daj_analytic(z, sl: WSVISlice, j):
    """∂f/∂a_j = φ_j(z/λ_j)/2·(1 + A/B)."""
    n_j   = sl.orders[j]
    lam_j = sl.scales[j]
    eps_j = sl.sides[j]
    phi_j = phi_n_eps(z / lam_j, n=n_j, eps=eps_j)
    f = sl.f(z)
    B = sl.B(z)
    return (phi_j / 2.0) * (f / B)


# ------------------------------------------------------------------
# Finite-difference partial derivatives (cross-check)
# ------------------------------------------------------------------
def df_ds_fd(z, sl: WSVISlice, h=FD_DP):
    sl_p = WSVISlice(sigma_0=sl.sigma_0, T=sl.T,
                     s=sl.s + h, c=sl.c,
                     a=sl.amplitudes, n=sl.orders,
                     lam=sl.scales, eps=sl.sides)
    sl_m = WSVISlice(sigma_0=sl.sigma_0, T=sl.T,
                     s=sl.s - h, c=sl.c,
                     a=sl.amplitudes, n=sl.orders,
                     lam=sl.scales, eps=sl.sides)
    return (sl_p.f(z) - sl_m.f(z)) / (2.0 * h)


def df_dc_fd(z, sl: WSVISlice, h=FD_DP):
    sl_p = WSVISlice(sigma_0=sl.sigma_0, T=sl.T,
                     s=sl.s, c=sl.c + h,
                     a=sl.amplitudes, n=sl.orders,
                     lam=sl.scales, eps=sl.sides)
    sl_m = WSVISlice(sigma_0=sl.sigma_0, T=sl.T,
                     s=sl.s, c=sl.c - h,
                     a=sl.amplitudes, n=sl.orders,
                     lam=sl.scales, eps=sl.sides)
    return (sl_p.f(z) - sl_m.f(z)) / (2.0 * h)


def df_daj_fd(z, sl: WSVISlice, j, h=FD_DP):
    a_p = list(sl.amplitudes); a_p[j] += h
    a_m = list(sl.amplitudes); a_m[j] -= h
    sl_p = WSVISlice(sigma_0=sl.sigma_0, T=sl.T,
                     s=sl.s, c=sl.c,
                     a=a_p, n=sl.orders,
                     lam=sl.scales, eps=sl.sides)
    sl_m = WSVISlice(sigma_0=sl.sigma_0, T=sl.T,
                     s=sl.s, c=sl.c,
                     a=a_m, n=sl.orders,
                     lam=sl.scales, eps=sl.sides)
    return (sl_p.f(z) - sl_m.f(z)) / (2.0 * h)


# ------------------------------------------------------------------
# Calendar decomposition
# ------------------------------------------------------------------
def _ray_factor(z, sl: WSVISlice):
    """Ray factor R(z) = 1 - z·f'(z)/(2·f(z))."""
    f  = sl.f(z)
    df = sl.f_prime(z)
    return 1.0 - z * df / (2.0 * f)


def calendar_decomp_analytic(k_grid, T, scenario, sl: WSVISlice):
    """Compute ∂_T w analytically using the calendar decomposition formula."""
    z      = k_grid / np.sqrt(sl.theta)
    f_vals = sl.f(z)
    R_vals = _ray_factor(z, sl)

    th_prime = theta_prime(T, scenario)
    s_prime_ = s_prime(T, scenario)
    c_prime_ = c_prime(T, scenario)
    a_primes = a_prime_of_T(T, scenario)

    # theta-drift term
    result = th_prime * f_vals * R_vals

    # s-drift term
    result += sl.theta * df_ds_analytic(z, sl) * s_prime_

    # c-drift term
    result += sl.theta * df_dc_analytic(z, sl) * c_prime_

    # a_j-drift terms
    for j, a_p in enumerate(a_primes):
        result += sl.theta * df_daj_analytic(z, sl, j) * a_p

    return result


def calendar_decomp_fd(k_grid, T, scenario, dt=FD_DT):
    """Finite-difference ∂_T w using two slices at T±dT."""
    sl_p = make_slice(T + dt, scenario)
    sl_m = make_slice(T - dt, scenario)
    return (sl_p.w(k_grid) - sl_m.w(k_grid)) / (2.0 * dt)


# ------------------------------------------------------------------
# Drift budget check
# ------------------------------------------------------------------
def drift_budget(z, T, scenario, sl: WSVISlice):
    """
    LHS: theta'(T)·f(z)·R(z)
    RHS: theta(T)·sum of |partial_param_f · param'(T)| terms
    Return (LHS - RHS), positive means budget satisfied.
    """
    f_vals = sl.f(z)
    R_vals = _ray_factor(z, sl)
    th_p   = theta_prime(T, scenario)

    lhs = th_p * f_vals * R_vals

    rhs = np.zeros_like(z, dtype=float)

    s_p = s_prime(T, scenario)
    c_p = c_prime(T, scenario)
    a_p = a_prime_of_T(T, scenario)

    if abs(s_p) > 0:
        rhs += sl.theta * np.abs(df_ds_analytic(z, sl)) * abs(s_p)
    if abs(c_p) > 0:
        rhs += sl.theta * np.abs(df_dc_analytic(z, sl)) * abs(c_p)
    for j, ap in enumerate(a_p):
        if abs(ap) > 0:
            rhs += sl.theta * np.abs(df_daj_analytic(z, sl, j)) * abs(ap)

    return lhs - rhs


def run_scenario(scenario_id, k_grid, ax_dTw, ax_budget, color):
    scen_labels = {
        1: "Scenario 1: Budget satisfied (θ=0.04T, s=0, c=0.3, m=0)",
        2: "Scenario 2: Near boundary (θ=0.04T, s=-0.1T, c=0.3, a=[-0.1sin(T)])",
        3: "Scenario 3: Violated (θ=0.04 const, s=-0.5T, c=0.3, m=0)",
    }
    label = scen_labels[scenario_id]

    sl = make_slice(T_EVAL, scenario_id)
    z_grid = k_grid / np.sqrt(sl.theta)

    # Calendar decomposition: analytic vs FD
    dTw_analytic = calendar_decomp_analytic(k_grid, T_EVAL, scenario_id, sl)
    dTw_fd       = calendar_decomp_fd(k_grid, T_EVAL, scenario_id)

    max_decomp_err = float(np.max(np.abs(dTw_analytic - dTw_fd)))
    decomp_ok = max_decomp_err < FD_TOL

    # Drift budget
    budget = drift_budget(z_grid, T_EVAL, scenario_id, sl)
    budget_satisfied = bool(np.all(budget >= -1e-8))

    # Partial derivative cross-checks (analytic vs FD) at T_EVAL
    dfs_analytic = df_ds_analytic(z_grid, sl)
    dfs_fd       = df_ds_fd(z_grid, sl)
    dfs_err      = float(np.max(np.abs(dfs_analytic - dfs_fd)))

    dfc_analytic = df_dc_analytic(z_grid, sl)
    dfc_fd       = df_dc_fd(z_grid, sl)
    dfc_err      = float(np.max(np.abs(dfc_analytic - dfc_fd)))

    dfa_errors = []
    for j in range(len(sl.amplitudes)):
        dfa_a = df_daj_analytic(z_grid, sl, j)
        dfa_f = df_daj_fd(z_grid, sl, j)
        dfa_errors.append(float(np.max(np.abs(dfa_a - dfa_f))))

    # Calendar monotonicity (∂_T w >= 0 ?)
    dTw_min = float(dTw_analytic.min())
    calendar_ok = dTw_min >= -1e-8

    # Plots
    ax_dTw.plot(k_grid, dTw_analytic, color=color, lw=1.5, label="analytic")
    ax_dTw.plot(k_grid, dTw_fd, color=color, lw=0.8, ls="--",
                alpha=0.7, label="FD")
    ax_dTw.axhline(0, color="k", lw=0.5, ls=":")

    ax_budget.plot(z_grid, budget, color=color, lw=1.2)
    ax_budget.axhline(0, color="k", lw=0.5, ls=":")

    result = {
        "scenario": scenario_id,
        "label": label,
        "T_eval": T_EVAL,
        "theta": float(sl.theta),
        "s": float(sl.s), "c": float(sl.c),
        "calendar_decomp_max_err": max_decomp_err,
        "calendar_decomp_ok": bool(decomp_ok),
        "budget_satisfied": budget_satisfied,
        "calendar_ok": bool(calendar_ok),
        "dTw_min": dTw_min,
        "df_ds_fd_err": dfs_err,
        "df_dc_fd_err": dfc_err,
        "df_daj_fd_errs": dfa_errors,
    }

    print(f"\n{'='*60}")
    print(label)
    print(f"  Calendar decomp max err = {max_decomp_err:.2e}, ok = {decomp_ok}")
    print(f"  Budget satisfied = {budget_satisfied}")
    print(f"  Calendar monotone (∂_T w >= 0): {calendar_ok}")
    print(f"  ∂f/∂s FD err = {dfs_err:.2e}")
    print(f"  ∂f/∂c FD err = {dfc_err:.2e}")
    if dfa_errors:
        print(f"  ∂f/∂a_j FD errs = {[f'{e:.2e}' for e in dfa_errors]}")
    return result


def main():
    n_scen = 3
    fig, axes = plt.subplots(n_scen, 2, figsize=(12, 4 * n_scen))
    colors = ["steelblue", "tomato", "seagreen"]

    all_results = []
    for i, sid in enumerate([1, 2, 3]):
        res = run_scenario(sid, K_GRID, axes[i][0], axes[i][1], colors[i])
        all_results.append(res)

        axes[i][0].set_title(f"∂_T w(k; T={T_EVAL}) — Scenario {sid}\n"
                             + res["label"].split("(")[0].strip(), fontsize=7)
        axes[i][0].set_xlabel("k"); axes[i][0].set_ylabel("∂_T w")
        axes[i][0].legend(fontsize=7); axes[i][0].grid(True, alpha=0.3)

        axes[i][1].set_title("Drift budget LHS-RHS", fontsize=7)
        axes[i][1].set_xlabel("z"); axes[i][1].set_ylabel("θ'fR - θ|drift|")
        axes[i][1].grid(True, alpha=0.3)

    fig.suptitle("Exp 9: Drifting-Shape Calendar Decomposition",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    png_path  = os.path.join(RESULTS_DIR, "exp_9_drifting_calendar.png")
    json_path = os.path.join(RESULTS_DIR, "exp_9_results.json")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    with open(json_path, "w") as fh:
        json.dump(all_results, fh, indent=2)

    print(f"\nSaved: {png_path}")
    print(f"Saved: {json_path}")

    # Scenario 3 should have violated budget (that's intentional)
    s1_ok = all_results[0]["calendar_decomp_ok"] and all_results[0]["budget_satisfied"]
    s2_ok = all_results[1]["calendar_decomp_ok"]
    s3_decomp_ok = all_results[2]["calendar_decomp_ok"]
    s3_violated  = not all_results[2]["budget_satisfied"]  # expected violation

    print(f"\nScenario 1 (budget satisfied): ok = {s1_ok}")
    print(f"Scenario 2 (near boundary):    decomp_ok = {s2_ok}")
    print(f"Scenario 3 (violated):         decomp_ok = {s3_decomp_ok}, "
          f"budget_violated = {s3_violated}")

    all_passed = s1_ok and s2_ok and s3_decomp_ok and s3_violated
    print(f"\nAll checks passed: {all_passed}")
    return all_passed


if __name__ == "__main__":
    main()
