# WSVI — Weighted Smile Volatility Interpolation

Numerical validation of the WSVI implied-volatility surface model across nine
structured experiments covering normalization identities, basis-family behaviour,
domain theorems, expressiveness, wing asymptotics, and static no-arbitrage diagnostics.

## Repository Structure

```
.
├── src/
│   ├── basis.py          # Bounded basis primitives (e, t, Eₙ, Oₙ, φₙᵉ) and exact derivatives
│   ├── wsvi_slice.py     # P/Q/A/B/f construction, w, w′, w″, and f″ analytic formulas
│   ├── diagnostics.py    # Normalization, nesting, base-recovery, and eSSVI checks
│   └── eSSVI.py          # Per-slice eSSVI reference implementation for cross-validation
├── exp/
│   ├── exp_1_normalization_identities.py
│   ├── exp_2_basis_family.py
│   ├── exp_3_domain_theorem.py
│   ├── exp_4_expressiveness.py
│   ├── exp_5_wing_separation.py
│   ├── exp_6_butterfly_factor.py
│   ├── exp_7_ray_factor.py
│   ├── exp_8_calendar_shared_shape.py
│   └── exp_9_calendar_drifting_shape.py
├── tests/
│   ├── test_basis.py
│   ├── test_wsvi_slice.py
│   └── test_diagnostics.py
├── data/                 # (empty — all experiments use synthetic parameters)
├── results/              # PNG plots, JSON metrics, RESULTS.md summary
└── RESULTS.md            # → see results/RESULTS.md
```

## Quick Start

```bash
# Install dependencies (already available in the provided environment)
pip install numpy scipy pandas matplotlib

# Run all tests
pytest tests/ -v

# Run individual experiments (each saves plots and JSON metrics to results/)
python exp/exp_1_normalization_identities.py
python exp/exp_2_basis_family.py
python exp/exp_3_domain_theorem.py
python exp/exp_4_expressiveness.py
python exp/exp_5_wing_separation.py
python exp/exp_6_butterfly_factor.py
python exp/exp_7_ray_factor.py
python exp/exp_8_calendar_shared_shape.py
python exp/exp_9_calendar_drifting_shape.py
```

## WSVI Construction

For a single maturity slice the total variance is:

```
w(k) = θ f(z),    θ = σ₀² T,   z = k / sqrt(θ)
```

where the shape function f is built from:

```
P(z) = 1 + s·z + Σⱼ aⱼ φₙⱼᵉʲ(z/λⱼ)
A(z) = P(z) / 2
Q(z) = c z² / 2
B(z) = sqrt(A² + Q)
f(z) = A(z) + B(z)
```

The one-sided basis atoms φₙᵉ are defined from:

```
e(u) = u²/(1+u²),   t(u) = u/sqrt(1+u²)
Eₙ(u) = e(u)ⁿ,      Oₙ(u) = t(u)^(2n+1)
φₙᵉ(u) = (Eₙ(u) + ε Oₙ(u)) / 2
```

## Key Results (all 9 experiments pass)

| Experiment | Core Check | Result |
|-----------|------------|--------|
| 1 | Normalization f(0)=1, f′(0)=s, f″(0) identity | ✓ max err ≤ 4.4e-16 |
| 2 | Remark 2.9 quantile table (n=1,4,12) | ✓ all values to 3 d.p. |
| 3 | Domain theorem; Remark 3.7 counterexample | ✓ χ≈0.0506, interval (1.154,4.278) |
| 4 | Figure 1: f″(0)=−0.40, g(0)=0.80, bimodal density | ✓ exact |
| 5 | Wing-slope invariance to amplitude changes | ✓ slopes converge to σC± |
| 6 | Butterfly g = g₀(z) − θ f′²/16, 0≤C≤1 | ✓ machine precision |
| 7 | Ray-factor level-freeness; R_base > ½ | ✓ max Δ < 4e-16 |
| 8 | Shared-shape calendar monotonicity | ✓ all scenarios |
| 9 | Drifting-shape budget condition | ✓ decomposition to 1e-10 |

**Test suite: 127 / 127 passed.**
