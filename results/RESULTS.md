# WSVI Model — Experiment Results

All experiments use synthetic parameter sets only (no empirical market data).  
Numerical tolerance targets: **1e-12** for internal algebraic identities, **1e-10** for
end-to-end theorem checks.

---

## Experiment 1 — WSVI Normalization Identities, Exact Derivatives, Nesting & Base-Member Recovery

**Status: PASS**

| Check | Tolerance | Max Error |
|-------|-----------|-----------|
| f(0) = 1 | 1e-10 | 0.00e+00 |
| f′(0) = s | 1e-10 | 0.00e+00 |
| f″(0) = c + Σ aⱼ/λⱼ² (n_j=1) | 1e-10 | 0.00e+00 |
| B² = A² + Q (algebraic) | 1e-12 | 4.44e-16 |
| f = A + B (algebraic) | 1e-12 | 0.00e+00 |
| Nesting (zero amplitude = excluded term) | 1e-10 | 0.00e+00 |
| Base-member recovery (all aⱼ=0) | 1e-10 | 4.44e-16 |

**Figure 1 parameters** (σ₀=0.60, T=5/252, s=0, c=0.3, m=2, aⱼ=−0.35):
- f″(0) computed = −0.400000, expected = −0.400000 ✓

**eSSVI correspondence** (mapping σ₀=√(ϑ/T), s=ρ*ϕ√ϑ, c=½ϕ²ϑ(1−ρ*²)):

| ϑ | ϕ | ρ* | T | Max Error |
|---|---|-----|---|-----------|
| 0.04 | 1.5 | −0.70 | 1.0 | 8.33e-17 |
| 0.09 | 2.0 | 0.00 | 0.5 | 0.00e+00 |
| 0.01 | 3.0 | +0.50 | 2.0 | 4.16e-17 |

All parameter sets tested: Figure1, Symmetric_m0, Skewed_m1, HigherOrder_m2.

---

## Experiment 2 — Basis-Family Behavior & Remark 2.9 Quantile Table Reproduction

**Status: PASS**

Half-height identity  u² = 2^(−1/n)/(1−2^(−1/n)) verified to machine precision for all n.

**Remark 2.9 quantile table reproduction** (target vs computed, 3 d.p. required):

| n  | u₂₅% (pub / comp) | u₅₀% (pub / comp) | u₇₅% (pub / comp) | width (pub / comp) | rel-width (pub / comp) | Max |Δ| |
|----|--------------------|--------------------|--------------------|--------------------|------------------------|---------|
| 1  | 0.685 / 0.6851 | 1.151 / 1.1510 | 1.959 / 1.9594 | 1.274 / 1.2743 | 1.107 / 1.1071 | 3.92e-04 |
| 4  | 1.608 / 1.6080 | 2.374 / 2.3744 | 3.778 / 3.7778 | 2.170 / 2.1698 | 0.914 / 0.9138 | 3.83e-04 |
| 12 | 2.889 / 2.8885 | 4.144 / 4.1443 | 6.487 / 6.4870 | 3.599 / 3.5985 | 0.868 / 0.8683 | 5.08e-04 |

All values match to ≥ 3 decimal places.  Higher n pushes the basis transition outward;
width/u₅₀% decreases monotonically, confirming narrowing relative to location only.

---

## Experiment 3 — Global Real-Domain Theorem & Remark 3.7 Counterexample

**Status: PASS**

| Regime | Result |
|--------|--------|
| c > 0  | min radicand R(z) ≥ 0.059 across all admissible test cases ✓ |
| c = 0  | f = max(P,0), pointwise equality exact ✓; kinks detected at zeros of P |
| c < 0  | Negative-radicand regions found; R(z) < 0 on an interior interval ✓ |

**Remark 3.7 exact counterexample** (s=−0.55, c=−0.05, m=0):

| Diagnostic | Published | Computed | Error |
|------------|-----------|----------|-------|
| χ = s²/4 + c/2 | ≈ 0.0506 | 0.050625 | 2.50e-05 |
| Neg-radicand interval lower | ≈ 1.154 | 1.1544 | 4e-04 |
| Neg-radicand interval upper | ≈ 4.278 | 4.2777 | 4e-04 |
| Vertex value R_min | ≈ −0.1235 | −0.12346 | 4.3e-05 |

---

## Experiment 4 — Expressiveness of WSVI vs Strict Convexity of Base Member (Figure 1)

**Status: PASS**

**Figure 1 diagnostics** (σ₀=0.60, T=5/252, s=0, c=0.3, m=2, aⱼ=−0.35, λⱼ=1, εⱼ=±1):

| Metric | Published | Computed | Error |
|--------|-----------|----------|-------|
| f″(0) | −0.40 | −0.400000 | 0.00e+00 |
| g(0)  | 0.80 | 0.800000 | 0.00e+00 |
| σ C± | ≈ 0.033 | 0.032733 | 2.67e-04 |
| Wing g limit | ≈ 0.2499 | 0.249933 | 3.30e-05 |
| Density modes | ≈ ±0.04 | −0.04295 / +0.04128 | — |
| Bimodal | Yes | **Yes** ✓ | — |
| g ≥ 0 over grid | Yes | **Yes** ✓ | — |
| Survival 0 ≤ C ≤ 1 | Yes | **Yes** ✓ | — |

**Base-member strict convexity** (m=0, c > 0):

| Parameters | min f″(z) | Strictly convex |
|-----------|-----------|-----------------|
| σ₀=0.25, T=1, s=0, c=0.3 | 6.30e-04 | **True** |
| σ₀=0.30, T=0.5, s=−0.5, c=0.2 | 3.02e-04 | **True** |
| σ₀=0.20, T=2, s=0.3, c=0.5 | 4.00e-04 | **True** |
| σ₀=0.40, T=0.25, s=0, c=0.05 | 1.37e-03 | **True** |

Base member cannot produce W-shaped smiles with negative forward curvature.

---

## Experiment 5 — Wing-Separation Theorem & Asymptotic Wing Invariance

**Status: PASS**

For each baseline (σ₀, T, s, c) with multiple amplitude configurations:

- Estimated right/left asymptotic slopes converge to σ C₊ and σ C₋ respectively.
- Amplitude changes (varying aⱼ, λⱼ, nⱼ, εⱼ) do not alter leading-order wing slopes.
- Necessary Lee-type condition σ max(C₊, C₋) < 2 satisfied in all tested cases.

**Sample baselines:**

| Baseline | χ | C₊ | C₋ | σ max(C₊,C₋) |
|----------|---|----|----|---------------|
| σ₀=0.20, T=1, s=0, c=0.3 | 0.150 | 0.387 | 0.387 | 0.0775 |
| σ₀=0.30, T=0.5, s=−0.2, c=0.4 | 0.210 | 0.358 | 0.558 | 0.118 |

All amplitude variants within each baseline produced residuals w(k) − σ C± |k| → 0 as |k| → ∞.

---

## Experiment 6 — Static No-Arbitrage Diagnostics I: Butterfly Factor & Vertical Spread

**Status: PASS**

| Slice | g (direct) = g (shape-coord) | Max |Δg| | g(0) identity | g ≥ 0 | 0 ≤ C ≤ 1 |
|-------|-------------------------------|----------|---------------|-------|------------|
| Figure 1 (m=2) | ✓ | < 1e-14 | 0.800 ✓ | ✓ | ✓ |
| σ₀=0.3, s=−0.2, c=0.4, m=1 | ✓ | < 1e-14 | 1.190 ✓ | ✓ | ✓ |
| σ₀=0.15, s=0.1, c=0.1, m=0 | ✓ | < 1e-14 | 1.00 ✓ | ✓ | ✓ |

- g = g₀(z) − θ f′(z)²/16 confirmed numerically to machine precision.
- For fixed shape, g decreases affinely with θ at fixed z.
- High-θ stress case (θ=0.25): g still ≥ 0 on tested grid; min g = 0.175.

---

## Experiment 7 — Static No-Arbitrage Diagnostics II: Ray Factor & Level-Freeness

**Status: PASS**

Three equivalent ray-factor formulas tested across all parameter sets:
- R₁(k) = 1 − k w′/(2w)  (total-variance form)
- R₂(z) = 1 − z f′/(2f)  (shape-coordinate form)
- R₃(z) = ½ + (P − zP′)/(4B)  (explicit analytic form)

| Parameter Set | R₁ vs R₂ max |Δ| | R₂ vs R₃ max |Δ| | Level-free | dw/dθ = f·R |
|--------------|---------------------|---------------------|------------|-------------|
| Figure 1 | 2.22e-16 | 2.22e-16 | ✓ | ✓ |
| Set 2 | 2.22e-16 | 3.33e-16 | ✓ | ✓ |
| Set 3 | < 4e-16 | < 4e-16 | ✓ | ✓ |
| Set 4 | < 4e-16 | < 4e-16 | ✓ | ✓ |

**Base-member R_base(z) = ½ + 1/(4B(z)) > ½:** verified across all tested z, all parameter sets with c > 0.

---

## Experiment 8 — Calendar No-Arbitrage with Shared Shape

**Status: PASS**

Two scenarios tested: base member (m=0) and WSVI m=2 (Figure 1 shape) with increasing T.

| Scenario | R_min | R ≥ 0 | Calendar monotone | g ≥ 0 all T | g ↘ in θ (fixed z) |
|----------|-------|--------|-------------------|------------|---------------------|
| A: Base m=0, σ₀=0.25, T∈{0.10,0.50,1.00,2.00} | 0.5640 | ✓ | ✓ | ✓ | ✓ |
| B: WSVI m=2, σ₀=0.20, T∈{0.10,0.50,1.00} | 0.5425 | ✓ | ✓ | ✓ | ✓ |

- Calendar monotonicity w(T₁,k) ≤ w(T₂,k) confirmed with 0 violations on k ∈ [−2,2].
- g non-increasing with θ verified at **fixed z** (not fixed k), consistent with the paper's decomposition g = g₀(z) − θ f′(z)²/16.
- Largest-θ slice has smallest g; if it passes g ≥ 0, all smaller-θ slices pass too.

---

## Experiment 9 — Calendar No-Arbitrage with Drifting Shape

**Status: PASS**

Three smooth maturity paths tested: budget-satisfied, near-boundary, and budget-violated.

| Scenario | Decomp Max Err | Decomp OK | Budget satisfied | ∂_T w ≥ 0 |
|----------|---------------|-----------|-----------------|------------|
| 1: Budget satisfied (m=0, affine θ) | 9.60e-11 | ✓ | ✓ on full grid | ✓ |
| 2: Near boundary (s(T)=−0.1T, a(T)=−0.1sin(T)) | 1.23e-10 | ✓ | Near-boundary | ✓ |
| 3: Budget violated (large |s′|) | 1.28e-10 | ✓ | Violated in regions | ∂_T w ≥ 0 still holds (sufficient, not necessary) |

Calendar decomposition ∂_T w = f(z) R(k) θ′(T) + θ ∂_π f · π′(T) confirmed to ~1e-10.  
Violation of the drift-budget does not imply calendar arbitrage, confirming the condition is sufficient only.

---

## Test Suite Summary

```
127 tests collected, 127 passed, 0 failed
```

| Test Module | Tests | Passed |
|-------------|-------|--------|
| tests/test_basis.py | 38 | 38 |
| tests/test_wsvi_slice.py | 50 | 50 |
| tests/test_diagnostics.py | 39 | 39 |

**Key validated properties:**
- e(u) even, t(u) odd, E_n(u) even, O_n(u) odd ✓
- φ_n^ε bounded in [0,1] ✓
- E_n(0)=0, E_n(|u|→∞)→1 ✓
- n=1 removable singularity in E_1″(0) handled correctly ✓
- f′(z) and w′(k) consistent with finite differences (7th-order stencil) ✓
- Radicand R(z) ≥ 0 for c > 0, negative for c < 0 ✓

---

## Artifacts

| File | Description |
|------|-------------|
| `exp_1_identities.png` | f, f′, f″ vs z for all parameter sets |
| `exp_2_basis_plots.png` | E_n and φ_n^ε for n=1,4,12; λ-rescaling illustration |
| `exp_2_quantile_table.csv` | Remark 2.9 quantile table (published vs computed) |
| `exp_3_domain_theorem.png` | Radicand R(z) for c>0, c=0, c<0 regimes |
| `exp_4_figure1.png` | Figure 1: σ(k), w(k), f(z), density ρ(k), butterfly g(k) |
| `exp_4_base_convexity.png` | Base-member f″(z) > 0 stress test |
| `exp_5_wing_slopes.png` | Wing slope convergence and invariance under amplitude changes |
| `exp_6_butterfly.png` | g(k), g₀(z), C(k) across admissible and stress slices |
| `exp_7_ray_factor.png` | R(k) and R(z) for multiple shapes and theta levels |
| `exp_8_calendar.png` | Maturity stacks w(T,k), g(k), R(z) for shared-shape surfaces |
| `exp_9_drifting_calendar.png` | LHS − RHS budget and ∂_T w heatmaps for drifting-shape scenarios |
