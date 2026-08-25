# WSVI Project — Agent Memory

## Project Overview
Weighted Smile Volatility Interpolation (WSVI) parametric implied-vol model.
Core library in `src/`; experiment scripts in `exp/`; tests in `tests/`.

---

## Directory Layout
```
/workspace/project/
├── src/
│   ├── __init__.py          # empty
│   ├── basis.py             # basis primitives: e, t, E_n, O_n, phi_n_eps + derivatives
│   ├── wsvi_slice.py        # WSVISlice class (single tenor slice)
│   ├── eSSVI.py             # essvi_total_var() reference formula
│   └── diagnostics.py       # check_normalization(), check_algebraic_identity(), etc.
├── exp/                     # experiment / figure scripts (import from src/ and exp/)
├── tests/
│   ├── conftest.py          # sys.path inserts src/ and exp/
│   ├── test_basis.py        # 37 basis-function tests
│   ├── test_wsvi_slice.py   # WSVISlice structural tests
│   └── test_diagnostics.py  # diagnostics API tests
├── data/                    # market data (.gitkeep)
└── results/                 # output artefacts
```

---

## WSVISlice Constructor — EXACT SIGNATURE
```python
WSVISlice(sigma_0, T, s, c, m=0, a=(), n=(), lam=(), eps=())
```
Short kwarg names only: `a` (amplitudes), `n` (orders), `lam` (scales), `eps` (asymmetry).
`m` is accepted but ignored (number of atoms inferred from `len(a)`).

Long-name aliases are stored as attributes for readability only:
```python
sl.amplitudes  # same object as sl.a
sl.scales      # same object as sl.lam
sl.orders      # same object as sl.n   (list of int)
sl.sides       # same object as sl.eps
```
Do NOT pass `amplitudes=`, `scales=`, `orders=`, or `sides=` to the constructor.

### Key Attributes
| Attribute | Type | Meaning |
|-----------|------|---------|
| `sigma_0` | float | ATM volatility |
| `T` | float | Expiry (years) |
| `s` | float | Skew coefficient |
| `c` | float | Convexity coefficient |
| `varsigma` | float | σ₀√T |
| `theta` | float | varsigma² |
| `m` | int | number of atoms |
| `a` | ndarray | amplitudes |
| `lam` | ndarray | scales |
| `n` | list[int] | orders |
| `eps` | ndarray | asymmetry ∈ {-1,0,+1} |

### Key Methods
| Method | Returns | Description |
|--------|---------|-------------|
| `f(z)` | ndarray | shape function |
| `f_prime(z)` | ndarray | df/dz |
| `f_double_prime(z)` | ndarray | d²f/dz² |
| `w(k)` | ndarray | total implied variance |
| `w_prime(k)` | ndarray | dw/dk |
| `w_double_prime(k)` | ndarray | d²w/dk² |
| `R(z)` | ndarray | Lee-Roper factor = 1 − z·f'/(2f) |
| `A(z)`, `B(z)`, `P(z)`, `Q(z)`, `radicand(z)` | ndarray | building blocks |
| `eval_slice(k_grid)` | dict | all quantities on a grid |

---

## Diagnostics Public API

### check_normalization — takes RAW PARAMS, not WSVISlice
```python
result = check_normalization(
    sigma_0, T, s, c,
    a=(), n=(), lam=(), eps=(),
    tol=1e-10,
)
```
Result dict keys:
```
passed, f_at_zero, f_at_zero_error,
fp_at_zero, fp_at_zero_error,
fpp_at_zero, fpp_expected, fpp_at_zero_error,
max_error, tol
```
Typical usage via a helper:
```python
def _norm_kwargs(sl):
    return dict(sigma_0=sl.sigma_0, T=sl.T, s=sl.s, c=sl.c,
                a=list(sl.a), n=list(sl.n), lam=list(sl.lam), eps=list(sl.eps))

result = check_normalization(**_norm_kwargs(some_slice))
```

### Other diagnostics — take a WSVISlice as first arg
```python
check_algebraic_identity(slice_, z_grid, tol=1e-12)
# -> {passed, max_error_B2, max_error_f, max_error, tol}

check_essvi_correspondence(vartheta, phi, rho_star, T, z_grid, tol=1e-10)
# -> {passed, max_error, tol, sigma_0, s, c, w_wsvi_sample, w_essvi_sample}

check_base_member_recovery(slice_, z_grid, tol=1e-10)
# -> {passed, max_error, tol, f_wsvi_sample, f_direct_sample}

check_nesting(slice_, drop_idx, z_grid, tol=1e-10)
# -> {passed, max_error_zeroed_vs_excluded, max_diff_from_original, max_error, tol}
```

---

## eSSVI Formula
```python
from eSSVI import essvi_total_var

w = essvi_total_var(k, theta, rho, phi)
# w(k) = 0.5*theta*(1 + rho*phi*k/sqrt(theta) + sqrt((phi*k/sqrt(theta)+rho)^2 + (1-rho^2)))
```

---

## eSSVI ↔ WSVI Base-Member Correspondence (Algebraically Exact)
```
sigma_0 = sqrt(vartheta / T)    →  varsigma = sqrt(vartheta), theta = vartheta
s       = rho_star * phi        (NOT rho_star*phi*sqrt(vartheta))
c       = 0.5*phi^2*(1-rho_star^2)   (NOT 0.5*phi^2*vartheta*(1-rho_star^2))
```
Under this map w_WSVI(k) = w_eSSVI(k) exactly for the m=0 base member.

---

## Normalisation Conditions at z=0 (Proved Analytically)
- f(0) = 1  (all atoms vanish at origin: e(0)=0, t(0)=0)
- f'(0) = s  (all atom first-derivatives vanish at origin)
- f''(0) = c + Σ_{j: n_j=1} a_j / lam_j²
  - Only n=1 atoms contribute: phi''_{n,eps}(0) = 1 if n=1, else 0
  - (Because E_1''(0)=e''(0)=2, so phi''_{1,eps}(0)=0.5*2+eps*0=1)

---

## n=1 Special Case in E_n_double_prime
```
E_n''(u) = n*(n-1)*e^(n-2)*(e')^2 + n*e^(n-1)*e''
```
For n=1 the first term is 0·e^(-1)·(e')² which gives NaN at u=0 (0×∞).
Implementation guard:
```python
if n == 1: return e_double_prime(u)   # skip the e^(-1) term
```
For n>=2: e^(n-2) has exponent ≥0, safe everywhere.

---

## f_double_prime — Two Equivalent Closed Forms
Both are algebraically identical (verified in AGENTS reasoning):

**Compact form (implemented):**
```
f''(z) = f(z)/(2B(z)) * P''(z)  +  c*(P(z) - z*P'(z))^2 / (8*B(z)^3)
```

**Expanded form (derived from B'' = N'/(2B) - N²/(4B³)):**
```
f''(z) = P''/2 + (P'^2/2 + P*P''/2 + c)/(2B) - (P*P'/2 + c*z)^2/(4B^3)
```

---

## f_prime Derivation
From B² = A² + Q (A=P/2, Q=cz²/2):
```
2B·B' = 2A·A' + Q' = A·P' + c·z
B'    = (A·P' + c·z) / (2B)
f'    = P'/2 + (A·P' + c·z) / (2B)
```

---

## Test Suite Summary
- Total collected: **127 tests** across 3 files
- **All 127 passing** (as of final implementation)
- test_basis.py: 37 tests — basis functions + FD derivatives
- test_wsvi_slice.py: 47 tests — WSVISlice structure, algebraic, FD
- test_diagnostics.py: 43 tests — all diagnostics functions

### Resolved Test Bug — dict keys
`test_wsvi_slice.py::TestFDoublePrimeAtZero.expected_f_dbl` had wrong dict keys
(`kw["amplitudes"]` instead of `kw["a"]`). Fixed to use `kw["a"]`, `kw["n"]`, `kw["lam"]`.

### Resolved Test Bug — second-order FD cancellation
Second-order finite-difference tests (e'', E_n'', w'') failed with `h=1e-5` because
dividing by `h²=1e-10` amplifies float round-off (`ε≈1e-16`) to `~3e-6`, which
exceeds `atol=1e-8`. Fix: introduce `FD_H2 = 1e-4` (balances O(h²) truncation
with 1/h² cancellation) and tolerances `rtol=1e-3, atol=1e-5` for all second-order FD tests.
`FD_H = 1e-5` is kept only for first-order (central) FD tests.

### diagnostics.py — source file
`src/diagnostics.py` was missing (only `.pyc` present). Reconstructed from:
- pyc disassembly of all function code objects
- Known return-dict keys from prior file_editor inspection
- The `essvi_total_var` function lives in `src/diagnostics.py` (not `eSSVI.py`)

### check_normalization return keys — EXACT
```
passed, f_at_zero, f_at_zero_error,
fp_at_zero_error, fpp_at_zero_error,
fpp_expected, R_min, max_error, tol
```
Note: `fp_at_zero` is NOT a key; only `fp_at_zero_error` is stored.

---

## Python Environment
- Python 3.12.13, numpy 1.26.4, pytest 9.1.1
- Run from project root: `python -m pytest tests/ -v`
- conftest.py adds `src/` and `exp/` to sys.path automatically
