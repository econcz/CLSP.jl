# CLSP.jl — Convex Least Squares Programming

**Convex Least Squares Programming (CLSP)** is a two-step estimator for solving underdetermined, ill-posed or structurally constrained least-squares problems. It combines pseudoinverse-based estimation with convex-programming correction (Lasso, Ridge, Elastic Net). The cutoff on small singular values (`rcond`), the condition-number diagnostics and the verification of the correction make ill-conditioning visible and controllable; they do not remove the sensitivity of an ill-conditioned problem itself (see [Limitations](#limitations)). All rows of the system, the constraint rows included, are fitted in least squares; only bounds on the unknowns and the signs of the slack variables are enforced exactly (see [How CLSP Works](#how-clsp-works) and [Limitations](#limitations)). The package also provides numerical stability analysis and CLSP-specific diagnostics, including partial R², normalized RMSE (NRMSE), Monte Carlo t-tests for mean NRMSE, and heuristic condition-number-based sensitivity bands. All calculations use `Float64` precision.

The method is described in Bolotov (2025), see [Bibliography](#bibliography). Version 1.0.0 of CLSP.jl is a port of version 3.0.0 of the R package [rclsp](https://cran.r-project.org/package=rclsp) to Julia, which implements the methodology of version 5.0.0 of the Python package [pyclsp](https://github.com/econcz/pyclsp): the same algorithm, defaults, statuses, warnings and error messages; the [Julia-specific differences](#julia-specific-differences) are listed below. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Contents

- [Installation](#installation)
- [How CLSP Works](#how-clsp-works): [Problem Types](#problem-types), [The Canonical Form](#the-canonical-form), [Notation](#notation), [Step 1](#step-1-pseudoinverse-estimate), [Step 2](#step-2-convex-correction), [Choosing α by Cross-Validation](#choosing-α-by-cross-validation), [Diagnostics](#diagnostics)
- [Examples](#examples):
  [1. CMLS (RP)](#1-quick-example-cmls-rp),
  [2. Non-Negativity Bounds](#2-ap-tm-with-non-negativity-bounds),
  [3. Inequality Constraints](#3-inequality-constraints-via-s-and-slack_sign),
  [4. Step 2](#4-step-2-α-ρ-residual-and-status),
  [5. Diagnostics](#5-diagnostics-summary-corr-ttest),
  [6. Cross-Validation](#6-choosing-α-by-cross-validation-cv_alpha),
  [7. Subspace Restriction](#7-subspace-restriction-with-z),
  [8. Residual-Sign Refinement](#8-residual-sign-refinement-r--1),
  [9. Truncation](#9-truncation-of-small-singular-values-rcond),
  [10. Grouped Totals and a Zero Diagonal](#10-ap-tm-with-grouped-totals-and-a-zero-diagonal),
  [11. Reading the Results](#11-reading-the-results),
  [12. Column Scaling](#12-column-scaling-scale)
- [User Reference](#user-reference): [`clsp()` and `solve!()`](#estimator-clsp-and-solve), [the `CLSPModel`](#the-clspmodel), [`corr()`](#correlogram-corr), [`ttest()`](#t-test-ttest), [`cv_alpha()`](#cross-validation-cv_alpha), [`summary()`](#summary-and-summarize), [`canonize!()`](#canonical-form-canonize), [`CLSPError`](#errors-clsperror)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [Julia-Specific Differences](#julia-specific-differences)
- [What's New in 1.0.1](#whats-new-in-101)
- [What's New in 1.0.0](#whats-new-in-100)
- [Citing](#citing)
- [Acknowledgements](#acknowledgements) · [Bibliography](#bibliography) · [License](#license)

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/econcz/CLSP.jl")
```

The package requires Julia ≥ 1.10 and depends on [JuMP](https://jump.dev) with the solvers OSQP, Clarabel and HiGHS (installed automatically), LinearAlgebra, Random, Statistics and SpecialFunctions.

## How CLSP Works

### In Plain Terms

CLSP writes a problem as one linear system `A`z = `b`. Its rows are of two kinds: *constraint rows* (`C`), such as known totals or linear restrictions on the unknowns, and *model rows* (`M`), such as observations of a regression or known cells of a table. Inequality restrictions are written as equalities with an additional slack variable (`S`).

The system is usually underdetermined (more unknowns than independent equations), inconsistent (no exact solution), or both. CLSP solves it in two steps:

1. **Step 1** computes a least-squares solution with a pseudoinverse, the minimum-norm one among all least-squares solutions (restricted to a subspace `Z` if one is given). If `bounds` on the unknowns are set, the bounded least-squares problem is solved by bounded-variable least squares (BVLS), an active-set method that moves variables to and from their bounds.
2. **Step 2** (optional) keeps the best achievable fit of Step 1 fixed and, among all solutions that attain it, chooses the one closest to the unbounded pseudoinverse estimate `zhat0` (the Step 1 solution before bounds and slack signs are enforced, not the bounded Step 1 fit) in a Lasso (L1), Ridge (L2) or Elastic Net sense, subject to the bounds. Without bounds and signed slacks, the two coincide.

Both steps work with the numerical range of `A`: singular values below a relative cutoff (`rcond`) are treated as zero. Afterwards, the package reports condition numbers, goodness-of-fit statistics, a row-deletion correlogram of the constraint rows, t-tests on the NRMSE, heuristic sensitivity bands and a cross-validation of α over the model rows.

Please note that all rows of `A`, the constraint rows `C` included, are fitted *in least squares*: in an inconsistent system, the fit of the `C` rows is traded off against the fit of the `M` rows. Only `bounds` on x and the sign of the `S` slacks (`slack_sign`) are enforced exactly; a signed slack does not make its row a hard equality or inequality (see Example 3). A hard-constraint mode (`C`x + `S`y = `b`_C imposed exactly) is not implemented.

### Problem Types

The argument `problem` of `clsp()` selects how `A` is built. The type is recognized by a substring of the lower-cased string (*'ap'*, *'tm'*, *'cmls'* or *'rp'* anywhere in it, so that, e.g. *'tmp'* also selects AP); the default `problem = ""` is a general problem.

- **General problems** (`problem = ""`): `A` = [`C` `S` 0; `M` 0 `Q`] is assembled from the supplied blocks, at least one of `C` and `M`; missing blocks are zero blocks of conformable size (no `S` means no slack columns, no `C` means no constraint rows). `b` is `b`_C followed by `b`_M. Examples 7–9 are general problems.
- **AP (TM): allocation and tabular-matrix problems** (`problem = "ap"` or `"tm"`): the unknowns are the cells of a matrix X ∈ ℝ^{m×p}, x is X stored row by row, and `x` is returned as an `m` × `p` matrix. The constraint rows are built from `m`, `p`, `i` and `j`: `m`/`i` row-sum rows (each covering `i` consecutive rows of X) and `p`/`j` column-sum rows (each covering `j` consecutive columns), with `b` starting with these totals; a supplied `C` (with `m`·`p` columns) is appended below them, and `M` holds the model rows, e.g. the selection of known cells. `zero_diagonal = true` adds the min(`m`, `p`) model rows x_kk = 0 and appends the zeros to `b` itself; these rows are least-squares rows like all others, so an exact zero requires `bounds` with lo = hi = 0 (Example 10). Examples 2, 4, 6 and 10 are AP (TM) problems.
- **CMLS (RP): regression-type problems** (`problem = "cmls"` or `"rp"`): `A` is assembled from the supplied `C`, `S` and `M` exactly as for a general problem, but both `C` and `M` are required, e.g. `M` = a regression design matrix with `b`_M = y and `C` = linear restrictions on the coefficients. Examples 1, 3, 5 and 11 are CMLS (RP) problems.

For related problem classes, see the author's companion packages [TMPinv.jl](https://github.com/econcz/TMPinv.jl) (tabular matrix problems) and [LPPinv.jl](https://github.com/econcz/LPPinv.jl) (linear programming via regularized least squares), which are documented separately.

### The Canonical Form

```text
A z = b,      A = [ C  S  0 ]      z = [ x     ]      b = [ b_C ]
                  [ M  0  Q ]          [ y     ]          [ b_M ]
                                       [ y_res ]
```

- x ∈ ℝⁿ are the unknowns of interest (for AP (TM) problems, the m × p matrix X stored row by row, n = m·p), returned as `x`;
- `C` (k × n) are the constraint rows with right-hand side `b`_C; for AP (TM) problems, the row- and column-sum rows are built automatically from `m`, `p`, `i`, `j`, and a user-supplied `C` is appended below them;
- `S` (k × s) holds the coefficients of the slack variables y of the constraint rows, e.g. S_ii = +1 for a "≤" row and S_ii = -1 for a "≥" row, which is a restriction only if the slacks are signed (`slack_sign = true`);
- `M` (l × n) are the model rows with right-hand side `b`_M, e.g. a regression design matrix or the selection of known cells in an AP (TM) problem;
- `Q` (l × l) holds the coefficients of the residual slacks y_res of the model rows; it is empty (no columns) unless `r` > 1 and is rebuilt by every fit, see [Residual-Sign Refinement](#residual-sign-refinement-r--1);
- `Z` is a symmetric idempotent matrix (a projector) on the space of z; with `Z` = I (the default), Step 1 uses the Moore–Penrose inverse, otherwise the Bott–Duffin inverse restricts the Step 1 estimate to the range of `Z`.

The slack components (y, y_res) are returned together as `y`; `S_idx` gives the column range of y in `A`.

### Notation

| Symbol | Meaning | In the package (`model = clsp(...)`) |
|---|---|---|
| `A` | canonical design matrix [`C` `S` 0; `M` 0 `Q`] | `model.A`; `model.A_base` without `Q` |
| `b` = (`b`_C, `b`_M) | right-hand side: constraint rows, then model rows | `model.b` |
| `C` | constraint rows, k × n | `model.A[1:k, 1:n]`, `model.C_idx` = (k, n) |
| `S` | coefficients of the slacks y of the constraint rows, k × s | columns `model.S_idx[1]:model.S_idx[2]` of `A` (none if the second index is smaller) |
| `M` | model rows, l × n | `model.A[(k + 1):(k + l), 1:n]` |
| `Q` | coefficients of the residual slacks y_res of the model rows, l × l (only for `r` > 1) | last l columns of `model.A` |
| `Z` | projector on the space of z (`Z` = I: Moore–Penrose; otherwise Bott–Duffin) | `model.Z` |
| z = (x, y, y_res) | all unknowns: x (n), the slacks y (s) and the residual slacks y_res | `model.z`; `model.x`; `model.y` = (y, y_res) |
| `A`_k | `A`·`Z` with the singular values σ ≤ `rcond`·σ_max set to zero (from the SVD `A`·`Z` = UΣVᵀ; U_k, Σ_k, V_k are the retained parts); `A`·`Z`·D with `scale = true` | `model.rank`, `model.sv_discarded` |
| zhat0 | unbounded Step 1 estimate `A`_k⁺`b` (D·`A`_k⁺`b` with `scale = true`), the anchor of Step 2 | `model.zhat0` |
| zhat | Step 1 estimate: zhat0 without bounds, otherwise the bounded least-squares (BVLS) solution on `A`_k | `model.zhat` |
| w* | fitted vector `A`_k·zhat, the target of Step 2 (`A`_k z = w*) | not stored; see `model.rho` and `model.status["eq_error"]` |
| ρ | ‖`b` − w*‖₂, the smallest residual within the numerical range of `A` under the bounds | `model.rho` |
| α | weight of the Step 2 objective (0: Lasso, 1: Ridge, in between: Elastic Net) | `model.alpha` |
| m, p | dimensions of X in AP (TM) problems (n = m·p) | `model.x` is `m` × `p` |
| k | number of constraint rows (for AP (TM), the built totals plus the rows of a supplied `C`); the subscript k of `A`_k, U_k, Σ_k, V_k refers to the retained singular values, not to this number | `model.C_idx[1]` |
| n, s, l | numbers of unknowns x, of slacks y, and of model rows | `model.C_idx[2]`, `model.S_idx`, `size(model.A, 1)` − k |

### Step 1: Pseudoinverse Estimate

```text
A_k   = U_k Σ_k V_kᵀ    (SVD of A·Z, singular values σ ≤ rcond·σ_max set to zero)
zhat0 = A_k⁺ b
```

One numerical-rank policy is used throughout: `A`_k, i.e. `A`·`Z` with the singular values σ ≤ `rcond`·σ_max set to zero (computed from one SVD), replaces `A`·`Z` in the Step 1 estimate, in the bounded least-squares problem (including its reduced free-column problems) and its KKT check, in the target w* and ρ, and in the Step 2 constraint. No second cutoff is applied anywhere: a direction kept in `A`_k is kept in every reduced problem of the bounded first step. The default cutoff (`rcond = false`) is sqrt(max(size(`A`))·eps), which reproduces the effective cutoff of the normal-equations form and is robust to the structural rank deficiency of AP (TM) problems; `rcond = true` uses `tolerance`, and a number is used as given. The effective rank is reported in `rank` and the discarded singular values in `sv_discarded` (empty if none). zhat0 equals the Bott–Duffin form (`Z`·`A`ᵀ`A`·`Z`)⁺`Z`·`A`ᵀ`b` with the cutoff squared on its eigenvalues (a cutoff τ on the singular values of `A`·`Z` is τ² on the eigenvalues of the Gram matrix `Z`·`A`ᵀ`A`·`Z`; the same numeric cutoff on the eigenvalues discards more: for `A` = diag(1, 10⁻⁵), `b` = (1, 1) and τ = 10⁻⁸, the SVD gives (1, 10⁵), whereas 10⁻⁸ on the eigenvalues gives (1, 0)), but does not square the condition number of `A`·`Z`. For `Z` = I, zhat0 is the minimum-norm least-squares solution of `A`_k z = `b`, which is that of `A`z = `b` when no singular value is discarded.

A discarded singular value is treated as an exact zero: for example, with `A` = diag(1, 10⁻⁹) and `b` = (1, 2), the default cutoff gives x = (1, 0) and ρ = 2, although (1, 2·10⁹) fits `b` exactly. Unbounded variables (`bounds = (nothing, nothing)`) are the same problem as no bounds and give identical results.

#### Bounds and Signed Slacks (Bounded-Variable Least Squares)

If `bounds` on x with a finite side are set and/or `slack_sign = true` (S-slacks ≥ 0), Step 1 solves the bounded least-squares problem

```text
min ‖b − A_k z‖₂   subject to   lb ≤ z ≤ ub   (z restricted to the coordinates admitted by Z)
```

by bounded-variable least squares (the Lawson–Hanson active-set method in the bounded form of Stark and Parker). The iterates are always feasible:

1. Start from a feasible point: a variable with an infinite side, or with 0 inside its bounds, is free at the point of [lb, ub] nearest to 0; any other variable is fixed at the bound nearest to 0 (a variable with lo = hi is fixed throughout).
2. Solve the least-squares problem on the free columns F with the fixed values v moved to the right-hand side, z_F = (U_kᵀ`A`_k,F)⁺ U_kᵀ(`b` − `A`_k,B v), i.e. on the columns of `A`_k expressed in the orthonormal basis U_k of its range (which is exact, since `A`_k = U_k Σ_k V_kᵀ, and keeps rounding noise outside the range of `A`_k from entering the reduced problem). The pseudoinverse uses only a machine-precision cutoff, max(size)·eps relative to the largest singular value of U_kᵀ`A`_k,F itself, not a cutoff tied to σ_max of `A`. For example, with `A` = [[1, 10⁻⁸], [0, 0]], `b` = (1, 0) and x₁ fixed at 0 (`bounds = [(0, 0), (0, nothing)]`), the remaining column has the singular value 10⁻⁸, which belongs to the retained direction of `A`_k, and x₂ = 10⁸ fits `b` exactly. If z_F lies within the bounds (up to tol_b = `tolerance`·max|`b`| / max|`A`·`Z`| in the units of z, `tolerance` if `b` = 0, i.e. divided by the column factor d_j in u = D⁻¹z with `scale = true`; max|`b`| for a matrix of 0/1 such as a table; with `tolerance`·max(1, max|`b`|), `C` and `b` in units of 10⁹ gave tol_b = 44.7 for the bounds −0.3 ≤ x ≤ 0.9, and the active set returned x₃ = 0.9 instead of −0.3; with a floor of 1, `tolerance`·max(1, ·), tol_b was absolute for data in small units, e.g. a table in units of 10⁻⁹), accept it. Otherwise, step from the current point toward z_F up to the first blocking bound (interpolation), fix the blocking variables at that bound, and repeat 2.
3. Check the KKT conditions with the column-weighted gradient g_j = a_jᵀ(`A`_k z − `b`) / w_j, where a_j is column j of `A`_k and w_j = ‖a_j‖₂ / max_k ‖a_k‖₂ its length relative to the longest column (w_j = 1 for a zero column). The weighting makes the check independent of the units of a single column: with `C` = [1, −10⁻⁹], `b` = −1 and 0 ≤ x ≤ 10¹², the raw gradient of x₂ at (0, 0) is only 10⁻⁹, yet x₂ = 10⁹ fits `b` exactly; in the preparation of pyclsp 5.0.0, (0, 0) was returned as *"converged"* with residual 1. A variable fixed at its lower bound with g_j < −tol_g, or at its upper bound with g_j > tol_g (tol_g = `tolerance`·min(max(1, ‖`A`_kᵀ`b`‖_∞), ‖`A`_k‖_F·‖`b`‖₂), with ‖`A`_k‖_F² for `b` = 0, so that rescaling `C` and `b` by a common factor does not change the result), could improve the fit by moving into the interior. If there is none, verify the full KKT conditions (4.); otherwise, release the one with the largest violation and go to 2.
4. Verify the result by the full KKT conditions on the `A`_k problem: |g_j| ≤ tol_g for the free variables, g_j ≥ −tol_g at a lower bound and g_j ≤ tol_g at an upper bound. tol_g follows `tolerance`, so a tighter `tolerance` is enforced on the free variables as well. The largest violation of the returned zhat is reported in `status["kkt_error"]` (without bounds, max|g_j| of zhat0).

Each pass (2 and 3) counts against `iteration_limit`. If the method does not converge (a repeated free set, i.e. a cycle, or `iteration_limit` passes) or the verification fails, the same problem (`A`_k, bounds) is solved by a bounded least-squares fallback with a warning: Clarabel (via JuMP, with tolerances of 10⁻¹²) solves it, components within `tolerance` of a bound are set to the bound, and the free components are re-solved exactly by a pseudoinverse; the result is verified in the same way (pyclsp uses `scipy.optimize.lsq_linear(..., method="bvls")` here, see [Julia-Specific Differences](#julia-specific-differences)). If that fails too, the last feasible point is kept with a warning. A bound-violating estimate is never returned. The outcome is reported in `status["step1"]` (*"converged"*, *"bvls fallback"* or *"not converged: \<reason\>"*). On convergence (*"converged"* or *"bvls fallback"*), zhat satisfies the KKT conditions of the bounded least-squares problem on `A`_k within tol_g, i.e. it is a minimizer up to this tolerance: the fitted vector `A`_k·zhat is unique, whereas zhat itself is unique only if the free columns have full column rank (the pseudoinverse then takes the minimum-norm free part). The variables in the final working set, i.e. fixed at a bound by the active-set method, are reported in `fixed` (a logical vector over z) and the pass at which each was fixed in `fixed_at` (0 = free). A free variable can also end exactly at a bound (with `C` = I₂, `b` = (2, 1) and bounds (0, 2), x = (2, 1) with no variable fixed), so that binding bounds are best counted from x and the bounds with an explicit tolerance. Bounds require a diagonal (0/1) `Z`, and coordinates excluded by `Z` (Z_jj = 0) must admit 0.

`zhat0` stores the unbounded estimate `A`_k⁺`b`; it is the anchor of Step 2. Without bounds, `zhat0` equals `zhat`.

#### Residual-Sign Refinement (r > 1)

If `r` > 1 and the problem has model rows, Step 1 is repeated with

```text
Q = diag(−sign(e_M)),   e_M = b_M − M x,
```

where the entries of e_M with |e_i| ≤ `tolerance`·max(‖`b`‖₂, ‖`M`x‖₂) are treated as exact zeros, so that rounding noise does not trigger the iteration. The iteration stops when the NRMSE changes by less than `tolerance` (or is *Inf* in two successive iterations, i.e. sd(`b`) = 0), after `r` iterations, or as soon as the number of iterations exceeds `iteration_limit` (i.e. after at most `iteration_limit` + 1 iterations); `r` in the fitted object reports the iterations performed and `r_max` the requested number (see Example 8). `Q` is appended anew by every fit to `A` without `Q` (the stored specification `A_base`).

The signs of the residual slacks do not affect x, because y_res is unrestricted. The refinement acts only if e_M ≠ 0, i.e. when the model rows cannot be fitted exactly together with the constraint rows; in a consistent system, the estimate equals that of `r` = 1. When it acts, the misfit of the model rows is moved into y_res: for `Z` = I and nonzero residuals in all model rows, (x, y) minimizes ‖x‖² + ‖y‖² + ‖`b`_M − `M`x‖² subject to `C`x + `S`y = `b`_C (if these rows are consistent), i.e. the constraint rows are then met exactly and x is a Ridge-type compromise rather than the least-squares fit of `M`. Accordingly, `nrmse` and `residual` then refer to the augmented system (and may be close to 0), whereas `nrmse_partial` and `r2_partial` still measure `b`_M − `M`x.

### Step 2: Convex Correction

If `final = true` (the default), Step 2 computes

```text
w*  = A_k zhat,   zhat ∈ argmin ‖b − A_k z‖₂   subject to   lb ≤ z ≤ ub   (Step 1)
ρ   = ‖b − w*‖₂
z*  = argmin (1 − α)‖z − z_a‖₁ + α‖z − z_a‖₂²   subject to   A_k z = w*,   lb ≤ z ≤ ub
```

with the anchor z_a = `zhat0` (which equals `zhat` without bounds). w* is the fitted vector of the bounded least-squares problem of Step 1: it is unique (the projection of `b` onto the convex set {`A`_k z : lb ≤ z ≤ ub}), equal to `A`_k`A`_k⁺`b` without bounds. Hence ρ (`rho`) is the smallest residual norm within the numerical range of `A` (singular values above the cutoff) under the bounds, and Step 2 "corrects only the correctable deviance": if the system is consistent and unbounded, `A`_k z = w* coincides with `A`z = `b`. Since `A`_k vanishes outside the range of `Z`, those components are free in `A`_k z = w*, so `zhat0`, `zhat` and `z` are projected onto the range of `Z` (the coordinates with `Z`_jj = 0 of a diagonal `Z` are set to exactly 0; the fit is unchanged). Without the projection, Step 2 left them at the accuracy of the solver, multiplied by s_u: with `C` = 10¹²·[1, 1], `b` = 10¹², `Z` = diag(1, 0), 0 ≤ x ≤ (0.5, 1), `scale = true` and α = 0, the solver noise of 6·10⁻¹³ in v = u/s_u (s_u = 5·10¹¹) gave x₂ = 0.30 and `residual` = 1.97·10¹¹ instead of 5·10¹¹, reported as *"optimal"* (x₂ = 9.8·10⁻¹⁰ in units of 1). `residual` is ‖`b` − `A`z‖₂ with the original `A`; it equals ρ (up to solver accuracy) unless singular values were discarded or Step 2 fell back to zhat.

Properties:

- the program is always feasible, since z_LS satisfies its constraints;
- for α > 0 the objective is strictly convex and z* is unique; for α = 0 (Lasso) several minimizers may exist and the solver returns one of them;
- for 0 < α < 1, the L1 term grows with the units of z and the squared L2 term with their square, so the effect of a given α depends on the units of x; α = 0 and α = 1 do not (see [Limitations](#limitations));
- the residual ‖`b` − `A`_k z*‖₂ = ρ is identical for all α, which only selects among the equally well-fitting solutions;
- for α = 1 and `Z` = I, z* is the minimum-norm solution among all (bounded) least-squares solutions, since zᵀ·zhat0 is constant on {z : `A`_k z = w*};
- without active `bounds`/`slack_sign` and with a diagonal `Z`, zhat already satisfies `A`_k z = w* and is the anchor, so z* = zhat for every α (Step 2 returns the anchor without a solver, see below, for consistent and inconsistent systems alike); Step 2 changes the estimate only when bounds or signed slacks are present.

If the anchor is feasible, i.e. its bound violation and ‖`A`_k z − w*‖₂ for z = z_a and for z_a clipped to the bounds are ≤ `tolerance`·s_u and ≤ `tolerance`·f, respectively (s_u and f are defined below), the clipped anchor is returned without calling a solver (the clipped anchor must be checked as well: with `C` = [10⁸, 1], `b` = 1 and x₁ = 0, z_a ≈ (10⁻⁸, 10⁻¹⁶) is within the tolerance of the bound, but clipping x₁ to 0 removes 10⁸·10⁻⁸ = 1 from the fit, so the anchor is not used): the objective is 0 there, so z_a is the minimizer for every α (the unique one for α > 0); `status["final"]` is then *"optimal"* and `status["solver"]` *"none (anchor feasible)"*. Step 2 is thus exact without bounds and whenever the bounds do not cut off the anchor. Otherwise, the solver is CLARABEL for α < 1 and OSQP for α = 1, unless `solver` is given (as in pyclsp 5.0.0); both are called through JuMP. Bounds that no minimizer can reach are not passed to the solver: every minimizer satisfies f(z) ≤ f(zhat), hence |z_j − z_a,j| ≤ r = min(f(zhat)/(1 − α), sqrt(f(zhat)/α)) (in u = D⁻¹z with `scale = true`), and a bound outside z_a,j ± (2r + tol_v) is left out of the program; the verification below checks all bounds. A loose bound far from the solution degrades the solver: with a bound of 10¹² on an inactive coordinate and α = 0.2, CLARABEL returned the objective 0.034409 instead of 0.034395 as *"optimal"*. OSQP is run with tight tolerances, `eps_abs` = `eps_rel` = 10⁻¹⁰ and `max_iter` = 100000 and OSQP's solution polishing, unless these options are passed. If OSQP (as the default solver) fails, returns *"optimal_inaccurate"* or fails verification, the problem is solved once more by CLARABEL before falling back (if the retry fails, a verified *"optimal_inaccurate"* OSQP solution is kept); `status["solver"]` reports the solver actually used and `status["retry"]` the reason of the retry (`nothing` without a retry). The solution is verified with the tolerance tol_v = sqrt(`tolerance`)·s_u (≈ 1.2·10⁻⁴·s_u by default), where s_u = ‖zhat‖_∞ (else ‖zhat0‖_∞) is the scale of the unknowns (in u = D⁻¹z with `scale = true`; 1 if all are 0); the checks of ‖`A`_k z − w*‖₂ here, for the anchor and in the polish use f = min(max(1, ‖`b`‖₂), max(‖`b`‖₂, ‖|`A`_k|·|zhat|‖₂)) (the scale of the terms of the equality rows) in place of s_u, b = 0 included, and the equality rows passed to the solver are divided by f, whether f < 1 or f > 1 (when they were divided only for f < 1, `C` and `b` in units of 10⁶ gave the Ridge objective 0.5574 instead of 0.0936 with the status *"optimal_inaccurate"*, and the point passed all checks below). The program is solved in v = u/s_u (for 0 < α < 1 with the objective (1 − α)‖v − v_a‖₁ + α·s_u·‖v − v_a‖₂², which has the same minimizer), so that the absolute tolerances of the solver apply to a problem of order 1 and the result does not depend on the units of `C` and `b`. The bound violation of the solver output must be ≤ tol_v, and, after clipping to the bounds, ‖`A`_k z − w*‖₂ ≤ tol_ve = sqrt(`tolerance`)·f (a separate tolerance for the equality rows; `status["tol_v"]` reports the bound tolerance). The same error is also checked in the units of z, ‖`A`_k⁺(`A`_k z − w*)‖₂ ≤ tol_v: along a small singular value σ, a large error δ in z changes `A`_k z by only σ·δ (with σ = 8.8·10⁻⁸ and 0 ≤ x ≤ 2, the Lasso moved a coordinate of the unique solution (0, 0.663, 0) to 1.98 within tol_ve, and the result was reported as *"optimal"*; it now falls back to zhat with a warning). Since zhat itself satisfies these constraints, the objective of z must not exceed that of zhat by more than sqrt(`tolerance`)·max(f(zhat), `tolerance`·(s_u + s_u²)): a larger objective shows that the solver stopped at a feasible but not minimal point (in the preparation of pyclsp 5.0.0, with 0 ≤ x ≤ 10¹² and α = 0.5, an objective of 1403.8 instead of 0.1762 was returned as *"optimal"*). If the solver (and the retry) fails, returns a status other than *"optimal"* or *"optimal_inaccurate"*, or the solution fails verification, z = zhat is returned with a warning stating the reason. The same check (bound violation ≤ tol_v and ‖`A`_k z − w*‖₂ ≤ tol_ve) is applied once more to the returned z on every path — solver, polish and feasible anchor — so that `status["final"]` is never *"optimal"* with `status["bound_error"]` > tol_v, `status["eq_error"]` > tol_ve or ‖`A`_k⁺(`A`_k z − w*)‖₂ > tol_v (*"fallback: final verification failed: …"* otherwise). The three tolerances differ in their units: tol_v (bounds and the solution space, units of z) is reported as `status["tol_v"]`, while tol_ve (equality rows, units of `b`) is not stored; with `C` = [10⁸, 2·10⁸], `b` = 5·10⁸, 0 ≤ x₁ ≤ 0.5 and α = 0.5, the fit is *"optimal"* with `eq_error` ≈ 0.030 > `tol_v` ≈ 3.1·10⁻⁴, since tol_ve ≈ 6.1·10⁴ there. A JuMP termination status `ALMOST_OPTIMAL` is reported as *"optimal_inaccurate"*: such a solution is verified like any other, and other inaccurate statuses lead to the retry or the fallback. The verification establishes approximate feasibility, not optimality of the Step 2 objective; for α = 1, optimality is established by the polish below. The outcome is reported in `status`, together with tol_v and the achieved errors of the returned z (`bound_error`, `eq_error` = ‖`A`_k z − w*‖₂), and the residual of the returned z in `residual`.

For α = 1, a verified solver solution is polished on its active set (in u = D⁻¹z with `scale = true`). The variables within tol_v of a finite bound (the signed slacks at 0 included) are fixed at the bound, and the remaining equality-constrained projection, min ‖z_F − z_a,F‖₂ subject to `A`_k[:, F] z_F = w* − `A`_k[:, ¬F] z_¬F, is solved exactly in the basis U_k of the range of `A`_k: z_F = z_a,F + P⁺(r − P z_a,F) with P = U_kᵀ`A`_k[:, F], r = U_kᵀ(w* − `A`_k[:, ¬F] z_¬F) and the pseudoinverse cutoff of the reduced problems of Step 1. The polished point is accepted only if its bound violation and ‖`A`_k z − w*‖₂ (after clipping to the bounds) are ≤ `tolerance`·s_u and ≤ `tolerance`·f, respectively, and the KKT sign conditions hold for the fixed variables within the same tolerance: the bound multipliers implied by the projection must be ≥ 0 at a lower and ≤ 0 at an upper bound (if the equality multipliers are not unique, a small linear program, solved by HiGHS via JuMP, searches for multipliers with the correct signs). Its objective must, in addition, not exceed that of the solver solution by more than the tolerance of the comparison with zhat: a near-null direction of `A`_k[:, F] (e.g. two almost equal columns) can otherwise move z_F far along it while all other checks pass. Otherwise, the active set is detected once more with the tolerance `tolerance`·s_u, and if this fails as well, the verified solver solution is kept. An accepted point satisfies the optimality conditions of the Step 2 program up to rounding errors, so that the α = 1 solutions of CLSP.jl and pyclsp agree to rounding errors (about 10⁻¹² and below, see [Julia-Specific Differences](#julia-specific-differences)). `status["polish"]` reports the outcome (`true` or `false`; `nothing` if Step 2 is skipped); the polish is not applied for α < 1 or to a feasible anchor, which is already exact.

If α is not given, α = 1 (Ridge) is used: z* is then unique and, for `Z` = I, the minimum-norm (bounded) least-squares solution, which needs no tuning. α must be a single value in [0, 1]; the selection of α by NRMSE was removed in pyclsp 5.0.0 (rclsp 3.0.0), because all α attain the same residual. α can instead be chosen by cross-validation over the model rows with `cv_alpha()`.

### Choosing α by Cross-Validation

`cv_alpha()` splits the model rows (`M`) at random into K folds (the constraint rows `C` are never held out), refits the model without each fold for every candidate α (with the fitted settings), predicts the held-out `b`_M by `M`x, and reports the mean and standard deviation of the prediction RMSE over the folds. Ties are resolved in favor of α = 1. The comparison is only informative if α can change the estimate, so no refit is made and `informative` is `false` (with `best` = 1 and a warning) if there are no model rows, fewer model rows than folds, `final = false`, or no active bounds or signed slacks with a diagonal `Z` (Step 2 then returns zhat for every α). After the refits, the result is also uninformative if all α give the same mean RMSE (relative difference ≤ `tolerance`).

Every fold fit is checked: it is valid only if Step 1 converged (`status["step1"]` *"converged"* or *"bvls fallback"*) and Step 2 returned a verified solution (not a fallback to zhat). A failed fold fit is retried once with CLARABEL. An α with a failed fold is invalid: it is excluded from the selection, its mean and standard deviation are `NaN`, and it is reported in `valid` and `failures` (α, fold, reason) with a warning. Candidates with a failed fold are excluded, never averaged over different fold subsets, so that all compared means rest on the same folds. If fewer than two α remain valid, the result is not informative (`best` = 1, or `NaN` if no α or α = 1 itself is invalid).

The scores are prediction diagnostics under the chosen fold design. Random folds of the model rows assume that holding out rows is appropriate for the application: time-dependent data need a suitable split design (e.g. blocked or forward folds, which `cv_alpha()` does not provide), and constraint rows derived from the outcomes of the model rows (e.g. totals computed from the observed `b`_M) leak the held-out outcomes into the fit and should be avoided or rebuilt per fold. The candidates between 0 and 1 also depend on the units of x, so the same data in other units can select another α (see [Limitations](#limitations)).

### Diagnostics

- **Condition numbers:** `kappaC` = κ(C_canon), where C_canon = [`C` `S` 0] are the constraint rows of `A`; `kappaB` = κ(`A`·C_canon⁺); `kappaA` = κ(`A`). κ = σ_max / σ_min over the singular values σ > `cond_tolerance`·σ_max (default 1e-14), which keeps the results reproducible across platforms.
- **Goodness of fit:** NRMSE = ‖`b` − `A`z‖₂ / (√N·sd(`b`)), where N is the number of rows of `A`, with the population standard deviation; `nrmse_partial` and `r2_partial` = 1 − ‖`b`_M − `M`x‖² / ‖`b`_M − mean(`b`_M)‖² use the model rows only. A zero standard deviation yields `Inf` (NRMSE) or `NaN` (R²); both are `NaN` without model rows.
- **RMSA and correlogram:** the total root mean square alignment of the constraint rows c_i of C_canon, RMSA = sqrt(2 / (k(k−1)) · Σ_{i<j} cos²(c_i, c_j)), and the row-wise RMSA_i = sqrt(1 / (k−1) · Σ_{j≠i} cos²(c_i, c_j)). `corr()` deletes each constraint row in turn, refits the model with the fitted settings, and reports the changes of κ, NRMSE and the norms of zhat, z and x (k refits, which can be slow for many constraint rows). Refits whose Step 1 did not converge or whose Step 2 fell back to zhat are counted (`failures` in the result) and reported by one summary warning (count and reasons) after the loop; the same applies to the refits of `ttest(simulate = true)`.
- **t-test:** `ttest()` builds a sample of `sample_size` NRMSE values under H₀ and runs a one-sample t-test of H₀: *mean of the sampled NRMSE = observed NRMSE*, t = (NRMSE − mean) / (sd/√N), df = N − 1. The bootstrap (default) resamples the fitted residuals with replacement; their expected sum of squares equals the observed one, so the null mean is close to the observed NRMSE by construction, and the test is a check of the resampling variability rather than a goodness-of-fit test. The simulation (`simulate = true`) replaces `b` (or only `b`_M, with `partial = true`) by draws from a standard normal, uniform or Laplace distribution (or a user-supplied function) and re-estimates the model with the fitted settings; it tests whether the observed NRMSE equals the mean NRMSE obtained when the right-hand side is pure noise. The test compares the observed value with the mean of the simulated values, not with their spread, i.e. it does not locate the observed value within the null sample. A larger `sample_size` increases the power of the test for a fixed nonzero difference between the observed value and the null mean; the p-values of finite samples need not decrease monotonically with `sample_size`, and they do not tend to zero if the difference is zero. The p-values are therefore descriptive: the denominator sd/√N is the Monte Carlo standard error of the sampled mean, which shrinks as `sample_size` grows, so that any nonzero difference becomes significant with enough draws; they measure the precision of the resampling given the fitted data, not the goodness of fit, and the diagnostic intervals (`z_lower`, `z_upper`) have no demonstrated coverage.
- **Sensitivity bands:** z ∓ |z|·κ(`A`)·‖`b` − `A`z‖₂ / ‖`b`‖₂ (and the corresponding parts for x and y). They are a heuristic, condition-weighted measure of sensitivity: they have zero width for exact fits or zero components, are unbounded (`-Inf`, `Inf`) for `b` = 0 (previously `NaN` = 0·`Inf`), and imply no statistical coverage.

## Examples

Each example below is self-contained; the output shown was produced by running it with CLSP.jl 1.0.1 (Julia 1.13.4, macOS arm64). Examples 2, 4, 8–10 and 12 use no random data and reproduce the output of the corresponding pyclsp examples; the random data of the others are drawn with `Random.Xoshiro`, so they differ from those of pyclsp and rclsp.

### 1. Quick Example: CMLS (RP)

```julia
using CLSP, LinearAlgebra, Random, Printf

# CMLS (RP), based on known stationary points and curvature signs of y = D x + e, x to be estimated

rng      = Xoshiro(123456789)

# sample (dataset): a cubic trend on an ordered grid
k        = 100                                               # number of observations in D
c        = 3.0                                               # known value f(1), the sum of coefficients
t        = collect(range(-1, 1; length = k))                 # ordered grid, t_1 < ... < t_k
D        = [ones(k) t t .^ 2 t .^ 3]                         # D = [1, t, t², t³]
b_true   = [2.0, -3.0, 0.0, 4.0]                             # f(t) = 2 − 3t + 4t³
t_s      = [-0.5, 0.5]                                       # known stationary points, f'(t_s) = 0
y        = D * b_true .+ 0.5 .* randn(rng, k)                # y_t = D b_true + e_t, e ~ N(0, 0.5²)

# model
b        = [c; zeros(k); zeros(length(t_s)); y]              # c, zeros (curvature rows and
                                                             # stationary points), values of y_t
C        = [ones(1, 4);                                      # a row of ones, f(1)
            zeros(k, 2) fill(2.0, k) 6 .* t;                 # the 2nd derivatives f''(t_i)
            zeros(2) ones(2) 2 .* t_s 3 .* t_s .^ 2]         # the 1st derivatives f'(t_s)
S        = [zeros(1, k);                                     # a zero vector
            Matrix(Diagonal(-sign.(t)));                 # S_ii = +1: f''(t_i) ≤ 0 (t_i < 0),
                                                             # S_ii = −1: f''(t_i) ≥ 0 (t_i > 0)
            zeros(2, k)]                                     # a zero matrix
model    = clsp(problem = "cmls", b = b, C = C, S = S, M = D,
                r = 1,                                       # a solution without refinement
                alpha = 1.0,                                 # unique, minimum-norm (α = 1)
                slack_sign = true)                           # s ≥ 0: the curvature rows are inequalities

# results
x        = vec(model.x)
println("true beta (x_M):     ", round.(b_true; digits = 4))
println("beta hat (x_M hat):  ", round.(x; digits = 4))
println("f(1) = sum of beta hat (c = 3 in the first row of C): ", round(sum(x); digits = 4))
println("f'(t_s) at t_s = ±0.5: ", round.(C[end-1:end, :] * x; digits = 4))
println("share of points with the known sign of f''(t_i): ",
        round(sum(sign.(C[2:k+1, :] * x) .== sign.(t)) / k; digits = 4))
display(summary(model))

res      = ttest(model; sample_size = 30, seed = 123456789, partial = true)
@printf("bootstrap, NRMSE_partial: nrmse = %.4f, mean_null = %.4f, p_two_sided = %.4g\n",
        res.nrmse, res.mean_null, res.p_two_sided)
```

Output:

```text
true beta (x_M):     [2.0, -3.0, 0.0, 4.0]
beta hat (x_M hat):  [2.0655, -2.9438, -0.0669, 4.0426]
f(1) = sum of beta hat (c = 3 in the first row of C): 3.0974
f'(t_s) at t_s = ±0.5: [0.155, 0.0213]
share of points with the known sign of f''(t_i): 1.0
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (α):           1.0000
  Bounds (x):                     none
  Slack sign (S ≥ 0):             true
  Column scaling:                false
  Fixed variables:                   0

Numerical Stability:
  kappaC:                     497.9235
  kappaB:                      13.3661
  kappaA:                     767.1142
  rank:                            104

Goodness of Fit:
  r2_partial:                   0.6526
  nrmse:                        0.2965
  nrmse_partial:                0.5894
  z_lower:        min=-4185.0617  max=  -11.6056  mean=-2036.3339  sd= 1241.5730
  z_upper:        min=   11.4719  max= 4233.8401  mean= 2059.9516  sd= 1256.1901
  x_lower:        min= -693.6863  max=  -11.6056  mean= -392.6876  sd=  289.4199
  x_upper:        min=   11.4719  max=  701.7715  mean=  394.2364  sd=  291.3525
  y_lower:        min=-4185.0617  max=  -19.0978  mean=-2102.0798  sd= 1219.7244
  y_upper:        min=   19.3204  max= 4233.8401  mean= 2126.5802  sd= 1233.9407

bootstrap, NRMSE_partial: nrmse = 0.5894, mean_null = 0.5968, p_two_sided = 0.4252
```

The model rows are the 100 observations; the constraint rows carry the prior information: f(1) = 3 (the row of ones), the signs of the curvature f''(t_i) (negative for t_i < 0, positive for t_i > 0) and the stationary points f'(±0.5) = 0. Like all rows of `A`, the constraint rows are fitted in least squares together with the observations rather than imposed (f(1) = 3.0974, f'(t_s) = (0.155, 0.0213)). With `slack_sign = true`, the curvature rows are inequalities: a row whose sign holds is free, since its slack takes up the gap, and a violated row becomes a least-squares row with its slack fixed at 0 (here, all points have the known sign, so no slack is fixed). Without `slack_sign`, the slacks are free, and the curvature rows have no effect (Example 3).

### 2. AP (TM) with Non-Negativity Bounds

```julia
using CLSP

# AP (TM), based on known row and column sums of X ∈ ℝ^{3×3}, X to be estimated

# model
m, p     = 3, 3                                              # dimensions of X
b        = [1, 10, 10,                                       # row sums
            1, 10, 10]                                       # column sums
model_u  = clsp(problem = "ap", b = b, m = m, p = p)         # x unbounded
model_b  = clsp(problem = "ap", b = b, m = m, p = p,
                bounds = (0, nothing))                       # x ≥ 0

# results
println("X hat (unbounded):")
display(round.(model_u.x; digits = 4))
println("X hat (bounds = (0, nothing)):")
display(round.(model_b.x; digits = 4))
println("fixed components of z: ", findall(model_b.fixed),
        " at pass ", model_b.fixed_at[model_b.fixed])
println("row sums:    ", round.(vec(sum(model_b.x; dims = 2)); digits = 4))
println("column sums: ", round.(vec(sum(model_b.x; dims = 1)); digits = 4))
println("residual:    ", round(model_b.residual; digits = 6))
```

Output:

```text
X hat (unbounded):
3×3 Matrix{Float64}:
 -1.6667  1.3333  1.3333
  1.3333  4.3333  4.3333
  1.3333  4.3333  4.3333
X hat (bounds = (0, nothing)):
3×3 Matrix{Float64}:
 0.0  0.5   0.5
 0.5  4.75  4.75
 0.5  4.75  4.75
fixed components of z: [1] at pass [1]
row sums:    [1.0, 10.0, 10.0]
column sums: [1.0, 10.0, 10.0]
residual:    0.0
```

Without bounds, the minimum-norm estimate contains a negative cell (x[1, 1] = −1.6667). With `bounds = (0, nothing)`, x[1, 1] (component 1 of z) is fixed at 0 in the first pass of Step 1 and the remaining cells are re-estimated, so that the estimate is non-negative and reproduces the row and column sums [1, 10, 10] exactly. Step 2 (with the default α = 1) returns the same matrix here, which is the minimum-norm non-negative solution of the row and column sums.

### 3. Inequality Constraints via `S` and `slack_sign`

```julia
using CLSP, Random, Printf

# CMLS (RP) with an inequality restriction beta_1 + beta_2 ≤ 1 encoded in S

rng      = Xoshiro(1)

# sample (dataset)
k        = 50                                                # number of observations
D        = [ones(k) randn(rng, k)]                           # constant, regressor ~ N(0,1)
b_true   = [0.8, 0.6]                                        # beta_1 + beta_2 = 1.4
y        = D * b_true .+ 0.1 .* randn(rng, k)

# model: beta_1 + beta_2 + s = 1, where S_11 = +1 encodes ≤ if s ≥ 0
C        = [1.0 1.0]
S        = fill(1.0, 1, 1)
for (label, w, ss) in [("free slack     ", 1.0, false),
                       ("s ≥ 0          ", 1.0, true),
                       ("s ≥ 0, row x1e3", 1.0e3, true)]
    model = clsp(problem = "cmls", C = w .* C, S = w .* S, M = D,
                 b = [w; y], slack_sign = ss, alpha = 1.0)
    @printf("%s: beta hat = %s, sum = %.4f, s = %.4f, kappaA = %.1f\n", label,
            round.(vec(model.x); digits = 4), sum(model.x), model.y[1], model.kappaA)
end
```

Output:

```text
free slack     : beta hat = [0.8257, 0.5935], sum = 1.4191, s = -0.4191, kappaA = 8.1
s ≥ 0          : beta hat = [0.8163, 0.5852], sum = 1.4016, s = 0.0000, kappaA = 8.1
s ≥ 0, row x1e3: beta hat = [0.6028, 0.3972], sum = 1.0000, s = 0.0000, kappaA = 444.1
```

With a free slack, the inequality row is absorbed by s and has no effect: the estimate equals ordinary least squares, and s < 0 means that the row is satisfied as "≥". With `slack_sign = true`, s is fixed at 0, and the row becomes an equality least-squares row on its violated side, which pulls the sum toward 1 but is traded off against the 50 model rows. Scaling the row by a large weight makes it nearly binding (sum ≈ 1), at the cost of a larger κ(`A`): a penalty approach, not a hard constraint.

### 4. Step 2: α, ρ, Residual and Status

```julia
using CLSP, Printf

# AP (TM) with inconsistent totals (row sums: 21, column sums: 22) and x ≥ 0

b        = [1.0, 10, 10,                                     # row sums
            1, 10, 11]                                       # column sums
local model
for alpha in (0.0, 0.5, 1.0)                                 # Lasso, Elastic Net, Ridge
    global model = clsp(problem = "ap", b = b, m = 3, p = 3,
                        bounds = (0, nothing), alpha = alpha)
    st    = model.status
    println("alpha = $alpha: step1 = $(st["step1"]), final = $(st["final"]), ",
            "solver = $(st["solver"]), bound_error ≤ tol_v: $(st["bound_error"] <= st["tol_v"])")
    @printf("  rho = %.4f, residual = %.4f\n", model.rho, model.residual)
    display(round.(model.x; digits = 4)); println()
end
println("anchor zhat0 (unbounded Step 1 estimate):")
display(round.(permutedims(reshape(model.zhat0[1:9], 3, 3)); digits = 4)); println()
```

Output:

```text
alpha = 0.0: step1 = converged, final = optimal, solver = CLARABEL, bound_error ≤ tol_v: true
  rho = 0.4082, residual = 0.4082
3×3 Matrix{Float64}:
 0.0     0.4851  0.6816
 0.4167  4.6741  5.0759
 0.4167  4.6741  5.0759

alpha = 0.5: step1 = converged, final = optimal, solver = CLARABEL, bound_error ≤ tol_v: true
  rho = 0.4082, residual = 0.4082
3×3 Matrix{Float64}:
 0.0     0.4167  0.75
 0.4167  4.7083  5.0417
 0.4167  4.7083  5.0417

alpha = 1.0: step1 = converged, final = optimal, solver = OSQP, bound_error ≤ tol_v: true
  rho = 0.4082, residual = 0.4082
3×3 Matrix{Float64}:
 0.0     0.4167  0.75
 0.4167  4.7083  5.0417
 0.4167  4.7083  5.0417

anchor zhat0 (unbounded Step 1 estimate):
3×3 Matrix{Float64}:
 -1.7222  1.2778  1.6111
  1.2778  4.2778  4.6111
  1.2778  4.2778  4.6111
```

The row sums (21) and the column sums (22) cannot both be met, so the smallest achievable residual under x ≥ 0 is ρ = 0.4082, which all three values of α attain (`residual` = `rho`); α only selects among the equally well-fitting non-negative solutions by their L1 and/or L2 distance to the unbounded anchor `zhat0`. The Lasso minimizer is not unique here; Clarabel returns the one shown, as in pyclsp and rclsp.

### 5. Diagnostics: `summary()`, `corr()`, `ttest()`

```julia
using CLSP, Random, Printf

# CMLS (RP) with three linear restrictions on beta, followed by diagnostics

rng      = Xoshiro(42)

# sample (dataset)
k        = 40                                                # number of observations
D        = [ones(k) randn(rng, k, 2)]                        # constant, regressors ~ N(0,1)
b_true   = [1.0, 0.7, 0.3]
y        = D * b_true .+ 0.5 .* randn(rng, k)

# model
C        = [0.0 1.0 1.0                                      # beta_2 + beta_3 = 1
            1.0 1.0 0.0                                      # beta_1 + beta_2 = 1.7
            1.0 1.0 1.0]                                     # beta_1 + beta_2 + beta_3 = 2
model    = clsp(problem = "cmls", C = C, M = D, b = [1.0; 1.7; 2.0; y], alpha = 1.0)

# results
println("beta hat:     ", round.(vec(model.x); digits = 4))
println("C * beta hat: ", round.(C * vec(model.x); digits = 4))

println("Correlogram:")
cr       = corr(model)                                       # one refit per C row
for kw in keys(cr)
    v = cr[kw]
    println(rpad("  $kw", 15), eltype(v) <: AbstractFloat ? round.(v; digits = 4) : v)
end
println("rows with RMSA_i ≥ 0.7: ", corr(model; threshold = 0.7).constraint)

display(summary(model))                                      # includes RMSA after corr()

for (label, kw) in [("bootstrap, NRMSE         ", (;)),
                    ("bootstrap, NRMSE_partial ", (partial = true,)),
                    ("simulation, NRMSE_partial", (partial = true, simulate = true)),
                    ("simulation (uniform)     ", (partial = true, simulate = true,
                                                   distribution = "uniform")),
                    ("simulation (Laplace)     ", (partial = true, simulate = true,
                                                   distribution = "laplace"))]
    res = ttest(model; sample_size = 50, seed = 42, kw...)
    @printf("%s: nrmse = %.4f, mean_null = %.4f, p_two_sided = %.4g\n",
            label, res.nrmse, res.mean_null, res.p_two_sided)
end
```

Output:

```text
beta hat:     [0.9988, 0.7115, 0.3967]
C * beta hat: [1.1082, 1.7103, 2.107]
Correlogram:
  constraint   [1, 2, 3]
  rmsa_i       [0.677, 0.677, 0.8165]
  rmsa_dkappaC [-2.6029, -2.6029, -4.0964]
  rmsa_dkappaB [-1.9109, -1.9874, -3.3501]
  rmsa_dkappaA [0.0002, -0.0172, 0.0035]
  rmsa_dnrmse  [-0.0003, 0.0031, 0.0064]
  rmsa_dzhat   [0.0023, 0.0003, 0.0044]
  rmsa_dz      [0.0023, 0.0003, 0.0044]
  rmsa_dx      [0.0023, 0.0003, 0.0044]
  rmsa         0.7265
  failures     0
rows with RMSA_i ≥ 0.7: [3]
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (α):           1.0000
  Bounds (x):                     none
  Slack sign (S ≥ 0):            false
  Column scaling:                false
  Fixed variables:                   0

Numerical Stability:
  kappaC:                       5.8284
  kappaB:                       5.2170
  kappaA:                       1.2260
  rank:                              3
  rmsa:                         0.7265
  i:              min=    0.6770  max=    0.8165  mean=    0.7235  sd=    0.0805
  dkappaC:        min=   -4.0964  max=   -2.6029  mean=   -3.1007  sd=    0.8622
  dkappaB:        min=   -3.3501  max=   -1.9109  mean=   -2.4161  sd=    0.8097
  dkappaA:        min=   -0.0172  max=    0.0035  mean=   -0.0045  sd=    0.0111
  dnrmse:         min=   -0.0003  max=    0.0064  mean=    0.0031  sd=    0.0034
  dzhat:          min=    0.0003  max=    0.0044  mean=    0.0024  sd=    0.0021
  dz:             min=    0.0003  max=    0.0044  mean=    0.0024  sd=    0.0021
  dx:             min=    0.0003  max=    0.0044  mean=    0.0024  sd=    0.0021

Goodness of Fit:
  r2_partial:                   0.7184
  nrmse:                        0.5211
  nrmse_partial:                0.5307
  z_lower:        min=    0.2301  max=    0.5794  mean=    0.4074  sd=    0.1747
  z_upper:        min=    0.5633  max=    1.4182  mean=    0.9973  sd=    0.4276
  x_lower:        min=    0.2301  max=    0.5794  mean=    0.4074  sd=    0.1747
  x_upper:        min=    0.5633  max=    1.4182  mean=    0.9973  sd=    0.4276
  y_lower:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN
  y_upper:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN

bootstrap, NRMSE         : nrmse = 0.5211, mean_null = 0.5171, p_two_sided = 0.5657
bootstrap, NRMSE_partial : nrmse = 0.5307, mean_null = 0.5390, p_two_sided = 0.174
simulation, NRMSE_partial: nrmse = 0.5307, mean_null = 0.9696, p_two_sided = 3.642e-28
simulation (uniform)     : nrmse = 0.5307, mean_null = 1.0083, p_two_sided = 2.438e-60
simulation (Laplace)     : nrmse = 0.5307, mean_null = 0.9809, p_two_sided = 2.355e-68
```

The constraint rows are least-squares rows, so the estimate does not satisfy the restrictions exactly (`C * beta hat`). `corr()` refits the model without each constraint row in turn, returns the correlogram with the total RMSA, and adds the RMSA block to `summary()`; `threshold = 0.7` limits the output to the rows with RMSA_i ≥ 0.7. The bootstrap t-tests have null means close to the observed values by construction; the simulated tests compare the observed NRMSE_partial with the one obtained when `b`_M is noise (by default, N(0, 1); `distribution = "uniform"`: U(−1, 1); `"laplace"`: the standard Laplace distribution).

### 6. Choosing α by Cross-Validation: `cv_alpha()`

```julia
using CLSP, Random, Logging, Statistics

# AP (TM) 4×4 with known totals and 8 noisy known cells, α chosen by cross-validation

rng      = Xoshiro(7)

# data: true X with empty cells, its row and column sums, and 8 known cells
m, p     = 4, 4                                              # dimensions of X
X_true   = 3 .* rand(rng, m, p)
X_true[rand(rng, m, p) .< 0.3] .= 0.0                        # empty cells
cells    = randperm(rng, m * p)[1:8]                         # known cells (row by row)
M        = [Float64(j == c) for c in cells, j in 1:m*p]      # selection rows
draw_b() = [vec(sum(X_true; dims = 2));                      # row sums
            vec(sum(X_true; dims = 1));                      # column sums
            vec(permutedims(X_true))[cells] .+               # noisy cells
            0.3 .* randn(rng, 8)]

# not informative: without bounds, Step 2 returns zhat for every α (no refits)
model    = clsp(problem = "ap", m = m, p = p, M = M, b = draw_b())
res      = with_logger(NullLogger()) do                      # "not informative"
    cv_alpha(model; folds = 4, seed = 7)
end
println("unbounded: ", res.informative, " - ", res.reason)

# x ≥ 0: a small Monte Carlo study, α chosen by 4-fold CV in each replication
selected, informative, err_cv, err_1 = Float64[], 0, Float64[], Float64[]
for rep in 1:20
    local model = clsp(problem = "ap", m = m, p = p, M = M, b = draw_b(),
                 bounds = (0, nothing))                      # α = 1 (default)
    local x_1   = copy(model.x)
    local res   = with_logger(NullLogger()) do
        cv_alpha(model; folds = 4, seed = rep, refit = true) # refit with best α
    end
    if res.informative && informative == 0                   # first informative
        println("x ≥ 0, replication $rep: ", res.reason)
        println("  alpha:        ", res.alpha)
        println("  cv_rmse_mean: ", round.(res.cv_rmse_mean; digits = 4))
        println("  best:         ", res.best)
    end
    global informative += res.informative
    push!(selected, model.alpha)
    push!(err_cv, sqrt(mean((model.x .- X_true) .^ 2)))
    push!(err_1,  sqrt(mean((x_1 .- X_true) .^ 2)))
end
println("informative replications: ", informative, " of 20")
println("selected α: ", join(["$a => $(count(==(a), selected))" for a in sort(unique(selected))], ", "))
println("RMSE of X hat: α by CV = ", round(mean(err_cv); digits = 4),
        ", α = 1 = ", round(mean(err_1); digits = 4))
```

Output:

```text
unbounded: false - no bounds or slack signs and a diagonal Z, Step 2 returns zhat for every α
x ≥ 0, replication 1: smallest mean RMSE
  alpha:        [0.0, 0.25, 0.5, 0.75, 1.0]
  cv_rmse_mean: [0.7705, 0.7705, 0.7705, 0.7705, 0.7713]
  best:         0.0
informative replications: 17 of 20
selected α: 0.0 => 6, 0.25 => 2, 0.5 => 2, 0.75 => 3, 1.0 => 7
RMSE of X hat: α by CV = 0.3204, α = 1 = 0.3193
```

Without bounds, `cv_alpha()` makes no refit: the second step returns zhat for every α, so the folds cannot distinguish them, and the result is marked as not informative with `best` = 1 (a warning, silenced here). With x ≥ 0, α can change the estimate, but only in the directions left free by the totals, the known cells and the bounds; here, the result is informative in 17 of 20 replications, but the mean RMSEs differ only slightly, and the α selected by cross-validation does not improve the estimate of X over the default α = 1 (mean RMSE 0.3204 vs. 0.3193). In a simulation, `informative` and `reason` should be recorded together with `best`, since a result that is not informative returns α = 1 by construction.

### 7. Subspace Restriction with `Z`

```julia
using CLSP, Random, Printf

# Linear regression with 4 regressors, the 4th coefficient excluded by a diagonal Z

rng      = Xoshiro(3)

# sample (dataset)
k        = 30                                                # number of observations
D        = [ones(k) randn(rng, k, 3)]                        # constant, regressors ~ N(0,1)
y        = D * [1.0, 0.5, -0.5, 0.0] .+ 0.2 .* randn(rng, k)

# model: M = D only (a general problem without C rows)
Z        = [1.0 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 0]            # Z_44 = 0 excludes x_4
model_I  = clsp(M = D, b = y)                                # Z = I (Moore-Penrose)
model_Z  = clsp(M = D, b = y, Z = Z)                         # Bott-Duffin
ols      = D[:, 1:3] \ y                                     # OLS without the 4th column

# results
for (label, model) in [("Z = I               ", model_I),
                       ("Z = diag(1, 1, 1, 0)", model_Z)]
    @printf("%s: x = %s, rank = %d, residual = %.4f, inverse = %s\n", label,
            round.(vec(model.x); digits = 4), model.rank, model.residual,
            summary(model)["inverse"])
end
println("OLS on columns 1-3  : x = ", round.(ols; digits = 4))
```

Output:

```text
Z = I               : x = [1.0189, 0.5542, -0.497, 0.0021], rank = 4, residual = 0.9892, inverse = Moore-Penrose
Z = diag(1, 1, 1, 0): x = [1.0195, 0.5543, -0.4966, 0.0], rank = 3, residual = 0.9892, inverse = Bott-Duffin
OLS on columns 1-3  : x = [1.0195, 0.5543, -0.4966]
```

A diagonal `Z` with `Z`_jj = 0 excludes component j of z from the estimation: x_4 is exactly 0, the effective rank drops from 4 to 3, and the other coefficients equal the ordinary least-squares estimate without the fourth column.

### 8. Residual-Sign Refinement (`r` > 1)

```julia
using CLSP, LinearAlgebra, Printf

# General problem: the constraint row x_1 + x_2 = 1 conflicts with the model rows x_1 = 1, x_2 = 2

C        = [1.0 1.0]                                         # x_1 + x_2 = 1
M        = Matrix(1.0I, 2, 2)                                # x_1 = 1, x_2 = 2
b        = [1.0, 1.0, 2.0]
for r in (1, 3, 10)
    model = clsp(C = C, M = M, b = b, r = r)
    @printf("r = %-2d: iterations = %d, x = %s, y_res = %s, C x = %.4f\n", r, model.r,
            round.(vec(model.x); digits = 4), round.(vec(model.y); digits = 4),
            (C * vec(model.x))[1])
    @printf("        nrmse = %.4f, nrmse_partial = %.4f, step1 = %s\n",
            model.nrmse, model.nrmse_partial, model.status["step1"])
end
```

Output:

```text
r = 1 : iterations = 1, x = [0.3333, 1.3333], y_res = Float64[], C x = 1.6667
        nrmse = 1.4142, nrmse_partial = 1.3333, step1 = converged
r = 3 : iterations = 3, x = [0.25, 0.75], y_res = [-0.75, -1.25], C x = 1.0000
        nrmse = 0.0000, nrmse_partial = 2.0616, step1 = converged
r = 10: iterations = 3, x = [0.25, 0.75], y_res = [-0.75, -1.25], C x = 1.0000
        nrmse = 0.0000, nrmse_partial = 2.0616, step1 = converged
```

With `r` = 1, all three rows are fitted in least squares, and the constraint row is not met (`C x` = 1.6667). With `r` > 1, the residual slacks `Q` absorb the misfit of the model rows: the constraint row is met exactly, `nrmse` of the augmented system is 0, and `nrmse_partial` of the model rows increases. The iteration stops after 3 iterations, when the NRMSE no longer changes, also for `r` = 10 (`model.r`).

### 9. Truncation of Small Singular Values: `rcond`

```julia
using CLSP, Printf

# General problem with two nearly collinear constraint rows (singular values ≈ 2 and 5e-7)

C        = [1.0 1.0
            1.0 1.0 + 1e-6]
b        = [2.0, 2.001]
for (label, rcond) in [("default", nothing),                 # cutoff sqrt(max(size(A))·eps)
                       ("1e-4   ", 1e-4)]                    # cutoff 1e-4·σ_max
    model = clsp(C = C, b = b, rcond = rcond)
    @printf("rcond = %s: rank = %d, sv_discarded = %s, x = %s\n", label, model.rank,
            model.sv_discarded, round.(vec(model.x); digits = 4))
    @printf("  rho = %.6f, residual = %.6f, kappaA = %.4g\n",
            model.rho, model.residual, model.kappaA)
end
```

Output:

```text
rcond = default: rank = 2, sv_discarded = Float64[], x = [-998.0, 1000.0]
  rho = 0.000000, residual = 0.000000, kappaA = 4e+06
rcond = 1e-4   : rank = 1, sv_discarded = [4.999998749253786e-7], x = [1.0002, 1.0003]
  rho = 0.000706, residual = 0.000706, kappaA = 4e+06
```

With the default cutoff, the small singular value 5·10⁻⁷ is kept, and the exact solution x = (−998, 1000) of the nearly singular system is returned (ρ = 0). With `rcond = 1e-4`, the singular value is discarded (`rank` = 1, `sv_discarded`), and x ≈ (1, 1) is the minimum-norm solution of the truncated system, with ρ = 0.000706 > 0. `kappaA` is computed from `A` itself and is not affected by `rcond`.

### 10. AP (TM) with Grouped Totals and a Zero Diagonal

```julia
using CLSP

# AP (TM) 4×4 with grouped totals: sums of row pairs (i = 2) and column pairs (j = 2)

b        = [10.0, 20,                                        # sums of rows 1-2 and 3-4
            12, 20]                                          # sums of columns 1-2 and 3-4
model    = clsp(problem = "ap", m = 4, p = 4, i = 2, j = 2, b = b)
println("C rows x columns: ", model.C_idx)
println("X hat (grouped totals, unbounded):")
display(round.(model.x; digits = 4)); println()

# AP (TM) 3×3 with x ≥ 0: a zero diagonal as soft model rows vs. exact zeros via bounds
b        = [10.0, 1, 1,                                      # row sums
            10, 1, 1]                                        # column sums
model_s  = clsp(problem = "ap", m = 3, p = 3, b = b, bounds = (0, nothing),
                zero_diagonal = true)                        # soft x_kk = 0
lohi     = [r == c ? (0, 0) : (0, nothing)                   # exact x_kk = 0
            for r in 1:3 for c in 1:3]
model_h  = clsp(problem = "ap", m = 3, p = 3, b = b, bounds = lohi)
for (label, model) in [("zero_diagonal = true", model_s),
                       ("bounds lo = hi = 0  ", model_h)]
    println(label, ":")
    display(round.(model.x; digits = 4)); println()
    println("  row sums: ", round.(vec(sum(model.x; dims = 2)); digits = 4),
            " column sums: ", round.(vec(sum(model.x; dims = 1)); digits = 4))
end
```

Output:

```text
C rows x columns: (4, 16)
X hat (grouped totals, unbounded):
4×4 Matrix{Float64}:
 0.8125  0.8125  1.8125  1.8125
 0.8125  0.8125  1.8125  1.8125
 2.0625  2.0625  3.0625  3.0625
 2.0625  2.0625  3.0625  3.0625

zero_diagonal = true:
3×3 Matrix{Float64}:
 3.2  2.6  2.6
 2.6  0.0  0.0
 2.6  0.0  0.0

  row sums: [8.4, 2.6, 2.6] column sums: [8.4, 2.6, 2.6]
bounds lo = hi = 0  :
3×3 Matrix{Float64}:
 0.0     3.6667  3.6667
 3.6667  0.0     0.0
 3.6667  0.0     0.0

  row sums: [7.3333, 3.6667, 3.6667] column sums: [7.3333, 3.6667, 3.6667]
```

With `i` = `j` = 2, `C` consists of two row-pair sums and two column-pair sums (4 rows for 16 cells); the inconsistent totals (30 vs. 32) are fitted in least squares. In the 3 × 3 problem, `zero_diagonal = true` adds the rows x_kk = 0 as model rows, which are traded off against the totals (x_11 = 3.2); exact zeros require bounds with lo = hi = 0 on the diagonal cells.

### 11. Reading the Results

```julia
using CLSP, Random, Printf

# CMLS (RP) with non-negative coefficients and a (soft) sum of 1, followed by the results

rng      = Xoshiro(11)

# sample (dataset)
k        = 25                                                # number of observations
D        = randn(rng, k, 3)                                  # regressors ~ N(0,1)
y        = D * [0.7, 0.4, -0.1] .+ 0.1 .* randn(rng, k)

# model
model    = clsp(problem = "cmls", C = ones(1, 3), M = D,
                b = [1.0; y], bounds = (0, nothing))

# results
println("x     : ", round.(vec(model.x); digits = 4))       # final estimate (x part of z)
println("zhat  : ", round.(model.zhat;   digits = 4))       # Step 1 (bounded)
println("zhat0 : ", round.(model.zhat0;  digits = 4))       # Step 1 (unbounded), the anchor
println("fixed : ", findall(model.fixed),                    # components of z at a bound
        " at pass ", model.fixed_at[model.fixed])
@printf("rho = %.4f, residual = %.4f, rank = %d of %d\n",
        model.rho, model.residual, model.rank, size(model.A, 2))
for key in ("step1", "rho", "final", "solver", "retry", "polish",
            "tol_v", "kkt_error", "bound_error", "eq_error")
    val  = model.status[key]
    println("  ", rpad(key, 12), " ", val isa AbstractFloat ? @sprintf("%.1e", val) : val)
end
```

Output:

```text
x     : [0.6482, 0.4283, 0.0]
zhat  : [0.6482, 0.4283, 0.0]
zhat0 : [0.6736, 0.4181, -0.1211]
fixed : [3] at pass [1]
rho = 0.7133, residual = 0.7133, rank = 3 of 3
  step1        converged
  rho          bvls
  final        optimal
  solver       OSQP
  retry        nothing
  polish       true
  tol_v        7.9e-05
  kkt_error    6.1e-15
  bound_error  0.0e+00
  eq_error     4.2e-16
```

| Field | Meaning |
|---|---|
| `x` | final estimate of the unknowns, the first n components of `z` (an `m` × `p` matrix for AP (TM) problems); the slacks are in `y` |
| `zhat` | Step 1 estimate; with `bounds` or `slack_sign`, a bounded least-squares minimizer on `A`_k (here equal to `x`: with full column rank, the bounded least-squares minimizer is unique, so Step 2 has no other solution to choose) |
| `zhat0` | unbounded Step 1 estimate `A`_k⁺`b`, the anchor of Step 2 (here, it violates the bound: −0.1211) |
| `fixed`, `fixed_at` | components of z in the final working set of Step 1 (fixed at a bound; a free component can also end at a bound) (a `Vector{Bool}`), and the pass at which they were fixed (0 = free) |
| `rho` | ‖`b` − w*‖₂, the smallest residual within the numerical range of `A` under the bounds (`nothing` if `final = false`) |
| `residual` | ‖`b` − `A`z‖₂ of the returned z with the original `A` (equal to `rho` unless singular values were discarded or Step 2 fell back to zhat) |
| `rank` | effective rank of `A`·`Z` (the rank of `A`_k), out of the number of columns of `A` |
| `status["step1"]` | *"converged"*, *"bvls fallback"* (the Clarabel fallback solved the bounded problem) or *"not converged: \<reason\>"* (the last feasible point was kept) |
| `status["rho"]` | source of w*: *"pinv"* (no bounds), *"bvls"* (bounds) or *"skipped"* (`final = false`) |
| `status["final"]` | status of Step 2 (*"optimal"* or *"optimal_inaccurate"*, i.e. JuMP's `OPTIMAL` or `ALMOST_OPTIMAL`; *"optimal"* for a feasible anchor), *"fallback: \<reason\>"* (z = zhat) or *"skipped"* |
| `status["solver"]`, `status["retry"]` | Step 2 solver actually used (*"OSQP"* or *"CLARABEL"*; *"none (anchor feasible)"* if the feasible anchor was returned without a solver, *"none (no equality rows)"* if the canonical system has no rows or no columns, so that the anchor clipped to the bounds is the exact minimizer), and the reason of a retry with Clarabel (`nothing` without a retry) |
| `status["polish"]` | whether the α = 1 solution was polished on its active set, i.e. is the exact Step 2 solution up to rounding (`false` if not applied or rejected, `nothing` if Step 2 is skipped) |
| `status["tol_v"]` | bound and solution-space tolerance sqrt(`tolerance`)·s_u of Step 2 (s_u: the scale of the unknowns, see [Step 2](#step-2-convex-correction)); `eq_error` is verified against tol_ve = sqrt(`tolerance`)·f instead, which is not stored |
| `status["kkt_error"]` | largest column-weighted KKT violation of zhat on `A`_k (at most tol_g on convergence; see Step 1) |
| `status["scale"]` | whether the columns were scaled (`scale = true`; `kkt_error` and `eq_error` are then computed in u = D⁻¹z) |
| `status["bound_error"]`, `status["eq_error"]` | largest bound violation of the returned z, and ‖`A`_k z − w*‖₂ |

Values at the level of rounding errors (`kkt_error`, `eq_error`) differ across platforms. A fit is usable as intended if `status["step1"]` is *"converged"* or *"bvls fallback"* and `status["final"]` does not start with *"fallback"*; this is the check applied to the refits of `corr()`, `ttest(model; simulate = true)` and `cv_alpha()`.

### 12. Column Scaling: `scale`

```julia
using CLSP, Printf

# General problem: one budget row whose columns differ in magnitude by a factor of 1000

C        = [1000.0 1.0]                                      # 1000·x_1 + x_2 = 1000
b        = [1000.0]                                          # (two goods priced 1000 and 1)
for scale in (false, true)
    model = clsp(C = C, b = b, scale = scale)
    x     = vec(model.x)
    @printf("scale = %-5s: x = %s, C_j·x_j = %s, residual = %.1e, status[\"scale\"] = %s\n",
            scale, round.(x; digits = 6), round.(vec(C) .* x; digits = 4),
            model.residual, model.status["scale"])
end

# with bounds: at most 300 units of good 2
for scale in (false, true)
    model = clsp(C = C, b = b, bounds = [(0, nothing), (0, 300)], scale = scale)
    x     = vec(model.x)
    @printf("scale = %-5s, 0 ≤ x_2 ≤ 300: x = %s, C_j·x_j = %s, final = %s\n",
            scale, round.(x; digits = 6), round.(vec(C) .* x; digits = 4),
            model.status["final"])
end
```

Output:

```text
scale = false: x = [0.999999, 0.001], C_j·x_j = [999.999, 0.001], residual = 1.1e-13, status["scale"] = false
scale = true : x = [0.5, 500.0], C_j·x_j = [500.0, 500.0], residual = 4.5e-13, status["scale"] = true
scale = false, 0 ≤ x_2 ≤ 300: x = [0.999999, 0.001], C_j·x_j = [999.999, 0.001], final = optimal
scale = true , 0 ≤ x_2 ≤ 300: x = [0.7, 300.0], C_j·x_j = [700.0, 300.0], final = optimal
```

Both estimates fit the row exactly; they differ in which of the many exact solutions is chosen. The minimum-norm solution uses almost only the column with the large coefficient, since a small x_1 already contributes a lot to the row. With `scale = true`, the columns of `A`·`Z` are equilibrated to unit norm and the minimum norm is taken in the scaled variables, so that the two goods contribute equally (500 each); the bounds are rescaled with the columns and enforced exactly (x_2 ≤ 300: 700 and 300). Scaling changes the estimate only where the problem leaves a choice, and it requires a diagonal (0/1) `Z`.

## User Reference

For comprehensive information on the estimator's capabilities, advanced configuration options, and implementation details, please refer to the docstrings (`?clsp`, `?solve!`, `?CLSPModel`, `?corr`, `?ttest`, `?cv_alpha`, `?summary`, `?canonize!`, `?CLSPError` in the Julia REPL), which contain complete descriptions of the functions, their keywords, expected input formats and output structures.

To ensure cross-platform reproducibility, all CLSP implementations use a modified condition number function based on singular values, with a relative cutoff equal to `cond_tolerance` times the largest singular value.

### Estimator: `clsp()` and `solve!()`

```julia
model = clsp(; problem = "", C = nothing, S = nothing, M = nothing, b = nothing,
             m = nothing, p = nothing, i = 1, j = 1, zero_diagonal = false, r = 1,
             Z = nothing, rcond = nothing, tolerance = nothing, iteration_limit = nothing,
             final = nothing, alpha = nothing, cond_tolerance = nothing, bounds = nothing,
             slack_sign = nothing, scale = nothing, solver = nothing, solver_options...)
solve!(model; kwargs...)
```

`clsp()` solves the Convex Least Squares Programming (CLSP) problem and returns a new [`CLSPModel`](#the-clspmodel); `solve!()` refits an existing model in place with the same keywords. The keywords correspond by name to those of `CLSP().solve()` in pyclsp and of `clsp()` in rclsp.

This function performs a two-step estimation:<br>
(1) a pseudoinverse-based solution using either the Moore–Penrose or Bott–Duffin inverse, optionally iterated for refinement and, if `bounds` or `slack_sign` are set, computed by bounded-variable least squares;<br>
(2) a convex-programming correction using Lasso, Ridge or Elastic Net regularization (if enabled).

Please note that the rows of `C` are least-squares rows (soft), like the rows of `M`: in an inconsistent system, the fit of the `C` rows is traded off against the fit of the `M` rows. Only `bounds` and the sign of the `S` slacks (`slack_sign`) are enforced exactly; a signed slack does not make its row a hard equality or inequality. A hard-constraint mode (`C`x + `S`y = `b`_C imposed exactly) is not implemented. See [How CLSP Works](#how-clsp-works) for the mathematical details.

**Keywords:**

`problem` : *String*, default = `""`<br>
    Structural template for matrix construction: *"ap"* or *"tm"* (allocation/tabular matrix problem), *"cmls"* or *"rp"* (constrained-model least squares, requires both `C` and `M`), anything else (general problem with user-defined `C` and/or `M`). The type is recognized by a substring of the lower-cased string.

`C`, `S`, `M` : *AbstractMatrix* or `nothing`<br>
    Blocks of the design matrix `A` = [`C` | `S`; `M` | `Q`]. For AP, `C` is constructed automatically and known values are specified in `M`; a supplied `C` with `m`·`p` columns is appended below the row and column sums. A scalar `C` or `M` is read as a 1 × 1 matrix.

`b` : *AbstractVector*<br>
    Right-hand side, one entry per row of `A` (for AP: the row sums, the column sums, the rows of a supplied `C`, and the rows of `M`; the zeros of `zero_diagonal` are appended automatically). Required for a new specification; in a refit, a new `b` replaces the stored one.

`m`, `p` : *Integer* or `nothing`<br>
    Dimensions of X ∈ ℝ^{m×p}, relevant for AP. `x` is the row-major vectorization of X and is returned as an `m` × `p` matrix. In other problems, they only set the shape of `x`: `m`·`p` (or `m` or `p` alone, a divisor) must match the number of columns of `C` and `M`, and both must be positive whole numbers (else a `CLSPError`).

`i`, `j` : *Integer*, default = *1*<br>
    Grouping sizes for row and column sum constraints in AP (each row-sum row covers `i` consecutive rows of X, each column-sum row covers `j` consecutive columns; `m` and `p` must be divisible by `i` and `j`).

`zero_diagonal` : *Bool*, default = `false`<br>
    If `true`, adds model rows x_kk = 0 for the diagonal of X in AP (least-squares rows, appended to `M` and `b`_M in this order; no row is merged or removed, so a known diagonal cell in `M` and its row x_kk = 0 are both fitted). For an exact zero, use `bounds` with lo = hi = 0 for these cells.

`r` : *Integer*, default = *1*<br>
    Number of refinement iterations for the pseudoinverse-based estimator (≥ 1; used only if `M` rows are present). When `r` > 1, the slack block `Q` is set to diag(−sign(e_M)), where e_M = `b`_M − `M`x is the model-row residual, whose entries with |e_i| ≤ `tolerance`·max(‖`b`‖₂, ‖`M`x‖₂) are treated as exact zeros (see [Residual-Sign Refinement](#residual-sign-refinement-r--1)).

`Z` : *AbstractMatrix* or `nothing`<br>
    A symmetric idempotent matrix (projector) defining the subspace for Bott–Duffin pseudoinversion, of size (n + s) × (n + s). If `nothing`, the identity matrix is used (Moore–Penrose). With `bounds`, `slack_sign` or `scale`, `Z` must be diagonal (0/1).

`rcond` : *Real*, *Bool* or `nothing`, default = `nothing`<br>
    Relative cutoff on the singular values of `A`·`Z` that defines `A`_k, used in the first step, for w* and ρ, and in the constraint of the second step. `false` (the initial value, used when `nothing`): sqrt(max(size(`A`))·eps); `true`: `tolerance`; a number: the given cutoff, finite and in [0, 1) (`NaN`, `Inf`, a negative value or a value ≥ 1, which would discard every singular value, throw a `CLSPError`).

`tolerance` : *Real* or `nothing`, default = `nothing` (sqrt(eps(Float64)))<br>
    Convergence tolerance for the NRMSE change between refinement iterations. It also scales the rounding threshold for e_M, the bound and KKT tolerances of the bounded first step, the tie threshold of `cv_alpha()`, and the bound tolerance of the second-step verification, tol_v = sqrt(`tolerance`)·s_u. It must be a finite positive number (else a `CLSPError`).

`iteration_limit` : *Integer* or `nothing`, default = `nothing` (*50*)<br>
    Limit of the refinement loop (`r` > 1), which stops as soon as the number of iterations exceeds `iteration_limit`; with `bounds` or `slack_sign`, also the maximum number of passes of the bounded first step (in each refinement iteration), after which the Clarabel fallback is used. A positive whole number; values above typemax(Int32) are stored as typemax(Int32), i.e. no practical limit.

`final` : *Bool* or `nothing`, default = `nothing` (`true`)<br>
    If `true`, the convex program of the second step is solved (see [Step 2](#step-2-convex-correction)): `z` minimizes a weighted L1/L2 norm around `zhat0` subject to `A`_k`z` = w* and to `bounds` and `slack_sign`; a feasible anchor is returned without a solver; the solution is verified with tol_v, and for α = 1 it is polished on its active set. On failure, `z` = `zhat` is returned with a warning.

`alpha` : *Real* or `nothing`, default = `nothing` (*1*)<br>
    Regularization parameter (weight) of the second step, a single value in [0, 1]: α = 0 Lasso (L1 norm), α = 1 Tikhonov regularization/Ridge (L2 norm), 0 < α < 1 Elastic Net, whose effect depends on the units of x (see [Limitations](#limitations)). A vector or tuple throws a `CLSPError` (the selection by NRMSE was removed, since all α attain the same residual; use `cv_alpha()`), as do `NaN`, `Inf`, non-numeric and out-of-range values. The endpoints are exact (no rounding to 0 or 1). `alpha` is not used if `final` is `false`.

`cond_tolerance` : *Real* or `nothing`, default = `nothing` (*1e-14*)<br>
    Singular-value cutoff for the custom condition number function.

`bounds` : `nothing`, *(lo, hi)*, *a sequence of pairs* or *an n × 2 matrix*, default = `nothing`<br>
    Bounds on the variables `x`, enforced in the first step by bounded-variable least squares on `A`_k (see [Bounds and Signed Slacks](#bounds-and-signed-slacks-bounded-variable-least-squares)) and imposed as constraints in the second step. One of: `nothing` (no bounds); `(lo, hi)` (the same bounds for all `x`); a vector of `(lo, hi)` pairs or a matrix with one row per variable (one pair per `x` variable, i.e. per column shared by `C` and `M`, or a single pair). `nothing` or ±`Inf` denotes an unbounded side, and `(nothing, nothing)` gives the same results as no bounds; lo ≤ hi is required and `NaN` is rejected. The bounds apply to x only (the slacks are restricted by `slack_sign`) and require a diagonal (0/1) `Z`. The coordinates excluded by `Z` (`Z`_jj = 0) are 0 in the first step, so their bounds must admit 0 (lo ≤ 0 ≤ hi), otherwise a `CLSPError` is thrown.

`slack_sign` : *Bool* or `nothing`, default = `nothing` (`false`)<br>
    If `true`, the slack variables of the `S` block must be ≥ 0, i.e. S_ii = +1 encodes ≤ and S_ii = −1 encodes ≥ (enforced in the same way as `bounds`, requiring a diagonal (0/1) `Z`). The constraint rows remain least-squares rows, fitted exactly on their feasible side and in least squares on their infeasible side (see Example 3). The residual slacks (`Q`) are never constrained.

`scale` : *Bool* or `nothing`, default = `nothing` (`false`)<br>
    If `true`, the columns of `A`·`Z` are equilibrated: both steps are solved for `A`·`Z`·D with D = diag(1/‖(`A`·`Z`)_j‖₂) (1 for zero columns) in the variables u = D⁻¹`z` (with the bounds divided accordingly), and `z` = D·u is returned. `rcond`, `rank` and `sv_discarded` then refer to the singular values of `A`·`Z`·D, and the minimum-norm selection (`zhat0`, Step 2 with α = 1) and the Step 2 norms are taken in u, i.e. in ‖D⁻¹`z`‖₂, so that the estimate of an underdetermined problem can differ from the unscaled one. Requires a diagonal (0/1) `Z`. The setting is stored and used by the diagnostic refits. See [Limitations](#limitations).

`solver` : *String* or `nothing`, default = `nothing`<br>
    The solver of the second step: *"OSQP"* or *"CLARABEL"* (case-insensitive); by default OSQP for α = 1 (with a Clarabel retry) and Clarabel for α < 1. A given solver disables the retry.

`solver_options...` : keywords<br>
    Attributes passed to the solver of the second step (e.g. `eps_abs`, `max_iter`, `tol_gap_abs`); OSQP is run with `eps_abs` = `eps_rel` = 1e-10, `max_iter` = 100000 and solution polishing unless given.

In `solve!()`, a keyword that is `nothing` keeps the stored setting, and without `C`, `M` and (`m`, `p`) the stored specification (`A_base`, i.e. `A` without `Q`) is reused, with a new `b` if given. The settings `final`, `rcond`, `tolerance`, `iteration_limit`, `Z`, `bounds`, `slack_sign` and `scale` and the fit specification (`problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal`, stored in `spec`) are kept in the model and reused by the refits of `corr()`, `ttest(model; simulate = true)` and `cv_alpha()`.

**Errors and warnings:**<br>
A `CLSPError` is thrown for malformed or inconsistent inputs (see [Errors](#errors-clsperror)), including complex, ragged, non-numeric or `missing` data, malformed `bounds` and options that are not a single `true`/`false`. A warning is issued if the bounded first step does not converge (cycle, `iteration_limit` or failed KKT verification; the Clarabel fallback is then used) or if the second step falls back to `zhat`.

### The `CLSPModel`

The model returned by `clsp()` is a mutable struct; its fields have the names of the attributes of the pyclsp class:

| Field | Content |
|---|---|
| `A`, `A_base` | design matrix [`C` `S` 0; `M` 0 `Q`], where `Q` is empty (`r` = 1) or diag(−sign(e_M)) (`r` > 1), and the same matrix without `Q`, from which every refit starts |
| `spec` | inputs of the fit specification (a `Dict{Symbol, Any}`): `problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal` |
| `C_idx`, `S_idx` | size (rows, columns) of the `C` block, and the column range (first, last) (1-based) of the `S` block in `A` (empty if last < first) |
| `b`, `Z` | right-hand side and projector |
| `rcond`, `tolerance`, `iteration_limit`, `final`, `alpha`, `bounds`, `slack_sign`, `scale` | settings of the fit (`bounds` as supplied) |
| `x_lb`, `x_ub` | normalized lower and upper bounds on `x` (−`Inf`/`Inf` if unbounded) |
| `zhat`, `zhat0` | first-step estimate and the unbounded first-step estimate `A`_k⁺`b` (for the final `Q` if `r` > 1), the anchor of the second step |
| `r`, `r_max` | number of refinement iterations performed and requested |
| `rank`, `sv_discarded` | effective rank of `A`·`Z` (of `A`·`Z`·D if `scale` is `true`) and the singular values at or below the cutoff (empty if none) |
| `fixed`, `fixed_at` | `Vector{Bool}` over `z` of the components in the final working set of the first step (fixed at a bound; a free component can also end at a bound), and the first-step pass at which each was fixed (0 = free) |
| `z`, `x`, `y` | final solution (equal to `zhat` if the second step is disabled or falls back), its variable part (`m` × `p` matrix or column vector) and its slack part (the `S` slacks followed by the residual slacks of `Q`) |
| `rho` | smallest residual norm ‖`b` − w*‖₂ within the numerical range of `A` under the bounds (`nothing` if `final = false`) |
| `residual` | ‖`b` − `A``z`‖₂ of the returned `z` with the original `A` |
| `status` | `Dict{String, Any}`: `"step1"`, `"rho"`, `"final"`, `"solver"`, `"retry"`, `"polish"`, `"tol_v"`, `"kkt_error"`, `"scale"`, `"bound_error"`, `"eq_error"` (see Example 11; `"solver"`, `"retry"`, `"polish"` and `"tol_v"` are `nothing` if the second step is skipped) |
| `kappaC`, `kappaB`, `kappaA` | spectral κ() of C_canon, of `A`·C_canon⁺ and of `A` |
| `nrmse`, `nrmse_partial`, `r2_partial` | NRMSE of the full system, NRMSE and R² of the `M` block (`NaN` without `M` rows) |
| `z_lower`, `z_upper`, `x_lower`, `x_upper`, `y_lower`, `y_upper` | heuristic condition-weighted sensitivity bands, `z` ∓ \|`z`\|·κ(`A`)·‖`b` − `A``z`‖₂ / ‖`b`‖₂; no statistical coverage is implied |
| `seed`, `rng` | random seed of the Monte Carlo and bootstrap diagnostics (*123456789*) and the generator (`Random.Xoshiro`) seeded with it |
| `rmsa`, `rmsa_i`, …, `rmsa_failures`, `nrmse_ttest`, `nrmse_ttest_key`, `nrmse_ttest_failures`, `cv_alpha_result` | results of the diagnostics, stored in the model by `corr()`, `ttest()` and `cv_alpha()` |

A model is displayed as `x`, `y` and the main statuses; `CLSPModel()` creates an empty model for `canonize!()` or `solve!()`.

### Correlogram: `corr()`

```julia
corr(model; reset = false, threshold = 0)
```

Computes the structural correlogram of the CLSP constraint part: a row-deletion sensitivity analysis on the canonical constraint matrix [`C` | `S`], denoted as *C_canon*, which evaluates the marginal effect of each constraint row on numerical stability, angular alignment, and estimator sensitivity. For each row i of C_canon, it computes the Root Mean Square Alignment RMSA_i with all other rows, the changes in the condition numbers κ(`C`), κ(`B`) and κ(`A`) when row i is deleted, and the changes in `nrmse` and in the norms of `zhat`, `z` and `x`. Each deletion is followed by a refit with the fitted settings (`final`, `alpha`, `r`, `rcond`, `Z`, `tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`), i.e. k refits for k constraint rows. Warnings of the individual refits are silenced; the refits whose first step did not converge or whose second step fell back to `zhat` are counted and reported by one summary warning with their count and reasons.

The values are stored in the model and recomputed if `reset` is `true` or after a new fit; `threshold`, if positive, limits the output to constraints with RMSA_i ≥ `threshold`; it must be a finite number (else a `CLSPError`).

**Returns** a named tuple: `constraint` (1-based indices), `rmsa_i`, `rmsa_dkappaC`, `rmsa_dkappaB`, `rmsa_dkappaA`, `rmsa_dnrmse`, `rmsa_dzhat`, `rmsa_dz`, `rmsa_dx` (per-row values), `rmsa` (total RMSA, also stored in `model.rmsa`) and `failures` (number of failed refits, also stored in `model.rmsa_failures`).

### t-Test: `ttest()`

```julia
ttest(model; reset = false, sample_size = 50, seed = nothing, distribution = nothing,
      partial = false, simulate = false)
```

Performs bootstrap or Monte Carlo t-tests on the NRMSE statistic: it either (a) resamples residuals via a nonparametric bootstrap to generate an empirical NRMSE sample, or (b) produces synthetic right-hand side vectors `b` from a given distribution and re-estimates the model with the fitted settings. It then runs a one-sample t-test of whether the mean of the resampled or simulated NRMSE values equals the observed NRMSE (see [Diagnostics](#diagnostics)).

`sample_size` is the size of the sample under H₀ (a whole number ≥ 2). `seed` overrides the stored seed (*123456789*) and resets the generator `model.rng`; without it, the generator continues its stream between calls (as in pyclsp). `distribution` is used only if `simulate` is `true`: one of *"normal"* (default), *"uniform"* (on [−1, 1]) and *"laplace"* (standard). With `partial = true`, the test is run on the partial NRMSE: during simulation, the C-block entries are preserved and the M-block entries are simulated; the bootstrap resamples the model-row residual e_M = `b`_M − `M`x. Without `M` rows, a warning is issued and the full NRMSE is used. The sample is stored in `model.nrmse_ttest` and reused unless `reset` is `true`, the model is refitted, or another combination of `sample_size`, `seed`, `distribution`, `partial` and `simulate` is requested.

**Returns** a named tuple: `p_one_left` (P(nrmse ≤ null mean)), `p_one_right` (P(nrmse ≥ null mean)), `p_two_sided`, `nrmse` (observed value), `mean_null`, `std_null` and `failures` (number of failed refits, 0 for the bootstrap). The p-values are `NaN` (with one warning) if the observed NRMSE or the null sample is not finite (sd(`b`) = 0, or sd(`b`_M) = 0 for `partial = true`; `mean_null` and `std_null` are then `NaN` for a non-finite null sample) or if the null sample has zero variance. A `CLSPError` is thrown for an invalid `sample_size` or `distribution`.

### Cross-Validation: `cv_alpha()`

```julia
cv_alpha(model; alphas = [0, 0.25, 0.5, 0.75, 1], folds = 5, seed = nothing, refit = false)
```

Selects α for the second step by K-fold cross-validation over the `M` rows (see [Choosing α by Cross-Validation](#choosing-α-by-cross-validation)). For each fold and each candidate α, the model is refitted without the held-out rows with the fitted settings (`final`, `r`, `rcond`, `Z`, `tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`), `b`_M of the held-out rows is predicted by `M`x, and the root mean squared prediction error (RMSE) is recorded (`length(alphas)`·`folds` refits). `alphas` is a flat sequence of values in [0, 1]. The candidates between 0 and 1 are comparable only for the units of the fitted data (see [Limitations](#limitations)). Every fold fit is checked, a failed one is retried once with Clarabel, and an α with a failed fold is invalid. `seed` is handled as in `ttest()`. If `refit` is `true` and the result is informative, the model is refitted in place with the best α.

**Returns** a named tuple (also stored in `model.cv_alpha_result`): `alpha` (candidates), `cv_rmse_mean` and `cv_rmse_sd` (mean and standard deviation of the RMSE over the folds for each α, `NaN` if no refit was made or α is invalid), `best` (α with the smallest mean RMSE among the valid α; 1 if the result is not informative; `NaN` if no α or α = 1 is invalid), `informative`, `reason`, `valid` (whether all folds of each α are valid), `failures` (vector of the failed fold fits, `(alpha, fold, reason)`, folds 1-based) and `fits` (vector of all fold fits, `(alpha, fold, solver, retry, valid)`). A `CLSPError` is thrown for a model that is not fitted, invalid `alphas` or invalid `folds`.

### `summary()` and `summarize()`

```julia
summary(model)
summarize(model)
display(summary(model))
```

`summary()` (or its alias `summarize()`) returns a `CLSPSummary`: the estimator configuration, numerical stability, and goodness of fit statistics, indexable by name (`s["nrmse"]`; `inverse` (*"Bott-Duffin"* or *"Moore-Penrose"*), `rcond`, `tolerance`, `iteration_limit`, `slack_sign`, `scale`, `r`, `r_max`, `rank`, `final`, `alpha`, `rho`, `residual`, `status`, `kappaC`, `kappaB`, `kappaA`, `r2_partial`, `nrmse`, `nrmse_partial`, the RMSA block after `corr()`, the bands reduced to min, max, mean and sd, `seed`, `x_bounds` (*"none"*, *"[lo, hi]"* or the ranges of the lower and upper bounds) and `n_fixed` (number of components of z fixed at a bound in the first step)). Its display shows the tables of Examples 1 and 5, including *Bounds (x)*, *Slack sign (S ≥ 0)*, *Column scaling*, *Fixed variables* and `rank`, and *Step 2 retry* if the fit retried Step 2 with Clarabel.

### Canonical Form: `canonize!()`

```julia
canonize!(model, problem = ""; C = nothing, S = nothing, M = nothing, Q = nothing,
          b = nothing, m = nothing, p = nothing, i = 1, j = 1, zero_diagonal = false)
```

Constructs the canonical design matrix `A` = [`C` | `S`; `M` | `Q`], `b`, `C_idx`, `S_idx`, `A_base` and `spec` of a `CLSPModel`; it is called by `clsp()` and `solve!()` and is exported for advanced use (e.g. a user-supplied `Q`).

### Errors: `CLSPError`

Invalid inputs throw a `CLSPError` (fields `message` and `code`; `as_dict(e)` returns them as a `Dict`), the counterpart of pyclsp's *CLSPError* and rclsp's `clspError`, which can be caught selectively with `try … catch e; e isa CLSPError || rethrow(); … end`. A numerical step that does not reach its target issues a warning (see [Warnings and Troubleshooting](#warnings-and-troubleshooting)).

## Warnings and Troubleshooting

CLSP.jl reports problems in two ways. Invalid inputs throw a `CLSPError`. A numerical step that does not reach its target issues a warning (an `@warn` log record), and the result is still returned: the fallback is recorded in `model.status` (see Example 11), which is the reliable way to check a fit programmatically. `with_logger(NullLogger()) do … end` (from `Logging`) silences the warnings, and a custom logger can turn them into errors. `corr()`, `ttest(simulate = true)` and `cv_alpha()` silence the warnings of their individual refits and issue one summary warning instead.

### Warnings of `clsp()` and `solve!()`

| Warning | Meaning | What to do |
|---|---|---|
| Bounded least-squares active set did not converge (*reason*); using Clarabel BVLS | The active-set method of the bounded Step 1 cycled (*cycle*), reached `iteration_limit` passes (*iteration_limit*), or its solution failed the KKT verification (*KKT error … > tol_g = …*). The Clarabel fallback solved the same problem, and its solution passed the same verification; `status["step1"]` = *"bvls fallback"*. | Usually nothing: the result is a verified bounded least-squares solution. If it occurs often, check the scaling of the columns (`scale = true`, see [Limitations](#limitations)) or, for *iteration_limit*, increase `iteration_limit`. |
| Bounded least-squares active set did not converge (*reason*; Clarabel BVLS: *error*); the last feasible estimate is kept | Both methods failed. zhat is the last feasible point of the active-set method: it satisfies the bounds but is not a verified minimizer; `status["step1"]` = *"not converged: \<reason\>"*, and `status["kkt_error"]` gives its KKT violation. Step 2 is still run, but its target w* is then not the bounded least-squares fit. | Do not use the estimate as a least-squares solution. Equilibrate the columns with `scale = true` (or rescale the columns of `C`, `S` and `M` and the bounds yourself), or discard near-null directions with a larger `rcond` (Example 9). |
| Step 2 failed (*reason*); falling back to zhat | Step 2 was not accepted: the solver threw an error, returned a status other than *"optimal"* or *"optimal_inaccurate"* (*status …*), or its solution failed the verification (*verification failed: ‖A_k·z - w\*‖₂ = …, bound violation = …, tol_v = …*; *final verification failed: …* for the check of the returned z); with the default solver for α = 1 (OSQP), this happens only after a retry with Clarabel. z = zhat, `status["final"]` = *"fallback: \<reason\>"*, and `residual` is that of zhat. | The Step 1 estimate remains a (bounded) least-squares solution; only the selection by α is lost. Try `scale = true`, the other solver (`clsp(...; solver = "CLARABEL")` or `"OSQP"`) or solver options passed as keywords. Without active bounds or signed slacks and with a diagonal `Z`, Step 2 does not change zhat, and `final = false` skips it. |

A JuMP termination status `ALMOST_OPTIMAL` (*"optimal_inaccurate"*) is accepted only if the solution passes the verification (`status["final"]` = *"optimal_inaccurate"*), and any other inaccurate status leads to the retry with Clarabel (default OSQP, α = 1) or to the fallback above. With sd(`b`) = 0, `clsp()` issues no warning: NRMSE is `Inf`, R² is `NaN`, and for `r` > 1 the iteration stops after the second iteration.

### Warnings of the Diagnostics

| Warning | Meaning | What to do |
|---|---|---|
| corr(): *N* of *k* refits failed (*reasons*) | *N* of the *k* row-deletion refits had a Step 1 that did not converge (*step1: …*) or a Step 2 fallback (*final: …*); counted in `model.rmsa_failures`. Their values are still included in the correlogram. | Interpret the affected rows with care; the causes are those of the `clsp()` warnings above. |
| ttest(): *N* of *S* refits failed (*reasons*) | The same for the refits of `ttest(model; simulate = true)`; counted in `failures` of the result. Their NRMSE values are still included in the null sample. | As above. |
| No M-block present in A; falling back to full NRMSE t-test. | `partial = true` for a model without model rows. | Use `partial = false`. |
| The NRMSE is not finite (sd(b) = 0); p-values are undefined (nan). | The observed NRMSE or a value of the null sample is `Inf`, i.e. sd(`b`) = 0 (sd(`b`_M) = 0 for `partial = true`); the p-values are `NaN`, and so are `mean_null` and `std_null` if the null sample is not finite. | Expected for a constant right-hand side; use `residual` instead of the normalized statistics. |
| The null NRMSE sample has zero variance; p-values are undefined (nan). | All values of the (finite) null sample are equal, e.g. for an exact fit, so no t-statistic exists. | Check the model; no test is possible. |
| cv_alpha(): α = [*…*] invalid, *N* failed fold fits (*reasons*) | Fold fits that failed also after the retry with Clarabel; these α are excluded from the selection (`valid`, `failures`). | Inspect `failures`; the causes are those of the `clsp()` warnings above. |
| cv_alpha() is not informative (*reason*); best = *…* | *reason* is one of *no M rows*, *fewer M rows (l) than folds (K)*, *final is False, α is not used* (the wording of pyclsp), *no bounds or slack signs and a diagonal Z, Step 2 returns zhat for every α* (no refits are made in these four cases), *no valid α*, *one valid α*, or *all α give the same predictions*. `best` is 1.0 (`NaN` if no α or α = 1 itself is invalid) and `informative` is `false`. | Expected when α cannot change the estimate: keep α = 1. Otherwise, reduce `folds` or inspect `failures`. |

### Errors (`CLSPError`)

| Message | Cause and remedy |
|---|---|
| Right-hand side vector b must be provided. | `b` is missing in a fit with new `C`, `M` or (`m`, `p`). |
| At least one of C, M, m, or p must be provided. / At least one of C or M must be provided. | No specification is given and none is stored (a first fit needs `C` and/or `M`, or `m` and `p` for AP (TM)). |
| Both m and p must be specified. | An AP (TM) problem without `m` or `p`; note that any `problem` string containing *"ap"* or *"tm"* selects AP (TM). |
| m = … must be divisible by i = …. / p = … must be divisible by j = …. | Group sizes that do not divide the dimensions of X. |
| m must be a positive whole number. (likewise `p`, `i`, `j`) | A dimension or group size that is not a finite, positive whole number (e.g. `m = 2.9`, `0`, `NaN`, `true`); whole floats such as `2.0` are accepted. |
| C must have … columns. | A `C` supplied to an AP (TM) problem must have `m`·`p` columns. |
| Both C and M must be provided. | A CMLS (RP) problem requires both blocks. |
| C and S must have the same number of rows: …. / C and M must have the same number of columns: …. | Non-conformable blocks. |
| M and Q must have the same number of rows: …. | A `Q` passed to `canonize!()` whose rows do not match those of `M` (also a `Q` without `M`, which has 0 rows). |
| m = … and p = … do not match the … columns of C and M (x is m × p). | In a general problem, `m`·`p` (or `m` or `p` alone, a divisor) must equal the number of columns. |
| The matrix A and vector b must have the same number of rows: …. | `b` must have one entry per row of `A`: the constraint rows (for AP (TM), the totals and then the rows of a supplied `C`), then the model rows (the zeros of `zero_diagonal` are appended automatically). Checked by `canonize!()` itself, so also if it is called directly. |
| b must have … rows (C and M; the … zero-diagonal rows are appended), got …. | With `zero_diagonal`, `b` holds the rows of `C` and `M` only, and the zeros are appended; a surplus entry was dropped without notice. |
| C, S, M, Q and b must be finite (no NaN or inf). | Non-finite entries in the blocks or in `b`, checked by `canonize!()` (also if called directly); `clsp()` checks `Z` and a new `b` for a stored `A` with the message below. |
| C must not contain masked (missing) values. (likewise `S`, `M`, `Q`, `b`, `Z`) | An array with `missing` entries (the counterpart of pyclsp's masked arrays). |
| C must be real, not complex. (likewise `S`, `M`, `Q`, `b`, `Z`) | A complex array, which would lose its imaginary part. |
| C must be a numeric array (not ragged) of finite floating-point values. / C must be a 2-D array. (likewise `S`, `M`, `b`, `Z`; a vector for `b`) | Inputs are converted to `Matrix{Float64}` (`Vector{Float64}` for `b`); a scalar `C` or `M` is read as a 1 × 1 matrix, a scalar `b` as a vector of length 1, and a `Bool` array as 0/1. Non-numeric (e.g. strings), ragged or higher-dimensional inputs, and vectors as `C`, `S`, `M` or `Z` (a row or a column?) are rejected. |
| solver must be nothing or the name of a solver (a string). | A `solver` that is not one string; the case does not matter (*"clarabel"*), and a name other than *"OSQP"* and *"CLARABEL"* leads to the fallback to zhat with a warning. |
| problem must be a string. | A `problem` that is not a string. |
| Number of refinement iterations r must be ≥ 1. | An `r` that is not a finite whole number ≥ 1 (e.g. `0`, `1.5`, `"a"`). |
| iteration_limit must be a positive whole number. | An `iteration_limit` that is not a finite whole number ≥ 1; values above typemax(Int32) are stored as typemax(Int32), i.e. no practical limit (as in rclsp). |
| corr() requires a fitted model. / ttest() requires a fitted model. | A diagnostic called on a model that was not fitted (for `cv_alpha()`, see below). |
| Matrix Z must be symmetric, idempotent and match the number of columns in A: …. | `Z` acts on all columns of `A` (x and the slacks of `S`), so it is (n + s) × (n + s). The message gives the expected and the actual shape, or says that a `Z` of the right shape is not symmetric and idempotent (within `tolerance`). |
| bounds must be nothing, a (lo, hi) pair, or a sequence of … (or 1) (lo, hi) pairs with lo ≤ hi. | Malformed `bounds`, `NaN`, or lo > hi. |
| bounds require a diagonal (0/1) Z. / scale requires a diagonal (0/1) Z. | `bounds`, `slack_sign = true` or `scale = true` combined with a non-diagonal `Z`. |
| bounds conflict with Z: a coordinate excluded by Z (Z_jj = 0) is 0, but its bounds exclude 0. | A coordinate excluded by `Z` must admit 0. |
| alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0 — use cv_alpha(). / alpha must be a single value in [0, 1], got …. | A vector or tuple of α, or a non-numeric, non-finite or out-of-range α (the message refers to pyclsp 5.0.0). |
| C, S, M, b and Z must be finite (no NaN or inf). | Non-finite entries in the inputs; they are rejected before the SVD. |
| rcond must be nothing, true, false or a finite number in [0, 1). / tolerance must be a finite positive number. | An invalid cutoff (e.g. `NaN`, which would discard every singular value) or tolerance. |
| seed must be nothing or an integer in [0, …], got …. | A `seed` of the diagnostics outside [0, typemax(Int)]. |
| Pseudoinverse estimate zhat failed: SVD did not converge. | The SVD of `A`·`Z` failed (rare for finite inputs). |
| Pseudoinverse estimate zhat failed. | The Step 1 estimate is not finite (e.g. by overflow for extremely large entries). |
| sample_size must be an integer ≥ 2, got …. / Unsupported distribution: …. | Invalid arguments of `ttest()`. |
| cv_alpha() requires a fitted model. / alphas must be a sequence of values in [0, 1], got …. / folds must be an integer ≥ 2, got …. | Invalid use or arguments of `cv_alpha()`. |
| threshold must be a finite number. | A `threshold` of `corr()` that is not a finite real number. |

## Limitations

- **Soft constraint rows.** The rows of `C` are least-squares rows like those of `M`: in an inconsistent system, they are traded off against the model rows and are not met exactly (Examples 1, 5 and 10). A hard-constraint mode is not implemented. Exact restrictions are available only as `bounds` on x (box and sign restrictions, lo = hi to fix a value, Examples 2 and 10). A large row weight approximates a linear restriction at the cost of a larger κ(`A`) (Example 3), and `r` > 1 meets the constraint rows exactly only under the conditions stated in [Residual-Sign Refinement](#residual-sign-refinement-r--1), by changing the estimator (Example 8).
- **Signed slacks are not hard inequalities.** `slack_sign = true` restricts the sign of the slacks of `S`, so that an inequality row is free on its feasible side; on its infeasible side, it remains a least-squares row (Example 3).
- **Step 2 needs active bounds.** Without active `bounds` or `slack_sign` and with a diagonal `Z` (in particular `Z` = I), Step 2 returns zhat for every α (the feasible anchor, without a solver), for consistent and inconsistent systems alike; α and `cv_alpha()` then have no effect (Example 6).
- **Numerical range.** All steps use `A`_k, so ρ, `rank` and the estimate depend on the cutoff `rcond`: a discarded singular value is treated as exactly zero, even if the full system has an exact solution, and ρ is the smallest residual only within the numerical range of `A` (Example 9). `kappaA` and the sensitivity bands are computed from `A` itself. The default cutoff sqrt(max(size(`A`))·eps) grows with the number of rows, so duplicating rows can discard a direction near the cutoff: `C` = diag(1, 2.5·10⁻⁸) with `b` = (1, 1) gives x = (1, 4·10⁷), but the same rows stacked twice give (1, 0). Pass a numeric `rcond` to compare fits of different sizes on the same numerical range.
- **Ill-conditioning is reported, not removed.** A singular value above the cutoff is kept, and the estimate inherits its sensitivity: for `M` = diag(1, 10⁻⁶), changing b₂ from 10⁻⁶ to 2·10⁻⁶ changes x₂ from 1 to 2. `rcond = 1e-5` discards that direction (x₂ = 0 in both cases) at the cost of a larger residual. Step 2 selects among solutions with the same fit and does not regularize this sensitivity away; `kappaA` and the sensitivity bands show it.
- **Which minimizer.** With bounds, Step 1 returns a bounded least-squares minimizer on `A`_k: its fitted vector is unique, but zhat itself is unique only if the free columns have full column rank. The minimum-norm (bounded) least-squares solution is obtained only by Step 2 with α = 1 and `Z` = I (exact up to rounding if `status["polish"]` is `true` or the anchor is feasible, otherwise within the solver accuracy); other α select by the L1/L2 distance to the unbounded anchor zhat0, not by the norm of z. For α = 0, the Lasso minimizer need not be unique, and the one returned depends on the solver (Clarabel by default in CLSP.jl, CLARABEL in pyclsp).
- **Units and `r` > 1.** Multiplying `C`, `S`, `M` and `b` by a common factor leaves the estimate unchanged for `r` = 1 without `scale`, and with `scale = true` for α = 0 and α = 1 (tested for factors from 10⁻¹² to 10⁴, and without `scale` up to 10⁹; before the bound tolerance of Step 1 and the rows of Step 2 followed the scale of `A`, a factor of 10⁹ changed the Step 1 estimate and one of 10⁶ the Step 2 estimate), since the tolerances follow the scale of the problem. With `scale = true` and 0 < α < 1, it does not, by the definition of the Elastic Net: the scaled displacement u − u_a changes with the factor s, the L1 term by s and the squared L2 term by s², so that their relative weight depends on the units (with `C` = [[3, 2, 2, −2], [−3, 3, −3, 2]], `b` = (2, −1), 0 ≤ x ≤ 2 and α = 0.5, multiplying `C` and `b` by 0.01 moves x₁ from 0.3195 to 0.3956). For `r` > 1 and `scale = false`, it does not: the refinement block `Q` = diag(−sign(e_M)) has entries ±1 in any units, so the minimum-norm trade-off between x and the `Q` slacks depends on the units of `M` and `b` (for `C`, `M`, `b` multiplied by 10⁻⁹, x can change by the order of x itself). With `scale = true`, the columns of `Q` are equilibrated like the others, and the estimate does not depend on a common factor.
- **Units of x and 0 < α < 1.** The Elastic Net weighs the L1 distance ‖z − zhat0‖₁, which grows with the units of x, against the squared L2 distance ‖z − zhat0‖₂², which grows with their square, so that a given α in (0, 1) acts differently in different units of x (e.g. a table in thousands instead of units of a currency): in large units, every α > 0 acts nearly like Ridge, in small units every α < 1 nearly like Lasso. α = 0 and α = 1 select the same solution in any units. With `C` = [[3, 2, 2, −2], [−3, 3, −3, 2]], `b` = (2, −1), 0 ≤ x ≤ 2 and α = 0.5, x₁ = 0.3956 equals the Lasso estimate, but with `b` and the bounds multiplied by 100 (x in a unit 100 times smaller), x₁/100 = 0.3502, close to the Ridge estimate 0.3492. The candidates between 0 and 1 of `cv_alpha()` are therefore comparable only within fixed units: for a 4 × 4 AP problem with x ≥ 0 and eight noisy known cells, the mean RMSE of α = 0.25 (relative to the units) was 0.7648 with the totals and cells in thousandths and in units, but 0.7492, nearly that of α = 1 (0.7491), in thousands. Fix the units of the data before choosing α, or use α = 0 or α = 1.
- **Scaling.** The tolerances are relative (to max|`b`| / max|`A`·`Z`|, ‖`A`_kᵀ`b`‖_∞, ‖`b`‖₂, the scale s_u of the unknowns and σ_max), but by default the columns are not scaled, and columns of very different magnitude are hard for both steps: the bounded Step 1 may then fall back or not converge, and Step 2 may fall back to zhat. With `scale = true` (or with columns rescaled to unit norm before the fit), such failures are rare. The fallbacks keep a feasible Step 1 estimate and are reported (see [Warnings and Troubleshooting](#warnings-and-troubleshooting)). If no singular values are discarded, scaling does not change the (bounded) least-squares fit, but it changes the minimum-norm selection of underdetermined problems, which is then made in the scaled variables (see `scale` in [`clsp()`](#estimator-clsp-and-solve)).
- **Heuristic diagnostics.** The t-tests compare the observed NRMSE with the mean of a resampled or simulated null sample (for the bootstrap, close to the observed value by construction); the sensitivity bands are condition-weighted heuristics without statistical coverage; the RMSA and the correlogram describe the geometry of the constraint rows and the effect of deleting them, not statistical significance. The diagnostic refits that failed are counted but still included (see [Diagnostics](#diagnostics)).
- **Cross-validation assumptions.** `cv_alpha()` holds out random model rows and never constraint rows: this assumes that random row splits suit the application (blocked or forward folds for time-dependent data are not provided), and constraint rows computed from the observed `b`_M leak the held-out outcomes. Small differences between the candidates need not translate into a better estimate (Example 6).
- **Dense linear algebra and problem size.** All matrices are dense Julia matrices (`Matrix{Float64}`), including the projector `Z` of size (n + s) × (n + s), which is stored also when it is the identity. Every fit computes an SVD of `A`·`Z` (in every refinement iteration), checks the idempotency of `Z` by the dense product `Z`·`Z`, and builds a new JuMP model for every Step 2 solve, so time and memory grow quickly with the number of unknowns; `corr()` (k refits), `ttest(simulate = true)` (`sample_size` refits) and `cv_alpha()` (`length(alphas)`·`folds` refits) multiply the cost.

## Julia-Specific Differences

CLSP.jl 1.0.0 is a port of rclsp 3.0.0 and, like rclsp, follows pyclsp 5.0.0 in its algorithm, defaults, statuses, warnings and errors (with the messages of pyclsp). The differences from pyclsp (and, where noted, from rclsp) are:

- **Solvers.** Step 2 is a JuMP program solved by OSQP (α = 1, with a Clarabel retry) or Clarabel (α < 1); the L1 norm is linearized (|d| ≤ t), as CVXPY does. scipy's BVLS fallback of Step 1 is replaced by a bounded least-squares fallback solved by Clarabel (tolerances 10⁻¹², as in rclsp), and the linear program of the α = 1 polish is solved by HiGHS. The Elastic Net solutions (0 < α < 1) agree with pyclsp to the accuracy of Clarabel (about 10⁻⁷), the others to rounding.
- **Interface.** `clsp()` returns a new model and `solve!()` refits it in place (pyclsp's `solve()` on an existing object); the diagnostics store their results in the model, as in pyclsp. Solver attributes are passed as keywords (`solver_options...`). `summary()` extends `Base.summary` and returns a `CLSPSummary`; `summarize()` is an alias.
- **Random numbers.** The bootstrap, the simulations and the folds use `Random.Xoshiro` seeded with the stored seed (123456789) or the given one, so that the samples and folds differ from those of pyclsp and rclsp; the generator continues its stream between calls unless a seed is given (as in pyclsp).
- **Indexing and types.** Indices are 1-based (`C_idx`, `S_idx`, `constraint`, the folds), `fixed` is a `Vector{Bool}`, `nothing` and `NaN` replace *None* and *nan*, and `bounds` use `nothing` or ±Inf for an unbounded side (`NaN` is an error); the results of the diagnostics are named tuples.
- **Errors and warnings.** Errors are thrown as `CLSPError` with the messages of pyclsp; warnings are `@warn` log records (see [Warnings and Troubleshooting](#warnings-and-troubleshooting)). Seeds must lie in [0, typemax(Int)]; larger values of `r` mean "until convergence", as in pyclsp; `iteration_limit` is capped at typemax(Int32), as in rclsp.

`test/runtests.jl` (157 tests, `Pkg.test("CLSP")`) checks the estimator against 15 reference fits of pyclsp 5.0.0 (general, AP and CMLS problems with α ∈ {0, 0.5, 1}, bounds, signed slacks, scaling, refinement, grouped totals, a zero diagonal and a Z mask), the correlogram against pyclsp, and the regressions of the release check (equal bounds on a rank-deficient table, a masked column, a genuine small singular value of the free set, also under large fixed offsets, a single bounded variable, huge integer options). On 300 random problems of these kinds, CLSP.jl and pyclsp 5.0.0 gave the same statuses in all cases, z within 10⁻⁷ for α ∈ {0, 1} (largest difference 1.8·10⁻¹³ for the Lasso) and within 2·10⁻⁷ for the Elastic Net, and the same residual (within 5·10⁻⁹); 20 correlograms agreed within 5·10⁻¹⁵.

```julia
using Pkg; Pkg.test("CLSP")
```

## What's New in 1.0.1

Version 1.0.1 fixes the defects found in an external review (as pyclsp and pytmpinv 5.0.1); the full list of changes is in [CHANGELOG.md](CHANGELOG.md).

- A failed `solve!()` on an existing model (e.g. with an invalid `Z`) restores every attribute; before, the model kept the new `b` with the old estimate, status and residual. Found in an external review.
- The bound tolerance of the bounded first step no longer has a floor of 1: it is `tolerance`·max|`b`| / max|`A`·`Z`| in the units of z (`tolerance` if `b` = 0) instead of `tolerance`·max(1, max|`b`| / max|`A`·`Z`|), which was absolute for data in small units (e.g. a table in units of 10⁻⁹), so that the bounded first step no longer depends on the units of the data (at α = 1, nor does the estimate; for 0 < α < 1, the elastic-net estimate of Step 2 depends on the units, since its L1 and L2 terms scale differently). Found in an external review.
- With `zero_diagonal = true`, a `b` with more entries than the rows of `C` and `M` raises an error ("b must have … rows (C and M; the … zero-diagonal rows are appended), got ….") instead of dropping the surplus entries without notice. Found in an external review.
- `corr()` refits with the `cond_tolerance` of the fit (new attribute `cond_tolerance`) instead of the default, so that the condition numbers of the deletion fits use the cutoff of the baseline. Found in an external review.
- The error for an invalid `Z` says whether its shape is wrong or a `Z` of the right shape is not symmetric and idempotent (within `tolerance`).
- The check that `Z` is symmetric and idempotent is absolute, within `tolerance` (the entries of a projector are at most 1 in absolute value): a relative term of 10⁻⁵ (as in numpy's `allclose`) accepted e.g. `Z` = 0.999995 with `tolerance` = 10⁻¹², whose fit was *'optimal'* with ρ = 0 and a residual of 5·10⁻⁶. Found in an external review.
- Documentation: the cutoff of the Gram-matrix route is squared on the eigenvalues; `fixed` is the final working set of the first step (a free variable can also end at a bound); the t-test p-values are descriptive (the denominator is the Monte Carlo standard error).

## What's New in 1.0.0

Version 1.0.0 is the first release: a Julia port of rclsp 3.0.0 (the methodology of pyclsp 5.0.0); the full list is in [CHANGELOG.md](CHANGELOG.md).

- `clsp()` and `solve!()`: the two-step CLSP estimator with the canonical form `A` = [`C` | `S`; `M` | `Q`] (AP (TM), CMLS (RP) and general problems), the iterated (`r` > 1), bounded (`bounds`, `slack_sign`) and scaled (`scale`) first step on `A`_k (bounded-variable least squares verified by the KKT conditions, with a Clarabel fallback), and the verified second step (Lasso, Ridge, Elastic Net) by OSQP or Clarabel through JuMP, with the Clarabel retry, the α = 1 polish (HiGHS) and the fallback to zhat.
- `CLSPModel` with the attributes of pyclsp (`zhat`, `zhat0`, `rank`, `sv_discarded`, `fixed`, `fixed_at`, `rho`, `residual`, `status`, the condition numbers, the goodness of fit and the sensitivity bands).
- `corr()`, `ttest()` and `cv_alpha()`, the diagnostics of pyclsp, and `summary()`/`summarize()` with the tables of pyclsp.
- `CLSPError` with the messages of pyclsp.
- Test suite `test/runtests.jl` (157 tests), run by `Pkg.test`.

## Citing

If you use CLSP in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`pkgversion(CLSP)`):

CLSP.jl, version 1.0.1: A Modular Two-Step Convex Optimization Estimator for Ill-Posed Problems [Julia package]. [https://github.com/econcz/CLSP.jl](https://github.com/econcz/CLSP.jl)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@manual{clspjl,
  title   = {{CLSP.jl}: A Modular Two-Step Convex Optimization Estimator for
             Ill-Posed Problems},
  note    = {Julia package version 1.0.1},
  url     = {https://github.com/econcz/CLSP.jl}
}
```

## Acknowledgements

The preparation of versions 1.0.0 and 1.0.1 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License
MIT License — see the [LICENSE](LICENSE) file.
