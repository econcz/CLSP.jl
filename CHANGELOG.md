# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [1.0.1] – 2026-12-02

Version 1.0.1 fixes the defects found in an external review (as pyclsp and pytmpinv 5.0.1).

### Fixed

- A failed `solve!()` on an existing model (e.g. with an invalid `Z`) restores every attribute; before, the model kept the new `b` with the old estimate, status and residual. Found in an external review.
- The bound tolerance of the bounded first step no longer has a floor of 1: it is `tolerance`·max|`b`| / max|`A`·`Z`| in the units of z (`tolerance` if `b` = 0) instead of `tolerance`·max(1, max|`b`| / max|`A`·`Z`|), which was absolute for data in small units (e.g. a table in units of 10⁻⁹), so that the bounded first step no longer depends on the units of the data (at α = 1, nor does the estimate; for 0 < α < 1, the elastic-net estimate of Step 2 depends on the units, since its L1 and L2 terms scale differently). Found in an external review.
- With `zero_diagonal = true`, a `b` with more entries than the rows of `C` and `M` raises an error ("b must have … rows (C and M; the … zero-diagonal rows are appended), got ….") instead of dropping the surplus entries without notice. Found in an external review.
- `corr()` refits with the `cond_tolerance` of the fit (new attribute `cond_tolerance`) instead of the default, so that the condition numbers of the deletion fits use the cutoff of the baseline. Found in an external review.
- The error for an invalid `Z` says whether its shape is wrong or a `Z` of the right shape is not symmetric and idempotent (within `tolerance`).
- The check that `Z` is symmetric and idempotent is absolute, within `tolerance` (the entries of a projector are at most 1 in absolute value): a relative term of 10⁻⁵ (as in numpy's `allclose`) accepted e.g. `Z` = 0.999995 with `tolerance` = 10⁻¹², whose fit was *'optimal'* with ρ = 0 and a residual of 5·10⁻⁶. Found in an external review.
- Documentation: the cutoff of the Gram-matrix route is squared on the eigenvalues; `fixed` is the final working set of the first step (a free variable can also end at a bound); the t-test p-values are descriptive (the denominator is the Monte Carlo standard error).

## [1.0.0] – 2026-11-28

The first release: a Julia port of rclsp 3.0.0 (the CLSP 5.0 methodology of pyclsp 5.0.0). The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `clsp()` and `solve!()`: the two-step CLSP estimator with the canonical form A = [C | S; M | Q] (AP (TM), CMLS (RP) and general problems), the iterated (`r` > 1), bounded (`bounds`, `slack_sign`) and scaled (`scale`) Step 1 on A_k (bounded-variable least squares verified by the KKT conditions, with a Clarabel fallback), and the verified Step 2 (Lasso, Ridge, Elastic Net) by OSQP or Clarabel through JuMP, with the CLARABEL retry, the α = 1 polish (HiGHS) and the fallback to zhat.
- `CLSPModel` with the attributes of pyclsp (`zhat`, `zhat0`, `rank`, `sv_discarded`, `fixed`, `fixed_at`, `rho`, `residual`, `status`, the condition numbers, the goodness of fit and the sensitivity bands).
- `corr()`, `ttest()` and `cv_alpha()`, the diagnostics of pyclsp, and `summary()`/`summarize()` with the tables of pyclsp.
- `CLSPError` with the messages of pyclsp.
- Test suite `test/runtests.jl` (157 tests; reference fits and a correlogram of pyclsp 5.0.0, and the regressions of the release check), run by `Pkg.test`.
