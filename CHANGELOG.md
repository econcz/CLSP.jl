# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] – 2026-11-28

The first release: a Julia port of rclsp 3.0.0 (the CLSP 5.0 methodology of pyclsp 5.0.0). The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `clsp()` and `solve!()`: the two-step CLSP estimator with the canonical form A = [C | S; M | Q] (AP (TM), CMLS (RP) and general problems), the iterated (`r` > 1), bounded (`bounds`, `slack_sign`) and scaled (`scale`) Step 1 on A_k (bounded-variable least squares verified by the KKT conditions, with a Clarabel fallback), and the verified Step 2 (Lasso, Ridge, Elastic Net) by OSQP or Clarabel through JuMP, with the CLARABEL retry, the α = 1 polish (HiGHS) and the fallback to zhat.
- `CLSPModel` with the attributes of pyclsp (`zhat`, `zhat0`, `rank`, `sv_discarded`, `fixed`, `fixed_at`, `rho`, `residual`, `status`, the condition numbers, the goodness of fit and the sensitivity bands).
- `corr()`, `ttest()` and `cv_alpha()`, the diagnostics of pyclsp, and `summary()`/`summarize()` with the tables of pyclsp.
- `CLSPError` with the messages of pyclsp.
- Test suite `test/runtests.jl` (157 tests; reference fits and a correlogram of pyclsp 5.0.0, and the regressions of the release check), run by `Pkg.test`.
