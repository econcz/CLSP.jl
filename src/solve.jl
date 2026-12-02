"""
    clsp(; problem = "", C = nothing, S = nothing, M = nothing, b = nothing,
         m = nothing, p = nothing, i = 1, j = 1, zero_diagonal = false,
         r = 1, Z = nothing, rcond = nothing, tolerance = nothing,
         iteration_limit = nothing, final = nothing, alpha = nothing,
         cond_tolerance = nothing, bounds = nothing, slack_sign = nothing,
         scale = nothing, solver = nothing, solver_options...)

`clsp()` solves the Convex Least Squares Programming (CLSP) problem and
returns a new
[`CLSPModel`](https://github.com/econcz/CLSP.jl#the-clspmodel); `solve!()`
refits an existing model in place with the same keywords. The keywords
correspond by name to those of `CLSP().solve()` in pyclsp and of `clsp()` in
rclsp.

This function performs a two-step estimation:
(1) a pseudoinverse-based solution using either the Moore–Penrose or
Bott–Duffin inverse, optionally iterated for refinement and, if `bounds` or
`slack_sign` are set, computed by bounded-variable least squares;
(2) a convex-programming correction using Lasso, Ridge or Elastic Net
regularization (if enabled).

Please note that the rows of `C` are least-squares rows (soft), like the
rows of `M`: in an inconsistent system, the fit of the `C` rows is traded
off against the fit of the `M` rows. Only `bounds` and the sign of the `S`
slacks (`slack_sign`) are enforced exactly; a signed slack does not make its
row a hard equality or inequality. A hard-constraint mode (`C`x + `S`y =
`b`\\_C imposed exactly) is not implemented. See [How CLSP
Works](https://github.com/econcz/CLSP.jl#how-clsp-works) for the
mathematical details.

# Keywords
- `problem` (*String*, default = `""`): Structural template for matrix
  construction: *"ap"* or *"tm"* (allocation/tabular matrix problem),
  *"cmls"* or *"rp"* (constrained-model least squares, requires both `C` and
  `M`), anything else (general problem with user-defined `C` and/or `M`).
  The type is recognized by a substring of the lower-cased string.
- `C`, `S`, `M` (*AbstractMatrix* or `nothing`): Blocks of the design matrix
  `A` = [`C` | `S`; `M` | `Q`]. For AP, `C` is constructed automatically and
  known values are specified in `M`; a supplied `C` with `m`·`p` columns is
  appended below the row and column sums. A scalar `C` or `M` is read as a 1
  × 1 matrix.
- `b` (*AbstractVector*): Right-hand side, one entry per row of `A` (for AP:
  the row sums, the column sums, the rows of a supplied `C`, and the rows of
  `M`; the zeros of `zero_diagonal` are appended automatically). Required
  for a new specification; in a refit, a new `b` replaces the stored one.
- `m`, `p` (*Integer* or `nothing`): Dimensions of X ∈ ℝ^{m×p}, relevant for
  AP. `x` is the row-major vectorization of X and is returned as an `m` ×
  `p` matrix. In other problems, they only set the shape of `x`: `m`·`p` (or
  `m` or `p` alone, a divisor) must match the number of columns of `C` and
  `M`, and both must be positive whole numbers (else a `CLSPError`).
- `i`, `j` (*Integer*, default = *1*): Grouping sizes for row and column sum
  constraints in AP (each row-sum row covers `i` consecutive rows of X, each
  column-sum row covers `j` consecutive columns; `m` and `p` must be
  divisible by `i` and `j`).
- `zero_diagonal` (*Bool*, default = `false`): If `true`, adds model rows
  x\\_kk = 0 for the diagonal of X in AP (least-squares rows, appended to `M`
  and `b`\\_M in this order; no row is merged or removed, so a known diagonal
  cell in `M` and its row x\\_kk = 0 are both fitted). For an exact zero, use
  `bounds` with lo = hi = 0 for these cells.
- `r` (*Integer*, default = *1*): Number of refinement iterations for the
  pseudoinverse-based estimator (≥ 1; used only if `M` rows are present).
  When `r` > 1, the slack block `Q` is set to diag(−sign(e\\_M)), where e\\_M =
  `b`\\_M − `M`x is the model-row residual, whose entries with |e\\_i| ≤
  `tolerance`·max(‖`b`‖₂, ‖`M`x‖₂) are treated as exact zeros (see
  [Residual-Sign
  Refinement](https://github.com/econcz/CLSP.jl#residual-sign-refinement-r--1)).
- `Z` (*AbstractMatrix* or `nothing`): A symmetric idempotent matrix
  (projector) defining the subspace for Bott–Duffin pseudoinversion, of size
  (n + s) × (n + s). If `nothing`, the identity matrix is used
  (Moore–Penrose). With `bounds`, `slack_sign` or `scale`, `Z` must be
  diagonal (0/1).
- `rcond` (*Real*, *Bool* or `nothing`, default = `nothing`): Relative
  cutoff on the singular values of `A`·`Z` that defines `A`\\_k, used in the
  first step, for w* and ρ, and in the constraint of the second step.
  `false` (the initial value, used when `nothing`):
  sqrt(max(size(`A`))·eps); `true`: `tolerance`; a number: the given cutoff,
  finite and in [0, 1) (`NaN`, `Inf`, a negative value or a value ≥ 1, which
  would discard every singular value, throw a `CLSPError`).
- `tolerance` (*Real* or `nothing`, default = `nothing`
  (sqrt(eps(Float64)))): Convergence tolerance for the NRMSE change between
  refinement iterations. It also scales the rounding threshold for e\\_M, the
  bound and KKT tolerances of the bounded first step, the tie threshold of
  `cv_alpha()`, and the bound tolerance of the second-step verification,
  tol\\_v = sqrt(`tolerance`)·s\\_u. It must be a finite positive number (else a
  `CLSPError`).
- `iteration_limit` (*Integer* or `nothing`, default = `nothing` (*50*)):
  Limit of the refinement loop (`r` > 1), which stops as soon as the number
  of iterations exceeds `iteration_limit`; with `bounds` or `slack_sign`,
  also the maximum number of passes of the bounded first step (in each
  refinement iteration), after which the Clarabel fallback is used. A
  positive whole number; values above typemax(Int32) are stored as
  typemax(Int32), i.e. no practical limit.
- `final` (*Bool* or `nothing`, default = `nothing` (`true`)): If `true`,
  the convex program of the second step is solved (see [Step
  2](https://github.com/econcz/CLSP.jl#step-2-convex-correction)): `z`
  minimizes a weighted L1/L2 norm around `zhat0` subject to `A`\\_k`z` = w*
  and to `bounds` and `slack_sign`; a feasible anchor is returned without a
  solver; the solution is verified with tol\\_v, and for α = 1 it is polished
  on its active set. On failure, `z` = `zhat` is returned with a warning.
- `alpha` (*Real* or `nothing`, default = `nothing` (*1*)): Regularization
  parameter (weight) of the second step, a single value in [0, 1]: α = 0
  Lasso (L1 norm), α = 1 Tikhonov regularization/Ridge (L2 norm), 0 < α < 1
  Elastic Net, whose effect depends on the units of x (see
  [Limitations](https://github.com/econcz/CLSP.jl#limitations)). A vector or
  tuple throws a `CLSPError` (the selection by NRMSE was removed, since all
  α attain the same residual; use `cv_alpha()`), as do `NaN`, `Inf`,
  non-numeric and out-of-range values. The endpoints are exact (no rounding
  to 0 or 1). `alpha` is not used if `final` is `false`.
- `cond_tolerance` (*Real* or `nothing`, default = `nothing` (*1e-14*)):
  Singular-value cutoff for the custom condition number function.
- `bounds` (`nothing`, *(lo, hi)*, *a sequence of pairs* or *an n × 2
  matrix*, default = `nothing`): Bounds on the variables `x`, enforced in
  the first step by bounded-variable least squares on `A`\\_k (see [Bounds and
  Signed
  Slacks](https://github.com/econcz/CLSP.jl#bounds-and-signed-slacks-bounded-variable-least-squares))
  and imposed as constraints in the second step. One of: `nothing` (no
  bounds); `(lo, hi)` (the same bounds for all `x`); a vector of `(lo, hi)`
  pairs or a matrix with one row per variable (one pair per `x` variable,
  i.e. per column shared by `C` and `M`, or a single pair). `nothing` or
  ±`Inf` denotes an unbounded side, and `(nothing, nothing)` gives the same
  results as no bounds; lo ≤ hi is required and `NaN` is rejected. The
  bounds apply to x only (the slacks are restricted by `slack_sign`) and
  require a diagonal (0/1) `Z`. The coordinates excluded by `Z` (`Z`\\_jj = 0)
  are 0 in the first step, so their bounds must admit 0 (lo ≤ 0 ≤ hi),
  otherwise a `CLSPError` is thrown.
- `slack_sign` (*Bool* or `nothing`, default = `nothing` (`false`)): If
  `true`, the slack variables of the `S` block must be ≥ 0, i.e. S\\_ii = +1
  encodes ≤ and S\\_ii = −1 encodes ≥ (enforced in the same way as `bounds`,
  requiring a diagonal (0/1) `Z`). The constraint rows remain least-squares
  rows, fitted exactly on their feasible side and in least squares on their
  infeasible side (see Example 3). The residual slacks (`Q`) are never
  constrained.
- `scale` (*Bool* or `nothing`, default = `nothing` (`false`)): If `true`,
  the columns of `A`·`Z` are equilibrated: both steps are solved for
  `A`·`Z`·D with D = diag(1/‖(`A`·`Z`)\\_j‖₂) (1 for zero columns) in the
  variables u = D⁻¹`z` (with the bounds divided accordingly), and `z` = D·u
  is returned. `rcond`, `rank` and `sv_discarded` then refer to the singular
  values of `A`·`Z`·D, and the minimum-norm selection (`zhat0`, Step 2 with
  α = 1) and the Step 2 norms are taken in u, i.e. in ‖D⁻¹`z`‖₂, so that
  the estimate of an underdetermined problem can differ from the unscaled
  one. Requires a diagonal (0/1) `Z`. The setting is stored and used by the
  diagnostic refits. See
  [Limitations](https://github.com/econcz/CLSP.jl#limitations).
- `solver` (*String* or `nothing`, default = `nothing`): The solver of the
  second step: *"OSQP"* or *"CLARABEL"* (case-insensitive); by default OSQP
  for α = 1 (with a Clarabel retry) and Clarabel for α < 1. A given solver
  disables the retry.
- `solver_options...` (keywords): Attributes passed to the solver of the
  second step (e.g. `eps_abs`, `max_iter`, `tol_gap_abs`); OSQP is run with
  `eps_abs` = `eps_rel` = 1e-10, `max_iter` = 100000 and solution polishing
  unless given.

In `solve!()`, a keyword that is `nothing` keeps the stored setting, and
without `C`, `M` and (`m`, `p`) the stored specification (`A_base`, i.e. `A`
without `Q`) is reused, with a new `b` if given. The settings `final`,
`rcond`, `tolerance`, `iteration_limit`, `Z`, `bounds`, `slack_sign` and
`scale` and the fit specification (`problem`, `C`, `S`, `M`, `m`, `p`, `i`,
`j`, `zero_diagonal`, stored in `spec`) are kept in the model and reused by
the refits of `corr()`, `ttest(model; simulate = true)` and `cv_alpha()`.

# Errors and warnings

A `CLSPError` is thrown for malformed or inconsistent inputs (see
[Errors](https://github.com/econcz/CLSP.jl#errors-clsperror)), including
complex, ragged, non-numeric or `missing` data, malformed `bounds` and
options that are not a single `true`/`false`. A warning is issued if the
bounded first step does not converge (cycle, `iteration_limit` or failed KKT
verification; the Clarabel fallback is then used) or if the second step
falls back to `zhat`.

# Returns

A fitted [`CLSPModel`](@ref) (see its docstring for the fields); the diagnostics [`corr`](@ref), [`ttest`](@ref), [`cv_alpha`](@ref) and [`summary`](@ref) apply to it.

# Examples
```julia
using CLSP
# AP (TM) 3 × 3 with known row and column sums and x ≥ 0
model = clsp(problem = "ap", m = 3, p = 3, b = [6, 5, 6, 3, 6, 8],
             bounds = (0, nothing))
model.x
```
"""
clsp(; kwargs...) = solve!(CLSPModel(); kwargs...)

"""
    solve!(model; kwargs...)

Refit `model` (the keywords of [`clsp`](@ref)). Without `C`, `M` and
(`m`, `p`), the stored specification (A without Q) is reused, with a new
`b` if given; settings that are `nothing` keep their stored values.
"""
function solve!(model::CLSPModel; alpha = nothing, kwargs...)
    # process alpha
    if alpha isa Union{AbstractArray, Tuple}
        throw(CLSPError("alpha must be a single value in [0, 1]; selection " *
                        "by NRMSE was removed in 5.0.0 — use cv_alpha()."))
    end
    alpha === nothing ||
        (alpha isa Real && !(alpha isa Bool) && isfinite(alpha) &&
         0 <= alpha <= 1) ||
        throw(CLSPError("alpha must be a single value in [0, 1], got " *
                        "$(repr(alpha))."))
    # a failed (re)fit leaves the model as it was, not a mix of the new
    # inputs and the old solution
    state = deepcopy(model)
    try
        _solve_instance!(model; alpha = alpha, kwargs...)
    catch
        for f in fieldnames(CLSPModel)
            setfield!(model, f, getfield(state, f))
        end
        rethrow()
    end
end

function _solve_instance!(model::CLSPModel; problem = "", C = nothing,
                          S = nothing, M = nothing, b = nothing,
                          m = nothing, p = nothing, i = 1, j = 1,
                          zero_diagonal = false, r = 1, Z = nothing,
                          rcond = nothing, tolerance = nothing,
                          iteration_limit = nothing, final = nothing,
                          alpha = nothing, cond_tolerance = nothing,
                          bounds = nothing, slack_sign = nothing,
                          scale = nothing, solver = nothing,
                          solver_options...)
    # (rmsa), (nrmse_ttest), (cv_alpha_result) Reset previous diagnostics
    model.rmsa = nothing
    for f in (:rmsa_i, :rmsa_dkappaC, :rmsa_dkappaB, :rmsa_dkappaA,
              :rmsa_dnrmse, :rmsa_dzhat, :rmsa_dz, :rmsa_dx, :nrmse_ttest)
        setfield!(model, f, Float64[])
    end
    model.rmsa_failures        = 0
    model.nrmse_ttest_key      = nothing
    model.nrmse_ttest_failures = 0
    model.cv_alpha_result      = nothing

    # (controls) Scalar options, validated before any use
    problem isa AbstractString || throw(CLSPError("problem must be a string."))
    for (name, v) in (("final", final), ("slack_sign", slack_sign),
                      ("scale", scale), ("zero_diagonal", zero_diagonal))
        (v === nothing || v isa Bool || (v isa Integer && v in (0, 1))) ||
            throw(CLSPError("$name must be nothing, true or false."))
    end
    cond_tolerance === nothing ||
        (cond_tolerance isa Real && !(cond_tolerance isa Bool) &&
         isfinite(cond_tolerance) && 0 <= cond_tolerance < 1) ||
        throw(CLSPError("cond_tolerance must be nothing or a finite number " *
                        "in [0, 1)."))
    # kept for the refits of corr() (nothing: the internal cutoff)
    model.cond_tolerance = cond_tolerance === nothing ? nothing :
                           Float64(cond_tolerance)
    solver === nothing || solver isa AbstractString ||
        throw(CLSPError("solver must be nothing or the name of a solver " *
                        "(a string)."))

    # (A), (b) Construct a conformable canonical form for the CLSP estimator
    if C !== nothing || M !== nothing || (m !== nothing && p !== nothing)
        canonize!(model, problem; C = C, S = S, M = M, b = b, m = m, p = p,
                  i = i, j = j, zero_diagonal = zero_diagonal)
    elseif model.A_base === nothing
        throw(CLSPError("At least one of C, M, m, or p must be provided."))
    elseif b !== nothing                               # stored A, new b
        bvec = _vector(b, "b")
        size(model.A_base, 1) == length(bvec) ||
            throw(CLSPError("The matrix A and vector b must have the same " *
                            "number of rows: A has " *
                            "$(size(model.A_base, 1)), but b has " *
                            "$(length(bvec))."))
        model.b = bvec
    end
    model.A = model.A_base                             # A without Q
    m, p    = model.spec[:m], model.spec[:p]           # dimensions of X
    size(model.A, 1) == length(model.b) ||
        throw(CLSPError("The matrix A and vector b must have the same " *
                        "number of rows: A has $(size(model.A, 1)), but b " *
                        "has $(length(model.b))."))
    k, n_x  = model.C_idx                              # rows, columns of C

    # (zhat) (Iterated if r > 1) first-step estimate
    (r isa Real && !(r isa Bool) && isfinite(r) && r >= 1 && r == round(r)) ||
        throw(CLSPError("Number of refinement iterations r must be ≥ 1."))
    r     = Int(min(r, typemax(Int32)))                # as many as needed
    n_col = size(model.A, 2)
    if Z !== nothing
        model.Z = _matrix(Z, "Z")
    elseif model.Z === nothing
        model.Z = Matrix{Float64}(I, n_col, n_col)
    else
        model.Z = model.Z[1:min(n_col, size(model.Z, 1)),
                          1:min(n_col, size(model.Z, 2))]
    end
    (all(isfinite, model.A) && all(isfinite, model.b) &&
     all(isfinite, model.Z)) ||
        throw(CLSPError("C, S, M, b and Z must be finite (no NaN or inf)."))
    if rcond !== nothing
        (rcond isa Bool ||
         (rcond isa Real && isfinite(rcond) && 0 <= rcond < 1)) ||
            throw(CLSPError("rcond must be nothing, true, false or a finite " *
                            "number in [0, 1)."))
        model.rcond = rcond isa Bool ? rcond : Float64(rcond)
    end
    if tolerance !== nothing
        (tolerance isa Real && !(tolerance isa Bool) && isfinite(tolerance) &&
         tolerance > 0) ||
            throw(CLSPError("tolerance must be a finite positive number."))
        model.tolerance = Float64(tolerance)
    end
    if iteration_limit !== nothing
        (iteration_limit isa Real && !(iteration_limit isa Bool) &&
         isfinite(iteration_limit) && iteration_limit >= 1 &&
         iteration_limit == round(iteration_limit)) ||
            throw(CLSPError("iteration_limit must be a positive whole " *
                            "number."))
        model.iteration_limit = Int(min(iteration_limit, typemax(Int32)))
    end
    bounds     === nothing || (model.bounds     = bounds)
    slack_sign === nothing || (model.slack_sign = Bool(slack_sign))
    scale      === nothing || (model.scale      = Bool(scale))
    tol = model.tolerance
    size(model.Z, 1) == size(model.Z, 2) == n_col ||
        throw(CLSPError("Matrix Z must be symmetric, idempotent and match " *
                        "the number of columns in A: expected ($n_col, " *
                        "$n_col), got $(size(model.Z))."))
    # an absolute test (rtol = 0): the entries of a projector are at most 1
    # in absolute value, and rtol = 1e-5 accepted, e.g. Z = 0.999995 for
    # tolerance = 1e-12
    (_allclose(model.Z, model.Z'; atol = tol, rtol = 0) &&
     _allclose(model.Z * model.Z, model.Z; atol = tol, rtol = 0)) ||
        throw(CLSPError("Matrix Z must be symmetric, idempotent and match " *
                        "the number of columns in A: Z is ($n_col, " *
                        "$n_col) but not symmetric and idempotent (within " *
                        "tolerance)."))
    # (x_lb), (x_ub) Bounds on x and, if signed, on the S-block slacks
    model.x_lb, model.x_ub = _bounds(model.bounds, n_x)
    S_idx = model.S_idx
    lb_z  = fill(-Inf, n_col)                          # bounds on z
    ub_z  = fill( Inf, n_col)
    lb_z[1:n_x] = model.x_lb
    ub_z[1:n_x] = model.x_ub
    if model.slack_sign && S_idx[2] >= S_idx[1]
        lb_z[S_idx[1]:S_idx[2]] .= 0.0
    end
    bounded = any(isfinite, lb_z) || any(isfinite, ub_z)
    Z_diag  = _is_diag(model.Z, tol)
    bounded && !Z_diag &&
        throw(CLSPError("bounds require a diagonal (0/1) Z."))
    bounded && any((diag(model.Z) .< 0.5) .& ((lb_z .> 0) .| (ub_z .< 0))) &&
        throw(CLSPError("bounds conflict with Z: a coordinate excluded by Z " *
                        "(Z_jj = 0) is 0, but its bounds exclude 0."))
    model.scale && !Z_diag &&
        throw(CLSPError("scale requires a diagonal (0/1) Z."))

    # (zhat) Bounded least squares on A_k, iterated if r > 1
    rtol(A) = model.rcond === false ? sqrt(maximum(size(A)) * eps(Float64)) :
              model.rcond === true  ? model.tolerance : Float64(model.rcond)
    d = ones(n_col)
    to_z(u) = clamp.(_in_Z(model.Z, d .* u), lb_z, ub_z)
    model.r_max = r
    r_max       = size(model.A, 1) > k ? r : 1
    local A_k, U_k, sv, keep, u_hat, u0, fixed, fixed_at, s_step1, e_step1
    local lb_u, ub_u
    nrmse_prev = NaN
    for n_iter in 1:r_max
        # save NRMSE from the previous step, construct Q and Z
        if n_iter > 1
            nrmse_prev = _nrmse(model.b .- model.A * model.zhat, model.b)
            rows = (k + 1):size(model.A, 1)
            Mx   = model.A[rows, 1:n_x] * model.zhat[1:n_x]
            e    = model.b[rows] .- Mx                 # e_M = b_M - M·x
            # rounding noise, relative to the scale of b and M·x
            e[abs.(e) .<= model.tolerance * max(_norm2(model.b),
                                                _norm2(Mx))] .= 0.0
            Q    = Matrix(Diagonal(-sign.(e)))
            model.A = hcat(model.A_base[:, 1:S_idx[2]],
                           vcat(zeros(k, size(Q, 2)), Q))
            Z_delta = size(model.A, 2) - size(model.Z, 1)
            if Z_delta > 0                             # augment Z by I
                model.Z = [model.Z zeros(size(model.Z, 1), Z_delta);
                           zeros(Z_delta, size(model.Z, 2)) I(Z_delta)]
                lb_z = vcat(lb_z, fill(-Inf, Z_delta))
                ub_z = vcat(ub_z, fill( Inf, Z_delta))
            end
        end
        # (optional) column scaling D = diag(d), u = D⁻¹·z
        AZ = model.A * model.Z
        d  = model.scale ? [n > 0 ? 1 / n : 1.0
                            for n in vec(sqrt.(sum(abs2, AZ; dims = 1)))] :
                           ones(size(model.A, 2))
        lb_u = lb_z ./ d                               # bounds on u
        ub_u = ub_z ./ d
        # A_k: A·Z·D with the singular values below the cutoff set to zero
        AZd  = AZ .* d'
        sv   = try
            _svd(AZd)
        catch
            throw(CLSPError("Pseudoinverse estimate zhat failed: SVD did " *
                            "not converge."))
        end
        keep = sv.S .> rtol(model.A) * maximum(sv.S; init = 0.0)
        U_k  = sv.U[:, keep]
        V_k  = sv.V[:, keep]
        A_k  = all(keep) ? AZd : (U_k .* sv.S[keep]') * V_k'
        model.rank         = count(keep)
        model.sv_discarded = sv.S[.!keep]
        u0          = _in_Z(model.Z, V_k * ((U_k' * model.b) ./ sv.S[keep]))
        model.zhat0 = d .* u0
        # solve the bounded least-squares problem on A_k (BVLS); the bound
        # tolerance tolerance·max|b| / max|A·Z| is in the units of z (max|b|
        # if A is of 0/1, e.g. a table; 1 if b = 0) and converted to u (/ d);
        # no floor of 1, so that a table in units of 1e-9 is fitted as in
        # units of 1
        a_max = maximum(abs, AZ; init = 0.0)
        s_z   = maximum(abs, model.b; init = 0.0) / (a_max > 0 ? a_max : 1.0)
        s_z   = isfinite(s_z) && s_z > 0 ? s_z : 1.0
        if bounded
            step1    = _bvls(A_k, model.b, lb_u, ub_u, diag(model.Z) .> 0.5,
                             model.tolerance, model.iteration_limit, U_k;
                             tol_b = model.tolerance .* s_z ./ d)
            u_hat    = step1.z
            fixed    = step1.fixed
            fixed_at = step1.fixed_at
            s_step1  = step1.status
            e_step1  = step1.kkt_error
        else
            u_hat    = u0
            fixed    = fill(false, size(model.A, 2))
            fixed_at = zeros(Int, size(model.A, 2))
            s_step1  = "converged"
            e_step1  = maximum(abs, A_k' * (A_k * u_hat .- model.b);
                               init = 0.0)
        end
        model.zhat  = to_z(u_hat)
        model.nrmse = _nrmse(model.b .- model.A * model.zhat, model.b)
        # break on convergence (NRMSE = Inf in both steps if sd(b) = 0)
        model.r     = n_iter
        if n_iter > 1
            (model.nrmse == nrmse_prev ||
             abs(model.nrmse - nrmse_prev) < model.tolerance ||
             n_iter > model.iteration_limit) && break
        end
    end
    model.fixed    = fixed
    model.fixed_at = fixed_at
    if !all(isfinite, model.zhat)
        model.zhat = fill(NaN, size(model.A, 2))
        throw(CLSPError("Pseudoinverse estimate zhat failed."))
    end

    # (z) Final solution (if available), or set model.z = model.zhat
    final === nothing || (model.final = Bool(final))
    model.alpha = alpha === nothing ? 1.0 : Float64(alpha)
    a = model.alpha
    w = nothing
    if model.final
        # select the solver (s_cvx) and its options (kw) around zhat0
        user  = solver !== nothing
        s_cvx = user ? uppercase(solver) : (a == 1 ? "OSQP" : "CLARABEL")
        kw    = Dict{String, Any}(string(k) => v for (k, v) in solver_options)
        if s_cvx == "OSQP"                             # tight OSQP
            kw = merge(Dict{String, Any}("eps_abs" => 1e-10,
                                         "eps_rel" => 1e-10,
                                         "max_iter" => 100000,
                                         "polishing" => true), kw)
        end
        s_all = s_cvx == "OSQP" && !user ? ["OSQP", "CLARABEL"] : [s_cvx]
        # (bounded) least-squares fitted vector (w) and its residual (rho)
        w         = A_k * u_hat                        # A_k·u0 if unbounded
        s_rho     = bounded ? "bvls" : "pinv"
        s_ok      = ("optimal", "optimal_inaccurate")  # accepted statuses
        model.rho = _norm2(model.b .- w)
        # anchor: a feasible u0 has f_obj = 0, i.e. is optimal
        n_b   = _norm2(model.b)
        f_eq  = max(n_b, _norm2(abs.(A_k) * abs.(u_hat)))
        f_b   = f_eq > 0 ? min(max(1.0, n_b), f_eq) :  # equality rows
                           max(1.0, n_b)               # (b = 0 included)
        # scale of the unknowns u (‖u_hat‖∞, else ‖u0‖∞, else 1)
        s_u   = 1.0
        for v in (maximum(abs, u_hat; init = 0.0), maximum(abs, u0; init = 0.0))
            if isfinite(v) && v > 0
                s_u = v
                break
            end
        end
        f_val(u) = (du = u .- u0; (1 - a) * sum(abs, du; init = 0.0) +
                                  a * sum(abs2, du; init = 0.0))
        # zhat is feasible, so z must not be worse
        f_hat  = f_val(clamp.(u_hat, lb_u, ub_u))
        f_tol  = sqrt(model.tolerance) *
                 max(f_hat, model.tolerance * (s_u + s_u^2))
        tol_v  = sqrt(model.tolerance) * s_u           # bounds (units of u)
        tol_a  = model.tolerance       * s_u
        tol_ve = sqrt(model.tolerance) * f_b           # ‖A_k·z - w*‖₂
        tol_ae = model.tolerance       * f_b
        # the same error in units of u: a small sv hides a large error
        s_k    = sv.S[keep]
        e_sol(u) = isempty(s_k) ? 0.0 :
                   _norm2((U_k' * (A_k * u .- w)) ./ s_k)
        u_c    = clamp.(u0, lb_u, ub_u)
        e_b    = maximum(vcat(lb_u .- u0, u0 .- ub_u, 0.0))
        e_w    = max(_norm2(A_k * u0 .- w),            # verify the clipped
                     _norm2(A_k * u_c .- w))           # anchor, not only u0
        retry  = nothing
        kept   = nothing                               # verified solution
        reason = nothing
        z_fin  = u_c
        s_fin  = "optimal"
        if e_w <= tol_ae && e_b <= tol_a && e_sol(u_c) <= tol_a
            kept  = (u_c, "optimal", "none (anchor feasible)")
            s_all = String[]
        elseif size(A_k, 1) == 0 || size(A_k, 2) == 0
            # no equality rows or no unknowns: the objective is separable,
            # the clipped anchor is the exact minimizer
            kept  = (u_c, "optimal", "none (no equality rows)")
            s_all = String[]
        end
        # bounds that no minimizer can reach are not passed to the solver
        r_u  = min(a < 1 ? f_hat / (1 - a) : Inf,
                   a > 0 ? sqrt(f_hat / a) : Inf)
        r_b  = 2 * r_u + tol_v                         # with a margin
        lb_s = [lb_u[q] >= u0[q] - r_b ? lb_u[q] : -Inf for q in eachindex(u0)]
        ub_s = [ub_u[q] <= u0[q] + r_b ? ub_u[q] :  Inf for q in eachindex(u0)]
        # solve and verify, else retry with Clarabel or fall back to zhat
        for (n_try, s_try) in enumerate(s_all)
            s_cvx = s_try
            res   = try
                _step2_solve(A_k, w, u0, lb_s, ub_s, a, s_try,
                             n_try == 1 ? kw : Dict{String, Any}();
                             f_b = f_b, s_u = s_u)
            catch e
                e isa InterruptException && rethrow()
                (error = "SolverError: " *
                         replace(sprint(showerror, e), r"\s+" => " "),)
            end
            if haskey(res, :error)
                reason = res.error
            elseif !(res.status in s_ok) || res.value === nothing ||
                   !all(isfinite, res.value)
                reason = "status " * res.status
            else
                z_try  = res.value
                e_b    = maximum(vcat(lb_u .- z_try, z_try .- ub_u, 0.0))
                # in the subspace of Z: an excluded u_j is free in A_k·u = w*
                z_try  = _in_Z(model.Z, clamp.(z_try, lb_u, ub_u))
                e_w    = _norm2(A_k * z_try .- w)
                reason = e_w <= tol_ve && e_b <= tol_v ? nothing :
                         _sprintf("verification failed: ‖A_k·z - w*‖₂ = " *
                                  "%.3e (tol %.3e), bound violation = " *
                                  "%.3e, tol_v = %.3e", e_w, tol_ve, e_b,
                                  tol_v)
                e_s    = e_sol(z_try)                  # in units of u
                if reason === nothing && e_s > tol_v
                    reason = _sprintf("verification failed: ‖A_k⁺·(A_k·z " *
                                      "- w*)‖₂ = %.3e > tol_v = %.3e", e_s,
                                      tol_v)
                end
                f_fin  = f_val(z_try)                  # not worse than zhat
                if reason === nothing && f_fin > f_hat + f_tol
                    reason = _sprintf("objective %.6g exceeds that of zhat, " *
                                      "%.6g", f_fin, f_hat)
                end
                if reason === nothing
                    kept = (z_try, res.status, s_try)
                    res.status == "optimal" && break
                end
            end
            if n_try < length(s_all)                   # inaccurate or failed
                retry = s_try * ": " * (reason !== nothing ? reason :
                                        "status " * res.status)
            end
        end
        if kept !== nothing                            # last verified
            z_fin, s_fin, s_cvx = kept
            reason = nothing
        end
        polish = false
        if reason === nothing && !isempty(s_all) && a == 1
            pol    = _polish(A_k, U_k, w, u0, z_fin, lb_u, ub_u, tol_a, tol_v;
                             tol_eq = tol_ae, tol_f = f_tol)
            z_fin  = pol.u
            polish = pol.polished
        end
        if reason === nothing                          # common final check
            e_b    = maximum(vcat(lb_u .- z_fin, z_fin .- ub_u, 0.0))
            e_w    = _norm2(A_k * z_fin .- w)
            e_s    = e_sol(z_fin)
            reason = e_w <= tol_ve && e_b <= tol_v && e_s <= tol_v ? nothing :
                     _sprintf("final verification failed: ‖A_k·z - w*‖₂ = " *
                              "%.3e (tol %.3e), ‖A_k⁺·(A_k·z - w*)‖₂ = " *
                              "%.3e, bound violation = %.3e, tol_v = %.3e",
                              e_w, tol_ve, e_s, e_b, tol_v)
        end
        if reason === nothing
            model.z     = to_z(z_fin)
            model.nrmse = _nrmse(model.b .- model.A * model.z, model.b)
        else
            @warn "Step 2 failed ($reason); falling back to zhat"
            model.z     = copy(model.zhat)
        end
        status = Dict{String, Any}(
            "step1"  => s_step1,
            "rho"    => s_rho,
            "final"  => reason === nothing ? s_fin : "fallback: " * reason,
            "solver" => s_cvx,
            "retry"  => retry,
            "polish" => polish,
            "tol_v"  => tol_v)
    else
        model.z   = copy(model.zhat)
        model.rho = nothing
        status = Dict{String, Any}(
            "step1" => s_step1, "rho" => "skipped", "final" => "skipped",
            "solver" => nothing, "retry" => nothing, "polish" => nothing,
            "tol_v" => nothing)
    end
    model.residual        = _norm2(model.b .- model.A * model.z)
    status["kkt_error"]   = e_step1
    status["scale"]       = model.scale
    status["bound_error"] = maximum(vcat(lb_z .- model.z, model.z .- ub_z,
                                         0.0))
    status["eq_error"]    = model.final ?
                            _norm2(A_k * (model.z ./ d) .- w) : nothing
    model.status          = status

    # (x), (y) Variable and slack components of z
    model.x = _reshape(model.z[1:n_x], m, p)
    model.y = model.z[(n_x + 1):end]

    # (kappaC), (kappaB), (kappaA) Condition numbers
    C_canon      = model.A[1:k, :]
    model.kappaC = _cond(C_canon,                     "e", cond_tolerance)
    model.kappaB = _cond(model.A * _pinv(C_canon),    "e", cond_tolerance)
    model.kappaA = _cond(model.A,                     "e", cond_tolerance)

    # (r2_partial), (nrmse_partial) M-block-based statistics
    model.r2_partial    = NaN                          # no M rows
    model.nrmse_partial = NaN
    if size(model.A, 1) > k
        rows        = (k + 1):size(model.A, 1)
        b_M         = model.b[rows]
        residuals_M = b_M .- model.A[rows, 1:n_x] * model.z[1:n_x]
        model.r2_partial    = _r2(residuals_M,    b_M)
        model.nrmse_partial = _nrmse(residuals_M, b_M)
    end

    # (z_lower), (z_upper) Condition-weighted sensitivity band
    b_norm = _norm2(model.b)
    dz     = b_norm > 0 ?
             model.kappaA * _norm2(model.b .- model.A * model.z) / b_norm :
             Inf                                       # b = 0: unbounded
    dz_abs = isfinite(dz) ? abs.(model.z) .* dz : fill(Inf, length(model.z))
    model.z_lower = model.z .- dz_abs
    model.z_upper = model.z .+ dz_abs

    # (x_lower), (x_upper), (y_lower), (y_upper)
    model.x_lower = _reshape(model.z_lower[1:n_x], m, p)
    model.x_upper = _reshape(model.z_upper[1:n_x], m, p)
    model.y_lower = model.z_lower[(n_x + 1):end]
    model.y_upper = model.z_upper[(n_x + 1):end]
    model
end
