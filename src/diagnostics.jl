# refit `tmp` (its stored A_base and b) with the fitted settings of `model`
# (warnings of the refit are suppressed: failures are counted instead)
function _refit!(tmp::CLSPModel, model::CLSPModel; alpha = model.alpha,
                 kwargs...)
    Logging.with_logger(Logging.NullLogger()) do
        solve!(tmp; final = model.final, alpha = alpha, r = model.r_max,
               rcond = model.rcond, tolerance = model.tolerance,
               bounds = model.bounds, slack_sign = model.slack_sign,
               iteration_limit = model.iteration_limit,
               cond_tolerance = model.cond_tolerance, kwargs...)
    end
end

_fitted(model::CLSPModel, name) =
    (model.A_base === nothing || model.z === nothing) &&
    throw(CLSPError("$name() requires a fitted model."))

"""
    corr(model::CLSPModel; reset = false, threshold = 0)

Computes the structural correlogram of the CLSP constraint part: a
row-deletion sensitivity analysis on the canonical constraint matrix [`C` |
`S`], denoted as *C\\_canon*, which evaluates the marginal effect of each
constraint row on numerical stability, angular alignment, and estimator
sensitivity. For each row i of C\\_canon, it computes the Root Mean Square
Alignment RMSA\\_i with all other rows, the changes in the condition numbers
κ(`C`), κ(`B`) and κ(`A`) when row i is deleted, and the changes in `nrmse`
and in the norms of `zhat`, `z` and `x`. Each deletion is followed by a
refit with the fitted settings (`final`, `alpha`, `r`, `rcond`, `Z`,
`tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`), i.e. k
refits for k constraint rows. Warnings of the individual refits are
silenced; the refits whose first step did not converge or whose second step
fell back to `zhat` are counted and reported by one summary warning with
their count and reasons.

The values are stored in the model and recomputed if `reset` is `true` or
after a new fit; `threshold`, if positive, limits the output to constraints
with RMSA\\_i ≥ `threshold`; it must be a finite number (else a `CLSPError`).

**Returns** a named tuple: `constraint` (1-based indices), `rmsa_i`,
`rmsa_dkappaC`, `rmsa_dkappaB`, `rmsa_dkappaA`, `rmsa_dnrmse`, `rmsa_dzhat`,
`rmsa_dz`, `rmsa_dx` (per-row values), `rmsa` (total RMSA, also stored in
`model.rmsa`) and `failures` (number of failed refits, also stored in
`model.rmsa_failures`).

# Examples
```julia
using CLSP, LinearAlgebra
# AP (TM) 3 × 3 with known totals and five noisy known cells, x ≥ 0
X     = [2.0 1 1; 0 3 2; 1 2 3]
cells = [1, 3, 5, 7, 9]                                   # known cells (row by row)
b     = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
         vec(permutedims(X))[cells] .+ [0.2, -0.1, 0.1, 0.0, -0.2]]
model = clsp(problem = "ap", m = 3, p = 3, M = Matrix(1.0I, 9, 9)[cells, :],
             b = b, bounds = (0, nothing))
cr    = corr(model)                                     # one refit per constraint row
round.(cr.rmsa_i; digits = 4), round(cr.rmsa; digits = 4)
```
"""
function corr(model::CLSPModel; reset = false, threshold = 0)
    _fitted(model, "corr")
    reset = _flag(reset, "reset")
    (threshold isa Real && !(threshold isa Bool) && isfinite(threshold)) ||
        throw(CLSPError("threshold must be a finite number."))
    k, p    = model.C_idx
    C_canon = model.A[1:k, :]
    norms   = [_norm2(C_canon[q, :]) for q in 1:k]
    cos2(a, c) = sum((C_canon[a, :] ./ norms[a]) .* (C_canon[c, :] ./
                                                     norms[c]))^2
    # (RMSA) Total RMSA (no pair of rows: NaN)
    if model.rmsa === nothing || reset
        model.rmsa = k < 2 ? NaN :
                     sqrt(sum(cos2(a, c) for a in 1:(k - 1)
                              for c in (a + 1):k) * 2 / k / (k - 1))
    end

    # (RMSA) Constraint-wise RMSA, changes in condition numbers, and GoF
    if length(model.rmsa_i) != k || reset
        tmp = deepcopy(model)
        for f in (:rmsa_i, :rmsa_dkappaC, :rmsa_dkappaB, :rmsa_dkappaA,
                  :rmsa_dnrmse, :rmsa_dzhat, :rmsa_dz, :rmsa_dx)
            setfield!(model, f, fill(NaN, k))
        end
        failures = String[]
        for q in 1:k
            keep_rows  = setdiff(1:size(model.A_base, 1), q)
            tmp.A_base = model.A_base[keep_rows, :]
            tmp.b      = model.b[keep_rows]
            tmp.C_idx  = (k - 1, p)
            _refit!(tmp, model)
            fail = _refit_failure(tmp.status)
            fail === nothing || push!(failures, fail)
            model.rmsa_i[q]       = k < 2 ? NaN :
                                    sqrt(sum(cos2(q, c) for c in 1:k
                                             if c != q) / (k - 1))
            model.rmsa_dkappaC[q] = tmp.kappaC - model.kappaC
            model.rmsa_dkappaB[q] = tmp.kappaB - model.kappaB
            model.rmsa_dkappaA[q] = tmp.kappaA - model.kappaA
            model.rmsa_dnrmse[q]  = tmp.nrmse  - model.nrmse
            model.rmsa_dzhat[q]   = _norm(tmp.zhat) - _norm(model.zhat)
            model.rmsa_dz[q]      = _norm(tmp.z)    - _norm(model.z)
            model.rmsa_dx[q]      = _norm(tmp.x)    - _norm(model.x)
        end
        model.rmsa_failures = length(failures)
        isempty(failures) ||
            @warn "corr(): $(length(failures)) of $k refits failed " *
                  "($(join(sort(unique(failures)), "; ")))"
    end

    # Return the correlogram
    idx = findall(model.rmsa_i .>= threshold)
    (constraint   = idx,
     rmsa_i       = model.rmsa_i[idx],
     rmsa_dkappaC = model.rmsa_dkappaC[idx],
     rmsa_dkappaB = model.rmsa_dkappaB[idx],
     rmsa_dkappaA = model.rmsa_dkappaA[idx],
     rmsa_dnrmse  = model.rmsa_dnrmse[idx],
     rmsa_dzhat   = model.rmsa_dzhat[idx],
     rmsa_dz      = model.rmsa_dz[idx],
     rmsa_dx      = model.rmsa_dx[idx],
     rmsa         = model.rmsa,
     failures     = model.rmsa_failures)
end

# cdf of Student's t with df degrees of freedom (regularized incomplete beta)
function _tcdf(t::Real, df::Real)
    isnan(t) && return NaN
    x = df / (df + t^2)
    tail = 0.5 * SpecialFunctions.beta_inc(df / 2, 0.5, x)[1]
    t >= 0 ? 1 - tail : tail
end
_tsf(t::Real, df::Real) = _tcdf(-t, df)

"""
    ttest(model::CLSPModel; reset = false, sample_size = 50, seed = nothing,
          distribution = nothing, partial = false, simulate = false)

Performs bootstrap or Monte Carlo t-tests on the NRMSE statistic: it either
(a) resamples residuals via a nonparametric bootstrap to generate an
empirical NRMSE sample, or (b) produces synthetic right-hand side vectors
`b` from a given distribution and re-estimates the model with the fitted
settings. It then runs a one-sample t-test of whether the mean of the
resampled or simulated NRMSE values equals the observed NRMSE (see
[Diagnostics](https://github.com/econcz/CLSP.jl#diagnostics)).

`sample_size` is the size of the sample under H₀ (a whole number ≥ 2).
`seed` overrides the stored seed (*123456789*) and resets the generator
`model.rng`; without it, the generator continues its stream between calls
(as in pyclsp). `distribution` is used only if `simulate` is `true`: one of
*"normal"* (default), *"uniform"* (on [−1, 1]) and *"laplace"* (standard).
With `partial = true`, the test is run on the partial NRMSE: during
simulation, the C-block entries are preserved and the M-block entries are
simulated; the bootstrap resamples the model-row residual e\\_M = `b`\\_M −
`M`x. Without `M` rows, a warning is issued and the full NRMSE is used. The
sample is stored in `model.nrmse_ttest` and reused unless `reset` is `true`,
the model is refitted, or another combination of `sample_size`, `seed`,
`distribution`, `partial` and `simulate` is requested.

**Returns** a named tuple: `p_one_left` (P(nrmse ≤ null mean)),
`p_one_right` (P(nrmse ≥ null mean)), `p_two_sided`, `nrmse` (observed
value), `mean_null`, `std_null` and `failures` (number of failed refits, 0
for the bootstrap). The p-values are `NaN` (with one warning) if the
observed NRMSE or the null sample is not finite (sd(`b`) = 0, or sd(`b`\\_M) =
0 for `partial = true`; `mean_null` and `std_null` are then `NaN` for a
non-finite null sample) or if the null sample has zero variance. A
`CLSPError` is thrown for an invalid `sample_size` or `distribution`.

# Examples
```julia
using CLSP, LinearAlgebra
# AP (TM) 3 × 3 with known totals and five noisy known cells, x ≥ 0
X     = [2.0 1 1; 0 3 2; 1 2 3]
cells = [1, 3, 5, 7, 9]                                   # known cells (row by row)
b     = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
         vec(permutedims(X))[cells] .+ [0.2, -0.1, 0.1, 0.0, -0.2]]
model = clsp(problem = "ap", m = 3, p = 3, M = Matrix(1.0I, 9, 9)[cells, :],
             b = b, bounds = (0, nothing))
res   = ttest(model; sample_size = 30, seed = 1, partial = true)   # bootstrap
round.((res.nrmse, res.mean_null, res.p_two_sided); digits = 4)
```
"""
function ttest(model::CLSPModel; reset = false, sample_size = 50,
               seed = nothing, distribution = nothing, partial = false,
               simulate = false)
    _fitted(model, "ttest")
    (sample_size isa Integer && !(sample_size isa Bool) &&
     2 <= sample_size <= typemax(Int32)) ||
        throw(CLSPError("sample_size must be an integer ≥ 2, got " *
                        "$(repr(sample_size))."))
    reset    = _flag(reset, "reset")
    partial  = _flag(partial, "partial")
    simulate = _flag(simulate, "simulate")
    if seed !== nothing
        model.seed = _seed(seed)
        model.rng  = Random.Xoshiro(model.seed)
    end
    distribution === nothing && (distribution = "normal")
    distribution isa AbstractString ||
        throw(CLSPError("Unsupported distribution: $(repr(distribution))."))
    rng     = model.rng
    dist_fn = Dict{String, Function}(
        "normal"  => n -> randn(rng, n),
        "uniform" => n -> 2 .* rand(rng, n) .- 1,
        "laplace" => n -> Random.randexp(rng, n) .- Random.randexp(rng, n)
    )
    dname = lowercase(distribution)
    haskey(dist_fn, dname) ||
        throw(CLSPError("Unsupported distribution: $distribution."))
    k, n = model.C_idx
    if partial && size(model.A, 1) == k
        @warn "No M-block present in A; falling back to full NRMSE t-test."
        partial = false
    end
    key = (sample_size, model.seed, dname, partial, simulate)

    # (t-test) Bootstrap-resampled or simulated NRMSE distribution under H0
    if model.nrmse_ttest_key != key || reset
        model.nrmse_ttest = fill(NaN, sample_size)
        failures          = String[]
        rows              = (k + 1):length(model.b)
        if !simulate                                   # bootstrap
            residuals = !partial ? model.A * model.z .- model.b :
                        model.b[rows] .- model.A[rows, 1:n] * model.z[1:n]
            b         = !partial ? model.b : model.b[rows]
            for q in 1:sample_size
                boot = residuals[rand(rng, 1:length(residuals),
                                      length(residuals))]
                model.nrmse_ttest[q] = _nrmse(boot, b)
            end
        else                                           # Monte Carlo
            tmp = deepcopy(model)
            for q in 1:sample_size
                tmp.b = !partial ? dist_fn[dname](length(model.b)) :
                        vcat(model.b[1:k], dist_fn[dname](length(rows)))
                _refit!(tmp, model)
                model.nrmse_ttest[q] = !partial ? tmp.nrmse :
                                                  tmp.nrmse_partial
                fail = _refit_failure(tmp.status)
                fail === nothing || push!(failures, fail)
            end
        end
        model.nrmse_ttest_key      = key
        model.nrmse_ttest_failures = length(failures)
        isempty(failures) ||
            @warn "ttest(): $(length(failures)) of $sample_size refits " *
                  "failed ($(join(sort(unique(failures)), "; ")))"
    end

    # Return the t-test (NaN p-values if undefined)
    nrmse      = !partial ? model.nrmse : model.nrmse_partial
    nrmse_null = model.nrmse_ttest
    finite     = all(isfinite, nrmse_null)
    mean_null  = finite ? sum(nrmse_null) / length(nrmse_null) : NaN
    std_null   = finite ? _sd(nrmse_null) : NaN
    if !(finite && isfinite(nrmse))
        @warn "The NRMSE is not finite (sd(b) = 0); p-values are undefined " *
              "(nan)."
        p_left = p_right = p_two = NaN
    elseif std_null > 0
        t_stat  = (nrmse - mean_null) / (std_null / sqrt(sample_size))
        p_left  = _tcdf(t_stat, sample_size - 1)
        p_right = 1 - p_left
        p_two   = 2 * _tsf(abs(t_stat), sample_size - 1)
    else
        @warn "The null NRMSE sample has zero variance; p-values are " *
              "undefined (nan)."
        p_left = p_right = p_two = NaN
    end
    (p_one_left  = p_left,
     p_one_right = p_right,
     p_two_sided = p_two,
     nrmse       = nrmse,
     mean_null   = mean_null,
     std_null    = std_null,
     failures    = model.nrmse_ttest_failures)
end

"""
    cv_alpha(model::CLSPModel; alphas = [0, 0.25, 0.5, 0.75, 1], folds = 5,
             seed = nothing, refit = false)

Selects α for the second step by K-fold cross-validation over the `M` rows
(see [Choosing α by
Cross-Validation](https://github.com/econcz/CLSP.jl#choosing-α-by-cross-validation)).
For each fold and each candidate α, the model is refitted without the
held-out rows with the fitted settings (`final`, `r`, `rcond`, `Z`,
`tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`), `b`\\_M of
the held-out rows is predicted by `M`x, and the root mean squared prediction
error (RMSE) is recorded (`length(alphas)`·`folds` refits). `alphas` is a
flat sequence of values in [0, 1]. The candidates between 0 and 1 are
comparable only for the units of the fitted data (see
[Limitations](https://github.com/econcz/CLSP.jl#limitations)). Every fold
fit is checked, a failed one is retried once with Clarabel, and an α with a
failed fold is invalid. `seed` is handled as in `ttest()`. If `refit` is
`true` and the result is informative, the model is refitted in place with
the best α.

**Returns** a named tuple (also stored in `model.cv_alpha_result`): `alpha`
(candidates), `cv_rmse_mean` and `cv_rmse_sd` (mean and standard deviation
of the RMSE over the folds for each α, `NaN` if no refit was made or α is
invalid), `best` (α with the smallest mean RMSE among the valid α; 1 if the
result is not informative; `NaN` if no α or α = 1 is invalid),
`informative`, `reason`, `valid` (whether all folds of each α are valid),
`failures` (vector of the failed fold fits, `(alpha, fold, reason)`, folds
1-based) and `fits` (vector of all fold fits, `(alpha, fold, solver, retry,
valid)`). A `CLSPError` is thrown for a model that is not fitted, invalid
`alphas` or invalid `folds`.

# Examples
```julia
using CLSP, LinearAlgebra
# AP (TM) 3 × 3 with known totals and five noisy known cells, x ≥ 0
X     = [2.0 1 1; 0 3 2; 1 2 3]
cells = [1, 3, 5, 7, 9]                                   # known cells (row by row)
b     = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
         vec(permutedims(X))[cells] .+ [0.2, -0.1, 0.1, 0.0, -0.2]]
model = clsp(problem = "ap", m = 3, p = 3, M = Matrix(1.0I, 9, 9)[cells, :],
             b = b, bounds = (0, nothing))
res   = CLSP.Logging.with_logger(CLSP.Logging.NullLogger()) do  # "not informative"
    cv_alpha(model; folds = 2, seed = 1)
end
res.best, res.informative, res.reason
```
"""
function cv_alpha(model::CLSPModel; alphas = [0, 0.25, 0.5, 0.75, 1],
                  folds = 5, seed = nothing, refit = false)
    _fitted(model, "cv_alpha")
    ((alphas isa AbstractVector || alphas isa Tuple) && !isempty(alphas) &&
     all(a -> a isa Real && !(a isa Bool) && isfinite(a) && 0 <= a <= 1,
         alphas)) ||
        throw(CLSPError("alphas must be a sequence of values in [0, 1], " *
                        "got $(repr(alphas))."))
    (folds isa Integer && !(folds isa Bool) && 2 <= folds <= typemax(Int32)) ||
        throw(CLSPError("folds must be an integer ≥ 2, got $(repr(folds))."))
    refit = _flag(refit, "refit")
    if seed !== nothing
        model.seed = _seed(seed)
        model.rng  = Random.Xoshiro(model.seed)
    end
    alphas  = Float64.(collect(alphas))
    k, n    = model.C_idx
    l       = size(model.A_base, 1) - k                # number of M rows
    bounded = any(isfinite, model.x_lb) || any(isfinite, model.x_ub) ||
              (model.slack_sign && model.S_idx[2] >= model.S_idx[1])
    Z_diag  = _is_diag(model.Z, model.tolerance)
    reason  = l == 0      ? "no M rows" :
              l < folds   ? "fewer M rows ($l) than folds ($folds)" :
              !model.final ? "final is False, α is not used" :
              (!bounded && Z_diag) ?
                "no bounds or slack signs and a diagonal Z, Step 2 returns " *
                "zhat for every α" : nothing

    # (cv_alpha_result) RMSE of the held-out M rows for each fold and alpha
    rmse  = fill(NaN, length(alphas), min(folds, max(l, 1)))
    valid = fill(true, length(alphas))
    fails = NamedTuple[]
    fits  = NamedTuple[]                               # solver log
    if reason === nothing
        tmp   = deepcopy(model)
        perm  = Random.randperm(model.rng, l)          # random folds
        sizes = [l ÷ folds + (f <= l % folds ? 1 : 0) for f in 1:folds]
        ends  = cumsum(sizes)
        for f in 1:folds
            h          = k .+ perm[(ends[f] - sizes[f] + 1):ends[f]]
            keep_rows  = setdiff(1:size(model.A_base, 1), h)
            tmp.A_base = model.A_base[keep_rows, :]
            tmp.b      = model.b[keep_rows]
            for (q, a) in enumerate(alphas)
                retry = nothing                        # Clarabel retry
                err   = nothing
                for kw in ((;), (solver = "CLARABEL",))
                    _refit!(tmp, model; alpha = a, kw...)
                    err = _refit_failure(tmp.status)
                    err === nothing && break
                    retry === nothing &&
                        (retry = string(tmp.status["solver"]) * ": " * err)
                end
                push!(fits, (alpha = a, fold = f,
                             solver = tmp.status["solver"],
                             retry = retry !== nothing ? retry :
                                     tmp.status["retry"],
                             valid = err === nothing))
                if err !== nothing                     # invalid alpha
                    valid[q] = false
                    push!(fails, (alpha = a, fold = f, reason = err))
                    continue
                end
                e = model.b[h] .- model.A_base[h, 1:n] * tmp.z[1:n]
                rmse[q, f] = sqrt(sum(abs2, e) / length(e))
            end
        end
    end
    rmse[.!valid, :] .= NaN                            # no partial scores
    mean_r = [sum(rmse[q, :]) / size(rmse, 2) for q in eachindex(alphas)]
    i_one  = argmax([valid[q] ? alphas[q] : -Inf for q in eachindex(alphas)])
    isempty(fails) ||
        @warn "cv_alpha(): α = [$(join(_pyfloat.(alphas[.!valid]), ", "))] " *
              "invalid, $(length(fails)) failed fold fits " *
              "($(join(sort(unique([v.reason for v in fails])), "; ")))"
    if reason === nothing && count(valid) < 2
        reason = !any(valid) ? "no valid α" : "one valid α"
    end
    # scale of b_M: ties if RMSE = 0
    s_b  = l > 0 ? sqrt(sum(abs2, model.b[k .+ (1:l)]) / l) : 0.0
    tie(v) = model.tolerance * max(abs(v), s_b)
    fin  = filter(!isnan, mean_r)
    if reason === nothing &&
       maximum(abs.(fin .- mean_r[i_one])) <= tie(mean_r[i_one])
        reason = "all α give the same predictions"
    end
    best = if reason !== nothing &&
              (!any(valid) || any(v -> v.alpha == 1, fails))
               NaN
           elseif reason !== nothing
               1.0
           elseif mean_r[i_one] <= minimum(fin) + tie(minimum(fin))
               alphas[i_one]
           else
               alphas[argmin(replace(mean_r, NaN => Inf))]
           end
    reason === nothing ||
        @warn "cv_alpha() is not informative ($reason); best = " *
              _pyfloat(best)

    # Refit with the best alpha and return the result
    if refit && reason === nothing
        solve!(model; final = model.final, alpha = best, r = model.r_max)
    end
    result = (alpha        = alphas,
              cv_rmse_mean = mean_r,
              cv_rmse_sd   = [_sd(rmse[q, :]) for q in eachindex(alphas)],
              best         = best,
              informative  = reason === nothing,
              reason       = reason === nothing ? "smallest mean RMSE" :
                                                  reason,
              valid        = valid,
              failures     = fails,
              fits         = fits)
    model.cv_alpha_result = result
    result
end
