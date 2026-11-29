"""
    CLSPSummary

Summary of a fitted CLSP model, returned by [`summary`](@ref): the stored
settings and statistics (without matrices), indexable by name
(`s["nrmse"]`); its display prints the Estimator Configuration, Numerical
Stability and Goodness of Fit tables.
"""
struct CLSPSummary
    values::Dict{String, Any}
end
Base.getindex(s::CLSPSummary, key::AbstractString) = s.values[key]
Base.haskey(s::CLSPSummary, key::AbstractString) = haskey(s.values, key)
Base.keys(s::CLSPSummary) = keys(s.values)

_stats(v) = (v === nothing || isempty(v) || all(isnan, v)) ?
            (min = NaN, max = NaN, mean = NaN, sd = NaN) :
            (f = filter(!isnan, collect(Float64, vec(v)));
             (min = minimum(f), max = maximum(f), mean = sum(f) / length(f),
              sd = _sd(f)))

"""
    summary(model::CLSPModel)

`summary()` (or its alias `summarize()`) returns a `CLSPSummary`: the
estimator configuration, numerical stability, and goodness of fit
statistics, indexable by name (`s["nrmse"]`; `inverse` (*"Bott-Duffin"* or
*"Moore-Penrose"*), `rcond`, `tolerance`, `iteration_limit`, `slack_sign`,
`scale`, `r`, `r_max`, `rank`, `final`, `alpha`, `rho`, `residual`,
`status`, `kappaC`, `kappaB`, `kappaA`, `r2_partial`, `nrmse`,
`nrmse_partial`, the RMSA block after `corr()`, the bands reduced to min,
max, mean and sd, `seed`, `x_bounds` (*"none"*, *"[lo, hi]"* or the ranges
of the lower and upper bounds) and `n_fixed` (number of components of z
fixed at a bound in the first step)). Its display shows the tables of
Examples 1 and 5, including *Bounds (x)*, *Slack sign (S ≥ 0)*, *Column
scaling*, *Fixed variables* and `rank`, and *Step 2 retry* if the fit
retried Step 2 with Clarabel.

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
s     = summary(model)
s["nrmse"], s["n_fixed"]
```
"""
function Base.summary(model::CLSPModel)
    keys = ("rcond", "tolerance", "iteration_limit", "slack_sign", "scale",
            "r", "r_max", "rank", "final", "alpha", "rho", "residual",
            "status", "kappaC", "kappaB", "kappaA", "rmsa", "rmsa_i",
            "rmsa_dkappaC", "rmsa_dkappaB", "rmsa_dkappaA", "rmsa_dnrmse",
            "rmsa_dzhat", "rmsa_dz", "rmsa_dx", "rmsa_failures",
            "r2_partial", "nrmse", "nrmse_partial", "z_lower", "z_upper",
            "x_lower", "x_upper", "y_lower", "y_upper", "seed")
    out = Dict{String, Any}(k => getfield(model, Symbol(k)) for k in keys)
    if model.zhat !== nothing
        Z = model.Z
        out["inverse"] = Z !== nothing &&
                         !_allclose(Z, Matrix(1.0I, size(Z)...);
                                    atol = model.tolerance,
                                    rtol = model.tolerance) ?
                         "Bott-Duffin" : "Moore-Penrose"
        out["x_bounds"] = model.bounds === nothing ? "none" :
            (all(model.x_lb .== model.x_lb[1]) &&
             all(model.x_ub .== model.x_ub[1])) ?
            "[$(_g(model.x_lb[1])), $(_g(model.x_ub[1]))]" :
            "lb∈[$(_g(minimum(model.x_lb))), $(_g(maximum(model.x_lb)))], " *
            "ub∈[$(_g(minimum(model.x_ub))), $(_g(maximum(model.x_ub)))]"
        out["n_fixed"]  = model.fixed === nothing ? 0 : count(model.fixed)
    end
    if model.rmsa !== nothing
        for key in ("rmsa_i", "rmsa_dkappaC", "rmsa_dkappaB", "rmsa_dkappaA",
                    "rmsa_dnrmse", "rmsa_dzhat", "rmsa_dz", "rmsa_dx")
            out[key] = _stats(out[key])
        end
    end
    if model.z !== nothing
        for key in ("z_lower", "z_upper", "x_lower", "x_upper", "y_lower",
                    "y_upper")
            out[key] = _stats(out[key])
        end
    end
    CLSPSummary(out)
end

# summarize(): the name of pyclsp
summarize(model::CLSPModel) = summary(model)

_pad(s, width; left = true) =
    (n = max(0, width - textwidth(s)); left ? s * " "^n : " "^n * s)

function _fmt(x, width::Int = 10)
    x === nothing && return _pad("nothing", width; left = false)
    (x isa AbstractString || x isa Bool || x isa Integer) &&
        return _pad(string(x), width; left = false)
    x isa Real || return _pad(string(x), width; left = false)
    isnan(x) && return _pad("NaN", width; left = false)
    dp    = max(3, width ÷ 2 - 1)
    ep    = max(2, dp - 1)
    fixed = Printf.format(Printf.Format("%.$(dp)f"), x)
    (abs(x) >= 10.0^(-(dp + 1)) && abs(x) < 10.0^(width - dp) &&
     length(fixed) <= width) ||
        return _pad(Printf.format(Printf.Format("%.$(ep)e"), x), width;
                    left = false)
    _pad(fixed, width; left = false)
end

function _print(io, x::CLSPSummary, attributes, base = "", labels = nothing)
    for (q, attr) in enumerate(attributes)
        key = base * attr
        haskey(x, key) || continue
        v   = x[key]
        lab = (labels === nothing ? attr : labels[q]) * ":"
        if v isa NamedTuple && keys(v) == (:min, :max, :mean, :sd)
            println(io, "  ", _pad(lab, 14), "  min=", _fmt(v.min),
                    "  max=", _fmt(v.max), "  mean=", _fmt(v.mean),
                    "  sd=", _fmt(v.sd))
        else
            println(io, "  ", _pad(lab, 20), " ",
                    _pad(_fmt(v), 15; left = false))
        end
    end
end

function Base.show(io::IO, ::MIME"text/plain", x::CLSPSummary)
    println(io, "Estimator Configuration:")
    _print(io, x, ("inverse", "r", "tolerance", "final", "alpha"), "",
           ("Generalized inverse", "Iterations (r)", "Tolerance",
            "Final correction", "Regularization (α)"))
    st = x["status"]
    if st !== nothing && st["retry"] !== nothing
        println(io, "  ", _pad("Step 2 retry:", 20), " ",
                _fmt(st["retry"], 15))
    end
    _print(io, x, ("x_bounds", "slack_sign", "scale", "n_fixed"), "",
           ("Bounds (x)", "Slack sign (S ≥ 0)", "Column scaling",
            "Fixed variables"))
    println(io, "\nNumerical Stability:")
    _print(io, x, ("kappaC", "kappaB", "kappaA", "rank"))
    if x["rmsa"] !== nothing
        _print(io, x, ("rmsa",))
        _print(io, x, ("i", "dkappaC", "dkappaB", "dkappaA", "dnrmse",
                       "dzhat", "dz", "dx"), "rmsa_")
    end
    println(io, "\nGoodness of Fit:")
    _print(io, x, ("r2_partial", "nrmse", "nrmse_partial"))
    _print(io, x, ("z_lower", "z_upper", "x_lower", "x_upper", "y_lower",
                   "y_upper"))
end
Base.show(io::IO, x::CLSPSummary) = show(io, MIME"text/plain"(), x)
