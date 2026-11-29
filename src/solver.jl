################################################################################
# Step 1: bounded-variable least squares (Lawson–Hanson, Stark–Parker)
################################################################################
# Solve min ‖b - A·z‖₂ s.t. lb ≤ z ≤ ub, verified by the KKT conditions;
# `free` marks the components in the subspace of Z, U is the basis of the
# range of A_k and tol_b the bound tolerance (per column or a scalar)
function _bvls(A::AbstractMatrix, b::AbstractVector, lb::AbstractVector,
               ub::AbstractVector, free::AbstractVector{Bool},
               tolerance::Real, iteration_limit::Int = 50,
               U = nothing; tol_b = nothing)
    n        = size(A, 2)
    U        = U === nothing ? Matrix{Float64}(I, size(A, 1), size(A, 1)) : U
    var      = free .& (lb .< ub)                      # movable components
    # free set
    F        = var .& (isinf.(lb) .| isinf.(ub) .| ((lb .< 0) .& (ub .> 0)))
    z        = [free[j] ? min(max(0.0, lb[j]), ub[j]) : 0.0 for j in 1:n]
    for j in 1:n                                       # feasible start
        if var[j] && !F[j]
            z[j] = abs(lb[j]) <= abs(ub[j]) ? lb[j] : ub[j]
        end
    end
    fixed_at = [free[j] && !F[j] ? 1 : 0 for j in 1:n]
    tol_b    = tol_b === nothing ?                     # units of u
               fill(tolerance * max(1.0, maximum(abs, b; init = 0.0)), n) :
               (tol_b isa Real ? fill(Float64(tol_b), n) : collect(tol_b))
    # scale of A'(Az - b)
    s_g      = any(!=(0), b) ? opnorm_fro(A) * _norm2(b) : opnorm_fro(A)^2
    tol_g    = tolerance * min(max(1.0, maximum(abs, A' * b; init = 0.0)),
                               s_g)
    # column lengths and their ratio to the longest column
    c_n      = vec(sqrt.(sum(abs2, A; dims = 1)))
    c_max    = max(maximum(c_n; init = 0.0), floatmin(Float64))
    c_w      = [c > 0 ? c / c_max : 1.0 for c in c_n]
    # gradient per unit length of column j, relative to the longest column
    grad(z)  = (A' * (A * z .- b)) ./ c_w
    e_kkt(z, g) = maximum((!var[j] ? 0.0 : z[j] <= lb[j] ? -g[j] :
                           z[j] >= ub[j] ? g[j] : abs(g[j]) for j in 1:n);
                          init = 0.0)                  # largest violation
    visited  = Set{String}()
    reason   = "iteration_limit"
    broke    = false
    k_rel    = 0
    n_pass   = 0
    for outer n_pass in 1:max(1, iteration_limit)
        # least-squares step on F, up to the first blocking bound
        while any(F)
            zs     = copy(z)
            zs[F]  = _pinv(U' * A[:, F]) * (U' * (b .- A[:, .!F] * z[.!F]))
            lo     = F .& (zs .< lb .- tol_b)
            hi     = F .& (zs .> ub .+ tol_b)
            if !any(lo .| hi)
                z[F] = clamp.(zs[F], lb[F], ub[F])
                break
            end
            t      = fill(Inf, n)
            t[lo]  = (lb[lo] .- z[lo]) ./ (zs[lo] .- z[lo])
            t[hi]  = (ub[hi] .- z[hi]) ./ (zs[hi] .- z[hi])
            t_min  = max(0.0, minimum(t))
            hit    = t .<= t_min + tolerance           # blocking bounds
            z[F]   = clamp.(z[F] .+ t_min .* (zs[F] .- z[F]), lb[F], ub[F])
            z[hit .& lo]  = lb[hit .& lo]
            z[hit .& hi]  = ub[hit .& hi]
            F[hit]        .= false
            fixed_at[hit] .= n_pass
        end
        # KKT conditions, else release the largest violation
        g   = grad(z)
        kkt = [(var[j] && !F[j] && z[j] == lb[j]) ? -g[j] :
               (var[j] && !F[j] && z[j] == ub[j]) ?  g[j] : -Inf
               for j in 1:n] .- tol_g
        if !any(kkt .> 0)
            e_z = e_kkt(z, g)                          # full KKT check
            e_z <= tol_g &&
                return (z = z, fixed = free .& .!F, fixed_at = fixed_at,
                        status = "converged", kkt_error = e_z)
            reason = _sprintf("KKT error %.3e > tol_g = %.3e", e_z, tol_g)
            broke  = true
            break
        end
        k_rel           = argmax(kkt)
        F[k_rel]        = true
        fixed_at[k_rel] = 0
        key             = join(vcat(string.(Int.(F)),
                                    [F[j] ? "0" : string(z[j]) for j in 1:n]),
                               ",")
        if key in visited
            reason          = "cycle"
            F[k_rel]        = false                    # last feasible point
            fixed_at[k_rel] = n_pass
            broke           = true
            break
        end
        push!(visited, key)
    end
    if !broke
        F[k_rel]        = false                        # last feasible point
        fixed_at[k_rel] = n_pass
    end
    e_z = e_kkt(z, grad(z))

    # Clarabel bounded least squares on the movable components, else the
    # last feasible point (scipy's BVLS in pyclsp)
    out = try
        iv          = findall(var)
        fb          = _bvls_fallback(A[:, var], b .- A[:, .!var] * z[.!var],
                                     lb[var], ub[var], tolerance, U;
                                     s_x = tol_b[var] ./ tolerance)
        z_s         = copy(z)
        z_s[var]    = clamp.(fb.x, lb[var], ub[var])
        e_s         = e_kkt(z_s, grad(z_s))
        e_s > tol_g &&
            error(_sprintf("KKT error %.3e > tol_g = %.3e", e_s, tol_g))
        fixed       = free .& .!var
        fixed[iv[fb.active .!= 0]] .= true
        fa          = copy(fixed_at)
        fa[fixed .& (fa .== 0)] .= n_pass + 1
        fa[.!fixed] .= 0
        (z = z_s, fixed = fixed, fixed_at = fa, status = "bvls fallback",
         kkt_error = e_s)
    catch e
        e isa InterruptException && rethrow()
        sprint(showerror, e)
    end
    if !(out isa AbstractString)
        @warn "Bounded least-squares active set did not converge " *
              "($reason); using Clarabel BVLS"
        return out
    end
    @warn "Bounded least-squares active set did not converge ($reason; " *
          "Clarabel BVLS: $out); the last feasible estimate is kept"
    (z = z, fixed = free .& .!F, fixed_at = fixed_at,
     status = "not converged: " * reason, kkt_error = e_z)
end

opnorm_fro(A) = _norm2(A)

# bounded least squares by Clarabel, snapped to the bounds and re-solved on
# the free set; the program is solved in v = x / s_x with the rows divided
# by f_r, so that Clarabel's absolute tolerances (1e-12) apply to an order-1
# problem
function _bvls_fallback(A::AbstractMatrix, b::AbstractVector,
                        lb::AbstractVector, ub::AbstractVector,
                        tolerance::Real, U = nothing; s_x = nothing)
    n   = size(A, 2)
    U   = U === nothing ? Matrix{Float64}(I, size(A, 1), size(A, 1)) : U
    s_x = s_x === nothing ? ones(n) : collect(Float64, s_x)
    s_x[.!isfinite.(s_x) .| (s_x .<= 0)] .= 1.0
    if n > 0 && all(abs.(s_x .- s_x[1]) .<= 1e-12 * s_x[1]) && s_x[1] >= 1
        s_x = ones(n)
    end
    As  = A .* s_x'                                    # A·diag(s_x)
    f_r = max(_norm2(b), _norm2(As))
    (!isfinite(f_r) || f_r <= 0 || (f_r >= 1 && all(s_x .== 1))) &&
        (f_r = 1.0)
    jm  = JuMP.Model(Clarabel.Optimizer)
    JuMP.set_silent(jm)
    for (k, v) in ("tol_gap_abs" => 1e-12, "tol_gap_rel" => 1e-12,
                   "tol_feas" => 1e-12, "max_iter" => 500)
        JuMP.set_attribute(jm, k, v)
    end
    JuMP.@variable(jm, x[1:n])
    for j in 1:n
        isfinite(lb[j]) && JuMP.@constraint(jm, x[j] >= lb[j] / s_x[j])
        isfinite(ub[j]) && JuMP.@constraint(jm, x[j] <= ub[j] / s_x[j])
    end
    r = (As ./ f_r) * x .- b ./ f_r
    JuMP.@objective(jm, Min, sum(r[i]^2 for i in eachindex(r)))
    JuMP.optimize!(jm)
    st = _status(jm)
    st in ("optimal", "optimal_inaccurate") || error("status $st")
    xv    = clamp.(s_x .* JuMP.value.(x), lb, ub)
    tol_x = tolerance .* max.(s_x, maximum(abs, xv[isfinite.(xv)];
                                           init = 0.0))
    at_lb = isfinite.(lb) .& (xv .- lb .<= tol_x)
    at_ub = isfinite.(ub) .& (ub .- xv .<= tol_x) .& .!at_lb
    xv[at_lb] = lb[at_lb]
    xv[at_ub] = ub[at_ub]
    F = .!(at_lb .| at_ub)
    if any(F)                                          # exact free part
        x_r    = copy(xv)
        x_r[F] = _lstsq(U' * A[:, F], U' * (b .- A[:, .!F] * xv[.!F]))
        if all(isfinite, x_r) && all(x_r[F] .>= lb[F] .- tol_x[F]) &&
           all(x_r[F] .<= ub[F] .+ tol_x[F])
            xv = clamp.(x_r, lb, ub)
        end
    end
    (x = xv, active = [isfinite(lb[j]) && xv[j] == lb[j] ? -1 :
                       isfinite(ub[j]) && xv[j] == ub[j] ?  1 : 0
                       for j in 1:n])
end

################################################################################
# Step 2: the convex program and the α = 1 polish
################################################################################
# CVXPY's names of the solution statuses
function _status(jm)
    t = JuMP.termination_status(jm)
    t == JuMP.MOI.OPTIMAL           && return "optimal"
    t == JuMP.MOI.ALMOST_OPTIMAL    && return "optimal_inaccurate"
    t == JuMP.MOI.LOCALLY_SOLVED    && return "optimal"
    t == JuMP.MOI.INFEASIBLE        && return "infeasible"
    t == JuMP.MOI.DUAL_INFEASIBLE   && return "unbounded"
    t == JuMP.MOI.ALMOST_INFEASIBLE && return "infeasible_inaccurate"
    t in (JuMP.MOI.ITERATION_LIMIT, JuMP.MOI.TIME_LIMIT) &&
        return "user_limit"
    lowercase(string(t))
end

const _SOLVERS = Dict{String, Any}("OSQP"     => OSQP.Optimizer,
                                   "CLARABEL" => Clarabel.Optimizer)

# min f(z - u0) s.t. A·z = w, lb ≤ z ≤ ub, solved with `solver` in v = z / s_u
# (of order 1); the minimizer is that of the problem in z
function _step2_solve(A::AbstractMatrix, w::AbstractVector,
                      u0::AbstractVector, lb::AbstractVector,
                      ub::AbstractVector, alpha::Real, solver::AbstractString,
                      args = Dict{String, Any}(); f_b::Real = 1.0,
                      s_u::Real = 1.0)
    haskey(_SOLVERS, solver) ||
        error("The solver $solver is not installed (OSQP or CLARABEL).")
    n  = size(A, 2)
    jm = JuMP.Model(_SOLVERS[solver])
    JuMP.set_silent(jm)
    for (k, v) in args
        JuMP.set_attribute(jm, string(k), v)
    end
    JuMP.@variable(jm, v[1:n])
    d = [v[j] - u0[j] / s_u for j in 1:n]              # u = D⁻¹·z
    if alpha < 1                                       # |d| ≤ t (Lasso, EN)
        JuMP.@variable(jm, t[1:n])
        JuMP.@constraint(jm, [j = 1:n], t[j] >= d[j])
        JuMP.@constraint(jm, [j = 1:n], t[j] >= -d[j])
    end
    if alpha == 0                                      # Lasso
        JuMP.@objective(jm, Min, sum(t))
    elseif alpha == 1                                  # Ridge
        JuMP.@objective(jm, Min, sum(d[j]^2 for j in 1:n))
    else                                               # Elastic Net / s_u
        JuMP.@objective(jm, Min, (1 - alpha) * sum(t) +
                                 alpha * s_u * sum(d[j]^2 for j in 1:n))
    end
    # rows rescaled to order 1, small and large
    A_v = A .* (s_u / f_b)                             # A·z = A_v·v
    JuMP.@constraint(jm, A_v * v .== w ./ f_b)
    for j in 1:n
        isfinite(lb[j]) && JuMP.@constraint(jm, v[j] >= lb[j] / s_u)
        isfinite(ub[j]) && JuMP.@constraint(jm, v[j] <= ub[j] / s_u)
    end
    JuMP.optimize!(jm)
    st = _status(jm)
    (status = st,
     value  = JuMP.has_values(jm) ? s_u .* JuMP.value.(v) : nothing)
end

# Polish a Step 2 solution u (α = 1): fix the components within `tol_set`
# (then `tolerance`) of a finite bound and project u0 onto A·u = w on the
# free set; keep the result if its bound violation, ‖A·u - w‖₂ and the KKT
# sign violation are ≤ `tolerance` and its objective ‖u - u0‖₂² exceeds
# that of u by at most `tol_f`
function _polish(A, U, w, u0, u, lb, ub, tolerance, tol_set;
                 tol_eq = tolerance, tol_f = 0.0)
    u_s   = collect(Float64, u)
    f_max = sum(abs2, u_s .- u0) + tol_f               # not worse than u
    B     = U' * A                                     # A in the U_k basis
    for tol_s in (tol_set, tolerance)
        # active set and the projection on F; a near-null direction of
        # B[:, F] can move u_F far along it, so the objective is checked
        at_lb  = isfinite.(lb) .& (u_s .- lb .<= tol_s)
        at_ub  = isfinite.(ub) .& (ub .- u_s .<= tol_s) .& .!at_lb
        F      = .!(at_lb .| at_ub)                    # free set
        Iset   = .!F .& (lb .< ub)                     # sign conditions
        u_p    = [at_lb[j] ? lb[j] : at_ub[j] ? ub[j] : u_s[j]
                  for j in eachindex(u_s)]
        B_F    = B[:, F]
        sv     = _svd(B_F)
        k_F    = sv.S .> maximum(size(B_F)) * eps(Float64) *
                         maximum(sv.S; init = 0.0)     # cutoff of _pinv
        U_F    = sv.U[:, k_F]
        V_F    = sv.V[:, k_F]
        P_inv  = (V_F ./ sv.S[k_F]') * U_F'
        u_p[F] = u0[F] .+ P_inv * (U' * (w .- A[:, .!F] * u_p[.!F]) .-
                                   B_F * u0[F])
        u_c    = clamp.(u_p, lb, ub)                   # verify the clipped
        (maximum(vcat(lb .- u_p, u_p .- ub, 0.0)) > tolerance ||
         _norm2(A * u_c .- w) > tol_eq || sum(abs2, u_c .- u0) > f_max) &&
            continue
        # bound multipliers mu = h - G·t ≥ 0 (t: free equality multipliers)
        y      = P_inv' * (u_p[F] .- u0[F])            # u_F - u0_F = P'·y
        N      = _null_space(Matrix(U_F'))             # B_F'·N = 0
        s      = [at_lb[j] ? 1.0 : -1.0 for j in eachindex(u_s)][Iset]
        h      = s .* (u_p .- u0 .- B' * y)[Iset]
        G      = s .* (B[:, Iset]' * N)
        t_lp   = zeros(size(N, 2))
        if any(Iset) && size(N, 2) > 0 && minimum(h) < -tolerance
            t_lp = _polish_lp(G, h, t_lp)
        end
        maximum(vcat(G * t_lp .- h, 0.0)) <= tolerance &&
            return (u = u_c, polished = true)
    end
    (u = collect(Float64, u), polished = false)
end

# min max(-mu): min s subject to G·t - s ≤ h, s ≥ 0 (HiGHS)
function _polish_lp(G::AbstractMatrix, h::AbstractVector, t0::AbstractVector)
    try
        jm = JuMP.Model(HiGHS.Optimizer)
        JuMP.set_silent(jm)
        JuMP.@variable(jm, t[1:size(G, 2)])
        JuMP.@variable(jm, s >= 0)
        JuMP.@constraint(jm, G * t .- s .<= h)
        JuMP.@objective(jm, Min, s)
        JuMP.optimize!(jm)
        _status(jm) == "optimal" ? JuMP.value.(t) : t0
    catch e
        e isa InterruptException && rethrow()
        t0
    end
end
