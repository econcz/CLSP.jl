using CLSP
using LinearAlgebra
using Logging
using Test

include("reference.jl")

quiet(f) = with_logger(f, NullLogger())
rel(a, b) = maximum(abs.(a .- b) ./ (1 .+ abs.(b)); init = 0.0)

@testset "CLSP.jl" begin

@testset "pyclsp 5.0.0 reference fits" begin
    for (id, kw, ref) in REFERENCE
        m = quiet(() -> clsp(; kw...))
        # Elastic Net (Clarabel, an iterative solver): its accuracy
        tol = kw.alpha == 0.5 && ref.solver == "CLARABEL" ? 1e-6 : 1e-7
        @test rel(m.z, ref.z) < tol
        @test rel([m.rho, m.residual], [ref.rho, ref.residual]) < 1e-7
        @test m.status["final"]  == ref.final
        @test m.status["solver"] == ref.solver
    end
end

@testset "AP (TM) table with x ≥ 0" begin
    m = clsp(problem = "ap", m = 3, p = 3, b = [6, 5, 6, 3, 6, 8],
             bounds = (0, nothing))
    x = [10 19 25; 7 16 22; 10 19 25] ./ 9
    @test size(m.x) == (3, 3)
    @test maximum(abs.(m.x .- x)) < 1e-12
    @test maximum(abs.(vec(sum(m.x; dims = 2)) .- [6, 5, 6])) < 1e-12
    @test maximum(abs.(vec(sum(m.x; dims = 1)) .- [3, 6, 8])) < 1e-12
    @test m.status["step1"]  == "converged"
    @test m.status["solver"] == "none (anchor feasible)"
    @test m.rank == 5 && isempty(m.y)
    # grouped totals: sums of row pairs and column pairs
    g = clsp(problem = "ap", m = 4, p = 4, i = 2, j = 2, b = [10, 6, 7, 9])
    @test g.C_idx == (4, 16)
    @test abs(sum(g.x[1:2, :]) - 10) < 1e-10
    @test abs(sum(g.x[:, 3:4]) - 9) < 1e-10
end

@testset "bounds, slack signs and the zero diagonal" begin
    C = [1.0 1.0 1.0; 1.0 -1.0 0.0]
    m = clsp(C = C, b = [1.0, 2.0], bounds = (0, 1))
    @test all(-1e-12 .<= m.z .<= 1 + 1e-12)
    @test m.status["bound_error"] <= m.status["tol_v"]
    # cell-specific bounds (one pair per column), also as a matrix
    m2 = clsp(C = C, b = [1.0, 2.0], bounds = [(0, 1), (-1, 0), (0, nothing)])
    m3 = clsp(C = C, b = [1.0, 2.0], bounds = [0 1; -1 0; 0 Inf])
    @test m2.z ≈ m3.z
    # S_11 = +1 encodes ≤ with a non-negative slack (a least-squares row:
    # exact on its feasible side)
    s = clsp(C = [1.0 1.0], S = fill(1.0, 1, 1), M = [1.0 0.0; 0.0 1.0],
             b = [1.0, 0.2, 0.3], slack_sign = true)
    @test s.y[1] >= -1e-12 && abs(sum(s.x) + s.y[1] - 1) < 1e-9
    @test s.status["final"] == "optimal"
    # a zero diagonal: soft model rows vs exact zeros via bounds
    soft = clsp(problem = "ap", m = 3, p = 3, b = [6, 5, 6, 3, 6, 8],
                zero_diagonal = true, bounds = (0, nothing))
    @test all(diag(soft.x) .< 1.0)
    lohi = [(r == c ? (0, 0) : (0, nothing)) for r in 1:3 for c in 1:3]
    hard = clsp(problem = "ap", m = 3, p = 3, b = [6, 5, 6, 3, 6, 8],
                bounds = lohi)
    @test all(diag(hard.x) .== 0)
end

@testset "Step 2, α and the solvers" begin
    C = [1.0 2.0]
    # the anchor zhat0 = (1, 2) violates x₁ ≤ 0.5: a solver is used
    for (a, s) in ((1.0, "OSQP"), (0.5, "CLARABEL"), (0.0, "CLARABEL"))
        m = clsp(C = C, b = [5.0], bounds = [(0, 0.5), (0, nothing)],
                 alpha = a)
        @test m.status["final"] == "optimal"
        @test m.status["solver"] == s
        @test abs(m.z[1] + 2 * m.z[2] - 5) < 1e-7
    end
    # without bounds, z = zhat (a feasible anchor, no solver)
    u = clsp(C = C, b = [5.0])
    @test u.status["solver"] == "none (anchor feasible)" && u.z ≈ u.zhat
    # final = false skips Step 2
    f = clsp(C = C, b = [5.0], final = false)
    @test f.status["final"] == "skipped" && f.rho === nothing
    # a user solver
    c = clsp(C = C, b = [5.0], bounds = [(0, 0.5), (0, nothing)],
             solver = "clarabel")
    @test c.status["solver"] == "CLARABEL"
    # an empty design: the clipped anchor is the exact minimizer
    e = clsp(C = zeros(0, 3), M = zeros(0, 3), b = Float64[],
             bounds = (1.0, 2.0))
    @test e.z == [1.0, 1.0, 1.0]
    @test e.status["solver"] == "none (no equality rows)"
end

@testset "refits, r > 1, Z and scaling" begin
    C = [1.0 2.0 0.5; 0.0 1.0 1.0]
    M = [1.0 1.0 1.0; 2.0 0.0 1.0]
    m = clsp(C = C, M = M, b = [3.0, 2.0, 2.5, 2.0])
    solve!(m; b = [1.0, 1.0, 1.0, 1.0])
    n = clsp(C = C, M = M, b = [1.0, 1.0, 1.0, 1.0])
    @test m.z ≈ n.z
    r = clsp(C = C, M = M, b = [3.0, 2.0, 2.5, 2.0], r = 3)
    @test r.r_max == 3 && 1 <= r.r <= 3
    Z = Diagonal([1.0, 1.0, 0.0])
    z = clsp(C = C, M = M, b = [3.0, 2.0, 2.5, 2.0], Z = Matrix(Z))
    @test z.z[3] == 0.0
    # the estimate does not depend on the units of C, M and b with scale
    a = clsp(C = C, M = M, b = [3.0, 2.0, 2.5, 2.0], bounds = (0, nothing),
             scale = true)
    b = clsp(C = 1e6 .* C, M = 1e6 .* M, b = 1e6 .* [3.0, 2.0, 2.5, 2.0],
             bounds = (0, nothing), scale = true)
    @test rel(a.z, b.z) < 1e-7
end

@testset "errors" begin
    @test_throws CLSPError clsp(problem = "ap", m = 2.5, p = 2, b = ones(4))
    @test_throws CLSPError clsp(problem = "ap", m = 3, p = 3, i = 2,
                                b = ones(6))
    @test_throws CLSPError clsp(C = [1.0 1.0], b = [1.0], bounds = (2, 1))
    # m·p beyond typemax(Int): a shape mismatch, not an integer overflow
    @test_throws CLSPError clsp(C = ones(1, 1), b = [1.0], m = 2^32, p = 2^32)
    @test_throws CLSPError clsp(C = [1.0 1.0], b = [1.0], alpha = 2)
    @test_throws CLSPError clsp(C = [1.0 1.0], b = [1.0], alpha = [0, 1])
    @test_throws CLSPError clsp(C = [1.0 1.0], b = [1.0], rcond = 1.5)
    @test_throws CLSPError clsp(C = [1.0 1.0], b = [1.0], Z = [1.0 1.0;
                                                              0.0 1.0])
    @test_throws CLSPError clsp(C = [1.0 1.0], b = [1.0, 2.0])
    @test_throws CLSPError clsp(C = [1.0, 1.0], b = [1.0])
    @test_throws CLSPError clsp(C = [1.0 NaN], b = [1.0])
    @test_throws CLSPError clsp(problem = "cmls", C = [1.0 1.0], b = [1.0])
    @test_throws CLSPError clsp(b = [1.0])
    e = try
        clsp(problem = "ap", m = 0, p = 2, b = ones(4))
    catch err
        err
    end
    @test e isa CLSPError && e.message == "m must be a positive whole number."
end

@testset "corr" begin
    C = [1.0 2.0 0.5; 0.0 1.0 1.0; 1.0 -1.0 2.0]
    M = [1.0 1.0 1.0; 2.0 0.0 1.0]
    m = clsp(C = C, M = M, b = [3.0, 2.0, 1.0, 2.5, 2.0],
             bounds = (0, nothing))
    @test rel(m.z, [0.5550193050193057, 1.0830115830115836,
                    0.8088803088803087]) < 1e-9
    c = corr(m)
    @test abs(c.rmsa - 0.475594865605671) < 1e-12
    @test rel(c.rmsa_i, [0.545544725589981, 0.5824823725107175,
                         0.2041241452319315]) < 1e-12
    @test rel(c.rmsa_dkappaA, [-0.16848433385560124, 1.130080063420698,
                               1.210971167335059]) < 1e-9
    @test rel(c.rmsa_dnrmse, [-0.07858594703023095, -0.05248441336002954,
                              -0.14283520365055127]) < 1e-9
    @test rel(c.rmsa_dx, [0.06772304465852153, -0.04838870542724405,
                          0.03875126279757879]) < 1e-9
    @test c.constraint == [1, 2, 3] && c.failures == 0
    @test corr(m; threshold = 0.5).constraint == [1, 2]
    @test_throws CLSPError corr(m; threshold = NaN)
end

@testset "ttest" begin
    C = [1.0 2.0 0.5; 0.0 1.0 1.0]
    M = [1.0 1.0 1.0; 2.0 0.0 1.0; 0.5 1.0 0.0]
    m = clsp(C = C, M = M, b = [3.0, 2.0, 2.5, 2.0, 1.0],
             bounds = (0, nothing))
    t1 = ttest(m; sample_size = 30, seed = 1)
    t2 = ttest(m; sample_size = 30, seed = 1, reset = true)
    @test t1 == t2                                     # reproducible
    @test 0 <= t1.p_two_sided <= 1 && t1.p_one_left + t1.p_one_right ≈ 1
    @test length(m.nrmse_ttest) == 30
    s = quiet(() -> ttest(m; sample_size = 10, simulate = true, seed = 2,
                          partial = true, distribution = "laplace"))
    @test s.failures == 0 && isfinite(s.mean_null)
    @test_throws CLSPError ttest(m; sample_size = 1)
    @test_throws CLSPError ttest(m; distribution = "cauchy")
    # sd(b) = 0: the NRMSE is Inf and the p-values are NaN (a warning)
    z = clsp(C = [1.0 1.0], M = [1.0 0.0], b = [1.0, 1.0])
    r = @test_logs (:warn, r"not finite") ttest(z; sample_size = 5)
    @test isnan(r.p_two_sided)
end

@testset "cv_alpha" begin
    C = [1.0 1.0 1.0 1.0]
    M = Matrix(1.0I, 4, 4)
    b = [4.0, 0.9, 1.2, 0.8, 1.3]
    # not informative without bounds (Step 2 returns zhat for every α)
    u = clsp(C = C, M = M, b = b)
    r = @test_logs (:warn, r"not informative") cv_alpha(u; folds = 2)
    @test !r.informative && r.best == 1.0
    # with bounds: one fit per fold and α
    m = clsp(C = C, M = M, b = [4.0, 2.5, -0.5, 1.2, 0.8],
             bounds = (0, nothing))
    c = quiet(() -> cv_alpha(m; folds = 2, seed = 1))
    @test length(c.fits) == 2 * 5 && all(c.valid)
    @test c.best in c.alpha
    @test m.cv_alpha_result === c
    @test_throws CLSPError cv_alpha(m; folds = 1)
    @test_throws CLSPError cv_alpha(m; alphas = [0.5, 2.0])
end

@testset "summary" begin
    m = clsp(problem = "ap", m = 2, p = 2, b = [3, 2, 1, 4],
             bounds = (0, nothing))
    s = summary(m)
    @test s["inverse"] == "Moore-Penrose" && s["x_bounds"] == "[0, inf]"
    @test s["n_fixed"] == count(m.fixed)
    @test s["z_lower"].min <= s["z_upper"].max
    out = sprint(show, MIME"text/plain"(), s)
    @test occursin("Estimator Configuration:", out)
    @test occursin("Goodness of Fit:", out)
    @test summarize(m)["nrmse"] == m.nrmse
    @test occursin("<CLSP>", sprint(show, MIME"text/plain"(), m))
end

@testset "regressions of the 1.0.0 release check" begin
    # equal bounds on a rank-deficient table (the free set has rank 5)
    E  = Matrix{Float64}(I, 9, 9)
    C9 = [kron(I(3), ones(1, 3)); kron(ones(1, 3), I(3)); E[[2, 4, 9], :]]
    B9 = [(0.0, Inf) for _ in 1:9]
    B9[2] = (2.0, 2.0); B9[4] = (1.0, 1.0); B9[9] = (3.0, 3.0)
    m = clsp(C = C9, b = [6, 5, 6, 3, 6, 8, 2, 1, 3], bounds = B9)
    @test maximum(abs.(m.z .- [7/6, 2, 17/6, 1, 11/6, 13/6, 5/6, 13/6, 3])) <
          1e-9 && m.status["step1"] == "converged"
    # a masked column with bounds (polish on a rank-zero free set)
    m = clsp(C = [1.0 2.0], b = [-1.0], bounds = [(-0.4, Inf), (-Inf, 2.0)],
             Z = [1.0 0.0; 0.0 0.0])
    @test maximum(abs.(m.z .- [-0.4, 0.0])) < 1e-10 &&
          m.status["final"] == "optimal"
    # huge integers: r is accepted, seeds raise CLSPError
    @test clsp(C = [1.0 2.0], b = [5.0], r = 1e30).r >= 1
    m = clsp(C = [1.0 1.0], M = [1.0 0.0; 0.0 1.0], b = [1.0, 1.0, 2.0],
             bounds = (0, nothing))
    @test_throws CLSPError ttest(m; seed = big(10)^30)
    @test_throws CLSPError cv_alpha(m; folds = 2, seed = big(10)^30)
    # a genuine small singular value of the free set (fixing z₃ leaves the
    # ratio 1e-9) is kept: the feasible witness [1e9, 1 - 1e9, 0] fits b.
    # Step 1 (zhat) fits to roundoff; z within 1e-5, as in pyclsp (the Lasso
    # of Clarabel at coefficients of 1e9: 1.3e-6 in pyclsp)
    A  = [1.0 1.0 0.0; 1e-9 0.0 1.0]
    for scale in (false, true), a in (0.0, 0.5, 1.0)
        m = quiet(() -> clsp(C = A, b = [1.0, 1.0], alpha = a, scale = scale,
                             bounds = [(nothing, nothing), (nothing, nothing),
                                       (0.0, 0.0)]))
        @test norm(A * m.zhat .- 1.0) <= 1e-6 && norm(A * m.z .- 1.0) <= 1e-5
    end
    # a genuine direction under large fixed offsets (the witness
    # [H - w, w, -H, -v], w = (v + 1)/d, fits b exactly)
    d = 2.0^-27; H = 2.0^44; v = d * H / 2
    A7 = [1.0 1.0 1.0 0.0; 0.0 d 0.0 1.0]
    for scale in (false, true), r in (1, 2)
        m = quiet(() -> clsp(C = A7, b = [0.0, 1.0], scale = scale, r = r,
                             bounds = [(nothing, nothing), (nothing, nothing),
                                       (-H, -H), (-v, -v)], final = false))
        @test norm(A7 * m.zhat .- [0.0, 1.0]) <= 1e-6
    end
    # Step 1 in tiny units (pyclsp: 5.7e-8 relative)
    u  = 1e-12
    A8 = u .* [1.0 1.0 0.0; 1e-9 0.0 1.0]
    m  = quiet(() -> clsp(C = A8, b = u .* [1.0, 1.0], final = false,
                          bounds = [(nothing, nothing), (nothing, nothing),
                                    (0.0, 0.0)]))
    @test norm(A8 * m.zhat .- u) / u <= 1e-6
    # a single variable at its bound
    m = clsp(C = reshape([1.0, 2.0], 2, 1), b = [-1.0, -1.0],
             bounds = (0, nothing))
    @test abs(m.z[1]) < 1e-12 && abs(m.residual - sqrt(2)) < 1e-12
end


@testset "1.0.1: failed refit, corr() cutoff, surplus RHS, units" begin
    m = clsp(C = reshape([1.0], 1, 1), b = [2.0])
    @test_throws CLSPError solve!(m; C = reshape([1.0], 1, 1), b = [99.0],
                                  Z = reshape([2.0], 1, 1))
    @test m.b == [2.0] && m.z ≈ [2.0] && m.residual == 0.0
    e = try; clsp(C = reshape([1.0], 1, 1), b = [1.0],
                  Z = reshape([2.0], 1, 1)); catch e; e; end
    @test occursin("not symmetric and idempotent", sprint(showerror, e))
    @test solve!(m; b = [3.0]).z ≈ [3.0]
    C  = diagm([1.0, 1e-8, 1e-10])
    m  = clsp(C = C, b = ones(3), cond_tolerance = 1e-6)
    @test m.cond_tolerance == 1e-6
    ref = [clsp(C = C[setdiff(1:3, i), :], b = ones(2),
                cond_tolerance = 1e-6).kappaA - m.kappaA for i in 1:3]
    @test corr(m).rmsa_dkappaA ≈ ref
    @test clsp(C = C, b = ones(3)).cond_tolerance === nothing
    @test_throws CLSPError clsp(problem = "ap", m = 2, p = 2,
                                b = [1.0, 1, 1, 1, 999], zero_diagonal = true)
    m  = clsp(problem = "ap", m = 2, p = 2, b = [1.0, 1, 1, 1],
              zero_diagonal = true)
    @test length(m.b) == 6 && all(m.b[5:6] .== 0)
    rng = CLSP.Random.Xoshiro(5)
    C   = rand(rng, 4, 6); b = C * rand(rng, 6)
    ref = clsp(C = C, b = b, bounds = (0, nothing))
    for s in (1e-9, 1e9)
        @test isapprox(vec(clsp(C = C, b = b .* s, bounds = (0, nothing)).x) ./ s,
                       vec(ref.x); atol = 1e-8)
    end
    # the projector check is absolute (rtol = 1e-5 accepted Z = 0.999995)
    @test_throws CLSPError clsp(C = reshape([1.0], 1, 1), b = [1.0],
                                Z = reshape([0.999995], 1, 1), tolerance = 1e-12)
    P = [1.0 1.0; 1.0 -1.0; 0.0 2.0]
    Z = P * ((P' * P) \ P')
    m = clsp(C = Matrix(1.0I, 3, 3), b = [1.0, 2, 3], Z = Z)
    @test isapprox(vec(m.z), Z * [1.0, 2, 3]; atol = 1e-8)
end

end
