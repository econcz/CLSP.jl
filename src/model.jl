const VecF = Vector{Float64}
const MatF = Matrix{Float64}

"""
    CLSPModel

A CLSP (Convex Least Squares Programming) model: the specification, the settings and the results of the two-step estimator (pyclsp: the `CLSP` object, rclsp: the `"clsp"` object). Created by [`clsp`](@ref) and refitted by [`solve!`](@ref); the diagnostics [`corr`](@ref), [`ttest`](@ref) and [`cv_alpha`](@ref) store their results in it.

# Fields

The model returned by `clsp()` is a mutable struct; its fields have the
names of the attributes of the pyclsp class:

| Field | Content |
|---|---|
| `A`, `A_base` | design matrix [`C` `S` 0; `M` 0 `Q`], where `Q` is empty (`r` = 1) or diag(−sign(e\\_M)) (`r` > 1), and the same matrix without `Q`, from which every refit starts |
| `spec` | inputs of the fit specification (a `Dict{Symbol, Any}`): `problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal` |
| `C_idx`, `S_idx` | size (rows, columns) of the `C` block, and the column range (first, last) (1-based) of the `S` block in `A` (empty if last < first) |
| `b`, `Z` | right-hand side and projector |
| `rcond`, `tolerance`, `cond_tolerance`, `iteration_limit`, `final`, `alpha`, `bounds`, `slack_sign`, `scale` | settings of the fit (`bounds` as supplied; `cond_tolerance` `nothing` for the internal cutoff) |
| `x_lb`, `x_ub` | normalized lower and upper bounds on `x` (−`Inf`/`Inf` if unbounded) |
| `zhat`, `zhat0` | first-step estimate and the unbounded first-step estimate `A`\\_k⁺`b` (for the final `Q` if `r` > 1), the anchor of the second step |
| `r`, `r_max` | number of refinement iterations performed and requested |
| `rank`, `sv_discarded` | effective rank of `A`·`Z` (of `A`·`Z`·D if `scale` is `true`) and the singular values at or below the cutoff (empty if none) |
| `fixed`, `fixed_at` | `Vector{Bool}` over `z` of the components in the final working set of the first step (fixed at a bound; a free component can also end at a bound), and the first-step pass at which each was fixed (0 = free) |
| `z`, `x`, `y` | final solution (equal to `zhat` if the second step is disabled or falls back), its variable part (`m` × `p` matrix or column vector) and its slack part (the `S` slacks followed by the residual slacks of `Q`) |
| `rho` | smallest residual norm ‖`b` − w*‖₂ within the numerical range of `A` under the bounds (`nothing` if `final = false`) |
| `residual` | ‖`b` − `A``z`‖₂ of the returned `z` with the original `A` |
| `status` | `Dict{String, Any}`: `"step1"`, `"rho"`, `"final"`, `"solver"`, `"retry"`, `"polish"`, `"tol_v"`, `"kkt_error"`, `"scale"`, `"bound_error"`, `"eq_error"` (see Example 11; `"solver"`, `"retry"`, `"polish"` and `"tol_v"` are `nothing` if the second step is skipped) |
| `kappaC`, `kappaB`, `kappaA` | spectral κ() of C\\_canon, of `A`·C\\_canon⁺ and of `A` |
| `nrmse`, `nrmse_partial`, `r2_partial` | NRMSE of the full system, NRMSE and R² of the `M` block (`NaN` without `M` rows) |
| `z_lower`, `z_upper`, `x_lower`, `x_upper`, `y_lower`, `y_upper` | heuristic condition-weighted sensitivity bands, `z` ∓ \\|`z`\\|·κ(`A`)·‖`b` − `A``z`‖₂ / ‖`b`‖₂; no statistical coverage is implied |
| `seed`, `rng` | random seed of the Monte Carlo and bootstrap diagnostics (*123456789*) and the generator (`Random.Xoshiro`) seeded with it |
| `rmsa`, `rmsa_i`, …, `rmsa_failures`, `nrmse_ttest`, `nrmse_ttest_key`, `nrmse_ttest_failures`, `cv_alpha_result` | results of the diagnostics, stored in the model by `corr()`, `ttest()` and `cv_alpha()` |

A model is displayed as `x`, `y` and the main statuses; `CLSPModel()`
creates an empty model for `canonize!()` or `solve!()`.
"""
mutable struct CLSPModel
    A                    :: Union{Nothing, MatF}       # design, [C|S;M|Q]
    A_base               :: Union{Nothing, MatF}       # design without Q
    spec                 :: Union{Nothing, Dict{Symbol, Any}}
    C_idx                :: Union{Nothing, Tuple{Int, Int}}
    S_idx                :: Union{Nothing, Tuple{Int, Int}}
    b                    :: Union{Nothing, VecF}       # right-hand side
    Z                    :: Union{Nothing, MatF}       # B-D subspace matrix
    rcond                :: Union{Bool, Float64}       # regularization
    tolerance            :: Float64                    # tolerance
    cond_tolerance       :: Union{Nothing, Float64}    # cutoff of kappa
    iteration_limit      :: Int                        # limit  of iterations
    bounds               :: Any                        # bounds on x
    x_lb                 :: Union{Nothing, VecF}       # lower bounds on x
    x_ub                 :: Union{Nothing, VecF}       # upper bounds on x
    slack_sign           :: Bool                       # S slacks ≥ 0
    scale                :: Bool                       # column scaling
    r                    :: Int                        # number of iterations
    r_max                :: Int                        # requested iterations
    zhat                 :: Union{Nothing, VecF}       # first-step estimate
    zhat0                :: Union{Nothing, VecF}       # unbounded estimate
    rank                 :: Union{Nothing, Int}        # effective rank of A·Z
    sv_discarded         :: Union{Nothing, VecF}       # discarded sing. values
    fixed                :: Union{Nothing, Vector{Bool}}
    fixed_at             :: Union{Nothing, Vector{Int}}
    final                :: Bool                       # inclusion of Step 2
    alpha                :: Union{Nothing, Float64}    # regularization (α)
    z                    :: Union{Nothing, VecF}       # final solution
    rho                  :: Union{Nothing, Float64}    # min. residual norm
    residual             :: Union{Nothing, Float64}    # residual norm of z
    status               :: Union{Nothing, Dict{String, Any}}
    x                    :: Union{Nothing, MatF}       # variable part of z
    y                    :: Union{Nothing, VecF}       # slack part of z
    kappaC               :: Float64                    # spectral κ(C_canon)
    kappaB               :: Float64                    # spectral κ(B^(r))
    kappaA               :: Float64                    # spectral κ(A^(r))
    rmsa                 :: Union{Nothing, Float64}    # total RMSA
    rmsa_i               :: VecF                       # list of row RMSA
    rmsa_dkappaC         :: VecF                       # list of Δκ(C)
    rmsa_dkappaB         :: VecF                       # list of Δκ(B)
    rmsa_dkappaA         :: VecF                       # list of Δκ(A)
    rmsa_dnrmse          :: VecF                       # list of ΔNRMSE
    rmsa_dzhat           :: VecF                       # list of Δ‖zhat‖_2
    rmsa_dz              :: VecF                       # list of Δ‖z‖_2
    rmsa_dx              :: VecF                       # list of Δ‖x‖_F|2
    rmsa_failures        :: Int                        # failed refits
    r2_partial           :: Float64                    # R^2   for the M block
    nrmse                :: Float64                    # NRMSE for A
    nrmse_partial        :: Float64                    # NRMSE for the M block
    nrmse_ttest          :: VecF                       # list of NRMSE
    nrmse_ttest_key      :: Any                        # key of nrmse_ttest
    nrmse_ttest_failures :: Int                        # failed refits
    cv_alpha_result      :: Any                        # result of cv_alpha()
    z_lower              :: Union{Nothing, VecF}       # lower band
    z_upper              :: Union{Nothing, VecF}       # upper band
    x_lower              :: Union{Nothing, MatF}       # lower band
    x_upper              :: Union{Nothing, MatF}       # upper band
    y_lower              :: Union{Nothing, VecF}       # lower band
    y_upper              :: Union{Nothing, VecF}       # upper band
    seed                 :: Int                        # Monte Carlo
    rng                  :: Random.AbstractRNG         # generator of seed
end

"""
    CLSPModel()

An empty (unfitted) CLSP model with the default settings.
"""
CLSPModel() = CLSPModel(
    nothing, nothing, nothing, nothing, nothing, nothing, nothing,
    false, sqrt(eps(Float64)), nothing, 50, nothing, nothing, nothing, false, false,
    0, 1, nothing, nothing, nothing, nothing, nothing, nothing, true,
    nothing, nothing, nothing, nothing, nothing, nothing, nothing,
    NaN, NaN, NaN, nothing, Float64[], Float64[], Float64[], Float64[],
    Float64[], Float64[], Float64[], Float64[], 0, NaN, NaN, NaN,
    Float64[], nothing, 0, nothing, nothing, nothing, nothing, nothing,
    nothing, nothing, 123456789, Random.Xoshiro(123456789))

function Base.show(io::IO, ::MIME"text/plain", model::CLSPModel)
    if model.z === nothing
        print(io, "<CLSP: z=nothing, x=nothing, y=nothing>")
        return
    end
    println(io, "<CLSP>")
    println(io, "x:")
    show(io, MIME"text/plain"(), model.x)
    println(io)
    println(io, "y:")
    show(io, MIME"text/plain"(), model.y)
    if model.status !== nothing
        s = model.status
        print(io, "\nstatus: step1 = ", s["step1"], ", final = ", s["final"],
              ", solver = ", something(s["solver"], "nothing"))
    end
end
Base.show(io::IO, model::CLSPModel) =
    print(io, model.z === nothing ? "CLSPModel(unfitted)" :
              "CLSPModel(z = $(length(model.z)) coefficients)")
