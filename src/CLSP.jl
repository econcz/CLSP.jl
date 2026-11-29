"""
    CLSP

Convex Least Squares Programming (CLSP): a two-step estimator for
underdetermined, ill-posed or structurally constrained least-squares
problems, A·z = b with A = [C | S; M | Q]. Step 1 is a pseudoinverse
estimate (Moore–Penrose or Bott–Duffin), optionally refined and bounded;
Step 2 is a convex correction (Lasso, Ridge or Elastic Net) around it.

A Julia port of rclsp 3.0.0 (the CLSP 5.0 methodology of pyclsp 5.0.0);
see [`clsp`](@ref), [`solve!`](@ref), [`corr`](@ref),
[`ttest`](@ref), [`cv_alpha`](@ref) and [`summary`](@ref).
"""
module CLSP

using LinearAlgebra
using Printf
using Random
import Logging
import Statistics
import SpecialFunctions
import JuMP
import OSQP
import Clarabel
import HiGHS

export CLSPError, CLSPModel, CLSPSummary, clsp, solve!, canonize!, corr,
       ttest, cv_alpha, summarize, as_dict

include("errors.jl")
include("model.jl")
include("utils.jl")
include("canonize.jl")
include("solver.jl")
include("solve.jl")
include("diagnostics.jl")
include("summary.jl")

end # module CLSP
