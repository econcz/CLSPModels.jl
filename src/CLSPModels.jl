"""
    CLSPModels

Convex Least Squares Programming (CLSP), a two-step estimator for
underdetermined, ill-posed or structurally constrained least-squares
problems A·z = b with A = [C S 0; M 0 Q]. Step 1 is a pseudoinverse estimate
(Moore–Penrose or Bott–Duffin) on the numerical range of A, iterated if
r > 1 and computed by bounded-variable least squares if `bounds` or
`slack_sign` are set; Step 2 is a convex correction (Lasso, Ridge or Elastic
Net) around the unbounded Step 1 estimate. All rows of A are least-squares
rows; only the bounds on x and the signs of the slacks are enforced exactly.

Every tolerance of a row or a variable is componentwise (in its own terms,
with a floor equal to the rounding error of the quantity computed); a
verified Step 2 solution is polished to the exact minimizer, and blocks of
`A` with no unknown in common are solved apart when their scales differ.

A Julia port of rclsp 3.1.0 (the CLSP 5.1 methodology of pyclsp 5.1.0);
see [`clsp`](@ref), [`solve!`](@ref), [`corr`](@ref), [`ttest`](@ref),
[`cv_alpha`](@ref) and [`summary`](@ref).
"""
module CLSPModels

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
include("polish_en.jl")
include("solve.jl")
include("diagnostics.jl")
include("summary.jl")

end # module CLSPModels
