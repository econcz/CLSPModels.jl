const VecF = Vector{Float64}
const MatF = Matrix{Float64}

"""
    CLSPModel

A CLSP (Convex Least Squares Programming) model: the specification, the
settings and the results of the two-step estimator (pyclsp: the `CLSP`
object; rclsp: the `"clsp"` object). It is created by [`clsp`](@ref) and
refitted by [`solve!`](@ref); the diagnostics [`corr`](@ref),
[`ttest`](@ref) and [`cv_alpha`](@ref) store their results in it, and
[`summary`](@ref) summarizes it.

# Fields

The model is a mutable struct whose fields have the names of the attributes
of the pyclsp class.

- `A`, `A_base`: the design matrix [`C` `S` 0; `M` 0 `Q`], where `Q` is
  empty (`r` = 1) or diag(−sign(e\\_M)) (`r` > 1), and the same matrix
  without `Q`, from which every refit starts.
- `spec`: the inputs of the fit specification (a `Dict{Symbol, Any}`):
  `problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal`.
- `C_idx`, `S_idx`: the size (rows, columns) of the `C` block, and the
  1-based column range (first, last) of the `S` block in `A` (empty if
  last < first).
- `b`, `Z`: the right-hand side and the projector.
- `rcond`, `tolerance`, `cond_tolerance`, `iteration_limit`, `final`,
  `alpha`, `bounds`, `slack_sign`, `scale`: the settings of the fit
  (`bounds` as supplied; `cond_tolerance` is `nothing` for the internal
  cutoff). `cond_tolerance` is reused by the refits of `corr()`, `ttest()`
  and `cv_alpha()`, so that the condition numbers of the deletion fits and
  of a `cv_alpha(model; refit = true)` use the cutoff of the baseline.
- `solver_args`: the solver options of the fit (a `Dict{Symbol, Any}`:
  `:solver`, upper-cased, and the solver settings passed as keywords; empty
  if none were given), reused by the refits of `corr()`, `ttest()` and
  `cv_alpha()`; at an α with another default solver (OSQP for α = 1,
  Clarabel for α < 1), only if `solver` was given, since the settings of one
  solver (e.g. OSQP's `eps_abs`) are rejected by another. Options that the
  solver of a refit rejects by their name (Clarabel: a field of its settings
  that does not exist; OSQP ignores an unknown name) are dropped for the
  refits, and `solver` is kept; other errors (e.g. for a value out of range)
  still make the refits fail.
- `x_lb`, `x_ub`: the normalized lower and upper bounds on `x` (−`Inf` and
  `Inf` if unbounded).
- `zhat`, `zhat0`: the first-step estimate and the unbounded first-step
  estimate `A`\\_k⁺`b` (for the final `Q` if `r` > 1), the anchor of the
  second step.
- `r`, `r_max`: the number of refinement iterations performed and
  requested.
- `rank`, `sv_discarded`: the effective rank of `A`·`Z` (the rank of
  `A`\\_k; of `A`·`Z`·D if `scale` is `true`; of a model split into blocks,
  the sum over the blocks) and the singular values at or below the cutoff,
  treated as zero, padded with zeros to min(m, n) − `rank` values (m × n the
  size of `A`·`Z`; empty if `rank` = min(m, n), e.g. for a tall matrix of
  full column rank, also with exact zero rows appended, which are left out
  of `A`\\_k).
- `fixed`, `fixed_at`: a `Vector{Bool}` over `z` that marks the final
  working set of the first step (the components fixed at a bound by the
  active-set method or, after a fallback, by the Clarabel fallback), and the
  pass at which each component was fixed (0 = free). The working set is not
  the set of binding bounds: a free component can also end at a bound.
- `z`, `x`, `y`: the final solution (equal to `zhat` if the second step is
  disabled or falls back), its variable part (an `m` × `p` matrix, or a
  matrix of one column) and its slack part (the `S` slacks followed by the
  residual slacks of `Q`).
- `rho`: ‖`b` − w\\*‖₂, the smallest residual norm of the retained system
  `A`\\_k (after the cutoff `rcond`) under the bounds (`nothing` if
  `final = false`; an exact zero row adds b\\_i² to ρ²).
- `residual`: ‖`b` − `A`z‖₂ of the returned `z` with the original `A`; it
  equals `rho` (up to solver accuracy) unless singular values were
  discarded. Both norms (like `eq_error`, the NRMSE, the partial R² and the
  sensitivity bands) are computed without overflow or underflow, each vector
  scaled by the power of 2 of its largest entry.
- `status`: a `Dict{String, Any}` with the keys `"step1"`
  (*"converged"*, *"bvls fallback"* or *"not converged: <reason>"*),
  `"rho"` (*"pinv"*, *"bvls"* or *"skipped"*), `"final"` (the solver
  status, *"fallback: <reason>"* or *"skipped"*), `"solver"` (the solver
  used, *"none (anchor feasible)"* or *"none (no equality rows)"*),
  `"retry"` (the reasons of the Step 2 retries, separated by "; "),
  `"polish"` (whether the Step 2 solution was polished: on its active set
  for α = 1, by the exact polish for every α with a diagonal `Z`),
  `"tol_v"` (the solution-space tolerance), `"kkt_error"` (the KKT violation
  of Step 1), `"scale"`, `"bound_error"` (the largest bound violation of
  `z`) and `"eq_error"` (‖`A`\\_k z − w\\*‖₂); `"solver"`, `"retry"`,
  `"polish"`, `"tol_v"` and `"eq_error"` are `nothing` if the second step is
  skipped. Of a model split into blocks, the statuses of the blocks are
  combined (see [`clsp`](@ref), *Returns*).
- `kappaC`, `kappaB`, `kappaA`: the spectral condition numbers κ() of
  C\\_canon, of `A`·C\\_canon⁺ and of `A`, with the cutoff `cond_tolerance`
  (not `rcond`).
- `nrmse`, `nrmse_partial`, `r2_partial`: the NRMSE of the full system and
  the NRMSE and R² of the `M` block (`NaN` without `M` rows; an NRMSE is
  `Inf` and R² is `NaN` if sd(`b`) = 0, for the partial statistics if
  sd(`b`\\_M) = 0).
- `z_lower`, `z_upper`, `x_lower`, `x_upper`, `y_lower`, `y_upper`:
  heuristic condition-weighted sensitivity bands,
  `z` ∓ |`z`|·κ(`A`)·‖`b` − `A`z‖₂ / ‖`b`‖₂; no statistical coverage is
  implied.
- `seed`, `rng`: the random seed of the bootstrap and Monte Carlo
  diagnostics (*123456789*) and the generator (`Random.Xoshiro`) seeded
  with it, used by `ttest()` and `cv_alpha()` and reset by their `seed`.
- `rmsa`, `rmsa_i`, `rmsa_dkappaC`, `rmsa_dkappaB`, `rmsa_dkappaA`,
  `rmsa_dnrmse`, `rmsa_dzhat`, `rmsa_dz`, `rmsa_dx`, `rmsa_failures`: the
  results of `corr()`.
- `nrmse_ttest`, `nrmse_ttest_key`, `nrmse_ttest_failures`: the null sample
  of `ttest()`, the settings it was drawn with and the number of failed
  refits.
- `cv_alpha_result`: the result of `cv_alpha()`.

The results of the diagnostics are cleared by every fit.

# Construction and display

`CLSPModel()` creates an empty (unfitted) model with the default settings,
for [`canonize!`](@ref) or [`solve!`](@ref); `clsp(; kwargs...)` is
`solve!(CLSPModel(); kwargs...)`. A model is displayed as `x`, `y` and the
main statuses (with the MIME type *text/plain*) or as
`CLSPModel(z = <n> coefficients)` in compact form.

# See also

[`clsp`](@ref), [`solve!`](@ref), [`canonize!`](@ref), [`summary`](@ref),
[`corr`](@ref), [`ttest`](@ref), [`cv_alpha`](@ref)

# Examples

```julia
using CLSPModels
model = clsp(problem = "ap", m = 3, p = 3, b = [6, 5, 6, 3, 6, 8],
             bounds = (0, nothing))
model.x, model.rank, model.rho, model.status["step1"], model.C_idx
```
"""
mutable struct CLSPModel
    A                    :: Union{Nothing, MatF}       # design [C S 0; M 0 Q]
    A_base               :: Union{Nothing, MatF}       # design without Q
    spec                 :: Union{Nothing, Dict{Symbol, Any}}
    C_idx                :: Union{Nothing, Tuple{Int, Int}}
    S_idx                :: Union{Nothing, Tuple{Int, Int}}
    b                    :: Union{Nothing, VecF}       # right-hand side
    Z                    :: Union{Nothing, MatF}       # projector (Bott–Duffin)
    rcond                :: Union{Bool, Float64}       # cutoff of A_k
    tolerance            :: Float64                    # tolerance
    cond_tolerance       :: Union{Nothing, Float64}    # cutoff of kappa
    iteration_limit      :: Int                        # limit of iterations
    bounds               :: Any                        # bounds on x
    x_lb                 :: Union{Nothing, VecF}       # lower bounds on x
    x_ub                 :: Union{Nothing, VecF}       # upper bounds on x
    slack_sign           :: Bool                       # S slacks ≥ 0
    scale                :: Bool                       # column scaling
    solver_args          :: Dict{Symbol, Any}          # solver, its options
    r                    :: Int                        # number of iterations
    r_max                :: Int                        # requested iterations
    zhat                 :: Union{Nothing, VecF}       # first-step estimate
    zhat0                :: Union{Nothing, VecF}       # unbounded estimate
    rank                 :: Union{Nothing, Int}        # effective rank of A·Z
    sv_discarded         :: Union{Nothing, VecF}       # sing. values ≤ cutoff
    fixed                :: Union{Nothing, Vector{Bool}}
    fixed_at             :: Union{Nothing, Vector{Int}}
    final                :: Bool                       # inclusion of Step 2
    alpha                :: Union{Nothing, Float64}    # regularization (α)
    z                    :: Union{Nothing, VecF}       # final solution
    rho                  :: Union{Nothing, Float64}    # ‖b − w*‖₂ under bounds
    residual             :: Union{Nothing, Float64}    # residual norm of z
    status               :: Union{Nothing, Dict{String, Any}}
    x                    :: Union{Nothing, MatF}       # variable part of z
    y                    :: Union{Nothing, VecF}       # slack part of z
    kappaC               :: Float64                    # spectral κ(C_canon)
    kappaB               :: Float64                    # spectral κ(A·C_canon⁺)
    kappaA               :: Float64                    # spectral κ(A)
    rmsa                 :: Union{Nothing, Float64}    # total RMSA
    rmsa_i               :: VecF                       # list of row RMSA
    rmsa_dkappaC         :: VecF                       # list of Δκ(C)
    rmsa_dkappaB         :: VecF                       # list of Δκ(B)
    rmsa_dkappaA         :: VecF                       # list of Δκ(A)
    rmsa_dnrmse          :: VecF                       # list of ΔNRMSE
    rmsa_dzhat           :: VecF                       # list of Δ‖zhat‖_2
    rmsa_dz              :: VecF                       # list of Δ‖z‖_2
    rmsa_dx              :: VecF                       # list of Δ‖x‖
    rmsa_failures        :: Int                        # failed refits
    r2_partial           :: Float64                    # R² of the M block
    nrmse                :: Float64                    # NRMSE of the system
    nrmse_partial        :: Float64                    # NRMSE of the M block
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
    seed                 :: Int                        # seed of the diagnostics
    rng                  :: Random.AbstractRNG         # generator of seed
end

"""
    CLSPModel()

An empty (unfitted) CLSP model with the default settings: `rcond = false`,
`tolerance` = sqrt(eps(Float64)), `iteration_limit` = 50, `final = true`,
`slack_sign = false`, `scale = false`, no bounds, no solver options and the
seed 123456789 of the diagnostics. Pass it to [`canonize!`](@ref) or
[`solve!`](@ref); [`clsp`](@ref) creates and fits one.
"""
CLSPModel() = CLSPModel(
    nothing, nothing, nothing, nothing, nothing, nothing, nothing,
    false, sqrt(eps(Float64)), nothing, 50, nothing, nothing, nothing, false,
    false, Dict{Symbol, Any}(), 0, 1, nothing, nothing, nothing, nothing,
    nothing, nothing, true, nothing, nothing, nothing, nothing, nothing,
    nothing, nothing,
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
# an extra line to even the total number
