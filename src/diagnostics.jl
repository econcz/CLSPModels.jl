# the fitted settings of `model` for a diagnostic refit at `alpha` (Z and
# scale are kept by the refit itself)
_settings(model::CLSPModel, alpha = model.alpha) =
    (final = model.final, alpha = alpha, r = model.r_max, rcond = model.rcond,
     tolerance = model.tolerance, bounds = model.bounds,
     slack_sign = model.slack_sign, iteration_limit = model.iteration_limit,
     cond_tolerance = model.cond_tolerance)

# the solver and its options of the fit (`solver_args`) for a diagnostic
# refit at `alpha` (empty if none apply): all are reused if `solver` was
# given; without it, only at an α with the default solver of the fit (OSQP
# for α = 1, Clarabel for α < 1): the options of one solver (e.g. eps_abs of
# OSQP) fail in another
function _solver_kw(model::CLSPModel, alpha)
    kw = copy(model.solver_args)
    (haskey(kw, :solver) || (alpha == 1) == (model.alpha == 1)) ? kw :
                                                                  empty(kw)
end

# whether `msg` reports an option that the solver rejects by its name (the
# counterpart of R's "unused argument" and pyclsp's TypeError): Clarabel
# reports an unknown setting as a missing field of its Settings, MOI as an
# unsupported attribute (OSQP ignores an unknown name)
const _REJECTED = r"has no field|UnsupportedAttribute|Unrecognized"
_rejected(msg) = any(m -> m !== nothing && occursin(_REJECTED, string(m)), msg)

# refit `tmp` (its stored A_base and b) with `settings` (see _settings) and
# the solver options `kw`; options that the solver rejects by their name (an
# error or a Step 2 status, e.g. eps_abs given at a fit that called no
# solver and passed to Clarabel) are dropped and `solver` is kept; without
# it, the refit uses the default solvers; other errors (e.g. of a value out
# of range) are not handled; the warnings of the refit are silenced if
# `quiet` (the callers count the failures); returns (model, kw), the refitted
# model and the options used, for the next refit
function _refit!(tmp::CLSPModel, kw, settings; quiet::Bool = true)
    kw    = kw === nothing ? Dict{Symbol, Any}() : kw
    # kw, then `solver` alone, then no options
    tries = Dict{Symbol, Any}[kw]
    any(!=(:solver), keys(kw)) &&
        push!(tries, filter(p -> p.first == :solver, kw))
    isempty(tries[end]) || push!(tries, Dict{Symbol, Any}())
    run(f) = quiet ? Logging.with_logger(f, Logging.NullLogger()) : f()
    for (q, k_w) in enumerate(tries)
        last = q == length(tries)
        ok   = try
            run(() -> solve!(tmp; settings..., k_w...))
            true
        catch e
            (!last && _rejected([sprint(showerror, e)])) || rethrow()
            false
        end
        ok || continue
        (last || !any(!=(:solver), keys(k_w)) ||
         !_rejected([tmp.status["final"], tmp.status["retry"]])) &&
            return (model = tmp, kw = k_w)
    end
end

_fitted(model::CLSPModel, name) =
    (model.A_base === nothing || model.z === nothing) &&
    throw(CLSPError("$name() requires a fitted model."))

"""
    corr(model::CLSPModel; reset = false, threshold = 0)

Compute the structural correlogram of the CLSP constraint system: a
row-deletion sensitivity analysis of the canonical constraint matrix
C\\_canon = [`C` `S` 0], the first k rows of `A`, which evaluates the
marginal effect of each constraint row on numerical stability, angular
alignment and estimator sensitivity.

# Arguments

- `model` (*CLSPModel*): a fitted model (else a `CLSPError`, "corr()
  requires a fitted model.").

# Keywords

- `reset` (*Bool*, default = `false`): if `true`, forces the recomputation
  of all diagnostic values; otherwise, the values stored in the model by an
  earlier call are reused (they are cleared by a new fit). `true` or `false`
  (also 0 or 1), else a `CLSPError`.
- `threshold` (*Real*, default = *0*): if positive, limits the output to the
  constraints with RMSA\\_i ≥ `threshold`. A finite number (else a
  `CLSPError`); it does not change the stored values or `rmsa`.

# Details

For each row i of C\\_canon, `corr()` computes:

- the root mean square alignment RMSA\\_i of row i with all other rows j ≠ i,
  sqrt(Σ\\_{j≠i} cos²(c\\_i, c\\_j) / (k − 1)), where cos(c\\_i, c\\_j) is the
  cosine of the angle between the two rows;
- the changes of the condition numbers κ(`C`), κ(`B`) and κ(`A`) (the
  fields `kappaC`, `kappaB` and `kappaA`) when row i is deleted;
- the effect on the estimate: the changes of `nrmse` and of the norms of
  `zhat`, `z` and `x` (‖x‖₂, the Frobenius norm of the matrix `x` for AP).

Additionally, it computes the total RMSA across all rows,
sqrt(2·Σ\\_{i<j} cos²(c\\_i, c\\_j) / (k·(k − 1))), which summarizes the overall
angular alignment of the constraint block (`NaN` for fewer than two rows).

Each deletion is followed by a refit with the fitted settings (`final`,
`alpha`, `r`, `rcond`, `Z`, `tolerance`, `iteration_limit`, `bounds`,
`slack_sign`, `scale`, `cond_tolerance`) and the solver and its options of
the fit (`solver_args`, see [`clsp`](@ref)), i.e. k refits for k constraint
rows. Options that the solver of a refit rejects by their name (e.g. an OSQP
setting given at a fit that called no solver and passed to Clarabel) are
dropped for the refits, and `solver` is kept; other errors (e.g. for a value
out of range) still make the refits fail. The warnings of the individual
refits are silenced; instead, the refits whose Step 1 did not converge
(neither *"converged"* nor *"bvls fallback"*) or whose Step 2 fell back to
`zhat` are counted and reported by one summary warning with their count and
reasons. Their values are still included. The row norms and the norms of
`zhat`, `z` and `x` are computed without overflow or underflow (each vector
scaled by the power of 2 of its largest entry, exactly).

# Returns

A named tuple of per-row diagnostic values (for the rows selected by
`threshold`):

- `constraint`: the indices of the constraint rows (1-based).
- `rmsa_i`: the values of RMSA\\_i.
- `rmsa_dkappaC`, `rmsa_dkappaB`, `rmsa_dkappaA`: Δκ(`C`), Δκ(`B`) and
  Δκ(`A`) after deleting row i.
- `rmsa_dnrmse`: ΔNRMSE after deleting row i.
- `rmsa_dzhat`, `rmsa_dz`, `rmsa_dx`: Δ‖`zhat`‖₂, Δ‖`z`‖₂ and Δ‖`x`‖ (2-norm
  or Frobenius norm) after deleting row i.
- `rmsa`: the total RMSA (also stored in `model.rmsa`).
- `failures`: the number of failed refits (also stored in
  `model.rmsa_failures`).

The per-row values are stored in the model (`model.rmsa_i`, …) and shown by
[`summary`](@ref) as min, max, mean and sd.

# Warnings and troubleshooting

- `corr(): <N> of <k> refits failed (<reasons>)`

  *N* of the *k* row-deletion refits had a Step 1 that did not converge (*step1:
  …*) or a Step 2 fallback (*final: …*); they are counted in `failures`, and
  their values are still included in the correlogram. Interpret the affected
  rows with care; the causes are those of the warnings of [`clsp`](@ref).

# References

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step
Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*,
*13*(21), 3476. <https://doi.org/10.3390/math13213476>

# See also

[`clsp`](@ref), [`ttest`](@ref), [`cv_alpha`](@ref), [`summary`](@ref),
[`CLSPModel`](@ref)

# Examples

```julia
using CLSPModels, LinearAlgebra
# AP (TM) 3 × 3 with known totals and five noisy known cells, x ≥ 0
X     = [2.0 1 1; 0 3 2; 1 2 3]                     # true table
cells = [1, 3, 5, 7, 9]                             # known cells (row-major)
b     = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
         vec(permutedims(X))[cells] .+ [0.2, -0.1, 0.1, 0.0, -0.2]]
model = clsp(problem = "ap", m = 3, p = 3, M = Matrix(1.0I, 9, 9)[cells, :],
             b = b, bounds = (0, nothing))
cr    = corr(model)                                 # one refit per C row
round.(cr.rmsa_i; digits = 4), round(cr.rmsa; digits = 4), cr.failures
```

```julia
using CLSPModels, Random
# CMLS (RP) with three linear restrictions on β, followed by diagnostics
rng   = Xoshiro(42)
D     = [ones(40) randn(rng, 40, 2)]                # constant, regressors
y     = D * [1.0, 0.7, 0.3] .+ 0.5 .* randn(rng, 40)
C     = [0.0 1 1;                                   # β₂ + β₃ = 1
         1 1 0;                                     # β₁ + β₂ = 1.7
         1 1 1]                                     # β₁ + β₂ + β₃ = 2
model = clsp(problem = "cmls", C = C, M = D, b = [1.0; 1.7; 2.0; y],
             alpha = 1)
cr    = corr(model)
for key in keys(cr)
    println(rpad(key, 13), round.(cr[key]; digits = 4))
end
corr(model; threshold = 0.7).constraint             # rows with RMSA_i ≥ 0.7
```
"""
function corr(model::CLSPModel; reset = false, threshold = 0)
    _fitted(model, "corr")
    reset = _flag(reset, "reset")
    (threshold isa Real && !(threshold isa Bool) && isfinite(threshold)) ||
        throw(CLSPError("threshold must be a finite number."))
    k, p    = model.C_idx
    C_canon = model.A[1:k, :]
    norms   = _row_norms(C_canon)                     # range-safe
    cos2(a, c) = sum((C_canon[a, :] ./ norms[a]) .* (C_canon[c, :] ./
                                                     norms[c]))^2
    # (RMSA) Total RMSA (NaN without a pair of rows)
    if model.rmsa === nothing || reset
        model.rmsa = k < 2 ? NaN :
                     sqrt(sum(cos2(a, c) for a in 1:(k - 1)
                              for c in (a + 1):k) * 2 / k / (k - 1))
    end

    # (RMSA) Row-wise RMSA and the changes of κ, NRMSE and the norms
    if length(model.rmsa_i) != k || reset
        tmp = deepcopy(model)
        kw  = _solver_kw(model, model.alpha)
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
            kw   = _refit!(tmp, kw, _settings(model)).kw
            fail = _refit_failure(tmp.status)
            fail === nothing || push!(failures, fail)
            model.rmsa_i[q]       = k < 2 ? NaN :
                                    sqrt(sum(cos2(q, c) for c in 1:k
                                             if c != q) / (k - 1))
            model.rmsa_dkappaC[q] = tmp.kappaC - model.kappaC
            model.rmsa_dkappaB[q] = tmp.kappaB - model.kappaB
            model.rmsa_dkappaA[q] = tmp.kappaA - model.kappaA
            model.rmsa_dnrmse[q]  = tmp.nrmse  - model.nrmse
            # (range-safe norms; of x, the Frobenius norm)
            model.rmsa_dzhat[q]   = _norm2(tmp.zhat) - _norm2(model.zhat)
            model.rmsa_dz[q]      = _norm2(tmp.z)    - _norm2(model.z)
            model.rmsa_dx[q]      = _norm2(tmp.x)    - _norm2(model.x)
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

# cdf of Student's t with df degrees of freedom (incomplete beta function)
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

Perform a bootstrap or Monte Carlo t-test on the NRMSE statistic of a CLSP
fit. The null sample is either 1) a nonparametric bootstrap of the fitted
residuals, which generates an empirical NRMSE sample, or 2) the NRMSE of
refits with synthetic right-hand sides `b` drawn from a given distribution.
A one-sample t-test then examines whether the mean of the resampled or
simulated NRMSE values equals the observed NRMSE.

# Arguments

- `model` (*CLSPModel*): a fitted model (else a `CLSPError`, "ttest()
  requires a fitted model.").

# Keywords

- `reset` (*Bool*, default = `false`): if `true`, forces the recomputation of
  the null sample. Otherwise, the sample stored in `model.nrmse_ttest` is
  reused unless the model was refitted or another combination of
  `sample_size`, `seed`, `distribution`, `partial` and `simulate` is
  requested.
- `sample_size` (*Integer*, default = *50*): the size of the null sample, an
  integer from 2 to typemax(Int32) (else a `CLSPError`).
- `seed` (*Integer* or `nothing`, default = `nothing`): a random seed in
  [0, typemax(Int)] that overrides the stored one (`model.seed`, *123456789*)
  and resets the generator `model.rng` (`Random.Xoshiro`); without it, the
  generator continues its stream between calls, as in pyclsp. The draws
  differ from those of rclsp and pyclsp and can differ between Julia
  versions.
- `distribution` (*String* or `nothing`, default = `nothing`): the
  distribution of the synthetic `b` vectors, used only if `simulate` is
  `true`: *"normal"* (the default, standard normal), *"uniform"* (on
  [−1, 1)) or *"laplace"* (scale 1), case-insensitive. Another value throws a
  `CLSPError`.
- `partial` (*Bool*, default = `false`): if `true`, the test uses the partial
  NRMSE of the `M` rows: the simulation keeps the `C` entries of `b` and
  draws the `M` entries, and the bootstrap resamples the model-row residual
  e\\_M = `b`\\_M − `M`x. Without `M` rows, a warning is issued and the full
  NRMSE is used.
- `simulate` (*Bool*, default = `false`): if `true`, performs a parametric
  Monte Carlo simulation with synthetic right-hand sides (`sample_size`
  refits with the fitted settings, `cond_tolerance` included, and the solver
  and its options of the fit, as in [`corr`](@ref)); failed refits (Step 1
  not converged, Step 2 fallback) are counted and reported by one summary
  warning. If `false`, a nonparametric bootstrap of the residuals without
  re-estimation is performed.

# Details

The bootstrap resamples the fitted residuals (`A`z − `b`, or e\\_M with
`partial = true`) with replacement and computes the NRMSE of each resample
relative to `b` (or `b`\\_M); their expected sum of squares equals the
observed one, so the null mean is close to the observed NRMSE by
construction, and the test is a check of the resampling variability rather
than a goodness-of-fit test. The simulation (`simulate = true`) replaces `b`
(or only `b`\\_M, with `partial = true`) by draws from the given distribution
and re-estimates the model with the fitted settings; it tests whether the
observed NRMSE equals the mean NRMSE obtained when the right-hand side is
pure noise.

The t-statistic is t = (nrmse − mean\\_null) / (std\\_null / sqrt(n)), with
n = `sample_size` and the sample standard deviation std\\_null, and
T ~ t(n − 1). The test compares the observed value with the mean of the
null sample, not with its spread: its denominator is the Monte Carlo
standard error, which shrinks as `sample_size` grows, so any nonzero
difference becomes significant with enough draws. The p-values are
therefore descriptive.

# Returns

A named tuple with the test results and the statistics of the null sample:

- `p_one_left`: the left-tail p-value P(T ≤ t), small if nrmse < null mean.
- `p_one_right`: the right-tail p-value P(T ≥ t), small if nrmse > null
  mean (computed from the upper tail, not as 1 − `p_one_left`, which is 0
  for a large t).
- `p_two_sided`: the two-sided p-value 2·P(T ≥ |t|).
- `nrmse`: the observed value (`model.nrmse`, or `model.nrmse_partial` with
  `partial = true`).
- `mean_null`, `std_null`: the mean and the standard deviation of the null
  sample.
- `failures`: the number of failed refits (0 for the bootstrap).

The p-values are `NaN`, with one warning, if the observed NRMSE or the null
sample is not finite (sd(`b`) = 0, or sd(`b`\\_M) = 0 for `partial = true`;
`mean_null` and `std_null` are then `NaN` for a non-finite null sample) or
if the null sample has zero variance. A `CLSPError` is thrown for an invalid
`sample_size`, `seed`, `distribution` or flag.

# Warnings and troubleshooting

- `ttest(): <N> of <S> refits failed (<reasons>)`

  *N* of the *S* refits of `simulate = true` had a Step 1 that did not converge
  (*step1: …*) or a Step 2 fallback (*final: …*); they are counted in
  `failures`, and their NRMSE values are still included in the null sample. The
  causes are those of the warnings of [`clsp`](@ref).
- `No M-block present in A; falling back to full NRMSE t-test.`

  `partial = true` for a model without model rows. Use `partial = false`.
- `The NRMSE is not finite (sd(b) = 0); p-values are undefined (nan).`

  The observed NRMSE or a value of the null sample is `Inf`, i.e. sd(`b`) = 0
  (sd(`b`\\_M) = 0 for `partial = true`). This is expected for a constant
  right-hand side; use `residual` instead of the normalized statistics.
- `The null NRMSE sample has zero variance; p-values are undefined (nan).`

  All values of the (finite) null sample are equal, e.g. for an exact fit or a
  bootstrap of equal residuals, so no t-statistic exists. Check the model; no
  test is possible.

# References

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step
Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*,
*13*(21), 3476. <https://doi.org/10.3390/math13213476>

# See also

[`clsp`](@ref), [`corr`](@ref), [`cv_alpha`](@ref), [`summary`](@ref),
[`CLSPModel`](@ref)

# Examples

```julia
using CLSPModels, LinearAlgebra
# AP (TM) 3 × 3 with known totals and five noisy known cells, x ≥ 0
X     = [2.0 1 1; 0 3 2; 1 2 3]                     # true table
cells = [1, 3, 5, 7, 9]                             # known cells (row-major)
b     = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
         vec(permutedims(X))[cells] .+ [0.2, -0.1, 0.1, 0.0, -0.2]]
model = clsp(problem = "ap", m = 3, p = 3, M = Matrix(1.0I, 9, 9)[cells, :],
             b = b, bounds = (0, nothing))
tt    = ttest(model; sample_size = 30, seed = 1)    # bootstrap
round.((tt.nrmse, tt.mean_null, tt.p_two_sided); digits = 4)
# partial NRMSE, simulated M entries (30 refits)
ts    = ttest(model; sample_size = 30, seed = 1, partial = true,
              simulate = true, distribution = "laplace")
round.((ts.nrmse, ts.mean_null, ts.p_two_sided); digits = 4), ts.failures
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

    # (t-test) Null sample of the NRMSE: bootstrap or simulation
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
            kw  = _solver_kw(model, model.alpha)
            for q in 1:sample_size
                tmp.b = !partial ? dist_fn[dname](length(model.b)) :
                        vcat(model.b[1:k], dist_fn[dname](length(rows)))
                kw = _refit!(tmp, kw, _settings(model)).kw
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
        # P(T ≥ t), not 1 - p_left (0 for a large t)
        p_right = _tsf(t_stat, sample_size - 1)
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

Select α of Step 2 by K-fold cross-validation over the `M` rows. The model
rows are split at random into `folds` folds; the constraint rows `C` are
never held out. For each fold and each candidate α, the model is refitted
without the held-out rows, `b`\\_M of the held-out rows is predicted by `M`x
and the root mean squared prediction error (RMSE) is recorded.

# Arguments

- `model` (*CLSPModel*): a fitted model (else a `CLSPError`, "cv\\_alpha()
  requires a fitted model.").

# Keywords

- `alphas` (*AbstractVector* or *Tuple*, default = `[0, 0.25, 0.5, 0.75,
  1]`): the candidate values of α, a non-empty flat sequence of finite
  numbers in [0, 1]; nested sequences, matrices, `Bool` values and values
  out of range throw a `CLSPError`. The candidates between 0 and 1 are
  comparable only within the units of the fitted data (their effect depends
  on the units of x; see *Limitations* in [`clsp`](@ref)).
- `folds` (*Integer*, default = *5*): the number of folds, a whole number ≥ 2
  (else a `CLSPError`). The `M` rows are dealt into folds of sizes that
  differ by at most one.
- `seed` (*Integer* or `nothing`, default = `nothing`): a random seed that
  overrides the stored one and resets the generator `model.rng`, as in
  [`ttest`](@ref); without it, the generator continues its stream. The folds
  differ from those of rclsp and pyclsp and can differ between Julia
  versions.
- `refit` (*Bool*, default = `false`): if `true` and the result is
  informative, the model is refitted in place with the best α and the
  fitted settings (`cond_tolerance` and `solver_args` included; at an α with
  another default solver, the options only if `solver` was given).

# Details

Each fold fit uses the fitted settings (`final`, `r`, `rcond`, `Z`,
`tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`,
`cond_tolerance`) and the solver and its options of the fit (`solver_args`;
options given without `solver` only at an α with the default solver of the
fit, OSQP for α = 1 and Clarabel for α < 1, since the settings of one solver
are rejected by another; options that the solver rejects by their name are
dropped, as in [`corr`](@ref)), i.e. `length(alphas)`·`folds` refits. Every
fold fit is checked: it is valid only if its Step 1 is *"converged"* or
*"bvls fallback"* and its Step 2 is not a fallback to `zhat`. A failed fold
fit is retried once with Clarabel (the reason of the failure is recorded in
`fits`); an α with a failed fold is invalid (`NaN` scores, excluded from the
selection, a warning), so that all compared means rest on the same folds.

The result is not informative (`best` = 1, a warning, no refit) if there are
no `M` rows, fewer `M` rows than folds, `final` is `false`, or no bounds or
slack signs are active and `Z` is diagonal (Step 2 then returns `zhat` for
every α); no fold fits are made in these four cases. After the fold fits,
it is also not informative if all α give the same mean RMSE (within
`tolerance`·max(m₁, rms(`b`\\_M)) of the mean RMSE m₁ of the largest valid α)
or fewer than two α are valid (`best` = `NaN` if no α or α = 1 itself is
invalid).

Otherwise, the largest valid candidate (α = 1 if it is valid) is selected if
its mean RMSE lies within `tolerance`·max(m, rms(`b`\\_M)) of the smallest
mean RMSE m; otherwise the α with the smallest mean RMSE is selected, so
that between other candidates equal up to rounding the choice can depend on
rounding (and CLSPModels.jl, rclsp and pyclsp can select different α).

The scores assume that holding out random `M` rows is appropriate:
time-dependent data need a suitable split design (not provided), and
constraint rows derived from the observed `b`\\_M leak the held-out outcomes
into the fit.

# Returns

A named tuple with the cross-validation results, also stored in
`model.cv_alpha_result`:

- `alpha`: the candidate values of α (`Vector{Float64}`).
- `cv_rmse_mean`, `cv_rmse_sd`: the mean and the standard deviation of the
  RMSE over the folds for each α (`NaN` if no refit was made or α is
  invalid).
- `best`: the selected α (1 if the result is not informative; `NaN` if, in
  addition, no α or α = 1 is invalid).
- `informative`: whether α changes the predictions.
- `reason`: *"smallest mean RMSE"* if informative, else the reason (see
  *Warnings and troubleshooting*).
- `valid`: whether all folds of each α are valid.
- `failures`: the failed fold fits, a vector of named tuples
  `(alpha, fold, reason)` (folds 1-based).
- `fits`: all fold fits, a vector of named tuples
  `(alpha, fold, solver, retry, valid)` (`retry`: the reasons of the Step 2
  retries, or the reason of the fold fit's retry with Clarabel, or
  `nothing`).

A `CLSPError` is thrown for a model that is not fitted, invalid `alphas`,
invalid `folds`, an invalid `seed` or a `refit` that is not `true` or
`false`.

# Warnings and troubleshooting

- `cv_alpha(): α = [<alphas>] invalid, <N> failed fold fits (<reasons>)`

  Fold fits that failed also after the retry with Clarabel; these α are excluded
  from the selection (`valid`, `failures`). Inspect `failures`; the causes are
  those of the warnings of [`clsp`](@ref).
- `cv_alpha() is not informative (<reason>); best = <best>`

  The reason is one of *no M rows*, *fewer M rows (l) than folds (K)*, *final is
  False, α is not used* (the wording of pyclsp), *no bounds or slack signs and a
  diagonal Z, Step 2 returns zhat for every α*, *no valid α*, *one valid α* or
  *all α give the same predictions*. This is expected when α cannot change the
  estimate: keep α = 1. Otherwise, reduce `folds` or inspect `failures`.

# References

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step
Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*,
*13*(21), 3476. <https://doi.org/10.3390/math13213476>

# See also

[`clsp`](@ref), [`solve!`](@ref), [`corr`](@ref), [`ttest`](@ref),
[`CLSPModel`](@ref)

# Examples

```julia
using CLSPModels, LinearAlgebra, Logging
# AP (TM) 3 × 3 with known totals and five noisy known cells, x ≥ 0
X     = [2.0 1 1; 0 3 2; 1 2 3]                     # true table
cells = [1, 3, 5, 7, 9]                             # known cells (row-major)
b     = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
         vec(permutedims(X))[cells] .+ [0.2, -0.1, 0.1, 0.0, -0.2]]
model = clsp(problem = "ap", m = 3, p = 3, M = Matrix(1.0I, 9, 9)[cells, :],
             b = b, bounds = (0, nothing))
res   = with_logger(NullLogger()) do                # (a possible warning)
    cv_alpha(model; folds = 5, seed = 1)            # 5 folds of 1 row
end
round.(res.cv_rmse_mean; digits = 4), res.best, res.informative, res.reason
```

```julia
using CLSPModels, LinearAlgebra, Logging, Random
# AP (TM) 4 × 4 with known totals and 8 noisy known cells, α chosen by
# cross-validation and the model refitted with it
rng   = Xoshiro(7)
X     = 3 .* rand(rng, 4, 4)
X[rand(rng, 4, 4) .< 0.3] .= 0                      # empty cells
cells = randperm(rng, 16)[1:8]                      # known cells
b     = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
         vec(permutedims(X))[cells] .+ 0.3 .* randn(rng, 8)]
model = clsp(problem = "ap", m = 4, p = 4, M = Matrix(1.0I, 16, 16)[cells, :],
             b = b, bounds = (0, nothing))
res   = with_logger(NullLogger()) do
    cv_alpha(model; folds = 4, seed = 7, refit = true)
end
res.alpha, round.(res.cv_rmse_mean; digits = 4), res.best, model.alpha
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

    # (cv_alpha_result) RMSE of the held-out M rows per fold and α
    rmse  = fill(NaN, length(alphas), min(folds, max(l, 1)))
    valid = fill(true, length(alphas))
    fails = NamedTuple[]
    fits  = NamedTuple[]                               # all fold fits
    if reason === nothing
        tmp   = deepcopy(model)
        # options per α (dropped once, not in every fold, if rejected)
        kws   = [_solver_kw(model, a) for a in alphas]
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
                err   = nothing                        # failure reason
                for n_kw in 1:2
                    kw  = n_kw == 1 ? kws[q] :
                          Dict{Symbol, Any}(:solver => "CLARABEL")
                    fit = _refit!(tmp, kw, _settings(model, a))
                    n_kw == 1 && (kws[q] = fit.kw)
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
                if err !== nothing                     # α is invalid
                    valid[q] = false
                    push!(fails, (alpha = a, fold = f, reason = err))
                    continue
                end
                e = model.b[h] .- model.A_base[h, 1:n] * tmp.z[1:n]
                rmse[q, f] = _rms(e)                   # range-safe
            end
        end
    end
    rmse[.!valid, :] .= NaN                            # no partial means
    mean_r = [sum(rmse[q, :]) / size(rmse, 2) for q in eachindex(alphas)]
    i_one  = argmax([valid[q] ? alphas[q] : -Inf for q in eachindex(alphas)])
    isempty(fails) ||
        @warn "cv_alpha(): α = [$(join(_pyfloat.(alphas[.!valid]), ", "))] " *
              "invalid, $(length(fails)) failed fold fits " *
              "($(join(sort(unique([v.reason for v in fails])), "; ")))"
    if reason === nothing && count(valid) < 2
        reason = !any(valid) ? "no valid α" : "one valid α"
    end
    # ties relative to the RMSE or the scale of b_M (if RMSE = 0); ties
    # favor the largest valid α (i_one)
    s_b  = l > 0 ? _rms(model.b[k .+ (1:l)]) : 0.0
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

    # Refit with the best α and return the result
    if refit && reason === nothing                     # fitted settings
        _refit!(model, kws[findfirst(==(best), alphas)],
                (final = model.final, alpha = best, r = model.r_max,
                 cond_tolerance = model.cond_tolerance); quiet = false)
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
