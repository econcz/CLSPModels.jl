# [User Reference](@id user-reference)

The docstrings (`?clsp`, `?solve!`, `?CLSPModel`, `?corr`, `?ttest`, `?cv_alpha`, `?summary`, `?canonize!`, `?CLSPError` in the Julia REPL) describe the functions, their keywords, the expected input formats and the output structures.

For cross-platform reproducibility, all CLSP implementations compute condition numbers from the singular values above a relative cutoff, `cond_tolerance` times the largest singular value.

## [Estimator: `clsp()` and `solve!()`](@id estimator-clsp-and-solve)

```julia
model = clsp(; problem = "", C = nothing, S = nothing, M = nothing,
             b = nothing, m = nothing, p = nothing, i = 1, j = 1,
             zero_diagonal = false, r = 1, Z = nothing, rcond = nothing,
             tolerance = nothing, iteration_limit = nothing, final = nothing,
             alpha = nothing, cond_tolerance = nothing, bounds = nothing,
             slack_sign = nothing, scale = nothing, solver = nothing,
             solver_options...)
solve!(model; kwargs...)
```

`clsp()` solves the Convex Least Squares Programming (CLSP) problem and returns a new [`CLSPModel`](@ref the-clspmodel); `solve!()` refits an existing model in place with the same keywords. The keywords correspond by name to those of `CLSP().solve()` in pyclsp and of `clsp()` in rclsp.

This function performs a two-step estimation: \
(1) a pseudoinverse-based solution using either the Moore–Penrose or Bott–Duffin inverse, optionally iterated for refinement and, if `bounds` or `slack_sign` are set, computed by bounded-variable least squares; \
(2) a convex-programming correction using Lasso, Ridge or Elastic Net regularization (if enabled).

The rows of `C` are least-squares rows (soft), like the rows of `M`: in an inconsistent system, the fit of the `C` rows is traded off against the fit of the `M` rows. Only `bounds` and the sign of the `S` slacks (`slack_sign`) are enforced exactly; a signed slack does not make its row a hard equality or inequality. A hard-constraint mode (`C`x + `S`y = `b`\_C imposed exactly) is not implemented. See [How CLSP Works](@ref how-clsp-works) for the mathematical details.

**Keywords:**

`problem` : *String*, default = `""` \
    Structural template for matrix construction: *"ap"* or *"tm"* (allocation/tabular matrix problem), *"cmls"* or *"rp"* (constrained-model least squares, requires both `C` and `M`), anything else (general problem with user-defined `C` and/or `M`). The type is recognized by a substring of the lower-cased string.

`C`, `S`, `M` : *AbstractMatrix* or `nothing` \
    Blocks of the design matrix `A` = [`C` | `S`; `M` | `Q`]. For AP, `C` is constructed automatically and known values are specified in `M`; a supplied `C` with `m`·`p` columns is appended below the row and column sums. A scalar `C` or `M` is read as a 1 × 1 matrix.

`b` : *AbstractVector* \
    Right-hand side, one entry per row of `A` (for AP: the row sums, the column sums, the rows of a supplied `C` and the rows of `M`; the zeros of `zero_diagonal` are appended automatically). Required for a new specification; in a refit, a new `b` replaces the stored one.

`m`, `p` : *Integer* or `nothing` \
    Dimensions of X ∈ ℝ^{m×p}, relevant for AP. `x` is the row-major vectorization of X and is returned as an `m` × `p` matrix. In other problems, they only set the shape of `x`: `m`·`p` must equal the number of columns of `C` and `M`, `p` alone must divide it and `m` alone gives an `m` × 1 matrix (so it must equal the number of columns); both must be positive whole numbers (else a `CLSPError`).

`i`, `j` : *Integer*, default = *1* \
    Grouping sizes for row and column sum constraints in AP (each row-sum row covers `i` consecutive rows of X, each column-sum row covers `j` consecutive columns; `m` and `p` must be divisible by `i` and `j`).

`zero_diagonal` : *Bool*, default = `false` \
    If `true`, adds model rows x\_kk = 0 for the diagonal of X in AP (least-squares rows, appended to `M` and `b`\_M in this order; no row is merged or removed, so a known diagonal cell in `M` and its row x\_kk = 0 are both fitted). For an exact zero, use `bounds` with lo = hi = 0 for these cells.

`r` : *Integer*, default = *1* \
    Number of refinement iterations for the pseudoinverse-based estimator (≥ 1; used only if `M` rows are present). When `r` > 1, the slack block `Q` is set to diag(−sign(e\_M)), where e\_M = `b`\_M − `M`x is the model-row residual, whose entries with |e\_i| ≤ `tolerance`·(|`b`\_M| + |`M`|·|x|)\_i, in the terms of their own row, are treated as exact zeros (see [Residual-Sign Refinement](@ref residual-sign-refinement-r-1)).

`Z` : *AbstractMatrix* or `nothing` \
    A symmetric idempotent matrix (projector) of size (n + s) × (n + s) that defines the subspace of the Bott–Duffin inverse. If `nothing`, the stored `Z` or the identity matrix (Moore–Penrose) is used. With `bounds`, `slack_sign` or `scale`, `Z` must be diagonal (0/1).

`rcond` : *Real*, *Bool* or `nothing`, default = `nothing` \
    Relative cutoff on the singular values of `A`·`Z` that defines `A`\_k, used in the first step, for w* and ρ and in the constraint of the second step. `false` (the initial value, kept when `nothing`): sqrt(max(m, n)·eps), m the rows of `A` that are not exactly zero and n its columns; `true`: `tolerance`; a number: the given cutoff, finite and in [0, 1) (`NaN`, `Inf`, a negative value or a value ≥ 1, which would discard every singular value, throw a `CLSPError`).

`tolerance` : *Real* or `nothing`, default = `nothing` (sqrt(eps(Float64))) \
    Convergence tolerance for the NRMSE change between refinement iterations. It also scales the rounding threshold for e\_M, the bound and KKT tolerances of the bounded first step, the check of `Z`, the tie threshold of `cv_alpha()` and the tolerances of the second step (in the terms of each row and the size of each variable; tol\_v = sqrt(`tolerance`)·s\_u in the solution space; see [Solvers and Verification](@ref solvers-and-verification)). It must be a finite positive number (else a `CLSPError`).

`iteration_limit` : *Integer* or `nothing`, default = `nothing` (*50*) \
    Limit of the refinement loop (`r` > 1), which stops as soon as the number of iterations exceeds `iteration_limit`; with `bounds` or `slack_sign`, also the maximum number of passes of the bounded first step (in each refinement iteration), after which the Clarabel fallback is used. A positive whole number; values above typemax(Int32) are stored as typemax(Int32), i.e. no practical limit.

`final` : *Bool* or `nothing`, default = `nothing` (`true`) \
    If `true`, the convex program of the second step is solved (see [Step 2](@ref step-2-convex-correction)): `z` minimizes a weighted L1/L2 norm around `zhat0` subject to `A`\_k`z` = w* and to `bounds` and `slack_sign`; a feasible anchor is returned without a solver; otherwise the solver solution is verified row by row, retried (with Clarabel after the default OSQP, and with Clarabel at `static_regularization_constant` = 1e-12 after Clarabel unless that option is given to it), its variables that a row holds at a bound are set to it, and it is polished (α = 1 on its active set; every α with a diagonal `Z` exactly) ([Solvers and Verification](@ref solvers-and-verification)). On failure, `z` = `zhat` is returned with a warning; a successful retry issues no warning, is recorded in `status["retry"]` and is shown by `summary()`.

`alpha` : *Real* or `nothing`, default = `nothing` (*1*) \
    Regularization parameter (weight) of the second step, a single value in [0, 1]: α = 0 Lasso (L1 norm), α = 1 Tikhonov regularization/Ridge (L2 norm), 0 < α < 1 Elastic Net, whose effect depends on the units of x (see [Limitations](@ref limitations)). A vector or tuple throws a `CLSPError` (the selection by NRMSE was removed, since all α attain the same residual; use `cv_alpha()`), as do `NaN`, `Inf`, non-numeric and out-of-range values. The endpoints are exact (no rounding to 0 or 1). The program is solved with Clarabel (α = 0 and 0 < α < 1) or OSQP (α = 1; retried with Clarabel if it fails, is inaccurate or fails verification), unless the anchor is feasible; the other solver can be selected with `solver`. `alpha` is not used if `final` is `false`.

`cond_tolerance` : *Real* or `nothing`, default = `nothing` (*1e-14*) \
    Relative singular-value cutoff of the condition numbers (`kappaC`, `kappaB`, `kappaA`), a finite number in [0, 1); it does not affect the estimate.

`bounds` : `nothing`, *(lo, hi)*, *a sequence of pairs* or *an n × 2 matrix*, default = `nothing` \
    Bounds on the variables `x`, enforced in the first step by bounded-variable least squares on `A`\_k (see [Bounds and Signed Slacks](@ref bounds-and-signed-slacks-bounded-variable-least-squares)) and imposed as constraints in the second step. One of: `nothing` (no bounds); `(lo, hi)` (the same bounds for all `x`); a vector of `(lo, hi)` pairs or a matrix with one row per variable (one pair per `x` variable, i.e. per column shared by `C` and `M`, or a single pair). `nothing`, −`Inf` (lo) or `Inf` (hi) denotes an unbounded side, and `(nothing, nothing)` gives the same results as no bounds; lo ≤ hi is required and `NaN` is rejected. The bounds apply to x only (the slacks are restricted by `slack_sign`) and require a diagonal (0/1) `Z`. The coordinates excluded by `Z` (`Z`\_jj = 0) are 0 in the first step, so their bounds must admit 0 (lo ≤ 0 ≤ hi), otherwise a `CLSPError` is thrown.

`slack_sign` : *Bool* or `nothing`, default = `nothing` (`false`) \
    If `true`, the slack variables of the `S` block must be ≥ 0, i.e. S\_ii = +1 encodes ≤ and S\_ii = −1 encodes ≥ (enforced in the same way as `bounds`, requiring a diagonal (0/1) `Z`). The constraint rows remain least-squares rows: an inequality row is free on its feasible side and a least-squares row on its infeasible side (see Example 3). The residual slacks (`Q`) are never constrained.

`scale` : *Bool* or `nothing`, default = `nothing` (`false`) \
    If `true`, the columns of `A`·`Z` are equilibrated: both steps are solved for `A`·`Z`·D with D = diag(1/‖(`A`·`Z`)\_j‖₂) (1 for zero columns; the column lengths are computed without overflow or underflow) in the variables u = D⁻¹`z` (with the bounds divided accordingly), and `z` = D·u is returned. `rcond`, `rank` and `sv_discarded` then refer to the singular values of `A`·`Z`·D, and the minimum-norm selection (`zhat0`, Step 2 with α = 1) and the Step 2 norms are taken in u, i.e. in ‖D⁻¹`z`‖₂, so that the estimate of an underdetermined problem can differ from the unscaled one. Requires a diagonal (0/1) `Z`. The setting is stored and used by the diagnostic refits. See [Limitations](@ref limitations).

`solver` : *String* or `nothing`, default = `nothing` \
    The solver of the second step: *"OSQP"* or *"CLARABEL"* (case-insensitive); by default OSQP for α = 1 (with a Clarabel retry) and Clarabel for α < 1. A given solver disables the retry of OSQP with Clarabel (Clarabel is still retried with `static_regularization_constant` = 1e-12); an unknown name leads to the fallback to zhat with a warning.

`solver_options...` : keywords \
    Attributes passed to the solver of the second step (e.g. `eps_abs`, `max_iter`, `tol_gap_abs`): to the solver given or the default one and to its retry with the same solver (Clarabel with `static_regularization_constant` = 1e-12), not to the retry of the default OSQP with Clarabel. OSQP is run with `eps_abs` = `eps_rel` = 1e-10, `max_iter` = 100000, `polish` = true and `adaptive_rho_interval` = 50 unless given. The solver and the options are stored in `solver_args` and reused by the refits of `corr()`, `ttest()` and `cv_alpha()` (the counterpart of `solver_args` in rclsp and of the keyword arguments of `solve()`, stored in `solver_kwargs`, in pyclsp).

In `solve!()`, the settings `final`, `rcond`, `tolerance`, `iteration_limit`, `Z`, `bounds`, `slack_sign` and `scale` keep their stored values when they are `nothing` (`bounds = (nothing, nothing)` removes stored bounds); `alpha`, `cond_tolerance`, `r` and `solver` return to their defaults unless given. Without `C`, `M` and (`m`, `p`), the stored specification (`A_base`, i.e. `A` without `Q`) is reused, with a new `b` if given.

The stored settings, `alpha`, `r`, `cond_tolerance`, the solver options (`solver_args`) and the fit specification (`problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal`, stored in `spec`) are reused by the refits of `corr()`, `ttest(model; simulate = true)` and `cv_alpha()`.

**Errors and warnings:** \
A `CLSPError` is thrown for malformed or inconsistent inputs (see [Errors](@ref errors-clsperror)), including complex, ragged, non-numeric or `missing` data, malformed `bounds` and options that are not a single `true`/`false`; a failed fit leaves the model unchanged. A warning is issued if the bounded first step does not converge (a cycle at a point that fails the KKT verification, `iteration_limit` passes or a failed KKT verification; the Clarabel fallback is then used), if the rows of a connected block of `A` differ in scale by more than 1e12 ([Connected Blocks](@ref connected-blocks-and-row-scales)) or if the second step falls back to `zhat` ([Warnings of `clsp()` and `solve!()`](@ref warnings-of-clsp-and-solve)).

## [The `CLSPModel`](@id the-clspmodel)

The model returned by `clsp()` is a mutable struct; its fields have the names of the attributes of the pyclsp class:

| Field | Content |
|:---|:---|
| `A`, `A_base` | design matrix [`C` `S` 0; `M` 0 `Q`], where `Q` is empty (`r` = 1) or diag(−sign(e\_M)) (`r` > 1), and the same matrix without `Q`, from which every refit starts |
| `spec` | inputs of the fit specification (a `Dict{Symbol, Any}`): `problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal` |
| `C_idx`, `S_idx` | size (rows, columns) of the `C` block, and the column range (first, last) (1-based) of the `S` block in `A` (empty if last < first) |
| `b`, `Z` | right-hand side and projector |
| `rcond`, `tolerance`, `cond_tolerance`, `iteration_limit`, `final`, `alpha`, `bounds`, `slack_sign`, `scale` | settings of the fit (`bounds` as supplied; `cond_tolerance` is `nothing` for the internal cutoff); `cond_tolerance` is reused by the refits of `corr()`, `ttest()` and `cv_alpha()`, so that the condition numbers of the deletion fits and of a `cv_alpha(model; refit = true)` use the cutoff of the baseline |
| `solver_args` | solver options of the fit (a `Dict{Symbol, Any}`: `:solver`, upper-cased, and the solver settings passed as keywords; empty if none were given), reused by the refits of `corr()`, `ttest()` and `cv_alpha()`; at an α with another default solver (OSQP for α = 1, Clarabel for α < 1), only if `solver` was given, since the settings of one solver (e.g. OSQP's `eps_abs`) are rejected by another. Options that the solver of a refit rejects by their name (Clarabel: a field of its settings that does not exist; OSQP ignores an unknown name) are dropped for the refits, and `solver` is kept; other errors (e.g. for a value out of range) still make the refits fail |
| `x_lb`, `x_ub` | normalized lower and upper bounds on `x` (−`Inf`/`Inf` if unbounded) |
| `zhat`, `zhat0` | first-step estimate and the unbounded first-step estimate `A`\_k⁺`b` (for the final `Q` if `r` > 1), the anchor of the second step |
| `r`, `r_max` | number of refinement iterations performed and requested |
| `rank`, `sv_discarded` | effective rank of `A`·`Z` (of `A`·`Z`·D if `scale` is `true`; of a model split into blocks, the sum over the blocks) and the singular values at or below the cutoff, treated as zero, padded with zeros to min(m, n) − `rank` values in all (m × n the size of `A`·`Z`; empty if `rank` = min(m, n), e.g. for a tall matrix of full column rank, also with exact zero rows appended); of a model split into blocks, those of each block at the cutoff of the whole model, padded likewise |
| `fixed`, `fixed_at` | `Vector{Bool}` over `z` of the components in the final working set of the first step (fixed at a bound by the active-set method; not the set of binding bounds, since a free component can also end at a bound), and the first-step pass at which each was fixed (0 = free) |
| `z`, `x`, `y` | final solution (equal to `zhat` if the second step is disabled or falls back), its variable part (`m` × `p` matrix or a matrix of one column) and its slack part (the `S` slacks followed by the residual slacks of `Q`) |
| `rho` | ‖`b` − w*‖₂, the smallest residual norm of the retained system `A`\_k (after the cutoff `rcond`) under the bounds (`nothing` if `final = false`) |
| `residual` | ‖`b` − `A``z`‖₂ of the returned `z` with the original `A` (equal to `rho` up to solver accuracy unless singular values were discarded). Both norms (like `eq_error`, the NRMSE, the partial R² and the sensitivity bands) are computed without overflow or underflow, each vector scaled by the power of 2 of its largest entry (for R², `b`\_M and its residuals by one power of 2, so that the mean of `b`\_M cannot overflow either): with `C` = [1; 0] and `b` = (s, s), ρ = `residual` = \|s\| also at s = 1e-170 and 1e155 |
| `status` | `Dict{String, Any}`: `"step1"`, `"rho"`, `"final"`, `"solver"`, `"retry"`, `"polish"`, `"tol_v"`, `"kkt_error"`, `"scale"`, `"bound_error"`, `"eq_error"` (see Example 11; `"solver"`, `"retry"`, `"polish"`, `"tol_v"` and `"eq_error"` are `nothing` if the second step is skipped); of a model split into blocks, the statuses of the blocks combined (see [Connected Blocks](@ref connected-blocks-and-row-scales)) |
| `kappaC`, `kappaB`, `kappaA` | spectral κ() of C\_canon, of `A`·C\_canon⁺ and of `A`, with the cutoff `cond_tolerance` (not `rcond`) |
| `nrmse`, `nrmse_partial`, `r2_partial` | NRMSE of the full system, NRMSE and R² of the `M` block (`NaN` without `M` rows) |
| `z_lower`, `z_upper`, `x_lower`, `x_upper`, `y_lower`, `y_upper` | heuristic condition-weighted sensitivity bands, `z` ∓ \|`z`\|·κ(`A`)·‖`b` − `A``z`‖₂ / ‖`b`‖₂; no statistical coverage is implied |
| `seed`, `rng` | random seed of the Monte Carlo and bootstrap diagnostics (*123456789*) and the generator (`Random.Xoshiro`) seeded with it |
| `rmsa`, `rmsa_i`, …, `rmsa_failures`, `nrmse_ttest`, `nrmse_ttest_key`, `nrmse_ttest_failures`, `cv_alpha_result` | results of the diagnostics, stored in the model by `corr()`, `ttest()` and `cv_alpha()` |

A model is displayed as `x`, `y` and the main statuses; `CLSPModel()` creates an empty model for `canonize!()` or `solve!()`.

## [Correlogram: `corr()`](@id correlogram-corr)

```julia
corr(model; reset = false, threshold = 0)
```

`corr()` computes the structural correlogram of the constraint rows: a row-deletion sensitivity analysis of the canonical constraint matrix C\_canon = [`C` `S` 0], which evaluates the marginal effect of each constraint row on numerical stability, angular alignment and estimator sensitivity. For each row i of C\_canon, it computes the root mean square alignment RMSA\_i with all other rows, the changes of the condition numbers κ(`C`), κ(`B`) and κ(`A`) when row i is deleted, and the changes of `nrmse` and of the norms of `zhat`, `z` and `x`.

Each deletion is followed by a refit with the fitted settings (`final`, `alpha`, `r`, `rcond`, `Z`, `tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`, `cond_tolerance`) and the solver and its options of the fit (`solver_args`), i.e. k refits for k constraint rows. Options that the solver of a refit rejects by their name (e.g. an OSQP setting given at a fit that called no solver and passed to Clarabel) are dropped for the refits, and `solver` is kept; other errors (e.g. for a value out of range) still make the refits fail. The row norms and the norms of zhat, z and x are computed without overflow or underflow. The warnings of the individual refits are silenced; the refits whose first step did not converge or whose second step fell back to `zhat` are counted and reported by one summary warning with their count and reasons.

The values are stored in the model and recomputed if `reset` is `true` or after a new fit; `threshold`, if positive, limits the output to constraints with RMSA\_i ≥ `threshold`; it must be a finite number (else a `CLSPError`).

**Returns** a named tuple: `constraint` (1-based indices), `rmsa_i`, `rmsa_dkappaC`, `rmsa_dkappaB`, `rmsa_dkappaA`, `rmsa_dnrmse`, `rmsa_dzhat`, `rmsa_dz`, `rmsa_dx` (per-row values), `rmsa` (total RMSA, also stored in `model.rmsa`) and `failures` (number of failed refits, also stored in `model.rmsa_failures`).

## [t-Test: `ttest()`](@id t-test-ttest)

```julia
ttest(model; reset = false, sample_size = 50, seed = nothing,
      distribution = nothing, partial = false, simulate = false)
```

`ttest()` performs a bootstrap or Monte Carlo t-test on the NRMSE statistic: it either 1) resamples the residuals by a nonparametric bootstrap to generate an empirical NRMSE sample or 2) draws synthetic right-hand sides `b` from a given distribution and re-estimates the model with the fitted settings (`cond_tolerance` and `solver_args` included). It then runs a one-sample t-test of whether the mean of the resampled or simulated NRMSE values equals the observed NRMSE (see [Diagnostics](@ref diagnostics)).

`sample_size` is the size of the sample under H₀ (an integer from 2 to typemax(Int32); a non-integer type such as `2.0` throws a `CLSPError`). `seed` overrides the stored seed (*123456789*) and resets the generator `model.rng`; without it, the generator continues its stream between calls (as in pyclsp). `distribution` is used only if `simulate` is `true`: one of *"normal"* (default, standard), *"uniform"* (on [−1, 1)) and *"laplace"* (scale 1).

With `partial = true`, the test is run on the partial NRMSE: during simulation, the C-block entries are preserved and the M-block entries are simulated; the bootstrap resamples the model-row residual e\_M = `b`\_M − `M`x. Without `M` rows, a warning is issued and the full NRMSE is used. The sample is stored in `model.nrmse_ttest` and reused unless `reset` is `true`, the model is refitted or another combination of `sample_size`, `seed`, `distribution`, `partial` and `simulate` is requested.

**Returns** a named tuple: `p_one_left` (left-tail t-test p-value P(T ≤ t), T ~ t(`sample_size` − 1), small if nrmse < null mean), `p_one_right` (right-tail t-test p-value P(T ≥ t), small if nrmse > null mean; computed from the upper tail, not as 1 − `p_one_left`, which is 0 for a large t), `p_two_sided` (two-sided t-test p-value 2·P(T ≥ \|t\|)), `nrmse` (observed value), `mean_null`, `std_null` and `failures` (number of failed refits, 0 for the bootstrap). The p-values are `NaN` (with one warning) if the observed NRMSE or the null sample is not finite (sd(`b`) = 0, or sd(`b`\_M) = 0 for `partial = true`; `mean_null` and `std_null` are then `NaN` for a non-finite null sample) or if the null sample has zero variance. A `CLSPError` is thrown for an invalid `sample_size` or `distribution`.

## [Cross-Validation: `cv_alpha()`](@id cross-validation-cv_alpha)

```julia
cv_alpha(model; alphas = [0, 0.25, 0.5, 0.75, 1], folds = 5, seed = nothing,
         refit = false)
```

`cv_alpha()` selects α of the second step by K-fold cross-validation over the `M` rows (see [Choosing α by Cross-Validation](@ref choosing-α-by-cross-validation)). For each fold and each candidate α, the model is refitted without the held-out rows with the fitted settings (`final`, `r`, `rcond`, `Z`, `tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`, `cond_tolerance`) and the solver and its options of the fit (`solver_args`; options given without `solver` only at an α with the default solver of the fit, OSQP for α = 1 and Clarabel for α < 1, since the settings of one solver are rejected by another; options that the solver rejects by their name are dropped, as in `corr()`), `b`\_M of the held-out rows is predicted by `M`x, and the root mean squared prediction error (RMSE) is recorded (`length(alphas)`·`folds` refits).

`alphas` is a flat sequence of values in [0, 1]. The candidates between 0 and 1 are comparable only for the units of the fitted data (see [Limitations](@ref limitations)). Every fold fit is checked: a failed one is retried once with Clarabel, and an α with a failed fold is invalid. `seed` is handled as in `ttest()`. If `refit` is `true` and the result is informative, the model is refitted in place with the best α and the fitted settings, `cond_tolerance` and `solver_args` included (at an α with another default solver, the options only if `solver` was given).

**Returns** a named tuple (also stored in `model.cv_alpha_result`): `alpha` (candidates), `cv_rmse_mean` and `cv_rmse_sd` (mean and standard deviation of the RMSE over the folds for each α, `NaN` if no refit was made or α is invalid), `best` (the largest valid α if its mean RMSE lies within `tolerance`·max(m, rms(`b`\_M)) of the smallest mean RMSE m, else the valid α with the smallest mean RMSE; 1 if the result is not informative, `NaN` if, in addition, no α or α = 1 is invalid), `informative`, `reason`, `valid` (whether all folds of each α are valid), `failures` (vector of the failed fold fits, `(alpha, fold, reason)`, folds 1-based) and `fits` (vector of all fold fits, `(alpha, fold, solver, retry, valid)`; `retry`: the reasons of the Step 2 retries, or the reason of the fold fit's retry with Clarabel, or `nothing`). A `CLSPError` is thrown for a model that is not fitted, invalid `alphas` or invalid `folds`.

## [`summary()` and `summarize()`](@id summary-and-summarize)

```julia
summary(model)
summarize(model)
display(summary(model))
```

`summary()` (or its alias `summarize()`) returns a `CLSPSummary`: the estimator configuration, the numerical stability and the goodness-of-fit statistics, indexable by name (`s["nrmse"]`; `inverse` (*"Bott-Duffin"* or *"Moore-Penrose"*), `rcond`, `tolerance`, `iteration_limit`, `slack_sign`, `scale`, `r`, `r_max`, `rank`, `final`, `alpha`, `rho`, `residual`, `status`, `kappaC`, `kappaB`, `kappaA`, `r2_partial`, `nrmse`, `nrmse_partial`, the RMSA block after `corr()`, the bands reduced to min, max, mean and sd, `seed`, `x_bounds` (*"none"*, *"[lo, hi]"* or the ranges of the lower and upper bounds) and `n_fixed` (number of components of z in the final working set of the first step, not the number of binding bounds)).

Its display shows the tables of Examples 1 and 5, including *Bounds (x)*, *Slack sign (S ≥ 0)*, *Column scaling*, *Fixed variables* and `rank`, and *Step 2 retry* if the fit retried Step 2.

## [Canonical Form: `canonize!()`](@id canonical-form-canonize)

```julia
canonize!(model, problem = ""; C = nothing, S = nothing, M = nothing,
          Q = nothing, b = nothing, m = nothing, p = nothing, i = 1, j = 1,
          zero_diagonal = false)
```

`canonize!()` constructs the canonical design matrix `A` = [`C` `S` 0; `M` 0 `Q`], `b`, `C_idx`, `S_idx`, `A_base` and `spec` of a `CLSPModel`; it is called by `clsp()` and `solve!()` and is exported for advanced use (e.g. a user-supplied `Q`).

## [Errors: `CLSPError`](@id errors-clsperror)

Invalid inputs throw a `CLSPError` (fields `message` and `code`; `as_dict(e)` returns them as a `Dict`), the counterpart of pyclsp's *CLSPError* and rclsp's `clspError`, which can be caught selectively with `try … catch e; e isa CLSPError || rethrow(); … end`. A numerical step that does not reach its target issues a warning (see [Warnings and Troubleshooting](@ref warnings-and-troubleshooting)).
