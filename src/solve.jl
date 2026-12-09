"""
    clsp(; problem = "", C = nothing, S = nothing, M = nothing, b = nothing,
         m = nothing, p = nothing, i = 1, j = 1, zero_diagonal = false,
         r = 1, Z = nothing, rcond = nothing, tolerance = nothing,
         iteration_limit = nothing, final = nothing, alpha = nothing,
         cond_tolerance = nothing, bounds = nothing, slack_sign = nothing,
         scale = nothing, solver = nothing, solver_options...)

Convex Least Squares Programming (CLSP) estimator: estimate a model and return
a new [`CLSPModel`](@ref). [`solve!`](@ref) refits an existing model in place
with the same keywords.

CLSP solves underdetermined, ill-posed or structurally constrained least-squares
problems in two steps: (1) a pseudoinverse estimate (Moore–Penrose, or
Bott–Duffin with a projector `Z`), optionally iterated for refinement and, if
`bounds` or `slack_sign` are set, computed by bounded-variable least squares;
(2) a convex correction by Lasso, Ridge or Elastic Net regularization (if
`final`). The keywords correspond by name to those of `clsp()` in rclsp and of
`CLSP().solve()` in pyclsp.

# Keywords

- `problem` (*String*, default = `""`): Structural template for the
  construction of `A`, recognized by a substring of the lower-cased string
  (*"ap"*, *"tm"*, *"cmls"* or *"rp"* anywhere in it, so that e.g. *"tmp"*
  also selects AP). One of:
  - *"ap"* or *"tm"*: an allocation or tabular matrix problem. The unknowns
    are the cells of X ∈ ℝ^{m×p}, stored row by row; the row-sum and
    column-sum rows are built from `m`, `p`, `i` and `j`, and a supplied `C`
    with `m`·`p` columns is appended below them; `M` holds the model rows,
    e.g. the selection of known cells.
  - *"cmls"* or *"rp"*: constrained-model least squares (regression-type
    problems); both `C` and `M` are required, e.g. `M` = a design matrix
    with `b`\\_M = y and `C` = linear restrictions on the coefficients.
  - `""` or anything else: a general problem with user-defined `C` and/or
    `M`; a missing block is a zero block of conformable size.
- `C`, `S`, `M` (*AbstractMatrix* or `nothing`): Blocks of the design matrix
  `A` = [`C` `S` 0; `M` 0 `Q`]: the constraint rows `C` (k × n), the
  coefficients `S` (k × s) of the slacks y of the constraint rows (e.g.
  S\\_ii = +1 for a "≤" row and −1 for a "≥" row) and the model rows `M`
  (l × n). The rows of `C` and `M` are both fitted in the least-squares
  sense. A scalar `C` or `M` is read as a 1 × 1 matrix, a `Bool` matrix as
  0/1; vectors (a row or a column?) and non-numeric, ragged, complex or
  `missing` entries throw a `CLSPError`.
- `b` (*AbstractVector*): Right-hand side, one entry per row of `A` (for
  AP: the row sums, the column sums, the rows of a supplied `C`, then the
  rows of `M`; the zeros of `zero_diagonal` are appended automatically). A
  scalar is read as a vector of length 1 and an n × 1 or 1 × n matrix as a
  vector. Required for a new specification; in a refit, a new `b` replaces
  the stored one.
- `m`, `p` (*Integer* or `nothing`): Dimensions of X ∈ ℝ^{m×p}, required
  for AP; `x` is the row-major vectorization of X and is returned as an
  `m` × `p` matrix. In other problems, they only set the shape of `x`:
  `m`·`p` must equal the number of columns of `C` and `M`, `p` alone must
  divide it, and `m` alone gives an `m` × 1 matrix (so it must equal the
  number of columns). Both must be positive whole numbers (whole floats
  such as `2.0` are accepted); otherwise a `CLSPError` ("m must be a
  positive whole number.", likewise for `p`).
- `i`, `j` (*Integer*, default = *1*): Group sizes of the row-sum and
  column-sum rows in AP: each row-sum row covers `i` consecutive rows of X
  and each column-sum row `j` consecutive columns. Positive whole numbers
  that divide `m` and `p`, respectively (otherwise a `CLSPError`, e.g.
  "m = 4 must be divisible by i = 3.").
- `zero_diagonal` (*Bool*, default = `false`): If `true`, adds the
  min(`m`, `p`) model rows x\\_kk = 0 for the diagonal of X in AP, appended
  to `M` with zeros appended to `b`. They are least-squares rows; no row is
  merged or removed, so a known diagonal cell in `M` and its row x\\_kk = 0
  are both fitted. For an exact zero, use `bounds` with lo = hi = 0 for
  these cells.
- `r` (*Integer*, default = *1*): Number of refinement iterations of the
  first step (≥ 1; used only if `M` rows are present). For `r` > 1, the
  slack block `Q` is set to diag(−sign(e\\_M)), e\\_M = `b`\\_M − `M`x, whose
  entries with |e\\_i| ≤ `tolerance`·(|`b`\\_M| + |`M`|·|x|)\\_i, within the
  tolerance of the row's own terms, are set to zero (a normwise threshold
  zeroed the misfit of a small row next to large ones). With
  `scale = false`, `Q` has entries ±1 in any units, so a common rescaling of
  `C`, `S`, `M` and `b` can change the estimate for `r` > 1; with
  `scale = true`, it does not. The iteration stops when the NRMSE changes
  by less than `tolerance` (or is `Inf` twice in a row, i.e. sd(`b`) = 0),
  after `r` iterations or when the number of iterations exceeds
  `iteration_limit`.
- `Z` (*AbstractMatrix* or `nothing`): A symmetric idempotent matrix
  (projector) that defines the subspace of the Bott–Duffin inverse, of size
  (n + s) × (n + s) (all columns of `A` without `Q`), checked within
  `tolerance`. If `nothing`, the stored `Z` or the identity matrix
  (Moore–Penrose) is used. `bounds`, `slack_sign` and `scale` require a
  diagonal (0/1) `Z`. `zhat0`, `zhat` and `z` lie in the subspace of `Z`
  (projected by `Z`; the coordinates with Z\\_jj = 0 of a diagonal `Z` are
  exactly 0, also in Step 2).
- `rcond` (*Real*, *Bool* or `nothing`, default = `nothing`): Relative cutoff
  on the singular values of `A`·`Z` that defines `A`\\_k (used in Step 1,
  for w\\* and ρ and in Step 2):
  - `false` (the initial value, kept when `nothing`): sqrt(max(m, n)·eps),
    m the rows of `A` that are not exactly zero and n its columns;
  - `true`: `tolerance`;
  - a number: the given cutoff, finite and in [0, 1).

  Any other value (e.g. `NaN`, `Inf`, a negative number or a value ≥ 1,
  which would discard every singular value) throws a `CLSPError`.
- `tolerance` (*Real* or `nothing`, default = `nothing`
  (sqrt(eps(Float64)))): Convergence tolerance for the NRMSE change between
  refinement iterations. It also scales the rounding threshold of e\\_M, the
  bound and KKT tolerances of Step 1, the check of `Z`, the tie threshold
  of [`cv_alpha`](@ref) and the verification tolerances of Step 2 (in the
  terms of each row and the size of each variable;
  tol\\_v = sqrt(`tolerance`)·s\\_u in the solution space). It must be a finite
  positive number (else a `CLSPError`).
- `iteration_limit` (*Integer* or `nothing`, default = `nothing` (*50*)):
  Limit of the refinement loop (`r` > 1), which stops as soon as the number
  of iterations exceeds it, and with `bounds` or `slack_sign` the maximum
  number of active-set passes of the bounded Step 1 (in each refinement
  iteration), after which the Clarabel fallback is used. A positive whole
  number (else a `CLSPError`); values above typemax(Int32) are stored as
  typemax(Int32), i.e. no practical limit.
- `final` (*Bool* or `nothing`, default = `nothing` (`true`)): If `true`,
  the convex program of Step 2 is solved: `z` minimizes a weighted L1/L2
  norm around `zhat0` subject to `A`\\_k z = w\\* and to `bounds` and
  `slack_sign`. A feasible anchor is returned without a solver; otherwise
  the solver solution is verified row by row, retried (with Clarabel after
  the default OSQP, and with Clarabel at `static_regularization_constant` =
  1e-12 after Clarabel unless that option is given to it), its variables
  that a row holds at a bound are set to it, and it is polished (α = 1 on
  its active set; every α with a diagonal `Z` exactly). On failure, `z` =
  `zhat` is returned with a warning; a successful retry issues no warning
  and is recorded in `status["retry"]`.
- `alpha` (*Real* or `nothing`, default = `nothing` (*1*)): Regularization
  parameter (weight) of Step 2, a single value in [0, 1]:
  - α = 0: Lasso (L1 norm);
  - α = 1: Tikhonov regularization or Ridge (L2 norm);
  - 0 < α < 1: Elastic Net, whose effect depends on the units of x (see
    *Limitations*).

  With α = 1 (the default), the Step 2 solution is unique and, for
  `Z` = I, the minimum-norm (bounded) least-squares solution. The endpoints
  are exact (no rounding to 0 or 1), and `alpha` is not used if `final` is
  `false`. A vector or tuple throws a `CLSPError` (the selection by NRMSE
  was removed, since all α attain the same residual; see
  [`cv_alpha`](@ref)), as do `NaN`, `Inf`, non-numeric and out-of-range
  values.
- `cond_tolerance` (*Real* or `nothing`, default = `nothing` (*1e-14*)):
  Relative singular-value cutoff of the condition numbers (`kappaC`,
  `kappaB`, `kappaA`), a finite number in [0, 1) (else a `CLSPError`); it
  does not affect the estimate and does not depend on `rcond`.
- `bounds` (`nothing`, *(lo, hi)*, *a sequence of pairs* or *an n × 2
  matrix*, default = `nothing`): Bounds on the variables `x`, enforced in
  Step 1 by bounded-variable least squares on `A`\\_k and imposed as
  constraints in Step 2. One of:
  - `nothing`: no bounds;
  - `(lo, hi)`: the same bounds for all `x`;
  - a vector of `(lo, hi)` pairs or a matrix with one row per variable: one
    pair per `x` variable, i.e. per column shared by `C` and `M` (or a
    single pair).

  `nothing`, −`Inf` (lo) or `Inf` (hi) denotes an unbounded side, and
  `(nothing, nothing)` gives the same results as no bounds; lo ≤ hi is
  required, and `NaN`, a complex endpoint, lo = `Inf` or hi = `-Inf` is
  rejected. The bounds apply to x only (the slacks are restricted by
  `slack_sign`), require a diagonal (0/1) `Z` and must admit 0 where
  Z\\_jj = 0.
- `slack_sign` (*Bool* or `nothing`, default = `nothing` (`false`)): If
  `true`, the slack variables of the `S` block must be ≥ 0 (S\\_ii = +1
  encodes ≤, S\\_ii = −1 encodes ≥), enforced in the same way as `bounds`,
  with a diagonal (0/1) `Z`. The constraint rows remain least-squares rows:
  an inequality row is free on its feasible side and a least-squares row on
  its infeasible side. The residual slacks (`Q`) are never constrained;
  without `S` columns, it has no effect.
- `scale` (*Bool* or `nothing`, default = `nothing` (`false`)): If `true`,
  the columns of `A`·`Z` are equilibrated: both steps are solved for
  `A`·`Z`·D with D = diag(1/‖(`A`·`Z`)\\_j‖₂) (1 for zero columns; the column
  lengths are computed without overflow or underflow) in the variables
  u = D⁻¹`z` (with the bounds divided accordingly), and `z` = D·u is
  returned. `rcond`, `rank` and `sv_discarded` then refer to the singular
  values of `A`·`Z`·D, and the minimum-norm selection (`zhat0`, Step 2 with
  α = 1) and the Step 2 norms are taken in u, so that the estimate of an
  underdetermined problem can differ from the unscaled one. Requires a
  diagonal (0/1) `Z`; the setting is stored and used by the diagnostic
  refits.
- `solver` (*String* or `nothing`, default = `nothing`): The solver of
  Step 2, *"OSQP"* or *"CLARABEL"* (case-insensitive); by default OSQP for
  α = 1 (with a Clarabel retry) and Clarabel for α < 1. A given solver
  disables the retry of OSQP with Clarabel (Clarabel is still retried with
  `static_regularization_constant` = 1e-12). A value that is not one string
  throws a `CLSPError`; an unknown name leads to the fallback to `zhat` with
  a warning.
- `solver_options...` (keywords): Attributes passed through JuMP to the
  solver of Step 2 (e.g. `eps_abs`, `max_iter`, `tol_gap_abs`): to the
  solver given or the default one and to its retry with the same solver
  (Clarabel with `static_regularization_constant` = 1e-12), not to the retry
  of the default OSQP with Clarabel. OSQP is run with `eps_abs` =
  `eps_rel` = 1e-10, `max_iter` = 100000, `polish` = true and
  `adaptive_rho_interval` = 50 unless these are given. The solver and the
  options are stored in `solver_args` and reused by the refits of
  [`corr`](@ref), [`ttest`](@ref) and [`cv_alpha`](@ref).

# Details

The problem is written as one linear system `A`z = `b` with
`A` = [`C` `S` 0; `M` 0 `Q`], z = (x, y, y\\_res) and `b` = (`b`\\_C, `b`\\_M):
the constraint rows `C` (e.g. known totals or linear restrictions), the
model rows `M` (e.g. observations or known cells), the slacks y of the
constraint rows (an inequality is an equality with a slack variable) and,
for `r` > 1, the residual slacks y\\_res of the model rows.

**All rows are least-squares rows.** The rows of `C` are fitted in least
squares (soft), like the rows of `M`: in an inconsistent system, the fit of
the `C` rows is traded off against the fit of the `M` rows, although an
individual row may still be met exactly. Only `bounds` and the sign of the
`S` slacks (`slack_sign`) are enforced exactly; a signed slack does not make
its row a hard equality or inequality. A hard-constraint mode (`C`x + `S`y =
`b`\\_C imposed exactly) is not implemented.

## Step 1

`A`\\_k is `A`·`Z` with the singular values σ ≤ `rcond`·σ\\_max set to zero (one
SVD, `A`\\_k = U\\_k Σ\\_k V\\_kᵀ); it replaces `A`·`Z` throughout: in the Step
1 estimate, in the bounded least-squares problem and its KKT check, in the
target w\\* and ρ and in the Step 2 constraint. The unbounded estimate is
`zhat0` = `A`\\_k⁺`b`.

- **Bott–Duffin form.** `zhat0` equals (`Z`·`A`ᵀ`A`·`Z`)⁺`Z`·`A`ᵀ`b` with the
  cutoff squared on its eigenvalues, but does not square the condition
  number of `A`·`Z`.
- **Exact zero rows.** A row of `A`·`Z` whose coefficients are all exactly 0
  is left out of `A`\\_k: with b\\_i ≠ 0, it adds b\\_i² to ρ² and to
  `residual`²; it does not count in the default cutoff (a zero row appended
  to diag(1, 2.3e-8) discarded 2.3e-8 in rclsp 3.0.1).
- **Iterative refinement.** `zhat0` and the least-squares solutions on the
  free columns of the bounded Step 1 are refined once in the rows of
  `A`\\_k: the residual of every row is solved again with the same
  pseudoinverse, and the correction is kept if no row's residual grows by
  more than its rounding, 10·eps·(n\\_i + 1)·(|`A`\\_k|·|z| + |`b`|)\\_i (n\\_i:
  the nonzero coefficients of row i). The SVD mixes the rows at the
  rounding level of the largest ones; the correction solves each row in its
  own scale and keeps `zhat0` the minimum-norm solution.
- **Bounds.** With `bounds` and/or `slack_sign`, `zhat` solves
  min ‖`b` − `A`\\_k z‖₂ subject to the bounds by bounded-variable least
  squares (BVLS), the Lawson–Hanson active-set method in the bounded form of
  Stark and Parker. From a feasible start, least-squares steps on the free
  columns (expressed in the orthonormal basis U\\_k of the range of `A`\\_k,
  with a machine-precision cutoff only) are taken up to the first blocking
  bound, and the fixed variable with the largest violation of the KKT
  conditions above the rounding level of its gradient is released until
  none is left. Its iterates are always feasible.
- **KKT check.** The gradient of column j is weighted by its length relative to
  the longest column, g\\_j = a\\_jᵀ(`A`\\_k z − `b`)/w\\_j, w\\_j = ‖a\\_j‖₂ /
  max\\_k ‖a\\_k‖₂, so that a short column with a small gradient that can still
  fit `b` is not overlooked. A fixed variable is released if its violation
  exceeds f\\_j = (|`A`\\_k|ᵀe)\\_j / w\\_j, the rounding level of g\\_j made up
  of the rounding levels e\\_i of its own rows, and the result is verified by
  the full KKT conditions of every variable within its own tolerance tol\\_j =
  max(`tolerance`·(|`A`\\_k|ᵀ(|`A`\\_k|·|z| + |`b`|))\\_j / w\\_j, f\\_j), so
  that a small variable next to large ones is checked in its own scale and
  rescaling `C` and `b` by a common factor does not change the estimate. A
  repeated active set (a cycle) whose point passes this verification ends with
  *"converged"*; the largest violation is reported in `status["kkt_error"]`.
- **Bound tolerance.** One per variable: `tolerance` times the size of z\\_j
  in its smallest row, min\\_i (|`A`\\_k|·|z| + |`b`|)\\_i / |a\\_ij| (in u with
  `scale = true`), at least the rounding level of its rows. A least-squares
  step beyond a bound by more than this tolerance is interpolated to the
  first blocking bound; within it, the step is clipped, and a variable whose
  clipping changes a row of `A`\\_k z by more than its rounding level is fixed
  at the bound and the free problem is solved again.
- **Fallback.** A cycle at a point that fails the verification,
  `iteration_limit` passes or a failed verification switch, with a warning,
  to a bounded least-squares fallback solved by Clarabel through JuMP
  (tolerances of 1e-12, as in rclsp), whose solution is verified in the same
  way (pyclsp uses scipy's `lsq_linear(..., method="bvls", tol=1e-15)`
  here). If the fallback fails too, the last feasible point is kept with a
  warning.
- **Refinement.** If `r` > 1 and the problem has model rows, Step 1 is repeated
  with `Q` = diag(−sign(e\\_M)), e\\_M = `b`\\_M − `M`x, whose entries with
  |e\\_i| ≤ `tolerance`·(|`b`\\_M| + |`M`|·|x|)\\_i are set to zero. For `Z` = I
  and nonzero residuals in all model rows, (x, y) then minimizes ‖x‖² + ‖y‖² +
  ‖`b`\\_M − `M`x‖² subject to `C`x + `S`y = `b`\\_C (if these rows are
  consistent). `nrmse` and `residual` refer to the augmented system;
  `nrmse_partial` and `r2_partial` still measure `b`\\_M − `M`x.

## Step 2

If `final` is `true`, `z` minimizes (1 − α)‖z − `zhat0`‖₁ + α‖z − `zhat0`‖₂²
subject to `A`\\_k z = w\\*, the bounds and the slack signs, where
w\\* = `A`\\_k·`zhat` is the fitted vector of Step 1 (unique: the projection of
`b` onto {`A`\\_k z : lb ≤ z ≤ ub}). The program is always feasible (`zhat`
satisfies it), strictly convex for α > 0 and has the residual ρ for every
α, which only selects among the equally well-fitting solutions. For
`Z` = I and α = 1, `z` is the minimum-norm (bounded) least-squares solution.
Without active `bounds` or `slack_sign` and with a diagonal `Z`, `z` =
`zhat` for every α.

- **ρ and `residual`.** ρ = ‖`b` − w\\*‖₂ (`rho`) is the smallest residual of
  the retained system `A`\\_k under the bounds (with the exact zero rows of
  `A`·`Z`, w\\*\\_i = 0); `residual` is that of the returned `z` on the
  original `A`. They agree up to solver accuracy unless singular values
  were discarded. ρ = 0 is feasibility within the numerical rank, not
  exactness.
- **Componentwise tolerances.** Every tolerance of a row or a variable is in its
  own terms: a row is held to (|`A`\\_k|·|z| + |w\\*|)\\_i plus its floor
  fl\\_i = 10·eps·(|`A`\\_k|·σ)\\_i, the rounding of its unknowns (σ\\_j: the
  size of z\\_j in its largest row, max\\_i (|`A`\\_k|·|`zhat`| + |w\\*|)\\_i /
  |a\\_ij| over the coefficients above sqrt(eps) of the largest of column j),
  plus 30·eps·(|U\\_k|·Σ\\_k·|V\\_k|ᵀ·|z|)\\_i if singular values were
  discarded; a bound is held to the size of its own variable. Two normwise
  checks, which can only reject a point, use s\\_u = ‖`zhat`‖∞ (else ‖`zhat0`‖∞,
  else 1; in u with `scale = true`): the error in the units of z and the
  objective.
- **Feasible anchor.** If every component of the anchor `zhat0` lies within
  `tolerance` times its own size of its bounds (plus the rounding of `zhat0`),
  the error of the clipped anchor in the units of z, ‖`A`\\_k⁺(`A`\\_k z −
  w\\*)‖₂, is ≤ `tolerance`·s\\_u and every row is met within (`tolerance` +
  30·eps) times its terms plus fl\\_i, the clipped anchor is returned without a
  solver (`status["solver"]` = *"none (anchor feasible)"*). If the anchor is not
  feasible and the system has no rows or no columns, the clipped anchor is the
  exact minimizer (*"none (no equality rows)"*).
- **Solver.** Otherwise, the program is solved by Clarabel (α < 1) or OSQP
  (α = 1; `eps_abs` = `eps_rel` = 1e-10, `max_iter` = 100000, `polish` =
  true and `adaptive_rho_interval` = 50 unless given), unless `solver` is
  given. Retries: the default OSQP with Clarabel; Clarabel (the default,
  this retry or `solver = "CLARABEL"`) with `static_regularization_constant`
  = 1e-12 (default 1e-8) and the other options passed to Clarabel, unless
  this option is given to Clarabel. A try is retried if it fails, returns
  *"optimal\\_inaccurate"* or fails verification; `status["retry"]` lists the
  reasons, separated by "; ", and a verified *"optimal\\_inaccurate"* solution
  of an earlier try is kept if the retries fail. Bounds that no minimizer
  can reach (outside `zhat0` ± (2r + tol\\_v), r = min(f(`zhat`)/(1 − α),
  sqrt(f(`zhat`)/α)) for the objective value f(·)) are not passed to the
  solver, since a loose bound (e.g. 1e12) degrades its accuracy.
- **Scales.** The program is solved in the correction y = (u − u\\_hat)/s\\_d
  from the bounded Step 1 fit u\\_hat (`zhat` in u), which meets every row, with
  s\\_d = min(‖u\\_hat − u\\_a‖∞, s\\_u) (u\\_a: the anchor in u): each equality
  row is divided by its own terms at u\\_hat (at least
  `tolerance`·(|`A`\\_k|·σ)\\_i, at most s\\_d times its largest coefficient),
  each bound is multiplied by s\\_d/v\\_j, v\\_j = |u\\_hat\\_j| (at least
  `tolerance`·s\\_u, at most s\\_d; not for OSQP), and for 0 < α < 1 the
  objective is divided by 1 − α + α·s\\_d. The absolute tolerances of the solver
  then apply to every row and bound in its own scale. The L1 norm is linearized
  as |d| ≤ t and the squared L2 norm is passed as ‖q‖₂² with q = d, as CVXR and
  CVXPY pass them.
- **Held variables.** If a row's target w\\*\\_i lies within the rounding of its
  terms (plus fl\\_i) of the smallest or largest value that the row can take
  over the bounds (e.g. a zero total of cells ≥ 0), every variable of the
  row must lie at the bound that attains it, and a solver value within the
  bound tolerance of that variable is set to the bound.
- **Verification.** The solver output must cross each bound by at most
  sqrt(`tolerance`) times the size of its variable, max(|u\\_hat\\_j|, v\\_j);
  after clipping to the bounds, every row must satisfy |`A`\\_k z − w\\*|\\_i ≤
  sqrt(`tolerance`)·(|`A`\\_k|·|z| + |w\\*|)\\_i + fl\\_i (after the polishes
  below), the error in the units of z, ‖`A`\\_k⁺(`A`\\_k z − w\\*)‖₂, must be ≤
  tol\\_v = sqrt(`tolerance`)·s\\_u, and the objective must not exceed that of
  `zhat`, which is feasible, by more than sqrt(`tolerance`)·max(f(`zhat`),
  `tolerance`·(s\\_u + s\\_u²)). ‖`A`\\_k z − w\\*‖₂ is not compared with a
  tolerance in the scale of the largest rows, which does not see a small row
  missed by 100 %. A JuMP termination status `ALMOST_OPTIMAL` is reported as
  *"optimal\\_inaccurate"* and verified like any other.
- **Polish (α = 1).** A verified solver solution is polished on its active
  set: the variables within their bound tolerance of a bound (then within
  the geometric mean of it and `tolerance` times their size, then within
  the latter) are fixed at it, and the anchor is projected exactly onto the
  rows on the free set. The polished point is accepted only if every row is
  met in its own terms, the KKT sign conditions hold (checked by a small
  linear program, solved by HiGHS through JuMP) and its objective does not
  exceed that of the solver solution by more than the tolerance of the
  comparison with `zhat`; the variables that it fixed in an unmet row are
  released and the point is projected again (a point so reached must meet
  the rows and the sign conditions at the rounding level), at most 21 active
  sets per detection. If no polished point meets every row, the one closest
  to the rows is kept if it is closer than the solver solution
  (`status["polish"]` `false`).
- **Exact polish.** With a diagonal `Z`, a verified solver solution (for
  α = 1, after the polish above) is replaced by the exact minimizer of the
  Step 2 program, found by a primal active-set method started from it, with
  the tolerances of each row, variable and optimality condition (its linear
  programs are solved by HiGHS through JuMP with the dual simplex). It is
  accepted if it meets every row in its own terms (plus fl\\_i), its error in
  the units of z is ≤ tol\\_v and its objective does not exceed that of the
  solver solution by more than the same tolerance; otherwise the solver
  solution is kept with `status["polish"]` `false`.
- **Final check.** The row and z-units checks are applied to the returned
  `z` on every path (solver, polish and feasible anchor); on failure, and
  after the retries if a solver solution misses a row, `z` = `zhat`, which
  meets every row, is returned with a warning stating the reason.

## Connected blocks

If `r` = 1 (or there are no `M` rows) and `Z` is diagonal, the connected blocks
of `A`·`Z` (its rows and columns joined by its exact nonzeros) are solved apart,
Step 1 and Step 2 each at its own scales, when the scales of two blocks (the
largest term |b\\_i| + (|`A`|·|c|)\\_i of their rows, c the point of the bounds
nearest 0) differ by more than 1e6; otherwise the model is solved whole. The
cutoff `rcond`·σ\\_max is that of the whole `A`·`Z` (`rank` adds up), so that
the split changes the computation, not the estimator. An unknown in no row takes
its anchor 0 clipped to its bounds, and the statuses of the blocks are combined
(see *Returns*). **Supported range:** in a connected block, the rows are met to
their own terms only while their scales (|`A`|·|`zhat`| + |`b`|)\\_i differ by
at most 1e12; beyond it, a warning says that the small rows may be inaccurate
(also when the status is *"optimal"* and `status["polish"]` is `true`).

To ensure cross-platform reproducibility, all CLSP implementations use a
modified condition number function based on singular values, with a relative
cutoff equal to `cond_tolerance` times the largest singular value; it does
not depend on `rcond`.

## Refits

In `solve!()`, the settings `final`, `rcond`, `tolerance`, `iteration_limit`,
`Z`, `bounds`, `slack_sign` and `scale` keep their stored values when they
are `nothing` (`bounds = (nothing, nothing)` removes stored bounds);
`alpha`, `cond_tolerance`, `r` and `solver` return to their defaults unless
given. Without `C`, `M` and (`m`, `p`), the stored specification
(`A_base`, i.e. `A` without `Q`) is reused, with a new `b` if given. The
stored settings, `alpha`, `r`, `cond_tolerance`, the solver options
(`solver_args`) and the fit specification (`problem`, `C`, `S`, `M`, `m`,
`p`, `i`, `j`, `zero_diagonal`, stored in `spec`) are reused by the refits
of `corr()`, `ttest(model; simulate = true)` and `cv_alpha()`. A failed fit
or refit leaves the model unchanged.

CLSPModels.jl 1.0.0 is a port of rclsp 3.1.0, which implements the methodology of
pyclsp 5.1.0; the Julia-specific differences are listed in the README.

# Returns

A fitted [`CLSPModel`](@ref), whose fields have the names of the attributes
of the pyclsp class (see its docstring for the complete list), among them:

- `A`, `A_base`: the canonical design matrix [`C` `S` 0; `M` 0 `Q`] and the
  same matrix without `Q`; `spec`, `C_idx` (the size of the `C` block) and
  `S_idx` (the 1-based column range of the `S` block).
- `zhat`, `zhat0`: the Step 1 estimate and the unbounded Step 1 estimate
  `A`\\_k⁺`b`, the anchor of Step 2.
- `z`, `x`, `y`: the final estimate, its variable part (an `m` × `p` matrix
  for AP, else a matrix of one column) and its slack part (the `S` slacks
  followed by the residual slacks of `Q`).
- `rank`, `sv_discarded`: the effective rank of `A`·`Z` (the rank of `A`\\_k;
  of a model split into blocks, the sum over the blocks) and the discarded
  singular values (of `A`·`Z`·D with `scale = true`), padded with zeros to
  min(m, n) − `rank` values.
- `fixed`, `fixed_at`: the final working set of Step 1 (a `Vector{Bool}`
  over `z`) and the pass of fixing (0 = free); not the set of binding
  bounds.
- `rho`, `residual`: ‖`b` − w\\*‖₂ (`nothing` if `final` is `false`) and
  ‖`b` − `A`z‖₂, both computed without overflow or underflow (with
  `C` = [1; 0] and `b` = (s, s), ρ = `residual` = |s| also at s = 1e-170 and
  1e155).
- `status`, a `Dict{String, Any}`:
  - `"step1"`: *"converged"*, *"bvls fallback"* or *"not converged:
    <reason>"*;
  - `"rho"`: *"pinv"*, *"bvls"* or *"skipped"*;
  - `"final"`: the solver status (*"optimal"* or *"optimal\\_inaccurate"*),
    *"fallback: <reason>"* or *"skipped"*;
  - `"solver"`: the Step 2 solver used, *"none (anchor feasible)"*, *"none
    (no equality rows)"* or `nothing`;
  - `"retry"`: the reasons of the Step 2 retries, separated by "; ", or
    `nothing`;
  - `"polish"`: whether the Step 2 solution was polished (on its active set
    for α = 1, by the exact polish for every α with a diagonal `Z`), or
    `nothing` if Step 2 is skipped;
  - `"tol_v"`: the solution-space tolerance (the bounds and the rows are
    verified in the size of each variable and the terms of each row
    instead);
  - `"kkt_error"`: the KKT violation of Step 1, at most its componentwise
    tolerance on convergence (without bounds the unweighted
    max |`A`\\_kᵀ(`A`\\_k·`zhat0` − `b`)|);
  - `"scale"`, `"bound_error"` and `"eq_error"` (‖`A`\\_k z − w\\*‖₂, `nothing`
    if Step 2 is skipped).

  Of a model split into blocks, the statuses of the blocks are combined:
  `"step1"` is the first one other than *"converged"*, `"final"` the first
  fallback (else *"optimal\\_inaccurate"* if a block has it, else
  *"optimal"*), `"solver"` the solvers that ran, joined by ", " (else the
  first *"none (…)"*), `"retry"` the retries joined by "; ", `"polish"`
  `true` if every block that ran a solver was polished, `"tol_v"` and
  `"kkt_error"` the largest; `residual`, `"bound_error"` and `"eq_error"` are
  those of the whole model.
- `kappaC`, `kappaB`, `kappaA`: the condition numbers of the constraint rows
  C\\_canon, of `A`·C\\_canon⁺ and of `A`.
- `nrmse`, `nrmse_partial`, `r2_partial`: the NRMSE of the full system and
  the NRMSE and R² of the `M` block (`NaN` without `M` rows).
- `z_lower`, `z_upper`, `x_lower`, `x_upper`, `y_lower`, `y_upper`:
  heuristic condition-weighted sensitivity bands
  `z` ∓ |`z`|·κ(`A`)·‖`b` − `A`z‖₂ / ‖`b`‖₂ (no statistical coverage).
- `seed`, `rng`: the seed of the diagnostics (*123456789*) and its
  generator.

The diagnostics [`corr`](@ref), [`ttest`](@ref), [`cv_alpha`](@ref) and
[`summary`](@ref) apply to the model.

A [`CLSPError`](@ref) is thrown for malformed or inconsistent inputs: a
`problem` that is not a string; a missing `b`; neither `C`, `M` nor (`m`,
`p`); for AP, a missing `m` or `p`, an `m`, `p`, `i` or `j` that is not a
positive whole number or an indivisible `i` or `j`; a missing `C` or `M` for
CMLS; non-conformable blocks; complex, ragged, non-numeric, `missing` or
non-finite (`NaN` or `Inf`) entries in `C`, `S`, `M`, `b` or `Z`; `r` < 1;
an invalid `Z`; invalid `bounds`; `bounds`, `slack_sign` or `scale` with a
non-diagonal `Z`; bounds excluding 0 on a coordinate excluded by `Z`; an
invalid `alpha`, `rcond`, `tolerance`, `iteration_limit`,
`cond_tolerance`, `solver` or flag; a failed pseudoinverse (see
[`CLSPError`](@ref) for the messages). A warning is issued if the bounded
Step 1 does not converge (a cycle at a point that fails the KKT
verification, `iteration_limit` passes or a failed KKT verification; the
Clarabel fallback is then used), if the rows of a connected block of `A`
differ in scale by more than 1e12 or if Step 2 falls back to `zhat`.

# Warnings and troubleshooting

A warning is an `@warn` log record, and the result is still returned: the
outcome is recorded in `model.status`, which is the reliable way to check a
fit programmatically. `Logging.with_logger(Logging.NullLogger()) do … end`
silences the warnings.

**Warnings of `clsp()` and `solve!()`**

- `Bounded least-squares active set did not converge (<reason>); using Clarabel
  BVLS`

  The active-set method of the bounded Step 1 cycled at a point that failed the
  KKT verification (*cycle*), reached `iteration_limit` passes
  (*iteration\\_limit*) or its solution failed the KKT verification (*KKT error
  …, … times its componentwise tolerance*). The Clarabel fallback solved the
  same problem, and its solution passed the same verification;
  `status["step1"]` = *"bvls fallback"*. Usually nothing is to be done: the
  result is a verified bounded least-squares solution. If it occurs often, check
  the scaling of the columns (`scale = true`, see *Limitations*) or, for
  *iteration\\_limit*, increase `iteration_limit`.
- `Bounded least-squares active set did not converge (<reason>; Clarabel BVLS:
  <error>); the last feasible estimate is kept`

  Both methods failed. `zhat` is the last feasible point of the active-set
  method: it satisfies the bounds but is not a verified minimizer;
  `status["step1"]` = *"not converged: <reason>"*, and `status["kkt_error"]`
  gives its KKT violation. Step 2 is still run, but its target w\\* is then not
  the bounded least-squares fit. Do not use the estimate as a least-squares
  solution. Equilibrate the columns with `scale = true` (or rescale the columns
  of `C`, `S` and `M` and the bounds yourself), or discard near-null directions
  with a larger `rcond`.
- `the rows of a connected block of A differ in scale by a factor of <ratio> (>
  1e+12): its small rows are met only to the rounding of its large ones, and
  their fit may be inaccurate`

  In a connected block of `A`\\_k, the row scales (|`A`|·|`zhat`| + |`b`|)\\_i
  differ by more than the supported range, 1e12 (see *Connected blocks*): the
  SVD, the least-squares solves and the solvers meet the small rows only to
  about eps times the large ones. The result is still returned, also as
  *"optimal"* with `status["polish"]` `true`. Check the small rows of the block
  (`b .- A * z`). Measure the large and the small quantities in units closer to
  each other, or model them as separate blocks (no unknown in common), which are
  solved apart.
- `Step 2 failed (<reason>); falling back to zhat`

  Step 2 was not accepted: the solver threw an error (`SolverError: …`),
  returned a status other than *"optimal"* or *"optimal\\_inaccurate"* (`status
  …`) or its solution failed the verification (`verification failed: a bound is
  crossed by … times its tolerance`, `verification failed: ‖A_k⁺·(A_k·z -
  w*)‖₂ = … > tol_v = …`, `verification failed: a row of A_k·z = w* is unmet by
  … times its tolerance` for a row missed in its own terms, e.g. a small row
  next to large ones, or `objective … exceeds that of zhat, …`; `final
  verification failed: …` for the check of the returned `z`). With the default
  solvers or `solver = "CLARABEL"`, this happens only after the retries (with
  Clarabel, and with Clarabel at `static_regularization_constant` = 1e-12).
  `z` = `zhat`, `status["final"]` = *"fallback: <reason>"*, and `residual` is
  that of `zhat`. The Step 1 estimate remains a (bounded) least-squares
  solution; only the selection by α is lost. Try `scale = true`, the other
  solver (`solver = "CLARABEL"` or `"OSQP"`) or solver options passed as
  keywords; for an unmet row, α = 1 (whose polish usually meets every row) or
  tighter solver tolerances. Without active bounds or signed slacks and with a
  diagonal `Z`, Step 2 does not change `zhat`, and `final = false` skips it.

With sd(`b`) = 0, i.e. all entries of `b` (of `b`\\_M for R² and the partial
NRMSE) exactly equal, `clsp()` issues no warning: NRMSE is `Inf`, R² is
`NaN`, the p-values of `ttest()` are `NaN` (with a warning) and for `r` > 1
the iteration stops after the second iteration.

**Warnings of the diagnostics**

- `corr(): <N> of <k> refits failed (<reasons>)`

  *N* of the *k* row-deletion refits had a Step 1 that did not converge (*step1:
  …*) or a Step 2 fallback (*final: …*); they are counted in
  `model.rmsa_failures`, and their values are still included in the correlogram.
  Interpret the affected rows with care; the causes are those of the warnings
  above.
- `ttest(): <N> of <S> refits failed (<reasons>)`

  The same for the refits of `ttest(model; simulate = true)`, counted in
  `failures`; their NRMSE values are still included in the null sample.
- `No M-block present in A; falling back to full NRMSE t-test.`

  `partial = true` for a model without model rows. Use `partial = false`.
- `The NRMSE is not finite (sd(b) = 0); p-values are undefined (nan).`

  The observed NRMSE or a value of the null sample is `Inf`, i.e. sd(`b`) = 0
  (sd(`b`\\_M) = 0 for `partial = true`); the p-values are `NaN`, and so are
  `mean_null` and `std_null` if the null sample is not finite. This is expected
  for a constant right-hand side; use `residual` instead of the normalized
  statistics.
- `The null NRMSE sample has zero variance; p-values are undefined (nan).`

  All values of the (finite) null sample are equal, e.g. for an exact fit, so no
  t-statistic exists. Check the model; no test is possible.
- `cv_alpha(): α = [<alphas>] invalid, <N> failed fold fits (<reasons>)`

  Fold fits that failed also after the retry with Clarabel; these α are excluded
  from the selection (`valid`, `failures`). Inspect `failures`; the causes are
  those of the warnings above.
- `cv_alpha() is not informative (<reason>); best = <best>`

  The reason is one of *no M rows*, *fewer M rows (l) than folds (K)*, *final is
  False, α is not used*, *no bounds or slack signs and a diagonal Z, Step 2
  returns zhat for every α* (no refits are made in these four cases), *no valid
  α*, *one valid α* or *all α give the same predictions*. `best` is 1.0 (`NaN`
  if no α or α = 1 itself is invalid) and `informative` is `false`. This is
  expected when α cannot change the estimate: keep α = 1. Otherwise, reduce
  `folds` or inspect `failures`.

# Limitations

- **Soft constraint rows.** The rows of `C` are least-squares rows like
  those of `M`: in an inconsistent system, they are traded off against the
  model rows, and individual rows need not be met exactly. A
  hard-constraint mode is not implemented; exact restrictions are available
  only as `bounds` on x (box and sign restrictions, lo = hi to fix a value).
  A large row weight approximates a linear restriction at the cost of a
  larger κ(`A`), and `r` > 1 meets the constraint rows exactly only under
  the conditions stated in *Refinement* (see *Details*), by changing the
  estimator.
- **Signed slacks are not hard inequalities.** `slack_sign = true` restricts
  the sign of the slacks of `S`, so that an inequality row is free on its
  feasible side; on its infeasible side, it remains a least-squares row.
- **Step 2 needs active bounds.** Without active `bounds` or `slack_sign`
  and with a diagonal `Z` (in particular `Z` = I), Step 2 returns `zhat`
  for every α (the feasible anchor, without a solver), for consistent and
  inconsistent systems alike; α and `cv_alpha()` then have no effect.
- **Numerical range.** All steps use `A`\\_k, so ρ, `rank` and the estimate
  depend on the cutoff `rcond`: a discarded singular value is treated as
  exactly zero, even if the full system has an exact solution, and ρ is the
  smallest residual only within the numerical range of `A`. `kappaA` and
  the sensitivity bands are computed from `A` itself. The default cutoff
  sqrt(max(size(`A`))·eps) grows with the number of rows (exact zero rows do
  not count), so duplicating rows can discard a direction near the cutoff:
  `C` = diag(1, 2.5e-8) with `b` = (1, 1) gives x = (1, 4e7), but the same
  rows stacked twice give (1, 0). Pass a numeric `rcond` to compare fits of
  different sizes on the same numerical range.
- **Rows of very different scales.** Blocks of `A` with no unknown in common
  are solved apart when their scales differ by more than 1e6, but within a
  connected block the rows are met to their own terms only while their
  scales (|`A`|·|`zhat`| + |`b`|)\\_i differ by at most 1e12 (see *Connected
  blocks*). Beyond that, a warning is issued, and small rows (e.g. totals
  of 1 in a table with totals of 1e14) may be inaccurate although the
  status is *"optimal"* and `status["polish"]` is `true`. Within the range,
  a variable whose own rows differ in scale by more than about 1e5 can still
  stop short of its minimizer in Step 1 (see *KKT check*).
- **Ill-conditioning is reported, not removed.** A singular value above the
  cutoff is kept, and the estimate inherits its sensitivity: for
  `M` = diag(1, 1e-6), changing b₂ from 1e-6 to 2e-6 changes x₂ from 1 to 2.
  `rcond = 1e-5` discards that direction (x₂ = 0 in both cases) at the cost
  of a larger residual. Step 2 selects among solutions with the same fit and
  does not regularize this sensitivity away; `kappaA` and the sensitivity
  bands show it.
- **Which minimizer.** With bounds, Step 1 returns a bounded least-squares
  minimizer on `A`\\_k: its fitted vector is unique, but `zhat` itself is
  unique only if the free columns have full column rank. The minimum-norm
  (bounded) least-squares solution is obtained only by Step 2 with α = 1 and
  `Z` = I (exact up to rounding if `status["polish"]` is `true` or the
  anchor is feasible, within the supported range of row scales, otherwise
  within the solver accuracy); other α select by the L1/L2 distance to the
  unbounded anchor `zhat0`, not by the norm of z. For α = 0, the Lasso
  minimizer need not be unique, and the one returned depends on the solver
  (Clarabel by default).
- **Units and `r` > 1.** Multiplying `C`, `S`, `M` and `b` by a common factor
  leaves the estimate unchanged for `r` = 1 without `scale`, and with
  `scale = true` for α = 0 and α = 1, since the tolerances follow the scale
  of the problem (tested for factors from 1e-12 to 1e4 with `scale`, and up
  to 1e9 without it). Two cases depend on the factor:
  - with `scale = true` and 0 < α < 1, by the definition of the Elastic
    Net: the scaled displacement u − u\\_a changes with the factor s, the L1
    term by s and the squared L2 term by s², so that their relative weight
    depends on the units (with `C` = [3 2 2 -2; -3 3 -3 2], `b` = (2, −1),
    0 ≤ x ≤ 2 and α = 0.5, multiplying `C` and `b` by 0.01 moves x₁ from
    0.3195 to 0.3956);
  - with `r` > 1 and `scale = false`: the refinement block
    `Q` = diag(−sign(e\\_M)) has entries ±1 in any units, so the minimum-norm
    trade-off between x and the `Q` slacks depends on the units of `M` and
    `b` (for `C`, `M`, `b` multiplied by 1e-9, x can change by the order of
    x itself). With `scale = true`, the columns of `Q` are equilibrated like
    the others, and the estimate does not depend on a common factor.
- **`r` > 1 and rounding.** The signs of `Q` are taken from residuals that
  may be rounding noise: a residual of a model row that is zero in exact
  arithmetic and computed as e.g. 6e-33 in a row whose own terms are of
  that order is not covered by the relative cutoff of *Refinement* and takes
  a sign, so that its residual slack enters the next fit and can change x
  by the order of x itself. `C` = [1 2], `M` = [1 0], `b` = (1, 0), x ≥ 0 and
  `r` = 2 give x = (0, 1/2) when the first fit returns x₁ = 0 exactly
  (rclsp, pyclsp and CLSPModels.jl on Julia 1.13) and x = (1/9, 4/9) when it
  returns x₁ = 6e-33 (CLSPModels.jl on Julia 1.10). The rule is that of rclsp and
  pyclsp. Different BLAS builds round differently, so `r` > 1 results can
  differ between Julia versions or platforms, as they can between
  implementations; compare `r` > 1 fits by `nrmse_partial` and the
  constraint rows, not by x, or use `r` = 1.
- **Solver paths with nearly dependent columns.** When the free columns of
  `A`\\_k are nearly dependent (e.g. two almost equal columns) and OSQP
  fails, the Clarabel retry may return a point within its tolerance that
  crosses a bound by about 1e-9 and has a lower objective than the exact
  minimizer of the Step 2 program, with `status["polish"]` `false`. rclsp and
  pyclsp keep such a point too, so the result can differ between Julia
  versions, platforms, implementations and even row orders: rclsp itself
  returns either point depending on the order of the rows.
- **Units of x and 0 < α < 1.** The Elastic Net weighs the L1 distance
  ‖z − `zhat0`‖₁, which grows linearly with the magnitude of the values of x,
  against the squared L2 distance ‖z − `zhat0`‖₂², which grows
  quadratically, so that a given α in (0, 1) acts differently in different
  units of x (e.g. a table in thousands instead of units of a currency): in
  large units, every α > 0 acts nearly like Ridge, in small units every
  α < 1 nearly like Lasso. α = 0 and α = 1 select the same solution in any
  units. With `C` = [3 2 2 -2; -3 3 -3 2], `b` = (2, −1), 0 ≤ x ≤ 2 and
  α = 0.5, x₁ = 0.3956 equals the Lasso estimate, but with `b` and the
  bounds multiplied by 100 (x in a unit 100 times smaller), x₁/100 = 0.3502,
  close to the Ridge estimate 0.3492. The candidates between 0 and 1 of
  `cv_alpha()` are therefore comparable only within fixed units. Fix the
  units of the data before choosing α, or use α = 0 or α = 1.
- **Scaling.** The tolerances are relative (to the terms of each row and of
  each gradient component (|`A`\\_k|ᵀ(|`A`\\_k|·|z| + |`b`|))\\_j, the size of
  each unknown, the scale s\\_u of the unknowns and σ\\_max), but by default the
  columns are not scaled, and columns of very different magnitude are hard
  for both steps: the bounded Step 1 may then fall back or not converge, and
  Step 2 may fall back to `zhat`. With `scale = true` (or with columns
  rescaled to unit norm before the fit), such failures are rare. The
  fallbacks keep a feasible Step 1 estimate and are reported (see *Warnings
  and troubleshooting*). If no singular values are discarded, scaling does
  not change the (bounded) least-squares fit, but it changes the
  minimum-norm selection of underdetermined problems, which is then made in
  the scaled variables (see `scale`).
- **Heuristic diagnostics.** The t-tests compare the observed NRMSE with the
  mean of a resampled or simulated null sample (for the bootstrap, close to
  the observed value by construction); the sensitivity bands are
  condition-weighted heuristics without statistical coverage; the RMSA and
  the correlogram describe the geometry of the constraint rows and the
  effect of deleting them, not statistical significance. The diagnostic
  refits that failed are counted but still included.
- **Cross-validation assumptions.** `cv_alpha()` holds out random model rows
  and never constraint rows: this assumes that random row splits suit the
  application (blocked or forward folds for time-dependent data are not
  provided), and constraint rows computed from the observed `b`\\_M leak the
  held-out outcomes. Small differences between the candidates need not
  translate into a better estimate.
- **Dense linear algebra and problem size.** All matrices are dense Julia
  matrices (`Matrix{Float64}`), including the projector `Z` of size
  (n + s) × (n + s), which is stored also when it is the identity. Every
  fit computes an SVD of `A`·`Z` (in every refinement iteration), checks the
  idempotency of `Z` by the dense product `Z`·`Z` and builds a new JuMP
  model for every Step 2 solve, so time and memory grow quickly with the
  number of unknowns; `corr()` (k refits), `ttest(simulate = true)`
  (`sample_size` refits) and `cv_alpha()` (`length(alphas)`·`folds` refits)
  multiply the cost.

# References

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step
Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*,
*13*(21), 3476. <https://doi.org/10.3390/math13213476>

# See also

[`solve!`](@ref), [`CLSPModel`](@ref), [`corr`](@ref), [`ttest`](@ref),
[`cv_alpha`](@ref), [`summary`](@ref), [`canonize!`](@ref),
[`CLSPError`](@ref)

# Examples

```julia
using CLSPModels
# AP (TM), based on known row and column sums of X (3 × 3), X to be estimated
b       = [1, 10, 10,                               # row sums
           1, 10, 10]                               # column sums
model_u = clsp(problem = "ap", b = b, m = 3, p = 3)                  # free
model_b = clsp(problem = "ap", b = b, m = 3, p = 3,
               bounds = (0, nothing))                                # x ≥ 0
round.(model_u.x; digits = 4), round.(model_b.x; digits = 4)
findall(model_b.fixed), model_b.residual
```

```julia
using CLSPModels, Random
# CMLS (RP) with an inequality restriction β₁ + β₂ ≤ 1 encoded in S:
# β₁ + β₂ + s = 1, where S₁₁ = +1 encodes ≤ if s ≥ 0
rng = Xoshiro(1)
D   = [ones(50) randn(rng, 50)]                     # constant, regressor
y   = D * [0.8, 0.6] .+ 0.1 .* randn(rng, 50)       # β₁ + β₂ = 1.4
for (label, sign) in (("free slack", false), ("s ≥ 0", true))
    model = clsp(problem = "cmls", C = [1.0 1.0], S = fill(1.0, 1, 1),
                 M = D, b = [1; y], slack_sign = sign, alpha = 1)
    println(label, ": β = ", round.(vec(model.x); digits = 4),
            ", s = ", round(model.y[1]; digits = 4))
end
```

```julia
using CLSPModels
# AP (TM) with inconsistent totals (row sums 21, column sums 22) and x ≥ 0:
# every α attains the same residual ρ
b = [1, 10, 10, 1, 10, 11]
for alpha in (0, 0.5, 1)                            # Lasso, Elastic Net, Ridge
    model = clsp(problem = "ap", b = b, m = 3, p = 3, bounds = (0, nothing),
                 alpha = alpha)
    st    = model.status
    println("α = ", alpha, ": final = ", st["final"], ", solver = ",
            st["solver"], ", ρ = ", round(model.rho; digits = 4),
            ", residual = ", round(model.residual; digits = 4))
end
```

```julia
using CLSPModels, LinearAlgebra
# a diagonal Z excludes the 4th coefficient (Bott–Duffin inverse)
D = [1.0 0.3 -1.2 0.5; 1 -0.7 0.4 1.1; 1 1.5 0.2 -0.3; 1 -0.2 -0.9 0.8;
     1 0.9 1.3 -1.4]
y = D * [1.0, 0.5, -0.5, 0.0] .+ [0.05, -0.02, 0.01, 0.03, -0.04]
model = clsp(M = D, b = y, Z = Matrix(Diagonal([1.0, 1, 1, 0])))
round.(vec(model.x); digits = 4), model.rank, summary(model)["inverse"]
```

```julia
using CLSPModels
# the constraint row x₁ + x₂ = 1 conflicts with the model rows x₁ = 1,
# x₂ = 2: r > 1 moves the misfit of the model rows into the residual slacks
for r in (1, 3)
    model = clsp(C = [1.0 1.0], M = [1.0 0.0; 0.0 1.0], b = [1, 1, 2], r = r)
    println("r = ", r, ": x = ", round.(vec(model.x); digits = 4),
            ", y_res = ", round.(model.y; digits = 4))
end
# two nearly collinear constraint rows: rcond discards the small direction
for rc in (nothing, 1e-4)
    model = clsp(C = [1.0 1.0; 1.0 1.0 + 1e-6], b = [2, 2.001], rcond = rc)
    println("rcond = ", rc, ": rank = ", model.rank, ", x = ",
            round.(vec(model.x); digits = 4))
end
```

```julia
using CLSPModels
# one budget row whose columns differ in magnitude by a factor of 1000
for sc in (false, true)
    model = clsp(C = [1000.0 1.0], b = [1000.0], scale = sc)
    println("scale = ", sc, ": x = ", round.(vec(model.x); digits = 6))
end
# AP (TM) 3 × 3: a zero diagonal as soft model rows vs. exact zeros by bounds
b       = [10, 1, 1, 10, 1, 1]
model_s = clsp(problem = "ap", m = 3, p = 3, b = b, bounds = (0, nothing),
               zero_diagonal = true)
lohi    = [div(v, 3) == v % 3 ? (0, 0) : (0, nothing) for v in 0:8]
model_h = clsp(problem = "ap", m = 3, p = 3, b = b, bounds = lohi)
round.(model_s.x; digits = 4), round.(model_h.x; digits = 4)
```
"""
clsp(; kwargs...) = solve!(CLSPModel(); kwargs...)

"""
    solve!(model::CLSPModel; kwargs...)

Refit `model` in place with the keywords of [`clsp`](@ref) (the counterpart
of pyclsp's `solve()` on an existing object) and return it.

# Arguments

- `model` (*CLSPModel*): a fitted model, or an empty one (`CLSPModel()`), in
  which case `solve!()` is the same as [`clsp`](@ref).
- `kwargs...`: the keywords of [`clsp`](@ref) (`problem`, `C`, `S`, `M`,
  `b`, `m`, `p`, `i`, `j`, `zero_diagonal`, `r`, `Z`, `rcond`, `tolerance`,
  `iteration_limit`, `final`, `alpha`, `cond_tolerance`, `bounds`,
  `slack_sign`, `scale`, `solver` and the solver options).

# Details

- **Specification.** With `C`, `M` or (`m`, `p`), the design matrix is built
  anew by [`canonize!`](@ref) and `b` is required. Without them, the stored
  specification (`A_base`, i.e. `A` without `Q`) is reused, with a new `b`
  if given (it must have as many rows as `A`).
- **Stored settings.** `final`, `rcond`, `tolerance`, `iteration_limit`,
  `Z`, `bounds`, `slack_sign` and `scale` keep their stored values when they
  are `nothing`; `bounds = (nothing, nothing)` removes stored bounds.
- **Defaults.** `alpha` (1), `cond_tolerance` (the internal cutoff 1e-14),
  `r` (1) and `solver` (the default solvers) return to their defaults unless
  given, and the solver options are replaced by those given (`solver_args`).
- **Diagnostics.** The results of [`corr`](@ref), [`ttest`](@ref) and
  [`cv_alpha`](@ref) stored in the model are cleared, so that they are
  recomputed for the new fit.
- **Failure.** A failed refit (a `CLSPError` or another error) leaves the
  model unchanged: every field is restored, not a mix of the new inputs and
  the old solution.

The diagnostics refit copies of the model with `solve!()` and the fitted
settings; `cv_alpha(model; refit = true)` refits the model itself with the
selected α.

# Returns

The refitted `model` (the same object). The warnings and errors are those of
[`clsp`](@ref).

# See also

[`clsp`](@ref), [`canonize!`](@ref), [`CLSPModel`](@ref), [`cv_alpha`](@ref)

# Examples

```julia
using CLSPModels
model = clsp(problem = "ap", m = 3, p = 3, b = [6, 5, 6, 3, 6, 8],
             bounds = (0, nothing))
solve!(model; b = [6, 5, 6, 4, 6, 7])       # new totals, stored settings
solve!(model; bounds = (nothing, nothing))  # without the stored bounds
model.x, model.status["final"]
```
"""
function solve!(model::CLSPModel; alpha = nothing, kwargs...)
    # alpha: a single value in [0, 1] (the selection from a vector was removed)
    if alpha isa Union{AbstractArray, Tuple}
        throw(CLSPError("alpha must be a single value in [0, 1]; selection " *
                        "by NRMSE was removed in 5.0.0 — use cv_alpha()."))
    end
    alpha === nothing ||
        (alpha isa Real && !(alpha isa Bool) && isfinite(alpha) &&
         0 <= alpha <= 1) ||
        throw(CLSPError("alpha must be a single value in [0, 1], got " *
                        "$(repr(alpha))."))
    # a failed (re)fit restores the model, not a mix of the new inputs and
    # the old solution
    state = deepcopy(model)
    try
        _solve_instance!(model; alpha = alpha, kwargs...)
    catch
        for f in fieldnames(CLSPModel)
            setfield!(model, f, getfield(state, f))
        end
        rethrow()
    end
end

# connected blocks of A·Z whose scales differ by more than _SPLIT are solved
# apart (each at its own scales); a block whose rows differ in scale by more
# than _RANGE is outside the supported range (a warning). _SPLIT is a Ref so
# that the tests can solve a model whole (Inf)
const _SPLIT = Ref(1e6)
const _RANGE = 1e12

# Solve the CLSP problem (documented in clsp()). If r = 1 (or there are no M
# rows) and Z is diagonal, the connected blocks of A·Z (its rows and columns
# joined by its exact nonzeros) are solved apart, Step 1 and Step 2 each at
# its own scales, when the scales of two blocks (the largest term |b_i| +
# (|A|·|c|)_i of their rows, c = the bounds' point nearest 0) differ by more
# than _SPLIT; otherwise the model is solved whole. The cutoff rcond·σ_max is
# that of the whole A·Z (rank adds up), so that the split changes the
# computation, not the estimator. The private _sub (the solve of one block
# of a split model: no split, no diagnostics of the whole model) and _cut
# (the absolute singular-value cutoff of the whole model) are set by
# _solve_blocks! only
function _solve_instance!(model::CLSPModel; problem = "", C = nothing,
                          S = nothing, M = nothing, b = nothing,
                          m = nothing, p = nothing, i = 1, j = 1,
                          zero_diagonal = false, r = 1, Z = nothing,
                          rcond = nothing, tolerance = nothing,
                          iteration_limit = nothing, final = nothing,
                          alpha = nothing, cond_tolerance = nothing,
                          bounds = nothing, slack_sign = nothing,
                          scale = nothing, solver = nothing,
                          _sub::Bool = false, _cut = nothing,
                          solver_options...)
    # (rmsa), (nrmse_ttest), (cv_alpha_result) Reset previous diagnostics
    model.rmsa = nothing
    for f in (:rmsa_i, :rmsa_dkappaC, :rmsa_dkappaB, :rmsa_dkappaA,
              :rmsa_dnrmse, :rmsa_dzhat, :rmsa_dz, :rmsa_dx, :nrmse_ttest)
        setfield!(model, f, Float64[])
    end
    model.rmsa_failures        = 0
    model.nrmse_ttest_key      = nothing
    model.nrmse_ttest_failures = 0
    model.cv_alpha_result      = nothing

    # (controls) Scalar options, validated before any use
    problem isa AbstractString || throw(CLSPError("problem must be a string."))
    for (name, v) in (("final", final), ("slack_sign", slack_sign),
                      ("scale", scale), ("zero_diagonal", zero_diagonal))
        (v === nothing || v isa Bool || (v isa Integer && v in (0, 1))) ||
            throw(CLSPError("$name must be nothing, true or false."))
    end
    cond_tolerance === nothing ||
        (cond_tolerance isa Real && !(cond_tolerance isa Bool) &&
         isfinite(cond_tolerance) && 0 <= cond_tolerance < 1) ||
        throw(CLSPError("cond_tolerance must be nothing or a finite number " *
                        "in [0, 1)."))
    # stored for the diagnostic refits (nothing: the internal cutoff)
    model.cond_tolerance = cond_tolerance === nothing ? nothing :
                           Float64(cond_tolerance)
    # one name, e.g. not ["OSQP", …]; a name that is not installed: fallback
    solver === nothing || solver isa AbstractString ||
        throw(CLSPError("solver must be nothing or the name of a solver " *
                        "(a string)."))
    # the solver options (the solver, upper-cased, and its settings; empty
    # if none), reused by the refits of corr(), ttest() and cv_alpha()
    model.solver_args = Dict{Symbol, Any}(Symbol(k) => v
                                          for (k, v) in solver_options)
    solver === nothing || (model.solver_args[:solver] = uppercase(solver))

    # (A), (b) Construct a conformable canonical form for the CLSP estimator
    if C !== nothing || M !== nothing || (m !== nothing && p !== nothing)
        canonize!(model, problem; C = C, S = S, M = M, b = b, m = m, p = p,
                  i = i, j = j, zero_diagonal = zero_diagonal)
    elseif model.A_base === nothing
        throw(CLSPError("At least one of C, M, m, or p must be provided."))
    elseif b !== nothing                               # stored A, new b
        bvec = _vector(b, "b")
        size(model.A_base, 1) == length(bvec) ||
            throw(CLSPError("The matrix A and vector b must have the same " *
                            "number of rows: A has " *
                            "$(size(model.A_base, 1)), but b has " *
                            "$(length(bvec))."))
        model.b = bvec
    end
    model.A = model.A_base                             # A without Q
    m, p    = model.spec[:m], model.spec[:p]           # dimensions of X
    size(model.A, 1) == length(model.b) ||
        throw(CLSPError("The matrix A and vector b must have the same " *
                        "number of rows: A has $(size(model.A, 1)), but b " *
                        "has $(length(model.b))."))
    k, n_x  = model.C_idx                              # rows, columns of C

    # (zhat) Settings of the first step, validated before the bounds
    (r isa Real && !(r isa Bool) && isfinite(r) && r >= 1 && r == round(r)) ||
        throw(CLSPError("Number of refinement iterations r must be ≥ 1."))
    r     = Int(min(r, typemax(Int32)))                # until convergence
    n_col = size(model.A, 2)
    if Z !== nothing
        model.Z = _matrix(Z, "Z")
    elseif model.Z === nothing
        model.Z = Matrix{Float64}(I, n_col, n_col)
    else
        model.Z = model.Z[1:min(n_col, size(model.Z, 1)),
                          1:min(n_col, size(model.Z, 2))]
    end
    (all(isfinite, model.A) && all(isfinite, model.b) &&
     all(isfinite, model.Z)) ||
        throw(CLSPError("C, S, M, b and Z must be finite (no NaN or inf)."))
    if rcond !== nothing
        (rcond isa Bool ||
         (rcond isa Real && isfinite(rcond) && 0 <= rcond < 1)) ||
            throw(CLSPError("rcond must be nothing, true, false or a finite " *
                            "number in [0, 1)."))
        model.rcond = rcond isa Bool ? rcond : Float64(rcond)
    end
    if tolerance !== nothing
        (tolerance isa Real && !(tolerance isa Bool) && isfinite(tolerance) &&
         tolerance > 0) ||
            throw(CLSPError("tolerance must be a finite positive number."))
        model.tolerance = Float64(tolerance)
    end
    if iteration_limit !== nothing
        (iteration_limit isa Real && !(iteration_limit isa Bool) &&
         isfinite(iteration_limit) && iteration_limit >= 1 &&
         iteration_limit == round(iteration_limit)) ||
            throw(CLSPError("iteration_limit must be a positive whole " *
                            "number."))
        model.iteration_limit = Int(min(iteration_limit, typemax(Int32)))
    end
    bounds     === nothing || (model.bounds     = bounds)
    slack_sign === nothing || (model.slack_sign = Bool(slack_sign))
    scale      === nothing || (model.scale      = Bool(scale))
    tol = model.tolerance
    size(model.Z, 1) == size(model.Z, 2) == n_col ||
        throw(CLSPError("Matrix Z must be symmetric, idempotent and match " *
                        "the number of columns in A: expected ($n_col, " *
                        "$n_col), got $(size(model.Z))."))
    # an absolute test (rtol = 0), since the entries of a projector are at
    # most 1 in absolute value; rtol = 1e-5 accepted e.g. Z = 0.999995 for
    # tolerance = 1e-12
    (_allclose(model.Z, model.Z'; atol = tol, rtol = 0) &&
     _allclose(model.Z * model.Z, model.Z; atol = tol, rtol = 0)) ||
        throw(CLSPError("Matrix Z must be symmetric, idempotent and match " *
                        "the number of columns in A: Z is ($n_col, " *
                        "$n_col) but not symmetric and idempotent (within " *
                        "tolerance)."))
    # (x_lb), (x_ub) Bounds on x and, if signed, on the S-block slacks
    model.x_lb, model.x_ub = _bounds(model.bounds, n_x)
    S_idx = model.S_idx
    lb_z  = fill(-Inf, n_col)                          # bounds on z
    ub_z  = fill( Inf, n_col)
    lb_z[1:n_x] = model.x_lb
    ub_z[1:n_x] = model.x_ub
    if model.slack_sign && S_idx[2] >= S_idx[1]
        lb_z[S_idx[1]:S_idx[2]] .= 0.0
    end
    bounded = any(isfinite, lb_z) || any(isfinite, ub_z)
    Z_diag  = _is_diag(model.Z, tol)
    bounded && !Z_diag &&
        throw(CLSPError("bounds require a diagonal (0/1) Z."))
    bounded && any((diag(model.Z) .< 0.5) .& ((lb_z .> 0) .| (ub_z .< 0))) &&
        throw(CLSPError("bounds conflict with Z: a coordinate excluded by Z " *
                        "(Z_jj = 0) is 0, but its bounds exclude 0."))
    model.scale && !Z_diag &&
        throw(CLSPError("scale requires a diagonal (0/1) Z."))

    # (zhat) Bounded least squares on A_k, iterated if r > 1
    eps_cut(A) = sqrt(maximum(size(A); init = 0) * eps(Float64))
    rtol(A)    = model.rcond === false ? eps_cut(A) :
                 model.rcond === true  ? model.tolerance :
                                         Float64(model.rcond)
    d          = ones(n_col)
    to_z(u)    = clamp.(_in_Z(model.Z, d .* u), lb_z, ub_z)
    model.r_max = r
    r_max       = size(model.A, 1) > k ? r : 1
    final === nothing || (model.final = Bool(final))
    model.alpha = alpha === nothing ? 1.0 : Float64(alpha)
    # (blocks) the connected blocks of A·Z (its exact nonzeros), if their
    # scales differ by more than _SPLIT, are solved apart, Step 1 and Step 2
    # each at the scales of its own rows and unknowns (r = 1, a diagonal Z;
    # see _blocks): in one solve, the rounding of a block of 1e15 reached the
    # rows of a block of 1
    blocks = !_sub && r_max == 1 ?
             _blocks(model.A, model.Z, model.b, lb_z, ub_z) : nothing
    # (optional) column scaling D = diag(d) of A·Z, u = D⁻¹·z, with
    # range-safe column lengths
    d_col(AZ) = model.scale ? [n > 0 ? 1 / n : 1.0 for n in _col_norms(AZ)] :
                              ones(size(AZ, 2))
    if blocks !== nothing
        # one cutoff for every block, rcond·σ_max of the whole A·Z·D (of its
        # rows that are not exactly zero): the split changes the
        # computation, not the estimator
        AZ  = model.A * model.Z
        A_w = AZ .* d_col(AZ)'
        A_w = A_w[vec(any(A_w .!= 0; dims = 2)), :]
        cut = try
            rtol(A_w) * (isempty(A_w) ? 0.0 : maximum(svdvals(A_w)))
        catch
            throw(CLSPError("Pseudoinverse estimate zhat failed: SVD did " *
                            "not converge."))
        end
        _solve_blocks!(model, blocks, lb_z, ub_z, solver, solver_options, cut)
        return _finish!(model, m, p, cond_tolerance)
    end
    local A_k, U_k, V_k, s_k, keep, u_hat, u0, fixed, fixed_at, s_step1
    local e_step1, lb_u, ub_u, A_r, b_r, r_in
    nrmse_prev = NaN
    for n_iter in 1:r_max
        # NRMSE of the previous iteration; Q = diag(-sign(e_M)), Z augmented
        if n_iter > 1
            nrmse_prev = _nrmse(model.b .- model.A * model.zhat, model.b)
            rows  = (k + 1):size(model.A, 1)
            M_x   = model.A[rows, 1:n_x]
            x_hat = model.zhat[1:n_x]
            b_M   = model.b[rows]
            e     = b_M .- M_x * x_hat                 # e_M = b_M - M·x
            # rounding noise, relative to the terms of each row of b_M - M·x
            e[abs.(e) .<= model.tolerance .* (abs.(b_M) .+
                                              abs.(M_x) * abs.(x_hat))] .= 0.0
            Q     = Matrix(Diagonal(-sign.(e)))
            model.A = hcat(model.A_base[:, 1:S_idx[2]],
                           vcat(zeros(k, size(Q, 2)), Q))
            Z_delta = size(model.A, 2) - size(model.Z, 1)
            if Z_delta > 0                             # augment Z by I
                model.Z = [model.Z zeros(size(model.Z, 1), Z_delta);
                           zeros(Z_delta, size(model.Z, 2)) I(Z_delta)]
                lb_z = vcat(lb_z, fill(-Inf, Z_delta))
                ub_z = vcat(ub_z, fill( Inf, Z_delta))
            end
        end
        # (optional) column scaling D = diag(d), u = D⁻¹·z
        AZ   = model.A * model.Z
        d    = d_col(AZ)
        lb_u = lb_z ./ d                               # bounds on u
        ub_u = ub_z ./ d
        # the exact zero rows of A·Z·D are left out of A_k (r_in: the rows
        # kept): one with b_i = 0 changes nothing, one with b_i ≠ 0 only adds
        # b_i² to ρ² (and residual²), and either made the rows of A_k
        # dependent
        A_d  = AZ .* d'
        r_in = vec(any(A_d .!= 0; dims = 2))
        A_r  = A_d[r_in, :]
        b_r  = model.b[r_in]
        # A_k: A·Z·D with the singular values below the cutoff set to zero
        sv   = try
            _svd(A_r)
        catch
            throw(CLSPError("Pseudoinverse estimate zhat failed: SVD did " *
                            "not converge."))
        end
        # the cutoff rcond·σ_max, the default rcond counting the rows kept,
        # or that of the whole model (a block, see _solve_blocks!)
        keep = sv.S .> (_cut === nothing ?
                        rtol(A_r) * maximum(sv.S; init = 0.0) : _cut)
        U_k  = sv.U[:, keep]
        V_k  = sv.V[:, keep]
        s_k  = sv.S[keep]
        A_k  = all(keep) ? A_r : (U_k .* s_k') * V_k'
        model.rank         = count(keep)
        # (with the zero singular values of the zero rows, min(size(A)) in
        # all)
        model.sv_discarded = vcat(sv.S[.!keep],
                                  zeros(minimum(size(A_d)) - length(sv.S)))
        # the minimum-norm least-squares estimate, refined once in the rows
        # of A_k (_refine): an SVD mixes them; the correction lies in the row
        # space, so that u0 stays minimum-norm
        p_k(rv)     = V_k * ((U_k' * rv) ./ s_k)
        u0          = _in_Z(model.Z, _refine(A_k, b_r, p_k))
        model.zhat0 = d .* u0
        # bounded least squares on A_k (BVLS), with the bound tolerance of
        # each component in the scale of its own rows (see _bvls); s_z =
        # max|b| / max|A·Z| (1 if b = 0), converted to u (divided by d), is
        # only the scale of the columns of the Clarabel fallback
        a_max = maximum(abs, AZ; init = 0.0)
        s_z   = maximum(abs, model.b; init = 0.0) / (a_max > 0 ? a_max : 1.0)
        s_z   = isfinite(s_z) && s_z > 0 ? s_z : 1.0
        if bounded
            step1    = _bvls(A_k, b_r, lb_u, ub_u, diag(model.Z) .> 0.5,
                             model.tolerance, model.iteration_limit, U_k;
                             noise = all(keep) ? nothing :
                                     (abs.(U_k) .* s_k') * abs.(V_k'),
                             s_x = s_z ./ d)
            u_hat    = step1.z
            fixed    = step1.fixed
            fixed_at = step1.fixed_at
            s_step1  = step1.status
            e_step1  = step1.kkt_error
        else
            u_hat    = u0
            fixed    = fill(false, size(model.A, 2))
            fixed_at = zeros(Int, size(model.A, 2))
            s_step1  = "converged"
            e_step1  = maximum(abs, A_k' * (A_k * u_hat .- b_r); init = 0.0)
        end
        model.zhat  = to_z(u_hat)
        model.nrmse = _nrmse(model.b .- model.A * model.zhat, model.b)
        # stop on convergence (NRMSE = Inf in both iterations if sd(b) = 0)
        model.r     = n_iter
        if n_iter > 1
            (model.nrmse == nrmse_prev ||
             abs(model.nrmse - nrmse_prev) < model.tolerance ||
             n_iter > model.iteration_limit) && break
        end
    end
    model.fixed    = fixed
    model.fixed_at = fixed_at
    if !all(isfinite, model.zhat)
        model.zhat = fill(NaN, size(model.A, 2))
        throw(CLSPError("Pseudoinverse estimate zhat failed."))
    end
    # (range) a connected block whose rows differ in scale by more than
    # _RANGE: its small rows are met only to the rounding of its large ones
    _warn_range(A_r, u_hat, b_r)

    # (z) Final solution (if available), or set model.z = model.zhat
    w = nothing
    if model.final
        a     = model.alpha
        # no equality rows or no unknowns: no solver is called
        no_eq = size(A_k, 1) == 0 || size(A_k, 2) == 0
        # scale s_u of the unknowns u for the Step 2 tolerances: ‖u_hat‖∞ of
        # the bounded Step 1 fit (else ‖u0‖∞, else 1); not the bounds (a
        # loose bound says nothing about the solution) and not u0 first
        # (huge along a small singular value)
        s_u   = 1.0
        for v in (maximum(abs, u_hat; init = 0.0),
                  maximum(abs, u0; init = 0.0))
            if isfinite(v) && v > 0
                s_u = v
                break
            end
        end
        f_val(u) = (du = u .- u0; (1 - a) * sum(abs, du; init = 0.0) +
                                  a * sum(abs2, du; init = 0.0))
        # zhat is feasible for the program, so z must not be worse
        f_hat = f_val(clamp.(u_hat, lb_u, ub_u))
        f_tol = sqrt(tol) * max(f_hat, tol * (s_u + s_u^2))
        # the correction y = (u - u_hat) / s_d from the bounded Step 1 fit
        # u_hat, which meets every row (A_k·u_hat = w*): the rows become
        # A_k·y = 0, so the solver's error scales with the size s_d =
        # ‖u_hat - u0‖∞ (≤ s_u) of the correction, not with the largest
        # unknown or row
        s_d   = 1.0
        for v in (min(maximum(abs, u_hat .- u0; init = 0.0), s_u), s_u)
            if isfinite(v) && v > 0
                s_d = v
                break
            end
        end
        user  = solver !== nothing
        s_cvx = user ? uppercase(solver) : (a == 1 ? "OSQP" : "CLARABEL")
        kw    = Dict{String, Any}(string(k) => v for (k, v) in solver_options)
        if s_cvx == "OSQP"                             # tight OSQP
            kw = merge(Dict{String, Any}("eps_abs" => 1e-10,
                                         "eps_rel" => 1e-10,
                                         "max_iter" => 100000,
                                         "polish" => true,
                                         "adaptive_rho_interval" => 50), kw)
        end
        # the solvers and their options: the default OSQP is retried with
        # Clarabel, a given SCS with its bounds scaled (see v_b), and
        # Clarabel (default or given) with a static regularization of 1e-12
        # (default 1e-8, unless given to Clarabel), which perturbs the rows
        # less
        s_reg = Dict{String, Any}("static_regularization_constant" => 1e-12)
        s_all = Tuple{String, Dict{String, Any}}[(s_cvx, kw)]
        s_cvx == "OSQP" && !user &&
            push!(s_all, ("CLARABEL", Dict{String, Any}()))
        s_cvx == "SCS" && push!(s_all, ("SCS", kw))
        if any(s -> s[1] == "CLARABEL", s_all) &&
           (s_cvx != "CLARABEL" ||
            !haskey(kw, "static_regularization_constant"))
            push!(s_all, ("CLARABEL", merge(s_reg, s_cvx == "CLARABEL" ? kw :
                                                   Dict{String, Any}())))
        end
        # bounds that no minimizer can reach are not passed to the solver:
        # f(u) ≤ f(zhat) gives |u_j - u0_j| ≤ r_u, and a loose bound far
        # outside u0 ± r_u (e.g. 1e12) degrades the solver's accuracy; the
        # verification below checks all bounds
        r_u   = min(a < 1 ? f_hat / (1 - a) : Inf,
                    a > 0 ? sqrt(f_hat / a) : Inf)
        r_b   = 2 * r_u + sqrt(tol) * s_u              # with a margin
        i_lb  = findall(isfinite.(lb_u) .& (lb_u .>= u0 .- r_b))
        i_ub  = findall(isfinite.(ub_u) .& (ub_u .<= u0 .+ r_b))
        # in units of y, each bound multiplied by s_d / v_j, v_j = the size
        # |u_hat_j| of its variable (at least tolerance·s_u, at most s_d),
        # as the rows; not for the first-order OSQP and SCS (v_j = s_d),
        # whose stopping criteria apply to the unscaled constraints; SCS is
        # retried with them
        v_b   = min.(max.(abs.(u_hat), tol * s_u), s_d)
        # (bounded) least-squares fitted vector (w) and its residual (rho),
        # also of the zero rows left out of A_k (b_i, with w*_i = 0)
        w         = A_k * u_hat                        # A_k·u0 if unbounded
        s_rho     = bounded ? "bvls" : "pinv"
        s_ok      = ("optimal", "optimal_inaccurate")  # accepted statuses
        model.rho = _norm2(vcat(b_r .- w, model.b[.!r_in]))
        # every tolerance of a row or an unknown below is componentwise: in
        # the row's own terms or the unknown's own size, with a floor equal
        # to the rounding error of the quantity computed; t_row, the terms
        # of each row at u_hat, and σ_j, the size of each unknown in its
        # largest row, (|A_k|·|u_hat| + |w*|)_i / |a_ij| over the
        # coefficients above sqrt(eps) of the largest of their column (0 in
        # no row)
        ep    = eps(Float64)
        eps_r = 30 * ep
        n_r   = size(A_k, 1)
        A_abs = abs.(A_k)
        a_nz  = A_abs .> maximum(size(A_k)) * ep * maximum(A_abs; init = 0.0)
        a_sg  = A_abs .> sqrt(ep) .* _cmax0(A_abs)'
        t_row = A_abs * abs.(u_hat) .+ abs.(w)
        sig   = _cmax0(ifelse.(a_sg, t_row ./ ifelse.(a_sg, A_abs, 1.0), 0.0))
        # absolute floor of each row (fl_row): the rounding of its unknowns,
        # 10·eps·(|A_k|·σ)_i, and the noise of a truncated A_k (singular
        # values discarded), 30·eps·(|U_k|·S_k·|V_k|'·|u|)_i
        U_a   = abs.(U_k)
        V_a   = abs.(V_k)
        rnd   = 10 * ep .* (A_abs * sig)
        nz(u) = all(keep) ? zeros(n_r) :
                eps_r .* (U_a * (s_k .* (V_a' * abs.(u))))
        fl_row(u) = rnd .+ nz(u)
        # A_k·u = w* (residual = ρ) as A_k·y = 0, each row divided by its own
        # terms at u_hat, at least tolerance·(|A_k|·σ)_i: a row of 1 is held
        # as tightly as one of 1e8
        r_d   = max.(t_row, tol .* (A_abs * sig))
        # but by at most s_d·(its largest coefficient above the rounding
        # noise): a row whose terms far exceed the correction keeps
        # coefficients of order 1; a row whose terms and unknowns are all 0
        # at u_hat, by that bound
        a_row = _rmax0(ifelse.(a_nz, A_abs, 0.0))
        r_d   = ifelse.(a_row .> 0, min.(r_d, s_d .* a_row), r_d)
        r_d   = ifelse.(r_d .> 0, r_d, ifelse.(a_row .> 0, s_d .* a_row, 1.0))
        A_y   = A_k .* (s_d ./ r_d)                    # rows of A_k·y = 0
        # the normwise checks, which can only reject a point: tol_v of the
        # error in the units of u, ‖A_k⁺·(A_k·u - w*)‖₂, reported in
        # status["tol_v"]; tol_a, the same for the anchor
        tol_v = sqrt(tol) * s_u
        tol_a = tol * s_u
        e_sol(u) = isempty(s_k) ? 0.0 : _norm2((U_k' * (A_k * u .- w)) ./ s_k)
        # largest ratio of a row's error to its tolerance (≤ 1: every row
        # met), |A_k·u - w*|_i ≤ c·(|A_k|·|u| + |w*|)_i + fl_row_i
        r_row(u, c) = maximum(abs.(A_k * u .- w) ./
                              max.(c .* (A_abs * abs.(u) .+ abs.(w)) .+
                                   fl_row(u), floatmin(Float64)); init = 0.0)
        # variables held at a bound by their row: if w*_i is, within f_lh,
        # the smallest (largest) value of row i over the bounds (e.g. a zero
        # total of cells ≥ 0), each variable of the row lies at the bound
        # that attains it in every feasible point, so a solver value within
        # its tolerance (t_v) of that bound is set there (i_fix, v_fix);
        # coefficients below sqrt(eps) of the row's largest count as 0
        a_big = A_abs .> sqrt(ep) .* _rmax0(A_abs)
        L_u   = repeat(lb_u', n_r)                     # bounds by column
        U_u   = repeat(ub_u', n_r)
        v_lo  = ifelse.(A_k .> 0, L_u, U_u)            # attains the minimum
        v_hi  = ifelse.(A_k .> 0, U_u, L_u)            # the maximum
        r_lo  = vec(sum(ifelse.(a_big, A_k .* v_lo, 0.0); dims = 2))
        r_hi  = vec(sum(ifelse.(a_big, A_k .* v_hi, 0.0); dims = 2))
        # f_lh: the rounding of the row's own terms, plus its part of w* on
        # the coefficients that count as 0, plus its floor fl_row
        f_lh  = eps_r .* t_row .+ fl_row(u_hat) .+
                vec(sum(ifelse.(a_big, 0.0, A_abs .* abs.(u_hat)'); dims = 2))
        f_lo  = isfinite.(r_lo) .& (w .- r_lo .<= f_lh)
        f_hi  = isfinite.(r_hi) .& (r_hi .- w .<= f_lh) .& .!f_lo
        v_all = ifelse.(a_big .& f_lo, v_lo,
                        ifelse.(a_big .& f_hi, v_hi, NaN))
        v_min = _cfmin(v_all)
        i_fix = findall(isfinite.(v_min) .& (v_min .== -_cfmin(-v_all)))
        v_fix = v_min[i_fix]                           # (one bound each)
        # the clipped anchor and its distance to the bounds, within the
        # tolerance of its own size plus the rounding of u0 = A_k⁺·b,
        # 30·eps·(|V_k|·S_k⁻¹·|U_k|'·|b|)_j
        u_c   = clamp.(u0, lb_u, ub_u)
        d_a   = max.(max.(lb_u .- u0, u0 .- ub_u), 0.0)
        a_in  = all(d_a .<= tol .* abs.(u0) .+
                            eps_r .* (V_a * ((U_a' * abs.(b_r)) ./ s_k)))
        retry  = nothing
        kept   = nothing                               # verified solution
        reason = nothing
        p_stat = nothing
        local z_fin, s_fin
        # the exact polish (a diagonal Z): every row in its own terms, with
        # the floor fl_row
        z_diag = isdiag(model.Z)
        # the anchor, without a solver: every row within tolerance + 30·eps
        # of its own terms (plus fl_row)
        if a_in && e_sol(u_c) <= tol_a && r_row(u_c, tol + eps_r) <= 1
            kept  = (u_c, "optimal", "none (anchor feasible)", false)
            empty!(s_all)
        elseif no_eq
            # no rows or no columns: the objective is separable, and the
            # clipped anchor is the exact minimizer
            kept  = (u_c, "optimal", "none (no equality rows)", false)
            empty!(s_all)
        end
        d_0 = (u_hat .- u0) ./ s_d
        # solve, verify and polish, else retry or fall back to zhat
        for (n_try, (s_try, s_kw)) in enumerate(s_all)
            s_cvx  = s_try
            polish = false
            # bounds scaled (v_b), except for OSQP and the first SCS try: the
            # solver resolves u_j to its accuracy times v_try_j, so the
            # tolerance of each unknown's bounds (and of its snap to a held
            # bound and of the active set of the α = 1 polish) is
            # sqrt(tolerance) times its own size, at least v_try_j
            v_try  = (s_try == "OSQP" || (s_try == "SCS" && n_try == 1)) ?
                     fill(s_d, length(v_b)) : v_b
            s_tr   = max.(abs.(u_hat), v_try)
            t_v    = sqrt(tol) .* s_tr
            res    = try
                _fn(:step2_solve, _step2_solve)(A_y, d_0, u_hat, s_d, lb_u,
                                                ub_u, i_lb, i_ub, v_try, a,
                                                s_try, s_kw)
            catch e
                e isa InterruptException && rethrow()
                (error = "SolverError: " *
                         replace(sprint(showerror, e), r"\s+" => " "),)
            end
            p_stat = haskey(res, :status) ? res.status : nothing
            reason = nothing
            if haskey(res, :error)
                reason = res.error
            elseif p_stat === nothing || !(p_stat in s_ok) ||
                   res.value === nothing || !all(isfinite, res.value)
                reason = "status " * (p_stat === nothing ? "unknown" : p_stat)
            else
                # u = u_hat + s_d·y
                z_fin  = u_hat .+ s_d .* res.value
                z_fin[i_fix] = ifelse.(abs.(z_fin[i_fix] .- v_fix) .<=
                                       t_v[i_fix], v_fix, z_fin[i_fix])
                # largest ratio of a bound's crossing to its tolerance
                e_b    = maximum(max.(max.(lb_u .- z_fin, z_fin .- ub_u),
                                      0.0) ./ t_v; init = 0.0)
                # in the subspace of Z: an excluded u_j is free in A_k·u = w*
                z_fin  = _in_Z(model.Z, clamp.(z_fin, lb_u, ub_u))
                reason = e_b <= 1 ? nothing :
                         _sprintf("verification failed: a bound is crossed " *
                                  "by %.3e times its tolerance", e_b)
                e_s    = e_sol(z_fin)                  # in units of u
                if reason === nothing && e_s > tol_v
                    reason = _sprintf("verification failed: ‖A_k⁺·(A_k·z " *
                                      "- w*)‖₂ = %.3e > tol_v = %.3e", e_s,
                                      tol_v)
                end
                f_fin  = f_val(z_fin)                  # not worse than zhat
                if reason === nothing && f_fin > f_hat + f_tol
                    reason = _sprintf("objective %.6g exceeds that of zhat, " *
                                      "%.6g", f_fin, f_hat)
                end
            end
            if reason === nothing && a == 1
                # not worse than z_fin; every row within its own terms (with
                # the floor fl_row); the tolerances of each unknown in its
                # own size (s_tr), ‖A_k·u - w*‖₂ not checked (tol_eq = Inf)
                pol    = _fn(:polish, _polish)(A_k, U_k, w, u0, z_fin, lb_u,
                                               ub_u, tol .* s_tr, t_v, Inf,
                                               f_tol, tol, fl_row)
                z_fin  = pol.u
                polish = pol.polished
            end
            if reason === nothing && z_diag
                # the solver meets the KKT conditions only relative to its
                # largest terms; the exact polish is kept if every row is met
                # in its own terms, it passes the checks above and it is not
                # worse than z_fin, else z_fin is kept
                z_p = _fn(:polish_en, _polish_en)(A_k, w, z_fin, u0, lb_u,
                                                  ub_u, a, fl_row).u
                if z_p !== nothing
                    z_p = _in_Z(model.Z, clamp.(z_p, lb_u, ub_u))
                    if _row_ratio(A_k, w, z_p, fl_row) <= 1 &&
                       e_sol(z_p) <= tol_v && f_val(z_p) <= f_val(z_fin) + f_tol
                        z_fin  = z_p
                        polish = true
                    end
                end
            end
            # every row (of the polished point for α ≤ 1), else the retry
            r_f = reason === nothing ? r_row(z_fin, sqrt(tol)) : 0.0
            if r_f > 1
                reason = _sprintf("verification failed: a row of A_k·z = w* " *
                                  "is unmet by %.3e times its tolerance", r_f)
            end
            if reason === nothing
                kept = (z_fin, p_stat, s_try, polish)
                p_stat == "optimal" && break
            end
            if n_try < length(s_all)                   # inaccurate or failed
                msg   = s_try * ": " * (reason !== nothing ? reason :
                                        "status " * p_stat)
                retry = retry === nothing ? msg : retry * "; " * msg
            end
        end
        polish = false                                 # (no verified try)
        if kept !== nothing                            # last verified
            z_fin, s_fin, s_cvx, polish = kept
            reason = nothing
        end
        if reason === nothing                          # common final check
            # (z_fin lies within its bounds: it was clipped)
            e_s    = e_sol(z_fin)
            r_f    = r_row(z_fin, sqrt(tol))
            reason = e_s <= tol_v ? nothing :
                     _sprintf("final verification failed: ‖A_k⁺·(A_k·z - " *
                              "w*)‖₂ = %.3e > tol_v = %.3e", e_s, tol_v)
            # every row, also a small one next to large ones, within
            # sqrt(tolerance) of its terms, plus its floor fl_row (zhat meets
            # them all: w* = A_k·zhat)
            if reason === nothing && r_f > 1
                reason = _sprintf("final verification failed: a row of " *
                                  "A_k·z = w* is unmet by %.3e times its " *
                                  "tolerance", r_f)
            end
        end
        if reason === nothing
            model.z     = to_z(z_fin)
            model.nrmse = _nrmse(model.b .- model.A * model.z, model.b)
        else
            @warn "Step 2 failed ($reason); falling back to zhat"
            model.z     = copy(model.zhat)
        end
        status = Dict{String, Any}(
            "step1"  => s_step1,
            "rho"    => s_rho,
            "final"  => reason === nothing ? s_fin : "fallback: " * reason,
            "solver" => s_cvx,
            "retry"  => retry,
            "polish" => polish,
            "tol_v"  => tol_v)
    else
        model.z   = copy(model.zhat)
        model.rho = nothing
        status = Dict{String, Any}(
            "step1" => s_step1, "rho" => "skipped", "final" => "skipped",
            "solver" => nothing, "retry" => nothing, "polish" => nothing,
            "tol_v" => nothing)
    end
    model.residual        = _norm2(model.b .- model.A * model.z)
    status["kkt_error"]   = e_step1
    status["scale"]       = model.scale
    status["bound_error"] = maximum(vcat(lb_z .- model.z, model.z .- ub_z,
                                         0.0))
    status["eq_error"]    = model.final ?
                            _norm2(A_k * (model.z ./ d) .- w) : nothing
    model.status          = status

    _sub && return model                               # (a block)
    _finish!(model, m, p, cond_tolerance)
end

# Connected components of the bipartite graph of the exact nonzeros of A
# (row i and column j joined if A_ij ≠ 0); a zero row or a zero column is a
# component of its own. They are numbered as by scipy's
# connected_components: in the order of their first row, then of their
# first column (k: the number of components; lab_r, lab_c: the component of
# each row and of each column)
function _components(A::AbstractMatrix)
    m, n  = size(A)
    c_of  = [findall(!=(0), view(A, q, :)) for q in 1:m]
    r_of  = [findall(!=(0), view(A, :, q)) for q in 1:n]
    lab_r = zeros(Int, m)
    lab_c = zeros(Int, n)
    k     = 0
    for q in 1:m                                       # breadth first
        lab_r[q] == 0 || continue
        k        += 1
        lab_r[q]  = k
        f_r       = [q]
        while !isempty(f_r)
            f_c = unique(reduce(vcat, c_of[f_r]; init = Int[]))
            f_c = f_c[lab_c[f_c] .== 0]
            lab_c[f_c] .= k
            f_r = unique(reduce(vcat, r_of[f_c]; init = Int[]))
            f_r = f_r[lab_r[f_r] .== 0]
            lab_r[f_r] .= k
        end
    end
    i_c        = findall(==(0), lab_c)                 # zero columns
    lab_c[i_c] = k .+ (1:length(i_c))
    (k = k + length(i_c), lab_r = lab_r, lab_c = lab_c)
end

# The connected blocks of A·Z to be solved apart, or nothing. The blocks are
# the connected components of the exact nonzeros of A·Z (no threshold) that
# have rows and columns; its zero rows and zero columns belong to no block.
# The scale of a block is the largest term of its rows, |b_i| + (|A|·|c|)_i,
# c = clamp(0, lb, ub) (the smallest feasible size of each unknown). The
# model is split if the scales of two blocks differ by more than _SPLIT (a
# block of scale 0 next to any other); otherwise, as for one block or a
# non-diagonal Z, it is solved whole (nothing), so that a model of similar
# blocks gives the results of one solve and is not slowed by many small
# ones. Returns [(rows, columns), …], the indices of each block
function _blocks(A, Z, b, lb, ub)
    (isempty(A) || !isdiag(Z)) && return nothing
    A_z    = A .* (diag(Z) .> 0.5)'                    # (a 0/1 mask)
    cc     = _components(A_z)
    r_nz   = vec(any(A_z .!= 0; dims = 2))
    c_nz   = vec(any(A_z .!= 0; dims = 1))
    ids    = sort(unique(cc.lab_r[r_nz]))
    length(ids) < 2 && return nothing
    t      = abs.(b) .+ abs.(A_z) * abs.(min.(max.(0.0, lb), ub))
    scales = [maximum(t[r_nz .& (cc.lab_r .== c)]; init = 0.0) for c in ids]
    maximum(scales) <= _SPLIT[] * max(minimum(scales), floatmin(Float64)) &&
        return nothing
    [(findall(r_nz .& (cc.lab_r .== c)), findall(c_nz .& (cc.lab_c .== c)))
     for c in ids]
end

# Solve the blocks of a split model apart and assemble it. Each block is
# solved as a model of its own (_solve_instance! with its rows, columns,
# bounds and the diagonal of Z, r = 1, the settings and solver options of
# the model): Step 1 and Step 2, with all their tolerances, at the scales of
# its own rows and unknowns, and with the absolute singular-value cutoff
# `cut` of the whole model. An unknown in no row takes its anchor 0 clipped
# to its bounds (the exact minimizer, also of the whole model); a zero row
# adds b_i² to ρ² and residual². zhat0, zhat, z, fixed and fixed_at are
# assembled; rank adds up; the discarded singular values are joined (padded
# with zeros to min(m, n) - rank values); ρ = sqrt(Σ ρ_k² + Σ b_i²) over the
# zero rows; the statuses are combined: the first step1 status that is not
# "converged", the first fallback (else "optimal_inaccurate" if one is, else
# "optimal"), the solvers that ran (else the first label "none (…)"), the
# retries joined, polish if every block that ran a solver was polished, and
# the largest tol_v and kkt_error; residual, bound_error and eq_error are of
# the whole model
function _solve_blocks!(model::CLSPModel, blocks, lb_z, ub_z, solver,
                        solver_options, cut)
    A        = model.A
    b        = model.b
    m, n     = size(A)
    free     = diag(model.Z) .> 0.5
    bounded  = any(isfinite, lb_z) || any(isfinite, ub_z)
    # unknowns in no row: the anchor 0 clipped to the bounds; fixed as by
    # Step 1 of the whole model (at a bound that excludes 0 or lb = ub, or
    # both bounds finite on one side of 0)
    z_0      = ifelse.(free, min.(max.(0.0, lb_z), ub_z), 0.0)
    in_F     = free .& (lb_z .< ub_z) .&
               (isinf.(lb_z) .| isinf.(ub_z) .| ((lb_z .< 0) .& (ub_z .> 0)))
    fixed    = bounded .& free .& (.!in_F .| (z_0 .!= 0))
    fixed_at = Int.(fixed)
    zhat0    = zeros(n)
    zhat     = copy(z_0)
    z        = copy(zhat)
    r_out    = trues(m)                                # zero rows
    rank     = 0
    svs      = Float64[]
    sts      = Dict{String, Any}[]
    rhos     = Float64[]
    spec     = copy(model.spec)
    spec[:m] = nothing
    spec[:p] = nothing
    for (R, J) in blocks
        s_b                 = CLSPModel()              # settings, options
        s_b.A_base          = A[R, J]
        s_b.C_idx           = (length(R), length(J))   # all columns in x
        s_b.S_idx           = (length(J) + 1, length(J))
        s_b.spec            = spec
        s_b.bounds          = hcat(lb_z[J], ub_z[J])
        s_b.rcond           = model.rcond
        s_b.tolerance       = model.tolerance
        s_b.iteration_limit = model.iteration_limit
        s_b.scale           = model.scale
        _solve_instance!(s_b; b = b[R], r = 1,
                         Z = Matrix(Diagonal(diag(model.Z)[J])),
                         final = model.final, alpha = model.alpha,
                         slack_sign = false, solver = solver,
                         solver_options..., _sub = true, _cut = cut)
        zhat0[J]    = s_b.zhat0
        zhat[J]     = s_b.zhat
        z[J]        = s_b.z
        fixed[J]    = s_b.fixed
        fixed_at[J] = s_b.fixed_at
        rank       += s_b.rank
        r_out[R]   .= false
        append!(svs, s_b.sv_discarded)
        push!(sts, s_b.status)
        push!(rhos, s_b.rho === nothing ? 0.0 : s_b.rho)
    end
    sv                 = sort(svs; rev = true)
    model.zhat0        = zhat0
    model.zhat         = zhat
    model.z            = z
    model.rank         = rank
    model.sv_discarded = vcat(sv, zeros(max(0, min(m, n) - rank - length(sv))))
    model.fixed        = fixed
    model.fixed_at     = fixed_at
    model.r            = 1
    model.nrmse        = _nrmse(b .- A * z, b)
    field(key) = [s[key] for s in sts]
    step1  = something(findfirst(!=("converged"), field("step1")), 0)
    step1  = step1 == 0 ? "converged" : field("step1")[step1]
    if model.final
        run    = filter(s -> !startswith(string(s["solver"]), "none"), sts)
        labels = unique([string(s["solver"]) for s in run])
        fins   = [string(s["final"]) for s in sts]
        q      = findfirst(f -> startswith(f, "fallback"), fins)
        fin    = q !== nothing ? fins[q] :
                 any(==("optimal_inaccurate"), fins) ? "optimal_inaccurate" :
                                                       "optimal"
        retry  = filter(v -> v !== nothing && !isempty(v), field("retry"))
        model.rho = _norm2(vcat(rhos, b[r_out]))
        status = Dict{String, Any}(
            "step1"  => step1,
            "rho"    => bounded ? "bvls" : "pinv",
            "final"  => fin,
            "solver" => isempty(labels) ? string(sts[1]["solver"]) :
                                          join(labels, ", "),
            "retry"  => isempty(retry) ? nothing : join(retry, "; "),
            "polish" => !isempty(run) && all(s -> s["polish"] === true, run),
            "tol_v"  => maximum(field("tol_v")))
    else
        model.rho = nothing
        status = Dict{String, Any}(
            "step1" => step1, "rho" => "skipped", "final" => "skipped",
            "solver" => nothing, "retry" => nothing, "polish" => nothing,
            "tol_v" => nothing)
    end
    model.residual        = _norm2(b .- A * z)
    status["kkt_error"]   = maximum(field("kkt_error"))
    status["scale"]       = model.scale
    status["bound_error"] = maximum(vcat(lb_z .- z, z .- ub_z, 0.0))
    status["eq_error"]    = model.final ?
                            _norm2(Float64.(field("eq_error"))) : nothing
    model.status          = status
    model
end

# Warn if, in a connected block of A (its exact nonzeros), the scales of the
# rows (|A|·|u| + |b|)_i differ by more than _RANGE: its small rows are then
# met only to the rounding of its large ones, and their fit may be
# inaccurate. A row counts if b_i ≠ 0 or its terms exceed the rounding level
# 30·eps of the block's largest row (a zero total of cells at 0 is no small
# row)
function _warn_range(A, u, b)
    isempty(A) && return nothing
    cc   = _components(A)
    lab  = cc.lab_r
    a_u  = abs.(A) * abs.(u)
    b_a  = abs.(b)
    t    = a_u .+ b_a
    top  = zeros(cc.k)                                 # largest row
    for q in eachindex(t)
        top[lab[q]] = max(top[lab[q]], t[q])
    end
    use  = (t .> 0) .& ((b_a .> 0) .| (a_u .> 30 * eps(Float64) .* top[lab]))
    any(use) || return nothing
    low  = fill(Inf, cc.k)                             # smallest row used
    for q in findall(use)
        low[lab[q]] = min(low[lab[q]], t[q])
    end
    ok   = isfinite.(low) .& (low .> 0)
    rate = maximum(vcat(top[ok] ./ low[ok], 1.0))
    rate > _RANGE &&
        @warn _sprintf("the rows of a connected block of A differ in scale " *
                       "by a factor of %.1e (> %.0e): its small rows are " *
                       "met only to the rounding of its large ones, and " *
                       "their fit may be inaccurate", rate, _RANGE)
    nothing
end

# Last part of the solve, after Step 1 and Step 2 (of every block of a split
# model): the variable and slack parts of z, the condition numbers of A, the
# statistics of the M rows and the sensitivity band (m, p: the dimensions of
# X; cond_tolerance: the relative singular-value cutoff of the condition
# numbers)
function _finish!(model::CLSPModel, m, p, cond_tolerance)
    k, n_x = model.C_idx

    # (x), (y) Variable and slack components of z
    model.x = _reshape(model.z[1:n_x], m, p)
    model.y = model.z[(n_x + 1):end]

    # (kappaC), (kappaB), (kappaA) Condition numbers of A itself (the cutoff
    # cond_tolerance, not rcond)
    C_canon      = model.A[1:k, :]
    model.kappaC = _cond(C_canon,                     "e", cond_tolerance)
    model.kappaB = _cond(model.A * _pinv(C_canon),    "e", cond_tolerance)
    model.kappaA = _cond(model.A,                     "e", cond_tolerance)

    # (r2_partial), (nrmse_partial) Statistics of the M block (range-safe)
    model.r2_partial    = NaN                          # no M rows
    model.nrmse_partial = NaN
    if size(model.A, 1) > k
        rows        = (k + 1):size(model.A, 1)
        b_M         = model.b[rows]
        residuals_M = b_M .- model.A[rows, 1:n_x] * model.z[1:n_x]
        model.r2_partial    = _r2(residuals_M,    b_M)
        model.nrmse_partial = _nrmse(residuals_M, b_M)
    end

    # (z_lower), (z_upper) Condition-weighted sensitivity band (range-safe
    # norms)
    b_norm = _norm2(model.b)
    dz     = b_norm > 0 ?
             model.kappaA * _norm2(model.b .- model.A * model.z) / b_norm :
             Inf                                       # b = 0: unbounded
    dz_abs = isfinite(dz) ? abs.(model.z) .* dz : fill(Inf, length(model.z))
    model.z_lower = model.z .- dz_abs
    model.z_upper = model.z .+ dz_abs

    # (x_lower), (x_upper), (y_lower), (y_upper)
    model.x_lower = _reshape(model.z_lower[1:n_x], m, p)
    model.x_upper = _reshape(model.z_upper[1:n_x], m, p)
    model.y_lower = model.z_lower[(n_x + 1):end]
    model.y_upper = model.z_upper[(n_x + 1):end]
    model
end
# an extra line to even the total number
