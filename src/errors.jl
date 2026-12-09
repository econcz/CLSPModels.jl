"""
    CLSPError(message = "An error occurred in CLSP"; code = nothing)

The exception thrown by the Convex Least Squares Programming (CLSP) routines
for invalid inputs and internal failures, the counterpart of pyclsp's
*CLSPError* and rclsp's `clspError`. It has the fields `message` (a
`String`) and `code` (`nothing` unless an error code is given; an `Int` or
a `String`), and [`as_dict`](@ref) returns them as a `Dict`. It is displayed
as `CLSPError: <message>` (with ` [Code: <code>]` if a code is given) and can
be caught selectively with
`try … catch e; e isa CLSPError || rethrow(); … end`.

A failed fit throws before the model is changed, or restores it: the model
is left as it was. A numerical step that does not reach its target issues a
warning (an `@warn` log record) instead and still returns a result; the
outcome is recorded in `model.status` (see [`clsp`](@ref), *Warnings and
troubleshooting*).

# Messages

Each item gives the message (or messages, separated by "/"), verbatim, with
"…" for the values inserted, and its cause and remedy.

**Specification and right-hand side**

- `Right-hand side vector b must be provided.` `b` is missing in a fit with new
  `C`, `M` or (`m`, `p`), or in a call of [`canonize!`](@ref).
- `At least one of C, M, m, or p must be provided.` / `At least one of C or M
  must be provided.` No specification is given and none is stored (a fit needs
  `C` and/or `M`, or `m` and `p` for AP (TM)).
- `problem must be a string.` A `problem` that is not a string.
- `The matrix A and vector b must have the same number of rows: A has …, but b
  has ….` `b` must have one entry per row of `A`: the constraint rows (for AP
  (TM), the totals and then the rows of a supplied `C`), then the model rows
  (the zeros of `zero_diagonal` are appended automatically). Checked by
  [`canonize!`](@ref) itself, so also if it is called directly, and for a new
  `b` with a stored `A`.
- `b must have … rows (C and M; the … zero-diagonal rows are appended), got ….`
  With `zero_diagonal`, `b` holds the rows of `C` and `M` only, and the zeros
  are appended; a surplus entry would be dropped without notice.

**AP (TM), CMLS (RP) and the shape of x**

- `Both m and p must be specified.` An AP (TM) problem without `m` or `p`; note
  that any `problem` string containing *"ap"* or *"tm"* selects AP (TM).
- `m = … must be divisible by i = ….` / `p = … must be divisible by j = ….`
  Group sizes that do not divide the dimensions of X.
- `m must be a positive whole number.` (likewise `p`, `i`, `j`) A dimension or
  group size that is not a finite, positive whole number (e.g. `m = 2.9`, `0`,
  `NaN`, `true`); whole floats such as `2.0` are accepted.
- `C must have … columns.` A `C` supplied to an AP (TM) problem must have
  `m`·`p` columns.
- `Both C and M must be provided.` A CMLS (RP) problem requires both blocks.
- `m = … and p = … do not match the … columns of C and M (x is m × p).` In a
  general problem, `m`·`p` must equal the number of columns, and `p` alone must
  divide it.

**Blocks and their entries**

- `C and S must have the same number of rows: … vs ….` / `C and M must have the
  same number of columns: … vs ….` Non-conformable blocks.
- `M and Q must have the same number of rows: … vs ….` A `Q` passed to
  [`canonize!`](@ref) whose rows do not match those of `M` (also a `Q` without
  `M`, which has 0 rows).
- `C must be real, not complex.` (likewise `S`, `M`, `Q`, `b`, `Z`) A complex
  array, which would lose its imaginary part.
- `C must not contain masked (missing) values.` (likewise `S`, `M`, `Q`, `b`,
  `Z`) An array with `missing` entries (the counterpart of pyclsp's masked
  arrays).
- `C must be a numeric array (not ragged) of finite floating-point values.`
  (likewise `S`, `M`, `Q`, `b`, `Z`) A non-numeric (e.g. strings), ragged or
  higher-dimensional input that cannot be converted to `Matrix{Float64}`
  (`Vector{Float64}` for `b`).
- `C must be a 2-D array.` (likewise `S`, `M`, `Q`, `Z`) A vector as a block (a
  row or a column?), or a scalar `S`, `Q` or `Z` (a scalar `C` or `M` is read as
  a 1 × 1 matrix).
- `b must have at most 1 dimension, got 2.` A matrix `b` with more than one row
  and more than one column (an n × 1 or 1 × n matrix is read as a vector).
- `C, S, M, Q and b must be finite (no NaN or inf).` Non-finite entries in the
  blocks or in `b`, checked by [`canonize!`](@ref) (also if called directly).
- `C, S, M, b and Z must be finite (no NaN or inf).` Non-finite entries in the
  inputs of a fit (also in `Z` and in a new `b` for a stored `A`); they are
  rejected before the SVD.

**Settings of the fit**

- `Number of refinement iterations r must be ≥ 1.` An `r` that is not a finite
  whole number ≥ 1 (e.g. `0`, `1.5`, `"a"`).
- `iteration_limit must be a positive whole number.` An `iteration_limit` that
  is not a finite whole number ≥ 1; values above typemax(Int32) are stored as
  typemax(Int32), i.e. no practical limit.
- `rcond must be nothing, true, false or a finite number in [0, 1).` /
  `tolerance must be a finite positive number.` An invalid cutoff (e.g. `NaN`,
  which would discard every singular value) or tolerance.
- `cond_tolerance must be nothing or a finite number in [0, 1).` An invalid
  cutoff of the condition numbers.
- `final must be nothing, true or false.` (likewise `slack_sign`, `scale`,
  `zero_diagonal`) A flag of [`clsp`](@ref) that is not `nothing`, `true`,
  `false`, 0 or 1.
- `zero_diagonal must be true or false.` A `zero_diagonal` of
  [`canonize!`](@ref), called directly, that is not `true`, `false`, 0 or 1.
- `alpha must be a single value in [0, 1]; selection by NRMSE was removed in
  5.0.0 — use cv_alpha().` / `alpha must be a single value in [0, 1], got ….` A
  vector or tuple of α, or a non-numeric, non-finite or out-of-range α (the
  message refers to pyclsp 5.0.0, rclsp 3.0.0).
- `solver must be nothing or the name of a solver (a string).` A `solver` that
  is not one string; the case does not matter (*"clarabel"*), and a name other
  than *"OSQP"* and *"CLARABEL"* leads to the fallback to `zhat` with a warning.

**Z and bounds**

- `Matrix Z must be symmetric, idempotent and match the number of columns in A:
  expected (…, …), got ….` / `Matrix Z must be symmetric, idempotent and match
  the number of columns in A: Z is (…, …) but not symmetric and idempotent
  (within tolerance).` `Z` acts on all columns of `A` (x and the slacks of `S`),
  so it is (n + s) × (n + s), and it must be a projector within `tolerance`.
- `bounds must be nothing, a (lo, hi) pair, or a sequence of … (or 1) (lo, hi)
  pairs with lo ≤ hi.` Malformed `bounds`, `NaN`, lo > hi, lo = `Inf` or hi =
  `-Inf` (which admit no finite value).
- `bounds must be real, not complex.` A complex endpoint in `bounds` (also with
  a zero imaginary part, and at any depth of a sequence of pairs).
- `bounds must be nothing, a (lo, hi) pair, or a non-empty sequence of (lo, hi)
  pairs.` An empty `bounds` (e.g. `[]`) or an array of more than 2 dimensions.
- `bounds require a diagonal (0/1) Z.` / `scale requires a diagonal (0/1) Z.`
  `bounds`, `slack_sign = true` or `scale = true` combined with a non-diagonal
  `Z`.
- `bounds conflict with Z: a coordinate excluded by Z (Z_jj = 0) is 0, but its
  bounds exclude 0.` A coordinate excluded by `Z` must admit 0.

**Numerical failures**

- `Pseudoinverse estimate zhat failed: SVD did not converge.` The SVD of `A`·`Z`
  failed (rare for finite inputs).
- `Pseudoinverse estimate zhat failed.` The Step 1 estimate is not finite (e.g.
  by overflow for extremely large entries).

**Diagnostics**

- `corr() requires a fitted model.` / `ttest() requires a fitted model.` /
  `cv_alpha() requires a fitted model.` A diagnostic called on a model that was
  not fitted.
- `reset must be true or false.` (likewise `partial`, `simulate`, `refit`) A
  flag of [`corr`](@ref), [`ttest`](@ref) or [`cv_alpha`](@ref) that is not
  `true`, `false`, 0 or 1 (e.g. the string *"no"*).
- `threshold must be a finite number.` A `threshold` of [`corr`](@ref) that is
  not a finite real number.
- `seed must be nothing or an integer in [0, …], got ….` A `seed` of
  [`ttest`](@ref) or [`cv_alpha`](@ref) outside [0, typemax(Int)].
- `sample_size must be an integer ≥ 2, got ….` / `Unsupported distribution: ….`
  Invalid arguments of [`ttest`](@ref).
- `alphas must be a sequence of values in [0, 1], got ….` / `folds must be an
  integer ≥ 2, got ….` Invalid arguments of [`cv_alpha`](@ref).

# See also

[`as_dict`](@ref), [`clsp`](@ref), [`canonize!`](@ref)

# Examples

```julia
using CLSPModels
e = try
    clsp(problem = "ap", b = [1, 2, 3, 3], m = 2, p = 2, i = 3)
catch err
    err isa CLSPError || rethrow()
    err
end
e.message                             # "m = 2 must be divisible by i = 3."
as_dict(e)
```
"""
struct CLSPError <: Exception
    message::String
    code::Union{Nothing, Int, String}
end
CLSPError(message::AbstractString = "An error occurred in CLSP";
          code = nothing) = CLSPError(String(message), code)

function Base.showerror(io::IO, e::CLSPError)
    print(io, "CLSPError: ", e.message)
    e.code === nothing || print(io, " [Code: ", e.code, "]")
end

"""
    as_dict(e::CLSPError)

Return the error as a dictionary (`Dict{String, Any}`) with the keys
`"error"` (the message) and `"code"` (the error code, `nothing` if none was
given), the counterpart of `as_dict()` of pyclsp's *CLSPError*.

# See also

[`CLSPError`](@ref)

# Examples

```julia
using CLSPModels
as_dict(CLSPError("Invalid input."; code = 7))
```
"""
as_dict(e::CLSPError) = Dict{String, Any}("error" => e.message,
                                          "code"  => e.code)
# an extra line to even the total number
