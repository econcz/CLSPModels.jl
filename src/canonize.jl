"""
    canonize!(model::CLSPModel, problem::AbstractString = "";
              C = nothing, S = nothing, M = nothing, Q = nothing, b = nothing,
              m = nothing, p = nothing, i = 1, j = 1, zero_diagonal = false)

Construct the canonical design matrix `A` = [`C` `S` 0; `M` 0 `Q`] and the
right-hand side `b` of a CLSP model from user-supplied or internally
generated blocks. It is the first step of every fit, called by
[`clsp`](@ref) and [`solve!`](@ref), and is exported for advanced use (e.g.
a user-supplied `Q`); its input checks also apply when it is called
directly. It does not fit the model.

# Arguments

- `model` (*CLSPModel*): the model to update, e.g. `CLSPModel()`.
- `problem` (*AbstractString*, default = `""`): structural template,
  recognized by a substring of the lower-cased string. One of:
  - *"ap"* or *"tm"*: an allocation or tabular matrix problem (the row-sum
    and column-sum rows are built from `m`, `p`, `i` and `j`);
  - *"cmls"* or *"rp"*: constrained-model least squares (both `C` and `M`
    are required);
  - `""` or anything else: a general problem (user-defined `C` and/or
    `M`).

# Keywords

- `C`, `S`, `M` (*AbstractMatrix* or `nothing`): blocks of `A`. If `C`
  and/or `M` are provided, `A` is constructed accordingly; if both are
  `nothing` (and the problem is not AP), a `CLSPError` is thrown. For AP, a
  supplied `C` must have `m`·`p` columns and is appended below the row and
  column sums. A scalar `C` or `M` is read as a 1 × 1 matrix.
- `Q` (*AbstractMatrix* or `nothing`): an externally supplied residual
  slack block of the model rows, which encodes the sign pattern of the
  residuals of a previous iteration. Defaults to an empty (zero-column)
  block; for `r` > 1, [`clsp`](@ref) builds it internally. It must have as
  many rows as `M` (else a `CLSPError`).
- `b` (*AbstractVector*): the right-hand side, required, with one entry per
  row of `A` (for AP: the row sums, the column sums, the rows of a supplied
  `C`, then the rows of `M`). `b` and the blocks `C`, `S`, `M` and `Q` must
  be finite; this and the number of rows are checked here (else a
  `CLSPError`).
- `m`, `p` (*Integer* or `nothing`): the dimensions of X ∈ ℝ^{m×p}, required
  for AP. In other problems, they only set the shape of `x`: `m`·`p` must
  equal the number of columns of `C` and `M`, and `p` alone must divide it
  (else a `CLSPError`).
- `i`, `j` (*Integer*, default = *1*): the group sizes of the row-sum and
  column-sum rows in AP, positive whole numbers that divide `m` and `p`.
- `zero_diagonal` (*Bool*, default = `false`): if `true`, adds the soft
  model rows x\\_kk = 0 for the diagonal of X in AP and appends their zeros to
  `b` (`b` then holds the rows of `C` and `M` only). The rows are appended to
  `M` without merging: a known diagonal cell in `M` and its row x\\_kk = 0 are
  both fitted in least squares (exact zeros: equal bounds, lo = hi = 0, in
  [`clsp`](@ref)).

# Details

Depending on the problem type, it generates the allocation (tabular matrix)
constraints, appends a supplied `C` and the optional soft model rows of a
zero diagonal, and pads all missing blocks with zero blocks of conformable
size: no `S` gives no slack columns, no `C` no constraint rows and no `Q` no
residual slack columns. The row-sum and column-sum rows are built by
Kronecker products for the row-major vectorization of X. The checks are
those of [`clsp`](@ref) for these inputs (see [`CLSPError`](@ref)).

# Fields set

- `A`: the canonical design matrix [`C` `S` 0; `M` 0 `Q`] (`Matrix{Float64}`).
- `A_base`: the matrix `A` as constructed, reused by later solves (`A`
  without `Q` unless `Q` is supplied).
- `spec`: the inputs of the fit specification (a `Dict{Symbol, Any}`:
  `problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal`).
- `C_idx`: the size (rows, columns) of the `C` block.
- `S_idx`: the 1-based column range (first, last) of the `S` block in `A`
  (empty if last < first).
- `b`: the conformable right-hand side (`Vector{Float64}`).

# Returns

The updated `model` (the same object).

# See also

[`clsp`](@ref), [`solve!`](@ref), [`CLSPModel`](@ref), [`CLSPError`](@ref)

# Examples

```julia
using CLSPModels
# the canonical form of an AP (TM) problem: 3 × 3 table
b  = [4, 5, 6,                              # row sums
      3, 6, 6]                              # column sums
cf = canonize!(CLSPModel(), "ap"; b = b, m = 3, p = 3)
cf.A                                        # row sums, then column sums
cf.C_idx, cf.S_idx
```
"""
function canonize!(model::CLSPModel, problem::AbstractString = "";
                   C = nothing, S = nothing, M = nothing, Q = nothing,
                   b = nothing, m = nothing, p = nothing, i = 1, j = 1,
                   zero_diagonal = false)
    # (spec) Inputs of the fit specification
    spec = Dict{Symbol, Any}(:problem => String(problem), :C => C, :S => S,
                             :M => M, :m => m, :p => p, :i => i, :j => j,
                             :zero_diagonal => zero_diagonal)

    # (b) Ensure the right-hand side is defined
    b === nothing &&
        throw(CLSPError("Right-hand side vector b must be provided."))
    bvec = _vector(b, "b")

    C === nothing || (C = _matrix(C, "C"; row = true))
    S === nothing || (S = _matrix(S, "S"))
    M === nothing || (M = _matrix(M, "M"; row = true))
    Q === nothing || (Q = _matrix(Q, "Q"))
    lp = lowercase(problem)
    # (A) Option 1. AP (TM) problems, with an optional zero diagonal
    if occursin("ap", lp) || occursin("tm", lp)
        (m === nothing || p === nothing) &&
            throw(CLSPError("Both m and p must be specified."))
        m, p = _whole(m, "m"), _whole(p, "p")
        i, j = _whole(i, "i"), _whole(j, "j")
        m % i == 0 ||
            throw(CLSPError("m = $m must be divisible by i = $i."))
        p % j == 0 ||
            throw(CLSPError("p = $p must be divisible by j = $j."))
        spec[:m], spec[:p] = m, p
        # row- and column-sum rows by Kronecker products (row-major cells)
        row_groups = kron(kron(Matrix(1.0I, m ÷ i, m ÷ i), ones(1, i)),
                          ones(1, p))
        col_groups = kron(ones(1, m), kron(Matrix(1.0I, p ÷ j, p ÷ j),
                                           ones(1, j)))
        C === nothing || size(C, 2) == size(row_groups, 2) ||
            throw(CLSPError("C must have $(size(row_groups, 2)) columns."))
        C = C === nothing ? vcat(row_groups, col_groups) :
                            vcat(row_groups, col_groups, C)
        # append the model rows x_kk = 0 to M and keep all rows (a known
        # diagonal cell and its row x_kk = 0 are both least-squares rows)
        if _flag(zero_diagonal, "zero_diagonal")
            M_flag = M === nothing || isempty(M)
            M_diag = zeros(min(m, p), m * p)
            for k in 1:min(m, p)
                M_diag[k, (k - 1) * p + k] = 1.0
            end
            n_C  = size(C, 1)
            # b holds the C and M rows only; the zeros are appended here
            n_rhs = n_C + (M_flag ? 0 : size(M, 1))
            length(bvec) == n_rhs ||
                throw(CLSPError("b must have $n_rhs rows (C and M; the " *
                                "$(min(m, p)) zero-diagonal rows are " *
                                "appended), got $(length(bvec))."))
            M    = M_flag ? M_diag : vcat(M, M_diag)
            bvec = M_flag ? vcat(bvec[1:min(n_C, length(bvec))],
                                 zeros(min(m, p))) :
                            vcat(bvec, zeros(min(m, p)))
        end
    end

    # (A) Option 2. CMLS (RP) problems need both C and M
    (occursin("cmls", lp) || occursin("rp", lp)) &&
        (C === nothing || M === nothing) &&
        throw(CLSPError("Both C and M must be provided."))

    # (A) Option 3. General problems
    C === nothing && M === nothing &&
        throw(CLSPError("At least one of C or M must be provided."))

    # (A) Missing blocks become conformable zero matrices
    n_col = C !== nothing ? size(C, 2) : size(M, 2)
    C = C !== nothing ? C : zeros(0, n_col)
    M = M !== nothing ? M : zeros(0, n_col)
    S = S !== nothing ? S : zeros(size(C, 1), 0)
    Q = Q !== nothing ? Q : zeros(size(M, 1), 0)

    size(C, 1) == size(S, 1) ||
        throw(CLSPError("C and S must have the same number of rows: " *
                        "$(size(C, 1)) vs $(size(S, 1))."))
    size(C, 2) == size(M, 2) ||
        throw(CLSPError("C and M must have the same number of columns: " *
                        "$(size(C, 2)) vs $(size(M, 2))."))
    size(M, 1) == size(Q, 1) ||
        throw(CLSPError("M and Q must have the same number of rows: " *
                        "$(size(M, 1)) vs $(size(Q, 1))."))
    # (spec) m, p of other problems only shape x (m·p = number of columns)
    if !(occursin("ap", lp) || occursin("tm", lp))
        m === nothing || (m = _whole(m, "m"))
        p === nothing || (p = _whole(p, "p"))
        # m·p beyond typemax(Int) cannot match the columns (0: a mismatch)
        n_mp = try
            Base.checked_mul(something(m, 1), something(p, 1))
        catch e
            e isa OverflowError || rethrow()
            0
        end
        (n_mp == 0 || n_col % n_mp != 0 || (m !== nothing && p !== nothing &&
                               n_mp != n_col)) &&
            throw(CLSPError("m = $(something(m, "nothing")) and p = " *
                            "$(something(p, "nothing")) do not match the " *
                            "$n_col columns of C and M (x is m × p)."))
        spec[:m], spec[:p] = m, p
    end

    # (A) Assemble A = [C S 0; M 0 Q] and set `C_idx`, `S_idx`
    A = vcat(hcat(C, S, zeros(size(C, 1), size(Q, 2))),
             hcat(M, zeros(size(M, 1), size(S, 2)), Q))
    size(A, 1) == length(bvec) ||
        throw(CLSPError("The matrix A and vector b must have the same " *
                        "number of rows: A has $(size(A, 1)), but b has " *
                        "$(length(bvec))."))
    (all(isfinite, A) && all(isfinite, bvec)) ||
        throw(CLSPError("C, S, M, Q and b must be finite (no NaN or inf)."))
    model.A      = A
    model.b      = bvec
    model.C_idx  = (size(C, 1), size(C, 2))
    model.S_idx  = (size(C, 2) + 1, size(C, 2) + size(S, 2))

    # (A_base), (spec) Store the specification for later solves
    model.A_base = A
    model.spec   = spec
    model
end
