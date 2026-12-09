################################################################################
# Input checks (the messages of pyclsp 5.1.0 and rclsp 3.1.0)
################################################################################
# a real matrix as Matrix{Float64}; a scalar C or M is 1 × 1 (`row`), and a
# vector is rejected (it could be a row or a column), as in pyclsp
function _matrix(x, name::AbstractString; row::Bool = false)
    x isa Union{AbstractArray{<:Complex}, Complex} &&
        throw(CLSPError("$name must be real, not complex."))
    if x isa Real && !(x isa Bool)
        row || throw(CLSPError("$name must be a 2-D array."))
        return fill(Float64(x), 1, 1)
    end
    x isa AbstractVector && throw(CLSPError("$name must be a 2-D array."))
    x isa AbstractMatrix ||
        throw(CLSPError("$name must be a numeric array (not ragged) of " *
                        "finite floating-point values."))
    eltype(x) <: Bool && return Float64.(x)
    any(v -> v === missing, x) &&
        throw(CLSPError("$name must not contain masked (missing) values."))
    try
        return Matrix{Float64}(x)
    catch
        throw(CLSPError("$name must be a numeric array (not ragged) of " *
                        "finite floating-point values."))
    end
end

# a real vector as Vector{Float64} (a scalar, a vector or an n × 1 matrix)
function _vector(x, name::AbstractString)
    x isa Union{AbstractArray{<:Complex}, Complex} &&
        throw(CLSPError("$name must be real, not complex."))
    x isa Real && return [Float64(x)]
    if x isa AbstractMatrix
        size(x, 2) == 1 || size(x, 1) == 1 ||
            throw(CLSPError("$name must have at most 1 dimension, got 2."))
        x = vec(x)
    end
    x isa AbstractVector ||
        throw(CLSPError("$name must be a numeric array (not ragged) of " *
                        "finite floating-point values."))
    any(v -> v === missing, x) &&
        throw(CLSPError("$name must not contain masked (missing) values."))
    try
        return Vector{Float64}(x)
    catch
        throw(CLSPError("$name must be a numeric array (not ragged) of " *
                        "finite floating-point values."))
    end
end

# a scalar, finite, positive whole number as an Int
function _whole(x, name::AbstractString)
    (x isa Real && !(x isa Bool) && isfinite(x) && x >= 1 && x == round(x) &&
     x <= typemax(Int)) ||
        throw(CLSPError("$name must be a positive whole number."))
    Int(x)
end

# true or false (also the integers 0 and 1)
function _flag(x, name::AbstractString; nothing_ok::Bool = false)
    nothing_ok && x === nothing && return nothing
    x isa Bool && return x
    x isa Integer && x in (0, 1) && return x == 1
    throw(CLSPError("$name must be $(nothing_ok ? "nothing, " : "")true " *
                    "or false."))
end

# nothing or a whole number in [0, typemax(Int)] (a seed of Random.Xoshiro)
function _seed(x)
    x === nothing && return nothing
    (x isa Integer && !(x isa Bool) && 0 <= x <= typemax(Int)) &&
        return Int(x)
    throw(CLSPError("seed must be nothing or an integer in [0, " *
                    "$(typemax(Int))], got $(repr(x))."))
end

# bounds as (lb, ub) vectors of length n_x: nothing, a (lo, hi) pair, a
# sequence of n_x (or 1) pairs, or an n_x × 2 (or 1 × 2) matrix; nothing,
# -Inf (lo) and Inf (hi) denote an unbounded side
function _bounds(bounds, n_x::Int)
    msg = "bounds must be nothing, a (lo, hi) pair, or a sequence of $n_x " *
          "(or 1) (lo, hi) pairs with lo ≤ hi."
    # a complex endpoint, also with a zero imaginary part, at any depth
    cplx(v) = v isa Complex || (v isa Union{AbstractArray, Tuple} &&
                                any(cplx, v))
    cplx(bounds) && throw(CLSPError("bounds must be real, not complex."))
    side(v, s) = v === nothing ? s :
                 (v isa Real && !(v isa Bool) && !isnan(v)) ? Float64(v) :
                 throw(CLSPError(msg))
    ispair(v) = (v isa Union{Tuple, AbstractVector}) && length(v) == 2 &&
                all(e -> e === nothing || e isa Real, v)
    pairs = if bounds === nothing
                Any[]
            elseif bounds isa AbstractMatrix
                size(bounds, 2) == 2 || throw(CLSPError(msg))
                Any[bounds[i, :] for i in axes(bounds, 1)]
            elseif ispair(bounds)
                Any[bounds]
            elseif bounds isa Union{Tuple, AbstractVector} && !isempty(bounds)
                collect(Any, bounds)
            else
                throw(CLSPError("bounds must be nothing, a (lo, hi) pair, " *
                                "or a non-empty sequence of (lo, hi) pairs."))
            end
    isempty(pairs) || length(pairs) in (1, n_x) || throw(CLSPError(msg))
    lohi = isempty(pairs) ? [(-Inf, Inf)] :
           [ispair(v) ? (side(v[1], -Inf), side(v[2], Inf)) :
                        throw(CLSPError(msg)) for v in pairs]
    # lo = Inf or hi = -Inf admits no finite value
    any(t -> t[1] > t[2] || t[1] == Inf || t[2] == -Inf, lohi) &&
        throw(CLSPError(msg))
    lb = [t[1] for t in lohi]
    ub = [t[2] for t in lohi]
    length(lb) == 1 ? (fill(lb[1], n_x), fill(ub[1], n_x)) : (lb, ub)
end

################################################################################
# Linear algebra (the cutoffs of numpy and scipy)
################################################################################
# thin SVD of a possibly empty matrix
function _svd(x::AbstractMatrix)
    n, p = size(x)
    (n == 0 || p == 0) && return (U = zeros(n, 0), S = Float64[],
                                  V = zeros(p, 0))
    F = svd(Matrix{Float64}(x))
    (U = F.U, S = F.S, V = F.V)
end

# Moore–Penrose pseudoinverse with the cutoff of scipy.linalg.pinv
function _pinv(x::AbstractMatrix)
    s = _svd(x)
    k = s.S .> maximum(size(x)) * eps(Float64) * maximum(s.S; init = 0.0)
    (s.V[:, k] ./ s.S[k]') * s.U[:, k]'
end

# minimum-norm least-squares solution (SVD, the cutoff of _pinv)
function _lstsq(A::AbstractMatrix, b::AbstractVector)
    s = _svd(A)
    k = s.S .> maximum(size(A)) * eps(Float64) * maximum(s.S; init = 0.0)
    s.V[:, k] * ((s.U[:, k]' * b) ./ s.S[k])
end

# orthonormal basis of the null space (scipy.linalg.null_space)
function _null_space(x::AbstractMatrix)
    n = size(x, 2)
    (size(x, 1) == 0 || n == 0) && return Matrix{Float64}(I, n, n)
    F   = svd(Matrix{Float64}(x); full = true)
    num = count(F.S .> maximum(F.S) * maximum(size(x)) * eps(Float64))
    F.V[:, (num + 1):n]
end

# condition number over the singular values above tolerance·σ_max (default
# 1e-14); "e": spectral, otherwise the Frobenius-type product of norms
function _cond(x::AbstractMatrix, norm::AbstractString = "e",
               tolerance = nothing)
    tol = tolerance === nothing ? 1e-14 : Float64(tolerance)
    (size(x, 1) == 0 || size(x, 2) == 0) && return NaN
    s    = svdvals(Matrix{Float64}(x))
    smax = maximum(s)
    s    = s[s .> tol * smax]
    isempty(s) && return NaN
    lowercase(first(strip(norm) * "e", 1)) == "e" && return smax / minimum(s)
    sqrt(sum(abs2, s)) * sqrt(sum(abs2, 1.0 ./ s))
end

# numpy.allclose: |a - b| ≤ atol + rtol·|b|
_allclose(a, b; atol::Real, rtol::Real = 1e-5) =
    size(a) == size(b) && all(abs.(a .- b) .<= atol .+ rtol .* abs.(b))

# Z is diagonal (up to the tolerance)
_is_diag(Z::AbstractMatrix, tol::Real) =
    _allclose(Z, Diagonal(diag(Z)); atol = tol)

# u projected onto the subspace of Z: the coordinates with Z_jj ≤ 0.5 of a
# diagonal (0/1) Z are exactly 0, else Z·u (the fit A·Z·(Z·u) is unchanged)
function _in_Z(Z::AbstractMatrix, u::AbstractVector)
    isdiag(Z) && return [Z[j, j] > 0.5 ? u[j] : 0.0 for j in eachindex(u)]
    Z * u
end

################################################################################
# Statistics (range-safe: scaled by the power of 2 of the largest entry)
################################################################################
# exponent e of m = f·2^e, 0.5 ≤ |f| < 1 (numpy.frexp; 0 for 0 or a
# non-finite m): x / 2^e of the largest |x| lies in [0.5, 1)
_exp2(m::Real) = (isfinite(m) && m != 0) ? exponent(Float64(m)) + 1 : 0

# ‖x‖₂ (Frobenius for a matrix) without overflow or underflow: x is scaled
# by the power of 2 of its largest entry (exact, so that a norm within the
# usual range equals sqrt(sum(x²)))
function _norm2(x)
    isempty(x) && return 0.0
    a = abs.(vec(x))
    k = _exp2(maximum(a))
    ldexp(sqrt(sum(abs2, ldexp.(a, -k))), k)
end

# the Euclidean norms of the columns (rows) of A, each scaled as in _norm2
function _col_norms(A::AbstractMatrix)
    size(A, 2) == 0 && return Float64[]
    size(A, 1) == 0 && return zeros(size(A, 2))
    [_norm2(view(A, :, j)) for j in axes(A, 2)]
end
_row_norms(A::AbstractMatrix) = _col_norms(permutedims(A))

# population SD without overflow or underflow (scaled as in _norm2); 0 if x
# is empty or its entries are exactly equal (finite): the mean of e.g. three
# entries of 0.1 can round, and its SD is 0, not 1.4e-17
function _std(x)
    x = collect(Float64, vec(x))
    (isempty(x) || (all(isfinite, x) && all(==(x[1]), x))) && return 0.0
    k = _exp2(maximum(abs, x))
    s = ldexp.(x, -k)
    ldexp(sqrt(sum(abs2, s .- sum(s) / length(s)) / length(s)), k)
end

# sqrt(mean(x²)) without overflow or underflow (scaled as in _norm2)
function _rms(x)
    isempty(x) && return NaN
    a = abs.(vec(x))
    k = _exp2(maximum(a))
    ldexp(sqrt(sum(abs2, ldexp.(a, -k)) / length(a)), k)
end

_pop_sd(x) = isempty(x) ? NaN : _std(x)

# NRMSE = ‖res‖₂ / sqrt(n) / sd(b) (Inf if sd(b) = 0), range-safe
function _nrmse(res, b)
    sdb = _std(b)
    sdb > 0 ? _norm2(res) / sqrt(length(b)) / sdb : Inf
end

# R² = 1 - ‖res‖² / ‖b - mean(b)‖² (NaN if sd(b) = 0): b and res are
# divided by one power of 2 (of their largest entry), so that neither the
# mean of b nor the squares overflow (exact: unchanged in range)
function _r2(res, b)
    b   = collect(Float64, vec(b))
    res = collect(Float64, vec(res))
    _std(b) > 0 || return NaN
    k   = _exp2(max(maximum(abs, b; init = 0.0), maximum(abs, res; init = 0.0)))
    b_s = ldexp.(b, -k)
    r_s = ldexp.(res, -k)
    1 - sum(abs2, r_s) / sum(abs2, b_s .- sum(b_s) / length(b_s))
end

# Frobenius norm of a matrix, Euclidean norm of a vector (range-safe)
_norm(x) = _norm2(x)

# sample SD (n - 1), NaN for fewer than two values
_sd(x) = length(x) < 2 ? NaN :
         sqrt(sum(abs2, x .- sum(x) / length(x)) / (length(x) - 1))

# row-major reshape of v to (m or length(v) / p) × (p or 1)
function _reshape(v::AbstractVector, m, p)
    nc = p === nothing ? 1 : Int(p)
    nr = m === nothing ? (nc > 0 ? length(v) ÷ nc : 0) : Int(m)
    permutedims(reshape(collect(v), nc, nr))
end

# reason of a failed diagnostic refit (nothing if it succeeded)
function _refit_failure(status)
    status["step1"] in ("converged", "bvls fallback") ||
        return "step1: " * status["step1"]
    startswith(string(status["final"]), "fallback") &&
        return "final: " * string(status["final"])
    nothing
end

# sprintf with a format built at run time (@sprintf needs a literal)
_sprintf(fmt::AbstractString, args...) =
    Printf.format(Printf.Format(fmt), args...)

# Python's repr() of a float
_pyfloat(v::Real) = isnan(v) ? "nan" :
                    (v == round(v) && abs(v) < 1e16) ? @sprintf("%.1f", v) :
                    string(Float64(v))
_g(v::Real) = isinf(v) ? (v > 0 ? "inf" : "-inf") : @sprintf("%g", v)
