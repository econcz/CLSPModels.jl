# Ancillary functions of the test suite (independent references computed
# with LinearAlgebra only, ported from tests/testthat/helper-clsp.R of rclsp
# 3.1.0 and tests/test_clsp.py of pyclsp 5.1.0)
const TOL     = 1e-8                                   # numerical tolerance
const X_AP    = [0.50 0.25 0.25;                       # known AP case
                 0.25 4.75 5.0;
                 0.25 5.0  4.75]
const B_AP    = [vec(sum(X_AP; dims = 2)); vec(sum(X_AP; dims = 1))]
const X_AP_NN = [0.0 0.50 0.50;                        # min-norm, x ≥ 0
                 0.5 4.75 4.75;
                 0.5 4.75 4.75]
const A_KKT   = [1.0 -2.0; 0.0 1.0]                    # x ≥ 0: x = [1, 0]
const B_KKT   = [1.0, -1.0]
const A_RED   = [1.0 1e-8; 0.0 0.0]                    # s = 1e-8 after fixing
const B_RED   = [1.0, 0.0]
const ANCHOR  = "none (anchor feasible)"               # status["solver"]

isclose(a, b, tol = TOL) = all(abs.(vec(collect(a)) .- vec(collect(b))) .<= tol)

# largest error relative to each component (absolute for zeros)
rel_err(x, ref) = maximum(abs.(vec(x) .- vec(ref)) ./ max.(abs.(vec(ref)), 1))

# numpy's allclose
all_close(a, b; rtol = 1e-5, atol = 1e-8) =
    all(abs.(vec(collect(a)) .- vec(collect(b))) .<=
        atol .+ rtol .* abs.(vec(collect(b))))

ap_matrix(m, p) = [kron(Matrix(1.0I, m, m), ones(1, p));
                   kron(ones(1, m), Matrix(1.0I, p, p))]

function min_norm(A, b)                                # Moore–Penrose solution
    s = svd(A)
    k = s.S .> maximum(size(A)) * eps() * s.S[1]
    s.V[:, k] * ((s.U[:, k]' * b) ./ s.S[k])
end

function tsvd(A, b, cutoff)                            # truncated SVD solution
    s = svd(A)
    k = s.S .> cutoff * s.S[1]
    s.V[:, k] * ((s.U[:, k]' * b) ./ s.S[k])
end

function svd_matrix(rng, n_row, n_col, s)              # prescribed sing. values
    U = Matrix(qr(randn(rng, n_row, n_row)).Q)
    V = Matrix(qr(randn(rng, n_col, n_col)).Q)
    U[:, 1:length(s)] * Diagonal(s) * V[:, 1:length(s)]'
end

function lstsq(A, b)                                   # minimum-norm LS
    size(A, 2) == 0 && return Float64[]
    s = svd(A)
    k = s.S .> 1e-12 * maximum(s.S; init = 0.0)
    s.V[:, k] * ((s.U[:, k]' * b) ./ s.S[k])
end

states(lb, ub) = Iterators.product([vcat(0, isfinite(lb[j]) ? 1 : Int[],
                                         isfinite(ub[j]) && ub[j] > lb[j] ?
                                         2 : Int[]) for j in eachindex(lb)]...)

function bounded_ls(A, b, lb, ub)
    # bounded least squares by enumeration of the active sets (exact)
    best = (res = Inf, z = Float64[])
    for st in states(lb, ub)
        s     = collect(st)
        fs    = (s .== 0) .& (lb .< ub)
        z     = [s[j] == 1 || lb[j] == ub[j] ? lb[j] : s[j] == 2 ? ub[j] : 0.0
                 for j in eachindex(s)]
        z[fs] = lstsq(A[:, fs], b .- A[:, .!fs] * z[.!fs])
        if all(z .>= lb .- 1e-12) && all(z .<= ub .+ 1e-12)
            res = norm(b .- A * z)
            res < best.res && (best = (res = res, z = z))
        end
    end
    best
end

function exact_projection(A, w, z0, lb, ub)
    # argmin ‖z - z0‖₂ s.t. A·z = w, lb ≤ z ≤ ub (active sets)
    s    = svd(A)
    U    = s.U[:, s.S .> 1e-12 * s.S[1]]
    best = (f = Inf, z = nothing)
    for st in states(lb, ub)
        s_v = collect(st)
        fs  = s_v .== 0
        z   = [s_v[j] == 1 ? lb[j] : s_v[j] == 2 ? ub[j] : 0.0
               for j in eachindex(s_v)]
        if any(fs)
            P     = U' * A[:, fs]
            z[fs] = z0[fs] .+ lstsq(P, U' * (w .- A[:, .!fs] * z[.!fs]) .-
                                       P * z0[fs])
        end
        if norm(A * z .- w) <= 1e-10 * max(1, norm(w)) &&
           all(z .>= lb .- 1e-12) && all(z .<= ub .+ 1e-12) &&
           sum(abs2, z .- z0) < best.f
            best = (f = sum(abs2, z .- z0), z = z)
        end
    end
    best.z
end

function in_y(kw, u)
    # u in the units of the Step 2 variable y = (u - u_hat) / s_d (u_hat:
    # the bounded Step 1 fit, s_d = min(‖u_hat - zhat0‖∞, ‖u_hat‖∞)), for a
    # fit with Z = I and without scale
    m   = clsp(; kw..., final = false)
    u_h = m.zhat
    s_d = min(maximum(abs.(u_h .- m.zhat0)), maximum(abs.(u_h)))
    (u .- u_h) ./ s_d
end

function warns(f)
    # value of f() and the messages of the warnings issued
    logs, val = Test.collect_test_logs(f; min_level = Logging.Warn)
    (value = val, msg = [string(l.message) for l in logs])
end
quiet(f) = with_logger(f, NullLogger())

function with_mocks(f; kw...)
    # replacements of internal functions (see CLSPModels._MOCKS)
    for (k, v) in kw
        CLSPModels._MOCKS[k] = v
    end
    try
        f()
    finally
        empty!(CLSPModels._MOCKS)
    end
end

function with_split(f, v)
    # the scale ratio above which connected blocks are solved apart
    old = CLSPModels._SPLIT[]
    CLSPModels._SPLIT[] = v
    try
        f()
    finally
        CLSPModels._SPLIT[] = old
    end
end

# known AP case, m = p = 3
ap(; kw...) = clsp(; merge((problem = "ap", m = 3, p = 3, b = B_AP,
                            final = false), kw)...)

function consistent_general(seed, k = 2, l = 3, n = 7)
    rng = Xoshiro(seed)
    C   = randn(rng, k, n)
    M   = randn(rng, l, n)
    x0  = randn(rng, n)
    (C = C, M = M, b = [C * x0; M * x0])
end

function sign_free_reference(C, M, b)
    # x = argmin ‖x‖² + ‖b_M - Mx‖² s.t. Cx = b_C (KKT system)
    k, n = size(C)
    K    = [I + M' * M C'; C zeros(k, k)]
    rhs  = [M' * b[(k + 1):end]; b[1:k]]
    (K \ rhs)[1:n]
end

function bvls_case(kind, seed)                         # benchmark regimes
    rng = Xoshiro(seed)
    A   = kind == "over_box"         ? randn(rng, 6, 4) :
          startswith(kind, "under") ? randn(rng, 3, 6) :
                                      randn(rng, 5, 3) * randn(rng, 3, 5)
    b   = randn(rng, size(A, 1))
    lh  = kind == "under_nonnegative" ? (0.0, Inf) : (-0.3, 0.7)
    (A = A, b = b, lo = lh[1], hi = lh[2])
end

function bvls_gap(cs)
    # residual gap to the exact bounded least squares, bound violation, fit
    n   = size(cs.A, 2)
    opt = bounded_ls(cs.A, cs.b, fill(cs.lo, n), fill(cs.hi, n)).res
    out = warns(() -> clsp(C = cs.A, b = cs.b, bounds = (cs.lo, cs.hi),
                           final = false))
    z   = out.value.z
    (gap = norm(cs.b .- cs.A * z) - opt,
     viol = max(0, maximum(cs.lo .- z), maximum(z .- cs.hi)), fit = out.value,
     msg = out.msg)
end

# AP 4 × 4, x ≥ 0, with 8 known cells observed with noise (M rows): the data
# of cv_ap(0) of the rclsp tests, drawn once and frozen (CV_AP0)
cv_ap0() = clsp(problem = "ap", m = 4, p = 4,
                M = Matrix(1.0I, 16, 16)[CV_AP0.cells, :], b = CV_AP0.b,
                bounds = (0, nothing))

# a deterministic stand-in for the generator `rng` of a CLSPModel, which
# cv_alpha() and ttest() use unless a seed is given: it returns a frozen fold
# permutation (randperm), frozen normal draws (randn, the right-hand sides of
# ttest(simulate = true)) and frozen integers (rand(rng, 1:L, L), the
# bootstrap indices of ttest()), so that the folds and the samples do not
# depend on the random-number streams of the Julia version
mutable struct FrozenRNG <: Random.AbstractRNG
    perm    :: Vector{Int}
    normals :: Vector{Float64}
    ints    :: Vector{Int}
    pos_n   :: Int
    pos_i   :: Int
end
function Random.randperm(r::FrozenRNG, n::Integer)
    length(r.perm) == n || error("FrozenRNG: no permutation of length $n")
    copy(r.perm)
end
function Random.randn(r::FrozenRNG, n::Integer)
    r.pos_n + n <= length(r.normals) || error("FrozenRNG: no more normal draws")
    v = r.normals[(r.pos_n + 1):(r.pos_n + n)]
    r.pos_n += n
    v
end
function Random.rand(r::FrozenRNG, s::AbstractUnitRange{<:Integer}, n::Integer)
    r.pos_i + n <= length(r.ints) || error("FrozenRNG: no more integers")
    v = r.ints[(r.pos_i + 1):(r.pos_i + n)]
    all(in(s), v) || error("FrozenRNG: an integer outside $s")
    r.pos_i += n
    v
end
# set the generator of model m to a FrozenRNG; returns m
function frozen!(m::CLSPModel; perm = Int[], normals = Float64[], ints = Int[])
    m.rng = FrozenRNG(collect(Int, perm), collect(Float64, normals),
                      collect(Int, ints), 0, 0)
    m
end

# README Example 5 data (replication 3 of numpy's rng 7)
cv_data() = (problem = "ap", m = 4, p = 4,
             M = Matrix(1.0I, 16, 16)[CASES_510.cv_data.cells, :],
             b = CASES_510.cv_data.b, bounds = (0, nothing))

# the cases of Step 2 with bounds (an AP table and a general problem)
function bounded_cases()
    b_ap   = [1.0, 10, 10, 1, 10, 11]                  # totals differ
    rng    = Xoshiro(15)
    C      = randn(rng, 3, 6)
    M      = randn(rng, 5, 6)
    b      = 3 .* randn(rng, 8)
    bounds = [(-0.2, 0.3), (nothing, 0.1), (0, nothing), (-1, 1),
              (nothing, nothing), (0.05, 0.05)]
    [(kw = (problem = "ap", m = 3, p = 3, b = b_ap, bounds = (0, nothing)),
      A = ap_matrix(3, 3), b = b_ap, lb = zeros(9), ub = fill(Inf, 9)),
     (kw = (C = C, M = M, b = b, bounds = bounds), A = [C; M], b = b,
      lb = [-0.2, -Inf, 0, -1, -Inf, 0.05], ub = [0.3, 0.1, Inf, 1, Inf, 0.05])]
end

# a problem in large units (near-equal columns 1 and 6)
const A_LARGE = permutedims(reshape([-0.741969662134379, -2.869942022614988,
                                     0.37524254100552845, -0.7750566908269465,
                                     1.4153575632783801, -0.7419696621488822,
                                     1.174423909942914, 1.2880655000223125,
                                     -0.5835881146409665, 0.66906665378994,
                                     -1.8059453661398224, 1.1744239099314642,
                                     -1.1129796973984531, -0.2218444242755765,
                                     -1.74251333984986, 1.0456019131155418,
                                     1.465581463816146, -1.112979697400477,
                                     -0.6029957115375566, 0.6966606286022076,
                                     1.035658814097594, 0.8544780184133662,
                                     0.9157246626129039, -0.6029957115441571,
                                     -0.14354514753494238, -0.4146175619282584,
                                     -1.1293449670256432, -2.22130300070139,
                                     0.847034249411099, -0.14354514754175707],
                                    6, 5))
const B_LARGE = [0.04003122216483584, -0.2634391995388381, 0.5092753047914088,
                 0.8258035897713099, -0.20300842542200964]
