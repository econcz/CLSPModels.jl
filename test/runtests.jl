# Regression and acceptance tests for CLSPModels.jl 1.0.0 (a port of rclsp 3.1.0,
# the methodology of pyclsp 5.1.0), ported from tests/testthat of rclsp
# 3.1.0; the references are computed with LinearAlgebra (enumeration of
# active sets, SVD) or are fixed values (of rclsp 3.1.0 where stated)
using CLSPModels
using LinearAlgebra
using Logging
using Random
using Test

include("fixtures.jl")
include("helpers.jl")
include("reference.jl")

@testset "CLSPModels.jl" begin

# 0. Package under test
@testset "the package version is 1.0.0" begin
    @test pkgversion(CLSPModels) == v"1.0.0"
end

# 1. Canonical form
@testset "canonical form" begin
    rng = Xoshiro(1)
    C   = randn(rng, 2, 4)
    M   = randn(rng, 3, 4)
    S   = reshape([1.0, -1.0], 2, 1)
    b   = randn(rng, 5)
    c   = clsp(C = C, S = S, M = M, b = b, final = false)
    @test c.A == [C S; M zeros(3)]
    @test c.C_idx == (2, 4) && c.S_idx == (5, 5)
    @test c.b == b && vec(c.x) == c.z[1:4] && c.y == c.z[5:5]
    X = [1.0 2 3; 4 5 6]
    b = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1))]
    c = clsp(problem = "ap", m = 2, p = 3, b = b, final = false)
    @test c.A == ap_matrix(2, 3)
    @test isclose(c.A * vec(permutedims(X)), b, 1e-12)  # row-major
    @test size(c.x) == (2, 3) && c.x == permutedims(reshape(c.z, 3, 2))
end

# 2. Step 1 without bounds: zhat = (A·Z)⁺ b
@testset "Step 1: minimum norm and Bott–Duffin" begin
    rng = Xoshiro(2)
    C   = randn(rng, 2, 6)
    M   = randn(rng, 2, 6)
    b   = randn(rng, 4)
    c   = clsp(C = C, M = M, b = b, final = false)
    @test isclose(c.zhat, min_norm([C; M], b)) && isclose(c.A * c.zhat, b)
    c   = ap()                                         # rank 5 of 6 rows
    @test rank(ap_matrix(3, 3)) == 5
    @test isclose(c.zhat, min_norm(ap_matrix(3, 3), B_AP))
    @test abs(c.x[1, 1] + 5 / 3) < TOL
    rng = Xoshiro(3)
    A   = randn(rng, 3, 6)
    b   = randn(rng, 3)
    Z   = Matrix(Diagonal([1.0, 1, 0, 1, 1, 0]))
    old = lstsq(Z * A' * A * Z, Z * A' * b)
    c   = clsp(C = A, b = b, Z = Z, final = false)
    @test isclose(c.zhat, old) && isclose(c.zhat[[3, 6]], 0)
    U   = Matrix(qr(randn(rng, 6, 4)).Q)
    Z   = U * U'                                       # non-diagonal projector
    c   = clsp(C = A, b = b, Z = Z, final = false)
    @test isclose(c.zhat, min_norm(A * Z, b)) && isclose(Z * c.zhat, c.zhat)
end

# 3. rcond
@testset "rcond is a relative cutoff on the singular values of A·Z" begin
    A   = RCOND_DATA.A1                                # (frozen, fixtures.jl)
    b   = RCOND_DATA.b
    c   = clsp(C = A, b = b, final = false)
    @test isclose(c.zhat, tsvd(A, b, sqrt(6 * eps()))) && norm(c.zhat) < 1e4
    A   = RCOND_DATA.A2
    c   = clsp(C = A, b = b, rcond = 0.5, final = false)
    @test isclose(c.zhat, tsvd(A, b, 0.5))
    @test !isclose(tsvd(A, b, 0.5), min_norm(A, b), 1e-3)
end

# 4. Residual-sign iteration (r > 1)
@testset "r > 1" begin
    g  = consistent_general(7)
    x1 = clsp(C = g.C, M = g.M, b = g.b, r = 1, final = false).x
    for r in (2, 3, 5)
        c = clsp(C = g.C, M = g.M, b = g.b, r = r, final = false)
        @test isclose(c.x, x1) && isclose(c.A[:, 1:7] * vec(c.x), g.b)
    end
    M  = Matrix(1.0I, 9, 9)[1:1, :]
    xb = clsp(problem = "ap", m = 3, p = 3, M = M, b = [B_AP; 0.5], r = 4,
              final = false).x
    @test isclose(xb, clsp(problem = "ap", m = 3, p = 3, M = M,
                           b = [B_AP; 0.5], final = false).x)
    # the signs of Q do not change x, r > 1 iterates to them
    rng = Xoshiro(8)
    C   = randn(rng, 2, 5)
    M   = randn(rng, 4, 5)
    b   = randn(rng, 6)                                # inconsistent M rows
    ref = sign_free_reference(C, M, b)
    for s in ([1, 1, 1, 1], [-1, -1, -1, -1], [1, -1, 1, -1])
        c = canonize!(CLSPModel(); C = C, M = M, Q = Matrix(Diagonal(1.0 .* s)),
                      b = b)
        solve!(c; final = false)
        @test isclose(c.x, ref)
    end
    @test isclose(clsp(C = C, M = M, b = b, r = 3, final = false).x, ref)
end

# 5. Bounds
@testset "bounds" begin
    for bounds in ((1, 0), [(0, 1), (0, 1)], (NaN, 1), (0, NaN), "ab",
                   [(0, 1, 2)], [("a", 1)], [0, 1, 2], zeros(2, 3))
        @test_throws CLSPError ap(bounds = bounds)
    end
    U = Matrix(qr(randn(Xoshiro(1), 9, 6)).Q)
    e = try; ap(Z = U * U', bounds = (0, nothing)); catch e; e; end
    @test e isa CLSPError && occursin("bounds require a diagonal", e.message)
    c = ap()
    @test abs(c.x[1, 1] + 5 / 3) < TOL && !any(c.fixed) && all(c.fixed_at .== 0)
    c = ap(bounds = (0, nothing))
    @test isclose(c.x, X_AP_NN) && isclose(c.A * c.z, B_AP)
    @test c.fixed isa Vector{Bool} && length(c.fixed) == size(c.A, 2)
    @test c.fixed_at isa Vector{Int} && c.fixed[1] && c.fixed_at[1] >= 1
    @test all(c.fixed_at[.!c.fixed] .== 0) && all(c.fixed_at[c.fixed] .> 0)
    @test all(c.x_lb .== 0) && all(isinf, c.x_ub)
    for bounds in ([(0, nothing)], fill((0, nothing), 9), fill((0, Inf), 9),
                   (0, nothing), [zeros(9) fill(Inf, 9)])
        @test isclose(ap(bounds = bounds).x, X_AP_NN)
    end
    bounds = vcat([(0, nothing)], fill((nothing, nothing), 8))  # only x₁₁ ≥ 0
    c      = ap(bounds = bounds)
    ref    = exact_projection(ap_matrix(3, 3), B_AP, zeros(9),
                              [0; fill(-Inf, 8)], fill(Inf, 9))
    @test c.x[1, 1] >= -TOL && c.fixed[1] && count(c.fixed) == 1
    @test isclose(vec(permutedims(c.x)), ref, 1e-6)
    # upper bounds
    x_free = ap().x
    c      = ap(bounds = (nothing, 4.5))               # inactive (max 13/3)
    @test maximum(c.x) <= 4.5 + TOL && isclose(c.x, x_free)
    c      = ap(bounds = (nothing, 4))                 # active on x[2:3, 2:3]
    @test maximum(c.x) <= 4 + TOL && isclose(c.A * c.z, B_AP)
    @test isclose(c.x, [-3 2 2; 2 4 4; 2 4 4]) && count(c.fixed[1:9]) == 4
end

# 6. Signed S-block slacks
@testset "slack_sign restricts the S slacks in Steps 1 and 2" begin
    cases = Any[(C = [1.0 1.0], S = fill(1.0, 1, 1),
                 M = Matrix(1.0I, 2, 2), b = [3.0, 2, 2])]
    for d in SLACK_DATA                                # (frozen, fixtures.jl)
        push!(cases, (C = d.C, S = Matrix(Diagonal([1.0, -1, 1])), M = d.M,
                      b = d.b))
    end
    for cs in cases
        n, k = size(cs.C, 2), size(cs.S, 2)
        A    = [cs.C cs.S; cs.M zeros(size(cs.M, 1), k)]
        opt  = bounded_ls(A, cs.b, [fill(-Inf, n); zeros(k)],
                          fill(Inf, n + k)).res
        fr   = clsp(C = cs.C, S = cs.S, M = cs.M, b = cs.b, final = false)
        c    = clsp(C = cs.C, S = cs.S, M = cs.M, b = cs.b, final = false,
                    slack_sign = true)
        @test all(c.z[n .+ (1:k)] .>= -TOL)
        @test any(fr.z[n .+ (1:k)] .< -1e-6)           # a free slack < 0
        @test any(c.fixed[n .+ (1:k)])
        for alpha in (0, 0.5, 1)
            c = clsp(C = cs.C, S = cs.S, M = cs.M, b = cs.b, alpha = alpha,
                     slack_sign = true)
            @test all(c.z[c.S_idx[1]:c.S_idx[2]] .>= -TOL)
            @test norm(cs.b .- c.A * c.z) <= opt + 1e-7
        end
    end
end

# 7. Step 2
@testset "Step 2 without bounds returns zhat" begin
    g = consistent_general(13)
    for alpha in (0, 0.5, 1)
        c = clsp(C = g.C, M = g.M, b = g.b, alpha = alpha)
        @test isclose(c.z, c.zhat, 1e-6) && isclose(c.A * c.z, g.b, 1e-6)
        @test c.rho < 1e-8
    end
    C    = LS_DATA.C                                   # (frozen, fixtures.jl)
    M    = LS_DATA.M
    b    = LS_DATA.b
    A    = [C; M]
    rmin = norm(b .- A * min_norm(A, b))
    @test rmin > 1e-3                                  # truly inconsistent
    for alpha in (0, 0.5, 1)
        c = clsp(C = C, M = M, b = b, alpha = alpha)
        @test abs(norm(b .- c.A * c.z) - rmin) < TOL
        @test isclose(c.z, c.zhat, 1e-6) && abs(c.rho - rmin) < TOL
    end
    @test clsp(C = C, M = M, b = b, final = false).rho === nothing
end

@testset "Step 2 attains the bounded least-squares residual" begin
    for cs in bounded_cases()
        bls = bounded_ls(cs.A, cs.b, cs.lb, cs.ub)
        for alpha in (0, 0.5, 1)
            c = quiet(() -> clsp(; cs.kw..., alpha = alpha))
            x = c.z[1:size(cs.A, 2)]
            @test all(x .>= cs.lb .- TOL) && all(x .<= cs.ub .+ TOL)
            @test norm(cs.b .- c.A * c.z) <= bls.res + 1e-7
            @test abs(c.rho - bls.res) < 1e-7
        end
        c   = quiet(() -> clsp(; cs.kw..., alpha = 1))
        ref = exact_projection(cs.A, cs.A * bls.z, c.zhat0, cs.lb, cs.ub)
        @test maximum(abs.(c.z .- ref)) <= 1e-7        # minimum-norm projection
    end
end

# 8. Regression without bounds: x = minimum-norm solution
@testset "x is the minimum-norm solution without bounds" begin
    for seed in (101, 202, 303)
        g = consistent_general(seed, 3, 2, 8)
        A = [g.C; g.M]
        @test isclose(clsp(C = g.C, M = g.M, b = g.b, final = false).x,
                      min_norm(A, g.b))
        @test isclose(clsp(C = g.C, M = g.M, b = g.b, alpha = 1).x,
                      min_norm(A, g.b), 1e-6)
    end
end

# 9. Diagnostics on a bounded AP problem
@testset "summary(), corr() and ttest() run on a bounded AP problem" begin
    c   = clsp(problem = "ap", m = 3, p = 3, b = B_AP, bounds = (0, nothing),
               alpha = 1)
    out = sprint(show, MIME"text/plain"(), summary(c))
    @test occursin("Bounds (x)", out) && summary(c) isa CLSPSummary
    @test summary(c)["x_bounds"] == "[0, inf]" && summary(c)["n_fixed"] == 1
    @test length(corr(c).rmsa_i) == c.C_idx[1]
    t   = ttest(c; sample_size = 10)
    @test all(k -> haskey(t, k), (:p_one_left, :p_one_right, :p_two_sided,
                                  :failures))
end

# 10. Audit regressions (one test per counterexample)
@testset "a Step 2 fallback warns and reports the residual of zhat" begin
    out = warns(() -> clsp(C = A_KKT, b = B_KKT, bounds = (0, nothing),
                           alpha = 1, solver = "NOT_INSTALLED"))
    c   = out.value
    @test any(occursin("falling back", m) for m in out.msg)
    @test startswith(c.status["final"], "fallback:")
    @test c.status["solver"] == "NOT_INSTALLED"
    @test c.status["retry"] === nothing                # user solver: no retry
    @test c.z == c.zhat && abs(c.residual - 1) < TOL && abs(c.rho - 1) < 1e-7
    out = warns(() -> clsp(C = A_KKT, b = B_KKT, bounds = (0, nothing),
                           alpha = 1))
    c   = out.value
    @test isempty(out.msg)
    @test c.status["final"] in ("optimal", "optimal_inaccurate")
    @test c.status["rho"] == "bvls" && c.status["step1"] == "converged"
    @test c.status["eq_error"] <= c.status["tol_v"]
    @test abs(c.residual - c.rho) < 1e-7
    c   = clsp(C = A_KKT, b = B_KKT, final = false)
    @test c.rho === nothing && c.status["final"] == "skipped"
end

@testset "a refit replaces b and keeps the stored settings" begin
    c = clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2], final = false, rcond = 0.5)
    solve!(c; b = [3.0, 4])                            # final, rcond kept
    @test c.b == [3.0, 4] && isclose(c.x, [3, 4])
    @test !c.final && c.rcond == 0.5 && c.rho === nothing
    e = try; solve!(c; b = [1.0, 2, 3]); catch e; e; end
    @test e isa CLSPError && occursin("same number of rows", e.message)
end

@testset "ttest() is reproducible for a given seed" begin
    c  = clsp(C = reshape([1.0, 2, 3], 3, 1), b = [1.0, 4, 2], final = false)
    t1 = ttest(c; sample_size = 20, seed = 123)
    # (reset = true: drawn again from the seed, not taken from the cache)
    @test isequal(ttest(c; sample_size = 20, seed = 123, reset = true), t1)
    t2 = ttest(c; sample_size = 20, seed = 999, simulate = true,
               distribution = "uniform")
    @test isequal(ttest(c; sample_size = 20, seed = 999, simulate = true,
                        distribution = "uniform", reset = true), t2)
    e  = try; ttest(c; distribution = "cauchy"); catch e; e; end
    @test e isa CLSPError && occursin("Unsupported", e.message)
end

@testset "corr() refers to the fitted constraint rows" begin
    c = clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2], alpha = 1)
    @test abs(corr(c).rmsa) < TOL
    c = clsp(C = [1.0 0; 1 1], b = [1.0, 2], alpha = 1)
    @test abs(corr(c).rmsa - sqrt(0.5)) < TOL
end

@testset "the partial bootstrap resamples b_M - M·x" begin
    c   = quiet(() -> clsp(C = fill(1.0, 1, 1), M = fill(1.0, 2, 1),
                           b = [0.0, 1, 2], r = 3, final = false))
    e_M = [1.0, 2] .- vec(c.x)
    @test abs(c.nrmse_partial - norm(e_M) / sqrt(2) / 0.5) < TOL
    # (frozen bootstrap indices, see fixtures.jl)
    out = warns(() -> ttest(frozen!(c; ints = PB_INDICES); sample_size = 30,
                            partial = true))
    @test isempty(out.msg)
    @test out.value.std_null > 0 && out.value.mean_null > 1
    @test isfinite(out.value.p_two_sided)
    c   = clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2], final = false)
    out = warns(() -> ttest(c; sample_size = 10, seed = 1))
    @test any(occursin("zero variance", m) for m in out.msg)
    @test isnan(out.value.p_two_sided) && isnan(out.value.p_one_left)
    for n in (1, 0, 2.5, "a")
        @test_throws CLSPError ttest(c; sample_size = n)
    end
end

@testset "the sensitivity bands are ordered" begin
    c = clsp(C = fill(1.0, 2, 1), b = [-1.0, -3], final = false)
    @test abs(c.x[1, 1] + 2) < TOL
    @test all(c.z_lower .<= c.z) && all(c.z .<= c.z_upper)
    @test isclose(c.z_upper .- c.z, c.z .- c.z_lower)
end

@testset "bounds must admit 0 on a coordinate excluded by Z" begin
    kw = (C = Matrix(1.0I, 2, 2), b = [1.0, 2], Z = [1.0 0; 0 0],
          final = false)
    for bounds in ([(nothing, nothing), (1, nothing)],
                   [(nothing, nothing), (nothing, -1)])
        e = try; clsp(; kw..., bounds = bounds); catch e; e; end
        @test e isa CLSPError && occursin("bounds conflict with Z", e.message)
    end
    c  = clsp(; kw..., bounds = [(nothing, nothing), (-1, 1)])
    @test isclose(c.x, [1, 0])
end

@testset "the KKT check releases a variable (2 × 2)" begin
    out = warns(() -> clsp(C = A_KKT, b = B_KKT, bounds = (0, nothing),
                           final = false))
    c   = out.value
    @test isempty(out.msg)
    @test isclose(c.x, [1, 0]) && abs(c.residual - 1) < TOL
    @test c.fixed == [false, true]                     # x[1] released
    @test c.fixed_at[1] == 0 && c.fixed_at[2] > 0
end

@testset "BVLS attains the exact residual on 100 random problems" begin
    for seed in 0:99
        rng = Xoshiro(seed)
        D   = randn(rng, 4, 3)
        y   = randn(rng, 4)
        opt = bounded_ls(D, y, zeros(3), fill(Inf, 3)).res
        out = warns(() -> clsp(C = D, b = y, bounds = (0, nothing),
                               final = false))
        @test isempty(out.msg) && all(out.value.x .>= 0)
        @test norm(y .- D * vec(out.value.x)) - opt <= 1e-8
    end
end

@testset "the Step 2 anchor is the unbounded minimum-norm solution" begin
    rng = Xoshiro(1)
    A   = randn(rng, 2, 4)
    b   = randn(rng, 2)
    c   = clsp(C = A, b = b, bounds = (0, nothing), alpha = 1)
    bls = bounded_ls(A, b, zeros(4), fill(Inf, 4))
    @test abs(c.residual - bls.res) < 1e-7
    ref = exact_projection(A, A * c.z, zeros(4), zeros(4), fill(Inf, 4))
    @test isclose(c.z, ref, 1e-6) && isclose(c.zhat0, min_norm(A, b))
end

@testset "alpha is a single value in [0, 1]" begin
    kw = (C = A_KKT, b = B_KKT, bounds = (0, nothing))  # zhat0 infeasible
    c  = clsp(; kw...)                                 # nothing: α = 1
    @test c.alpha == 1 && c.status["solver"] == "OSQP"
    for alpha in ([0, 1], [0, 0.5, 1], (0.5,), (0, 1))
        e = try; clsp(; kw..., alpha = alpha); catch e; e; end
        @test e isa CLSPError && occursin("use cv_alpha()", e.message)
    end
    for alpha in (NaN, Inf, missing, "0.5", -0.1, 1.5, true)
        e = try; clsp(; kw..., alpha = alpha); catch e; e; end
        @test e isa CLSPError &&
              occursin("alpha must be a single value", e.message)
    end
    c  = clsp(; kw..., alpha = 1e-9)                   # exact endpoints
    @test c.status["solver"] == "CLARABEL"             # Elastic Net
end

# 11. One numerical-rank policy: A_k in Step 1, w*, Step 2 and the KKT check
@testset "unbounded and (nothing, nothing) bounds give identical results" begin
    cases = [(A = Matrix(Diagonal([1.0, 0.1])), b = [1.0, 1],
              kw = (rcond = 0.5,)),
             (A = Matrix(Diagonal([1.0, 1e-9])), b = [1.0, 2], kw = (;)),
             (A = svd_matrix(Xoshiro(16), 4, 6, [1, 0.6, 1e-10]),
              b = randn(Xoshiro(17), 4), kw = (;))]
    for cs in cases, final in (false, true)
        c = clsp(; C = cs.A, b = cs.b, alpha = 1, final = final, cs.kw...)
        for bounds in ((nothing, nothing),
                       fill((nothing, nothing), size(cs.A, 2)))
            d = clsp(; C = cs.A, b = cs.b, alpha = 1, final = final,
                     bounds = bounds, cs.kw...)
            @test c.z == d.z && c.rho == d.rho && c.residual == d.residual
            @test c.status == d.status
        end
    end
    for bounds in (nothing, (nothing, nothing))
        c = clsp(C = Matrix(Diagonal([1.0, 0.1])), b = [1.0, 1], rcond = 0.5,
                 alpha = 1, bounds = bounds)
        @test isclose(c.x, [1, 0]) && abs(c.rho - 1) < TOL
        @test c.rank == 1 && c.sv_discarded == [0.1]
        c = clsp(C = Matrix(Diagonal([1.0, 1e-9])), b = [1.0, 2], alpha = 1,
                 bounds = bounds)
        @test isclose(c.x, [1, 0]) && abs(c.rho - 2) < TOL
        @test abs(c.residual - 2) < TOL                # with the original A
        @test c.rank == 1 && c.sv_discarded == [1e-9]
    end
    c = ap()
    @test c.rank == 5 && length(c.sv_discarded) == 1
    @test isempty(clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 1]).sv_discarded)
end

@testset "the bounded KKT check uses A_k" begin
    out = warns(() -> clsp(C = Matrix(Diagonal([1.0, 0.1])), b = [1.0, 1],
                           rcond = 0.5, bounds = (0, nothing), alpha = 1))
    c   = out.value
    A_k = [1.0 0; 0 0]                                 # s = 0.1 discarded
    @test isempty(out.msg)
    @test isclose(c.x, [1, 0]) && isclose(A_k' * (A_k * c.z .- c.b), 0)
    @test c.status["step1"] == "converged" && abs(c.rho - 1) < TOL
end

# 12. Step 1: bounded-variable least squares
@testset "the audited cycle cases converge" begin
    for cs in BVLS_CASES[1:3]
        out = bvls_gap(cs)
        @test isempty(out.msg) && out.fit.status["step1"] == "converged"
        @test out.gap <= 1e-8 && out.viol <= 1e-9
        @test out.fit.status["bound_error"] == 0
    end
end

@testset "BVLS benchmark: 4 regimes × 50 problems" begin
    for kind in ("over_box", "under_nonnegative", "under_box",
                 "rank_deficient_box"), seed in 1000:1049
        out = bvls_gap(bvls_case(kind, seed))
        @test isempty(out.msg) && out.gap <= 1e-8 && out.viol <= 1e-9
    end
end

@testset "iteration_limit switches to the Clarabel BVLS fallback" begin
    kw  = (C = A_KKT, b = B_KKT, bounds = (0, nothing), iteration_limit = 1,
           final = false)
    out = warns(() -> clsp(; kw...))                   # release needs pass 2
    @test out.value.status["step1"] == "bvls fallback"
    @test any(occursin("Clarabel BVLS", m) for m in out.msg)
    @test isclose(out.value.x, [1, 0])
    out = with_mocks(bvls_fallback = (a...; k...) -> error("disabled")) do
        warns(() -> clsp(; kw...))                     # fallback unavailable
    end
    @test startswith(out.value.status["step1"], "not converged")
    @test any(occursin("last feasible", m) for m in out.msg)
    @test all(out.value.x .>= 0) && out.value.status["bound_error"] == 0
    c   = clsp(C = Matrix(1.0I, 2, 2), b = [-1.0, 2], bounds = (0, nothing),
               iteration_limit = 1, final = false)
    @test c.status["step1"] == "converged" && isclose(c.x, [0, 2])
end

# 13. Repeated fits (refits, used by corr(), ttest(), cv_alpha())
@testset "refits" begin
    C = fill(1.0, 1, 1)
    M = fill(1.0, 2, 1)
    b = [0.0, 1, 2]
    c = clsp(C = C, M = M, b = b, r = 3, final = false)
    @test size(c.A) == (3, 3)                          # with Q
    solve!(c; b = b, r = 1)
    d = clsp(C = C, M = M, b = b, r = 1, final = false)
    @test size(c.A) == size(d.A) && c.x == d.x && isclose(c.x, 1)
    solve!(c; r = 3)
    @test c.x == clsp(C = C, M = M, b = b, r = 3, final = false).x
    # the AP shape is kept and stale M statistics are dropped
    c = clsp(problem = "ap", m = 2, p = 3, b = [3.0, 6, 3, 3, 3],
             final = false)
    b = [6.0, 12, 6, 6, 6]
    solve!(c; b = b)
    d = clsp(problem = "ap", m = 2, p = 3, b = b, final = false)
    @test size(c.x) == (2, 3) && size(c.x_lower) == (2, 3) && c.x == d.x
    c = clsp(C = fill(1.0, 1, 1), M = fill(1.0, 2, 1), b = [0.0, 1, 2],
             final = false)
    @test isfinite(c.nrmse_partial) && isfinite(c.r2_partial)
    solve!(c; C = Matrix(1.0I, 2, 2), b = [1.0, 2], Z = Matrix(1.0I, 2, 2))
    @test isnan(c.nrmse_partial) && isnan(c.r2_partial)
    @test size(c.A) == (2, 2) && c.spec[:M] === nothing
    # the diagnostic refits start from A_base
    g = consistent_general(17)
    b = g.b .+ [0, 0, 0.3, -0.2, 0.1]                  # inconsistent M rows
    c = clsp(C = g.C, M = g.M, b = b, r = 3, final = false)
    d = clsp(C = g.C[2:2, :], M = g.M, b = b[2:end], r = 3, final = false)
    @test abs(corr(c).rmsa_dnrmse[1] - (d.nrmse - c.nrmse)) < TOL
    @test ttest(c; sample_size = 5, seed = 1, simulate = true).failures == 0
    @test size(c.A) == (5, 10)
end

# 14. cv_alpha()
@testset "cv_alpha() is not informative when alpha cannot matter" begin
    g     = consistent_general(18, 2, 6, 7)
    cases = [(clsp(C = g.C, M = g.M, b = g.b), "no bounds"),
             (clsp(C = g.C, b = g.b[1:2], bounds = (0, nothing)), "no M rows"),
             (clsp(C = g.C, M = g.M[1:3, :], b = g.b[1:5],
                   bounds = (0, nothing)), "fewer M rows"),
             (clsp(C = g.C, M = g.M, b = g.b, bounds = (-9, 9), final = false),
              "final is False")]
    for (m, reason) in cases
        z   = copy(m.z)
        out = warns(() -> cv_alpha(m; seed = 1, refit = true))
        r   = out.value
        @test !r.informative && r.best == 1 && !isempty(out.msg)
        @test startswith(r.reason, reason) && all(isnan, r.cv_rmse_mean)
        @test m.z == z && m.cv_alpha_result === r      # no refits
    end
    # inactive bounds (frozen data and folds, see fixtures.jl)
    c = frozen!(cv_ap0(); perm = CV_AP0.perm)
    solve!(c; bounds = (-100, 100))
    r = quiet(() -> cv_alpha(c; alphas = [0, 1], folds = 4))
    @test !r.informative && r.best == 1
    @test r.reason == "all α give the same predictions"
    for kw in ((alphas = [0.5, 2],), (alphas = Float64[],),
               (alphas = [0, NaN],), (folds = 1,), (folds = 2.5,),
               (alphas = [[0, 0.25], [0.5, 1]],), (alphas = Any[true, 0.5],),
               (alphas = [true, false],))
        @test_throws CLSPError cv_alpha(c; kw...)
    end
    for a in ([0, 1], (0, 1), [0.0, 1.0])              # flat sequences
        @test quiet(() -> cv_alpha(c; alphas = a, folds = 4)).alpha ==
              [0.0, 1.0]
    end
    e = try; cv_alpha(CLSPModel()); catch e; e; end
    @test e isa CLSPError && occursin("requires a fitted model", e.message)
end

@testset "cv_alpha() selects alpha and refits the model" begin
    out = warns(() -> cv_ap0())                       # frozen data and folds
    c   = frozen!(out.value; perm = CV_AP0.perm)
    r   = cv_alpha(c; folds = 4)
    @test isempty(out.msg)
    @test r.informative && r.alpha == [0, 0.25, 0.5, 0.75, 1]
    @test maximum(r.cv_rmse_mean) - minimum(r.cv_rmse_mean) > 1e-3
    @test r.best == r.alpha[argmin(r.cv_rmse_mean)]
    s   = cv_alpha(c; folds = 4)                       # deterministic
    @test s.cv_rmse_mean == r.cv_rmse_mean && s.best == r.best
    s   = cv_alpha(c; folds = 4, refit = true)
    @test c.alpha == r.best && c.cv_alpha_result.best == r.best
    @test all(r.valid) && isempty(r.failures)
    @test length(r.fits) == 5 * 4
    @test [(v.alpha, v.fold) for v in r.fits] ==
          [(r.alpha[(q - 1) % 5 + 1], (q - 1) ÷ 5 + 1) for q in 1:20]
    @test all(v -> v.valid && v.solver in ("OSQP", "CLARABEL", ANCHOR), r.fits)
    solve!(c; final = false)
    @test isempty(quiet(() -> cv_alpha(c; folds = 4)).fits)
end

@testset "cv_alpha() with a seed is reproducible" begin
    # the public seed reset, within one Julia version (no stored scores:
    # they depend on its random-number stream)
    c  = quiet(cv_ap0)
    r1 = quiet(() -> cv_alpha(c; folds = 4, seed = 1))
    r2 = quiet(() -> cv_alpha(c; folds = 4, seed = 2))
    quiet(() -> cv_alpha(c; folds = 4))                # the stream continues
    s1 = quiet(() -> cv_alpha(c; folds = 4, seed = 1))
    s2 = quiet(() -> cv_alpha(c; folds = 4, seed = 2))
    for (r, s) in ((r1, s1), (r2, s2))
        @test isequal(s.cv_rmse_mean, r.cv_rmse_mean)
        @test isequal(s.cv_rmse_sd, r.cv_rmse_sd) && isequal(s.best, r.best)
    end
end

# 15. Fault injection (internal solver calls replaced, see CLSPModels._MOCKS)
@testset "a failed alpha is excluded from cv_alpha()" begin
    # frozen data and folds (see fixtures.jl): every fold fit calls a solver
    cv  = () -> frozen!(cv_ap0(); perm = CV_AP0.perm)
    ref = cv_alpha(cv(); folds = 4)
    l1  = (a...) -> a[10] == 0 ? error("injected failure") :
                                 CLSPModels._step2_solve(a...)  # L1 always fails
    out = with_mocks(step2_solve = l1) do
        warns(() -> cv_alpha(cv(); folds = 4))
    end
    r   = out.value
    @test r.valid == [false, true, true, true, true]
    @test [(v.alpha, v.fold) for v in r.failures] == [(0.0, f) for f in 1:4]
    @test all(v -> startswith(v.reason, "final: fallback"), r.failures)
    @test any(occursin("α = [0.0] invalid", m) for m in out.msg)
    @test isnan(r.cv_rmse_mean[1]) && isnan(r.cv_rmse_sd[1])
    @test r.cv_rmse_mean[2:end] == ref.cv_rmse_mean[2:end]
    @test r.informative && r.best == r.alpha[argmin(replace(r.cv_rmse_mean,
                                                            NaN => Inf))]
    out = with_mocks(step2_solve = l1) do
        warns(() -> cv_alpha(cv(); alphas = [0, 1], folds = 4))
    end
    @test !out.value.informative && out.value.reason == "one valid α"
    @test out.value.best == 1 && length(out.msg) == 2
end

@testset "a failed fold fit is retried with CLARABEL" begin
    # the first fold fit fails: both Clarabel tries of Step 2 (the second
    # with static_regularization_constant = 1e-12), then the refit with
    # solver = "CLARABEL" succeeds
    n   = Ref(0)
    cv  = () -> frozen!(cv_ap0(); perm = CV_AP0.perm) # frozen data and folds
    f3  = function (a...)
        if a[10] == 0
            n[] += 1
            n[] % 3 != 0 && error("injected failure")
        end
        CLSPModels._step2_solve(a...)
    end
    out = with_mocks(step2_solve = f3) do
        warns(() -> cv_alpha(cv(); folds = 4))
    end
    @test isempty(out.msg)
    @test all(out.value.valid) && isempty(out.value.failures)
    for v in out.value.fits
        v.alpha == 0 && @test startswith(v.retry, "CLARABEL: final: fallback")
    end
    c   = cv()
    out = with_mocks(step2_solve = (a...) -> error("injected failure")) do
        warns(() -> cv_alpha(c; folds = 4, refit = true))
    end
    r   = out.value
    @test !any(r.valid) && length(r.failures) == 20
    @test !r.informative && r.reason == "no valid α"
    @test isnan(r.best) && all(isnan, r.cv_rmse_mean)
    @test any(occursin("not informative", m) for m in out.msg) && c.alpha == 1
end

@testset "the reduced free-column problems keep the columns of A_k" begin
    out = warns(() -> clsp(C = A_RED, b = B_RED,
                           bounds = [(0, 0), (0, nothing)], tolerance = 1e-12,
                           final = false))
    c   = out.value
    @test isempty(out.msg) && c.status["step1"] == "converged"
    @test isclose(vec(c.x) ./ [1, 1e8], [0, 1])
    @test c.residual < TOL && c.status["kkt_error"] <= 1e-12
    for e in (1e-6, 1e-8, 1e-9)                        # default tolerance
        c = clsp(C = [1.0 e], b = [1.0], bounds = [(0, 0), (0, nothing)],
                 final = false)
        @test c.status["step1"] == "converged" && c.residual < TOL
        @test abs(c.x[2, 1] * e - 1) < TOL
    end
    out = warns(() -> clsp(C = A_RED, b = B_RED,
                           bounds = [(0, 0), (0, nothing)], tolerance = 1e-12))
    c   = out.value
    @test c.rho < TOL && c.residual < TOL              # target: exact fit
    if startswith(c.status["final"], "fallback")
        @test !isempty(out.msg) && c.z == c.zhat
    else
        @test c.status["final"] in ("optimal", "optimal_inaccurate")
    end
end

@testset "a failed KKT verification uses the fallback" begin
    kw  = (C = A_KKT, b = B_KKT, bounds = (0, nothing), final = false)
    pz  = x -> zeros(size(x, 2), size(x, 1))           # wrong reduced solves
    out = with_mocks(pinv = pz) do
        warns(() -> clsp(; kw...))
    end
    c   = out.value
    @test c.status["step1"] == "bvls fallback" && isclose(c.x, [1, 0])
    @test any(occursin("KKT error", m) && occursin("Clarabel BVLS", m)
              for m in out.msg)
    @test c.status["kkt_error"] <= c.tolerance
    out = with_mocks(pinv = pz,
                     bvls_fallback = (a...; k...) -> error("disabled")) do
        warns(() -> clsp(; kw...))
    end
    c   = out.value
    @test startswith(c.status["step1"], "not converged: KKT error")
    @test any(occursin("last feasible", m) for m in out.msg)
    @test c.status["kkt_error"] > c.tolerance && all(c.x .>= 0)
    # the KKT error without bounds is recorded
    @test clsp(C = A_KKT, b = B_KKT, final = false).status["kkt_error"] < TOL
end

@testset "Ridge solutions are accurate and retried with Clarabel" begin
    for cs in BVLS_CASES[4:8]                          # former gaps, fallbacks
        n   = size(cs.A, 2)
        opt = bounded_ls(cs.A, cs.b, fill(cs.lo, n), fill(cs.hi, n)).res
        out = warns(() -> clsp(C = cs.A, b = cs.b, bounds = (cs.lo, cs.hi),
                               alpha = 1))
        c   = out.value
        @test isempty(out.msg) && c.status["final"] == "optimal"
        @test norm(cs.b .- cs.A * c.z) - opt <= 1e-8
        @test c.status["solver"] in ("OSQP", "CLARABEL", ANCHOR)
    end
    kw  = (C = A_KKT, b = B_KKT, bounds = (0, nothing), alpha = 1)
    c   = clsp(; kw...)
    @test c.status["solver"] == "OSQP" && c.status["retry"] === nothing
    out = with_mocks(step2_solve = (a...) -> a[11] == "OSQP" ?
                     error("injected failure") : CLSPModels._step2_solve(a...)) do
        warns(() -> clsp(; kw...))
    end
    c   = out.value
    @test isempty(out.msg) && c.status["final"] == "optimal"
    @test c.status["solver"] == "CLARABEL"
    @test startswith(c.status["retry"], "OSQP: SolverError")
    @test abs(c.residual - 1) < TOL && isclose(c.x, [1, 0], 1e-7)
    prt = sprint(show, MIME"text/plain"(), summary(c))
    @test occursin("Step 2 retry", prt) && occursin("OSQP: SolverError", prt)
    @test !occursin("Step 2 retry",
                    sprint(show, MIME"text/plain"(),
                           summary(clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2]))))
    out = with_mocks(step2_solve = (a...) -> error("injected failure")) do
        warns(() -> clsp(; kw...))
    end
    @test !isempty(out.msg) && startswith(out.value.status["final"], "fallback")
    @test out.value.status["solver"] == "CLARABEL" &&
          out.value.status["retry"] !== nothing
end

@testset "an inaccurate OSQP solution is retried or kept if verified" begin
    kw  = (C = A_KKT, b = B_KKT, bounds = (0, nothing), alpha = 1)
    inacc(r) = (status = "optimal_inaccurate", value = r.value)
    out = with_mocks(step2_solve = (a...) -> a[11] == "OSQP" ?
                     inacc(CLSPModels._step2_solve(a...)) :
                     CLSPModels._step2_solve(a...)) do
        warns(() -> clsp(; kw...))                     # retried: Clarabel
    end
    c   = out.value
    @test isempty(out.msg)
    @test c.status["final"] == "optimal" && c.status["solver"] == "CLARABEL"
    @test c.status["retry"] == "OSQP: status optimal_inaccurate"
    @test isclose(c.x, [1, 0], 1e-7)
    out = with_mocks(step2_solve = (a...) -> a[11] == "CLARABEL" ?
                     error("injected failure") :
                     inacc(CLSPModels._step2_solve(a...))) do
        warns(() -> clsp(; kw...))                     # kept: verified OSQP
    end
    c   = out.value
    @test isempty(out.msg) && c.status["final"] == "optimal_inaccurate"
    @test c.status["solver"] == "OSQP" && isclose(c.x, [1, 0], 1e-7)
    # both Clarabel tries (the second with static_regularization_constant =
    # 1e-12) failed
    @test c.status["retry"] == "OSQP: status optimal_inaccurate; " *
                               "CLARABEL: SolverError: injected failure"
end

@testset "corr() and ttest() count the failed refits" begin
    # frozen data and simulated right-hand sides (see fixtures.jl): every
    # refit calls a solver
    c   = clsp(C = CG19.C, M = CG19.M, b = CG19.b, bounds = (-0.25, 0.25))
    @test c.status["solver"] in ("OSQP", "CLARABEL")
    out = warns(() -> (corr(c),
                       ttest(frozen!(c; normals = CG19.normals);
                             sample_size = 5, simulate = true)))
    @test isempty(out.msg)
    @test out.value[1].failures == 0 && out.value[2].failures == 0
    bad = (a...) -> error("injected failure")
    out = with_mocks(step2_solve = bad) do
        warns(() -> corr(c; reset = true))
    end
    @test length(out.msg) == 1 && startswith(out.msg[1],
                                             "corr(): 3 of 3 refits failed")
    @test out.value.failures == 3 && length(out.value.rmsa_i) == 3
    out = with_mocks(step2_solve = bad) do
        warns(() -> ttest(frozen!(c; normals = CG19.normals);
                          sample_size = 5, simulate = true, reset = true))
    end
    @test length(out.msg) == 1 && startswith(out.msg[1],
                                             "ttest(): 5 of 5 refits failed")
    @test out.value.failures == 5
    @test ttest(c; sample_size = 5, seed = 1).failures == 0
end

# 16. Column scaling
@testset "scale = true solves the badly scaled reduced problem" begin
    kw  = (C = A_RED, b = B_RED, bounds = [(0, 0), (0, nothing)])
    out = warns(() -> clsp(; kw...))
    @test out.value.status["scale"] == false && out.value.scale == false
    startswith(out.value.status["final"], "fallback") ||
        @test isclose(vec(out.value.x) ./ [1, 1e8], [0, 1])
    out = warns(() -> clsp(; kw..., scale = true))
    c   = out.value
    @test isempty(out.msg)
    @test c.status["final"] in ("optimal", "optimal_inaccurate")
    @test c.status["scale"] == true && c.rank == 1
    @test isclose(vec(c.x) ./ [1, 1e8], [0, 1])
    @test c.residual < TOL && c.rho < TOL
    solve!(c; b = B_RED)                               # stored setting
    @test c.scale && c.status["scale"]
    quiet(() -> solve!(c; scale = false))
    @test c.status["scale"] == false
    U   = Matrix(qr(randn(Xoshiro(2), 9, 6)).Q)
    e   = try; ap(Z = U * U', scale = true); catch e; e; end
    @test e isa CLSPError && occursin("scale requires a diagonal", e.message)
end

@testset "scale = true keeps the bounded fit" begin
    for cs in bounded_cases()
        c0 = quiet(() -> clsp(; cs.kw...))
        o1 = warns(() -> clsp(; cs.kw..., scale = true))
        c1 = o1.value
        x  = c1.z[1:size(cs.A, 2)]
        @test isempty(o1.msg) && abs(c1.residual - c0.residual) <= 1e-8
        @test all(x .>= cs.lb) && all(x .<= cs.ub)
        @test c1.kappaA == c0.kappaA                   # original A
    end
    c0 = clsp(problem = "ap", m = 3, p = 3, b = B_AP, bounds = (0, nothing))
    c1 = clsp(problem = "ap", m = 3, p = 3, b = B_AP, bounds = (0, nothing),
              scale = true)
    @test isclose(c1.x, c0.x, 1e-7) && all(c1.x .>= 0)
    @test isclose(c1.zhat0, c0.zhat0) && c1.rank == c0.rank
end

# 17. Constant b, non-finite inputs
@testset "r > 1 with a constant b stops without warnings" begin
    kw  = (C = fill(1.0, 1, 2), M = Matrix(1.0I, 2, 2), b = ones(3))
    out = warns(() -> clsp(; kw..., r = 5))            # sd(b) = 0
    c   = out.value
    @test isempty(out.msg) && c.r == 2 && c.r_max == 5 && isinf(c.nrmse)
    @test isnan(c.r2_partial) && all(isfinite, c.x)
    @test c.status["final"] in ("optimal", "optimal_inaccurate")
    out = warns(() -> clsp(; kw..., r = 1))
    @test isempty(out.msg) && out.value.r == 1 && isinf(out.value.nrmse)
    out = warns(() -> clsp(r = 5, C = fill(1.0, 1, 2), M = Matrix(1.0I, 2, 2),
                           b = [1.0, 1, 2]))
    @test isempty(out.msg) && out.value.r == 3 && isfinite(out.value.nrmse)
end

@testset "non-finite inputs signal a CLSPError" begin
    C    = Matrix(1.0I, 2, 2)
    S    = reshape([1.0, -1], 2, 1)
    base = (C = C, S = S, M = Matrix(1.0I, 2, 2), b = ones(4), final = false)
    bad(a, i, v) = (a = copy(a); a[i] = v; a)
    for kw in ((C = bad(C, 1, NaN),), (S = bad(S, 2, Inf),),
               (M = bad(Matrix(1.0I, 2, 2), 4, -Inf),),
               (b = bad(ones(4), 3, NaN),),
               (Z = bad(Matrix(1.0I, 3, 3), 9, NaN),))
        e = try; clsp(; merge(base, kw)...); catch e; e; end
        @test e isa CLSPError && occursin("must be finite", e.message)
    end
    c = clsp(; base...)
    e = try; solve!(c; b = [1.0, Inf, 1, 1]); catch e; e; end
    @test e isa CLSPError && occursin("must be finite", e.message)
end

# 18. Step 2 anchor shortcut and polish
@testset "a feasible anchor is returned without a solver" begin
    kw = (C = [1.0 2.0], b = [5.0], bounds = [(0, 1), (0, nothing)])
    with_mocks(step2_solve = (a...) -> error("injected failure")) do
        for alpha in (0, 0.5, 1)                       # zhat0 = (1, 2)
            out = warns(() -> clsp(; kw..., alpha = alpha))
            c   = out.value
            @test isempty(out.msg) && isclose(c.x, [1, 2], 1e-9)
            @test c.status["final"] == "optimal" &&
                  c.status["retry"] === nothing
            @test c.status["solver"] == ANCHOR && c.status["eq_error"] < TOL
            @test c.status["polish"] == false
        end
    end
    g  = consistent_general(13)                        # unbounded: exact no-op
    for alpha in (0, 0.5, 1)
        c = clsp(C = g.C, M = g.M, b = g.b, alpha = alpha)
        @test c.z == c.zhat && c.status["solver"] == ANCHOR
    end
    c  = clsp(C = [1.0 2.0], b = [3.0], bounds = (0, nothing), scale = true)
    @test c.z == c.zhat0 && c.status["solver"] == ANCHOR
end

@testset "an infeasible anchor is projected exactly (polish)" begin
    kw = (C = [1.0 2.0], b = [5.0], bounds = [(0, 0.5), (0, nothing)],
          alpha = 1)                                   # z* = (0.5, 2.25)
    for s in ((;), (solver = "CLARABEL",))
        out = warns(() -> clsp(; kw..., s...))
        c   = out.value
        @test isempty(out.msg) && c.status["polish"] == true
        @test isclose(c.x, [0.5, 2.25], 1e-13) && c.status["eq_error"] < 1e-13
        @test c.status["solver"] != ANCHOR
    end
    c  = clsp(C = fill(1.0, 1, 3), b = [3.0],
              bounds = [(nothing, 0.5), (nothing, 1.25 + 1e-6),
                        (nothing, nothing)])
    @test c.status["polish"] == true && isclose(c.x, [0.5, 1.25, 1.25], 1e-13)
    for kind in ("over_box", "under_nonnegative", "under_box",
                 "rank_deficient_box"), seed in 1000:1009
        cs  = bvls_case(kind, seed)
        n   = size(cs.A, 2)
        c   = clsp(C = cs.A, b = cs.b, bounds = (cs.lo, cs.hi), alpha = 1)
        ref = exact_projection(cs.A, cs.A * c.zhat, c.zhat0, fill(cs.lo, n),
                               fill(cs.hi, n))
        @test c.status["polish"] == (c.status["solver"] != ANCHOR)
        @test maximum(abs.(c.z .- ref)) <= 1e-12
    end
    c  = clsp(; kw..., alpha = 0.5)                    # exact for α < 1 too
    @test c.status["polish"] == true && isclose(c.x, [0.5, 2.25], 1e-13)
    @test clsp(; kw..., final = false).status["polish"] === nothing
end

@testset "the exact polish meets small blocks next to large ones" begin
    # two independent blocks, 3 next to 2e8: the solver meets the KKT
    # conditions relative to the large terms; the exact polish (α < 1) and
    # the α = 1 polish return the block's own optimum, (1.5, 1.5)
    A  = [1.0 1 0 0; 0 0 1 1]
    kw = (C = A, b = [3.0, 2e8],
          bounds = [(0, 2), (0, nothing), (0, 0), (0, 3e8)])
    for s in ((;), (solver = "CLARABEL",)), alpha in (0, 0.1, 0.35, 0.5,
                                                      0.9, 1)
        out = warns(() -> clsp(; kw..., alpha = alpha, s...))
        c   = out.value
        @test isempty(out.msg) && c.status["final"] == "optimal"
        @test isclose(c.x[1:2], [1.5, 1.5], 1e-12) && c.status["polish"] == true
    end
    # 2e14 with x ≤ 1 (z* = (1, 2)): every row, cell and condition is held
    # to its own terms, also next to 1000 columns fixed at 0
    kw = (C = A, b = [3.0, 2e14],
          bounds = [(0, 1), (0, nothing), (0, 0), (0, 3e14)])
    for alpha in (0, 0.35, 0.5, 0.9)
        out = warns(() -> clsp(; kw..., alpha = alpha))
        c   = out.value
        @test isempty(out.msg) && c.status["polish"] == true
        @test isclose(c.x[1:2], [1, 2], 1e-12)
    end
    kw = (C = [A zeros(2, 1000)], b = [3.0, 2e12],
          bounds = vcat([(0, 1), (0, nothing), (0, 0), (0, 3e12)],
                        fill((0, 0), 1000)))
    for alpha in (0, 0.5)
        out = warns(() -> clsp(; kw..., alpha = alpha))
        c   = out.value
        @test isempty(out.msg) && c.status["polish"] == true
        @test isclose(c.x[1:2], [1, 2], 1e-12)
    end
    # a zero column sum of a 2 × 3 table at α = 0; z* = (0, 2, 6, 0, 0, 2)
    out = warns(() -> clsp(problem = "ap", m = 2, p = 3,
                           b = [8.0, 2, 0, 2, 8], bounds = (0, nothing),
                           alpha = 0))
    c   = out.value
    @test isempty(out.msg) && c.status["polish"] == true
    @test isclose(vec(permutedims(c.x)), [0, 2, 6, 0, 0, 2], 1e-12)
    # a tiny α: the tie of the equal columns x3, x4 is exact (z* = (7.5, 4,
    # 3.75, 3.75))
    C  = [1.0 2 1 1 0 0 0; 0 2 2 2 0 0 0; 0 0 0 0 1 2 2]
    kw = (C = C, b = [23.0, 23, 8246328410],
          bounds = vcat([(nothing, nothing), (0, 4)], fill((0, nothing), 5)))
    for alpha in (1e-12, 1e-8, 1e-6)
        out = warns(() -> clsp(; kw..., alpha = alpha))
        c   = out.value
        @test isempty(out.msg) && c.status["polish"] == true
        @test isclose(c.x[1:4], [7.5, 4, 3.75, 3.75], 1e-12)
    end
    # 8.2e15: every row is held to its own terms, and the least-squares
    # solves of Step 1 are refined in the rows
    kw = merge(kw, (b = [23.0, 23, 8246328410e6],))
    for alpha in (0.35, 1)
        out = warns(() -> clsp(; kw..., alpha = alpha))
        c   = out.value
        @test isempty(out.msg) && c.status["final"] == "optimal"
        @test c.status["solver"] != ANCHOR
        @test isclose(c.x[1:4], [7.5, 4, 3.75, 3.75], 1e-12)
        @test isclose(C[1:2, :] * c.zhat, [23, 23], 1e-12)
    end
    # from a verified point that is not optimal (as in the next test, at
    # α = 0.5), the polish reaches z* = (0.5, 2.25)
    kw  = (C = [1.0 2.0], b = [5.0], bounds = [(0, 0.5), (0, nothing)],
           alpha = 0.5)
    y   = in_y(kw, [0, 2.5])
    out = with_mocks(step2_solve = (a...) ->
                     (status = CLSPModels._step2_solve(a...).status, value = y)) do
        warns(() -> clsp(; kw...))
    end
    c   = out.value
    @test isempty(out.msg) && c.status["polish"] == true
    @test isclose(c.x, [0.5, 2.25], 1e-13)
end

@testset "a polish that fails the KKT signs is repaired exactly" begin
    kw  = (C = [1.0 2.0], b = [5.0], bounds = [(0, 0.5), (0, nothing)],
           alpha = 1)
    y   = in_y(kw, [0, 2.5])
    out = with_mocks(step2_solve = (a...) -> (status = "optimal", value = y)) do
        warns(() -> clsp(; kw...))                     # verified, not optimal
    end
    c   = out.value
    @test isempty(out.msg) && c.status["final"] == "optimal"
    @test c.status["polish"] == true && isclose(c.x, [0.5, 2.25], 1e-13)
end

@testset "ttest() with a constant b returns NaN p-values" begin
    c = clsp(C = fill(1.0, 1, 2), M = Matrix(1.0I, 2, 2), b = ones(3))
    for kw in ((;), (partial = true,), (simulate = true,),
               (simulate = true, partial = true))
        out = warns(() -> ttest(c; sample_size = 5, seed = 1, kw...))
        @test length(out.msg) == 1 && occursin("not finite", out.msg[1])
        @test all(isnan, (out.value.p_one_left, out.value.p_one_right,
                          out.value.p_two_sided))
        @test isinf(out.value.nrmse)
    end
end

@testset "ttest() computes the right tail directly" begin
    # p_one_right was 1 - p_one_left, which is 0 for a large t
    c = clsp(C = [1.0 1 1; 0.2 -0.1 -0.1], b = [3.0, 0.6], bounds = (0, 4),
             rcond = 0.2)
    # (frozen bootstrap indices, see fixtures.jl)
    ints = reduce(vcat, [repeat(p, n) for (p, n) in
                         zip(([1, 1], [1, 2], [2, 1], [2, 2]), TAIL_PAIRS)])
    t = ttest(frozen!(c; ints = ints); sample_size = 2000)
    @test 0 < t.p_one_right < 1e-30
    @test all_close(t.p_two_sided, 2 * t.p_one_right; rtol = 1e-9, atol = 0)
    @test all_close(t.p_one_left, 1)
end

# 19. Verification of the clipped anchor and soft zero-diagonal rows
@testset "the clipped anchor is verified" begin
    # zhat0 ≈ (1/c0, ·) is within tol of the bound x1 = 0, but clipping it to
    # 0 costs c0 · 1/c0 = 1 in the fit: the shortcut must not apply
    for c0 in (1e8, 1e9, 1e12), alpha in (0, 0.5, 1)
        out = warns(() -> clsp(C = [c0 1.0], b = [1.0],
                               bounds = [(0, 0), (nothing, nothing)],
                               alpha = alpha))
        s   = out.value.status
        @test s["solver"] != ANCHOR
        @test s["eq_error"] <= s["tol_v"] && out.value.residual <= s["tol_v"]
        @test (s["final"] in ("optimal", "optimal_inaccurate")) !=
              !isempty(out.msg)
        @test isclose(out.value.x, [0, 1], 2e-4)       # zhat = (0, 1)
    end
end

@testset "zero-diagonal rows are appended without merging" begin
    b = [2.0, 2, 2, 2, 3]
    E = Matrix(1.0I, 4, 4)
    c = clsp(problem = "ap", b = b, M = E[1:1, :], m = 2, p = 2,
             zero_diagonal = true)
    @test size(c.A, 1) == 4 + 1 + 2
    @test isclose(c.x, [1.2 1.1; 1.1 0.6], 1e-9)
    c = clsp(problem = "ap", b = [b; 1], M = E[[1, 1], :], m = 2, p = 2)
    d = clsp(problem = "ap", b = [b[1:4]; 2 * sqrt(2)],
             M = sqrt(2) .* E[1:1, :], m = 2, p = 2)
    @test size(c.A, 1) == 6 && isclose(c.x, d.x, 1e-9)
end

@testset "a CLSPError carries its message" begin
    msg(f) = (e = try; f(); catch e; e; end; e isa CLSPError ? e.message : "")
    @test msg(() -> clsp(b = [1.0])) ==
          "At least one of C, M, m, or p must be provided."
    @test occursin("At least one of C, M",
                   msg(() -> clsp(problem = "ap", b = 1:6, m = 3)))
    @test occursin("Both m and p", msg(() -> clsp(problem = "ap", b = 1:7,
                                                  M = ones(1, 9), m = 3)))
    @test occursin("divisible", msg(() -> clsp(problem = "ap", b = 1:6,
                                               m = 3, p = 3, i = 2)))
    @test occursin("Both C and M", msg(() -> clsp(problem = "cmls",
                                                  C = Matrix(1.0I, 2, 2),
                                                  b = 1:2)))
    @test occursin("r must be", msg(() -> clsp(C = Matrix(1.0I, 2, 2),
                                               b = 1:2, r = 0)))
    @test occursin("same number of rows",
                   msg(() -> clsp(C = Matrix(1.0I, 2, 2), b = 1:3)))
    @test occursin("Matrix Z must be",
                   msg(() -> clsp(C = Matrix(1.0I, 2, 2), b = 1:2,
                                  Z = Matrix(1.0I, 3, 3))))
    e = CLSPError("x"; code = 3)
    @test as_dict(e) == Dict("error" => "x", "code" => 3)
    @test occursin("[Code: 3]", sprint(showerror, e))
end

@testset "corr() of a single constraint row (empty refit)" begin
    m = clsp(C = [1.0 1.0], b = [1.0])
    r = warns(() -> corr(m))
    @test isempty(r.msg) && isempty(r.value.constraint)
    @test isnan(r.value.rmsa) && r.value.failures == 0
    m = clsp(C = [1.0 1.0], M = Matrix(1.0I, 2, 2), b = [1.0, 0.3, 0.6])
    @test isempty(corr(m).constraint)                  # with model rows
end

@testset "m, p, i and j must be positive whole numbers" begin
    for kw in ((m = 2.9,), (p = 2.5,), (i = 1.9,), (j = 0,), (m = -2,),
               (m = NaN,), (p = Inf,), (m = [2, 2],), (m = "2",))
        e = try
            clsp(; merge((problem = "ap", b = fill(2.0, 4), m = 2, p = 2),
                         kw)...)
        catch e
            e
        end
        @test e isa CLSPError && occursin("positive whole number", e.message)
    end
    @test size(clsp(problem = "ap", b = fill(2.0, 4), m = 2, p = 2).x) == (2, 2)
    @test size(clsp(problem = "ap", b = fill(2.0, 4), m = 2.0,
                    p = 2.0).x) == (2, 2)
end

@testset "rescaling C and b by a common factor leaves x unchanged" begin
    for s in (1e-2, 1e-4, 1e-6, 1e-8)
        m = clsp(C = fill(s, 1, 1), b = [s], bounds = (0, 2))
        @test isclose(m.x, 1, 1e-9) && m.status["step1"] == "converged"
    end
    rng = Xoshiro(7)
    for _ in 1:3                                       # unique: exact BVLS
        C   = randn(rng, 8, 4)
        b   = C * randn(rng, 4) .+ 0.1 .* randn(rng, 8)
        ref = bounded_ls(C, b, zeros(4), ones(4)).z
        for s in (1e-4, 1e-6), a in (0, 0.5, 1)
            out = warns(() -> clsp(C = s .* C, b = s .* b, bounds = (0, 1),
                                   alpha = a))
            @test isempty(out.msg)
            @test isclose(out.value.zhat, ref, 1e-6) &&
                  isclose(out.value.x, ref, 1e-6)
        end
    end
    rng = Xoshiro(11)
    for _ in 1:3                                       # non-unique: Step 2
        C = randn(rng, 4, 7)
        b = C * randn(rng, 7) .+ 0.2 .* randn(rng, 4)
        for a in (0, 0.5, 1)
            ref = clsp(C = C, b = b, bounds = (-0.5, 0.5), alpha = a).x
            for s in (1e-4, 1e-6)
                @test isclose(clsp(C = s .* C, b = s .* b, bounds = (-0.5, 0.5),
                                   alpha = a).x, ref, 1e-5)
            end
        end
    end
    # a homogeneous system (b = 0): min (s (x1 - x2))², 1 ≤ x1 ≤ 2,
    # 0 ≤ x2 ≤ 2 has the Step 2 solution (1, 1) for every α and s ≠ 0
    for s in (1, 1e-4, 1e-8, 1e-10, 1e-12, 1e-14), a in (0, 0.5, 1)
        out = warns(() -> clsp(C = [s -s], b = [0.0],
                               bounds = [(1, 2), (0, 2)], alpha = a))
        @test isempty(out.msg)
        @test isclose(out.value.zhat, [1, 1], 1e-6) &&
              isclose(out.value.x, [1, 1], 1e-6)
    end
end

@testset "rcond, tolerance and iteration_limit are validated" begin
    C = Matrix(1.0I, 2, 2)
    for v in (NaN, Inf, -1e-3, 1, 2, "1e-4", [1e-4, 1e-4])
        e = try; clsp(C = C, b = [1.0, 2], rcond = v); catch e; e; end
        @test e isa CLSPError && occursin("rcond must be", e.message)
    end
    for v in (NaN, Inf, 0, -1e-8, true, "1e-8", [1, 1])
        e = try; clsp(C = C, b = [1.0, 2], tolerance = v); catch e; e; end
        @test e isa CLSPError && occursin("tolerance must be", e.message)
    end
    for v in (true, false, 0, 1e-4)
        @test isclose(clsp(C = C, b = [1.0, 2], rcond = v).x, [1, 2], 1e-9)
    end
    for v in (0, -1, 1.5, NaN, "a", [5, 5])
        e = try; clsp(C = C, b = [1.0, 2], iteration_limit = v); catch e; e; end
        @test e isa CLSPError && occursin("iteration_limit must be", e.message)
    end
end

@testset "signed-slack fits are invariant to a common rescaling" begin
    # a common factor s on C, S, M and b leaves x unchanged; r > 1 is
    # unit-invariant with scale = true only, since Q = diag(-sign(e)) has
    # unit entries
    cases = [
        (C = [2.040919 -2.555665; 0.418099 -0.567770],
         M = [-0.452649 -0.215597; -2.019986 -0.231932; -0.865213 3.323000;
              0.225787 -0.352631],
         b = [-0.562575, -1.336093, -2.110301, -0.781602, 0.963891, -0.477107]),
        (C = [0.957759 -0.199802 0.024260; 1.545821 0.545106 -0.505229],
         M = [-0.182839 0.540525 1.935088; -0.269620 -0.243559 1.002314;
              -0.886460 -0.291720 0.882539; 0.580350 0.091517 0.670104],
         b = [-5.656325, 2.042614, -1.919290, -3.337240, 0.552892, 1.401090]),
        (C = [-0.444767 -1.076406 0.026125 -0.052747;
              1.405598 0.747408 0.193816 1.111633],
         M = [-0.205523 -0.925900 0.584058 0.582538;
              -0.214829 -0.782809 0.229154 -2.493894;
              0.690125 0.491368 -1.638857 0.061354;
              -0.964100 0.757221 -2.034167 -0.914495],
         b = [1.419160, 2.312802, -4.316011, -0.996080, 0.656040, -1.218432]),
        (C = [1.590640 -1.191227; 0.354532 -1.048406],
         M = [1.405963 -0.021651; -0.372251 -1.718185; 1.681826 0.752779;
              0.753564 1.137881],
         b = [0.698453, -1.278493, -1.600482, -1.600400, 2.740145, -2.920762])]
    S   = reshape([1.0, 0.0], 2, 1)
    fit(cs, s; kw...) = clsp(; problem = "cmls", C = s .* cs.C, S = s .* S,
                             M = s .* cs.M, b = s .* cs.b, slack_sign = true,
                             bounds = (0, Inf), kw...)
    for cs in cases, cfg in ((1, false), (1, true), (2, true)), a in (0, 1)
        ref = quiet(() -> fit(cs, 1; r = cfg[1], scale = cfg[2], alpha = a))
        for s in (1e-12, 1e-6, 1e4)
            out = warns(() -> fit(cs, s; r = cfg[1], scale = cfg[2],
                                  alpha = a))
            @test isempty(out.msg) && out.value.status["step1"] == "converged"
            @test isclose(out.value.x, ref.x,
                          1e-6 * max(1, maximum(abs, ref.x)))
        end
    end
end

@testset "Step 2 reaches the optimum with a loose bound" begin
    # a loose bound (1e12) entered the scale s_u of the Step 2 variables
    A   = [3.0 2 2 -2; -3 3 -3 2]
    b   = [2.0, -1]
    function ref(u0, alpha)                            # direct Clarabel solve
        jm = CLSPModels.JuMP.Model(CLSPModels.Clarabel.Optimizer)
        CLSPModels.JuMP.set_silent(jm)
        CLSPModels.JuMP.@variable(jm, 0 <= z[1:4] <= 2)
        CLSPModels.JuMP.@variable(jm, t[1:4])
        CLSPModels.JuMP.@constraint(jm, t .>= z .- u0)
        CLSPModels.JuMP.@constraint(jm, t .>= u0 .- z)
        CLSPModels.JuMP.@constraint(jm, A * z .== b)
        CLSPModels.JuMP.@objective(jm, Min, (1 - alpha) * sum(t) +
                                      alpha * sum((z .- u0) .^ 2))
        CLSPModels.JuMP.optimize!(jm)
        CLSPModels.JuMP.objective_value(jm)
    end
    for hi in (1e12, 2), alpha in (0, 0.5, 1)
        out = warns(() -> clsp(C = A, b = b, bounds = (0, hi), alpha = alpha))
        c   = out.value
        d   = vec(c.x) .- c.zhat0
        obj = (1 - alpha) * sum(abs, d) + alpha * sum(abs2, d)
        @test isempty(out.msg) && !startswith(c.status["final"], "fallback")
        @test abs(obj - ref(c.zhat0, alpha)) < 1e-5
        @test minimum(c.x) >= 0 &&
              maximum(abs.(A * vec(c.x) .- b)) <= (hi > 2 ? 1e-5 : 5e-9)
    end
end

@testset "a Step 2 result worse than zhat is rejected" begin
    kw  = (C = fill(1.0, 1, 3), b = [1.0],
           bounds = [(0, nothing), (0, nothing), (0.5, nothing)], alpha = 1)
    y   = in_y(kw, [0.5, 0, 0.5])                      # feasible, not minimal
    out = with_mocks(step2_solve = (a...) -> (status = "optimal", value = y)) do
        warns(() -> clsp(; kw...))
    end
    @test startswith(out.value.status["final"], "fallback: objective")
    @test any(occursin("exceeds that of zhat", m) for m in out.msg)
    @test isclose(out.value.x, [0.25, 0.25, 0.5], 1e-8)
end

@testset "cv_alpha() treats rounding-level differences as ties" begin
    # M = W C: every α predicts the held-out rows exactly
    C   = [0.8 -1.2 0.3 0.5; -0.4 0.9 1.1 -0.7]
    W   = [1 0.5; -0.3 2; 0.7 -1; 1.5 0.2; -1 -1; 0.4 0.9]
    b_C = C * [1, 0.5, 0, 2]
    c   = clsp(C = C, M = W * C, b = [b_C; W * b_C], bounds = (0, Inf))
    out = warns(() -> cv_alpha(c; folds = 2, seed = 71))
    r   = out.value
    @test maximum(filter(!isnan, r.cv_rmse_mean)) < 1e-6
    @test !r.informative && r.best == 1
    @test any(occursin("same predictions", m) for m in out.msg)
end

@testset "Step 1 does not overlook a short column" begin
    # C = [1, -1e-9], b = -1, 0 ≤ x ≤ 1e12: x2 = 1e9 fits b exactly
    C = [1.0 -1e-9]
    for s in (1, 1e-6, 1e4), sc in (false, true)
        out = warns(() -> clsp(C = s .* C, b = [-s], bounds = (0, 1e12),
                               scale = sc, final = false))
        c   = out.value
        @test isempty(out.msg) && c.status["step1"] == "converged"
        @test isclose(c.zhat ./ [1, 1e9], [0, 1], 1e-9)
        @test c.residual <= 1e-12 * s
    end
    c = clsp(C = C, b = [-1.0], bounds = (0, 1e12), alpha = 1)
    @test c.status["final"] == "optimal" && c.residual < 1e-12
end

@testset "malformed options signal a CLSPError" begin
    C1  = [1.0 1.0]
    bad = [((cond_tolerance = "bad",), "cond_tolerance must be"),
           ((cond_tolerance = NaN,), "cond_tolerance must be"),
           ((cond_tolerance = Float64[],), "cond_tolerance must be"),
           ((scale = zeros(2, 2),), "scale must be nothing, true"),
           ((final = missing,), "final must be nothing, true"),
           ((slack_sign = "yes",), "slack_sign must be nothing"),
           ((problem = Float64[],), "problem must be a string"),
           ((problem = ["ap", "tm"],), "problem must be a string"),
           ((r = 1im,), "refinement iterations"),
           ((r = 1.5,), "refinement iterations"),
           ((solver = ["OSQP", "CLARABEL"],), "solver must be nothing"),
           ((solver = 5,), "solver must be nothing")]
    for (kw, m) in bad
        e = try; clsp(; C = C1, b = [1.0], kw...); catch e; e; end
        @test e isa CLSPError && occursin(m, e.message)
    end
    @test isfinite(clsp(C = C1, b = [1.0], cond_tolerance = 1e-10,
                        scale = true, final = 1).kappaA)
end

@testset "complex, empty and malformed inputs signal a CLSPError" begin
    fit() = clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2])
    cvm() = clsp(C = Matrix(1.0I, 2, 2), M = repeat(Matrix(1.0I, 2, 2), 3),
                 b = repeat([1.0, 2], 4))
    bad = [(() -> clsp(C = Matrix(1.0I, 2, 2), b = [1 + 2im, 3 + 4im]),
            "b must be real"),
           (() -> clsp(C = Matrix((1.0 + 0im)I, 2, 2), b = [1.0, 2]),
            "C must be real"),
           (() -> clsp(C = Matrix(1.0I, 2, 2), b = [-1.0, 2], bounds = []),
            "non-empty"),
           (() -> clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2],
                       bounds = zeros(2, 2, 2)), "non-empty"),
           (() -> clsp(C = [[1.0], [2.0, 3.0]], b = [1.0, 2]),
            "C must be a 2-D array"),
           # a complex endpoint, also nested, and lo = Inf
           (() -> clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2],
                       bounds = [(0, 2 + 7im)]), "bounds must be real"),
           (() -> clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2],
                       bounds = [[(0, 2im)]]), "bounds must be real"),
           (() -> clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2],
                       bounds = (Inf, nothing)), "lo ≤ hi"),
           (() -> clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2],
                       bounds = (nothing, -Inf)), "lo ≤ hi"),
           (() -> solve!(fit(); b = [1im, 1]), "b must be real"),
           (() -> ttest(fit(); seed = "bad"), "seed must be nothing"),
           (() -> ttest(fit(); simulate = "no"), "simulate must be true"),
           (() -> corr(fit(); reset = "no"), "reset must be true"),
           (() -> cv_alpha(cvm(); folds = 2, seed = "bad"),
            "seed must be nothing"),
           (() -> cv_alpha(cvm(); folds = 2, refit = "no"),
            "refit must be true")]
    for (f, m) in bad
        e = try; quiet(f); catch e; e; end
        @test e isa CLSPError && occursin(m, e.message)
    end
end

@testset "Step 2 checks the equality error in the units of z" begin
    # the unique solution is (0, 0.66266, 0); Step 2 moved x3 along the
    # singular value 8.8e-8, which changes A_k z only slightly
    A = [0.61935309407138261 -1.2167924083453727 -1.5246362518247628e-07;
         -0.82568769889839921 0.91973652525788208 -1.149183801246941e-07;
         -0.87276404813213915 0.6583360870885584 -9.6840414280791149e-08]
    b = [-0.7626075298656968, 0.49589843989378335, 0.67571592094344679]
    for alpha in (0, 0.5, 1)
        out = warns(() -> clsp(C = A, b = b, bounds = (0, 2), alpha = alpha))
        @test isclose(out.value.x, [0, 0.66265959, 0], 1e-6)
        @test startswith(out.value.status["final"], "fallback") ==
              !isempty(out.msg)
    end
    @test clsp(C = A, b = b, bounds = (0, 2), alpha = 1).status["final"] ==
          "optimal"
end

@testset "Step 2 is accurate with a far bound and with a weak column" begin
    A_twin = permutedims(reshape([-1.319748979271921, -1.0201641566085806,
                                  -0.2866763834297786, -0.8988931919207235,
                                  -1.2593320600379818, -1.319748979271921,
                                  1.9816536866094352, 0.3499935699115354,
                                  -1.3834283906635385, 0.5995160208189638,
                                  -0.4197290389705015, 1.9816536866094352,
                                  -1.2494959662117544, 1.1949151241897005,
                                  0.0837769092022445, -0.33798540282345535,
                                  1.1426740595568101, -1.2494959662117544,
                                  1.6895758580800802, 1.5622088249539394,
                                  -0.6978104151834387, -0.9850255183975165,
                                  0.6202994301282763, 1.6895758580800802],
                                 6, 4))
    b_twin = [-0.8172310412556023, 0.7223854800001627, -0.8807337799501674,
              -0.03245072305144848]
    A_weak = permutedims(reshape([-0.41811439069407585, 1.7445990244100706,
                                  -1.497580312956893, 1.2399499671335357,
                                  -0.21777532141133146, 7.411881327721536e-07,
                                  1.92272520175798, -0.23071664171379133,
                                  -2.0135264796754604, -0.19168459898029142,
                                  -1.0581011421657343, 1.1918381848341519e-06,
                                  1.1934827444383267, -0.8990241536514977,
                                  0.9000114591501888, 0.7136959510878421,
                                  -1.3521806353176822, -1.0959295289641297e-06,
                                  0.9680897109976186, 0.6499385373146537,
                                  -0.13851095400147087, 0.7754552756968945,
                                  0.7863263777577351, -1.6773274780700297e-06],
                                 6, 4))
    b_weak = [-0.15742872678687195, 1.1226438151998286, 0.6266721454332336,
              -1.1153888047900817]
    bounds = vcat([(0.25, 0.25)], fill((-0.5, 2), 4))
    c      = clsp(C = A_twin, b = b_twin, alpha = 0.2,
                  bounds = vcat(bounds, [(-0.5, 1e12)]))
    a      = c.zhat0                                   # the anchor
    ref    = copy(a)
    ref[[1, 6]] = [0.25, a[6] - (0.25 - a[1])]         # feasible: equal cols
    f(z)   = 0.8 * sum(abs, z .- a) + 0.2 * sum(abs2, z .- a)
    @test c.status["final"] == "optimal"
    @test f(vec(c.x)) <= f(ref) + 1e-9 && isclose(c.x, ref, 1e-6)
    c      = clsp(C = A_weak, b = b_weak, alpha = 0,
                  bounds = vcat(bounds, [(-0.5, 2)]))
    @test c.status["final"] == "optimal" && c.status["solver"] == "CLARABEL"
    @test abs(c.x[6] - 2) < 1e-6 && isclose(c.x, c.zhat, 1e-6)
end

@testset "the Elastic Net depends on the units of x (documented)" begin
    A = [3.0 2 2 -2; -3 3 -3 2]
    x1(alpha, s) = clsp(C = A, b = s .* [2.0, -1], bounds = (0, 2s),
                        alpha = alpha).x[1] / s
    for (a, v) in ((0, 0.3956), (1, 0.3492)), s in (0.01, 1, 100)
        @test abs(x1(a, s) - v) < 1e-4
    end
    @test abs(x1(0.5, 1) - 0.3956) < 1e-4              # the Lasso estimate
    @test abs(x1(0.5, 100) - 0.3502) < 1e-4            # close to Ridge
end

@testset "oversized counts signal a CLSPError" begin
    base() = clsp(C = Matrix(1.0I, 2, 2), M = repeat(Matrix(1.0I, 2, 2), 3),
                  b = repeat([1.0, 2], 4), bounds = (0, 3))
    e = try; canonize!(base(), 1.0; C = Matrix(1.0I, 2, 2), b = [1.0, 2])
        catch e; e; end
    @test e isa MethodError || (e isa CLSPError &&
                                occursin("problem must be a string", e.message))
    e = try; cv_alpha(base(); folds = 1e300); catch e; e; end
    @test e isa CLSPError && occursin("folds must be", e.message)
    e = try; ttest(base(); sample_size = 1e300); catch e; e; end
    @test e isa CLSPError && occursin("sample_size must be", e.message)
    r = quiet(() -> cv_alpha(base(); folds = 10^6))   # folds > M rows
    @test !r.informative && occursin("fewer M rows", r.reason)
end

@testset "Step 1 is exact in large units" begin
    A = [2.0 2 1; -1 -1 0]
    b = [-3.0, 2]
    for s in (1, 1e6, 1e9, 1e12)
        out = warns(() -> clsp(C = s .* A, b = s .* b, bounds = (-0.3, 0.9),
                               rcond = 1e-8, alpha = 1))
        @test isempty(out.msg) && out.value.status["step1"] == "converged"
        @test maximum(abs.(out.value.zhat .+ 0.3)) < 1e-12
    end
end

@testset "Step 2 reaches the optimum in large units" begin
    local obj
    for alpha in (0, 0.5, 1)
        obj = Float64[]
        for s in (1, 1e3, 1e6, 1e9)
            out = warns(() -> clsp(C = s .* A_LARGE, b = s .* B_LARGE,
                                   bounds = (-0.3, 0.9), rcond = 1e-8,
                                   alpha = alpha))
            d   = out.value.z .- out.value.zhat0
            push!(obj, (1 - alpha) * sum(abs, d) + alpha * sum(abs2, d))
            @test isempty(out.msg) && out.value.status["final"] == "optimal"
        end
        @test maximum(obj) - minimum(obj) < 1e-6       # as for s = 1
    end
    @test abs(obj[1] - 0.0935942435) < 1e-8            # CVXR, the same fiber
end

@testset "m, p of general problems, Q, corr() threshold" begin
    C = Matrix(1.0I, 2, 2)
    for kw in ((m = "bad",), (p = "bad",), (m = 2.5,), (m = true,), (m = "2",))
        e = try; clsp(; C = C, b = [1.0, 2], kw...); catch e; e; end
        @test e isa CLSPError && occursin("must be a positive whole number",
                                          e.message)
    end
    for kw in ((m = 3,), (m = 2, p = 2))
        e = try; clsp(; C = C, b = [1.0, 2], kw...); catch e; e; end
        @test e isa CLSPError && occursin("do not match the 2 columns",
                                          e.message)
    end
    @test size(clsp(C = C, b = [1.0, 2], m = 1, p = 2).x) == (1, 2)
    @test size(clsp(C = C, b = [1.0, 2], p = 2).x) == (1, 2)
    base() = clsp(C = C, M = repeat(C, 3), b = repeat([1.0, 2], 4),
                  bounds = (0, 3))
    e = try; canonize!(base(); C = C, b = [1.0, 2], Q = ones(2, 1)); catch e; e
        end
    @test e isa CLSPError && occursin("M and Q must have the same number of " *
                                      "rows: 0 vs 2", e.message)
    for bad in (NaN, Inf, 1 + 2im, "a", [0.1], true, nothing)
        @test_throws CLSPError corr(base(); threshold = bad)
    end
    @test length(corr(base(); threshold = 0).constraint) == 2
    fit = clsp(C = C, b = [1.0, 2], bounds = (0, 3), iteration_limit = 1e300)
    @test fit.iteration_limit == typemax(Int32)        # as pyclsp
    fit = warns(() -> clsp(C = C, b = [0.0, 0]))       # b = 0: unbounded
    @test isempty(fit.msg) && all(fit.value.z_lower .== -Inf) &&
          all(fit.value.z_upper .== Inf)
end

@testset "Step 2 stays in the subspace of Z" begin
    for s in (1, 1e6, 1e12), alpha in (0, 0.5, 1), scale in (false, true)
        out = warns(() -> clsp(C = s .* [1.0 1.0], b = [s], Z = [1.0 0; 0 0],
                               bounds = [0 0.5; 0 1], scale = scale,
                               alpha = alpha))
        fit = out.value
        @test isempty(out.msg) && fit.status["final"] == "optimal"
        @test fit.x[2] == 0 && abs(fit.x[1] - 0.5) < 1e-12
        @test abs(fit.residual - fit.rho) < 1e-12 * s
        @test fit.zhat[2] == 0 && fit.zhat0[2] == 0
    end
    Z   = [0.5 0.5 0; 0.5 0.5 0; 0 0 1]
    fit = clsp(C = [1.0 2 0; 0 1 1], b = [1.0, 2], Z = Z, alpha = 0)
    @test maximum(abs.(Z * fit.z .- fit.z)) < 1e-14    # not diagonal: Z·z = z
end

@testset "solver names and direct canonize!()" begin
    fit = clsp(C = [1.0 1.0], b = [1.0], bounds = [0 0.2; 0 Inf], alpha = 1,
               solver = "clarabel")                    # as "CLARABEL"
    @test fit.status["solver"] == "CLARABEL" && fit.status["final"] == "optimal"
    fit = clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2])
    e   = try; canonize!(fit; C = Matrix(1.0I, 2, 2), b = [NaN, 1]); catch e; e
          end
    @test e isa CLSPError && occursin("C, S, M, Q and b must be finite",
                                      e.message)
    e   = try; canonize!(fit; C = Matrix(1.0I, 2, 2), b = [1.0]); catch e; e
          end
    @test e isa CLSPError && occursin("A has 2, but b has 1", e.message)
end

@testset "the polish does not worsen the objective" begin
    # an error of 1.5e-7 in w moved u_F by 0.3 along the near-null direction
    A  = [1.0 1 0.5; 1 1 + 1e-6 0.2]
    u  = [0.1, 0.1, 0.5]
    sv = svd(A[:, 1:2])
    w  = A * u .+ 1.5e-7 .* sv.U[:, 2]                 # near-null direction
    lb = [-1.0, -1, 0.5]
    ub = [1.0, 1, 0.5]
    I2 = Matrix(1.0I, 2, 2)
    p  = CLSPModels._polish(A, I2, w, zeros(3), u, lb, ub, 1e-6, 1e-6, 1e-6, 1e-9)
    @test !p.polished && p.u == u
    p  = CLSPModels._polish(A, I2, A * u, zeros(3), u, lb, ub, 1e-6, 1e-6, 1e-6, 1e-9)
    @test p.polished && isclose(p.u, u, 1e-9)          # an exact w: accepted
    for k in (1, 1e3, 1e6)                             # the reported case
        m = clsp(C = k .* A_LARGE, b = k .* B_LARGE, bounds = (-0.3, 0.9),
                 alpha = 1, rcond = 1e-8)
        @test sum(abs2, m.z .- m.zhat0) <= 0.0935942435168 * (1 + 1e-6)
        @test m.status["final"] == "optimal"
    end
    m  = clsp(C = Matrix(1.0I, 2, 2), b = [1.0, 2], bounds = (0, 0))
    @test vec(m.x) == [0, 0]                           # every bound active
end

@testset "an empty system returns the clipped anchor without a solver" begin
    E = zeros(0, 2)                                    # no equality rows
    for a in (0, 0.5, 1)
        out = warns(() -> clsp(C = E, b = Float64[], alpha = a,
                               bounds = [(1, 2), (-1, 0.5)]))
        m   = out.value
        @test isempty(out.msg) && m.status["final"] == "optimal"
        @test m.status["solver"] == "none (no equality rows)"
        @test vec(m.x) == [1, 0]                       # u0 = 0, clipped
    end
    for C in (E, zeros(0, 0))                          # no rows, no columns
        out = warns(() -> clsp(C = C, b = Float64[]))
        @test isempty(out.msg) && all(out.value.x .== 0)
        @test out.value.rank == 0 && out.value.status["final"] == "optimal"
    end
    out = warns(() -> clsp(C = zeros(2, 0), b = [1.0, 2]))
    @test isempty(out.msg) && isempty(out.value.z)     # no unknowns
end

# 5.0.1 (3.0.1): the cutoff of corr(), a surplus RHS entry, units, projector
@testset "corr() refits with the fitted cond_tolerance" begin
    C   = Matrix(Diagonal([1.0, 1e-8, 1e-10]))
    m   = clsp(C = C, b = ones(3), cond_tolerance = 1e-6)
    @test m.cond_tolerance == 1e-6
    ref = [clsp(C = C[setdiff(1:3, i), :], b = ones(2),
                cond_tolerance = 1e-6).kappaA - m.kappaA for i in 1:3]
    @test corr(m).rmsa_dkappaA ≈ ref
    @test clsp(C = C, b = ones(3)).cond_tolerance === nothing
end

@testset "zero_diagonal rejects a surplus right-hand side entry" begin
    e = try
        clsp(problem = "ap", m = 2, p = 2, b = [1.0, 1, 1, 1, 999],
             zero_diagonal = true)
    catch e
        e
    end
    @test e isa CLSPError && occursin("b must have 4 rows", e.message)
    m = clsp(problem = "ap", m = 2, p = 2, b = [1.0, 1, 1, 1],
             zero_diagonal = true)
    @test length(m.b) == 6 && all(m.b[5:6] .== 0)
end

@testset "a bounded fit does not depend on the units" begin
    rng = Xoshiro(5)
    C   = rand(rng, 4, 6)
    b   = C * rand(rng, 6)
    ref = clsp(C = C, b = b, bounds = (0, nothing))
    for s in (1e-9, 1e9)
        m = clsp(C = C, b = b .* s, bounds = (0, nothing))
        @test isapprox(vec(m.x) ./ s, vec(ref.x); rtol = 1e-8, atol = 1e-8)
    end
end

@testset "the projector check is absolute" begin
    e = try
        clsp(C = fill(1.0, 1, 1), b = [1.0], Z = fill(0.999995, 1, 1),
             tolerance = 1e-12)
    catch e
        e
    end
    @test e isa CLSPError && occursin("not symmetric and idempotent", e.message)
    P = [1.0 1; 1 -1; 0 2]
    Z = P * ((P' * P) \ P')
    m = clsp(C = Matrix(1.0I, 3, 3), b = [1.0, 2, 3], Z = Z)
    @test isapprox(m.z, Z * [1.0, 2, 3]; atol = 1e-8)
    # a failed refit restores every attribute (CLSPModels.jl 1.0.1)
    m = clsp(C = fill(1.0, 1, 1), b = [2.0])
    @test_throws CLSPError solve!(m; C = fill(1.0, 1, 1), b = [99.0],
                                  Z = fill(2.0, 1, 1))
    @test m.b == [2.0] && m.z ≈ [2.0] && m.residual == 0.0
end

# 5.1.0 (3.1.0): small components next to large ones and the settings of
# the diagnostic refits
@testset "the Clarabel BVLS fallback follows rclsp (10 × 10 table)" begin
    # the table of the TMPinv.jl tests: the active set needs more than 50
    # passes, and the fallback is accepted, as in rclsp 3.1.0; the program
    # is passed to Clarabel as CVXR passes it (min ‖t‖², t = A·x - b), and
    # the dense quadratic form ‖A·x - b‖² missed the KKT tolerance by a
    # factor of 1.17 ("not converged: iteration_limit")
    # (frozen table, cells and right-hand side, see fixtures.jl)
    X   = FB_TABLE.X
    @test isapprox(FB_TABLE.b, [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
                                min.(vec(permutedims(X))[FB_TABLE.idx], 1.5)];
                   rtol = 1e-15)
    kw  = (problem = "ap", m = 10, p = 10,
           M = Matrix(1.0I, 100, 100)[FB_TABLE.idx, :], b = FB_TABLE.b,
           bounds = (0, 1.5))
    out = warns(() -> clsp(; kw..., iteration_limit = 50))
    m   = out.value
    @test m.status["step1"] == "bvls fallback"
    @test length(out.msg) == 1 && occursin("using Clarabel BVLS", out.msg[1])
    @test m.status["kkt_error"] < 1e-7                 # rclsp: 5.6e-8
    @test m.status["final"] == "optimal" && m.status["polish"] == true
    @test abs(m.rho - 0.26448644236565855) < 1e-9      # rclsp 3.1.0
    @test maximum(abs.(m.z .- Z_FALLBACK_R)) < 1e-9
    # with 100 passes, the active set converges; its z equals that of the
    # fallback within the accuracy of the fallback's fit (its KKT error)
    m   = clsp(; kw..., iteration_limit = 100)
    @test m.status["step1"] == "converged"
    @test maximum(abs.(m.z .- Z_FALLBACK_R)) < 1e-6
end

@testset "a redundant upper bound keeps the unique table" begin
    # row totals = column totals = known diagonal = (S, 1, 1, 1): x ≥ 0
    # forces the off-diagonal cells to 0, so diag(d) is the only solution
    for S in (1e4, 1e8, 1e9)
        d = [S, 1, 1, 1]
        E = Matrix(1.0I, 16, 16)[[1, 6, 11, 16], :]
        b = [d; d; d]
        @test [ap_matrix(4, 4); E] * vec(permutedims(Diagonal(d))) == b
        t = max(1e-6, 1e-14 * S)                       # rounding of S
        for bounds in ((0, nothing), (0, 2S), (0, 1e3 * S))
            m = clsp(problem = "ap", m = 4, p = 4, M = E, b = b,
                     bounds = bounds)
            @test m.status["step1"] == "converged"
            @test rel_err(m.zhat, vec(permutedims(Diagonal(d)))) < t
            @test rel_err(m.x, Diagonal(d)) < t
            @test m.rho < 1e-6 * max(1, S * 1e-8)
        end
    end
end

@testset "Step 1 releases a small component next to a large one" begin
    m = clsp(C = Matrix(1.0I, 2, 2), b = [1e8, 1], bounds = (0, 2e8),
             final = false)
    @test rel_err(m.zhat, [1e8, 1]) < 1e-12 && rel_err(m.x, [1e8, 1]) < 1e-12
    for cf in (1, 1e-6, 1e6)                           # a common rescaling
        m = clsp(C = cf .* Matrix(1.0I, 2, 2), b = cf .* [6e7, 1],
                 bounds = (0, 1.2e8), final = false)
        @test rel_err(m.zhat, [6e7, 1]) < 1e-9
    end
end

@testset "Step 1 fixes a clipped component and solves again" begin
    C = [1.0 0 0; 0 1 0; 1 1 0; 0 0 1]
    for S in (1e6, 1e8, 1e9)
        b   = [-1.0, 1, 0, S]
        ref = bounded_ls(C, b, zeros(3), fill(Inf, 3))
        @test rel_err(ref.z, [0, 0.5, S]) < 1e-9
        m   = clsp(C = C, b = b, bounds = (0, nothing), final = false)
        @test m.status["step1"] == "converged"
        @test rel_err(m.zhat, [0, 0.5, S]) < 1e-9
        r   = norm(b .- C * m.zhat)                    # rho of Step 1
        @test abs(r - sqrt(1.5)) < 1e-9 && abs(ref.res - r) < 1e-9
    end
end

@testset "Step 1 has the rounding level of the terms" begin
    for (e, beta) in ((1e-9, 1e-6), (1e-12, 1e-3))
        m = clsp(C = [1.0 -e 0; 0 0 1], b = [-1.0, beta], final = false,
                 bounds = [(0, 1e15), (0, 1e15), (0, 1)])
        @test m.status["step1"] == "converged"
        @test abs(m.zhat[3] - beta) < 1e-6 * beta
    end
    # the fix of a clipped component, its three blocks split (by default)
    # and solved whole (_SPLIT = Inf)
    C = zeros(5, 5)
    for (i, j, v) in zip([1, 2, 3, 3, 4, 5, 5], [1, 2, 1, 2, 3, 4, 5],
                         [1, 1, 1, 1, 1, 1, -1e-12])
        C[i, j] = v
    end
    for split in (1e6, Inf)
        m = with_split(split) do
            clsp(C = C, b = [-1e-3, 1e-3, 0, 1e8, -1], final = false,
                 bounds = vcat(fill((0, nothing), 3), [(0, 1), (0, nothing)]))
        end
        @test m.status["step1"] == "converged" && abs(m.zhat[2] - 5e-4) < 1e-9
    end
    # no overflow of ‖b‖₂ above ~1e154
    m = quiet(() -> clsp(C = Matrix(1.0I, 2, 2), b = [1e155, 2e155],
                         bounds = (0, 3e155), final = false))
    @test rel_err(m.zhat ./ 1e155, [1, 2]) < 1e-12
    # rounding noise at the exact zeros of a table is clipped, not fixed and
    # solved again; the solves counted: those of _bvls
    X    = permutedims(reshape(Float64.(CASES_510.table20), 20, 20))
    n_ls = Ref(0)
    m    = with_mocks(pinv = x -> (n_ls[] += 1; CLSPModels._pinv(x))) do
        clsp(problem = "ap", m = 20, p = 20, M = Matrix(1.0I, 400, 400),
             final = false, b = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
                                 vec(permutedims(X))], bounds = (0, nothing))
    end
    @test m.status["step1"] == "converged" && n_ls[] <= 3
    @test rel_err(m.x, X) < 1e-9
end

@testset "the polish checks every row in its own terms" begin
    # 2 × 2 table, row totals (1e8 + 1, 1e7), column totals (1, 1.1e8)
    for kw in ((;), (polish = false,), (solver = "CLARABEL",))
        b = [1e8 + 1, 1e7, 1, 1.1e8]
        m = clsp(; problem = "ap", m = 2, p = 2, b = b, bounds = (0, nothing),
                 kw...)
        X = m.x
        @test m.status["final"] == "optimal" && m.status["polish"] == true
        @test rel_err([vec(sum(X; dims = 2)); vec(sum(X; dims = 1))], b) < 1e-6
    end
    for S in (1e9, 1e10)                               # totals (S, 1, 1, 1)
        d = [S, 1, 1, 1]
        m = clsp(problem = "ap", m = 4, p = 4, b = [d; d],
                 bounds = (0, nothing))
        X = m.x
        @test m.status["final"] == "optimal" && m.status["polish"] == true
        @test rel_err([vec(sum(X; dims = 2)); vec(sum(X; dims = 1))],
                      [d; d]) < 1e-4
    end
    # S = 5e13: its rows differ in scale by 5e13 > 1e12, and a warning says so
    d   = [5e13, 1, 1, 1]
    out = warns(() -> clsp(problem = "ap", m = 4, p = 4, b = [d; d],
                           bounds = (0, nothing)))
    m   = out.value
    @test any(occursin("differ in scale", s) for s in out.msg)
    X   = m.x
    fit = [vec(sum(X; dims = 2))[2:end]; vec(sum(X; dims = 1))[2:end]]
    @test m.status["polish"] == true && all(abs.(fit .- 1) .< 0.1)
    # known x_11 = 1e8 and x_22 = 1: the unique minimizer has x_22 = 1
    b = [62499999.875, 1, 62499999.875, 1, 1e8, 1]
    m = clsp(problem = "ap", m = 2, p = 2, M = Matrix(1.0I, 4, 4)[[1, 4], :],
             b = b, bounds = (0, nothing))
    @test abs(m.x[2, 2] - 1) < 1e-6
    # a spanning tree, the other cells fixed by bounds (0, 0)
    X = [1900021.43 0 0 0; 13.13 0 6255483502.37 3698.63; 0 0 0 197.25;
         0 8.79 4135641885.97 0]
    m = clsp(problem = "ap", m = 4, p = 4,
             b = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1))],
             bounds = [v == 0 ? (0, 0) : (0, nothing)
                       for v in vec(permutedims(X))])
    @test m.status["polish"] == true && rel_err(m.x, X) < 1e-5
    # a zero row total: the polished zeros are kept
    m = clsp(problem = "ap", m = 2, p = 2, b = [45.0, 0, 0, 45],
             bounds = (0, nothing))
    @test m.status["polish"] == true && all(m.x[2, :] .== 0)
    # the check of each row in _polish itself
    A  = Matrix(1.0I, 2, 2)
    w  = [1e8, 1]
    for (kw, x2) in (((), 0), ((1.49e-8, 1e-7), 1))
        out = CLSPModels._polish(A, A, w, w, w, [0.0, 0], [Inf, Inf], 1.49, 1.2e4,
                           1.49, 1e3, kw...)
        @test out.polished && out.u[2] == x2
    end
    # row 2 has only an unknown fixed by lb = ub: the first candidate is
    # closer to the rows than u and is returned, not as polished
    out = CLSPModels._polish(A, A, [1.0, 1], [0.0, 0], [1.5, 0.9], [-Inf, 0.9],
                       [Inf, 0.9], 1.49, 1.2e4, 1, 0, 1.49e-8, 1e-7)
    @test !out.polished && all_close(out.u, [1, 0.9])
end

@testset "a point reached by a release of the polish is certified" begin
    S      = 1e10
    C      = [1.0 1 0 1 0; 0 1 1 0 0; 0 0 0 0 1]
    b      = C * [S, 27, 27 - S, 0, 3]
    bounds = [(nothing, nothing), (-20, 70), (nothing, nothing), (nothing, 0),
              (0, nothing)]
    for kw in ((;), (solver = "CLARABEL",))
        z = clsp(; C = C, b = b, bounds = bounds, kw...).z
        @test abs(z[2] - 27) < 1e-4 && abs(z[5] - 3) < 1e-4
    end
end

@testset "the rows of a point reached by a release are certified" begin
    C      = [0.0 0 0 -3 3; -1 -3 0 0 -4; 0 0 0 0 4; 0 4 1 0 0]
    b      = [-5.5995032398274508e+09, -1.8540681154570638e+02,
              -3.7451429365102172e+01, 2.6045755513467827e+09]
    bounds = [(10.161720725113561, nothing), (19.071975030033748, nothing),
              (nothing, nothing), (1866501084.0716588, 1866501084.0716588),
              (0, nothing)]
    for kw in ((;), (solver = "CLARABEL",))
        m = clsp(; C = C, S = Matrix(Diagonal([1.0, 1, -1, -1])), b = b,
                 bounds = bounds, slack_sign = true,
                 Z = Matrix(Diagonal([1.0, 1, 1, 1, 0, 1, 1, 1, 1])), kw...)
        @test m.status["polish"] == true
        @test abs(m.z[6] - 12.387525796890259) < 1e-4
    end
end

@testset "the polish detects the active set at a middle threshold" begin
    X   = [51.0, 888345, 0, 233]
    A   = [1.0 1 0 0; 0 0 1 1; 1 0 1 0; 0 1 0 1]
    U   = svd(A).U[:, 1:3]                             # range of A
    w   = A * X
    u0  = X .+ 222015.25 .* [1, -1, -1, 1]             # anchor (pinv)
    u   = [50.9749484, 888345.025, 0.0250333223, 232.974952]
    tol = sqrt(eps())                                  # default
    f_b = norm(w)
    p   = CLSPModels._polish(A, U, w, u0, u, zeros(4), fill(Inf, 4),
                       tol * maximum(X), sqrt(tol) * maximum(X), tol * f_b,
                       sqrt(tol) * sum(abs2, X .- u0), tol, 30 * eps() * f_b)
    @test p.polished && maximum(abs.(p.u .- X)) <= 1e-14 * maximum(X)
end

@testset "Step 2 checks every row of its result" begin
    # x + y = 0, y + z = 1 next to t = 1e8, x ≥ 0 (zhat = (0, 0, 1, 1e8))
    C = [1.0 1 0 0; 0 1 1 0; 0 0 0 1]
    b = [0.0, 1, 1e8]
    m = clsp(C = C, b = b, bounds = (0, nothing))
    @test m.status["solver"] != ANCHOR
    @test m.status["final"] == "optimal" && m.status["polish"] == true
    @test all_close(m.x, [0, 0, 1, 1e8]; rtol = 1e-5, atol = 1e-6)
    for tol in (nothing, 1e-12), alpha in (0, 0.35, 1)
        out = warns(() -> clsp(; C = C, b = b, bounds = (0, nothing),
                               alpha = alpha, (tol === nothing ? (;) :
                                               (tolerance = tol,))...))
        m   = out.value
        @test all_close(m.x, [0, 0, 1, 1e8]; rtol = 1e-5, atol = 1e-6)
        @test m.status["final"] == "optimal" && isempty(out.msg)
    end
    # a point that misses row 1 by 1/3 passes every normwise check; it is
    # refused (both polishes left out) and the solvers are retried, then
    # zhat is returned with a warning; the model is solved whole
    for (alpha, first) in ((0.5, "CLARABEL: verification failed: a row"),
                           (1, "OSQP: verification failed: a row")),
        tol in (nothing, 1e-12)
        kw  = (C = C, b = b, bounds = (0, nothing), alpha = alpha,
               (tol === nothing ? (;) : (tolerance = tol,))...)
        out = with_split(Inf) do
            y = in_y(kw, [0, 1 / 3, 2 / 3, 1e8])
            with_mocks(polish = (a...) -> (u = a[5], polished = false),
                       polish_en = (a...) -> (u = nothing, reason = nothing),
                       step2_solve = (a...) ->
                       (status = CLSPModels._step2_solve(a...).status, value = y)) do
                warns(() -> clsp(; kw...))
            end
        end
        m   = out.value
        @test startswith(m.status["final"],
                         "fallback: verification failed: a row")
        @test startswith(m.status["retry"], first)
        @test count("CLARABEL: verification", m.status["retry"]) == 1
        @test any(occursin("falling back", s) for s in out.msg)
        @test all_close(m.x, [0, 0, 1, 1e8]; rtol = 1e-5, atol = 1e-6)
    end
end

@testset "Step 2 meets a small correction" begin
    C = [1.0 1 0 0; 0 1 1 0; 0 0 0 1]
    a = 0.5 - 1.5e-6
    for t_val in (1, 1e4, 1e8), alpha in (0, 0.5, 1)
        out = warns(() -> clsp(C = C, b = [a, 1, t_val], bounds = (0, nothing),
                               alpha = alpha))
        m   = out.value
        @test m.status["final"] == "optimal" && isempty(out.msg)
        @test alpha < 1 || (m.status["solver"] == "OSQP" &&
                            m.status["retry"] === nothing)
        @test all_close(m.x, [0, a, 1 - a, t_val]; rtol = 1e-12, atol = 1e-12)
    end
end

fmt_g(v) = v isa Integer ? string(v) : replace(string(v), r"\.0e" => "e")

@testset "Step 2 retries Clarabel with a smaller regularization" begin
    X   = [3.0 1e9; 7 3]
    out = warns(() -> clsp(problem = "ap", m = 2, p = 2,
                           b = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1))],
                           bounds = (0, nothing), alpha = 0.5))
    m   = out.value
    @test m.status["final"] == "optimal" && isempty(out.msg)
    @test m.status["retry"] === nothing
    @test all_close(m.x, [10 1e9 - 7; 0 10]; rtol = 1e-5, atol = 1e-3)
    # the order of the solvers (a failure is injected)
    C = [1.0 1 0 0; 0 1 1 0; 0 0 0 1]
    b = [0.0, 1, 1e8]
    for (alpha, n_bad, kw, want) in (
            (0.35, 1, (;), ["CLARABEL", "CLARABEL 1e-12"]),
            (1, 2, (;), ["OSQP 100000", "CLARABEL", "CLARABEL 1e-12"]),
            (0.35, 1, (solver = "CLARABEL", max_iter = 400),
             ["CLARABEL 400", "CLARABEL 1e-12 400"]),
            (0.35, 9, (static_regularization_constant = 1e-10,),
             ["CLARABEL 1e-10"]),
            (1, 2, (static_regularization_constant = 1e-10,),
             ["OSQP 1e-10 100000", "CLARABEL", "CLARABEL 1e-12"]))
        calls = String[]
        out   = with_mocks(step2_solve = function (a...)
                               args = a[12]
                               push!(calls, join(vcat(a[11],
                                   [fmt_g(args[k]) for k in
                                    ("static_regularization_constant",
                                     "max_iter") if haskey(args, k)]), " "))
                               length(calls) <= n_bad && error("injected")
                               CLSPModels._step2_solve(a...)
                           end) do
            warns(() -> clsp(; C = C, b = b, bounds = (0, nothing),
                             alpha = alpha, kw...))
        end
        m     = out.value
        @test calls == want
        @test (m.status["final"] == "optimal") == (n_bad < 9)
        n_bad < 9 && @test m.status["retry"] ==
                           join([first(split(c)) * ": SolverError: injected"
                                 for c in want[1:(end - 1)]], "; ")
    end
end

@testset "Step 2 scales its bounds and objective" begin
    for alpha in (0, 0.5)                              # a row and column of 0
        out = warns(() -> clsp(problem = "ap", m = 2, p = 2,
                               b = [0.0, 5.5, 0, 5.5], bounds = (0, nothing),
                               alpha = alpha))
        m   = out.value
        @test m.status["final"] == "optimal" && isempty(out.msg)
        @test all_close(m.x, [0 0; 0 5.5]; rtol = 1e-12, atol = 1e-12)
    end
    X = [0.4010147407541093 0 0.41347028623409166 1.2084651202294487;
         0.6480351211435011 0 0.4245704472779477 0.011482869598983063;
         1.9515246582506236 0.6280881052146166 0.3929545738085161 1e8]
    for unit in (1, 1e9)
        b   = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1))] .* unit
        out = warns(() -> clsp(problem = "ap", m = 3, p = 4, b = b,
                               bounds = (0, nothing), alpha = 0.5))
        m   = out.value
        x   = m.x
        @test m.status["final"] == "optimal" && isempty(out.msg)
        @test minimum(x) >= 0 && all_close([vec(sum(x; dims = 2));
                                            vec(sum(x; dims = 1))], b;
                                           rtol = 1e-6, atol = 0)
        @test maximum(abs.(m.z .- m.zhat)) <= 1e-6 * unit
    end
end

@testset "Step 2 sets the variables that a row holds to their bounds" begin
    X      = [0.0 0 0 0 0; 5460 0 0 0 0; 7 4 0 796 3; 86 742 0 0 4; 0 0 2 3 0]
    bounds = [i == j ? (0, 0) : (0, nothing) for i in 1:5 for j in 1:5]
    for alpha in (0.3, 0.5, 0.9)
        out = warns(() -> clsp(problem = "ap", m = 5, p = 5,
                               b = [vec(sum(X; dims = 2));
                                    vec(sum(X; dims = 1))],
                               bounds = bounds, alpha = alpha))
        m   = out.value
        @test m.status["final"] == "optimal" && isempty(out.msg)
        @test all(m.x[1, :] .== 0) && all(diag(m.x) .== 0)
        @test m.status["eq_error"] < 1e-6
    end
    b   = [-0.41055318279754366, 0.04390609017505714, 1.1141909591155932,
           0.20996179223238148, 0.7588971098965069, 1.6408925947945887,
           -0.17049344487430462, 1.4647843304979893, -0.7697527377693207,
           -1.2222069888717841, -0.28039156766294643, -0.3624018850543156,
           0.9945020960115352, 0.11473708183843634]
    out = warns(() -> clsp(problem = "ap", m = 4, p = 4, b = b,
                           M = Matrix(1.0I, 16, 16)[[1, 6, 11, 3, 5, 9], :],
                           bounds = (0, nothing), alpha = 0))
    @test out.value.status["final"] == "optimal" && isempty(out.msg)
    cs  = CASES_510.held                               # numpy's rng 1179
    for alpha in (0, 0.5, 1)
        out = warns(() -> clsp(problem = "ap", m = 3, p = 3, b = cs.b,
                               M = Matrix(1.0I, 9, 9)[cs.cells, :],
                               bounds = (0, nothing), alpha = alpha))
        @test out.value.status["final"] == "optimal" && isempty(out.msg)
    end
end

@testset "cv_alpha(refit = true) keeps the settings of the fit" begin
    kw  = cv_data()
    m   = quiet(() -> clsp(; kw..., cond_tolerance = 0.2))
    frozen!(m; perm = PERM_S2_L8)                     # frozen folds
    res = quiet(() -> cv_alpha(m; folds = 4, refit = true))
    ref = quiet(() -> clsp(; kw..., cond_tolerance = 0.2, alpha = res.best))
    @test m.cond_tolerance == 0.2 && m.alpha == res.best
    @test m.kappaA ≈ ref.kappaA && isclose(m.x, ref.x, 1e-9)
    @test abs(m.kappaA - 4.416995748985988) < 1e-9     # pyclsp 5.1.0
    # the solver of the fit is reused by the refits
    m   = frozen!(quiet(() -> clsp(; kw..., alpha = 0, solver = "CLARABEL"));
                  perm = PERM_S2_L8)
    res = quiet(() -> cv_alpha(m; folds = 4, refit = true))
    quiet(() -> corr(m))
    @test m.solver_args == Dict{Symbol, Any}(:solver => "CLARABEL")
    @test unique(v.solver for v in res.fits) ⊆ ["CLARABEL", ANCHOR]
end

@testset "solver options are not reused across solvers" begin
    # OSQP options without a solver name (α = 1) are not passed to the α < 1
    # fits, whose default solver (Clarabel) rejects them
    m   = quiet(() -> clsp(; cv_data()..., eps_abs = 1e-9, max_iter = 200000))
    res = quiet(() -> cv_alpha(frozen!(m; perm = PERM_S2_L8); folds = 4))
    @test m.solver_args == Dict{Symbol, Any}(:eps_abs => 1e-9,
                                             :max_iter => 200000)
    @test all(res.valid)
    @test sort(unique(string(v.alpha == 1, " ", v.solver) for v in res.fits)) ⊆
          ["false CLARABEL", "false $ANCHOR", "true OSQP", "true $ANCHOR"]
    @test isempty(CLSPModels._solver_kw(m, 0.5))
    @test CLSPModels._solver_kw(m, 1) == m.solver_args
end

@testset "the refits tolerate solver options" begin
    # options that no solver checked at the fit (anchor feasible) do not
    # abort the refits of the diagnostics
    cs  = CASES_510.opts3                              # numpy's rng 1
    m   = quiet(() -> clsp(problem = "ap", m = 3, p = 3,
                           M = Matrix(1.0I, 9, 9)[cs.cells, :], b = cs.b,
                           bounds = (0, nothing), alpha = 0.5,
                           eps_abs = 1e-9))
    @test m.status["solver"] == ANCHOR
    t   = quiet(() -> ttest(m; sample_size = 10, seed = 1, simulate = true))
    @test t.failures == 0                              # Clarabel: no eps_abs
    r   = quiet(() -> cv_alpha(frozen!(m; perm = PERM_S1_L3); folds = 2))
    @test all(r.valid)
    # an option that Clarabel rejects by name
    m   = quiet(() -> clsp(problem = "ap", m = 3, p = 3,
                           M = Matrix(1.0I, 9, 9)[[1, 5], :],
                           b = [1.0, 10, 10, 1, 10, 10, 0.5, 4.75],
                           bounds = (0, nothing), solver = "CLARABEL",
                           handle = 1))
    @test m.solver_args == Dict{Symbol, Any}(:solver => "CLARABEL",
                                             :handle => 1)
    @test quiet(() -> corr(m)).failures == 0
    @test quiet(() -> ttest(m; sample_size = 3, seed = 1,
                            simulate = true)).failures == 0
    res = quiet(() -> cv_alpha(frozen!(m; perm = PERM_S1_L2); folds = 2))
    sol = unique(v.solver for v in res.fits)
    @test "CLARABEL" in sol && sol ⊆ ["CLARABEL", ANCHOR]
    # OSQP ignores an unknown setting (here a misspelt max_iter)
    m   = quiet(() -> clsp(problem = "ap", m = 3, p = 3,
                           M = Matrix(1.0I, 9, 9)[[1, 5], :],
                           b = [1.0, 10, 10, 1, 10, 10, 0.5, 4.75],
                           bounds = (0, nothing), solver = "OSQP",
                           max_iters = 1e6))
    @test quiet(() -> ttest(m; sample_size = 6, seed = 1,
                            simulate = true)).failures == 0
    # cv_alpha(refit = true): its final refit keeps `solver` as well
    cs  = CASES_510.opts4                              # numpy's rng 0
    m   = quiet(() -> clsp(problem = "ap", m = 4, p = 4,
                           M = Matrix(1.0I, 16, 16)[cs.cells, :], b = cs.b,
                           bounds = (0, nothing), solver = "OSQP",
                           max_iters = 1e6))
    res = quiet(() -> cv_alpha(frozen!(m; perm = PERM_S1_L8); folds = 2,
                               alphas = [0, 0.5, 1], refit = true))
    @test res.informative && m.solver_args[:solver] == "OSQP"
    @test m.status["final"] == "optimal" && m.status["polish"] == true
    solve!(m; alpha = 0.5)
    @test isempty(m.solver_args) && m.status["final"] == "optimal"
end

# Connected blocks, exact zero rows and the supported range of row scales
@testset "the connected blocks are found" begin
    f   = CLSPModels._blocks
    I2  = Matrix(1.0I, 2, 2)
    inf = fill(Inf, 2)
    @test f(I2, I2, [1.0, 1e5], -inf, inf) === nothing
    @test f(I2, I2, [1.0, 1e7], -inf, inf) == [([1], [1]), ([2], [2])]
    @test f(I2, I2, [1.0, 1], [0, 1e7], inf) !== nothing
    @test f(I2, fill(0.5, 2, 2), [1.0, 1e7], -inf, inf) === nothing
    A   = [1.0 1 0 0; 0 0 0 0; 0 0 1 0]
    @test f(A, Matrix(1.0I, 4, 4), [3.0, 2, 1e9], -ones(4), ones(4)) ==
          [([1], [1, 2]), ([3], [3])]
end

@testset "a small block next to a large one is met" begin
    kw = (C = Matrix(1.0I, 2, 2), b = [1.0, 1e15],
          bounds = [(0, 2), (nothing, nothing)])
    for split in (1e6, Inf), alpha in (0, 0.35, 1)
        out = with_split(() -> warns(() -> clsp(; kw..., alpha = alpha)), split)
        m   = out.value
        @test isempty(out.msg) && m.status["final"] == "optimal"
        @test m.status["step1"] == "converged" && abs(m.zhat[1] - 1) < 1e-12
        @test all_close(m.x, [1, 1e15]; rtol = 1e-12, atol = 1e-12)
    end
end

@testset "exact zero rows are left out of A_k" begin
    C  = [1.0 2 1 1 0 0 0; 0 2 2 2 0 0 0; 0 0 0 0 1 2 2; 0 0 0 0 0 0 0]
    kw = (C = C, b = [23.0, 23, 8246328410e6, 0],
          bounds = vcat([(nothing, nothing), (0, 4)], fill((0, nothing), 5)))
    for split in (1e6, Inf), alpha in (0.35, 1)
        out = with_split(() -> warns(() -> clsp(; kw..., alpha = alpha)), split)
        m   = out.value
        @test isempty(out.msg) && m.status["final"] == "optimal"
        @test isclose(m.x[1:4], [7.5, 4, 3.75, 3.75], 1e-12)
        @test isclose(C[1:2, :] * m.zhat, [23, 23], 1e-12)
        @test m.sv_discarded == [0.0]
    end
    # a zero row with b_i = 2 and a zero column (x_4)
    kw = (C = [1.0 1 0 0; 0 0 0 0; 0 0 1 0], b = [3.0, 2, 1e9],
          bounds = (0, nothing))
    for split in (1e6, Inf)
        out = with_split(() -> warns(() -> clsp(; kw...)), split)
        m   = out.value
        @test isempty(out.msg) && m.status["final"] == "optimal"
        @test rel_err(m.x, [1.5, 1.5, 1e9, 0]) < 1e-12
        @test abs(m.rho - 2) < 1e-12 && abs(m.residual - 2) < 1e-12
        @test m.rank == 2 && m.sv_discarded == [0.0]
        @test m.status["bound_error"] == 0
    end
end

@testset "a block whose rows differ in scale by over 1e12 warns" begin
    for (s, warned) in ((1e13, true), (1e11, false))
        C   = [1.0 s; 1 1]
        out = warns(() -> clsp(C = C, b = C * [1.0, 1]))
        @test any(occursin("differ in scale", m) for m in out.msg) == warned
    end
    out = warns(() -> clsp(problem = "ap", m = 2, p = 2,
                           b = [1e15, 0, 0, 1e15], bounds = (0, nothing)))
    @test !any(occursin("differ in scale", m) for m in out.msg)
    @test rel_err(out.value.x, [0 1e15; 0 0]) < 1e-9
end

@testset "Step 1 converges at a zero total" begin
    for alpha in (0, 0.35, 1)
        out = warns(() -> clsp(problem = "ap", m = 2, p = 2,
                               b = [0.0, 5.5, 0, 5.5], bounds = (0, nothing),
                               alpha = alpha))
        m   = out.value
        @test isempty(out.msg) && m.status["step1"] == "converged"
        @test m.status["final"] == "optimal"
        @test isclose(vec(permutedims(m.x)), [0, 0, 0, 5.5], 1e-12)
    end
end

@testset "every block has the singular-value cutoff of the model" begin
    C = Matrix(Diagonal([1.0, 1e-9]))
    for b1 in (1e6, 1e6 + 2.0^-33), split in (1e6, 1, Inf)  # (the next double)
        m = with_split(() -> clsp(C = C, b = [b1, 1]), split)
        @test m.rank == 1 && abs(m.x[2]) < 1
        @test abs(m.x[1] - b1) <= 1e-9 * b1 && abs(m.rho - 1) < 1e-9
        @test isclose(m.sv_discarded, [1e-9], 1e-18)
    end
end

@testset "a zero row keeps the default cutoff" begin
    A = Matrix(Diagonal([1.0, 2.3e-8]))
    for (C, b) in ((A, [1.0, 1]), ([A; 0 0], [1.0, 1, 0]))
        m = clsp(C = C, b = b)
        @test m.rank == 2 && rel_err(m.x, [1, 1 / 2.3e-8]) < 1e-9
    end
end

@testset "the norms are range-safe" begin
    fits(s) = quiet(() -> [clsp(C = reshape([1.0, 0], 2, 1), b = [s, s]),
                           clsp(C = [1.0 0; 0 1; 0 0], b = [s, 1e-7 * s, s]),
                           clsp(problem = "ap", m = 2, p = 2,
                                M = Matrix(1.0I, 4, 4)[[1, 4], :],
                                b = s .* [3.0, 7, 4, 6, 1.5, 4])])
    ref = fits(1.0)
    @test abs(ref[1].rho - 1) < 1e-12 && ref[3].r2_partial < 1
    for s in (1e-170, 1e155)
        ms = fits(s)
        for (m, r) in zip(ms, ref)
            @test rel_err(m.x ./ s, r.x) < 1e-12
            @test abs(m.rho / s / r.rho - 1) < 1e-12
            @test abs(m.residual / s / r.residual - 1) < 1e-12
            @test m.status["eq_error"] <= 1e-12 * s
            @test isclose(m.z_lower ./ s, r.z_lower, 1e-12)
            @test isclose(m.z_upper ./ s, r.z_upper, 1e-12)
            @test m.nrmse == r.nrmse || abs(m.nrmse / r.nrmse - 1) < 1e-12
        end
        @test abs(ms[3].r2_partial - ref[3].r2_partial) < 1e-12
        @test abs(ms[3].nrmse_partial / ref[3].nrmse_partial - 1) < 1e-12
    end
end

@testset "an exactly constant b has sd = 0" begin
    for v in (0.1, 1)
        m   = clsp(problem = "", M = reshape([1.0, 0, 0], 3, 1), b = fill(v, 3))
        @test m.nrmse == Inf && m.nrmse_partial == Inf && isnan(m.r2_partial)
        out = warns(() -> ttest(m; sample_size = 10, seed = 1))
        @test all(isnan, (out.value.p_one_left, out.value.p_one_right,
                          out.value.p_two_sided))
        @test any(occursin("not finite", s) for s in out.msg)
    end
end

@testset "scale = true has range-safe column lengths" begin
    for s in (1, 1e-170, 1e155), bounds in (nothing, (0, nothing))
        out = warns(() -> clsp(C = [s 2s], b = [s], bounds = bounds,
                               scale = true))
        m   = out.value
        @test rel_err(m.x, [0.5, 0.25]) < 1e-12 && m.rank == 1
        @test isempty(out.msg)
        m   = clsp(C = [s 2s], b = [s], bounds = bounds, scale = false)
        @test rel_err(m.x, [0.2, 0.4]) < 1e-12
        @test m.status["step1"] == "converged"
    end
end

@testset "r2_partial is range-safe" begin
    M = reshape([1.0, 0, 0], 3, 1)
    b = [0.75, 0.6, 0.5]
    for o in ([1, 2, 3], [3, 1, 2]), s in (1, 1e307, 1e308)
        m = quiet(() -> clsp(problem = "", M = M[o, :], b = s .* b[o]))
        @test abs(m.r2_partial + 18.263157894736842) < 1e-9
        @test abs(m.nrmse_partial / 4.388981418818818 - 1) < 1e-9
    end
end

# general61 (independent retest): the Clarabel retry may return a point that
# crosses a bound within its tolerance at a lower objective (Julia 1.10);
# rclsp keeps it, and so does CLSPModels.jl
@testset "a Clarabel point that crosses a bound is kept as in rclsp" begin
    g   = GENERAL61                                    # (see fixtures.jl)
    kw  = (C = g.C, S = g.S, M = g.M, b = g.b, bounds = g.bounds,
           slack_sign = true, rcond = 1e-4, alpha = 1, r = 1)
    rel(a, b) = maximum(abs.(a .- b) ./ (1 .+ abs.(b)); init = 0.0)
    lo  = [-0.2, -Inf, -0.2, -0.2, -Inf, -0.2]
    hi  = [1.3, Inf, 1.3, Inf, 1.3, Inf]
    # the fit: Julia 1.13 obtains z_R from Clarabel, Julia 1.10 the point
    # below (which point depends on the solver path, see Limitations)
    m   = quiet(() -> clsp(; kw...))
    @test m.rank == 9 && m.status["final"] == "optimal"
    @test m.status["solver"] == "CLARABEL"
    @test m.status["retry"] == "OSQP: status infeasible"
    @test all(lo .<= vec(m.x) .<= hi) && all(m.y .>= 0)
    # the Clarabel point of Julia 1.10 injected (OSQP infeasible): kept,
    # clipped and not polished, with the z of rclsp 3.1.0 (z_R_inject)
    step2 = (a...) -> a[11] == "OSQP" ?
        (status = "infeasible", value = nothing) :
        (status = "optimal", value = (g.u_clarabel .- a[3]) ./ a[4])
    out = with_mocks(step2_solve = step2) do
        warns(() -> clsp(; kw...))
    end
    c   = out.value
    @test isempty(out.msg)
    @test rel(c.z, g.z_R_inject) < 1e-7
    @test c.status["final"] == "optimal" && c.status["polish"] == false
    @test c.status["solver"] == "CLARABEL"
    @test c.status["retry"] == "OSQP: status infeasible"
end

# rclsp 3.1.0 reference fits (general problems, AP (TM) tables and CMLS
# problems with α ∈ {0, 0.5, 1}, bounds, signed slacks, scaling, r > 1,
# grouped totals, a zero diagonal and a Z mask)
@testset "rclsp 3.1.0 reference fits" begin
    for (id, kw, ref) in REFERENCE
        m = quiet(() -> clsp(; kw...))
        rel(a, b) = maximum(abs.(a .- b) ./ (1 .+ abs.(b)); init = 0.0)
        @test rel(m.z, ref.z) < 1e-7
        @test rel([m.rho, m.residual], [ref.rho, ref.residual]) < 1e-7
        @test m.status["final"]  == ref.final
        @test m.status["solver"] == ref.solver
        @test m.status["polish"] == ref.polish
    end
end

@testset "corr, summary and display" begin
    C = [1.0 2.0 0.5; 0.0 1.0 1.0; 1.0 -1.0 2.0]
    M = [1.0 1.0 1.0; 2.0 0.0 1.0]
    m = clsp(C = C, M = M, b = [3.0, 2.0, 1.0, 2.5, 2.0], bounds = (0, nothing))
    c = corr(m)
    @test abs(c.rmsa - 0.475594865605671) < 1e-12
    @test c.constraint == [1, 2, 3] && c.failures == 0
    @test corr(m; threshold = 0.5).constraint == [1, 2]
    s = summary(m)
    @test s["inverse"] == "Moore-Penrose" && s["x_bounds"] == "[0, inf]"
    @test s["n_fixed"] == count(m.fixed) && summarize(m)["nrmse"] == m.nrmse
    out = sprint(show, MIME"text/plain"(), s)
    @test occursin("Estimator Configuration:", out) &&
          occursin("Goodness of Fit:", out)
    @test occursin("<CLSP>", sprint(show, MIME"text/plain"(), m))
end

end
