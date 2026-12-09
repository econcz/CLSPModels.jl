################################################################################
# Ancillary functions of the solvers
################################################################################
# replacements of internal functions by the tests (fault injection, as the
# mocked bindings of the rclsp tests): _fn(:name, f) is f unless the tests
# have set _MOCKS[:name]
const _MOCKS = Dict{Symbol, Any}()
_fn(name::Symbol, f) = isempty(_MOCKS) ? f : get(_MOCKS, name, f)

# least-squares solution x = solve(b) of A·x ≈ b, refined once: the residual
# b - A·x of every row is solved again (iterative refinement), and the
# correction is kept if no row's residual grows by more than its rounding,
# 10·eps·(n_i + 1)·(|A|·|x| + |b|)_i (n_i: the nonzero coefficients of row
# i), and x stays finite. A solve through an orthonormal basis or an SVD of A
# mixes its rows at the rounding level of the largest ones (a block of rows
# of 23 next to a row of 8.2e14 was met only to about eps·8.2e14 with
# OpenBLAS); the correction solves the residual of each row in its own
# scale. It lies in the range of `solve`, e.g. a minimum-norm solution stays
# one (solve: the linear map of a right-hand side to its least-squares
# solution)
function _refine(A::AbstractMatrix, b::AbstractVector, solve)
    x   = solve(b)
    r_0 = b .- A * x
    x_1 = x .+ solve(r_0)
    r_1 = b .- A * x_1
    t   = abs.(A) * abs.(x_1) .+ abs.(b)
    n   = vec(count(!=(0), A; dims = 2)) .+ 1
    ok  = all(isfinite, x_1) &&
          all(abs.(r_1) .<= abs.(r_0) .+ 10 * eps(Float64) .* n .* t)
    ok ? x_1 : x
end

# largest entry of each column (row) of X, at least 0 (0 for no rows)
_cmax0(X::AbstractMatrix) = size(X, 1) == 0 ? zeros(size(X, 2)) :
                            max.(vec(maximum(X; dims = 1)), 0.0)
_rmax0(X::AbstractMatrix) = size(X, 2) == 0 ? zeros(size(X, 1)) :
                            max.(vec(maximum(X; dims = 2)), 0.0)
# smallest entry of each column of X, Inf for a column of no rows
_cmin_inf(X::AbstractMatrix) = size(X, 1) == 0 ? fill(Inf, size(X, 2)) :
                               vec(minimum(X; dims = 1))
# smallest entry of each column of X other than NaN (numpy's fmin.reduce,
# initial = Inf): Inf for a column of NaN only or of no rows
_cfmin(X::AbstractMatrix) = [minimum(filter(!isnan, view(X, :, j));
                                     init = Inf) for j in axes(X, 2)]

################################################################################
# Step 1: bounded-variable least squares (Lawson–Hanson, Stark–Parker)
################################################################################
# min ‖b - A·z‖₂ subject to lb ≤ z ≤ ub. Each pass solves the least-squares
# problem on the free columns (in the basis U of the range of A, refined once
# in the rows of A), steps toward it up to the first blocking bound and
# releases the fixed component with the largest KKT violation above the
# rounding level of its gradient. The result is verified by the KKT
# conditions, each component against the scale of the terms of its own
# gradient (also at a cycle). A cycle at a point that fails the
# verification, `iteration_limit` passes or a failed verification switch to
# the Clarabel BVLS (_bvls_fallback) with a warning. `free` marks the
# components in the subspace of Z; tol_b: the bound tolerance, a scalar or
# one value per component; if nothing (the solve), componentwise: tolerance
# times the size of z_j in its smallest row, min_i (|A|·|z| + |b|)_i / |a_ij|
# at the least-squares step (0 in no row), at least the rounding level of
# its rows, min_i e_i(z) / |a_ij|; a least-squares step beyond a bound by
# more than tol_b is interpolated to the first blocking bound; within tol_b,
# the step is clipped, and a component whose clip changes a row of A·z by
# more than its rounding level is fixed there and the free set solved again.
# noise: |U_k|·S_k·|V_k|' of a truncated A (singular values discarded),
# whose entries carry rounding noise of about eps times it (nothing: A is not
# truncated). s_x: the scale of the columns of the Clarabel fallback, a
# scalar or one value per component (nothing: 1; see _bvls_fallback)
function _bvls(A::AbstractMatrix, b::AbstractVector, lb::AbstractVector,
               ub::AbstractVector, free::AbstractVector{Bool},
               tolerance::Real, iteration_limit::Int = 50, U = nothing;
               tol_b = nothing, noise = nothing, s_x = nothing)
    b        = collect(Float64, b)
    n        = size(A, 2)
    n_row    = size(A, 1)
    U        = U === nothing ? Matrix{Float64}(I, n_row, n_row) : U
    var      = free .& (lb .< ub)                      # movable components
    # free set
    fs       = var .& (isinf.(lb) .| isinf.(ub) .| ((lb .< 0) .& (ub .> 0)))
    z        = [free[j] ? min(max(0.0, lb[j]), ub[j]) : 0.0 for j in 1:n]
    for j in 1:n                                       # feasible start
        if var[j] && !fs[j]
            z[j] = abs(lb[j]) <= abs(ub[j]) ? lb[j] : ub[j]
        end
    end
    fixed_at = [free[j] && !fs[j] ? 1 : 0 for j in 1:n]
    ep       = eps(Float64)
    xmin     = floatmin(Float64)
    # column lengths (range-safe) and their ratio to the longest column
    c_n      = _col_norms(A)
    c_max    = max(maximum(c_n; init = 0.0), xmin)
    c_w      = [c > 0 ? c / c_max : 1.0 for c in c_n]
    # gradient per unit length of column j, w_j = ‖a_j‖₂ / max_k ‖a_k‖₂ (a
    # short column with a small raw gradient can still fit b)
    g_w(z)   = (A' * (A * z .- b)) ./ c_w
    v_kkt(z, g) = [!var[j] ? 0.0 : z[j] <= lb[j] ? -g[j] :
                   z[j] >= ub[j] ? g[j] : abs(g[j]) for j in 1:n]
    e_kkt(z, g) = maximum(v_kkt(z, g); init = 0.0)     # largest violation
    # every tolerance per component or row, in its own terms: t_r(z), the
    # terms of each row of A·z - b, |A|·|z| + |b|, and e_r(z), their
    # rounding level, 10·eps·(n_i + 1)·t_r(z)_i (n_i: the entries of row i
    # above the noise of A); a fixed component is released above the
    # rounding level of its gradient, f_j = (|A|'·e_r(z))_j / w_j (units of
    # g_w), and z is accepted if every violation is ≤ tol_j =
    # max(tolerance·(|A|'·t_r(z))_j / w_j, f_j), i.e. relative to the terms
    # of g_j (one normwise tolerance hid the violation of a small component
    # next to large ones)
    A_abs    = abs.(A)
    a_pos    = A_abs .> 0
    A_one    = ifelse.(a_pos, A_abs, 1.0)
    a_big    = A_abs .> maximum(size(A); init = 0) * ep *
                        maximum(A_abs; init = 0.0)
    n_r      = vec(sum(a_big; dims = 2)) .+ 1
    t_r(z)   = A_abs * abs.(z) .+ abs.(b)
    # the rounding level of each row also covers the rounding of its
    # unknowns, 10·eps·(|A|·sigma(z))_i (sigma_j: the size of z_j in its
    # largest row, max_i t_r(z)_i / |a_ij| over the entries above sqrt(eps)
    # of the largest of column j, 0 in no row), and the noise of a truncated
    # A, 30·eps·(noise·|z|)_i, as the floor fl_i of Step 2
    a_sig    = A_abs .> sqrt(ep) .* _cmax0(A_abs)'
    A_sig    = ifelse.(a_sig, A_abs, 1.0)
    sig(z)   = _cmax0(ifelse.(a_sig, t_r(z) ./ A_sig, 0.0))
    nz_r(z)  = noise === nothing ? 0.0 : 30 * ep .* (noise * abs.(z))
    e_r(z)   = 10 * ep .* (n_r .* t_r(z) .+ A_abs * sig(z)) .+ nz_r(z)
    f_j(z)   = (A_abs' * e_r(z)) ./ c_w
    tol_j(z) = max.(max.(tolerance .* (A_abs' * t_r(z)) ./ c_w, f_j(z)), xmin)
    # the bound tolerance of each component: tolerance times its size in its
    # smallest row, min_i t_r(z)_i / |a_ij| (0 in no row), at least the
    # rounding level of its rows, min_i e_r(z)_i / |a_ij|
    min_r(v) = (c -> isfinite(c) ? c : 0.0).(_cmin_inf(ifelse.(a_pos,
                                                               v ./ A_one,
                                                               Inf)))
    t_b(z)   = tol_b === nothing ?
               max.(tolerance .* min_r(t_r(z)), min_r(e_r(z))) :
               (tol_b isa Real ? fill(Float64(tol_b), n) : collect(tol_b))
    r_kkt(z, g) = maximum(v_kkt(z, g) ./ tol_j(z); init = 0.0) # ≤ 1: ok
    visited  = Set{String}()
    reason   = "iteration_limit"
    broke    = false
    k_rel    = 0
    n_pass   = 0
    for outer n_pass in 1:max(1, iteration_limit)
        # least-squares step on fs, up to the first blocking bound
        while any(fs)
            # refined once in the rows of A (_refine): the basis U mixes them
            zs     = copy(z)
            A_F    = A[:, fs]
            P_F    = _fn(:pinv, _pinv)(U' * A_F)
            zs[fs] = _refine(A_F, b .- A[:, .!fs] * z[.!fs],
                             r -> P_F * (U' * r))
            tb     = t_b(zs)
            lo     = fs .& (zs .< lb .- tb)
            hi     = fs .& (zs .> ub .+ tb)
            if !any(lo .| hi)
                # within tol_b of a bound: clipped; if the clip changes a row
                # of A·z by more than its rounding level, |a_ij|·|zs_j -
                # bound| > e_r(zs)_i, also fixed there, and the free set is
                # solved again
                d_z   = max.(max.(lb .- zs, zs .- ub), 0.0)
                out   = fs .& vec(any((A_abs .* d_z') .> e_r(zs); dims = 1))
                z[fs] = clamp.(zs[fs], lb[fs], ub[fs])
                any(out) || break
                fs[out]       .= false
                fixed_at[out] .= n_pass
                continue
            end
            t      = fill(Inf, n)
            t[lo]  = (lb[lo] .- z[lo]) ./ (zs[lo] .- z[lo])
            t[hi]  = (ub[hi] .- z[hi]) ./ (zs[hi] .- z[hi])
            t_min  = max(0.0, minimum(t))
            hit    = t .<= t_min + tolerance           # blocking bounds
            z[fs]  = clamp.(z[fs] .+ t_min .* (zs[fs] .- z[fs]), lb[fs],
                            ub[fs])
            z[hit .& lo]  = lb[hit .& lo]
            z[hit .& hi]  = ub[hit .& hi]
            fs[hit]       .= false
            fixed_at[hit] .= n_pass
        end
        # KKT conditions with the column-weighted gradient, else release the
        # largest violation above the rounding level
        g   = g_w(z)
        kkt = [(var[j] && !fs[j] && z[j] == lb[j]) ? -g[j] :
               (var[j] && !fs[j] && z[j] == ub[j]) ?  g[j] : -Inf
               for j in 1:n]
        f_z = f_j(z)
        if !any(kkt .> f_z)
            e_z = e_kkt(z, g)                          # full KKT check
            r_z = r_kkt(z, g)
            r_z <= 1 &&
                return (z = z, fixed = free .& .!fs, fixed_at = fixed_at,
                        status = "converged", kkt_error = e_z)
            reason = _sprintf("KKT error %.3e, %.3g times its componentwise " *
                              "tolerance", e_z, r_z)
            broke  = true
            break
        end
        k_rel           = argmax(ifelse.(kkt .> f_z, kkt, -Inf))
        fs[k_rel]       = true
        fixed_at[k_rel] = 0
        key             = join(vcat(string.(Int.(fs)),
                                    [string(reinterpret(UInt64,
                                                        fs[j] ? 0.0 : z[j]);
                                            base = 16) for j in 1:n]), ",")
        if key in visited
            reason          = "cycle"
            fs[k_rel]       = false                    # last feasible point
            fixed_at[k_rel] = n_pass
            r_kkt(z, g) <= 1 &&                        # accepted as above
                return (z = z, fixed = free .& .!fs, fixed_at = fixed_at,
                        status = "converged", kkt_error = e_kkt(z, g))
            broke           = true
            break
        end
        push!(visited, key)
    end
    if !broke
        fs[k_rel]       = false                        # last feasible point
        fixed_at[k_rel] = n_pass
    end
    e_z = e_kkt(z, g_w(z))

    # fallback: Clarabel bounded least squares on the movable components
    # (scipy's BVLS in pyclsp), in the column scale s_x, else the last
    # feasible point
    out = try
        iv          = findall(var)
        sx          = s_x === nothing ? nothing :
                      (s_x isa Real ? fill(Float64(s_x), n) :
                                      collect(Float64, s_x))[var]
        fb          = _fn(:bvls_fallback, _bvls_fallback)(
                          A[:, var], b .- A[:, .!var] * z[.!var], lb[var],
                          ub[var], tolerance, U; s_x = sx)
        z_s         = copy(z)
        z_s[var]    = clamp.(fb.x, lb[var], ub[var])
        g_s         = g_w(z_s)
        e_s         = e_kkt(z_s, g_s)
        r_s         = r_kkt(z_s, g_s)
        r_s > 1 &&
            error(_sprintf("KKT error %.3e, %.3g times its componentwise " *
                           "tolerance", e_s, r_s))
        fixed       = free .& .!var
        fixed[iv[fb.active .!= 0]] .= true
        fa          = copy(fixed_at)
        fa[fixed .& (fa .== 0)] .= n_pass + 1
        fa[.!fixed] .= 0
        (z = z_s, fixed = fixed, fixed_at = fa, status = "bvls fallback",
         kkt_error = e_s)
    catch e
        e isa InterruptException && rethrow()
        e isa ErrorException ? e.msg : sprint(showerror, e)
    end
    if !(out isa AbstractString)
        @warn "Bounded least-squares active set did not converge " *
              "($reason); using Clarabel BVLS"
        return out
    end
    @warn "Bounded least-squares active set did not converge ($reason; " *
          "Clarabel BVLS: $out); the last feasible estimate is kept"
    (z = z, fixed = free .& .!fs, fixed_at = fixed_at,
     status = "not converged: " * reason, kkt_error = e_z)
end

# bounded least squares by Clarabel, snapped to the bounds and re-solved on
# the free set; returns the estimate and its active mask. The program is
# solved in v = x / s_x (s_x: the scale of each column, from the solve
# max|b| / max|A·Z| divided by d; a uniform s_x ≥ 1 is replaced by 1) with
# the rows divided by f_r, so that Clarabel's absolute tolerances (1e-12)
# apply to an order-1 problem; a component within tolerance·max(s_x_j,
# |x_j|) of a bound, in its own size, is snapped to it. The program is passed
# to Clarabel as CVXR passes it in rclsp (pyclsp uses scipy's BVLS here):
# min ‖t‖₂² subject to t = (A·diag(s_x)/f_r)·v - b/f_r, the variables t
# before v, the lower bounds before the upper ones, and with CVXR's setting
# reduced_tol_infeas_abs = 5e-12; the residual ‖·‖² as a dense quadratic
# form in v (a rank-deficient P = 2·Aᵀ·A) was solved less accurately, and on
# a 10 × 10 table the fallback point missed the KKT tolerance
function _bvls_fallback(A::AbstractMatrix, b::AbstractVector,
                        lb::AbstractVector, ub::AbstractVector,
                        tolerance::Real, U = nothing; s_x = nothing)
    n   = size(A, 2)
    U   = U === nothing ? Matrix{Float64}(I, size(A, 1), size(A, 1)) : U
    s_x = s_x === nothing ? ones(n) : collect(Float64, s_x)
    s_x[.!isfinite.(s_x) .| (s_x .<= 0)] .= 1.0
    if n > 0 && all(abs.(s_x .- s_x[1]) .<= 1e-12 * s_x[1]) && s_x[1] >= 1
        s_x = ones(n)                                  # as before 3.0.0
    end
    As  = A .* s_x'                                    # A·diag(s_x)
    f_r = max(_norm2(b), _norm2(As))
    (!isfinite(f_r) || f_r <= 0 || (f_r >= 1 && all(s_x .== 1))) &&
        (f_r = 1.0)
    jm  = JuMP.Model(Clarabel.Optimizer)
    JuMP.set_silent(jm)
    for (k, v) in ("tol_gap_abs" => 1e-12, "tol_gap_rel" => 1e-12,
                   "tol_feas" => 1e-12, "max_iter" => 500,
                   "reduced_tol_infeas_abs" => 5e-12)
        JuMP.set_attribute(jm, k, v)
    end
    m_r = size(A, 1)
    JuMP.@variable(jm, t[1:m_r])                       # the residuals
    JuMP.@variable(jm, x[1:n])
    JuMP.@constraint(jm, t .== (As ./ f_r) * x .- b ./ f_r)
    for j in findall(isfinite, lb)
        JuMP.@constraint(jm, x[j] >= lb[j] / s_x[j])
    end
    for j in findall(isfinite, ub)
        JuMP.@constraint(jm, x[j] <= ub[j] / s_x[j])
    end
    JuMP.@objective(jm, Min, sum(t[i]^2 for i in 1:m_r; init = 0.0))
    JuMP.optimize!(jm)
    st = _status(jm)
    st in ("optimal", "optimal_inaccurate") || error("status $st")
    xv    = clamp.(s_x .* JuMP.value.(x), lb, ub)
    tol_x = tolerance .* max.(s_x, abs.(xv))
    at_lb = isfinite.(lb) .& (xv .- lb .<= tol_x)
    at_ub = isfinite.(ub) .& (ub .- xv .<= tol_x) .& .!at_lb
    xv[at_lb] = lb[at_lb]
    xv[at_ub] = ub[at_ub]
    F = .!(at_lb .| at_ub)                             # free set
    if any(F)                                          # exact free part
        x_r    = copy(xv)
        x_r[F] = _lstsq(U' * A[:, F], U' * (b .- A[:, .!F] * xv[.!F]))
        if all(isfinite, x_r) && all(x_r[F] .>= lb[F] .- tol_x[F]) &&
           all(x_r[F] .<= ub[F] .+ tol_x[F])
            xv = clamp.(x_r, lb, ub)
        end
    end
    (x = xv, active = [isfinite(lb[j]) && xv[j] == lb[j] ? -1 :
                       isfinite(ub[j]) && xv[j] == ub[j] ?  1 : 0
                       for j in 1:n])
end

################################################################################
# Step 2: the convex program and the α = 1 polish
################################################################################
# JuMP termination statuses under the names of CVXPY
function _status(jm)
    t = JuMP.termination_status(jm)
    t == JuMP.MOI.OPTIMAL           && return "optimal"
    t == JuMP.MOI.ALMOST_OPTIMAL    && return "optimal_inaccurate"
    t == JuMP.MOI.LOCALLY_SOLVED    && return "optimal"
    t == JuMP.MOI.INFEASIBLE        && return "infeasible"
    t == JuMP.MOI.DUAL_INFEASIBLE   && return "unbounded"
    t == JuMP.MOI.ALMOST_INFEASIBLE && return "infeasible_inaccurate"
    t in (JuMP.MOI.ITERATION_LIMIT, JuMP.MOI.TIME_LIMIT) &&
        return "user_limit"
    lowercase(string(t))
end

const _SOLVERS = Dict{String, Any}("OSQP"     => OSQP.Optimizer,
                                   "CLARABEL" => Clarabel.Optimizer)

# min f(u - u0) subject to A_k·u = w*, lb ≤ u ≤ ub, solved with `solver`
# (and its options `args`) in the correction y = (u - u_hat) / s_d (u =
# u_hat + s_d·y): A is A_k with each row divided by its terms (A_k·y = 0),
# d_0 = (u_hat - u0) / s_d, the bounds lb[i_lb], ub[i_ub] (those that a
# minimizer can reach, in units of u) are multiplied by s_d / v_j, and for
# 0 < α < 1 the objective is divided by the sum of its weights,
# 1 - α + α·s_d (of order 1, also for s_d = 1e9 or 1e-9); returns
# (status, value = y)
function _step2_solve(A::AbstractMatrix, d_0::AbstractVector,
                      u_hat::AbstractVector, s_d::Real, lb::AbstractVector,
                      ub::AbstractVector, i_lb::AbstractVector,
                      i_ub::AbstractVector, v::AbstractVector, alpha::Real,
                      solver::AbstractString, args = Dict{String, Any}())
    haskey(_SOLVERS, solver) ||
        error("The solver $solver is not installed (OSQP or CLARABEL).")
    n  = size(A, 2)
    jm = JuMP.Model(_SOLVERS[solver])
    JuMP.set_silent(jm)
    for (k, val) in args
        JuMP.set_attribute(jm, string(k), val)
    end
    JuMP.@variable(jm, y[1:n])
    d = [y[j] + d_0[j] for j in 1:n]                   # (u - u0) / s_d
    if alpha < 1                                       # |d| ≤ t (Lasso, EN)
        JuMP.@variable(jm, t[1:n])
        JuMP.@constraint(jm, [j = 1:n], t[j] >= d[j])
        JuMP.@constraint(jm, [j = 1:n], t[j] >= -d[j])
    end
    if alpha > 0                                       # ‖q‖₂², q = d (as
        JuMP.@variable(jm, q[1:n])                     # CVXR and CVXPY
        JuMP.@constraint(jm, [j = 1:n], q[j] == d[j])  # pass it)
    end
    if alpha == 0                                      # Lasso
        JuMP.@objective(jm, Min, sum(t))
    elseif alpha == 1                                  # Ridge
        JuMP.@objective(jm, Min, sum(q[j]^2 for j in 1:n))
    else                                               # Elastic Net
        JuMP.@objective(jm, Min, ((1 - alpha) * sum(t) +
                                  alpha * s_d * sum(q[j]^2 for j in 1:n)) /
                                 (1 - alpha + alpha * s_d))
    end
    JuMP.@constraint(jm, A * y .== 0)
    for i in i_lb
        JuMP.@constraint(jm, (s_d / v[i]) * y[i] >= (lb[i] - u_hat[i]) / v[i])
    end
    for i in i_ub
        JuMP.@constraint(jm, (s_d / v[i]) * y[i] <= (ub[i] - u_hat[i]) / v[i])
    end
    JuMP.optimize!(jm)
    st = _status(jm)
    # (OSQP.jl reports no primal status for an inaccurate solution, which it
    # still returns, as OSQP does to CVXR and CVXPY)
    (status = st,
     value  = JuMP.has_values(jm) ? JuMP.value.(y) :
              st == "optimal_inaccurate" ?
              JuMP.MOI.get.(jm, JuMP.MOI.VariablePrimal(), y) : nothing)
end

# Polish a Step 2 solution u (α = 1) on its active set. The components
# within `tol_set` (then sqrt(`tol_set`·`tolerance`), then `tolerance`) of
# a finite bound are fixed at it, and u0 is projected onto A·u = w on the
# free set. The result is kept if its bound violation and the KKT sign
# violation are ≤ `tolerance`, ‖A·u - w‖₂ ≤ `tol_eq` (`tolerance` if
# nothing; the solve passes Inf), every row satisfies |A·u - w|_i ≤
# `tol_row`·(|A|·|u| + |w|)_i + `floor_row` (a scalar, one value per row or
# a function of u; with tol_row = 0 and floor_row = 0 the rows are not
# checked) and its objective ‖u - u0‖₂² exceeds that of u by at most
# `tol_f`. A candidate that fails the check of the rows has the components
# it fixed in its unmet rows (not those with lb = ub, nor those whose
# entries there are rounding noise, ≤ n·eps·max|A|, n = max(size(A)))
# released and is projected again; then the components that cross a bound
# by more than `tolerance` are fixed again and those whose multipliers have
# the wrong sign are released, until an active set repeats (at most 21 sets
# of each detection). A candidate reached by a release is kept only if it
# meets the rows and the sign conditions at the rounding level (each row
# within 10·n·eps of its terms plus `floor_row`; each multiplier within
# 100·n·eps of its own terms plus the largest ones, its coefficients at the
# rounding noise ignored). If none is kept, of the first candidates (of the
# three thresholds) that failed only the rows, the one with the smallest
# largest ratio of a row's error to its tolerance is returned, not as
# polished, if that ratio is smaller than for u. `tolerance` and `tol_set`
# are scalars or one value per component
function _polish(A, U, w, u0, u, lb, ub, tolerance, tol_set,
                 tol_eq = nothing, tol_f = 0.0, tol_row = 0.0,
                 floor_row = 0.0)
    tol_eq  = tol_eq === nothing ? tolerance : tol_eq  # of ‖A·u - w‖₂
    u_s     = collect(Float64, vec(u))
    u0      = collect(Float64, vec(u0))
    w       = collect(Float64, vec(w))
    n       = length(u_s)
    ep      = eps(Float64)
    f_max   = sum(abs2, u_s .- u0) + tol_f             # not worse than u
    # relative rounding level of a candidate after a release: of its
    # multipliers (e_m) and of its rows (e_c)
    e_m     = 100 * maximum(size(A)) * ep
    e_c     = 10  * maximum(size(A)) * ep
    A_abs   = abs.(A)
    # entries of A_k at the rounding noise, which do not tie a component to
    # a row
    a_tiny  = maximum(size(A)) * ep * maximum(A_abs; init = 0.0)
    fl_row  = floor_row isa Function ? floor_row : (v -> floor_row)
    chk_row = tol_row > 0 || floor_row isa Function || any(floor_row .> 0)
    r_rows(v, c) = chk_row ?
        abs.(A * v .- w) ./ max.(c .* (A_abs * abs.(v) .+ abs.(w)) .+
                                 fl_row(v), floatmin(Float64)) :
        zeros(length(w))
    u_min   = nothing                                  # rows unmet
    r_min   = Inf
    B       = U' * A                                   # A in the U_k basis
    tv(x)   = x isa Real ? fill(Float64(x), n) : collect(Float64, x)
    # the middle threshold separates e.g. a cell of 0 that SCS left at
    # 2·tolerance from a cell of 51 within tol_set (= 108) of the bound 0
    for tol_s in (tv(tol_set), sqrt.(tv(tol_set) .* tv(tolerance)),
                  tv(tolerance))
        at_lb = isfinite.(lb) .& (u_s .- lb .<= tol_s)
        at_ub = isfinite.(ub) .& (ub .- u_s .<= tol_s) .& .!at_lb
        seen  = Set{String}()                          # active sets tried
        while length(seen) <= min(2 * n, 20)           # ≤ 21 sets
            key = join(vcat(Int.(at_lb), Int.(at_ub)))
            key in seen && break
            push!(seen, key)
            rel_c = length(seen) > 1                   # after a release
            # projection on fs; a near-null direction of B[:, fs] can move
            # u_F far along it, so the objective is checked as well
            fs     = .!(at_lb .| at_ub)                # free set
            Iset   = .!fs .& (lb .< ub)                # sign conditions
            u_p    = [at_lb[j] ? lb[j] : at_ub[j] ? ub[j] : u_s[j]
                      for j in 1:n]
            B_F    = B[:, fs]
            sv     = _svd(B_F)                         # fs may be empty
            k_F    = sv.S .> maximum(size(B_F)) * ep *
                             maximum(sv.S; init = 0.0) # cutoff of _pinv
            U_F    = sv.U[:, k_F]
            V_F    = sv.V[:, k_F]
            P_inv  = (V_F ./ sv.S[k_F]') * U_F'
            u_p[fs] = u0[fs] .+ P_inv * (U' * (w .- A[:, .!fs] * u_p[.!fs]) .-
                                         B_F * u0[fs])
            lo     = fs .& (u_p .< lb .- tv(tolerance)) # bound violated
            hi     = fs .& (u_p .> ub .+ tv(tolerance)) .& .!lo
            if rel_c && any(lo .| hi)                  # fixed again
                at_lb = at_lb .| lo
                at_ub = at_ub .| hi
                continue
            end
            u_c    = clamp.(u_p, lb, ub)               # verify the clipped
            (any(lo .| hi) || sum(abs2, u_c .- u0) > f_max) && break
            e_ok   = _norm2(A * u_c .- w) <= tol_eq
            # bound multipliers mu = h - G·t ≥ 0 (t: free equality
            # multipliers) within `tolerance`, after a release within the
            # rounding level of their terms |u - u0| + |B|'·|y|
            y      = P_inv' * (u_p[fs] .- u0[fs])      # u_F - u0_F = P'·y
            N      = _null_space(Matrix(U_F'))         # B_F'·N = 0
            s      = [at_lb[j] ? 1.0 : -1.0 for j in 1:n][Iset]
            h      = s .* (u_p .- u0 .- B' * y)[Iset]
            G      = s .* (B[:, Iset]' * N)
            if rel_c                                   # rounding noise of G
                G = ifelse.(abs.(G) .<= e_m .* (abs.(B[:, Iset]') * abs.(N)),
                            0.0, G)
            end
            t_lp   = zeros(size(N, 2))
            d      = (abs.(u_p .- u0) .+ abs.(B') * abs.(y))[Iset]
            d      = rel_c ? e_m .* (d .+ maximum(d; init = 0.0)) :
                             tv(tolerance)[Iset]
            # min max(-mu / d); a first candidate first unscaled (the
            # tolerances of HiGHS are absolute: either can find a t)
            for c_d in (rel_c ? (d,) : (ones(count(Iset)), d))
                (any(Iset) && size(N, 2) > 0 &&
                 any(h .- G * t_lp .< -d)) || break
                t_lp = _polish_lp(G ./ c_d, h ./ c_d, t_lp)
            end
            mu     = h .- G * t_lp
            !rel_c && any(mu .< -d) && break           # wrong signs
            # rows within tol_row (first candidate) or the rounding level
            r_i    = r_rows(u_c, rel_c ? e_c : tol_row)
            r_mx   = maximum(r_i; init = 0.0)
            e_ok && r_mx <= 1 && all(mu .>= -d) &&
                return (u = u_c, polished = true)
            if !rel_c && e_ok && r_mx < r_min
                u_min = u_c
                r_min = r_mx
            end
            # a component fixed here, not by lb = ub, that an unmet row needs
            # (e.g. a small cell at 0 next to large ones) is released, after
            # a release also one with a wrong sign
            rel    = vec(any(A_abs[r_i .> 1, :] .> a_tiny; dims = 1))
            rel[Iset] .= rel[Iset] .| (mu .< -d)
            rel    = rel .& Iset
            any(rel) || break
            at_lb  = at_lb .& .!rel
            at_ub  = at_ub .& .!rel
        end
    end
    # no first candidate meets every row: the one closest to them, if it is
    # closer than u (a rejected polish can still beat a noisy u), not as
    # polished
    if u_min !== nothing && r_min < maximum(r_rows(u_s, tol_row); init = 0.0)
        return (u = u_min, polished = false)
    end
    (u = collect(Float64, vec(u)), polished = false)
end

# min max(-mu): min s subject to G·t - s ≤ h, s ≥ 0 (HiGHS)
function _polish_lp(G::AbstractMatrix, h::AbstractVector, t0::AbstractVector)
    try
        jm = JuMP.Model(HiGHS.Optimizer)
        JuMP.set_silent(jm)
        JuMP.@variable(jm, t[1:size(G, 2)])
        JuMP.@variable(jm, s >= 0)
        JuMP.@constraint(jm, G * t .- s .<= h)
        JuMP.@objective(jm, Min, s)
        JuMP.optimize!(jm)
        _status(jm) == "optimal" ? JuMP.value.(t) : t0
    catch e
        e isa InterruptException && rethrow()
        t0
    end
end
# an extra line to even the total number
