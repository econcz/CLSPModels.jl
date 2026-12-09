################################################################################
# Exact polish of a Step 2 point for 0 ≤ α ≤ 1 (α = 0: a linear program)
################################################################################
# Step 2 minimizes f(u) = (1 - α)·‖u - u0‖₁ + α·‖u - u0‖₂² subject to
# B·u = w (B = A_k, w = w*) and lb ≤ u ≤ ub. With d = u - u0, a multiplier
# λ and ξ_j in the subdifferential of |d_j|, its KKT conditions read
#
#     2·α·d_j + (1 - α)·ξ_j + (B'·λ)_j = μ_j,
#
# μ_j = 0 for a free u_j, μ_j ≥ 0 at a lower and ≤ 0 at an upper bound. An
# interior-point solver meets them relative to its largest terms, so a small
# u_j next to large ones can be far from its optimum while f is within the
# solver's tolerance. _polish_en solves them by an active-set method from the
# solver's point, with every tolerance in the terms of its own row, cell or
# condition, none in the scale of the largest ones. (c1 and a below are the
# weights 1 - α and α.)
################################################################################
# rounding level of each row of B·u = w at u, 10·eps·(n_i + 1)·(|B|·|u| +
# |w|)_i + `floor_row` (n_i: the entries of row i above the noise;
# `floor_row` a scalar, one value per row or a function of u)
function _row_tol(B_abs, w, u, nnz, floor_row)
    fl = floor_row isa Function ? floor_row(u) : floor_row
    10 * eps(Float64) .* (nnz .+ 1) .* (B_abs * abs.(u) .+ abs.(w)) .+ fl
end

# largest ratio of the error of a row of A·u = w to its rounding level (see
# _row_tol; ≤ 1: every row met in its own terms)
function _row_ratio(A, w, u, floor_row = 0.0)
    A_abs = abs.(A)
    u     = collect(Float64, vec(u))
    w     = collect(Float64, vec(w))
    nnz   = vec(sum(A_abs .> maximum(size(A); init = 0) * eps(Float64) *
                              maximum(A_abs; init = 0.0); dims = 2))
    maximum(abs.(A * u .- w) ./
            max.(_row_tol(A_abs, w, u, nnz, floor_row), floatmin(Float64));
            init = 0.0)
end

# fixed (lb = ub), lower, upper, kink (d_j = 0) and free sets of u, a u_j
# within t_b of a bound (the nearer one) or t_k of u0_j counting as on it (a
# comparison with NaN is false, as in NumPy)
function _sets(u, u0, lb, ub, t_b, t_k)
    fix   = lb .>= ub
    # the nearer bound: a cell at its upper bound 7 (lb = 0) within t_j of
    # both was taken at 0, whose sign condition then failed
    at_lb = .!fix .& isfinite.(lb) .& (u .- lb .<= t_b) .& (u .- lb .<= ub .- u)
    at_ub = .!fix .& isfinite.(ub) .& (ub .- u .<= t_b) .& .!at_lb
    kink  = .!(fix .| at_lb .| at_ub) .& (abs.(u .- u0) .<= t_k)
    free  = .!(fix .| at_lb .| at_ub .| kink)
    (fix = fix, at_lb = at_lb, at_ub = at_ub, kink = kink, free = free)
end

# violation of each KKT condition in absolute (gradient) units, for v =
# B'·λ; at a bound within t_j of the anchor, ξ_j is free in [-1, 1] and the
# most favorable value is taken
function _viol_abs(v, d, alpha, sets, s, t_j)
    c1   = 1 - alpha
    a    = alpha
    e    = zeros(length(d))
    e[sets.free]  = abs.(c1 .* s .+ 2a .* d .+ v)[sets.free]
    e[sets.kink]  = max.(abs.(v .+ 2a .* d) .- c1, 0.0)[sets.kink]
    xi_l = ifelse.(d .< -t_j, -1.0, 1.0)
    xi_h = ifelse.(d .> t_j, 1.0, -1.0)
    e[sets.at_lb] = max.(-(2a .* d .+ c1 .* xi_l .+ v), 0.0)[sets.at_lb]
    e[sets.at_ub] = max.(2a .* d .+ c1 .* xi_h .+ v, 0.0)[sets.at_ub]
    e
end

# shift λ by N·t (N spans the null space of B_F', which leaves the free
# conditions unchanged) to minimize the sum of the violations of the kink
# and bound conditions. The large part of t is removed first by least
# squares on the centers of the conditions, so that HiGHS works on O(1)
# quantities, and the conditions that HiGHS leaves active (within its
# tolerance of 1e-10) are then met by least squares to the rounding level.
# Returns N·t or nothing
function _lp_abs(B, N, v, d, alpha, sets, t_j)
    kink  = sets.kink
    at_lb = sets.at_lb
    at_ub = sets.at_ub
    c1    = 1 - alpha
    a     = alpha
    G     = B' * N                                     # B'·N
    h     = v .+ 2a .* d
    xi_l  = ifelse.(d .< -t_j, -1.0, 1.0)
    xi_h  = ifelse.(d .> t_j, 1.0, -1.0)
    nf    = kink .| at_lb .| at_ub
    any(nf) || return nothing
    # centers: 0 for a kink, a multiplier of ±(1 - α) at a bound
    tgt   = ifelse.(kink, 0.0, ifelse.(at_lb, c1 .- c1 .* xi_l,
                                       -c1 .- c1 .* xi_h))
    t0    = _lstsq(G[nf, :], tgt[nf] .- h[nf])
    r     = h .+ G * t0
    Gm    = vcat(G[kink, :], -G[kink, :], -G[at_lb, :], G[at_ub, :])
    rhs   = vcat((c1 .- r)[kink], (c1 .+ r)[kink], (r .+ c1 .* xi_l)[at_lb],
                 -(r .+ c1 .* xi_h)[at_ub])
    # the sum of the violations, not their largest (a minimax λ shares an
    # unavoidable violation with conditions that could be met, and the
    # release then cycled); min sum(z) s.t. Gm·t - z ≤ rhs, z ≥ 0, solved by
    # HiGHS (dual simplex) as by scipy.optimize.linprog(method="highs")
    k     = length(rhs)
    n_t   = size(N, 2)
    t     = try
        jm = JuMP.Model(HiGHS.Optimizer)
        JuMP.set_silent(jm)
        for (key, val) in ("presolve" => "on", "simplex_strategy" => 1,
                           "primal_feasibility_tolerance" => 1e-10,
                           "dual_feasibility_tolerance" => 1e-10)
            JuMP.set_attribute(jm, key, val)
        end
        JuMP.@variable(jm, tt[1:n_t])
        JuMP.@variable(jm, zz[1:k] >= 0)
        JuMP.@constraint(jm, Gm * tt .- zz .<= rhs)
        JuMP.@objective(jm, Min, sum(zz))
        JuMP.optimize!(jm)
        JuMP.termination_status(jm) == JuMP.MOI.OPTIMAL ?
            JuMP.value.(tt) : nothing
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    t === nothing && return N * t0
    vio(t) = max.(Gm * t .- rhs, 0.0)
    # the conditions at their limit (within the tolerance of HiGHS)
    act   = abs.(Gm * t .- rhs) .<=
            1e-9 .* (abs.(Gm) * abs.(t) .+ abs.(rhs) .+ c1)
    if any(act)
        t_r = t .+ _lstsq(Gm[act, :], rhs[act] .- Gm[act, :] * t)
        sum(vio(t_r)) <= sum(vio(t)) && (t = t_r)
    end
    N * (t0 .+ t)
end

# largest step tau ≤ lim along p (on the free set) before a free u_j reaches
# a bound or its kink; the blocking index (0 if none) and its kind (the
# first index, then a bound before the kink). A component |p_j| ≤ thr_j
# (rounding level of the step) does not block
function _ratio_test(u, p, u0, lb, ub, s, free, lim, thr)
    idx = findall(free)
    u_f = u[idx]
    l_f = lb[idx]
    h_f = ub[idx]
    ok  = (p .!= 0) .& (abs.(p) .> thr[idx])           # (NaN: false)
    t_l = ifelse.(ok .& (p .< 0) .& isfinite.(l_f), (l_f .- u_f) ./ p, Inf)
    t_h = ifelse.(ok .& (p .> 0) .& isfinite.(h_f), (h_f .- u_f) ./ p, Inf)
    t_k = ifelse.(ok .& (s[idx] .* p .< 0), (u0[idx] .- u_f) ./ p, Inf)
    T_s = max.(vec(permutedims(hcat(t_l, t_h, t_k))), 0.0) # (l, h, k) each
    (isempty(T_s) || !(minimum(T_s) < lim)) &&
        return (tau = Float64(lim), j = 0, kind = "")
    i   = argmin(T_s)
    (tau = T_s[i], j = idx[(i - 1) ÷ 3 + 1],
     kind = ("lb", "ub", "kink")[(i - 1) % 3 + 1])
end

# exact Step 2 point for 0 ≤ α ≤ 1 by a primal active-set method from the
# verified solver point u.
#
# Each cell is fixed (on a bound or its kink) or free. On the free set F
# with the signs s of d_F, the equality problem min α·‖d_F‖₂² +
# (1 - α)·s_F'·d_F s.t. B·u = w is solved for the correction of u: its rows
# by B_F⁺ (singular values of B_F below 10·max(size(B))·eps·‖B‖₂, the noise
# of a truncated SVD, dropped), its null-space part from d_F and N·N'·s_F
# (N: null space of B_F) separately, so that the large (1 - α)/(2·α)·s_F of
# a small α does not cancel against u0, then two passes of refinement of the
# rows and of the free conditions, each residual exact to its own terms. A
# step that would change a sign or cross a bound stops there and fixes that
# cell; at a full step, cells that end on (or by noise across) their kink
# or a bound are fixed there, and then the most violated kink or bound
# condition is released, one at a time. Rows that the free set cannot meet
# release one fixed cell in them. For α = 0 (a linear program), a
# minimum-norm step restores the rows, f decreases along -N·N'·s_F until a
# cell blocks, and a released cell moves by a simplex-like step. A repeated
# active set switches the release to Bland's rule.
#
# Every tolerance is componentwise: a row is met within 10·eps·(n_i + 1) of
# its own terms (n_i: its entries) plus `floor_row`; a cell is on a bound or
# its kink within t_j, the rounding level of its own value and anchor plus
# the largest move that keeps each of its rows within its tolerance; a step
# below the rounding level of the cell (t_j, or B_F⁺ applied to the
# tolerances of the rows) does not block; a KKT condition holds within the
# rounding level of its own terms and of λ (as propagated from the free
# conditions), plus 2·α times that of its cell.
#
# Arguments: A, A_k (m × n); w, u, u0, lb, ub, w*, the verified solver
# point, the anchor and the bounds (units of u; -Inf/Inf if unbounded); α;
# floor_row, the absolute floor of the tolerance of each row, a scalar, one
# value per row or a function of u that returns them; it_max, the limit of
# the iterations (4·n + 20 if nothing).
#
# Returns (u = <the polished point>, reason = nothing) or (u = nothing,
# reason = <"cycle", "limit", "overfixed", "free unmet", "locked",
# "unbounded" or "rows">).
function _polish_en(A, w, u, u0, lb, ub, alpha, floor_row = 0.0,
                    it_max = nothing)
    ep     = eps(Float64)
    B      = Matrix{Float64}(A)
    B_abs  = abs.(B)
    w      = collect(Float64, vec(w))
    u0     = collect(Float64, vec(u0))
    u      = collect(Float64, vec(u))
    lb     = collect(Float64, lb)
    ub     = collect(Float64, ub)
    n      = length(u)
    m      = length(w)
    c1     = 1 - alpha
    a      = Float64(alpha)
    it_max = it_max === nothing ? 4 * n + 20 : it_max
    # entries above the rounding noise of a truncated SVD (as in _polish)
    a_tiny = maximum(size(B); init = 0) * ep * maximum(B_abs; init = 0.0)
    big    = B_abs .> a_tiny
    nnz_r  = vec(sum(big; dims = 2))
    nnz_c  = vec(sum(big; dims = 1))
    B_inv  = zeros(size(B))
    B_inv[big] = 1 ./ B_abs[big]
    e_row(v) = _row_tol(B_abs, w, v, nnz_r, floor_row)
    own(v)   = 4 * ep .* (abs.(v) .+ abs.(u0))
    function t_cell(v)
        # rounding level of each cell at v on a bound (of its value) and on
        # its kink (also of its anchor), plus the largest move that keeps
        # each of its rows within its tolerance
        rho = m > 0 ? vec(minimum(ifelse.(big, e_row(v) .* B_inv, Inf);
                                  dims = 1)) : fill(Inf, n)
        rho = ifelse.(isfinite.(rho), rho, 0.0)
        (4 * ep .* abs.(v) .+ rho, own(v) .+ rho)
    end
    s_cut  = 10 * maximum(size(B); init = 0) * ep *
             (length(B) > 0 ? svdvals(B)[1] : 0.0)
    t_c    = t_cell(u)
    st     = _sets(u, u0, lb, ub, t_c[1], t_c[2])
    fix, at_lb, at_ub, kink, free = st.fix, st.at_lb, st.at_ub, st.kink,
                                    st.free
    sets() = (fix = fix, at_lb = at_lb, at_ub = at_ub, kink = kink,
              free = free)
    function move!(j, kind, r)
        # fix the free cell j on its constraint (lb, ub or kink); a kink
        # within r of a bound goes on the bound, whose condition at d_j = 0
        # admits any ξ_j in [-1, 1]
        free[j] = false
        if kind == "kink" && abs(u0[j] - lb[j]) <= r
            kind = "lb"
        elseif kind == "kink" && abs(ub[j] - u0[j]) <= r
            kind = "ub"
        end
        if kind == "lb"
            at_lb[j] = true
            u[j]     = lb[j]
        elseif kind == "ub"
            at_ub[j] = true
            u[j]     = ub[j]
        else
            kink[j]  = true
            u[j]     = u0[j]
        end
    end
    s      = sign.(u .- u0)
    u      = ifelse.(fix .| at_lb, lb, ifelse.(at_ub, ub, ifelse.(kink, u0, u)))
    seen   = Set{String}()
    bland  = false                                     # anti-cycling rule
    need   = falses(n)                                 # released for rows
    for _ in 1:it_max
        res   = w .- B * u
        rows  = all(abs.(res) .<= e_row(u))            # rows met at u
        key   = join(Int.(vcat(free, at_lb, at_ub))) * " " *
                join(string.(s[free]), ",") * " " * string(rows)
        if key in seen
            # a degenerate vertex: the smallest violated index is released
            # from now on (Bland)
            bland && return (u = nothing, reason = "cycle")
            bland = true
            empty!(seen)
        end
        push!(seen, key)
        B_F   = B[:, free]
        n_F   = size(B_F, 2)
        sv    = _svd(B_F)
        # A_k (a truncated SVD) carries noise of eps·‖A_k‖ in each entry
        k_F   = sv.S .> max(maximum(size(B_F)) * ep *
                            maximum(sv.S; init = 0.0), s_cut)
        U_k   = sv.U[:, k_F]
        V_k   = sv.V[:, k_F]
        P     = (V_k ./ sv.S[k_F]') * U_k'             # B_F⁺
        P_abs = abs.(P)
        V_abs = abs.(V_k)
        # terms summed in V_k'·x (nonzeros of each column) and in V_k·y
        n_V   = vec(count(!=(0), V_k; dims = 1)) .+ size(V_k, 2)
        function null(x, ex)
            # N·N'·x = x - V_k·V_k'·x with its entries at the rounding level
            # of their terms (ex: that of x) set to 0, as 1/(2·α) times such
            # noise is not a step
            ex  = ex isa Real ? fill(Float64(ex), length(x)) : ex
            q   = x .- V_k * (V_k' * x)
            rnd = ex .+ V_abs * (V_abs' * ex) .+ 2 * ep .*
                  (abs.(x) .+ V_abs * (n_V .* (V_abs' * abs.(x))))
            ifelse.(abs.(q) .> rnd, q, 0.0)
        end
        s_f   = s[free]
        d_F   = u[free] .- u0[free]
        lim   = 1.0
        # the rows: a minimum-norm step, refined twice (each residual is
        # exact to its own terms, while B_F⁺ mixes a row of 9 with rows of
        # 7.6e8)
        p     = P * res
        for _ in 1:2
            u_r       = copy(u)
            u_r[free] = u_r[free] .+ p
            p         = p .+ P * (w .- B * u_r)
        end
        # rows that the free set cannot meet in their own terms (without the
        # null-space part): one cell fixed in them is released
        u_n       = copy(u)
        u_n[free] = u_n[free] .+ p
        r_n       = w .- B * u_n
        bad       = abs.(r_n) .> e_row(u_n)
        if any(bad)
            # their residual that the free set cannot remove (on the null
            # space of B_F') and the rows that share it
            q_r = r_n .- U_k * (U_k' * r_n)
            inv = bad .| (abs.(q_r) .>= 1e-3 * maximum(abs.(q_r[bad])))
            # the cell whose move reduces it most and is allowed: a kink in
            # either direction, a bound only inwards
            g_r = B[inv, :]' * q_r[inv]
            ok  = (vec(sum(big[inv, :]; dims = 1)) .> 0) .&
                  (kink .| (at_lb .& (g_r .> 0)) .| (at_ub .& (g_r .< 0)))
            any(ok) || return (u = nothing, reason = "overfixed")
            j   = argmax(ifelse.(ok, abs.(g_r), -1.0))
            if kink[j]
                s[j]     = sign(g_r[j])
                kink[j]  = false
            elseif at_lb[j]
                s[j]     = sign(lb[j] - u0[j]) == 0 ? 1.0 : sign(lb[j] - u0[j])
                at_lb[j] = false
            else
                s[j]     = sign(ub[j] - u0[j]) == 0 ? -1.0 :
                           sign(ub[j] - u0[j])
                at_ub[j] = false
            end
            free[j] = true
            need[j] = true
            continue
        end
        if a > 0
            # the null-space part: from d_F, and from s_F times its weight;
            # then two passes of refinement of the rows and of the free
            # conditions (by their residual after the fit of λ)
            p = p .- (d_F .- V_k * (V_k' * d_F)) .- c1 / (2a) .* null(s_f, 0.0)
            for _ in 1:(n_F > 0 ? 2 : 0)
                u_r       = copy(u)
                u_r[free] = u_r[free] .+ p
                d_r       = u_r[free] .- u0[free]
                g         = 2a .* d_r .+ c1 .* s_f
                lam       = -(P' * g)
                lam       = lam .- P' * (g .+ B_F' * lam)
                r_d       = g .+ B_F' * lam
                ex        = 4 * ep .* (nnz_c[free] .+ 2) .*
                            (c1 .+ 2a .* abs.(d_r) .+
                             B_abs[:, free]' * abs.(lam))
                p         = p .+ P * (w .- B * u_r) .- null(r_d, ex) ./ (2a)
            end
        elseif rows
            # (α = 0) from a point that meets the rows: descend along
            # -N·N'·s_F, which keeps them
            p   = -null(s_f, 0.0)
            lim = Inf
        end
        t_c = t_cell(u)
        t_u = t_c[2]
        # rounding level of a step on a free cell: t_j, or B_F⁺ applied to
        # the tolerances of the rows (a direction: its noise is set to 0)
        acc       = copy(t_u)
        acc[free] = max.(acc[free], own(u)[free] .+ P_abs * e_row(u))
        if any(isnan.(p) .| (p .!= 0))
            thr  = isfinite(lim) ? acc : zeros(n)
            r_t  = _ratio_test(u, p, u0, lb, ub, s, free, lim, thr)
            isfinite(r_t.tau) || return (u = nothing, reason = "unbounded")
            u_t       = copy(u)
            u_t[free] = u[free] .+ r_t.tau .* p
            u[free]   = clamp.(u_t[free], lb[free], ub[free])
            if r_t.j > 0
                move!(r_t.j, r_t.kind, t_u[r_t.j])
                continue
            end
            # a full step: free cells on (or by noise across) a bound or
            # their kink are fixed there, and the rows are met again; a cell
            # released for the rows only if across
            t_c  = t_cell(u)
            t_u  = t_c[2]
            t_b  = ifelse.(need, 0.0, t_c[1])
            t_k  = ifelse.(need, 0.0, t_u)
            l_lb = free .& isfinite.(lb) .& (u_t .- lb .<= t_b)
            l_ub = free .& isfinite.(ub) .& (ub .- u_t .<= t_b) .& .!l_lb
            l_k  = free .& .!(l_lb .| l_ub) .& (s .* (u_t .- u0) .<= t_k)
            if any(l_lb .| l_ub .| l_k)
                for j in findall(l_lb .| l_ub .| l_k)
                    move!(j, l_lb[j] ? "lb" : l_ub[j] ? "ub" : "kink", t_u[j])
                end
                continue
            end
            a == 0 && continue                         # descend further
            acc       = copy(t_u)
            acc[free] = max.(acc[free], own(u)[free] .+ P_abs * e_row(u))
        end
        # multipliers of the free conditions (consistent at a full step)
        d     = u .- u0
        g_F   = 2a .* d[free] .+ c1 .* s[free]
        lam   = n_F > 0 ? -(P' * g_F) : zeros(m)
        for _ in 1:2                                   # refinement
            n_F > 0 && (lam = lam .- P' * (g_F .+ B_F' * lam))
        end
        # rounding level of each condition: of its own terms, of λ (B_F⁺'
        # applied to that of the free conditions) and 2·α·acc_j
        T_F   = (nnz_c[free] .+ 2) .* (c1 .+ 2a .* abs.(d[free]) .+
                                       B_abs[:, free]' * abs.(lam))
        # ≥ the smallest float (α = 1: 0/0 for a cell in no row, at u0)
        allow(l) = max.(4 * ep .* ((nnz_c .+ 2) .*
                                   (c1 .+ 2a .* abs.(d) .+ B_abs' * abs.(l)) .+
                                   B_abs' * (P_abs' * T_F)) .+ 2a .* acc,
                        floatmin(Float64))
        v     = B' * lam
        e     = _viol_abs(v, d, alpha, sets(), s, t_u) ./ allow(lam)
        if maximum(e[.!free]; init = 0.0) > 1 && m > 0
            # λ is not unique: the null space of B_F' (with the cutoff of
            # B_F⁺)
            k_U = size(U_k, 2)
            N   = if n_F > 0 && k_U > 0
                      (qr(U_k).Q * Matrix{Float64}(I, m, m))[:, (k_U + 1):m]
                  else
                      Matrix{Float64}(I, m, m)
                  end
            if size(N, 2) > 0
                dl = _lp_abs(B, N, v, d, alpha, sets(), t_u)
                if dl !== nothing
                    # the free conditions refitted
                    l2 = lam .+ dl
                    n_F > 0 && (l2 = l2 .- P' * (g_F .+ B_F' * l2))
                    v2 = B' * l2
                    e2 = _viol_abs(v2, d, alpha, sets(), s, t_u) ./ allow(l2)
                    # by the sum (as the LP); the free conditions must stay
                    # met
                    if sum(e2) < sum(e) &&
                       maximum(e2[free]; init = 0.0) <=
                       max(1, maximum(e[free]; init = 0.0))
                        v = v2
                        e = e2
                    end
                end
            end
        end
        if maximum(e; init = 0.0) <= 1 && !any(isnan, e)
            any(abs.(w .- B * u) .> e_row(u)) &&
                return (u = nothing, reason = "rows")
            return (u = u, reason = nothing)
        end
        # release the most violated kink or bound condition
        e_nf  = ifelse.(kink .| at_lb .| at_ub, e, -1.0)
        j     = if bland && any(e_nf .> 1)
                    findfirst(e_nf .> 1)
                elseif any(isnan, e_nf)
                    findfirst(isnan, e_nf)
                else
                    argmax(e_nf)
                end
        e_nf[j] <= 1 && return (u = nothing, reason = "free unmet")
        # the move of u_j (α = 0): inwards from a bound
        if kink[j]
            s[j]     = -sign(v[j] + 2a * d[j])
            kink[j]  = false
            dir_j    = s[j]
        elseif at_lb[j]
            # (a bound within t_j of the anchor: d_j follows the move)
            s[j]     = abs(lb[j] - u0[j]) > t_u[j] ? sign(lb[j] - u0[j]) : 1.0
            at_lb[j] = false
            dir_j    = 1.0
        else
            s[j]     = abs(ub[j] - u0[j]) > t_u[j] ? sign(ub[j] - u0[j]) : -1.0
            at_ub[j] = false
            dir_j    = -1.0
        end
        free[j] = true
        if a == 0
            # a simplex-like step: u_j moves by s_j, the other free cells
            # keep the rows (if they can), then the ratio test; the entries
            # at the noise a_tiny of A_k add up to a_tiny·(‖p_o‖₁ + 1) to a
            # row
            B_j   = B[:, j]
            p_o   = -(P * B_j) .* dir_j
            r_o   = B_F * p_o .+ B_j .* dir_j
            t_o   = 1e-9 .* (abs.(B_F) * abs.(p_o) .+ abs.(B_j)) .+
                    a_tiny * (sum(abs, p_o; init = 0.0) + 1)
            any(abs.(r_o) .> t_o) && return (u = nothing, reason = "locked")
            o_F   = free .& ((1:n) .!= j)              # the other free cells
            p_all = zeros(n)
            p_all[o_F] = p_o
            p_all[j]   = dir_j
            # rounding level of p_o: B_F⁺ applied to the column of u_j
            thr   = zeros(n)
            thr[o_F]   = 10 * ep * (nnz_c[j] + size(V_k, 2) + 1) .*
                         (P_abs * abs.(B_j))
            r_t   = _ratio_test(u, p_all[free], u0, lb, ub, s, free, Inf, thr)
            isfinite(r_t.tau) || return (u = nothing, reason = "unbounded")
            u[free] = clamp.(u[free] .+ r_t.tau .* p_all[free], lb[free],
                             ub[free])
            r_t.j > 0 && move!(r_t.j, r_t.kind, t_cell(u)[2][r_t.j])
        end
    end
    (u = nothing, reason = "limit")
end
# an extra line to even the total number
