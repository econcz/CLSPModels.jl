# [Examples](@id examples)

Each example below is self-contained; the output shown was produced by running it with CLSPModels.jl 1.0.0 (Julia 1.13.4, macOS arm64). Examples 2, 4, 8–10 and 12 use no random data and reproduce the output of the corresponding rclsp and pyclsp examples; the random data of the others are drawn with Julia's `Random.Xoshiro`, so they, and the numbers computed from them, differ from those of the R examples (R's random number generator) and the Python examples (numpy's). The outputs were produced with Julia 1.13; Julia's random-number streams can also differ between Julia versions (e.g. 1.10), so the random data, and the outputs that depend on them, can differ there as well. The last digits of solver-dependent values may differ across platforms and solver versions.

## [1. Quick Example: CMLS (RP)](@id 1-quick-example-cmls-rp)

```julia
using CLSPModels, LinearAlgebra, Random, Printf

# CMLS (RP), based on known stationary points and curvature signs of
# y = D x + e, x to be estimated

rng      = Xoshiro(123456789)

# sample (dataset): a cubic trend on an ordered grid
k        = 100                      # number of observations in D
c        = 3.0                      # known value f(1), the sum of coefficients
# ordered grid t_1 < ... < t_k and D = [1, t, t², t³]
t        = collect(range(-1, 1; length = k))
D        = [ones(k) t t .^ 2 t .^ 3]
b_true   = [2.0, -3.0, 0.0, 4.0]    # f(t) = 2 − 3t + 4t³
t_s      = [-0.5, 0.5]              # known stationary points, f'(t_s) = 0
# y_t = D b_true + e_t, e ~ N(0, 0.5²)
y        = D * b_true .+ 0.5 .* randn(rng, k)

# model
# b: c, the zeros of the curvature rows and of the stationary points, and
# the values of y_t
b        = [c; zeros(k); zeros(length(t_s)); y]
# C: a row of ones (f(1)), the 2nd derivatives f''(t_i) and the 1st
# derivatives f'(t_s)
C        = [ones(1, 4);
            zeros(k, 2) fill(2.0, k) 6 .* t;
            zeros(2) ones(2) 2 .* t_s 3 .* t_s .^ 2]
# S: a zero vector, S_ii = +1 for f''(t_i) ≤ 0 (t_i < 0) and S_ii = −1 for
# f''(t_i) ≥ 0 (t_i > 0), and a zero matrix
S        = [zeros(1, k);
            Matrix(Diagonal(-sign.(t)));
            zeros(2, k)]
model    = clsp(problem = "cmls", b = b, C = C, S = S, M = D,
                r = 1,              # a solution without refinement
                alpha = 1.0,        # unique, minimum-norm (α = 1)
                slack_sign = true)  # s ≥ 0: the curvature rows are inequalities

# results
x        = vec(model.x)
println("true beta (x_M):     ", round.(b_true; digits = 4))
println("beta hat (x_M hat):  ", round.(x; digits = 4))
println("f(1) = sum of beta hat (c = 3 in the first row of C): ",
        round(sum(x); digits = 4))
println("f'(t_s) at t_s = ±0.5: ", round.(C[end-1:end, :] * x; digits = 4))
println("share of points with the known sign of f''(t_i): ",
        round(sum(sign.(C[2:k+1, :] * x) .== sign.(t)) / k; digits = 4))
display(summary(model))

res      = ttest(model; sample_size = 30, seed = 123456789, partial = true)
@printf("bootstrap, NRMSE_partial: nrmse = %.4f, mean_null = %.4f, \
         p_two_sided = %.4g\n",
        res.nrmse, res.mean_null, res.p_two_sided)
```

Output:

```text
true beta (x_M):     [2.0, -3.0, 0.0, 4.0]
beta hat (x_M hat):  [2.0655, -2.9438, -0.0669, 4.0426]
f(1) = sum of beta hat (c = 3 in the first row of C): 3.0974
f'(t_s) at t_s = ±0.5: [0.155, 0.0213]
share of points with the known sign of f''(t_i): 1.0
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (α):           1.0000
  Bounds (x):                     none
  Slack sign (S ≥ 0):             true
  Column scaling:                false
  Fixed variables:                   0

Numerical Stability:
  kappaC:                     497.9235
  kappaB:                      13.3661
  kappaA:                     767.1142
  rank:                            104

Goodness of Fit:
  r2_partial:                   0.6526
  nrmse:                        0.2965
  nrmse_partial:                0.5894
  z_lower:        min=-4185.0617  max=  -11.6056  mean=-2036.3339  sd= 1241.5730
  z_upper:        min=   11.4719  max= 4233.8401  mean= 2059.9516  sd= 1256.1901
  x_lower:        min= -693.6863  max=  -11.6056  mean= -392.6876  sd=  289.4199
  x_upper:        min=   11.4719  max=  701.7715  mean=  394.2364  sd=  291.3525
  y_lower:        min=-4185.0617  max=  -19.0978  mean=-2102.0798  sd= 1219.7244
  y_upper:        min=   19.3204  max= 4233.8401  mean= 2126.5802  sd= 1233.9407

bootstrap, NRMSE_partial: nrmse = 0.5894, mean_null = 0.5968, p_two_sided = 0.4252
```

The model rows are the 100 observations; the constraint rows carry the prior information: f(1) = 3 (the row of ones), the signs of the curvature f''(t\_i) (negative for t\_i < 0, positive for t\_i > 0) and the stationary points f'(±0.5) = 0. Like all rows of `A`, the constraint rows are fitted in least squares together with the observations rather than imposed (f(1) = 3.0974, f'(t\_s) = (0.155, 0.0213)).

With `slack_sign = true`, the curvature rows are inequalities: a row whose sign holds is free, since its slack takes up the gap, and a violated row becomes a least-squares row with its slack fixed at 0 (here, all points have the known sign, so no slack is fixed). Without `slack_sign`, the slacks are free, and the curvature rows have no effect (Example 3).

## [2. AP (TM) with Non-Negativity Bounds](@id 2-ap-tm-with-non-negativity-bounds)

```julia
using CLSPModels

# AP (TM), based on known row and column sums of X ∈ ℝ^{3×3}, X to be estimated

# model
m, p     = 3, 3                                              # dimensions of X
b        = [1, 10, 10,                                       # row sums
            1, 10, 10]                                       # column sums
model_u  = clsp(problem = "ap", b = b, m = m, p = p)         # x unbounded
model_b  = clsp(problem = "ap", b = b, m = m, p = p,
                bounds = (0, nothing))                       # x ≥ 0

# results
println("X hat (unbounded):")
display(round.(model_u.x; digits = 4))
println("X hat (bounds = (0, nothing)):")
display(round.(model_b.x; digits = 4))
println("fixed components of z: ", findall(model_b.fixed),
        " at pass ", model_b.fixed_at[model_b.fixed])
println("row sums:    ", round.(vec(sum(model_b.x; dims = 2)); digits = 4))
println("column sums: ", round.(vec(sum(model_b.x; dims = 1)); digits = 4))
println("residual:    ", round(model_b.residual; digits = 6))
```

Output:

```text
X hat (unbounded):
3×3 Matrix{Float64}:
 -1.6667  1.3333  1.3333
  1.3333  4.3333  4.3333
  1.3333  4.3333  4.3333
X hat (bounds = (0, nothing)):
3×3 Matrix{Float64}:
 0.0  0.5   0.5
 0.5  4.75  4.75
 0.5  4.75  4.75
fixed components of z: [1] at pass [1]
row sums:    [1.0, 10.0, 10.0]
column sums: [1.0, 10.0, 10.0]
residual:    0.0
```

Without bounds, the minimum-norm estimate contains a negative cell (x[1, 1] = −1.6667). With `bounds = (0, nothing)`, x[1, 1] (component 1 of z) is fixed at 0 in the first pass of Step 1 and the remaining cells are re-estimated, so that the estimate is non-negative and reproduces the row and column sums [1, 10, 10] exactly. Step 2 (with the default α = 1) returns the same matrix here, which is the minimum-norm non-negative solution of the row and column sums.

## [3. Inequality Constraints via `S` and `slack_sign`](@id 3-inequality-constraints-via-s-and-slack_sign)

```julia
using CLSPModels, Random, Printf

# CMLS (RP) with an inequality restriction beta_1 + beta_2 ≤ 1 encoded in S

rng      = Xoshiro(1)

# sample (dataset)
k        = 50                       # number of observations
D        = [ones(k) randn(rng, k)]  # constant, regressor ~ N(0,1)
b_true   = [0.8, 0.6]               # beta_1 + beta_2 = 1.4
y        = D * b_true .+ 0.1 .* randn(rng, k)

# model: beta_1 + beta_2 + s = 1, where S_11 = +1 encodes ≤ if s ≥ 0
C        = [1.0 1.0]
S        = fill(1.0, 1, 1)
for (label, w, ss) in [("free slack     ", 1.0, false),
                       ("s ≥ 0          ", 1.0, true),
                       ("s ≥ 0, row x1e3", 1.0e3, true)]
    model = clsp(problem = "cmls", C = w .* C, S = w .* S, M = D,
                 b = [w; y], slack_sign = ss, alpha = 1.0)
    @printf("%s: beta hat = %s, sum = %.4f, s = %.4f, kappaA = %.1f\n", label,
            round.(vec(model.x); digits = 4), sum(model.x), model.y[1],
            model.kappaA)
end
```

Output:

```text
free slack     : beta hat = [0.8257, 0.5935], sum = 1.4191, s = -0.4191, kappaA = 8.1
s ≥ 0          : beta hat = [0.8163, 0.5852], sum = 1.4016, s = 0.0000, kappaA = 8.1
s ≥ 0, row x1e3: beta hat = [0.6028, 0.3972], sum = 1.0000, s = 0.0000, kappaA = 444.1
```

With a free slack, the inequality row is absorbed by s and has no effect: the estimate equals ordinary least squares, and s < 0 means that the row is satisfied as "≥". With `slack_sign = true`, s is fixed at 0, and the row becomes an equality least-squares row on its violated side, which pulls the sum toward 1 but is traded off against the 50 model rows. Scaling the row by a large weight makes it nearly binding (sum ≈ 1), at the cost of a larger κ(`A`): a penalty approach, not a hard constraint.

## [4. Step 2: α, ρ, Residual and Status](@id 4-step-2-α-ρ-residual-and-status)

```julia
using CLSPModels, Printf

# AP (TM) with inconsistent totals (row sums: 21, column sums: 22) and x ≥ 0

b        = [1.0, 10, 10,            # row sums
            1, 10, 11]              # column sums
local model
for alpha in (0.0, 0.5, 1.0)        # Lasso, Elastic Net, Ridge
    global model = clsp(problem = "ap", b = b, m = 3, p = 3,
                        bounds = (0, nothing), alpha = alpha)
    st    = model.status
    println("alpha = $alpha: step1 = $(st["step1"]), final = $(st["final"]), ",
            "solver = $(st["solver"]), ",
            "bound_error ≤ tol_v: $(st["bound_error"] <= st["tol_v"])")
    @printf("  rho = %.4f, residual = %.4f\n", model.rho, model.residual)
    display(round.(model.x; digits = 4)); println()
end
println("anchor zhat0 (unbounded Step 1 estimate):")
display(round.(permutedims(reshape(model.zhat0[1:9], 3, 3));
               digits = 4)); println()
```

Output:

```text
alpha = 0.0: step1 = converged, final = optimal, solver = CLARABEL, bound_error ≤ tol_v: true
  rho = 0.4082, residual = 0.4082
3×3 Matrix{Float64}:
 0.0     0.4544  0.7123
 0.4167  4.6895  5.0605
 0.4167  4.6895  5.0605

alpha = 0.5: step1 = converged, final = optimal, solver = CLARABEL, bound_error ≤ tol_v: true
  rho = 0.4082, residual = 0.4082
3×3 Matrix{Float64}:
 0.0     0.4167  0.75
 0.4167  4.7083  5.0417
 0.4167  4.7083  5.0417

alpha = 1.0: step1 = converged, final = optimal, solver = OSQP, bound_error ≤ tol_v: true
  rho = 0.4082, residual = 0.4082
3×3 Matrix{Float64}:
 0.0     0.4167  0.75
 0.4167  4.7083  5.0417
 0.4167  4.7083  5.0417

anchor zhat0 (unbounded Step 1 estimate):
3×3 Matrix{Float64}:
 -1.7222  1.2778  1.6111
  1.2778  4.2778  4.6111
  1.2778  4.2778  4.6111
```

The row sums (21) and the column sums (22) cannot both be met, so the smallest achievable residual under x ≥ 0 is ρ = 0.4082, which all three values of α attain (`residual` = `rho`); α only selects among the equally well-fitting non-negative solutions by their L1 and/or L2 distance to the unbounded anchor `zhat0`. The Lasso minimizer is not unique here: many tables attain the smallest L1 distance (‖z − zhat0‖₁ = 6.8889, attained also by the Elastic Net and Ridge solution), and Clarabel, the default solver for α = 0, returns one of them (CLSPModels.jl 1.0.0, rclsp 3.1.0 and pyclsp 5.1.0 return the one shown; rclsp 3.0.1 returned another). The printed Lasso table is therefore one possible solution and can differ between versions, solvers and platforms; ρ and the L1 distance do not.

`status` reports:

- the outcome of the bounded first step (`"step1"`), the source of w* (`"rho"`) and the largest KKT violation of the first step (`"kkt_error"`);
- the second-step outcome (`"final"`), the solver used (`"solver"`), the reasons of the retries (`"retry"`, `nothing` here) and whether the solution was polished (`"polish"`);
- the largest bound violation of z (`"bound_error"`) and the achieved error ‖`A`\_k z − w*‖₂ (`"eq_error"`, in the units of `b`).

The bound violation of each variable is compared with its own size and each row of `eq_error` with its own terms (units of `b`), whereas `tol_v` (units of z) bounds the error in the solution space (see [Solvers and Verification](@ref solvers-and-verification) and the `status` entry of [the `CLSPModel`](@ref the-clspmodel)), so an *"optimal"* status may come with `eq_error` > `tol_v` when `C` and `b` carry large units.

## [5. Diagnostics: `summary()`, `corr()`, `ttest()`](@id 5-diagnostics-summary-corr-ttest)

```julia
using CLSPModels, Random, Printf

# CMLS (RP) with three linear restrictions on beta, followed by diagnostics

rng      = Xoshiro(42)

# sample (dataset)
k        = 40                          # number of observations
D        = [ones(k) randn(rng, k, 2)]  # constant, regressors ~ N(0,1)
b_true   = [1.0, 0.7, 0.3]
y        = D * b_true .+ 0.5 .* randn(rng, k)

# model
C        = [0.0 1.0 1.0                # beta_2 + beta_3 = 1
            1.0 1.0 0.0                # beta_1 + beta_2 = 1.7
            1.0 1.0 1.0]               # beta_1 + beta_2 + beta_3 = 2
model    = clsp(problem = "cmls", C = C, M = D, b = [1.0; 1.7; 2.0; y],
                alpha = 1.0)

# results
println("beta hat:     ", round.(vec(model.x); digits = 4))
println("C * beta hat: ", round.(C * vec(model.x); digits = 4))

println("Correlogram:")
cr       = corr(model)                 # one refit per C row
for kw in keys(cr)
    v = cr[kw]
    println(rpad("  $kw", 15),
            eltype(v) <: AbstractFloat ? round.(v; digits = 4) : v)
end
println("rows with RMSA_i ≥ 0.7: ", corr(model; threshold = 0.7).constraint)

display(summary(model))                # includes RMSA after corr()

for (label, kw) in [("bootstrap, NRMSE         ", (;)),
                    ("bootstrap, NRMSE_partial ", (partial = true,)),
                    ("simulation, NRMSE_partial", (partial = true,
                                                   simulate = true)),
                    ("simulation (uniform)     ", (partial = true,
                                                   simulate = true,
                                                   distribution = "uniform")),
                    ("simulation (Laplace)     ", (partial = true,
                                                   simulate = true,
                                                   distribution = "laplace"))]
    res = ttest(model; sample_size = 50, seed = 42, kw...)
    @printf("%s: nrmse = %.4f, mean_null = %.4f, p_two_sided = %.4g\n",
            label, res.nrmse, res.mean_null, res.p_two_sided)
end
```

Output:

```text
beta hat:     [0.9988, 0.7115, 0.3967]
C * beta hat: [1.1082, 1.7103, 2.107]
Correlogram:
  constraint   [1, 2, 3]
  rmsa_i       [0.677, 0.677, 0.8165]
  rmsa_dkappaC [-2.6029, -2.6029, -4.0964]
  rmsa_dkappaB [-1.9109, -1.9874, -3.3501]
  rmsa_dkappaA [0.0002, -0.0172, 0.0035]
  rmsa_dnrmse  [-0.0003, 0.0031, 0.0064]
  rmsa_dzhat   [0.0023, 0.0003, 0.0044]
  rmsa_dz      [0.0023, 0.0003, 0.0044]
  rmsa_dx      [0.0023, 0.0003, 0.0044]
  rmsa         0.7265
  failures     0
rows with RMSA_i ≥ 0.7: [3]
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (α):           1.0000
  Bounds (x):                     none
  Slack sign (S ≥ 0):            false
  Column scaling:                false
  Fixed variables:                   0

Numerical Stability:
  kappaC:                       5.8284
  kappaB:                       5.2170
  kappaA:                       1.2260
  rank:                              3
  rmsa:                         0.7265
  i:              min=    0.6770  max=    0.8165  mean=    0.7235  sd=    0.0805
  dkappaC:        min=   -4.0964  max=   -2.6029  mean=   -3.1007  sd=    0.8622
  dkappaB:        min=   -3.3501  max=   -1.9109  mean=   -2.4161  sd=    0.8097
  dkappaA:        min=   -0.0172  max=    0.0035  mean=   -0.0045  sd=    0.0111
  dnrmse:         min=   -0.0003  max=    0.0064  mean=    0.0031  sd=    0.0034
  dzhat:          min=    0.0003  max=    0.0044  mean=    0.0024  sd=    0.0021
  dz:             min=    0.0003  max=    0.0044  mean=    0.0024  sd=    0.0021
  dx:             min=    0.0003  max=    0.0044  mean=    0.0024  sd=    0.0021

Goodness of Fit:
  r2_partial:                   0.7184
  nrmse:                        0.5211
  nrmse_partial:                0.5307
  z_lower:        min=    0.2301  max=    0.5794  mean=    0.4074  sd=    0.1747
  z_upper:        min=    0.5633  max=    1.4182  mean=    0.9973  sd=    0.4276
  x_lower:        min=    0.2301  max=    0.5794  mean=    0.4074  sd=    0.1747
  x_upper:        min=    0.5633  max=    1.4182  mean=    0.9973  sd=    0.4276
  y_lower:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN
  y_upper:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN

bootstrap, NRMSE         : nrmse = 0.5211, mean_null = 0.5171, p_two_sided = 0.5657
bootstrap, NRMSE_partial : nrmse = 0.5307, mean_null = 0.5390, p_two_sided = 0.174
simulation, NRMSE_partial: nrmse = 0.5307, mean_null = 0.9696, p_two_sided = 3.642e-28
simulation (uniform)     : nrmse = 0.5307, mean_null = 1.0083, p_two_sided = 2.438e-60
simulation (Laplace)     : nrmse = 0.5307, mean_null = 0.9809, p_two_sided = 2.355e-68
```

The constraint rows are least-squares rows, so the estimate does not satisfy the restrictions exactly (`C * beta hat`). `corr()` refits the model without each constraint row in turn, returns the correlogram with the total RMSA and adds the RMSA block to `summary()`; `threshold = 0.7` limits the output to the rows with RMSA\_i ≥ 0.7.

The bootstrap t-tests have null means close to the observed values by construction; the simulated tests compare the observed NRMSE\_partial with the one obtained when `b`\_M is noise (by default, N(0, 1); `distribution = "uniform"`: uniform on [−1, 1); `"laplace"`: the Laplace distribution with scale 1).

## [6. Choosing α by Cross-Validation: `cv_alpha()`](@id 6-choosing-α-by-cross-validation-cv_alpha)

```julia
using CLSPModels, Random, Logging, Statistics

# AP (TM) 4×4 with known totals and 8 noisy known cells, α chosen by
# cross-validation

rng      = Xoshiro(7)

# data: true X with empty cells, its row and column sums and 8 known cells
m, p     = 4, 4                                          # dimensions of X
X_true   = 3 .* rand(rng, m, p)
X_true[rand(rng, m, p) .< 0.3] .= 0.0                    # empty cells
cells    = randperm(rng, m * p)[1:8]                     # known cells
M        = [Float64(j == c) for c in cells, j in 1:m*p]  # selection rows
draw_b() = [vec(sum(X_true; dims = 2));                  # row sums
            vec(sum(X_true; dims = 1));                  # column sums
            vec(permutedims(X_true))[cells] .+           # noisy cells
            0.3 .* randn(rng, 8)]

# not informative: without bounds, Step 2 returns zhat for every α (no refits)
model    = clsp(problem = "ap", m = m, p = p, M = M, b = draw_b())
res      = with_logger(NullLogger()) do                  # "not informative"
    cv_alpha(model; folds = 4, seed = 7)
end
println("unbounded: ", res.informative, " - ", res.reason)

# x ≥ 0: a small Monte Carlo study, α chosen by 4-fold CV in each replication
selected, informative, err_cv, err_1 = Float64[], 0, Float64[], Float64[]
for rep in 1:20
    local model = clsp(problem = "ap", m = m, p = p, M = M, b = draw_b(),
                 bounds = (0, nothing))                  # α = 1 (default)
    local x_1   = copy(model.x)
    local res   = with_logger(NullLogger()) do
        cv_alpha(model; folds = 4, seed = rep, refit = true)  # best α
    end
    if res.informative && informative == 0               # first informative
        println("x ≥ 0, replication $rep: ", res.reason)
        println("  alpha:        ", res.alpha)
        println("  cv_rmse_mean: ", round.(res.cv_rmse_mean; digits = 4))
        println("  best:         ", res.best)
    end
    global informative += res.informative
    push!(selected, model.alpha)
    push!(err_cv, sqrt(mean((model.x .- X_true) .^ 2)))
    push!(err_1,  sqrt(mean((x_1 .- X_true) .^ 2)))
end
println("informative replications: ", informative, " of 20")
println("selected α: ", join(["$a => $(count(==(a), selected))"
                              for a in sort(unique(selected))], ", "))
println("RMSE of X hat: α by CV = ", round(mean(err_cv); digits = 4),
        ", α = 1 = ", round(mean(err_1); digits = 4))
```

Output:

```text
unbounded: false - no bounds or slack signs and a diagonal Z, Step 2 returns zhat for every α
x ≥ 0, replication 1: smallest mean RMSE
  alpha:        [0.0, 0.25, 0.5, 0.75, 1.0]
  cv_rmse_mean: [0.7705, 0.7705, 0.7705, 0.7705, 0.7713]
  best:         0.0
informative replications: 17 of 20
selected α: 0.0 => 8, 0.25 => 3, 0.5 => 1, 0.75 => 1, 1.0 => 7
RMSE of X hat: α by CV = 0.3204, α = 1 = 0.3193
```

Without bounds, `cv_alpha()` makes no refit: the second step returns zhat for every α, so the folds cannot distinguish them, and the result is marked as not informative with `best` = 1 (a warning, silenced here).

With x ≥ 0, α can change the estimate, but only in the directions left free by the totals, the known cells and the bounds; here, the result is informative in 17 of 20 replications, but the mean RMSEs differ only slightly, and the α selected by cross-validation does not improve the estimate of X over the default α = 1 (mean RMSE 0.3204 vs. 0.3193). The choice can rest on rounding: in replication 1, the scores of α = 0, 0.25, 0.5 and 0.75 agree to four digits, so another α may be selected on another platform or BLAS, and the counts of `selected α` can differ by one or two.

In a simulation, `informative` and `reason` should be recorded together with `best`, since a result that is not informative returns α = 1 by construction.

## [7. Subspace Restriction with `Z`](@id 7-subspace-restriction-with-z)

```julia
using CLSPModels, Random, Printf

# Linear regression with 4 regressors, the 4th coefficient excluded by a
# diagonal Z

rng      = Xoshiro(3)

# sample (dataset)
k        = 30                          # number of observations
D        = [ones(k) randn(rng, k, 3)]  # constant, regressors ~ N(0,1)
y        = D * [1.0, 0.5, -0.5, 0.0] .+ 0.2 .* randn(rng, k)

# model: M = D only (a general problem without C rows)
Z        = [1.0 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 0]  # Z_44 = 0 excludes x_4
model_I  = clsp(M = D, b = y)                       # Z = I (Moore-Penrose)
model_Z  = clsp(M = D, b = y, Z = Z)                # Bott-Duffin
ols      = D[:, 1:3] \ y                            # OLS without column 4

# results
for (label, model) in [("Z = I               ", model_I),
                       ("Z = diag(1, 1, 1, 0)", model_Z)]
    @printf("%s: x = %s, rank = %d, residual = %.4f, inverse = %s\n", label,
            round.(vec(model.x); digits = 4), model.rank, model.residual,
            summary(model)["inverse"])
end
println("OLS on columns 1-3  : x = ", round.(ols; digits = 4))
```

Output:

```text
Z = I               : x = [1.0189, 0.5542, -0.497, 0.0021], rank = 4, residual = 0.9892, inverse = Moore-Penrose
Z = diag(1, 1, 1, 0): x = [1.0195, 0.5543, -0.4966, 0.0], rank = 3, residual = 0.9892, inverse = Bott-Duffin
OLS on columns 1-3  : x = [1.0195, 0.5543, -0.4966]
```

A diagonal `Z` with `Z`\_jj = 0 excludes component j of z from the estimation: x\_4 is exactly 0, the effective rank drops from 4 to 3 and the other coefficients equal the ordinary least-squares estimate without the fourth column.

## [8. Residual-Sign Refinement (`r` > 1)](@id 8-residual-sign-refinement-r-1)

```julia
using CLSPModels, LinearAlgebra, Printf

# General problem: the constraint row x_1 + x_2 = 1 conflicts with the model
# rows x_1 = 1, x_2 = 2

C        = [1.0 1.0]                # x_1 + x_2 = 1
M        = Matrix(1.0I, 2, 2)       # x_1 = 1, x_2 = 2
b        = [1.0, 1.0, 2.0]
for r in (1, 3, 10)
    model = clsp(C = C, M = M, b = b, r = r)
    @printf("r = %-2d: iterations = %d, x = %s, y_res = %s, C x = %.4f\n", r,
            model.r, round.(vec(model.x); digits = 4),
            round.(vec(model.y); digits = 4), (C * vec(model.x))[1])
    @printf("        nrmse = %.4f, nrmse_partial = %.4f, step1 = %s\n",
            model.nrmse, model.nrmse_partial, model.status["step1"])
end
```

Output:

```text
r = 1 : iterations = 1, x = [0.3333, 1.3333], y_res = Float64[], C x = 1.6667
        nrmse = 1.4142, nrmse_partial = 1.3333, step1 = converged
r = 3 : iterations = 3, x = [0.25, 0.75], y_res = [-0.75, -1.25], C x = 1.0000
        nrmse = 0.0000, nrmse_partial = 2.0616, step1 = converged
r = 10: iterations = 3, x = [0.25, 0.75], y_res = [-0.75, -1.25], C x = 1.0000
        nrmse = 0.0000, nrmse_partial = 2.0616, step1 = converged
```

With `r` = 1, all three rows are fitted in least squares, and the constraint row is not met (`C x` = 1.6667). With `r` > 1, the residual slacks `Q` absorb the misfit of the model rows: the constraint row is met exactly, `nrmse` of the augmented system is 0 and `nrmse_partial` of the model rows increases. The iteration stops after 3 iterations, when the NRMSE no longer changes, also for `r` = 10 (`model.r`).

## [9. Truncation of Small Singular Values: `rcond`](@id 9-truncation-of-small-singular-values-rcond)

```julia
using CLSPModels, Printf

# General problem with two nearly collinear constraint rows (singular values
# ≈ 2 and 5e-7)

C        = [1.0 1.0
            1.0 1.0 + 1e-6]
b        = [2.0, 2.001]
for (label, rcond) in [("default", nothing),  # cutoff sqrt(max(size(A))·eps)
                       ("1e-4   ", 1e-4)]     # cutoff 1e-4·σ_max
    model = clsp(C = C, b = b, rcond = rcond)
    @printf("rcond = %s: rank = %d, sv_discarded = %s, x = %s\n", label,
            model.rank, model.sv_discarded, round.(vec(model.x); digits = 4))
    @printf("  rho = %.6f, residual = %.6f, kappaA = %.4g\n",
            model.rho, model.residual, model.kappaA)
end
```

Output:

```text
rcond = default: rank = 2, sv_discarded = Float64[], x = [-998.0, 1000.0]
  rho = 0.000000, residual = 0.000000, kappaA = 4e+06
rcond = 1e-4   : rank = 1, sv_discarded = [4.999998749253786e-7], x = [1.0002, 1.0003]
  rho = 0.000706, residual = 0.000706, kappaA = 4e+06
```

With the default cutoff, the small singular value 5·10⁻⁷ is kept, and the exact solution x = (−998, 1000) of the nearly singular system is returned (ρ = 0). With `rcond = 1e-4`, the singular value is discarded (`rank` = 1, `sv_discarded`), and x ≈ (1, 1) is the minimum-norm solution of the truncated system, with ρ = 0.000706 > 0. `kappaA` is computed from `A` itself and is not affected by `rcond`.

## [10. AP (TM) with Grouped Totals and a Zero Diagonal](@id 10-ap-tm-with-grouped-totals-and-a-zero-diagonal)

```julia
using CLSPModels

# AP (TM) 4×4 with grouped totals: sums of row pairs (i = 2) and column
# pairs (j = 2)

b        = [10.0, 20,               # sums of rows 1-2 and 3-4
            12, 20]                 # sums of columns 1-2 and 3-4
model    = clsp(problem = "ap", m = 4, p = 4, i = 2, j = 2, b = b)
println("C rows x columns: ", model.C_idx)
println("X hat (grouped totals, unbounded):")
display(round.(model.x; digits = 4)); println()

# AP (TM) 3×3 with x ≥ 0: a zero diagonal as soft model rows vs. exact
# zeros via bounds
b        = [10.0, 1, 1,                                # row sums
            10, 1, 1]                                  # column sums
model_s  = clsp(problem = "ap", m = 3, p = 3, b = b, bounds = (0, nothing),
                zero_diagonal = true)                  # soft x_kk = 0
lohi     = [r == c ? (0, 0) : (0, nothing)             # exact x_kk = 0
            for r in 1:3 for c in 1:3]
model_h  = clsp(problem = "ap", m = 3, p = 3, b = b, bounds = lohi)
for (label, model) in [("zero_diagonal = true", model_s),
                       ("bounds lo = hi = 0  ", model_h)]
    println(label, ":")
    display(round.(model.x; digits = 4)); println()
    println("  row sums: ", round.(vec(sum(model.x; dims = 2)); digits = 4),
            " column sums: ", round.(vec(sum(model.x; dims = 1)); digits = 4))
end
```

Output:

```text
C rows x columns: (4, 16)
X hat (grouped totals, unbounded):
4×4 Matrix{Float64}:
 0.8125  0.8125  1.8125  1.8125
 0.8125  0.8125  1.8125  1.8125
 2.0625  2.0625  3.0625  3.0625
 2.0625  2.0625  3.0625  3.0625

zero_diagonal = true:
3×3 Matrix{Float64}:
 3.2  2.6  2.6
 2.6  0.0  0.0
 2.6  0.0  0.0

  row sums: [8.4, 2.6, 2.6] column sums: [8.4, 2.6, 2.6]
bounds lo = hi = 0  :
3×3 Matrix{Float64}:
 0.0     3.6667  3.6667
 3.6667  0.0     0.0
 3.6667  0.0     0.0

  row sums: [7.3333, 3.6667, 3.6667] column sums: [7.3333, 3.6667, 3.6667]
```

With `i` = `j` = 2, `C` consists of two row-pair sums and two column-pair sums (4 rows for 16 cells); the inconsistent totals (30 vs. 32) are fitted in least squares. In the 3 × 3 problem, `zero_diagonal = true` adds the rows x\_kk = 0 as model rows, which are traded off against the totals (x\_11 = 3.2); exact zeros require bounds with lo = hi = 0 on the diagonal cells.

## [11. Reading the Results](@id 11-reading-the-results)

```julia
using CLSPModels, Random, Printf

# CMLS (RP) with non-negative coefficients and a (soft) sum of 1, followed
# by the results

rng      = Xoshiro(11)

# sample (dataset)
k        = 25                       # number of observations
D        = randn(rng, k, 3)         # regressors ~ N(0,1)
y        = D * [0.7, 0.4, -0.1] .+ 0.1 .* randn(rng, k)

# model
model    = clsp(problem = "cmls", C = ones(1, 3), M = D,
                b = [1.0; y], bounds = (0, nothing))

# results: the final estimate (x part of z), Step 1 (bounded), Step 1
# (unbounded, the anchor) and the final working set of Step 1
println("x     : ", round.(vec(model.x); digits = 4))
println("zhat  : ", round.(model.zhat;   digits = 4))
println("zhat0 : ", round.(model.zhat0;  digits = 4))
println("fixed : ", findall(model.fixed),
        " at pass ", model.fixed_at[model.fixed])
@printf("rho = %.4f, residual = %.4f, rank = %d of %d\n",
        model.rho, model.residual, model.rank, size(model.A, 2))
for key in ("step1", "rho", "final", "solver", "retry", "polish",
            "tol_v", "kkt_error", "bound_error", "eq_error")
    val  = model.status[key]
    println("  ", rpad(key, 12), " ",
            val isa AbstractFloat ? @sprintf("%.1e", val) : val)
end
```

Output:

```text
x     : [0.6482, 0.4283, 0.0]
zhat  : [0.6482, 0.4283, 0.0]
zhat0 : [0.6736, 0.4181, -0.1211]
fixed : [3] at pass [1]
rho = 0.7133, residual = 0.7133, rank = 3 of 3
  step1        converged
  rho          bvls
  final        optimal
  solver       OSQP
  retry        nothing
  polish       true
  tol_v        7.9e-05
  kkt_error    1.0e-15
  bound_error  0.0e+00
  eq_error     0.0e+00
```

| Field | Meaning |
|:---|:---|
| `x` | final estimate of the unknowns, the first n components of `z` (an `m` × `p` matrix for AP (TM) problems); the slacks are in `y` |
| `zhat` | Step 1 estimate; with `bounds` or `slack_sign`, a bounded least-squares minimizer on `A`\_k (here equal to `x`: with full column rank, the bounded least-squares minimizer is unique, so Step 2 has no other solution to choose) |
| `zhat0` | unbounded Step 1 estimate `A`\_k⁺`b`, the anchor of Step 2 (here, it violates the bound: −0.1211) |
| `fixed`, `fixed_at` | components of z in the final working set of Step 1 (fixed at a bound; a free component can also end at a bound) (a `Vector{Bool}`), and the pass at which they were fixed (0 = free) |
| `rho` | ‖`b` − w*‖₂, the smallest residual within the numerical range of `A` under the bounds (`nothing` if `final = false`) |
| `residual` | ‖`b` − `A`z‖₂ of the returned z with the original `A` (equal to `rho` unless singular values were discarded) |
| `rank` | effective rank of `A`·`Z` (the rank of `A`\_k; of a model split into blocks, the sum over the blocks), out of the number of columns of `A` |
| `status["step1"]` | *"converged"*, *"bvls fallback"* (the Clarabel fallback solved the bounded problem) or *"not converged: <reason>"* (the last feasible point was kept) |
| `status["rho"]` | source of w*: *"pinv"* (no bounds), *"bvls"* (bounds) or *"skipped"* (`final = false`) |
| `status["final"]` | status of Step 2 (*"optimal"* or *"optimal\_inaccurate"*, i.e. JuMP's `OPTIMAL` or `ALMOST_OPTIMAL`; *"optimal"* for a feasible anchor), *"fallback: <reason>"* (z = zhat) or *"skipped"* |
| `status["solver"]`, `status["retry"]` | Step 2 solver actually used (*"OSQP"* or *"CLARABEL"*; *"none (anchor feasible)"* if the feasible anchor was returned without a solver, *"none (no equality rows)"* if the anchor is not feasible and the canonical system has no rows or no columns, so that the anchor clipped to the bounds is the exact minimizer), and the reasons of the retries of Step 2, separated by "; " (`nothing` without a retry; see *Solver* in [Solvers and Verification](@ref solvers-and-verification)) |
| `status["polish"]` | whether the Step 2 solution was polished, i.e. passed the checks of the exact Step 2 solution up to rounding, every row in its own terms (α = 1: on its active set; with a diagonal `Z`, every α: by the active-set method of *Exact polish*; `false` if not applied, rejected or no polished point meets every row; `nothing` if Step 2 is skipped); within a connected block whose rows differ in scale by more than 10¹², this does not guarantee that its small rows are met |
| `status["tol_v"]` | solution-space tolerance sqrt(`tolerance`)·s\_u of Step 2 in the units of z (s\_u: the scale of the unknowns, see [Step 2](@ref step-2-convex-correction)); the bounds and the rows (`eq_error`) are verified in the size of each variable and the terms of each row instead |
| `status["kkt_error"]` | largest column-weighted KKT violation of zhat on `A`\_k (on convergence, each violation is at most its tolerance tol\_j; see Step 1); without bounds or signed slacks, the unweighted max\|`A`\_kᵀ(`A`\_k zhat0 − `b`)\| |
| `status["scale"]` | whether the columns were scaled (`scale = true`; `kkt_error` and `eq_error` are then computed in u = D⁻¹z) |
| `status["bound_error"]`, `status["eq_error"]` | largest bound violation of the returned z, and ‖`A`\_k z − w*‖₂ |

Values at the level of rounding errors (`kkt_error`, `eq_error`) differ across platforms. A fit is usable as intended if `status["step1"]` is *"converged"* or *"bvls fallback"* and `status["final"]` does not start with *"fallback"*; this is the check applied to the refits of `corr()`, `ttest(model; simulate = true)` and `cv_alpha()`.

## [12. Column Scaling: `scale`](@id 12-column-scaling-scale)

```julia
using CLSPModels, Printf

# General problem: one budget row whose columns differ in magnitude by a
# factor of 1000

C        = [1000.0 1.0]             # 1000·x_1 + x_2 = 1000
b        = [1000.0]                 # (two goods priced 1000 and 1)
for scale in (false, true)
    model = clsp(C = C, b = b, scale = scale)
    x     = vec(model.x)
    @printf("scale = %-5s: x = %s, C_j·x_j = %s, residual = %.1e, \
             status[\"scale\"] = %s\n",
            scale, round.(x; digits = 6), round.(vec(C) .* x; digits = 4),
            model.residual, model.status["scale"])
end

# with bounds: at most 300 units of good 2
for scale in (false, true)
    model = clsp(C = C, b = b, bounds = [(0, nothing), (0, 300)],
                 scale = scale)
    x     = vec(model.x)
    @printf("scale = %-5s, 0 ≤ x_2 ≤ 300: x = %s, C_j·x_j = %s, final = %s\n",
            scale, round.(x; digits = 6), round.(vec(C) .* x; digits = 4),
            model.status["final"])
end
```

Output:

```text
scale = false: x = [0.999999, 0.001], C_j·x_j = [999.999, 0.001], residual = 0.0e+00, status["scale"] = false
scale = true : x = [0.5, 500.0], C_j·x_j = [500.0, 500.0], residual = 0.0e+00, status["scale"] = true
scale = false, 0 ≤ x_2 ≤ 300: x = [0.999999, 0.001], C_j·x_j = [999.999, 0.001], final = optimal
scale = true , 0 ≤ x_2 ≤ 300: x = [0.7, 300.0], C_j·x_j = [700.0, 300.0], final = optimal
```

Both estimates fit the row exactly; they differ in which of the many exact solutions is chosen. The minimum-norm solution uses almost only the column with the large coefficient, since a small x\_1 already contributes a lot to the row. With `scale = true`, the columns of `A`·`Z` are equilibrated to unit norm and the minimum norm is taken in the scaled variables, so that the two goods contribute equally (500 each); the bounds are rescaled with the columns and enforced exactly (x\_2 ≤ 300: 700 and 300).

Scaling changes the estimate only where the problem leaves a choice, and it requires a diagonal (0/1) `Z`.
