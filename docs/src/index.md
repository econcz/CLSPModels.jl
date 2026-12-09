# CLSPModels.jl — Convex Least Squares Programming

**Convex Least Squares Programming (CLSP)** is a two-step estimator for underdetermined, ill-posed or structurally constrained least-squares problems. It combines a pseudoinverse estimate with a convex-programming correction (Lasso, Ridge or Elastic Net). All rows of the system, the constraint rows included, are fitted in least squares; only bounds on the unknowns and the signs of the slack variables are enforced exactly (see [How CLSP Works](@ref how-clsp-works) and [Limitations](@ref limitations)).

The cutoff on small singular values (`rcond`), the condition-number diagnostics and the verification of the correction make ill-conditioning visible and controllable; they do not remove the sensitivity of an ill-conditioned problem itself ([Limitations](@ref limitations)). The package also provides numerical stability analysis and CLSP-specific diagnostics: partial R², normalized RMSE (NRMSE), bootstrap and Monte Carlo t-tests for the mean NRMSE and heuristic condition-number-based sensitivity bands. All calculations use `Float64` precision.

The method is described in Bolotov (2025), see [Bibliography](@ref bibliography). Version 1.0.0 of CLSPModels.jl is a port of version 3.1.0 of the R package [rclsp](https://cran.r-project.org/package=rclsp) to Julia, which implements the methodology of version 5.1.0 of the Python package [pyclsp](https://github.com/econcz/pyclsp): the same algorithm, defaults, statuses, warnings and error messages; the [Julia-specific differences](@ref julia-specific-differences) are listed below. Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/CLSPModels.jl/blob/main/CHANGELOG.md).

## [Installation](@id installation)

```julia
using Pkg
Pkg.add("CLSPModels")
```

The package requires Julia ≥ 1.10 and depends on [JuMP](https://jump.dev) with the solvers OSQP and Clarabel (Step 2) and HiGHS (the linear programs of the polishes of Step 2), all installed automatically, and on LinearAlgebra, Random, Statistics and SpecialFunctions.

## Contents

```@contents
Pages = ["method.md", "examples.md", "reference.md", "troubleshooting.md", "versions.md", "citing.md", "api.md"]
Depth = 1
```
