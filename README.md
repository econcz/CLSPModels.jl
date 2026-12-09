# CLSPModels.jl — Convex Least Squares Programming

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://econcz.github.io/CLSPModels.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://econcz.github.io/CLSPModels.jl/dev/)
[![CI](https://github.com/econcz/CLSPModels.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/econcz/CLSPModels.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/econcz/CLSPModels.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/econcz/CLSPModels.jl)

**Convex Least Squares Programming (CLSP)** is a two-step estimator for underdetermined, ill-posed or structurally constrained least-squares problems. It combines a pseudoinverse estimate with a convex-programming correction (Lasso, Ridge or Elastic Net). All rows of the system, the constraint rows included, are fitted in least squares; only bounds on the unknowns and the signs of the slack variables are enforced exactly (see [How CLSP Works](https://econcz.github.io/CLSPModels.jl/stable/method/#how-clsp-works) and [Limitations](https://econcz.github.io/CLSPModels.jl/stable/troubleshooting/#limitations)).

The cutoff on small singular values (`rcond`), the condition-number diagnostics and the verification of the correction make ill-conditioning visible and controllable; they do not remove the sensitivity of an ill-conditioned problem itself ([Limitations](https://econcz.github.io/CLSPModels.jl/stable/troubleshooting/#limitations)). The package also provides numerical stability analysis and CLSP-specific diagnostics: partial R², normalized RMSE (NRMSE), bootstrap and Monte Carlo t-tests for the mean NRMSE and heuristic condition-number-based sensitivity bands. All calculations use `Float64` precision.

The method is described in Bolotov (2025), see [Bibliography](https://econcz.github.io/CLSPModels.jl/stable/citing/#bibliography). Version 1.0.0 of CLSPModels.jl is a port of version 3.1.0 of the R package [rclsp](https://cran.r-project.org/package=rclsp) to Julia, which implements the methodology of version 5.1.0 of the Python package [pyclsp](https://github.com/econcz/pyclsp): the same algorithm, defaults, statuses, warnings and error messages; the [Julia-specific differences](https://econcz.github.io/CLSPModels.jl/stable/versions/#julia-specific-differences) are listed in the documentation. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Installation

```julia
using Pkg
Pkg.add("CLSPModels")
```

The package requires Julia ≥ 1.10 and depends on [JuMP](https://jump.dev) with the solvers OSQP and Clarabel (Step 2) and HiGHS (the linear programs of the polishes of Step 2), all installed automatically, and on LinearAlgebra, Random, Statistics and SpecialFunctions.

## Documentation

The [documentation](https://econcz.github.io/CLSPModels.jl/stable/) describes the method, the examples and every argument:

- [How CLSP Works](https://econcz.github.io/CLSPModels.jl/stable/method/)
- [Examples](https://econcz.github.io/CLSPModels.jl/stable/examples/)
- [User Reference](https://econcz.github.io/CLSPModels.jl/stable/reference/)
- [Troubleshooting and Limitations](https://econcz.github.io/CLSPModels.jl/stable/troubleshooting/)
- [Differences and Changes](https://econcz.github.io/CLSPModels.jl/stable/versions/)
- [Citing and License](https://econcz.github.io/CLSPModels.jl/stable/citing/)
- [API](https://econcz.github.io/CLSPModels.jl/stable/api/) (docstrings)

## Citing

If you use CLSP in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`pkgversion(CLSPModels)`):

CLSPModels.jl, version 1.0.0: A Modular Two-Step Convex Optimization Estimator for Ill-Posed Problems [Julia package]. [https://github.com/econcz/CLSPModels.jl](https://github.com/econcz/CLSPModels.jl)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@manual{clspjl,
  title   = {{CLSPModels.jl}: A Modular Two-Step Convex Optimization Estimator for
             Ill-Posed Problems},
  note    = {Julia package version 1.0.0},
  url     = {https://github.com/econcz/CLSPModels.jl}
}
```

## License
MIT License — see the [LICENSE](LICENSE) file.
