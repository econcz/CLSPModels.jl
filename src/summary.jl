"""
    CLSPSummary

The summary of a fitted CLSP model, returned by [`summary`](@ref) and
[`summarize`](@ref): the stored settings and statistics (without matrices)
in the field `values`, a `Dict{String, Any}`.

# Interface

- `s[key]` returns the value of `key` (e.g. `s["nrmse"]`), `haskey(s, key)`
  tells whether it exists and `keys(s)` lists the keys (see
  [`summary`](@ref) for their meaning).
- The display (`show` with the MIME type *text/plain*) prints the tables
  Estimator Configuration, Numerical Stability (with the RMSA block after
  [`corr`](@ref)) and Goodness of Fit.

# See also

[`summary`](@ref), [`summarize`](@ref), [`CLSPModel`](@ref)

# Examples

```julia
using CLSPModels
s = summary(clsp(problem = "ap", m = 3, p = 3, b = [6, 5, 6, 3, 6, 8],
                 bounds = (0, nothing)))
haskey(s, "kappaA"), s["status"]["final"]
```
"""
struct CLSPSummary
    values::Dict{String, Any}
end
Base.getindex(s::CLSPSummary, key::AbstractString) = s.values[key]
Base.haskey(s::CLSPSummary, key::AbstractString) = haskey(s.values, key)
Base.keys(s::CLSPSummary) = keys(s.values)

_stats(v) = (v === nothing || isempty(v) || all(isnan, v)) ?
            (min = NaN, max = NaN, mean = NaN, sd = NaN) :
            (f = filter(!isnan, collect(Float64, vec(v)));
             (min = minimum(f), max = maximum(f), mean = sum(f) / length(f),
              sd = _sd(f)))

"""
    summary(model::CLSPModel)

Return a [`CLSPSummary`](@ref) of a fitted model (`summarize()` is an alias,
the name of the method in pyclsp): the estimator configuration, the
numerical stability and the goodness-of-fit statistics, indexable by name
(`s["nrmse"]`). `summary` extends `Base.summary`.

# Arguments

- `model` (*CLSPModel*): a fitted model (for an unfitted one, the keys
  `inverse`, `x_bounds` and `n_fixed` are missing).

# Details

The summary holds the stored settings and statistics, without matrices:

- **Configuration:** `inverse` (*"Bott-Duffin"* if `Z` differs from the
  identity within `tolerance`, else *"Moore-Penrose"*), `rcond`,
  `tolerance`, `iteration_limit`, `slack_sign`, `scale`, `r`, `r_max`,
  `rank`, `final`, `alpha`, `seed`, `x_bounds` (*"none"*, *"[lo, hi]"* for
  equal bounds of all variables, else the ranges *"lb∈[…], ub∈[…]"* of the
  lower and upper bounds) and `n_fixed` (the number of components of z in
  the final working set of Step 1, not the number of binding bounds).
- **Results:** `rho`, `residual` and `status` (the `Dict` of the model).
- **Numerical stability:** `kappaC`, `kappaB`, `kappaA` and, after
  [`corr`](@ref), the RMSA block: `rmsa`, `rmsa_failures` and the per-row
  values `rmsa_i`, `rmsa_dkappaC`, `rmsa_dkappaB`, `rmsa_dkappaA`,
  `rmsa_dnrmse`, `rmsa_dzhat`, `rmsa_dz` and `rmsa_dx`, each reduced to a
  named tuple `(min, max, mean, sd)` (`NaN` values ignored).
- **Goodness of fit:** `r2_partial`, `nrmse`, `nrmse_partial` and the
  sensitivity bands `z_lower`, `z_upper`, `x_lower`, `x_upper`, `y_lower`
  and `y_upper`, each reduced to `(min, max, mean, sd)`.

Its display (`show` with the MIME type *text/plain*, e.g. at the REPL or by
`display(summary(model))`) prints the tables Estimator Configuration,
Numerical Stability and Goodness of Fit, including *Bounds (x)*, *Slack sign
(S ≥ 0)*, *Column scaling*, *Fixed variables* and `rank`, and *Step 2 retry*
if the fit retried Step 2.

# Returns

A [`CLSPSummary`](@ref).

# See also

[`summarize`](@ref), [`CLSPSummary`](@ref), [`clsp`](@ref), [`corr`](@ref),
[`ttest`](@ref)

# Examples

```julia
using CLSPModels, LinearAlgebra
# AP (TM) 3 × 3 with known totals and five noisy known cells, x ≥ 0
X     = [2.0 1 1; 0 3 2; 1 2 3]                     # true table
cells = [1, 3, 5, 7, 9]                             # known cells (row-major)
b     = [vec(sum(X; dims = 2)); vec(sum(X; dims = 1));
         vec(permutedims(X))[cells] .+ [0.2, -0.1, 0.1, 0.0, -0.2]]
model = clsp(problem = "ap", m = 3, p = 3, M = Matrix(1.0I, 9, 9)[cells, :],
             b = b, bounds = (0, nothing))
s     = summary(model)
s["nrmse"], s["n_fixed"], s["x_bounds"]
```
"""
function Base.summary(model::CLSPModel)
    keys = ("rcond", "tolerance", "iteration_limit", "slack_sign", "scale",
            "r", "r_max", "rank", "final", "alpha", "rho", "residual",
            "status", "kappaC", "kappaB", "kappaA", "rmsa", "rmsa_i",
            "rmsa_dkappaC", "rmsa_dkappaB", "rmsa_dkappaA", "rmsa_dnrmse",
            "rmsa_dzhat", "rmsa_dz", "rmsa_dx", "rmsa_failures",
            "r2_partial", "nrmse", "nrmse_partial", "z_lower", "z_upper",
            "x_lower", "x_upper", "y_lower", "y_upper", "seed")
    out = Dict{String, Any}(k => getfield(model, Symbol(k)) for k in keys)
    if model.zhat !== nothing
        Z = model.Z
        out["inverse"] = Z !== nothing &&
                         !_allclose(Z, Matrix(1.0I, size(Z)...);
                                    atol = model.tolerance,
                                    rtol = model.tolerance) ?
                         "Bott-Duffin" : "Moore-Penrose"
        out["x_bounds"] = model.bounds === nothing ? "none" :
            (all(model.x_lb .== model.x_lb[1]) &&
             all(model.x_ub .== model.x_ub[1])) ?
            "[$(_g(model.x_lb[1])), $(_g(model.x_ub[1]))]" :
            "lb∈[$(_g(minimum(model.x_lb))), $(_g(maximum(model.x_lb)))], " *
            "ub∈[$(_g(minimum(model.x_ub))), $(_g(maximum(model.x_ub)))]"
        out["n_fixed"]  = model.fixed === nothing ? 0 : count(model.fixed)
    end
    if model.rmsa !== nothing
        for key in ("rmsa_i", "rmsa_dkappaC", "rmsa_dkappaB", "rmsa_dkappaA",
                    "rmsa_dnrmse", "rmsa_dzhat", "rmsa_dz", "rmsa_dx")
            out[key] = _stats(out[key])
        end
    end
    if model.z !== nothing
        for key in ("z_lower", "z_upper", "x_lower", "x_upper", "y_lower",
                    "y_upper")
            out[key] = _stats(out[key])
        end
    end
    CLSPSummary(out)
end

"""
    summarize(model::CLSPModel)

An alias of [`summary`](@ref) (the name of the method in pyclsp): return the
[`CLSPSummary`](@ref) of a fitted model, i.e. the estimator configuration,
the numerical stability and the goodness-of-fit statistics, indexable by name
(`s["nrmse"]`) and displayed as the tables Estimator Configuration,
Numerical Stability and Goodness of Fit. See [`summary`](@ref) for the keys.

# Returns

A [`CLSPSummary`](@ref), the same as `summary(model)`.

# See also

[`summary`](@ref), [`CLSPSummary`](@ref), [`clsp`](@ref)

# Examples

```julia
using CLSPModels
model = clsp(problem = "ap", m = 3, p = 3, b = [6, 5, 6, 3, 6, 8],
             bounds = (0, nothing))
s     = summarize(model)
s["nrmse"], s["n_fixed"]
```
"""
summarize(model::CLSPModel) = summary(model)

_pad(s, width; left = true) =
    (n = max(0, width - textwidth(s)); left ? s * " "^n : " "^n * s)

function _fmt(x, width::Int = 10)
    x === nothing && return _pad("nothing", width; left = false)
    (x isa AbstractString || x isa Bool || x isa Integer) &&
        return _pad(string(x), width; left = false)
    x isa Real || return _pad(string(x), width; left = false)
    isnan(x) && return _pad("NaN", width; left = false)
    dp    = max(3, width ÷ 2 - 1)
    ep    = max(2, dp - 1)
    fixed = Printf.format(Printf.Format("%.$(dp)f"), x)
    (abs(x) >= 10.0^(-(dp + 1)) && abs(x) < 10.0^(width - dp) &&
     length(fixed) <= width) ||
        return _pad(Printf.format(Printf.Format("%.$(ep)e"), x), width;
                    left = false)
    _pad(fixed, width; left = false)
end

function _print(io, x::CLSPSummary, attributes, base = "", labels = nothing)
    for (q, attr) in enumerate(attributes)
        key = base * attr
        haskey(x, key) || continue
        v   = x[key]
        lab = (labels === nothing ? attr : labels[q]) * ":"
        if v isa NamedTuple && keys(v) == (:min, :max, :mean, :sd)
            println(io, "  ", _pad(lab, 14), "  min=", _fmt(v.min),
                    "  max=", _fmt(v.max), "  mean=", _fmt(v.mean),
                    "  sd=", _fmt(v.sd))
        else
            println(io, "  ", _pad(lab, 20), " ",
                    _pad(_fmt(v), 15; left = false))
        end
    end
end

function Base.show(io::IO, ::MIME"text/plain", x::CLSPSummary)
    println(io, "Estimator Configuration:")
    _print(io, x, ("inverse", "r", "tolerance", "final", "alpha"), "",
           ("Generalized inverse", "Iterations (r)", "Tolerance",
            "Final correction", "Regularization (α)"))
    st = x["status"]
    if st !== nothing && st["retry"] !== nothing
        println(io, "  ", _pad("Step 2 retry:", 20), " ",
                _fmt(st["retry"], 15))
    end
    _print(io, x, ("x_bounds", "slack_sign", "scale", "n_fixed"), "",
           ("Bounds (x)", "Slack sign (S ≥ 0)", "Column scaling",
            "Fixed variables"))
    println(io, "\nNumerical Stability:")
    _print(io, x, ("kappaC", "kappaB", "kappaA", "rank"))
    if x["rmsa"] !== nothing
        _print(io, x, ("rmsa",))
        _print(io, x, ("i", "dkappaC", "dkappaB", "dkappaA", "dnrmse",
                       "dzhat", "dz", "dx"), "rmsa_")
    end
    println(io, "\nGoodness of Fit:")
    _print(io, x, ("r2_partial", "nrmse", "nrmse_partial"))
    _print(io, x, ("z_lower", "z_upper", "x_lower", "x_upper", "y_lower",
                   "y_upper"))
end
Base.show(io::IO, x::CLSPSummary) = show(io, MIME"text/plain"(), x)
# an extra line to even the total number
