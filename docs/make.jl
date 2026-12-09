using Documenter
using CLSPModels

makedocs(;
    sitename = "CLSPModels.jl",
    authors = "Ilya Bolotov",
    modules = [CLSPModels],
    repo = Remotes.GitHub("econcz", "CLSPModels.jl"),
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://econcz.github.io/CLSPModels.jl",
        edit_link = "main",
        size_threshold = 400 * 2^10,
    ),
    pages = [
        "Home" => "index.md",
        "How CLSP Works" => "method.md",
        "Examples" => "examples.md",
        "User Reference" => "reference.md",
        "Troubleshooting and Limitations" => "troubleshooting.md",
        "Differences and Changes" => "versions.md",
        "Citing and License" => "citing.md",
        "API" => "api.md",
    ],
    checkdocs = :exports,
)

deploydocs(;
    repo = "github.com/econcz/CLSPModels.jl",
    devbranch = "main",
)
