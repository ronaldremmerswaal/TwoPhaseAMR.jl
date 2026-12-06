# Viscous Kelvin–Helmholtz benchmark: the one- and two-velocity models against the
# two-fluid Orr–Sommerfeld reference under mesh refinement (README.md). From the
# repository root, in the benchmark environment:
#
#   julia --project=benchmark benchmark/viscous_kh/run.jl [options]
#
#   --cases=a,b,...        r1_thin, r10_thin, r1_thick, r10_thick (default all)
#   --methods=a,b,...      one, nodrag, drag (default all; see simulation.jl)
#   --resolutions=16,32    interface resolutions λ/h (default 16,32,64; the REPORT
#                          ladder adds 128, 256 for the thin cases and 512 for r10_thin)
#   --offsets=0,0.5        grid-position offsets s: the interface s cells above a
#                          grid line (default 0,0.25,0.5)
#   --output=DIR           runs, references and tables (default benchmark/viscous_kh/output)
#   --skip-existing        keep runs whose output exists
#   --analyze              only rewrite the tables from the existing runs
#   --verify               verify the Orr–Sommerfeld solver against published values
#   --reference-checks     recompute the references with their discretisation checks
#
# Writes <output>/results.toml and <output>/results.md (per case, λ/h and method the
# mean, worst and spread of the errors over the offsets; and verify_reference.txt,
# reference_checks.txt). The time series of every run are in <output>/runs/.
using TwoPhaseAMR, LinearAlgebra, Printf, TOML
using SpecialFunctions: erf
BLAS.set_num_threads(1)

include("cases.jl")
include("reference.jl")
include("simulation.jl")
include("analysis.jl")

const OPTIONS = (
    "cases", "methods", "resolutions", "offsets", "output", "skip-existing", "analyze",
    "verify", "reference-checks",
)

function parse_options(args)
    options = Dict{String, String}()
    for arg in args
        startswith(arg, "--") || error("unknown argument $arg")
        key, value = occursin('=', arg) ? split(arg[3:end], '='; limit = 2) : (arg[3:end], "")
        key in OPTIONS || error("unknown option --$key (options: $(join(OPTIONS, ", ")))")
        options[key] = value
    end
    return options
end

parse_list(f, text) = [f(strip(item)) for item in split(text, ',') if !isempty(strip(item))]

function main(args)
    options = parse_options(args)
    output = get(options, "output", "")
    output = isempty(output) ? joinpath(@__DIR__, "output") : output
    mkpath(output)
    if haskey(options, "verify")
        path = joinpath(output, "verify_reference.txt")
        rows = open(path, "w") do io
            verify_reference(io)
        end
        println("| check | published | this solver |\n|---|---|---|")
        foreach(r -> println("| ", join(r, " | "), " |"), rows)
        println("Details: ", path)
    end
    cases = [CASES[name] for name in parse_list(String, get(options, "cases", join(CASE_ORDER, ',')))]
    methods = kh_method.(parse_list(String, get(options, "methods", join((m.name for m in METHODS), ','))))
    resolutions = parse_list(x -> parse(Int, x), get(options, "resolutions", "16,32,64"))
    offsets = parse_list(x -> parse(Float64, x), get(options, "offsets", "0,0.25,0.5"))
    if haskey(options, "reference-checks")
        open(joinpath(output, "reference_checks.txt"), "w") do io
            for c in cases
                case_reference(c; output, checks = true, io)
            end
        end
        print(read(joinpath(output, "reference_checks.txt"), String))
    end
    @printf(
        "Viscous KH: cases %s, methods %s, λ/h %s, offsets %s, Julia %s, %d thread(s)\n",
        join((c.name for c in cases), ","), join((m.name for m in methods), ","),
        join(resolutions, ","), join(offsets, ","), VERSION, Threads.nthreads(),
    )
    flush(stdout)
    for c in cases
        case_reference(c; output)   # computed once, then cached
    end
    if !haskey(options, "analyze")
        skip_existing = haskey(options, "skip-existing")
        for c in cases, n in resolutions, m in methods, offset in offsets
            run_case(c, m, n; output, offset, skip_existing)
        end
    end
    results, references = collect_results(cases, methods, resolutions; output, offsets)
    println("Results: ", write_results_toml(joinpath(output, "results.toml"), results, references))
    markdown = write_results_markdown(joinpath(output, "results.md"), results, references, cases, methods, resolutions)
    println("Tables:  ", markdown)
    return all(e -> e.complete, values(results))
end

abspath(PROGRAM_FILE) == (@__FILE__) && exit(main(ARGS) ? 0 : 1)
