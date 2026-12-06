# Is the grid-position dependence of a case a capillary effect? Runs the case with its
# surface tension (We = 2) and without (We = ∞, σ = 0; no reference) at the offsets
# s = 0, ¼, ½ and prints |η̂(t)|/|η̂(0)| at T/3, 2T/3 and T and the phase of η̂(T).
#
#   julia --project=benchmark -t 12 benchmark/viscous_kh/lab/no_surface_tension.jl [case] [λ/h] [methods]
#
# Default: r1_thick at λ/h = 128 with the methods one and drag.
include(joinpath(@__DIR__, "..", "run.jl"))

"Case `c` with the Weber number `weber` (Inf: no surface tension)."
function with_weber(c::KHCase, weber)
    fields = fieldnames(KHCase)
    return KHCase(; merge(NamedTuple{fields}(map(f -> getfield(c, f), fields)), (; weber))...)
end

function position_runs(name, n, methods)
    println("| case | λ/h | method | We | s | |η̂|/|η̂(0)| at T/3 | at 2T/3 | at T | phase of η̂(T) |")
    println("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for m in methods, weber in (CASES[name].weber, Inf), s in (0.0, 0.25, 0.5)
        c = with_weber(CASES[name], weber)
        flow, observer = flow_case(c, m.model, n; offset = s, verbose = false)
        simulate!(flow, c.final_time; observer)
        t, η = observer.times, observer.eta
        at(τ) = abs(η[argmin(abs.(t .- τ))]) / c.amplitude
        T = c.final_time
        @printf(
            "| %s | %d | %s | %g | %g | %.4g | %.4g | %.4g | %+.4f |\n",
            name, n, m.label, weber, s, at(T / 3), at(2T / 3), at(T), angle(η[end]),
        )
        flush(stdout)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    name = length(ARGS) >= 1 ? ARGS[1] : "r1_thick"
    n = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 128
    methods = kh_method.(split(length(ARGS) >= 3 ? ARGS[3] : "one,drag", ','))
    position_runs(name, n, methods)
end
