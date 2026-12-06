# Errors of the viscous Kelvin–Helmholtz runs against the linear reference, and the
# TOML and Markdown output of run.jl (README.md, "Measures").

function read_series(path)
    meta = Dict{String, String}()
    t, η = Float64[], ComplexF64[]
    for line in eachline(path)
        if startswith(line, "#")
            for kv in split(line[2:end])
                occursin('=', kv) || continue
                k, v = split(kv, '='; limit = 2)
                meta[k] = v
            end
        elseif !startswith(line, "t,")
            a = parse.(Float64, split(line, ','))
            push!(t, a[1])
            push!(η, complex(a[2], a[3]))
        end
    end
    return (; meta, t, η)
end

function read_table(path)
    lines = collect(eachline(path))
    header = split(lines[1], ',')
    data = [parse.(Float64, split(l, ',')) for l in lines[2:end]]
    return Dict(h => [d[j] for d in data] for (j, h) in enumerate(header))
end

"Unwrapped phase of a complex series."
function unwrapped_phase(η)
    φ = angle.(η)
    for j in 2:length(φ)
        φ[j] -= 2pi * round((φ[j] - φ[j - 1]) / 2pi)
    end
    return φ
end

"Least-squares slope of y(t) over t ∈ [a, b]."
function slope(t, y, a, b)
    idx = findall(τ -> a - 1.0e-12 <= τ <= b + 1.0e-12, t)
    tt, yy = t[idx], y[idx]
    tm, ym = sum(tt) / length(tt), sum(yy) / length(yy)
    return sum((tt .- tm) .* (yy .- ym)) / sum((tt .- tm) .^ 2)
end

"Growth rate and phase speed fitted over the window [a, b]: η̂ ∝ exp(s t − i ω_r t)."
function fit(t, η, a, b)
    s = slope(t, log.(abs.(η)), a, b)
    ωr = -slope(t, unwrapped_phase(η), a, b)
    return s, ωr / WAVENUMBER
end

"Linear interpolation of the complex reference at time τ (log-amplitude and phase)."
function interpolate_reference(ref, τ)
    j = clamp(searchsortedlast(ref.t, τ), 1, length(ref.t) - 1)
    θ = (τ - ref.t[j]) / (ref.t[j + 1] - ref.t[j])
    la = (1 - θ) * log(abs(ref.η[j])) + θ * log(abs(ref.η[j + 1]))
    ph = unwrapped_phase(ref.η[j:(j + 1)])
    return exp(la + im * ((1 - θ) * ph[1] + θ * ph[2]))
end

"Fit window of the growth rate and phase speed."
fit_window(c::KHCase) = (c.final_time / 3, c.final_time)

"RMS deviation over the rows with |y| ≤ band of the x-averaged tangential velocity
at T from the exact base profile (each phase on its own side)."
function profile_error(c::KHCase, prof)
    base = base_flow(c)
    T = c.final_time
    y = prof["y"]
    u = haskey(prof, "u") ? prof["u"] : [yy < 0 ? ul : ug for (yy, ul, ug) in zip(y, prof["u_liquid"], prof["u_gas"])]
    idx = findall(yy -> abs(yy) <= c.band, y)
    exact = [base_profile(base, yy < 0 ? -1 : 1, yy, T)[1] for yy in y[idx]]
    return sqrt(sum(abs2, u[idx] .- exact) / length(idx))
end

"Largest x-averaged phase-velocity jump u_g − u_l over the rows carrying both phases."
function interface_jump(prof)
    haskey(prof, "u_liquid") || return NaN
    both = findall(j -> isfinite(prof["u_liquid"][j]) && isfinite(prof["u_gas"][j]), eachindex(prof["y"]))
    isempty(both) && return NaN
    return maximum(prof["u_gas"][both] .- prof["u_liquid"][both])
end

"""
    case_errors(c, m, n, ref; output, offset = 0) -> NamedTuple or nothing

Errors of the run of case `c` with method `m` at λ/h = n and grid-position offset
`offset` (nothing if the run is missing or incomplete): growth-rate error
(relative), phase-speed error (absolute, units of ΔU), complex amplitude error
|η̂(T) − η̂_ref(T)|/|η̂_ref(T)|, the profile error and the largest phase-velocity
jump at T, and the cost.
"""
function case_errors(c::KHCase, m::KHMethod, n, ref; output, offset = 0.0)
    path = joinpath(output, "runs", run_label(c, m, n, offset) * ".csv")
    isfile(path) || return nothing
    run = read_series(path)
    complete = get(run.meta, "failed", "no") == "no" && run.t[end] >= c.final_time - 1.0e-9
    a, b = fit_window(c)
    s_ref, c_ref = fit(ref.t, ref.η, a, b)
    prof = read_table(replace(path, ".csv" => "_profile.csv"))
    steps = parse(Int, run.meta["steps"])
    cost = (;
        cells = parse(Int, run.meta["cells"]), steps, wall = parse(Float64, run.meta["wall"]),
        iterations = haskey(run.meta, "iterations") ? parse(Int, run.meta["iterations"]) / max(steps, 1) : NaN,
        t_end = run.t[end],
    )
    if !complete
        return (;
            complete, growth = NaN, growth_err = NaN, speed_err = NaN, amp_err = NaN,
            amp_ratio = NaN, profile_err = NaN, jump = NaN, growth_ref = s_ref, speed_ref = c_ref,
            cost...,
        )
    end
    s, cr = fit(run.t, run.η, a, b)
    ηT = run.η[end]
    ηT_ref = interpolate_reference(ref, run.t[end])
    return (;
        complete, growth = s, growth_err = abs(s - s_ref) / s_ref, speed_err = abs(cr - c_ref),
        amp_err = abs(ηT - ηT_ref) / abs(ηT_ref), amp_ratio = abs(ηT) / abs(ηT_ref),
        profile_err = profile_error(c, prof), jump = interface_jump(prof),
        growth_ref = s_ref, speed_ref = c_ref, cost...,
    )
end

const TABLE_METRICS = (
    (:growth_err, "growth-rate error (relative, fit over [T/3, T])"),
    (:amp_err, "η̂(T) error |η̂ − η̂_ref|/|η̂_ref| (amplitude and phase)"),
    (:amp_ratio, "|η̂(T)|/|η̂_ref(T)|"),
    (:speed_err, "phase-speed error (units of ΔU)"),
    (:jump, "largest x-averaged phase-velocity jump at T (units of ΔU)"),
    (:profile_err, "RMS error of the x-averaged tangential velocity over |y| ≤ band at T"),
    (:steps, "time steps"),
    (:wall, "wall-clock time [s]"),
    (:iterations, "Krylov iterations per projection"),
)

format_metric(name, x) = isnan(x) ? "–" : name === :steps ? string(round(Int, x)) :
    name in (:wall, :iterations) ? @sprintf("%.1f", x) : @sprintf("%.3g", x)

"""
    collect_results(cases, methods, resolutions; output, offsets = (0.0,)) -> (results, references)

Errors of every requested run that exists, keyed by (case, method, n, offset), and
the references' fitted growth rate and phase speed per case.
"""
function collect_results(cases, methods, resolutions; output, offsets = (0.0,))
    results = Dict{Tuple{String, String, Int, Float64}, Any}()
    references = Dict{String, Any}()
    for c in cases
        ref = case_reference(c; output)
        a, b = fit_window(c)
        s_ref, c_ref = fit(ref.t, ref.η, a, b)
        references[c.name] = (; growth = s_ref, speed = c_ref, sheet = vortex_sheet_frequency(c))
        for m in methods, n in resolutions, s in offsets
            e = case_errors(c, m, n, ref; output, offset = s)
            isnothing(e) || (results[(c.name, m.name, n, Float64(s))] = e)
        end
    end
    return results, references
end

"Offsets present in `results` for case `c`, method `m` and λ/h = `n`."
run_offsets(results, c, m, n) = sort!([key[4] for key in keys(results) if key[1:3] == (c.name, m.name, n)])

"""Mean, worst (largest) and spread (largest − smallest) of metric `name` over the
grid-position offsets of the complete runs of (c, m, n); nothing without any."""
function ensemble(results, c, m, n, name)
    values = Float64[]
    for s in run_offsets(results, c, m, n)
        e = results[(c.name, m.name, n, s)]
        e.complete && push!(values, getfield(e, name))
    end
    isempty(values) && return nothing
    return (; mean = sum(values) / length(values), worst = maximum(values), spread = maximum(values) - minimum(values), count = length(values))
end

function run_metadata()
    revision = try
        readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`)
    catch
        "unknown"
    end
    return Dict{String, Any}("julia_version" => string(VERSION), "threads" => Threads.nthreads(), "revision" => revision)
end

function write_results_toml(path, results, references)
    data = Dict{String, Any}("meta" => run_metadata())
    ref = Dict{String, Any}()
    for (name, r) in references
        ref[name] = Dict("growth" => r.growth, "speed" => r.speed, "sheet_growth" => imag(r.sheet))
    end
    data["reference"] = ref
    flat = Dict{String, Any}()
    for ((case, method, n, s), e) in results
        prefix = "$case/n$n/s$s/$method/"
        for (name, _) in TABLE_METRICS
            value = getfield(e, name)
            flat[prefix * string(name)] = value isa Integer ? value : Float64(value)
        end
        flat[prefix * "complete"] = e.complete
    end
    for (case, method, n) in unique(key[1:3] for key in keys(results)), name in SUMMARY_METRICS
        c, m = CASES[case], kh_method(method)
        stats = ensemble(results, c, m, n, name)
        isnothing(stats) && continue
        for field in (:mean, :worst, :spread, :count)
            flat["$case/n$n/$method/$name/$field"] = getfield(stats, field)
        end
    end
    data["results"] = flat
    open(path, "w") do io
        println(io, "# Viscous Kelvin–Helmholtz benchmark (benchmark/viscous_kh/run.jl).")
        println(io, "# Keys of [results]: <case>/n<λ/h>/s<offset>/<method>/<metric> for every run,")
        println(io, "# <case>/n<λ/h>/<method>/<metric>/{mean,worst,spread,count} over the offsets.")
        TOML.print(io, data; sorted = true)
    end
    return path
end

"Table cell of metric `name` for case `c`, method `m`, λ/h = `n`, offset `s` (empty if not run)."
function metric_cell(results, c, m, n, s, name)
    e = get(results, (c.name, m.name, n, s), nothing)
    isnothing(e) && return ""
    name === :jump && m.model isa OneVelocityModel && return "–"
    return e.complete ? format_metric(name, getfield(e, name)) : "fail@t=$(@sprintf("%.3g", e.t_end))"
end

"""Summary cell: mean / worst / spread over the offsets (one value for a single
offset), with the method's offsets if they differ from the row's `offsets`."""
function ensemble_cell(results, c, m, n, name, offsets)
    name === :jump && m.model isa OneVelocityModel && return "–"
    own = run_offsets(results, c, m, n)
    isempty(own) && return ""
    stats = ensemble(results, c, m, n, name)
    cell = isnothing(stats) ? "fail" : stats.count == 1 ? format_metric(name, stats.mean) :
        join((format_metric(name, stats.mean), format_metric(name, stats.worst), format_metric(name, stats.spread)), " / ")
    return own == offsets ? cell : cell * " (s = " * join((@sprintf("%g", s) for s in own), ", ") * ")"
end

const SUMMARY_METRICS = (:growth_err, :amp_err, :speed_err, :jump)

function write_results_markdown(path, results, references, cases, methods, resolutions)
    open(path, "w") do io
        meta = run_metadata()
        println(io, "# Viscous Kelvin–Helmholtz results\n")
        println(io, "Julia ", meta["julia_version"], ", ", meta["threads"], " thread(s), revision ", meta["revision"], ".\n")
        present = [m for m in methods if any(key -> key[2] == m.name, keys(results))]
        if !isempty(present)
            println(io, "## Summary\n")
            println(io, "Each cell: mean / worst / spread over the grid-position offsets s of the run (the interface s cells above a grid line; offsets in the last column), a single value where only one offset ran.\n")
            for (name, description) in TABLE_METRICS
                name in SUMMARY_METRICS || continue
                println(io, "**", description, "**\n")
                println(io, "| case | λ/h | δ0_l/h | δ0_g/h | ", join((m.label for m in present), " | "), " | s |")
                println(io, "|---|---:|---:|---:|", repeat("---:|", length(present)), "---|")
                for c in cases, n in resolutions
                    offsets = sort!(unique(s for m in present for s in run_offsets(results, c, m, n)))
                    isempty(offsets) && continue
                    cells = (ensemble_cell(results, c, m, n, name, offsets) for m in present)
                    δ0 = initial_thicknesses(c) .* n
                    @printf(io, "| %s | %d | %.3g | %.3g | %s | %s |\n", c.name, n, δ0..., join(cells, " | "), join((@sprintf("%g", s) for s in offsets), ", "))
                end
                println(io)
            end
        end
        for c in cases
            r = references[c.name]
            δ0, δT = initial_thicknesses(c), layer_thicknesses(c, c.final_time)
            @printf(
                io, "## %s — ρ_l/ρ_g = %g, ν_g/ν_l = %g, Re = %g, δ0_l = 1/%d, δ0_g = 1/%d, T = %g, δ(T) = %.2f δ0\n\n",
                c.name, c.density[1] / c.density[2], c.viscosity_ratio, c.reynolds,
                round(Int, 1 / δ0[1]), round(Int, 1 / δ0[2]), c.final_time, δT[2] / δ0[2],
            )
            @printf(
                io, "Reference (OS initial-value problem, fit over [T/3, T]): growth %.4f, phase speed %+.4f; vortex sheet (Lamb): growth %.4f.\n\n",
                r.growth, r.speed, imag(r.sheet),
            )
            case_methods = [m for m in methods if any(key -> key[1] == c.name && key[2] == m.name, keys(results))]
            isempty(case_methods) && continue
            rows = sort!(unique((key[3], key[4]) for key in keys(results) if key[1] == c.name && key[3] in resolutions))
            for (name, description) in TABLE_METRICS
                name === :jump && all(m -> m.model isa OneVelocityModel, case_methods) && continue
                println(io, "**", description, "**\n")
                println(io, "| λ/h | δ0_l/h | δ0_g/h | s | ", join((m.label for m in case_methods), " | "), " |")
                println(io, "|---:|---:|---:|---:|", repeat("---:|", length(case_methods)))
                for (n, s) in rows
                    cells = (metric_cell(results, c, m, n, s, name) for m in case_methods)
                    @printf(io, "| %d | %.3g | %.3g | %g | %s |\n", n, (δ0 .* n)..., s, join(cells, " | "))
                end
                println(io)
            end
        end
    end
    return path
end
