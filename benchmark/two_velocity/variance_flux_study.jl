# Studies of the opt-in unresolved variance flux on FluxMimeticProjection.
#
# Run from the repository root (one Julia process reuses the compiled code):
#   julia --project=benchmark -t1 benchmark/two_velocity/variance_flux_study.jl \
#       [--out=DIR] [--khref=REFDIR] [--ns=16,32] [viscous inviscid inclined drops rotating lgpi]
#
# The `viscous` study uses the four benchmark/viscous_kh cases and the
# interface offsets {0, 0.25, 0.5, 0.75} cells. `--khref` points to the
# directory holding the cached `<case>-ref.csv` Orr--Sommerfeld histories; if
# absent they are recomputed and cached under `<out>/viscous-reference/`.
# Tables are printed to stdout and written as tab-separated files in `--out`

module VarianceFluxStudy

using TwoPhaseAMR, LinearAlgebra, Printf, SparseArrays, Statistics

const TP = TwoPhaseAMR
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))

include(joinpath(@__DIR__, "..", "viscous_kh", "flux_comparison.jl"))
include(joinpath(@__DIR__, "inclined.jl"))
include(joinpath(@__DIR__, "rotating_drop.jl"))
include(joinpath(ROOT, "examples", "17_lgpi", "lgpi.jl"))

function write_table(io, out, name, header, rows)
    lines = String[]
    push!(lines, join(header, '\t'))
    for row in rows
        push!(lines, join(row, '\t'))
    end
    text = join(lines, '\n') * '\n'
    print(io, text)
    write(joinpath(out, name * ".tsv"), text)
    return nothing
end

# ------------------------------------------------------------------ (a) viscous KH

"Flow with the mesh and both free-slip walls moved down by `offset` cells."
function kh_offset_flow(c, n, mode, offset, model; velocity = nothing)
    h = WAVELENGTH / n
    mesh = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (8, 8), periodic = (true, false),
        origin = (0.0, -c.height - offset * h), extent = (WAVELENGTH, 2c.height),
    )
    interface = InterfaceField(
        mesh, (x, y) -> y - WAVE_AMPLITUDE * cos(WAVENUMBER * x); lipschitz = 1,
    )
    physics = TwoPhase(
        interface; density = c.density, dynamic_viscosity = dynamic_viscosities(c),
        surface_tension = surface_tension(c),
    )
    numerics = NavierStokesOptions(advection = AdvectionOptions(scheme = SymmetryPreserving()))
    field = isnothing(velocity) ? initial_velocity(c, mode, model, h) : velocity
    return FlowSimulation(
        mesh, physics; velocity_model = model, boundary = FreeSlip(), numerics,
        velocity = field,
    )
end

function kh_reference(c, out, khref)
    times = 0.0:0.1:c.final_time
    paths = if !isnothing(khref)
        [joinpath(khref, "$(c.name)-ref.csv")]
    else
        [joinpath(out, "viscous-reference", "$(c.name)-ref.csv")]
    end
    path = ""
    for candidate in paths
        if isfile(candidate)
            path = candidate
            break
        end
    end
    if !isempty(path)
        data = read_reference(path)
        length(data.η) == length(times) && return data.η
    end
    target = paths[end]
    mkpath(dirname(target))
    η = reference_history(c; times, dt = REFERENCE_DT).eta ./ c.amplitude
    write_reference(target, times, η)
    return η
end

function study_viscous(out; khref = nothing, ns = (16, 32))
    cache = joinpath(out, "viscous-cache")
    function history(c, n, mode, offset, model, method, times)
        path = joinpath(cache, "$(c.name)-n$n-$method-o$offset.csv")
        if isfile(path)
            lines = readlines(path)
            if length(lines) == length(times)
                return ComplexF64[
                    complex(parse.(Float64, split(line, ','))...) for line in lines
                ]
            end
        end
        flow = kh_offset_flow(c, n, mode, offset, model)
        η = comparison_history(devnull, flow, c, n, times)
        mkpath(cache)
        open(path, "w") do io
            for z in η
                println(io, real(z), ',', imag(z))
            end
        end
        return η
    end
    offsets = (0.0, 0.25, 0.5, 0.75)
    methods = (
        "flux", "flux_geometric", "flux_geometric_general",
        "layer", "one", "variance", "variance_general",
    )
    rows = Vector{Vector{String}}()
    io = stdout
    println(io, "\n=== (a) viscous KH, offset-averaged waveform errors (vs OS reference) ===")
    flush(io)
    for name in CASE_ORDER
        c = CASES[name]
        times = 0.0:0.1:c.final_time
        ref = kh_reference(c, out, khref)
        p = reference_problem(c; N = c.collocation[1], stretch = c.collocation[2])
        _, X = leading_mode(p, base_flow(c))
        mode = ModeProfile(p, WAVE_AMPLITUDE * X)
        for n in ns
            histories = Dict{String, Vector{Vector{ComplexF64}}}()
            for method in methods
                histories[method] = Vector{Vector{ComplexF64}}()
            end
            for offset in offsets
                for method in methods
                    println(io, "  viscous $name n=$n offset=$offset method=$method")
                    flush(io)
                    model = comparison_model(method)
                    η = history(c, n, mode, offset, model, method, times)
                    push!(histories[method], η)
                end
            end
            scale = norm(ref)
            for method in methods
                vals = [sqrt(sum(abs2.(η .- ref))) / scale for η in histories[method]]
                meanE = mean(vals)
                per = join([string(round(v; sigdigits = 4)) for v in vals], ",")
                push!(rows, [name, string(n), method, string(round(meanE; sigdigits = 4)), per])
            end
            matched = (
                ("variance", "flux_geometric"),
                ("variance_general", "flux_geometric_general"),
                ("variance", "flux"),
                ("variance", "layer"),
                ("variance", "one"),
            )
            for (active, baseline) in matched
                d = mean(
                    sqrt(sum(abs2.(ηv .- ηb))) / scale
                    for (ηv, ηb) in zip(histories[active], histories[baseline])
                )
                push!(rows, [
                    name, string(n), "$active-vs-$baseline",
                    string(round(d; sigdigits = 4)), "",
                ])
            end
        end
    end
    header = ["case", "n", "method", "offset-averaged_Eeta", "per_offset_Eeta_0_025_05_075"]
    write_table(io, out, "viscous_summary", header, rows)
    return nothing
end

# ------------------------------------------------------------------ (b) inviscid KH

function sheet_velocities(c, base, m, h, resolution)
    η(x) = real(m.eta * cis(WAVENUMBER * x))
    thin, sharp = base_flow(base), base_flow(c)
    function phase_velocity(phase)
        return (x, y, t, axis) -> begin
            e = η(x)
            lo, hi = y - h / 2, y + h / 2
            s = clamp(e, lo, hi)
            a, b = phase == 1 ? (lo, s) : (s, hi)
            b - a > 1.0e-9 * h || return 0.0
            total = phase_integral(base, m, phase, axis, x, a, b, resolution)
            if axis == 1
                U, δ = thin.U∞[phase], thin.δ0[phase]
                total += e * U * (erf(b / δ) - erf(a / δ)) - erf_integral(U, δ, a, b)
                total += erf_integral(sharp.U∞[phase], sharp.δ0[phase], a - e, b - e)
            end
            return total / (b - a)
        end
    end
    return (phase_velocity(1), phase_velocity(2))
end

function growth_rate(times, η)
    idx = findall(>=(0.5), times)
    t, y = times[idx], log.(abs.(η[idx]))
    tm, ym = sum(t) / length(t), sum(y) / length(y)
    return sum((t .- tm) .* (y .- ym)) / sum(abs2, t .- tm)
end

function study_inviscid(out; ns = (16, 32))
    base = CASES["r1_thin"]
    rows = Vector{Vector{String}}()
    io = stdout
    println(io, "\n=== (b) inviscid KH growth rate ===")
    flush(io)
    configurations = (("vortex-sheet", 1.0e-7), ("erf-dh-1/8", 1.0 / 128))
    offsets = (0.0, 0.25)
    for (label, δ) in configurations
        ν = 1.0e-13
        c = KHCase(;
            name = "frozen", density = base.density, thickness = δ,
            reynolds = δ / ν, final_time = base.final_time,
        )
        times = 0.0:0.1:c.final_time
        # The eigenmode is the unit-interface mode of inviscid.jl (r1_thin).
        p2 = reference_problem(base; N = base.collocation[1], stretch = base.collocation[2])
        _, X2 = leading_mode(p2, base_flow(base))
        mode = ModeProfile(p2, WAVE_AMPLITUDE * X2)
        U = (-far_velocities(c)[1], far_velocities(c)[2])
        σ = surface_tension(c)
        reference = if δ < 1 / 256
            imag(lamb_frequency(; ρ = c.density, U, σ))
        else
            vals = [imag(thin_layer_frequency(; ρ = c.density, U, σ, δ, ν = νr)[2])
                for νr in (7.8125e-7, 7.8125e-8)]
            mean(vals)
        end
        models = (
            "flux-geometric" => TwoVelocityModel(
                FluxMimeticProjection(; fitted_residual = :geometric), InterphaseDrag(),
            ),
            "variance" => TwoVelocityModel(
                FluxMimeticProjection(; fitted_residual = :geometric, variance_flux = true),
                InterphaseDrag(),
            ),
        )
        for n in ns, offset in offsets
            h = WAVELENGTH / n
            velocity = δ < 1 / 256 ?
                sheet_velocities(c, base, mode, h, base.thickness / 2) : nothing
            for (method, model) in models
                flow = kh_offset_flow(c, n, mode, offset, model; velocity)
                η = comparison_history(devnull, flow, c, n, times)
                rate = growth_rate(collect(times), η)
                push!(rows, [
                    label, string(n), string(offset), method,
                    string(round(rate; digits = 4)),
                    string(round(reference; digits = 4)),
                    string(round((rate - reference) / reference * 100; digits = 1)),
                ])
            end
        end
    end
    write_table(io, out, "inviscid_summary",
        ["setup", "n", "offset", "method", "growth_rate", "reference_rate", "rate_error_pct"], rows)
    return nothing
end

# ------------------------------------------------------------------ (c) inclined ~30 deg

function study_inclined(out; ns = (16, 32))
    rows = Vector{Vector{String}}()
    io = stdout
    println(io, "\n=== (c) inclined interface (~30 deg) ===")
    flush(io)
    models = (
        "flux" => FluxMimeticProjection(),
        "variance" => FluxMimeticProjection(; fitted_residual = :geometric, variance_flux = true),
    )
    for n in ns, (name, projection) in models
        result = InclinedKH.run(projection; n = n)
        lastrow = last(result)
        gain = hypot(lastrow.gain_re, lastrow.gain_im)
        phase = atan(lastrow.gain_im, lastrow.gain_re)
        thickness = hypot(lastrow.thickness_gain_re, lastrow.thickness_gain_im)
        maxdiv = maximum(abs(r.divergence) for r in result)
        push!(rows, [
            string(n), name, string(round(lastrow.time; sigdigits = 4)),
            string(round(gain; sigdigits = 5)), string(round(lastrow.theory; sigdigits = 5)),
            string(round(phase; sigdigits = 5)), string(round(thickness; sigdigits = 4)),
            string(round(maxdiv; sigdigits = 3)),
            string(round(lastrow.mass_drift; sigdigits = 3)),
        ])
    end
    write_table(io, out, "inclined_summary",
        ["n", "method", "final_time", "gain", "theory", "phase_rad", "thickness_gain",
            "max_divergence", "mass_drift"], rows)
    return nothing
end

# ------------------------------------------------------------------ (d) 1000:1 drops

mutable struct DropObserver <: AbstractObserver
    shift::NTuple{2, Float64}
    probe_dt::Float64
    times::Vector{Float64}
    raw::Vector{Float64}
    resolved::Vector{Float64}
    energy::Vector{Float64}
    activity_steps::Int
    activity_nnz_max::Int
    activity_nnz_sum::Int
    activity_abs_max::Float64
end
DropObserver(shift = (0.0, 0.0), probe_dt = DT) = DropObserver(
    shift, probe_dt, Float64[], Float64[], Float64[], Float64[],
    0, 0, 0, 0.0,
)

# Diagnostic activity of the opt-in variance matrix on the current state.
# Use a throwaway operator rather than refreshing the flow's own workspace.
function drop_var_activity(state, dt)
    interface = state.interface
    mesh = interface.mesh
    density = state.solver.two_phase.density
    op = TP.WetProjection.assemble(
        interface; density,
        projection = FluxMimeticProjection(; fitted_residual = :geometric),
    )
    nf = length(mesh.faces)
    u = zeros(2nf)
    TP._aperture_gather!(u, op, state.velocity)
    S = TP._variance_flux_momentum(op, u, interface, dt)
    nz = nnz(S)
    amax = nz > 0 ? maximum(abs, nonzeros(S)) : 0.0
    return nz, amax
end

function drop_speeds(velocity, interface; shift = (0.0, 0.0))
    mesh = interface.mesh
    apertures = TP._current_phase_face_apertures!(interface)
    fields = velocity isa Tuple ? velocity : (velocity,)
    raw = resolved = 0.0
    for p in 1:length(fields), (i, face) in pairs(mesh.faces)
        a = fields isa Tuple ? apertures[p][i] : max(apertures[1][i], apertures[2][i])
        a > 0 || continue
        v = fields[p].interior[i]
        isfinite(v) || continue
        d = abs(v - shift[face.axis])
        raw = max(raw, d)
        c = (TP._conditional_fraction(interface, face.minus) +
            TP._conditional_fraction(interface, face.plus)) / 2
        0 < c < 1 && a > 0.05 && (resolved = max(resolved, d))
    end
    return raw, resolved
end

function TP.observe!(o::DropObserver, event::Symbol, state, info)
    event === :step || event === :initial || return nothing
    nz, amax = drop_var_activity(state, o.probe_dt)
    if event === :step
        push!(o.times, state.time)
        raw, resolved = drop_speeds(state.velocity, state.interface; shift = o.shift)
        push!(o.raw, raw)
        push!(o.resolved, resolved)
        push!(o.energy, diagnostic_value(KineticEnergy(), state))
        o.activity_steps += nz > 0
        o.activity_nnz_max = max(o.activity_nnz_max, nz)
        o.activity_nnz_sum += nz
        o.activity_abs_max = max(o.activity_abs_max, amax)
    end
    return nothing
end

function drop_flow(n, kind, projection)
    mesh = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (8, 8),
        periodic = kind == :translating ? (true, true) : (false, false),
    )
    circle = (x, y) -> hypot(x - 0.5, y - 0.5) - 0.2
    interface = InterfaceField(mesh, circle; lipschitz = 1)
    physics = TwoPhase(
        interface; density = (1000.0, 1.0), dynamic_viscosity = (0.0, 0.0),
        surface_tension = SurfaceTension(1.0; method = CGFM()),
    )
    if kind == :translating
        U = (0.5, 0.3)
        vel = (x, y, t, d) -> d == 1 ? U[1] : U[2]
        return FlowSimulation(
            mesh, physics; velocity_model = TwoVelocityModel(projection, InterphaseDrag()),
            velocity = (vel, vel), boundary = FreeSlip(),
        )
    end
    return FlowSimulation(
        mesh, physics; velocity_model = TwoVelocityModel(projection, InterphaseDrag()),
        boundary = FreeSlip(),
    )
end

function study_drops(out; ns = (16, 32), final_time = 0.2, nsteps = 40)
    rows = Vector{Vector{String}}()
    io = stdout
    println(io, "\n=== (d) 1000:1 drops: spurious velocity ===")
    flush(io)
    models = (
        "flux" => FluxMimeticProjection(),
        "variance" => FluxMimeticProjection(; fitted_residual = :geometric, variance_flux = true),
    )
    dt = final_time / nsteps
    for n in ns, kind in (:static, :translating)
        for (name, projection) in models
            flow = drop_flow(n, kind, projection)
            observer = DropObserver(kind == :translating ? (0.5, 0.3) : (0.0, 0.0), dt)
            result = simulate!(
                flow, final_time; dt, tolerance = 1.0e-9, max_cycles = 1000, observer,
            )
            # The diagnostic observer must leave the simulated state bitwise
            # untouched; compare against the same run without an observer.
            reference_flow = drop_flow(n, kind, projection)
            simulate!(
                reference_flow, final_time; dt, tolerance = 1.0e-9, max_cycles = 1000,
            )
            identical = all(
                isequal(flow.velocity[p].interior, reference_flow.velocity[p].interior)
                for p in 1:2
            )
            refs = TP._cell_references(flow.interface.mesh)
            identical &= all(
                TP._get(flow.pressure, r) == TP._get(reference_flow.pressure, r) for r in refs
            )
            identical || error("drop observer perturbed the $name $kind run at n=$n")
            late = observer.times .> final_time / 2
            late_res = maximum(observer.resolved[late]; init = 0.0)
            late_raw = maximum(observer.raw[late]; init = 0.0)
            push!(rows, [
                string(n), string(kind), name, string(round(late_res; sigdigits = 4)),
                string(round(late_raw; sigdigits = 4)),
                string(round(result.total_steps; sigdigits = 6)),
                string(round(TP.integrate(flow.interface) - pi * 0.2^2; sigdigits = 3)),
                string(observer.activity_steps),
                string(observer.activity_nnz_max),
                string(round(observer.activity_abs_max; sigdigits = 3)),
                string(identical),
            ])
        end
    end
    write_table(io, out, "drops_summary",
        ["n", "kind", "method", "late_resolved_speed", "late_raw_speed", "steps", "volume_error",
            "activity_steps", "max_activity_nnz", "max_activity_abs", "observer_identical"],
        rows)
    return nothing
end

# ------------------------------------------------------------------ (e) rotating drop

function study_rotating(out; ns = (8, 16), final_time = 0.65)
    rows = Vector{Vector{String}}()
    io = stdout
    println(io, "\n=== (e) rotating drop / circular KH mode 3 ===")
    flush(io)
    RotatingDrop.methods["variance"] =
        FluxMimeticProjection(; fitted_residual = :geometric, variance_flux = true)
    for n in ns, method in ("flux", "variance")
        r = RotatingDrop.trial(method, n, out; final_time, from = 0.15)
        push!(rows, [
            string(n), method, string(round(r.A; sigdigits = 5)),
            string(round(r.growth; sigdigits = 4)), string(round(r.theory; sigdigits = 4)),
            string(round(r.phase_error; sigdigits = 4)), string(r.steps),
            string(round(r.area; sigdigits = 6)),
        ])
    end
    write_table(io, out, "rotating_summary",
        ["cells_per_radius", "method", "target_amplitude_m3", "growth", "linear_growth",
            "phase_error_rad", "steps", "area"], rows)
    return nothing
end

# ------------------------------------------------------------------ (f) LGPI short run

function study_lgpi(out)
    rows = Vector{Vector{String}}()
    io = stdout
    println(io, "\n=== (f) scale-20 LGPI, max_level=2, final_time=0.05 ===")
    flush(io)
    models = (
        "flux" => FluxMimeticProjection(),
        "variance" => FluxMimeticProjection(; fitted_residual = :geometric, variance_flux = true),
    )
    for (name, projection) in models
        run = run_example(;
            scale = 20.0, max_level = 2, final_time = 0.0,
            velocity_model = TwoVelocityModel(projection, InterphaseDrag()),
            start_studio = nothing,
        )
        flow = run.flow
        V0 = TP.integrate(flow.interface)
        result = simulate!(flow, 0.05; tolerance = 1.0e-8, max_cycles = 1000)
        V1 = TP.integrate(flow.interface)
        wet = TP._current_phase_face_apertures!(flow.interface)
        nf = length(flow.interface.mesh.faces)
        finite = true
        maxspeed = 0.0
        fields = flow.velocity isa Tuple ? flow.velocity : (flow.velocity,)
        for p in eachindex(fields), f in 1:nf
            wet[p][f] > 0 || continue
            u = fields[p].interior[f]
            finite &= isfinite(u)
            isfinite(u) && (maxspeed = max(maxspeed, abs(u)))
        end
        push!(rows, [
            name, string(finite), string(round(V0; sigdigits = 8)),
            string(round(V1 - V0; sigdigits = 4)), string(round(maxspeed; sigdigits = 5)),
            string(result.total_steps),
        ])
    end
    write_table(io, out, "lgpi_summary",
        ["method", "finite", "V0", "volume_drift", "max_speed", "steps"], rows)
    return nothing
end

# ------------------------------------------------------------------ command line

function parse_ns(text)
    return Tuple(parse.(Int, split(text, ',')))
end

function main(args)
    BLAS.set_num_threads(1)
    out = joinpath(@__DIR__, "output", "variance_flux_study")
    khref = nothing
    ns = (16, 32)
    studies = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if startswith(a, "--out=")
            out = a[(length("--out=") + 1):end]
        elseif startswith(a, "--khref=")
            khref = a[(length("--khref=") + 1):end]
        elseif startswith(a, "--ns=")
            ns = parse_ns(a[(length("--ns=") + 1):end])
        else
            push!(studies, a)
        end
        i += 1
    end
    mkpath(out)
    isempty(studies) && append!(studies, ["viscous", "inviscid", "inclined", "drops", "rotating", "lgpi"])
    for study in studies
        if study == "viscous"
            study_viscous(out; khref, ns)
        elseif study == "inviscid"
            study_inviscid(out; ns)
        elseif study == "inclined"
            study_inclined(out; ns)
        elseif study == "drops"
            study_drops(out; ns)
        elseif study == "rotating"
            study_rotating(out)
        elseif study == "lgpi"
            study_lgpi(out)
        else
            error("unknown study $study; use viscous, inviscid, inclined, drops, rotating, lgpi")
        end
    end
    return nothing
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    VarianceFluxStudy.main(ARGS)
end
