using TwoPhaseAMR

Base.include(@__MODULE__, joinpath(@__DIR__, "circular_kh.jl"))

"""Ordered polar samples of PLIC segment midpoints about the drop centre."""
function radial_profile(segments)
    samples = map(segments) do (p, q)
        x, y = (p[1] + q[1]) / 2, (p[2] + q[2]) / 2
        (atan(y, x), hypot(x, y))
    end
    return sort!(samples; by = first)
end

"""Complex radius coefficient `∫(r(θ)-R)exp(-imθ)dθ/π` of a star-shaped PLIC interface."""
radius_mode(interface::InterfaceField, m, R = 1.0) =
    radius_mode(radial_profile(plic_segments(interface)), m, R)

function radius_mode(profile, m, R = 1.0)
    # The cyclic trapezoid weights by angle, not segment count or arclength.
    θprev, rprev = last(profile)
    zprev = (rprev - R) * cis(-m * θprev)
    θprev -= 2pi
    total = zero(zprev)
    for (θ, r) in profile
        z = (r - R) * cis(-m * θ)
        total += (θ - θprev) * (z + zprev)
        θprev, zprev = θ, z
    end
    return total / (2pi)
end

"""Fit a signed slope to log modal amplitude at the completed-step times in `[from,to]`."""
function fitted_growth(history; from = first(history.times), to = last(history.times))
    span = searchsortedfirst(history.times, from):searchsortedlast(history.times, to)
    length(span) >= 2 || throw(ArgumentError("the fit needs at least two samples"))
    tbar = sum(i -> history.times[i], span) / length(span)
    return sum(i -> (history.times[i] - tbar) * log(history.values[i]), span) /
        sum(i -> abs2(history.times[i] - tbar), span)
end

"""
    run_example(; mode=3, weber=15.0, density_ratio=2.0, amplitude=0.01,
                cells_per_radius=16, fine_halfwidth=1.5, final_time=0.65,
                velocity_model=TwoVelocityModel(CMDGFMProjection(), nothing), ...)

Seed a single *travelling eigenmode* of a unit disk with unit rim speed in a
quiescent exterior. `weber = ρ_inner U² R/σ`; `density_ratio = ρ_inner/ρ_outer`.
Lengths and times are in units of `R` and `R/U`. The calculation has no drag,
viscosity, gravity or imposed forcing. Only the initial data use the linear
solution; the nonlinear solver advances both phases and the free interface.
"""
function run_example(;
        mode = 3, weber = 15.0, density_ratio = 2.0, amplitude = 0.01,
        cells_per_radius = 16, fine_halfwidth = 1.5, final_time = 0.65,
        velocity_model = TwoVelocityModel(CMDGFMProjection(), nothing),
        start_studio = nothing, recorder_options = (;), kwargs...,
    )
    mode isa Integer && mode >= 1 || throw(ArgumentError("mode must be a positive integer"))
    isfinite(weber) && weber > 0 || throw(ArgumentError("weber must be finite and positive"))
    isfinite(density_ratio) && density_ratio > 0 || throw(ArgumentError("density_ratio must be finite and positive"))
    0 <= amplitude < 0.1 || throw(ArgumentError("amplitude must lie in [0, 0.1)"))
    n = cells_per_radius
    n isa Integer && n >= 4 && iseven(n) || throw(ArgumentError("cells_per_radius must be even and at least 4"))
    1 + amplitude <= fine_halfwidth <= 4 || throw(ArgumentError("fine_halfwidth must contain the initial disk and fit in the box"))
    density = (1.0, inv(density_ratio))
    σ = inv(weber)
    ω = first(CircularKH.frequencies(mode, 1.0, 1.0, density, σ))
    seed = amplitude * cispi(1 / 4)
    levelset(x, y) = hypot(x, y) - 1 - amplitude * cos(mode * atan(y, x) + pi / 4)

    # Resolve the entire rotating core and a buffer at the stated h = 1/n.
    # The outer mesh is twice as coarse and co-refined in a resolution study.
    mesh = BlockTreeMesh(;
        base_mesh = (4n, 4n), block_size = (8, 8), max_level = 1,
        origin = (-4.0, -4.0), extent = (8.0, 8.0), periodic = (false, false),
        refine = (key, origin, extent) -> key.level == 0 &&
            all(j -> origin[j] < fine_halfwidth && origin[j] + extent[j] > -fine_halfwidth, 1:2),
    )
    interface = InterfaceField(mesh, levelset)
    # Gradients of the regular z^m and decaying 1/conj(z)^m potentials,
    # continued across the interface to the staggered faces. Do not evaluate
    # the exterior singularity (or the growing interior polynomial) far into
    # the absent phase. The margin includes a whole staggered dual cell.
    liquid_max2, gas_min2 = (1 + amplitude + 1 / n)^2, (1 - amplitude - 1 / n)^2
    function liquid(x, y, t, axis)
        z = complex(x, y)
        v = abs2(z) > liquid_max2 ? 0.0im : -im * (ω - mode) * seed * z^(mode - 1)
        return axis == 1 ? -y + real(v) : x - imag(v)
    end
    function gas(x, y, t, axis)
        z = complex(x, y)
        abs2(z) < gas_min2 && return 0.0
        v = -im * ω * seed / conj(z)^(mode + 1)
        return axis == 1 ? real(v) : imag(v)
    end
    function pressure(x, y)
        z = complex(x, y)
        if levelset(x, y) <= 0
            return σ + density[1] * (
                (abs2(z) - 1) / 2 +
                    real((ω - mode) * (ω - mode + 2) * seed * z^mode) / mode
            )
        end
        return -density[2] * real(ω^2 * seed / conj(z)^mode) / mode
    end
    physics = TwoPhase(interface; density, dynamic_viscosity = (0.0, 0.0), surface_tension = σ)
    flow = FlowSimulation(
        mesh, physics; velocity_model, velocity = (liquid, gas), pressure,
        boundary = FreeSlip(), diagnostics = (
            Diagnostic(
                :amplitude, state -> abs(radius_mode(state.interface, mode));
                label = "PLIC radius mode", dimension = PhysicalDimension(0, 1, 0)
            ),
            Diagnostic(
                :analytical_amplitude, state -> amplitude * exp(imag(ω) * state.time);
                label = "Linear radius mode", dimension = PhysicalDimension(0, 1, 0)
            ),
        ), kwargs...,
    )
    fields = VisualizationFieldRegistry()
    register_default_fields!(fields, flow)
    recorder = Recorder(
        fields; diagnostics = flow, merge(
            (;
                keyframes = EquispacedTimes(7),
                preview = isnothing(start_studio) ? nothing : EveryWallInterval(0.2),
            ), recorder_options
        )...
    )
    driver = isnothing(start_studio) ? nothing : TwoPhaseAMR.StudioDriver(flow, recorder)
    app = isnothing(start_studio) ? nothing : start_studio(recorder)
    result = try
        isnothing(driver) ? simulate!(flow, final_time; observer = recorder) : simulate!(driver, final_time)
    catch
        isnothing(app) || close(app)
        rethrow()
    end
    return (; flow, result, recorder, app, frequency = ω)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "--studio" in ARGS
        using TwoPhaseAMRStudio
        run = run_example(; start_studio = studio)
    else
        run = run_example()
    end
    print_simulation_summary(run.flow, run.result)
    history = diagnostic_history(run.flow, :amplitude)
    println("Growth rate (measured / linear): ", fitted_growth(history; from = 0.15), " / ", imag(run.frequency))
    if !isnothing(run.app)
        try
            wait(run.app)
        finally
            close(run.app)
        end
    end
end
