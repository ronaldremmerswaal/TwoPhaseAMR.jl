using TwoPhaseAMR, CairoMakie, Printf

Base.include(@__MODULE__, joinpath(@__DIR__, "rotating_droplet.jl"))

function growth_measurement(m, W, n; projection = CMDGFMProjection())
    elapsed = @elapsed run = run_example(;
        mode = m, weber = W, cells_per_radius = n,
        velocity_model = TwoVelocityModel(projection, nothing),
        recorder_options = (; keyframes = EquispacedTimes(2)),
    )
    history = diagnostic_history(run.flow, :amplitude)
    measured = fitted_growth(history; from = 0.15)
    theory = imag(run.frequency)
    solver = nameof(typeof(projection))
    cells = TwoPhaseAMR.ncells(run.flow.system.mesh)
    @printf(
        "%s  We=%g  m=%d  R/h=%d  growth=%.7f  theory=%.7f  steps=%d  %.2f s\n",
        solver, W, m, n, measured, theory, run.result.steps, elapsed
    )
    flush(stdout)
    return (; solver, W, m, n, theory, measured, steps = run.result.steps, cells, history)
end

function record_breakup()
    weber, density_ratio, n = 93.0, 20.0, 32
    mode = CircularKH.fastest_mode(1.0, 1.0, (1.0, inv(density_ratio)), 1 / weber)
    # A radius is no longer single-valued after roll-up. Do not extrapolate
    # a linear amplitude diagnostic through breakup; record phase volume.
    flow = run_example(;
        mode, weber, density_ratio, amplitude = 0.01, cells_per_radius = n,
        fine_halfwidth = 3.0, final_time = 0.0, diagnostics = (PhaseVolume(),)
    ).flow
    fields = VisualizationFieldRegistry()
    register_field!(
        fields, :speed, flow.velocity, flow.interface, CentredMagnitude();
        label = "Phase speed |u|/U"
    )
    register_field!(fields, :fraction, flow.interface.fraction)
    recorder = Recorder(fields; keyframes = EveryTimeInterval(0.075), preview = nothing)
    store = snapshot_store(recorder)
    # Continue the same flow (and its uniform physical-time capture schedule)
    # through separation, not just the first star-shaped or rolled-up lobes.
    seconds = @elapsed for target in (3.0, 4.5, 6.0, 7.5)
        simulate!(flow, target; observer = recorder)
        k = keyframes(store)
        # Require detached liquid in both the current frame and one about
        # 0.3 time units earlier so the film shows the pieces moving apart.
        resolved_split(info) = count(>=(16 / n^2), liquid_component_areas(store[info], n)) > 1
        resolved_split(last(k)) && resolved_split(k[end - 4]) && break
    end
    volumes = diagnostic_history(flow, :phase_volume).values
    @printf(
        "Breakup: We=%g  m=%d  R/h=%d  cells=%d  steps=%d  T=%.4f  solve=%.2f s  Δliquid area=%.3g\n",
        weber, mode, n, TwoPhaseAMR.ncells(flow.system.mesh), flow.steps, flow.time,
        seconds, last(volumes)[1] - first(volumes)[1]
    )
    return (; store, mode, n)
end

# Sum VOF areas on connected sets (corners count) of cells containing *any*
# liquid. This deliberately does not declare a thin mixed-cell bridge broken.
function liquid_component_areas(frame, n)
    f = rasterize(frame, :fraction, (-4, 4, -4, 4), (8n, 8n))
    todo = CartesianIndex{2}[]
    areas = Float64[]
    for p in CartesianIndices(f)
        area = Float64(f[p])
        area > 0 || continue
        push!(todo, p)
        f[p] = 0
        while !isempty(todo)
            x, y = Tuple(pop!(todo))
            for j in max(1, y - 1):min(size(f, 2), y + 1), i in max(1, x - 1):min(size(f, 1), x + 1)
                f[i, j] > 0 || continue
                area += f[i, j]
                f[i, j] = 0
                push!(todo, CartesianIndex(i, j))
            end
        end
        push!(areas, area / n^2)
    end
    return sort!(areas; rev = true)
end

function render_breakup(outdir, case)
    (; store, mode, n) = case
    infos = keyframes(store)
    # Count macroscopic pieces, not individual mixed-cell fragments: a second
    # component must have at least sixteen fine cells' worth of liquid area.
    counts = [count(>=(16 / n^2), liquid_component_areas(store[k], n)) for k in infos]
    split = findfirst(>(1), counts)
    isnothing(split) && error("breakup trajectory contains no detached liquid drop")
    println("First sampled separation: t=", infos[split].time, "; final resolved components=", last(counts))
    # One view throughout. Tiny isolated VOF specks should not shrink the
    # rotating disk on screen: this window contains >99.99999% of its area.
    camera = (-2.75, 2.75, -2.75, 2.75)
    colors = cgrad(:inferno, 23; categorical = true)
    style = (;
        colormap = colors, colorrange = (0, 1.5), phase_rendering = :plic,
        interface = true, interfacecolor = :white,
    )
    export_animation(
        joinpath(outdir, "breakup.gif"), store; field = :speed, camera,
        style..., title = f -> @sprintf("Rotating drop   ·   t U/R = %.2f", f.time),
        fps = 12, nframes = length(infos), size = (510, 430)
    )

    # Read a real PLIC spectrum while the surface is still a radial graph,
    # before the tips roll over. Do not infer the observed mode from the seed.
    frame = store[argmin(k -> abs(k.time - 1.1), infos)]
    profile = radial_profile(only(frame.phases).segments)
    modes = 1:15
    amplitudes = [abs(radius_mode(profile, m)) for m in modes]
    observed = modes[argmax(amplitudes)]
    fig = Figure(size = (740, 330), fontsize = 14)
    ax = fieldaxis(
        fig[1, 1]; camera = (-1.35, 1.35, -1.35, 1.35),
        title = @sprintf("Growing arms  ·  t U/R = %.2f", frame.time)
    )
    field = amrfield!(ax, frame, :speed; style...)
    Colorbar(fig[1, 2], field; label = "Phase speed |u|/U", width = 12)
    bx = Axis(
        fig[1, 3]; xlabel = "Azimuthal mode m", ylabel = "|Aₘ| / R",
        title = "PLIC peak m = $observed   ·   theory m = $mode", xticks = 1:2:15
    )
    barplot!(bx, modes, amplitudes; color = :steelblue)
    vlines!(bx, [mode]; color = :black, linestyle = :dash)
    save(joinpath(outdir, "breakup_mode.png"), fig; px_per_unit = 1.5)
    @printf(
        "Annotated frame: t=%.4f  dominant m=%d  |A_m|/R=%.5f\n",
        frame.time, observed, maximum(amplitudes)
    )
    return nothing
end

function make_figures(; outdir = joinpath(@__DIR__, "assets"), size = :docs)
    size in (:docs, :default) || throw(ArgumentError("size must be :docs or :default"))
    mkpath(outdir)
    # One mode and one simulation at a time: no nonlinear inter-mode seeding.
    resolutions = (8, 16, 32)
    modes = 2:5
    unstable = [growth_measurement(m, 15.0, n) for m in modes, n in resolutions]
    stable = [growth_measurement(3, 3.0, n) for n in resolutions]
    mimetic = growth_measurement(3, 15.0, first(resolutions); projection = MimeticProjection())
    open(joinpath(outdir, "growth_rates.csv"), "w") do io
        println(io, "projection,We,mode,cells_per_radius,theory,measured,steps,cells")
        for row in Iterators.flatten((unstable, stable, (mimetic,)))
            println(io, join((row.solver, row.W, row.m, row.n, row.theory, row.measured, row.steps, row.cells), ','))
        end
    end

    fig = Figure(size = (850, 360), fontsize = 14)
    ax = Axis(
        fig[1, 1]; title = "Rotational instability · We = 15", xlabel = "Azimuthal mode m",
        ylabel = "Growth rate γ R/U", xticks = 1:6
    )
    theory = [imag(first(CircularKH.frequencies(m, 1.0, 1.0, (1.0, 0.5), 1 / 15))) for m in 1:6]
    scatterlines!(ax, 1:6, theory; label = "Circular theory", color = :black, marker = :xcross, linestyle = :dash)
    bx = Axis(
        fig[1, 2]; title = "Capillary-stable control · We = 3, m = 3", xlabel = "Time t U/R",
        ylabel = "Modal amplitude |Aₘ(t)| / |Aₘ(0)|"
    )
    hlines!(bx, [1.0]; color = :black, linestyle = :dash)
    for (j, (n, marker)) in enumerate(zip(resolutions, (:circle, :rect, :utriangle)))
        # Offset only the markers, to separate coincident integer modes.
        scatter!(
            ax, modes .+ (j - 2) * 0.065, [u.measured for u in unstable[:, j]];
            label = "R/h = $n", color = Cycled(j), marker, markersize = 11
        )
        h = stable[j].history
        lines!(bx, h.times, h.values ./ first(h.values); color = Cycled(j))
    end
    axislegend(ax; position = :lb, labelsize = 11, framevisible = false)
    save(joinpath(outdir, "growth_rates.png"), fig)
    render_breakup(outdir, record_breakup())
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    make_figures()
end
