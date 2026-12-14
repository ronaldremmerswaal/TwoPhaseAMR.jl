module LGPICrest

    using TwoPhaseAMR
    const TP = TwoPhaseAMR
    include(joinpath(@__DIR__, "..", "..", "examples", "17_lgpi", "lgpi.jl"))

    const DEFAULT_WINDOW = (0.2, 0.4)
    const DEFAULT_WAVELENGTH = 0.017 # metres, near water–air neutral onset

    # Use the example's initial AMR passes, physics, limiter and stepping options.
    function setup(
            projection; scale = 20.0, max_level = 4, fixed_level = min(1, max_level),
            drag = InterphaseDrag(), kwargs...
        )
        0 <= fixed_level <= max_level || throw(ArgumentError("require 0 ≤ fixed_level ≤ max_level"))
        return run_example(;
            scale, max_level, fixed_level, kwargs..., final_time = 0.0,
            start_studio = nothing, velocity_model = TwoVelocityModel(projection, drag)
        ).flow
    end

    # Thesis time, not the example's density-corrected period.
    period(L) = sqrt(2pi * L / 9.81)
    lower_median!(v) = isempty(v) ? NaN : partialsort!(v, cld(length(v), 2))
    probe_grid(L, window, dx) = ceil(Int, window[1] * L / dx):floor(Int, window[2] * L / dx)

    # Historical crest_jump_stats proxy ONLY. The highest endpoint can be on the
    # reservoir or spray; its sampling interval moves and its offsets are in cells.
    function slip(interface, work, tip)
        mesh = interface.mesh
        L = mesh.extent[1]
        nx, ny = mesh.block_size
        near, bulk, ratio = Float64[], Float64[], Float64[]
        column = Tuple{Float64, Int, Float64}[]
        for x in (tip + 0.03):0.005:0.4
            empty!(column)
            for (b, block) in pairs(mesh.blocks)
                # Half-open columns avoid double-counting cells along a block boundary.
                key = block.key
                i = floor(Int, x * (mesh.base_mesh[1] << key.level)) - key.i * nx + 1
                1 <= i <= nx || continue
                for j in 1:ny
                    y = cellcenter(mesh, b, i, j)[2] / L
                    0.25 <= y <= 0.42 || continue
                    ref = CellRef(b, i, j)
                    push!(column, (y, TP._cell_index(ref, nx, ny), TP._conditional_fraction(interface, ref)))
                end
            end
            sort!(column)
            k = findfirst(c -> c[3] < 0.5, column)
            isnothing(k) && continue
            3 <= k <= length(column) - 4 || continue
            any(j -> column[j][3] >= 0.5, (k + 1):length(column)) && continue # folded sheet
            liquid = work.liquid.x[column[k - 2][2]]
            a = (work.gas.x[column[k][2]] - liquid) / sqrt(9.81L)
            b = (work.gas.x[column[k + 4][2]] - liquid) / sqrt(9.81L)
            isfinite(a) && isfinite(b) || continue
            push!(near, a)
            push!(bulk, b)
            isfinite(a / b) && push!(ratio, a / b)
        end
        return (;
            columns = length(near), ratio_columns = length(ratio),
            near = lower_median!(near), bulk = lower_median!(bulk), ratio = lower_median!(ratio),
        )
    end

    # Traverse the actual PLIC line from the bed, including the water BELOW the
    # window. Require continuous liquid, a single upward crossing and then gas.
    # Even a pure gas cell below a floating sheet disqualifies the whole column.
    function surface(interface, indices, lattice, ix, x)
        mesh = interface.mesh
        L = mesh.extent[1]
        hit = nothing
        j = 0
        while j * mesh.extent[2] < 0.42L * lattice[2]
            ref = TP._cellref_at_lattice(mesh.root, indices, mesh.block_size, lattice, (ix, j))
            block = mesh.blocks[ref.block]
            j += 1 << (mesh.max_level - block.key.level)
            if !isnothing(interface.geometry) && TP._get(interface.geometry.open_fraction, ref) < 1
                continue # LGPI bed lies below 0.14L
            end
            xc, yc = cellcenter(mesh, ref.block, ref.i, ref.j)
            hx, hy = block.spacing
            f = TP._line_liquid_fraction(interface, ref, 2, (x - xc) / hx)
            if isnothing(hit)
                f == 1 && continue
                f > 0 && TP._get(interface.normal_y, ref) > 0 || return nothing
                y = yc + (f - 0.5) * hy
                0.25L <= y <= 0.42L || return nothing
                hit = (; ref, y, h = max(hx, hy))
            elseif f > 0
                # A downward sheet may only enter the last cell above the box.
                TP._get(interface.normal_y, ref) < 0 && yc + (0.5 - f) * hy >= 0.42L && continue
                return nothing
            end
        end
        return hit
    end

    # Geometric roughness, NOT a spectral amplitude or a growth rate. The fourth
    # difference at lag λ/2 has unit gain at λ after division by 16 and annihilates
    # cubics. Shorter waves and PLIC seams also contribute. Reject steep jumps and
    # every stencil spanning even one missing, folded or under-resolved column.
    function ripple(z, dx)
        squares, windows = 0.0, 0
        for i in 9:(length(z) - 8)
            all(j -> abs(z[j] - z[j - 1]) <= dx, (i - 7):(i + 8)) || continue
            d = (z[i - 8] - 4z[i - 4] + 6z[i] - 4z[i + 4] + z[i + 8]) / 16
            squares += d^2
            windows += 1
        end
        return (;
            ripple_columns = count(isfinite, z), eligible_windows = max(0, length(z) - 16),
            ripple_windows = windows,
            ripple_rms = windows == 0 ? NaN : sqrt(squares / windows),
        )
    end

    function legacy(interface, work)
        mesh = interface.mesh
        L = mesh.extent[1]
        nx, ny = mesh.block_size
        xtip, ytip = NaN, -Inf
        for (b, block) in pairs(mesh.blocks), j in 1:ny, i in 1:nx
            ref = CellRef(b, i, j)
            segment = TP._local_plic_segment(interface, ref)
            isnothing(segment) && continue
            center = cellcenter(mesh, b, i, j)
            p = TP._local_to_physical(center, block.spacing, segment[1])
            q = TP._local_to_physical(center, block.spacing, segment[2])
            for (x, y) in (p, q)
                if y > ytip
                    xtip, ytip = x, y
                end
            end
        end
        tip = isfinite(xtip) ? xtip / L : 1.0
        return (;
            tip_x = xtip / L, tip_y = isfinite(ytip) ? ytip / L : NaN,
            slip(interface, work, tip)...,
        )
    end

    # All fixed statistics sample the same x = i λ/8 grid. Approximate arclength
    # by dx / η_y with horizontal quadrature weights clipped to the selected box.
    # The static planar indicator is hypothetical (not the example's AMR rule):
    # requests can precede growth; neither establishes actual ripple growth.
    function crest(indicator, wavelength, window)
        interface, work = indicator.field, indicator.work
        mesh = interface.mesh
        L = mesh.extent[1]
        nx, ny = mesh.block_size
        lattice = mesh.base_mesh .* (1 << mesh.max_level)
        indices = Dict(block.key => b for (b, block) in pairs(mesh.blocks))
        k = 2pi / wavelength
        rl, rg = indicator.density
        sigma = indicator.surface_tension
        dx = wavelength / 8
        xmin, xmax = window .* L
        grid = probe_grid(L, window, dx)
        z = fill(NaN, length(grid))
        near, bulk, ratio = Float64[], Float64[], Float64[]
        accepted = 0
        hmin, hmax = Inf, -Inf
        stable = shear2 = requested = growing = resolved = 0.0
        probe = probe_growing = probe_resolved = probe_resolved_growing = growth2 = 0.0
        for (i, m) in enumerate(grid)
            x = m * dx
            ix = min(floor(Int, x / L * lattice[1]), lattice[1] - 1)
            hit = surface(interface, indices, lattice, ix, x)
            isnothing(hit) && continue
            (; ref, y, h) = hit
            accepted += 1
            hmin, hmax = min(hmin, h), max(hmax, h)
            h <= dx && (z[i] = y)
            # Horizontal slip at fixed physical offsets, using the containing
            # leaf's phase velocity. Don't compare two samples of the same gas cell.
            if 0.25L <= y - 2dx && y + 5dx <= 0.42L
                l, a, b = map((-2, 1, 5)) do offset
                    j = floor(Int, (y + offset * dx) / mesh.extent[2] * lattice[2])
                    r = TP._cellref_at_lattice(mesh.root, indices, mesh.block_size, lattice, (ix, j))
                    TP._cell_index(r, nx, ny)
                end
                u = (work.gas.x[a] - work.liquid.x[l]) / sqrt(9.81L)
                v = (work.gas.x[b] - work.liquid.x[l]) / sqrt(9.81L)
                if a != b && isfinite(u) && isfinite(v)
                    push!(near, u)
                    push!(bulk, v)
                    isfinite(u / v) && push!(ratio, u / v)
                end
            end

            # work.jump requires valid LHF, no filament and ≥8 cells/radius;
            # g⋅η < 0 excludes Rayleigh–Taylor overturns.
            c = TP._cell_index(ref, nx, ny)
            jump, gn = work.jump[c], work.normal_gravity[c]
            isfinite(jump) && gn < 0 || continue
            left = i == 1 ? xmin : x - dx / 2
            right = i == length(grid) ? xmax : x + dx / 2
            ds = (right - left) * indicator.gravity[2] / gn
            stable += ds
            shear2 += ds * jump^2
            if work.active[c]
                requested += ds
                if work.growth_rate[c] > 0
                    growing += ds
                    work.wavelength[c] >= 8h && (resolved += ds)
                end
            end
            abs(TP._get(interface.curvature, ref)) <= k || continue
            probe += ds
            s2 = k * (rl * rg * jump^2 * k - sigma * (rl + rg) * k^2 - gn * (rg^2 - rl^2)) / (rl + rg)^2
            s2 > 0 && (probe_growing += ds)
            wavelength >= 8h || continue
            probe_resolved += ds
            if s2 > 0
                probe_resolved_growing += ds
                growth2 += ds * s2
            end
        end
        return (;
            window, eligible_columns = length(grid), crest_columns = accepted,
            crest_h_min = accepted > 0 ? hmin : NaN, crest_h_max = accepted > 0 ? hmax : NaN,
            fixed_columns = length(near), fixed_ratio_columns = length(ratio),
            fixed_near = lower_median!(near), fixed_bulk = lower_median!(bulk),
            fixed_ratio = lower_median!(ratio), ripple(z, dx)...,
            growth_model = :static_planar, stable_length = stable,
            shear_rms = stable > 0 ? sqrt(shear2 / stable) : NaN,
            requested_length = requested, growing_length = growing, resolved_growing_length = resolved,
            probe_length = probe, probe_growing_length = probe_growing,
            probe_resolved_length = probe_resolved, probe_resolved_growing_length = probe_resolved_growing,
            probe_growth_rms = probe_resolved > 0 ? sqrt(growth2 / probe_resolved) : NaN,
        )
    end

    function check_probe(wavelength, window)
        isfinite(wavelength) && wavelength > 0 || throw(ArgumentError("wavelength must be positive and finite"))
        return length(window) == 2 && 0 <= window[1] < window[2] <= 1 ||
            throw(ArgumentError("window requires 0 ≤ xmin < xmax ≤ 1 in x/L"))
    end

    """Snapshot in SI units except t/Tg, positions /L and slip /√(gL). `tip_*`
    and unprefixed slip are historical global-tip proxies, sensitive to spray and
    AMR. `fixed_*` uses vertical offsets (-2,1,5)λ/8 from a single water surface
    in `window` × [0.25,0.42]. Compare eligible, crest and resolved (`ripple_columns`)
    counts and accepted stencils before comparing roughness. Lengths describe
    planar susceptibility support, not observed growth; NaN means unavailable.
    `raw_max` includes tiny-aperture interior faces, excluding absent-phase NaNs."""
    function sample(flow; wavelength = DEFAULT_WAVELENGTH, window = DEFAULT_WINDOW)
        check_probe(wavelength, window)
        model = flow.system.two_phase
        mesh = flow.interface.mesh
        L = mesh.extent[1]
        indicator = InstabilityRefinementIndicator(
            flow.interface, flow.velocity;
            density = model.density, gravity = model.gravity, surface_tension = model.sigma
        )
        TP._instability_cell_values!(indicator, flow.velocity...)
        raw_max = maximum(abs(u) for phase in flow.velocity for u in phase.interior if !isnan(u))
        return (;
            time = flow.time, t_over_Tg = flow.time / period(L), steps = flow.steps,
            blocks = nblocks(mesh), cells = ncells(mesh), finest = maximum(b -> b.key.level, mesh.blocks),
            width = L, volume = integrate(flow.interface), raw_max, wavelength,
            legacy(flow.interface, indicator.work)..., crest(indicator, wavelength, window)...,
        )
    end

    """Advance to each absolute t/Tg. Use the same times in both runs: stops can clip steps."""
    function run(projection; times, wavelength = DEFAULT_WAVELENGTH, window = DEFAULT_WINDOW, kwargs...)
        check_probe(wavelength, window)
        issorted(times) && all(t -> isfinite(t) && t >= 0, times) ||
            throw(ArgumentError("times must be finite, nonnegative and sorted"))
        flow = setup(projection; kwargs...)
        Tg = period(flow.interface.mesh.extent[1])
        return [
            begin
                t * Tg > flow.time && simulate!(flow, t * Tg)
                sample(flow; wavelength, window)
            end for t in times
        ]
    end

    function smoke()
        # Six complete periods of usable windows, on an otherwise planar slope.
        λ = 0.012
        dx = λ / 8
        profile(a) = [0.28 + i * dx / 10 + a * sinpi(i / 4) for i in 20:83]
        heights = profile(λ / 50)
        plane, wave = ripple(profile(0.0), dx), ripple(heights, dx)
        heights[32] = NaN
        @assert ripple(heights, dx).ripple_windows == 48 - 17
        # A sheared plane can be susceptible yet geometrically flat. A second
        # sheet in the same box must disqualify even a strongly growing mode.
        mesh = BlockTreeMesh(; base_mesh = (80, 48), block_size = (4, 4), extent = (1.0, 0.6))
        function sheet(levelset)
            interface = InterfaceField(mesh, levelset; lipschitz = 1)
            velocity = (FaceVelocity(mesh), FaceVelocity(mesh))
            fill!(velocity[2].interior, 20.0)
            indicator = InstabilityRefinementIndicator(
                interface, velocity;
                density = (1000.0, 1.0), gravity = (0.0, -9.81), surface_tension = 0.073
            )
            TP._instability_cell_values!(indicator, velocity...)
            return indicator
        end
        flat = sheet((x, y) -> y - 0.28)
        coarse = crest(flat, λ, (0.22, 0.31))
        resolved = crest(flat, 0.1, DEFAULT_WINDOW)
        folded = crest(sheet((x, y) -> min(y - 0.28, abs(y - 0.37) - 0.03)), 0.1, DEFAULT_WINDOW)
        @assert coarse.crest_columns == coarse.eligible_columns > 0
        @assert resolved.fixed_near ≈ 20 / sqrt(9.81) && resolved.fixed_ratio ≈ 1 && resolved.shear_rms ≈ 20
        @assert resolved.probe_resolved_growing_length ≈ 0.2 && resolved.probe_growth_rms > 0
        @assert resolved.ripple_windows > 0 && resolved.ripple_rms < 1.0e-14
        @assert folded.crest_columns == 0 && isnan(folded.shear_rms) && isnan(folded.ripple_rms)
        @assert plane.ripple_windows == wave.ripple_windows == 48
        @assert plane.ripple_rms < 1.0e-14 && wave.ripple_rms ≈ λ / (50sqrt(2))
        @assert coarse.ripple_windows == 0 && isnan(coarse.ripple_rms)
        println((; plane, wave, coarse = coarse.ripple_rms))
        times = [0.0, 1.0e-5]
        results = map((CMDGFMProjection(), MimeticProjection())) do projection
            a, b = run(projection; times, max_level = 0)
            @assert a.time == 0 && a.steps == 0 && a.eligible_columns > 0 && a.crest_columns == 0
            @assert all(isnan, (a.crest_h_min, a.fixed_near, a.shear_rms, a.probe_growth_rms, a.ripple_rms))
            @assert a.volume > 0 && isapprox(a.volume, b.volume; rtol = 1.0e-10)
            @assert b.steps > 0 && b.t_over_Tg ≈ last(times) && isfinite(b.raw_max)
            println((; projection = nameof(typeof(projection)), initial_volume = a.volume, b...))
            b
        end
        return @assert results[1].time == results[2].time
    end

    function main(args)
        if isempty(args) || args == ["--help"]
            println(
                """julia --project=. benchmark/two_velocity/lgpi.jl --smoke
                or --times=0,0.46,0.50 [--max-level=4] [--fixed-level=1] [--scale=20] [--drag=tangential|full|none]
                [--wavelength=$DEFAULT_WAVELENGTH] [--window=0.20,0.40] (metres; xmin,xmax in x/L, y/L=0.25:0.42)
                Both projections; times in t/Tg. Earlier study: --scale=10 --fixed-level=2 --drag=none.
                Global tip and unprefixed slip may follow spray; compare fixed_* and support counts.
                Growth is static planar susceptibility, not measured growth. Ripple is geometric roughness
                and needs ≥8 cells per wavelength throughout a two-wavelength stencil."""
            )
            return
        end
        args == ["--smoke"] && return smoke()
        opts = Dict{String, String}()
        for arg in args
            key, value = split(arg, '='; limit = 2)
            key in ("--times", "--scale", "--max-level", "--fixed-level", "--drag", "--wavelength", "--window") || error("unknown option $key")
            opts[key] = value
        end
        haskey(opts, "--times") || error("provide --times=... in units of Tg")
        times = parse.(Float64, split(opts["--times"], ','))
        scale = parse(Float64, get(opts, "--scale", "20"))
        wavelength = parse(Float64, get(opts, "--wavelength", string(DEFAULT_WAVELENGTH)))
        window = haskey(opts, "--window") ? Tuple(parse.(Float64, split(opts["--window"], ','))) : DEFAULT_WINDOW
        check_probe(wavelength, window)
        max_level = parse(Int, get(opts, "--max-level", "4"))
        fixed_level = parse(Int, get(opts, "--fixed-level", string(min(1, max_level))))
        mode = get(opts, "--drag", "tangential")
        drag = mode == "none" ? nothing : InterphaseDrag(Symbol(mode))
        L = lgpi_initial_condition(; scale).wavelength
        hmin = L / (40 * 2.0^max_level) # example's 40 × 24 base mesh
        wavelength < 8hmin && @warn "Probe cannot reach 8 cells/wavelength even at max_level" wavelength hmin
        length(probe_grid(L, window, wavelength / 8)) < 17 && @warn "Window too short for ripple stencil" window wavelength
        for projection in (CMDGFMProjection(), MimeticProjection())
            for row in run(projection; times, scale, max_level, fixed_level, drag, wavelength, window)
                println((; projection = nameof(typeof(projection)), scale, max_level, fixed_level, drag = mode, row...))
            end
        end
        return
    end

end # module

abspath(PROGRAM_FILE) == (@__FILE__) && LGPICrest.main(ARGS)
