# Passive, physical-time close-ups of the scale-20 LGPI impact. Capture the
# first accepted state at or after each request; save actual times. The data
# contain the full PLIC planes in cell-local coordinates, not smoothed curves.
module LGPIFrames
    using TwoPhaseAMR
    const TP = TwoPhaseAMR
    include("lgpi.jl")

    mutable struct Frames <: AbstractObserver
        dir::String
        times::Vector{Float64}
        next::Int
    end
    TP._observer_step_procedure(::Frames, solver, force, options, workspace) = nothing

    function save_cells(path, field)
        reconstruct!(field)
        mesh = field.mesh
        nx, ny = mesh.block_size
        return open(path, "w") do io
            println(io, "x,y,h,alpha,nx,ny,a,block")
            for (b, block) in pairs(mesh.blocks)
                h = block.spacing[1]
                block.origin[1] > 0.335 && continue
                for j in 1:ny, i in 1:nx
                    x, y = cellcenter(mesh, b, i, j)
                    0.15 - h / 2 <= y <= 0.53 + h / 2 && x <= 0.33 + h / 2 || continue
                    ref = CellRef(b, i, j)
                    println(
                        io, x, ',', y, ',', h, ',', TP._conditional_fraction(field, ref), ',',
                        TP._get(field.normal_x, ref), ',', TP._get(field.normal_y, ref), ',', TP._get(field.intercept, ref), ',', b
                    )
                end
            end
        end
    end

    # Mixed-cell and pure-water/gas velocity samples can be taken from this
    # same snapshot; never use a distant snapshot to infer a shear.
    function save_velocities(path, state)
        field = state.interface
        liquid, gas = ntuple(2) do p
            TP._cell_centered_velocity(state.velocity[p]; interface = field, phase = p == 1 ? :liquid : :gas)
        end
        mesh = field.mesh
        nx, ny = mesh.block_size
        return open(path, "w") do io
            println(io, "x,y,h,u_l,v_l,u_g,v_g")
            for (b, block) in pairs(mesh.blocks), j in 1:ny, i in 1:nx
                x, y = cellcenter(mesh, b, i, j)
                x < 0.17 && 0.26 < y < 0.41 || continue
                c = TP._cell_index(CellRef(b, i, j), nx, ny)
                println(io, x, ',', y, ',', block.spacing[1], ',', liquid[1][c], ',', liquid[2][c], ',', gas[1][c], ',', gas[2][c])
            end
        end
    end

    function TP.observe!(o::Frames, event::Symbol, state, info)
        event === :step || return nothing
        o.next <= length(o.times) && state.time >= o.times[o.next] || return nothing
        save_cells(joinpath(o.dir, "frame-$(state.step).csv"), state.interface)
        save_velocities(joinpath(o.dir, "velocity-$(state.step).csv"), state)
        open(joinpath(o.dir, "times.csv"), "a") do io
            while o.next <= length(o.times) && state.time >= o.times[o.next]
                println(io, o.times[o.next], ',', state.time, ',', state.step, ',', info.dt, ',', ncells(state.interface.mesh))
                o.next += 1
            end
        end
        return nothing
    end

    # Open one level per physical breakpoint. The boxes are nested, so every
    # method reaches exactly the same balanced leaves in a single pass per box.
    # The initial band, like the example's, starts above the embedded bed.
    const BOXES = (
        (0.0, 1.0, 0.225, 0.58),
        (0.365, 0.34, 0.255, 0.415),
        (0.397, 0.235, 0.278, 0.39),
        (0.414, 0.17, 0.29, 0.374),
        (0.422, 0.15, 0.297, 0.369),
    )

    struct PrescribedFront{F} <: AbstractRefinementIndicator
        interface::F
        initial_level::Int
    end
    TP._indicator_field(plan::PrescribedFront) = plan.interface

    function TP._refinement_labels_at_time!(labels, plan::PrescribedFront, time)
        mesh = plan.interface.mesh
        for (i, block) in pairs(mesh.blocks)
            level = block.key.level
            action = :keep
            if level < mesh.max_level
                # The preparation control doubles resolution across the whole
                # incoming wave, not just at the future impact location.
                start, xmax, ymin, ymax = BOXES[level < plan.initial_level ? 1 : level + 1]
                x, y = block.origin
                if time >= start && x < xmax && y < ymax && y + block.extent[2] > ymin
                    action = :refine
                end
            end
            labels[i] = action
        end
        return labels
    end

    function save_mesh(dir, flow)
        open(joinpath(dir, "leaves.csv"), "a") do io
            for b in flow.system.mesh.blocks
                k = b.key
                println(io, flow.time, ',', k.level, ',', k.i, ',', k.j)
            end
        end
        println(
            (;
                t = flow.time, steps = flow.steps, updates = flow.mesh_updates,
                cells = ncells(flow.system.mesh), liquid = integrate(flow.interface),
            )
        )
        return flush(stdout)
    end

    function setup_matched(
            method, dir; level, times, drag = InterphaseDrag(), inviscid = false,
            initial_level = 1
        )
        1 <= initial_level <= level <= length(BOXES) ||
            throw(ArgumentError("require 1 ≤ initial_level ≤ level ≤ 5"))
        criteria(; interface, kwargs...) = (PrescribedFront(interface, initial_level),)
        physics = inviscid ? (; dynamic_viscosity = (0.0, 0.0)) : (;)
        flow = LGPICrest.setup(method; max_level = level, criteria, drag, physics...)
        mesh = flow.system.mesh
        mesh.adaptation.options = MeshAdaptationOptions(; update_interval = 1)
        mkpath(dir)
        write(joinpath(dir, "leaves.csv"), "time,level,i,j\n")
        write(joinpath(dir, "times.csv"), "request,actual,step,dt,cells\n")
        observer = Frames(dir, times, 1)
        save_mesh(dir, flow)
        return flow, observer
    end

    function matched(
            method, dir; level = 4, cfl = 0.45, times = collect(0.425:0.001:0.474),
            drag = InterphaseDrag(), inviscid = false
        )
        flow, observer = setup_matched(method, dir; level, times, drag, inviscid)
        for k in 2:level
            t = BOXES[k][1]
            t <= last(times) || break
            simulate!(flow, t; observer, cfl)
            @assert flow.time == t && flow.mesh_updates == k - 1
            save_mesh(dir, flow)
        end
        updates = flow.mesh_updates
        flow.time < last(times) && simulate!(flow, last(times); observer, cfl)
        @assert flow.time == last(times) && observer.next == length(times) + 1
        @assert flow.mesh_updates == updates
        println(
            (;
                method = nameof(typeof(method)), level, cfl, time = flow.time, steps = flow.steps,
                volume = integrate(flow.interface),
            )
        )
        return flow
    end

    function check_layout(flows)
        blocks = first(flows).system.mesh.blocks
        for flow in Base.tail(flows)
            other = flow.system.mesh.blocks
            @assert length(other) == length(blocks)
            @assert all(i -> blocks[i].key == other[i].key, eachindex(blocks))
        end
        return
    end

    function step_bound(flow, cfl)
        # As in simulate!, impose current boundaries and reuse the CFL apertures.
        TP._enforce_current_velocity_boundary!(
            flow.velocity, flow.system, flow.time,
            flow.workspace.two_phase.inactive_failures
        )
        bound = stable_timestep(flow; cfl)
        flow.workspace.transport_geometry_prepared = true
        return bound
    end

    function advance!(flows, observers, dt, proposal, next_time)
        function advance_one(i)
            return step!(flows[i], dt; observer = observers[i], _proposal = proposal, _next_time = next_time)
        end
        return if Threads.nthreads() > 1
            Threads.@threads for i in eachindex(flows)
                advance_one(i)
            end
        else
            foreach(advance_one, eachindex(flows))
        end
    end

    function lockstep(dir; level = 4, cfl = 0.45, times = collect(0.425:0.001:0.474), initial_level = 1)
        methods = (CMDGFMProjection(), MimeticProjection(), FluxMimeticProjection())
        runs = map(methods, ("cmd", "mm", "flux")) do method, name
            setup_matched(method, joinpath(dir, name); level, times, initial_level)
        end
        flows, observers = map(first, runs), map(last, runs)
        TP._check_cfl_range(cfl, first(flows).system.two_phase)
        check_layout(flows)
        open(joinpath(dir, "clock.csv"), "w") do io
            println(io, "step,t,dt,cmd,mm,flux")
            proposal = Inf
            t = 0.0
            step = 0
            updates = 0
            stop = last(times)
            while t < stop
                # Only regrids and the final time clip steps; frames stay passive.
                k = initial_level + updates + 1
                regrid = k <= level ? BOXES[k][1] : Inf
                target = min(regrid, stop)
                bounds = map(flow -> step_bound(flow, cfl), flows)
                proposal = TP._next_step_proposal(proposal, minimum(bounds))
                if step == 0 && isinf(proposal)
                    proposal = (target - t) / 128
                end
                remaining = target - t
                # As in simulate!, avoid an extra tiny step just short of an
                # adaptation. Never stretch past another solver's bound.
                dt = remaining - proposal < 1.0e-6 * proposal && remaining <= minimum(bounds) ?
                    remaining : min(proposal, remaining)
                next_time = dt == remaining ? target : min(t + dt, target)
                @assert isfinite(dt) && next_time > t
                advance!(flows, observers, dt, proposal, next_time)
                t = next_time
                step += 1
                if t == regrid
                    updates += 1
                    check_layout(flows)
                    foreach((flow, o) -> save_mesh(o.dir, flow), flows, observers)
                end
                @assert all(f -> f.time == t && f.steps == step && f.mesh_updates == updates, flows)
                @assert all(o -> o.next == first(observers).next, observers)
                println(io, step, ',', t, ',', dt, ',', bounds[1], ',', bounds[2], ',', bounds[3])
            end
            @assert t == stop && first(observers).next == length(times) + 1
        end
        return flows
    end

    function run(method, dir; times = collect(0.405:0.001:0.5), level = 4, fine = false, cfl = 0.45)
        mkpath(dir)
        # Force the same front resolution after the approach begins, keeping
        # the usual background level and the native vorticity criterion.
        function criteria(; interface, velocity, physics, ymin, fixed_level, max_level)
            return (
                InterfaceRefinementIndicator(interface; level = fixed_level, ymin),
                VorticityRefinementIndicator(velocity[1]; refine_tolerance = 0.25, coarsen_tolerance = 0.25 / 3, maximum_level = level, ymin),
                InterfaceRefinementIndicator(
                    interface; level = max_level, t_init = 0.422,
                    xmin = 0.0, xmax = 0.15, ymin = 0.29, ymax = 0.38
                ),
            )
        end
        flow = fine ? LGPICrest.setup(method; max_level = level + 1, criteria) :
            LGPICrest.setup(method; max_level = level)
        observer = Frames(dir, times, 1)
        open(joinpath(dir, "times.csv"), "w") do io
            println(io, "request,actual,step,dt,cells")
        end
        simulate!(flow, last(times); observer, cfl)
        @assert observer.next == length(times) + 1 && flow.time == last(times)
        return println((; method = nameof(typeof(method)), level, fine, cfl, time = flow.time, steps = flow.steps, volume = integrate(flow.interface)))
    end

    function main(args)
        if args == ["--smoke"]
            mktempdir() do dir
                run(MimeticProjection(), dir; level = 0, times = [1.0e-5])
                @assert length(readlines(joinpath(dir, "times.csv"))) == 2
                rows = readlines(joinpath(dir, "frame-1.csv"))[2:end]
                data = [parse.(Float64, split(line, ',')) for line in rows]
                @assert any(r -> 0 < r[4] < 1, data)
                @assert maximum(abs(TP._plane_fraction(r[5], r[6], r[7]) - r[4]) for r in data if 0 < r[4] < 1) < 1.0e-12
            end
            return
        end
        if length(args) in (4, 5) && args[1] == "--lockstep"
            initial_level = length(args) == 5 ? parse(Int, args[5]) : 1
            lockstep(args[2]; level = parse(Int, args[3]), cfl = parse(Float64, args[4]), initial_level)
            return nothing
        end
        fine = length(args) == 3 && args[3] == "--fine"
        controlled = length(args) in (5, 6) && args[3] == "--matched"
        length(args) == 2 || fine || controlled ||
            error(
            "lgpi_frames.jl cmd|mm|flux OUTDIR [--fine | --matched LEVEL CFL [nodrag|inviscid]]\n" *
                "lgpi_frames.jl --lockstep OUTDIR LEVEL CFL [INITIAL_LEVEL]"
        )
        method = Dict(
            "cmd" => CMDGFMProjection(), "mm" => MimeticProjection(),
            "flux" => FluxMimeticProjection()
        )[args[1]]
        if controlled
            control = length(args) == 6 ? args[6] : "physical"
            control in ("physical", "nodrag", "inviscid") || error("unknown viscosity control: $control")
            matched(
                method, args[2]; level = parse(Int, args[4]), cfl = parse(Float64, args[5]),
                drag = control == "physical" ? InterphaseDrag() : nothing, inviscid = control == "inviscid"
            )
        else
            times = fine ? collect(0.425:0.001:0.474) : collect(0.405:0.001:0.5)
            run(method, args[2]; fine, times)
        end
        return nothing
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && LGPIFrames.main(ARGS)
