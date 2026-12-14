module StudyStokes

    using LinearAlgebra, TwoPhaseAMR
    include("model_study.jl")
    include("../../examples/16_stokes3_wave/stokes3_wave.jl")

    const PHYSICS = (;
        steepness = 0.55, depth = 0.5, gravity = 1.0, bond = 1.0e3, reynolds = 4.0e4,
        density_ratio = 850.0, viscosity_ratio = 51.15,
    )
    const SOLVE = (; tolerance = 1.0e-8, max_cycles = 3000)
    const CFL = 0.35

    # Observe accepted steps, not the 40 output intervals. The step ending each
    # interval can be arbitrarily short even when the stability bound is large.
    mutable struct StepLog{I} <: AbstractObserver
        io::I
        method::String
        n::Int
        saved::Int
    end
    TwoPhaseAMR._observer_step_procedure(::StepLog, solver, force, options, workspace) = nothing
    function TwoPhaseAMR.observe!(log::StepLog, event::Symbol, state, info)
        event === :step || return
        ModelStudy.row(
            log.io, (;
                method = log.method, n = log.n, step = state.step, t = state.time,
                dt = info.dt, output = state.time == info.final_time, cells = ncells(state.solver.mesh),
                regrid = info.topology_changed,
            )
        )
        return log.saved += 1
    end

    function mesh_and_interface(start, depth, n)
        base = min(n, 32)
        # Retain the uniform controls. On finer runs protect the whole interface
        # throughout the period; no solver-dependent vorticity threshold.
        level = n <= 64 ? 0 : trailing_zeros(n ÷ base)
        cells = level == 0 ? n : base
        mesh = BlockTreeMesh(;
            base_mesh = (cells, cells), block_size = (8, 8), origin = (-0.5, -depth),
            extent = (1.0, 1.0), periodic = (true, false), max_level = level,
            adaptation = MeshAdaptationOptions(; update_interval = 1, coarsen_delay = 2)
        )
        field = InterfaceField(mesh, start.levelset)
        level == 0 && return mesh, field, Adaptivity()
        criteria = (InterfaceRefinementIndicator(field; level, buffer_cells = 1),)
        amr = AMRWorkspace(mesh, field)
        for k in 1:(level + 1)
            adapt!(amr, criteria; step = k, force = true).changed || break
            initialize!(field, start.levelset)
        end
        @assert minimum(b.spacing[1] for b in mesh.blocks) == 1 / n
        return mesh, field, Adaptivity(; criteria)
    end

    # The Stokes expansion supplies initial data and a nominal clock only.
    function initialize(method, n)
        (; steepness, depth, gravity, bond, reynolds, density_ratio, viscosity_ratio) = PHYSICS
        start = stokes3_initial_condition(; steepness, depth, gravity)
        mesh, interface, adaptivity = mesh_and_interface(start, depth, n)
        density = (1.0, inv(density_ratio))
        mu = sqrt(gravity) / reynolds
        physics = TwoPhase(
            interface; density, dynamic_viscosity = (mu, mu / viscosity_ratio),
            surface_tension = (density[1] - density[2]) * gravity / (bond * (2pi)^2), gravity = (0.0, -gravity)
        )
        velocity_model = ModelStudy.model(method)
        u = FaceVelocity(mesh)
        velocity = if velocity_model isa OneVelocityModel
            mass_weighted_velocity!(u, interface, density, start.liquid_velocity)
        else
            set_velocities!(u, start.liquid_velocity)
            (u, FaceVelocity(mesh))
        end
        flow = FlowSimulation(
            mesh, physics; velocity, velocity_model, adaptivity, boundary = FreeSlip(),
            numerics = NavierStokesOptions(advection = AdvectionOptions(; scheme = LaxWendroff()))
        )
        projection = project!(flow; SOLVE...)
        projection.converged || error("$method n=$n initial projection: $projection")
        return flow, 2pi / start.frequency
    end

    function record(io, segments, steps, out, method, n, flow, period, smoke)
        case = "stokes3_$n"
        observer = StepLog(steps, method, n, 0)
        # Automatic stability controller, clipped at common sampling times. The
        # first row is after projection, before any physical step. V is liquid mass
        # per unit span since the nondimensional liquid density is one.
        for i in 0:(smoke ? 2 : 40)
            phase = i / 40
            target = phase * period
            if i > 0
                run = simulate!(flow, target; observer, cfl = CFL, SOLVE...)
                run.pressure.converged && flow.time == target && observer.saved == flow.steps ||
                    error("$case $method failed at t=$(flow.time), target=$target")
            end
            state = ModelStudy.sample(flow)
            mesh = flow.system.mesh
            h = minimum(b.spacing[1] for b in mesh.blocks)
            hcut = maximum(
                b.spacing[1] for (j, b) in pairs(mesh.blocks)
                    if any(x -> 0 < x < 1, interior(flow.interface, j))
            )
            ModelStudy.row(
                io, (;
                    case, method, n, h, hcut, regrids = flow.mesh_updates, state..., phase, period,
                    unresolved = flow.unresolved_curvature_faces, cfl = CFL, SOLVE..., PHYSICS...,
                )
            )
            (smoke || i % 5 == 0) && ModelStudy.segments(segments, case, method, flow)
            if (smoke && i == 2) || (n == 256 && i in (0, 20, 25, 30, 40))
                open(joinpath(out, "$case-$method-$i-fields.csv"), "w") do fields
                    ModelStudy.fields(fields, case, method, flow)
                end
            end
            flush(io); flush(segments); flush(steps)
        end
        return
    end

    function main(args)
        BLAS.set_num_threads(1)
        length(args) in (2, 3) && args[1] in ("--smoke", "--study") || error("--smoke|--study OUTDIR [one|cmd|mm|flux]")
        smoke = args[1] == "--smoke"
        methods = length(args) == 3 ? (args[3],) : ModelStudy.METHODS
        out = mkpath(args[2])
        return open(joinpath(out, "stokes.csv"), "w") do io
            open(joinpath(out, "stokes_segments.csv"), "w") do segments
                open(joinpath(out, "stokes_steps.csv"), "w") do steps
                    for n in (smoke ? (16, 128) : (32, 64, 128, 256)), method in methods
                        flow, period = initialize(method, n)
                        record(io, segments, steps, out, method, n, flow, period, smoke)
                        println((; method, n, steps = flow.steps, cells = ncells(flow.system.mesh), updates = flow.mesh_updates))
                    end
                end
            end
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && StudyStokes.main(ARGS)
