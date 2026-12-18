# Passive audit on the uniform Stokes control and a short graded interval.
# julia --project=benchmark -t1 benchmark/two_velocity/study_force.jl --study OUTDIR
module StudyForce
    using LinearAlgebra, TwoPhaseAMR
    include("study_stokes.jl")
    const TP = TwoPhaseAMR
    const MS = StudyStokes.ModelStudy

    mutable struct Audit{I} <: AbstractObserver
        io::I
        n::Int
        saved::Int
        regrids::Int
    end
    TP._observer_step_procedure(::Audit, solver, force, options, workspace) = nothing

    function gravity_load(op, model, u, graded)
        if graded
            # Keep the same pressure points and turn off tension. The remainder
            # includes the coupling of curvature to the reference height.
            physics = TwoPhase(
                model.interface; density = model.density,
                dynamic_viscosity = model.dynamic_viscosity, gravity = model.gravity, surface_tension = 0.0
            )
            gravity = TP.TwoPhaseModel(physics; pressure_projection = model.pressure_projection)
            return TP._aperture_pressure_rhs(op, gravity, u, Ref(0), true)
        end
        mg = copy(op.metric.mass)
        for i in eachindex(mg)
            mg[i] *= model.gravity[mod1(i, 2)]
        end
        return op.lift' * (op.s.Q' * mg)
    end

    # For viscous Flux MM the midpoint solver retains the post-viscous velocity
    # and the padded transport buffer retains the forced predictor. Reassemble
    # the raw load there, not at the projected velocity: booking depends on slip.
    function audit(io, n, state, dt, op, work, final, model)
        @assert model.pressure_projection isa FluxMimeticProjection
        @assert isnothing(model.interface.geometry) && any(!iszero, model.gravity)
        @assert any(!iszero, model.dynamic_viscosity) && model.sigma > 0
        graded = !allequal(op.s.topology.spacing)
        x = work.pressure.viscous.values
        predictor = work.padded[op.slots]
        u = op.lift * x
        z = op.s.Z[op.slots, 1]
        bg = gravity_load(op, model, u, graded)
        b = TP._aperture_pressure_rhs(op, model, u, Ref(0), graded)
        graded || (b .+= bg)
        physics = TwoPhase(
            model.interface; density = model.density,
            dynamic_viscosity = model.dynamic_viscosity, surface_tension = model.sigma
        )
        tension = TP.TwoPhaseModel(physics; pressure_projection = model.pressure_projection)
        bs = TP._aperture_pressure_rhs(op, tension, u, Ref(0), false)
        raw = dot(z, b)
        force = op.M * (predictor - x)
        residual = norm(force - dt * b, Inf)
        scale = norm(op.M, Inf) * max(1.0, norm(x, Inf)) + dt * norm(b, Inf)
        residual <= 1024eps() * scale || error("retained stages do not reproduce the applied force")
        return MS.row(
            io, (;
                n, step = state.step, t = state.time, dt, graded, raw, gravity = dot(z, bg),
                tension = dot(z, bs), interaction = raw - dot(z, bg) - dot(z, bs),
                impulse_raw = dt * raw, impulse_applied = dot(z, force), residual,
                impulse_pressure = dot(z, op.M, final[op.slots] - predictor), px = dot(z, op.M, final[op.slots]),
            )
        )
    end

    function TP.observe!(a::Audit, event::Symbol, state, info)
        event === :step || return
        # The transfer replaces the metric. Never combine pre-transfer force
        # buffers with post-transfer velocity slots.
        return if info.topology_changed
            a.regrids += 1
        else
            w = state.workspace.two_phase.two_velocity[].projection_workspace
            audit(a.io, a.n, state, info.dt, w.op, w.solvers, w.values, state.solver.two_phase)
            a.saved += 1
        end
    end

    function main(args)
        BLAS.set_num_threads(1)
        length(args) == 2 && args[1] in ("--smoke", "--study") || error("--smoke|--study OUTDIR")
        smoke = args[1] == "--smoke"
        return open(joinpath(mkpath(args[2]), "force.csv"), "w") do io
            for n in (smoke ? (16, 128) : (64, 128))
                flow, T = StudyStokes.initialize("flux", n)
                observer = Audit(io, n, 0, 0)
                for i in 1:(smoke || n == 128 ? 2 : 40)
                    simulate!(flow, i / 40 * T; observer, cfl = StudyStokes.CFL, StudyStokes.SOLVE...)
                    @assert observer.saved + observer.regrids == flow.steps
                end
                @assert observer.saved > 0 && observer.regrids == flow.mesh_updates
                println((; n, observer.saved, observer.regrids, t = flow.time))
            end
        end
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && StudyForce.main(ARGS)
