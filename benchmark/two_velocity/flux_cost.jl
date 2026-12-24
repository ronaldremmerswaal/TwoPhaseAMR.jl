# OPENBLAS_NUM_THREADS=1 julia --project=benchmark --startup-file=no -t1 benchmark/two_velocity/flux_cost.jl
# Moving states, one evaluation per sample. Include the CFL check, viscosity,
# pressure and normal step bookkeeping; exclude setup, recording and compilation.
module FluxCost
    using LinearAlgebra, Printf, TwoPhaseAMR
    include("lgpi_frames.jl")
    const LF = LGPIFrames

    function drop(method, n)
        mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (8, 8), periodic = (true, true))
        field = InterfaceField(mesh, (x, y) -> hypot(x - 0.505, y - 0.493) - 0.316; lipschitz = 1)
        physics = TwoPhase(field; density = (1000.0, 1.0), dynamic_viscosity = (1.0e-3, 1.75e-5), surface_tension = 0.0)
        velocity = ntuple(2) do p
            (x, y, t, d) -> (0.6, -0.4)[d] + (p == 1 ? 1 : -1) * 0.001sinpi(2x + 2y + d / 3)
        end
        numerics = method isa TwoPhaseAMR.AbstractApertureProjection ? NavierStokesOptions() :
            NavierStokesOptions(advection = AdvectionOptions(scheme = MonotonizedCentral()))
        flow = FlowSimulation(mesh, physics; velocity, numerics, velocity_model = TwoVelocityModel(method))
        @assert project!(flow; tolerance = 1.0e-11).converged
        return flow
    end

    function lgpi(method)
        criteria(; interface, kwargs...) = (LF.PrescribedFront(interface, 1),)
        return LF.LGPICrest.setup(method; max_level = 1, criteria)
    end

    function advance!(flow, dt, tolerance)
        @assert dt <= LF.step_bound(flow, 0.45)
        stats = step!(flow, dt; tolerance)
        @assert stats.converged
        return nothing
    end

    function sample!(flow, dt, tolerance)
        measurement = @timed advance!(flow, dt, tolerance)
        return (ms = 1.0e3 * measurement.time, bytes = measurement.bytes)
    end

    function compare(setup, name; warmup = 3, samples = 11, dt = 0.001, tolerance = 1.0e-11)
        cmd, flux = setup(CMDGFMProjection()), setup(FluxMimeticProjection())
        LF.check_layout((cmd, flux))
        for _ in 1:warmup
            sample!(cmd, dt, tolerance)
            sample!(flux, dt, tolerance)
        end
        a, b = [Vector{NamedTuple{(:ms, :bytes), Tuple{Float64, Int}}}(undef, samples) for _ in 1:2]
        GC.gc()
        for k in 1:samples
            # Alternate order to avoid systematically measuring one solver first.
            if isodd(k)
                a[k] = sample!(cmd, dt, tolerance)
                b[k] = sample!(flux, dt, tolerance)
            else
                b[k] = sample!(flux, dt, tolerance)
                a[k] = sample!(cmd, dt, tolerance)
            end
            @assert cmd.time == flux.time && cmd.steps == flux.steps && cmd.mesh_updates == flux.mesh_updates == 0
        end
        LF.check_layout((cmd, flux))
        mid(v) = partialsort!(v, cld(length(v), 2))
        for (solver, times) in (("CMDGFM", a), ("Flux MM", b))
            @printf(
                "%-10s %6d  %-8s  %9.3f  %10d\n", name, ncells(cmd.system.mesh), solver,
                mid(getproperty.(times, :ms)), mid(getproperty.(times, :bytes))
            )
        end
        return cmd, flux
    end

    function main()
        BLAS.set_num_threads(1)
        println("Case         Cells  Method      ms/step  bytes/step   (medians, 11 matched steps)")
        for n in (16, 32, 64)
            compare(m -> drop(m, n), "drop $n")
        end
        compare(lgpi, "LGPI start"; tolerance = sqrt(eps()))
        return nothing
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && FluxCost.main()
