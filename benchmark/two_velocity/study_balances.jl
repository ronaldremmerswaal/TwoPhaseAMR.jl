# OPENBLAS_NUM_THREADS=1 julia --project=. -t1 -O1 benchmark/two_velocity/study_balances.jl --study OUTDIR
module StudyBalances
    using LinearAlgebra, TwoPhaseAMR
    const TP = TwoPhaseAMR
    include("model_study.jl")
    include(joinpath(@__DIR__, "..", "..", "test", "integration", "circle_geometry.jl"))

    const R = 0.2
    const C = (0.413, 0.473)
    const START = (0.76, 0.473)
    const U = (0.7, 0.3)
    const POOL = 0.52
    const SOLVE = (; tolerance = 1.0e-11, max_cycles = 3000)

    rest(x, y, t, a) = 0.0
    translation(x, y, t, a) = U[a]
    # Inviscid unit-period version of example 01, with a passive material marker.
    vortex(x, y, t, a) = a == 1 ? sinpi(2x) * cospi(2y) : -cospi(2x) * sinpi(2y)
    vortex_p(x, y) = (cospi(4x) + cospi(4y)) / 4
    predictor(x, y, t, a) = vortex(x, y, t, a) + U[a] + (a == 1 ? 0.6sinpi(2x) : 0.4cospi(2y))

    function setup(case, method, n; curvature_method = :lhf)
        pool = case == :hydrostatic
        drop = case == :static_drop
        mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (8, 8), periodic = (true, !pool))
        center = case == :translation ? START : C
        level(x, y) = pool ? y - POOL : hypot(x - center[1], y - center[2]) - R
        field = InterfaceField(mesh, level; lipschitz = 1.0, curvature_method)
        density = case == :taylor_green || drop ? (1.0, 1.0) : (1.0, 0.001)
        physics = TwoPhase(
            field; density, dynamic_viscosity = (0.0, 0.0),
            gravity = (0.0, pool ? -1.0 : 0.0), surface_tension = drop ? SurfaceTension(1.0; method = CGFM()) : 0.0
        )
        u = case == :translation ? translation : case == :taylor_green ? vortex :
            case == :projection ? predictor : rest
        flow = FlowSimulation(
            mesh, physics; boundary = FreeSlip(), velocity_model = ModelStudy.model(method; drag = nothing),
            velocity = method == "one" ? u : (u, u), pressure = case == :taylor_green ? vortex_p : nothing,
            numerics = NavierStokesOptions(advection = AdvectionOptions(; scheme = LaxWendroff()))
        )
        return flow, u
    end

    checked(stats) = stats.converged ? stats : error("projection failed: $stats")

    # Unit-box vector L2 on face-centre samples, weighted by phase aperture.
    # Dry continuations are not common unknowns. Check every nonzero aperture.
    function velocity_error(flow, exact)
        v = flow.velocity
        fields = v isa FaceVelocity ? (v,) : v
        apertures = TP._current_phase_face_apertures!(flow.interface)
        mesh = flow.interface.mesh
        e2 = peak = 0.0
        for (i, f) in pairs(mesh.faces)
            target = exact(f.center..., flow.time, f.axis)
            for (p, field) in enumerate(fields)
                a = v isa FaceVelocity ? 1.0 : apertures[p][i]
                iszero(a) && continue
                e = abs(field.interior[i] - target)
                isfinite(e) || error("invalid wet velocity at face $i phase $p")
                e2 += mesh.face_dual_volumes[i] * a * e^2
                peak = max(peak, e)
            end
        end
        return sqrt(e2), peak
    end

    # Compare cell integrals, not a resampled VOF initializer or PLIC XOR.
    function fraction_error(field, t)
        mesh = field.mesh
        center = mod.(START .+ t .* U, 1.0)
        err = area = 0.0
        for ref in TP._cell_references(mesh)
            b = mesh.blocks[ref.block]
            x, y = cellcenter(mesh, ref.block, ref.i, ref.j)
            x = TP._wrapped_delta(x - center[1], 1.0, true)
            y = TP._wrapped_delta(y - center[2], 1.0, true)
            d = b.spacing[1] / 2
            exact = circle_plane_overlap(x - d, x + d, y - d, y + d, 1.0, 0.0, R; radius = R)
            area += exact
            err += abs(b.volume * TP._get(field.fraction, ref) - exact)
        end
        @assert abs(area - pi * R^2) < 1.0e-12
        return err / (pi * R^2)
    end

    # RMS after removing the constant mode. For the drop compare bulk means,
    # excluding a one-cell annulus around the exact pressure discontinuity.
    function pressure_error(case, flow, h)
        mesh = flow.interface.mesh
        s = q = 0.0
        ni = no = 0
        for ref in TP._cell_references(mesh)
            x, y = cellcenter(mesh, ref.block, ref.i, ref.j)
            p = TP._get(flow.pressure, ref)
            isfinite(p) || error("nonfinite pressure at $ref")
            if case == :static_drop
                r = hypot(x - C[1], y - C[2])
                if r < R - h
                    s += p; ni += 1
                elseif r > R + h
                    q += p; no += 1
                end
            else
                e = p - vortex_p(x, y)
                s += e; q += e^2
            end
        end
        if case == :static_drop
            jump = s / ni - q / no
            return abs(R * jump - 1), jump
        end
        return sqrt(max(0.0, q * h^2 - (s * h^2)^2)) / 0.25, NaN
    end

    # K(delta) in the transport metric. Flux uses the full packed wet metric.
    function snapshot(flow, method)
        if method == "flux"
            _, u, _ = TP._aperture_diagnostic_state(simulation_state(flow))
            return copy(u)
        end
        return flow.velocity isa FaceVelocity ? copy(flow.velocity.interior) : map(v -> copy(v.interior), flow.velocity)
    end

    function correction(flow, method, old)
        field = flow.interface
        mesh = field.mesh
        rho = flow.system.two_phase.density
        if method == "flux"
            op, u, _ = TP._aperture_diagnostic_state(simulation_state(flow))
            old .-= u
            return dot(old, op.metric.M, old) / 2
        end
        k = 0.0
        for (i, f) in pairs(mesh.faces)
            c = TP._staggered_liquid_fraction(field, nothing, f)
            if method == "one"
                k += mesh.face_dual_volumes[i] * (rho[1] * c + rho[2] * (1 - c)) * (old[i] - flow.velocity.interior[i])^2
            else
                for p in 1:2
                    a = p == 1 ? c : 1 - c
                    iszero(a) && continue
                    k += mesh.face_dual_volumes[i] * rho[p] * a * (old[p][i] - flow.velocity[p].interior[i])^2
                end
            end
        end
        return k / 2
    end

    # One geometric impulse (dt=1), not a physical step. CMD has no assumed
    # orthogonality: audit it in staggered mass as in projection_work.jl.
    function projection!(flow, method, initial)
        old = snapshot(flow, method)
        stats = checked(project!(flow; dt = 1.0, SOLVE...))
        final = ModelStudy.sample(flow)
        corr = correction(flow, method, old)
        transport_cross = (final.K - initial.K + corr) / initial.K
        transport_corr = corr / initial.K
        if method == "mm"
            # Common predictor: zero identified jump energy on grid lines.
            w = flow.workspace.two_phase.two_velocity[].projection_workspace
            k0 = dot(w.predictor, w.metric_predictor) / 2
            k1 = dot(w.velocity, w.metric_velocity) / 2
            kcorr = 0.0
            for i in eachindex(w.velocity)
                kcorr += (w.velocity[i] - w.predictor[i]) * (w.metric_velocity[i] - w.metric_predictor[i]) / 2
            end
            cross = (k1 - k0 + kcorr) / k0
            @assert abs(cross + stats.energy_identity_defect) < 1.0e-11
            removed = kcorr / k0
            impulse = hypot(stats.momentum_change...)
        else
            cross = transport_cross
            removed = transport_corr
            impulse = hypot(final.px - initial.px, final.py - initial.py)
        end
        min(removed, transport_corr) > 1.0e-6 || error("trivial projection: $stats")
        return (; cross, removed, impulse, transport_cross, transport_corr)
    end

    function run_case(case, method, n, flow, exact)
        h = 1 / n
        initial = ModelStudy.sample(flow)
        dtmax = peak = first_peak = u2 = umax = perr = jump = NaN
        work = (; cross = NaN, removed = NaN, impulse = NaN, transport_cross = NaN, transport_corr = NaN)
        if case == :projection
            work = projection!(flow, method, initial)
            all(isfinite, values(work)) || error("invalid projection budget: $work")
            metric, err = :relative_cross, abs(work.cross)
        else
            dtmax = peak = 0.0
            stop = case == :translation ? 0.125 : case == :static_drop ? 0.02 : 0.05
            cap = case == :static_drop ? 0.1h^1.5 : 0.15h
            dt = stop / ceil(Int, stop / cap)
            while stop - flow.time > 8eps(stop)
                step = min(dt, stable_timestep(flow; cfl = 0.4), stop - flow.time)
                flow.time + step > flow.time || error("stalled $case $method at $(flow.time)")
                checked(step!(flow, step; SOLVE...))
                dtmax = max(dtmax, step)
                u2, umax = velocity_error(flow, exact)
                flow.steps == 1 && (first_peak = umax)
                peak = max(peak, umax)
            end
            abs(flow.time - stop) <= 8eps(stop) || error("missed target time")
            if case in (:static_drop, :taylor_green)
                perr, jump = pressure_error(case, flow, h)
            end
            metric, err = if case == :translation
                :relative_vof_L1, fraction_error(flow.interface, stop)
            elseif case == :taylor_green
                :relative_velocity_L2, sqrt(2.0) * u2
            elseif case == :static_drop
                :peak_over_capillary_speed, peak * sqrt(R)
            else
                :peak_over_gravity_speed, peak
            end
            all(isfinite, (dtmax, u2, first_peak, umax, peak)) || error("invalid velocity budget")
            case in (:static_drop, :taylor_green) && !isfinite(perr) && error("invalid pressure error")
            case == :static_drop && !isfinite(jump) && error("invalid pressure jump")
        end
        final = ModelStudy.sample(flow)
        data = (;
            n, h, t = final.t, steps = final.step, error = err, dV = abs(final.V - initial.V), dtmax,
            V0 = initial.V, K0 = initial.K, E0 = initial.E, dK = final.K - initial.K, dE = final.E - initial.E,
            dP = hypot(final.px - initial.px, final.py - initial.py), div = final.div,
            u2, umax, first_peak, peak, perr, jump, work...,
        )
        isfinite(err) && err >= 0 || error("invalid $case $method $data")
        return (; case, method, data..., metric)
    end

    # --frames OUTDIR (or --smoke-frames OUTDIR): finest unit-box endpoints,
    # including the advected passive marker in the inviscid Taylor–Green vortex.
    function main(args = ARGS)
        BLAS.set_num_threads(1)
        length(args) == 2 && args[1] in ("--smoke", "--study", "--frames", "--smoke-frames") ||
            error("--smoke|--study|--frames|--smoke-frames OUTDIR")
        levels = startswith(args[1], "--smoke") ? (16,) : (16, 32, 64)
        mkpath(args[2])
        if endswith(args[1], "-frames")
            n = last(levels)
            for case in (:translation, :taylor_green, :static_drop), method in ModelStudy.METHODS
                flow, exact = setup(case, method, n)
                run_case(case, method, n, flow, exact)
                ModelStudy.frame(args[2], case, method, flow)
            end
            return
        end
        return open(joinpath(args[2], "balances.csv"), "w") do io
            for case in (:translation, :taylor_green, :projection, :hydrostatic, :static_drop), n in levels, method in ModelStudy.METHODS
                ModelStudy.row(io, run_case(case, method, n, setup(case, method, n)...))
            end
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && StudyBalances.main()
