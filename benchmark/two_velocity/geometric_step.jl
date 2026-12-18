# OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no -t 1 -O1 benchmark/two_velocity/geometric_step.jl
module GeometricStep
    using LinearAlgebra, TwoPhaseAMR
    import TwoPhaseAMR: GeometricMetric
    const GM = GeometricMetric

    function volume_balance(b, a, flux)
        r = a.V - b.V
        total = norm(sum(r; dims = 1), Inf)
        for p in 1:2, f in eachindex(flux[p])
            i, j = b.topology.face_cells[:, f]
            r[i, p] += flux[p][f]
            r[j, p] -= flux[p][f]
        end
        local_error = norm(r, Inf)
        @assert total < 1.0e-14 && local_error < 128eps() * first(b.topology.spacing)^2
        @assert local_error < 1.0e-12 * maximum(F -> norm(F, Inf), flux)
        return (; total, local_error)
    end

    function momentum(s, u)
        q = reshape(s.Q * u, 2, 2, :)
        return [s.density[p] * dot(view(s.V, :, p), view(q, d, p, :)) for d in 1:2, p in 1:2]
    end

    kinetic(M, x) = dot(x, M * x) / 2

    function transport(b, a, flux, u, base, crossing)
        C = GM.LM.transport(b.s, a.s, b.metric, a.metric, flux)
        M, N = b.metric.M, a.metric.M
        ΔM = N - M
        Z = b.s.Z
        scale = norm(C, Inf)
        symmetry = norm(ΔM + C + C', Inf) / scale
        gcl = max(norm((ΔM + C) * Z, Inf), norm(C' * Z, Inf)) / scale
        @assert max(symmetry, gcl) < 1.0e-11
        slots = union(b.slots, a.slots)
        born, lost = length(slots) - length(b.slots), length(slots) - length(a.slots)
        @assert crossing ? min(born, lost) > 0 : born == lost == 0
        wy = (; liquid_flux = flux[1], gas_flux = flux[2])
        advance(x) = TwoPhaseAMR._aperture_transport(b, a, wy, x)
        free = maximum(norm(advance(Z[:, d])[slots] - Z[slots, d], Inf) for d in 1:2)
        @assert free < 1.0e-9
        v = advance(u)
        centred = filter(j -> TwoPhaseAMR._aperture_centred(M, N, j), slots)
        @assert !isempty(centred) && length(centred) < length(slots)
        function trace(x, y)
            t = copy(y)
            t[centred] .= (x[centred] + y[centred]) / 2
            return t
        end
        P = momentum(b.s, u)
        err = momentum(a.s, v) - P
        phase = maximum(p -> norm(err[:, p], Inf) / norm(P[:, p], Inf), 1:2)
        @assert norm(err, Inf) < 1.0e-14 && phase < 1.0e-12
        # Remove a common translation to resolve the small time-discrete loss.
        δ = v - u
        δ[centred] .= 0
        defect = -kinetic(M, δ)
        work = kinetic(N, v - base) - kinetic(M, u - base) - defect
        @assert abs(work) < 1.0e-16
        if crossing
            @assert norm(v[a.slots] - base[a.slots], Inf) < 1.0e-9
            # Exercise the local terminal trace on a nonconstant passive state,
            # including all z modes. Only the time-implicit band can lose energy.
            x = zeros(length(u))
            x[b.slots] .= sin.(0.7 .* b.slots)
            y = advance(x)
            t = trace(x, y)
            # A sliver can give an O(10²) impulse to the prescribed unit
            # coefficient data. Measure backward error in units of that load.
            ny, mx, ct = N * y, M * x, C * t
            scale = norm(ny, Inf) + norm(mx, Inf) + norm(ct, Inf)
            @assert norm((ny - mx + ct)[slots], Inf) < 32eps() * scale
            change = y - x
            change[centred] .= 0
            loss = kinetic(M, change)
            @assert loss > 0
            residual = kinetic(N, y) - kinetic(M, x) + loss
            @assert abs(residual) < 32eps() * (kinetic(M, x) + kinetic(N, y) + abs(loss))
            @assert norm(momentum(a.s, y) - momentum(b.s, x), Inf) < 1.0e-14
            println((; born, lost, loss, residual))
        else
            @assert abs(work / defect) < 1.0e-4
        end
        println((; symmetry, gcl, free, phase, defect, work))
        return v
    end

    function probe(; crossing = false, swapped = false)
        m = crossing ? 16 : 8
        mesh = BlockTreeMesh(; base_mesh = (m, m), block_size = (8, 8), periodic = (true, true))
        n = length(mesh.faces)
        sign = swapped ? -1 : 1
        disk(x, y) = sign * (hypot(x - 0.505, y - 0.493) - 0.316)
        band(x, y) = abs(y - 0.5 - 0.94 / m) - 0.25
        field = InterfaceField(mesh, crossing ? band : disk; lipschitz = 1)
        density = swapped ? (0.001, 1.0) : (1.0, 0.001)
        assemble() = GM.assemble(field; density, mode = :polygon)
        b = assemble()
        base = b.s.Z * (crossing ? [0.4, 1.0] : [0.6, -0.4])
        crossing && (base[(n + 1):2n] .= b.s.Z[(n + 1):2n, :] * [-0.6, 1.0])
        seed = copy(base)
        velocity = ntuple(2) do p
            amplitude = crossing ? 0.0 : (p == 1 ? sign : -sign) * 0.001
            FaceVelocity(mesh, (x, y, t, d) -> amplitude * sinpi(2x + 2y + d / 3))
        end
        for i in b.s.wet
            seed[i] += velocity[cld(i, n)].interior[mod1(i, n)]
        end
        initial = GM.project(b, seed)
        u = initial.u
        slip = maximum(f -> abs(u[f] - u[n + f]), intersect(b.s.wet, b.s.wet .- n))
        @assert slip > 1.0e-8 && initial.carrier == view(u, 1:2n)
        for p in 1:2
            copyto!(velocity[p].interior, 1, u, (p - 1) * n + 1, n)
        end
        wy = WYAdvectionWorkspace(field, velocity)
        dt = min(crossing ? 0.16 / m : 0.001, stable_timestep(velocity, wy))
        @assert !crossing || dt == 0.16 / m
        exact(p) = velocity[p].interior == view(u, ((p - 1) * n + 1):(p * n))
        @assert all(exact, 1:2)
        advect!(field, velocity, dt, wy; check_timestep = false)
        @assert all(exact, 1:2)
        a = assemble()
        @assert isempty(b.s.grid) && isempty(a.s.grid)
        flux = (wy.liquid_flux, wy.gas_flux)
        volume = volume_balance(b.s, a.s, flux)
        println((; crossing, swapped, dt, slip, volume...))
        v = transport(b, a, flux, u, base, crossing)
        final = GM.project(a, v)
        w = final.u
        @assert final.carrier == view(w, 1:2n)
        divergence = max(initial.divergence, final.divergence)
        impulse = max(initial.impulse, final.impulse)
        common = norm(sum(momentum(a.s, w) - momentum(b.s, u); dims = 2), Inf)
        @assert divergence < 1.0e-11 && max(common, impulse) < 1.0e-14
        N = a.metric.M
        loss = kinetic(N, v - base) - kinetic(N, w - base)
        energy = abs(loss - kinetic(N, w - v))
        pressure = abs(loss + dot([final.moment; final.p], a.D * v[a.slots]) / 2)
        z = map(x -> norm(view(x, (2n + 1):length(x)), Inf), (u, v, w))
        @assert max(energy, pressure) < 1.0e-16
        if crossing
            @assert norm(w[a.slots] - base[a.slots], Inf) < 1.0e-9
        else
            @assert minimum(z) > 1.0e-8 && loss > 0 && max(energy, pressure) < 1.0e-6 * loss
            @assert maximum(x -> norm(x[a.slots] - base[a.slots], Inf), (u, v, w)) < 0.1
        end
        println((; divergence, impulse, common, loss, energy, pressure, z))
        return (; dt, n, V = a.s.V, flux, states = (u, v, w), slots = a.slots)
    end

    # Move across a change of representation with nontrivial old and new
    # internal spaces. The constant state tests the GCL; transport() also
    # steps a nonconstant passive field to measure loss on their union.
    function change_of_representation()
        mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, true))
        field = InterfaceField(mesh, (x, y) -> hypot(x - 0.474, y - 0.537) - 0.239; lipschitz = 1)
        assemble() = GM.assemble(field; mode = :mixed)
        b = assemble()
        base = b.s.Z * [0.6, -0.4]
        initial = GM.project(b, base)
        n = length(mesh.faces)
        vel = ntuple(_ -> FaceVelocity(mesh), 2)
        for p in 1:2
            copyto!(vel[p].interior, 1, initial.u, (p - 1) * n + 1, n)
        end
        wy = WYAdvectionWorkspace(field, vel)
        advect!(field, vel, 0.05 / 8, wy)
        a = assemble()
        @assert isempty(a.s.grid) && isempty(b.s.grid)
        changes = count(zip(b.reasons, a.reasons)) do (i, j)
            i !== :pure && j !== :pure && ((i === :supported) != (j === :supported))
        end
        @assert changes > 0
        flux = (wy.liquid_flux, wy.gas_flux)
        volume = volume_balance(b.s, a.s, flux)
        println((; changes, volume...))
        v = transport(b, a, flux, initial.u, base, true)
        final = GM.project(a, v)
        return @assert norm(final.u[a.slots] - base[a.slots], Inf) < 1.0e-9
    end

    function main()
        a, b = probe(), probe(; swapped = true)
        n = a.n
        perm = [(n + 1):2n; 1:n; [isodd(i) ? i + 1 : i - 1 for i in (2n + 1):length(first(a.states))]]
        @assert a.dt == b.dt && a.slots == sort(perm[b.slots])
        @assert norm(a.V - b.V[:, [2, 1]], Inf) < 1.0e-14
        @assert all(p -> norm(a.flux[p] - b.flux[3 - p], Inf) < 1.0e-14, 1:2)
        # The first facet becomes the second on orientation reversal.
        relabel = map(a.states, b.states) do x, y
            r = y[perm]
            r[(2n + 1):end] .*= -1
            norm(x - r, Inf)
        end
        println((; relabel))
        @assert maximum(relabel) < 1.0e-11
        probe(; crossing = true)
        return change_of_representation()
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && GeometricStep.main()
