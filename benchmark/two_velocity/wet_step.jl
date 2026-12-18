# Single smooth interval on a uniform periodic mesh: no birth, loss or grid-line identification.
module WetStep
    using TwoPhaseAMR, LinearAlgebra
    import TwoPhaseAMR: WetProjection

    function volume_balance(s, a, flux)
        ΔV = a.V - s.V
        total = norm(sum(ΔV; dims = 1), Inf)
        for p in 1:2, f in eachindex(flux[p])
            i, j = s.topology.face_cells[:, f]
            ΔV[i, p] += flux[p][f]
            ΔV[j, p] -= flux[p][f]
        end
        cell = norm(ΔV, Inf)
        @assert cell < 128eps() * first(s.topology.spacing)^2 && total < 1.0e-14
        cell_rel = cell / maximum(F -> norm(F, Inf), flux)
        @assert cell_rel < 1.0e-12
        return (; cell, total, cell_rel)
    end

    function probe(swapped)
        mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, true))
        sign = swapped ? -1 : 1
        drop(x, y) = sign * (hypot(x - 0.505, y - 0.493) - 0.316)
        field = InterfaceField(mesh, drop; lipschitz = 1)
        density = swapped ? (0.001, 1.0) : (1.0, 0.001)
        assemble() = WetProjection.assemble(field; density, margin = 0.01)
        b = assemble()
        n = length(mesh.faces)
        h² = first(b.s.topology.spacing)^2
        base = b.s.Z * [0.6, -0.4]
        seed = zeros(2n)
        velocity = ntuple(2) do p
            phase = p == 1 ? sign : -sign
            FaceVelocity(mesh, (x, y, t, d) -> phase * 0.001 * sinpi(2x + 2y + d / 3))
        end
        for i in b.s.wet
            seed[i] = base[i] + velocity[cld(i, n)].interior[mod1(i, n)]
        end
        initial = WetProjection.project(b, seed)
        mixed = intersect(b.s.wet, b.s.wet .- n)
        slip = maximum(f -> abs(initial.u[f] - initial.u[f + n]), mixed)
        correction = norm(initial.carrier - initial.u, Inf)
        raw = norm(b.s.D * initial.u, Inf) / h²
        corrected = norm(b.s.D * initial.carrier, Inf) / h²
        @assert min(slip, correction, raw) > 1.0e-8 && corrected < 1.0e-11
        for p in 1:2
            copyto!(velocity[p].interior, 1, initial.carrier, (p - 1) * n + 1, n)
        end
        work = WYAdvectionWorkspace(field, velocity)
        dt = min(0.001, stable_timestep(velocity, work))
        advect!(field, velocity, dt, work; check_timestep = false)
        a = assemble()
        @assert isempty(b.s.grid) && isempty(a.s.grid) && b.slots == a.slots
        @assert (b.s.V .> 0) == (a.s.V .> 0)
        flux = (work.liquid_flux, work.gas_flux)
        volume = volume_balance(b.s, a.s, flux)
        slots = b.slots
        u = initial.u[slots]
        v = TwoPhaseAMR._aperture_transport(b, a, work, initial.u)[slots]
        m0, m1 = b.M * u, a.M * v
        Z = b.s.Z[slots, :]
        balances = map((slots .<= n, slots .> n)) do mask
            z = Z[mask, :]
            err = norm(z' * (m1[mask] - m0[mask]), Inf)
            (err, err / norm(z' * m0[mask], Inf))
        end
        phase, phase_rel = maximum(first, balances), maximum(last, balances)
        @assert phase < 1.0e-14 && phase_rel < 1.0e-12
        # Subtract the common translation to resolve the small kinetic changes.
        # This leaves ΔK unchanged by the mass and momentum balances.
        translation = base[slots]
        kinetic(M, x) = dot(x, M * x) / 2
        K = kinetic(a.M, v - translation)
        δ = v - u
        trace = copy(v)
        for (i, j) in pairs(slots)
            if TwoPhaseAMR._aperture_centred(b.metric.M, a.metric.M, j)
                trace[i] = (u[i] + v[i]) / 2
                δ[i] = 0
            end
        end
        C = TwoPhaseAMR.WetTransport.transport(b.s, a.s, b.metric, a.metric, flux)
        residual = norm(m1 - m0 + a.lift' * (C * (a.lift * trace)), Inf)
        @assert residual < 1.0e-14
        defect = -kinetic(b.M, δ)
        @assert defect < 0
        midpoint = K - kinetic(b.M, u - translation) - defect
        mid_rel = abs(midpoint / defect)
        @assert abs(midpoint) < 1.0e-16 && mid_rel < 1.0e-4

        final = WetProjection.project(a, a.lift * v)
        w = final.u[slots]
        common = norm(Z' * (a.M * w - m0), Inf)
        impulse = max(initial.impulse, final.impulse)
        loss = K - kinetic(a.M, w - translation)
        pressure = abs(loss + dot(final.p, a.D * v) / 2)
        energy = abs(loss - kinetic(a.M, w - v))
        pressure_rel, energy_rel = pressure / loss, energy / loss
        @assert max(pressure_rel, energy_rel) < 1.0e-6
        divergence = norm(a.s.D * final.carrier, Inf) / h²
        peak = maximum(x -> norm(x - translation, Inf), (u, v, w))
        @assert peak < 0.1 && divergence < 1.0e-11 && loss > 0
        @assert max(common, impulse) < 1.0e-14 && max(pressure, energy) < 1.0e-16
        println(
            (;
                swapped, dt, peak, slip, correction, raw, corrected, volume..., phase,
                phase_rel, residual, defect, midpoint, mid_rel, common, impulse, loss, pressure, energy,
                pressure_rel, energy_rel, divergence,
            )
        )
        return (; dt, n, slots, flux, V = a.s.V, u = final.u, carrier = final.carrier)
    end

    function main()
        a, b = probe(false), probe(true)
        n = a.n
        perm = [(n + 1):2n; 1:n]
        @assert a.dt == b.dt && a.slots == sort(perm[b.slots])
        @assert norm(a.V - b.V[:, [2, 1]], Inf) < 1.0e-14
        @assert all(p -> norm(a.flux[p] - b.flux[3 - p], Inf) < 1.0e-14, 1:2)
        return @assert max(norm(a.u - b.u[perm], Inf), norm(a.carrier - b.carrier[perm], Inf)) < 1.0e-11
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && WetStep.main()
