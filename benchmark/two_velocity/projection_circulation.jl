# OPENBLAS_NUM_THREADS=1 julia --project=. -t1 benchmark/two_velocity/projection_circulation.jl --check
# Frozen geometry, one pressure impulse λ (not pressure per unit time). No
# transport, viscosity, surface-tension load or update of the vortex sheet.
module ProjectionCirculation
    using TwoPhaseAMR, LinearAlgebra
    import TwoPhaseAMR.WetProjection: assemble, project
    const TP = TwoPhaseAMR

    # Unit integrated rates around a vertex: bottom, right, top, left. On the
    # dual square this is counterclockwise, positive for (u,v)=(-y,0).
    function cycle(op, y, h)
        s = op.s
        σ = zeros(length(s.apertures))
        for (f, face) in pairs(s.mesh.faces)
            dx, dy = face.center .- (0.5, y)
            if abs(dx) + abs(dy) == h / 2
                σ[f] = face.axis == 1 ? -sign(dy) : sign(dx)
            end
        end
        loop = findall(!iszero, σ)
        @assert length(loop) == 4
        @assert all(f -> f in s.wet && !(f in op.shared) && TP._slip_open(s, nothing, f, 1), loop)
        return σ, loop
    end

    function probe(op, F, x, result, σ, loop, h, kind, check)
        (; s, D, M, lift, carrier, slots) = op
        ρ = s.density[1]
        # q generates the unit cycle as *raw* flux. k generates it as corrected
        # flux. Solve only on wet rows here, and check the full padded equality.
        raw = zeros(length(σ))
        raw[loop] = σ[loop] ./ (s.topology.area[loop] .* s.apertures[loop])
        q = raw[slots]
        k = F \ raw[s.wet]
        g = lift' * (h .* σ)  # ordinary four-sample MAC circulation, not a cut-edge quadrature
        dx = result.u[slots] - x
        λ = result.p
        dm = M * dx
        response = D * (M \ g)
        C = dot(g, x)
        ΔC = dot(g, dx)
        ΔPraw = dot(q, dm)
        ΔP = dot(k, dm)
        raw_div = norm(s.D * raw, Inf)
        corrected_div = norm(D * q, Inf)
        pulled_div = norm(D * k, Inf)
        pull_error = norm(carrier * k - raw, Inf)
        gas = norm(view(lift * k, (length(s.mesh.faces) + 1):length(σ)), Inf)
        # Gain is for arbitrary unit Euclidean pressure impulses, not the change
        # produced by this predictor. Adjointness fixes the signed response +λ'D.
        println(
            (;
                kind, raw_div, corrected_div, pulled_div, pull_error, gas,
                support = count(>(1.0e-12 * norm(k, Inf)) ∘ abs, k), C, ΔC,
                gain2 = norm(response), ΔPraw, P = dot(k, M * x), ΔP,
            )
        )
        check || return
        tol = 1.0e-12  # roundoff allowance for the small, well-conditioned wet solve
        @assert lift * q == raw && max(raw_div, pulled_div, h * pull_error) < tol
        @assert abs(C - h^2) < tol * h^2 && norm((lift * dx)[loop], Inf) > tol
        @assert abs(ΔC - dot(response, λ)) < tol * C
        @assert abs(ΔPraw - dot(D * q, λ)) < tol * ρ * C
        @assert abs(ΔP) < tol * ρ * C && abs(dot(k, M * x)) > ρ * C / 2
        if kind == :bulk
            @assert all(c -> s.V[c, 1] == h^2, s.topology.face_cells[:, loop])
            @assert norm(M * q - ρ * g, Inf) < tol * ρ * h
            @assert ρ * norm(response) < tol && abs(ΔC) < tol * C
        else
            @assert any(f -> 0 < s.apertures[f] < 1, loop)
            @assert abs(ΔC) > 1.0e-4 * C
        end
        return if kind == :wavy
            @assert corrected_div > 1.0e-6 && h * gas > 1.0e-6
            @assert abs(ΔPraw) > 100tol * ρ * C
        else
            @assert max(corrected_div, h * norm(k - q, Inf)) < tol
        end
    end

    function witness(a, density, check)
        h = 1 / 8
        mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, false))
        level(x, y) = y - 0.5 - h * (0.75 + a * sinpi(2x))
        field = InterfaceField(mesh, level; lipschitz = 1.5)
        op = assemble(field; density)
        (; s, slots, lift) = op
        n = length(mesh.faces)
        σ, loop = cycle(op, 0.5, h)
        f = only(filter(i -> s.apertures[i] < 1, loop))
        # Common shear plus a gas-minus-liquid jump +1 at the upper x sample.
        x = [face.axis == 1 ? -face.center[2] : 0.0 for face in mesh.faces]
        u = [x; x]
        u[n + f] += 1
        predictor = u[slots]
        u = lift * predictor
        work = TP._ApertureCirculation(mesh)
        velocity = ntuple(_ -> FaceVelocity(mesh), 2)
        TP._aperture_carrier!(velocity, op, u)
        TP._subtract_slip_curl!(work, velocity, op, field, u)
        # The liquid wet endpoint is below the mixed face. Check both the sign
        # and physical amplitude of the production curl before normalizing it.
        na, nt = TP._slip_normal(field, mesh.faces[f])
        rate = h * s.apertures[f] * density[2] / sum(density) * nt^2 / (na^2 + nt^2)
        @assert rate > 0 && isapprox(work.z[1], rate .* view(σ, 1:n); rtol = 1.0e-12)
        result = project(op, u)
        F = svd(Matrix(op.carrier[s.wet, :]))
        rank_wet = rank(F)
        κ = first(F.S) / last(F.S)
        println(
            (;
                a, density, rate, wet = size(F), rank_wet, cond2 = κ,
                impulse_inf = norm(result.p, Inf), result.divergence, result.impulse,
            )
        )
        if check
            @assert rank_wet == length(slots) && κ < 2
            force = op.D' * result.p
            @assert norm(force, Inf) > 0 && result.impulse < 1.0e-12 * norm(force, Inf)
            @assert norm(s.D * result.carrier, Inf) < 1.0e-12 * norm(op.D * predictor, Inf)
        end
        probe(op, F, predictor, result, cycle(op, 0.25, h)..., h, :bulk, check)
        return probe(op, F, predictor, result, σ, loop, h, iszero(a) ? :flat : :wavy, check)
    end

    # Alternating pressure impulse, C=1 in the note. With α=0 the loop
    # crosses a shared grid-line normal; with α=3/4 it is entirely liquid.
    function pressure_loop(α, ρ)
        h = 1 / 8
        mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, false))
        field = InterfaceField(mesh, (x, y) -> y - 0.5 - α * h; lipschitz = 1)
        op = assemble(field; density = ρ)
        grid = iszero(α)
        λ = map(TP._cell_references(mesh)) do c
            x, y = cellcenter(mesh, c.block, c.i, c.j)
            sign = (-1)^round(Int, x / h + 0.5)
            y == 0.5 - h / 2 && return sign * ρ[1] * h
            return grid && y == 0.5 + h / 2 ? -sign * ρ[2] * h / 2 : 0.0
        end
        predictor = -op.lift * (op.M \ (op.D' * λ))
        result = project(op, predictor)
        @assert norm(result.u, Inf) < 1.0e-12
        du = result.u - predictor
        # Columns 2 and 3. Follow the lower row to the right, returning
        # along the upper one. The gas-forward grid-line loop has opposite sign.
        face(x, y) = only(findall(f -> f.center == (x, y), mesh.faces))
        low = du[face(2h, 0.5 - h / 2)]
        top = du[face(2h, 0.5 + h / 2) + grid * length(mesh.faces)]
        rise = du[face(2.5h, 0.5)] - du[face(1.5h, 0.5)]
        circulation = h * (low + rise - top)
        if grid
            ΔλI = -h * prod(ρ) / sum(ρ)
            @assert abs(-circulation + (1 / ρ[2] - 1 / ρ[1]) * ΔλI) < 1.0e-12 * h
            @assert abs(ρ[1] * low + sum(ρ) * rise / 2 - ρ[2] * top) < 1.0e-12 * maximum(ρ)
        else
            @assert abs(circulation / h + 6 / 23) < 1.0e-12
        end
        return println((; α, ρ, circulation_over_h = circulation / h))
    end

    function main(check)
        BLAS.set_num_threads(1)
        if check
            for ρ in ((4.0, 1.0), (1.0, 4.0), (1.0, 1.0)), α in (0.0, 0.75)
                pressure_loop(α, ρ)
            end
        end
        for density in ((4.0, 1.0), (1.0, 4.0)), a in (0.0, 1 / 8)
            witness(a, density, check)
        end
        return
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && ProjectionCirculation.main("--check" in ARGS)
