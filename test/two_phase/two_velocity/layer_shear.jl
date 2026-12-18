module LayerShearTests
using Test, LinearAlgebra, SparseArrays, TwoPhaseAMR
const TP = TwoPhaseAMR
const h = 1 / 8
const dt = 0.005
const corrected = LayerShear(; momentum_correction = true)

function channel(
        axis = 1, lower = 1; shift = 0.0, wave = 0.0, film = false,
        coupling = LayerShear(), boundary = FreeSlip(), μ = (0.04, 0.01)
    )
    mesh = BlockTreeMesh(; block_size = (8, 8), periodic = (axis == 1, axis == 2))
    field = if iszero(wave)
        # Exact slab volumes also resolve a sliver of width 10⁻⁶ h.
        fractions = CellField(mesh)
        for j in 1:8
            a = film ? Float64(3 <= j <= 6) : clamp(4 + shift - (j - 1), 0.0, 1.0)
            selectdim(interior(fractions, 1), 3 - axis, j) .= lower == 1 ? a : 1 - a
        end
        InterfaceField(fractions)
    else
        function level(x, y)
            t, r = (x, y)[axis], (x, y)[3 - axis] - 0.5
            return (lower == 1 ? 1 : -1) * (r - h * (shift + wave * sinpi(2t)))
        end
        InterfaceField(mesh, level; lipschitz = hypot(1, 2π * wave * h), maxdepth = 24)
    end
    function velocity(x, y, time, d)
        t, r = (x, y)[axis], (x, y)[3 - axis]
        return d == axis ? tanh((r - 0.5) / h) * (1 + 0.3sinpi(2t)) : -0.4cospi(2t) * sinpi(r)
    end
    order(v) = lower == 1 ? v : reverse(v)
    physics = TwoPhase(field; density = order((2.0, 1.0)), dynamic_viscosity = order(μ))
    velocity_model = TwoVelocityModel(FluxMimeticProjection(; fitted_residual = :geometric), coupling)
    return FlowSimulation(mesh, physics; velocity_model, velocity, boundary)
end

function stress(flow)
    phase, model = flow.workspace.two_phase, flow.system.two_phase
    state = TP._two_velocity_flow_workspace!(phase, model)
    op = TP._aperture_operator!(state)
    u = TP._aperture_gather!(zeros(size(op.lift, 1)), op, flow.velocity)
    diffusion = TP._update_dynamic_viscosity!(phase.diffusion, model.interface, model.dynamic_viscosity)
    K = TP._aperture_dissipation(op, model, diffusion, u)
    return (; op, K, u, model, phase, work = state.projection_workspace.solvers)
end

function couette(axis, lower, shift)
    (; op, K, model) = stress(channel(axis, lower; shift))
    z, τ = 0.5 + shift * h, 0.4
    nf = length(op.s.mesh.faces)
    x, force = zeros(length(op.slots)), zeros(length(op.slots))
    for (j, slot) in pairs(op.slots)
        face = op.s.mesh.faces[mod1(slot, nf)]
        face.axis == axis || continue
        p, r = cld(slot, nf), face.center[3 - axis]
        # Intrinsic Couette data are averages over the wet interval, not the whole face.
        lo, hi = r - h / 2, r + h / 2
        mid = p == lower ? (lo + min(hi, z)) / 2 : (max(lo, z) + hi) / 2
        x[j] = τ * (mid - z) / model.dynamic_viscosity[p]
        force[j] = τ * h * (isone(hi) - iszero(lo))
    end
    @test sum(abs, force) ≈ 2τ
    # Round-off in the local strain stencils and cancellation of all interior loads.
    return @test norm(K * x - force, Inf) <= 256eps() * norm(K, Inf) * norm(x, Inf)
end

function midpoint(axis, lower)
    (; op, K, u, model, phase, work) = stress(channel(axis, lower; shift = 0.3, wave = 0.35))
    # A crossing *within* a cell column, not just at a mesh vertex.
    grid = TP._layer_grid!(work, op.s)
    rows = grid.x
    mixed = false
    for i in axes(rows, 1)
        cells = op.s.topology.face_cells[2, rows[i, :]]
        a = op.s.V[cells, lower] ./ h^2
        count(x -> 0 < x < 1, a) == 2 || continue
        mixed = true
        paths = TP._layer_paths(grid, op.s, i, 2)
        for j in eachindex(a)
            measure = sum(w * (j < k ? 1 : j > k ? 0 : width) for (k, width, w) in paths)
            @test measure ≈ a[j] atol = 8eps()
        end
    end
    @test mixed
    boost = -op.s.Z[op.slots, axis]
    # Allow one rounding scale per active row for the semidefinite null mode.
    tol = size(K, 1) * eps() * norm(K, Inf)
    @test norm(K - K', Inf) <= tol
    @test norm(K * boost, Inf) <= tol
    @test isposdef(Symmetric(K + tol * I))
    x = u[op.slots]
    ref = cholesky(Symmetric(op.M + (dt / 2) * K)) \ (-dt * (K * x))
    TP._aperture_viscous_step!(u, op, model, phase, dt, work, 500)
    δ = u[op.slots] - x
    mid = x + δ / 2
    loss = dt * dot(mid, K, mid)
    # Refined CG residual (64 eps), allowing for cut masses and increment cancellation.
    rtol = 64eps() * 1024
    @test phase.diffusion_solver.stats.method == :cg
    @test δ ≈ ref rtol = rtol
    @test loss > 0
    @test dot(mid, op.M, δ) ≈ -loss rtol = rtol
    @test abs(dot(boost, op.M, δ)) <= 128eps() * norm(op.M * x, 1)
    pressure = TP._aperture_project(work, op, u, dt, sqrt(eps()), 500)
    @test pressure.iterations > 0
    return @test pressure.u ≈ TP.WetProjection.project(op, u).u rtol = rtol
end

@testset "Layer shear work and traction" begin
    for axis in 1:2, lower in 1:2
        for shift in (0.0, 0.375, 0.625, 1.0e-6, 1 - 1.0e-6)
            couette(axis, lower, shift)
        end
        midpoint(axis, lower)
    end
    mesh = BlockTreeMesh(; block_size = (8, 8), periodic = (true, true))
    phases = TwoPhase(InterfaceField(mesh); density = (1.0, 1.0), dynamic_viscosity = (0.1, 0.1))
    @test_throws ArgumentError FlowSimulation(
        mesh, phases; velocity_model = TwoVelocityModel(FluxMimeticProjection(), LayerShear())
    )
    @test_throws ArgumentError TwoVelocityModel(CMDGFMProjection(), corrected)
    @test_throws ArgumentError TwoVelocityModel(GeometricMimeticProjection(), LayerShear())
    @test_throws ArgumentError channel(; boundary = NoSlip())
    invalid = channel(; film = true)
    initial = copy(interior(invalid.interface, 1))
    @test_throws ArgumentError step!(invalid, dt)
    @test interior(invalid.interface, 1) == initial
end

function momentum(axis, lower)
    flow = channel(axis, lower; shift = 0.375, coupling = corrected)
    model = flow.system.two_phase
    old = TP.WetProjection.assemble(flow.interface; density = model.density, projection = model.pressure_projection)
    grid = TP._layer_grid!(nothing, old.s)
    nf = length(old.s.mesh.faces)
    u = TP._aperture_gather!(zeros(2nf), old, flow.velocity)
    correction(v, scale) = TP._layer_momentum(old, v, grid, model.dynamic_viscosity .* scale, dt, 0.0)
    S = correction(u, 1.0)
    impulse = S * u
    @test !iszero(impulse) && iszero(S + S')
    # Short stencils followed by sums over at most nf physical faces per phase.
    tol = nf * eps() * norm(S, Inf)
    @test abs(dot(u, impulse)) <= tol * dot(u, u)
    for p in 1:2
        boost = zeros(2nf)
        boost[((p - 1) * nf + 1):(p * nf)] .= 1
        @test norm(S * boost, Inf) <= tol
        @test abs(dot(boost, impulse)) <= tol * norm(u, Inf)
    end
    poison = copy(u)
    poison[iszero.(old.s.apertures)] .= NaN
    @test correction(poison, 1.0) == S
    # At fixed gaps the active variance bound scales like the diffusion length √ν.
    a, b, c = (norm(correction(u, σ)) for σ in (1.0e-10, 1.0e-14, 1.0e-18))
    @test norm(S) > a > b > c > 0
    @test a / b ≈ 100 && b / c ≈ 100
    @test iszero(correction(u, 0.0))
    # One small isolated gap: the uncapped partition variance is a(1-a)g².
    lo, hi = (lower - 1) * nf, (2 - lower) * nf
    v = zeros(2nf)
    v[hi .+ vec(grid.x)] .= 1
    gap = v[lo + grid.x[2, 5]] = 0.01
    fraction = 0.375
    F = dt * model.density[lower] * h / 2 * fraction * (1 - fraction) * gap^2
    expected = zeros(2nf)
    expected[lo + grid.x[1, 4]], expected[lo + grid.x[3, 4]] = -F, F
    @test correction(v, 1.0) * v ≈ expected
    perm = [lo .+ vec(grid.x); hi .+ vec(grid.x)]
    return S[perm, perm]
end

function first_step(coupling, μ; shift = 0.0, wave = 0.0)
    flow = channel(; coupling, μ, shift, wave)
    step!(flow, dt)
    wy = flow.workspace.two_phase.two_velocity[].advection
    flux = (wy.liquid_flux, wy.gas_flux, wy.open_flux)
    u = vcat(flow.velocity[1].interior, flow.velocity[2].interior)
    return (; u, flux, fraction = interior(flow.interface.fraction, 1), pressure = interior(flow.pressure, 1))
end

@testset "Bounded layer momentum" begin
    # A linear shear has donor gaps proportional to centroid spacing and needs no correction.
    # With a flat exterior, only the cut-to-donor gap contributes, up to the variance cap.
    a = 0.25
    for g in (1 + a, -1 - a)
        @test iszero(TP._layer_slope(a, g, 2g / (1 + a), Inf))
        variance = a * (1 - a) * g^2
        for cap in (variance / 2, 2variance)
            @test -g * TP._layer_slope(a, g, 0.0, cap) ≈ min(cap, variance)
        end
    end
    # Compare both charts of the molecular bound to an independent integral.
    function integral(f, a, b)
        n = 2048
        step = (b - a) / n
        return step / 3 * (f(a) + f(b) + sum((isodd(i) ? 4 : 2) * f(a + i * step) for i in 1:(n - 1)))
    end
    for b in (0.05, 0.5, 2.0, 2.1, 4.0, 10.0)
        outer = integral(x -> TP._layer_erf(x / b), 2 + a, 3 + a)
        variance = b * integral(x -> TP._layer_erfc(x)^2, 0.0, min((1 + a) / b, 10.0))
        cap, _ = TP._layer_caps(a, a, 2.0, b, 1.0, 1.0)
        @test cap ≈ variance / outer^2 rtol = 1.0e-9
    end
    base = momentum(1, 1)
    for (axis, lower) in ((2, 1), (1, 2), (2, 2))
        @test momentum(axis, lower) ≈ base
    end
    for geometry in ((; shift = 0.004), (; wave = 0.35))
        off, on = (first_step(law, (0.04, 0.01); geometry...) for law in (LayerShear(), corrected))
        @test off.flux == on.flux && off.fraction == on.fraction
        @test minimum(on.fraction[:, 4]) < 1 # the initially flat layer crosses a grid line
        wet = isfinite.(off.u)
        @test isfinite.(on.u) == wet
        @test norm(on.u[wet] - off.u[wet], Inf) > sqrt(eps()) * norm(off.u[wet], Inf)
    end
    inviscid(law) = first_step(law, (0.0, 0.0); wave = 0.35)
    @test isequal(inviscid(corrected), inviscid(InterphaseDrag()))
    @test_throws ArgumentError channel(; coupling = corrected, μ = (0.004, 0.01))
    @test_throws ArgumentError step!(channel(; coupling = corrected, shift = -1.5), dt)
end
end
