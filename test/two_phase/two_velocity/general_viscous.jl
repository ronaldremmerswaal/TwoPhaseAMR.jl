module GeneralViscousTests
using Test, LinearAlgebra, SparseArrays, TwoPhaseAMR
const TP = TwoPhaseAMR

include(joinpath(@__DIR__, "..", "..", "..", "examples", "17_lgpi", "lgpi.jl"))

const MU = (1.0e-3, 1.75e-5)
const RHO = (1000.0, 1.0)

function fixture(
        n, shape; μ = MU, ρ = RHO, periodic = (false, false),
        graded = false, bed = false, paired = false,
        coupling = GeneralShear(), boundary = FreeSlip(),
        projection = nothing
    )
    mesh = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (4, 4),
        max_level = Int(graded), periodic
    )
    if graded
        front(x, y) = hypot(x - 0.24, y - 0.32) - 0.13
        tmp = InterfaceField(mesh, front; lipschitz = 1)
        adapt!(
            AMRWorkspace(mesh, tmp), InterfaceRefinementIndicator(tmp; level = 1);
            step = 1, force = true
        )
    end
    geometry = bed ? GeometryField(
            mesh, (x, y) -> hypot(x / 0.9, y / 0.14) - 1;
            lipschitz = 1 / 0.14, atol = 1.0e-8, maxdepth = 28,
        ) : nothing
    field = InterfaceField(mesh, shape; geometry, lipschitz = 2, atol = 1.0e-9, maxdepth = 30)
    physics = TwoPhase(field; density = ρ, dynamic_viscosity = μ, surface_tension = 0.0)
    proj = isnothing(projection) ?
        FluxMimeticProjection(; fitted_residual = :geometric, paired_inertia = paired) : projection
    flow = FlowSimulation(
        mesh, physics; geometry, boundary,
        velocity_model = TwoVelocityModel(proj, coupling),
        velocity = (FaceVelocity(mesh), FaceVelocity(mesh)),
    )
    model, phase = flow.system.two_phase, flow.workspace.two_phase
    state = TP._two_velocity_flow_workspace!(phase, model)
    op = TP._aperture_operator!(state)
    d = TP._update_dynamic_viscosity!(phase.diffusion, field, μ)
    q = TP._general_traces(op, model.interface)
    return (;
        flow, op, model, phase, state, work = state.projection_workspace.solvers,
        d, q, mesh, n, μ, ρ,
    )
end

function sample(fun, c)
    (; mesh, op, q) = c
    nf = length(mesh.faces)
    x = zeros(length(op.slots))
    for (j, i) in pairs(op.slots)
        f, p = mod1(i, nf), cld(i, nf)
        face = mesh.faces[f]
        X = face.center
        axis = face.axis
        open = 1.0
        if !isnothing(c.model.interface.geometry)
            geom = c.model.interface.geometry
            open = geom.aperture[f]
            _, _, lo, hi, _, _ = TP._ls_stag_open_part(geom, face, open)
            X = Base.setindex(X, (lo + hi) / 2, 3 - axis)
        end
        if 0 < q.a[f] < 1 && q.col[f] != q.col[f + nf]
            sign = (p == 1) == (q.flags[f] == TP._MIMETIC_LIQUID_LOW) ? -1 : 1
            X = Base.setindex(
                X, X[3 - axis] + sign * face.area * (open - op.s.apertures[i]) / 2, 3 - axis,
            )
        end
        x[j] = fun(X..., p, axis)
    end
    return x
end

function inside_mask(c, margin = 3)
    h = 1 / c.n
    nf = length(c.mesh.faces)
    return [
        begin
            X, Y = c.mesh.faces[mod1(slot, nf)].center
            min(X, Y, 1 - X, 1 - Y) > margin * h
        end for slot in c.op.slots
    ]
end

function couette(c, nx, ny, offset = 0.31)
    n = c.n
    h = 1 / n
    μ = c.μ
    normal = hypot(nx, ny)
    nx /= normal
    ny /= normal
    φ(x, y) = nx * (x - 0.5) + ny * (y - 0.5) - h * offset
    x = sample(c) do X, Y, p, d
        r = φ(X, Y)
        ut = r / μ[p]
        un = 0.0
        d == 1 ? ny * ut + nx * un : -nx * ut + ny * un
    end
    u0 = c.op.lift * x
    K = TP._aperture_dissipation(c.op, c.model, c.d, u0)
    native_model = (;
        interface = c.model.interface, density = c.model.density,
        dynamic_viscosity = c.model.dynamic_viscosity, interphase_drag = nothing,
    )
    Kn = TP._aperture_dissipation(c.op, native_model, c.d, u0)
    inside = inside_mask(c)
    force = norm((K * x)[inside], Inf) / (h * maximum(μ))
    native = norm((Kn * x)[inside], Inf) / (h * maximum(μ))
    return (; x, K, Kn, force, native, inside)
end

function spin_field(c, nx, ny, offset = 0.31, rate = 0.3)
    n = c.n
    h = 1 / n
    normal = hypot(nx, ny)
    nx /= normal
    ny /= normal
    φ(x, y) = nx * (x - 0.5) + ny * (y - 0.5) - h * offset
    return sample(c) do X, Y, p, d
        r = φ(X, Y)
        s = ny * (X - 0.5) - nx * (Y - 0.5)
        ut, un = -rate * r, rate * s
        d == 1 ? ny * ut + nx * un : -nx * ut + ny * un
    end
end

function interior_rows(c, F)
    s, d = c.op.s, c.d
    nc = size(s.V, 1)
    h = 1 / c.n
    insidecell = [
        all(
            t -> min(t...) > 3h && max(t...) < 1 - 3h,
            TP.cellcenter(c.mesh, c.q.refs[k].block, c.q.refs[k].i, c.q.refs[k].j)
        )
            for k in 1:nc
    ]
    P = d.stress_interpolation_transpose
    keep = falses(length(F.W))
    for r in eachindex(F.W)
        k, idx = F.kind[r], F.index[r]
        if k in (:shear, :tt, :nn, :variation, :transition, :corner)
            keep[r] = 1 <= idx <= nc && insidecell[idx]
        elseif k === :native
            if idx <= 2nc
                keep[r] = insidecell[cld(idx, 2)]
            else
                cells = [rowvals(P)[j] for j in nzrange(P, idx)]
                keep[r] = !isempty(cells) && all(insidecell[cells])
            end
        else
            f = idx
            cells = s.topology.face_cells[:, f]
            keep[r] = all(c -> 1 <= c <= nc && insidecell[c], cells)
        end
    end
    return keep
end

function bubble(n; paired = false)
    mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (4, 4), periodic = (true, true))
    field = InterfaceField(
        mesh, (x, y) -> hypot(x - 0.48, y - 0.52) - 0.24;
        lipschitz = 1, atol = 1.0e-9, maxdepth = 30
    )
    physics = TwoPhase(field; density = RHO, dynamic_viscosity = MU, surface_tension = 0.0)
    proj = FluxMimeticProjection(; fitted_residual = :geometric, paired_inertia = paired)
    flow = FlowSimulation(
        mesh, physics; boundary = FreeSlip(),
        velocity_model = TwoVelocityModel(proj, GeneralShear()),
    )
    model, phase = flow.system.two_phase, flow.workspace.two_phase
    state = TP._two_velocity_flow_workspace!(phase, model)
    op = TP._aperture_operator!(state)
    d = TP._update_dynamic_viscosity!(phase.diffusion, field, MU)
    return (;
        flow, op, model, phase, state, work = state.projection_workspace.solvers,
        d, mesh, n,
    )
end

function translations(s)
    n = length(s.mesh.faces)
    Z = zeros(2n, 4)
    for p in 1:2
        i = ((p - 1) * n + 1):(p * n)
        @views Z[i, (2p - 1):2p] .= s.Z[i, :]
    end
    return Z
end

function paired_invariants(base, op)
    s, m = op.s, op.metric
    δ = s.Q - base.s.Q
    Z = translations(s)
    z = norm(δ * Z, Inf)
    V = zeros(size(δ, 1), 2)
    for c in axes(s.V, 1), p in 1:2, d in 1:2
        V[4(c - 1) + 2(p - 1) + d, d] = s.V[c, p]
    end
    moment = norm(δ' * V, Inf) / maximum(s.V)
    W = Diagonal(m.mass)
    Sb = base.metric.M - base.s.Q' * W * base.s.Q
    residual = norm(m.M - s.Q' * W * s.Q - Sb - δ' * W * δ, Inf) / maximum(m.mass)
    return (;
        z, moment, residual, change = norm(δ, Inf),
        mdiff = norm(m.M - base.metric.M, Inf),
    )
end

function moving_paired(n)
    h = 1 / n
    μ = (10.0, 1.0)
    mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (4, 4), periodic = (true, true))
    φ(x, y) = abs(y - 0.5 - 0.27 / n * sinpi(2 * (x - 0.25 / n))) - 0.25
    field = InterfaceField(mesh, φ; lipschitz = 1, atol = 1.0e-9, maxdepth = 30)
    physics = TwoPhase(field; density = μ, dynamic_viscosity = μ, surface_tension = 0.0)
    proj = FluxMimeticProjection(; fitted_residual = :geometric, paired_inertia = true)
    plain = FluxMimeticProjection(; fitted_residual = :geometric)
    flow = FlowSimulation(
        mesh, physics;
        velocity_model = TwoVelocityModel(proj, nothing),
    )
    state = TP._two_velocity_flow_workspace!(flow.workspace.two_phase, flow.system.two_phase)
    w, wy = state.projection_workspace, state.advection
    old = TP._aperture_operator!(state)
    plain_old = TP.WetProjection.assemble(field; density = μ, projection = plain)
    u = old.s.Z * [0.4, 0.6]
    dt = 0.16 / n
    TP._aperture_carrier!(w.carrier, old, u)
    TP._subtract_slip_curl!(w.circulation, w.carrier, old, field, u)
    advect!(field, w.carrier, dt, wy; sweep_order = (1, 2))
    TP._restore_slip_curl!(wy, w.circulation.z, dt)
    op = TP._aperture_operator!(state)
    plain_new = TP.WetProjection.assemble(field; density = μ, projection = plain)
    births = length(setdiff(op.s.wet, old.s.wet))
    losses = length(setdiff(old.s.wet, op.s.wet))
    flux = (wy.liquid_flux, wy.gas_flux)
    C = TP.WetTransport.transport(old.s, op.s, old.metric, op.metric, flux)
    Δ = op.metric.M - old.metric.M
    gcl = norm((C + Δ) * translations(op.s), Inf)
    _, source, mid, _ = TP.WetTransport.transport_maps(old.s, op.s, old.metric, op.metric, flux)
    energy = norm(C + C' + Δ + mid' * Diagonal(source) * mid, Inf)
    return (; old, op, plain_old, plain_new, births, losses, gcl, energy)
end

function lgpi_short()
    scale = 20.0
    initial = lgpi_initial_condition(; scale)
    base_mesh = (40, 24)
    block_size = (4, 4)
    coarse_dy = initial.domain[2] / base_mesh[2]
    block_height = block_size[2] * coarse_dy
    ymin = ceil((initial.bathymetry_axes[2] + 2coarse_dy) / block_height) *
        block_height + coarse_dy / 2
    mesh = BlockTreeMesh(
        base_mesh = base_mesh, block_size = block_size,
        extent = initial.domain, periodic = (false, false),
        max_level = 2,
    )
    geometry = GeometryField(
        mesh, initial.bathymetry_levelset;
        lipschitz = initial.bathymetry_lipschitz, atol = 1.0e-8, maxdepth = 28,
    )
    interface = InterfaceField(
        mesh, initial.interface_levelset; geometry,
        lipschitz = initial.interface_lipschitz, atol = 1.0e-8, maxdepth = 28,
    )
    velocity = (FaceVelocity(mesh), FaceVelocity(mesh))
    physics = TwoPhase(
        interface; density = (1.0e3, 1.0), dynamic_viscosity = (1.0e-3, 1.75e-5),
        surface_tension = 7.3e-2, gravity = (0.0, -9.81),
    )
    refinement = (
        InterfaceRefinementIndicator(interface; level = 2, ymin),
        VorticityRefinementIndicator(
            velocity[1]; refine_tolerance = 0.25, coarsen_tolerance = 0.25 / 3,
            maximum_level = 2, ymin,
        ),
    )
    adaptation = AMRWorkspace(mesh, interface, geometry, velocity)
    for pass in 1:3
        adapt!(adaptation, refinement; step = pass, force = true).changed || break
        initialize!(
            geometry.solid, initial.bathymetry_levelset;
            lipschitz = initial.bathymetry_lipschitz, atol = 1.0e-8, maxdepth = 28
        )
        refresh_geometry!(geometry)
        initialize!(
            interface, initial.interface_levelset;
            lipschitz = initial.interface_lipschitz, atol = 1.0e-8, maxdepth = 28
        )
        for phase in velocity
            fill!(phase.interior, 0)
            fill!(phase.boundary, 0)
        end
    end
    model = TwoVelocityModel(
        FluxMimeticProjection(; fitted_residual = :geometric, paired_inertia = true),
        GeneralShear(),
    )
    flow = FlowSimulation(
        mesh, physics; velocity, velocity_model = model, geometry,
        boundary = FreeSlip(), numerics = NavierStokesOptions(),
    )
    function state()
        return SimulationState(
            flow.velocity, flow.pressure, flow.system,
            flow.time, flow.steps, flow.workspace,
        )
    end
    volume0 = diagnostic_value(PhaseVolume(), state())
    for _ in 1:3
        stats = step!(flow, 2.0e-4; tolerance = sqrt(eps()))
        @test stats.converged
    end
    volume1 = diagnostic_value(PhaseVolume(), state())
    tol = max(2 * flow.steps + flow.mesh_updates, 1) *
        interface.fraction_floor * prod(mesh.extent)
    finite = all(all(isfinite, interior(flow.pressure, b)) for b in eachindex(mesh.blocks)) &&
        all(all(!isinf, v.interior) && all(!isinf, v.boundary) for v in flow.velocity) &&
        all(all(isfinite, interior(interface, b)) for b in eachindex(mesh.blocks))
    return (;
        flow, volume0, volume1, tol, finite,
        levels = maximum(b.key.level for b in mesh.blocks),
        refined = any(b -> b.key.level == 2, mesh.blocks),
    )
end

@testset "General shear Couette and symmetry" begin
    @test_throws ArgumentError TwoVelocityModel(
        CMDGFMProjection(), GeneralShear(),
    )
    @test_throws ArgumentError FluxMimeticProjection(; paired_inertia = :yes)
    @test FluxMimeticProjection().paired_inertia == false
    results = []
    for (graded, label) in ((false, "uniform"), (true, "2:1 AMR"))
        h = 1 / 8
        nrm = hypot(0.4, 1.0)
        nx, ny = 0.4 / nrm, 1.0 / nrm
        φ(x, y) = nx * (x - 0.5) + ny * (y - 0.5) - h * 0.31
        c = fixture(8, φ; graded = graded)
        (; K, force, native, x) = couette(c, 0.4, 1.0)
        sym = norm(K - K', Inf) / norm(K, Inf)
        shift = 1.0e-9 * norm(K, Inf)
        psd = isposdef(Symmetric(Array(K) + shift * I))
        println("general_couette $label force=$force native=$native sym=$sym psd=$psd")
        @test force < 1.0e-8
        @test native > 1.0e-1
        @test sym < 1.0e-12
        @test psd
        push!(results, (; c, K, x))
        # Rigid rotation has zero interior force and zero interior dissipation.
        xr = spin_field(c, 0.4, 1.0)
        Kr = TP._aperture_dissipation(c.op, c.model, c.d, c.op.lift * xr)
        inside = inside_mask(c)
        rotation = norm((Kr * xr)[inside], Inf) / (h * maximum(c.μ))
        F = TP._general_factors(c.op, c.model, c.d)
        G = F.E * xr
        keep = interior_rows(c, F)
        diss = sum(r -> F.W[r] * abs2(G[r]), findall(keep); init = 0.0)
        scale = h^2 * maximum(c.μ) * (norm(xr, Inf) / h)^2
        println("general_rotation $label residual=$rotation diss=$diss scale=$scale")
        @test rotation < 1.0e-8
        @test diss <= 1.0e-12 * max(scale, 1.0)
    end
    # Embedded-solid contact: within about 2h of cut cells GeneralShear
    # leaves a localized residual (~1e2 normalized, ~0.1 benchmark units)
    # where the native LS-STAG closure is exact for an affine field at the
    # affected face.  Away from solids (outside the 3h solid-contact band)
    # the Couette force stays at the ~1e-9 normalized floor.  The band
    # bounds below are regression limits, 1.5 times the measured maxima at
    # the current n=8/n=16 bed fixtures (band 7247.28 / 15183.12, where
    # general and native agree to 0.4% at the wall/bed corner; interior
    # force peak 116.02 / 137.29).
    band_bound = Dict(8 => 1.5 * 7247.281319430353, 16 => 1.5 * 15183.123770056)
    force_bound = Dict(8 => 1.5 * 116.02293731299184, 16 => 1.5 * 137.291701039434)
    nrm = hypot(0.4, 1.0)
    nx, ny = 0.4 / nrm, 1.0 / nrm
    for n in (8, 16)
        h = 1 / n
        φbed(x, y) = nx * (x - 0.5) + ny * (y - 0.5) - h * 0.31
        cbed = fixture(n, φbed; graded = true, bed = true)
        rbed = couette(cbed, 0.4, 1.0)
        nf = length(cbed.mesh.faces)
        band = [
            begin
                f = cbed.mesh.faces[mod1(slot, nf)]
                0.14 < f.center[2] < 0.14 + 3h
            end for slot in cbed.op.slots
        ]
        far = [
            begin
                f = cbed.mesh.faces[mod1(slot, nf)]
                X, Y = f.center
                min(X, Y - 0.14, 1 - X, 1 - Y) > 3h
            end for slot in cbed.op.slots
        ]
        scale = h * maximum(cbed.μ)
        band_general = norm((rbed.K * rbed.x)[band], Inf) / scale
        band_native = norm((rbed.Kn * rbed.x)[band], Inf) / scale
        far_force = norm((rbed.K * rbed.x)[far], Inf) / scale
        println(
            "general_bed n=$n force=$(rbed.force) native=$(rbed.native) " *
                "band_gen=$band_general band_nat=$band_native far=$far_force"
        )
        @test isfinite(rbed.force)
        @test rbed.force <= force_bound[n]
        @test band_general <= band_bound[n]
        @test far_force < 1.0e-8
        @test norm(rbed.K - rbed.K', Inf) <= 1.0e-10 * norm(rbed.K, Inf)
        @test isposdef(Symmetric(Array(rbed.K) + 1.0e-9 * norm(rbed.K, Inf) * I))
    end
end

@testset "General shear momentum and paired inertia" begin
    for paired in (false, true)
        c = bubble(8; paired)
        o = c.op
        n = c.mesh
        x = [sin(1.7j) + 0.3cos(2.1j) for j in 1:length(o.slots)]
        u0 = o.lift * x
        P0 = o.s.Z' * (o.metric.M * u0)
        dt = 0.01 / 8^2 / maximum(c.model.dynamic_viscosity ./ c.model.density)
        u = copy(u0)
        TP._aperture_viscous_step!(u, o, c.model, c.phase, dt, c.work, 500)
        P1 = o.s.Z' * (o.metric.M * u)
        x1 = [u[i] for i in o.slots]
        K = TP._aperture_dissipation(o, c.model, c.d, u0)
        mid = (x + x1) / 2
        loss = dot(mid, K, mid)
        energy = dot(x, o.M, x) - dot(x1, o.M, x1)
        println("general_momentum paired=$paired momentum=$(norm(P1 - P0, Inf)) loss=$loss energy=$energy")
        @test norm(P1 - P0, Inf) <= 1.0e-10 * max(1.0, norm(P0, Inf))
        @test loss > 0
        @test abs(energy - 2 * dt * loss) <= 1.0e-9 * max(energy, 1.0)
        @test norm(K - K', Inf) <= 1.0e-12 * norm(K, Inf)
        @test isposdef(Symmetric(Array(K) + 1.0e-9 * norm(K, Inf) * I))
    end

    n = 8
    h = 1 / n
    mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (4, 4), periodic = (true, true))
    field = InterfaceField(
        mesh, (x, y) -> abs(y - 0.5 - 0.27h * sinpi(2 * (x - 0.25h))) - 0.25;
        lipschitz = 1, atol = 1.0e-9, maxdepth = 30,
    )
    density = (10.0, 1.0)
    proj = FluxMimeticProjection(; fitted_residual = :geometric, paired_inertia = true)
    flow = FlowSimulation(
        mesh, TwoPhase(field; density, dynamic_viscosity = (1.0, 1.0));
        velocity_model = TwoVelocityModel(proj, nothing),
    )
    state = TP._two_velocity_flow_workspace!(flow.workspace.two_phase, flow.system.two_phase)
    op = TP._aperture_operator!(state)
    base = TP.WetProjection.assemble(field; density, projection = FluxMimeticProjection(; fitted_residual = :geometric))
    inv = paired_invariants(base, op)
    println("paired_static change=$(inv.change) mdiff=$(inv.mdiff) z=$(inv.z) moment=$(inv.moment) residual=$(inv.residual)")
    @test inv.change > 0
    @test inv.mdiff > 0
    @test inv.z < 1.0e-12
    @test inv.moment < 1.0e-12
    @test inv.residual < 1.0e-11 * maximum(op.metric.mass)
    @test isposdef(Symmetric(op.M))
    @test isposdef(Symmetric(TP.WetGeometry.restrict(op.metric.M, op.s.wet)))

    moving = moving_paired(16)
    println("paired_moving births=$(moving.births) losses=$(moving.losses) gcl=$(moving.gcl) energy=$(moving.energy)")
    @test moving.births > 0 && moving.losses > 0
    @test norm(moving.old.s.Q - moving.plain_old.s.Q, Inf) > 0
    @test norm(moving.op.s.Q - moving.plain_new.s.Q, Inf) > 0
    @test moving.gcl < 1.0e-11
    @test moving.energy < 1.0e-11
    @test isposdef(Symmetric(moving.op.M))
end

@testset "LGPI scale-20 short run with GeneralShear and paired inertia" begin
    run = lgpi_short()
    println(
        "lgpi_short levels=$(run.levels) refined=$(run.refined) " *
            "vol0=$(run.volume0) vol1=$(run.volume1) tol=$(run.tol) finite=$(run.finite)"
    )
    @test run.refined
    @test run.finite
    @test abs(run.volume1[1] - run.volume0[1]) <= run.tol
    @test abs(run.volume1[2] - run.volume0[2]) <= run.tol
end
end
