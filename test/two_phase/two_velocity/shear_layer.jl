using Test, TwoPhaseAMR, LinearAlgebra, Random

const SL = TwoPhaseAMR

# Gas and liquid stripes of slope p/q on a periodic box, with a shear layer of
# thicknesses `D` (liquid, gas) and unit velocity jump on both interfaces, in a
# frame that moves with `frame`. `wave` is the amplitude of a wave in cells.
struct Stripes
    p::Int
    q::Int
    offset::Float64
    D::NTuple{2, Float64}
    density::NTuple{2, Float64}
    viscosity::NTuple{2, Float64}
    frame::NTuple{2, Float64}
    wave::Float64
end
Stripes(;
    p = 0, q = 1, offset = 0.0, D = (0.01, 0.01), density = (1.0, 1.0),
    viscosity = (1.0e-5, 1.0e-5), frame = (0.0, 0.0), wave = 0.0
) =
    Stripes(p, q, offset, D, density, viscosity, frame, wave)

_normal(c::Stripes) = (-c.p, c.q) ./ hypot(c.p, c.q)
_tangent(c::Stripes) = (c.q, c.p) ./ hypot(c.p, c.q)
_phase(c::Stripes, x, y, h) = mod(-c.p * x + c.q * y - c.offset * h, 1.0)
# velocities far from the interface along the tangent: jump one, equal traction
_amplitude(c::Stripes) = (a = c.D ./ c.viscosity; (-a[1], a[2]) ./ sum(a))

function _stripe_flow(c::Stripes; N = 16, refined = false)
    h = 1 / N
    level(x, y) = (0.25 - abs(_phase(c, x, y - c.wave * h * cospi(2x), h) - 0.5)) / hypot(c.p, c.q)
    mesh = BlockTreeMesh(;
        base_mesh = (N, N), block_size = (8, 8), periodic = (true, true), max_level = refined ? 1 : 0,
        refine = (key, origin, extent) -> refined && key.level == 0 && origin[1] < 0.4,
    )
    interface = InterfaceField(mesh, level; lipschitz = 1.5)
    flow = FlowSimulation(
        mesh, TwoPhase(interface; density = c.density, dynamic_viscosity = c.viscosity);
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()),
        boundary = FreeSlip(), velocity = ntuple(_ -> (x, y, t, axis) -> c.frame[axis], 2),
    )
    model = flow.system.two_phase
    state = SL._two_velocity_flow_workspace!(flow.workspace.two_phase, model)
    op = SL._aperture_operator!(state)
    geometry = SL._layer_geometry(op.s, SL._mimetic_face_sides!(Int8[], interface, op.s.topology, op.s.apertures))
    # exact averages of the layers over the wet parts of the faces
    n, normal, tangent, a = length(mesh.faces), _normal(c), _tangent(c), _amplitude(c)
    u = zeros(2n)
    for i in op.s.wet
        face, p = mesh.faces[mod1(i, n)], cld(i, n)
        z = map((0.25, 0.75)) do at
            (mod(_phase(c, face.center..., h) - at + 0.5, 1.0) - 0.5) / hypot(c.p, c.q)
        end
        k = abs(z[1]) <= abs(z[2]) ? 1 : 2
        side = k == 1 ? 1.0 : -1.0
        foot = SL.ShearLayerFit(
            face.center .- z[k] .* normal, side .* normal, h, 0.0, 0.0,
            (1.0, 1.0), c.D, 1.0, (0, 0)
        )
        u[i] = c.frame[face.axis] +
            tangent[face.axis] * a[p] * SL.layer_excess(foot, p, SL.layer_range(geometry, foot, i)...)
    end
    SL._aperture_scatter!(flow.velocity, op, u)
    return (; flow, mesh, model, state, op, u, h)
end

_momentum(op, u) = op.s.Z' * (op.metric.M * u)

@testset "shear layer: straight layers are reproduced" begin
    for (p, q) in ((0, 1), (1, 2), (1, 1)), offset in (0.02, 0.3),
            (density, viscosity) in (((1.0, 1.0), (1.0e-5, 1.0e-5)), ((1.0, 1.0e-3), (1.0e-5, 1.5e-7)))
        # thicknesses of layers of the same age
        nu = viscosity ./ density
        c = Stripes(; p, q, offset, D = 0.5 / 32 .* sqrt.(nu ./ maximum(nu)), density, viscosity, frame = (0.3, -0.2))
        s = _stripe_flow(c; N = 32)
        work = SL.shear_layers!(SL.ShearLayerWorkspace(), s.op.s, s.model.interface, s.u, density, viscosity)
        @test length(work.fits) >= 64
        side(fit) = sign(dot(fit.normal, _normal(c)))
        close(a, b) = isapprox(collect(a), collect(b); rtol = 1.0e-5)
        @test all(fit -> fit.confidence ≈ 1 && close(fit.thickness, c.D), work.fits)
        @test all(fit -> close(fit.amplitude, side(fit) .* _amplitude(c)), work.fits)
        @test all(fit -> isapprox(fit.velocity, side(fit) * dot(c.frame, _tangent(c)); atol = 1.0e-6), work.fits)
    end
end

@testset "shear layer: no shear, no layer" for refined in (false, true)
    s = _stripe_flow(Stripes(; p = 1, q = 2, offset = 0.3, wave = 0.2); refined)
    n = length(s.mesh.faces)
    uniform = zeros(2n)
    for i in s.op.s.wet
        uniform[i] = s.mesh.faces[mod1(i, n)].axis == 1 ? 0.7 : 0.4
    end
    work = SL.shear_layers!(
        SL.ShearLayerWorkspace(), s.op.s, s.model.interface, uniform, s.model.density, s.model.dynamic_viscosity
    )
    @test isempty(work.fits)
    SL._aperture_scatter!(s.flow.velocity, s.op, uniform)
    for _ in 1:5
        step!(s.flow, 0.2s.h; max_cycles = 500)
    end
    @test all(1:2) do p
        all(pairs(s.mesh.faces)) do (i, face)
            u = s.flow.velocity[p].interior[i]
            isnan(u) || abs(u - (0.7, 0.4)[face.axis]) < 1.0e-9
        end
    end
end

_distance(a, b) = maximum(k -> maximum(abs, interior(a, k) .- interior(b, k)), eachindex(a.mesh.blocks))

# A flow with the layer model on a box of N cells per side, with the face-slot velocity
# `value(x, y, phase, axis)` in the wet parts.
function _layer_flow(level, value; N, density = (1.0, 1.0), viscosity, periodic = (true, true))
    mesh = BlockTreeMesh(; base_mesh = (N, N), block_size = (8, 8), periodic)
    interface = InterfaceField(mesh, level; lipschitz = 1.5)
    flow = FlowSimulation(
        mesh, TwoPhase(interface; density, dynamic_viscosity = viscosity);
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()),
        boundary = FreeSlip(), velocity = ntuple(_ -> (x, y, t, axis) -> 0.0, 2),
    )
    model = flow.system.two_phase
    state = SL._two_velocity_flow_workspace!(flow.workspace.two_phase, model)
    op = SL._aperture_operator!(state)
    n = length(mesh.faces)
    u = zeros(2n)
    for i in op.s.wet
        face = mesh.faces[mod1(i, n)]
        u[i] = value(face.center..., cld(i, n), face.axis)
    end
    SL._aperture_scatter!(flow.velocity, op, u)
    return (; flow, mesh, interface, model, state, op, u, h = 1 / N)
end
_fits(s, u = s.u) = SL.shear_layers!(
    SL.ShearLayerWorkspace(), s.op.s, s.interface, u, s.model.density, s.model.dynamic_viscosity
)

# Two liquid films at rest, four cells thick, of slope 1/2 in a periodic box; the gas
# between them slides with +1 and -1 in turn, so the two sides of a film carry layers of
# opposite jump. `shift` moves the films, in cells along y over two. The averages over the
# wet parts of the faces come from the geometry of the films alone.
function _film_flow(shift; frame, N = 32, D = 0.2)
    h = 1 / N
    phase(x, y) = mod(2y - x - shift * h, 1.0)
    half = 2h * sqrt(5)                     # half a film, in the phase
    level(x, y) = (min(abs(phase(x, y) - 0.25), abs(phase(x, y) - 0.75)) - half) / sqrt(5)
    # the edges of the films: place, gas velocity beyond and direction into the gas
    edges = ((0.25 - half, -1.0, -1.0), (0.25 + half, 1.0, 1.0), (0.75 - half, 1.0, -1.0), (0.75 + half, -1.0, 1.0))
    tangent, normal = (2, 1) ./ sqrt(5), (-1, 2) ./ sqrt(5)
    function value(x, y, p, axis)
        distances = map(e -> (mod(phase(x, y) - e[1] + 0.5, 1.0) - 0.5) / sqrt(5), edges)
        k = argmin(abs.(distances))
        _, gas, side = edges[k]
        z = (p == 2 ? side : -side) * distances[k]          # distance into the phase
        width = h * abs(normal[3 - axis])                   # of a face, across the film
        mean = SL._erf_mean(max(z - width / 2, 0.0) / (D * h), (z + width / 2) / (D * h))
        along = gas / 2 + ((p == 1 ? 0.0 : gas) - gas / 2) * mean
        return frame[axis] + tangent[axis] * along
    end
    return _layer_flow(level, value; N, viscosity = (1.0e-6, 1.0e-6))
end

@testset "shear layer: the two sides of a thin film do not mix" begin
    frame = (0.7, 0.3)
    s = _film_flow(0.3; frame)
    dt = 0.2s.h
    step!(s.flow, dt; max_cycles = 500)
    exact = _film_flow(0.3 + (2frame[2] - frame[1]) * dt / s.h; frame).interface
    # the films translate with the frame
    @test _distance(s.interface.fraction, exact.fraction) < 1.0e-4
end

# Where the interface meets a wall, the wall closes the surface of the gas in the cell: the
# chords still add up to the interface.
@testset "shear layer: chords at walls" begin
    for angle in (30.0, 60.0)
        normal = (sind(angle), cosd(angle))
        s = _layer_flow(
            (x, y) -> (x - 0.5) * normal[1] + (y - 0.513) * normal[2],
            (x, y, p, axis) -> (p == 1 ? 1.0 : -1.0) * (axis == 1 ? normal[2] : -normal[1]);
            N = 32, viscosity = (1.0e-5, 1.0e-5), periodic = (false, false)
        )
        @test sum(f -> f.length, _fits(s).fits) ≈ 1 / maximum(normal) rtol = 1.0e-10
    end
end

# One layer thinner than the bound on its thickness, the other a cell thick: the fit is the
# minimum under its bounds and does not depend on which phase is called liquid.
@testset "shear layer: liquid and gas may be relabelled" begin
    N = 32
    nu = 0.01 / N           # no layer is thinner than sqrt(4 nu h / slip) = 0.2h at unit slip
    layers = (0.05, 1.0) ./ N
    s = _stripe_flow(Stripes(; offset = 0.3, D = layers, viscosity = (nu, nu)); N)
    # the other phase in the same stripes, with the velocity field of `s` again after the sign
    r = _stripe_flow(Stripes(; offset = 0.3 + N / 2, D = reverse(layers), viscosity = (nu, nu)); N)
    fits(s, u) = SL.shear_layers!(
        SL.ShearLayerWorkspace(), s.op.s, s.model.interface, u, s.model.density, s.model.dynamic_viscosity
    ).fits
    a, b = fits(s, s.u), fits(r, -r.u)
    @test length(a) == length(b) > 0
    @test all(zip(a, b)) do (f, g)
        all(isapprox.(f.point, g.point; atol = 1.0e-9)) && isapprox(f.traction, g.traction; rtol = 1.0e-6) &&
            all(isapprox.(f.thickness, reverse(g.thickness); rtol = 1.0e-6))
    end
end

# A face that a single segment barely reaches takes its layer by the window of that segment:
# the velocity of the interface does not jump when the segment leaves the face.
@testset "shear layer: faces at the end of a segment" begin
    h = 1 / 32
    velocities = map((0.364, 0.366)) do shift
        center = (0.5 + (0.11 + shift) * h, 0.5 + 0.37h)
        s = _layer_flow(
            (x, y) -> hypot(x - center[1], y - center[2]) - 3h,
            (x, y, p, axis) -> p == 2 && axis == 1 ? 1.0 : 0.0; N = 32, viscosity = (1.0e-4, 1.0e-4)
        )
        w = s.state.projection_workspace
        SL._aperture_carrier!(w.carrier, s.op, s.u)
        SL._split_sliding!(w.sliding, _fits(s), w.circulation, s.op, s.interface, s.u)
        w.sliding.interface
    end
    @test maximum(abs, velocities[1] - velocities[2]) < 0.05        # a gas stream of speed one
end

# Slivers come and go along a sheet with the smallest wave. What a face moves between a cell
# with the phase and one without it would be lost: no unknown of the empty cell takes it.
@testset "shear layer: momentum next to empty cells" begin
    N = 16
    s = _layer_flow(
        (x, y) -> (0.25 - abs(mod(2y - x + 1.0e-6 / N * cospi(2x + 0.006), 1.0) - 0.5)) / sqrt(5),
        (x, y, p, axis) -> axis == 1 ? (p == 2 ? 1.0 : -1.0) + 0.3sinpi(2y) : 0.3cospi(2x);
        N, viscosity = (1.0e-3, 1.0e-3)
    )
    project!(s.flow; max_cycles = 500)
    momentum() = diagnostic_value(LinearMomentum(), simulation_state(s.flow))
    before = momentum()
    for _ in 1:20
        step!(s.flow, 0.2s.h; max_cycles = 500)
    end
    @test maximum(abs, momentum() .- before) < 1.0e-9
end

# A gas film a fifth of a cell thick on a liquid layer one cell thick: the data of the gas
# end within the film, and a layer as old as that of the liquid would be far thicker, with an
# amplitude far beyond the data.
@testset "shear layer: a thin film bounds its layer" begin
    N = 32
    h = 1 / N
    level(x, y) = 0.1h - abs(y - 0.5 - 0.1h)
    function value(x, y, p, axis)
        axis == 1 || return 0.0
        p == 2 && return 0.63       # Couette: the film carries the traction of the liquid layer
        za, zb = max(y - h / 2 - 0.5 - 0.2h, 0.0), y + h / 2 - 0.5 - 0.2h
        return zb > 0 ? 0.1 * SL._erf_mean(za / h, zb / h) : 0.0
    end
    fits = _fits(_layer_flow(level, value; N, density = (1.0, 1.0e-3), viscosity = (1.0e-3, 1.8e-5))).fits
    @test !isempty(fits)
    @test maximum(f -> maximum(abs, f.amplitude), fits) < 7          # the film moves at 0.63
end

# A shear that the mesh resolves fits a layer of any thickness: at the bound it fades out.
@testset "shear layer: a resolved shear is no layer" begin
    N = 32
    y0 = 0.25 + 0.3 / N
    s = _layer_flow(
        (x, y) -> abs(y - y0 - 0.25) - 0.25, (x, y, p, axis) -> axis == 1 ? sinpi(2(y - y0)) / 2pi : 0.0;
        N, viscosity = (1.0e-3, 1.0e-3)
    )
    work = _fits(s)
    @test !isempty(work.fits)
    @test all(f -> maximum(abs, f.amplitude) < 1.0e-12, work.fits)
end

# Cells of saturated profiles leave the velocity of the interface to an extrapolation, and
# the only gas cell is a sliver whose wild value must not allow it (the fit of a drop just
# above a pool).
@testset "shear layer: no extrapolation of the interface velocity" begin
    function cells(list)        # (from, to, value, weight) in cells h, one segment each
        d = SL._LayerData()
        for (j, (za, zb, value, weight)) in enumerate(list)
            push!(d.za, za / 64); push!(d.zb, zb / 64); push!(d.slot, j)
            push!(d.row, j); push!(d.segment, j); push!(d.coefficient, 1.0)
            push!(d.value, value); push!(d.weight, weight)
        end
        foreach(v -> resize!(v, length(list)), (d.shape, d.change, d.mean, d.slope))
        return d
    end
    liquid = cells([(0.0, 1.0, -1.338, 1.0), (0.0, 0.881, -1.625, 0.0292), (1.0, 2.0, -0.657, 0.747), (1.0, 1.834, -0.762, 0.0475)])
    gas = cells([(0.0, 0.002, -6.151, 2.47e-6)])
    mu, rho = (1.0e-3, 1.8e-5), (1.0, 1.0e-3)
    uI, T, D, confidence = SL._layer_solve((liquid, gas), mu, mu ./ rho, 1 / 64)
    # the layer that fits these data has a velocity of -5 at the interface and amplitudes of 1000
    @test confidence * abs(T) * maximum(D ./ mu) < 1
end

# Liquid and gas slide along the interface with different velocities. However the
# faces cut an inclined interface, that does not move it. A common velocity shifts it.
@testset "shear layer: sliding phases do not move the interface" begin
    # Rayleigh layers: the thicknesses are as the roots of the kinematic viscosities
    layers = (
        (; D = (0.2, 0.2) ./ 16, density = (1.0, 1.0), viscosity = (1.0e-5, 1.0e-5)),
        (; D = (0.1, 0.2) ./ 16, density = (1.0, 0.1), viscosity = (1.0e-5, 4.0e-6)),
    )
    for (p, q) in ((0, 1), (1, 2), (1, 1)), offset in (0.0, 0.02, 0.3), layer in layers,
            frame in ((0.0, 0.0), (0.7, 0.3))
        stripes(at) = Stripes(; p, q, offset = at, frame, layer...)
        s = _stripe_flow(stripes(offset))
        dt = 0.2s.h
        step!(s.flow, dt; max_cycles = 500)
        exact = _stripe_flow(stripes(offset + (q * frame[2] - p * frame[1]) * dt / s.h)).model.interface
        @test _distance(s.model.interface.fraction, exact.fraction) < 1.0e-6
    end
end

# Momentum of the two phases of every cell.
function _cell_momentum(op, u)
    c = op.s.Q * u
    return [
        sum(op.s.density[p] * op.s.V[k, p] * c[4(k - 1) + 2(p - 1) + e] for p in 1:2)
            for e in 1:2, k in axes(op.s.V, 1)
    ]
end

# A flat layer without viscosity is carried exactly: its interface, its profile and the momentum
# of its cells move as one. Thinner than the cells, a cell thick, thin and crossing the faces
# that its interface cuts, and with a good part of its profile on the mesh alone. The stripes
# are wide enough for the two layers of each not to reach each other.
@testset "shear layer: a carried flat layer keeps its momentum" begin
    for (p, q, D, frame, n, steps, bound) in (
            (0, 1, 0.25, (0.7, 0.3), 16, 40, 2.0e-3), (1, 1, 1.0, (0.7, 0.3), 32, 40, 1.0e-3),
            (1, 1, 0.5, (-0.2, 0.2), 32, 2, 2.0e-3), (0, 1, 3.0, (0.0, 0.3), 32, 2, 4.0e-3),
        )
        stripes(at) = Stripes(; p, q, offset = at, D = (D, D) ./ n, frame, viscosity = (1.0e-9, 1.0e-9))
        s = _stripe_flow(stripes(0.3); N = n)
        dt = 0.2s.h
        for _ in 1:steps
            step!(s.flow, dt; max_cycles = 500)
        end
        exact = _stripe_flow(stripes(0.3 + (q * frame[2] - p * frame[1]) * steps * dt / s.h); N = n)
        op = SL._aperture_operator!(s.state)
        u = SL._aperture_gather!(zeros(length(exact.u)), op, s.flow.velocity)
        # largest error in a cell, per cell area, velocity jump and time
        error = maximum(abs, _cell_momentum(op, u) - _cell_momentum(exact.op, exact.u))
        @test error < bound * steps * dt * s.h^2
    end
end

# Whatever volumes cross the faces, what the mesh carries of the velocities keeps the kinetic
# energy and leaves a uniform velocity as it is. The velocities of the cells are exact for a
# component that is uniform and, between full cells, for one that is a parabola in its direction.
# A uniform flux carries a linear velocity like the mean of two cells, also beside the interface.
@testset "shear layer: the transport by the mesh keeps the energy" for refined in (false, true)
    s = _stripe_flow(Stripes(; p = 1, q = 2, offset = 0.3, D = (0.2, 0.2), wave = 1.0); refined).op.s
    random, n = MersenneTwister(1), length(s.mesh.faces)
    flux = ntuple(p -> [s.apertures[f + (p - 1) * n] > 0 ? randn(random) : 0.0 for f in 1:n], 2)
    foreach(volumes -> volumes[1:3:end] .= 0.0, flux)     # nothing crosses some of the faces
    work = SL._WetColumns()
    full = SL.WetTransport.full_cells!(work.full, s, s)
    @test any(full)
    K, out = SL.WetTransport.carried_flux(s, full, flux, work)
    @test maximum(abs, K + K') < 1.0e-14
    @test K * ones(size(K, 2)) ≈ out ./ 2

    work.full = full
    active = [s.V[fld1(r, 4), 1 + ((r - 1) % 4) ÷ 2] > 0 for r in axes(s.Q, 1)]
    cells, _ = SL.WetTransport.endpoint_maps!(work, s.Q, s.Q, active, active, s)
    axis = [s.mesh.faces[mod1(i, n)].axis for i in 1:2n]
    along(d, k) = [s.apertures[i] > 0 && axis[i] == d ? s.mesh.faces[mod1(i, n)].center[d]^k : 0.0 for i in 1:2n]
    for d in 1:2
        @test cells * along(d, 0) ≈ s.Q * along(d, 0)
        parabola, count, worst = cells * along(d, 2), 0, 0.0
        for c in axes(full, 1), p in 1:2
            ref = SL._layer_cell_ref(s.mesh, c)
            x = cellcenter(s.mesh, ref.block, ref.i, ref.j)[d]
            # not where the next faces lie beyond the periodic boundary
            full[c, p] && 0.2 < x < 0.8 || continue
            low, high = d == 1 ? (4, 2) : (1, 3)
            i, j = s.topology.face_cells[1, s.topology.sides[low, c]], s.topology.face_cells[2, s.topology.sides[high, c]]
            full[i, p] && full[j, p] || continue
            count += 1
            worst = max(worst, abs(parabola[4(c - 1) + 2(p - 1) + d] - x^2))
        end
        @test count > 10 && worst < 1.0e-14

        t = s.topology
        uniform = ntuple(p -> [axis[f] == d ? s.apertures[f + (p - 1) * n] * t.area[f] : 0.0 for f in 1:n], 2)
        linear = [cellcenter(s.mesh, ref.block, ref.i, ref.j)[d] for c in axes(full, 1) for ref in (SL._layer_cell_ref(s.mesh, c),) for _ in 1:4]
        wide = SL.WetTransport.carried_flux(s, full, uniform, work)[1] * linear
        difference = wide - SL.WetTransport.cell_flux(s, uniform)[1] * linear
        count, worst = 0, 0.0
        for c in axes(full, 1), p in 1:2
            full[c, p] && 0.2 < linear[4c] < 0.8 || continue
            low, high = d == 1 ? (4, 2) : (1, 3)
            i, j = t.face_cells[1, t.sides[low, c]], t.face_cells[2, t.sides[high, c]]
            full[i, p] && full[j, p] || continue
            # one level only: the mean of fourth order ends at a transition
            k, l = t.face_cells[1, t.sides[low, i]], t.face_cells[2, t.sides[high, j]]
            t.spacing[k] == t.spacing[c] == t.spacing[l] || continue
            count += 1
            worst = max(worst, maximum(abs, difference[4(c - 1) + 2(p - 1) .+ (1:2)]))
        end
        @test count > 10 && worst < 1.0e-14
    end
end

# A drop that moves with the fluid around it has no layer, but the velocity varies from a
# small wet part to its neighbour. Nothing may pull the two together: a step of vanishing
# length changes neither the velocities nor the energy.
@testset "shear layer: small parts without a layer keep their velocity" begin
    mesh = BlockTreeMesh(; base_mesh = (32, 32), block_size = (8, 8), periodic = (true, true))
    interface = InterfaceField(mesh, (x, y) -> hypot(x - 0.5, y - 0.5) - 0.2; lipschitz = 1.5)
    vortex(x, y, t, axis) = axis == 1 ? sinpi(2x) * cospi(2y) : -cospi(2x) * sinpi(2y)
    flow = FlowSimulation(
        mesh, TwoPhase(interface; density = (1.0, 0.1), dynamic_viscosity = (1.0e-6, 1.0e-7));
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()),
        boundary = FreeSlip(), velocity = (vortex, vortex),
    )
    project!(flow; max_cycles = 500)
    energy() = sum(diagnostic_value(KineticEnergy(), simulation_state(flow)))
    step!(flow, 1.0e-9; max_cycles = 500)
    before, start = map(v -> copy(v.interior), flow.velocity), energy()
    step!(flow, 1.0e-9; max_cycles = 500)
    state = SL._two_velocity_flow_workspace!(flow.workspace.two_phase, flow.system.two_phase)
    s, n = SL._aperture_operator!(state).s, length(mesh.faces)
    small = [i for i in s.wet if s.apertures[i] < 0.5]
    confidence = SL.layer_confidence!(state.projection_workspace.layer, 2n)
    @test length(small) > 50 && all(iszero, confidence[small])
    change = maximum(i -> abs(flow.velocity[cld(i, n)].interior[mod1(i, n)] - before[cld(i, n)][mod1(i, n)]), s.wet)
    @test change < 1.0e-6
    @test abs(energy() / start - 1) < 1.0e-9
end

# The small parts of a layer lose the inertia that ties parts without a layer to their neighbours.
# How well the layer is known differs from step to step, and after a change of the mesh, or at the
# start, nothing is known yet. That alone must not change a velocity: in a step of vanishing length
# the relative motion of a part of .3 h would otherwise grow by half. The layer along the grid gets
# a disturbance that does not move the interface at all.
@testset "shear layer: what is known about a layer does not change a velocity" for slope in (1, 0)
    c = Stripes(; p = slope, q = 1, offset = 0.3, D = (0.03, 0.03), viscosity = (1.0e-6, 1.0e-6))
    (; flow, mesh) = _stripe_flow(c; N = 32)
    rng, size = MersenneTwister(7), 0.02
    for v in flow.velocity
        rows = randn(rng, 32)
        noise(face) = slope == 1 ? randn(rng) : face.axis == 1 ? rows[ceil(Int, 32face.center[2])] : 0.0
        v.interior .+= size .* noise.(mesh.faces)
    end
    project!(flow; max_cycles = 500)
    before = map(v -> copy(v.interior), flow.velocity)
    step!(flow, 1.0e-9; max_cycles = 500)
    state = SL._two_velocity_flow_workspace!(flow.workspace.two_phase, flow.system.two_phase)
    s, n = SL._aperture_operator!(state).s, length(mesh.faces)
    small = [i for i in s.wet if s.apertures[i] < 0.5]
    confidence = SL.layer_confidence!(state.projection_workspace.layer, 2n)
    @test length(small) >= 64 && all(>(0.9), confidence[small])
    change = maximum(i -> abs(flow.velocity[cld(i, n)].interior[mod1(i, n)] - before[cld(i, n)][mod1(i, n)]), s.wet)
    @test change < 0.05size
end

# Where the interface lies on grid lines the faces are the interface, and nothing slides through
# them, not even where a layer runs up against a bump or a step.
@testset "shear layer: corners on grid lines keep the volume" begin
    mesh = BlockTreeMesh(; base_mesh = (16, 16), block_size = (8, 8), periodic = (true, false))
    fraction = CellField(mesh)
    for ref in SL._cell_references(mesh)
        x, y = cellcenter(mesh, ref.block, ref.i, ref.j)
        SL._set!(fraction, y < 0.5 + 0.125 * (0.2 < x < 0.5) + 0.0625 * (0.6 < x < 0.7) ? 1.0 : 0.0, ref)
    end
    flow = FlowSimulation(
        mesh, TwoPhase(InterfaceField(fraction); density = (1.0, 0.01), dynamic_viscosity = (1.0e-5, 1.0e-6));
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()), boundary = FreeSlip(),
        velocity = ((x, y, t, axis) -> 0.0, (x, y, t, axis) -> axis == 1 ? 1.0 : 0.0),
    )
    project!(flow; max_cycles = 500)
    volume() = diagnostic_value(PhaseVolume(), simulation_state(flow))
    before = volume()
    step!(flow, 0.2 / 16; max_cycles = 500)
    @test maximum(abs, volume() .- before) < 1.0e-9
end

# The fluid between a wall and the next face moves with the mean of the two velocities, and so
# does the segment of a layer in this cell.
@testset "shear layer: a segment next to a wall" begin
    h = 1 / 16
    mesh = BlockTreeMesh(; base_mesh = (16, 16), block_size = (8, 8), periodic = (false, true))
    interface = InterfaceField(mesh, (x, y) -> x - 0.4h; lipschitz = 1.5)
    flow = FlowSimulation(
        mesh, TwoPhase(interface; density = (1.0, 0.1), dynamic_viscosity = (1.0e-5, 1.0e-6));
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()), boundary = FreeSlip(),
        velocity = ((x, y, t, axis) -> 0.0, (x, y, t, axis) -> axis == 2 ? 1.0 : 0.0),
    )
    project!(flow; max_cycles = 500)
    model = flow.system.two_phase
    state = SL._two_velocity_flow_workspace!(flow.workspace.two_phase, model)
    op, work = SL._aperture_operator!(state), SL.ShearLayerWorkspace()
    u = SL._aperture_gather!(zeros(2length(mesh.faces)), op, flow.velocity)
    SL.shear_layers!(work, op.s, interface, u, model.density, model.dynamic_viscosity)
    stretching = [face.axis == 1 ? face.center[1] : 0.0 for face in mesh.faces]
    shifts = SL.layer_shifts!(work, op.s, stretching, 1.0)
    @test length(shifts) == 16 && all(≈(h / 2), abs.(shifts))
end

# A drop at rest has no layer. The interface then moves with the phase velocities as in Flux
# MM, and only the capillary force of Flux MM does the work of that motion: with the force of
# sliding phases a drop gains energy until it breaks up.
@testset "shear layer: a drop at rest feels the force of Flux MM" begin
    velocities = map((ShearLayer(), InterphaseDrag())) do closure
        mesh = BlockTreeMesh(; base_mesh = (24, 24), block_size = (8, 8), periodic = (true, true))
        interface = InterfaceField(mesh, (x, y) -> hypot(x - 0.5, y - 0.5) - 0.15; lipschitz = 1.5)
        flow = FlowSimulation(
            mesh, TwoPhase(
                interface; density = (1.0, 1.0e-3), dynamic_viscosity = (1.0e-8, 1.0e-11), surface_tension = 0.15
            );
            velocity_model = TwoVelocityModel(FluxMimeticProjection(), closure), boundary = FreeSlip(),
        )
        step!(flow, 1.0e-3; max_cycles = 500)
        wet = SL._current_phase_face_apertures!(flow.interface)
        reduce(vcat, [ifelse.(a .> 0, v.interior, 0.0) for (a, v) in zip(wet, flow.velocity)])
    end
    largest = maximum(abs, velocities[2])
    @test largest > 0
    @test maximum(abs, velocities[1] - velocities[2]) < 1.0e-6 * largest
end

# The closure and Flux MM with the transport of fourth order differ by the layers alone. In a
# drop that moves with a vortex there are none: a step of the two is the same, and not that of
# second order.
@testset "shear layer: without layers it is Flux MM of order 4" begin
    vortex(x, y, t, axis) = axis == 1 ? sinpi(2x) * cospi(2y) : -cospi(2x) * sinpi(2y)
    function after_a_step(closure, scheme)
        mesh = BlockTreeMesh(; base_mesh = (32, 32), block_size = (8, 8), periodic = (true, true))
        interface = InterfaceField(mesh, (x, y) -> hypot(x - 0.5, y - 0.5) - 0.2; lipschitz = 1.5)
        flow = FlowSimulation(
            mesh, TwoPhase(interface; density = (1.0, 0.1), dynamic_viscosity = (1.0e-10, 1.0e-11));
            velocity_model = TwoVelocityModel(FluxMimeticProjection(), closure), boundary = FreeSlip(),
            velocity = (vortex, vortex), numerics = NavierStokesOptions(; advection = AdvectionOptions(; scheme)),
        )
        project!(flow; max_cycles = 500)
        step!(flow, 0.01; max_cycles = 500, tolerance = 1.0e-12)
        wet = SL._current_phase_face_apertures!(flow.interface)
        return reduce(vcat, [ifelse.(a .> 0, v.interior, 0.0) for (a, v) in zip(wet, flow.velocity)])
    end
    layers = after_a_step(ShearLayer(), SymmetryPreserving())
    fourth = after_a_step(InterphaseDrag(), SymmetryPreserving(; order = 4))
    second = after_a_step(InterphaseDrag(), SymmetryPreserving())
    @test maximum(abs, layers - fourth) < 1.0e-6
    @test maximum(abs, layers - second) > 1.0e-4
end

# A small vortex on a uniform flow is carried with fourth order in space. With the means of two
# faces and of two cells the error would be 5.5e-2 here, with only the second of them of fourth
# order 3.4e-2.
@testset "shear layer: a carried vortex" begin
    n, flow_speed, small, time = 16, (1.0, 0.5), 0.01, 0.25
    mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (8, 8), periodic = (true, true))
    mean = sinpi(1 / n) / (pi / n)      # of the velocity over a face
    function vortex(x, y, t, axis)
        a, b = 2(x - flow_speed[1] * t), 2(y - flow_speed[2] * t)
        return flow_speed[axis] + small * mean * (axis == 1 ? sinpi(a) * cospi(b) : -cospi(a) * sinpi(b))
    end
    flow = FlowSimulation(
        mesh, TwoPhase(InterfaceField(mesh, (x, y) -> -1.0); density = (1.0, 0.1), dynamic_viscosity = (1.0e-9, 1.0e-10));
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()),
        boundary = FreeSlip(), velocity = (vortex, vortex),
    )
    for _ in 1:80
        step!(flow, time / 80; max_cycles = 500)
    end
    exact = FaceVelocity(mesh)
    set_velocities!(exact, vortex; time)
    error = norm(flow.velocity[1].interior - exact.interior) / sqrt(length(mesh.faces)) / small
    @test error < 3.0e-3
end

@testset "shear layer: phases that move alike are transported by the sweeps" begin
    mesh = BlockTreeMesh(;
        base_mesh = (16, 16), block_size = (8, 8), periodic = (true, true), max_level = 1,
        refine = (key, origin, extent) -> key.level == 0 && origin[1] < 0.4,
    )
    velocity = FaceVelocity(mesh)
    for (i, face) in pairs(mesh.faces)
        velocity.interior[i] = (0.7, -0.4)[face.axis]
    end
    sweeps, sliding = map(1:2) do _
        InterfaceField(mesh, (x, y) -> hypot(x - 0.45, y - 0.5) - 0.2; lipschitz = 1)
    end
    start = deepcopy(sliding.fraction)
    phases = (velocity, velocity)
    work = map(field -> WYAdvectionWorkspace(field, phases), (sweeps, sliding))
    alike = SL.SlidingPhases(phases, mesh)
    foreach(sweep -> copyto!(sweep.interior, velocity.interior), alike.sweep)
    for order in ((1, 2), (2, 1), (1, 2), (2, 1))
        advect!(sweeps, phases, 0.01, work[1]; sweep_order = order)
        SL.reconstruct!(sliding)
        SL._freeze_phase_apertures!(sliding, work[2])
        SL._advect_transport_substep!(sliding, alike, 0.01, work[2]; sweep_order = order)
    end
    @test _distance(sliding.fraction, start) > 0.1
    @test _distance(sliding.fraction, sweeps.fraction) < 1.0e-12
end

# Cells run empty and full in a violent flow. What they lack of a phase is held
# back, volume and bounds are kept up to the fragments below `fraction_floor`.
@testset "shear layer: volume and bounds in a rough flow" for refined in (false, true)
    s = _stripe_flow(Stripes(; p = 1, q = 2, offset = 0.3, D = (0.2, 0.2) ./ 16, density = (1.0, 0.1), wave = 2.0); refined)
    random = MersenneTwister(3)
    SL._aperture_scatter!(s.flow.velocity, s.op, s.u .+ 0.3 .* randn(random, length(s.u)))
    project!(s.flow; max_cycles = 500)
    volume() = diagnostic_value(PhaseVolume(), simulation_state(s.flow))
    before = volume()
    for _ in 1:10
        step!(s.flow, 0.5 * stable_timestep(s.flow); max_cycles = 500)
    end
    @test maximum(abs, volume() .- before) < 1.0e-9
    @test all(b -> all(0 .<= interior(s.model.interface.fraction, b) .<= 1), eachindex(s.mesh.blocks))
end

@testset "shear layer: momentum and dissipation" for refined in (false, true)
    c = Stripes(; p = 0, offset = 0.02, D = (0.2, 0.3) ./ 16, density = (1.0, 0.1), viscosity = (1.0e-5, 4.0e-6), frame = (0.1, 0.2), wave = 0.3)
    s = _stripe_flow(c; refined)
    project!(s.flow; max_cycles = 500)
    before = diagnostic_value(LinearMomentum(), simulation_state(s.flow))
    for _ in 1:20
        step!(s.flow, 0.1s.h; max_cycles = 500)
    end
    after = diagnostic_value(LinearMomentum(), simulation_state(s.flow))
    # Round-off, but for the fragments below `fraction_floor` that are dropped at grid lines.
    @test maximum(abs, after .- before) < 1.0e-9
    # The stresses dissipate for any velocities and any step, slivers included.
    op = SL._aperture_operator!(s.state)
    w = s.state.projection_workspace
    noise = op.lift * randn(MersenneTwister(1), length(op.slots))
    for dt in (1.0e-3, 1.0, 1.0e3)
        u = copy(noise)
        SL.shear_layers!(w.layer, op.s, s.model.interface, u, s.model.density, s.model.dynamic_viscosity)
        SL._shear_layer_viscous_step!(u, op, s.model, s.flow.workspace.two_phase, dt, w.layer, 500)
        @test dot(u, op.inertia, u) < dot(noise, op.inertia, noise)
        @test _momentum(op, u) ≈ _momentum(op, noise) atol = 1.0e-9
    end
end

# On a grid line a tiny wave makes slivers of either phase in turn. The faces of a
# full row must not notice more than the wave itself.
@testset "shear layer: a sheet on a grid line is not kicked" begin
    for offset in (0.0, 0.5)
        s = _stripe_flow(Stripes(; offset, D = (0.15, 0.15) ./ 16, wave = 1.0e-4))
        project!(s.flow; max_cycles = 500)
        for _ in 1:10
            step!(s.flow, 0.2s.h; max_cycles = 500)
        end
        mesh, velocity = s.mesh, s.flow.velocity
        op = SL._aperture_operator!(s.state)
        rows = Dict{Tuple{Int, Int}, Vector{Float64}}()
        for i in op.s.wet
            f, p = mod1(i, length(mesh.faces)), cld(i, length(mesh.faces))
            face = mesh.faces[f]
            face.axis == 1 && op.s.apertures[i] > 0.4 || continue
            push!(get!(rows, (p, round(Int, 2face.center[2] / s.h)), Float64[]), velocity[p].interior[f])
        end
        @test maximum(maximum(r) - minimum(r) for r in values(rows)) < 5.0e-4
    end
end

# A layer that grows by viscosity changes more than the velocities of the cells when the
# mesh cuts it obliquely. The faces must get the velocities of the grown layer.
@testset "shear layer: viscosity gives an inclined layer the grown profile" begin
    N = 32
    h, dt = 1 / N, 0.2 / N
    for (p, q) in ((1, 1), (1, 2)), D in (0.25h, 0.5h)
        nu = 0.02D^2 / 4dt
        layer(D) = _stripe_flow(Stripes(; p, q, offset = 0.3, D = (D, D), viscosity = (nu, nu)); N)
        s, later = layer(D), layer(sqrt(D^2 + 4nu * dt))
        # the slivers of a step know the confidence in the layers at its start
        w = s.state.projection_workspace
        SL.shear_layers!(w.layer, s.op.s, s.model.interface, s.u, s.model.density, s.model.dynamic_viscosity)
        SL.layer_confidence!(w.layer, length(s.u))
        w.op = nothing
        op = SL._aperture_operator!(s.state)
        u = SL._shear_layer_viscous_step!(copy(s.u), op, s.model, s.flow.workspace.two_phase, dt, w.layer, 500)
        size(x) = sqrt(dot(x, op.metric.M * x))
        @test size(u - later.u) < 0.03 * size(later.u - s.u)
    end
end

@testset "shear layer: an inclined interface at rest does not creep" begin
    N = 24
    h, dt = 1 / N, 0.2 / N
    D = 0.4h
    nu = 0.02D^2 / 4dt
    s = _stripe_flow(Stripes(; p = 1, q = 2, offset = 0.3, D = (D, D), viscosity = (nu, nu)); N)
    start = deepcopy(s.model.interface.fraction)
    for _ in 1:60
        step!(s.flow, dt; max_cycles = 500)
    end
    @test _distance(s.model.interface.fraction, start) < 1.0e-3
end

# A wavy layer is carried upwards through the rows of cells. Volumes that slide along an
# interface that has already moved on put drops back into the cells that it has just left.
@testset "shear layer: nothing stays behind in the cells that it leaves" begin
    N = 16
    s = _stripe_flow(Stripes(; offset = 0.3, D = (0.4, 0.4) ./ N, viscosity = (1.0e-6, 1.0e-6), frame = (0.0, 0.6), wave = 0.1); N)
    behind = 0.0
    for _ in 1:40
        step!(s.flow, 0.15s.h; max_cycles = 500)
        a = zeros(N, N)
        for (b, block) in pairs(s.mesh.blocks), I in CartesianIndices(interior(s.model.interface.fraction, b))
            i, j = round.(Int, block.origin .* N) .+ Tuple(I)
            a[i, j] = interior(s.model.interface.fraction, b)[I]
        end
        # the two cells beyond an interface that is well inside its own cell
        for i in 1:N, up in (-1, 1)
            j = argmax(j -> minimum(a[i, mod1(j + k, N)] for k in -2:2), 1:N)
            while a[i, mod1(j + up, N)] > 0.01
                j += up
            end
            a[i, mod1(j, N)] < 0.95 && (behind = max(behind, a[i, mod1(j + up, N)], a[i, mod1(j + 2up, N)]))
        end
    end
    @test behind == 0
end

# Gas slides over liquid above a curved bed, and against a cylinder in the interface.
@testset "shear layer: next to a solid" for bed in (
        (x, y) -> y - 0.2 - 0.1cospi(2x), (x, y) -> hypot(x - 0.5, y - 0.45) - 0.17,
    )
    mesh = BlockTreeMesh(; base_mesh = (32, 32), block_size = (8, 8), periodic = (true, false))
    geometry = GeometryField(mesh, bed; lipschitz = 1.5)
    field = InterfaceField(mesh, (x, y) -> y - 0.51 - 0.02cospi(2x); geometry, lipschitz = 1.5)
    flow = FlowSimulation(
        mesh, TwoPhase(field; density = (1.0, 0.01), dynamic_viscosity = (1.0e-4, 1.0e-5), surface_tension = 1.0e-3, gravity = (0.0, -1.0));
        geometry, boundary = FreeSlip(), velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()),
        velocity = ((x, y, t, axis) -> axis == 1 ? -0.2 : 0.0, (x, y, t, axis) -> axis == 1 ? 1.0 : 0.0)
    )
    project!(flow; max_cycles = 500)
    volume() = diagnostic_value(PhaseVolume(), simulation_state(flow))
    before = volume()
    for _ in 1:15
        step!(flow, 0.5stable_timestep(flow); max_cycles = 500)
    end
    # up to the fragments below `fraction_floor`
    @test maximum(abs, volume() .- before) < 1.0e-9
    @test diagnostic_value(MaximumVelocity(), simulation_state(flow)) < 2
end

# The gas next to a drop in water-air conditions weighs nothing: what a sliver of it does on
# its own would show as spurious currents.
@testset "shear layer: a carried drop is quiet" begin
    N, R, sigma = 24, 0.2, 1.0
    mesh = BlockTreeMesh(; base_mesh = (N, N), block_size = (8, 8), periodic = (true, true))
    field = InterfaceField(mesh, (x, y) -> hypot(x - 0.5, y - 0.5) - R; lipschitz = 1)
    flow = FlowSimulation(
        mesh, TwoPhase(field; density = (1.0, 1.0e-3), dynamic_viscosity = (1.0e-3, 2.0e-5), surface_tension = sigma);
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()),
        velocity = ntuple(_ -> (x, y, t, axis) -> (1.0, 0.5)[axis], 2)
    )
    worst = 0.0
    for _ in 1:100
        step!(flow, 0.5stable_timestep(flow); max_cycles = 500)
        for p in 1:2, (f, face) in pairs(mesh.faces)
            v = flow.velocity[p].interior[f]
            isfinite(v) && (worst = max(worst, abs(v - (1.0, 0.5)[face.axis])))
        end
    end
    @test worst < 2
end

@testset "shear layer: requirements" begin
    @test_throws ArgumentError TwoVelocityModel(CMDGFMProjection(), ShearLayer())
end
