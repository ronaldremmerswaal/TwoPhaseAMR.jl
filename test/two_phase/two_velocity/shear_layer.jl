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
Stripes(; p = 0, q = 1, offset = 0.0, D = (0.01, 0.01), density = (1.0, 1.0),
    viscosity = (1.0e-5, 1.0e-5), frame = (0.0, 0.0), wave = 0.0) =
    Stripes(p, q, offset, D, density, viscosity, frame, wave)

_normal(c::Stripes) = (-c.p, c.q) ./ hypot(c.p, c.q)
_tangent(c::Stripes) = (c.q, c.p) ./ hypot(c.p, c.q)
_phase(c::Stripes, x, y, h) = mod(-c.p * x + c.q * y - c.offset * h, 1.0)
# velocities far from the interface along the tangent: jump one, equal traction
_amplitude(c::Stripes) = (a = c.D ./ c.viscosity; (-a[1], a[2]) ./ sum(a))

function _stripe_flow(c::Stripes; N = 16)
    h = 1 / N
    level(x, y) = (0.25 - abs(_phase(c, x, y - c.wave * h * cospi(2x), h) - 0.5)) / hypot(c.p, c.q)
    mesh = BlockTreeMesh(; base_mesh = (N, N), block_size = (8, 8), periodic = (true, true))
    interface = InterfaceField(mesh, level; lipschitz = 1.5)
    flow = FlowSimulation(
        mesh, TwoPhase(interface; density = c.density, dynamic_viscosity = c.viscosity);
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()),
        boundary = FreeSlip(), velocity = ntuple(_ -> (x, y, t, axis) -> c.frame[axis], 2),
    )
    model = flow.system.two_phase
    state = SL._two_velocity_flow_workspace!(flow.workspace.two_phase, model)
    op = SL._aperture_operator!(state)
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
            tangent[face.axis] * a[p] * SL.layer_excess(foot, p, SL.layer_range(op.s, foot, i)...)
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
        for fit in work.fits
            side = sign(dot(fit.normal, _normal(c)))
            @test fit.confidence ≈ 1
            @test collect(fit.thickness) ≈ collect(c.D) rtol = 1.0e-5
            @test collect(fit.amplitude) ≈ side .* collect(_amplitude(c)) rtol = 1.0e-5
            @test fit.velocity ≈ side * dot(c.frame, _tangent(c)) atol = 1.0e-6
        end
    end
end

@testset "shear layer: no shear, no layer" begin
    s = _stripe_flow(Stripes(; p = 1, q = 2, offset = 0.3, wave = 0.2))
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
        step!(s.flow, 0.4s.h; max_cycles = 500)
    end
    for p in 1:2, (i, face) in pairs(s.mesh.faces)
        u = s.flow.velocity[p].interior[i]
        @test isnan(u) || abs(u - (0.7, 0.4)[face.axis]) < 1.0e-9
    end
end

@testset "shear layer: momentum and dissipation" begin
    c = Stripes(; p = 0, offset = 0.02, D = (0.2, 0.3) ./ 16, density = (1.0, 0.1), viscosity = (1.0e-5, 4.0e-6), frame = (0.1, 0.2), wave = 0.3)
    s = _stripe_flow(c)
    project!(s.flow; max_cycles = 500)
    before = diagnostic_value(LinearMomentum(), simulation_state(s.flow))
    for _ in 1:20
        step!(s.flow, 0.2s.h; max_cycles = 500)
    end
    after = diagnostic_value(LinearMomentum(), simulation_state(s.flow))
    @test maximum(abs, after .- before) < 1.0e-11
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

# On a grid line the smallest wave makes slivers of either phase in turn. The
# faces of a full row must not notice.
@testset "shear layer: a sheet on a grid line is not kicked" begin
    for offset in (0.0, 0.5)
        s = _stripe_flow(Stripes(; offset, D = (0.15, 0.15) ./ 16, wave = 1.0e-6))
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
        @test maximum(maximum(r) - minimum(r) for r in values(rows)) < 1.0e-5
    end
end

@testset "shear layer: supported meshes" begin
    @test_throws ArgumentError TwoVelocityModel(CMDGFMProjection(), ShearLayer())
    mesh = BlockTreeMesh(;
        block_size = (4, 4), max_level = 1, periodic = (true, true),
        refine = (key, origin, extent) -> key.level == 0 && key.i == 0,
        base_mesh = (8, 8),
    )
    interface = InterfaceField(mesh, (x, y) -> abs(y - 0.5) - 0.2; lipschitz = 1)
    @test_throws ArgumentError begin
        flow = FlowSimulation(
            mesh, TwoPhase(interface; density = (1.0, 1.0), dynamic_viscosity = (1.0e-3, 1.0e-3));
            velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()), boundary = FreeSlip(),
        )
        project!(flow)
    end
end
