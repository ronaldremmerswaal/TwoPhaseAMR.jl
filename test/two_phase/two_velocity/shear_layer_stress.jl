module ShearLayerStressTests
using Test, LinearAlgebra, Random, TwoPhaseAMR
const TP = TwoPhaseAMR

layer_flow(mesh, field, velocity; density, viscosity) = FlowSimulation(
    mesh, TwoPhase(field; density, dynamic_viscosity = viscosity, surface_tension = 0.0);
    velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer()),
    velocity = (velocity, velocity), boundary = FreeSlip()
)

"Wet geometry, layers and face-slot velocities of the state of `flow`."
function viscous_state(flow)
    model, phase = flow.system.two_phase, flow.workspace.two_phase
    state = TP._two_velocity_flow_workspace!(phase, model)
    w = state.projection_workspace
    op = TP._aperture_operator!(state)
    u = copy(TP._aperture_gather!(w.values, op, flow.velocity))
    return (; model, phase, op, layer = w.layer, u)
end

fit!(v, u) = TP.shear_layers!(
    v.layer, v.op.s, v.model.interface, u, v.model.density, v.model.dynamic_viscosity
)

"Momentum of each phase in every direction."
function momentum(op, u)
    n = length(op.s.mesh.faces)
    m = op.metric.M * u
    return [sum(m[(p - 1) * n + f] for f in 1:n if op.s.mesh.faces[f].axis == d) for d in 1:2, p in 1:2]
end

# The fit only sets positive coefficients: the invariants cannot depend on it.
@testset "Shear layer stress for any velocity" begin
    mesh = BlockTreeMesh(;
        base_mesh = (32, 32), block_size = (8, 8), max_level = 1, periodic = (true, true),
        refine = (key, origin, extent) -> key.level == 0 && key.i < 2
    )
    field = InterfaceField(mesh, (x, y) -> hypot(x - 0.51, y - 0.47) - 0.27; lipschitz = 1)
    flow = layer_flow(
        mesh, field, (x, y, t, d) -> d == 1 ? sinpi(2y) : cospi(2x);
        density = (1.0, 0.01), viscosity = (1.0e-3, 2.0e-4)
    )
    v = viscous_state(flow)
    slots = v.op.slots
    axes = [mesh.faces[mod1(i, length(mesh.faces))].axis for i in slots]
    rng = MersenneTwister(1)
    for smooth in (true, false)
        smooth || (v.u[v.op.s.wet] .= randn(rng, length(v.op.s.wet)))
        u = v.op.lift * v.u[slots]
        fit!(v, u)
        @test length(v.layer.fits) > 100
        dt = 0.01
        after = TP._shear_layer_viscous_step!(copy(u), v.op, v.model, v.phase, dt, v.layer, 500)
        scale = sum(abs, v.op.metric.M * u)
        @test sum(momentum(v.op, after - u); dims = 2) ≈ zeros(2, 1) atol = 1.0e-11 * scale
        @test dot(after, v.op.metric.M, after) < dot(u, v.op.metric.M, u)
        K(x) = TP._layer_stress_add!(zeros(length(x)), v.layer.stress, v.phase.diffusion, x, 1.0)
        a, b = randn(rng, length(slots)), randn(rng, length(slots))
        @test dot(a, K(b)) ≈ dot(b, K(a)) rtol = 1.0e-12
        @test dot(a, K(a)) > 0
        for d in 1:2
            @test norm(K(Float64.(axes .== d))) < 1.0e-12 * norm(K(a))
        end
    end
end

# Uniform flow has no stress on any cut, whatever layers the fits see: drops and stripes
# in general position, on grid lines, with the smallest wave, and on a refined mesh. The
# segments of the layers add up to the whole interface, also where the smallest wave
# crosses the grid line 0.05 cells from a cell edge: the last sliver is then below the
# floor of the volume fraction.
@testset "No stress in uniform flow" begin
    rng = MersenneTwister(2)
    drop(x0, y0, r) = (x, y) -> hypot(x - x0, y - y0) - r
    stripe(p, q, offset, wave) = (x, y) ->
        (0.25 - abs(mod(q * y - p * x - offset / 16 + wave / 16 * cospi(2x + 0.006), 1.0) - 0.5)) / hypot(p, q)
    levels = Tuple{Any, Float64}[(drop(0.4 + 0.2rand(rng), 0.4 + 0.2rand(rng), 0.15 + 0.2rand(rng)), NaN) for _ in 1:20]
    push!(levels, (drop(0.5, 0.5, 0.25), NaN), (drop(0.5, 0.5, 0.23), NaN))
    for (p, q) in ((0, 1), (1, 1), (1, 2), (3, 1)), offset in (0.0, 0.5, rand(rng)), wave in (0.0, 1.0e-6, 0.3)
        push!(levels, (stripe(p, q, offset, wave), wave < 0.1 ? 2hypot(p, q) : NaN))
    end
    for (k, (level, interface)) in pairs(levels)
        refined = k % 4 == 0
        mesh = BlockTreeMesh(;
            base_mesh = (16, 16), block_size = (8, 8), max_level = refined ? 1 : 0, periodic = (true, true),
            refine = (key, origin, extent) -> refined && key.level == 0 && key.i == 0
        )
        flow = layer_flow(
            mesh, InterfaceField(mesh, level; lipschitz = 1.5), (x, y, t, d) -> 0.0;
            density = (1.0, 0.1), viscosity = (1.0e-3, 1.0e-4)
        )
        v = viscous_state(flow)
        slots, n = v.op.slots, length(mesh.faces)
        u = v.op.lift * randn(rng, length(slots))
        fit!(v, u)
        isnan(interface) || @test sum(f -> f.length, v.layer.fits) ≈ interface rtol = 1.0e-4
        TP._shear_layer_viscous_step!(copy(u), v.op, v.model, v.phase, 0.01, v.layer, 1000)
        K(x) = TP._layer_stress_add!(zeros(length(x)), v.layer.stress, v.phase.diffusion, x, 1.0)
        scale = norm(K(u[slots]), Inf)
        for d in 1:2
            uniform = [Float64(mesh.faces[mod1(i, n)].axis == d) for i in slots]
            @test norm(K(uniform), Inf) < 1.0e-11 * scale
        end
    end
end

"""
One viscous step for diffusing layers a fifth of a cell thick on interfaces along
`(q, p)`, `offset` cells away from the grid: change of the phase momenta along the
interface, and the exact change of the liquid.
"""
function thin_layer_exchange(p, q, offset, ratio)
    N = 16
    h, D, nu, dt = 1 / N, 0.2 / N, 1.0e-4, 2.0e-2
    mesh = BlockTreeMesh(; base_mesh = (N, N), block_size = (8, 8), periodic = (true, true))
    tangent = (q, p) ./ hypot(p, q)
    # Liquid in every other half of the bands q y - p x = constant.
    function distance(x, y)
        r = mod(q * y - p * x - offset * h + 0.25, 1.0) - 0.25
        return (r < 0.25 ? -r : r - 0.5) / hypot(p, q)
    end
    density = (1.0, ratio)
    far = (-ratio, 1.0) ./ (1 + ratio)      # continuous velocity and traction
    flow = layer_flow(
        mesh, InterfaceField(mesh, distance; lipschitz = 1), (x, y, t, d) -> 0.0;
        density, viscosity = nu .* density
    )
    samples = 2000
    for (i, face) in pairs(mesh.faces), phase in 1:2
        total = count = 0.0
        for k in 1:samples
            s = ((k - 0.5) / samples - 0.5) * h
            z = distance(face.center[1] + (face.axis == 2) * s, face.center[2] + (face.axis == 1) * s)
            (z < 0) == (phase == 1) || continue
            total += far[phase] * TP._erf(abs(z) / D)
            count += 1
        end
        flow.velocity[phase].interior[i] = count > 0 ? tangent[face.axis] * total / count : 0.0
    end
    flow.workspace.transport_geometry_prepared = false
    v = viscous_state(flow)
    fit!(v, v.u)
    after = TP._shear_layer_viscous_step!(copy(v.u), v.op, v.model, v.phase, dt, v.layer, 500)
    exact = 2hypot(p, q) * abs(far[1]) * (sqrt(D^2 + 4nu * dt) - D) / sqrt(pi)
    return collect(tangent)' * momentum(v.op, after - v.u), exact
end

# The exchange must not depend on where the interface lies in its cells. Two-point
# resistances between the phase means would give less than half of it.
@testset "Momentum exchange of thin straight layers" begin
    for (p, q, offset) in ((0, 1, 0.0), (0, 1, 0.01), (0, 1, 0.3), (0, 1, 0.5), (1, 2, 0.3), (1, 1, 0.3)), ratio in (1.0, 0.1)
        change, exact = thin_layer_exchange(p, q, offset, ratio)
        @test change[1] ≈ exact rtol = p == 0 ? 0.01 : 0.05
        @test change[1] ≈ -change[2] rtol = 1.0e-10
    end
end

# A flow that the mesh resolves has no layer: only the stress of the mesh acts on it.
# Otherwise the interface would resist the rigid rotation of a drop.
@testset "No layer in a linear flow" begin
    N = 32
    h = 1 / N
    level(x, y) = hypot(x - 0.51, y - 0.47) - 0.27
    mesh = BlockTreeMesh(; base_mesh = (N, N), block_size = (8, 8))
    field = InterfaceField(mesh, level; lipschitz = 1)
    flow = layer_flow(
        mesh, field, (x, y, t, d) -> 0.0; density = (1.0, 1.0), viscosity = (1.0e-3, 1.0e-3)
    )
    v = viscous_state(flow)
    s, n = v.op.s, length(mesh.faces)
    flows = (x -> (x[2], -x[1]), x -> (x[2], x[1]), x -> (x[1], -x[2]))
    for velocity in flows
        u = zeros(2n)
        for i in s.wet
            face, p, a = mesh.faces[mod1(i, n)], cld(i, n), s.apertures[i]
            x = collect(face.center)
            along = 3 - face.axis
            if a < 1        # midpoint of the wet part
                low = copy(x)
                low[along] -= h / 2
                x[along] += ((level(low...) < 0) == (p == 1) ? -1 : 1) * (1 - a) / 2 * h
            end
            u[i] = velocity(x .- 0.5)[face.axis]
        end
        fit!(v, u)
        TP._shear_layer_viscous_step!(copy(u), v.op, v.model, v.phase, 0.01, v.layer, 500)
        (; layer, flows) = v.layer.stress
        x = u[v.op.slots]
        append!(x, [TP._form(flows, r, x) for r in eachindex(flows.weights)])
        dissipation = sum(r -> layer.weights[r] * TP._form(layer, r, x)^2, eachindex(layer.weights))
        # A twentieth of what the shear stress dissipates in the cells of the interface
        @test dissipation < 0.05 * 1.0e-3 * h^2 * length(v.layer.fits)
    end
end
end
