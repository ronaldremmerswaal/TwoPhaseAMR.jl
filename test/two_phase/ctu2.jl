# CTU2, the linear interface flux for phase momentum and staggered phase scalars.
using Test, TwoPhaseAMR
using Random: MersenneTwister

"""Share of a phase in a cell and its centroid, relative to the centre of the cell and in units of it."""
function ctu2_phase_part(interface, cell, liquid)
    get = TwoPhaseAMR._get
    fraction = get(interface.conditional_fraction, cell)
    0 < fraction < 1 || return (liquid ? fraction : 1 - fraction), (0.0, 0.0)
    sign = liquid ? 1 : -1
    side(p) = sign * (
        get(interface.normal_x, cell) * p[1] + get(interface.normal_y, cell) * p[2] -
            get(interface.intercept, cell)
    )
    square = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
    polygon = NTuple{2, Float64}[]
    for k in 1:4
        a, b = square[k], square[k % 4 + 1]
        side(a) <= 0 && push!(polygon, a)
        side(a) * side(b) < 0 && push!(polygon, a .+ side(a) / (side(a) - side(b)) .* (b .- a))
    end
    area, moment = 0.0, (0.0, 0.0)
    for k in 2:(length(polygon) - 1)
        p, q = polygon[k] .- polygon[1], polygon[k + 1] .- polygon[1]
        triangle = (p[1] * q[2] - p[2] * q[1]) / 2
        area += triangle
        moment = moment .+ triangle / 3 .* (p .+ q)
    end
    return area > 0 ? (area, polygon[1] .+ moment ./ area) : (0.0, (0.0, 0.0))
end

"""
Shares and positions of the liquid, the gas and their centre of mass in the staggered control volume
of every face, on a uniform mesh. A stored value belongs to such a position: the control volume holds
half of each of its cells, shifted by half a cell towards the face.
"""
function ctu2_positions(interface, density)
    h = interface.mesh.blocks[1].spacing
    return map(interface.mesh.faces) do face
        parts = map((true, false)) do liquid
            (a, x), (b, y) = (ctu2_phase_part(interface, cell, liquid) for cell in (face.minus, face.plus))
            (a + b) / 2, a + b > 0 ? (a .* x .+ b .* y) ./ (a + b) : (0.0, 0.0)
        end
        mass = density .* first.(parts)
        centre = (mass[1] .* parts[1][2] .+ mass[2] .* parts[2][2]) ./ sum(mass)
        map((parts..., (1.0, centre))) do (share, x)
            (; share, position = face.center .+ h .* x)
        end
    end
end

ctu2_scalars(interface) = (PhaseFaceScalar{1}(interface), PhaseFaceScalar{2}(interface))

"""Mean velocity on the open part of every face from a stream function, which is constant in a solid."""
function ctu2_carrier(interface, stream)
    carrier = FaceVelocity(interface.mesh)
    for (k, face) in pairs(interface.mesh.faces)
        (x, y), s = face.center, face.area / 2
        volume = face.axis == 1 ? stream(x, y + s) - stream(x, y - s) : stream(x - s, y) - stream(x + s, y)
        open = isnothing(interface.geometry) ? 1.0 : interface.geometry.aperture[k]
        carrier.interior[k] = iszero(open) ? 0.0 : volume / (face.area * open)
    end
    return carrier
end

"""Values of the liquid, the gas and the mixture of every face, in the order of `mesh.faces`."""
function ctu2_values(scalars, mixture)
    return [scalars[1].liquid.interior; scalars[2].liquid.interior],
        [scalars[1].gas.interior; scalars[2].gas.interior], mixture.interior
end

"""
Transport functions of the liquid, the gas and the mixture for `steps` steps in a uniform velocity.
Returns for each the final values and their errors, with the shares and the positions.
"""
function ctu2_translate(interface, functions, velocity, steps; density = (1000.0, 1.0), options...)
    mesh = interface.mesh
    scalars, count = ctu2_scalars(interface), sum(face -> face.axis == 1, mesh.faces)
    carrier, source, target = FaceVelocity(mesh), FaceVelocity(mesh), FaceVelocity(mesh)
    for (k, (face, parts)) in enumerate(zip(mesh.faces, ctu2_positions(interface, density)))
        carrier.interior[k] = velocity[face.axis]
        liquid, gas, mixture = (f(part.position...) for (f, part) in zip(functions, parts))
        index = face.axis == 1 ? k : k - count
        scalars[face.axis].liquid.interior[index] = liquid
        scalars[face.axis].gas.interior[index] = gas
        source.interior[k] = mixture
    end
    work, momentum_workspace = WYAdvectionWorkspace(interface), MomentumAdvectionWorkspace(interface)
    dt = 0.4 / sum(abs.(velocity) ./ mesh.blocks[1].spacing)
    for step in 1:steps
        advect!(
            interface, carrier, dt, work; staggered_scalars = scalars,
            momentum = target, momentum_source = source, momentum_workspace, density,
            sweep_order = isodd(step) ? (1, 2) : (2, 1), options...,
        )
        source, target = target, source
    end
    positions, values = ctu2_positions(interface, density), ctu2_values(scalars, source)
    moved(f, x) = f((x .- steps * dt .* velocity)...)
    return map(1:3) do p
        [
            (;
                value = values[p][k],
                error = abs(values[p][k] - moved(functions[p], part[p].position)), part[p]...,
            ) for (k, part) in pairs(positions)
        ]
    end
end

@testset "CTU2 transports linear data exactly past a plane interface" begin
    functions = (
        (x, y) -> 1 + 0.7x - 0.3y, (x, y) -> -0.2 + 0.4x + 0.9y, (x, y) -> 0.5 - 0.6x + 0.8y,
    )
    # The slope of the interface is in cells.
    function largest_error(slope; ratio = 1000.0, extent = (1.0, 1.0), options...)
        mesh = BlockTreeMesh(; block_size = (16, 16), extent, periodic = (true, true))
        plane(x, y) = slope[2] * (y / extent[2] - 0.5) - slope[1] * (x / extent[1] - 0.5) - 0.3 / 16
        interface = InterfaceField(
            mesh, plane; lipschitz = hypot((slope ./ reverse(extent))...), atol = 1.0e-9, maxdepth = 30,
        )
        velocity = (0.8, 0.45) .* extent
        results = ctu2_translate(interface, functions, velocity, 1; density = (ratio, 1.0), options...)
        # The data are not periodic, and neither is the interface.
        inside(part) = part.share > 1.0e-7 && all(z -> 0.3 < z < 0.7, part.position ./ extent)
        return maximum(part.error for parts in results for part in parts if inside(part))
    end
    linear = (; phase_interface_scheme = CTU2())
    for slope in ((0, 1), (1, 3), (1, 1), (2, 1), (-3, 10)), ratio in (1.0, 1000.0)
        @test largest_error(slope; ratio, linear...) < 1.0e-10
    end
    @test largest_error((1, 1); extent = (1.0, 0.25), linear...) < 1.0e-10
    @test largest_error((1, 2); extent = (0.05, 1.0), linear...) < 1.0e-10
    # The third value of a three-point scheme may belong to a cut control volume.
    @test largest_error((1, 1); scheme = Fromm(), linear...) < 1.0e-10
    @test largest_error((1, 1); scheme = MonotonizedCentral(), linear...) < 1.0e-10
    @test largest_error((1, 1); phase_interface_scheme = CTU()) > 1.0e-3
end

@testset "CTU2 is more accurate than CTU for smooth data" begin
    functions = (
        (x, y) -> 1 + sinpi(2x) * sinpi(4y), (x, y) -> 2 + cospi(2x) * sinpi(2y),
        (x, y) -> cospi(2x) * cospi(2y),
    )
    function translated(n, scheme)
        mesh = BlockTreeMesh(; block_size = (n, n), periodic = (true, true))
        interface = InterfaceField(mesh, (x, y) -> hypot(x - 0.4, y - 0.4) - 0.17; lipschitz = 1)
        results = ctu2_translate(interface, functions, (1.0, 0.5), 5n ÷ 4; phase_interface_scheme = scheme)
        errors = map(results) do parts
            sum(part.share * part.error for part in parts) / sum(part.share for part in parts)
        end
        return errors, interior(interface.fraction, 1)[:, :]
    end
    (coarse, _), (fine, fraction) = translated(16, CTU2()), translated(32, CTU2())
    first_order, reference = translated(32, CTU())
    @test all(coarse ./ fine .> 2.8)
    @test all(fine .< first_order)
    @test fine[1] < first_order[1] / 2
    # The interface does not depend on how momentum is transported.
    @test fraction == reference
end

@testset "CTU2 does not depend on where a periodic direction closes" begin
    # With walls, or levels, the connections of the control volumes across the seam run backwards.
    function carried(shift)
        mesh = BlockTreeMesh(; block_size = (16, 16), periodic = (true, false))
        disc(x, y) = hypot(mod(x - shift, 1) - 0.5, y - 0.5) - 0.2
        interface = InterfaceField(mesh, disc; lipschitz = 1)
        functions = map((1, 2, 3)) do k
            (x, y) -> k + sinpi(2(x - shift)) * cospi(y) + 0.3cospi(4(x - shift))
        end
        results = ctu2_translate(interface, functions, (1.0, 0.0), 40; phase_interface_scheme = CTU2())
        place(face) = (face.axis, round(Int, 32mod(face.center[1] - shift, 1)), round(Int, 32face.center[2]))
        return Dict(
            (place(face), p) => part.value for (p, parts) in pairs(results)
                for (face, part) in zip(mesh.faces, parts) if part.share > 1.0e-7
        )
    end
    inside, across = carried(0.0), carried(0.5)
    @test keys(inside) == keys(across)
    @test maximum(abs(inside[k] - across[k]) for k in keys(inside)) < 1.0e-10
end

@testset "CTU2 values stay bounded in a sweep that contracts a control volume" begin
    # Half a cell of gas enters the third column of cells, a quarter of liquid leaves it, and hardly
    # any liquid stays: with the slope of the linear data its value would be -312.
    n, h = 8, 1 / 8
    mesh = BlockTreeMesh(; block_size = (n, n), periodic = (true, true))
    left = 2h + (0.5 - 1.0e-4) * h
    interface = InterfaceField(
        mesh, (x, y) -> abs(x - (left + 0.75) / 2) - (0.75 - left) / 2; lipschitz = 1, atol = 1.0e-12, maxdepth = 30,
    )
    distance = (0.5, 0.5, 0.5, 0.25, 0.25, 0.3125, 0.375, 0.4375)
    carrier = FaceVelocity(mesh, (x, y, t, axis) -> axis == 1 ? distance[mod(round(Int, x / h), n) + 1] : 0.0)
    scalar, source, mixture = PhaseFaceScalar{2}(interface), FaceVelocity(mesh), FaceVelocity(mesh)
    offset = sum(face -> face.axis == 1, mesh.faces)
    for (k, parts) in pairs(ctu2_positions(interface, (1000.0, 1.0)))
        liquid, gas, centre = (part.position[1] / h - 2.5 for part in parts)
        source.interior[k] = centre
        k > offset || continue
        scalar.liquid.interior[k - offset], scalar.gas.interior[k - offset] = liquid, gas
    end
    advect!(
        interface, carrier, h, WYAdvectionWorkspace(interface); staggered_scalars = (scalar,),
        momentum = mixture, momentum_source = source, density = (1000.0, 1.0),
        momentum_workspace = MomentumAdvectionWorkspace(interface), phase_interface_scheme = CTU2(),
    )
    integrate(scalar, :liquid)
    values = [v for (v, a) in zip(scalar.liquid.interior, scalar.fraction.interior) if a > interface.fraction_floor]
    @test all(-1 .< values .< 4.5)
    @test maximum(abs, mixture.interior[(offset + 1):end]) < 6
end

@testset "CTU2 values stay bounded in control volumes that empty" begin
    rng = MersenneTwister(4)
    worst, tiny = 0.0, 0
    for sample in 1:60
        mesh = BlockTreeMesh(; block_size = (16, 16), periodic = (true, true))
        radius = 0.02 + 0.3rand(rng)
        shape = isodd(sample) ? ((x, y) -> hypot(x - 0.5, y - 0.5) - radius) :
            ((x, y) -> abs(y - 0.45) - radius / 5)
        interface = InterfaceField(mesh, shape; lipschitz = 1, atol = 1.0e-7, maxdepth = 24)
        a, b = randn(rng, 3, 3), randn(rng, 2)
        stream(x, y) = b[1] * y - b[2] * x +
            sum(a[i, j] / 4i * cospi(2i * x + a[j, i]) * cospi(2j * y + a[i, j]) for i in 1:3, j in 1:3)
        carrier = ctu2_carrier(interface, stream)
        work, momentum_workspace = WYAdvectionWorkspace(interface), MomentumAdvectionWorkspace(interface)
        scalars, mixture = ctu2_scalars(interface), FaceVelocity(mesh)
        source = FaceVelocity(mesh)
        for values in (scalars[1].liquid, scalars[1].gas, scalars[2].liquid, scalars[2].gas, source)
            values.interior .= 2 .* rand(rng, length(values.interior)) .- 1
        end
        advect!(
            interface, carrier, stable_timestep(carrier, work; cfl = 0.45), work;
            staggered_scalars = scalars, momentum = mixture, momentum_source = source,
            momentum_workspace, density = (1000.0, 1.0), phase_interface_scheme = CTU2(),
        )
        for q in scalars, (values, sign) in ((q.liquid.interior, 1), (q.gas.interior, -1))
            for (value, fraction) in zip(values, q.fraction.interior)
                share = sign > 0 ? fraction : 1 - fraction
                share > interface.fraction_floor || continue
                worst = max(worst, abs(value))
                tiny += share < 1.0e-4
            end
        end
        worst = max(worst, maximum(abs, mixture.interior))
    end
    @test tiny > 10
    @test worst < 2.5
end

@testset "CTU2 preserves constants and conserves momentum" begin
    vortex(x, y) = sinpi(x)^2 * sinpi(y)^2 / pi
    solid(x, y) = hypot(x - 0.5, y - 0.5) - 0.18
    uniform(periodic) = BlockTreeMesh(; block_size = (6, 6), periodic = (periodic, periodic))
    refined = BlockTreeMesh(;
        block_size = (4, 4), max_level = 2, periodic = (true, true),
        refine = (key, origin, extent) -> key.level == 0 || (key.level == 1 && key.i == key.j == 0),
    )
    front(mesh) = InterfaceField(mesh, (x, y) -> x - 0.42; lipschitz = 1)
    around(mesh) = InterfaceField(
        mesh, (x, y) -> hypot(x - 0.28, y - 0.5) - 0.1;
        geometry = GeometryField(mesh, solid; lipschitz = 1), lipschitz = 1, atol = 1.0e-7, maxdepth = 24,
    )
    for (interface, stream) in (
            (front(uniform(true)), vortex), (front(uniform(false)), vortex), (front(refined), vortex),
            (around(uniform(true)), (x, y) -> max(solid(x, y), 0) * vortex(x, y)),
        )
        mesh = interface.mesh
        carrier, mixture = ctu2_carrier(interface, stream), FaceVelocity(mesh)
        constant = FaceVelocity(mesh, (x, y, t, axis) -> axis == 1 ? 0.7 : -0.4)
        ones, waves = ctu2_scalars(interface), ctu2_scalars(interface)
        for q in waves, values in (q.liquid.interior, q.gas.interior)
            values .= sin.(1:length(values))
        end
        amounts() = [integrate(q, phase) for q in waves for phase in (:liquid, :gas)]
        before = amounts()
        work = WYAdvectionWorkspace(interface)
        advect!(
            interface, carrier, stable_timestep(carrier, work; cfl = 0.4), work;
            staggered_scalars = (ones..., waves...), momentum = mixture, momentum_source = constant,
            momentum_workspace = MomentumAdvectionWorkspace(interface), density = (1000.0, 1.0),
            phase_interface_scheme = CTU2(),
        )
        @test mixture.interior ≈ constant.interior atol = 1.0e-12
        @test mixture.boundary ≈ constant.boundary atol = 1.0e-12
        @test amounts() ≈ before atol = 1.0e-12
        floor = interface.fraction_floor
        for q in ones
            integrate(q, :liquid)
            @test all(a <= floor || abs(v - 1) < 1.0e-12 for (v, a) in zip(q.liquid.interior, q.fraction.interior))
            @test all(1 - a <= floor || abs(v - 1) < 1.0e-12 for (v, a) in zip(q.gas.interior, q.fraction.interior))
        end
    end
end

"""Largest value of the liquid, the gas and the mixture after `steps` steps in a uniform velocity."""
function ctu2_largest(interface, initial, velocity, steps)
    results = ctu2_translate(
        interface, (initial, initial, initial), velocity, steps; phase_interface_scheme = CTU2(),
    )
    return [maximum(abs(part.value) for part in parts if part.share > 1.0e-7) for parts in results]
end

@testset "CTU2 does not amplify waves along a front" begin
    # A band of liquid between two plane fronts, carried along its normal, with a wave of four cells
    # along the fronts. If the slopes come from a fit through the value of the control volume itself,
    # the wave makes a slope across the front, and its amplitude reaches 8 to 12 here.
    mesh = BlockTreeMesh(; block_size = (4, 16), extent = (0.25, 1.0), periodic = (true, true))
    interface = InterfaceField(mesh, (x, y) -> abs(y - 0.5) - 3.45 / 16; lipschitz = 1)
    # Lax-Wendroff makes the wave exceed one by a third at most.
    @test all(ctu2_largest(interface, (x, y) -> cospi(8x), (0.0, 1.0), 1600) .< 1.5)
end

@testset "CTU2 does not amplify noise in an inclined film" begin
    # A film of liquid with slope one, 0.4 cells thick: no cell is full, and the centroids alternate
    # between the two sides of the film. A fit through them extrapolates: the noise reaches 2e8 here.
    n = 8
    mesh = BlockTreeMesh(; block_size = (n, n), periodic = (true, true))
    height(x, y) = y - x - 0.25 / n
    film(x, y) = abs(height(x, y) - round(height(x, y))) / sqrt(2) - 0.4 / 2n
    interface = InterfaceField(mesh, film; lipschitz = 1)
    @test all(ctu2_largest(interface, (x, y) -> sinpi(5.3n * x + 7.9n * y), (1.0, 0.6), 200) .< 1)
end

@testset "CTU2 in simulations on a mesh that adapts" begin
    for model in (OneVelocityModel(), TwoVelocityModel(pressure_projection = CMDGFMProjection()))
        # The first steps are on a uniform mesh.
        mesh = BlockTreeMesh(;
            block_size = (8, 8), max_level = 1, periodic = (false, false),
            adaptation = MeshAdaptationOptions(update_interval = 1),
        )
        interface = InterfaceField(mesh, (x, y) -> hypot(x - 0.5, y - 0.55) - 0.18; lipschitz = 1)
        velocity(x, y, t, axis) = axis == 1 ? 0.2sinpi(x) * cospi(y) : -0.2cospi(x) * sinpi(y)
        flow = FlowSimulation(
            mesh, TwoPhase(interface; density = (1000.0, 1.0), dynamic_viscosity = (0.0, 0.0));
            velocity_model = model, velocity, boundary = FreeSlip(),
            numerics = NavierStokesOptions(
                advection = AdvectionOptions(phase_interface_scheme = CTU2()),
            ),
            adaptivity = Adaptivity(criteria = (InterfaceRefinementIndicator(interface; level = 1),)),
        )
        simulate!(flow, 0.05)
        @test flow.mesh_updates >= 1
        phases = flow.velocity isa Tuple ? flow.velocity : (flow.velocity,)
        # An absent phase has no velocity.
        @test all(maximum(abs, filter(isfinite, u.interior)) < 1 for u in phases)
    end
end
