module ApertureTests
using Test, LinearAlgebra, SparseArrays, TwoPhaseAMR
const TP = TwoPhaseAMR

function sample(flow, diagnostic)
    state = TP.SimulationState(
        flow.velocity, flow.pressure, flow.system,
        flow.time, flow.steps, flow.workspace
    )
    return TP.diagnostic_value(diagnostic, state)
end

function moving_drop(method, ratio)
    mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, true))
    sign = ratio > 1 ? 1 : -1
    field = InterfaceField(mesh, (x, y) -> sign * (hypot(x - 0.505, y - 0.493) - 0.316); lipschitz = 1)
    physics = TwoPhase(
        field; density = ratio > 1 ? (1.0, 0.001) : (0.001, 1.0),
        dynamic_viscosity = (0.0, 0.0), surface_tension = 0.0
    )
    data = ntuple(2) do p
        (x, y, t, d) -> (0.6, -0.4)[d] + (p == 1 ? sign : -sign) * 0.001sinpi(2x + 2y + d / 3)
    end
    flow = FlowSimulation(mesh, physics; velocity_model = TwoVelocityModel(method), velocity = data)
    p = project!(flow)
    @test p.converged && abs(p.energy_identity_defect) < 1.0e-12
    if method isa FluxMimeticProjection
        @test p.intrinsic_divergence > 1.0e-6 && p.mixture_divergence < 1.0e-11
    else
        @test p.intrinsic_divergence < 1.0e-11
    end
    @test sample(flow, DivergenceNorm()) < 1.0e-11
    initial = sample(flow, LinearMomentum())
    mass = integrate(field)
    energy = sample(flow, KineticEnergy())
    @test isfinite(energy) && energy > 0
    @test 0.001 < stable_timestep(flow)
    for _ in 1:2
        stats = step!(flow, 0.001; tolerance = 1.0e-11)
        @test stats.converged && abs(stats.energy_identity_defect) < 1.0e-12
        @test abs(integrate(field) - mass) < 1.0e-14
        @test norm(sample(flow, LinearMomentum()) - initial, Inf) < 1.0e-13
        @test sample(flow, DivergenceNorm()) < 1.0e-11
        apertures = TP._current_phase_face_apertures!(field)
        for p in 1:2
            @test all(
                i -> apertures[p][i] > 0 ? isfinite(flow.velocity[p].interior[i]) :
                    isnan(flow.velocity[p].interior[i]), eachindex(apertures[p])
            )
        end
    end
    @test sample(flow, KineticEnergy()) <= energy + 1.0e-12
    return flow
end

# The previous endpoint is still needed for work replay after a step.
function moving_endpoints(flow)
    state = flow.workspace.two_phase.two_velocity[]
    assemble() = TP.WetProjection.assemble(flow.interface; density = flow.system.two_phase.density)
    old, ref = TP._aperture_operator!(state), assemble()
    changed = false
    for _ in 1:3
        step!(flow, 0.0125; tolerance = 1.0e-11)
        new, fresh = TP._aperture_operator!(state), assemble()
        changed |= ref.s.wet != fresh.s.wet
        for (op, direct) in ((old, ref), (new, fresh))
            @test op.s.wet == direct.s.wet
            @test op.slots == direct.slots
            # Allow round-off in local assembly and the short carrier stencils.
            tol = 256eps()
            @test op.M ≈ direct.M rtol = tol
            @test op.s.Q ≈ direct.s.Q rtol = tol
            x = sin.(direct.slots)
            @test op.carrier * x ≈ direct.carrier * x rtol = tol
        end
        old, ref = new, fresh
    end
    return @test changed
end

function crossing(method)
    mesh = BlockTreeMesh(; base_mesh = (16, 16), block_size = (8, 8), periodic = (true, true))
    field = InterfaceField(mesh, (x, y) -> abs(y - 0.5 - 0.94 / 16) - 0.25; lipschitz = 1)
    physics = TwoPhase(field; density = (1.0, 0.001), dynamic_viscosity = (0.0, 0.0), surface_tension = 0.0)
    initial = ntuple(p -> (x, y, t, d) -> d == 1 ? (0.4, -0.6)[p] : 1.0, 2)
    flow = FlowSimulation(mesh, physics; velocity_model = TwoVelocityModel(method), velocity = initial)
    active = isfinite.(flow.velocity[1].interior)
    step!(flow, 0.16 / 16; tolerance = 1.0e-11)
    @test active != isfinite.(flow.velocity[1].interior)
    for p in 1:2
        u = flow.velocity[p].interior
        @test maximum(
            abs(u[i] - initial[p](0, 0, 0, f.axis)) for (i, f) in pairs(mesh.faces)
                if isfinite(u[i])
        ) < 1.0e-10
    end
    return
end

function elliptical_drop(method, density)
    mesh = BlockTreeMesh(; base_mesh = (16, 16), block_size = (8, 8), periodic = (true, true))
    field = InterfaceField(
        mesh, (x, y) -> hypot((x - 0.487) / 1.3, (y - 0.507) * 1.2) - 0.3;
        lipschitz = 1.2
    )
    physics = TwoPhase(
        field; density, dynamic_viscosity = (0.0, 0.0),
        surface_tension = 1.0
    )
    return FlowSimulation(mesh, physics; velocity_model = TwoVelocityModel(method))
end

function closed_drop(method)
    # The sampled jump on an off-centre ellipse need not have zero resultant.
    # It must not drive the far field before the pressure projection.
    flow = elliptical_drop(method, (1.0, 0.001))
    mesh = flow.interface.mesh
    phase, model = flow.workspace.two_phase, flow.system.two_phase
    state = TP._two_velocity_flow_workspace!(phase, model)
    op = TP._aperture_operator!(state)
    dt = 0.001
    u = zeros(size(op.lift, 1))
    b = TP._aperture_pressure_rhs(op, model, u, Ref(0), false)
    TP._aperture_sources!(u, op, model, phase, dt, Ref(0), state.projection_workspace.solvers)
    # These pure gas faces lie outside the interface stencil, with isolated
    # diagonal masses. The pressure correction itself is not local.
    far = [i + length(mesh.faces) for (i, f) in pairs(mesh.faces) if maximum(f.center) < 0.1]
    @test maximum(abs, u[far]) == 0
    @test norm(u, Inf) > 0
    # Compare delivered impulse, not a prescribed value of the curvature error.
    # The unforced transport of the initial state at rest has zero impulse.
    expected = dt * (op.s.Z[op.slots, :]' * b)
    @test norm(expected) > 1000eps() * dt * norm(b, Inf)
    stats = step!(flow, dt)
    @test sample(flow, KineticEnergy()) > 1.0e-14
    return @test sample(flow, LinearMomentum()) ≈ expected + collect(stats.momentum_change) atol = 1.0e-14
end

function capillary_density_limit()
    # Unlike a circle, the ellipse has a nonconstant Laplace jump, so
    # pressure cannot cancel the entire impulse from rest.
    dt, tol = 0.001, 1.0e-11
    ref = elliptical_drop(FluxMimeticProjection(), (1.0, 1.0))
    liquid = elliptical_drop(FluxMimeticProjection(), (nextfloat(1.0), 1.0))
    gas = elliptical_drop(FluxMimeticProjection(), (1.0, nextfloat(1.0)))
    # The first step tests the transposed load from rest. The second also
    # exercises donor selection with the nonuniform capillary velocity.
    for _ in 1:2
        for flow in (ref, liquid, gas)
            step!(flow, dt; tolerance = tol)
        end
        apertures = TP._current_phase_face_apertures!(ref.interface)
        for p in 1:2
            # Compare the same wet faces, never the dry NaN slots.
            wet = apertures[p] .> 0
            u = ref.velocity[p].interior[wet]
            # Allow projection error amplified in individual wet traces,
            # while requiring a capillary signal well above that error.
            @test norm(u, Inf) > 1000tol
            @test norm(liquid.velocity[p].interior[wet] - u, Inf) <= 100tol
            @test norm(gas.velocity[p].interior[wet] - u, Inf) <= 100tol
        end
    end
    return
end

function static_drop(swap)
    n, radius = 32, 0.2
    mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (8, 8), periodic = (true, true))
    cx, cy = 0.5 + 0.21 / n, 0.5 + 0.37 / n
    sign = swap ? -1 : 1
    field = InterfaceField(
        mesh, (x, y) -> sign * (hypot(x - cx, y - cy) - radius);
        lipschitz = 1, curvature_method = :integrated_arc
    )
    density = swap ? (0.001, 1.0) : (1.0, 0.001)
    physics = TwoPhase(field; density, dynamic_viscosity = (0.0, 0.0), surface_tension = 1.0)
    flow = FlowSimulation(mesh, physics; velocity_model = TwoVelocityModel(FluxMimeticProjection()))
    dt = min(0.001, stable_timestep(flow))
    for _ in 1:2
        step!(flow, dt; tolerance = 1.0e-11)
        # Allow amplification of projection round-off in light-phase traces;
        # the mass-weighted RMS speed should stay below the solver tolerance.
        @test sample(flow, MaximumVelocity()) < 1.0e-9
        @test sample(flow, KineticEnergy()) < 1.0e-23
    end
    # Compare pure cells to eliminate the pressure gauge. Swapping the
    # phase labels must not reverse the physical Laplace jump.
    refs = TP._cell_references(mesh)
    pressure(c) = TP._get(flow.pressure, first(r for r in refs if TP._get(field.fraction, r) == c))
    return @test sign * (pressure(1) - pressure(0)) ≈ 1 / radius rtol = 1.0e-9
end

# Every motion is an error of the surface tension. Near the diagonals some cells have no
# heights, and the fit that gives them a curvature is off by several percent.
function bubble_at_rest()
    n, radius = 32, 0.2
    mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (8, 8), periodic = (true, true))
    cx, cy = 0.5 + 0.15 / n, 0.5 + 0.05 / n
    field = InterfaceField(mesh, (x, y) -> radius - hypot(x - cx, y - cy); lipschitz = 1)
    no_heights(r) = 0 < TP._get(field.fraction, r) < 1 && iszero(TP._get(field.curvature_quality, r))
    @test any(no_heights, TP._cell_references(mesh))
    liquid = sqrt(radius / 1000)
    physics = TwoPhase(
        field; density = (1.0, 0.001), dynamic_viscosity = (liquid, liquid * sqrt(0.001)),
        surface_tension = 1.0
    )
    flow = FlowSimulation(mesh, physics; velocity_model = TwoVelocityModel(FluxMimeticProjection()))
    # One period of the oscillation with four waves around the bubble. With the curvature of
    # the fit the velocity of the gas comes close to the capillary speed 1 / sqrt(radius).
    simulate!(flow, 0.0726)
    @test sample(flow, MaximumVelocity()) < 0.02
    return @test sample(flow, KineticEnergy()) < 1.0e-6
end

# The capillary force is the transpose of the volume fluxes. An interface at rest then only
# oscillates if the derivative of the curvatures with respect to the volumes is symmetric.
# For heights it is; a mean over neighbours in all small cells is not, and lets noise on an
# inclined flat interface grow.
function symmetric_curvature()
    n, step = 16, 1.0e-6
    mesh = BlockTreeMesh(; base_mesh = (2n, n), block_size = (8, 8), extent = (2.0, 1.0), periodic = (true, true))
    stripe(x, y) = (s = y - x / 2 - 0.1 / n; (abs(s - round(s)) - 0.25) / sqrt(1.25))
    field = InterfaceField(mesh, stripe; lipschitz = 1)
    s, refs = (; topology = TP._mimetic_topology(mesh)), TP._cell_references(mesh)
    cut = findall(r -> 0.001 < TP._get(field.fraction, r) < 0.999, refs)
    curvatures() = (TP.reconstruct!(field); [TP._supported_curvature(s, field, refs, c) for c in cut])
    derivative = stack(cut) do c
        block, i, j = refs[c].block, refs[c].i, refs[c].j
        values = interior(field.fraction, block)
        start = values[i, j]
        high, low = map((step, -step)) do change
            values[i, j] = start + change
            curvatures()
        end
        values[i, j] = start
        (high .- low) ./ 2step
    end
    @test minimum(c -> min(TP._get(field.fraction, refs[c]), 1 - TP._get(field.fraction, refs[c])), cut) < 0.1
    return @test norm(derivative - derivative') < 1.0e-6 * norm(derivative)
end

# The first row along a wall with a contact angle has a curvature of its own.
function contact_row()
    mesh = BlockTreeMesh(; base_mesh = (32, 16), block_size = (8, 8), extent = (2.0, 1.0), periodic = (true, false))
    field = InterfaceField(mesh, (x, y) -> hypot(x - 1.01, y + 0.15) - 0.3; lipschitz = 1)
    s, refs = (; topology = TP._mimetic_topology(mesh)), TP._cell_references(mesh)
    row = findall(r -> 0 < TP._get(field.fraction, r) < 1 && r.j == 1 && mesh.blocks[r.block].origin[2] == 0, refs)
    @test any(c -> iszero(TP._get(field.curvature_quality, refs[c])), row)
    return @test all(c -> TP._supported_curvature(s, field, refs, c) == TP._get(field.curvature, refs[c]), row)
end

function replay_drop()
    mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, true))
    field = InterfaceField(mesh, (x, y) -> hypot(x - 0.505, y - 0.493) - 0.316; lipschitz = 1)
    physics = TwoPhase(
        field; density = (1.0, 0.001), dynamic_viscosity = (0.0, 0.0),
        surface_tension = 0.0
    )
    flow = FlowSimulation(mesh, physics; velocity_model = TwoVelocityModel(GeometricMimeticProjection()))
    options = (; tolerance = 1.0e-10, max_cycles = 500)
    force = (x, y, t, d) -> d == 1 ? 2.0 : -1.0
    replay = TP._independent_step_procedure(flow.system, force, options, flow.workspace)
    TP._prepare_independent_step!(replay, flow.system, flow.workspace, 0.001)
    for dt in (0.00025, 0.00075)
        v = copy.(flow.velocity)
        replay(v, copy(flow.pressure), dt; time = 0.0)
        for u in v
            @test maximum(
                abs(u.interior[i] - dt * force(0, 0, 0, face.axis))
                    for (i, face) in pairs(mesh.faces) if isfinite(u.interior[i])
            ) < 1.0e-12
        end
    end
    return
end

# With layers a step uses the present state alone: from a copy of it, without the operators of
# the steps before, the fourth step comes out the same up to the tolerance of the solvers.
function replay_layers()
    mesh = BlockTreeMesh(; base_mesh = (16, 16), block_size = (8, 8), periodic = (true, true))
    field = InterfaceField(mesh, (x, y) -> abs(y - 0.5 - 0.03cospi(2x)) - 0.2; lipschitz = 1.5)
    physics = TwoPhase(field; density = (1.0, 0.1), dynamic_viscosity = (1.0e-4, 1.0e-5), surface_tension = 0.0)
    slip(speed) = (x, y, t, d) -> d == 1 ? speed : 0.1
    flow = FlowSimulation(
        mesh, physics; velocity = (slip(-0.4), slip(0.4)),
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), ShearLayer())
    )
    options = (; tolerance = 1.0e-10, max_cycles = 500)
    project!(flow; options...)
    foreach(_ -> step!(flow, 0.01; options...), 1:3)
    replay = TP._independent_step_procedure(flow.system, nothing, options, flow.workspace)
    TP._prepare_independent_step!(replay, flow.system, flow.workspace, 0.01)
    velocity = copy.(flow.velocity)
    replay(velocity, copy(flow.pressure), 0.01; time = flow.time)
    step!(flow, 0.01; options...)
    for (u, v) in zip(velocity, flow.velocity)
        @test isnan.(u.interior) == isnan.(v.interior)
        @test maximum(abs, filter(isfinite, u.interior - v.interior)) < 1.0e-7
    end
    return
end

# Move across a 2:1 interface, first refining and then removing a patch
# that cuts the drop. The target is the physical impulse, not the impulse
# of the initial mesh evaluated with a potentially wrong mass matrix.
function changing_mesh()
    mesh = BlockTreeMesh(;
        base_mesh = (8, 8), block_size = (4, 4), max_level = 1,
        periodic = (true, true), adaptation = MeshAdaptationOptions(; coarsen_delay = 0)
    )
    field = InterfaceField(mesh, (x, y) -> hypot(x - 0.48, y - 0.49) - 0.27; lipschitz = 1)
    density = (1000.0, 1.0)
    physics = TwoPhase(field; density, dynamic_viscosity = (0.0, 0.0), surface_tension = 0.0)
    speed = [0.6, -0.4]
    init = (x, y, t, d) -> speed[d]
    criterion = InterpolationErrorIndicator(
        field.fraction; E_refine = 2.0, E_coarsen = 1.0,
        minimum_level = 1, maximum_level = 1, xmax = 0.46, t_end = 0.0015
    )
    flow = FlowSimulation(
        mesh, physics; velocity = (init, init), adaptivity = Adaptivity(; criteria = criterion),
        velocity_model = TwoVelocityModel(FluxMimeticProjection())
    )
    liquid = integrate(field)
    mass = density[1] * liquid + density[2] * (1 - liquid)
    for n in (160, 64)
        step!(flow, 0.001; tolerance = 1.0e-11)
        @test ncells(mesh) == n
        @test integrate(field) ≈ liquid atol = 1.0e-13
        @test sample(flow, LinearMomentum()) ≈ mass * speed rtol = 2.0e-12
        @test sample(flow, KineticEnergy()) ≈ mass * dot(speed, speed) / 2 rtol = 2.0e-12
        @test sample(flow, DivergenceNorm()) < 1.0e-10
        for p in 1:2
            active = TP._current_phase_face_apertures!(field)[p] .> 0
            values = flow.velocity[p].interior
            @test all(isnan, values[.!active])
            @test maximum(abs(values[i] - speed[mesh.faces[i].axis]) for i in findall(active)) < 1.0e-9
        end
    end
    return
end

# A submerged curved bed with both covered and partially open cells, and a
# hydrostatic surface cutting a coarse/fine transition.
function submerged_bed()
    mesh = BlockTreeMesh(;
        base_mesh = (16, 16), block_size = (4, 4), max_level = 1,
        periodic = (false, false), refine = (key, origin, extent) -> key.level == 0 && origin[1] < 0.5
    )
    geometry = GeometryField(mesh, (x, y) -> hypot(x / 0.85, y / 0.22) - 1; lipschitz = 5)
    field = InterfaceField(mesh, (x, y) -> y - 0.613; geometry, lipschitz = 1)
    physics = TwoPhase(
        field; density = (1000.0, 1.0), dynamic_viscosity = (1.0e-3, 1.75e-5),
        surface_tension = 0.073, gravity = (0.0, -9.81)
    )
    flow = FlowSimulation(
        mesh, physics; geometry, boundary = FreeSlip(),
        velocity_model = TwoVelocityModel(FluxMimeticProjection())
    )
    initial = integrate(field)
    for _ in 1:2
        stats = step!(flow, 0.001; tolerance = 1.0e-11)
        @test stats.mixture_divergence < 1.0e-9
        @test sample(flow, MaximumVelocity()) < 1.0e-9
        @test integrate(field) ≈ initial atol = 1.0e-13
    end
    @test_throws ArgumentError FlowSimulation(
        mesh, physics; geometry, boundary = FreeSlip(),
        velocity_model = TwoVelocityModel(GeometricMimeticProjection())
    )
    @testset "Slip across a graded bed" begin
        # The sheet meets the bed and also crosses a split coarse side.
        sheet = InterfaceField(mesh, (x, y) -> y - 0.21; geometry, lipschitz = 1)
        _, z, s = slip_carrier(sheet, (1.0, 0.0))
        f = only(findall(q -> q.center == (0.5, 6.5 / 32), mesh.faces))
        @test 0 < s.apertures[f] < 1
        @test !iszero(z[2][f])
    end
    return @testset "Midpoint stress over a graded bed" begin
        free = viscous_increment(mesh, geometry, field, nothing)
        coupled = viscous_increment(mesh, geometry, field, InterphaseDrag())
        # Drag must change the update well above the solve error.
        @test norm(coupled - free, Inf) > 1.0e-6 * norm(free, Inf)
    end
end

function viscous_increment(mesh, geometry, field, drag)
    physics = TwoPhase(field; density = (1000.0, 1.0), dynamic_viscosity = (10.0, 0.02))
    flow = FlowSimulation(
        mesh, physics; geometry, boundary = FreeSlip(),
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), drag)
    )
    phase, model = flow.workspace.two_phase, flow.system.two_phase
    state = TP._two_velocity_flow_workspace!(phase, model)
    op = TP._aperture_operator!(state)
    dt = 0.001
    x = sin.(op.slots)
    u = op.lift * x
    diffusion = TP._update_dynamic_viscosity!(phase.diffusion, field, model.dynamic_viscosity)
    K = TP._aperture_dissipation(op, model, diffusion, u)
    ref = cholesky(Symmetric(op.M + (dt / 2) * K)) \ (-dt * (K * x))
    TP._aperture_viscous_step!(u, op, model, phase, dt, state.projection_workspace.solvers, 500)
    delta = u[op.slots] - x
    mid = x + delta / 2
    loss = dt * dot(mid, K, mid)
    # Allow amplification of the refined velocity residual (64 eps) by
    # the density contrast, and cancellation when recovering the increment.
    tol = 64eps() * 1000
    @test norm(delta - ref, Inf) <= tol * norm(ref, Inf)
    @test loss > 0
    @test dot(mid, op.M, delta) ≈ -loss rtol = tol
    return delta
end

# One light trace and two coupled bulk traces. The first CG iterate can
# satisfy the velocity check (1.9e-15) but miss the momentum tolerance
# (1.9e-8), even with O(1) initial velocities. The caller needs both.
function mixed_scale_stress()
    mesh = BlockTreeMesh(; block_size = (8, 8), periodic = (true, true))
    solver = TP.ApertureSolver(InterfaceField(mesh), (1.0, 0.001), FluxMimeticProjection())
    work = TP._WetSolvers(solver)
    v = work.pressure.viscous
    for a in (v.face_sum, v.face_stress, v.drag, v.product)
        fill!(resize!(a, 3), 0.0)
    end
    trace = TP._WetStress([1, 2, 3], zeros(Int, 3), [1, 2, 3], ones(3), Int[], Int[])
    a = 1.9e-8
    M = spdiagm(0 => [5.0e-15, 1 - 2a, 1 - 2a])
    K = sparse([5.0e-15 0.0 0.0; 0.0 2a -a; 0.0 -a 2a])
    A = TP._WetViscous(M, K, 1.0, trace, v)
    B = TP._WetBlock([1.0e-14, 1.0, 1.0], Int[], nothing, Float64[], Float64[])
    rhs = [1.0e-14, 1.0e-7, 0.0]
    delta, _ = TP._wet_krylov!(work, A, rhs, B, true, 50)
    @test norm(rhs - (M + K) * delta, Inf) <= sqrt(eps()) * norm(rhs, Inf)
    return @test delta[1] ≈ 1.0
end

# At wall contact a single reconstructed velocity can dominate the mass
# matrix. The three contributions to Mδ cancel almost completely; checking
# against a rounded (M + K) would lose the weak modes before the solve.
function cancelling_stress()
    mesh = BlockTreeMesh(; block_size = (8, 8), periodic = (true, true))
    solver = TP.ApertureSolver(InterfaceField(mesh), (1000.0, 1.0), FluxMimeticProjection())
    work = TP._WetSolvers(solver)
    v = work.pressure.viscous
    for a in (v.face_sum, v.face_stress, v.drag, v.product)
        fill!(resize!(a, 4), 0.0)
    end
    trace = TP._WetStress(collect(1:4), zeros(Int, 4), collect(1:4), ones(4), Int[], Int[])
    q = [1.0, 0.21, -1.0, 0.0]
    M = sparse(6.0e5 * q * q' + 2.0^-18 * I)
    K = spdiagm(0 => 1.0e-9 .* [1, 7, 1, 1])
    A = TP._WetViscous(M, K, 1.0, trace, v)
    append!(work.pressure.assembly.band, 1:3)
    append!(work.pressure.assembly.diagonal, diag(M))
    B = TP._wet_viscous_block!(work, A)
    rhs = [1.28e-9, -2.0e-12, 9.0e-12, 6.0e-8]
    delta, _ = TP._wet_krylov!(work, A, rhs, B, true, 500)
    H = BigFloat.(Matrix(M)) + BigFloat.(Matrix(K))
    r = rhs - H * delta
    @test norm(r, Inf) <= sqrt(eps()) * norm(rhs, Inf)
    @test all(abs.(r) .<= 64eps() .* (abs.(rhs) + abs.(H) * abs.(delta)))
    return @test abs(dot(delta, r)) <= sqrt(eps()) * dot(delta, rhs)
end

# Cropped gas fractions from the V=2 drop impact. Two adjacent traces on
# the right of this pocket have only 3.5e-7 cell volumes between them, yet
# one aperture is 0.227. An equal and opposite local impulse of one pocket
# mass should move the pocket, not accelerate those two traces in isolation.
function closing_pocket()
    mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, true))
    field = InterfaceField(mesh; init = 1.0)
    gas = [
        0.0         0.0          0.0         3.62904e-8
        4.91538e-5  2.30561e-4   7.51729e-7  3.14891e-7
        3.42229e-4  2.46137e-3   1.13925e-7  0.0
        2.88551e-6  0.0          0.0         0.0
    ]
    interior(field.fraction, 1)[2:5, 3:6] .= 1 .- gas'
    op = TP.WetProjection.assemble(field; density = (1000.0, 1.0))
    i = only(findall(f -> f.axis == 2 && f.center == (4.5 / 8, 3 / 8), mesh.faces))
    impulse = zeros(2length(mesh.faces))
    impulse[i] = -sum(gas) / 64
    # Put the opposite impulse on the next gas trace, not on the same
    # shared normal: the pair must have a nontrivial projected response.
    j = only(findall(f -> f.axis == 2 && f.center == (4.5 / 8, 4 / 8), mesh.faces))
    impulse[j + length(mesh.faces)] = -impulse[i]
    predictor = op.lift * TP._aperture_mass_solve(op.M, op.lift' * impulse)
    result = TP.WetProjection.project(op, predictor)
    @test norm(predictor, Inf) < 2
    @test 0 < norm(result.u, Inf) < 2
    @test result.divergence < 1.0e-10
    return @test norm(op.s.Z' * (op.metric.M * result.u), Inf) < 1.0e-12
end

# Rounded gas fractions from drop impact. At (4h, 3.5h) the gas opening
# ends against a dry cell; one row up it has gas on both sides.
function disappearing_contact(axis, swap)
    mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (false, false))
    field = InterfaceField(mesh)
    gas = zeros(8, 8)
    gas[4:8, 4:8] .= [
        0.0       0.22005   0.535259  0.6216  0.665539
        0.104822  0.965477  1.0       1.0     1.0
        0.695282  1.0       1.0       1.0     1.0
        0.706121  1.0       1.0       1.0     1.0
        0.855321  1.0       1.0       1.0     1.0
    ]'
    a = interior(field.fraction, 1)
    c = axis == 1 ? a : view(transpose(a), :, 8:-1:1)
    c .= swap ? gas : 1 .- gas
    density = swap ? (1.0, 1000.0) : (1000.0, 1.0)
    op = TP.WetProjection.assemble(field; density)
    n, h = length(mesh.faces), 1 / 8
    g, l = swap ? (0, n) : (n, 0)
    center(x, y) = axis == 1 ? (x * h, y * h) : (1 - y * h, x * h)
    face(x, y) = only(findall(q -> q.center == center(x, y), mesh.faces))
    tip, next = face(4, 3.5), face(4, 4.5)
    @test 0 < op.s.apertures[g + tip] < 1 / 32
    # Contact may change the response to curvature of the pressure, not
    # the force of either affine pressure. This catches using a shared
    # normal without also compensating its first moments.
    bare = TP.WetProjection.carrier_map(op.s; shared = op.shared)
    change = op.D - op.s.D * bare * op.lift
    @test norm(change' * op.s.points, Inf) < 128eps() * h^2
    u = zeros(2n)
    u[l + face(3, 3.5)] = 1
    result = TP.WetProjection.project(op, u)
    v = result.u
    # A unit liquid push used to drive gas speeds of 24 and 14. Require
    # order-one response without tying either trace to the liquid.
    @test norm(view(v, (g + 1):(g + n)), Inf) < 3
    for f in (tip, next)
        @test v[g + f] - v[l + f] > 0.5
    end
    # Pressure does no work on the projected flow. Scale accumulated
    # round-off by the incoming kinetic norm squared.
    M = op.metric.M
    @test abs(dot(v, M, v - u)) <= 64eps() * dot(u, M, u)
    return [v[g + tip], v[g + next]]
end

function small_openings()
    mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, false))
    n = length(mesh.faces)
    f = only(findall(q -> q.center == (0.5, 4.5 / 8), mesh.faces))
    density = (1.0, 1000.0)
    # Allow cancellation in the carrier increments at 1000:1.
    tol = 64eps() * maximum(density)
    function slide(field)
        op = TP.WetProjection.assemble(field; density)
        u = zeros(2n)
        for k in op.s.wet
            mesh.faces[mod1(k, n)].axis == 1 && (u[k] = k <= n ? 0.75 : -0.25)
        end
        return TP.WetProjection.project(op, u), u, op.s.apertures[f]
    end

    # A continuous strip, only h/32 on each side of the grid line.
    strip = InterfaceField(mesh)
    interior(strip.fraction, 1)[:, 4:5] .= 1 / 32
    result, u, width = slide(strip)
    @test width ≈ 1 / 32 atol = tol
    @test result.u ≈ u atol = tol
    @test result.carrier ≈ u atol = tol

    # Split the central column's inventory across two rows without
    # changing its height. The normal half-columns overlap, but both
    # chords sample the same slope 1/4, not two conflicting fronts.
    ramp = InterfaceField(mesh)
    c = interior(ramp.fraction, 1)
    c[:, 1:3] .= 1
    for i in 1:8
        z = (i - 5) / 4 + 3 / 32
        δ = i == 5 ? 1 / 16 : 0.0
        c[i, 4] = min(1, 1 + z) - δ
        c[i, 5] = max(0, z) + δ
    end
    result, _, width = slide(ramp)
    @test 0 < width < 1 / 32
    # The free carriers receive the same pressure impulse per volume.
    increment(i) = result.carrier[i] - result.u[i]
    return @test density[1] * increment(f) ≈ density[2] * increment(n + f) atol = tol
end

# Two straight sheets, neither grid-aligned. Each phase has a different
# constant tangential speed; only the common normal velocity can move them.
function oblique_slip(reverse)
    n = 16
    mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (8, 8), periodic = (true, true))
    density = (1000.0, 1.0)
    tangent, normal = (1, 2) ./ sqrt(5), (-2, 1) ./ sqrt(5)
    speed = ntuple(p -> tangent .* ((p == 1 ? -1 : 1000) / 1001 - 0.25) .+ 0.4 .* normal, 2)
    function exact(x, y, t)
        z = mod(-2x + y - 0.37 / n - 0.4sqrt(5) * t + 0.5, 1) - 0.5
        return TP._plane_fraction(-2 / n, 1 / n, 0.25 - z) - TP._plane_fraction(-2 / n, 1 / n, -0.25 - z)
    end
    c = CellField(mesh)
    refs = TP._cell_references(mesh)
    for r in refs
        TP._set!(c, exact(cellcenter(mesh, r.block, r.i, r.j)..., 0.0), r)
    end
    field = InterfaceField(c; reconstruction_method = :lhf)
    q = PhaseScalar(field; liquid = (x, y) -> 1 + 0.1sinpi(2x), gas = (x, y) -> 2 + 0.2cospi(2y))
    constant = PhaseScalar(field; liquid = 3.0, gas = 7.0)
    inventory() = (integrate(q, :liquid), integrate(q, :gas))
    initial = inventory()
    physics = TwoPhase(field; density, dynamic_viscosity = (0.0, 0.0), scalars = (q, constant))
    flow = FlowSimulation(
        mesh, physics; velocity_model = TwoVelocityModel(FluxMimeticProjection()),
        velocity = ntuple(p -> (x, y, t, d) -> speed[p][d], 2)
    )
    flow.workspace.two_phase.forward = !reverse
    for step in 1:8
        dt = stable_timestep(flow; cfl = 0.35)
        step!(flow, dt; tolerance = 1.0e-11)
        wy = flow.workspace.two_phase.advection
        @test phase_flux_diagnostics(wy).maximum_partition_defect < 1.0e-14
        if step == 6
            # An omitted or reversed circulation also preserves the
            # inventory. Check the direction in fully occupied gas cells.
            tracer(y) = 2 + 0.2cospi(2 * (y - speed[2][2] * flow.time))
            @test maximum(
                abs(TP._get(q.gas, r) - tracer(cellcenter(mesh, r.block, r.i, r.j)[2]))
                    for r in refs if iszero(TP._get(c, r))
            ) < 0.04
        end
        @test maximum(
            abs(TP._get(c, r) - exact(cellcenter(mesh, r.block, r.i, r.j)..., flow.time))
                for r in refs
        ) < 1.0e-10
        for p in 1:2
            @test inventory()[p] ≈ initial[p] atol = 1.0e-12
            tracer = p == 1 ? constant.liquid : constant.gas
            @test all(r -> abs(TP._get(tracer, r) - (p == 1 ? 3 : 7)) < 1.0e-12, refs)
            u = flow.velocity[p].interior
            @test maximum(
                abs(u[i] - speed[p][f.axis]) for (i, f) in pairs(mesh.faces)
                    if isfinite(u[i])
            ) < 1.0e-9
        end
    end
    return
end

# Under-resolved liquid/gas fragments make the band inverse amplify
# round-off. Check velocities against the unfused direct equations, not
# just a small global residual dominated by the heavy bulk.
function moving_sliver()
    mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, true))
    field = InterfaceField(mesh, (x, y) -> 0.0227 - hypot(x - 0.51, y - 0.512); lipschitz = 1)
    density = (0.001, 1.0)
    solver = TP.ApertureSolver(field, density, FluxMimeticProjection())
    work = TP._WetSolvers(solver)
    assemble() = TP.WetProjection.assemble(
        field; density, margin = 0.01,
        topology = work.pressure.topology, factor_in_solver = true, scratch = work.columns.scratch
    )
    old = assemble()
    n = length(mesh.faces)
    for k in 1:5
        velocity = ntuple(2) do p
            FaceVelocity(
                mesh, (x, y, t, d) -> (p == 1 ? 1.0 : -0.7) *
                    (d == 1 ? sin(2π * y + 0.4) + 0.2 : 0.8cos(2π * x + 0.1k + 0.4))
            )
        end
        wy = WYAdvectionWorkspace(field, velocity)
        advect!(field, velocity, 0.9stable_timestep(velocity, wy), wy; check_timestep = false)
        new = assemble()
        TP._wet_pressure_setup!(solver, work.pressure, new, work.columns.scratch)
        u = zeros(2n)
        for i in old.s.wet
            u[i] = (i <= n ? 0.8 : -0.56) + 0.05sin(1.7i + k)
        end
        for f in old.shared
            u[n + f] = u[f]
        end
        ref = TP._aperture_transport(old, new, wy, u)
        v = TP._aperture_transport(old, new, wy, u, work)
        @test norm(v - ref, Inf) <= 1.0e-10 * norm(ref, Inf)
        old = new
    end
    return
end

function thin_sheet()
    mesh = BlockTreeMesh(; base_mesh = (16, 16), block_size = (8, 8), periodic = (true, true))
    field = InterfaceField(mesh, (x, y) -> 0.4 / 16 - abs(y - 0.5); lipschitz = 1)
    physics = TwoPhase(field; density = (1000.0, 1.0), dynamic_viscosity = (0.0, 0.0))
    velocity = ntuple(p -> (x, y, t, d) -> d == 1 ? p - 1.5 : 0.0, 2)
    flow = FlowSimulation(mesh, physics; velocity, velocity_model = TwoVelocityModel(FluxMimeticProjection()))
    project!(flow)
    for p in 1:2
        u = flow.velocity[p].interior
        @test maximum(
            abs(u[i] - (p - 1.5)) for (i, f) in pairs(mesh.faces)
                if f.axis == 1 && isfinite(u[i])
        ) < 1.0e-10
    end
    return
end

# A grazing interface, as in the instability wave. The small wet trace
# between columns 4 and 5 ends on the left. Its only route to the bulk
# goes through the next row, whose fraction crosses one half.
function grazing_slip(axis)
    mesh = BlockTreeMesh(; base_mesh = (8, 8), block_size = (8, 8), periodic = (true, true))
    f = only(findall(q -> q.axis == axis && q.center[axis] == 0.5 && q.center[3 - axis] == 3.5 / 8, mesh.faces))
    u = [face.axis == axis ? p - 1.25 : 0.0 for p in 1:2 for face in mesh.faces]
    function slip(fraction)
        field = InterfaceField(mesh)
        a = interior(field.fraction, 1)
        c = axis == 1 ? a : transpose(a)
        c[:, 4] .= (0, 0, 0, 0.00079, 0.04053, 0.09, 0.04, 0)
        c[:, 5] .= (0.4, 0.42, 0.45, 0.48253, fraction, 0.53, 0.49, 0.43)
        c[:, 6:8] .= 1
        op = TP.WetProjection.assemble(field; density = (1.0, 1 / 3))
        @test 0 < op.s.apertures[f] < 0.1
        result = TP.WetProjection.project(op, u)
        @test result.mixture_divergence < 1.0e-11
        return result.u[f + length(mesh.faces)] - result.u[f]
    end
    # Pressure can adjust the unit slip on a sloping interface, but a
    # small change in fraction must not collapse it to a common velocity.
    δ = 0.001
    below, above = slip(0.5 - δ), slip(0.5 + δ)
    @test below ≈ 1 atol = 0.1
    return @test below ≈ above atol = 2δ
end

# Inspect the instantaneous WY carrier, before any directional sweeps.
function slip_carrier(field, jump)
    mesh, geometry = field.mesh, field.geometry
    op = TP.WetProjection.assemble(field; density = (1.0, 1.0))
    s, n = op.s, length(mesh.faces)
    u = [(1.5 - p) * jump[face.axis] for p in 1:2 for face in mesh.faces]
    vel = ntuple(_ -> FaceVelocity(mesh), 2)
    TP._aperture_carrier!(vel, op, u)
    work = TP._ApertureCirculation(mesh)
    rate = TP._subtract_slip_curl!(work, vel, op, field, u)
    @test 0 < rate < Inf
    for (p, z) in pairs(work.z)
        balance = zeros(ncells(mesh))
        blocked = 0.0
        for (f, face) in pairs(mesh.faces)
            i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
            balance[i] += z[f]
            balance[j] -= z[f]
            α = s.apertures[(p - 1) * n + f]
            if iszero(α) || iszero(min(s.V[i, p], s.V[j, p])) ||
                    !isnothing(geometry) && (
                    geometry.aperture[f] < 1 || TP._get(geometry.open_fraction, face.minus) < 1 ||
                        TP._get(geometry.open_fraction, face.plus) < 1
                )
                blocked = max(blocked, abs(z[f]))
            end
        end
        @test iszero(blocked)
        @test all(iszero, view(z, op.shared))
        # Up to eight signed subface rates per cell, including wall cells.
        @test norm(balance, Inf) <= 16eps() * norm(z, Inf)
    end
    return vel, work.z, s
end

function grazing_carrier()
    # 25 vertices, only 24 interior faces. Liquid lies above a sheet
    # of slope -δ/2. Its two mixed rows give the centre vertex opposite
    # roles: wet on the lower cut, dry on the upper cut.
    mesh = BlockTreeMesh(; base_mesh = (4, 4), block_size = (4, 4), periodic = (false, false))
    field = InterfaceField(mesh)
    c = interior(field.fraction, 1)
    δ = 2.0^-16
    for i in 1:4
        shift = (i - 2.5) * δ / 4
        c[i, :] .= (0, δ + shift, 1 - δ + shift, 1)
    end
    jump = (1.0, -δ / 2)
    vel, z, s = slip_carrier(field, jump)
    for y in (3 / 8, 5 / 8)
        f = only(findall(q -> q.center == (0.5, y), mesh.faces))
        @test 0 < min(s.apertures[f], 1 - s.apertures[f]) < 2δ
        # Only O(δ) of the unit tangential jump may remain: the shared
        # sliver changes the majority speed by δ/(2(1-δ)) at leading order.
        @test abs(vel[1].interior[f] - vel[2].interior[f]) < δ
    end
    c .= 1 .- c
    _, swapped, _ = slip_carrier(field, .-jump)
    for p in 1:2
        # Allow round-off in complementary apertures and local projections.
        @test z[p] ≈ swapped[3 - p] rtol = 64eps()
    end

    # Two wide transverse openings meet a vanishing liquid tip. Their
    # circulation must not produce an unbounded speed through the tip.
    c[:, 1] .= 0
    c[:, 2] .= δ
    c[:, 3] .= (0.5, 1 - δ, 1 - δ, 0.5)
    c[:, 4] .= 1
    _, z, s = slip_carrier(field, (1.0, 0.0))
    f = only(findall(q -> q.center == (0.5, 3 / 8), mesh.faces))
    @test 0 < s.apertures[f] < sqrt(δ)
    # Equal densities: at most half a unit jump from each endpoint.
    return @test abs(z[1][f]) <= s.apertures[f] * mesh.faces[f].area
end

# At (4, 3) the averaged apertures are 1/2 except on the left (1/2 - 1/256).
# The closing normal is tiny but the tangential moments do not cancel:
# enforcing symmetry alone puts the pressure point almost 64 cells away.
function folded_apertures()
    mesh = BlockTreeMesh(; base_mesh = (4, 4), block_size = (4, 4), periodic = (true, true))
    field = InterfaceField(mesh; init = 0.5)
    a = interior(field.fraction, 1)
    a[1, 1] = 1
    a[3, 3] -= 1 / 64
    a[4, 2] += 1 / 32
    density = (1000.0, 1.0)
    op = TP.WetProjection.assemble(field; density)
    @test isposdef(op.M)
    h = 1 / 4
    f = only(findall(face -> face.center == (3.5h, 2h), mesh.faces))
    c = op.s.topology.face_cells[2, f]
    Q = op.s.Q[(4c - 3):(4c), :]
    # The local fit averages opposing normals. A unit bottom trace should
    # cost less than translating two full cells of its phase at unit speed.
    @test opnorm(Q, Inf) <= 1
    for p in 1:2
        i = f + (p - 1) * length(mesh.faces)
        @test 0 < op.metric.M[i, i] < 2density[p] * h^2
    end
    speed = [0.6, -0.8]
    u = op.s.Z * speed
    result = TP.WetProjection.project(op, u)
    # Allow round-off in the direct solve amplified by the density ratio.
    tol = 64eps() * maximum(density) / minimum(density)
    return @test Q * result.u ≈ [speed; speed] atol = tol
end

function folded_film(film)
    n = 16
    h = 1 / n
    mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (8, 8), periodic = (true, true))
    sign = film == 1 ? 1 : -1
    field = InterfaceField(mesh, (x, y) -> sign * (abs(y - 0.5) - 0.4h); lipschitz = 1)
    density = (1.0, 0.1)
    physics = TwoPhase(field; density, dynamic_viscosity = (0.0, 0.0), surface_tension = 0.0)
    model = TwoVelocityModel(FluxMimeticProjection())
    wave = ntuple(p -> (x, y, t, d) -> d == 1 ? sinpi(2x + 4y + p / 3) : 0.0, 2)
    flow = FlowSimulation(mesh, physics; velocity_model = model, velocity = wave)

    # Evaluate the volume form directly on the wet face values, replacing
    # the Gram energy of each reconstructed velocity by its VOF energy.
    s = TP.WetGeometry.assemble(field; density)
    nf = length(mesh.faces)
    u = zeros(2nf)
    for p in 1:2, f in eachindex(mesh.faces)
        k = f + (p - 1) * nf
        s.apertures[k] > 0 && (u[k] = flow.velocity[p].interior[f])
    end
    q = reshape(s.Q * u, 2, 2, :)
    volume = dot(u, s.M, u) / 2
    for c in axes(s.V, 1), p in 1:2
        v = view(q, :, p, c)
        volume += density[p] * (s.V[c, p] * dot(v, v) - dot(v, view(s.G, :, :, p, c), v)) / 2
    end

    # Opposite normals give unit weight on both cut rows. Every incident
    # wet edge has minimum phase fraction 0.4 (film) or 0.6 (exterior).
    fold = 0.0
    for (f, face) in pairs(mesh.faces)
        abs(face.center[2] - 0.5) <= h || continue
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        for p in 1:2
            s.apertures[f + (p - 1) * nf] > 0 || continue
            weight = density[p] * h^2 * (p == film ? 0.6 : 0.4)
            fold += weight * sum(abs2(q[d, p, i] - q[d, p, j]) for d in 1:2) / 2
        end
    end
    # Round-off in the two different accumulation orders over O(n²) cells.
    tol = 16n^2 * eps()
    @test sample(flow, KineticEnergy()) ≈ volume + fold rtol = tol

    # Uniform phase slip and a common normal translation cost no fold
    # energy. Move the film without leaving the two cut rows.
    speed = ((0.4, 1.0), (-0.6, 1.0))
    velocity = ntuple(p -> (x, y, t, d) -> speed[p][d], 2)
    flow = FlowSimulation(mesh, physics; velocity_model = model, velocity)
    mass = ntuple(p -> density[p] * (p == film ? 0.8h : 1 - 0.8h), 2)
    energy = sum(mass[p] * sum(abs2, speed[p]) / 2 for p in 1:2)
    momentum = [sum(mass[p] * speed[p][d] for p in 1:2) for d in 1:2]
    @test sample(flow, KineticEnergy()) ≈ energy rtol = tol
    step!(flow, 0.1h; tolerance = 1.0e-11)
    # The upper row now holds 0.5 of a cell, the lower one 0.3. Allow
    # the projection tolerance and its amplification in individual traces.
    function fraction(r)
        y = cellcenter(mesh, r.block, r.i, r.j)[2]
        a = abs(y - 0.5) > h ? 0.0 : y > 0.5 ? 0.5 : 0.3
        return film == 1 ? a : 1 - a
    end
    @test maximum(abs(TP._get(field.fraction, r) - fraction(r)) for r in TP._cell_references(mesh)) < 1.0e-11
    @test sample(flow, LinearMomentum()) ≈ momentum rtol = 1.0e-11
    apertures = TP._current_phase_face_apertures!(field)
    for p in 1:2
        active = apertures[p]
        values = flow.velocity[p].interior
        @test maximum(
            abs(values[i] - speed[p][f.axis]) for (i, f) in pairs(mesh.faces)
                if active[i] > 0
        ) < 1.0e-10
    end
    return
end

@testset "Aperture momentum scheme selection" begin
    mesh = BlockTreeMesh(; block_size = (8, 8), periodic = (true, true))
    field = InterfaceField(mesh, (x, y) -> hypot(x - 0.5, y - 0.5) - 0.25; lipschitz = 1)
    density, dynamic_viscosity = (1.0, 0.1), (0.0, 0.0)
    physics = TwoPhase(field; density, dynamic_viscosity)
    for method in (FluxMimeticProjection(), GeometricMimeticProjection())
        model = TwoVelocityModel(method)
        for advection in (
                AdvectionOptions(; scheme = LaxWendroff()),
                AdvectionOptions(; scheme = Upwind()),
                AdvectionOptions(; amr_interface_scheme = MonotonizedCentral()),
                AdvectionOptions(Centred(), Minmod()),
            )
            numerics = NavierStokesOptions(; advection)
            @test_throws ArgumentError FlowSimulation(mesh, physics; velocity_model = model, numerics)
        end
        for kwargs in ((; scheme = LaxWendroff()), (; amr_interface_scheme = VanLeer()))
            @test_throws ArgumentError NavierStokesSystem(
                mesh; interface = field, density, dynamic_viscosity, two_velocity_projection = method, kwargs...
            )
        end
        flow = FlowSimulation(mesh, physics; velocity_model = model)
        result = simulate!(flow, 0.0)
        summary = sprint(io -> print_simulation_summary(io, flow, result))
        @test occursin("centred Reynolds", summary)
        @test !occursin("LaxWendroff", summary)
        numerics = NavierStokesOptions(; advection = AdvectionOptions(; scheme = SymmetryPreserving()))
        if method isa FluxMimeticProjection
            explicit = FlowSimulation(mesh, physics; velocity_model = model, numerics)
            @test flow.system.options.advection === explicit.system.options.advection
            @test flow.system.options.advection.scheme isa SymmetryPreserving
            @test occursin("SymmetryPreserving", summary)
        else
            @test_throws ArgumentError FlowSimulation(mesh, physics; velocity_model = model, numerics)
            @test !occursin("SymmetryPreserving", summary)
        end
    end
    for method in (CMDGFMProjection(), MimeticProjection())
        system = NavierStokesSystem(
            mesh; interface = field, density, dynamic_viscosity, two_velocity_projection = method,
            scheme = LaxWendroff(), amr_interface_scheme = Minmod(),
        )
        @test system.options.advection.amr_interface_scheme isa Minmod
    end
end

@testset "Aperture Reynolds transport" begin
    for method in (FluxMimeticProjection(), GeometricMimeticProjection())
        @testset "$(typeof(method))" begin
            a, b = moving_drop(method, 1000), moving_drop(method, 0.001)
            @test sample(a, KineticEnergy()) ≈ sample(b, KineticEnergy()) atol = 1.0e-13
            if method isa FluxMimeticProjection
                @testset "Moving wet endpoints" moving_endpoints(a)
            end
            crossing(method)
            closed_drop(method)
        end
    end
    @testset "Flux MM capillary response at equal densities" capillary_density_limit()
    @testset "Flux MM with integrated-arc curvature (swapped = $swap)" for swap in (false, true)
        static_drop(swap)
    end
    @testset "Flux MM bubble at rest, cells without heights" bubble_at_rest()
    @testset "Curvature as a symmetric function of the volumes" symmetric_curvature()
    @testset "Curvature of the first row along a wall" contact_row()
    replay_drop()
    @testset "Replay of a step with layers" replay_layers()
    @testset "Midpoint stress at disparate mass scales" begin
        mixed_scale_stress()
        cancelling_stress()
    end
    @testset "Flux MM on changing wet support" begin
        changing_mesh()
        submerged_bed()
        closing_pocket()
        @testset "Disappearing contact" begin
            reference = disappearing_contact(1, false)
            for (axis, swap) in ((1, true), (2, false), (2, true))
                # Density-amplified solve round-off under rotation and relabelling.
                @test disappearing_contact(axis, swap) ≈ reference atol = 64eps() * 1000
            end
        end
        @testset "Small openings without contact" small_openings()
        moving_sliver()
        thin_sheet()
        @testset "Grazing slip along axis $axis" for axis in 1:2
            grazing_slip(axis)
        end
        @testset "Grazing slip carrier" grazing_carrier()
        @testset "Local inertia on a folded interface" folded_apertures()
        @testset "Folded film in phase $p" for p in 1:2
            folded_film(p)
        end
        oblique_slip(false)
        oblique_slip(true)
    end
end
end
