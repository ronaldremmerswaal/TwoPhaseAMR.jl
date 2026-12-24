module SymmetryPreservingTests
using Test, LinearAlgebra, TwoPhaseAMR
const TP = TwoPhaseAMR
const SP = SymmetryPreserving()
const densities = (1000.0, 1.0)

periodic_mesh() = BlockTreeMesh(; block_size = (8, 8), periodic = (true, true))
slab(x, y) = abs(x - 31 / 64) - 1 / 4
translation(x, y, t, d) = (0.25, 0.1875)[d]
wave(x, y, t, d) = (0.7, -0.5)[d] + cospi(2x + 4y + d / 3)
pack(field) = vcat(field.interior, field.boundary)

function run_transport(field, carrier, source, dt; order = (1, 2), density = densities, options...)
    intrinsic = carrier isa Tuple
    work = WYAdvectionWorkspace(field; options...)
    momentum = intrinsic ? MomentumAdvectionWorkspace(field, carrier) : MomentumAdvectionWorkspace(field)
    out = intrinsic ? map(copy, source) : copy(source)
    before = copy(field)
    advect!(
        field, carrier, dt, work; scheme = SP, momentum = out, momentum_source = source,
        momentum_workspace = momentum, density, sweep_order = order
    )
    return (; before, field, source, work, momentum, out, density)
end

# Keep signed primal contributions separate even if their dual sum vanishes.
function partials(face, schedule::TP.UniformDualAdvectionSchedule, flux, mesh)
    return map((face.flux_a, face.flux_b)) do k
        flux[k] * face.area / (2 * mesh.faces[k].area)
    end
end
function partials(face, schedule::TP.AMRDualAdvectionSchedule, flux, mesh)
    return (
        schedule.flux_weights[k] * flux[schedule.flux_indices[k]]
            for k in face.first_weight:(face.first_weight + face.weight_count - 1)
    )
end

# Independent conservative-form check of the full step, including the actual
# terminal traces of disappearing rows (only the published field marks them NaN).
function balances(case, axis, p)
    (; before, field, source, work, momentum, out, density) = case
    mesh, geometry = field.mesh, field.geometry
    component = axis == 1 ? momentum.x : momentum.y
    intrinsic = source isa Tuple
    schedule = (intrinsic ? component.workspace : component.advection).schedule
    rho = !intrinsic ? density : p == 1 ? (density[1], 0.0) : (0.0, density[2])
    volumes = if isnothing(geometry)
        v = [mesh.face_dual_volumes[i] for (i, face) in pairs(mesh.faces) if face.axis == axis]
        append!(v, (f.area * mesh.blocks[f.cell.block].spacing[axis] / 2 for f in mesh.boundary_faces if f.axis == axis))
    else
        vcat(geometry.dual_volumes[axis], geometry.boundary_dual_volumes[axis])
    end
    fractions(f) = pack(TP._phase_face_average!(FaceField{axis}(mesh), f.conditional_fraction, geometry))
    c0, c1 = fractions(before), fractions(field)
    mass(c) = volumes .* (rho[1] .* c .+ rho[2] .* (1 .- c))
    m0, m1 = mass(c0), mass(c1)
    u = pack(FaceField{axis}(intrinsic ? source[p] : source))
    v = pack(FaceField{axis}(intrinsic ? out[p] : out))
    if intrinsic
        @test isnan.(v) == iszero.(m1)
        terminal = pack(p == 1 ? component.liquid : component.gas)
        v[m1 .== 0] .= terminal[m1 .== 0]
    end
    u[iszero.(m0)] .= 0
    v[isnan.(v) .& iszero.(m0) .& iszero.(m1)] .= 0
    bulk = (c0 .== c1) .& ((c0 .== 0) .| (c0 .== 1)) .& (m0 .> 0)
    y = ifelse.(bulk, (u .+ v) ./ 2, v)
    net, impulse = zero(v), zero(v)
    transit_weight, transit_sum = zero(v), zero(v)
    entering, donor_sum = zero(v), zero(v)
    crossing = through = ctu_loss = counterflow = 0.0
    for face in schedule.faces
        i, j = face.minus, face.plus
        J = D = 0.0
        for (r, flux, support) in (
                (rho[1], work.liquid_flux, min(c1[i], c1[j])),
                (rho[2], work.gas_flux, min(1 - c1[i], 1 - c1[j])),
            )
            for q in partials(face, schedule, flux, mesh)
                J += r * q
                support < work.ctu_threshold && (D += r * abs(q))
            end
        end
        net[i] += J
        net[j] -= J
        transfer = (J * (y[i] + y[j]) + D * (y[i] - y[j])) / 2
        impulse[i] += transfer
        impulse[j] -= transfer
        ctu_loss += D * (y[i] - y[j])^2 / 2
        iszero(J) && (counterflow += D)
        bulk[i] != bulk[j] && (crossing += abs(J))
        if m0[i] == m1[i] == 0 || m0[j] == m1[j] == 0
            weight = max(abs(J), D)
            through += weight
            for (empty, supported) in ((i, j), (j, i))
                if m0[supported] > 0 || m1[supported] > 0
                    transit_weight[empty] += weight
                    transit_sum[empty] += weight * y[supported]
                    incoming = (D + (empty == i ? -J : J)) / 2
                    entering[empty] += incoming
                    donor_sum[empty] += incoming * y[supported]
                end
            end
        end
    end
    S = m1 .- m0 .+ net
    z = ifelse.((S .> 0) .& (m0 .> 0), u, y)
    dmom = m1 .* v .- m0 .* u
    loss = sum(m0[.!bulk] .* (v[.!bulk] .- u[.!bulk]) .^ 2) / 2
    change = (dot(m1, v .^ 2) - dot(m0, u .^ 2)) / 2
    # Round-off in the true-residual solve plus sums over the two dual grids.
    tol = 512eps() * max(sum(m0), sum(m1))
    @test abs(sum(dmom) - dot(S, z)) <= tol
    @test abs(change + loss + ctu_loss - dot(S, y .* (z .- y ./ 2))) <= tol
    if iszero(through)
        @test norm(dmom .+ impulse .- S .* z, Inf) <= 512eps() * max(maximum(m0), maximum(m1))
    else
        # Independently check the first layer of the trace extension. The
        # global identities above also test its adjoint on all deeper layers.
        inflow = entering .> 0
        other = (transit_weight .> 0) .& .!inflow
        @test y[inflow] ≈ donor_sum[inflow] ./ entering[inflow] atol = 128eps()
        @test y[other] ≈ transit_sum[other] ./ transit_weight[other] atol = 128eps()
    end
    return (;
        crossing, through, counterflow, loss, ctu_loss, change, born = count(iszero.(m0) .& (m1 .> 0)),
        died = count((m0 .> 0) .& iszero.(m1)), source = norm(S, 1), tol,
    )
end

@testset "Full-step midpoint on a two-direction Fourier mode" begin
    mesh = periodic_mesh()
    v, u = FaceVelocity(mesh, translation), FaceVelocity(mesh, wave)
    dt = 1 / 8
    # One Cayley transform of the sum, NOT a product of two transforms.
    frequency = 8dt * (0.25sinpi(2 / 8) + 0.1875sinpi(4 / 8))
    angle = 2atan(frequency / 2)
    expected = FaceVelocity(mesh, (x, y, t, d) -> (0.7, -0.5)[d] + cos(pi * (2x + 4y + d / 3) - angle))
    for intrinsic in (false, true), order in ((1, 2), (2, 1))
        f = InterfaceField(mesh, (x, y) -> -1.0; lipschitz = 1)
        case = run_transport(f, intrinsic ? (v, v) : v, intrinsic ? (u, u) : u, dt; order)
        result = intrinsic ? case.out[1] : case.out
        @test maximum(abs, result.interior .- expected.interior) < 128eps()
        for axis in 1:2
            b = balances(case, axis, 1)
            @test abs(b.change) <= b.tol
            @test iszero(b.loss)
            @test iszero(b.ctu_loss)
        end
    end
end

@testset "Nearly empty birth with through-flow" begin
    # Reproduce the staggered mass row at the breaking-wave failure. Inject
    # the two measured transfers after WY, not a velocity in the newborn slot.
    mesh = periodic_mesh()
    f = InterfaceField(mesh, slab; lipschitz = 1)
    work = WYAdvectionWorkspace(f)
    q = PhaseFaceScalar{2}(f; liquid = -1.5)
    schedule = q.workspace.schedule
    incoming = first(e for e in schedule.faces if e.axis == 1)
    i = incoming.plus
    outgoing = only(e for e in schedule.faces if e.axis == 1 && e.minus == i)
    I, O = 8.744621320195744e-11, 8.734897835543437e-11
    # Each transverse primal flux contributes half to each of two parallel rows.
    work.liquid_flux[incoming.flux_a] = 2I
    work.liquid_flux[outgoing.flux_a] = 2O
    old = fill(0.75, length(q.liquid.interior))
    old[i] = 0
    new = copy(old)
    new[i] = (I - O) / schedule.volume
    q.liquid.interior[incoming.minus] = 1.5
    q.liquid.interior[i] = NaN
    TP._symmetric_component!(q.workspace, work, (1.0, 0.0), old, new, similar(old), q.liquid)
    # With no old inertia the row is I*v_birth = I*v_donor; even a tiny
    # outgoing-neighbour coefficient would contaminate this velocity. Allow
    # the 32eps scaled solver residual on an O(3) trace increment.
    @test q.liquid.interior[i] ≈ 1.5 atol = 128eps()

    # With finite through-flow, the receiving velocity must also have the
    # right limit when there is *no* stored mass at the corner.
    for retained in (1.0e-8, eps(), 0.0)
        transfer = schedule.volume / 16
        leaving = transfer - retained * schedule.volume
        work.liquid_flux[incoming.flux_a] = 2transfer
        work.liquid_flux[outgoing.flux_a] = 2leaving
        new[i] = retained
        fill!(q.liquid.interior, -1.5)
        q.liquid.interior[incoming.minus] = 1.5
        q.liquid.interior[i] = NaN
        TP._symmetric_component!(q.workspace, work, (1.0, 0.0), old, new, similar(old), q.liquid)
        m = 0.75 * schedule.volume
        @test q.liquid.interior[outgoing.plus] ≈ 1.5 * (leaving - m) / (leaving + m) atol = 128eps()
    end
end

@testset "Opposing partial volumes at zero net flux" begin
    mesh = periodic_mesh()
    # Two quarter-filled rows slide in opposite directions. On their shared
    # y-faces each phase has J=0 and, if switched on, D/m = CFL = 1/4.
    stripe(x, y) = abs(y - 0.5) - 1 / 32
    carrier = FaceVelocity(mesh, (x, y, t, d) -> d == 1 ? copysign(0.25, y - 0.5) : 0.0)
    u = FaceVelocity(mesh, (x, y, t, d) -> d == 2 ? sinpi(8x) : 0.0)
    band = findall(f -> f.axis == 2 && f.center[2] == 0.5, mesh.faces)
    @test length(band) == 8
    for intrinsic in (false, true), threshold in (0.25, 0.5, 1.0)
        f = InterfaceField(mesh, stripe; lipschitz = 1)
        source = intrinsic ? (copy(u), copy(u)) : u
        intrinsic && TP._mark_inactive_phase_velocities!(source, f)
        case = run_transport(
            f, intrinsic ? (carrier, carrier) : carrier, source, 1 / 8;
            density = (3.0, 1.0), ctu_threshold = threshold
        )
        for p in 1:(intrinsic ? 2 : 1)
            b = balances(case, 2, p)
            # Equal phase masses. The alternating mode has two opposite
            # neighbours, so implicit exchange divides it by 1 + 2D/m.
            liquid, gas = threshold > 0.25, threshold > 0.75
            active = intrinsic ? (p == 1 ? liquid : gas) : (liquid + gas) / 2
            result = intrinsic ? case.out[p] : case.out
            expected = u.interior[band] ./ (1 + active / 2)
            # Unit amplitudes; allow a few scaled solver residuals.
            @test result.interior[band] ≈ expected atol = 128eps()
            if active > 0
                @test b.counterflow > 0
                @test b.ctu_loss > b.tol
            end
        end
    end
end

@testset "Changing support, mixed traces and a density jump" begin
    mesh = periodic_mesh()
    carrier = FaceVelocity(mesh, translation)
    for order in ((1, 2), (2, 1)), intrinsic in (false, true)
        original = nothing
        for swap in (false, true)
            f = InterfaceField(mesh, (x, y) -> (swap ? -1 : 1) * slab(x, y); lipschitz = 1)
            u = FaceVelocity(mesh, wave)
            gas = FaceVelocity(mesh, (x, y, t, d) -> -0.6wave(y, x, t, d))
            source = intrinsic ? (swap ? (gas, u) : (u, gas)) : u
            intrinsic && TP._mark_inactive_phase_velocities!(source, f)
            case = run_transport(
                f, intrinsic ? (carrier, carrier) : carrier, source, 1 / 8;
                order, density = swap ? reverse(densities) : densities
            )
            ordered = intrinsic ? (swap ? reverse(case.out) : case.out) : (case.out,)
            if swap
                for (a, b) in zip(original, ordered)
                    active = isfinite.(a.interior)
                    @test active == isfinite.(b.interior)
                    @test a.interior[active] ≈ b.interior[active] rtol = 128eps()
                end
            else
                original = ordered
            end
            for axis in 1:2, p in 1:(intrinsic ? 2 : 1)
                b = balances(case, axis, p)
                @test b.crossing > 0
                @test b.loss > 1.0e-7
                @test b.source <= b.tol
                @test abs(b.change + b.loss + b.ctu_loss) <= b.tol
                if intrinsic
                    @test b.born > 0 && b.died > 0
                end
            end
        end
    end
end

@testset "Split corner through-flow and WY source work" begin
    mesh = periodic_mesh()
    for divergent in (false, true), intrinsic in (false, true)
        f = InterfaceField(mesh, (x, y) -> hypot(x - 0.537, y - 0.523) - 0.286; lipschitz = 1)
        v = FaceVelocity(
            mesh, (x, y, t, d) -> translation(x, y, t, d) +
                (divergent && d == 1 ? 0.05sinpi(2x) : 0.0)
        )
        u = FaceVelocity(mesh, wave)
        source = intrinsic ? (u, copy(u)) : u
        intrinsic && TP._mark_inactive_phase_velocities!(source, f)
        case = run_transport(f, intrinsic ? (v, v) : v, source, 1 / 8)
        for axis in 1:2, p in 1:(intrinsic ? 2 : 1)
            b = balances(case, axis, p)
            if !divergent && intrinsic && p == 1
                @test b.through > 1.0e-5
            end
            if divergent
                @test b.source > 1.0e-5
            end
        end
    end
end

@testset "Snapped endpoints and zero carrier" begin
    mesh = periodic_mesh()
    for intrinsic in (false, true), moving in (false, true)
        # Each receding tail loses 1/64 of a cell to the
        # fraction floor. There is no dilation in the translating carrier.
        f = InterfaceField(mesh, slab; lipschitz = 1, fraction_floor = 0.026)
        v = moving ? FaceVelocity(mesh, translation) : FaceVelocity(mesh)
        u = FaceVelocity(mesh, wave)
        source = intrinsic ? (u, copy(u)) : u
        intrinsic && TP._mark_inactive_phase_velocities!(source, f)
        case = run_transport(f, intrinsic ? (v, v) : v, source, 7 / 128)
        for axis in 1:2, p in 1:(intrinsic ? 2 : 1)
            b = balances(case, axis, p)
            if moving
                @test b.source > 1.0e-5
            else
                after = intrinsic ? case.out[p] : case.out
                old = intrinsic ? source[p] : source
                @test isequal(after.interior, old.interior)
            end
        end
    end
end

function cut_fixture()
    mesh = BlockTreeMesh(;
        base_mesh = (12, 12), block_size = (4, 4), periodic = (false, false),
        max_level = 1, refine = (k, o, e) -> k == BlockKey(0, 1, 1)
    )
    wall(x, y) = hypot(x - 0.6725, y - 0.5275) - 0.129
    geometry = GeometryField(mesh, wall; lipschitz = 1)
    f = InterfaceField(mesh, (x, y) -> hypot(x - 0.35, y - 0.484) - 0.219; geometry, lipschitz = 1)
    psi(x, y) = sinpi(x)^2 * sinpi(y)^2 * max(wall(x, y) - 0.013, 0.0)^2
    v = FaceVelocity(mesh)
    for (i, face) in pairs(mesh.faces)
        x, y = face.center
        h = face.area / 2
        flux = face.axis == 1 ? psi(x, y + h) - psi(x, y - h) : psi(x - h, y) - psi(x + h, y)
        v.interior[i] = iszero(geometry.aperture[i]) ? 0.0 : flux / (geometry.aperture[i] * face.area)
    end
    return f, v
end

@testset "Composite mesh, physical wall half-volumes and embedded solid" begin
    f, v = cut_fixture()
    for intrinsic in (false, true), order in ((1, 2), (2, 1))
        field = copy(f)
        u = FaceVelocity(f.mesh, wave)
        carrier = intrinsic ? (v, v) : v
        source = intrinsic ? (u, copy(u)) : u
        intrinsic && TP._mark_inactive_phase_velocities!(source, field)
        dt = stable_timestep(carrier, WYAdvectionWorkspace(field); cfl = 0.24)
        case = run_transport(field, carrier, source, dt; order)
        for axis in 1:2, p in 1:(intrinsic ? 2 : 1)
            b = balances(case, axis, p)
            @test b.crossing > 0
            @test b.loss > 0
        end
    end
end

@testset "Passive transport, alternating sweeps and regridding" begin
    for intrinsic in (false, true)
        mesh = BlockTreeMesh(; block_size = (8, 8), max_level = 1, periodic = (true, true))
        field = InterfaceField(mesh, slab; lipschitz = 1)
        v = FaceVelocity(mesh, translation)
        carrier = intrinsic ? (v, copy(v)) : v
        work = WYAdvectionWorkspace(field)
        mw = intrinsic ? MomentumAdvectionWorkspace(field, carrier) : MomentumAdvectionWorkspace(field)
        adaptation = AMRWorkspace(mesh, field, carrier)
        for step in 1:3
            if step == 3
                @test adapt!(adaptation, [:refine]; step, force = true).changed
                work = TP._reconfigure_wy_workspace!(work, field)
                mw = TP._reconfigure_momentum_workspace!(mw, field)
            end
            passive = copy(field)
            cell(f) = PhaseScalar(f; liquid = (x, y) -> x + y, gas = (x, y) -> x - y)
            face(f) = PhaseFaceScalar{2}(f; liquid = (x, y) -> x + y, gas = (x, y) -> x - y)
            q, refq = cell(field), cell(passive)
            r, refr = face(field), face(passive)
            dt = stable_timestep(carrier, work; cfl = 0.2)
            sweep_order = isodd(step) ? (1, 2) : (2, 1)
            refwork = WYAdvectionWorkspace(passive)
            advect!(passive, carrier, dt, refwork; scalars = (refq,), staggered_scalars = (refr,), sweep_order)
            advect!(
                field, carrier, dt, work; scalars = (q,), staggered_scalars = (r,), sweep_order,
                momentum = carrier, density = densities, momentum_workspace = mw, scheme = SP
            )
            @test work.liquid_flux == refwork.liquid_flux && work.gas_flux == refwork.gas_flux
            @test q.liquid.blocks == refq.liquid.blocks && q.gas.blocks == refq.gas.blocks
            @test r.liquid.interior == refr.liquid.interior && r.gas.interior == refr.gas.interior
            for u in (intrinsic ? carrier : (carrier,))
                @test all(i -> isnan(u.interior[i]) || u.interior[i] == translation(0, 0, 0, mesh.faces[i].axis), eachindex(mesh.faces))
            end
        end
    end
end

@testset "Nonuniform momentum across a change of dual schedule" begin
    for intrinsic in (false, true)
        mesh = BlockTreeMesh(;
            block_size = (8, 8), max_level = 2,
            refine = (k, o, e) -> k.level == 0
        )
        field = InterfaceField(mesh, (x, y) -> hypot(x - 0.43, y - 0.41) - 0.27; lipschitz = 1)
        adaptation = AMRWorkspace(mesh, field)
        work = WYAdvectionWorkspace(field)
        v = FaceVelocity(mesh, translation)
        mw = intrinsic ? MomentumAdvectionWorkspace(field, (v, v)) : MomentumAdvectionWorkspace(field)
        for step in 1:2
            if step == 2
                labels = [b.key.i == b.key.j == 0 ? :refine : :keep for b in mesh.blocks]
                @test adapt!(adaptation, labels; step, force = true).changed
                work = TP._reconfigure_wy_workspace!(work, field)
                mw = TP._reconfigure_momentum_workspace!(mw, field)
                v = FaceVelocity(mesh, translation)
            end
            carrier = intrinsic ? (v, v) : v
            u = FaceVelocity(mesh, wave)
            source = intrinsic ? (u, copy(u)) : u
            intrinsic && TP._mark_inactive_phase_velocities!(source, field)
            out = intrinsic ? map(copy, source) : copy(source)
            before = copy(field)
            dt = stable_timestep(carrier, work; cfl = 0.2)
            advect!(
                field, carrier, dt, work; scheme = SP, momentum = out, momentum_source = source,
                momentum_workspace = mw, density = densities, sweep_order = step == 1 ? (1, 2) : (2, 1)
            )
            case = (; before, field, source, work, momentum = mw, out, density = densities)
            for axis in 1:2, p in 1:(intrinsic ? 2 : 1)
                b = balances(case, axis, p)
                @test b.crossing > 0 && b.loss > 0
            end
        end
    end
end

@testset "SymmetryPreserving public selectors" begin
    mesh = periodic_mesh()
    f = InterfaceField(mesh, slab; lipschitz = 1)
    @test default_amr_interface_scheme(SP) === SP
    @test_throws ArgumentError AdvectionOptions(; scheme = SP, amr_interface_scheme = MonotonizedCentral())
    @test_throws ArgumentError AdvectionOptions(; scheme = Upwind(), amr_interface_scheme = SP)
    @test_throws ArgumentError NavierStokesSystem(mesh; density = 1.0, dynamic_viscosity = 0.1, scheme = SP)
    @test_throws ArgumentError advect!(f, FaceVelocity(mesh, translation), 1 / 8, WYAdvectionWorkspace(f); scheme = SP)
    for P in (CMDGFMProjection(), MimeticProjection(), FluxMimeticProjection())
        opts = (; interface = f, density = densities, dynamic_viscosity = (0.0, 0.0), two_velocity_projection = P)
        default = NavierStokesSystem(mesh; opts...).options.advection
        if P isa FluxMimeticProjection
            @test default.scheme === SP
        else
            @test default.scheme === LaxWendroff()
            @test default.amr_interface_scheme === MonotonizedCentral()
        end
        explicit = NavierStokesSystem(mesh; opts..., scheme = SP).options.advection
        @test explicit.scheme === explicit.amr_interface_scheme === SP
    end

    # the fourth order belongs to Flux MM, and to the layers always
    @test_throws ArgumentError SymmetryPreserving(; order = 3)
    second, fourth = SymmetryPreserving(; order = 2), SymmetryPreserving(; order = 4)
    system(P; options...) = NavierStokesSystem(
        mesh; interface = f, density = densities, dynamic_viscosity = (0.1, 0.1), two_velocity_projection = P, options...
    )
    for P in (CMDGFMProjection(), MimeticProjection())
        @test system(P; scheme = second).options.advection.scheme === second
        @test_throws ArgumentError system(P; scheme = fourth)
    end
    @test_throws ArgumentError FlowSimulation(
        mesh, TwoPhase(f; density = densities, dynamic_viscosity = (0.1, 0.1));
        velocity_model = OneVelocityModel(), numerics = NavierStokesOptions(; advection = AdvectionOptions(; scheme = fourth))
    )
    @test system(FluxMimeticProjection(); scheme = fourth).options.advection.scheme === fourth
    @test system(FluxMimeticProjection(); scheme = fourth, two_velocity_drag = ShearLayer()) isa NavierStokesSystem
    @test system(FluxMimeticProjection(); two_velocity_drag = ShearLayer()) isa NavierStokesSystem
    @test_throws ArgumentError system(FluxMimeticProjection(); scheme = second, two_velocity_drag = ShearLayer())
end

@testset "FlowSimulation reaches staggered transport" begin
    for model in (OneVelocityModel(), TwoVelocityModel(), TwoVelocityModel(MimeticProjection()))
        mesh = periodic_mesh()
        f = InterfaceField(mesh, (x, y) -> slab(y, x); lipschitz = 1)
        physics = TwoPhase(f; density = densities, dynamic_viscosity = (0.0, 0.0))
        numerics = NavierStokesOptions(; advection = AdvectionOptions(; scheme = SP))
        shear(x, y, t, d) = d == 1 ? 0.25 + 0.056sinpi(2y) : 0.1875
        flow = FlowSimulation(mesh, physics; velocity_model = model, velocity = shear, numerics)
        summary = sprint(io -> print_simulation_summary(io, flow, simulate!(flow, 0.0)))
        @test occursin("SymmetryPreserving", summary)
        intrinsic = flow.velocity isa Tuple
        for _ in 1:2
            before = copy(f)
            source = intrinsic ? map(copy, flow.velocity) : copy(flow.velocity)
            @test step!(flow, 1 / 32).converged
            # With no forces or diffusion the saved convected state is the
            # actual transport result, independent of the pressure projection.
            phase = flow.workspace.two_phase
            out = intrinsic ? phase.two_velocity[].convected : flow.workspace.convected
            momentum = intrinsic ? phase.two_velocity[].momentum : phase.momentum
            case = (; before, field = f, source, work = phase.advection, momentum, out, density = densities)
            for p in 1:(intrinsic ? 2 : 1)
                b = balances(case, 1, p)
                @test b.crossing > 0 && b.loss > 0
            end
        end
    end
end
end
