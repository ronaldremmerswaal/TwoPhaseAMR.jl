using Test, TwoPhaseAMR
using Random: MersenneTwister, rand
const CTU2TP = TwoPhaseAMR

# Phase polygon areas and centroids in cell-local coordinates (own shoelace).
function _ctu2_parts(field, ref)
    alpha = CTU2TP._get(field.conditional_fraction, ref)
    if !(0 < alpha < 1)
        return alpha > 0 ? ((1.0, (0.0, 0.0)), (0.0, (0.0, 0.0))) :
            ((0.0, (0.0, 0.0)), (1.0, (0.0, 0.0)))
    end
    nx, ny, d = CTU2TP._get(field.normal_x, ref), CTU2TP._get(field.normal_y, ref),
        CTU2TP._get(field.intercept, ref)
    square = ((0.5, 0.5), (-0.5, 0.5), (-0.5, -0.5), (0.5, -0.5))
    result = map((true, false)) do less
        out = NTuple{2, Float64}[]
        for k in eachindex(square)
            a, b = square[k], square[k == 4 ? 1 : k + 1]
            fa = nx * a[1] + ny * a[2] - d
            fb = nx * b[1] + ny * b[2] - d
            less || ((fa, fb) = (-fa, -fb))
            fa <= 0 && push!(out, a)
            fa * fb < 0 && push!(out, a .+ (fa / (fa - fb)) .* (b .- a))
        end
        area = 0.0
        moment = (0.0, 0.0)
        if length(out) >= 3
            origin = out[1]
            for k in 2:(length(out) - 1)
                p = out[k] .- origin
                q = out[k + 1] .- origin
                weight = (p[1] * q[2] - p[2] * q[1]) / 2
                area += weight
                moment = moment .+ weight .* (p .+ q) ./ 3
            end
        end
        area > 0 ? (area, origin .+ moment ./ area) : (0.0, (0.0, 0.0))
    end
    return result[1], result[2]
end

# Control-volume phase centroids in the face-centred coordinates of section 3.
function _ctu2_points(field, axis, h)
    out = NTuple{2, NTuple{3, Float64}}[]
    for face in field.mesh.faces
        face.axis == axis || continue
        a, b = _ctu2_parts(field, face.minus), _ctu2_parts(field, face.plus)
        push!(
            out, ntuple(2) do phase
                weight = a[phase][1] + b[phase][1]
                weight > 0 || return (0.0, face.center...)
                cx = (a[phase][1] * a[phase][2][1] + b[phase][1] * b[phase][2][1]) / weight
                cy = (a[phase][1] * a[phase][2][2] + b[phase][1] * b[phase][2][2]) / weight
                return (weight / 2, face.center[1] + h * cx, face.center[2] + h * cy)
            end
        )
    end
    return out
end

function _ctu2_surface_field(mesh, slope, offset, n)
    h = 1 / n
    level = (x, y) -> slope[2] * (y - 0.5) - slope[1] * (x - 0.5) - offset * h
    return InterfaceField(
            mesh, level; lipschitz = 1.5hypot(slope...),
            atol = 1.0e-9, maxdepth = 30
        ), h
end

function _ctu2_set_two_component!(q, f, L_l, L_g)
    axis = typeof(q).parameters[1]
    mesh = f.mesh
    h = first(mesh.blocks).spacing[1]
    points = _ctu2_points(f, axis, h)
    g2l, count = CTU2TP._component_face_indices(mesh, axis)
    l2g = zeros(Int, count)
    for (global_index, face) in pairs(mesh.faces)
        face.axis == axis && (l2g[g2l[global_index]] = global_index)
    end
    values_l = zeros(length(q.liquid.interior))
    values_g = zeros(length(q.gas.interior))
    for i in 1:count
        p = points[i]
        values_l[i] = p[1][1] > 1.0e-7 ? L_l(p[1][2], p[1][3]) : 0.0
        values_g[i] = p[2][1] > 1.0e-7 ? L_g(p[2][2], p[2][3]) : 0.0
    end
    CTU2TP._unpack_phase_faces!(q.liquid, values_l)
    CTU2TP._unpack_phase_faces!(q.gas, values_g)
    return nothing
end

@testset "CTU2 linear fields, swept fractions and bulk upstream faces" begin
    slopes = ((0, 1), (1, 2), (1, 1), (2, 1), (-3, 10))
    Ll(x, y) = 1 + 0.7x - 0.3y
    Lg(x, y) = -0.2 + 0.4x + 0.9y
    for scheme in (CTU(), CTU2())
        worst = 0.0
        selected_slopes = scheme isa CTU ? ((1, 1),) : slopes
        selected_orders = scheme isa CTU ? ((1, 2),) : ((1, 2), (2, 1))
        for slope in selected_slopes, order in selected_orders
            n = 16
            mesh = BlockTreeMesh(; block_size = (n, n), periodic = (true, true))
            interface, h = _ctu2_surface_field(mesh, slope, 0.3, n)
            u = (0.8, 0.45)
            velocity = FaceVelocity(mesh)
            for (k, face) in pairs(mesh.faces)
                velocity.interior[k] = u[face.axis]
            end
            work = WYAdvectionWorkspace(interface)
            fields = (PhaseFaceScalar{1}(interface), PhaseFaceScalar{2}(interface))
            for (axis, q) in pairs(fields)
                _ctu2_set_two_component!(q, interface, Ll, Lg)
            end
            dt = stable_timestep(velocity, work; cfl = 0.4)
            advect!(
                interface, velocity, dt, work; staggered_scalars = fields,
                sweep_order = order, phase_interface_scheme = scheme,
                scheme = LaxWendroff()
            )
            for (axis, q) in pairs(fields)
                points = _ctu2_points(interface, axis, h)
                for phase in 1:2
                    L = phase == 1 ? Ll : Lg
                    values = phase == 1 ? q.liquid.interior : q.gas.interior
                    for (i, p) in pairs(points)
                        frac, x, y = p[phase]
                        frac > 1.0e-7 || continue
                        all(z -> 0.3 < z < 0.7, (x, y)) || continue
                        worst = max(
                            worst, abs(
                                values[i] -
                                    L(x - dt * u[1], y - dt * u[2])
                            )
                        )
                    end
                end
            end
            # one velocity at density ratios 1 and 1000 (component x and y)
            for ratio in (1.0, 1000.0)
                g = InterfaceField(
                    interface.mesh,
                    (x, y) -> slope[2] * (y - 0.5) - slope[1] * (x - 0.5) - 0.3h;
                    lipschitz = 1.5hypot(slope...), atol = 1.0e-9, maxdepth = 30
                )
                w = WYAdvectionWorkspace(g)
                source, target = FaceVelocity(interface.mesh), FaceVelocity(interface.mesh)
                points = (_ctu2_points(g, 1, h), _ctu2_points(g, 2, h))
                counter = [0, 0]
                for (k, face) in pairs(g.mesh.faces)
                    counter[face.axis] += 1
                    p = points[face.axis][counter[face.axis]]
                    mass = (ratio * p[1][1] .* p[1][2:3] .+ p[2][1] .* p[2][2:3]) ./
                        (ratio * p[1][1] + p[2][1])
                    source.interior[k] = Ll(mass...)
                end
                dt1 = stable_timestep(velocity, w; cfl = 0.4)
                advect!(
                    g, velocity, dt1, w; momentum = target,
                    momentum_source = source, density = (ratio, 1.0),
                    momentum_workspace = MomentumAdvectionWorkspace(g),
                    sweep_order = order, phase_interface_scheme = scheme,
                    scheme = LaxWendroff()
                )
                points2 = (_ctu2_points(g, 1, h), _ctu2_points(g, 2, h))
                counter .= 0
                for (k, face) in pairs(g.mesh.faces)
                    counter[face.axis] += 1
                    p = points2[face.axis][counter[face.axis]]
                    mass = (ratio * p[1][1] .* p[1][2:3] .+ p[2][1] .* p[2][2:3]) ./
                        (ratio * p[1][1] + p[2][1])
                    all(z -> 0.3 < z < 0.7, face.center) || continue
                    worst = max(
                        worst, abs(
                            target.interior[k] -
                                Ll(mass[1] - dt1 * u[1], mass[2] - dt1 * u[2])
                        )
                    )
                end
            end
        end
        if scheme isa CTU2
            @test worst < 1.0e-10
        else
            @test worst > 1.0e-3
            @test worst < 1.0e-1
        end
    end
    # Three-point bulk schemes must use the CTU2 flux if their upstream sample is cut.
    for bulk in (Fromm(), MonotonizedCentral()), order in ((1, 2), (2, 1))
        n = 16
        mesh = BlockTreeMesh(; block_size = (n, n), periodic = (true, true))
        interface, h = _ctu2_surface_field(mesh, (1, 1), 0.3, n)
        u = (0.8, 0.45)
        velocity = FaceVelocity(mesh)
        for (k, face) in pairs(mesh.faces)
            velocity.interior[k] = u[face.axis]
        end
        work = WYAdvectionWorkspace(interface)
        fields = (PhaseFaceScalar{1}(interface), PhaseFaceScalar{2}(interface))
        for (axis, q) in pairs(fields)
            _ctu2_set_two_component!(q, interface, Ll, Lg)
        end
        dt = stable_timestep(velocity, work; cfl = 0.4)
        advect!(
            interface, velocity, dt, work; staggered_scalars = fields,
            sweep_order = order, phase_interface_scheme = CTU2(), scheme = bulk
        )
        worst = 0.0
        for (axis, q) in pairs(fields)
            points = _ctu2_points(interface, axis, h)
            for phase in 1:2
                L = phase == 1 ? Ll : Lg
                values = phase == 1 ? q.liquid.interior : q.gas.interior
                for (i, p) in pairs(points)
                    frac, x, y = p[phase]
                    frac > 1.0e-7 && all(z -> 0.3 < z < 0.7, (x, y)) || continue
                    worst = max(
                        worst, abs(
                            values[i] -
                                L(x - dt * u[1], y - dt * u[2])
                        )
                    )
                end
            end
        end
        @test worst < 1.0e-10
    end
end

@testset "CTU2 boundedness, tiny phase parts and density ratio 1000" begin
    rng = MersenneTwister(20261223)
    for sample in 1:10
        mesh = BlockTreeMesh(block_size = (8, 8), periodic = (true, true))
        f = InterfaceField(mesh; init = 0.5, fraction_floor = 1.0e-3)
        halo = mesh.halo
        raw = f.fraction.blocks[1]
        for j in 1:8, i in 1:8
            raw[i + halo, j + halo] = 0.05 + 0.9rand(rng)
        end
        reconstruct!(f)
        fields = (PhaseFaceScalar{1}(f), PhaseFaceScalar{2}(f))
        for q in fields
            n = length(q.liquid.interior)
            for i in 1:n
                q.liquid.interior[i] = 2rand(rng) - 1
                q.gas.interior[i] = 2rand(rng) - 1
            end
        end
        u = FaceVelocity(mesh)
        for i in eachindex(u.interior)
            u.interior[i] = 0.3 * (2rand(rng) - 1)
        end
        w = WYAdvectionWorkspace(f)
        dt = stable_timestep(u, w; cfl = 0.3)
        advect!(
            f, u, dt, w; staggered_scalars = fields,
            sweep_order = sample % 2 == 0 ? (1, 2) : (2, 1),
            phase_interface_scheme = CTU2()
        )
        for (axis, q) in pairs(fields)
            frac = CTU2TP._phase_face_average!(FaceField{axis}(mesh), f.conditional_fraction)
            for (values, liquid) in ((q.liquid.interior, true), (q.gas.interior, false))
                for i in eachindex(values)
                    frac_i = liquid ? frac.interior[i] : 1 - frac.interior[i]
                    frac_i > f.fraction_floor || continue
                    @test isfinite(values[i])
                    @test abs(values[i]) <= 6.0
                end
            end
        end
    end

    # A control volume whose phase content is tiny must not amplify its value.
    Ll(x, y) = 1.0 + 0.3x
    Lg(x, y) = 2.0 + 0.1y
    for target in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7)
        n = 8
        h = 1 / n
        delta = 4h * target
        mesh = BlockTreeMesh(block_size = (n, n), periodic = (true, true))
        f = InterfaceField(
            mesh, (x, y) -> x - (0.5 + delta);
            lipschitz = 1, fraction_floor = eps()
        )
        reconstruct!(f)
        q = PhaseFaceScalar{1}(f)
        points = _ctu2_points(f, 1, h)
        values_l = zeros(length(q.liquid.interior))
        values_g = zeros(length(q.gas.interior))
        for (i, p) in pairs(points)
            values_l[i] = Ll(p[1][2], p[1][3])
            values_g[i] = Lg(p[2][2], p[2][3])
        end
        CTU2TP._unpack_phase_faces!(q.liquid, values_l)
        CTU2TP._unpack_phase_faces!(q.gas, values_g)
        u = FaceVelocity(mesh)
        for (k, face) in pairs(mesh.faces)
            u.interior[k] = face.axis == 1 ? 0.3 : 0.0
        end
        w = WYAdvectionWorkspace(f)
        dt = 1.0e-7 * h / 0.3
        advect!(f, u, dt, w; staggered_scalars = (q,), phase_interface_scheme = CTU2())
        @test all(isfinite, q.liquid.interior)
        @test all(isfinite, q.gas.interior)
        positive = filter(>(0), q.fraction.interior)
        @test !isempty(positive)
        @test minimum(positive) <= 10 * target + 1.0e-12
        points2 = _ctu2_points(f, 1, h)
        for (i, p) in pairs(points2)
            for (phase, L, frac, values) in (
                    (1, Ll, p[1][1], q.liquid),
                    (2, Lg, p[2][1], q.gas),
                )
                frac > 1.0e-10 || continue
                x, y = p[phase][2], p[phase][3]
                0.2 < x < 0.8 && 0.3 < y < 0.7 || continue
                @test isapprox(values.interior[i], L(x - 0.3dt, y); atol = 1.0e-9)
            end
        end
    end

    # One-velocity momentum at density ratio 1000 stays bounded with random data.
    mesh = BlockTreeMesh(block_size = (8, 8), periodic = (true, true))
    f = InterfaceField(mesh; init = 0.5, fraction_floor = 1.0e-3)
    halo = mesh.halo
    raw = f.fraction.blocks[1]
    for j in 1:8, i in 1:8
        raw[i + halo, j + halo] = 0.1 + 0.8rand(rng)
    end
    reconstruct!(f)
    source = FaceVelocity(mesh)
    for i in eachindex(source.interior)
        source.interior[i] = 2rand(rng) - 1
    end
    carrier = FaceVelocity(mesh)
    for i in eachindex(carrier.interior)
        carrier.interior[i] = 0.25 * (2rand(rng) - 1)
    end
    destination = FaceVelocity(mesh)
    w = WYAdvectionWorkspace(f)
    dt = stable_timestep(carrier, w; cfl = 0.3)
    advect!(
        f, carrier, dt, w;
        momentum = destination, momentum_source = source,
        density = (1000.0, 1.0), momentum_workspace = MomentumAdvectionWorkspace(f),
        phase_interface_scheme = CTU2()
    )
    @test all(isfinite, destination.interior)
    @test maximum(abs, destination.interior) <= 6.0
end

# Momentum helpers for the conservation and constant-preservation test.
function _ctu2_vortex(mesh, psi)
    velocity = FaceVelocity(mesh)
    for (i, face) in pairs(mesh.faces)
        x, y = face.center
        h = face.area / 2
        velocity.interior[i] = face.axis == 1 ?
            (psi(x, y + h) - psi(x, y - h)) / face.area :
            -(psi(x + h, y) - psi(x - h, y)) / face.area
    end
    return velocity
end

function _ctu2_fraction(interface, axis)
    face = FaceField{axis}(interface.mesh)
    CTU2TP._phase_face_average!(face, interface.conditional_fraction, interface.geometry)
    return face
end


function _ctu2_amount(interface, component, velocity, density)
    axis = typeof(component).parameters[1]
    frac = _ctu2_fraction(interface, axis)
    values = FaceField{axis}(velocity)
    c = vcat(frac.interior, frac.boundary)
    u = vcat(values.interior, values.boundary)
    schedule = component.advection.schedule
    return sum(eachindex(u)) do i
        CTU2TP._phase_dual_volume(schedule, i) *
            (density[1] * c[i] + density[2] * (1 - c[i])) * u[i]
    end
end

function _ctu2_phase_amount(interface, component, velocity, liquid::Bool)
    axis = typeof(component).parameters[1]
    frac = _ctu2_fraction(interface, axis)
    values = FaceField{axis}(velocity)
    c = vcat(frac.interior, frac.boundary)
    u = vcat(values.interior, values.boundary)
    schedule = component isa PhaseFaceScalar ?
        component.workspace.schedule : component.advection.schedule
    return sum(eachindex(u)) do i
        weight = liquid ? c[i] : 1 - c[i]
        iszero(weight) ? zero(eltype(u)) :
            CTU2TP._phase_dual_volume(schedule, i) * weight * u[i]
    end
end

@testset "CTU2 constants and momentum conservation on four meshes" begin
    fixtures = [
        begin
            mesh = BlockTreeMesh(block_size = (6, 6), periodic = (true, true))
            interface = InterfaceField(mesh, (x, y) -> x - 0.42; lipschitz = 1)
            vort = (x, y) -> sinpi(x)^2 * sinpi(y)^2 / pi
            (mesh, interface, _ctu2_vortex(mesh, vort))
        end,
        begin
            mesh = BlockTreeMesh(
                block_size = (4, 4), max_level = 2,
                periodic = (true, true),
                refine = (key, origin, extent) -> key.level == 0 ||
                    (key.level == 1 && key.i == 0 && key.j == 0)
            )
            interface = InterfaceField(mesh, (x, y) -> x - 0.42; lipschitz = 1)
            vort = (x, y) -> sinpi(x)^2 * sinpi(y)^2 / pi
            (mesh, interface, _ctu2_vortex(mesh, vort))
        end,
        begin
            mesh = BlockTreeMesh(block_size = (6, 6), periodic = (false, false))
            interface = InterfaceField(mesh, (x, y) -> x - 0.42; lipschitz = 1)
            vort = (x, y) -> sinpi(x)^2 * sinpi(y)^2 / pi
            (mesh, interface, _ctu2_vortex(mesh, vort))
        end,
        begin
            mesh = BlockTreeMesh(block_size = (6, 6), periodic = (true, true))
            wall = (x, y) -> hypot(x - 0.5, y - 0.5) - 0.18
            geometry = GeometryField(mesh, wall; lipschitz = 1)
            interface = InterfaceField(
                mesh,
                (x, y) -> hypot(x - 0.28, y - 0.5) - 0.1;
                geometry, lipschitz = 1, atol = 1.0e-7, maxdepth = 24
            )
            vort = (x, y) -> max(wall(x, y), 0.0) *
                sinpi(x)^2 * sinpi(y)^2 / pi
            (mesh, interface, _ctu2_vortex(mesh, vort))
        end,
    ]
    for (mesh, base_interface, carrier) in fixtures
        density = (1000.0, 1.0)
        dt = stable_timestep(carrier, WYAdvectionWorkspace(base_interface); cfl = 0.2)
        field = copy(base_interface)
        work = WYAdvectionWorkspace(field)
        momentum = MomentumAdvectionWorkspace(field)
        constant = FaceVelocity(mesh, (x, y, t, axis) -> axis == 1 ? 0.7 : -0.4)
        before = (
            _ctu2_amount(field, momentum.x, constant, density),
            _ctu2_amount(field, momentum.y, constant, density),
        )
        destination = FaceVelocity(mesh)
        advect!(
            field, carrier, dt, work; momentum = destination,
            momentum_source = constant, density = density,
            momentum_workspace = momentum, phase_interface_scheme = CTU2()
        )
        after = (
            _ctu2_amount(field, momentum.x, destination, density),
            _ctu2_amount(field, momentum.y, destination, density),
        )
        @test all(isfinite, destination.interior)
        @test maximum(abs, destination.interior .- constant.interior) <= 1.0e-12
        @test maximum(abs, destination.boundary .- constant.boundary) <= 1.0e-12
        @test all(abs(a - b) <= 1.0e-10 * max(abs(a), 1) for (a, b) in zip(before, after))

        field2 = copy(base_interface)
        carrier2 = (carrier, carrier)
        work2 = WYAdvectionWorkspace(field2, carrier2)
        momentum2 = MomentumAdvectionWorkspace(field2, carrier2)
        dt2 = min(dt, stable_timestep(carrier2, work2; cfl = 0.2))
        const_l = FaceVelocity(mesh, (x, y, t, axis) -> axis == 1 ? 0.7 : -0.4)
        const_g = FaceVelocity(mesh, (x, y, t, axis) -> axis == 1 ? 0.2 : 0.5)
        before2 = ntuple(4) do k
            phase, axis = (k - 1) ÷ 2 + 1, (k - 1) % 2 + 1
            comp = axis == 1 ? momentum2.x : momentum2.y
            source = phase == 1 ? const_l : const_g
            _ctu2_phase_amount(field2, comp, source, phase == 1)
        end
        destination2 = (FaceVelocity(mesh), FaceVelocity(mesh))
        advect!(
            field2, carrier2, dt2, work2; momentum = destination2,
            momentum_source = (const_l, const_g), density = density,
            momentum_workspace = momentum2, phase_interface_scheme = CTU2()
        )
        after2 = ntuple(4) do k
            phase, axis = (k - 1) ÷ 2 + 1, (k - 1) % 2 + 1
            comp = axis == 1 ? momentum2.x : momentum2.y
            _ctu2_phase_amount(field2, comp, destination2[phase], phase == 1)
        end
        @test all(abs(a - b) <= 1.0e-10 * max(abs(a), 1) for (a, b) in zip(before2, after2))
        fracs = (_ctu2_fraction(field2, 1).interior, _ctu2_fraction(field2, 2).interior)
        local_index = [0, 0]
        for (gi, face) in pairs(mesh.faces)
            local_index[face.axis] += 1
            frac = fracs[face.axis][local_index[face.axis]]
            for (phase, constant_phase) in ((1, const_l), (2, const_g))
                active = phase == 1 ? frac > field2.fraction_floor :
                    frac < 1 - field2.fraction_floor
                active && @test isfinite(destination2[phase].interior[gi])
                active && @test abs(
                    destination2[phase].interior[gi] -
                        constant_phase.interior[gi]
                ) <= 1.0e-11
            end
        end
    end
end

function _ctu2_vortex_model(mesh, time, sign)
    psi(x, y) = sign * sinpi(x)^2 * sinpi(y)^2 / pi
    return _ctu2_vortex(mesh, psi)
end

function _ctu2_conv_one(N, ::Type{S}) where {S}
    mesh = BlockTreeMesh(block_size = (N, N))
    f = InterfaceField(mesh, (x, y) -> hypot(x - 0.5, y - 0.5) - 0.25; lipschitz = 1)
    reconstruct!(f)
    frac1 = _ctu2_fraction(f, 1).interior
    frac2 = _ctu2_fraction(f, 2).interior
    u = _ctu2_vortex_model(mesh, 0.0, 1.0)
    ub = _ctu2_vortex_model(mesh, 0.0, -1.0)
    src = FaceVelocity(
        mesh, (x, y, t, a) -> a == 1 ?
            1.0 + 0.2sinpi(2x) * cospi(2y) : 0.3sinpi(2x) * cospi(2y)
    )
    init = copy(src)
    dest = FaceVelocity(mesh)
    w = WYAdvectionWorkspace(f)
    mw = MomentumAdvectionWorkspace(f)
    dt = min(0.05, 0.5stable_timestep(u, w; cfl = 0.3))
    nsteps = max(1, ceil(Int, 0.05 / dt))
    dt = 0.05 / nsteps
    for _ in 1:nsteps
        advect!(
            f, u, dt, w; momentum = dest, density = (1.0, 1.0),
            momentum_source = src, momentum_workspace = mw,
            sweep_order = (1, 2), phase_interface_scheme = S()
        )
        copyto!(src.interior, dest.interior)
        copyto!(src.boundary, dest.boundary)
    end
    for _ in 1:nsteps
        advect!(
            f, ub, dt, w; momentum = dest, density = (1.0, 1.0),
            momentum_source = src, momentum_workspace = mw,
            sweep_order = (2, 1), phase_interface_scheme = S()
        )
        copyto!(src.interior, dest.interior)
        copyto!(src.boundary, dest.boundary)
    end
    v1 = FaceField{1}(dest).interior
    v2 = FaceField{2}(dest).interior
    i1 = FaceField{1}(init).interior
    i2 = FaceField{2}(init).interior
    total = 0.0
    weight = 0.0
    for (vals, ivs, a) in ((v1, i1, frac1), (v2, i2, frac2))
        for j in eachindex(a)
            1.0e-3 < a[j] < 1 - 1.0e-3 || continue
            total += a[j] * abs(vals[j] - ivs[j])
            weight += a[j]
        end
    end
    return total / weight
end

function _ctu2_conv_two(N, ::Type{S}) where {S}
    mesh = BlockTreeMesh(block_size = (N, N))
    f = InterfaceField(mesh, (x, y) -> hypot(x - 0.5, y - 0.5) - 0.25; lipschitz = 1)
    reconstruct!(f)
    a0 = (_ctu2_fraction(f, 1).interior, _ctu2_fraction(f, 2).interior)
    u = _ctu2_vortex_model(mesh, 0.0, 1.0)
    ub = _ctu2_vortex_model(mesh, 0.0, -1.0)
    carrier = (u, u)
    carrier_b = (ub, ub)
    src_l = FaceVelocity(
        mesh, (x, y, t, a) -> a == 1 ?
            1.0 + 0.2sinpi(2x) * cospi(2y) : 0.3sinpi(2x) * cospi(2y)
    )
    src_g = FaceVelocity(
        mesh, (x, y, t, a) -> a == 1 ?
            -0.5 + 0.1cospi(2x) * sinpi(2y) : -0.2cospi(2x) * sinpi(2y)
    )
    src = (src_l, src_g)
    init = (copy(src_l), copy(src_g))
    dest = (FaceVelocity(mesh), FaceVelocity(mesh))
    w = WYAdvectionWorkspace(f, carrier)
    mw = MomentumAdvectionWorkspace(f, carrier)
    dt = min(0.02, 0.5stable_timestep(carrier, w; cfl = 0.3))
    nsteps = max(1, ceil(Int, 0.02 / dt))
    dt = 0.02 / nsteps
    for _ in 1:nsteps
        advect!(
            f, carrier, dt, w; momentum = dest, density = (1.0, 1.0),
            momentum_source = src, momentum_workspace = mw,
            sweep_order = (1, 2), phase_interface_scheme = S()
        )
        for ph in 1:2
            copyto!(src[ph].interior, dest[ph].interior)
            copyto!(src[ph].boundary, dest[ph].boundary)
        end
    end
    for _ in 1:nsteps
        advect!(
            f, carrier_b, dt, w; momentum = dest, density = (1.0, 1.0),
            momentum_source = src, momentum_workspace = mw,
            sweep_order = (2, 1), phase_interface_scheme = S()
        )
        for ph in 1:2
            copyto!(src[ph].interior, dest[ph].interior)
            copyto!(src[ph].boundary, dest[ph].boundary)
        end
    end
    total = 0.0
    weight = 0.0
    for ph in 1:2, axis in (1, 2)
        vals = axis == 1 ? FaceField{1}(dest[ph]).interior : FaceField{2}(dest[ph]).interior
        ivs = axis == 1 ? FaceField{1}(init[ph]).interior : FaceField{2}(init[ph]).interior
        frac = ph == 1 ? a0[axis] : 1 .- a0[axis]
        for j in eachindex(frac)
            frac[j] > 1.0e-3 && isfinite(vals[j]) && isfinite(ivs[j]) || continue
            total += frac[j] * abs(vals[j] - ivs[j])
            weight += frac[j]
        end
    end
    return total / weight
end

@testset "CTU2 convergence on the reversing vortex" begin
    one_ctu2 = log2(_ctu2_conv_one(8, CTU2) / _ctu2_conv_one(16, CTU2))
    two_ctu2 = log2(_ctu2_conv_two(8, CTU2) / _ctu2_conv_two(16, CTU2))
    two_ctu = log2(_ctu2_conv_two(8, CTU) / _ctu2_conv_two(16, CTU))
    @test one_ctu2 >= 1.7
    @test two_ctu2 >= 1.7
    @test 0.5 <= two_ctu <= 1.5
end

@testset "CTU2 short adaptive simulations for both models" begin
    for model in (:one, :two)
        mesh = BlockTreeMesh(
            block_size = (4, 4), max_level = 2,
            periodic = (false, false),
            refine = (key, origin, extent) -> key.level == 0,
            adaptation = MeshAdaptationOptions(update_interval = 1)
        )
        interface = InterfaceField(
            mesh,
            (x, y) -> hypot(x - 0.5, y - 0.55) - 0.18; lipschitz = 1
        )
        indicator = InterfaceRefinementIndicator(interface; level = 2, buffer_cells = 0)
        numerics = NavierStokesOptions(
            advection = AdvectionOptions(;
                phase_interface_scheme = CTU2()
            )
        )
        physics = TwoPhase(
            interface; density = (1000.0, 1.0),
            dynamic_viscosity = (0.0, 0.0)
        )
        flow = if model === :one
            FlowSimulation(
                mesh, physics;
                velocity = (x, y, t, a) -> a == 1 ? 0.02sinpi(x) : 0.0,
                boundary = FreeSlip(), numerics, dt = 1.0e-4,
                adaptivity = Adaptivity(criteria = (indicator,))
            )
        else
            FlowSimulation(
                mesh, physics;
                velocity_model = TwoVelocityModel(
                    pressure_projection = CMDGFMProjection()
                ),
                velocity = (
                    (x, y, t, a) -> a == 1 ? 0.02sinpi(x) : 0.0,
                    (x, y, t, a) -> a == 1 ? -0.01sinpi(x) : 0.0,
                ),
                boundary = FreeSlip(), numerics, dt = 1.0e-4,
                adaptivity = Adaptivity(criteria = (indicator,))
            )
        end
        result = simulate!(
            flow, 2.0e-4; dt = 1.0e-4, tolerance = 1.0e-8,
            max_cycles = 400
        )
        @test result.steps == 2
        @test result.mesh_updates >= 1
        velocity = flow.velocity
        if velocity isa Tuple
            for component in velocity
                @test all(x -> isnan(x) || isfinite(x), component.interior)
            end
        else
            @test all(isfinite, velocity.interior)
        end
    end
end
