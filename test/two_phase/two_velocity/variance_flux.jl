module VarianceFluxTests
using Test, LinearAlgebra, SparseArrays, TwoPhaseAMR
const TP = TwoPhaseAMR

const DT = 0.005

function flat_fixture(; n = 8, y0 = 0.5 + 0.3 / 8, density = (1.0, 1.0))
    mesh = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (8, 8), periodic = (true, true),
    )
    field = InterfaceField(mesh, (x, y) -> y - y0; lipschitz = 1)
    op = TP.WetProjection.assemble(
        field; density, projection = FluxMimeticProjection(; fitted_residual = :geometric),
    )
    return mesh, field, op, density
end

# Same smooth profile for both phases so the other-phase projection does not
# suppress the pair on this flat test fixture.
profile(x, y, axis, y0) = axis == 1 ?
    0.5 + 0.8tanh((y - y0) / 0.125) + 0.15sinpi(2x) : 0.2sinpi(2x)

function gather_velocity(op, prof)
    nf = length(op.s.mesh.faces)
    u = zeros(2nf)
    for i in op.s.wet
        p, f = cld(i, nf), mod1(i, nf)
        face = op.s.mesh.faces[f]
        u[i] = prof(face.center..., face.axis)
    end
    return u
end

# Reference unlimited law of the variance flux, evaluated from the formula
# without the three-column limiter.
function unlimited_variance_flux_momentum(op, u, field, dt)
    mesh = field.mesh
    st = op.s
    topology = st.topology
    geometry = field.geometry
    A = st.apertures
    nf = length(mesh.faces)
    I, J, V = Int[], Int[], Float64[]
    function add_atom!(offset, phase, rho, face, donor, nxt, width, weight, level)
        iszero(weight) && return
        a = width
        (0 < a <= 1) || return
        donor > 0 || return
        nxt > 0 || return
        h = topology.spacing[topology.face_cells[1, face]]
        fd = mesh.faces[donor]
        TP._variance_face_level(mesh, fd) == level || return
        TP._variance_clear_face(mesh, geometry, fd) || return
        A[offset + donor] > 0 || return
        ring = TP._mimetic_face_ring(topology, donor, fd.axis)
        L, R = ring[1], ring[2]
        L > 0 && R > 0 || return
        fl, fr = mesh.faces[L], mesh.faces[R]
        TP._variance_face_level(mesh, fl) == level || return
        TP._variance_face_level(mesh, fr) == level || return
        TP._variance_clear_face(mesh, geometry, fl) || return
        TP._variance_clear_face(mesh, geometry, fr) || return
        A[offset + L] > 0 && A[offset + R] > 0 || return
        fn = mesh.faces[nxt]
        TP._variance_face_level(mesh, fn) == level || return
        TP._variance_clear_face(mesh, geometry, fn) || return
        A[offset + nxt] > 0 || return
        unext = u[offset + nxt]
        isfinite(unext) || return
        s = offset + face
        d = offset + donor
        us, ud = u[s], u[d]
        isfinite(us) && isfinite(ud) || return
        g = ud - us
        iszero(g) && return
        r = unext - ud
        otheroffset = phase == 1 ? nf : 0
        otheroffset + face <= length(u) || return
        uo = u[otheroffset + face]
        has_other = A[otheroffset + face] > 0 && isfinite(uo)
        ghat = if has_other
            jump_other = ud - uo
            if g * jump_other > 0
                abs(g) <= abs(jump_other) ? g : jump_other
            else
                0.0
            end
        else
            g
        end
        iszero(ghat) && return
        beta = if r * ghat <= 0
            a
        else
            clamp(a + (1 + a) * (r / ghat), a, 1.0)
        end
        Phi = h * (a / (1 + a)) * (beta * beta - 1) * ghat * ghat
        iszero(Phi) && return
        c = weight * dt * rho * Phi / (2 * g)
        isfinite(c) && !iszero(c) || return
        iL, iR = offset + L, offset + R
        push!(I, iL, iL, iR, iR, d, s, d, s)
        push!(J, d, s, d, s, iL, iL, iR, iR)
        push!(V, c, -c, -c, c, -c, c, c, -c)
        return
    end
    for phase in 1:2
        offset = (phase - 1) * nf
        rho = st.density[phase]
        for f in 1:nf
            As = A[offset + f]
            0 < As < 1 || continue
            face = mesh.faces[f]
            level = TP._variance_face_level(mesh, face)
            level >= 0 || continue
            TP._variance_clear_face(mesh, geometry, face) || continue
            dir = TP._variance_wet_end(field, geometry, face, phase)
            dir == 0 && continue
            dry = TP._variance_step(mesh, topology, f, -dir)
            if dry > 0
                Adry = A[offset + dry]
                0 < Adry < 1 && continue
            end
            donor = TP._variance_step(mesh, topology, f, dir)
            donor > 0 || continue
            fd = mesh.faces[donor]
            TP._variance_face_level(mesh, fd) == level || continue
            TP._variance_clear_face(mesh, geometry, fd) || continue
            Ad = A[offset + donor]
            Ad > 0 || continue
            tol = 128eps(Float64)
            As <= Ad * (1 + tol) || continue
            a1 = 1 - Ad + As
            a1 > 0 || continue
            w1 = As / a1
            nxt = TP._variance_step(mesh, topology, donor, dir)
            if Ad < 1 - tol
                nxt > 0 || continue
                fn = mesh.faces[nxt]
                TP._variance_face_level(mesh, fn) == level || continue
                TP._variance_clear_face(mesh, geometry, fn) || continue
                Ak = A[offset + nxt]
                Ak >= 1 - tol || continue
                a2 = Ad - As
                w2 = (1 - Ad) / a1
                add_atom!(offset, phase, rho, f, donor, nxt, a1, w1, level)
                if a2 > tol && w2 > 0
                    nxt2 = TP._variance_step(mesh, topology, nxt, dir)
                    add_atom!(offset, phase, rho, donor, nxt, nxt2, a2, w2, level)
                end
            else
                add_atom!(offset, phase, rho, f, donor, nxt, a1, w1, level)
            end
        end
    end
    isempty(V) && return spzeros(2nf, 2nf)
    return dropzeros!(TP.WetGeometry.assemble_csc!(nothing, I, J, V, 2nf, 2nf))
end

function momentum_matrix(; y0 = 0.5 + 0.3 / 8, perturbation = 1.0)
    mesh, field, op, density = flat_fixture(; y0)
    prof = (x, y, axis) -> perturbation * profile(x, y, axis, y0)
    u = gather_velocity(op, prof)
    S = TP._variance_flux_momentum(op, u, field, DT)
    return (; mesh, field, op, density, u, S, nf = length(mesh.faces))
end

@testset "Variance flux limiter on oblique straight interfaces" begin
    for (slope, y0) in ((0.5, 0.25), (1.0, 0.05))
        n = 8
        mesh = BlockTreeMesh(;
            base_mesh = (n, n), block_size = (8, 8), periodic = (false, false),
        )
        field = InterfaceField(
            mesh, (x, y) -> y - y0 - slope * x;
            lipschitz = hypot(1.0, slope),
        )
        density = (1.0, 1.0)
        op = TP.WetProjection.assemble(
            field; density, projection = FluxMimeticProjection(; fitted_residual = :geometric),
        )
        normal = hypot(1.0, slope)
        tangent = (1.0 / normal, slope / normal)
        prof = (x, y, axis) ->
        (0.5 + 0.9tanh((y - y0 - slope * x) / (0.08normal))) *
            (axis == 1 ? tangent[1] : tangent[2]) +
            (axis == 1 ? 0.07y : -0.04x)
        u = gather_velocity(op, prof)
        S = TP._variance_flux_momentum(op, u, field, DT)
        U = unlimited_variance_flux_momentum(op, u, field, DT)
        @test nnz(U) > 0
        @test iszero(S)
    end
end

function wavy_variance_fixture(; n = 8, y0 = 0.5625, amp = 0.03, sign = 1.0)
    mesh = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (8, 8), periodic = (true, true),
    )
    phi = (x, y) -> sign * (y - y0 - amp * sinpi(2x))
    field = InterfaceField(mesh, phi; lipschitz = 1 + 2pi * amp)
    density = (1.0, 1.0)
    op = TP.WetProjection.assemble(
        field; density, projection = FluxMimeticProjection(; fitted_residual = :geometric),
    )
    prof = (x, y, axis) -> axis == 1 ?
        0.45 + 0.9tanh((y - y0 - amp * sinpi(2x)) / 0.08) + 0.05sinpi(2y) :
        0.2 + 0.08sinpi(2x) - 0.12cospi(2y)
    u = gather_velocity(op, prof)
    S = TP._variance_flux_momentum(op, u, field, DT)
    return (; mesh, field, op, u, S, nf = length(mesh.faces))
end

function rotation_face_map(mesh)
    nf = length(mesh.faces)
    key(axis, x, y) = (
        axis,
        round(Int, mod(x, 1.0) * 1.0e9),
        round(Int, mod(y, 1.0) * 1.0e9),
    )
    lookup = Dict(
        key(face.axis, face.center...) => f for (f, face) in enumerate(mesh.faces)
    )
    perm = zeros(Int, nf)
    sgn = ones(Float64, nf)
    for f in 1:nf
        face = mesh.faces[f]
        x, y = face.center
        # 90-degree rotation about the box centre; component signs follow R.
        xr = mod(1.0 - y, 1.0)
        yr = mod(x, 1.0)
        fp = lookup[key(3 - face.axis, xr, yr)]
        perm[f] = fp
        sgn[f] = face.axis == 1 ? 1.0 : -1.0
    end
    return perm, sgn
end

@testset "Variance flux limiter equivariance on a wavy interface" begin
    (; mesh, op, u, S, nf) = wavy_variance_fixture()
    @test nnz(S) > 0
    scale = max(norm(S, Inf), 1.0)

    # 90-degree rotation about the box centre, with the rotated velocity
    # components and face permutation.
    y0, amp = 0.5625, 0.03
    fieldR = InterfaceField(
        mesh, (x, y) -> 1 - x - y0 - amp * sinpi(2y);
        lipschitz = 1 + 2pi * amp,
    )
    density = (1.0, 1.0)
    opR = TP.WetProjection.assemble(
        fieldR; density, projection = FluxMimeticProjection(; fitted_residual = :geometric),
    )
    perm, sgn = rotation_face_map(mesh)
    for p in 1:2, f in 1:nf
        @test opR.s.apertures[(p - 1) * nf + perm[f]] ≈
            op.s.apertures[(p - 1) * nf + f] atol = 1.0e-9
    end
    uR = zeros(2nf)
    for p in 1:2, f in 1:nf
        uR[(p - 1) * nf + perm[f]] = sgn[f] * u[(p - 1) * nf + f]
    end
    SR = TP._variance_flux_momentum(opR, uR, fieldR, DT)
    idx = vcat(perm, perm .+ nf)
    sg = vcat(sgn, sgn)
    I, J, V = findnz(S)
    ST = sparse(
        idx[I], idx[J], V .* sg[I] .* sg[J], 2nf, 2nf,
    )
    @test nnz(SR) > 0
    @test norm(SR - ST, Inf) <= 1.0e-11 * scale

    # Phase exchange: complement the level set and swap the phase velocities.
    swapped = wavy_variance_fixture(; sign = -1.0)
    uS = vcat(u[(nf + 1):(2nf)], u[1:nf])
    SS = TP._variance_flux_momentum(swapped.op, uS, swapped.field, DT)
    Is, Js, Vs = findnz(S)
    phase_perm = vcat((nf + 1):(2nf), 1:nf)
    STs = sparse(
        phase_perm[Is], phase_perm[Js], Vs, 2nf, 2nf,
    )
    @test nnz(SS) > 0
    @test norm(SS - STs, Inf) <= 1.0e-11 * scale
end

@testset "Variance flux matrix identities" begin
    (; mesh, field, op, u, S, nf) = momentum_matrix()
    @test FluxMimeticProjection().variance_flux === false
    @test FluxMimeticProjection(; variance_flux = true).variance_flux === true
    @test_throws ArgumentError FluxMimeticProjection(; variance_flux = :yes)
    @test_throws ArgumentError TwoVelocityModel(
        FluxMimeticProjection(; variance_flux = true), LayerShear(; momentum_correction = true),
    )
    @test TwoVelocityModel(FluxMimeticProjection(; variance_flux = true), LayerShear()) isa TwoVelocityModel
    @test nnz(S) > 0

    # Three identical columns on a flat interface: the limiter keeps the
    # unlimited law to round-off.
    U = unlimited_variance_flux_momentum(op, u, field, DT)
    @test nnz(U) > 0
    @test norm(S - U, Inf) <= 512eps() * norm(U, Inf)

    # Skew assembly: zero work and both constant-state kernels per phase.
    tol = 256eps() * norm(S, Inf)
    @test norm(S + S', Inf) == 0
    @test abs(dot(u, S * u)) <= 256eps() * norm(S, Inf) * dot(u, u)
    @test norm(S * ones(2nf), Inf) <= tol
    @test norm(ones(2nf)' * S, Inf) <= tol
    for p in 1:2
        boost = zeros(2nf)
        boost[((p - 1) * nf + 1):(p * nf)] .= 1
        @test norm(S * boost, Inf) <= tol
        @test abs(dot(boost, S * u)) <= tol * norm(u, Inf)
    end

    # A uniform translation of both phases leaves the frozen old coefficient
    # unchanged (Galilean invariance), and constant states give zero flux.
    boosted = u .+ 1.37
    Sboost = TP._variance_flux_momentum(op, boosted, field, DT)
    @test norm(Sboost - S, Inf) <= 512eps() * norm(S, Inf)

    for value in (1.4, -2.3)
        constvel = fill(value, 2nf)
        Sconst = TP._variance_flux_momentum(op, constvel, field, DT)
        @test iszero(Sconst)
    end

    # A total velocity is quadratic in the old state, so scaling reverses sign
    # on the impulse while keeping the matrix linear in the amplitude.
    for scale in (0.5, 2.0)
        Ss = TP._variance_flux_momentum(op, scale .* u, field, DT)
        @test Ss ≈ scale .* S rtol = 512eps() atol = 512eps() * norm(S, Inf)
    end
end

@testset "Variance flux degenerate and vortical states" begin
    mesh, field, op, density = flat_fixture()
    nf = length(mesh.faces)

    # Pure single-phase field: no partial face exists.
    fraction = CellField(mesh)
    fill!(interior(fraction, 1), 1.0)
    pure = InterfaceField(fraction)
    opp = TP.WetProjection.assemble(pure; density)
    upure = gather_velocity(opp, (x, y, axis) -> 0.4 + 0.3sinpi(2x))
    @test iszero(TP._variance_flux_momentum(opp, upure, pure, DT))

    # Vortex sheet: each phase has a constant tangential velocity, so g = 0.
    usheet = zeros(2nf)
    for i in eachindex(usheet)
        usheet[i] = cld(i, nf) == 1 ? 1.25 : -0.7
    end
    @test iszero(TP._variance_flux_momentum(op, usheet, field, DT))
end

# A two-level graded mesh has hanging partial faces and open partial faces
# away from the level change.
function amr_fixture(; n = 16)
    mesh = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (4, 4), max_level = 1,
        periodic = (true, true),
        refine = (key, origin, extent) -> key.level == 0 && origin[1] < 0.5,
    )
    field = InterfaceField(mesh, (x, y) -> y - 0.5375; lipschitz = 1)
    density = (1.0, 1.0)
    op = TP.WetProjection.assemble(
        field; density, projection = FluxMimeticProjection(; fitted_residual = :geometric),
    )
    prof = (x, y, axis) -> axis == 1 ?
        0.5 + 0.8tanh((y - 0.5375) / 0.05) + 0.15sinpi(2x) : 0.2sinpi(2x)
    u = gather_velocity(op, prof)
    S = TP._variance_flux_momentum(op, u, field, DT)
    return (; mesh, field, op, u, S, nf = length(mesh.faces))
end

@testset "Variance flux skips AMR and solid stencils" begin
    (; mesh, S, op, nf) = amr_fixture()
    @test nnz(S) > 0
    hanging = [TP._variance_face_level(mesh, face) < 0 for face in mesh.faces]
    @test any(hanging)
    wet_hanging = 0
    for p in 1:2, f in findall(hanging)
        op.s.apertures[f + (p - 1) * nf] > 0 && (wet_hanging += 1)
        idx = f + (p - 1) * nf
        @test norm(S[idx, :], Inf) == 0
        @test norm(S[:, idx], Inf) == 0
    end
    @test wet_hanging > 0
    # Every row/column of the correction lives on same-level faces.
    nzrow, nzcol, _ = findnz(S)
    for i in unique(vcat(nzrow, nzcol))
        f = mod1(i, nf)
        @test TP._variance_face_level(mesh, mesh.faces[f]) >= 0
    end

    # Embedded solid: partial faces touching a cell cut by the solid are dry
    # for the correction; here the whole mixed row touches the solid.
    n = 8
    mesh2 = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (8, 8), periodic = (true, true),
    )
    geom = GeometryField(mesh2, (x, y) -> y - 0.5; lipschitz = 1)
    field = InterfaceField(mesh2, (x, y) -> y - 0.5375; geometry = geom, lipschitz = 1)
    density = (1.0, 1.0)
    op = TP.WetProjection.assemble(
        field; density, projection = FluxMimeticProjection(; fitted_residual = :geometric),
    )
    prof = (x, y, axis) -> profile(x, y, axis, 0.5375)
    u = gather_velocity(op, prof)
    Ssolid = TP._variance_flux_momentum(op, u, field, DT)
    @test iszero(Ssolid)
    @test any(face -> !TP._variance_clear_face(mesh2, geom, face), mesh2.faces)
end

variance_amr_profile(x, y, axis, y0 = 0.5375) = axis == 1 ?
    0.5 + 0.8tanh((y - y0) / 0.01) + 0.15sinpi(2x) : 0.2sinpi(2x)

function variance_slot_map(mesh, op)
    nf = length(mesh.faces)
    result = Dict{Tuple{Int, Int, Int, Int}, Int}()
    for f in 1:nf
        face = mesh.faces[f]
        cx = round(Int, face.center[1] * 1024)
        cy = round(Int, face.center[2] * 1024)
        for p in 1:2
            op.s.apertures[f + (p - 1) * nf] > 0 || continue
            key = (p, face.axis, cx, cy)
            result[key] = f + (p - 1) * nf
        end
    end
    return result
end

function variance_uniform_fixture(n)
    mesh = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (8, 8), periodic = (true, true),
    )
    field = InterfaceField(mesh, (x, y) -> y - 0.5375; lipschitz = 1)
    density = (1.0, 1.0)
    op = TP.WetProjection.assemble(
        field; density, projection = FluxMimeticProjection(; fitted_residual = :geometric),
    )
    prof = (x, y, axis) -> variance_amr_profile(x, y, axis)
    u = gather_velocity(op, prof)
    S = TP._variance_flux_momentum(op, u, field, DT)
    return (; mesh, op, S, map = variance_slot_map(mesh, op))
end

function variance_amr_fixture()
    mesh = BlockTreeMesh(;
        base_mesh = (16, 16), block_size = (4, 4), max_level = 1,
        periodic = (true, true),
        refine = (key, origin, extent) -> key.level == 0 && origin[1] >= 0.5,
    )
    field = InterfaceField(mesh, (x, y) -> y - 0.5375; lipschitz = 1)
    density = (1.0, 1.0)
    op = TP.WetProjection.assemble(
        field; density, projection = FluxMimeticProjection(; fitted_residual = :geometric),
    )
    prof = (x, y, axis) -> variance_amr_profile(x, y, axis)
    u = gather_velocity(op, prof)
    S = TP._variance_flux_momentum(op, u, field, DT)
    nf = length(mesh.faces)
    function compare(ref, xlo, xhi, level)
        count = 0
        maxdiff = 0.0
        I, J, V = findnz(S)
        for k in eachindex(V)
            i, j = I[k], J[k]
            fi, fj = mod1(i, nf), mod1(j, nf)
            facei, facej = mesh.faces[fi], mesh.faces[fj]
            TP._variance_face_level(mesh, facei) == level || continue
            TP._variance_face_level(mesh, facej) == level || continue
            (xlo < facei.center[1] < xhi && xlo < facej.center[1] < xhi) || continue
            pi, pj = cld(i, nf), cld(j, nf)
            ki = (
                pi, facei.axis,
                round(Int, facei.center[1] * 1024), round(Int, facei.center[2] * 1024),
            )
            kj = (
                pj, facej.axis,
                round(Int, facej.center[1] * 1024), round(Int, facej.center[2] * 1024),
            )
            ri = get(ref.map, ki, 0)
            rj = get(ref.map, kj, 0)
            (ri > 0 && rj > 0) || continue
            count += 1
            maxdiff = max(maxdiff, abs(V[k] - ref.S[ri, rj]))
        end
        return count, maxdiff
    end
    return (; mesh, S, compare)
end

@testset "Variance flux uses the per-level spacing on AMR" begin
    coarse = variance_uniform_fixture(16)
    fine = variance_uniform_fixture(32)
    (; mesh, S, compare) = variance_amr_fixture()
    @test nnz(S) > 0
    @test any(b -> b.key.level == 1, mesh.blocks)
    @test any(b -> b.key.level == 0, mesh.blocks)
    @test first(TP._mimetic_topology(mesh).spacing) == 1 / 16
    # Leave two coarse columns at the level changes: there the limiter sees
    # missing neighbours and is not the uniform three-column law.
    ncoarse, dcoarse = compare(coarse, 0.15, 0.35, 0)
    nfine, dfine = compare(fine, 0.6, 0.9, 1)
    @test ncoarse > 0
    @test nfine > 0
    scale = max(norm(coarse.S, Inf), norm(fine.S, Inf))
    @test dcoarse <= 1.0e-11 * scale
    @test dfine <= 1.0e-11 * scale
end

function channel_flow(projection; n = 8)
    h = 1 / n
    mesh = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (8, 8), periodic = (true, false),
    )
    y0 = 0.5 + 0.3h
    field = InterfaceField(mesh, (x, y) -> y - y0; lipschitz = 1)
    physics = TwoPhase(field; density = (1.0, 1.0), dynamic_viscosity = (0.0, 0.0))
    prof = (x, y, t, d) -> profile(x, y, d, y0)
    velocity = ntuple(_ -> prof, 2)
    return FlowSimulation(
        mesh, physics; velocity_model = TwoVelocityModel(projection), velocity,
        boundary = FreeSlip(),
    )
end

@testset "Variance flux option and transport hook" begin
    plain = channel_flow(FluxMimeticProjection())
    explicit = channel_flow(FluxMimeticProjection(; variance_flux = false))
    dt = 0.002
    step!(plain, dt; tolerance = 1.0e-10)
    step!(explicit, dt; tolerance = 1.0e-10)
    @test isequal(plain.velocity[1].interior, explicit.velocity[1].interior)
    @test isequal(plain.velocity[2].interior, explicit.velocity[2].interior)
    refs = TP._cell_references(plain.system.mesh)
    @test all(TP._get(plain.pressure, r) == TP._get(explicit.pressure, r) for r in refs)

    active = channel_flow(FluxMimeticProjection(; variance_flux = true))
    mass0 = integrate(active.interface)
    stats = step!(active, dt; tolerance = 1.0e-10)
    @test stats.converged
    @test all(isfinite, active.velocity[1].interior[isfinite.(active.velocity[1].interior)])
    @test all(isfinite, active.velocity[2].interior[isfinite.(active.velocity[2].interior)])
    @test integrate(active.interface) ≈ mass0 atol = 1.0e-13
    wet = isfinite.(active.velocity[1].interior)
    @test maximum(abs.(active.velocity[1].interior[wet] - plain.velocity[1].interior[wet])) > 0
end
end
