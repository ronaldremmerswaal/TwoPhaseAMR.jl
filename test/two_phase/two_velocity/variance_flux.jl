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

function momentum_matrix(; y0 = 0.5 + 0.3 / 8, perturbation = 1.0)
    mesh, field, op, density = flat_fixture(; y0)
    prof = (x, y, axis) -> perturbation * profile(x, y, axis, y0)
    u = gather_velocity(op, prof)
    S = TP._variance_flux_momentum(op, u, field, DT)
    return (; mesh, field, op, density, u, S, nf = length(mesh.faces))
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
function amr_fixture(; n = 8)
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
    prof = (x, y, axis) -> profile(x, y, axis, 0.5375)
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
    ncoarse, dcoarse = compare(coarse, 0.1, 0.4, 0)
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
