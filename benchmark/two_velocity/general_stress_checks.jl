# Included by GeneralInterfaceStress --check. No simulation step, pressure
# correction, or advection: all increments use the actual frozen wet M.
using Printf
const MU = (1.0e-3, 1.75e-5)
const RHO = (1000.0, 1.0)

function fixture(n, shape; μ = MU, ρ = RHO, periodic = (false, false), graded = false, bed = false)
    mesh = BlockTreeMesh(; base_mesh = (n, n), block_size = (4, 4), max_level = Int(graded), periodic)
    if graded
        front(x, y) = hypot(x - 0.24, y - 0.32) - 0.13
        tmp = InterfaceField(mesh, front; lipschitz = 1)
        adapt!(AMRWorkspace(mesh, tmp), InterfaceRefinementIndicator(tmp; level = 1); step = 1, force = true)
        @assert length(unique(b.key.level for b in mesh.blocks)) == 2
    end
    geometry = bed ? GeometryField(mesh, (x, y) -> hypot(x / 0.9, y / 0.14) - 1; lipschitz = 1 / 0.14, atol = 1.0e-8, maxdepth = 28) : nothing
    field = InterfaceField(mesh, shape; geometry, lipschitz = 2, atol = 1.0e-9, maxdepth = 30)
    physics = TwoPhase(field; density = ρ, dynamic_viscosity = μ, surface_tension = 0.0)
    flow = FlowSimulation(
        mesh, physics; geometry, boundary = FreeSlip(),
        velocity_model = TwoVelocityModel(FluxMimeticProjection(), nothing),
        velocity = (FaceVelocity(mesh), FaceVelocity(mesh))
    )
    model, phase = flow.system.two_phase, flow.workspace.two_phase
    state = TP._two_velocity_flow_workspace!(phase, model)
    op = TP._aperture_operator!(state)
    work = state.projection_workspace.solvers
    d = TP._update_dynamic_viscosity!(phase.diffusion, field, μ)
    q = traces(op, field)
    F = factors(op, model, d)
    K = dropzeros!(F.E' * (Diagonal(F.W) * F.E))
    return (; op, model, phase, work, d, q, F, K, μ, mesh, n)
end

# Analytic sample on the shared wet interval. Identifications represent
# only one mean, even if the two instantaneous PLIC votes differ.
function sample(fun, c)
    (; mesh, q, op) = c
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
            X = Base.setindex(X, X[3 - axis] + sign * face.area * (open - op.s.apertures[i]) / 2, 3 - axis)
        end
        x[j] = fun(X..., p, axis)
    end
    return x
end

function increment(c, x, dt)
    (; op, K) = c
    u = op.lift * x
    viscous!(u, op, c.model, c.phase, dt, c.work, 300)
    δ = u[op.slots] - x
    mid = x + δ / 2
    impulse = op.M * δ
    loss = (dot(x, op.M, x) - dot(x + δ, op.M, x + δ)) / 2
    target = dt * dot(mid, K, mid)
    err = norm(impulse + dt * (K * mid), Inf)
    @assert norm(impulse + dt * (K * mid), Inf) < 1.0e-7 * dt * norm(K * x, Inf) + 2.0e-13
    @assert abs(loss - target) <= 1.0e-7 * target + 2.0e-13 * dot(x, op.M, x)
    return (; δ, impulse, loss, target, err)
end

function probe(name, c; free = 0)
    (; K, F, op, q, n) = c
    m = size(K, 1)
    x = [sin(1.7j) + cos(2.1j) for j in 1:m]
    sym = norm(K - K', Inf) / norm(K, Inf)
    @assert sym < 1.0e-12 && minimum(F.W) > 0 && all(isfinite, nonzeros(F.E))
    # Sparse QR of the rectangular, unweighted strain; no dense eigensolve.
    null = m - rank(qr(F.E))
    @assert null == count(identity, c.mesh.periodic)
    dt = 0.1 / n^2 / maximum(c.μ ./ c.model.density)
    b = increment(c, x, dt)
    @assert b.loss > 0
    triple = count(i -> mixed(q, i) && sum(@view(op.s.V[i, :])) < (1 - 1.0e-12) * op.s.topology.spacing[i]^2, axes(op.s.V, 1))
    @printf("solid cut + two-phase cells=%d ", triple)
    @printf("transition cells=%d λh²/νmax estimate=%.6g\n", length(F.transition), stiffness_scale(c))
    boost = momentum = physical = 0.0
    if free > 0
        z = op.s.Z[op.slots, free]
        boost = norm(F.E * z, Inf)
        momentum = abs(dot(z, b.impulse))
        P = op.s.Q * op.lift
        physical = abs(dot(P * z, op.metric.mass .* (P * b.δ)))
        @assert boost < 1.0e-9 && momentum < 1.0e-8 && physical < 1.0e-8
    end
    return @printf(
        "%-19s n=%2d slots=%3d K/slot=%5.1f mixed_irregular=%d/%d moments_irregular=%d/%d null=%d sym=%.1e ΔK=%.7g midpoint=%.7g |res|∞=%.1e ∇boost=%.1e ΔP=%.1e Qmass=%.1e\n",
        name, n, m, nnz(K) / m, F.incomplete, count(i -> mixed(q, i), axes(op.s.V, 1)), F.irregular, length(q.split), null, sym, b.loss, b.target, b.err, boost, momentum, physical
    )
end

function planecheck(n, normal; μ = MU, ρ = RHO, offset = 0.31, details = true, graded = false, bed = false)
    nx, ny = normal ./ hypot(normal...)
    # Reversing the normal, viscosities and density is a label exchange.
    h = 1 / n
    φ(x, y) = nx * (x - 0.5) + ny * (y - 0.5) - h * offset
    axis = nx == 0 ? 1 : ny == 0 ? 2 : 0
    c = fixture(n, φ; μ, ρ, periodic = (axis == 1, axis == 2), graded, bed)
    (; K, F, op, q, mesh) = c
    details && probe("plane $normal", c; free = axis)
    τ = minimum(μ)
    function affine(a, b, spin, τ, U, V)
        return sample(c) do x, y, p, d
            r = φ(x, y)
            s = ny * (x - 0.5) - nx * (y - 0.5)
            ut, un = a * s + (τ / μ[p] - spin) * r, b * r + spin * s
            d == 1 ? U + ny * ut + nx * un : V - nx * ut + ny * un
        end
    end
    nf = length(mesh.faces)
    inside = [
        begin
            x, y = mesh.faces[mod1(slot, nf)].center
            min(x, y - (bed ? 0.14 : 0.0), 1 - x, 1 - y) > 3h
        end for slot in op.slots
    ]
    @assert any(inside)
    mask = [
        i for i in eachindex(F.W) if F.kind[i] == :shear &&
            all(z -> 3h < z < 1 - 3h, TP.cellcenter(mesh, q.refs[F.index[i]].block, q.refs[F.index[i]].i, q.refs[F.index[i]].j))
    ]
    function residual(x)
        return norm((K * x)[inside], Inf)
    end
    u = affine(0.0, 0.0, 0.0, τ, 0.0, 0.0)
    rotation = residual(affine(0.0, 0.0, 0.3, 0.0, 0.0, 0.0)) / (h * maximum(μ))
    boost = residual(affine(0.0, 0.0, 0.0, 0.0, 0.2, -0.4)) / maximum(μ)
    a, b = 0.17, -0.17
    combined = affine(a, b, 0.3, τ, 0.2, -0.4)
    # For p_p=2μ_p b the stress remaining after pressure is constant shear
    # plus a phase-dependent tt tensor, with no traction jump. Compare
    # against INTRINSIC flux work, not the corrected volume carrier.
    p = [2b * (fraction(q, i) * μ[1] + (1 - fraction(q, i)) * μ[2]) for i in axes(op.s.V, 1)]
    exact = op.lift' * (op.s.D' * p)
    scale = h * maximum(μ)
    ext = norm((K * combined - exact)[inside], Inf) / scale
    raw = residual(combined) / scale
    fluxmm = norm((K * combined - op.D' * p)[inside], Inf) / scale
    G = F.E * combined
    tauerr = maximum(i -> abs(G[i] * F.W[i] / (op.s.topology.spacing[F.index[i]]^2 * τ) - 1), mask; init = 0.0)
    tterr = maximum(i -> max(abs(G[i + 1] - a), abs(G[i + 3] - a)), mask; init = 0.0)
    nnerr = maximum(i -> max(abs(G[i + 2] - b), abs(G[i + 4] - b)), mask; init = 0.0)
    mrows = findall(i -> F.kind[i] == :moment && inside[q.col[F.index[i]]], eachindex(F.W))
    relative = maximum(i -> abs(G[i]) / h, mrows; init = 0.0)
    native = TP._aperture_dissipation(op, c.model, c.d, op.lift * u)
    dt = 0.01 * h * h / maximum(μ ./ ρ)
    step = increment(c, u, dt)
    force = residual(u) / (h * τ)
    full = [
        begin
            face = mesh.faces[mod1(slot, nf)]
            r = φ(face.center...)
            (face.axis == 1 ? ny : -nx) * τ / μ[cld(slot, nf)] * r
        end for slot in op.slots
    ]
    @printf("face-center instead of wet-centroid Couette force %.4e\n", residual(full) / (h * τ))
    impulse = norm(step.impulse[inside], Inf) / (dt * h * τ)
    err = norm((native * u)[inside], Inf) / (h * τ)
    @assert maximum((force, rotation, boost, ext, fluxmm, tauerr, tterr, nnerr, relative)) < 1.0e-8
    if !graded
        @assert impulse < 0.01
    end
    if !iszero(nx * ny) && details
        # The affine patch is not a solution of a finite channel's wall
        # conditions. A nonzero force at the walls enters the implicit trace.
        # On an interior row K*u vanishes, so Mδ = -dt/2 K*δ = O(dt²).
        previous = impulse
        for divisor in (2, 4, 8, 16, 32, 64)
            δt = dt / divisor
            change = increment(c, u, δt)
            ratio = norm(change.impulse[inside], Inf) / (δt * h * τ)
            order = 1 + log2(previous / ratio)
            @printf("interior midpoint dt/h² %.3e scaled impulse %.6e impulse EOC %.4f\n", δt / h^2, ratio, order)
            divisor >= 32 && @assert abs(order - 2) < 0.15
            previous = ratio
        end
    end
    v = op.lift * u
    TP._aperture_viscous_step!(v, op, c.model, c.phase, dt, c.work, 300)
    native_impulse = norm((op.M * (v[op.slots] - u))[inside], Inf) / (dt * h * τ)
    @printf("native midpoint impulse %.4e\n", native_impulse)
    @printf("plane n=%d n̂=(%+.3f,%+.3f) μratio=%g patch=%d mixed=%d Couette force=%.3e native=%.3e impulse=%.3e spin=%.2e boost=%.2e ext raw=%.3e −pintrinsic=%.3e −pMM=%.3e τ=%.2e tt=%.2e nn=%.2e moment=%.2e\n", n, nx, ny, μ[1] / μ[2], sum(inside), length(mask), force, err, impulse, rotation, boost, raw, ext, fluxmm, tauerr, tterr, nnerr, relative)
    if graded
        cells = BitSet(F.transition)
        irregular = [
            j for (j, slot) in pairs(op.slots) if inside[j] && any(
                    k -> mixed(q, k) && k in cells,
                    @view op.s.topology.face_cells[:, mod1(slot, nf)]
                )
        ]
        @assert !isempty(irregular)
        @printf(
            "irregular mixed test slots=%d Couette force %.4e native %.4e\n", length(irregular),
            norm((K * u)[irregular], Inf) / (h * τ), norm((native * u)[irregular], Inf) / (h * τ)
        )
        z = abs.(K * u) / (h * τ)
        idx = argmax(z .* inside)
        face = mod1(op.slots[idx], nf)
        loc = mesh.faces[face].center
        println(
            "peak interior row ", (;
                loc, axis = mesh.faces[face].axis, spacing = op.s.topology.spacing[op.s.topology.face_cells[:, face]],
                on_transition = idx in irregular, spin = rotation, ext,
            )
        )
    end
    return dot(u, K, u)
end

# The physical pressure test is stronger than intrinsic Green cancellation.
# Keep all interior wet directions (both copies on a split face). Sparse
# least squares uses no inertia weighting and solves no production equation.
function pressure_patch(normal, offset = 0.31)
    n = 16
    x, y = normal
    μ = (57.0, 1.0)
    a = 0.37
    φ(X, Y) = x * (X - 0.5) + y * (Y - 0.5) - offset / n
    c = fixture(n, φ; μ)
    (; op, K, mesh, q) = c
    inside = [all(t -> 3 / n < t < 1 - 3 / n, mesh.faces[mod1(slot, length(mesh.faces))].center) for slot in op.slots]
    A = copy(transpose(op.D[:, inside]))
    active = [j for j in axes(A, 2) if any(i -> !iszero(nonzeros(A)[i]), nzrange(A, j))]
    A = A[:, active]
    f = [fraction(q, j) for j in active]
    jump = 2a * (μ[1] - μ[2])
    u = sample(c) do X, Y, p, d
        r = φ(X, Y)
        s = y * (X - 0.5) - x * (Y - 0.5)
        d == 1 ? a * (x * r - y * s) : a * (y * r + x * s)
    end
    b = (K * u)[inside]
    factor = qr(A)
    p = factor \ b
    common = [all(t -> 4 / n < t < 1 - 4 / n, TP.cellcenter(mesh, q.refs[j].block, q.refs[j].i, q.refs[j].j)) for j in active]
    l, g = (f .== 1) .& common, (f .== 0) .& common
    w = l / count(l) - g / count(g)
    # A bulk pressure contrast is identifiable iff it annihilates the
    # whole gauge space, even with multiple components on a restriction.
    gauge = norm(A' * (qr(copy(A')) \ w) - w, Inf)
    measured = gauge < 1.0e-10 ? dot(w, p) : NaN
    @printf("pressure gauges=%d bulk estimability residual=%.3e\n", size(A, 2) - rank(factor), gauge)
    intrinsic = (op.lift' * (op.s.D' * [jump * fraction(q, j) for j in axes(op.s.V, 1)]))[inside]
    @assert gauge < 1.0e-10 && abs(measured - jump) < 1.0e-8
    @assert n^2 * norm((op.D * u)[active], Inf) < 1.0e-9
    @assert n * norm(b - A * (jump * f), Inf) / jump < 1.0e-9
    return @printf(
        "pressure n̂=(%.1f,%.1f) wet=%d jump=%.5g p_fit=%.7g normalized residual intrinsic=%.3e carrier=%.3e best=%.3e rel2=%.3e ||divMM||∞=%.3e\n",
        x, y, sum(inside), jump, measured, n * norm(b - intrinsic, Inf) / jump, n * norm(b - A * (jump * f), Inf) / jump,
        n * norm(b - A * p, Inf) / jump, norm(b - A * p) / norm(b), n^2 * norm((op.D * u)[active], Inf)
    )
end

# Power estimate only, not a spectral bound. Use the actual interface
# factor and bulk diagonals already prepared for the pressure solve.
function stiffness_scale(c)
    x = sin.(1.0:length(c.op.slots))
    y = similar(x)
    for k in 1:32
        mul!(y, c.K, x)
        x .= TP._aperture_inverse(c.work, c.op, y)
        x ./= norm(x)
    end
    return dot(x, c.K, x) / dot(x, c.op.M, x) / (c.n^2 * maximum(c.μ ./ c.model.density))
end

# Exact circular Couette-type flow with zero wall motion outside radius
# B. The swirl u=ω(r)(-y,x) has γ=rω', hence μγ is continuous if
# ω'=(1-r²/B²)r/μ inside B and zero outside. Piecewise linear face
# sampling at wet means, *not* reconstruction via the stress matrix.
function swirl(c)
    R, B = 0.24, 0.44
    F(r) = -(B^2 - r^2)^2 / (4B^2)
    μ = c.μ
    x = sample(c) do X, Y, p, d
        x, y = X - 0.48, Y - 0.52
        r = min(B, hypot(x, y))
        ω = μ[2] * ((F(r) - F(R)) / μ[p] + F(R) / μ[2])
        return ω * (d == 1 ? -y : x)
    end
    A(r) = 2pi * μ[2]^2 * (r^6 / 6 - r^8 / (4B^2) + r^10 / (10B^4))
    exact = A(R) / μ[1] + (A(B) - A(R)) / μ[2]
    native = TP._aperture_dissipation(c.op, c.model, c.d, c.op.lift * x)
    return @printf("swirl n=%d relative work error new=%+.4e native=%+.4e\n", c.n, dot(x, c.K, x) / exact - 1, dot(x, native, x) / exact - 1)
end

function sliver(direction)
    n = 8
    base = previous = nothing
    dt = 0.01 / n^2 / maximum(MU ./ RHO)
    for a in (0.0, 2.0^-6, 2.0^-12, 2.0^-20)
        c = fixture(n, (x, y) -> y - 0.5 - direction * a / n; periodic = (true, false))
        (; q, K, op) = c
        x = sample((x, y, p, d) -> d == 1 ? (p == 1 ? 1.0 : -1.0) : 0.0, c)
        f = K * x
        b = increment(c, x, dt)
        @printf("width %.3e λh²/νmax estimate %.5g\n", a, stiffness_scale(c))
        if a == 0
            base = (; q, op, b, f)
            continue
        end
        born = [j for (j, i) in pairs(op.slots) if base.q.col[i] == 0]
        # The grid-line representative is liquid at exact coincidence,
        # but approaching it from below retains the gas copy instead.
        transfer = op.lift' * base.op.lift
        @assert all(j -> length(nzrange(transfer, j)) == 1, axes(transfer, 2))
        keep = rowvals(transfer)
        @assert all(>(0), keep) && !isempty(born)
        # A fixed absolute slope is dimensional (it changes with μ, dt
        # and the size of the imposed discontinuity). Test order instead,
        # including the persistent paired impulse in the physical inertia.
        errors = (
            norm(b.impulse[born], Inf), norm(b.impulse[keep] - base.b.impulse, Inf),
            norm(f[born], Inf), norm(f[keep] - base.f, Inf),
        )
        if !isnothing(previous)
            order = log.(previous.errors ./ errors) ./ log(previous.a / a)
            @printf("width EOC Mδ(new,paired)=(%.4f,%.4f) force=(%.4f,%.4f)\n", order...)
            @assert minimum(order) > 0.8
        end
        previous = (; a, errors)
        @assert norm(f[born], Inf) < 0.02a
        @printf("sliver width %.2e infant force %.3e Mδ %.3e δu %.3e persistent Δforce %.3e ΔMδ %.3e Δu %.3e\n", a, norm(f[born], Inf), norm(b.impulse[born], Inf), norm(b.δ[born], Inf), norm(f[keep] - base.f, Inf), norm(b.impulse[keep] - base.b.impulse, Inf), norm(b.δ[keep] - base.b.δ, Inf))
    end
    return
end

# Flat channel comparison: the analytic channel rule leaves the two
# normals on mass means and places two series-connected half-strip
# resistances plus the contact at every interface. Evaluate it directly
# for a resolved along-interface mode, without loading a second model.
function flat_wave()
    n, a = 16, 0.31
    c = fixture(n, (x, y) -> y - 0.5 - a / n; periodic = (true, false))
    h = 1 / n
    y0 = 0.5 + a * h
    μ, ρ = MU, RHO
    profile(y, p) = min(μ...) * (y - y0) / μ[p]
    x = sample((X, Y, p, d) -> d == 1 ? sinpi(2X) * profile(Y, p) : 0.0, c)
    mean = zeros(n)
    shear = normal = 0.0
    for j in 1:n
        low = (j - 1) * h
        f = clamp((y0 - low) / h, 0.0, 1.0)
        l, g = profile(low + h * f / 2, 1), profile(low + h * (1 + f) / 2, 2)
        mean[j] = (ρ[1] * f * l + ρ[2] * (1 - f) * g) / (ρ[1] * f + ρ[2] * (1 - f))
        normal += 2harmonic(f, μ) * mean[j]^2
    end
    # The affine transmission has the same shear in both links touching
    # the small interval, so condensation changes none of their work.
    shear = min(μ...)^2 * ((y0 - h / 2) / μ[1] + (1 - y0 - h / 2) / μ[2]) * h
    channel = n / 2 * (shear + 4sinpi(1 / n)^2 * normal)
    native = TP._aperture_dissipation(c.op, c.model, c.d, c.op.lift * x)
    return @printf(
        "flat sine work general %.8e channel %.8e native %.8e relative general/channel %+.4e\n",
        dot(x, c.K, x), channel, dot(x, native, x), dot(x, c.K, x) / channel - 1
    )
end

# Piecewise affine patch tests have identical Dtt on both sides. Check
# the split with u=x(y-y₀), v=−(y−y₀)²/2, a solenoidal quadratic whose
# mean Dtt on the two halves is ±h/4. The wall is outside the stencil.
function phase_contrast()
    n = 16
    h = 1 / n
    y0 = 0.5 + h / 2
    c = fixture(n, (x, y) -> y - y0; μ = (1.0, 1.0), ρ = (1.0, 1.0))
    u = sample(c) do x, y, p, d
        d == 1 ? x * (y - y0) : -(y - y0)^2 / 2
    end
    g = c.F.E * u
    count = 0
    for i in eachindex(c.F.W)
        c.F.kind[i] == :shear || continue
        ref = c.q.refs[c.F.index[i]]
        x, y = TP.cellcenter(c.mesh, ref.block, ref.i, ref.j)
        3h < x < 1 - 3h || continue
        @assert y == y0
        @assert norm(g[(i + 1):(i + 4)] - [-1, 1, 1, -1] * (h / 4), Inf) < 1.0e-12
        count += 1
    end
    @assert count == n - 6
    return println("Nonzero phase contrast: $count interior cells")
end

function check()
    phase_contrast()
    planecheck(8, (0.0, 1.0))
    planecheck(16, (1.0, 0.0))
    planecheck(16, (0.0, 1.0); offset = 0.0)
    w = planecheck(16, (0.4, 1.0))
    v = planecheck(16, (-0.4, -1.0); offset = -0.31, μ = reverse(MU), ρ = reverse(RHO), details = false)
    z = planecheck(16, (1.0, 0.4); details = false)
    mirrored = planecheck(16, (-0.4, 1.0); details = false)
    @assert abs(mirrored / w - 1) < 1.0e-10
    @printf("relative planar work label %.3e axis %.3e\n", abs(v / w - 1), abs(z / w - 1))
    planecheck(16, (1.0, 1.0); μ = (1.0, 0.4))
    pressure_patch((0.6, 0.8))
    pressure_patch((-0.6, 0.8))
    pressure_patch((0.0, 1.0))
    pressure_patch((5 / 13, 12 / 13), -0.13)
    pressure_patch((sin(0.71), cos(0.71)), 0.07)
    @assert abs(v / w - 1) < 1.0e-10 && abs(z / w - 1) < 1.0e-10
    sliver(1)
    sliver(-1)
    flat_wave()
    for n in (8, 16)
        wave = fixture(n, (x, y) -> y - 0.47 - 0.08cospi(2x); periodic = (true, false))
        probe("wave", wave; free = 1)
        bubble = fixture(n, (x, y) -> hypot(x - 0.48, y - 0.52) - 0.24; periodic = (true, true))
        probe("bubble", bubble; free = 1)
        swirl(bubble)
        if n == 8
            Z = stiffness(bubble.op, (; dynamic_viscosity = (0.0, 0.0)), nothing)
            @assert nnz(Z) == 0
            μ = MU .* 1.0e-8
            d = TP._update_dynamic_viscosity!(bubble.d, bubble.model.interface, μ)
            K = stiffness(bubble.op, (; dynamic_viscosity = μ, interface = bubble.model.interface), d)
            e = norm(K * 1.0e8 - bubble.K, Inf) / norm(bubble.K, Inf)
            @printf("zero K nnz=%d scaling error %.3e\n", nnz(Z), e)
            @assert e < 1.0e-10
        end
    end
    for n in (32, 64)
        swirl(fixture(n, (x, y) -> hypot(x - 0.48, y - 0.52) - 0.24; periodic = (true, true)))
    end
    sheet(x, y) = abs(y - 0.5 - 0.065cospi(2x)) - 0.092
    probe("two sheets", fixture(16, sheet; periodic = (true, false)); free = 1)
    front(x, y) = y - 0.38 - 0.18tanh(8.8 * (x - 0.775))
    probe("nonperiodic 2:1", fixture(16, front; graded = true))
    probe("2:1 bed", fixture(16, front; graded = true, bed = true))
    planecheck(16, (0.4, 1.0); graded = true)
    planecheck(16, (0.4, 1.0); graded = true, bed = true)
    contact(x, y) = y - 0.07 - 0.14x
    probe("inclined bed contact", fixture(16, contact; graded = true, bed = true))
    pure = fixture(8, (x, y) -> -1.0; periodic = (true, true))
    @printf("pure native difference %.3e\n", norm(pure.K - pure.d.stiffness, Inf))
    return @assert norm(pure.K - pure.d.stiffness, Inf) < 1.0e-14
end
