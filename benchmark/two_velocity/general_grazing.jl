# From the project root: julia --project=benchmark -t1 benchmark/two_velocity/general_grazing.jl
module GeneralGrazing
using LinearAlgebra, SparseArrays, Printf, TwoPhaseAMR
BLAS.set_num_threads(1)
@assert startswith(Base.active_project(), pwd()) && startswith(pathof(TwoPhaseAMR), pwd())
const TP = TwoPhaseAMR
include("general_interface_stress.jl")
const G = GeneralInterfaceStress
Base.include(G, joinpath(@__DIR__, "general_stress_checks.jl"))

# Compact shear derivative 1-r² for |r|<1. The two extensions agree in
# velocity and shear traction at the flat reference, with ν=1. The jets are
# held fixed as the geometry changes (not a manufactured wavy solution).
# Integrate the cubic on the actual aperture, including clipping at ±1.
function average(a, b)
    b <= -1 && return -2 / 3
    a >= 1 && return 2 / 3
    l, r = clamp(a, -1.0, 1.0), clamp(b, -1.0, 1.0)
    m = (l + r) / 2
    return ((r - l) * m * (1 - m^2 / 3 - (r - l)^2 / 12) + (2 / 3) * ((b - r) - (l - a))) / (b - a)
end

function sample(c, y0)
    (; mesh, op, n, q, μ) = c
    nf = length(mesh.faces)
    x = zeros(length(op.slots))
    for (j, i) in pairs(op.slots)
        f = mod1(i, nf)
        b = mesh.faces[f]
        b.axis == 1 || continue
        y = n * (b.center[2] - y0)
        low = q.flags[f] == TP._MIMETIC_LIQUID_LOW
        for k in 1:2
            q.col[f + (k - 1) * nf] == j || continue
            w = op.s.apertures[f + (k - 1) * nf]
            a = (k == 1) == low ? y - 0.5 : y + 0.5 - w
            weight = q.col[f] == q.col[f + nf] ? w : 1.0
            x[j] += weight * average(a, a + w) / μ[k]
        end
    end
    return x
end

function fixture(n, shift, phase, ε, μ)
    y0 = 0.5 + shift / n
    shape(x, y) = (y - y0) - (ε / n) * sinpi(2 * (x - phase / n))
    c = G.fixture(n, shape; μ, ρ = μ, periodic = (true, false))
    # The fixture defaults to :normal. Only change the fitted residual to
    # match the physical KH inertia. No change to G's slots or stiffness.
    op = TP.WetProjection.assemble(c.model.interface; density = μ, projection = FluxMimeticProjection(fitted_residual = :geometric))
    @assert op.slots == c.op.slots && op.lift == c.op.lift
    x = sample(c, y0)
    return (; c..., op, x)
end

function parts(c)
    (; F, x) = c
    t = F.W .* (F.E * x)
    shear = -(F.E' * (t .* in.(F.kind, Ref((:corner, :shear, :variation)))))
    normal = -(F.E' * (t .* in.(F.kind, Ref((:native, :tt, :nn)))))
    moment = -(F.E' * (t .* (F.kind .== :moment)))
    force = -(c.K * x)
    @assert norm(force - shear - normal - moment, Inf) < 1.0e-11
    return (; force, shear, normal, moment)
end

# Compare at equal physical faces: sum the two test loads on a split
# face, average the two rates by open length. Compare Q on the phases
# carrying at least half the cell on the unperturbed reference.
function faces(c, f)
    nf = length(c.mesh.faces)
    a = zeros(nf)
    for (j, i) in pairs(c.op.slots)
        a[mod1(i, nf)] += f[j]
    end
    return a
end

function project(c, f)
    (; op, n, q) = c
    rows = TP.WetProjection.pressure_rows(op.s, 0)
    v, _ = TP.WetProjection.solve(op.M, op.D[rows, :], f / n^2)
    @assert norm(op.D * v, Inf) * n < 1.0e-10
    jump = maximum((abs(v[q.col[f]] - v[q.col[f + length(q.a)]]) for f in q.split if c.mesh.faces[f].axis == 2); init = 0.0)
    return (; wet = q.R * v, Q = op.s.Q * (op.lift * v), jump)
end

# Experimental correction to the corner *fluctuations* only. Use the
# off-axis part of Q acting on departures of wet normals from the affine
# prediction. These are precisely the existing G :moment rows. E.g. on
# a horizontal split, the departures are (1-a)δ and -aδ, δ the moment.
# No assumed layer direction. Restricted here to full square stars.
function redistributed(c)
    (; op, d, q, μ, F) = c
    s, t = op.s, op.s.topology
    nc = size(s.V, 1)
    nf = length(q.a)
    Et = copy(transpose(d.strain * q.R))
    data, _ = G.vertices(q, d, Et, μ)
    I = d.stress_interpolation
    rows = [Int[] for _ in 1:nc]
    moments = zeros(Int, nf)
    for i in eachindex(F.kind)
        F.kind[i] in (:corner, :variation) && push!(rows[F.index[i]], i)
        F.kind[i] === :moment && (moments[F.index[i]] = i)
    end
    ii, jj, vv = Int[], Int[], Float64[]
    for k in 1:nc
        length(rows[k]) == 4 || continue
        h = t.spacing[k]
        rr = [rowvals(I)[i] for i in nzrange(I, k) if rowvals(I)[i] > 2nc]
        @assert length(rr) == 4 && all(r -> haskey(data, r), rr)
        for side in 1:4
            f = t.sides[side, k]
            m = moments[f]
            m == 0 && continue
            axis = isodd(side) ? 1 : 2
            j = 4(k - 1) + axis
            a = q.a[f]
            w = ((1 - a) * s.V[k, 1] * s.Q[j, f] - a * s.V[k, 2] * s.Q[j + 2, f + nf]) / h^2
            iszero(w) && continue
            # Opposite corners receive opposite 2δu/h; neither the
            # cell mean nor its Green traction changes.
            for (i, r) in zip(rows[k], rr)
                sidecode = G.corner(q, k, data[r])[axis]
                push!(ii, i); push!(jj, m); push!(vv, (isodd(sidecode) ? -2 : 2) * w / h)
            end
        end
    end
    E = F.E + sparse(ii, jj, vv, length(F.W), length(F.W)) * F.E
    return E' * (Diagonal(F.W) * E)
end

function patch()
    n = 16
    μ = (10.0, 1.0)
    nx, ny = 0.6, 0.8
    φ(x, y) = nx * (x - 0.5) + ny * (y - 0.5) - 0.31 / n
    c = G.fixture(n, φ; μ, ρ = μ)
    K = redistributed(c)
    inside = [all(t -> 4 / n < t < 1 - 4 / n, c.mesh.faces[mod1(slot, length(c.mesh.faces))].center) for slot in c.op.slots]
    for (a, τ, spin) in ((0.0, 1.0, 0.3), (0.17, 0.0, 0.0), (0.17, 1.0, 0.3))
        x = G.sample(c) do X, Y, p, d
            r = φ(X, Y)
            s = ny * (X - 0.5) - nx * (Y - 0.5)
            ut, un = -a * s + (τ / μ[p] - spin) * r, a * r + spin * s
            d == 1 ? 0.2 + ny * ut + nx * un : -0.4 - nx * ut + ny * un
        end
        pressure = [2a * (μ[1] - μ[2]) * G.fraction(c.q, k) for k in axes(c.op.s.V, 1)]
        force = c.op.D' * pressure
        err = n * norm((K * x - force)[inside], Inf)
        original = n * norm((c.K * x - force)[inside], Inf)
        @printf("oblique a=%.2g τ=%.2g spin=%.2g |Kx-D'p|/h original %.3g altered %.3g\n", a, τ, spin, original, err)
        @assert max(original, err) < 1.0e-10
    end
    return
end

function measure(c)
    (; op, x, n, q) = c
    f = parts(c)
    rate = cholesky(Symmetric(op.M)) \ (f.force / n^2)
    layer = TP._layer_stiffness(op, c.model, c.d, nothing)
    K = redistributed(c)
    return (;
        force = f.force, loads = map(t -> faces(c, t), f), rate = q.R * rate,
        projected = project(c, f.force), channel = project(c, -(layer * x)), altered = project(c, -(K * x)),
    )
end

function report(n, shift, phase, μ)
    b = fixture(n, shift, phase, 0.0, μ)
    base = measure(b)
    active = [4(i - 1) + 2(p - 1) + d for i in axes(b.op.s.V, 1), p in 1:2, d in 1:2 if b.op.s.V[i, p] * n^2 >= 0.5]
    major(v) = norm(v[active], Inf)
    @printf("\nμ=ρ=(%.0f,1) n=%d mean/h=%.2f crossing/h=%.2f flat |F|=%.4g |Qdot|=%.4g\n", μ[1], n, shift, phase, norm(base.loads.force, Inf), major(base.projected.Q))
    println(" p  v# maxMin    ΔF       Δshear   Δnormal  Δmoment  Δrate    ΔPwet    ΔPQ      channel  fixedF   ΔQxw     altered   Pjump    altJump")
    for p in (6, 10, 14, 18)
        ε = 2.0^-p
        c = fixture(n, shift, phase, ε, μ)
        m = measure(c)
        (; q, op, mesh) = c
        split = [f for f in q.split if mesh.faces[f].axis == 2]
        w = maximum(f -> min(q.a[f], 1 - q.a[f]), split; init = 0.0)
        δf = map((a, b) -> norm(a - b, Inf), m.loads, base.loads)
        # For a grid-line reference every face has one velocity. Apply
        # precisely that load to the wavy mean, changing only M,D,Q,R.
        frozen = project(c, op.slots == b.op.slots ? base.force : q.R' * base.loads.force)
        weight = maximum(active) do j
            iseven(j) && return 0.0
            f = op.s.topology.sides[2, cld(j, 4)]
            i = f + ((j - 1) ÷ 2 % 2) * length(mesh.faces)
            abs(op.s.Q[j, i] - b.op.s.Q[j, i])
        end
        @printf(
            "%2d %3d %.3f  %8.2e %8.2e %8.2e %8.2e %8.2e %8.2e %8.2e %8.2e %8.2e %8.2e %8.2e %8.2e %8.2e\n", p, length(split), w, values(δf)...,
            norm(m.rate - base.rate, Inf), norm(m.projected.wet - base.projected.wet, Inf), major(m.projected.Q - base.projected.Q),
            major(m.channel.Q - base.channel.Q), major(frozen.Q - base.projected.Q), weight, major(m.altered.Q - base.altered.Q),
            m.projected.jump, m.altered.jump
        )
    end
    return
end

function main()
    patch()
    println("ε/h=2^-p; ∞ differences from flat, rate scaled by h²; P: pressure-projected; fixedF: flat face load in wavy metric")
    for μ in ((1.0, 1.0), (10.0, 1.0)), (shift, phase) in ((0.0, 0.0), (0.0, 0.5), (0.0, 0.25), (0.31, 0.25))
        report(16, shift, phase, μ)
    end
    return
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
end
