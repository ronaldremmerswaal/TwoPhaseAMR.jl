# Experimental wet-inertia change only. From the project root:
# julia --project=. -t1 benchmark/two_velocity/projected_moment.jl --check
module ProjectedMoment
using LinearAlgebra, SparseArrays, TwoPhaseAMR, Printf
include("paired_moment.jl")
const PM = PairedMoment
const TP = TwoPhaseAMR
export reframe

# Sum the two aperture normals before taking the tangent. The signed
# liquid-minus-gas form reverses under phase exchange, leaving tt' unchanged.
function tangent(s, i, j, h)
    n = length(s.mesh.faces)
    nx, ny = 0.0, 0.0
    for c in (i, j), k in 1:4
        f = s.topology.sides[k, c]
        v = s.D[c, f] - s.D[c, n + f]
        if s.mesh.faces[f].axis == 1
            nx += v
        else
            ny += v
        end
    end
    length_normal = hypot(nx, ny)
    length_normal > 64eps() * h || return (0.0, 0.0)
    return (-ny / length_normal, nx / length_normal)
end

# One phase of a D₀ᵢ - b D₀ⱼ, with its response to a constant subtracted
# using the two opposite traces of the supported square. The other square
# may have only one or two traces of this phase. D₀ already includes h.
function phase!(rows, cols, vals, s, i, j, a, b, phase, supported, r, u, x, y, tangent)
    offset = (phase - 1) * length(s.mesh.faces)
    sides = s.topology.sides
    for k in 1:2
        l, m = sides[k, i] + offset, sides[k + 2, i] + offset
        v, w = sides[k, j] + offset, sides[k + 2, j] + offset
        L, M = a * s.D[i, l], a * s.D[i, m]
        V, W = -b * s.D[j, v], -b * s.D[j, w]
        mean = ((L + M) + (V + W)) / 2
        if supported == i
            L -= mean; M -= mean
        else
            V -= mean; W -= mean
        end
        for (slot, z) in ((l, L), (m, M), (v, V), (w, W))
            iszero(z) && continue
            for d in 1:2
                t = z * tangent[d]
                iszero(t) && continue
                push!(rows, r + d, u + d); push!(cols, slot, slot); push!(vals, x * t, y * t)
            end
        end
    end
    return nothing
end

function correction(op, field)
    s = op.s
    t, n = s.topology, length(s.mesh.faces)
    shared = falses(n)
    shared[op.shared] .= true
    flags = TP._mimetic_face_sides!(Int8[], field, t, s.apertures)
    rows, cols, vals = Int[], Int[], Float64[]
    for (f, face) in pairs(s.mesh.faces)
        l, g = s.apertures[f], s.apertures[n + f]
        l > 0 && g > 0 && l + g == 1 && !shared[f] || continue
        i, j = t.face_cells[1, f], t.face_cells[2, f]
        h, d = t.area[f], 3 - face.axis
        for p in 1:2
            q = 3 - p
            λ = min(PM.support(s, shared, f, i, p, h), PM.support(s, shared, f, j, q, h))
            iszero(λ) && continue
            a, b = p == 1 ? (l, g) : (g, l)
            σ = (p == 1) == (flags[f] == TP._MIMETIC_LIQUID_LOW) ? 1 : -1
            r, u = 4(i - 1) + 2(p - 1), 4(j - 1) + 2(q - 1)
            τ = tangent(s, i, j, h)
            iszero(τ[d]) && continue
            Vi, Vj = s.V[i, p], s.V[j, q]
            # Project the two integrated moment changes onto (X,-X).
            # The crossing strips have areas a Vi and b Vj, hence costs
            # ρₚ/(a Vi), ρᵩ/(b Vj). Cancel their common denominator. With
            # whole-cell costs the full side retains a finite divergence
            # contribution when the other aperture closes at a vertex.
            α, β = s.density[p] * b * Vj, s.density[q] * a * Vi
            # Project the transverse direction e_d onto τ: normal gravity
            # does no extra work even for unequal densities on a plane.
            scale = σ * h * λ * τ[d] / (2 * (α + β))
            x, y = scale / Vi, -scale / Vj
            phase!(rows, cols, vals, s, i, j, a, b, p, i, r, u, α * x, α * y, τ)
            phase!(rows, cols, vals, s, i, j, a, b, q, j, r, u, -β * x, -β * y, τ)
        end
    end
    isempty(vals) && return nothing
    return dropzeros!(SparseArrays.sparse!(rows, cols, vals, size(s.Q)...))
end

"""
    reframe(op, field)

Apply once before pressure setup. Preserve the assembled carrier, D, lift,
side moments and ρV. The opposite VδQ shifts cancel in the patch pressure
pairing, not within a cell. Do not refit the carrier or fold terms from s.

A minority trace in the second square need not be controlled by the first
square's residual. Use equal kinetic quadrature at Q and Q+2δQ: the mean
is Q+δQ and the extra residual is δQ' W δQ. For a nonnegative original
residual S, M* = M/2 + (S + (Q+2δQ)' W (Q+2δQ))/2 ≥ M/2. Apply the same
quadrature to the diagnostic raw Gram energy (ρG rather than ρV).
"""
function reframe(op, field)
    δ = correction(op, field)
    isnothing(δ) && return op
    (; s, metric, lift) = op
    Q = dropzeros!(s.Q + δ)
    raw = PM.replace_energy(s.M, PM.gram_change(s, δ), Q)
    full = PM.replace_energy(metric.M, Diagonal(metric.mass) * δ, Q)
    s = (; s..., Q, M = raw)
    metric = (; metric..., M = full)
    M = dropzeros!(lift' * (full * lift))
    return (; op..., s, metric, M)
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    @assert startswith(Base.active_project(), pwd()) && startswith(pathof(TwoPhaseAMR), pwd())
    ARGS == ["--check"] || error("use --check")
    include("general_grazing.jl")
    const GG = GeneralGrazing
    const G = GG.G
    const WP = TP.WetProjection

    function invariants(base, op)
        s, m = op.s, op.metric
        δ = s.Q - base.s.Q
        n = length(s.mesh.faces)
        for p in 1:2
            slots = ((p - 1) * n + 1):(p * n)
            @assert norm(δ[:, slots] * s.Z[slots, :], Inf) < 1.0e-12
        end
        V = zeros(size(δ, 1), 2)
        for c in axes(s.V, 1), p in 1:2, d in 1:2
            V[4(c - 1) + 2(p - 1) + d, d] = s.V[c, p]
        end
        @assert norm(δ' * V, Inf) < 1.0e-12 * maximum(s.V)
        @assert op.D == base.D && op.carrier == base.carrier && op.lift == base.lift
        @assert norm(op.D - s.D * op.carrier, Inf) < 1.0e-12
        W = Diagonal(m.mass)
        S = base.metric.M - base.s.Q' * W * base.s.Q
        @assert norm(m.M - s.Q' * W * s.Q - S - δ' * W * δ, Inf) < 1.0e-11 * maximum(m.mass)
        for A in (s.M, m.M)
            @assert isposdef(Symmetric(TP.WetGeometry.restrict(A, s.wet)))
        end
        @assert isposdef(Symmetric(op.M))
        return nothing
    end

    # The compact shear's flat h²-scaled accelerations on the adjacent
    # rows are ±7/(12ρ). Test the changed work against the split part of
    # v=x alone: zero face mean, opposite wet-centroid offsets. This fixes
    # the sign and factor independently of the size of the projected rate.
    function work(c, op)
        n, nf = c.n, length(c.mesh.faces)
        z = [op.s.Z[i, 1] * (i <= nf ? 7 / (12c.μ[1]) : -7 / (12c.μ[2])) for i in op.slots]
        Δ = n^2 * ((op.M - c.op.M) * z)
        count = 0
        for f in c.q.split
            c.mesh.faces[f].axis == 2 || continue
            a = c.q.a[f]
            σ = c.q.flags[f] == TP._MIMETIC_LIQUID_LOW ? 1 : -1
            torque = σ * (a * Δ[c.q.col[nf + f]] - (1 - a) * Δ[c.q.col[f]]) / 2
            @assert abs(torque + 7a * (1 - a) / 24) < 1.0e-5
            count += 1
        end
        @assert count == 2
        return nothing
    end

    velocity(c, compact) = compact ? c.x : G.sample((x, y, p, d) -> d == 1 ? tanh(c.n * (y - 0.5)) / c.μ[p] : 0.0, c)

    function grazing(c, flat, compact)
        op = reframe(c.op, c.model.interface)
        invariants(c.op, op)
        compact && work(c, op)
        x = velocity(c, compact)
        f = -(c.K * x)
        stock = GG.project(c, f)
        projected = GG.project((; op, n = c.n, q = c.q, mesh = c.mesh), f)
        defect(Q) = maximum(i -> abs(Q[i] - flat.Q[i]), flat.active)
        return defect(stock.Q), defect(projected.Q)
    end

    function reference(c, compact)
        x = velocity(c, compact)
        Q = GG.project(c, -(c.K * x)).Q
        active = [4(i - 1) + 2(p - 1) + d for i in axes(c.op.s.V, 1), p in 1:2, d in 1:2 if c.op.s.V[i, p] * c.n^2 >= 0.5]
        return (; Q, active)
    end

    # Worst liquid mean energy over all gas-only inputs of unit stock
    # kinetic norm. Distinguish raw solenoidality from the solver's D.
    function gas(base, op, D)
        nf = length(op.s.mesh.faces)
        gas = findall(>(nf), op.slots)
        N = nullspace(Matrix(D[:, gas]))
        @assert size(N, 2) > 0
        trace = op.lift[:, gas] * N
        @assert norm(view(trace, 1:nf, :), Inf) < 1.0e-13
        liquid = [r for r in axes(op.s.Q, 1) if mod1(r, 4) <= 2]
        E = Diagonal(sqrt.(op.metric.mass[liquid])) * (op.s.Q[liquid, :] * trace)
        old = Symmetric(N' * (base.M[gas, gas] * N))
        new = Symmetric(N' * (op.M[gas, gas] * N))
        leakage = maximum(eigvals(Symmetric(E' * E), old))
        response = maximum(abs, eigvals(new, old) .- 1)
        return (; leakage, response)
    end

    function plane(c, slope)
        field = c.model.interface
        base = WP.assemble(field; density = (1000.0, 1.0), projection = FluxMimeticProjection(fitted_residual = :geometric))
        op = reframe(base, field)
        invariants(base, op)
        δ = op.s.Q - base.s.Q
        @assert norm(δ, Inf) > 0
        g = [isodd(r) ? slope : 1.0 for r in axes(δ, 1)]
        hydrostatic = norm(δ' * (op.metric.mass .* g), Inf) / maximum(op.metric.mass)
        @assert hydrostatic < 1.0e-11
        raw = gas(base, op, base.s.D * base.lift)
        actual = gas(base, op, base.D)
        @printf("slope %.2f  normal work %.3e  raw leak %.3e  solver leak %.3e  gas |ΔE/E| %.3e\n", slope, hydrostatic, raw.leakage, actual.leakage, actual.response)
        @assert raw.leakage < 1.0e-20 && raw.response < 1.0e-11
        @assert actual.leakage < 1.0e-4 && actual.response < 1.0e-2
        return nothing
    end

    function check()
        for (ρ, compact) in ((1.0, true), (10.0, true), (10.0, false))
            μ = (ρ, 1.0)
            flat = Base.invokelatest(reference, Base.invokelatest(GG.fixture, 16, 0.0, 0.5, 0.0, μ), compact)
            for phase in (compact ? (0.5, 0.25) : (0.37,))
                c = Base.invokelatest(GG.fixture, 16, 0.0, phase, 2.0^-18, μ)
                stock, projected = Base.invokelatest(grazing, c, flat, compact)
                @printf("ρ %.0f  offset %.2f  h² rate defect %.3e → %.3e\n", ρ, phase, stock, projected)
                @assert stock > 1.0e-3 && projected < min(1.0e-4, 0.01 * stock)
            end
        end
        for slope in (0.25, 1.5)
            shape(x, y) = slope * (x - 0.5 - 0.5 / 8) + y - 0.5
            c = Base.invokelatest(G.fixture, 8, shape; μ = (1.0, 1.0), ρ = (1000.0, 1.0))
            Base.invokelatest(plane, c, slope)
        end
        return nothing
    end
    check()
end
end
