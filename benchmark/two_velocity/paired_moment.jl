# Experimental wet-inertia change only. From the project root:
# julia --project=. -t1 benchmark/two_velocity/paired_moment.jl --check
module PairedMoment
using LinearAlgebra, SparseArrays, TwoPhaseAMR, Printf
const TP = TwoPhaseAMR
export reframe

# A square must have four independent free traces. The crossing contributes
# its own b₁ b₂ factor; only the OTHER three apertures enter this support.
function support(s, shared, f, c, p, h)
    t, n = s.topology, length(s.mesh.faces)
    abs(t.spacing[c] - h) <= 64eps() * max(t.spacing[c], h) || return 0.0
    s.V[c, 1] + s.V[c, 2] >= (1 - 8eps()) * h^2 || return 0.0
    λ = min(1.0, s.V[c, p] / h^2)
    for k in 1:4
        g = t.sides[k, c]
        g > 0 && iszero(t.second[k, c]) && !shared[g] || return 0.0
        t.face_cells[1, g] != t.face_cells[2, g] || return 0.0
        g == f && continue
        s.apertures[g] + s.apertures[n + g] >= 1 - 8eps() || return 0.0
        λ = min(λ, s.apertures[g + (p - 1) * n])
    end
    return λ
end

function correction(op, field)
    s = op.s
    t, n = s.topology, length(s.mesh.faces)
    shared = falses(n)
    shared[op.shared] .= true
    flags = TP._mimetic_face_sides!(Int8[], field, t, s.apertures)
    rows, cols, vals = Int[], Int[], Float64[]
    for (f, face) in pairs(s.mesh.faces)
        a, b = s.apertures[f], s.apertures[n + f]
        a > 0 && b > 0 && a + b == 1 && !shared[f] || continue
        i, j = t.face_cells[1, f], t.face_cells[2, f]
        h, d = t.area[f], 3 - face.axis
        for p in 1:2
            q = 3 - p
            λ = min(support(s, shared, f, i, p, h), support(s, shared, f, j, q, h))
            iszero(λ) && continue
            σ = (p == 1) == (flags[f] == TP._MIMETIC_LIQUID_LOW) ? 1 : -1
            w = σ * h^2 * a * b * λ / 2
            r, u = 4(i - 1) + 2(p - 1) + d, 4(j - 1) + 2(q - 1) + d
            x, y = w / s.V[i, p], -w / s.V[j, q]
            # Both squares use uR-uL+vT-vB, not differences of outward
            # velocities. The same sum acts with opposite volume weights.
            for (c, l) in ((i, p), (j, q)), k in 1:4
                slot = t.sides[k, c] + (l - 1) * n
                sign = TP._MIMETIC_OUTWARD[k]
                push!(rows, r, u); push!(cols, slot, slot); push!(vals, sign * x, sign * y)
            end
        end
    end
    isempty(vals) && return nothing
    return dropzeros!(SparseArrays.sparse!(rows, cols, vals, size(s.Q)...))
end

# Apply the diagnostic raw Gram weights ρG only to changed entries. The
# kinetic metric instead uses the true ρV, including on fitted squares.
function gram_change(s, δ)
    rows, cols, vals = Int[], Int[], Float64[]
    for j in axes(δ, 2), k in nzrange(δ, j)
        r = rowvals(δ)[k]
        c, p, d = cld(r, 4), mod1(cld(r, 2), 2), mod1(r, 2)
        for e in 1:2
            w = s.density[p] * s.G[e, d, p, c] * nonzeros(δ)[k]
            iszero(w) && continue
            push!(rows, r - d + e); push!(cols, j); push!(vals, w)
        end
    end
    return SparseArrays.sparse!(rows, cols, vals, size(δ)...)
end

# δ' W (Q + δ/2) plus transpose is exactly the difference of the two
# quadratic forms, with no subtraction of unchanged bulk contributions.
function replace_energy(M, Wδ, mid)
    A = Wδ' * mid
    return dropzeros!(M + (A + A'))
end

"""
    reframe(op, field)

Apply once to a freshly assembled WetProjection endpoint, before setting
up its pressure solver. Return the same operator layout. Only regular,
open, equal-size square pairs without shared normals participate.

Keep the original residual (including donor ties and any fold term) fixed.
The paired VδQ is also the shift of the patch pressure moments; it sums to
zero across the patch, not within each cell. `Rwet` stores the *original*
side moments. Use the retained carrier and D; reassembling carrier_map or
volume from the returned s would lose the patch interpretation or refit folds.
"""
function reframe(op, field)
    δ = correction(op, field)
    isnothing(δ) && return op
    (; s, metric, lift) = op
    mid = s.Q + δ / 2
    raw = replace_energy(s.M, gram_change(s, δ), mid)
    full = replace_energy(metric.M, Diagonal(metric.mass) * δ, mid)
    s = (; s..., Q = dropzeros!(s.Q + δ), M = raw)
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
    const WT = TP.WetTransport

    function translations(s)
        n = length(s.mesh.faces)
        Z = zeros(2n, 4)
        for p in 1:2
            i = ((p - 1) * n + 1):(p * n)
            @views Z[i, (2p - 1):2p] .= s.Z[i, :]
        end
        return Z
    end

    function invariants(base, op)
        s, m = op.s, op.metric
        δ = s.Q - base.s.Q
        # Independent Cartesian translations of each phase. Check moments
        # componentwise for arbitrary data, not just for translations.
        z = norm(δ * translations(s), Inf)
        V = zeros(size(δ, 1), 2)
        for c in axes(s.V, 1), p in 1:2, d in 1:2
            V[4(c - 1) + 2(p - 1) + d, d] = s.V[c, p]
        end
        moment = norm(δ' * V, Inf) / maximum(s.V)
        W = Diagonal(m.mass)
        residual = norm((m.M - s.Q' * W * s.Q) - (base.metric.M - base.s.Q' * W * base.s.Q), Inf) / maximum(m.mass)
        @assert max(z, moment, residual) < 1.0e-11
        @assert isposdef(Symmetric(TP.WetGeometry.restrict(m.M, s.wet)))
        @assert isposdef(Symmetric(op.M))
        return (; z, moment, residual, size = norm(δ, Inf))
    end

    # Compile the fixture, frozen projections and moving solver separately.
    # In particular don't propagate the simulation workspace through a
    # reduction over cases (or through a second complete fixture tuple).
    function grazing(n, shift, phase, μ)
        b = Base.invokelatest(GG.fixture, n, shift, phase, 0.0, μ)
        f0 = -(b.K * b.x)
        Q0 = GG.project(b, f0).Q
        active = [4(i - 1) + 2(p - 1) + d for i in axes(b.op.s.V, 1), p in 1:2, d in 1:2 if b.op.s.V[i, p] * n^2 >= 0.5]
        defect(Q) = maximum(i -> abs(Q[i] - Q0[i]), active)
        last = Inf
        for p in (6, 10, 14, 18)
            c = Base.invokelatest(GG.fixture, n, shift, phase, 2.0^-p, μ)
            op = reframe(c.op, c.model.interface)
            changed = invariants(c.op, op)
            f = -(c.K * c.x)
            @assert f == -(G.stiffness(op, c.model, c.d) * c.x)
            stock = GG.project(c, f)
            paired = GG.project((; op, n, q = c.q, mesh = c.mesh), f)
            load = norm(GG.faces(c, f) - GG.faces(b, f0), Inf)
            last = defect(paired.Q)
            # This signal sees a sign error or a no-op even though those
            # would pass symmetry, the GCL and the unaltered force patch.
            if p == 18 && iszero(shift) && phase > 0
                @assert defect(stock.Q) > 1.0e-2
                @assert last < 0.01 * defect(stock.Q)
            end
            @printf("%2.0f %.2f %.2f %2d  %.3e %.3e %.3e %.3e %.3e\n", μ[1], shift, phase, p, changed.size, load, defect(stock.Q), last, paired.jump)
        end
        flush(stdout)
        return last
    end

    function patch(normal)
        n, μ = 16, (10.0, 1.0)
        nx, ny = normal
        φ(x, y) = nx * (x - 0.5) + ny * (y - 0.5) - 0.31 / n
        c = Base.invokelatest(G.fixture, n, φ; μ, ρ = μ)
        op = reframe(c.op, c.model.interface)
        checks = invariants(c.op, op)
        A = op.D[WP.pressure_rows(op.s, 0), :]
        @assert isposdef(Symmetric(A * (cholesky(Symmetric(op.M)) \ Matrix(A'))))
        K = G.stiffness(op, c.model, c.d)
        nf = length(c.mesh.faces)
        interior(X) = all(t -> 4 / n < t < 1 - 4 / n, X)
        inside = [interior(c.mesh.faces[mod1(slot, nf)].center) for slot in op.slots]
        cells = [interior(TP.cellcenter(c.mesh, r.block, r.i, r.j)) for r in c.q.refs]
        function probe(a, τ, spin)
            x = G.sample(c) do X, Y, p, d
                r = φ(X, Y)
                t = ny * (X - 0.5) - nx * (Y - 0.5)
                ut, un = -a * t + (τ / μ[p] - spin) * r, a * r + spin * t
                d == 1 ? 0.2 + ny * ut + nx * un : -0.4 - nx * ut + ny * un
            end
            pressure = [2a * (μ[1] - μ[2]) * G.fraction(c.q, i) for i in axes(op.s.V, 1)]
            traction = n * norm((K * x - op.D' * pressure)[inside], Inf)
            div = n^2 * norm((op.D * x)[cells], Inf)
            return (; traction, div)
        end
        shear = probe(0.0, 1.0, 0.3)
        jump = probe(0.17, 0.0, 0.0)
        Z = translations(op.s)
        affine = 0.0
        for d in 1:2
            accel = -Z[op.slots, d] / μ[1] - Z[op.slots, d + 2] / μ[2]
            affine = max(affine, n^2 * norm((op.M * accel - op.D' * op.s.points[:, d])[inside], Inf))
        end
        # The paired invariant uses V, not ρV. Measure how the momentum
        # functional itself has changed at contrast, for both directions.
        boost = op.s.Z[op.slots, :]
        dP = (op.M - c.op.M) * boost
        δ = op.s.Q - c.op.s.Q
        expected = op.lift' * (δ' * (op.metric.mass .* (op.s.Q * (op.lift * boost))))
        @assert norm(dP - expected, Inf) < 1.0e-12
        println("PATCH ", (; normal, checks, shear, jump, affine, momentum_change = n^2 * norm(dP, Inf)))
        @assert max(shear.traction, shear.div, jump.traction, jump.div, affine) < 1.0e-10
        return checks.size
    end

    # Both endpoints of an actual split WY sweep, with a translating wave
    # on a torus so that both translations are admissible. Test GCL on all
    # four independent phase boosts before any lifting/normal identification.
    function moving()
        n, μ = 16, (10.0, 1.0)
        φ(x, y) = abs(y - 0.5 - 0.27 / n * sinpi(2 * (x - 0.25 / n))) - 0.25
        c = Base.invokelatest(G.fixture, n, φ; μ, ρ = μ, periodic = (true, true))
        field = c.model.interface
        state = TP._two_velocity_flow_workspace!(c.phase, c.model)
        w, wy = state.projection_workspace, state.advection
        old = reframe(c.op, field)
        u = old.s.Z * [0.4, 0.6]
        dt = 0.16 / n
        TP._aperture_carrier!(w.carrier, old, u)
        TP._subtract_slip_curl!(w.circulation, w.carrier, old, field, u)
        # The public WY entry prepares and freezes its time-step-start
        # apertures. The internal substep assumes the flow CFL guard did so.
        advect!(field, w.carrier, dt, wy; sweep_order = (1, 2))
        TP._restore_slip_curl!(wy, w.circulation.z, dt)
        base = TP._aperture_operator!(state)
        op = reframe(base, field)
        births = length(setdiff(op.s.wet, old.s.wet))
        losses = length(setdiff(old.s.wet, op.s.wet))
        @assert min(births, losses) > 0
        @assert norm(old.s.Q - c.op.s.Q, Inf) > 0 && norm(op.s.Q - base.s.Q, Inf) > 0
        TP._wet_pressure_setup!(state.projection_solver, w.solvers.pressure, op, w.solvers.columns.scratch)
        flux = wy.liquid_flux, wy.gas_flux
        C = WT.transport(old.s, op.s, old.metric, op.metric, flux)
        Δ = op.metric.M - old.metric.M
        gcl = norm((C + Δ) * translations(op.s), Inf)
        _, source, mid, _ = WT.transport_maps(old.s, op.s, old.metric, op.metric, flux)
        energy = norm(C + C' + Δ + mid' * Diagonal(source) * mid, Inf)
        v = TP._aperture_transport(old, op, wy, u, w.solvers, 500)
        drift = maximum(i -> abs(v[i] - u[i]), op.s.wet)
        println("MOVING ", (; births, losses, gcl, energy, drift))
        @assert max(gcl, energy) < 1.0e-11 && drift < 1.0e-7
        return nothing
    end

    function check()
        println("μ₁ shift phase p |δQ| ΔF ΔQdot(stock) ΔQdot(paired) jump(paired); ∞ errors vs stock flat, majority h²-scaled rates")
        flush(stdout)
        worst = 0.0
        for ρ in (1.0, 10.0), shift in (0.0, 0.31), phase in (0.0, 0.25, 0.5)
            defect = Base.invokelatest(grazing, 16, shift, phase, (ρ, 1.0))
            worst = max(worst, defect)
        end
        println("Largest paired majority defect at ε/h = 2^-18: ", worst)
        @assert worst < 1.0e-4
        flush(stdout)
        change = 0.0
        for normal in ((0.6, 0.8), (-0.6, 0.8), (0.8, 0.6), (0.8, -0.6))
            change = max(change, Base.invokelatest(patch, normal))
            flush(stdout)
        end
        @assert change > 0
        Base.invokelatest(moving)
        return nothing
    end
    check()
end
end
