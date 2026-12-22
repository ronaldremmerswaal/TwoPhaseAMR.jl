"""
Density-weighted paired kinetic inertia for [`FluxMimeticProjection`](@ref TwoPhaseAMR.FluxMimeticProjection).

The optional `paired_inertia=true` refinement pairs the two phase traces
across a split face whose aperture divides the opening.  It adds the
zero-mean moment correction of the wet reconstruction, weighted by the
physical phase volumes and densities, to both the diagnostic Gram metric and
the kinetic metric.  The opposite momentum sums cancel in the pressure
pairing; the carrier, divergence and lift are unchanged.

The construction only applies to regular, open, equal-size square pairs
without identified shared normals.  Every other face keeps the unmodified
operator locally.  The full metric is updated through the mean of the two
endpoint metrics, so an exact translation of either phase remains in the
kernel of the coupled change and the metric stays positive definite.
"""
module PairedInertia
using LinearAlgebra, SparseArrays
import ..TwoPhaseAMR as TP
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

# Sum the two aperture normals before taking the tangent. The signed
# liquid-minus-gas form reverses under phase exchange, leaving tt' unchanged.
function tangent(s, i, j, h)
    n = length(s.mesh.faces)
    nx, ny = 0.0, 0.0
    for c in (i, j), k in 1:4
        f = s.topology.sides[k, c]
        f > 0 || continue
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
        i > 0 && j > 0 && i != j || continue
        h, d = t.area[f], 3 - face.axis
        for p in 1:2
            q = 3 - p
            λ = min(support(s, shared, f, i, p, h), support(s, shared, f, j, q, h))
            iszero(λ) && continue
            a, b = p == 1 ? (l, g) : (g, l)
            σ = (p == 1) == (flags[f] == TP._MIMETIC_LIQUID_LOW) ? 1 : -1
            r, u = 4(i - 1) + 2(p - 1), 4(j - 1) + 2(q - 1)
            τ = tangent(s, i, j, h)
            iszero(τ[d]) && continue
            Vi, Vj = s.V[i, p], s.V[j, q]
            α, β = s.density[p] * b * Vj, s.density[q] * a * Vi
            denominator = α + β
            isfinite(denominator) && denominator > 0 || continue
            scale = σ * h * λ * τ[d] / (2 * denominator)
            x, y = scale / Vi, -scale / Vj
            isfinite(x) && isfinite(y) || continue
            phase!(rows, cols, vals, s, i, j, a, b, p, i, r, u, α * x, α * y, τ)
            phase!(rows, cols, vals, s, i, j, a, b, q, j, r, u, -β * x, -β * y, τ)
        end
    end
    isempty(vals) && return nothing
    δ = dropzeros!(SparseArrays.sparse!(rows, cols, vals, size(s.Q)...))
    all(isfinite, nonzeros(δ)) || return nothing
    return δ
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

# Adds Wδ'Q̃ + Q̃'Wδ with Q̃ = Q + δ, i.e. the change of the quadratic form plus
# one extra positive semidefinite δ'Wδ (as in the validated research operator
# benchmark/two_velocity/projected_moment.jl). The extra term vanishes on
# translations, so GCL and the pressure pairing are unaffected.
function replace_energy(M, Wδ, Q̃)
    A = Wδ' * Q̃
    return dropzeros!(M + (A + A'))
end

"""
    reframe(op, field)

Apply once to a freshly assembled wet projection endpoint.  Returns the same
operator layout and leaves the carrier, divergence and lift unchanged.  Only
regular, open, equal-size square pairs without shared normals participate;
all other cells keep their original operator.
"""
function reframe(op, field)
    δ = correction(op, field)
    isnothing(δ) && return op
    (; s, metric, lift) = op
    Q = dropzeros!(s.Q + δ)
    raw = replace_energy(s.M, gram_change(s, δ), Q)
    full = replace_energy(metric.M, Diagonal(metric.mass) * δ, Q)
    s = (; s..., Q, M = raw)
    metric = (; metric..., M = full)
    M = dropzeros!(lift' * (full * lift))
    return (; op..., s, metric, M)
end
end
