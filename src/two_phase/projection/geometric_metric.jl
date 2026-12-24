"""
Build the volume-compatible inertia and projection for
`GeometricMimeticProjection` on uniform meshes without solids. Internal
interface moments retain the original Weymouth–Yue volume carrier.
"""
module GeometricMetric
using LinearAlgebra, SparseArrays
import ..TwoPhaseAMR as TP
using ..TwoPhaseAMR: cellcenter
const WetProjection = TP.WetProjection
const BentCut = TP.BentCut
const LM = WetProjection.LocalMetric
const WG = LM.WetGeometry

# Surplus normal flux on one side of a bent interface, relative to the
# extension of the outer sides' constant vector. Reversing the interface
# normal reverses both facet normals, not the order of the facets.
function bend(s, c, cut, segments = ntuple(k -> WG.side(s, c, k), 4))
    h = s.topology.spacing[c]
    a, b, v = collect(cut.a), collect(cut.b), collect(cut.vertex)
    # Follow the positive liquid boundary, not a coordinate ordering that
    # would flip at vertical chords. Relabelling reverses z and the arm.
    η = [h * sum(seg.aperture * seg.normal[d] for seg in segments) for d in 1:2]
    rotate(d) = h .* [d[2], -d[1]]
    e1, e2 = rotate(v - a), rotate(b - v)
    @assert norm(e1 + e2 + η) < 1.0e-12 * h
    # Each facet takes a share of the total closing flux by length. The
    # remaining equal-and-opposite flux is an independent first moment.
    ω = norm(e1) / (norm(e1) + norm(e2))
    m1, m2 = (a + v) .* (h / 2), (v + b) .* (h / 2)
    return (; e1, e2, ω, point = ω * m1 + (1 - ω) * m2, arm = m1 - m2)
end

# Build the actual closed polygon Gram block, not a rescaling of the old one.
# F maps local unknowns to integrated outward fluxes; Y lifts a constant
# Cartesian velocity to those fluxes. The last two rows are internal facets.
function polygon_block(s, c, p, g, segments)
    h = s.topology.spacing[c]
    offset = (p - 1) * length(s.mesh.faces)
    sides = view(s.topology.sides, :, c)
    keys = [k for k in 1:4 if TP._mimetic_wetted(segments[k], p) > 0]
    # Keep wall columns in the local block; zero denotes a prescribed
    # normal, not a velocity slot in the global system.
    slots = [sides[k] > 0 ? sides[k] + offset : 0 for k in keys]
    m = length(slots)
    F = zeros(m + 2, m + 1)
    Y, R = zeros(m + 2, 2), zeros(m + 2, 2)
    N = zeros(m, 2)
    for (i, k) in pairs(keys)
        d = iseven(k) ? 1 : 2
        l = h * TP._MIMETIC_OUTWARD[k] * TP._mimetic_wetted(segments[k], p)
        F[i, i] = l
        N[i, d] = 1
        Y[i, d] = l
        midpoint = TP._mimetic_segment_parts(segments[k])[p + 1]
        R[i, :] .= h .* midpoint .- g.point
    end
    sign = p == 1 ? 1.0 : -1.0
    Y[end - 1, :] .= sign .* g.e1
    Y[end, :] .= sign .* g.e2
    R[end - 1, :] .= (1 - g.ω) .* g.arm
    R[end, :] .= -g.ω .* g.arm
    # q₁ = -ω sum(f_outer) + d⋅U + scale*z, q₂ = -sum(f_outer) - q₁.
    # U=N† u on the outer wet faces; z=0 for every constant velocity.
    d = sign * (g.e1 - g.ω * (g.e1 + g.e2))
    counts = vec(sum(N; dims = 1))
    all(>(0), counts) || error("missing polygon normal direction: cell=$c, phase=$p")
    dU = N * (d ./ counts)
    normal = diag(view(F, 1:m, 1:m))
    F[end - 1, 1:m] .= dU .- g.ω .* normal
    F[end, 1:m] .= -dU .- (1 - g.ω) .* normal
    V = s.V[c, p]
    # Scale z as its contribution to the reconstructed velocity. A flux
    # scaled by h instead would give Q entries of order 1/α on thin strips.
    scale = V / norm(g.arm)
    F[end - 1, end], F[end, end] = scale, -scale
    @assert norm(Y' * R - V * I, Inf) < 1.0e-12 * h^2
    @assert norm(F[:, 1:m] * N - Y, Inf) < 1.0e-12 * h
    Q = R' * F / V
    # Use the projected residual as a square to avoid cancellation.
    residual = F - Y * (Y \ F)
    M = s.density[p] * (V * (Q' * Q) + residual' * residual / 2)
    # This additional velocity-deviation penalty is zero on translations.
    M[end, end] += s.density[p] * V
    @assert isposdef(Symmetric(M))
    return (; slots, M, Q, first = [dU; scale])
end

# Fixed padded numbering for time slabs. Active modes only are solved for.
# A phase slot is either a wet face or an internal flux deviation z. Pure
# outer cells and the wet donor ties are identical to the native geometry.
function assemble(field; density = (1.0, 0.001), mode = :polygon)
    mode in (:polygon, :moment, :mixed) || throw(ArgumentError("unknown geometry mode"))
    s = WG.face_geometry(field, density)
    t, mesh = s.topology, s.mesh
    nf, nc = length(mesh.faces), size(s.V, 1)
    # Reserve separate labels for polygon and virtual moments. They are
    # different state variables; transitioning between them requires transfer.
    virtual_offset = 2nf + (mode === :moment ? 0 : 2nc)
    # A Cartesian mean and a deviation have different translation lifts.
    # Never reuse one label for both as the wet normal span changes.
    mean_offset = virtual_offset + 4nc
    total = mode === :polygon ? virtual_offset : mean_offset + 4nc
    extra = Int[]
    mi, mj, mv = Int[], Int[], Float64[]
    qi, qj, qv = Int[], Int[], Float64[]
    ri, rj, rv = Int[], Int[], Float64[]
    points = zeros(nc, 2)
    multipliers = NTuple{2, Float64}[]
    geom = BentCut.geometry(field, t, s.apertures, s.flags, s.identified, s.refs, s.walls)
    Z = [s.Z; zeros(total - 2nf, 2)]
    for i in (mean_offset + 1):total
        Z[i, mod1(i, 2)] = 1
    end
    polygons = virtual = 0
    if mode === :polygon && !isempty(geom.rejected)
        throw(ArgumentError("shared traces do not admit this two-facet closure: $(geom.rejected)"))
    end
    function add!(i, j, v)
        iszero(v) && return
        push!(mi, i); push!(mj, j)
        return push!(mv, v)
    end
    function test!(i, j, v)
        iszero(v) && return
        push!(ri, i); push!(rj, j)
        return push!(rv, v)
    end
    # Pure cells use the uncut half-cell diagonal. For mixed representations
    # replace the cell blocks individually; ties are added only once below.
    inertia = zeros(2nf)
    segments = Vector{TP._MimeticSegment{Float64}}(undef, 4)
    for (c, ref) in pairs(s.refs)
        faces = view(t.sides, :, c)
        h = t.spacing[c]
        center = cellcenter(mesh, ref.block, ref.i, ref.j)
        points[c, :] .= center
        if geom.reasons[c] == :pure
            p = iszero(s.V[c, 1]) ? 2 : 1
            for f in faces
                f > 0 || continue
                slot = f + (p - 1) * nf
                add!(slot, slot, density[p] * h^2 / 2)
                inertia[slot] += density[p] * h^2 / 2
                push!(qi, 4(c - 1) + 2(p - 1) + mesh.faces[f].axis)
                push!(qj, slot); push!(qv, 0.5)
            end
            continue
        end
        for k in 1:4
            segments[k] = WG.side(s, c, k)
        end
        start = length(multipliers)
        if mode !== :moment && !isnothing(geom.cells[c])
            polygons += 1
            g = bend(s, c, geom.cells[c], segments)
            points[c, :] .= center .+ g.point
            push!(multipliers, Tuple(-g.arm))
            for p in 1:2
                b = polygon_block(s, c, p, g, segments)
                z = 2nf + 2(c - 1) + p
                push!(extra, z)
                cols = [b.slots; z]
                for (j, f) in pairs(cols)
                    iszero(f) && continue
                    test!(start + 1, f, b.first[j])
                    f <= 2nf && (inertia[f] += b.M[j, j])
                    for d in 1:2
                        push!(qi, 4(c - 1) + 2(p - 1) + d); push!(qj, f); push!(qv, b.Q[d, j])
                    end
                    for (i, k) in pairs(cols)
                        iszero(k) || add!(k, f, b.M[i, j])
                    end
                end
            end
        else
            # Algebraic alternative: retain both Cartesian components of
            # ∫Γ (x−x*) u⋅n. This is a moment space, NOT a fitted polygon.
            # Iπ = Vπ(Qπ u + zπ) − Rπ' Oπ u; impose I₁ + I₂ = 0.
            virtual += 1
            x, y, _, _ = TP._mimetic_pressure_point(segments)
            point = (x, y)
            points[c, :] .+= h .* point
            push!(multipliers, (-h, 0.0), (0.0, -h))
            for p in 1:2
                V = s.V[c, p]
                rows = (4(c - 1) + 2p - 1):(4(c - 1) + 2p)
                signed_lengths = [
                    h * TP._MIMETIC_OUTWARD[k] * TP._mimetic_wetted(segments[k], p)
                        for k in 1:4
                ]
                valid = .!iszero.(signed_lengths)
                outer = [faces[k] > 0 && valid[k] ? faces[k] + (p - 1) * nf : 0 for k in 1:4]
                N = zeros(4, 2)
                for k in 1:4
                    N[k, iseven(k) ? 1 : 2] = valid[k]
                end
                counts = vec(sum(N; dims = 1))
                U = N' ./ max.(counts, 1) # pseudoinverse of the coordinate normals
                for k in 1:4
                    iszero(outer[k]) && continue
                    midpoint = TP._mimetic_segment_parts(segments[k])[p + 1]
                    for d in 1:2
                        r = signed_lengths[k] * (midpoint[d] - point[d])
                        test!(start + d, outer[k], V * U[d, k] / h - r)
                    end
                end
                iszero(V) && continue
                labels = [rows[d] + (iszero(counts[d]) ? mean_offset : virtual_offset) for d in 1:2]
                cols = [outer; labels]
                append!(extra, labels)
                R = [U I(2)]
                residual = Diagonal(valid) - N * U
                P = density[p] * V * (R' * R)
                P[1:4, 1:4] .+= (density[p] * h^2 / 2) .* (residual' * residual)
                for d in 1:2
                    # An unmeasured mean already has inertia ρV. Penalise
                    # only deviations from an available outer trace.
                    iszero(counts[d]) || (P[4 + d, 4 + d] += density[p] * h^2)
                    test!(start + d, cols[4 + d], V / h)
                    for (k, f) in pairs(cols)
                        (iszero(f) || iszero(R[d, k])) && continue
                        push!(qi, rows[d]); push!(qj, f); push!(qv, R[d, k])
                    end
                end
                for (i, f) in pairs(cols)
                    iszero(f) && continue
                    f <= 2nf && (inertia[f] += P[i, i])
                    for (j, g) in pairs(cols)
                        iszero(g) || add!(f, g, P[i, j])
                    end
                end
            end
        end
    end
    mass = [s.V[c, p] * density[p] for c in 1:nc for p in 1:2 for _ in 1:2]
    Q = sparse(qi, qj, qv, 4nc, total)
    WG.ties!(add!, mesh, t, s.apertures, density, inertia)
    M = sparse(mi, mj, mv, total, total)
    dropzeros!(M); dropzeros!(Q)
    J = sparse(ri, rj, rv, length(multipliers), total)
    # Only the Cartesian faces carry mass between cells. Last cell fixes
    # the gauge; the preceding moment multipliers stay unconstrained.
    slots = [setdiff(s.wet, s.grid .+ nf); extra]
    copycols = searchsortedfirst.(Ref(slots), s.grid)
    lift = sparse([slots; s.grid .+ nf], [eachindex(slots); copycols], ones(length(s.wet) + length(extra)), total, length(slots))
    carrier = lift[1:2nf, :]
    D = [J * lift; s.D * carrier]
    full = (; mesh, topology = t, density, s.V, s.wet, s.grid, s.D, Q, Z, points)
    metric = (; M, mass, T = spzeros(total, total))
    A = lift' * M * lift
    @assert isposdef(Symmetric(A))
    return (;
        s = full, metric, inertia = metric.M, lift, slots, shared = s.grid, M = A, D, carrier, J, multipliers, mode,
        polygons, virtual, reasons = geom.reasons,
    )
end

function project(op, u)
    nf = 2length(op.s.mesh.faces)
    # Face-only initial data mean zero unresolved flux deviation. Never
    # reset the internal state when advancing an already assembled solution.
    v = length(u) == nf ? [u; zeros(size(op.lift, 1) - nf)] : u
    result = WetProjection.project(op, v)
    m = size(op.J, 1)
    return (; result..., p = result.p[(m + 1):end], moment = result.p[1:m])
end

end
