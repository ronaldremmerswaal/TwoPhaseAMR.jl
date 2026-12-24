"""
Assemble the phase apertures, face moments and local velocity reconstructions
used by the aperture-based projections. Liquid and gas traces remain separate
until the projection identifies shared normal velocities.
"""
module WetGeometry

using LinearAlgebra, SparseArrays
import ..TwoPhaseAMR as TP
export assemble

# Conversion scratch never aliases the CSC output.
struct SparseScratch
    last::Vector{Int}
    rowptr::Vector{Int}
    col::Vector{Int}
    val::Vector{Float64}
end
SparseScratch() = SparseScratch(Int[], Int[], Int[], Float64[])

assemble_csc!(::Nothing, I, J, V, m, n) = SparseArrays.sparse!(I, J, V, m, n)
function assemble_csc!(w::SparseScratch, I, J, V, m, n)
    entries = length(V)
    return SparseArrays.sparse!(
        I, J, V, m, n, +, resize!(w.last, n), resize!(w.rowptr, m + 1),
        resize!(w.col, entries), resize!(w.val, entries), I, J, V
    )
end

# sparse! owns all three triplet vectors. Reclaim them only from an expired
# endpoint or an intermediate whose last consumer has finished.
triplets(::Nothing) = (Int[], Int[], Float64[])
triplets(A) = (empty!(A.colptr), empty!(rowvals(A)), empty!(nonzeros(A)))

Base.@kwdef mutable struct AssemblyScratch
    Qt::SparseMatrixCSC{Float64, Int} = spzeros(0, 0)
    correction::Tuple{Vector{Int}, Vector{Int}, Vector{Float64}} = triplets(nothing)
    bulk::BitVector = falses(0)
    refs::Vector{TP.CellRef} = TP.CellRef[]
    product::SparseMatrixCSC{Float64, Int} = spzeros(0, 0)
    full::SparseMatrixCSC{Float64, Int} = spzeros(0, 0)
    index::Vector{Int} = Int[]
end

# Short columns: scatter each contribution in inner-index order and let
# sparse! sort and sum duplicates, including structural zeros.
function product!(previous, A, B, scratch)
    I, J, V = triplets(previous)
    entries = sum(i -> length(nzrange(A, i)), rowvals(B); init = 0)
    resize!(I, entries)
    resize!(J, entries)
    resize!(V, entries)
    p = 0
    @inbounds for j in axes(B, 2), k in nzrange(B, j)
        b = nonzeros(B)[k]
        for l in nzrange(A, rowvals(B)[k])
            p += 1
            I[p] = rowvals(A)[l]
            J[p] = j
            V[p] = nonzeros(A)[l] * b
        end
    end
    return assemble_csc!(scratch, I, J, V, size(A, 1), size(B, 2))
end

# Sparse two-vector indexing can binary-search every selected row in
# every column. Select each row and column once, preserving slot order.
function restrict(A, slots, previous = nothing, index = Int[])
    if !issorted(slots)
        selector = sparse(slots, eachindex(slots), 1.0, size(A, 1), length(slots))
        return selector' * A * selector
    end
    fill!(resize!(index, size(A, 1)), 0)
    capacity = 0
    for (i, j) in pairs(slots)
        index[j] = i
        capacity += length(nzrange(A, j))
    end
    n = length(slots)
    ptr, rows, values = isnothing(previous) ? (Int[], Int[], eltype(A)[]) : triplets(previous)
    resize!(ptr, n + 1)
    resize!(rows, capacity)
    resize!(values, capacity)
    ptr[1] = 1
    count = 0
    for (i, j) in pairs(slots)
        for k in nzrange(A, j)
            row = index[rowvals(A)[k]]
            iszero(row) && continue
            count += 1
            rows[count] = row
            values[count] = nonzeros(A)[k]
        end
        ptr[i + 1] = count + 1
    end
    return SparseMatrixCSC(n, n, ptr, resize!(rows, count), resize!(values, count))
end

# Confidence in the layers at slot `i`: one that has just become wet had no layer yet, its
# partner `j` had. Zero in a formulation without layers (`nothing`) and where no layer is
# known (empty).
_layer_share(confidence, i, j) =
    isnothing(confidence) || isempty(confidence) ? 0.0 : max(confidence[i], confidence[j])

# Inertia of the wet parts below half an aperture relative to the largest face of their phase
# nearby. It fades with the `confidence` in the layers: parts of a layer have a velocity of
# their own, and to hold them back would damp the waves that the layer feeds. Returns the
# ties `(slot, partner, weight without a layer, weight)` of a formulation with layers.
function ties!(add!, mesh, topology, apertures, density, inertia = nothing; confidence = nothing)
    n = length(mesh.faces)
    ties = Tuple{Int, Int, Float64, Float64}[]
    for p in 1:2
        slot(g) = g + (p - 1) * n
        for (f, face) in pairs(mesh.faces)
            i = slot(f)
            a = apertures[i]
            a > 0 || continue
            j = 0
            if a < 0.5
                ring = TP._mimetic_face_ring(topology, f, face.axis)
                larger(g) = g > 0 && apertures[slot(g)] > a + 1.0e-12
                other(g) = g > 0 && g != f && apertures[slot(g)] > 0
                j = TP._mimetic_donor(topology, mesh, ring, slot, larger, apertures)
                j == 0 && (j = TP._mimetic_donor(topology, mesh, ring, slot, other, apertures))
            end
            mass = density[p] * topology.area[f]^2
            if j == 0
                isnothing(inertia) || inertia[i] > 1.0e-12 * mass ||
                    error("wet value requires lumping: face=$f phase=$p aperture=$a")
                continue
            end
            full = (1 - 2a) * TP._MIMETIC_TIE_BETA * mass
            w = (1 - _layer_share(confidence, i, j)) * full
            isnothing(confidence) || push!(ties, (i, j, full, w))
            add!(i, i, w); add!(j, j, w)
            add!(i, j, -w); add!(j, i, -w)
        end
    end
    return ties
end

"""Wet slots of layers below half an aperture, each with the largest face of the same phase
nearby as partner (the donor rule of `ties!`) and a stiffness: `(slot, partner,
stiffness)`. A sliver of a layer has no velocity of its own: relative to its partner it
moves with the layer. The stiffness grows like `(SLIVER / a)^4` from zero at one half, per
density and cell area. There must be no threshold, where faces of almost equal aperture
would be treated differently. It is proportional to the `confidence` in the layers at the
slot: without a layer the difference to the partner is not known, and to take it away in
every step would cost its energy. There the sliver has the inertia of `ties!`."""
function slivers(s, confidence)
    n = length(s.mesh.faces)
    pairs = Tuple{Int, Int, Float64}[]
    (isnothing(confidence) || isempty(confidence)) && return pairs
    for i in s.wet
        a = s.apertures[i]
        a < 0.5 || continue
        f, p = mod1(i, n), cld(i, n)
        slot(g) = g + (p - 1) * n
        ring = TP._mimetic_face_ring(s.topology, f, s.mesh.faces[f].axis)
        larger(g) = g > 0 && s.apertures[slot(g)] > a
        j = TP._mimetic_donor(s.topology, s.mesh, ring, slot, larger, s.apertures)
        j == 0 && continue
        stiffness = _layer_share(confidence, i, j) * (min(SLIVER / a, 30.0)^4 - (2 * SLIVER)^4)
        stiffness > 0 && push!(pairs, (i, j, stiffness * s.density[p] * s.topology.area[f]^2))
    end
    return pairs
end
const SLIVER = 0.05

function sliver_stiffness(pairs, n)
    rows, cols, values = Int[], Int[], Float64[]
    for (i, j, w) in pairs
        append!(rows, (i, j, i, j)); append!(cols, (i, j, j, i)); append!(values, (w, w, -w, -w))
    end
    return sparse(rows, cols, values, n, n)
end

# Like the native mimetic assembly, use the cell's PLIC vote to orient
# each wall trace. Its geometry participates even though its flux is zero.
function wall_traces(field)
    faces = field.mesh.boundary_faces
    aperture = Vector{Float64}(undef, length(faces))
    low = Vector{Bool}(undef, length(faces))
    for (i, face) in pairs(faces)
        a, b = TP._phase_boundary_face_apertures(field, i)
        aperture[i] = a
        low[i] = a > 0 && b > 0 && first(
            TP._mimetic_trace_vote(
                field, face.cell, face.axis, face.side > 0 ? 0.5 : -0.5, (-0.5, 0.5)
            )
        ) > 0
    end
    return (; aperture, low)
end

"""Shared wet traces and divergence, independent of kinetic metric."""
function face_geometry(
        field, density; adaptive = false, topology = nothing, scratch = nothing,
        previous = nothing, work = nothing
    )
    mesh = field.mesh
    adaptive || isnothing(field.geometry) || throw(ArgumentError("unobstructed mesh required"))
    length(density) == 2 && all(x -> isfinite(x) && x > 0, density) || throw(ArgumentError("invalid densities"))
    TP._mimetic_topology_current(topology, mesh) || (topology = TP._mimetic_topology(mesh))
    adaptive || allequal(topology.spacing) || throw(ArgumentError("uniform mesh required"))
    n, nc = length(mesh.faces), length(topology.spacing)
    liquid, gas = TP._current_phase_face_apertures!(field)
    refs = isnothing(work) ? TP._cell_references(mesh) : TP._cached_cell_references!(work.refs, mesh)
    solid = isnothing(field.geometry) ? nothing : TP._mimetic_solid_data!(
            TP._MimeticSolidData(Float64), field, field.geometry, refs, true
        )
    flags = TP._mimetic_face_sides!(Int8[], field, topology, liquid)
    identified = TP._mimetic_gridline_faces!(Int8[], field)
    grid = findall(!iszero, identified)
    apertures = isnothing(previous) ? vcat(liquid, gas) : previous.apertures
    if !isnothing(previous)
        copyto!(apertures, 1, liquid, 1, n)
        copyto!(apertures, n + 1, gas, 1, n)
    end
    if !isnothing(solid)
        for f in 1:n
            if iszero(solid.cell_open[topology.face_cells[1, f]]) ||
                    iszero(solid.cell_open[topology.face_cells[2, f]])
                solid.open[f] = apertures[f] = apertures[n + f] = 0
            end
        end
    end
    for f in grid
        apertures[f] = apertures[n + f] = isnothing(solid) ? 1.0 : solid.open[f]
    end
    wet = isnothing(previous) ? Int[] : empty!(previous.wet)
    for i in eachindex(apertures)
        apertures[i] > 0 && push!(wet, i)
    end
    Z = isnothing(previous) ? zeros(2n, 2) : fill!(previous.Z, 0)
    for (f, face) in pairs(mesh.faces)
        Z[f, face.axis] = Z[n + f, face.axis] = 1
    end
    rows, cols, values = triplets(isnothing(previous) ? nothing : previous.D)
    resize!(rows, 2length(wet))
    resize!(cols, length(rows))
    resize!(values, length(rows))
    for (j, i) in pairs(wet)
        f = mod1(i, n)
        area = topology.area[f] * apertures[i] * (iszero(identified[f]) ? 1.0 : 0.5)
        rows[2j - 1] = topology.face_cells[1, f]
        rows[2j] = topology.face_cells[2, f]
        cols[2j - 1] = cols[2j] = i
        values[2j - 1] = area
        values[2j] = -area
    end
    D = assemble_csc!(scratch, rows, cols, values, nc, 2n)
    V = isnothing(previous) ? zeros(nc, 2) : fill!(previous.V, 0)
    for (c, ref) in pairs(refs)
        area = topology.spacing[c]^2 * (isnothing(solid) ? 1.0 : solid.cell_open[c])
        iszero(area) && continue
        fraction = TP._conditional_fraction(field, ref)
        V[c, 1], V[c, 2] = area * fraction, area * (1 - fraction)
    end
    return (;
        mesh, topology, refs, V, density, wet, D, Z, grid, apertures, flags, identified,
        solid, walls = wall_traces(field),
    )
end

function side(s, c, k)
    f = s.topology.sides[k, c]
    return TP._mimetic_segment(
        Float64, k, 0.0, 1.0, f, c, s.topology,
        (; liquid_aperture = s.apertures), s.flags, s.walls.aperture, s.walls.low, s.identified
    )
end

# Walk in boundary order for the solid chords, not in topology storage order.
function cell_segments!(segments, faces, s, c, cap)
    empty!(segments)
    empty!(faces)
    t = s.topology
    for k in 1:4
        low, high = t.sides[k, c], t.second[k, c]
        count = iszero(high) ? 1 : 2
        for j in 1:count
            f = count == 1 || (j == 1) == TP._MIMETIC_STARTS_LOW[k] ? low : high
            push!(faces, f)
            push!(
                segments, TP._mimetic_segment(
                    Float64, k, (j - 1) / count, j / count, f, c, t,
                    (; liquid_aperture = s.apertures), s.flags, s.walls.aperture, s.walls.low,
                    s.identified, s.solid
                )
            )
        end
    end
    fluid = nothing
    if !isnothing(s.solid) && any(seg -> seg.open < 1, segments)
        fluid = TP._mimetic_add_solid_edge!(segments, faces, s.solid, c)
        if all(seg -> seg.aperture == seg.open, segments) || all(seg -> iszero(seg.aperture), segments)
            return s.solid.centroid_x[c], s.solid.centroid_y[c], 0.0, 0.0
        end
    end
    # Nearly cancelling aperture normals can put the symmetry line many
    # cells away. G may still be positive, but Q = G⁻¹Rᵀ then extrapolates
    # the face data and its error enters the VOF inertia quadratically.
    # Choose the local point before forming both Rwet and the fitted block.
    return TP._mimetic_pressure_point(segments, cap, fluid; require_local = true)
end

# A missing component has no local moment. Use the best same-phase trace
# across a neighbouring cell, never an absent phase or a prescribed wall.
function donor(s, c, offset, d)
    t = s.topology
    low, high = 3 - d, 5 - d
    (t.sides[low, c] < 0 || t.sides[high, c] < 0) && return 0
    best, aperture = 0, 0.0
    for k in 1:4, f in (t.sides[k, c], t.second[k, c])
        f > 0 || continue
        !isnothing(s.solid) && iszero(s.solid.open[f]) && continue
        r = t.face_cells[1, f] == c ? t.face_cells[2, f] : t.face_cells[1, f]
        for l in (low, high), g in (t.sides[l, r], t.second[l, r])
            g > 0 || continue
            a = s.apertures[offset + g]
            if a > aperture
                best, aperture = offset + g, a
            end
        end
    end
    return best
end

# G = N'R includes all prescribed normals. For defective or singular
# moments use R = N and the orthogonal normal projection P = N G⁺ N'.
# The resulting block is P + (I-P)/2, also for oblique solid edges. With the
# wet `lengths` L of the sides use R = L N instead and the block R G⁺ R' +
# (L - R G⁺ R')/2: a side of vanishing length then has vanishing inertia. This
# is also the block of a cell whose apertures do not match its moments, seen
# from Q = G⁻¹R': the weights of its faces add up to one, and for a straight
# interface their magnitudes to two at most, but beyond without bound.
function gram!(B, block, R, sides, m, segments, consistent, lengths = nothing)
    for fit in (false, true)
        !fit && !consistent && continue
        fill!(B, 0)
        for i in 1:m
            x, y = segments[sides[i]].normal
            if fit
                l = isnothing(lengths) ? 1.0 : lengths[i]
                R[i, 1], R[i, 2] = l * x, l * y
            end
            for d in 1:2
                B[1, d] += x * R[i, d]
                B[2, d] += y * R[i, d]
            end
        end
        a, b, d = B[1, 1], (B[1, 2] + B[2, 1]) / 2, B[2, 2]
        λ1, λ2, co, si = TP._mimetic_symmetric_eigen(a, b, d)
        if !fit && (λ1 <= 1.0e-10 || abs(B[1, 2] - B[2, 1]) > 1.0e-12 * λ1)
            continue
        end
        B[1, 2] = B[2, 1] = b
        if λ1 > 1.0e-10 * (isnothing(lengths) ? 1.0 : λ2)
            Δ = a * d - b^2
            xx, xy, yy = d / Δ, -b / Δ, a / Δ
        elseif iszero(b)
            xx, xy, yy = iszero(a) ? 0.0 : inv(a), 0.0, iszero(d) ? 0.0 : inv(d)
        else
            xx, xy, yy = co^2 / λ2, co * si / λ2, si^2 / λ2
        end
        if !fit && !isnothing(lengths)
            wx = wy = 0.0
            for i in 1:m
                wx += abs(xx * R[i, 1] + xy * R[i, 2])
                wy += abs(xy * R[i, 1] + yy * R[i, 2])
            end
            max(wx, wy) > 3 && continue
        end
        if fit
            for i in 1:m, j in i:m
                x, y = R[i, 1], R[i, 2]
                P = (xx * x + xy * y) * R[j, 1] + (xy * x + yy * y) * R[j, 2]
                l = isnothing(lengths) ? 1.0 : lengths[i]
                block[i, j] = block[j, i] = ((i == j) * l + P) / 2
            end
        end
        return xx, xy, yy, fit
    end
    return
end

"""Wet metric in fixed liquid/gas face order. Grid-line normals remain split
until identification by the caller. G and V are physical areas; Q maps face
values to cell/phase/component order, with component varying fastest. `confidence` is that in
the layers at every slot, empty where no layer is known, `nothing` in a formulation without."""
function assemble(
        field; density = (1.0, 0.001), margin = TP._MIMETIC_POINT_MARGIN,
        topology = nothing, scratch = nothing, previous = nothing, work = nothing, confidence = nothing
    )
    s = face_geometry(field, density; adaptive = true, topology, scratch, previous, work)
    bulk = isnothing(work) ? nothing : work.bulk
    (; mesh, topology, V, wet, D, Z, grid, apertures) = s
    n, nc = length(mesh.faces), length(s.refs)
    finest = minimum(topology.spacing)
    isnothing(bulk) || fill!(resize!(bulk, nc), false)
    G = isnothing(previous) ? zeros(2, 2, 2, nc) : fill!(previous.G, 0)
    points = isnothing(previous) ? Matrix{Float64}(undef, nc, 2) : previous.points
    # First moments, signed in Cartesian component coordinates, before
    # taking any inverse. Needed even for a trace on an empty phase.
    Rwet = isnothing(previous) ? zeros(2, allequal(topology.spacing) ? 4 : 8, 2, nc) :
        fill!(previous.Rwet, 0)
    mi, mj, mv = triplets(isnothing(previous) ? nothing : previous.M)
    qi, qj, qv = triplets(isnothing(previous) ? nothing : previous.Q)
    if isnothing(previous)
        for v in (mi, mj, mv, qi, qj, qv)
            sizehint!(v, 5nc)
        end
    end
    function add!(i, j, v)
        iszero(v) && return
        push!(mi, i); push!(mj, j)
        return push!(mv, v)
    end
    segments, faces = TP._MimeticSegment{Float64}[], Int[]
    # At most eight grid segments and one solid chord per segment.
    block, R = zeros(16, 16), zeros(16, 2)
    sides, lengths = zeros(Int, 16), zeros(16)
    signs = TP._MIMETIC_OUTWARD
    fitted = 0
    for (c, ref) in pairs(s.refs)
        h = topology.spacing[c]
        h² = h^2
        points[c, 1], points[c, 2] = TP.cellcenter(mesh, ref.block, ref.i, ref.j)
        iszero(V[c, 1]) && iszero(V[c, 2]) && continue
        fraction = TP._conditional_fraction(field, ref)
        primary = view(topology.sides, :, c)
        p = isone(fraction) ? 1 : iszero(fraction) ? 2 : 0
        # Uncut square block, restricted to free normals. Check the traces
        # too: a shared aperture can put a minority trace on a pure cell.
        if p > 0 && V[c, p] == h² && all(iszero, view(topology.second, :, c)) &&
                all(
                f -> f < 0 ? (isnothing(s.solid) || isone(s.solid.boundary_open[-f])) &&
                    s.walls.aperture[-f] == fraction :
                    (isnothing(s.solid) || isone(s.solid.open[f])) &&
                    (!iszero(s.identified[f]) || apertures[f] == fraction), primary
            )
            G[1, 1, p, c] = G[2, 2, p, c] = h²
            # V Q = R exactly on each free normal of a full square.
            # Periodic self-edges cancel in D, so retain their full test.
            if !isnothing(bulk)
                bulk[c] = all(f -> f < 0 || topology.face_cells[1, f] != topology.face_cells[2, f], primary)
            end
            for (k, f) in pairs(primary)
                f > 0 || continue
                i = f + (p - 1) * n
                d = mesh.faces[f].axis
                add!(i, i, density[p] * h² / 2)
                Rwet[d, k, p, c] = h² / 2
                push!(qi, 4(c - 1) + 2(p - 1) + d)
                push!(qj, i); push!(qv, 0.5)
            end
            continue
        end
        point = cell_segments!(segments, faces, s, c, margin * (finest / h))
        points[c, 1] += topology.spacing[c] * point[1]
        points[c, 2] += topology.spacing[c] * point[2]
        fitted_cell = false
        for p in 1:2
            m, ok = TP._mimetic_gram_block!(block, sides, lengths, R, segments, p, point...)
            for i in 1:m
                q = sides[i]
                faces[q] > 0 || continue
                k = segments[q].side
                slot = faces[q] == primary[k] ? k : k + 4
                for d in 1:2
                    Rwet[d, slot, p, c] = signs[k] * h² * R[i, d]
                end
            end
            offset = (p - 1) * n
            row = 4(c - 1) + 2(p - 1)
            B = view(G, :, :, p, c)
            xx, xy, yy, fit = gram!(B, block, R, sides, m, segments, ok, isnothing(confidence) ? nothing : lengths)
            fitted_cell |= fit && m > 0
            B .*= h²
            for i in 1:m
                q = sides[i]
                faces[q] > 0 || continue
                sign = signs[segments[q].side]
                slot = offset + faces[q]
                for j in 1:m
                    r = sides[j]
                    faces[r] > 0 || continue
                    add!(
                        slot, offset + faces[r], sign * signs[segments[r].side] *
                            density[p] * h² * block[i, j]
                    )
                end
                x, y = R[i, 1], R[i, 2]
                push!(qi, row + 1); push!(qi, row + 2)
                push!(qj, slot); push!(qj, slot)
                push!(qv, sign * (xx * x + xy * y)); push!(qv, sign * (xy * x + yy * y))
            end
            # G has no weight in a missing direction. Its donor therefore
            # receives exactly the VOF contribution through Q' (V I - G) Q.
            iszero(V[c, p]) && continue
            for d in 1:2
                iszero(B[d, d]) || continue
                slot = donor(s, c, offset, d)
                slot > 0 || continue
                push!(qi, row + d); push!(qj, slot); push!(qv, 1.0)
            end
        end
        fitted += fitted_cell
    end
    ties = ties!(add!, mesh, topology, apertures, density; confidence)
    M = assemble_csc!(scratch, mi, mj, mv, 2n, 2n)
    Q = dropzeros!(assemble_csc!(scratch, qi, qj, qv, 4nc, 2n))
    face_volume = isnothing(s.solid) ? mesh.face_dual_volumes : s.solid.face_volume
    return (;
        M, D, Z, V, density, mesh, topology, wet, apertures, Q, grid, G, points, Rwet, fitted,
        face_volume, ties,
    )
end

end
