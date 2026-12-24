"""
Construct the volume-weighted wet inertia and transport phase momentum
between successive interface geometries using the geometric volume fluxes
and the change in the velocity reconstruction.
"""
module WetTransport
using LinearAlgebra, SparseArrays
import ..TwoPhaseAMR as TP
const WetGeometry = TP.WetGeometry

# Opposing aperture normals identify a fold in the interface. Extend its
# weight through just one ring of mixed squares, not across a solid border.
function fold_stabilization(s)
    t, V = s.topology, s.V
    n, nc = length(s.mesh.faces), size(V, 1)
    square(c) = V[c, 1] + V[c, 2] >= (1 - 8eps()) * t.spacing[c]^2
    open_face(f) = s.apertures[f] + s.apertures[n + f] >= 1 - 8eps()
    N = zeros(2, nc)
    for (f, face) in pairs(s.mesh.faces)
        d, area = face.axis, s.apertures[f] * t.area[f]
        N[d, t.face_cells[1, f]] += area
        N[d, t.face_cells[2, f]] -= area
    end
    magnitude = zeros(nc)
    for c in 1:nc
        V[c, 1] > 0 && V[c, 2] > 0 && square(c) || continue
        # The aperture sum represents the interface normal only on a
        # closed grid boundary. An embedded wall can have a positive face
        # index even though all or part of that side is impermeable.
        all(f -> f > 0 && open_face(f), view(t.sides, :, c)) || continue
        all(f -> iszero(f) || open_face(f), view(t.second, :, c)) || continue
        a = norm(view(N, :, c))
        a > 1.0e-10 * t.spacing[c] && (magnitude[c] = a)
    end
    turn = zeros(nc)
    for f in 1:n
        i, j = t.face_cells[1, f], t.face_cells[2, f]
        magnitude[i] > 0 && magnitude[j] > 0 && open_face(f) || continue
        a = dot(view(N, :, i), view(N, :, j))
        a < -1.0e-10 * t.area[f]^2 || continue
        w = -a / (magnitude[i] * magnitude[j])
        turn[i] = max(turn[i], w)
        turn[j] = max(turn[j], w)
    end
    all(iszero, turn) && return nothing
    mark = copy(turn)
    for f in 1:n
        i, j = t.face_cells[1, f], t.face_cells[2, f]
        open_face(f) || continue
        magnitude[i] > 0 && (mark[i] = max(mark[i], turn[j]))
        magnitude[j] > 0 && (mark[j] = max(mark[j], turn[i]))
    end

    # Penalize only same-phase jumps of the reconstructed cell velocity.
    rows, cols, values = Int[], Int[], Float64[]
    k = 0
    for f in 1:n
        i, j = t.face_cells[1, f], t.face_cells[2, f]
        w = max(mark[i], mark[j])
        w > 0 && square(i) && square(j) && open_face(f) || continue
        for p in 1:2
            a, b = V[i, p], V[j, p]
            a > 0 && b > 0 && s.apertures[f + (p - 1) * n] > 0 || continue
            fraction = min(a / t.spacing[i]^2, b / t.spacing[j]^2)
            weight = sqrt(s.density[p] * w * t.area[f]^2 * (1 - fraction))
            for d in 1:2
                k += 1
                push!(rows, k, k)
                push!(cols, 4(i - 1) + 2(p - 1) + d, 4(j - 1) + 2(p - 1) + d)
                push!(values, weight, -weight)
            end
        end
    end
    iszero(k) && return nothing
    R = dropzeros!(sparse(rows, cols, values, k, size(s.Q, 1)) * s.Q)
    # A missing component or prescribed normal can spoil constant reproduction.
    # Test the unweighted jump, independently of mesh size and phase density.
    translation = R * s.Z
    keep = findall(r -> norm(view(translation, r, :)) < 1.0e-10 * values[2r - 1], 1:k)
    length(keep) == k || (R = R[keep, :])
    return R' * R
end

# Symmetric uses the upper triangle. Mirror it while accumulating the
# already summed Q' (V I - G) Q correction into the endpoint metric.
function symmetric_sum!(previous, A, correction, scratch)
    I, J, V = WetGeometry.triplets(previous)
    for B in (A, correction)
        isnothing(B) && continue
        for j in axes(B, 2), k in nzrange(B, j)
            i = rowvals(B)[k]
            i > j && continue
            v = nonzeros(B)[k]
            push!(I, i); push!(J, j); push!(V, v)
            if i != j
                push!(I, j); push!(J, i); push!(V, v)
            end
        end
    end
    return dropzeros!(WetGeometry.assemble_csc!(scratch, I, J, V, size(A)...))
end

# Replace the shared-trace Gram weights by true VOF cell masses, retaining
# the compatible nonconstant modes and positive-aperture donor ties.
function volume(
        s; check = true, scratch = nothing, previous = nothing,
        work = WetGeometry.AssemblyScratch(), Qt = nothing
    )
    rows, cols, values = map(empty!, work.correction)
    for c in axes(s.V, 1), p in 1:2, i in 1:2, j in 1:2
        δ = (i == j ? s.V[c, p] : 0.0) - s.G[i, j, p, c]
        iszero(δ) && continue
        row = 4(c - 1) + 2(p - 1)
        push!(rows, row + i); push!(cols, row + j); push!(values, s.density[p] * δ)
    end
    n = size(s.Q, 1)
    correction = nothing
    if !isempty(values)
        isnothing(Qt) && (Qt = TP._cmdgfm_transpose!(work.Qt, s.Q, work.index))
        block = WetGeometry.assemble_csc!(scratch, rows, cols, values, n, n)
        work.product = WetGeometry.product!(work.product, Qt, block, scratch)
        correction = WetGeometry.product!(block, work.product, s.Q, scratch)
    end
    M = symmetric_sum!(isnothing(previous) ? nothing : previous.M, s.M, correction, scratch)
    fold = fold_stabilization(s)
    isnothing(fold) || (M += fold)
    if check
        band = Int[]
        for j in s.wet
            M[j, j] > 0 || return (; accepted = false, reason = :positivity)
            length(nzrange(M, j)) > 1 && push!(band, j)
        end
        isempty(band) || isposdef(Symmetric(WetGeometry.restrict(M, band))) ||
            return (; accepted = false, reason = :positivity)
    end
    mass = isnothing(previous) ? Vector{Float64}(undef, n) : previous.mass
    for c in axes(s.V, 1), p in 1:2
        k = 4(c - 1) + 2p
        mass[k - 1] = mass[k] = s.V[c, p] * s.density[p]
    end
    T = isnothing(previous) ? spzeros(size(M)...) : previous.T
    return (; accepted = true, count = 0, max_support = 0, M, T, mass)
end

# K is the skew part of centred cell momentum transfer. F already includes dt.
# No interpolation to dual faces or division by a staggered fraction.
function cell_flux(s, flux, work = nothing)
    n = 4size(s.V, 1)
    capacity = 8length(s.mesh.faces)
    if isnothing(work)
        rows, cols, values = Int[], Int[], Float64[]
        out, scratch = zeros(n), nothing
    else
        rows, cols, values = work.skew.colptr, rowvals(work.skew), nonzeros(work.skew)
        out, scratch = fill!(resize!(work.source, n), 0.0), work.scratch
    end
    resize!(rows, capacity); resize!(cols, capacity); resize!(values, capacity)
    count = 0
    for f in eachindex(s.mesh.faces), p in 1:2
        F = flux[p][f] * s.density[p]
        iszero(F) && continue
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        for d in 1:2
            a, b = 4(i - 1) + 2(p - 1) + d, 4(j - 1) + 2(p - 1) + d
            rows[count + 1], cols[count + 1], values[count + 1] = a, b, F / 2
            rows[count + 2], cols[count + 2], values[count + 2] = b, a, -F / 2
            count += 2
            out[a] += F; out[b] -= F
        end
    end
    K = WetGeometry.assemble_csc!(
        scratch, resize!(rows, count), resize!(cols, count),
        resize!(values, count), n, n
    )
    isnothing(work) || (work.skew = K)
    return K, out
end

# The mean of two cells carries a wave of the velocity with wave number k more slowly by
# (kh)^2 / 6, and the mean of two faces, the velocity of a cell, by (kh)^2 / 4 where a
# component varies along its own direction. A layer of a few cells then lags behind the
# interface that moves with it. The transport of order 4 takes both means of fourth order
# where the cells are full of one phase: `carried` and `widened`.

"""
`full[cell, phase]`: cells that hold only one phase during the step and have one face on every side,
all of it open to the phase: no wall, no bed and no trace of the other phase. A cell next to finer
ones is not among them, so that the means of `carried` and `widened` stay within one level.
"""
function full_cells!(full, b, a)
    t, n = b.topology, length(b.mesh.faces)
    size(full) == size(b.V) || (full = Matrix{Bool}(undef, size(b.V)))
    for p in 1:2, c in axes(b.V, 1)
        whole(f) = f > 0 && b.apertures[f + (p - 1) * n] == 1 == a.apertures[f + (p - 1) * n]
        full[c, p] = b.V[c, p] == t.spacing[c]^2 == a.V[c, p] &&
            all(k -> whole(t.sides[k, c]) && iszero(t.second[k, c]), 1:4)
    end
    return full
end

"""
    carried(s, full, flux, f, p, d) -> ((row, mass), ...)

Cell velocities with which phase `p` carries component `d` of its momentum through face `f`,
and the mass that carries each of them, together that of the face; `flux[p]` are the volumes.

To the mean of the two cells every full cell adds a coupling of the velocity differences at
its two faces, with a twelfth of their mean mass flux. For a uniform flux this is the mean of
fourth order. It is skew-symmetric for any flux: like the mean of two cells it keeps the
kinetic energy.

Only the cell itself has to be full, its two neighbours wet and of its size. At a face between
two full cells the couplings of the two cancel for a linear velocity; without that of a cell
beside the interface the flux there would be wrong to first order. The last coupling falls on
the face of a cut cell, where it cancels most of the error of the mean of two cells: the centre
of the cut cell is closer to the face.
"""
@inline function carried(s, full, flux, f, p, d)
    t = s.topology
    i, j = t.face_cells[1, f], t.face_cells[2, f]
    row(c) = 4(c - 1) + 2(p - 1) + d
    mass(g) = flux[p][g] * s.density[p]
    F = mass(f)
    # the coupling of cell `c` between `other` and the cell beyond its face `side`: that cell, its mass
    function coupling(c, other, side, e)
        alike(x) = s.V[x, p] > 0 && t.spacing[x] == t.spacing[c]
        full[c, p] && alike(other) || return c, 0.0
        g = t.sides[side, c]
        next = t.face_cells[e, g]
        return alike(next) ? (next, (F + mass(g)) / 24) : (c, 0.0)
    end
    low, high = s.mesh.faces[f].axis == 1 ? (4, 2) : (1, 3)
    a, G = coupling(i, j, low, 1)
    b, K = coupling(j, i, high, 2)
    return (row(i), F / 2 + G), (row(j), F / 2 + K), (row(a), -G), (row(b), -K)
end

"""
    widened(s, full, slot) -> ((row, weight), ...)

What the velocity of `slot` contributes to cell velocities beyond the means of two faces.

In a full cell between two others along the component the mean of fourth order takes the
place of the mean of the two faces: 9/16 of either less 1/16 of the next face beyond it. The
transport uses these velocities also to test the momentum and thereby keeps the kinetic energy;
the weights add up to one, so that uniform velocities and the momentum of a phase remain exact.
"""
@inline function widened(s, full, slot)
    t, n = s.topology, length(s.mesh.faces)
    f, p = mod1(slot, n), cld(slot, n)
    d = s.mesh.faces[f].axis
    low, high = d == 1 ? (4, 2) : (1, 3)
    before(c) = t.face_cells[1, t.sides[low, c]]
    after(c) = t.face_cells[2, t.sides[high, c]]
    row(c) = 4(c - 1) + 2(p - 1) + d
    weight(c) = full[c, p] && full[before(c), p] && full[after(c), p] ? 1 / 16 : 0.0
    i, j = t.face_cells[1, f], t.face_cells[2, f]
    # the cells of which this is a face, and those of which it is the next face beyond
    a, b = full[i, p] ? before(i) : i, full[j, p] ? after(j) : j
    return (row(i), weight(i)), (row(j), weight(j)), (row(a), -weight(a)), (row(b), -weight(b))
end

"The fluxes of `cell_flux` with the velocities of `carried`."
function carried_flux(s, full, flux, work)
    n = 4size(s.V, 1)
    rows, cols, values = empty!(work.skew.colptr), empty!(rowvals(work.skew)), empty!(nonzeros(work.skew))
    out = fill!(resize!(work.source, n), 0.0)
    add!(i, j, v) = iszero(v) || (push!(rows, i); push!(cols, j); push!(values, v))
    for f in eachindex(s.mesh.faces), p in 1:2
        F = flux[p][f] * s.density[p]
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        # a full cell couples the velocities with the flux through its other face as well
        iszero(F) && !full[i, p] && !full[j, p] && continue
        for d in 1:2
            a, b = 4(i - 1) + 2(p - 1) + d, 4(j - 1) + 2(p - 1) + d
            for (r, x) in carried(s, full, flux, f, p, d)
                iszero(x) && continue
                # half of what leaves a cell moves with the cell itself: it is in the source
                add!(a, r, x - (r == a) * F / 2)
                add!(b, r, (r == b) * F / 2 - x)
            end
            out[a] += F
            out[b] -= F
        end
    end
    work.skew = WetGeometry.assemble_csc!(work.scratch, rows, cols, values, n, n)
    return work.skew, out
end

# Merge the ordered columns once. Rows present at only one endpoint
# use that endpoint at both times; absent endpoint traces do not enter.
# With the full cells of `s` in `w.full` the middle is `widened`.
function endpoint_maps!(w, A, B, active0, active1, s = nothing)
    m, n = size(A)
    for matrix in (w.mid, w.change)
        resize!(matrix.colptr, n + 1)[1] = 1
        empty!(rowvals(matrix))
        empty!(nonzeros(matrix))
    end
    for j in 1:n
        a, b = A.colptr[j], B.colptr[j]
        stop0, stop1 = A.colptr[j + 1], B.colptr[j + 1]
        while a < stop0 || b < stop1
            r0 = a < stop0 ? rowvals(A)[a] : m + 1
            r1 = b < stop1 ? rowvals(B)[b] : m + 1
            r = min(r0, r1)
            x = r == r0 ? nonzeros(A)[a] : 0.0
            y = r == r1 ? nonzeros(B)[b] : 0.0
            a += r == r0
            b += r == r1
            active0[r] || active1[r] || continue
            active0[r] || (x = y)
            active1[r] || (y = x)
            if !iszero(x + y)
                push!(rowvals(w.mid), r)
                push!(nonzeros(w.mid), (x + y) / 2)
            end
            if x != y
                push!(rowvals(w.change), r)
                push!(nonzeros(w.change), y - x)
            end
        end
        isnothing(s) || for (r, x) in widened(s, w.full, j)
            iszero(x) || _add_ordered!(rowvals(w.mid), nonzeros(w.mid), w.mid.colptr[j], r, x)
        end
        w.mid.colptr[j + 1] = length(rowvals(w.mid)) + 1
        w.change.colptr[j + 1] = length(rowvals(w.change)) + 1
    end
    w.mid = SparseMatrixCSC(m, n, w.mid.colptr, rowvals(w.mid), nonzeros(w.mid))
    w.change = SparseMatrixCSC(m, n, w.change.colptr, rowvals(w.change), nonzeros(w.change))
    return w.mid, w.change
end

# Add `x` to row `r` of the last column of a sparse matrix, which begins at `first`.
function _add_ordered!(rows, values, first, r, x)
    k = length(rows) + 1
    while k > first && rows[k - 1] >= r
        k -= 1
    end
    if k <= length(rows) && rows[k] == r
        values[k] += x
    else
        insert!(rows, k, r)
        insert!(values, k, x)
    end
    return
end

# Δ(m Q) = Δm Qmid + mmid ΔQ. Extend only the test map in time across
# an empty endpoint: a zero-mass phase has no old velocity to sample.
function transport_maps(b, a, p, q, flux, work = nothing; order = 2)
    if order == 4
        work.full = full_cells!(work.full, b, a)
        K, out = carried_flux(b, work.full, flux, work)
    else
        K, out = cell_flux(b, flux, work)
    end
    # Initial data need not be projected. WY has a frozen dilation source;
    # use the actual mass change, including the two directional sweeps and
    # fraction snapping. It vanishes for an exactly solenoidal carrier.
    source = out
    @. source = q.mass - p.mass + source
    Q0 = p.mass .> 0
    Q1 = q.mass .> 0
    if isnothing(work)
        old = Diagonal(Q0) * b.Q + Diagonal(.!Q0 .& Q1) * a.Q
        new = Diagonal(Q1) * a.Q + Diagonal(.!Q1 .& Q0) * b.Q
        mid = (old + new) / 2
        change = dropzeros!(new - old)
    else
        mid, change = endpoint_maps!(work, b.Q, a.Q, Q0, Q1, order == 4 ? b : nothing)
    end
    # A split corner transfer can pass through an empty cell in the
    # intermediate sweep. Its zero-mass trace uses the through-flow donors,
    # not a stored velocity of an absent phase.
    active = Q0 .| Q1
    transit = Int[]
    for i in eachindex(active)
        active[i] || isempty(nzrange(K, i)) || push!(transit, i)
    end
    if !isempty(transit)
        from, to, weights = Int[], Int[], Float64[]
        for i in transit
            total = 0.0
            for k in nzrange(K, i)
                j = rowvals(K)[k]
                active[j] && (total += abs(nonzeros(K)[k]))
            end
            iszero(total) && continue
            for k in nzrange(K, i)
                j = rowvals(K)[k]
                active[j] || continue
                push!(from, i); push!(to, j); push!(weights, abs(nonzeros(K)[k]) / total)
            end
        end
        mid += sparse(from, to, weights, size(K)...) * mid
    end
    return K, source, mid, change
end

function transport(b, a, p, q, flux)
    K, source, mid, change = transport_maps(b, a, p, q, flux)
    B = change' * Diagonal((p.mass + q.mass) / 2) * mid + q.T - p.T
    C = mid' * (K - Diagonal(source / 2)) * mid - ((q.M - p.M) + B - B') / 2
    dropzeros!(C)
    return C
end
end
