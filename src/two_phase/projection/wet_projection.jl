"""
Construct the corrected volume carrier, mixture divergence and kinetic
projection for `FluxMimeticProjection`. The pressure constraint acts on the
same carrier that transports the phase volumes.
"""
module WetProjection
using LinearAlgebra, SparseArrays
import ..TwoPhaseAMR as TP
const LocalMetric = TP.WetTransport
const WG = TP.WetGeometry

# D has outward signs, hence D' p is a *negative* gradient. In a cut cell
# J u is the discrepancy between the VOF moment and the side moments for
# an affine pressure test. P maps neighbour differences to a pressure slope.
# Minimize the aperture-integrated kinetic cost of the transport
# correction, first over open faces, then over their phase carriers.
function carrier_map(
        s; remaining = nothing, shared = s.grid, scratch = nothing,
        previous = nothing, Qt = copy(transpose(s.Q)), bulk = nothing, index = nothing
    )
    t, n = s.topology, length(s.mesh.faces)
    rows, cols, vals = WG.triplets(previous)
    # Without shared traces, lift just selects the sorted wet columns.
    width = 2n
    if !isnothing(index)
        width = length(s.wet)
        fill!(resize!(index, 2n), 0)
        for (j, i) in pairs(s.wet)
            index[i] = j
        end
    end
    faces, lengths, mobility = zeros(Int, 8), zeros(8), zeros(8)
    slots = Int[]
    tied = falses(n)
    tied[shared] .= true
    Jx, Jy = Float64[], Float64[]
    X = Matrix{Float64}(undef, 8, 2)
    w = Vector{Float64}(undef, 8)
    function column(i)
        j = findfirst(==(i), slots)
        isnothing(j) || return j
        push!(slots, i); push!(Jx, 0.0); push!(Jy, 0.0)
        return length(slots)
    end
    for c in axes(s.V, 1)
        !isnothing(bulk) && bulk[c] && continue
        empty!(slots); empty!(Jx); empty!(Jy)
        m = 0
        for k in axes(s.Rwet, 2)
            f = k <= 4 ? t.sides[k, c] : t.second[k - 4, c]
            f > 0 || continue
            l, g = s.D[c, f], s.D[c, n + f]
            iszero(l + g) && continue
            m += 1
            faces[m] = f
            lengths[m] = l + g # signed open length, also on identified faces
            mobility[m] = abs(l) / s.density[1] + abs(g) / s.density[2]
            for p in 1:2
                iszero(p == 1 ? l : g) && continue
                j = column(f + (p - 1) * n)
                Jx[j] -= s.Rwet[1, k, p, c]
                Jy[j] -= s.Rwet[2, k, p, c]
            end
        end
        iszero(m) && continue
        for p in 1:2, d in 1:2
            row = 4(c - 1) + 2(p - 1) + d
            component = d == 1 ? Jx : Jy
            for i in nzrange(Qt, row)
                j = column(rowvals(Qt)[i])
                component[j] += s.V[c, p] * nonzeros(Qt)[i]
            end
        end
        iszero(Jx) && iszero(Jy) && continue
        J = [Jx Jy]'
        isnothing(remaining) || (J .*= remaining[c])
        for i in 1:m
            f = faces[i]
            w[i] = sqrt(mobility[i])
            neighbor = t.face_cells[1, f] == c ? t.face_cells[2, f] : t.face_cells[1, f]
            for d in 1:2
                X[i, d] = w[i] * TP._wrapped_delta(
                    s.points[neighbor, d] - s.points[c, d],
                    s.mesh.extent[d], s.mesh.periodic[d]
                )
            end
        end
        # Minimum mobility-weighted integrated correction satisfying
        # X'B = J on the span of the available pressure differences.
        B = pinv(view(X, 1:m, :))' * J
        B .*= view(w, 1:m)
        for r in 1:m
            f = faces[r]
            single = tied[f] || iszero(s.D[c, f]) || iszero(s.D[c, n + f])
            for i in (f, n + f)
                iszero(s.D[c, i]) && continue
                # Minimise Σρπ ℓπ δuπ² at a fixed integrated correction
                # Σℓπ δuπ = ±B. A shared normal has just one increment.
                weight = single ? inv(lengths[r]) :
                    sign(lengths[r]) / (s.density[i > n ? 2 : 1] * mobility[r])
                for (j, col) in pairs(slots)
                    v = weight * B[r, j]
                    iszero(v) && continue
                    target = isnothing(index) ? col : index[col]
                    iszero(target) && continue
                    push!(rows, i); push!(cols, target); push!(vals, v)
                end
            end
        end
    end
    append!(rows, s.wet)
    append!(cols, isnothing(index) ? s.wet : eachindex(s.wet))
    offset = length(vals)
    resize!(vals, length(rows))
    fill!(view(vals, (offset + 1):length(rows)), 1.0)
    return dropzeros!(WG.assemble_csc!(scratch, rows, cols, vals, 2n, width))
end

# Look for a phase majority in the incident cells or their open neighbours.
# At a grazing cut the transverse neighbour can itself be a minority cut
# cell. Follow that same direction one more open face towards the bulk;
# losing the majority in the intermediate cell must not erase the slip.
function supported_trace(s, f, p)
    t = s.topology
    axis = s.mesh.faces[f].axis
    offset = (p - 1) * length(s.mesh.faces)
    dominant(c) = s.V[c, p] >= s.V[c, 3 - p] && s.V[c, p] > 0
    wet(g) = g > 0 && s.apertures[g + offset] > 0
    faces(k, c) = (t.sides[k, c], t.second[k, c])
    neighbour(c, g) = t.face_cells[1, g] == c ? t.face_cells[2, g] : t.face_cells[1, g]
    through = true
    for side in 1:2
        c = t.face_cells[side, f]
        dominant(c) && return true
        # A long film can be thinner than one cell everywhere while
        # its tangential velocity is still independently resolvable.
        across = axis == 1 ? (side == 1 ? 4 : 2) : (side == 1 ? 1 : 3)
        through &= any(wet, faces(across, c))
        for k in 1:4, g in faces(k, c)
            g != f && wet(g) || continue
            j = neighbour(c, g)
            dominant(j) && return true
            s.mesh.faces[g].axis != axis && s.V[j, p] > 0 || continue
            for h in faces(k, j)
                wet(h) && dominant(neighbour(j, h)) && return true
            end
        end
    end
    return through
end

# A plane cutting a face at length ℓ occupies at least ℓ²/2 on its
# incident squares. With less area, or without any bulk-side support, a
# fragment cannot supply an independent normal. Use one trace, keep both
# momenta and project orthogonally as for a grid-line interface.
function shared_normals(s)
    n = length(s.mesh.faces)
    shared = copy(s.grid)
    for f in 1:n
        l, g = s.apertures[f], s.apertures[n + f]
        l > 0 && g > 0 && l + g == 1 || continue
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        all(c -> s.V[c, 1] + s.V[c, 2] >= (1 - 8eps()) * s.topology.spacing[c]^2, (i, j)) || continue
        h = s.topology.area[f]
        (h * l)^2 > 2 * (s.V[i, 1] + s.V[j, 1]) ||
            (h * g)^2 > 2 * (s.V[i, 2] + s.V[j, 2]) ||
            !supported_trace(s, f, 1) || !supported_trace(s, f, 2) || continue
        push!(shared, f)
    end
    return shared
end

"""Build operators on active wet slots. The state and carrier have 2n slots,
liquid then gas. Only `s.wet` is read. `lift` duplicates the grid-line normal;
M, D and carrier operate on the independent unknowns (columns of lift).
"""
function assemble(
        field; density = (1.0, 0.001), margin = TP._MIMETIC_POINT_MARGIN,
        topology = nothing, factor_in_solver = false, scratch = nothing,
        previous = nothing, work = WG.AssemblyScratch()
    )
    if !isnothing(previous) && !TP._mimetic_topology_current(previous.s.topology, field.mesh)
        previous = nothing
    end
    s = WG.assemble(
        field; density, margin, topology, scratch, work,
        previous = isnothing(previous) ? nothing : previous.s
    )
    shared = shared_normals(s)
    # Gather Q by row once for both the metric and pressure moments,
    # including any donors outside the cell's own free normals.
    Qt = work.Qt = TP._cmdgfm_transpose!(work.Qt, s.Q, work.index)
    metric = LocalMetric.volume(
        s; check = !factor_in_solver || !isempty(shared), scratch,
        work, Qt, previous = isnothing(previous) ? nothing : previous.metric
    )
    metric.accepted || error("wet metric failed: $(metric.reason)")
    n = length(s.mesh.faces)
    old_carrier = isnothing(previous) ? nothing : previous.carrier
    if isempty(shared)
        slots = s.wet
        k = length(slots)
        ptr = isnothing(previous) ? Int[] : previous.lift.colptr
        vals = isnothing(previous) ? Float64[] : nonzeros(previous.lift)
        lift = SparseMatrixCSC(2n, k, copyto!(resize!(ptr, k + 1), 1:(k + 1)), slots, fill!(resize!(vals, k), 1))
        M = WG.restrict(metric.M, slots, isnothing(previous) ? nothing : previous.M, work.index)
        carrier = carrier_map(
            s; shared, scratch, Qt, bulk = work.bulk, previous = old_carrier,
            index = work.index
        )
    else
        slots = setdiff(s.wet, shared .+ n)
        copycols = searchsortedfirst.(Ref(slots), shared)
        lift = TP.WetGeometry.assemble_csc!(
            scratch, [slots; shared .+ n],
            [eachindex(slots); copycols], ones(length(s.wet)), 2n, length(slots)
        )
        M = lift' * metric.M * lift
        work.full = carrier_map(s; shared, scratch, Qt, bulk = work.bulk, previous = work.full)
        carrier = WG.product!(old_carrier, work.full, lift, scratch)
    end
    D = WG.product!(isnothing(previous) ? nothing : previous.D, s.D, carrier, scratch)
    return (; s, metric, lift, slots, shared, M, D, carrier)
end

# Anchor the largest open cell in each connected component, breaking
# ties in favour of the last cell (the original uniform gauge). Connectivity
# belongs to the physical faces, not to the wider corrected carrier stencil.
function pressure_rows(s, moments; anchors = nothing)
    nc, nf = size(s.V, 1), size(s.D, 2) ÷ 2
    volume = [s.V[c, 1] + s.V[c, 2] for c in 1:nc]
    flowing(i) = any(k -> !iszero(nonzeros(s.D)[k]), nzrange(s.D, i))
    open = [flowing(f) || flowing(nf + f) for f in 1:nf]
    if all(open) && all(>(0), volume) && volume[end] == maximum(volume)
        isnothing(anchors) || fill!(resize!(anchors, nc - 1), nc)
        return 1:(moments + nc - 1)
    end
    incidence = TP._projection_incidence!(spzeros(nf, nc), Int[], s.mesh)
    active = volume .> 0
    labels = TP._projection_component_labels!(Int[], Int[], incidence, s.mesh, active, open)
    anchor = zeros(Int, nc)
    for c in 1:nc
        root = labels[c]
        iszero(root) && continue
        a = anchor[root]
        (iszero(a) || volume[c] >= volume[a]) && (anchor[root] = c)
    end
    rows = collect(1:moments)
    isnothing(anchors) || empty!(anchors)
    for c in 1:nc
        active[c] && anchor[labels[c]] != c || continue
        push!(rows, moments + c)
        isnothing(anchors) || push!(anchors, anchor[labels[c]])
    end
    return rows
end

# Eliminate only velocities with no off-diagonal inertia. With A = [C B]
# on coupled and bulk velocities, the pressure block becomes -B Λ⁻¹ B'.
# Refine against the *uncondensed* equations: subtracting large pressure
# gradients to reconstruct the bulk velocity otherwise loses small motions.
function solve(M, A, b)
    bulk, coupled = Int[], Int[]
    compliance = zeros(size(A, 1))
    mass = Vector{Float64}(undef, size(M, 1))
    for j in eachindex(mass)
        diagonal = true
        for k in nzrange(M, j)
            if rowvals(M)[k] == j
                mass[j] = nonzeros(M)[k]
            elseif !iszero(nonzeros(M)[k])
                diagonal = false
            end
        end
        push!(diagonal ? bulk : coupled, j)
        for k in nzrange(A, j)
            compliance[rowvals(A)[k]] += abs2(nonzeros(A)[k]) / mass[j]
        end
    end
    B, C = A[:, bulk], A[:, coupled]
    invmass = Diagonal(inv.(mass[bulk]))
    core = M[:, coupled][coupled, :]
    K = [core -C'; -C -(B * invmass * B')]
    isempty(K) && return invmass * b, Float64[]
    scale = Diagonal(inv.(sqrt.([mass[coupled]; compliance])))
    factor = lu(scale * K * scale)
    function backsolve(momentum, flux)
        free = invmass * momentum[bulk]
        mul!(flux, B, free, 1.0, 1.0)
        rhs = [momentum[coupled]; flux]
        z = scale * (factor \ (scale * rhs))
        pressure = z[(length(coupled) + 1):end]
        velocity = similar(momentum)
        velocity[coupled] = view(z, 1:length(coupled))
        velocity[bulk] = free + invmass * (B' * pressure)
        return velocity, pressure
    end
    v, p = backsolve(b, zeros(size(A, 1)))
    dv, dp = backsolve(b - M * v + A' * p, A * v)
    v .+= dv
    p .+= dp
    return v, p
end

# Moment constraints, if present, precede the cell fluxes.
function max_divergence(s, flux)
    start = length(flux) - size(s.V, 1)
    peak = 0.0
    for c in axes(s.V, 1)
        area = s.V[c, 1] + s.V[c, 2]
        iszero(area) && continue
        peak = max(peak, abs(flux[start + c]) / area)
    end
    return peak
end

"""One direct projection of a padded velocity. Return padded intrinsic `u`,
pressure impulse `p` (zero on covered cells and one gauge per component),
and `carrier`, the velocities for the geometric WY sweeps, including CFL.
"""
function project(op, u)
    (; M, D, lift, s, carrier) = op
    b = lift' * (op.metric.M * u)
    moments = size(D, 1) - size(s.D, 1)
    rows = pressure_rows(s, moments)
    v, pressure = solve(M, D[rows, :], b)
    p = zeros(size(D, 1))
    p[rows] = pressure
    flux = D * v
    mixture_divergence = max_divergence(s, flux)
    # Geometric moment constraints are only present on uniform meshes.
    divergence = iszero(moments) ? mixture_divergence :
        max(mixture_divergence, norm(view(flux, 1:moments), Inf) / first(s.topology.spacing)^2)
    return (;
        u = lift * v, p, carrier = carrier * v, divergence,
        mixture_divergence, residual = norm(flux),
        impulse = norm(M * v - b - D' * p, Inf),
    )
end
end
