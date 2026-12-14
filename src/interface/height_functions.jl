struct HeightDonor{T}
    cell::CellRef
    bounds::NTuple{4, T}
    weight::T
end
"""A height-function halo value: cell `(i, j)` of the padded value matrix of
`block`, the weighted sum of `donors[first_donor .+ (0:(donor_count - 1))]`."""
struct HeightGhost
    block::Int
    i::Int
    j::Int
    first_donor::Int
    donor_count::Int
end
mutable struct HeightFunctionCache{T}
    keys::Vector{BlockKey}
    values::Vector{Matrix{T}}
    ghosts::Vector{HeightGhost}
    donors::Vector{HeightDonor{T}}
end
HeightFunctionCache(::Type{T}) where {T} =
    HeightFunctionCache(BlockKey[], Matrix{T}[], HeightGhost[], HeightDonor{T}[])

@inline function _line_liquid_fraction(
        field, ref, direction, transverse_coordinate,
    )
    T = eltype(field)
    fraction = _conditional_fraction(field, ref)
    fraction <= zero(T) && return zero(T)
    fraction >= one(T) && return one(T)

    normal = direction == 1 ?
        (_get(field.normal_x, ref), _get(field.normal_y, ref)) :
        (_get(field.normal_y, ref), _get(field.normal_x, ref))
    intercept = _get(field.intercept, ref)
    rhs = intercept - normal[2] * transverse_coordinate
    tolerance = T(128) * eps(T) * max(
        one(T), abs(intercept), abs(normal[1]), abs(normal[2]),
    )
    if abs(normal[1]) <= tolerance
        return rhs >= -tolerance ? one(T) : zero(T)
    end
    crossing = rhs / normal[1]
    return normal[1] > 0 ?
        clamp(crossing + T(0.5), zero(T), one(T)) :
        clamp(T(0.5) - crossing, zero(T), one(T))
end

@inline function _line_is_liquid(
        field, ref, direction, transverse_coordinate, normal_coordinate,
    )
    T = eltype(field)
    fraction = _conditional_fraction(field, ref)
    fraction <= zero(T) && return false
    fraction >= one(T) && return true
    normal = direction == 1 ?
        (_get(field.normal_x, ref), _get(field.normal_y, ref)) :
        (_get(field.normal_y, ref), _get(field.normal_x, ref))
    intercept = _get(field.intercept, ref)
    value = normal[1] * normal_coordinate +
        normal[2] * transverse_coordinate - intercept
    tolerance = T(128) * eps(T) * max(
        one(T), abs(intercept), abs(normal[1]), abs(normal[2]),
    )
    return value <= tolerance
end

function _interface_height(field, direction, position)
    mesh = field.mesh
    T = eltype(field)
    transverse = 3 - direction
    domain_low = T(mesh.origin[transverse])
    domain_width = T(mesh.extent[transverse])
    domain_high = domain_low + domain_width
    coordinate = T(position)
    isfinite(coordinate) || throw(ArgumentError("position must be finite"))
    if mesh.periodic[transverse]
        coordinate = domain_low + mod(coordinate - domain_low, domain_width)
    else
        domain_low <= coordinate <= domain_high || throw(
            ArgumentError(
                "position=$position lies outside the mesh in the transverse direction",
            ),
        )
        coordinate == domain_high && (coordinate = prevfloat(domain_high))
    end

    normal_low = T(mesh.origin[direction])
    normal_high = normal_low + T(mesh.extent[direction])
    liquid_height = zero(T)
    covered_height = zero(T)
    low_phase = nothing
    high_phase = nothing
    low_cell_coordinate = T(Inf)
    high_cell_coordinate = T(-Inf)
    cells_per_block = mesh.block_size[direction]

    for (block_index, block) in pairs(mesh.blocks)
        transverse_low = T(block.origin[transverse])
        transverse_high = transverse_low + T(block.extent[transverse])
        transverse_low <= coordinate < transverse_high || continue
        transverse_spacing = T(block.spacing[transverse])
        transverse_index = clamp(
            floor(Int, (coordinate - transverse_low) / transverse_spacing) + 1,
            1, mesh.block_size[transverse],
        )
        transverse_center = transverse_low +
            (transverse_index - T(0.5)) * transverse_spacing
        local_transverse =
            (coordinate - transverse_center) / transverse_spacing
        normal_spacing = T(block.spacing[direction])

        for normal_index in 1:cells_per_block
            i, j = direction == 1 ?
                (normal_index, transverse_index) :
                (transverse_index, normal_index)
            ref = CellRef(block_index, i, j)
            if !isnothing(field.geometry)
                open_fraction = _get(field.geometry.open_fraction, ref)
                open_fraction >= one(T) - T(128) * eps(T) || throw(
                    ArgumentError(
                        "interface_height is undefined where the sampled column crosses solid geometry",
                    ),
                )
            end
            liquid_height += normal_spacing * _line_liquid_fraction(
                field, ref, direction, local_transverse,
            )
            covered_height += normal_spacing

            cell_low = T(block.origin[direction]) +
                (normal_index - 1) * normal_spacing
            cell_high = cell_low + normal_spacing
            inward = min(T(64) * eps(T), T(0.25))
            if cell_low < low_cell_coordinate
                low_cell_coordinate = cell_low
                low_phase = _line_is_liquid(
                    field, ref, direction, local_transverse,
                    -T(0.5) + inward,
                )
            end
            if cell_high > high_cell_coordinate
                high_cell_coordinate = cell_high
                high_phase = _line_is_liquid(
                    field, ref, direction, local_transverse,
                    T(0.5) - inward,
                )
            end
        end
    end

    tolerance = T(256) * eps(T) * max(one(T), abs(normal_high - normal_low))
    abs(covered_height - (normal_high - normal_low)) <= tolerance || error(
        "the interface-height column does not cover the mesh extent",
    )
    low_phase == high_phase && throw(
        ArgumentError(
            "interface_height requires one interface separating opposite phases at the column ends",
        ),
    )
    return low_phase ? normal_low + liquid_height : normal_high - liquid_height
end

"""Lattice cell `(xlo, ylo)` of halo cell `(i, j)` of `block`, wrapped across
periodic seams, or `nothing` beyond a physical boundary (no valid height
column there)."""
@inline function _height_ghost_cell(mesh, block, i, j, lattice)
    nx, ny = mesh.block_size
    scale = _block_scale(mesh, block.key.level)
    xlo = (block.key.i * nx + i - 1) * scale
    ylo = (block.key.j * ny + j - 1) * scale
    if (!mesh.periodic[1] && !(0 <= xlo && xlo + scale <= lattice[1])) ||
            (!mesh.periodic[2] && !(0 <= ylo && ylo + scale <= lattice[2]))
        return nothing
    end
    mesh.periodic[1] && (xlo = mod(xlo, lattice[1]))
    mesh.periodic[2] && (ylo = mod(ylo, lattice[2]))
    return xlo, ylo, scale
end

"""Count (`donors === nothing`) or store from `first_donor` on the donor
cells of the halo lattice cell `(xlo, ylo)` of size `scale`: the leaf cells it
overlaps, by block index, then cell row and column. Return their number."""
function _height_ghost_donors!(
        donors, first_donor, mesh, indices_by_key, candidate_nodes,
        candidate_blocks, xlo, ylo, scale, ::Type{T},
    ) where {T}
    nx, ny = mesh.block_size
    xhi, yhi = xlo + scale, ylo + scale
    # A dyadic target cannot straddle a periodic seam after wrapping.
    empty!(candidate_nodes)
    _collect_leaf_nodes_in_window!(
        candidate_nodes, mesh.root, (xlo, ylo), (xhi, yhi),
        mesh.max_level, mesh.block_size,
    )
    empty!(candidate_blocks)
    for node in candidate_nodes
        push!(candidate_blocks, indices_by_key[node.data.key])
    end
    sort!(candidate_blocks)
    donor_count = 0
    for db in candidate_blocks
        other = mesh.blocks[db]
        other_scale = _block_scale(mesh, other.key.level)
        other_x = other.key.i * nx * other_scale
        other_y = other.key.j * ny * other_scale
        xl = max(xlo, other_x)
        xh = min(xhi, other_x + nx * other_scale)
        yl = max(ylo, other_y)
        yh = min(yhi, other_y + ny * other_scale)
        xh > xl && yh > yl || continue
        ilo = max(1, fld(xl - other_x, other_scale) + 1)
        ihi = min(nx, cld(xh - other_x, other_scale))
        jlo = max(1, fld(yl - other_y, other_scale) + 1)
        jhi = min(ny, cld(yh - other_y, other_scale))
        for dj in jlo:jhi, di in ilo:ihi
            cell_x = other_x + (di - 1) * other_scale
            cell_y = other_y + (dj - 1) * other_scale
            left = max(xl, cell_x)
            right = min(xh, cell_x + other_scale)
            low = max(yl, cell_y)
            high = min(yh, cell_y + other_scale)
            right > left && high > low || continue
            if donors !== nothing
                bounds = (
                    T((left - cell_x) / other_scale - 0.5),
                    T((right - cell_x) / other_scale - 0.5),
                    T((low - cell_y) / other_scale - 0.5),
                    T((high - cell_y) / other_scale - 0.5),
                )
                weight = T((right - left) * (high - low) / (scale * scale))
                donors[first_donor + donor_count] =
                    HeightDonor{T}(CellRef(db, di, dj), bounds, weight)
            end
            donor_count += 1
        end
    end
    return donor_count
end

"""
Rebuild the height-function halo cache after a topology change: the halo
cells of every block (block, then row and column order) and their donor
cells. Halo cells are counted per block, donors are counted and stored per
halo cell by two read-only tree searches (count, prefix sum, fill), threaded
over blocks; the value matrices are reused.
"""
function _height_cache!(field)
    mesh, cache = field.mesh, field.height_cache
    T = eltype(field)
    length(cache.keys) == nblocks(mesh) &&
        all(cache.keys[b] == mesh.blocks[b].key for b in eachindex(cache.keys)) && return cache
    nx, ny = mesh.block_size
    number_of_blocks = nblocks(mesh)
    # The keys mark a complete cache: set them only after both passes, so an
    # exception cannot leave a half-built cache that looks current.
    empty!(cache.keys)
    previous_blocks = length(cache.values)
    resize!(cache.values, number_of_blocks)
    for b in 1:number_of_blocks
        if b > previous_blocks || size(cache.values[b]) != (nx + 8, ny + 8)
            cache.values[b] = Matrix{T}(undef, nx + 8, ny + 8)
        end
        fill!(cache.values[b], T(NaN))
    end
    indices_by_key = Dict(
        block.key => index for (index, block) in pairs(mesh.blocks)
    )
    lattice = _finest_lattice_size(mesh)
    ghost_counts = Vector{Int}(undef, number_of_blocks)
    _parallel_for(number_of_blocks; work = _block_work()) do b
        ghosts = 0
        for j in -3:(ny + 4), i in -3:(nx + 4)
            1 <= i <= nx && 1 <= j <= ny && continue
            isnothing(_height_ghost_cell(mesh, mesh.blocks[b], i, j, lattice)) ||
                (ghosts += 1)
        end
        ghost_counts[b] = ghosts
    end
    ghost_offsets = _csr_offsets(ghost_counts)
    donor_counts = Vector{Int}(undef, ghost_offsets[end] - 1)
    node_type = _tree_node_type(mesh.root)
    # Pass 1 counts the donors of each halo cell; pass 2 stores them.
    for pass in 1:2
        donor_offsets = pass == 1 ? nothing : _csr_offsets(donor_counts)
        if pass == 2
            resize!(cache.ghosts, length(donor_counts))
            resize!(cache.donors, donor_offsets[end] - 1)
        end
        _parallel_for(number_of_blocks; work = _block_work()) do b
            block = mesh.blocks[b]
            candidate_nodes = node_type[]
            candidate_blocks = Int[]
            ghost = ghost_offsets[b]
            for j in -3:(ny + 4), i in -3:(nx + 4)
                1 <= i <= nx && 1 <= j <= ny && continue
                ghost_cell = _height_ghost_cell(mesh, block, i, j, lattice)
                isnothing(ghost_cell) && continue
                xlo, ylo, scale = ghost_cell
                if pass == 1
                    donor_counts[ghost] = _height_ghost_donors!(
                        nothing, 0, mesh, indices_by_key, candidate_nodes,
                        candidate_blocks, xlo, ylo, scale, T,
                    )
                else
                    _height_ghost_donors!(
                        cache.donors, donor_offsets[ghost], mesh, indices_by_key,
                        candidate_nodes, candidate_blocks, xlo, ylo, scale, T,
                    )
                    cache.ghosts[ghost] = HeightGhost(
                        b, i + 4, j + 4, donor_offsets[ghost], donor_counts[ghost],
                    )
                end
                ghost += 1
            end
        end
    end
    append!(cache.keys, block.key for block in mesh.blocks)
    return cache
end
function _fill_height_values!(field)
    mesh, cache = field.mesh, _height_cache!(field)
    T = eltype(field)
    nx, ny = mesh.block_size
    _parallel_for(nblocks(mesh); work = _block_work()) do b
        if isnothing(field.geometry)
            cache.values[b][5:(nx + 4), 5:(ny + 4)] .= interior(field, b)
        else
            destination = @view cache.values[b][5:(nx + 4), 5:(ny + 4)]
            fraction = interior(field.conditional_fraction, b)
            open = interior(field.geometry.open_fraction, b)
            tolerance = 64eps(T)
            @inbounds for j in axes(destination, 2), i in axes(destination, 1)
                # A height column may terminate at a solid boundary, but it
                # must never integrate the solid as if it were the gas phase.
                # Cut and covered cells are therefore unavailable to the LHF.
                # Triple cells use a separate solid-aware generalized fit.
                destination[i, j] = open[i, j] >= one(T) - tolerance ?
                    fraction[i, j] : T(NaN)
            end
        end
    end
    donors = cache.donors
    @_parallel for ghost_index in 1:length(cache.ghosts)
        ghost = cache.ghosts[ghost_index]
        value = zero(eltype(field))
        valid = true
        for donor_index in ghost.first_donor:(ghost.first_donor + ghost.donor_count - 1)
            donor = donors[donor_index]
            ref = donor.cell
            if !isnothing(field.geometry) &&
                    _get(field.geometry.open_fraction, ref) <
                    one(eltype(field)) - 64eps(eltype(field))
                valid = false
                break
            end
            c = _conditional_fraction(field, ref)
            portion = c == 0 || c == 1 ? c : _plane_fraction(
                    _get(field.normal_x, ref), _get(field.normal_y, ref),
                    _get(field.intercept, ref), donor.bounds...
                )
            value += donor.weight * portion
        end
        cache.values[ghost.block][ghost.i, ghost.j] = valid ?
            clamp(value, zero(value), one(value)) : eltype(field)(NaN)
    end
    return cache.values
end

# Height is in cell units relative to the column's central cell. Strictly
# monotone mixed values and pure endpoints enforce thesis Sec. 2.4's validity.
function _local_height(values, i, j, axis, orientation; radius = 3)
    total = zero(eltype(values));previous = one(eltype(values))
    tol = 64eps(eltype(values));start = nothing
    for k in -radius:radius
        ii, jj = axis == 1 ? (i + k, j) : (i, j + k)
        available = checkbounds(Bool, values, ii, jj) && isfinite(values[ii, jj])
        if !available
            isnothing(start) && continue
            break
        end
        c = values[ii, jj];v = orientation > 0 ? c : 1 - c
        if isnothing(start)
            abs(v - 1) <= tol || return nothing
            start = k
        else
            v > previous + tol && return nothing
            tol < v < 1 - tol && abs(v - previous) <= tol && return nothing
        end
        total += v;previous = v
    end
    isnothing(start) && return nothing
    abs(previous) <= tol || return nothing
    return total + start - 0.5
end

@inline function _height_quality(principal)
    angle = acos(clamp(principal, zero(principal), one(principal)))
    pi_t = oftype(principal, pi)
    t = clamp(
        (pi_t / 4 + pi_t / 20 - angle) / (pi_t / 10),
        zero(principal), one(principal)
    )
    return t * t * (3 - 2t) # approved correction to the thesis's printed polynomial
end

# Height-function coverage of a candidate axis whose normal component is
# `principal`: one within π/4 of the axis (the principal direction), fading
# with the same smoothstep over the last π/20 before the quality cutoff
# 3π/10 of `_height_quality`.
@inline function _height_coverage(principal)
    angle = acos(clamp(principal, zero(principal), one(principal)))
    pi_t = oftype(principal, pi)
    t = clamp(
        (pi_t / 4 + pi_t / 20 - angle) / (pi_t / 20),
        zero(principal), one(principal)
    )
    return t * t * (3 - 2t)
end

# Locality of a height-function candidate whose central height (interface
# crossing of the cell's own column, in cells from the cell centre) is
# `height`: one while the crossing lies in the cell (|height| ≤ 1/2), fading
# with the same smoothstep to zero when it reaches the centre of the
# neighbouring cell (|height| = 1). A nearly full or empty cell whose column
# crosses the interface in a neighbour carries that neighbour's curvature.
@inline function _height_locality(height)
    t = clamp(2 * (1 - abs(height)), zero(height), one(height))
    return t * t * (3 - 2t)
end

@inline function _lhf_curvature(slope, norm, difference, orientation, normal_h, tangent_h)
    second = difference * normal_h / tangent_h^2
    return -orientation * second / norm^3
end

# In column-width units an arc has sin(θ) = u + vx, where θ is the
# tangent angle. Its height is const - sqrt(1 - (u+vx)^2)/v. The primitive
# F'(y) = sqrt(1-y²) gives the three column averages. First and second
# differences eliminate the unknown offset.
@inline function _arc_differences(f, v)
    s = (-f[1] + f[2] + f[3] - f[4]) / (2v^2)
    d = (f[1] - 3f[2] + 3f[3] - f[4]) / v^2
    return s, d
end

@inline function _arc_predictions(u, v)
    edges = (-1.5, -0.5, 0.5, 1.5)
    y = map(x -> u + x * v, edges)
    z = map(t -> sqrt(1 - t^2), y)
    F = map((t, r) -> (t * r + asin(t)) / 2, y, z)
    slope, difference = _arc_differences(F, v)

    # ∂u F = z, ∂v F = xz; the common v⁻² adds -2/v times each prediction.
    a, c = _arc_differences(z, v)
    b, e = _arc_differences(map(*, edges, z), v)
    return slope, difference, a, b - 2slope / v, c, e - 2difference / v
end

function _integrated_arc_fit(s, d, scale)
    # The column averages give k = v + 3(1+s²)v³/8 + O(v⁵). Use a monotone
    # inverse for shallow or infeasible fits. Its O(k⁵) error balances
    # cancellation in the F differences, O(eps/k²), at eps^(1/7).
    k = d / scale^3
    approx = k / sqrt(1 + 0.75 * (k * scale)^2)
    abs(k) < eps(Float64)^(1 / 7) && return approx

    v = approx
    u = s / scale
    # Remove the leading column-averaging error from sin(θ(0)).
    u *= 1 - 0.625 * v^2 / (1 - u^2)
    for _ in 1:8
        abs(u) + 1.5abs(v) < 1 && abs(v) > 1.0e-4 || return approx
        slope, difference, a, b, c, e = _arc_predictions(u, v)
        det = a * e - b * c
        abs(det) > 1.0e-14 || return approx
        ds, dd = slope - s, difference - d
        du = (e * ds - b * dd) / det
        dv = (a * dd - c * ds) / det
        u -= du
        v -= dv
        if max(abs(du), abs(dv)) < 2.0e-11
            return abs(u) + 1.5abs(v) < 1 ? v : approx
        end
    end
    return approx
end

@inline function _integrated_arc_curvature(slope, norm, difference, orientation, normal_h, tangent_h)
    d = difference * (normal_h / tangent_h)
    return -orientation * _integrated_arc_fit(slope, d, norm) / tangent_h
end

@inline function _arc_interior(field, ref)
    !isnothing(field.geometry) && _get(field.geometry.open_fraction, ref) < 1 && return false
    block = field.mesh.blocks[ref.block]
    for wall in 1:4
        _in_wall_row(field.mesh, block, ref.i, ref.j, wall) && return false
    end
    return true
end

# Only cells with positive height coverage donate, never recipients. Extend
# curvature, not a pressure potential: neither gravity nor the velocity
# representation is involved. Keep contact and embedded fits untouched.
function _extend_arc_curvature!(field)
    mesh = field.mesh
    nx, ny = mesh.block_size
    cells = CartesianIndices((nx, ny, nblocks(mesh)))
    graph = _mesh_cell_connectivity(mesh)
    for (idx, ijb) in enumerate(cells)
        i, j, b = Tuple(ijb)
        ref = CellRef(b, i, j)
        0 < _conditional_fraction(field, ref) < 1 || continue
        iszero(_get(field.curvature_quality, ref)) && _arc_interior(field, ref) || continue
        total = kappa = zero(eltype(field))
        for p in graph.offsets[idx]:(graph.offsets[idx + 1] - 1)
            ii, jj, bb = Tuple(cells[graph.neighbours[p]])
            donor = CellRef(bb, ii, jj)
            q = _get(field.curvature_quality, donor)
            q > 0 && _arc_interior(field, donor) || continue
            c = _conditional_fraction(field, donor)
            w = c * (1 - c) * q
            w > 0 || continue
            total += w
            kappa += (w / total) * (_get(field.curvature, donor) - kappa)
        end
        total > 0 && _set!(field.curvature, _clip_curvature_to_mesh(kappa, mesh.blocks[b].spacing), ref)
    end
    return field
end

# Transport can partition one minority volume between two adjacent cells
# in either order. For a complete column with at most two contiguous cuts,
# use their sum if interchanging them would not change the majority phase.
# Never join across a pure cell, a majority reversal or unavailable data.
function _stacked_height(values, i, j, axis, orientation)
    T = eltype(values)
    tol, half = 64eps(T), T(0.5)
    previous, total = one(T), zero(T)
    mixed = 0
    for k in -3:3
        ii, jj = axis == 1 ? (i + k, j) : (i, j + k)
        checkbounds(Bool, values, ii, jj) || return nothing
        c = values[ii, jj]
        isfinite(c) || return nothing
        v = orientation > 0 ? c : one(T) - c
        if v >= 1 - tol
            previous >= 1 - tol && k < 3 || return nothing
        elseif v <= tol
            k > -3 || return nothing
        else
            mixed += 1
            mixed <= 2 && abs(k) < 3 && previous > tol || return nothing
            v < previous - tol || (v - half) * (previous - half) > 0 || return nothing
        end
        previous = v
        total += v
    end
    return total - T(3.5)
end

function _lhf_geometry(values, i, j, spacing, candidate_curvature = _lhf_curvature)
    # Strict heights always take precedence, including on the other axis.
    # This fallback is for geometry only, not the height validity test for AMR.
    result = _lhf_geometry(values, i, j, spacing, candidate_curvature, _local_height)
    isnothing(result) || return result
    return _lhf_geometry(values, i, j, spacing, candidate_curvature, _stacked_height)
end

function _lhf_geometry(values, i, j, spacing, candidate_curvature, column)
    T = promote_type(eltype(values), typeof(spacing[1]), typeof(spacing[2]))
    candidates = ntuple(_ -> ntuple(_ -> zero(T), 5), 4)
    count = 0
    has_axis = (false, false)
    for axis in 1:2,orientation in (-1, 1)
        heights = ntuple(3) do k
            offset = k - 2
            ii, jj = axis == 1 ? (i, j + offset) : (i + offset, j)
            column(values, ii, jj, axis, orientation)
        end
        any(isnothing, heights) && continue
        hm, h0, hp = heights
        # A stacked sheet must have one unambiguous principal axis and
        # all three volume-equivalent crossings within one cell of each other.
        if column === _stacked_height
            maximum(heights) - minimum(heights) < 1 || continue
        end
        normal_h, tangent_h = spacing[axis], spacing[3 - axis]
        slope = (hp - hm) * normal_h / (2tangent_h)
        norm = sqrt(1 + slope^2)
        principal, tangent = orientation / norm, -orientation * slope / norm
        nx, ny = axis == 1 ? (principal, tangent) : (tangent, principal)
        quality = _height_quality(abs(principal))
        quality > 0 || continue
        # Outward liquid normal; convex liquid droplets have positive curvature.
        curvature = candidate_curvature(
            slope, norm, hp - 2h0 + hm, orientation, normal_h, tangent_h,
        )
        count += 1
        candidates = Base.setindex(
            candidates, T.((nx, ny, curvature, quality, _height_locality(h0))), count,
        )
        has_axis = Base.setindex(has_axis, true, axis)
    end
    count == 0 && return nothing
    column === _stacked_height && count > 1 && return nothing
    nx = ny = kappa = locality = weight = zero(T)
    for index in 1:count
        c = candidates[index]
        product = one(T)
        for j in 1:count
            index == j && continue
            product *= one(T) - candidates[j][4]
        end
        w = c[4] * product
        nx += w * c[1]; ny += w * c[2]; kappa += w * c[3]; locality += w * c[5]
        weight += w
    end
    weight > 0 || return nothing
    # Height-function coverage at the blended normal: one if an axis with a
    # candidate is the principal direction (within π/4, always so with both
    # axes), fading smoothly to zero as a secondary-axis candidate approaches
    # its cutoff angle; times the blended locality of the candidates.
    scale = hypot(nx, ny)
    coverage = max(
        has_axis[1] ? _height_coverage(abs(nx) / scale) : zero(T),
        has_axis[2] ? _height_coverage(abs(ny) / scale) : zero(T),
    )
    return nx, ny, kappa / weight, coverage * locality / weight
end

"""Return `(valid, filament)` for the thesis curvature-AMR tests.

`valid` means that at least one signed principal direction supplies the three
parallel columns needed by the centred LHF reconstruction. `filament` detects
two interfaces in the central seven-cell column: both endpoints contain the
same pure phase while an interior value contains the other phase. Such a
column contains the positive- and negative-facing height branches that a
single PLIC plane cannot represent.
"""
function _lhf_refinement_status(values, i, j; radius = 3)
    valid = false
    filament = false
    tol = 64eps(eltype(values))
    for axis in 1:2
        for orientation in (-1, 1)
            direction_valid = true
            for offset in -1:1
                ii, jj = axis == 1 ?
                    (i, j + offset) : (i + offset, j)
                if isnothing(
                        _local_height(
                            values, ii, jj, axis, orientation; radius
                        )
                    )
                    direction_valid = false
                    break
                end
            end
            valid |= direction_valid
        end
        column = ntuple(2radius + 1) do position
            offset = position - radius - 1
            ii, jj = axis == 1 ? (i + offset, j) : (i, j + offset)
            checkbounds(Bool, values, ii, jj) ? values[ii, jj] :
                eltype(values)(NaN)
        end
        all(isfinite, column) || continue
        low, high = first(column), last(column)
        if low <= tol && high <= tol
            filament |= any(value -> value > tol, column[2:(end - 1)])
        elseif low >= 1 - tol && high >= 1 - tol
            filament |= any(
                value -> value < 1 - tol, column[2:(end - 1)]
            )
        end
    end
    return valid, filament
end

# WY (2010), Sec. 2.1: central-difference orientation, three-cell columns,
# and a one-sided difference selected by c>1/2 and the transverse normal.
function _wy_normal(values, i, j)
    gx = values[i - 1, j] - values[i + 1, j]
    gy = values[i, j - 1] - values[i, j + 1]
    axis = abs(gx) > abs(gy) ? 1 : 2
    principal = axis == 1 ? gx : gy
    tangent = axis == 1 ? gy : gx
    orientation = principal < 0 ? -one(principal) : one(principal)
    direction = (tangent < 0 ? -1 : 1) *
        (values[i, j] > oftype(values[i, j], 0.5) ? 1 : -1)
    h0 = h1 = zero(eltype(values))
    for k in -1:1
        ii, jj = axis == 1 ? (i + k, j) : (i, j + k)
        di, dj = axis == 1 ? (0, direction) : (direction, 0)
        h0 += values[ii, jj]
        h1 += values[ii + di, jj + dj]
    end
    transverse = -(h1 - h0) / direction
    return axis == 1 ? (orientation, transverse) : (transverse, orientation)
end

# Masked WY estimate for a triple cell. Ratios of physical liquid and open
# volume also exclude covered donors in fine-to-coarse halos. One-sided
# differences use the centre if a neighbour is covered and are scaled to the
# same two-cell span as central differences. Column differences contain only
# pairs for which both fractions represent fluid.
function _solid_aware_wy_normal(values, open, i, j)
    fraction(ii, jj) = values[ii, jj] / open[ii, jj]
    center = fraction(i, j)
    function difference(di, dj)
        lower = open[i - di, j - dj] > 0
        upper = open[i + di, j + dj] > 0
        lower && upper && return fraction(i - di, j - dj) -
            fraction(i + di, j + dj)
        lower && return 2 * (fraction(i - di, j - dj) - center)
        upper && return 2 * (center - fraction(i + di, j + dj))
        return zero(center)
    end
    gx, gy = difference(1, 0), difference(0, 1)
    axis = abs(gx) > abs(gy) ? 1 : 2
    principal = axis == 1 ? gx : gy
    tangent = axis == 1 ? gy : gx
    orientation = principal < 0 ? -one(principal) : one(principal)
    direction = (tangent < 0 ? -1 : 1) *
        (center > oftype(center, 0.5) ? 1 : -1)
    for side in (direction, -direction)
        delta = zero(center)
        pairs = 0
        for k in -1:1
            ii, jj = axis == 1 ? (i + k, j) : (i, j + k)
            di, dj = axis == 1 ? (0, side) : (side, 0)
            if open[ii, jj] > 0 && open[ii + di, jj + dj] > 0
                delta += fraction(ii + di, jj + dj) - fraction(ii, jj)
                pairs += 1
            end
        end
        if pairs > 0
            transverse = -delta * (oftype(center, 3) / pairs) / side
            return axis == 1 ? (orientation, transverse) :
                (transverse, orientation)
        end
    end
    transverse = iszero(principal) ? zero(center) : tangent / abs(principal)
    return axis == 1 ? (orientation, transverse) : (transverse, orientation)
end

function _interface_centroid(nx, ny, a)
    T = promote_type(typeof(nx), typeof(ny), typeof(a))
    half = T(0.5)
    tolerance = T(64) * eps(T)
    points = ntuple(_ -> (zero(T), zero(T)), 4)
    count = 0
    for axis in 1:2, edge in (-half, half)
        if axis == 1
            abs(ny) > eps(T) || continue
            y = (a - nx * edge) / ny
            -half - tolerance <= y <= half + tolerance || continue
            point = (edge, clamp(y, -half, half))
        else
            abs(nx) > eps(T) || continue
            x = (a - ny * edge) / nx
            -half - tolerance <= x <= half + tolerance || continue
            point = (clamp(x, -half, half), edge)
        end
        # Match unique!'s isequal semantics, including signed zeros.
        duplicate = false
        for i in 1:count
            if isequal(points[i], point)
                duplicate = true
                break
            end
        end
        duplicate && continue
        count += 1
        points = Base.setindex(points, point, count)
    end
    count == 0 && return (zero(T), zero(T))
    return (
        sum(points[i][1] for i in 1:count) / count,
        sum(points[i][2] for i in 1:count) / count,
    )
end

function _ghf_fit(points, normal, origin, h; contact = nothing)
    length(points) + (!isnothing(contact) ? 1 : 0) >= 3 || return nothing
    nx, ny = normal
    T = promote_type(typeof(nx), typeof(ny), typeof(origin[1]), typeof(h))
    number_of_rows = length(points) + (!isnothing(contact) ? 1 : 0)
    matrix = Matrix{T}(undef, number_of_rows, 3)
    rhs = Vector{T}(undef, number_of_rows)
    for (i, (x, y, w)) in pairs(points)
        dx, dy = (x - origin[1]) / h, (y - origin[2]) / h
        tangent = -ny * dx + nx * dy
        weight = sqrt(w)
        matrix[i, :] .= (weight * tangent^2, weight * tangent, weight)
        rhs[i] = weight * (nx * dx + ny * dy)
    end
    if !isnothing(contact)
        tangent_coordinate, wall_normal, cosine = contact
        tangent = (-ny, nx)
        projection = tangent[1] * wall_normal[1] +
            tangent[2] * wall_normal[2]
        weight = T(1.0e3)
        row = number_of_rows
        matrix[row, :] .= weight .* (
            -2tangent_coordinate * projection, -projection, zero(T),
        )
        rhs[row] = weight * (
            cosine - nx * wall_normal[1] - ny * wall_normal[2]
        )
    end
    singular = svdvals(matrix)
    rank_tolerance = max(T(1.0e-10), T(64) * eps(T))
    minimum(singular) > rank_tolerance * maximum(singular) || return nothing
    a, b, _ = matrix \ rhs
    scale = sqrt(1 + b * b)
    return (nx + b * ny) / scale, (ny - b * nx) / scale, -2a / (h * scale^3)
end

function _embedded_ghf_constraint(
        field, ref, normal, origin, h,
    )
    geometry = field.geometry
    theta = field.embedded_contact_angle
    (isnothing(geometry) || isnothing(theta)) && return nothing
    solid_fraction = _get(geometry.solid.fraction, ref)
    zero(eltype(field)) < solid_fraction < one(eltype(field)) || return nothing
    hx, hy = field.mesh.blocks[ref.block].spacing
    interface_matrix = (
        _get(field.normal_x, ref) / hx,
        _get(field.normal_y, ref) / hy,
    )
    solid_matrix = (
        _get(geometry.solid.normal_x, ref) / hx,
        _get(geometry.solid.normal_y, ref) / hy,
    )
    determinant = interface_matrix[1] * solid_matrix[2] -
        interface_matrix[2] * solid_matrix[1]
    scale = hypot(interface_matrix...) * hypot(solid_matrix...)
    abs(determinant) > 256eps(eltype(field)) * scale || return nothing
    interface_rhs = _get(field.intercept, ref)
    solid_rhs = _get(geometry.solid.intercept, ref)
    x = (
        interface_rhs * solid_matrix[2] -
            interface_matrix[2] * solid_rhs
    ) / determinant
    y = (
        interface_matrix[1] * solid_rhs -
            interface_rhs * solid_matrix[1]
    ) / determinant
    abs(x) <= hx * (0.5 + 256eps(eltype(field))) &&
        abs(y) <= hy * (0.5 + 256eps(eltype(field))) || return nothing
    wall_norm = hypot(solid_matrix...)
    wall_normal = (
        solid_matrix[1] / wall_norm, solid_matrix[2] / wall_norm,
    )
    tangent_coordinate = (
        -normal[2] * (x - origin[1]) +
            normal[1] * (y - origin[2])
    ) / h
    return tangent_coordinate, wall_normal, cos(theta)
end
function _ghf_geometry(
        field, values, b, i, j,
        previous_normal_x = field.normal_x,
        previous_normal_y = field.normal_y,
        previous_intercept = field.intercept,
        ; enforce_contact = true, sample_radius = 1,
    )
    ref = CellRef(b, i, j)
    hx, hy = field.mesh.blocks[b].spacing
    mx, my = _get(field.normal_x, ref), _get(field.normal_y, ref)
    norm = hypot(mx / hx, my / hy)
    normal = (mx / hx / norm, my / hy / norm)
    centroid = _interface_centroid(mx, my, _get(field.intercept, ref))
    origin = (hx * centroid[1], hy * centroid[2])
    h = min(hx, hy)
    contact = enforce_contact ?
        _embedded_ghf_constraint(field, ref, normal, origin, h) : nothing
    T = promote_type(eltype(field), typeof(hx), typeof(hy))
    points = NTuple{3, T}[]
    function addpoint(x, y, w)
        w > 0 || return
        any(p -> hypot(p[1] - x, p[2] - y) <= h / 2, points) && return
        return push!(points, T.((x, y, w)))
    end
    for dj in -sample_radius:sample_radius, di in -sample_radius:sample_radius,
            axis in 1:2, orientation in (-1, 1)
        height = _local_height(values, i + 4 + di, j + 4 + dj, axis, orientation)
        isnothing(height) && continue
        x, y = axis == 1 ? ((di + height) * hx, dj * hy) : (di * hx, (dj + height) * hy)
        addpoint(x, y, max(0, orientation * normal[axis])^2)
    end
    fit = _ghf_fit(points, normal, origin, h; contact)
    !isnothing(fit) && return _orient_ghf_geometry(
        fit, normal, field, ref,
    )
    # Thesis fallback: fit neighbouring interface centroids with unit weights.
    # Try its immediate 3x3 neighbourhood first. If that contains fewer than
    # three separated points, grow the same local-level centroid fit by one
    # ring at a time. This is needed for a locally under-resolved tangent arc
    # (especially beside a wall); returning a WY plane with NaN curvature
    # would make the subsequent surface-tension force undefined.
    for radius in 1:3
        empty!(points)
        for dj in -radius:radius,di in -radius:radius
            ii, jj = i + 4 + di, j + 4 + dj
            c = values[ii, jj]
            isfinite(c) && 0 < c < 1 || continue
            local_i, local_j = i + di, j + dj
            if 1 <= local_i <= field.mesh.block_size[1] &&
                    1 <= local_j <= field.mesh.block_size[2]
                neighbour = CellRef(b, local_i, local_j)
                nx = _get(previous_normal_x, neighbour)
                ny = _get(previous_normal_y, neighbour)
                a = _get(previous_intercept, neighbour)
            else
                checkbounds(Bool, values, ii - 1, jj - 1) &&
                    checkbounds(Bool, values, ii + 1, jj + 1) || continue
                all(
                    isfinite,
                    @view(values[(ii - 1):(ii + 1), (jj - 1):(jj + 1)])
                ) || continue
                nx, ny = _wy_normal(values, ii, jj)
                a = _plane_intercept(c, nx, ny)
            end
            cx, cy = _interface_centroid(nx, ny, a)
            addpoint((di + cx) * hx, (dj + cy) * hy, 1.0)
        end
        fit = _ghf_fit(points, normal, origin, h; contact)
        !isnothing(fit) && return _orient_ghf_geometry(
            fit, normal, field, ref,
        )
    end
    return nothing
end

@inline function _orient_ghf_geometry(geometry, seed_normal, field, ref)
    alignment = geometry[1] * seed_normal[1] +
        geometry[2] * seed_normal[2]
    if !isnothing(field.geometry) &&
            zero(eltype(field)) <
            _get(field.geometry.solid.fraction, ref) < one(eltype(field))
        hx, hy = field.mesh.blocks[ref.block].spacing
        wx = _get(field.geometry.solid.normal_x, ref) / hx
        wy = _get(field.geometry.solid.normal_y, ref) / hy
        wall_scale = hypot(wx, wy)
        if wall_scale > eps(eltype(field))
            tx, ty = -wy / wall_scale, wx / wall_scale
            seed_tangent = seed_normal[1] * tx + seed_normal[2] * ty
            fitted_tangent = geometry[1] * tx + geometry[2] * ty
            tolerance = sqrt(eps(eltype(field)))
            if abs(seed_tangent) > tolerance &&
                    abs(fitted_tangent) > tolerance
                alignment = seed_tangent * fitted_tangent
            end
        end
    end
    alignment >= 0 && return geometry
    return -geometry[1], -geometry[2], -geometry[3]
end

# At a physical wall the centred height stencil has one column outside the
# domain.  Recover the PLIC normal from the boundary column and its first
# inward neighbour instead.  This is a geometric, one-sided two-point
# approximation: it deliberately contains no contact-angle information.
function _one_sided_wall_normal(field, values, b, i, j)
    mesh = field.mesh
    block = mesh.blocks[b]
    ref = CellRef(b, i, j)
    center = cellcenter(mesh, b, i, j)
    T = promote_type(eltype(field), typeof(block.spacing[1]))
    candidates = NTuple{3, T}[]
    for wall in 1:4
        axis = wall <= 2 ? 1 : 2
        mesh.periodic[axis] && continue
        inward = isodd(wall) ? 1 : -1
        boundary = mesh.origin[axis] +
            (inward == 1 ? zero(T) : mesh.extent[axis])
        abs(center[axis] - boundary) <=
            block.spacing[axis] * (T(0.5) + T(64) * eps(T)) || continue
        _plic_touches_wall(field, ref, wall) || continue
        tangent = 3 - axis

        # Interface represented as a height in the wall-tangent direction.
        # Its derivative in the wall-normal direction is one-sided.
        seed = tangent == 1 ?
            _get(field.normal_x, ref) : _get(field.normal_y, ref)
        orientation = seed < 0 ? -1 : 1
        h0 = _local_height(
            values, i + 4, j + 4, tangent, orientation,
        )
        ii, jj = axis == 1 ?
            (i + 4 + inward, j + 4) : (i + 4, j + 4 + inward)
        h1 = _local_height(values, ii, jj, tangent, orientation)
        if !isnothing(h0) && !isnothing(h1)
            H0, H1 = h0 * block.spacing[tangent],
                h1 * block.spacing[tangent]
            slope = inward * (H1 - H0) / block.spacing[axis]
            scale = sqrt(one(T) + slope * slope)
            principal = orientation / scale
            wall_component = -orientation * slope / scale
            nx, ny = tangent == 1 ?
                (principal, wall_component) : (wall_component, principal)
            # A steep graph is less accurate but is still preferable to
            # imposing an unrelated wall angle.  The bounded LHF quality is
            # retained for selecting between valid corner candidates.
            quality = max(_height_quality(abs(principal)), sqrt(eps(T)))
            push!(candidates, T.((nx, ny, quality)))
        end
    end
    isempty(candidates) && return nothing
    # The quality measure chooses the graph whose principal normal component
    # is largest.  Equal-quality candidates are averaged, which removes a
    # directional bias when both tangential neighbours are available.
    best = maximum(c[3] for c in candidates)
    tolerance = T(64) * eps(T) * max(one(T), best)
    nx = ny = weight = zero(T)
    for candidate in candidates
        candidate[3] + tolerance >= best || continue
        nx += candidate[3] * candidate[1]
        ny += candidate[3] * candidate[2]
        weight += candidate[3]
    end
    weight > 0 || return nothing
    scale = hypot(nx, ny)
    scale > eps(T) || return nothing
    return nx / scale, ny / scale
end

function _plic_touches_wall(field, ref, wall)
    T = eltype(field)
    axis = wall <= 2 ? 1 : 2
    inward = isodd(wall) ? 1 : -1
    normal_coordinate = -T(inward) / T(2)
    tangent = 3 - axis
    mx = _get(field.normal_x, ref)
    my = _get(field.normal_y, ref)
    intercept = _get(field.intercept, ref)
    normal_component = axis == 1 ? mx : my
    tangent_component = tangent == 1 ? mx : my
    values = (
        normal_component * normal_coordinate - tangent_component / T(2) - intercept,
        normal_component * normal_coordinate + tangent_component / T(2) - intercept,
    )
    tolerance = T(128) * eps(T) *
        max(one(T), abs(intercept), abs(mx), abs(my))
    return min(values...) <= tolerance && max(values...) >= -tolerance
end


function _wall_height(values, i, j, axis, inward, orientation)
    height = zero(eltype(values));previous = one(eltype(values))
    for k in 0:3
        ii, jj = axis == 1 ? (i + inward * k, j) : (i, j + inward * k)
        checkbounds(Bool, values, ii, jj) || return nothing
        c = values[ii, jj]
        isfinite(c) || return nothing
        v = orientation > 0 ? c : 1 - c
        v <= previous + 64eps(eltype(values)) || return nothing
        height += v;previous = v
    end
    previous <= 64eps(eltype(values)) || return nothing
    return height
end

# Thesis st_curvature.tex: height Neumann data for near-right angles; a
# quadratic with unknown contact location for acute/obtuse angles.  The
# domain-wall contact angle is a curvature boundary condition. It must not
# replace the normal or PLIC plane used to advect the interface.
function _contact_curvature(field, values, b, i, j)
    all(isnothing, field.contact_angles) && return nothing
    mesh = field.mesh;block = mesh.blocks[b];ref = CellRef(b, i, j)
    center = cellcenter(mesh, b, i, j)
    for wall in 1:4
        theta = field.contact_angles[wall]
        isnothing(theta) && continue
        axis = wall <= 2 ? 1 : 2
        mesh.periodic[axis] && continue
        inward = isodd(wall) ? 1 : -1
        boundary = mesh.origin[axis] + (inward == 1 ? 0 : mesh.extent[axis])
        abs(center[axis] - boundary) <= block.spacing[axis] * (0.5 + 64eps(eltype(field))) || continue
        _plic_touches_wall(field, ref, wall) || continue
        tangent = 3 - axis
        if abs(theta - pi / 2) <= pi / 4
            principal = tangent
            seed = principal == 1 ? _get(field.normal_x, ref) : _get(field.normal_y, ref)
            orientation = seed < 0 ? -1 : 1
            h0 = _local_height(values, i + 4, j + 4, principal, orientation)
            ii, jj = axis == 1 ? (i + 4 + inward, j + 4) : (i + 4, j + 4 + inward)
            h1 = _local_height(values, ii, jj, principal, orientation)
            (isnothing(h0)||isnothing(h1)) && continue
            normal_h, tangent_h = block.spacing[principal], block.spacing[axis]
            H0, H1 = h0 * normal_h, h1 * normal_h
            derivative = -cos(theta) / (orientation * sin(theta))
            Hghost = H0 - derivative * tangent_h
            slope = (H1 - Hghost) / (2tangent_h)
            second = (H1 - 2H0 + Hghost) / tangent_h^2
            scale = sqrt(1 + slope * slope)
            return -orientation * second / scale^3
        else
            orientation = cos(theta) > 0 ? 1 : -1
            seed = tangent == 1 ? _get(field.normal_x, ref) : _get(field.normal_y, ref)
            direction = -(seed < 0 ? -1 : 1) * orientation
            ii, jj = tangent == 1 ? (i + 4 + direction, j + 4) : (i + 4, j + 4 + direction)
            h0 = _wall_height(values, ii, jj, axis, inward, orientation)
            ii, jj = tangent == 1 ? (ii + direction, jj) : (ii, jj + direction)
            h1 = _wall_height(values, ii, jj, axis, inward, orientation)
            (isnothing(h0)||isnothing(h1)) && continue
            H0, H1 = h0 * block.spacing[axis], h1 * block.spacing[axis]
            H1 > H0 > 0 || continue
            h = block.spacing[tangent];slope_wall = abs(tan(theta))
            root = sqrt(4H0 * H1 + h * h * slope_wall^2)
            # Rationalization avoids cancellation for a nearly planar interface.
            A = ((H1 - H0)^2 - h * h * slope_wall^2) / (h * h * (H0 + H1 + root))
            B = (H1 - H0) / h - A * h
            slope = B - 2A * h
            scale = sqrt(1 + slope * slope)
            return -orientation * 2A / scale^3
        end
    end
    return nothing
end

"""Set the energy-consistent curvature of the contact-line cells (techref
ch. 8, Contact-line curvature), after the PLIC passes of [`reconstruct!`](@ref).

A cut cell whose centre lies in the first row along a domain wall with a
contact angle `θ_w` (axis not periodic) gets `κ = (cos θ - cos θ_w)/h`, `h`
the cell size normal to the wall, with `cos θ = -o s/√(1 + s²)` the angle of
the chord between the wall-parallel local heights `H₁` of its own column and
`H₂` of the column one row inward (both relative to the cell's tangential
centre, in cells), `s = (H₂ - H₁) h_t/h` the chord's slope (`h_t` the cell
size along the wall) and `o = ±1` the orientation of the columns (`o = 1`:
liquid on the low side). With the wetted wall length `h_t H₁` (the liquid
volume of the row over `h`) and the chord between the two row centres,
`σκ` is the derivative `∂E/∂V₁` of the contact-line energy
`E = σ(|chord| - cos θ_w h_t H₁)` by the liquid volume of the row, the same for
every cut cell of the row, so that the capillary work of a transport through
the row is the change of the surface and wall energy. A cell without both
heights takes the cosine of the nearest cell with both in its contiguous run of
cut cells of the row ([`_wall_run_cosine`](@ref)); a run without any (for
example next to an embedded solid) keeps the curvature of the reconstruction.
The heights come from the final PLIC planes (the halo values of the height
columns use them); they are refilled only if a cut cell lies in a first wall
row."""
function _contact_line_curvature!(field)
    all(isnothing, field.contact_angles) && return field
    mesh = field.mesh
    T = eltype(field)
    nx = mesh.block_size[1]
    # `cos θ_w` per wall (`NaN`: none), concrete: indexing the field's tuple of
    # unions per cell allocated.
    wall_cosines = ntuple(Val(4)) do wall
        theta = field.contact_angles[wall]
        isnothing(theta) ? T(NaN) : cos(T(theta))::T
    end
    _has_contact_row_cell(field, wall_cosines) || return field
    values = _fill_height_values!(field)
    _parallel_block_columns(mesh) do b, first_j, last_j
        block = @inbounds mesh.blocks[b]
        height_values = @inbounds values[b]
        for j in first_j:last_j, i in 1:nx
            ref = CellRef(b, i, j)
            fraction = _conditional_fraction(field, ref)
            zero(T) < fraction < one(T) || continue
            for wall in 1:4
                wall_cosine = wall_cosines[wall]
                isnan(wall_cosine) && continue
                _in_wall_row(mesh, block, i, j, wall) || continue
                axis = wall <= 2 ? 1 : 2
                h = block.spacing[axis]
                ratio = T(block.spacing[3 - axis] / h)
                cosine = _wall_run_cosine(height_values, i + 4, j + 4, axis, isodd(wall) ? 1 : -1, ratio)
                isnothing(cosine) && continue
                _set!(field.curvature, (cosine - wall_cosine) / T(h), ref)
                break
            end
        end
    end
    return field
end

"""Whether the centre of cell `(i, j)` of `block` lies in the first row along
domain wall `wall` (left, right, bottom, top) of a non-periodic axis."""
@inline function _in_wall_row(mesh, block, i, j, wall)
    axis = wall <= 2 ? 1 : 2
    mesh.periodic[axis] && return false
    T = eltype(block.spacing)
    h = block.spacing[axis]
    center = block.origin[axis] + ((axis == 1 ? i : j) - T(0.5)) * h
    boundary = mesh.origin[axis] + (isodd(wall) ? zero(T) : mesh.extent[axis])
    return abs(center - boundary) <= h * (T(0.5) + 64eps(T))
end

"""Whether a cut cell lies in the first row along a wall with a contact angle
(`wall_cosines[wall]` not `NaN`); scans only the wall rows of the blocks."""
function _has_contact_row_cell(field, wall_cosines)
    mesh = field.mesh
    T = eltype(field)
    for (b, block) in pairs(mesh.blocks), wall in 1:4
        isnan(wall_cosines[wall]) && continue
        axis = wall <= 2 ? 1 : 2
        index = isodd(wall) ? 1 : mesh.block_size[axis]
        _in_wall_row(mesh, block, index, index, wall) || continue
        for k in 1:mesh.block_size[3 - axis]
            i, j = axis == 1 ? (index, k) : (k, index)
            zero(T) < _conditional_fraction(field, CellRef(b, i, j)) < one(T) && return true
        end
    end
    return false
end

"""`cos θ` of the wall row at the padded index `(i, j)` (first row along a
wall of normal axis `axis`): that of [`_wall_row_cosine`](@ref) if its
columns are valid, else that of the nearest cell with valid columns in the
contiguous run of cut cells (`0 < C < 1`) of the row through `(i, j)`, the
mean of the two at equal distance (the slope `s` is the same along a run).
The run is followed through the padded values of the block; `nothing` if it
has no cell with valid columns there."""
function _wall_run_cosine(values, i, j, axis, inward, ratio)
    cosine = _wall_row_cosine(values, i, j, axis, inward, ratio)
    isnothing(cosine) || return cosine
    T = eltype(values)
    di, dj = axis == 1 ? (0, 1) : (1, 0)
    cut(ii, jj) = checkbounds(Bool, values, ii, jj) && zero(T) < values[ii, jj] < one(T)
    low = high = true
    step = 1
    while low || high
        low = low && cut(i - step * di, j - step * dj)
        high = high && cut(i + step * di, j + step * dj)
        below = low ? _wall_row_cosine(values, i - step * di, j - step * dj, axis, inward, ratio) : nothing
        above = high ? _wall_row_cosine(values, i + step * di, j + step * dj, axis, inward, ratio) : nothing
        isnothing(below) || return isnothing(above) ? below : (below + above) / 2
        isnothing(above) || return above
        step += 1
    end
    return nothing
end

"""`cos θ` of the chord between the wall-parallel local heights of the padded
height values at `(i, j)` (first row along a wall of normal axis `axis`) and
one row inward, `ratio` the cell size along the wall over that normal to it;
`nothing` unless both columns are valid with one orientation. The columns
reach four cells to either side, the padding of the height values."""
function _wall_row_cosine(values, i, j, axis, inward, ratio)
    tangent = 3 - axis
    ii, jj = axis == 1 ? (i + inward, j) : (i, j + inward)
    for orientation in (-1, 1)
        first = _local_height(values, i, j, tangent, orientation; radius = 4)
        isnothing(first) && continue
        second = _local_height(values, ii, jj, tangent, orientation; radius = 4)
        isnothing(second) && return nothing
        slope = (second - first) * ratio
        return -orientation * slope / sqrt(1 + slope^2)
    end
    return nothing
end
