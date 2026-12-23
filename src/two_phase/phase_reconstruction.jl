# ---------------------------------------------------------------------------
# Polygon moments without heap allocation.

@inline function _clip_stack_polygon(
        xin::MVector{8, T}, yin::MVector{8, T}, count::Int,
        xout::MVector{8, T}, yout::MVector{8, T},
        nx::T, ny::T, intercept::T; keep_less::Bool,
    ) where {T}
    count > 0 || return 0
    @inbounds begin
        previous_x = xin[count]
        previous_y = yin[count]
        previous_value = nx * previous_x + ny * previous_y - intercept
        previous_inside = keep_less ? previous_value <= zero(T) :
            previous_value >= zero(T)
        result = 0
        for index in 1:count
            current_x = xin[index]
            current_y = yin[index]
            current_value = nx * current_x + ny * current_y - intercept
            current_inside = keep_less ? current_value <= zero(T) :
                current_value >= zero(T)
            if current_inside != previous_inside
                fraction = previous_value / (previous_value - current_value)
                result += 1
                if result <= 8
                    xout[result] = previous_x +
                        fraction * (current_x - previous_x)
                    yout[result] = previous_y +
                        fraction * (current_y - previous_y)
                end
            end
            if current_inside
                result += 1
                if result <= 8
                    xout[result] = current_x
                    yout[result] = current_y
                end
            end
            previous_x = current_x
            previous_y = current_y
            previous_value = current_value
            previous_inside = current_inside
        end
    end
    return min(result, 8)
end

@inline function _stack_polygon_moments(
        xv::MVector{8, T}, yv::MVector{8, T}, count::Int,
        xlo::T, xhi::T, ylo::T, yhi::T,
    ) where {T}
    center_x = T(0.5) * (xlo + xhi)
    center_y = T(0.5) * (ylo + yhi)
    count >= 3 || return zero(T), center_x, center_y
    @inbounds begin
        origin_x = xv[1]
        origin_y = yv[1]
        previous_x = xv[count] - origin_x
        previous_y = yv[count] - origin_y
        twice_area = first_x = first_y = zero(T)
        for index in 1:count
            current_x = xv[index] - origin_x
            current_y = yv[index] - origin_y
            cross = previous_x * current_y - current_x * previous_y
            twice_area += cross
            first_x += (previous_x + current_x) * cross
            first_y += (previous_y + current_y) * cross
            previous_x = current_x
            previous_y = current_y
        end
    end
    signed_area = twice_area / 2
    if signed_area < zero(T)
        signed_area = -signed_area
        first_x = -first_x
        first_y = -first_y
    end
    signed_area > zero(T) && isfinite(signed_area) ||
        return zero(T), center_x, center_y
    centroid_x = origin_x + first_x / (6signed_area)
    centroid_y = origin_y + first_y / (6signed_area)
    isfinite(centroid_x) && isfinite(centroid_y) ||
        return signed_area, center_x, center_y
    return (
        signed_area, clamp(centroid_x, xlo, xhi),
        clamp(centroid_y, ylo, yhi),
    )
end

@inline function _rectangle_phase_moments_raw(
        xlo::T, xhi::T, ylo::T, yhi::T,
        alpha::T, normal_x::T, normal_y::T, intercept::T,
        solid_fraction::T,
        solid_normal_x::T, solid_normal_y::T, solid_intercept::T,
    ) where {T}
    center_x = T(0.5) * (xlo + xhi)
    center_y = T(0.5) * (ylo + yhi)
    if !(xhi > xlo) || !(yhi > ylo) || solid_fraction >= one(T)
        return (
            zero(T), center_x, center_y,
            zero(T), center_x, center_y,
        )
    end
    x1 = MVector{8, T}(undef)
    y1 = MVector{8, T}(undef)
    x2 = MVector{8, T}(undef)
    y2 = MVector{8, T}(undef)
    @inbounds begin
        x1[1] = xlo; y1[1] = ylo
        x1[2] = xhi; y1[2] = ylo
        x1[3] = xhi; y1[3] = yhi
        x1[4] = xlo; y1[4] = yhi
    end
    open_count = 4
    if solid_fraction > zero(T)
        open_count = _clip_stack_polygon(
            x1, y1, 4, x2, y2,
            solid_normal_x, solid_normal_y, solid_intercept;
            keep_less = false,
        )
        @inbounds for index in 1:open_count
            x1[index] = x2[index]
            y1[index] = y2[index]
        end
    end
    open_count < 3 && return (
        zero(T), center_x, center_y,
        zero(T), center_x, center_y,
    )
    if alpha <= zero(T)
        gas_area, gas_x, gas_y =
            _stack_polygon_moments(x1, y1, open_count, xlo, xhi, ylo, yhi)
        return zero(T), center_x, center_y, gas_area, gas_x, gas_y
    elseif alpha >= one(T)
        liquid_area, liquid_x, liquid_y =
            _stack_polygon_moments(x1, y1, open_count, xlo, xhi, ylo, yhi)
        return liquid_area, liquid_x, liquid_y, zero(T), center_x, center_y
    end
    liquid_count = _clip_stack_polygon(
        x1, y1, open_count, x2, y2,
        normal_x, normal_y, intercept; keep_less = true,
    )
    liquid_area, liquid_x, liquid_y =
        _stack_polygon_moments(x2, y2, liquid_count, xlo, xhi, ylo, yhi)
    gas_count = _clip_stack_polygon(
        x1, y1, open_count, x2, y2,
        normal_x, normal_y, intercept; keep_less = false,
    )
    gas_area, gas_x, gas_y =
        _stack_polygon_moments(x2, y2, gas_count, xlo, xhi, ylo, yhi)
    return liquid_area, liquid_x, liquid_y, gas_area, gas_x, gas_y
end

@inline function _rectangle_phase_moments(
        field::InterfaceField{T}, donor::CellRef,
        xlo, xhi, ylo, yhi,
    ) where {T}
    lxlo, lxhi, lylo, lyhi = T(xlo), T(xhi), T(ylo), T(yhi)
    alpha = _get(field.conditional_fraction, donor)
    normal_x = _get(field.normal_x, donor)
    normal_y = _get(field.normal_y, donor)
    intercept = _get(field.intercept, donor)
    geometry = field.geometry
    isnothing(geometry) && return _rectangle_phase_moments_raw(
        lxlo, lxhi, lylo, lyhi, alpha,
        normal_x, normal_y, intercept,
        zero(T), zero(T), zero(T), zero(T),
    )
    solid = geometry.solid
    solid_fraction = _get(solid.fraction, donor)
    solid_fraction > zero(T) || return _rectangle_phase_moments_raw(
        lxlo, lxhi, lylo, lyhi, alpha,
        normal_x, normal_y, intercept,
        zero(T), zero(T), zero(T), zero(T),
    )
    return _rectangle_phase_moments_raw(
        lxlo, lxhi, lylo, lyhi, alpha,
        normal_x, normal_y, intercept, solid_fraction,
        _get(solid.normal_x, donor), _get(solid.normal_y, donor),
        _get(solid.intercept, donor),
    )
end

# ---------------------------------------------------------------------------
# Reusable CTU2 storage, allocated only when CTU2 is selected.

mutable struct LinearPhaseStates{T}
    q0::Vector{T}
    slopes::Vector{NTuple{2, T}}
    anchors::Vector{NTuple{2, T}}
    piece_centroids::Vector{NTuple{2, T}}
end

function LinearPhaseStates{T}() where {T}
    return LinearPhaseStates{T}(
        T[], NTuple{2, T}[], NTuple{2, T}[],
        NTuple{2, T}[],
    )
end

mutable struct PhaseReconstruction{T}
    centroids::Vector{NTuple{2, T}}
    anchors::Vector{NTuple{2, T}}
    slopes::Vector{NTuple{2, T}}
    q0::Vector{T}
    content::Vector{T}
end

PhaseReconstruction{T}() where {T} = PhaseReconstruction{T}(
    NTuple{2, T}[], NTuple{2, T}[], NTuple{2, T}[], T[], T[],
)

mutable struct PhaseReconstructionWorkspace{T}
    n_interior::Int
    n_unknowns::Int
    neighbors::Vector{Int}
    neighbor_offsets::Vector{NTuple{2, T}}
    neighbor_count::Vector{Int8}
    can_slope::BitVector
    cell_minus::Vector{Int}
    cell_plus::Vector{Int}
    weight_minus::Vector{T}
    weight_plus::Vector{T}
    support_lo::Vector{NTuple{2, T}}
    support_hi::Vector{NTuple{2, T}}
    liquid::PhaseReconstruction{T}
    gas::PhaseReconstruction{T}
    liquid_states::LinearPhaseStates{T}
    gas_states::LinearPhaseStates{T}
    mass::Vector{T}
end

PhaseReconstructionWorkspace{T}() where {T} = PhaseReconstructionWorkspace{T}(
    0, 0, Int[], NTuple{2, T}[], Int8[], BitVector(),
    Int[], Int[], T[], T[],
    NTuple{2, T}[], NTuple{2, T}[],
    PhaseReconstruction{T}(), PhaseReconstruction{T}(),
    LinearPhaseStates{T}(), LinearPhaseStates{T}(), T[],
)

function CTU2PhaseWorkspace{T}(cells::Int, faces::Int) where {T}
    zero_point = (zero(T), zero(T))
    return CTU2PhaseWorkspace{T}(
        fill(zero_point, cells), zeros(T, cells),
        fill(zero_point, faces),
    )
end

function CTU2SweepWorkspace{T}(mesh) where {T}
    cells = ncells(mesh)
    faces = length(mesh.faces)
    return CTU2SweepWorkspace{T}(
        CTU2PhaseWorkspace{T}(cells, faces),
        CTU2PhaseWorkspace{T}(cells, faces),
    )
end

function _reconfigure_ctu2_phase!(phase::CTU2PhaseWorkspace{T}, cells, faces) where {T}
    zero_point = (zero(T), zero(T))
    resize!(phase.cell_centroids, cells)
    fill!(phase.cell_centroids, zero_point)
    resize!(phase.cell_fractions, cells)
    fill!(phase.cell_fractions, zero(T))
    resize!(phase.piece_centroids, faces)
    fill!(phase.piece_centroids, zero_point)
    return phase
end

function _reconfigure_ctu2_sweep!(sweep::CTU2SweepWorkspace{T}, mesh) where {T}
    cells = ncells(mesh)
    faces = length(mesh.faces)
    _reconfigure_ctu2_phase!(sweep.liquid, cells, faces)
    _reconfigure_ctu2_phase!(sweep.gas, cells, faces)
    return sweep
end
_reconfigure_ctu2_sweep!(::Nothing, mesh) = nothing

@inline function _ctu2_sweep_workspace!(work::WYAdvectionWorkspace{T}) where {T}
    sweep = work.ctu2
    if sweep isa CTU2SweepWorkspace{T}
        return sweep
    end
    sweep = CTU2SweepWorkspace{T}(work.mesh)
    work.ctu2 = sweep
    return sweep
end

@inline function _ctu2_phase_workspace(sweep::CTU2SweepWorkspace, liquid::Bool)
    return liquid ? sweep.liquid : sweep.gas
end

@inline function _ctu2_bind_states!(
        states::LinearPhaseStates{T},
        recon::PhaseReconstructionWorkspace{T},
        phase::PhaseReconstruction{T},
        sweep_phase::CTU2PhaseWorkspace{T},
    ) where {T}
    states.q0 = phase.q0
    states.slopes = phase.slopes
    states.anchors = phase.anchors
    states.piece_centroids = sweep_phase.piece_centroids
    return states
end

# ---------------------------------------------------------------------------
# Topology, weights and support of the staggered control volumes.

@inline function _resize_phase_arrays!(phase::PhaseReconstruction{T}, n) where {T}
    zero_point = (zero(T), zero(T))
    for array in (phase.centroids, phase.anchors, phase.slopes)
        resize!(array, n)
        fill!(array, zero_point)
    end
    for array in (phase.q0, phase.content)
        resize!(array, n)
        fill!(array, zero(T))
    end
end

function _reconfigure_phase_reconstruction!(
        recon::PhaseReconstructionWorkspace{T}, ::Val{Axis},
        mesh::BlockTreeMesh, schedule, geometry,
        n_interior::Int, n_unknowns::Int,
    ) where {T, Axis}
    recon.n_interior = n_interior
    recon.n_unknowns = n_unknowns
    zero_point = (zero(T), zero(T))
    for array in (recon.cell_minus, recon.cell_plus)
        resize!(array, n_unknowns)
        fill!(array, 0)
    end
    resize!(recon.neighbors, 8n_unknowns)
    fill!(recon.neighbors, 0)
    resize!(recon.neighbor_offsets, 8n_unknowns)
    fill!(recon.neighbor_offsets, zero_point)
    resize!(recon.neighbor_count, n_unknowns)
    fill!(recon.neighbor_count, zero(Int8))
    resize!(recon.can_slope, n_unknowns)
    fill!(recon.can_slope, false)
    for array in (recon.support_lo, recon.support_hi)
        resize!(array, n_unknowns)
        fill!(array, zero_point)
    end
    for array in (recon.weight_minus, recon.weight_plus, recon.mass)
        resize!(array, n_unknowns)
        fill!(array, zero(T))
    end
    _resize_phase_arrays!(recon.liquid, n_unknowns)
    _resize_phase_arrays!(recon.gas, n_unknowns)
    n_interior <= 0 && return recon
    nx, ny = mesh.block_size
    cells_per_block = nx * ny
    number_of_cells = ncells(mesh)
    global_to_local, count = _component_face_indices(mesh, Axis)
    count == n_interior || throw(DimensionMismatch(
        "reconstruction interior face count $n_interior does not match mesh component count $count",
    ))
    local_to_global = zeros(Int, n_interior)
    for (global_index, face) in pairs(mesh.faces)
        face.axis == Axis || continue
        local_to_global[global_to_local[global_index]] = global_index
    end
    cell_levels = Vector{Int}(undef, number_of_cells)
    cell_open = fill(true, number_of_cells)
    for (block_index, block) in pairs(mesh.blocks)
        offset = (block_index - 1) * cells_per_block
        level = block.key.level
        if isnothing(geometry)
            for cell in 1:cells_per_block
                cell_levels[offset + cell] = level
            end
        else
            open = @inbounds geometry.open_fraction.blocks[block_index]
            halo = mesh.halo
            for j in 1:ny, i in 1:nx
                cell = offset + (j - 1) * nx + i
                cell_levels[cell] = level
                cell_open[cell] =
                    @inbounds(open[i + halo, j + halo]) == one(T)
            end
        end
    end
    incidences, _, _ = _component_incidences(mesh, Val(Axis), T)
    cell_offsets, cell_faces, _ = _cell_face_incidence(mesh)
    tolerance = T(64) * eps(T)
    half = T(0.5)
    face_centers = Vector{NTuple{2, T}}(undef, n_unknowns)
    for local_index in 1:n_interior
        global_index = local_to_global[local_index]
        face = mesh.faces[global_index]
        minus, plus = face.minus, face.plus
        minus_cell = _cell_index(minus, nx, ny)
        plus_cell = _cell_index(plus, nx, ny)
        recon.cell_minus[local_index] = minus_cell
        recon.cell_plus[local_index] = plus_cell
        minus_block = mesh.blocks[minus.block]
        plus_block = mesh.blocks[plus.block]
        minus_half = (half * minus_block.spacing[1], half * minus_block.spacing[2])
        plus_half = (half * plus_block.spacing[1], half * plus_block.spacing[2])
        support_x = max(minus_half[1], plus_half[1])
        support_y = max(minus_half[2], plus_half[2])
        recon.support_lo[local_index] = (-support_x, -support_y)
        recon.support_hi[local_index] = (support_x, support_y)
        if isnothing(geometry)
            recon.weight_minus[local_index] =
                half * face.area * minus_block.spacing[Axis]
            recon.weight_plus[local_index] =
                half * face.area * plus_block.spacing[Axis]
        else
            solid = geometry.solid
            minus_lo, minus_hi = _face_local_tangent_interval(mesh, minus, face)
            plus_lo, plus_hi = _face_local_tangent_interval(mesh, plus, face)
            minus_bounds = Axis == 1 ?
                (-half, half, minus_lo, minus_hi) :
                (minus_lo, minus_hi, -half, half)
            plus_bounds = Axis == 1 ?
                (-half, half, plus_lo, plus_hi) :
                (plus_lo, plus_hi, -half, half)
            recon.weight_minus[local_index] = half *
                _open_subcell_area(solid, minus, minus_bounds...) * minus_block.volume
            recon.weight_plus[local_index] =
                half * _open_subcell_area(solid, plus, plus_bounds...) * plus_block.volume
        end
        face_centers[local_index] = (T(face.center[1]), T(face.center[2]))
    end
    index = n_interior
    for boundary_face in mesh.boundary_faces
        boundary_face.axis == Axis || continue
        index += 1
        ref = boundary_face.cell
        cell = _cell_index(ref, nx, ny)
        recon.cell_minus[index] = cell
        recon.cell_plus[index] = 0
        block = mesh.blocks[ref.block]
        center = _leaf_cell_center(block, ref.i, ref.j)
        if isnothing(geometry)
            volume = half * boundary_face.area * block.spacing[Axis]
        else
            tangent = 3 - Axis
            lo = (boundary_face.center[tangent] -
                half * boundary_face.area - center[tangent]) /
                block.spacing[tangent]
            hi = lo + boundary_face.area / block.spacing[tangent]
            bounds = Axis == 1 ?
                (-half, half, lo, hi) : (lo, hi, -half, half)
            volume = half * _open_subcell_area(geometry.solid, ref, bounds...) *
                block.volume
        end
        recon.weight_minus[index] = volume
        recon.weight_plus[index] = zero(T)
        half_spacing = (half * block.spacing[1], half * block.spacing[2])
        recon.support_lo[index] = (-half_spacing[1], -half_spacing[2])
        recon.support_hi[index] = (half_spacing[1], half_spacing[2])
        face_centers[index] = (
            T(boundary_face.center[1]), T(boundary_face.center[2]),
        )
    end

    function dual_half_extents(global_index::Int)
        if global_index <= length(mesh.faces)
            face = mesh.faces[global_index]
            lblock = mesh.blocks[face.minus.block]
            rblock = mesh.blocks[face.plus.block]
            normal = T((lblock.spacing[Axis] + rblock.spacing[Axis]) / 4)
            tangent = T(face.area / 2)
        else
            face = mesh.boundary_faces[global_index - length(mesh.faces)]
            block = mesh.blocks[face.cell.block]
            normal = T(block.spacing[Axis] / 4)
            tangent = T(face.area / 2)
        end
        return normal, tangent
    end

    for local_index in 1:n_interior
        global_index = local_to_global[local_index]
        face = mesh.faces[global_index]
        minus, plus = face.minus, face.plus
        minus_cell = _cell_index(minus, nx, ny)
        plus_cell = _cell_index(plus, nx, ny)
        base_level = cell_levels[minus_cell]
        allowed = cell_levels[plus_cell] == base_level &&
            (isnothing(geometry) ||
                (cell_open[minus_cell] && cell_open[plus_cell]))
        neighbors = Int[]
        if allowed
            candidate_cells = Int[minus_cell, plus_cell]
            for source_cell in (minus_cell, plus_cell)
                for pointer in cell_offsets[source_cell]:(
                        cell_offsets[source_cell + 1] - 1
                    )
                    adjacent_face = mesh.faces[cell_faces[pointer]]
                    c1 = _cell_index(adjacent_face.minus, nx, ny)
                    c2 = _cell_index(adjacent_face.plus, nx, ny)
                    other = c1 == source_cell ? c2 : c1
                    other in candidate_cells || push!(candidate_cells, other)
                end
            end
            f_center = face_centers[local_index]
            hf_normal, hf_tangent = dual_half_extents(global_index)
            for cell in candidate_cells
                for incidence in incidences[cell]
                    incidence.local_index == local_index && continue
                    candidate = incidence.local_index
                    candidate in neighbors && continue
                    candidate_face = mesh.faces[local_to_global[candidate]]
                    if cell_levels[_cell_index(candidate_face.minus, nx, ny)] != base_level ||
                            cell_levels[_cell_index(candidate_face.plus, nx, ny)] != base_level
                        allowed = false
                        break
                    end
                    if !isnothing(geometry)
                        c1 = _cell_index(candidate_face.minus, nx, ny)
                        c2 = _cell_index(candidate_face.plus, nx, ny)
                        if !cell_open[c1] || !cell_open[c2]
                            allowed = false
                            break
                        end
                    end
                    delta_x = _wrapped_delta(
                        face_centers[candidate][1] - f_center[1],
                        mesh.extent[1], mesh.periodic[1],
                    )
                    delta_y = _wrapped_delta(
                        face_centers[candidate][2] - f_center[2],
                        mesh.extent[2], mesh.periodic[2],
                    )
                    hc_normal, hc_tangent =
                        dual_half_extents(local_to_global[candidate])
                    dn = Axis == 1 ? delta_x : delta_y
                    dt = Axis == 1 ? delta_y : delta_x
                    if abs(dn) <= hf_normal + hc_normal + tolerance &&
                            abs(dt) <= hf_tangent + hc_tangent + tolerance
                        push!(neighbors, candidate)
                    end
                end
                allowed || break
            end
            allowed && length(neighbors) > 8 && (allowed = false)
        end
        if allowed
            recon.can_slope[local_index] = true
            count = length(neighbors)
            recon.neighbor_count[local_index] = Int8(count)
            offset = (local_index - 1) * 8
            own_center = mesh.faces[global_index].center
            for (position, neighbor) in enumerate(neighbors)
                @inbounds recon.neighbors[offset + position] = neighbor
                neighbor_center =
                    mesh.faces[local_to_global[neighbor]].center
                @inbounds recon.neighbor_offsets[offset + position] = (
                    _wrapped_delta(
                        neighbor_center[1] - own_center[1],
                        mesh.extent[1], mesh.periodic[1],
                    ),
                    _wrapped_delta(
                        neighbor_center[2] - own_center[2],
                        mesh.extent[2], mesh.periodic[2],
                    ),
                )
            end
        end
    end
    return recon
end


# ---------------------------------------------------------------------------
# Cell and control-volume centroids.

function _update_ctu2_cell_moments!(sweep::CTU2SweepWorkspace{T}, field::InterfaceField{T}) where {T}
    mesh = field.mesh
    nx, ny = mesh.block_size
    halo = mesh.halo
    cells_per_block = nx * ny
    number_of_cells = ncells(mesh)
    blocks = mesh.blocks
    conditional_blocks = field.conditional_fraction.blocks
    nx_blocks = field.normal_x.blocks
    ny_blocks = field.normal_y.blocks
    intercept_blocks = field.intercept.blocks
    geometry = field.geometry
    liquid = sweep.liquid
    gas = sweep.gas
    half = T(0.5)
    solid_fraction_blocks = isnothing(geometry) ? nothing :
        geometry.solid.fraction.blocks
    snx_blocks = isnothing(geometry) ? nothing :
        geometry.solid.normal_x.blocks
    sny_blocks = isnothing(geometry) ? nothing :
        geometry.solid.normal_y.blocks
    sintercept_blocks = isnothing(geometry) ? nothing :
        geometry.solid.intercept.blocks
    @_parallel for cell in 1:number_of_cells
        block_index = (cell - 1) ÷ cells_per_block + 1
        local_index = (cell - 1) % cells_per_block
        i = local_index % nx + 1
        j = local_index ÷ nx + 1
        ii, jj = i + halo, j + halo
        alpha = @inbounds conditional_blocks[block_index][ii, jj]
        @inbounds begin
            liquid.cell_fractions[cell] = alpha
            gas.cell_fractions[cell] = one(T) - alpha
        end
        solid_fraction = zero(T)
        snx = sny = sintercept = zero(T)
        if !isnothing(geometry)
            solid_fraction =
                @inbounds solid_fraction_blocks[block_index][ii, jj]
        end
        if solid_fraction > zero(T)
            snx = @inbounds snx_blocks[block_index][ii, jj]
            sny = @inbounds sny_blocks[block_index][ii, jj]
            sintercept = @inbounds sintercept_blocks[block_index][ii, jj]
        end
        liquid_area, liquid_x, liquid_y, gas_area, gas_x, gas_y =
            _rectangle_phase_moments_raw(
                -half, half, -half, half, alpha,
                @inbounds(nx_blocks[block_index][ii, jj]),
                @inbounds(ny_blocks[block_index][ii, jj]),
                @inbounds(intercept_blocks[block_index][ii, jj]),
                solid_fraction, snx, sny, sintercept,
            )
        block = @inbounds blocks[block_index]
        dx, dy = block.spacing
        @inbounds begin
            liquid.cell_centroids[cell] = (liquid_x * dx, liquid_y * dy)
            gas.cell_centroids[cell] = (gas_x * dx, gas_y * dy)
        end
    end
    return sweep
end

function _update_ctu2_cell_moments!(work::WYAdvectionWorkspace{T}, field::InterfaceField{T}) where {T}
    return _update_ctu2_cell_moments!(_ctu2_sweep_workspace!(work), field)
end

function _fill_phase_samples!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        sweep_phase::CTU2PhaseWorkspace{T}, alpha_unknown, liquid::Bool,
        schedule, volumes, uniform::Bool, uniform_volume::T,
    ) where {T}
    n = recon.n_unknowns
    @_parallel for control_volume in 1:n
        minus_cell = @inbounds recon.cell_minus[control_volume]
        plus_cell = @inbounds recon.cell_plus[control_volume]
        weighted = (zero(T), zero(T))
        weight = zero(T)
        if minus_cell > 0
            cell_weight = @inbounds recon.weight_minus[control_volume]
            fraction = @inbounds sweep_phase.cell_fractions[minus_cell]
            contribution = cell_weight * fraction
            if contribution > zero(T)
                centroid = @inbounds sweep_phase.cell_centroids[minus_cell]
                weighted = (
                    weighted[1] + contribution * centroid[1],
                    weighted[2] + contribution * centroid[2],
                )
                weight += contribution
            end
        end
        if plus_cell > 0
            cell_weight = @inbounds recon.weight_plus[control_volume]
            fraction = @inbounds sweep_phase.cell_fractions[plus_cell]
            contribution = cell_weight * fraction
            if contribution > zero(T)
                centroid = @inbounds sweep_phase.cell_centroids[plus_cell]
                weighted = (
                    weighted[1] + contribution * centroid[1],
                    weighted[2] + contribution * centroid[2],
                )
                weight += contribution
            end
        end
        @inbounds begin
            phase.centroids[control_volume] = weight > zero(T) ?
                (weighted[1] / weight, weighted[2] / weight) :
                (zero(T), zero(T))
            alpha = liquid ? alpha_unknown[control_volume] :
                one(T) - alpha_unknown[control_volume]
            volume = uniform ? uniform_volume :
                @inbounds(volumes[control_volume])
            phase.content[control_volume] = volume * alpha
        end
    end
    return nothing
end

function _compute_phase_samples!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        sweep_phase::CTU2PhaseWorkspace{T}, schedule, alpha_unknown,
        liquid::Bool,
    ) where {T}
    if schedule isa UniformDualAdvectionSchedule
        _fill_phase_samples!(
            recon, phase, sweep_phase, alpha_unknown, liquid,
            schedule, phase.content, true, schedule.volume,
        )
    else
        _fill_phase_samples!(
            recon, phase, sweep_phase, alpha_unknown, liquid,
            schedule, schedule.volumes, false, zero(T),
        )
    end
    return nothing
end

function _compute_one_velocity_anchors!(
        recon::PhaseReconstructionWorkspace{T}, density::NTuple{2, T},
    ) where {T}
    n = recon.n_unknowns
    rho_l, rho_g = density
    liquid, gas = recon.liquid, recon.gas
    @_parallel for control_volume in 1:n
        liquid_content = @inbounds liquid.content[control_volume]
        gas_content = @inbounds gas.content[control_volume]
        total = rho_l * liquid_content + rho_g * gas_content
        @inbounds recon.mass[control_volume] = total
        if total > zero(T)
            liquid_weight = rho_l * liquid_content
            gas_weight = rho_g * gas_content
            xl, yl = liquid.centroids[control_volume]
            xg, yg = gas.centroids[control_volume]
            anchor = (
                (liquid_weight * xl + gas_weight * xg) / total,
                (liquid_weight * yl + gas_weight * yg) / total,
            )
        else
            anchor = (zero(T), zero(T))
        end
        @inbounds begin
            liquid.anchors[control_volume] = anchor
            gas.anchors[control_volume] = anchor
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# One weighted least-squares slope routine for both velocity models.

function _fit_phase_slopes!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        values, alpha_unknown, liquid::Bool, floor,
    ) where {T}
    n = recon.n_unknowns
    zero_point = (zero(T), zero(T))
    @_parallel for control_volume in 1:n
        if !(@inbounds recon.can_slope[control_volume])
            @inbounds phase.slopes[control_volume] = zero_point
            continue
        end
        alpha_f = @inbounds alpha_unknown[control_volume]
        alpha = liquid ? alpha_f : one(T) - alpha_f
        value = @inbounds values[control_volume]
        if !(alpha > floor) || !isfinite(value)
            @inbounds phase.slopes[control_volume] = zero_point
            continue
        end
        anchor_f = @inbounds phase.anchors[control_volume]
        normal_xx = normal_xy = normal_yy = zero(T)
        rhs_x = rhs_y = zero(T)
        offset = (control_volume - 1) * 8
        count = Int(@inbounds recon.neighbor_count[control_volume])
        for key in 1:count
            neighbor = @inbounds recon.neighbors[offset + key]
            alpha_neighbor_f = @inbounds alpha_unknown[neighbor]
            alpha_neighbor = liquid ? alpha_neighbor_f :
                one(T) - alpha_neighbor_f
            alpha_neighbor > floor || continue
            neighbor_value = @inbounds values[neighbor]
            isfinite(neighbor_value) || continue
            base_shift = @inbounds recon.neighbor_offsets[offset + key]
            anchor_neighbor = @inbounds phase.anchors[neighbor]
            delta_x = base_shift[1] + anchor_neighbor[1] - anchor_f[1]
            delta_y = base_shift[2] + anchor_neighbor[2] - anchor_f[2]
            distance_squared = delta_x * delta_x + delta_y * delta_y
            distance_squared > zero(T) || continue
            weight = alpha_neighbor / distance_squared
            normal_xx += weight * delta_x * delta_x
            normal_xy += weight * delta_x * delta_y
            normal_yy += weight * delta_y * delta_y
            difference = neighbor_value - value
            rhs_x += weight * difference * delta_x
            rhs_y += weight * difference * delta_y
        end
        trace = normal_xx + normal_yy
        if !(trace > zero(T))
            @inbounds phase.slopes[control_volume] = zero_point
            continue
        end
        determinant = normal_xx * normal_yy - normal_xy * normal_xy
        tau = T(2.0e-3)
        if determinant > tau * trace * trace && determinant > zero(T)
            @inbounds phase.slopes[control_volume] = (
                (normal_yy * rhs_x - normal_xy * rhs_y) / determinant,
                (normal_xx * rhs_y - normal_xy * rhs_x) / determinant,
            )
        else
            theta = atan(2normal_xy, normal_xx - normal_yy) / 2
            eigen = (cos(theta), sin(theta))
            lambda_1 = (trace + hypot(normal_xx - normal_yy, 2normal_xy)) / 2
            projection = eigen[1] * rhs_x + eigen[2] * rhs_y
            coefficient = lambda_1 > zero(T) ? projection / lambda_1 : zero(T)
            @inbounds phase.slopes[control_volume] =
                (coefficient * eigen[1], coefficient * eigen[2])
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Guard: keep what stays inside the reconstruction range of its two cells.

function _guard_phase_slopes!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        schedule, advection::StaggeredAdvectionWorkspace,
        sweep_phase::CTU2PhaseWorkspace{T}, flux, axis,
    ) where {T}
    n = recon.n_unknowns
    faces = schedule.faces
    offsets = advection.dual_offsets
    dual_faces = advection.dual_faces
    dual_signs = advection.dual_signs
    zero_point = (zero(T), zero(T))
    if schedule isa AMRDualAdvectionSchedule
        flux_indices = schedule.flux_indices
        flux_weights = schedule.flux_weights
        @_parallel for control_volume in 1:n
            slope = @inbounds phase.slopes[control_volume]
            (iszero(slope[1]) && iszero(slope[2])) && continue
            centroid = @inbounds phase.centroids[control_volume]
            outflow = zero(T)
            moment = zero_point
            for pointer in offsets[control_volume]:(offsets[control_volume + 1] - 1)
                face = @inbounds faces[dual_faces[pointer]]
                face.axis == axis || continue
                orientation = @inbounds dual_signs[pointer]
                for key in face.first_weight:(face.first_weight + face.weight_count - 1)
                    flux_index = @inbounds flux_indices[key]
                    partial = @inbounds flux_weights[key] * flux[flux_index]
                    orientation * partial > zero(T) || continue
                    weight = abs(partial)
                    outflow += weight
                    piece = @inbounds sweep_phase.piece_centroids[flux_index]
                    moment = (
                        moment[1] + weight * (piece[1] - centroid[1]),
                        moment[2] + weight * (piece[2] - centroid[2]),
                    )
                end
            end
            _apply_guard!(
                recon, phase, control_volume, slope, centroid,
                @inbounds(phase.content[control_volume]) - outflow, moment,
            )
        end
    else
        mesh_faces = advection.tendency.mesh.faces
        @_parallel for control_volume in 1:n
            slope = @inbounds phase.slopes[control_volume]
            (iszero(slope[1]) && iszero(slope[2])) && continue
            centroid = @inbounds phase.centroids[control_volume]
            outflow = zero(T)
            moment = zero_point
            for pointer in offsets[control_volume]:(offsets[control_volume + 1] - 1)
                face = @inbounds faces[dual_faces[pointer]]
                face.axis == axis || continue
                orientation = @inbounds dual_signs[pointer]
                flux_a, flux_b = @inbounds(face.flux_a), @inbounds(face.flux_b)
                partial_a = face.area * @inbounds(flux[flux_a]) /
                    (2 * @inbounds(mesh_faces[flux_a].area))
                partial_b = face.area * @inbounds(flux[flux_b]) /
                    (2 * @inbounds(mesh_faces[flux_b].area))
                for (partial, flux_index) in
                        ((partial_a, flux_a), (partial_b, flux_b))
                    orientation * partial > zero(T) || continue
                    weight = abs(partial)
                    outflow += weight
                    piece = @inbounds sweep_phase.piece_centroids[flux_index]
                    moment = (
                        moment[1] + weight * (piece[1] - centroid[1]),
                        moment[2] + weight * (piece[2] - centroid[2]),
                    )
                end
            end
            _apply_guard!(
                recon, phase, control_volume, slope, centroid,
                @inbounds(phase.content[control_volume]) - outflow, moment,
            )
        end
    end
    return nothing
end

@inline function _apply_guard!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        control_volume::Int, slope::NTuple{2, T}, centroid::NTuple{2, T},
        remaining::T, moment::NTuple{2, T},
    ) where {T}
    projection = slope[1] * moment[1] + slope[2] * moment[2]
    magnitude = abs(projection)
    magnitude > zero(T) || return nothing
    low = @inbounds recon.support_lo[control_volume]
    high = @inbounds recon.support_hi[control_volume]
    dx_lo, dy_lo = low[1] - centroid[1], low[2] - centroid[2]
    dx_hi, dy_hi = high[1] - centroid[1], high[2] - centroid[2]
    maximum_deviation = max(
        abs(slope[1] * dx_lo + slope[2] * dy_lo),
        abs(slope[1] * dx_lo + slope[2] * dy_hi),
        abs(slope[1] * dx_hi + slope[2] * dy_lo),
        abs(slope[1] * dx_hi + slope[2] * dy_hi),
    )
    content = @inbounds phase.content[control_volume]
    bound = (max(remaining, zero(T)) + T(128) * eps(T) * content) *
        maximum_deviation
    if magnitude > bound
        factor = bound / magnitude
        @inbounds phase.slopes[control_volume] =
            (slope[1] * factor, slope[2] * factor)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Preparation of the reconstruction for one sweep.

function _prepare_phase_reconstruction!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        sweep::CTU2SweepWorkspace{T}, interface::InterfaceField{T},
        schedule, values, excess, flush, alpha_unknown, liquid::Bool,
        flux, advection::StaggeredAdvectionWorkspace, axis,
    ) where {T}
    sweep_phase = _ctu2_phase_workspace(sweep, liquid)
    _compute_phase_samples!(
        recon, phase, sweep_phase, schedule, alpha_unknown, liquid,
    )
    @inbounds for index in 1:recon.n_unknowns
        phase.anchors[index] = phase.centroids[index]
    end
    _fit_phase_slopes!(
        recon, phase, values, alpha_unknown, liquid, interface.fraction_floor,
    )
    @inbounds for index in 1:recon.n_unknowns
        if excess[index] > zero(T)
            phase.slopes[index] = (zero(T), zero(T))
        end
        phase.q0[index] = _phase_limited_value(values, excess, flush, index)
    end
    _guard_phase_slopes!(
        recon, phase, schedule, advection, sweep_phase, flux, axis,
    )
    states = liquid ? recon.liquid_states : recon.gas_states
    return _ctu2_bind_states!(states, recon, phase, sweep_phase)
end

function _prepare_one_velocity_reconstruction!(
        recon::PhaseReconstructionWorkspace{T}, sweep::CTU2SweepWorkspace{T},
        interface::InterfaceField{T}, schedule, values, density,
        excess_liquid, flush_liquid, excess_gas, flush_gas, alpha_unknown,
        liquid_flux, gas_flux, advection::StaggeredAdvectionWorkspace, axis,
    ) where {T}
    liquid_sweep = sweep.liquid
    gas_sweep = sweep.gas
    _compute_phase_samples!(
        recon, recon.liquid, liquid_sweep, schedule, alpha_unknown, true,
    )
    _compute_phase_samples!(
        recon, recon.gas, gas_sweep, schedule, alpha_unknown, false,
    )
    _compute_one_velocity_anchors!(recon, (T(density[1]), T(density[2])))
    _fit_phase_slopes!(
        recon, recon.liquid, values, alpha_unknown, true,
        interface.fraction_floor,
    )
    _fit_phase_slopes!(
        recon, recon.gas, values, alpha_unknown, false,
        interface.fraction_floor,
    )
    @inbounds for index in 1:recon.n_unknowns
        if excess_liquid[index] > zero(T) || excess_gas[index] > zero(T)
            recon.liquid.slopes[index] = (zero(T), zero(T))
            recon.gas.slopes[index] = (zero(T), zero(T))
        end
    end
    _guard_phase_slopes!(
        recon, recon.liquid, schedule, advection, liquid_sweep,
        liquid_flux, axis,
    )
    _guard_phase_slopes!(
        recon, recon.gas, schedule, advection, gas_sweep,
        gas_flux, axis,
    )
    rho_l, rho_g = T(density[1]), T(density[2])
    liquid, gas = recon.liquid, recon.gas
    @_parallel for control_volume in 1:recon.n_unknowns
        value = @inbounds values[control_volume]
        total = @inbounds recon.mass[control_volume]
        if total > zero(T)
            liquid_slope = @inbounds liquid.slopes[control_volume]
            gas_slope = @inbounds gas.slopes[control_volume]
            liquid_centroid = @inbounds liquid.centroids[control_volume]
            gas_centroid = @inbounds gas.centroids[control_volume]
            liquid_anchor = @inbounds liquid.anchors[control_volume]
            gas_anchor = @inbounds gas.anchors[control_volume]
            correction = (
                rho_l * liquid.content[control_volume] * (
                    liquid_slope[1] * (liquid_centroid[1] - liquid_anchor[1]) +
                    liquid_slope[2] * (liquid_centroid[2] - liquid_anchor[2])
                ) +
                rho_g * gas.content[control_volume] * (
                    gas_slope[1] * (gas_centroid[1] - gas_anchor[1]) +
                    gas_slope[2] * (gas_centroid[2] - gas_anchor[2])
                )
            ) / total
            reconstructed = value - correction
        else
            reconstructed = value
        end
        @inbounds begin
            liquid.q0[control_volume] =
                excess_liquid[control_volume] > zero(T) ?
                _phase_limited_value(
                    values, excess_liquid, flush_liquid, control_volume,
                ) : reconstructed
            gas.q0[control_volume] =
                excess_gas[control_volume] > zero(T) ?
                _phase_limited_value(
                    values, excess_gas, flush_gas, control_volume,
                ) : reconstructed
        end
    end
    liquid_states = _ctu2_bind_states!(
        recon.liquid_states, recon, liquid, liquid_sweep,
    )
    gas_states = _ctu2_bind_states!(
        recon.gas_states, recon, gas, gas_sweep,
    )
    return liquid_states, gas_states
end
