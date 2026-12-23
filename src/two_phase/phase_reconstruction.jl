# Stack polygon clipping and moments (no heap allocation).
@inline function _clip_stack_polygon(
        xin::MVector{8, T}, yin::MVector{8, T}, count::Int,
        xout::MVector{8, T}, yout::MVector{8, T},
        nx::T, ny::T, intercept::T; keep_less::Bool,
    ) where {T}
    count > 0 || return 0
    result = 0
    @inbounds begin
        px, py = xin[count], yin[count]
        pv = nx * px + ny * py - intercept
        pin = keep_less ? pv <= zero(T) : pv >= zero(T)
        for index in 1:count
            cx, cy = xin[index], yin[index]
            cv = nx * cx + ny * cy - intercept
            cin = keep_less ? cv <= zero(T) : cv >= zero(T)
            if cin != pin
                fraction = pv / (pv - cv)
                result += 1
                if result <= 8
                    xout[result] = px + fraction * (cx - px)
                    yout[result] = py + fraction * (cy - py)
                end
            end
            if cin
                result += 1
                if result <= 8
                    xout[result], yout[result] = cx, cy
                end
            end
            px, py, pv, pin = cx, cy, cv, cin
        end
    end
    return min(result, 8)
end

@inline function _stack_polygon_moments(
        xv::MVector{8, T}, yv::MVector{8, T}, count::Int,
        xlo::T, xhi::T, ylo::T, yhi::T,
    ) where {T}
    center_x, center_y = T(0.5) * (xlo + xhi), T(0.5) * (ylo + yhi)
    count >= 3 || return zero(T), center_x, center_y
    @inbounds begin
        origin_x, origin_y = xv[1], yv[1]
        px, py = xv[count] - origin_x, yv[count] - origin_y
        twice_area = fx = fy = zero(T)
        for index in 1:count
            cx, cy = xv[index] - origin_x, yv[index] - origin_y
            cross = px * cy - cx * py
            twice_area += cross
            fx += (px + cx) * cross
            fy += (py + cy) * cross
            px, py = cx, cy
        end
    end
    area = twice_area / 2
    if area < zero(T)
        area, fx, fy = -area, -fx, -fy
    end
    area > zero(T) && isfinite(area) || return zero(T), center_x, center_y
    cx, cy = origin_x + fx / (6area), origin_y + fy / (6area)
    isfinite(cx) && isfinite(cy) ||
        return area, center_x, center_y
    return area, clamp(cx, xlo, xhi), clamp(cy, ylo, yhi)
end

@inline function _open_rectangle_moments(
        xlo::T, xhi::T, ylo::T, yhi::T,
        solid_fraction::T, snx::T, sny::T, sintercept::T,
    ) where {T}
    center_x, center_y = T(0.5) * (xlo + xhi), T(0.5) * (ylo + yhi)
    solid_fraction > zero(T) || return (
        (xhi - xlo) * (yhi - ylo), center_x, center_y,
    )
    x = MVector{8, T}(undef)
    y = MVector{8, T}(undef)
    outx = MVector{8, T}(undef)
    outy = MVector{8, T}(undef)
    @inbounds begin
        x[1], y[1] = xlo, ylo
        x[2], y[2] = xhi, ylo
        x[3], y[3] = xhi, yhi
        x[4], y[4] = xlo, yhi
    end
    count = _clip_stack_polygon(
        x, y, 4, outx, outy, snx, sny, sintercept; keep_less = false,
    )
    return _stack_polygon_moments(outx, outy, count, xlo, xhi, ylo, yhi)
end

@inline function _phase_rectangle_moments(
        xlo::T, xhi::T, ylo::T, yhi::T, solid_active::Bool,
        snx::T, sny::T, sintercept::T, nx::T, ny::T, intercept::T,
        keep_less::Bool,
    ) where {T}
    x = MVector{8, T}(undef)
    y = MVector{8, T}(undef)
    u = MVector{8, T}(undef)
    v = MVector{8, T}(undef)
    @inbounds begin
        x[1], y[1] = xlo, ylo
        x[2], y[2] = xhi, ylo
        x[3], y[3] = xhi, yhi
        x[4], y[4] = xlo, yhi
    end
    if solid_active
        open_count = _clip_stack_polygon(
            x, y, 4, u, v, snx, sny, sintercept; keep_less = false,
        )
        count = _clip_stack_polygon(
            u, v, open_count, x, y, nx, ny, intercept; keep_less,
        )
        return _stack_polygon_moments(x, y, count, xlo, xhi, ylo, yhi)
    end
    count = _clip_stack_polygon(
        x, y, 4, u, v, nx, ny, intercept; keep_less,
    )
    return _stack_polygon_moments(u, v, count, xlo, xhi, ylo, yhi)
end

@inline function _rectangle_phase_moments_raw(
        xlo::T, xhi::T, ylo::T, yhi::T, alpha::T,
        nx::T, ny::T, intercept::T,
        solid_fraction::T, snx::T, sny::T, sintercept::T,
    ) where {T}
    center_x, center_y = T(0.5) * (xlo + xhi), T(0.5) * (ylo + yhi)
    (!(xhi > xlo) || !(yhi > ylo) || solid_fraction >= one(T)) &&
        return zero(T), center_x, center_y, zero(T), center_x, center_y
    solid_active = solid_fraction > zero(T)
    if alpha <= zero(T)
        ga, gx, gy = _open_rectangle_moments(
            xlo, xhi, ylo, yhi, solid_fraction, snx, sny, sintercept,
        )
        return zero(T), center_x, center_y, ga, gx, gy
    elseif alpha >= one(T)
        la, lx, ly = _open_rectangle_moments(
            xlo, xhi, ylo, yhi, solid_fraction, snx, sny, sintercept,
        )
        return la, lx, ly, zero(T), center_x, center_y
    end
    la, lx, ly = _phase_rectangle_moments(
        xlo, xhi, ylo, yhi, solid_active, snx, sny, sintercept,
        nx, ny, intercept, true,
    )
    ga, gx, gy = _phase_rectangle_moments(
        xlo, xhi, ylo, yhi, solid_active, snx, sny, sintercept,
        nx, ny, intercept, false,
    )
    return la, lx, ly, ga, gx, gy
end

@inline function _rectangle_phase_moments(
        field::InterfaceField{T}, donor::CellRef, xlo, xhi, ylo, yhi,
    ) where {T}
    sf = snx = sny = sintercept = zero(T)
    geometry = field.geometry
    if !isnothing(geometry)
        solid = geometry.solid
        sf = _get(solid.fraction, donor)
        if sf > zero(T)
            snx, sny = _get(solid.normal_x, donor), _get(solid.normal_y, donor)
            sintercept = _get(solid.intercept, donor)
        end
    end
    return _rectangle_phase_moments_raw(
        T(xlo), T(xhi), T(ylo), T(yhi),
        _get(field.conditional_fraction, donor),
        _get(field.normal_x, donor), _get(field.normal_y, donor),
        _get(field.intercept, donor), sf, snx, sny, sintercept,
    )
end

mutable struct LinearPhaseStates{T}
    q0::Vector{T}
    slopes::Vector{NTuple{2, T}}
    anchors::Vector{NTuple{2, T}}
    piece_centroids::Vector{NTuple{2, T}}
end
LinearPhaseStates{T}() where {T} =
    LinearPhaseStates{T}(T[], NTuple{2, T}[], NTuple{2, T}[], NTuple{2, T}[])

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
    Int[], Int[], T[], T[], NTuple{2, T}[], NTuple{2, T}[],
    PhaseReconstruction{T}(), PhaseReconstruction{T}(),
    LinearPhaseStates{T}(), LinearPhaseStates{T}(), T[],
)

function CTU2PhaseWorkspace{T}(cells::Int, faces::Int) where {T}
    point = (zero(T), zero(T))
    return CTU2PhaseWorkspace{T}(
        fill(point, cells), zeros(T, cells), fill(point, faces),
    )
end
function CTU2SweepWorkspace{T}(mesh) where {T}
    cells, faces = ncells(mesh), length(mesh.faces)
    return CTU2SweepWorkspace{T}(
        CTU2PhaseWorkspace{T}(cells, faces),
        CTU2PhaseWorkspace{T}(cells, faces),
    )
end
function _reconfigure_ctu2_phase!(
        phase::CTU2PhaseWorkspace{T}, cells, faces,
    ) where {T}
    point = (zero(T), zero(T))
    resize!(phase.cell_centroids, cells)
    fill!(phase.cell_centroids, point)
    resize!(phase.cell_fractions, cells)
    fill!(phase.cell_fractions, zero(T))
    resize!(phase.piece_centroids, faces)
    fill!(phase.piece_centroids, point)
    return phase
end
function _reconfigure_ctu2_sweep!(sweep::CTU2SweepWorkspace{T}, mesh) where {T}
    cells, faces = ncells(mesh), length(mesh.faces)
    _reconfigure_ctu2_phase!(sweep.liquid, cells, faces)
    _reconfigure_ctu2_phase!(sweep.gas, cells, faces)
    return sweep
end
_reconfigure_ctu2_sweep!(::Nothing, mesh) = nothing

@inline function _ctu2_sweep_workspace!(work::WYAdvectionWorkspace{T}) where {T}
    sweep = work.ctu2
    sweep isa CTU2SweepWorkspace{T} && return sweep
    sweep = CTU2SweepWorkspace{T}(work.mesh)
    work.ctu2 = sweep
    return sweep
end
@inline _ctu2_phase_workspace(sweep::CTU2SweepWorkspace, liquid::Bool) =
    liquid ? sweep.liquid : sweep.gas
@inline function _ctu2_bind_states!(
        states::LinearPhaseStates{T}, recon::PhaseReconstructionWorkspace{T},
        phase::PhaseReconstruction{T}, sweep_phase::CTU2PhaseWorkspace{T},
    ) where {T}
    states.q0, states.slopes = phase.q0, phase.slopes
    states.anchors = phase.anchors
    states.piece_centroids = sweep_phase.piece_centroids
    return states
end

@inline function _reset_array!(array, n, value)
    resize!(array, n)
    fill!(array, value)
    return array
end
function _resize_phase_arrays!(phase::PhaseReconstruction{T}, n) where {T}
    point = (zero(T), zero(T))
    for array in (phase.centroids, phase.anchors, phase.slopes)
        _reset_array!(array, n, point)
    end
    for array in (phase.q0, phase.content)
        _reset_array!(array, n, zero(T))
    end
    return
end

function _reconfigure_phase_reconstruction!(
        recon::PhaseReconstructionWorkspace{T}, ::Val{Axis},
        mesh::BlockTreeMesh, schedule, geometry,
        n_interior::Int, n_unknowns::Int,
    ) where {T, Axis}
    recon.n_interior, recon.n_unknowns = n_interior, n_unknowns
    point = (zero(T), zero(T))
    _reset_array!(recon.cell_minus, n_unknowns, 0)
    _reset_array!(recon.cell_plus, n_unknowns, 0)
    _reset_array!(recon.neighbors, 8n_unknowns, 0)
    _reset_array!(recon.neighbor_offsets, 8n_unknowns, point)
    _reset_array!(recon.neighbor_count, n_unknowns, zero(Int8))
    _reset_array!(recon.can_slope, n_unknowns, false)
    _reset_array!(recon.support_lo, n_unknowns, point)
    _reset_array!(recon.support_hi, n_unknowns, point)
    _reset_array!(recon.weight_minus, n_unknowns, zero(T))
    _reset_array!(recon.weight_plus, n_unknowns, zero(T))
    _reset_array!(recon.mass, n_unknowns, zero(T))
    _resize_phase_arrays!(recon.liquid, n_unknowns)
    _resize_phase_arrays!(recon.gas, n_unknowns)
    n_interior <= 0 && return recon

    nx, ny = mesh.block_size
    cells_per_block = nx * ny
    global_to_local, count = _component_face_indices(mesh, Axis)
    count == n_interior || throw(
        DimensionMismatch(
            "reconstruction interior face count $n_interior does not match mesh component count $count",
        )
    )
    local_to_global = zeros(Int, n_interior)
    for (global_index, face) in pairs(mesh.faces)
        face.axis == Axis &&
            (local_to_global[global_to_local[global_index]] = global_index)
    end
    cell_levels = Vector{Int}(undef, ncells(mesh))
    cell_open = fill(true, ncells(mesh))
    for (block_index, block) in pairs(mesh.blocks)
        offset = (block_index - 1) * cells_per_block
        level = block.key.level
        if isnothing(geometry)
            for cell in 1:cells_per_block
                cell_levels[offset + cell] = level
            end
        else
            open = geometry.open_fraction.blocks[block_index]
            halo = mesh.halo
            for j in 1:ny, i in 1:nx
                cell = offset + (j - 1) * nx + i
                cell_levels[cell] = level
                cell_open[cell] = open[i + halo, j + halo] == one(T)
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
        recon.cell_minus[local_index] = _cell_index(minus, nx, ny)
        recon.cell_plus[local_index] = _cell_index(plus, nx, ny)
        mblock, pblock = mesh.blocks[minus.block], mesh.blocks[plus.block]
        support = (
            max(half * mblock.spacing[1], half * pblock.spacing[1]),
            max(half * mblock.spacing[2], half * pblock.spacing[2]),
        )
        recon.support_lo[local_index] = (-support[1], -support[2])
        recon.support_hi[local_index] = support
        if isnothing(geometry)
            recon.weight_minus[local_index] = half * face.area * mblock.spacing[Axis]
            recon.weight_plus[local_index] = half * face.area * pblock.spacing[Axis]
        else
            solid = geometry.solid
            mlo, mhi = _face_local_tangent_interval(mesh, minus, face)
            plo, phi = _face_local_tangent_interval(mesh, plus, face)
            mbounds = Axis == 1 ? (-half, half, mlo, mhi) : (mlo, mhi, -half, half)
            pbounds = Axis == 1 ? (-half, half, plo, phi) : (plo, phi, -half, half)
            recon.weight_minus[local_index] =
                half * _open_subcell_area(solid, minus, mbounds...) * mblock.volume
            recon.weight_plus[local_index] =
                half * _open_subcell_area(solid, plus, pbounds...) * pblock.volume
        end
        face_centers[local_index] = (T(face.center[1]), T(face.center[2]))
    end

    index = n_interior
    for boundary_face in mesh.boundary_faces
        boundary_face.axis == Axis || continue
        index += 1
        ref = boundary_face.cell
        recon.cell_minus[index] = _cell_index(ref, nx, ny)
        recon.cell_plus[index] = 0
        block = mesh.blocks[ref.block]
        center = _leaf_cell_center(block, ref.i, ref.j)
        if isnothing(geometry)
            recon.weight_minus[index] = half * boundary_face.area * block.spacing[Axis]
        else
            tangent = 3 - Axis
            lo = (
                boundary_face.center[tangent] - half * boundary_face.area -
                    center[tangent]
            ) / block.spacing[tangent]
            hi = lo + boundary_face.area / block.spacing[tangent]
            bounds = Axis == 1 ? (-half, half, lo, hi) : (lo, hi, -half, half)
            recon.weight_minus[index] =
                half * _open_subcell_area(geometry.solid, ref, bounds...) * block.volume
        end
        recon.weight_plus[index] = zero(T)
        half_spacing = (half * block.spacing[1], half * block.spacing[2])
        recon.support_lo[index] = (-half_spacing[1], -half_spacing[2])
        recon.support_hi[index] = half_spacing
        face_centers[index] = (
            T(boundary_face.center[1]), T(boundary_face.center[2]),
        )
    end

    function dual_half_extents(global_index::Int)
        if global_index <= length(mesh.faces)
            face = mesh.faces[global_index]
            normal = T(
                (
                    mesh.blocks[face.minus.block].spacing[Axis] +
                        mesh.blocks[face.plus.block].spacing[Axis]
                ) / 4
            )
        else
            face = mesh.boundary_faces[global_index - length(mesh.faces)]
            normal = T(mesh.blocks[face.cell.block].spacing[Axis] / 4)
        end
        return normal, T(face.area / 2)
    end

    for local_index in 1:n_interior
        global_index = local_to_global[local_index]
        face = mesh.faces[global_index]
        minus_cell = _cell_index(face.minus, nx, ny)
        plus_cell = _cell_index(face.plus, nx, ny)
        base_level = cell_levels[minus_cell]
        allowed = cell_levels[plus_cell] == base_level &&
            (
            isnothing(geometry) ||
                (cell_open[minus_cell] && cell_open[plus_cell])
        )
        neighbors = Int[]
        if allowed
            candidates = Int[minus_cell, plus_cell]
            for source_cell in (minus_cell, plus_cell)
                for pointer in cell_offsets[source_cell]:(
                        cell_offsets[source_cell + 1] - 1
                    )
                    adjacent = mesh.faces[cell_faces[pointer]]
                    c1 = _cell_index(adjacent.minus, nx, ny)
                    c2 = _cell_index(adjacent.plus, nx, ny)
                    other = c1 == source_cell ? c2 : c1
                    other in candidates || push!(candidates, other)
                end
            end
            f_center = face_centers[local_index]
            hf_normal, hf_tangent = dual_half_extents(global_index)
            for cell in candidates
                for incidence in incidences[cell]
                    candidate = incidence.local_index
                    (candidate == local_index || candidate in neighbors) && continue
                    candidate_face = mesh.faces[local_to_global[candidate]]
                    c1 = _cell_index(candidate_face.minus, nx, ny)
                    c2 = _cell_index(candidate_face.plus, nx, ny)
                    if cell_levels[c1] != base_level ||
                            cell_levels[c2] != base_level ||
                            (
                            !isnothing(geometry) &&
                                (!cell_open[c1] || !cell_open[c2])
                        )
                        allowed = false
                        break
                    end
                    dx = _wrapped_delta(
                        face_centers[candidate][1] - f_center[1],
                        mesh.extent[1], mesh.periodic[1],
                    )
                    dy = _wrapped_delta(
                        face_centers[candidate][2] - f_center[2],
                        mesh.extent[2], mesh.periodic[2],
                    )
                    hc_normal, hc_tangent =
                        dual_half_extents(local_to_global[candidate])
                    dn = Axis == 1 ? dx : dy
                    dt = Axis == 1 ? dy : dx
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
            recon.neighbor_count[local_index] = Int8(length(neighbors))
            offset = (local_index - 1) * 8
            own_center = face.center
            for (position, neighbor) in enumerate(neighbors)
                recon.neighbors[offset + position] = neighbor
                neighbor_center = mesh.faces[local_to_global[neighbor]].center
                recon.neighbor_offsets[offset + position] = (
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

# Cell and control-volume centroids.
function _update_ctu2_cell_moments!(
        sweep::CTU2SweepWorkspace{T}, field::InterfaceField{T},
    ) where {T}
    mesh = field.mesh
    nx, ny = mesh.block_size
    halo = mesh.halo
    cells_per_block = nx * ny
    blocks = mesh.blocks
    conditional = field.conditional_fraction.blocks
    normals_x, normals_y = field.normal_x.blocks, field.normal_y.blocks
    intercepts = field.intercept.blocks
    geometry = field.geometry
    solid_fraction = isnothing(geometry) ? nothing :
        geometry.solid.fraction.blocks
    solid_nx = isnothing(geometry) ? nothing : geometry.solid.normal_x.blocks
    solid_ny = isnothing(geometry) ? nothing : geometry.solid.normal_y.blocks
    solid_intercept = isnothing(geometry) ? nothing :
        geometry.solid.intercept.blocks
    liquid, gas = sweep.liquid, sweep.gas
    half = T(0.5)
    @_parallel for cell in 1:ncells(mesh)
        block_index = (cell - 1) ÷ cells_per_block + 1
        local_index = (cell - 1) % cells_per_block
        i, j = local_index % nx + 1, local_index ÷ nx + 1
        ii, jj = i + halo, j + halo
        alpha = conditional[block_index][ii, jj]
        liquid.cell_fractions[cell] = alpha
        gas.cell_fractions[cell] = one(T) - alpha
        sf = snx = sny = sintercept = zero(T)
        if !isnothing(geometry)
            sf = solid_fraction[block_index][ii, jj]
            if sf > zero(T)
                snx = solid_nx[block_index][ii, jj]
                sny = solid_ny[block_index][ii, jj]
                sintercept = solid_intercept[block_index][ii, jj]
            end
        end
        la, lx, ly, ga, gx, gy = _rectangle_phase_moments_raw(
            -half, half, -half, half, alpha,
            normals_x[block_index][ii, jj], normals_y[block_index][ii, jj],
            intercepts[block_index][ii, jj], sf, snx, sny, sintercept,
        )
        dx, dy = blocks[block_index].spacing
        liquid.cell_centroids[cell] = (lx * dx, ly * dy)
        gas.cell_centroids[cell] = (gx * dx, gy * dy)
    end
    return sweep
end
_update_ctu2_cell_moments!(work::WYAdvectionWorkspace{T}, field::InterfaceField{T}) where {T} =
    _update_ctu2_cell_moments!(_ctu2_sweep_workspace!(work), field)

function _fill_phase_samples!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        sweep_phase::CTU2PhaseWorkspace{T}, alpha_unknown,
        liquid::Bool, schedule, volumes, uniform::Bool, uniform_volume::T,
    ) where {T}
    @_parallel for control_volume in 1:recon.n_unknowns
        weighted = (zero(T), zero(T))
        weight = zero(T)
        for (cell, cell_weight) in (
                (
                    recon.cell_minus[control_volume],
                    recon.weight_minus[control_volume],
                ),
                (
                    recon.cell_plus[control_volume],
                    recon.weight_plus[control_volume],
                ),
            )
            cell > 0 || continue
            contribution = cell_weight * sweep_phase.cell_fractions[cell]
            contribution > zero(T) || continue
            centroid = sweep_phase.cell_centroids[cell]
            weighted = (
                weighted[1] + contribution * centroid[1],
                weighted[2] + contribution * centroid[2],
            )
            weight += contribution
        end
        phase.centroids[control_volume] = weight > zero(T) ?
            (weighted[1] / weight, weighted[2] / weight) : (zero(T), zero(T))
        alpha = liquid ? alpha_unknown[control_volume] :
            one(T) - alpha_unknown[control_volume]
        volume = uniform ? uniform_volume : volumes[control_volume]
        phase.content[control_volume] = volume * alpha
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
            recon, phase, sweep_phase, alpha_unknown, liquid, schedule,
            phase.content, true, schedule.volume,
        )
    else
        _fill_phase_samples!(
            recon, phase, sweep_phase, alpha_unknown, liquid, schedule,
            schedule.volumes, false, zero(T),
        )
    end
    return nothing
end

function _compute_one_velocity_anchors!(
        recon::PhaseReconstructionWorkspace{T}, density::NTuple{2, T},
    ) where {T}
    rho_l, rho_g = density
    liquid, gas = recon.liquid, recon.gas
    @_parallel for control_volume in 1:recon.n_unknowns
        lc, gc = liquid.content[control_volume], gas.content[control_volume]
        total = rho_l * lc + rho_g * gc
        recon.mass[control_volume] = total
        if total > zero(T)
            lw, gw = rho_l * lc, rho_g * gc
            xl, yl = liquid.centroids[control_volume]
            xg, yg = gas.centroids[control_volume]
            anchor = ((lw * xl + gw * xg) / total, (lw * yl + gw * yg) / total)
        else
            anchor = (zero(T), zero(T))
        end
        liquid.anchors[control_volume] = anchor
        gas.anchors[control_volume] = anchor
    end
    return nothing
end

# Whether one of the two cells of a control volume is filled by the phase.
@inline function _has_filled_cell(recon, cell_fractions::Vector{T}, control_volume) where {T}
    full = one(T) - T(64) * eps(T)
    minus = recon.cell_minus[control_volume]
    plus = recon.cell_plus[control_volume]
    return (minus != 0 && cell_fractions[minus] >= full) ||
        (plus != 0 && cell_fractions[plus] >= full)
end

# Slopes of one phase, for one velocity as well as two: a least-squares fit of
# q = c + g . (x - x_f) to the values of a control volume f and its up to eight
# neighbours, at their centroids, with the weights alpha / max(|x - x_f|^2, h^2).
#
# The constant c is free. A fit through the value of f turns a wave along a front into
# a slope across it: f lies on the crest, the row behind the front on average below it.
# The pieces that leave forwards then exceed the value, and the wave grows slowly when
# the front moves along the grid. Linear data are fitted exactly either way.
#
# The slope is zero in a film, i.e. if no cell of the stencil is filled by the phase:
# the centroids of a film no thicker than a cell lie almost on a line or alternate
# between its two sides, so that a fit extrapolates and noise grows by orders of
# magnitude per cell. Behind a plane interface the cell diagonally inwards from any
# control volume with the phase is filled, so linear data stay exact there.
function _fit_phase_slopes!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        values, alpha_unknown, liquid::Bool, floor, cell_fractions,
    ) where {T}
    zero_point = (zero(T), zero(T))
    tau = T(2.0e-3)
    @_parallel for control_volume in 1:recon.n_unknowns
        alpha_f = alpha_unknown[control_volume]
        alpha = liquid ? alpha_f : one(T) - alpha_f
        value = values[control_volume]
        if !recon.can_slope[control_volume] || !(alpha > floor) ||
                !isfinite(value)
            phase.slopes[control_volume] = zero_point
            continue
        end
        anchor_f = phase.anchors[control_volume]
        half = recon.support_hi[control_volume]
        cell_area = 4half[1] * half[2]
        # Moments about the anchor and the value of f, which itself has none.
        sum_weight = alpha / cell_area
        sum_x = sum_y = sum_q = zero(T)
        normal_xx = normal_xy = normal_yy = rhs_x = rhs_y = zero(T)
        offset = (control_volume - 1) * 8
        count = Int(recon.neighbor_count[control_volume])
        film = !_has_filled_cell(recon, cell_fractions, control_volume)
        for key in 1:count
            neighbor = recon.neighbors[offset + key]
            anf = alpha_unknown[neighbor]
            alpha_neighbor = liquid ? anf : one(T) - anf
            alpha_neighbor > floor || continue
            film = film && !_has_filled_cell(recon, cell_fractions, neighbor)
            neighbor_value = values[neighbor]
            isfinite(neighbor_value) || continue
            base = recon.neighbor_offsets[offset + key]
            anchor_neighbor = phase.anchors[neighbor]
            dx = base[1] + anchor_neighbor[1] - anchor_f[1]
            dy = base[2] + anchor_neighbor[2] - anchor_f[2]
            weight = alpha_neighbor / max(dx * dx + dy * dy, cell_area)
            difference = neighbor_value - value
            sum_weight += weight
            sum_x += weight * dx
            sum_y += weight * dy
            sum_q += weight * difference
            normal_xx += weight * dx * dx
            normal_xy += weight * dx * dy
            normal_yy += weight * dy * dy
            rhs_x += weight * difference * dx
            rhs_y += weight * difference * dy
        end
        normal_xx -= sum_x * sum_x / sum_weight
        normal_xy -= sum_x * sum_y / sum_weight
        normal_yy -= sum_y * sum_y / sum_weight
        rhs_x -= sum_x * sum_q / sum_weight
        rhs_y -= sum_y * sum_q / sum_weight
        trace = normal_xx + normal_yy
        if film || !(trace > zero(T))
            phase.slopes[control_volume] = zero_point
            continue
        end
        determinant = normal_xx * normal_yy - normal_xy * normal_xy
        if determinant > tau * trace * trace && determinant > zero(T)
            phase.slopes[control_volume] = (
                (normal_yy * rhs_x - normal_xy * rhs_y) / determinant,
                (normal_xx * rhs_y - normal_xy * rhs_x) / determinant,
            )
        else
            theta = atan(2normal_xy, normal_xx - normal_yy) / 2
            eigen = (cos(theta), sin(theta))
            lambda_1 = (trace + hypot(normal_xx - normal_yy, 2normal_xy)) / 2
            projection = eigen[1] * rhs_x + eigen[2] * rhs_y
            coefficient = lambda_1 > zero(T) ? projection / lambda_1 : zero(T)
            phase.slopes[control_volume] =
                (coefficient * eigen[1], coefficient * eigen[2])
        end
    end
    return nothing
end

# Guard: keep what stays inside the reconstruction range of its two cells.
@inline function _apply_guard!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        control_volume::Int, slope::NTuple{2, T}, centroid::NTuple{2, T},
        remaining::T, moment::NTuple{2, T},
    ) where {T}
    magnitude = abs(slope[1] * moment[1] + slope[2] * moment[2])
    magnitude > zero(T) || return nothing
    low, high = recon.support_lo[control_volume], recon.support_hi[control_volume]
    dx_lo, dy_lo = low[1] - centroid[1], low[2] - centroid[2]
    dx_hi, dy_hi = high[1] - centroid[1], high[2] - centroid[2]
    deviation = max(
        abs(slope[1] * dx_lo + slope[2] * dy_lo),
        abs(slope[1] * dx_lo + slope[2] * dy_hi),
        abs(slope[1] * dx_hi + slope[2] * dy_lo),
        abs(slope[1] * dx_hi + slope[2] * dy_hi),
    )
    content = phase.content[control_volume]
    bound = (max(remaining, zero(T)) + T(128) * eps(T) * content) * deviation
    if magnitude > bound
        factor = bound / magnitude
        phase.slopes[control_volume] = (slope[1] * factor, slope[2] * factor)
    end
    return nothing
end

function _guard_phase_slopes!(
        recon::PhaseReconstructionWorkspace{T}, phase::PhaseReconstruction{T},
        schedule, advection::StaggeredAdvectionWorkspace,
        sweep_phase::CTU2PhaseWorkspace{T}, flux, axis,
    ) where {T}
    faces = schedule.faces
    offsets, dual_faces, dual_signs =
        advection.dual_offsets, advection.dual_faces, advection.dual_signs
    if schedule isa AMRDualAdvectionSchedule
        flux_indices, flux_weights = schedule.flux_indices, schedule.flux_weights
        @_parallel for control_volume in 1:recon.n_unknowns
            slope = phase.slopes[control_volume]
            (iszero(slope[1]) && iszero(slope[2])) && continue
            centroid = phase.centroids[control_volume]
            outflow = zero(T)
            moment = (zero(T), zero(T))
            for pointer in offsets[control_volume]:(
                    offsets[control_volume + 1] - 1
                )
                face = faces[dual_faces[pointer]]
                face.axis == axis || continue
                orientation = dual_signs[pointer]
                for key in face.first_weight:(
                        face.first_weight + face.weight_count - 1
                    )
                    flux_index = flux_indices[key]
                    partial = flux_weights[key] * flux[flux_index]
                    orientation * partial > zero(T) || continue
                    weight = abs(partial)
                    outflow += weight
                    piece = sweep_phase.piece_centroids[flux_index]
                    moment = (
                        moment[1] + weight * (piece[1] - centroid[1]),
                        moment[2] + weight * (piece[2] - centroid[2]),
                    )
                end
            end
            _apply_guard!(
                recon, phase, control_volume, slope, centroid,
                phase.content[control_volume] - outflow, moment,
            )
        end
    else
        mesh_faces = advection.tendency.mesh.faces
        @_parallel for control_volume in 1:recon.n_unknowns
            slope = phase.slopes[control_volume]
            (iszero(slope[1]) && iszero(slope[2])) && continue
            centroid = phase.centroids[control_volume]
            outflow = zero(T)
            moment = (zero(T), zero(T))
            for pointer in offsets[control_volume]:(
                    offsets[control_volume + 1] - 1
                )
                face = faces[dual_faces[pointer]]
                face.axis == axis || continue
                orientation = dual_signs[pointer]
                flux_a, flux_b = face.flux_a, face.flux_b
                partial_a = face.area * flux[flux_a] /
                    (2 * mesh_faces[flux_a].area)
                partial_b = face.area * flux[flux_b] /
                    (2 * mesh_faces[flux_b].area)
                for (partial, flux_index) in
                    ((partial_a, flux_a), (partial_b, flux_b))
                    orientation * partial > zero(T) || continue
                    weight = abs(partial)
                    outflow += weight
                    piece = sweep_phase.piece_centroids[flux_index]
                    moment = (
                        moment[1] + weight * (piece[1] - centroid[1]),
                        moment[2] + weight * (piece[2] - centroid[2]),
                    )
                end
            end
            _apply_guard!(
                recon, phase, control_volume, slope, centroid,
                phase.content[control_volume] - outflow, moment,
            )
        end
    end
    return nothing
end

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
    for index in 1:recon.n_unknowns
        phase.anchors[index] = phase.centroids[index]
    end
    _fit_phase_slopes!(
        recon, phase, values, alpha_unknown, liquid, interface.fraction_floor,
        sweep_phase.cell_fractions,
    )
    for index in 1:recon.n_unknowns
        excess[index] > zero(T) && (phase.slopes[index] = (zero(T), zero(T)))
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
    liquid_sweep, gas_sweep = sweep.liquid, sweep.gas
    liquid, gas = recon.liquid, recon.gas
    _compute_phase_samples!(recon, liquid, liquid_sweep, schedule, alpha_unknown, true)
    _compute_phase_samples!(recon, gas, gas_sweep, schedule, alpha_unknown, false)
    _compute_one_velocity_anchors!(recon, (T(density[1]), T(density[2])))
    _fit_phase_slopes!(
        recon, liquid, values, alpha_unknown, true, interface.fraction_floor,
        liquid_sweep.cell_fractions,
    )
    _fit_phase_slopes!(
        recon, gas, values, alpha_unknown, false, interface.fraction_floor,
        gas_sweep.cell_fractions,
    )
    for index in 1:recon.n_unknowns
        if excess_liquid[index] > zero(T) || excess_gas[index] > zero(T)
            liquid.slopes[index] = (zero(T), zero(T))
            gas.slopes[index] = (zero(T), zero(T))
        end
    end
    _guard_phase_slopes!(
        recon, liquid, schedule, advection, liquid_sweep, liquid_flux, axis,
    )
    _guard_phase_slopes!(
        recon, gas, schedule, advection, gas_sweep, gas_flux, axis,
    )
    rho_l, rho_g = T(density[1]), T(density[2])
    @_parallel for control_volume in 1:recon.n_unknowns
        value = values[control_volume]
        total = recon.mass[control_volume]
        if total > zero(T)
            ls, gs = liquid.slopes[control_volume], gas.slopes[control_volume]
            lc, gc = liquid.centroids[control_volume], gas.centroids[control_volume]
            la, ga = liquid.anchors[control_volume], gas.anchors[control_volume]
            correction = (
                rho_l * liquid.content[control_volume] *
                    (ls[1] * (lc[1] - la[1]) + ls[2] * (lc[2] - la[2])) +
                    rho_g * gas.content[control_volume] *
                    (gs[1] * (gc[1] - ga[1]) + gs[2] * (gc[2] - ga[2]))
            ) / total
            reconstructed = value - correction
        else
            reconstructed = value
        end
        liquid.q0[control_volume] = excess_liquid[control_volume] > zero(T) ?
            _phase_limited_value(
                values, excess_liquid, flush_liquid, control_volume,
            ) : reconstructed
        gas.q0[control_volume] = excess_gas[control_volume] > zero(T) ?
            _phase_limited_value(
                values, excess_gas, flush_gas, control_volume,
            ) : reconstructed
    end
    return (
        _ctu2_bind_states!(recon.liquid_states, recon, liquid, liquid_sweep),
        _ctu2_bind_states!(recon.gas_states, recon, gas, gas_sweep),
    )
end
