# Linear reconstruction of the phase values in the staggered control volumes, for `CTU2()`.
#
# A staggered control volume holds half of the content of each of its two cells. Shifted by half a
# cell towards the face, both halves lie in the same box, and the centres of the two cells coincide
# with that of the face. All positions are therefore measured from the centre of a cell: those of
# the phases in the cells and in the control volumes, and those of what passes the faces.

# `dot` of a static vector may be fused into one operation or not, which differs between the serial
# and the threaded copy of a loop. The results must not depend on the number of threads.
@inline _inner(a, b) = a[1] * b[1] + a[2] * b[2]

"""
Area and centroid of the part `nx * x + ny * y <= d` of the rectangle `(xlo, xhi, ylo, yhi)`. It is
the sum of triangles with one corner on the line, so that the centroid of a tiny part is accurate too.
"""
@inline function _cut_rectangle(nx, ny, d, (xlo, xhi, ylo, yhi)::NTuple{4, T}) where {T}
    corners = (SVector(xlo, ylo), SVector(xhi, ylo), SVector(xhi, yhi), SVector(xlo, yhi))
    distance = map(corner -> nx * corner[1] + ny * corner[2] - d, corners)
    crossing(k, l) = corners[k] +
        distance[k] / (distance[k] - distance[l]) * (corners[l] - corners[k])
    origin = corners[1]
    for k in 1:4
        l = k % 4 + 1
        (distance[k] <= 0) == (distance[l] <= 0) || (origin = crossing(k, l))
    end
    area, moment = zero(T), zero(SVector{2, T})
    for k in 1:4
        l = k % 4 + 1
        distance[k] > 0 && distance[l] > 0 && continue
        a = (distance[k] > 0 ? crossing(k, l) : corners[k]) - origin
        b = (distance[l] > 0 ? crossing(k, l) : corners[l]) - origin
        triangle = (a[1] * b[2] - a[2] * b[1]) / 2
        area += triangle
        moment += triangle / 3 * (a + b)
    end
    return area > 0 ? (area, origin + moment / area) : (zero(T), origin)
end

"""Area and centroid of phase `p` in a rectangle in a cell without solid, in units of the cell."""
@inline function _phase_part(field::InterfaceField{T}, cell, p, box::NTuple{4, T}) where {T}
    xlo, xhi, ylo, yhi = box
    middle = SVector(xlo + xhi, ylo + yhi) / 2
    fraction = _get(field.conditional_fraction, cell)
    share = p == 1 ? fraction : one(T) - fraction
    share <= 0 && return zero(T), middle
    share >= 1 && return (xhi - xlo) * (yhi - ylo), middle
    side = p == 1 ? one(T) : -one(T)
    return _cut_rectangle(
        side * _get(field.normal_x, cell), side * _get(field.normal_y, cell),
        side * _get(field.intercept, cell), box,
    )
end

function LinearReconstruction{T}(mesh, geometry) where {T}
    nx, ny = mesh.block_size
    cells = map((1, 2)) do axis
        inside = NTuple{2, Int}[
            (_cell_index(face.minus, nx, ny), _cell_index(face.plus, nx, ny))
                for face in mesh.faces if face.axis == axis
        ]
        walls = NTuple{2, Int}[
            (_cell_index(face.cell, nx, ny), 0)
                for face in mesh.boundary_faces if face.axis == axis
        ]
        append!(inside, walls)
    end
    level = Int[
        isnothing(geometry) || isone(_get(geometry.open_fraction, CellRef(b, i, j))) ?
            mesh.blocks[b].key.level : -1
            for b in eachindex(mesh.blocks) for j in 1:ny for i in 1:nx
    ]
    volumes = maximum(length, cells)
    points(count) = ntuple(_ -> zeros(SVector{2, T}, count), 2)
    scalars(count) = ntuple(_ -> zeros(T, count), 2)
    return LinearReconstruction{T}(
        cells, level, scalars(length(level)), points(length(level)), points(length(mesh.faces)),
        zeros(SVector{2, T}, volumes), scalars(volumes), points(volumes),
    )
end

"""The work space of `CTU2()`, allocated by the first step on a mesh."""
function _linear_reconstruction!(work::WYAdvectionWorkspace{T}) where {T}
    isnothing(work.linear) &&
        (work.linear = LinearReconstruction{T}(work.mesh, work.interface.geometry))
    return work.linear::LinearReconstruction{T}
end

# ------------------------------------------------------------ where the phases are

"""Locate the phases in the cells, and what the sweep along `axis` carries through the faces."""
function _locate_phases!(r::LinearReconstruction{T}, field, velocity, dt, work, axis) where {T}
    mesh = field.mesh
    nx, ny = mesh.block_size
    half = one(T) / 2
    @_parallel for index in eachindex(r.level)
        block, position = fldmod1(index, nx * ny)
        j, i = fldmod1(position, nx)
        cell = CellRef(block, i, j)
        fraction = _get(field.conditional_fraction, cell)
        r.fraction[1][index], r.fraction[2][index] = fraction, one(T) - fraction
        for p in 1:2
            _, centroid = _phase_part(field, cell, p, (-half, half, -half, half))
            r.centroid[p][index] = centroid .* SVector(mesh.blocks[block].spacing)
        end
    end
    @_parallel for index in eachindex(mesh.faces)
        mesh.faces[index].axis == axis || continue
        for (p, flux) in ((1, work.liquid_flux[index]), (2, work.gas_flux[index]))
            r.piece[p][index] = _piece_centroid(field, velocity, T(dt), work, index, p, flux)
        end
    end
    return r
end

# One velocity carries what lies along the whole face, two velocities what lies along their own part.
@inline _carriers(velocity::FaceVelocity) = (velocity,)
@inline _carriers(velocity::TwoPhaseVelocity) = velocity
@inline _carried_interval(::FaceVelocity, field, work, face, index, donor, carrier) =
    _face_local_tangent_interval(field.mesh, donor, face)
@inline _carried_interval(::TwoPhaseVelocity, field, work, face, index, donor, carrier) =
    _frozen_subface_interval(field, work, face, index, donor, carrier == 1, field.geometry)

"""Centroid of what passes a face of phase `p`, in the cell that it leaves."""
@inline function _piece_centroid(field, velocity, dt::T, work, index, p, flux) where {T}
    face = field.mesh.faces[index]
    donor = flux > 0 ? face.minus : face.plus
    spacing = field.mesh.blocks[donor.block].spacing
    half = one(T) / 2
    area, moment = zero(T), zero(SVector{2, T})
    for (carrier, u) in enumerate(_carriers(velocity))
        # What the other velocity carries the other way comes from the other cell.
        displacement = dt * u.interior[index] / spacing[face.axis]
        displacement * flux > 0 || continue
        lo, hi = _carried_interval(velocity, field, work, face, index, donor, carrier)
        depth = min(abs(displacement), one(T))
        normal = flux > 0 ? (half - depth, half) : (-half, depth - half)
        box = face.axis == 1 ? (normal..., T(lo), T(hi)) : (T(lo), T(hi), normal...)
        part, centroid = _phase_part(field, donor, p, box)
        area += part
        moment += part * centroid
    end
    return area > 0 ? moment / area .* SVector(spacing) : zero(moment)
end

"""Mass and centre of mass of the phases in a control volume, per half cell volume."""
@inline function _mass_centre(r::LinearReconstruction{T}, cells, density) where {T}
    mass, moment = zero(T), zero(SVector{2, T})
    for p in 1:2, cell in cells
        iszero(cell) && continue
        part = density[p] * r.fraction[p][cell]
        mass += part
        moment += part * r.centroid[p][cell]
    end
    return mass, mass > 0 ? moment / mass : moment
end
@inline _only(::Type{T}, p) where {T} = (T(p == 1), T(p == 2))

# ------------------------------------------------------------ the reconstruction

"""
Reconstruct `data`, one value per control volume, linearly in every phase of positive `density`.
The value of a single phase lies at its centroid. Two phases that share the value have a slope each
and one anchor, their centre of mass; the value there is such that their momentum is unchanged.
"""
function _reconstruct!(
        r::LinearReconstruction{T}, workspace::StaggeredAdvectionWorkspace{Axis},
        data, old, new, density, limiters, fluxes, axis, schemes, floor,
    ) where {T, Axis}
    cells = r.cells[Axis]
    density = T.(density)
    @_parallel for f in 1:length(data)
        r.anchor[f] = last(_mass_centre(r, cells[f], density))
    end
    @_parallel for f in 1:length(data)
        _reconstruct_volume!(
            r, workspace, cells, data, old, new, density, limiters, fluxes, axis, schemes, floor, f,
        )
    end
    return r
end

@inline function _reconstruct_volume!(
        r::LinearReconstruction{T}, workspace, cells, data, old, new, density, limiters, fluxes,
        axis, schemes, floor, f,
    ) where {T}
    anchor = r.anchor[f]
    drained = any(p -> density[p] > 0 && limiters[p].excess[f] > 0, (1, 2))
    mass = momentum = zero(T)
    for p in 1:2
        density[p] > 0 || continue
        # Most control volumes contain nothing of the phase or have no face with a linear flux.
        slope = drained || !(_phase_fraction(old, f, p == 1) > floor) ||
            !_gives_linear_flux(workspace, fluxes[p], old, new, p, f, axis, schemes) ?
            zero(anchor) :
            _bound_slope(
                r, workspace, cells, old, new, fluxes[p], axis, p, f,
                _fit_slope(r, workspace, cells, data, old, floor, p, f),
            )
        r.slope[p][f] = slope
        share, centroid = _mass_centre(r, cells[f], _only(T, p))
        mass += density[p] * share
        momentum += density[p] * share * _inner(slope, centroid - anchor)
    end
    value = mass > 0 ? data[f] - momentum / mass : data[f]
    for p in 1:2
        density[p] > 0 || continue
        # From here on the reconstruction is `value + slope * position`.
        r.value[p][f] = drained ?
            _phase_limited_value(data, limiters[p].excess, limiters[p].flush, f) :
            value - _inner(r.slope[p][f], anchor)
    end
    return nothing
end

@inline function _gives_linear_flux(workspace, flux, old, new, p, f, axis, schemes)
    (; schedule, dual_offsets, dual_faces) = workspace
    for k in dual_offsets[f]:(dual_offsets[f + 1] - 1)
        face = schedule.faces[dual_faces[k]]
        face.axis == axis &&
            _takes_linear_flux(face, schedule, flux, workspace.tendency.mesh, old, new, p, schemes...) &&
            return true
    end
    return false
end

"""Whether a control volume is not full of phase `p`, before the sweep or after it."""
@inline function _is_cut(old, new, p, f)
    T = eltype(old)
    return min(_phase_fraction(old, f, p == 1), _phase_fraction(new, f, p == 1)) <
        one(T) - 64eps(T)
end

"""
Slope of phase `p` in control volume `f`: a least-squares fit of `c + slope * position` to the
values of `f` and its up to eight neighbours, with weights `share / max(distance^2, 1)`. Lengths are
in units of the cell, so that the shape of the cells does not matter.

The constant `c` is free. A fit through the value of `f` turns a wave along a front into a slope
across it: `f` lies on the crest, the row behind the front on average below it. The volumes that
leave forwards then exceed the value, and the wave grows slowly when a front moves along the grid.

The slope is zero in a film, where no cell of the stencil is filled by the phase: the centroids of a
film no thicker than a cell lie almost on a line or alternate between its two sides, so that a fit
extrapolates and noise grows. Behind a plane interface the next cell diagonally inwards is filled,
hence linear data stay exact. It is also zero in the half control volumes on a wall, and next to
solids and other levels of refinement.
"""
@inline function _fit_slope(
        r::LinearReconstruction{T}, workspace, cells, data, old, floor, p, f,
    ) where {T}
    (; schedule, dual_offsets, dual_faces) = workspace
    none = zero(SVector{2, T})
    minus, plus = cells[f]
    isfinite(data[f]) && plus > 0 || return none
    level = r.level[minus]
    level >= 0 && level == r.level[plus] || return none

    spacing = _spacing(workspace, minus)
    sample(sums, g, step) =
        _add_sample(sums, r, cells, data, old, floor, p, f, g, step, level, spacing)
    sums = sample((zero(SMatrix{4, 4, T, 16}), false, true), f, none)
    for k in dual_offsets[f]:(dual_offsets[f + 1] - 1)
        face = schedule.faces[dual_faces[k]]
        g = _across(face, f)
        step = _step(T, face, schedule, f)
        sums = sample(sums, g, step)
        face.axis == 1 || continue
        # The diagonal neighbours lie above and below those on the left and the right.
        for l in dual_offsets[g]:(dual_offsets[g + 1] - 1)
            next = schedule.faces[dual_faces[l]]
            next.axis == 2 || continue
            sums = sample(sums, _across(next, g), step + _step(T, next, schedule, g))
        end
    end
    moments, filled, regular = sums
    return filled && regular ? _solve_fit(moments) ./ spacing : none
end

@inline function _spacing(workspace, cell)
    mesh = workspace.tendency.mesh
    return SVector(mesh.blocks[fld1(cell, prod(mesh.block_size))].spacing)
end
@inline _across(face, f) = face.minus == f ? face.plus : face.minus
# On a mesh with walls or levels `minus` is only the lower index: the direction is the sign of the
# weights, and differs where a periodic direction closes.
@inline _points_forward(face, ::UniformDualAdvectionSchedule) = true
@inline _points_forward(face, schedule::AMRDualAdvectionSchedule) =
    schedule.flux_weights[face.first_weight] > 0
@inline function _step(::Type{T}, face, schedule, f) where {T}
    step = (face.minus == f) == _points_forward(face, schedule) ? one(T) : -one(T)
    return face.axis == 1 ? SVector(step, zero(T)) : SVector(zero(T), step)
end

# Weighted products of (1, position, value) relative to `f`; whether a cell so far is filled by the
# phase; and whether all cells so far have one level and no solid.
@inline function _add_sample(sums, r, cells, data, old, floor, p, f, g, step, level, spacing)
    moments, filled, regular = sums
    last(cells[g]) > 0 || return sums
    regular &= all(cell -> r.level[cell] == level, cells[g])
    share = _phase_fraction(old, g, p == 1)
    share > floor && isfinite(data[g]) || return moments, filled, regular
    filled |= any(cell -> r.fraction[p][cell] >= 1 - 64eps(share), cells[g])
    position = step + (r.anchor[g] - r.anchor[f]) ./ spacing
    row = SVector(one(share), position[1], position[2], data[g] - data[f])
    weight = share / max(_inner(position, position), one(share))
    return moments + weight * row * row', filled, regular
end

@inline function _solve_fit(moments::SMatrix{4, 4, T}) where {T}
    products = moments - moments[:, 1] * moments[1, :]' / moments[1, 1]
    matrix = products[SVector(2, 3), SVector(2, 3)]
    right = products[SVector(2, 3), 4]
    trace = matrix[1, 1] + matrix[2, 2]
    determinant = matrix[1, 1] * matrix[2, 2] - matrix[1, 2]^2
    trace > 0 || return zero(right)
    determinant > T(2.0e-3) * trace^2 && return SVector(
        matrix[2, 2] * right[1] - matrix[1, 2] * right[2],
        matrix[1, 1] * right[2] - matrix[1, 2] * right[1],
    ) / determinant
    # The centroids lie almost on a line: only the slope along it.
    angle = atan(2matrix[1, 2], matrix[1, 1] - matrix[2, 2]) / 2
    direction = SVector(cos(angle), sin(angle))
    largest = (trace + hypot(matrix[1, 1] - matrix[2, 2], 2matrix[1, 2])) / 2
    return _inner(direction, right) / largest * direction
end

"""
Reduce a slope of which too much leaves: what stays behind of the phase must not deviate more from the
mean than the reconstruction does in the box of the control volume. What stays is the content before
the sweep without what leaves, or the content after it without what enters if that is less: a sweep
that contracts the control volume removes volume with the mean value. This bounds the new value also
if hardly anything stays.
"""
@inline function _bound_slope(
        r::LinearReconstruction{T}, workspace, cells, old, new, flux, axis, p, f, slope,
    ) where {T}
    iszero(slope) && return slope
    (; schedule, dual_offsets, dual_faces, dual_signs) = workspace
    _, centroid = _mass_centre(r, cells[f], _only(T, p))
    passing = zero(T), zero(T), zero(centroid)
    for k in dual_offsets[f]:(dual_offsets[f + 1] - 1)
        face = schedule.faces[dual_faces[k]]
        face.axis == axis || continue
        sign = dual_signs[k]
        passing = _fold_pieces(
            passing, face, schedule, flux, workspace.tendency.mesh,
        ) do (leaving, entering, moment), index, part
            out = max(sign * part, zero(T))
            leaving + out, entering + max(-sign * part, zero(T)),
                moment + out * (r.piece[p][index] - centroid)
        end
    end
    leaving, entering, moment = passing
    volume = _phase_dual_volume(schedule, f)
    before, after = volume * _phase_fraction(old, f, p == 1), volume * _phase_fraction(new, f, p == 1)
    stays = max(min(before - leaving, after - entering), zero(T)) + 128eps(T) * before
    range = abs(_inner(slope, centroid)) +
        _inner(abs.(slope), _spacing(workspace, first(cells[f]))) / 2
    taken = abs(_inner(slope, moment))
    return taken > stays * range ? slope * (stays * range / taken) : slope
end

# ------------------------------------------------------------ the fluxes

# Fold `g(state, index, volume)` over the cell faces of which a dual face has a part of the flux.
@inline function _fold_pieces(
        g::G, state, face, ::UniformDualAdvectionSchedule, flux, mesh,
    ) where {G}
    a, b = face.flux_a, face.flux_b
    state = g(state, a, face.area * flux[a] / (2 * mesh.faces[a].area))
    return g(state, b, face.area * flux[b] / (2 * mesh.faces[b].area))
end
@inline function _fold_pieces(
        g::G, state, face, schedule::AMRDualAdvectionSchedule, flux, mesh,
    ) where {G}
    for k in face.first_weight:(face.first_weight + face.weight_count - 1)
        index = schedule.flux_indices[k]
        state = g(state, index, schedule.flux_weights[k] * flux[index])
    end
    return state
end

"""
Whether a dual face takes the linear flux: a control volume beside it is not full of phase `p`, or
the third value of a three-point bulk scheme belongs to one that is not.
"""
@inline function _takes_linear_flux(
        face, schedule, flux, mesh, old, new, p, scheme, amr_interface_scheme,
    )
    (_is_cut(old, new, p, face.minus) || _is_cut(old, new, p, face.plus)) && return true
    _phase_connection_scheme(face, scheme, amr_interface_scheme) isa AbstractThreePointFluxScheme ||
        return false
    forward = _phase_dual_flux(face, schedule, flux, mesh) >= 0
    upstream = (forward ? face.minus_stencil : face.plus_stencil).upstream
    return upstream > 0 && _is_cut(old, new, p, upstream)
end

# With `CTU2()` the dual faces next to the interface take the linear flux, all others the bulk flux.
@inline _phase_transport(::Nothing, p, old, new, arguments...) = _phase_transport(arguments...)
@inline function _phase_transport(
        r::LinearReconstruction, p, old, new, face, schedule, flux, mesh, data,
        cm, cp, nm, np, ctu_threshold, scheme, amr_interface_scheme, excess, flush,
    )
    _takes_linear_flux(
        face, schedule, flux, mesh, old, new, p, scheme, amr_interface_scheme,
    ) && return _linear_phase_transport(r, face, schedule, flux, mesh, data, p)
    return _phase_transport(
        face, schedule, flux, mesh, data, cm, cp, nm, np, ctu_threshold,
        scheme, amr_interface_scheme, excess, flush,
    )
end

"""Volume through a dual face, and what it adds to the values on both sides, cf. `_phase_transport`."""
@inline function _linear_phase_transport(
        r::LinearReconstruction{T}, face, schedule, flux, mesh, data, p,
    ) where {T}
    minus, plus = face.minus, face.plus
    nothing_yet = zero(T), zero(T), zero(T)
    return _fold_pieces(nothing_yet, face, schedule, flux, mesh) do (volume, left, right), index, part
        donor = part >= 0 ? minus : plus
        state = r.value[p][donor] + _inner(r.slope[p][donor], r.piece[p][index])
        volume + part, left + part * (data[minus] - state), right + part * (data[plus] - state)
    end
end
