"""
    WYAdvectionWorkspace(interface, velocity::TwoPhaseVelocity; kwargs...)

Construct the geometric-advection workspace after validating the liquid/gas
velocity tuple. Phase flux storage continues to live in the WY workspace
rather than in the velocity fields.
"""
function WYAdvectionWorkspace(
        field::InterfaceField{T}, velocity::TwoPhaseVelocity; kwargs...,
    ) where {T}
    _validate_two_phase_velocity(velocity, field.mesh, T)
    return WYAdvectionWorkspace(field; kwargs...)
end

"""
Conservative pre-transport CFL bound for a two-velocity tuple.

Interface transport uses the time-step-start phase apertures. With a solid, it
also freezes subface ordering and bounds the open donor strip of each carrier
to keep opposing swept open regions disjoint; a phase aperture below a
round-off residue is snapped to zero, and a strip with no resolvable open area
is reported by face and donor cell.
"""
function stable_timestep(
        velocity::TwoPhaseVelocity, work::WYAdvectionWorkspace{T}; cfl = 0.5,
    ) where {T}
    _validate_two_phase_velocity(velocity, work.mesh, T)
    _freeze_phase_apertures!(work.interface, work)
    return _frozen_interface_stable_timestep(velocity, work; cfl)
end

"""
    advect!(interface, velocity::TwoPhaseVelocity, dt, workspace; kwargs...)

Two-velocity tuple entry point. Both phase velocities are extruded through
their own frozen phase subfaces, including tuples whose phase velocities
happen to have equal values. Centred phase scalars are advanced with the phase
fluxes used by the interface update.
"""
function advect!(
        field::InterfaceField{T}, velocity::TwoPhaseVelocity, dt,
        work::WYAdvectionWorkspace{T}; check_timestep = true, kwargs...,
    ) where {T}
    _validate_two_phase_velocity(velocity, field.mesh, T)
    momentum = get(kwargs, :momentum, nothing)
    _validate_two_velocity_momentum(momentum)
    # Public advection still prepares its own time-step-start geometry and
    # validates an independently chosen step. The CFL query already
    # reconstructs/finalizes the phase apertures, so do not redo that work
    # at the beginning of the directional WY sweeps.
    if check_timestep
        limit = stable_timestep(velocity, work)
        dt <= limit * (one(T) + _wy_step_slack(T)) || throw(
            ArgumentError("time step exceeds the WY CFL limit"),
        )
    else
        _freeze_phase_apertures!(field, work)
    end
    return _advect_wy!(
        field, velocity, dt, work;
        check_timestep = false, initial_geometry_prepared = true,
        kwargs...,
    )
end

@inline function _validate_two_velocity_momentum(momentum)
    isnothing(momentum) || momentum isa TwoPhaseVelocity || throw(
        ArgumentError(
            "two-phase velocities require a liquid/gas momentum " *
                "destination tuple",
        ),
    )
    return nothing
end

"""Advance after the flow-step guard prepared/validated frozen geometry.

Only the integrated step path calls this; public `advect!` always prepares
geometry itself. The aperture vectors must remain those of the time-step-start
interface throughout both directional sweeps.
"""
function _advect_transport_substep!(
        field::InterfaceField, velocity::TwoPhaseVelocity, dt,
        work::WYAdvectionWorkspace; kwargs...,
    )
    return _advect_wy!(
        field, velocity, dt, work;
        check_timestep = false, initial_geometry_prepared = true,
        kwargs...,
    )
end

@inline function _averaged_tangent_normal(field, face, tangent)
    return (
        (
            tangent == 1 ? _get(field.normal_x, face.minus) :
                _get(field.normal_y, face.minus)
        ) +
            (
            tangent == 1 ? _get(field.normal_x, face.plus) :
                _get(field.normal_y, face.plus)
        )
    ) / 2
end

"""Freeze phase apertures and the cut-cell subface ordering.

The PLIC is reconstructed between directional sweeps. With a solid, freezing
the ordering with the apertures keeps the swept intervals equal to those used
by the pre-transport geometric timestep bound.
"""
function _freeze_phase_apertures!(
        field::InterfaceField{T, M}, work::WYAdvectionWorkspace{T, M},
    ) where {T, M}
    field.mesh === work.mesh || throw(
        ArgumentError(
            "interface and WY workspace must share a mesh",
        )
    )
    liquid, gas = _current_phase_face_apertures!(field)
    length(work.liquid_aperture) == length(liquid) &&
        length(work.gas_aperture) == length(gas) || throw(
        DimensionMismatch("WY aperture workspace does not match the mesh"),
    )
    copyto!(work.liquid_aperture, liquid)
    copyto!(work.gas_aperture, gas)
    if !isnothing(field.geometry)
        length(work.liquid_subface_lower) == length(liquid) || throw(
            DimensionMismatch("WY subface workspace does not match the mesh"),
        )
        geometry = field.geometry
        for (index, face) in pairs(field.mesh.faces)
            open = @inbounds geometry.aperture[index]
            liquid_partial = zero(T) < liquid[index] < open
            gas_partial = zero(T) < gas[index] < open
            # Full-width and empty subfaces do not use their ordering.
            @inbounds work.liquid_subface_lower[index] =
                (liquid_partial || gas_partial) &&
                _averaged_tangent_normal(field, face, 3 - face.axis) >= zero(T)
        end
    end
    return work
end

"""
Width of one frozen phase subface in donor-cell coordinates.

It is the phase aperture times the full face interval, capped by the open
width, so it does not inherit the cancellation of the clipped interval
endpoints when the subface sits at the far end of its interval.
"""
@inline function _frozen_subface_width(
        field::InterfaceField{T}, work::WYAdvectionWorkspace{T},
        face, face_index, donor, liquid_carrier::Bool, geometry,
    ) where {T}
    full_lo, full_hi = _face_local_tangent_interval(field.mesh, donor, face)
    open_aperture = isnothing(geometry) ? one(T) :
        @inbounds(geometry.aperture[face_index])
    phase_aperture = liquid_carrier ?
        @inbounds(work.liquid_aperture[face_index]) :
        @inbounds(work.gas_aperture[face_index])
    return _frozen_subface_width(T(full_hi - full_lo), phase_aperture, open_aperture)
end

@inline function _frozen_subface_width(full_width::T, phase_aperture, open_aperture) where {T}
    return min(
        clamp(phase_aperture, zero(T), open_aperture) * full_width,
        clamp(open_aperture, zero(T), one(T)) * full_width,
    )
end

"""Open part `(lo, hi)` of width `width` of the tangential interval
`(full_lo, full_hi)` of a face: at its high end if the solid normal's
tangential component `solid_tangent` is positive (the solid then closes the
low end), else at its low end."""
@inline _frozen_open_interval(full_lo, full_hi, width, solid_tangent) =
    solid_tangent > zero(solid_tangent) ? (full_hi - width, full_hi) : (full_lo, full_lo + width)

"""Frozen open/phase subface interval in coordinates of the donor cell, with
the frozen phase apertures and subface ordering of `work`
([`_phase_subface_interval`](@ref))."""
function _frozen_subface_interval(
        field::InterfaceField{T}, work::WYAdvectionWorkspace{T},
        face, face_index, donor, liquid_carrier::Bool, geometry,
    ) where {T}
    phase_aperture = liquid_carrier ?
        @inbounds(work.liquid_aperture[face_index]) :
        @inbounds(work.gas_aperture[face_index])
    frozen_lower = isnothing(geometry) ? nothing : @inbounds(work.liquid_subface_lower[face_index])
    return _phase_subface_interval(
        field, face, face_index, donor, liquid_carrier, geometry, phase_aperture, frozen_lower,
    )
end

"""Open/phase subface interval of the phase aperture `phase_aperture` in
coordinates of the donor cell.

The open part of a partially open face lies at the end that the averaged
tangential solid normal of its two cells leaves open. The shared open aperture
is the mean of the two cells' solid traces, so that end can lie in the donor's
own solid (a closed trace averaged with an open one): if the donor has no
resolvable open area behind the open part there, the open part lies at the end
that the donor's own solid plane leaves open, where it has (issue #187). The
choice depends on the face and the donor only, so the phase subfaces stay
disjoint. The liquid subface lies at the low end of the open part if
`frozen_lower` (the ordering frozen with a solid), or, for
`frozen_lower === nothing`, if the averaged tangential PLIC normal of the two
cells is nonnegative (the current ordering)."""
function _phase_subface_interval(
        field::InterfaceField{T}, face, face_index, donor, liquid_carrier::Bool, geometry,
        phase_aperture, frozen_lower,
    ) where {T}
    full_lo, full_hi = _face_local_tangent_interval(
        field.mesh, donor, face,
    )
    full_width = full_hi - full_lo
    open_aperture = isnothing(geometry) ? one(T) :
        @inbounds(geometry.aperture[face_index])
    open_width = clamp(open_aperture, zero(T), one(T)) * full_width
    open_lo, open_hi = full_lo, full_hi
    if open_width < full_width
        tangent = 3 - face.axis
        solid = geometry.solid
        open_lo, open_hi = _frozen_open_interval(
            full_lo, full_hi, open_width, _averaged_tangent_normal(solid, face, tangent),
        )
        area = _wy_open_strip_area(solid, donor, face.axis, open_lo, open_hi, -T(0.5), T(0.5))
        if !(area > _wy_strip_floor(T, open_aperture))
            own = tangent == 1 ? _get(solid.normal_x, donor) : _get(solid.normal_y, donor)
            open_lo, open_hi = _frozen_open_interval(full_lo, full_hi, open_width, own)
        end
    end
    phase_width = clamp(phase_aperture, zero(T), open_aperture) *
        full_width
    phase_width > zero(T) || return open_lo, open_lo
    phase_width >= open_width && return open_lo, open_hi

    # Without a solid the velocity-based extrusion bound keeps the donating
    # regions disjoint regardless of ordering. Preserve the current PLIC
    # ordering there, and freeze it only where the cut bound depends on it.
    liquid_is_lower = isnothing(frozen_lower) ?
        _averaged_tangent_normal(field, face, 3 - face.axis) >= zero(T) : frozen_lower
    phase_is_lower = liquid_carrier == liquid_is_lower
    return phase_is_lower ?
        (open_lo, open_lo + phase_width) :
        (open_hi - phase_width, open_hi)
end

"""Liquid fraction of one frozen phase-subface donating region."""
function _frozen_subface_swept_fraction(
        field::InterfaceField{T}, face, donor, u, dt,
        tangent_lo, tangent_width, target, geometry,
    ) where {T}
    target > zero(T) || return zero(T)
    transverse_width = T(tangent_width)
    transverse_width > zero(T) || return zero(T)
    tangent_hi = T(tangent_lo) + transverse_width
    mesh = field.mesh
    axis = face.axis
    function swept_bounds(distance)
        normal_lo, normal_hi = u >= 0 ?
            (T(0.5) - distance, T(0.5)) :
            (-T(0.5), -T(0.5) + distance)
        return axis == 1 ?
            (normal_lo, normal_hi, T(tangent_lo), T(tangent_hi)) :
            (T(tangent_lo), T(tangent_hi), normal_lo, normal_hi)
    end

    distance = clamp(target / transverse_width, zero(T), one(T))
    if isnothing(geometry)
        # For Stokes3 and other problems without an embedded solid, the swept
        # donor region is a rectangle clipped only by the liquid PLIC. The
        # analytic rectangle/plane fraction is the same geometric integral as
        # constructing and clipping two heap-allocated polygons on every
        # active face. Retain the represented/target factor for the rare case
        # in which the requested swept volume exceeds the clamped rectangle.
        xlo, xhi, ylo, yhi = swept_bounds(distance)
        liquid = _plane_fraction(
            _get(field.normal_x, donor), _get(field.normal_y, donor),
            _get(field.intercept, donor), xlo, xhi, ylo, yhi,
        )
        represented = (xhi - xlo) * (yhi - ylo)
        return clamp(liquid * represented / target, zero(T), one(T))
    end
    maximum_area = _open_subcell_area(
        geometry.solid, donor, swept_bounds(one(T))...,
    )
    tolerance = T(256) * eps(T) * max(one(T), maximum_area)
    # The step checks accept a step up to `1 + _wy_step_slack(T)` times
    # the bound, so the swept volume may exceed the strip by that much.
    tolerance += T(2) * _wy_step_slack(T) * maximum_area
    target <= maximum_area + tolerance || error(
        "frozen phase-subface flux exceeds the donor open volume",
    )
    lo, hi = zero(T), one(T)
    for _ in 1:54
        middle = (lo + hi) / 2
        candidate = _open_subcell_area(
            geometry.solid, donor, swept_bounds(middle)...,
        )
        if candidate < target
            lo = middle
        else
            hi = middle
        end
    end
    distance = (lo + hi) / 2
    bounds = swept_bounds(distance)
    xlo, xhi, ylo, yhi = bounds
    rectangle = NTuple{2, T}[
        (xlo, ylo), (xhi, ylo), (xhi, yhi), (xlo, yhi),
    ]
    open_polygon = _clip_polygon(
        rectangle,
        _get(geometry.solid.normal_x, donor),
        _get(geometry.solid.normal_y, donor),
        _get(geometry.solid.intercept, donor); keep_less = false,
    )
    liquid_polygon = _clip_polygon(
        open_polygon,
        _get(field.normal_x, donor), _get(field.normal_y, donor),
        _get(field.intercept, donor); keep_less = true,
    )
    return clamp(_polygon_area(liquid_polygon) / target, zero(T), one(T))
end

function _compute_directional_wy_fluxes!(
        field::InterfaceField{T}, velocity::TwoPhaseVelocity, dt,
        work::WYAdvectionWorkspace{T, M}, axis,
    ) where {T, M}
    geometry = field.geometry
    mesh = field.mesh
    liquid_velocity, gas_velocity = velocity
    @_parallel for face_index in eachindex(mesh.faces)
        face = mesh.faces[face_index]
        face.axis == axis || continue
        open_flux = liquid_flux = zero(T)
        for liquid_carrier in (true, false)
            aperture = liquid_carrier ?
                work.liquid_aperture[face_index] :
                work.gas_aperture[face_index]
            iszero(aperture) && continue
            u = liquid_carrier ?
                liquid_velocity.interior[face_index] :
                gas_velocity.interior[face_index]
            iszero(u) && continue
            donor = u >= 0 ? face.minus : face.plus
            volume = T(dt) * u * face.area * aperture
            tangent_lo, _ = _frozen_subface_interval(
                field, work, face, face_index, donor, liquid_carrier,
                geometry,
            )
            width = _frozen_subface_width(
                field, work, face, face_index, donor, liquid_carrier,
                geometry,
            )
            fraction = _frozen_subface_swept_fraction(
                field, face, donor, u, dt, tangent_lo, width,
                abs(volume) / mesh.blocks[donor.block].volume,
                geometry,
            )
            open_flux += volume
            liquid_flux += volume * fraction
        end
        @inbounds begin
            work.open_flux[face_index] = open_flux
            work.liquid_flux[face_index] = liquid_flux
            work.gas_flux[face_index] = open_flux - liquid_flux
        end
    end
    return work
end

function _compute_directional_wy_fluxes!(
        field::InterfaceField{T}, velocity::TwoPhaseVelocity, dt,
        work::WYAdvectionWorkspace{T, M}, axis, ::CTU,
    ) where {T, M}
    return _compute_directional_wy_fluxes!(field, velocity, dt, work, axis)
end

function _compute_directional_wy_fluxes!(
        field::InterfaceField{T}, velocity::TwoPhaseVelocity, dt,
        work::WYAdvectionWorkspace{T, M}, axis, ::CTU2,
    ) where {T, M}
    geometry = field.geometry
    mesh = field.mesh
    sweep = _ctu2_sweep_workspace!(work)
    liquid_sweep = sweep.liquid
    gas_sweep = sweep.gas
    nx, ny = mesh.block_size
    zero_point = (zero(T), zero(T))
    liquid_velocity, gas_velocity = velocity
    @_parallel for face_index in eachindex(mesh.faces)
        face = mesh.faces[face_index]
        face.axis == axis || continue
        zero_value = zero(T)
        open_flux = liquid_flux = gas_flux = zero_value
        l_pos = l_neg = l_pos_x = l_pos_y = l_neg_x = l_neg_y = zero_value
        g_pos = g_neg = g_pos_x = g_pos_y = g_neg_x = g_neg_y = zero_value
        for liquid_carrier in (true, false)
            aperture = liquid_carrier ?
                work.liquid_aperture[face_index] :
                work.gas_aperture[face_index]
            iszero(aperture) && continue
            u = liquid_carrier ?
                liquid_velocity.interior[face_index] :
                gas_velocity.interior[face_index]
            iszero(u) && continue
            donor = u >= 0 ? face.minus : face.plus
            volume = dt * u * face.area * aperture
            iszero(volume) && continue
            block = mesh.blocks[donor.block]
            tangent_lo, _ = _frozen_subface_interval(
                field, work, face, face_index, donor, liquid_carrier, geometry,
            )
            tangent_width = _frozen_subface_width(
                field, work, face, face_index, donor, liquid_carrier, geometry,
            )
            target = abs(volume) / block.volume
            bounds = _ctu2_strip_bounds(
                field, face, donor, u, dt, tangent_lo, tangent_width,
                target, geometry,
            )
            liquid_area, liquid_x, liquid_y, gas_area, gas_x, gas_y =
                _rectangle_phase_moments(field, donor, bounds...)
            open_area = liquid_area + gas_area
            if open_area > zero(T)
                liquid_part = volume * (liquid_area / open_area)
                gas_part = volume * (gas_area / open_area)
            else
                liquid_part = gas_part = zero_value
            end
            open_flux += volume
            liquid_flux += liquid_part
            gas_flux += gas_part
            dx, dy = block.spacing
            if liquid_part > zero(T)
                l_pos += liquid_part
                l_pos_x += liquid_part * (liquid_x * dx)
                l_pos_y += liquid_part * (liquid_y * dy)
            elseif liquid_part < zero(T)
                weight = -liquid_part
                l_neg += weight
                l_neg_x += weight * (liquid_x * dx)
                l_neg_y += weight * (liquid_y * dy)
            end
            if gas_part > zero(T)
                g_pos += gas_part
                g_pos_x += gas_part * (gas_x * dx)
                g_pos_y += gas_part * (gas_y * dy)
            elseif gas_part < zero(T)
                weight = -gas_part
                g_neg += weight
                g_neg_x += weight * (gas_x * dx)
                g_neg_y += weight * (gas_y * dy)
            end
        end
        liquid_piece = zero_point
        if liquid_flux > zero(T) && l_pos > zero(T)
            liquid_piece = (l_pos_x / l_pos, l_pos_y / l_pos)
        elseif liquid_flux < zero(T) && l_neg > zero(T)
            liquid_piece = (l_neg_x / l_neg, l_neg_y / l_neg)
        end
        gas_piece = zero_point
        if gas_flux > zero(T) && g_pos > zero(T)
            gas_piece = (g_pos_x / g_pos, g_pos_y / g_pos)
        elseif gas_flux < zero(T) && g_neg > zero(T)
            gas_piece = (g_neg_x / g_neg, g_neg_y / g_neg)
        end
        @inbounds begin
            work.open_flux[face_index] = open_flux
            work.liquid_flux[face_index] = liquid_flux
            work.gas_flux[face_index] = gas_flux
            liquid_sweep.piece_centroids[face_index] = liquid_piece
            gas_sweep.piece_centroids[face_index] = gas_piece
        end
    end
    return work
end
