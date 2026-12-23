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

# ---------------------------------------------------------------- sliding phases

"""
    SlidingPhases(phases, mesh)

Velocities of two phases that slide along their interface, and the velocity
`interface` of the interface itself.

The directional sweeps with this one velocity move the interface and the cell
scalars. Relative to it the phases only slide: each passes its wet part of a face.
The flow `resolved` of the layer profiles keeps its phase; for the rest, the moved
interface in the cell upwind says what that part contains. Phases that move alike
are transported as by the sweeps. `fraction` holds the volume fractions of the
start; the other arrays are work space of a step.
"""
struct SlidingPhases{T, M}
    phases::NTuple{2, FaceVelocity{T, M}}
    interface::FaceVelocity{T, M}
    resolved::NTuple{2, Vector{T}}  # relative flow of the phases that the layers carry
    fraction::CellField{T, M}
    swept::NTuple{2, Vector{T}}     # volumes of the phases through the faces in the sweeps
    lower::Vector{Bool}             # the liquid part of a face is its lower one
    volume::NTuple{2, Vector{T}}    # volumes of the phases in the cells
    held::Vector{T}                 # share of its outflow that a cell holds back
    short::Vector{Int8}             # phase of which a cell would give more than it has, 0: none
end
function SlidingPhases(phases::NTuple{2, FaceVelocity{T}}, mesh) where {T}
    faces, cells = length(mesh.faces), ncells(mesh)
    return SlidingPhases(
        phases, FaceVelocity(mesh, T), (zeros(T, faces), zeros(T, faces)), CellField(mesh, T), (zeros(T, faces), zeros(T, faces)),
        zeros(Bool, faces), (zeros(T, cells), zeros(T, cells)), zeros(T, cells), zeros(Int8, cells),
    )
end

"""
Advance the interface and cell scalars by one step for sliding phases, with the
apertures that the caller has frozen. The sweeps with the interface velocity come
first. The volumes that slide past the moved interface are added to their face
volumes and held back where a cell would give more of a phase than it has. The
fractions follow from these face volumes and the start. The scalars of the sweeps
slide by an implicit upwind update, which keeps constants, content and range however
small the volume of a phase is.
"""
function _advect_transport_substep!(
        field::InterfaceField{T}, velocity::SlidingPhases{T}, dt,
        work::WYAdvectionWorkspace{T}; scalars = (), sweep_order::Tuple{NTuple{2, Int}},
    ) where {T}
    isnothing(field.geometry) ||
        throw(ArgumentError("phases that slide along the interface do not support a solid"))
    (; interface, fraction, swept, lower) = velocity
    for (f, face) in pairs(field.mesh.faces)
        lower[f] = _averaged_tangent_normal(field, face, 3 - face.axis) >= zero(T)
    end
    foreach(copyto!, fraction.blocks, field.conditional_fraction.blocks)
    _advect_wy!(
        field, (interface, interface), dt, work; scalars, sweep_order = only(sweep_order),
        check_timestep = false, initial_geometry_prepared = true,
    )
    copyto!(swept[1], work.liquid_flux)
    copyto!(swept[2], work.gas_flux)
    _add_sliding_volumes!(work, field, velocity, dt)
    _limit_phase_fluxes!(work, velocity)
    isempty(scalars) || _slide_scalars!(scalars, work, velocity)
    _update_fractions!(field, work, fraction)
    _update_phase_flux_diagnostics!(work)
    return field
end

# Each phase passes its wet part of a face at u - V. What the layers carry of that is the
# flow of their profile, which closes around the wet part of every cell wherever the layer
# lies, so that a straight layer moves exactly. The rest carries the liquid that the cell
# upwind holds in that part.
function _add_sliding_volumes!(work, field, velocity::SlidingPhases{T}, dt) where {T}
    (; phases, interface, resolved, lower) = velocity
    mesh = field.mesh
    apertures = (work.liquid_aperture, work.gas_aperture)
    @_parallel for index in eachindex(mesh.faces)
        face = mesh.faces[index]
        open = liquid = zero(T)
        for p in 1:2
            aperture = apertures[p][index]
            iszero(aperture) && continue
            u = phases[p].interior[index]
            open += aperture * u
            rest = aperture * (u - interface.interior[index]) - resolved[p][index]
            donor = rest >= 0 ? face.minus : face.plus
            lo, _ = _phase_subface_interval(field, face, index, donor, p == 1, nothing, aperture, lower[index])
            width = _frozen_subface_width(field, work, face, index, donor, p == 1, nothing)
            liquid += rest * _liquid_on_subface(field, face, donor, rest, lo, width)
        end
        liquid += resolved[1][index]
        volume = T(dt) * face.area
        work.open_flux[index] = volume * open
        work.liquid_flux[index] += volume * liquid
        work.gas_flux[index] = work.open_flux[index] - work.liquid_flux[index]
    end
    return work
end

"""Liquid fraction of the part `lo..lo + width` of a face of the cell `donor`, from the interface in that cell."""
@inline function _liquid_on_subface(field::InterfaceField{T}, face, donor, u, lo, width) where {T}
    fraction = _conditional_fraction(field, donor)
    zero(T) < fraction < one(T) && width > zero(T) || return fraction
    normal, tangent = _get(field.normal_x, donor), _get(field.normal_y, donor)
    face.axis == 1 || ((normal, tangent) = (tangent, normal))
    intercept = _get(field.intercept, donor) - normal * (u >= 0 ? T(0.5) : -T(0.5))
    return _plane_fraction(zero(T), tangent, intercept, zero(T), one(T), T(lo), T(lo) + T(width))
end

# Net outward volume of a cell and of its liquid, and what leaves it of each phase.
@inline function _cell_volumes(work::WYAdvectionWorkspace{T}, cell) where {T}
    net = liquid = liquid_out = gas_out = zero(T)
    @inbounds for pointer in work.cell_face_offsets[cell]:(work.cell_face_offsets[cell + 1] - 1)
        index, outward = work.cell_faces[pointer], work.cell_face_orientations[pointer]
        net += outward * work.open_flux[index]
        liquid += outward * work.liquid_flux[index]
        liquid_out += max(outward * work.liquid_flux[index], zero(T))
        gas_out += max(outward * work.gas_flux[index], zero(T))
    end
    return net, liquid, liquid_out, gas_out
end

"""
Hold back what a cell does not contain of a phase, and let the other phase leave
in its place. The volume through every face, hence incompressibility, is unchanged.
All cells of a pass see the same face volumes, so that their order does not matter.
"""
function _limit_phase_fluxes!(work::WYAdvectionWorkspace{T}, velocity::SlidingPhases{T}) where {T}
    (; fraction, held, short) = velocity
    mesh = work.mesh
    nx, ny = mesh.block_size
    # What one cell holds back its neighbour does not get, which may then have too
    # little itself. From the ninth pass on a cell gives only what it had at the
    # start: it is right for good, so that the passes end.
    for pass in 1:(8 + ncells(mesh))
        for b in eachindex(mesh.blocks), j in 1:ny, i in 1:nx
            ref = CellRef(b, i, j)
            cell = _cell_index(ref, nx, ny)
            held[cell], short[cell] = _held_share(work, cell, mesh.blocks[b].volume, _get(fraction, ref), pass > 8)
        end
        changed = false
        for (index, face) in pairs(mesh.faces)
            liquid = _held_volume(velocity, face, work.liquid_flux[index], 1)
            gas = _held_volume(velocity, face, work.gas_flux[index], 2)
            iszero(liquid) && iszero(gas) && continue
            work.liquid_flux[index] += gas - liquid
            work.gas_flux[index] += liquid - gas
            changed = true
        end
        changed || break
    end
    return work
end

# The share of its outflow of one phase that a cell holds back, and that phase.
@inline function _held_share(work::WYAdvectionWorkspace{T}, cell, volume, fraction, strict) where {T}
    net, liquid_net, liquid_out, gas_out = _cell_volumes(work, cell)
    # The dilation of the split update: rounding only for a solenoidal velocity.
    liquid = volume * fraction + (fraction > 0.5) * net - liquid_net
    tolerance = 32eps(T) * (volume + liquid_out + gas_out)
    -tolerance <= liquid <= volume + tolerance && return zero(T), Int8(0)
    phase = liquid < 0 ? Int8(1) : Int8(2)
    out = phase == 1 ? liquid_out : gas_out
    iszero(out) && return zero(T), Int8(0)
    missing_volume = phase == 1 ? -liquid : liquid - volume
    given = strict ? volume * (phase == 1 ? fraction : one(T) - fraction) : out - missing_volume
    return one(T) - clamp(given / out, zero(T), one(T)), phase
end

# What the cell that `phase` leaves through the face holds back there.
@inline function _held_volume(velocity::SlidingPhases, face, flux, phase)
    mesh = velocity.fraction.mesh
    cell = _cell_index(flux > 0 ? face.minus : face.plus, mesh.block_size...)
    return velocity.short[cell] == phase ? velocity.held[cell] * flux : zero(flux)
end

# Weymouth and Yue from the start with the face volumes of `work`.
function _update_fractions!(field::InterfaceField{T}, work::WYAdvectionWorkspace{T}, start) where {T}
    mesh = field.mesh
    nx, ny = mesh.block_size
    h = mesh.halo
    snap = field.fraction_floor
    for b in eachindex(mesh.blocks), j in 1:ny, i in 1:nx
        ref = CellRef(b, i, j)
        volume = mesh.blocks[b].volume
        net, liquid, liquid_out, gas_out = _cell_volumes(work, _cell_index(ref, nx, ny))
        old = _get(start, ref)
        c = old + ((old > 0.5) * net - liquid) / volume
        _wy_fraction_in_bounds(c, one(T), one(T) + (liquid_out + gas_out) / volume) ||
            error("WY conditional fraction out of bounds: $c in cell $ref")
        c = clamp(c, zero(T), one(T))
        c = c <= snap ? zero(T) : c >= 1 - snap ? one(T) : c
        field.fraction.blocks[b][i + h, j + h] = c
        field.conditional_fraction.blocks[b][i + h, j + h] = c
        work.gas_carrier.blocks[b][i + h, j + h] = one(T) - c
    end
    return reconstruct!(field)
end

@inline function _net_volume(work::WYAdvectionWorkspace{T}, cell, flux) where {T}
    net = zero(T)
    @inbounds for pointer in work.cell_face_offsets[cell]:(work.cell_face_offsets[cell + 1] - 1)
        net += work.cell_face_orientations[pointer] * flux[work.cell_faces[pointer]]
    end
    return net
end

# The sweeps moved the scalars with the face volumes `swept`. The rest of the face
# volumes slides: implicit upwind from the volumes of the sweeps to those of the step.
function _slide_scalars!(scalars, work::WYAdvectionWorkspace{T}, velocity::SlidingPhases{T}) where {T}
    (; fraction, swept, volume) = velocity
    mesh = work.mesh
    nx, ny = mesh.block_size
    h = mesh.halo
    for b in eachindex(mesh.blocks), j in 1:ny, i in 1:nx
        ref = CellRef(b, i, j)
        cell = _cell_index(ref, nx, ny)
        liquid = _net_volume(work, cell, swept[1])
        gas = _net_volume(work, cell, swept[2])
        c = _get(fraction, ref)
        volume[1][cell] = mesh.blocks[b].volume * c - liquid
        volume[2][cell] = mesh.blocks[b].volume * (one(T) - c) - gas
        # A velocity V that is not solenoidal dilates the phase that fills most of
        # the cell: the sweeps give it the content of its start value in the volume
        # liquid + gas. The volume above, without dilation, holds the rest.
        p = c > 0.5 ? 1 : 2
        volume[p][cell] > 0 || continue
        for (k, q) in pairs(scalars)
            values = p == 1 ? q.liquid : q.gas
            value = _get(values, ref)
            start = work.scalar_sources[k][p].blocks[b][i + h, j + h]
            _set!(values, value + (liquid + gas) * (value - start) / volume[p][cell], ref)
        end
    end
    for (p, flux) in enumerate((work.liquid_flux, work.gas_flux))
        sliding = swept[p]
        for (f, face) in pairs(mesh.faces)
            x = flux[f] - sliding[f]
            # the rounding error of this difference is not a flux
            sliding[f] = abs(x) > 64eps(T) * mesh.blocks[face.minus.block].volume ? x : zero(T)
        end
        for cell in eachindex(volume[p])
            volume[p][cell] = max(volume[p][cell] - _net_volume(work, cell, sliding), zero(T))
        end
        any(!iszero, sliding) && _advect_upwind_phase!(scalars, mesh, volume[p], p, sliding, one(T))
    end
    return nothing
end
