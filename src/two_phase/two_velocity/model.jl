"""
    ShearLayer()

Closure of `TwoVelocityModel` for shear layers on the interface that the mesh
does not resolve, in place of [`InterphaseDrag`](@ref); requires
[`FluxMimeticProjection`](@ref) and two viscous phases.

Every interface segment carries a two-fluid Rayleigh layer (error-function
profiles with continuous velocity and traction) that is fitted in every step to
the phase velocities of the cells within 2.5 cells of the segment. The layer
supplies what the phase averages do not contain: the momentum flux of the
velocity variation inside a cell, the volumes that slide along the interface
while it moves, and the tangential stresses. The remainder of the velocity
field, which the layer does not represent, keeps the discretisation of
[`FluxMimeticProjection`](@ref) with the transport of fourth order,
[`SymmetryPreserving`](@ref)`(; order=4)`: the outer part of a thick profile, which
is left to the mesh, would otherwise lag behind the interface. For a layer that the
mesh resolves, thicker than about three cells, the stresses are left to that
discretisation; the momentum flux of the profile and the velocity of the interface
still use it. Wet parts of a face too small for a velocity of their own follow the
layer. What belongs to the sliding fades with the confidence in the layer. A
thickness near 20 cells, or near 10 times the
reach of its phase's data, or an interface velocity outside the data, switches the
layer off. Phase averages do not show how thin a layer inside one cell is: the fit
takes no layer to be thinner than `sqrt(4ν h / |slip|)`, at least as old as the
passage of one cell at the slip velocity. Right after an impulsive start, for the
time `h / |slip|`, the traction is therefore too small.
There are no extra unknowns and no parameters of the flow to supply. The
corrections are fluxes between cells of one phase: they conserve the momentum,
are Galilean invariant and vanish without shear. A time step keeps nothing from
the steps before it: layers and velocities follow from the present state.
"""
struct ShearLayer end

"Order of the momentum transport of `FluxMimeticProjection`: the layers need the fourth."
_transport_order(drag, scheme) = drag isa ShearLayer || scheme isa SymmetryPreserving{4} ? 4 : 2

"""
    TwoVelocityModel(; pressure_projection=CMDGFMProjection(),
                     interphase_drag=InterphaseDrag())

Select separate intrinsic phase velocities and configure their
pressure-projection method and their viscous coupling across the interface
([`InterphaseDrag`](@ref) by default, `nothing` for none). The drag is
independent of the projection and acts only with nonzero viscosities.
[`ShearLayer`](@ref) replaces it for unresolved shear layers.
"""
struct TwoVelocityModel{
        P <: AbstractTwoVelocityProjection, D <: Union{Nothing, InterphaseDrag, ShearLayer},
    } <: AbstractVelocityModel
    pressure_projection::P
    interphase_drag::D

    function TwoVelocityModel(pressure_projection, interphase_drag = InterphaseDrag())
        pressure_projection isa AbstractTwoVelocityProjection || throw(
            ArgumentError(
                "pressure_projection must be an AbstractTwoVelocityProjection",
            ),
        )
        _check_interphase_drag(interphase_drag, pressure_projection)
        return new{typeof(pressure_projection), typeof(interphase_drag)}(
            pressure_projection, interphase_drag,
        )
    end
end

function TwoVelocityModel(;
        pressure_projection = CMDGFMProjection(),
        interphase_drag = InterphaseDrag(),
    )
    return TwoVelocityModel(pressure_projection, interphase_drag)
end

function _check_interphase_drag(drag, projection)
    drag isa Union{Nothing, InterphaseDrag, ShearLayer} || throw(
        ArgumentError("interphase_drag must be an InterphaseDrag(), a ShearLayer() or nothing"),
    )
    drag isa ShearLayer && !(projection isa FluxMimeticProjection) && throw(
        ArgumentError("ShearLayer requires FluxMimeticProjection"),
    )
    return
end
