"""
    ShearLayer()

Closure of `TwoVelocityModel` for shear layers on the interface that the mesh
does not resolve, in place of [`InterphaseDrag`](@ref); requires
[`FluxMimeticProjection`](@ref), two viscous phases and a uniform mesh without
embedded solids.

Every interface segment carries a two-fluid Rayleigh layer (error-function
profiles with continuous velocity and traction) that is fitted in every step to
the phase velocities of the cells within 2.5 cells of the segment. The layer
supplies what the phase averages do not contain: the momentum flux of the
velocity variation inside a cell, the velocity of the fluid that crosses a face
inside the layer, and the tangential stresses. The remainder of the velocity
field, which the layer does not represent, keeps the discretisation of the bulk.
There are no extra unknowns and no parameters of the flow to supply. The
corrections are fluxes between cells of one phase: they conserve the momentum,
are Galilean invariant and vanish without shear.

With this closure a time step is second-order accurate up to the frozen
apertures of the interface transport: forces act for half a step before and after
the transport, and the transport uses the velocity in the middle of the step.
"""
struct ShearLayer end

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
