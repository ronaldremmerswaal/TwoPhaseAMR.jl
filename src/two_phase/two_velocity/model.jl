"""
    TwoVelocityModel(; pressure_projection=CMDGFMProjection(),
                     interphase_drag=InterphaseDrag())

Select separate intrinsic phase velocities and configure their
pressure-projection method and their viscous coupling across the interface
([`InterphaseDrag`](@ref) by default, `nothing` for none). For a single
layer in a free-slip channel, [`FluxMimeticProjection`](@ref) also accepts
[`LayerShear`](@ref) in place of drag. Both couplings require viscosity
to have an effect.
"""
struct TwoVelocityModel{
        P <: AbstractTwoVelocityProjection, D <: _VelocityCoupling,
    } <: AbstractVelocityModel
    pressure_projection::P
    interphase_drag::D

    function TwoVelocityModel(pressure_projection, interphase_drag = InterphaseDrag())
        pressure_projection isa AbstractTwoVelocityProjection || throw(
            ArgumentError(
                "pressure_projection must be an AbstractTwoVelocityProjection",
            ),
        )
        _check_interphase_drag(pressure_projection, interphase_drag)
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

function _check_interphase_drag(projection, drag)
    drag isa _VelocityCoupling ||
        throw(ArgumentError("interphase_drag must be InterphaseDrag(), LayerShear() or nothing"))
    drag isa LayerShear && !(projection isa FluxMimeticProjection) &&
        throw(ArgumentError("LayerShear requires FluxMimeticProjection"))
    return nothing
end
