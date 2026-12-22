"""
    TwoVelocityModel(; pressure_projection=CMDGFMProjection(),
                     interphase_drag=InterphaseDrag())

Select separate intrinsic phase velocities and configure their
pressure-projection method and their viscous coupling across the interface
([`InterphaseDrag`](@ref) by default, `nothing` for none).
[`FluxMimeticProjection`](@ref) also accepts the geometry-general
[`GeneralShear`](@ref) and, for a single layer in a free-slip channel,
[`LayerShear`](@ref) in place of drag. All couplings require viscosity to have an effect.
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
        throw(
        ArgumentError(
            "interphase_drag must be InterphaseDrag(), LayerShear(), GeneralShear() or nothing",
        )
    )
    drag isa Union{LayerShear, GeneralShear} && !(projection isa FluxMimeticProjection) &&
        throw(ArgumentError("$(nameof(typeof(drag))) requires FluxMimeticProjection"))
    # Both add the unresolved sliver variance flux; together it would count twice.
    drag isa LayerShear && drag.momentum_correction && projection isa FluxMimeticProjection &&
        projection.variance_flux && throw(
        ArgumentError(
            "variance_flux=true and LayerShear(momentum_correction=true) both add the sliver variance flux; choose one",
        )
    )
    return nothing
end
