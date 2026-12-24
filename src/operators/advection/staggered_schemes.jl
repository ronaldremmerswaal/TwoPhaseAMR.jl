"""Interface for staggered face-flux interpolation schemes."""
abstract type AbstractStaggeredAdvectionScheme end

"""First-order upwind interpolation on staggered control-volume faces."""
struct Upwind <: AbstractStaggeredAdvectionScheme end

"""Equal-weight interpolation on staggered control-volume faces."""
struct Centred <: AbstractStaggeredAdvectionScheme end

"""Second-order directionally split Lax--Wendroff transport."""
struct LaxWendroff <: AbstractStaggeredAdvectionScheme end

abstract type AbstractThreePointFluxScheme <:
AbstractStaggeredAdvectionScheme end

"""Unrestricted three-point Fromm flux."""
struct Fromm <: AbstractThreePointFluxScheme end

"""Three-point flux with the minmod limiter."""
struct Minmod <: AbstractThreePointFluxScheme end

"""Three-point flux with the monotonized-central (MC) limiter."""
struct MonotonizedCentral <: AbstractThreePointFluxScheme end

"""Three-point flux with the van Leer limiter."""
struct VanLeer <: AbstractThreePointFluxScheme end

"""Three-point flux with the superbee limiter."""
struct Superbee <: AbstractThreePointFluxScheme end

"""
    default_amr_interface_scheme(scheme)

Choose the robust default flux on non-regular AMR and wall-adjacent
connections. `Upwind()` remains upwind everywhere, while `Centred()` and
`LaxWendroff()` use `MonotonizedCentral()` there. Another three-point scheme
is used unchanged. The corresponding
scheme symbols are accepted as well.
"""
@inline default_amr_interface_scheme(scheme::Upwind) = scheme
@inline default_amr_interface_scheme(::Centred) = MonotonizedCentral()
@inline default_amr_interface_scheme(::LaxWendroff) = MonotonizedCentral()
@inline default_amr_interface_scheme(scheme) = scheme
@inline function default_amr_interface_scheme(scheme::Symbol)
    if scheme === :upwind
        return Upwind()
    elseif scheme === :centred || scheme === :centered || scheme === :central ||
            scheme === :lw || scheme === :lax_wendroff
        return MonotonizedCentral()
    end
    return scheme
end

@inline _is_upwind_scheme(scheme) =
    scheme isa Upwind || scheme === :upwind

@inline _canonical_staggered_scheme(scheme::AbstractStaggeredAdvectionScheme) = scheme
@inline function _canonical_staggered_scheme(scheme::Symbol)
    scheme === :upwind && return Upwind()
    (scheme === :centred || scheme === :centered || scheme === :central) &&
        return Centred()
    (scheme === :lw || scheme === :lax_wendroff) && return LaxWendroff()
    scheme === :fromm && return Fromm()
    scheme === :minmod && return Minmod()
    (
        scheme === :mc || scheme === :monotonized_central ||
            scheme === :monotonised_central
    ) && return MonotonizedCentral()
    (scheme === :van_leer || scheme === :vanleer) && return VanLeer()
    scheme === :superbee && return Superbee()
    throw(ArgumentError("unsupported staggered advection scheme: $scheme"))
end
_canonical_staggered_scheme(scheme) = throw(
    ArgumentError(
        "unsupported staggered advection scheme: $scheme"
    )
)

function _validate_amr_interface_scheme(scheme, amr_interface_scheme)
    if _is_upwind_scheme(amr_interface_scheme) && !_is_upwind_scheme(scheme)
        throw(
            ArgumentError(
                "upwind AMR-interface fluxes require scheme=Upwind(); " *
                    "use a limited interface scheme such as MonotonizedCentral() otherwise"
            )
        )
    end
    return amr_interface_scheme
end

"""
    CTU

First-order corner-transport-upwind interface scheme for intrinsic phase
momentum and staggered phase scalars. A partial phase volume carries the
stored value of the control volume it leaves. This is the default behaviour.
"""
struct CTU end

"""
    CTU2

Second-order interface scheme for intrinsic phase momentum and staggered phase
scalars. A partial phase volume carries the value at its centroid of a linear
reconstruction in the control volume it leaves. The slope is a least-squares fit
to the neighbouring control volumes. It is reduced only where hardly anything of
the phase stays behind, so that the new value is bounded however little that is,
and it is zero where no cell of the stencil is filled by the phase, as in films
thinner than a cell. The scheme acts next to control volumes that are not full of the
phase; elsewhere the bulk scheme is used.
"""
struct CTU2 end

@inline _validate_phase_interface_scheme(scheme) =
    scheme isa Union{CTU, CTU2} ? scheme :
    throw(ArgumentError("phase_interface_scheme must be CTU() or CTU2()"))
