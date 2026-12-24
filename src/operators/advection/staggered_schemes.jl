"""Interface for staggered face-flux interpolation schemes."""
abstract type AbstractStaggeredAdvectionScheme end

"""First-order upwind interpolation on staggered control-volume faces."""
struct Upwind <: AbstractStaggeredAdvectionScheme end

"""Equal-weight interpolation on staggered control-volume faces."""
struct Centred <: AbstractStaggeredAdvectionScheme end

"""Second-order directionally split Lax--Wendroff transport."""
struct LaxWendroff <: AbstractStaggeredAdvectionScheme end

"""
    SymmetryPreserving(; order = 2)

Linearly implicit two-phase momentum transport. On staggered grids the two
geometric sweeps supply the mass fluxes for one full-step solve. Momentum
fluxes are centred except where a final staggered phase fraction falls below
`ctu_threshold`; there each partial flux of that phase uses its own donor.
Unchanged pure-phase masses use the midpoint velocity; mixed and changing
masses use the terminal velocity. This choice applies on every connection,
including coarse--fine interfaces. It does not select a passive-scalar scheme.

For [`FluxMimeticProjection`](@ref) this is the only choice and selects that
model's centred Reynolds operator in its own inertia metric. Only there the order
may be 4: where the cells are full of one phase, the velocities of cells and faces
are means of fourth order, which keep the kinetic energy as well. Next to a change of
the mesh width the accuracy is not better than with order 2. [`ShearLayer`](@ref)
always uses order 4 and rejects an explicit 2.
"""
struct SymmetryPreserving{O} <: AbstractStaggeredAdvectionScheme end
# Without an order (`nothing`) the formulation decides.
function SymmetryPreserving(; order = nothing)
    order in (nothing, 2, 4) || throw(ArgumentError("the order of SymmetryPreserving is 2 or 4"))
    return SymmetryPreserving{order}()
end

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
is used unchanged. [`SymmetryPreserving`](@ref) applies to the whole
momentum system and cannot be paired with another scheme. The corresponding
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

@inline _is_symmetric_scheme(scheme) =
    scheme isa SymmetryPreserving || scheme === :sp || scheme === :symmetry_preserving

@inline _canonical_staggered_scheme(scheme::AbstractStaggeredAdvectionScheme) = scheme
@inline function _canonical_staggered_scheme(scheme::Symbol)
    scheme === :upwind && return Upwind()
    (scheme === :centred || scheme === :centered || scheme === :central) &&
        return Centred()
    (scheme === :lw || scheme === :lax_wendroff) && return LaxWendroff()
    _is_symmetric_scheme(scheme) && return SymmetryPreserving()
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
    _is_symmetric_scheme(scheme) == _is_symmetric_scheme(amr_interface_scheme) ||
        throw(ArgumentError("SymmetryPreserving() must be used on all momentum connections"))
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
