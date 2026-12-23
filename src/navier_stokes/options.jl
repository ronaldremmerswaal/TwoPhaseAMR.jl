"""
    AdvectionOptions(; scheme=LaxWendroff(),
                     amr_interface_scheme=default_amr_interface_scheme(scheme),
                     phase_interface_scheme=CTU())

Staggered momentum-advection choices for a Navier--Stokes system.
`phase_interface_scheme` selects the two-phase interface transport:
[`CTU()`](@ref) (first order, default) or [`CTU2()`](@ref) (linear
reconstruction near the interface).
"""
struct AdvectionOptions{
        S <: AbstractStaggeredAdvectionScheme,
        A <: AbstractStaggeredAdvectionScheme,
        P,
    }
    scheme::S
    amr_interface_scheme::A
    phase_interface_scheme::P

    function AdvectionOptions(scheme, amr_interface_scheme, phase_interface_scheme)
        scheme isa AbstractStaggeredAdvectionScheme || throw(
            ArgumentError("scheme must be a staggered-advection scheme"),
        )
        amr_interface_scheme isa AbstractStaggeredAdvectionScheme || throw(
            ArgumentError(
                "amr_interface_scheme must be a staggered-advection scheme",
            ),
        )
        phase_interface_scheme isa Union{CTU, CTU2} || throw(
            ArgumentError(
                "phase_interface_scheme must be CTU() or CTU2()",
            ),
        )
        _validate_amr_interface_scheme(scheme, amr_interface_scheme)
        return new{typeof(scheme), typeof(amr_interface_scheme), typeof(phase_interface_scheme)}(
            scheme, amr_interface_scheme, phase_interface_scheme,
        )
    end
end

function AdvectionOptions(scheme, amr_interface_scheme)
    return AdvectionOptions(scheme, amr_interface_scheme, CTU())
end

function AdvectionOptions(;
        scheme = LaxWendroff(),
        amr_interface_scheme = default_amr_interface_scheme(scheme),
        phase_interface_scheme = CTU(),
    )
    return AdvectionOptions(scheme, amr_interface_scheme, phase_interface_scheme)
end

"""
    NavierStokesOptions(; advection=AdvectionOptions(),
                        pressure=LinearSolverOptions(),
                        diffusion=LinearSolverOptions(),
                        multigrid=MultigridOptions(),
                        viscosity_averaging=HarmonicViscosityAveraging(),
                        embedded_viscous_closure=LSStagClosure())

Numerical configuration for the incompressible Navier--Stokes equation
system. Physics, velocity-model choices, runtime AMR fields, and evolving
simulation state are deliberately configured elsewhere.

`viscosity_averaging` selects how the two-phase stress operator
`div(2 mu D(u))` mixes the two phase viscosities, in the cells (the
normal-stress and wall rows) and at the shear-stress vertices: a
[`HarmonicViscosityAveraging`](@ref) or a
[`GeometricViscosityAveraging`](@ref) rule. Both velocity models share this
operator: the two-velocity step diffuses the mass-weighted mixture velocity
with it and gives both phases the common increment, so the rule applies to
one- and two-velocity flows alike.

`embedded_viscous_closure` selects the closure at a stationary embedded
solid, for either velocity model. [`LSStagClosure`](@ref) (default) uses
open-face midpoints, Green normal stresses and coupled shear for two-phase
viscosity. [`WallDistanceClosure`](@ref) selects the legacy thesis
wall-distance rows.
"""
struct NavierStokesOptions{
        A <: AdvectionOptions,
        P <: LinearSolverOptions, D <: LinearSolverOptions,
        M <: MultigridOptions, V <: AbstractViscosityAveraging,
        C <: AbstractEmbeddedViscousClosure,
    }
    advection::A
    pressure::P
    diffusion::D
    multigrid::M
    viscosity_averaging::V
    embedded_viscous_closure::C

    function NavierStokesOptions(
            advection, pressure, diffusion, multigrid, viscosity_averaging,
            embedded_viscous_closure,
        )
        advection isa AdvectionOptions || throw(
            ArgumentError("advection must be AdvectionOptions"),
        )
        pressure isa LinearSolverOptions || throw(
            ArgumentError("pressure must be LinearSolverOptions"),
        )
        diffusion isa LinearSolverOptions || throw(
            ArgumentError("diffusion must be LinearSolverOptions"),
        )
        multigrid isa MultigridOptions || throw(
            ArgumentError("multigrid must be MultigridOptions"),
        )
        viscosity_averaging isa AbstractViscosityAveraging || throw(
            ArgumentError(
                "viscosity_averaging must be HarmonicViscosityAveraging() or GeometricViscosityAveraging()",
            ),
        )
        embedded_viscous_closure isa Union{WallDistanceClosure, LSStagClosure} || throw(
            ArgumentError(
                "embedded_viscous_closure must be WallDistanceClosure() or LSStagClosure()",
            ),
        )
        return new{
            typeof(advection), typeof(pressure), typeof(diffusion),
            typeof(multigrid), typeof(viscosity_averaging),
            typeof(embedded_viscous_closure),
        }(
            advection, pressure, diffusion, multigrid, viscosity_averaging,
            embedded_viscous_closure,
        )
    end
end

function NavierStokesOptions(;
        advection = AdvectionOptions(),
        pressure = LinearSolverOptions(),
        diffusion = LinearSolverOptions(),
        multigrid = MultigridOptions(),
        viscosity_averaging = HarmonicViscosityAveraging(),
        embedded_viscous_closure = LSStagClosure(),
    )
    return NavierStokesOptions(
        advection, pressure, diffusion, multigrid, viscosity_averaging,
        embedded_viscous_closure,
    )
end
