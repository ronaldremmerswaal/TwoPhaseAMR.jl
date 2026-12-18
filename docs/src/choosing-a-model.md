# Choosing a flow model

Choose the physical model first and the numerical methods second. The
high-level API makes this distinction explicit so that an initializer or an
unrelated keyword cannot silently change the equations being solved.

## Single-phase flow

Use [`SinglePhase`](@ref) when one density and dynamic viscosity describe the
whole fluid domain:

```julia
physics = SinglePhase(density=1.0, dynamic_viscosity=1e-3)
flow = FlowSimulation(mesh, physics)
```

## One-velocity two-phase flow

Use [`TwoPhase`](@ref) with the default [`OneVelocityModel`](@ref) when both
phases share one velocity field. This is the default for two-phase problems:

```julia
physics = TwoPhase(
    interface;
    density=(1000.0, 1.0),
    dynamic_viscosity=(1e-3, 1.8e-5),
    surface_tension=0.072,
)
flow = FlowSimulation(mesh, physics; velocity_model=OneVelocityModel())
```

The numeric surface-tension shorthand selects the default conservative
ghost-fluid method, [`CGFM`](@ref).

## Two-velocity two-phase flow

Use [`TwoVelocityModel`](@ref) when the liquid and gas need separate intrinsic
velocities, for example across a tangential velocity jump:

```julia
model = TwoVelocityModel(
    pressure_projection=CMDGFMProjection(),
)
flow = FlowSimulation(mesh, physics; velocity_model=model)
```

A shared initializer is copied to both phase fields. To initialize different
velocities, pass a `(liquid, gas)` tuple of callables or `FaceVelocity`
objects. The tuple never selects the velocity model implicitly.

The projection decides the pressure and force discretisation.
`CMDGFMProjection()` (the default) is the thesis'
conservative multidimensional ghost-fluid projection with a linear jump
inference (issue #171); `CMDGFMProjection(jump_inference=ConstantJumpInference())`
restores the thesis' one-donor rows.
`TwoVelocityModel(pressure_projection=MimeticProjection())` selects the
mimetic projection: the kinetic-energy-orthogonal projection in a
non-diagonal metric built, per cut cell and phase, on the Gram tensor of the
wetted face parts (the shared face apertures and their midpoints; no phase
polygon is needed). Surface tension goes through the same gradient map as a
per-phase force: each phase has its own capillary potential, so a drop of
constant curvature is exactly at rest and a varying curvature drives the
liquid, not a thin gas layer next to it. Gravity is the uniform acceleration
of both phases (with the Gram-moment correction in cut cells at a wall), and the viscous step is an implicit midpoint in the same
metric, stable for every time step (the common increment of both phases away
from the interface). It
takes no options and works with either surface-tension formulation; it
builds its own pressure
solver, so non-default `pressure_*` solver settings of the system throw
`ArgumentError`. It runs on uniform and adaptive (2:1 graded) meshes of
square cells, cut cells at the domain walls (contact lines included) and at
embedded solids among them, and throws for non-square cells. A cut cell whose Gram tensor admits no consistent block gets
a least-squares fallback and is counted in
`MimeticProjectionStats.defective_cells`; the run summary prints the totals of
a `simulate!` call. Each projection solves a conjugate-gradient system with a
sparse factorization of the cut-cell block, so it is more expensive than the
CMDGFM.
See the technical reference, section
[Mimetic cut-cell projection](assets/techref/TwoPhaseAMR-techref.pdf#nameddest=sec:projection:mimetic).

With CMDGFM the viscous step diffuses the phase-mass weighted mixture
velocity and gives both phases the same increment. This leaves their
difference untouched.
`TwoVelocityModel(interphase_drag=InterphaseDrag())`, the default for
CMDGFM and native Mimetic, adds a Navier-slip shear between the phases across the
interface: on every face whose staggered volume holds both phases the jump
`j` decays as `dj/dt = -lambda j / (1 + Re_j)`, solved exactly at fixed
mixture momentum, with `lambda = W (1/m_liquid + 1/m_gas)`, the no-slip
conductance `W` the interface viscosity times the PLIC interface length in
the face's control volume over the distance of the two phase centroids, and
`Re_j = |j| h / nu` the cell Reynolds number of the jump. A slowly slipping
layer (`Re_j << 1`, a resolved shear layer) is removed, while a vortex sheet
with `Re_j >> 1`, by which the two-velocity model represents an unresolved
shear layer, is kept. Without viscosity, at rest or for equal phase velocities
the drag does nothing. By default only the share of each face component
tangential to the interface is coupled; `InterphaseDrag(component=:full)`
couples the whole component, and `interphase_drag=nothing` keeps free slip
between the phases.
See [Interphase drag](assets/techref/TwoPhaseAMR-techref.pdf#nameddest=eq:viscosity:drag).

### Experimental aperture methods

`TwoVelocityModel(pressure_projection=FluxMimeticProjection())` uses
positive face aperture to decide which phase velocities exist. Unlike
native Mimetic, momentum transport and projection share the non-diagonal
inertia. The implicit-midpoint stress step includes paired interphase
traction. The geometric VOF update still transports the centred fractions.
Use square Float64 cells and stationary impermeable walls. Flux MM supports
2:1 refinement and fixed embedded solids. `GeometricMimeticProjection()`
is a comparison method for fixed uniform grids without solids.

`FluxMimeticProjection(fitted_residual=:geometric)` retains the same
wet-length weighting when a cell switches to a normal fit. This option
applies on the usual Flux MM meshes, including AMR and embedded solids.
It can remove spurious impulses at nearly dry faces, but it can also
increase gas-speed peaks at impact. The default is `:normal`.

Independently, for a single layer in a fixed, uniform channel, select
[`LayerShear`](@ref) **instead of** the mixture shear and drag:

```julia
model = TwoVelocityModel(
    pressure_projection=FluxMimeticProjection(fitted_residual=:geometric),
    interphase_drag=LayerShear(),
)
flow = FlowSimulation(mesh, physics; velocity_model=model, boundary=FreeSlip())
```

The layer must be periodic along one coordinate, have pure fluid at each
wall, and cross each column only once, with at most two adjacent mixed
cells. The [shear stress](assets/techref/TwoPhaseAMR-techref.pdf#nameddest=sec:viscosity:layer-shear)
couples wet phase means through their distances from a common interface.
`LayerShear(momentum_correction=true)` also corrects the
[along-layer momentum flux](assets/techref/TwoPhaseAMR-techref.pdf#nameddest=sec:momentum:flux-mm).
This can improve thin-layer growth but can give a large phase error on
thicker layers. It does not change the geometric volume flux. Neither
layer option is intended for overturning waves, wall contact, solids or AMR.

The default `InterfaceField` curvature is the same in all models. Use
`curvature_method=:integrated_arc` to test an alternative estimate without
changing the velocity model. See [Two-velocity verification](two-velocity-verification.md)
for support restrictions, work identities and comparison cases.

### Which projection?

| Flow | Recommended | Why |
| --- | --- | --- |
| capillary-dominated and moderate flows: drops at rest, sessile drops, capillary waves, interfacial instabilities at moderate speeds | `MimeticProjection()` | energy-neutral in its metric; the capillary force pays the surface energy and the contact line along domain walls the wall energy |
| violent flows: impacts, splashes, thin films | `CMDGFMProjection()` (default) | bounds the light-phase values next to the interface independently of the density ratio |

The mimetic projection's limitation is measured on a drop impact at density
ratio 1000 (a drop of radius 0.08 at speed 2 onto a pool, `n = 32` and 64):
the median largest velocity is 50 and 111, against 4.2 and 4.9 with the
CMDGFM (3.5 and 5.0 with `jump_inference = ConstantJumpInference()`), and
grows under refinement. It is structural: in an energy-neutral
projection with homogeneous constraints, controlling the near-empty
light-phase values and keeping the tangential slip between the phases
conflict. The CMDGFM obtains both only through parts that are not
energy-neutral: its unresolved mixed faces keep the predictor's velocity jump,
and its jump rows infer the jump from neighbouring faces with an update that
is not their adjoint, so it conserves momentum but not kinetic energy. See
the technical reference, section
[Scope and limitations](assets/techref/TwoPhaseAMR-techref.pdf#nameddest=sec:projection:mimetic-scope).

## Option matrix

| Decision | Choices | Default | Applies to |
| --- | --- | --- | --- |
| velocity formulation | `OneVelocityModel()`, `TwoVelocityModel(...)` | one velocity | two-phase flow |
| surface-tension force | `CGFM()`, `CSF()` | CGFM | either two-phase velocity model |
| curvature estimate | `:lhf`, `:integrated_arc` | `:lhf` | either two-phase velocity model |
| pressure projection | `CMDGFMProjection()`, `MimeticProjection()`, `FluxMimeticProjection()`, `GeometricMimeticProjection()` | CMDGFM | two velocity only |
| viscous coupling | `InterphaseDrag()`, `InterphaseDrag(component=:full)`, `nothing`, `LayerShear()` | `InterphaseDrag()` | two velocities; `LayerShear` only with Flux MM |

Surface tension is configured by [`SurfaceTension`](@ref), while the
projection is a field of [`TwoVelocityModel`](@ref). This ownership makes
invalid combinations visible at construction time. See
[Two-phase flow](two-phase-flow.md) and
[Pressure gradient](pressure-gradient.md) for the numerical definitions.
