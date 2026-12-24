# 17 – Large gas-pocket impact

A steep liquid front evolves over an embedded elliptical bathymetry in a scaled two-phase impact benchmark.

![Slowed-down zoom on the gas-pocket entrapment and the wall jet](assets/impact_hero.gif)

*A level-4 zoom of the wall impact and jet, showing the full height `0 ≤ y ≤ 0.6` and `0 ≤ x ≤ 0.5` over `t = 0.42–0.62`. Pale blue marks liquid beneath translucent vorticity; the PLIC interface, bathymetry and AMR blocks are also shown. At 101 frames and 10 fps the window plays approximately 4.8 times slower than the [full-length animation](#results).*

## At a glance

| | |
| --- | --- |
| **Physics** | Liquid/gas densities `(1000, 1)`, dynamic viscosities `(10⁻³, 1.75×10⁻⁵)`, surface tension `0.073` and gravity `(0, -9.81)`. At `scale=20` the nonperiodic domain is `1 × 0.6`, with free-slip outer boundaries and an embedded elliptical solid. |
| **Algorithms** | Two velocities by default (`TwoVelocityModel()`), with frozen-interface WY transport and `CMDGFMProjection()` (a block-preconditioned BiCGSTAB solve); WY geometric VOF, `:lhf` PLIC with WY fallback, CGFM surface tension, monotonized-central (`MonotonizedCentral()`) momentum advection, implicit-midpoint viscosity, and CG/tree-geometric multigrid for diffusion. The interface indicator targets `min(1,max_level)` and the liquid-velocity vorticity indicator refines up to `max_level` at `0.25` and coarsens below `0.25/3`. Both use `ymin=refinement_ymin`; AMR is checked every 5 steps with coarsen delay 10. |
| **Worth varying** | `scale=20` by default; changing it rescales the prescribed domain and initial geometry while leaving the listed physical coefficients fixed. `max_level=4` changes the vorticity-refinement ceiling and `fixed_level=min(1,max_level)` the interface band; `criteria` replaces both criteria by those returned from `criteria(; interface, velocity, physics, ymin, fixed_level, max_level)`, for example a `CurvatureRefinementIndicator` together with an `InstabilityRefinementIndicator`. `final_time=nothing` selects `1.2` gravity periods. `refinement_ymin` overrides the default solid-adjacent exclusion height; `velocity_model=OneVelocityModel()` selects a shared velocity. For staggered transport, `numerics=NavierStokesOptions(advection=AdvectionOptions(scheme=LaxWendroff()))` selects Lax–Wendroff, which can leave dispersive noise in the vorticity. With `velocity_model=TwoVelocityModel(FluxMimeticProjection())`, omit the staggered scheme: Flux MM uses its own centred Reynolds transport. |
| **Validation status** | In the documented level-3 run, liquid volume changes by `−7.02372×10⁻¹⁰` from about `0.182426` over the full simulation. There are 1071 cumulative unresolved-curvature face events, and the finest blocks touching the solid are at level 1 at the final time; the later fragmented interface is not resolved well enough to validate entrainment. No experimental impact or interface-position error is claimed. |
| **Cost** | The level-3 run to `T≈0.961327` used 5098 steps, 758 mesh updates and 9792 final cells; setup and simulation took 2710.5 s. The separate level-4 hero to `t = 0.62` used 6551 steps, 877 mesh updates and 9792 final cells in 1734.0 s including setup. Timings are for one thread, exclude package loading and include first-call compilation. |

Gallery timings: Julia 1.12.7, one Julia thread and one BLAS thread, AMD Ryzen 9 5950X.

## Setup

The liquid initially lies below the tanh-shaped profile, while the negative side of the ellipse is solid. At the default scale,

```math
\eta(x)=0.38+0.18\tanh\!\bigl(8.8(x-0.775)\bigr),\qquad
\phi_s(x,y)=\sqrt{(x/0.9)^2+(y/0.14)^2}-1.
```

The ellipse reaches its highest point at `y=2.8/scale=0.14`. Adding two
level-zero cell heights (`2 × 0.025`) gives `0.19`; with a base-block height
of `0.1`, the next block boundary is at `0.2`, and half a coarse cell above it
gives `refinement_ymin=0.2125`.
The geometry indicator is omitted because it would refine the solid boundary.
Blocks below this threshold request coarsening, but 2:1 grading can still
refine solid-adjacent blocks by one level next to refined blocks.

The initial velocity is zero. For wavelength `λ=1`, the script uses the gravity-wave timescale

```math
t_g=\sqrt{\frac{\rho_l+\rho_g}{\rho_l-\rho_g}\frac{2\pi\lambda}{g}},
\qquad T=1.2t_g.
```

The fluids and gravity are unchanged when the geometry is rescaled. With a
gravity-based velocity scale, the smaller default geometry has lower Reynolds
and Weber numbers than a larger one.

See the [method reference](../../docs/src/method.md) for embedded cut cells, two-phase transport, forcing and adaptive refinement.

The vorticity plots show the intrinsic value of the majority phase in each
cell, with the reconstructed interface drawn on top. The vorticity refinement
indicator uses the liquid velocity, not the gas velocity.

To isolate viscosity, compare `dynamic_viscosity=(0.,0.)` with the default
viscosities and `velocity_model=TwoVelocityModel(interphase_drag=nothing)`.
The latter removes only the interphase traction. To compare the fronts
on identical mesh histories, use the [two-velocity benchmark](../../docs/src/two-velocity-verification.md).

## Run

From the repository root, a short headless run is:

```julia
include("examples/17_lgpi/lgpi.jl")
run = run_example(max_level=1, final_time=0.1)
print_simulation_summary(run.flow, run.result)
```

The first command runs a full level-3 calculation for the three-panel figure
and full-length animation, then a separate level-4 calculation to `t = 0.62`
for the hero. The second runs the level-4 default without exporting figures.
The results are subject to the validation caveat above:

```sh
julia --project=examples -t 1 examples/17_lgpi/make_figures.jl
julia --project=examples -t 1 examples/17_lgpi/lgpi.jl
```

Append `--studio` to the example command to follow the run in a browser;
press Ctrl+C to close Studio after the run. `run_example` also accepts
`start_studio = studio` and `recorder_options` from Julia and returns the
Studio app in `(; flow, result, recorder, app)`.

The figure generator runs both simulations. `final_time` changes the full-run
end time and `display_time` limits its exported frames; the separate hero run
always continues to the end of its window:

```julia
include("examples/17_lgpi/make_figures.jl")
make_figures(display_time=0.9)
```

By default the figures show all recorded frames.

## Results

![Interface, bathymetry and vorticity at three times](assets/hero.png)

The three-panel figure displays two-velocity vorticity, the PLIC interface, AMR blocks
and filled bathymetry at three times (start, mid-run, end) from the level-3 run.

![Vorticity and gas-pocket evolution](assets/impact.gif)

The full-length animation shows the same run with block outlines and a
synchronized kinetic-energy cursor; the energy plot includes the full
simulation history. The GIF has 80 output frames sampled at 8 fps from the
stored keyframes of the whole run: 81 equally spaced requests (spacing
`T/80`) plus 101 requests in the zoomed window. Each output time selects the
nearest stored candidate, so frames may be held or skipped. The first solver
step (`Δt≈0.020`) spans two equally spaced requests.
Vorticity uses 31 colour levels over a symmetric range of ±398.467, the
99.9th percentile of rasterized magnitudes in the stored frames. Larger values
saturate: the sampled peak is 4853.604 near `(x,y)=(0.01375,0.59875)` at
`t≈0.52798`. The final displayed frame is at `t≈0.9613`. The committed GIF
is frame-optimized after export with `convert impact.gif -layers Optimize
impact.gif` (ImageMagick; 2,274,303 → 790,864 bytes).

The README hero uses a separate level-4 simulation to `t = 0.62`, zoomed to
`0 ≤ x ≤ 0.5` and the full domain height `0 ≤ y ≤ 0.6`. Liquid volume fraction
is shown in pale blue beneath translucent vorticity; gas is white. PLIC,
bathymetry and AMR blocks are overlaid. The recorder requests 101 uniformly
spaced times over `t = 0.42–0.62`, and the 101 output frames select the nearest
stored states. At 10 fps, about 0.20 of simulation time plays over 10 seconds,
approximately 4.8 times slower than the full-length level-3 animation.
The 620 × 740 GIF uses a vorticity range of `±894.41`, the 99.9th percentile
in the zoom window. All level-4 pressure projections converged, and the
liquid-volume change was `−4.07×10⁻¹⁰`.

The later fragmented interface and its wall interaction are under-resolved at
this level; the full animation is shown for context, not as validated
entrainment.

## Variations

```julia
run_example(max_level=1, final_time=0.1)           # inexpensive short evolution
run_example(max_level=2, final_time=0.3)           # shorter level-2 evolution
run_example(scale=10, max_level=1, final_time=0.1) # rescale initial geometry
run_example(max_level=1, final_time=0.1, velocity_model=OneVelocityModel()) # shared velocity
```

## Files

- [lgpi.jl](lgpi.jl): benchmark geometry and simulation.
- [make_figures.jl](make_figures.jl): three snapshots, the full-length
  animation and the zoomed hero animation.
- `assets/`: generated PNG and GIF files.
