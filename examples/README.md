# Examples gallery

These standalone examples each define `run_example` and run headlessly by
default, numbered from the single-phase cases through the two-phase ones.
The tables on each page describe physical parameters, algorithms,
validation and cost. The disc wave integrates the linear wave equation
with the cut-cell viscous operator as its Laplacian. The manufactured
Poisson projection is case T7 of the two-velocity verification suite
(`benchmark/two_velocity`).

| # | Example | Physics | Default model | Default cost |
| --- | --- | --- | --- | --- |
| 01 | [Taylor–Green vortex](01_taylor_green/) | Periodic vortex decay | Single phase | Level 2, T=0.2; 9 steps, 0.14 s warm |
| 02 | [Lid-driven cavity](02_lid_driven_cavity/) | Moving-wall recirculation | Single phase | Level 1, T=15; 2206 automatic steps, 1.90 s warm |
| 03 | [Vortex reversal](03_vortex_reverse/) | Geometric VOF and passive scalar transport | Prescribed velocity | Level 6, T=8; unmeasured |
| 04 | [Decaying turbulence](04_decaying_turbulence/) | Random vortices and adaptive refinement | Single phase | Level 4, T=10; 7690 steps, 95.04 s |
| 05 | [Disc wave](05_disc_wave/) | Staggered wave equation on a cut-cell disc | Staggered wave field | 128×128, one period in 128 steps |
| 06 | [Cylinder flow](06_cylinder_flow/) | Cut-cell wake and drag | Single phase | Level 3, T=40; unmeasured (gallery level 4, T=50: 22673 steps, 1171 s) |
| 07 | [Capillary wave](07_capillary_wave/) | Viscous wave damping | One velocity | Level 4, one period; 74.90 s, two velocities 111.89 s |
| 08 | [Sessile droplet](08_sessile_droplet/) | Contact-angle relaxation | One velocity | Level 3, eight capillary times; 40.09 s |
| 09 | [Sloped sessile droplet](09_sloped_sessile_droplet/) | Embedded inclined wall | One velocity | Level 2, four capillary times; unmeasured at this size (level-3 gallery run 93.79 s) |
| 10 | [Forced sloshing](10_sloshing/) | Shaken tank, baffle as an exact polygon | One velocity | Level 2, T=10; 975 steps, 49.8 s |
| 11 | [Rising bubble](11_rising_bubble/) | Hysing et al. benchmark, cases 1 and 2 | One velocity | Level 4, T=3; case 1 114.59 s, case 2 70.22 s, after level-3 runs in the same process |
| 12 | [Rayleigh–Taylor instability](12_rayleigh_taylor/) | Single-mode growth and multimode mixing with a dye | One velocity | Level 5 multimode, T=4; 1363 steps, 1676.9 s |
| 13 | [Interfacial instability](13_interfacial_instability/) | Kelvin–Helmholtz and Rayleigh–Taylor growth | Two velocity | Level 4, until doubled amplitude; 70.39 s, one velocity 25.18 s |
| 14 | [Rotating droplet](14_rotating_droplet/) | Circular Kelvin–Helmholtz and centrifugal instability | Two velocity, no drag | 16 cells per radius, T=0.65; 39 steps |
| 15 | [Taylor–Culick retraction](15_taylor_culick/) | Capillary retraction of a planar sheet | Two velocity | Level 3, T=12; 851 steps, 71.9 s |
| 16 | [Stokes wave](16_stokes3_wave/) | Nonlinear free-surface wave | One velocity | Level 5, one period; unmeasured |
| 17 | [Large gas-pocket impact](17_lgpi/) | Gravity wave over bathymetry | Two velocity | Level 4, 1.2 gravity periods; unmeasured (gallery level-3 setup and simulation 2710.5 s) |

Warm timings are second calls in one process; first-call compilation is
additional. See each page for docs-size runs and validation details.

Unless noted on an example's page, gallery measurements were taken with Julia 1.12.7 on an AMD Ryzen 9
5950X, using one Julia thread and one BLAS thread. Setup/simulation timings
exclude package loading and may include just-in-time compilation; individual
pages identify the settings and whether a measurement is warm or shared.

## Running

From the repository root, first prepare the environment with
`julia --project=examples -e 'using Pkg; Pkg.instantiate()'`. The example
environment resolves TwoPhaseAMR and TwoPhaseAMRStudio from this checkout.
From inside `examples/`, use `--project=.` and omit the `examples/` prefix in
the paths below. Include an example for headless use:

```julia
include("examples/07_capillary_wave/capillary_wave.jl")
run = run_example(max_level=1, final_time=0.01)
```

To run an example directly, for example,
`julia --project=examples examples/07_capillary_wave/capillary_wave.jl`.
Most flow examples return `(; flow, result, recorder, app)`; keyframes are
available via `snapshot_store(run.recorder)`. Vortex reversal returns its
interface, prescribed velocity, result, recorder and app. The disc wave returns
its geometry, operator, fields, energy history, recorder and app;
`disc_wave_analysis.jl` measures them against the exact solution. For most
cases, a low `max_level` and short `final_time` make a quick initial run.

## Studio

Examples 01–17 can opt into live browser viewing from the command line:

```sh
julia -t 2,1 --project=examples examples/07_capillary_wave/capillary_wave.jl --studio
```

The last thread is an interactive thread, recommended for a responsive server
during a solve (especially on Julia 1.11). The command keeps the server open
after the solve; press Ctrl+C to stop it. Without `--studio` the script runs
headlessly and does not load Studio.

From a Julia session using the examples environment, pass Studio's constructor
to start the server before stepping:

```julia
using TwoPhaseAMRStudio
include("examples/07_capillary_wave/capillary_wave.jl")
run = run_example(max_level=1, final_time=0.01, start_studio=studio)
# The browser can inspect the completed run until the server is closed.
close(run.app)
```

To avoid launching a browser, use
`start_studio = recorder -> studio(recorder; open=:none)` and open the printed
URL. Treat that tokenized URL as a credential. Interactive runs record
wall-clock-throttled previews by default; `recorder_options` overrides Recorder
settings, e.g. `(; preview=EveryStep())`. Headless runs default to keyframes
only.

## Reproducing figures

With CairoMakie installed in the examples environment, regenerate the static
assets:

```sh
julia --project=examples examples/make_all_figures.jl
julia --project=examples examples/make_all_figures.jl --only 07,13
```

The default `--size docs` uses the smaller documented configurations and
enforces the 150 kB PNG / 2 MB GIF limits. Use `--size default` for the
example defaults; rerun at docs size before committing those assets. Generated
assets are committed so a documentation build need not rerun the simulations.
