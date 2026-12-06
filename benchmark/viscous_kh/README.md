# Viscous Kelvin–Helmholtz instability: one- vs two-velocity model

A viscous shear layer between two fluids, thin (δ ≪ h, unresolved) to thick
(δ ≫ h, resolved) compared with the mesh, against an independent linear reference
(two-fluid Orr–Sommerfeld initial-value problem). It measures how the
two-velocity model (CMDGFM projection, with and without `InterphaseDrag`) and the
one-velocity model represent a poorly resolved viscous shear layer, how both
converge once it is resolved, and how much the result depends on where the
interface lies between grid lines. Results, the effect of the interphase drag
with CMDGFM and the grid-position study are in [REPORT.md](REPORT.md).

## Running

From the repository root, with the benchmark environment of `benchmark/README.md`:

```sh
julia --project=benchmark -t 12 benchmark/viscous_kh/run.jl --verify --reference-checks --analyze
julia --project=benchmark -t 12 benchmark/viscous_kh/run.jl
julia --project=benchmark -t 12 benchmark/viscous_kh/run.jl --resolutions=128 --skip-existing
julia --project=benchmark -t 12 benchmark/viscous_kh/run.jl --cases=r1_thin,r10_thin --resolutions=256 --skip-existing
julia --project=benchmark -t 12 benchmark/viscous_kh/run.jl --cases=r10_thin --methods=one,drag --resolutions=512 --offsets=0,0.5 --skip-existing
julia --project=benchmark benchmark/viscous_kh/run.jl --resolutions=16,32,64,128,256,512 --analyze
```

The first line runs only the checks of the reference (`--analyze`: no
simulations), the second is the default run; the next three add the ladder of
REPORT.md (λ/h = 128 for every case, 256 for the thin cases, 512 for `r10_thin`
on the grid line and mid-cell with `one` and `drag`), and the last one rewrites
the tables of all of them.

| option | meaning |
|---|---|
| `--cases=a,b` | `r1_thin`, `r10_thin`, `r1_thick`, `r10_thick` (default all) |
| `--methods=a,b` | `one` (`OneVelocityModel()`), `nodrag` (`TwoVelocityModel(CMDGFMProjection(), nothing)`), `drag` (`TwoVelocityModel()`, the default two-velocity model: CMDGFM with `InterphaseDrag()`); default all |
| `--resolutions=16,32` | interface resolutions λ/h (default 16, 32, 64) |
| `--offsets=0,0.5` | grid-position offsets s: the interface lies s cells above a grid line (default 0, 0.25, 0.5) |
| `--output=DIR` | default `benchmark/viscous_kh/output` (not committed) |
| `--skip-existing` | keep runs whose output exists |
| `--analyze` | no simulations: only the checks requested and the tables from existing runs |
| `--verify` | verify the Orr–Sommerfeld solver against published values (`verify_reference.txt`, ≈ 20 s), then run the requested simulations |
| `--reference-checks` | recompute the references with their discretisation checks (`reference_checks.txt`, ≈ 15 min) |

Every run writes `<output>/runs/<case>_<method>_n<λ/h>[_s<offset>].csv` (no suffix
for the interface on the grid line; header: offset, cells, steps, wall time,
threads, velocity and fraction bounds; time series of η̂) and `_profile.csv`
(x-averaged tangential velocity per phase at the final time). The tables are
`<output>/results.md` and `<output>/results.toml` (keys
`<case>/n<λ/h>/s<offset>/<method>/<metric>` per run and
`<case>/n<λ/h>/<method>/<metric>/{mean,worst,spread,count}` over the offsets). The
references are cached in `<output>/reference/<case>.csv`. Cost with 12 threads
(measured on a shared machine): the default run about 5 minutes, including
compilation, the references and `--verify`; λ/h = 128, 36 runs, about
20 minutes; λ/h = 256 for the thin cases, 18 runs, about 50 minutes; λ/h = 512
for r10_thin 15–26 minutes per run.

Laboratory scripts of REPORT.md (`lab/`): `projection_undo.jl` (single CMDGFM
projections of a predictor with and without a synthetic drag), `kh_drag_probe.jl`
(the same comparison in every step of the KH runs), `drag_effect.jl` (the
difference between the runs with and without drag, from the stored runs) and
`no_surface_tension.jl` (a case with and without surface tension at the three
grid positions).

## Governing equations

Two immiscible incompressible fluids, liquid (ℓ, below) and gas (g, above), with
constant densities ρ_π and dynamic viscosities μ_π (ν_π = μ_π/ρ_π), separated by
an interface Γ(t) with surface tension σ and no gravity:

$$
\rho_\pi(\partial_t\mathbf u+\mathbf u\cdot\nabla\mathbf u)=-\nabla p+\nabla\cdot(2\mu_\pi\mathbf D(\mathbf u)),\qquad
\nabla\cdot\mathbf u=0\quad\text{in phase }\pi,
$$

$$
[\![\mathbf u]\!]=0,\qquad [\![-p\,\mathbf I+2\mu\mathbf D(\mathbf u)]\!]\,\mathbf n=\sigma\kappa\,\mathbf n\quad\text{on }\Gamma .
$$

* **One-velocity model** (`OneVelocityModel()`): one face velocity, mixture
  density and viscosity, Poisson projection; an unresolved shear layer is smeared
  over at least one cell.
* **Two-velocity model** (`TwoVelocityModel()`): one velocity per phase on the
  faces where the phase is present, phase momentum transport, the CMDGFM
  projection (continuity of the normal velocity only, so a tangential jump — a
  vortex sheet — represents an unresolved shear layer), the mass-weighted mixture
  viscous step with a common increment, and after it the interphase drag (Navier
  slip of the jump on mixed faces, `InterphaseDrag`, techref `eq:viscosity:drag`).

## Reference

Domain (0, λ) × (−H, H), λ = 1 (k = 2π), H = λ/2, periodic in x, free-slip walls.
Base state: a flat interface y = 0 with the diffusing composite error-function
layer (Yecko et al. 2002, Boeck & Zaleski 2005, Bagué et al. 2010)

$$
U_\pi(y,t)=U^\infty_\pi\operatorname{erf}\big(y/\delta_\pi(t)\big),\quad
\delta_\pi^2=\delta_{\pi,0}^2+4\nu_\pi t,\quad
\delta_{\ell,0}/\delta_{g,0}=\sqrt{\nu_\ell/\nu_g},\quad
\sqrt{\rho_\ell\mu_\ell}\,U^\infty_\ell=\sqrt{\rho_g\mu_g}\,U^\infty_g,
$$

U∞_ℓ + U∞_g = ΔU = 1 (liquid in −x, gas in +x), an exact solution of the two-fluid
diffusion problem (velocity and stress continuous at y = 0). Surface tension from
the vortex-sheet Weber number We = ρ_ℓρ_gΔU²/(kσ(ρ_ℓ+ρ_g)) = 2.

A perturbation ψ = φ_π(y,t)e^{ikx} and η = η̂(t)e^{ikx} satisfy in each layer
∂_t(D²−k²)φ = −ikU(D²−k²)φ + ikU''φ + ν(D²−k²)²φ with interface conditions
linearised at y = 0 (Boomkamp et al. 1997): continuity of φ, of Dφ + U'η̂ and of
μ(D²φ + k²φ + U''η̂), the normal-stress balance, the kinematic condition
∂_tη̂ = −ikφ(0), and free-slip walls. Each layer is a Chebyshev–Gauss–Lobatto
collocation grid (optionally stretched towards the interface); the descriptor
system M Ẋ = A(t)X is solved by QZ (eigenproblem) or integrated with three-stage
Radau IIA (`os_reference.jl`). The base layer thickens by up to 2.5× during the
runs, so the reference is the **linear initial-value problem**: the t = 0
eigenmode evolved with the diffusing base flow; the simulation starts from the
same eigenmode, so η̂(t) is compared directly at every time.

Verification (`--verify`; published values from Orszag 1971 and Bagué et al.
2010, Table II):

| check | published | this solver |
|---|---|---|
| plane Poiseuille Re = 10⁴, α = 1, two identical layers, c | 0.23752649 + 0.00373967i | 0.23752649 + 0.00373967i |
| Bagué et al. case A / B, α c_i | 0.1087018 / 0.0937734 | 0.1087019 / 0.0937737 |
| case C / D (ρ ratio 10), α c_i | 0.200692 / 0.188538 | 0.20055–0.20065 / 0.18826–0.18850 (N ≥ 100, collocation round-off as reported by Bagué et al.) |
| capillary wave / Rayleigh–Taylor (Lamb), ν = 10⁻⁶ | 1.49886 / 2.21291i | 1.49770 − 0.00071i / 2.21137i (viscous damping) |

Reference checks (`--reference-checks`): time step (dt/2) ≤ 9·10⁻⁸, collocation
(N + 20) ≤ 4.3·10⁻⁶ (thick), 3.5·10⁻⁵ (r1_thin), 3.8·10⁻⁴ (r10_thin), frozen-base
Radau check ≤ 8.8·10⁻⁵.

## Cases and measures

| case | ρ_ℓ/ρ_g | ν_g/ν_ℓ | δ_{ℓ,0} | δ_{g,0} | Re = ΔU δ_{g,0}/ν_g | T | δ(T)/δ_0 | λ/h at δ_{ℓ,0} = h | reference growth |
|---|---|---|---|---|---|---|---|---|---|
| `r1_thin` | 1 | 1 | λ/128 | λ/128 | 1000 | 1.5 | 1.33 | 128 | 1.750 |
| `r10_thin` | 10 | 4 | λ/256 | λ/128 | 1000 | 2.5 | 1.51 | 256 | 1.036 |
| `r1_thick` | 1 | 1 | λ/32 | λ/32 | 100 | 3 | 2.20 | 32 | 0.312 |
| `r10_thick` | 10 | 4 | λ/64 | λ/32 | 100 | 4 | 2.47 | 64 | 0.337 |

The layer of each phase diffuses as δ_π(t)² = δ_{π,0}² + 4ν_π t; since
δ_{ℓ,0}/δ_{g,0} = √(ν_ℓ/ν_g), both phases grow by the same factor δ(T)/δ_0 over a
run. Every table of `results.md` lists δ0_l/h and δ0_g/h next to λ/h, and its case
headings give δ(T)/δ0.

Initial amplitude |η̂(0)| = 2·10⁻⁴λ, interface y = |η̂(0)| cos kx (exact VOF
initialisation), the eigenmode velocity added to the base flow; staggered
velocities are averages of the exact field over the face's control volume (the
one-velocity model the mass-weighted mixture average, the two-velocity model the
phase averages). Meshes: static graded quadtree, h = λ/n uniform within
|y| ≤ λ/32 (thin) or λ/8 (thick), one level coarser per doubling of the distance,
base 16 × 16 cells; LaxWendroff momentum transport, the package's step
controller (dt ∝ h^{3/2}, capillary).

Grid position: the result should not depend on where the interface lies between
grid lines, so every rung runs an ensemble of offsets s (default 0, ¼, ½): the
mesh, refinement and walls included, is moved down by s·h, so the interface lies
s cells above a grid line (s = 0: on the grid line, where every mixed cell holds
a thin sliver of one phase; s = ½: mid-cell); every offset has the same cells.
The reference is the same for every offset; the walls, s·h ≤ λ/32 off ±H, change
the growth rate of the inviscid vortex sheet between them by at most 0.2 % (DR 10,
λ/h = 16, s = ½) and its phase speed by at most 8·10⁻⁴ ΔU (DR 1, λ/h = 16), both
∝ h (0.02 % and 9·10⁻⁵ ΔU at λ/h = 128).

* η̂(t): first Fourier coefficient of the interface height from the volume
  fractions every step (divided by sinc²(kh/2)).
* growth rate and phase speed: least-squares slopes of log|η̂| and of the
  unwrapped phase over t ∈ [T/3, T], the same fit for the reference; errors
  relative (growth) and absolute in units of ΔU (phase speed);
* η̂(T) error |η̂(T) − η̂_ref(T)|/|η̂_ref(T)| (amplitude and phase) and |η̂(T)|/|η̂_ref(T)|;
* the largest x-averaged phase-velocity jump ū_g − ū_ℓ on the rows carrying both
  phases at T, and the RMS error of the x-averaged tangential velocity over the
  refined band at T;
* cost: steps and wall-clock time.

The summary tables of `results.md` give, per case, λ/h and method, the mean, the
worst and the spread (largest minus smallest) of the growth-rate, η̂(T),
phase-speed and jump measures over the offsets, as tier 2 of
`benchmark/two_velocity` does for its Kelvin–Helmholtz grid ensemble; the per-case
tables list every offset.

## Files

`os_reference.jl` (Orr–Sommerfeld solver), `cases.jl` (cases, base flow, initial
mode), `reference.jl` (reference IVP, its checks, the solver verification),
`simulation.jl` (methods, mesh, initial velocity, observer, `run_case`),
`analysis.jl` (fits, errors, tables), `run.jl` (entry point), `lab/` (the
interphase-drag evidence of REPORT.md).

## References

* P. A. M. Boomkamp, B. J. Boersma, R. H. M. Miesen, G. V. Beijnon, J. Comput.
  Phys. 132 (1997) 191–200, doi:10.1006/jcph.1996.5571.
* A. Bagué, D. Fuster, S. Popinet, R. Scardovelli, S. Zaleski, Phys. Fluids 22
  (2010) 092104, doi:10.1063/1.3483206.
* P. Yecko, S. Zaleski, J.-M. Fullana, Phys. Fluids 14 (2002) 4115,
  doi:10.1063/1.1513987.
* T. Boeck, S. Zaleski, Phys. Fluids 17 (2005) 032106, doi:10.1063/1.1862234.
* S. A. Orszag, J. Fluid Mech. 50 (1971) 689–703, doi:10.1017/S0022112071002842.
* H. Lamb, Hydrodynamics, 6th ed. (1932), §§267–268.
* R. Remmerswaal, PhD thesis (two-velocity model, CMDGFM), ch. 7–8.
