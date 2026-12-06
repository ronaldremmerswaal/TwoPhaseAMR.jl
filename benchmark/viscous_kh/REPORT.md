# Viscous Kelvin–Helmholtz: one- and two-velocity models, the interphase drag and the grid position

Setup, equations, reference, cases and measures: [README.md](README.md). Every
number below comes from `run.jl` (tables in `output/results.md`) or from the
laboratory scripts in `lab/`, run on this branch (Julia 1.13.4, 12 threads).
Layer thicknesses are given in cells: δ0/h per phase at the start of a run (at
the end δ(T)² = δ0² + 4νT; both phases grow by the factor δ(T)/δ0 of the case
table in README.md, 1.33–2.47). Growth-rate and η̂(T) errors are relative,
phase-speed errors in units of ΔU, and s is the grid-position offset: the
interface lies s cells above a grid line.

## 0. Summary

* **Unresolved layers.** For the thin layers (δ0/h ≤ ½) the two-velocity model
  is far better than the one-velocity model: over the three grid positions its
  mean growth-rate error is 6–17 % against 66–134 %, its η̂(T) error 26–109 %
  against 82–288 % (λ/h = 16–64, §3).
* **The interphase drag does nothing with CMDGFM (claim (a), verified).**
  `InterphaseDrag()` acts after the mixture viscous step, before the projection.
  On the Kelvin–Helmholtz runs the end-of-step jump of every mixed x-face is set
  by its CMDGFM closure row from single-phase donor faces, so the drag's change
  of the jump is removed to round-off in every step, on and off the grid line,
  also for a drag 10³× stronger; the runs with and without drag take the same
  steps and their interface modes differ by at most 1.6·10⁻⁴ relative, by at
  most 10⁻⁶ on 47 of the 54 pairs (§4).
* **Neither model is independent of the grid position** where the layer is
  unresolved or marginal (δ0/h ≲ 2): the spread of the errors over s = 0, ¼, ½ is
  comparable to their mean (§5). The grid line, where every mixed cell holds a
  sliver of one phase, is not a typical position: it is the best for r1_thick
  and the worst for the two-velocity phase speed at density ratio ten. The
  non-convergence of r10_thin on the grid line is the grid line's: mid-cell, the
  two-velocity model at λ/h = 512 matches the reference (growth-rate error
  0.43 %, phase speed 3·10⁻⁵ ΔU, η̂(T) error 1.0 %), while on the grid line its
  growth-rate error is 4.7–71 % at λ/h = 16–256 without converging.
* **Open issues** (§6): a position-independent closure, the two-velocity failure
  mid-cell at δ0/h = 1 (r1_thin, λ/h = 128), the density-ratio-10 phase speed on
  the grid line and the capillary position dependence of the near-marginal thick
  cases.

## 1. Question and scope

The two-velocity model is meant to work for (i) resolved viscous flows, (ii)
inviscid vortex sheets and (iii) poorly resolved viscous shear layers, δ ≪ h,
which it represents by a tangential velocity jump. The viscous
Kelvin–Helmholtz cases measure (iii) and the transition to (i): four diffusing
error-function shear layers (density ratios 1 and 10, Re = 1000 and 100, from
δ0/h = 1/16 under refinement) against the linear Orr–Sommerfeld initial-value
reference of README.md. Compared:

* `1V` (method `one`): `OneVelocityModel()`;
* `2V no drag` (`nodrag`): `TwoVelocityModel(CMDGFMProjection(), nothing)`;
* `2V drag` (`drag`): the default `TwoVelocityModel()`, CMDGFM with its default
  `LinearJumpInference` and `InterphaseDrag()` after the mixture viscous step.

Besides the convergence, two questions: whether the interphase drag, conjectured
to be the missing link for (iii), acts with CMDGFM at all (claim (a): the
pressure correction essentially undoes it), and whether the result depends on
where the interface lies between grid lines.

## 2. Reference and its verification

`run.jl --verify` reproduces Orszag's (1971) plane Poiseuille eigenvalue
0.23752649 + 0.00373967i to all printed digits, Bagué et al.'s (2010) cases A
and B (α c_i 0.1087019 and 0.0937737 against 0.1087018 and 0.0937734), their
density-ratio-10 cases C and D within the collocation spread they report, and
Lamb's capillary and Rayleigh–Taylor limits with a small viscous damping
(README.md). `run.jl --reference-checks` recomputes every reference with half
the time step (largest relative change of η̂(t) 9.0·10⁻⁸), with 20 more
collocation points per layer (3.5·10⁻⁵ r1_thin, 3.8·10⁻⁴ r10_thin, ≤ 4.2·10⁻⁶
thick) and checks the Radau integration against the eigenvalue with the base
flow frozen (≤ 8.8·10⁻⁵). The largest of these, 3.8·10⁻⁴ in η̂(t) on r10_thin,
corresponds to errors of the order of 2·10⁻⁴ in its growth rate and
4·10⁻⁵ ΔU in its phase speed over the fit window, the level of the best
r10_thin run below (§5).

## 3. Results under refinement

The default run (`run.jl`: λ/h = 16, 32, 64, 108 runs, about 5 minutes) and the
ladder of README.md (λ/h = 128 for every case, 256 for the thin cases, 512 for
r10_thin on the grid line and mid-cell with 1V and `2V drag`), mean / worst /
spread over the offsets s = 0, ¼, ½ (`output/results.md`). The two-velocity
column is the default model, `2V drag`; `2V no drag` agrees with it to the
digits shown (λ/h ≤ 256, §4.4; not run at 512).

Growth-rate error:

| case | λ/h | δ0_l/h | δ0_g/h | 1V | 2V |
|---|---:|---:|---:|---|---|
| r1_thin | 16 | 0.125 | 0.125 | 1.00 / 1.06 / 0.12 | 0.096 / 0.16 / 0.12 |
| r1_thin | 32 | 0.25 | 0.25 | 1.34 / 2.53 / 1.84 | 0.14 / 0.18 / 0.099 |
| r1_thin | 64 | 0.5 | 0.5 | 0.66 / 0.72 / 0.14 | 0.062 / 0.12 / 0.11 |
| r1_thin | 128 | 1 | 1 | 0.27 / 0.39 / 0.28 | 0.23 / 0.65 / 0.65 |
| r1_thin | 256 | 2 | 2 | 0.074 / 0.097 / 0.064 | 0.061 / 0.084 / 0.045 |
| r10_thin | 16 | 0.0625 | 0.125 | 1.24 / 1.96 / 1.46 | 0.082 / 0.10 / 0.054 |
| r10_thin | 32 | 0.125 | 0.25 | 0.97 / 1.84 / 1.47 | 0.14 / 0.15 / 0.025 |
| r10_thin | 64 | 0.25 | 0.5 | 0.96 / 1.69 / 1.35 | 0.17 / 0.23 / 0.11 |
| r10_thin | 128 | 0.5 | 1 | 0.75 / 1.51 / 1.16 | 0.053 / 0.077 / 0.069 |
| r10_thin | 256 | 1 | 2 | 0.30 / 0.53 / 0.41 | 0.34 / 0.71 / 0.61 |
| r10_thin | 512 | 2 | 4 | 0.14 / 0.17 / 0.058 (s = 0, ½) | 0.0043 (s = ½) |
| r1_thick | 16 | 0.5 | 0.5 | 0.92 / 1.93 / 1.87 | 1.40 / 2.69 / 1.95 |
| r1_thick | 32 | 1 | 1 | 1.56 / 2.48 / 1.70 | 2.52 / 4.40 / 2.98 |
| r1_thick | 64 | 2 | 2 | 0.36 / 0.83 / 0.80 | 0.21 / 0.42 / 0.33 |
| r1_thick | 128 | 4 | 4 | 0.16 / 0.33 / 0.32 | 0.11 / 0.27 / 0.27 |
| r10_thick | 16 | 0.25 | 0.5 | 0.77 / 1.53 / 1.21 | 1.15 / 1.29 / 0.27 |
| r10_thick | 32 | 0.5 | 1 | 0.97 / 1.66 / 1.38 | 0.38 / 0.68 / 0.60 |
| r10_thick | 64 | 1 | 2 | 0.35 / 0.51 / 0.46 | 0.27 / 0.56 / 0.51 |
| r10_thick | 128 | 2 | 4 | 0.73 / 1.67 / 1.52 | 0.39 / 0.73 / 0.58 |

η̂(T) error:

| case | λ/h | δ0_l/h | δ0_g/h | 1V | 2V |
|---|---:|---:|---:|---|---|
| r1_thin | 16 | 0.125 | 0.125 | 0.99 / 1.13 / 0.30 | 0.26 / 0.43 / 0.38 |
| r1_thin | 32 | 0.25 | 0.25 | 0.94 / 1.14 / 0.46 | 0.40 / 0.55 / 0.34 |
| r1_thin | 64 | 0.5 | 0.5 | 0.82 / 0.98 / 0.36 | 0.34 / 0.78 / 0.72 |
| r1_thin | 128 | 1 | 1 | 0.33 / 0.53 / 0.52 | 0.52 / 0.76 / 0.66 |
| r1_thin | 256 | 2 | 2 | 0.13 / 0.19 / 0.18 | 0.13 / 0.18 / 0.11 |
| r10_thin | 16 | 0.0625 | 0.125 | 1.07 / 1.22 / 0.23 | 0.52 / 0.77 / 0.51 |
| r10_thin | 32 | 0.125 | 0.25 | 0.92 / 1.03 / 0.28 | 0.76 / 1.46 / 1.07 |
| r10_thin | 64 | 0.25 | 0.5 | 2.88 / 6.91 / 6.14 | 1.09 / 2.60 / 2.36 |
| r10_thin | 128 | 0.5 | 1 | 1.76 / 3.73 / 3.13 | 1.08 / 2.37 / 2.14 |
| r10_thin | 256 | 1 | 2 | 0.87 / 1.57 / 1.28 | 0.91 / 1.78 / 1.47 |
| r10_thin | 512 | 2 | 4 | 0.39 / 0.44 / 0.11 (s = 0, ½) | 0.010 (s = ½) |
| r1_thick | 16 | 0.5 | 0.5 | 1.09 / 1.51 / 0.95 | 4.05 / 7.29 / 5.10 |
| r1_thick | 32 | 1 | 1 | 0.98 / 1.24 / 0.55 | 0.63 / 0.91 / 0.49 |
| r1_thick | 64 | 2 | 2 | 0.46 / 0.71 / 0.48 | 0.20 / 0.23 / 0.054 |
| r1_thick | 128 | 4 | 4 | 0.17 / 0.35 / 0.29 | 0.12 / 0.25 / 0.20 |
| r10_thick | 16 | 0.25 | 0.5 | 2.82 / 5.89 / 5.19 | 3.87 / 4.49 / 1.32 |
| r10_thick | 32 | 0.5 | 1 | 5.35 / 13.0 / 11.8 | 1.70 / 3.13 / 2.64 |
| r10_thick | 64 | 1 | 2 | 1.96 / 4.00 / 3.12 | 1.45 / 2.80 / 2.64 |
| r10_thick | 128 | 2 | 4 | 0.38 / 0.66 / 0.45 | 0.65 / 1.30 / 1.07 |

Phase-speed error (ΔU):

| case | λ/h | δ0_l/h | δ0_g/h | 1V | 2V |
|---|---:|---:|---:|---|---|
| r1_thin | 16 | 0.125 | 0.125 | 0.31 / 0.66 / 0.66 | 0.0049 / 0.014 / 0.014 |
| r1_thin | 32 | 0.25 | 0.25 | 0.074 / 0.22 / 0.22 | 0.0016 / 0.0040 / 0.0040 |
| r1_thin | 64 | 0.5 | 0.5 | 0.042 / 0.12 / 0.12 | 0.013 / 0.038 / 0.038 |
| r1_thin | 128 | 1 | 1 | 0.010 / 0.029 / 0.029 | 0.019 / 0.057 / 0.057 |
| r1_thin | 256 | 2 | 2 | 0.011 / 0.034 / 0.034 | 0.0010 / 0.0030 / 0.0030 |
| r10_thin | 16 | 0.0625 | 0.125 | 0.14 / 0.23 / 0.17 | 0.013 / 0.021 / 0.018 |
| r10_thin | 32 | 0.125 | 0.25 | 0.15 / 0.32 / 0.30 | 0.025 / 0.070 / 0.069 |
| r10_thin | 64 | 0.25 | 0.5 | 0.054 / 0.078 / 0.070 | 0.044 / 0.12 / 0.12 |
| r10_thin | 128 | 0.5 | 1 | 0.037 / 0.056 / 0.051 | 0.046 / 0.11 / 0.11 |
| r10_thin | 256 | 1 | 2 | 0.033 / 0.064 / 0.050 | 0.081 / 0.22 / 0.22 |
| r10_thin | 512 | 2 | 4 | 0.013 / 0.016 / 0.0073 (s = 0, ½) | 3.2·10⁻⁵ (s = ½) |
| r1_thick | 16 | 0.5 | 0.5 | 0.10 / 0.12 / 0.044 | 0.16 / 0.19 / 0.048 |
| r1_thick | 32 | 1 | 1 | 0.11 / 0.14 / 0.070 | 0.035 / 0.061 / 0.049 |
| r1_thick | 64 | 2 | 2 | 0.050 / 0.080 / 0.045 | 0.018 / 0.025 / 0.010 |
| r1_thick | 128 | 4 | 4 | 0.016 / 0.031 / 0.023 | 0.010 / 0.018 / 0.012 |
| r10_thick | 16 | 0.25 | 0.5 | 0.064 / 0.091 / 0.050 | 0.16 / 0.30 / 0.23 |
| r10_thick | 32 | 0.5 | 1 | 0.081 / 0.10 / 0.041 | 0.14 / 0.33 / 0.31 |
| r10_thick | 64 | 1 | 2 | 0.076 / 0.14 / 0.10 | 0.051 / 0.13 / 0.11 |
| r10_thick | 128 | 2 | 4 | 0.0074 / 0.0087 / 0.0036 | 0.021 / 0.031 / 0.017 |

* **Thin layers (δ0/h ≤ ½).** The two-velocity model keeps the unresolved
  layer as a sheet (x-averaged phase-velocity jump at T 0.78–0.99 ΔU at
  λ/h = 16–64) and is far better than the one-velocity model, which smears it
  over a cell: mean growth-rate error 6–17 % against 66–134 %, η̂(T) 26–109 %
  against 82–288 %, phase speed 0.002–0.044 ΔU against 0.042–0.31 ΔU.
* **δ0/h = 1** (r1_thin at λ/h = 128, r10_thin at 256): neither model is ahead.
  The mean growth errors are 23 % and 34 % (2V) against 27 % and 30 % (1V), the
  worst cases 65 % and 71 % against 39 % and 53 %.
* **Resolved thin layers** (δ0/h ≥ 2): r1_thin at λ/h = 256 has mean growth
  errors of 6.1 % (2V) and 7.4 % (1V) and η̂(T) errors of 13 % for both. On
  r10_thin at λ/h = 512 the two-velocity model mid-cell has growth-rate and
  η̂(T) errors of 0.43 % and 1.0 %, the one-velocity model 12–17 % and 33–44 %
  (§5).
* **Thick layers.** Where the layer is marginal (δ0/h ≤ 1, λ/h ≤ 32 on r1_thick)
  both models have mean growth errors of 92–252 %. The two-velocity model is
  ahead in the mean growth rate on r1_thick from δ0/h = 2 (21 % and 11 % at
  λ/h = 64 and 128 against 36 % and 16 %) and on r10_thick from λ/h = 32 (27–39 %
  against 35–97 %), but on both thick cases the spread over the offsets is as
  large as the mean even at λ/h = 128 (§5).

## 4. Claim (a): the CMDGFM projection removes the interphase drag

### 4.1 Mechanism

On a face whose staggered volume holds both phases write the phase velocities as
the mass-weighted mixture ū_f and the jump j_f = u_f^g − u_f^ℓ (techref
`eq:projection:decomposition`). `InterphaseDrag()` changes j_f at fixed ū_f
after the mixture viscous step, before the projection (techref
`eq:viscosity:drag`). CMDGFM corrects ū_f by −Δt(Gp)_f on every face and the
jump by −Δt ξ_f on the faces with a jump unknown, F_J; its pressure rows are the
mixture divergence of the projected state, and its jump row on f ∈ F_J is
(techref `eq:projection:cmdgfm-jump-row`)

  N_f(u⁺) = j_f + β_f r_f Σ_h w_fh j_h + (β_f − 1)(u^g_{d_g} − u^ℓ_{d_ℓ}) = 0,

the discrete normal-jump condition: for |r_f| = |n_t/n_k| > 1 the weight
β_f = (1 − S_f)/(|r_f| − S_f) < 1 (techref `eq:projection:beta`) blends it with
a closure that sets the face's jump to the difference of the gas and liquid
velocities of two single-phase donor faces d_g, d_ℓ (on a uniform mesh the
face's collinear neighbours). Because ξ_f enters only through
j⁺_f = j*_f − Δt ξ_f, the unknowns (p, ξ) can be replaced by (p, j⁺|F_J): the
system then contains the predictor only through ū* on all faces and j* on the
faces without a jump unknown. **The projected state does not depend on the
predictor jump of any face with an absolute row**, so whatever the drag did to
those jumps at fixed mixture momentum is removed exactly, whatever its size.
Only two kinds of faces keep it: the increment rows of `LinearJumpInference`
(exactly tangential faces, whose row is imposed as N_f(u⁺) = N_f(u*)) and the
faces without a row.

On the nearly flat interface of the KH cases, on and off the grid line, every
mixed x-face — the faces that carry the tangential jump and on which the drag
acts — has |r_f| = |n_y/n_x| ≫ 1 (≈ 800 at the initial slope), β_f ≈ 10⁻³ and
therefore a closure row, j⁺_f ≈ u^g_{d_g} − u^ℓ_{d_ℓ}; the mixed y-faces have
normal rows and a tangential drag weight ≈ n_x² ≈ 0. Increment rows need an
exactly tangential normal: the crest and trough faces of the sheet of §4.2, no
face in the KH runs of §4.3.

### 4.2 Minimal reproduction (`lab/projection_undo.jl`)

Uniform 64², interface y = y0 + a cos 2πx, a vortex sheet (∓½) plus a smooth
perturbation; a synthetic drag reduces every mixed jump by 10 % at fixed mixture
momentum; both predictors are projected (CMDGFM, tolerance 10⁻¹²). "Kept" is
(j_B⁺ − j_A⁺)/(j_B* − j_A*): 1 if the projection keeps the drag's change, 0 if
it removes it.

| interface | ρ_ℓ/ρ_g | closure rows: kept, median / max | increment rows: kept | closure rows: jump energy of the drag / kept |
|---|---|---|---|---|
| KH-like, on the grid line (y0 = 0, a = 0.0128h) | 1 | 1·10⁻⁹ / 2·10⁻⁵ (64 faces) | 1.000 (2) | −1.1·10⁻⁵ / −2.6·10⁻¹¹ |
| KH-like, mid-cell (y0 = h/2, a = 0.0128h) | 1 | −3·10⁻¹¹ / 2·10⁻⁵ (62) | 1.000 (2) | −3.6·10⁻⁴ / −3.7·10⁻¹⁰ |
| tilted (a = 1.28h) | 1 | −5·10⁻⁸ / 2·10⁻³ (72) | 0.9995 (2) | −2.2·10⁻⁴ / −3.5·10⁻⁸ |
| flat, between grid lines (y0 = 0.3h, a = 0) | 1 | – | 1.000 (64) | – |
| KH-like, on the grid line | 10 | 2·10⁻⁴ / 3·10⁻³ (64) | 0.97–1.00 (2) | −5.8·10⁻⁶ / −5.5·10⁻⁹ |
| KH-like, mid-cell | 10 | 2·10⁻³ / 1.2·10⁻² (62) | 0.89–0.90 (2) | −6.5·10⁻⁵ / −2.3·10⁻⁷ |
| tilted | 10 | 2·10⁻³ / 1.5·10⁻² (72) | 0.87–0.94 (2) | −5.2·10⁻⁵ / −2.0·10⁻⁷ |
| flat, between grid lines | 10 | – | 1.000 (64) | – |

At density ratio ten the coupling of the jump to the mixture divergence moves
the pressure slightly, hence kept ≠ 0 at the 10⁻³ level. A flat interface
between grid lines has only exactly tangential (increment) rows and keeps the
whole drag.

### 4.3 Per step in the KH runs (`lab/kh_drag_probe.jl`)

In every step up to T/3 of a `2V drag` run the probe also projects the predictor
without the drag's change (its own workspace, the same pressure) and compares the
end-of-step states. `slip` is the package's Navier-slip law, `steady` the same
conductance without the slip factor 1/(1 + Re_j) (applied by the probe in place
of the package's update). With the `slip` law the probed run is the run without
the probe: r1_thin at λ/h = 32 to T takes the same 170 steps and gives
|η̂(T)| = 3.198250260916·10⁻³ (stored run: 3.198250260917·10⁻³).

| case | λ/h | δ0_l/h | δ0_g/h | s | law | jump energy changed by the drag (sum over steps) | change kept after the projection | kinetic energy kept |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| r1_thin | 64 | 0.5 | 0.5 | 0 | slip | −1.8·10⁻⁷ | 3.7·10⁻¹⁸ | 0.0000 |
| r1_thin | 64 | 0.5 | 0.5 | 0 | steady | −2.4·10⁻⁴ | 7.4·10⁻¹⁷ | 0.0000 |
| r1_thin | 64 | 0.5 | 0.5 | ½ | slip | −2.3·10⁻⁷ | −6.5·10⁻¹⁹ | 0.0000 |
| r1_thin | 64 | 0.5 | 0.5 | ½ | steady | −4.3·10⁻⁴ | 3.8·10⁻¹⁸ | 0.0000 |
| r10_thin | 64 | 0.25 | 0.5 | 0 | slip | −1.3·10⁻⁸ | −2.3·10⁻¹⁶ | 0.0000 |
| r10_thin | 64 | 0.25 | 0.5 | 0 | steady | −6.4·10⁻⁵ | −9.8·10⁻¹⁵ | 0.0000 |
| r10_thin | 64 | 0.25 | 0.5 | ½ | slip | −1.4·10⁻⁸ | −3.5·10⁻²⁰ | 0.0000 |
| r10_thin | 64 | 0.25 | 0.5 | ½ | steady | −1.0·10⁻⁴ | −1.7·10⁻¹⁶ | 0.0000 |
| r1_thick | 64 | 2 | 2 | 0 | slip | −6.3·10⁻⁵ | −8.0·10⁻¹⁶ | 0.0000 |
| r1_thick | 64 | 2 | 2 | 0 | steady | −2.2·10⁻⁴ | −8.6·10⁻¹⁶ | 0.0000 |
| r1_thick | 64 | 2 | 2 | ½ | slip | −7.9·10⁻⁵ | 1.2·10⁻¹⁸ | 0.0000 |
| r1_thick | 64 | 2 | 2 | ½ | steady | −5.6·10⁻⁴ | 2.3·10⁻¹⁷ | 0.0000 |
| r10_thick | 64 | 1 | 2 | 0 | slip | −3.9·10⁻⁶ | −2.0·10⁻¹⁵ | 0.0000 |
| r10_thick | 64 | 1 | 2 | 0 | steady | −1.6·10⁻⁴ | 4.8·10⁻¹⁵ | 0.0000 |
| r10_thick | 64 | 1 | 2 | ½ | slip | −4.9·10⁻⁶ | −2.8·10⁻¹⁸ | 0.0000 |
| r10_thick | 64 | 1 | 2 | ½ | steady | −1.4·10⁻⁴ | −4.1·10⁻¹⁷ | 0.0000 |

The drag's change falls on closure rows (|r| > 1), on the grid line and
mid-cell; the normal rows see round-off (≤ 4·10⁻¹⁵ of jump energy) and no face
of these runs is an increment row. The projection removes the change to
round-off, in the jump and in the kinetic energy (the end-of-step kinetic
energies with and without the drag's change differ by at most 2.1·10⁻¹³). The
steady law changes the jump energy 10³–5·10³ times more than the slip law on the
thin sheets (Re_j ≈ 10³) and 3–40 times more on the thick layers, and is removed
just as well: at T/3 its |η̂| differs from that of the slip law by at most
1.2·10⁻⁹ relative.

### 4.4 On the ladder (`lab/drag_effect.jl`)

The stored runs of `2V drag` and `2V no drag` (every case and offset,
λ/h = 16–256, 54 pairs) take the same steps, and the largest difference of
their interface modes over a run, relative to the largest |η̂|, is
3·10⁻¹⁴–10⁻⁶ on 47 pairs. The other seven are on the thick cases at λ/h ≥ 64 (up to
1.4·10⁻⁴, r1_thick at λ/h = 128, s = ¼) and on r10_thin at λ/h = 256 on the
grid line (1.6·10⁻⁴). The growth-rate and η̂(T) errors agree to four
significant digits everywhere except in the last digit on r1_thick at
λ/h = 64 and 128. The probe of §4.3 finds no drag kept on any row up to T/3;
where the remaining differences come from was not analysed (faces that keep
the drag appearing later in a run, and the projection's iterative tolerance,
are candidates).

**Verdict on (a): it holds, exactly.** With CMDGFM the end-of-step tangential
jump of every mixed face with an absolute row is the closure value from the
single-phase donors; a drag applied before the projection, at fixed mixture
momentum, is removed to round-off (also its kinetic-energy dissipation),
whatever its strength and on and off the grid line. It survives only on exactly
tangential faces (a flat interface between grid lines) and on faces without a
row. Independently of this, the Navier-slip law reduces the drag by
1/(1 + Re_j) ≈ 10⁻³ on an unresolved sheet (Re_j = |j|h/ν ≈ 10³).

## 5. Grid position

Every run starts from the interface y = |η̂(0)| cos kx with |η̂(0)| = 2·10⁻⁴λ ≪ h.
On a grid line (s = 0) every mixed cell therefore holds a thin sliver of one
phase; at s = ¼ or ½ the interface lies inside a row of cells filled to a
quarter or a half. `run.jl` places the interface by moving the mesh, refinement
and walls included, down by s·h (README.md, "Grid position"): s = 0 is the mesh
without offset, every offset has the same cells and the reference is the same.

Per offset, selected rows (case tables of `output/results.md`; 2V is `2V drag`):

| case | λ/h | δ0_l/h | δ0_g/h | measure | s = 0 | s = ¼ | s = ½ |
|---|---:|---:|---:|---|---:|---:|---:|
| r10_thin | 32 | 0.125 | 0.25 | 2V phase speed | 0.070 | 0.0003 | 0.0047 |
| r10_thin | 64 | 0.25 | 0.5 | 2V phase speed | 0.12 | 0.0076 | 0.0015 |
| r10_thin | 128 | 0.5 | 1 | 2V phase speed | 0.11 | 0.0016 | 0.024 |
| r10_thin | 256 | 1 | 2 | 2V phase speed | 0.22 | 0.019 | 0.0023 |
| r10_thin | 512 | 2 | 4 | 2V growth / phase speed / η̂(T) | not run | not run | 0.0043 / 3.2·10⁻⁵ / 0.010 |
| r10_thin | 512 | 2 | 4 | 1V growth / phase speed / η̂(T) | 0.12 / 0.0092 / 0.44 | not run | 0.17 / 0.017 / 0.33 |
| r1_thin | 128 | 1 | 1 | 2V phase speed | 2·10⁻⁸ | 0.057 | 4·10⁻⁵ |
| r1_thin | 128 | 1 | 1 | growth 2V / 1V | 0.020 / 0.11 | 0.0057 / 0.39 | 0.65 / 0.33 |
| r1_thick | 32 | 1 | 1 | growth 2V / 1V | 1.42 / 1.41 | 4.40 / 0.79 | 1.75 / 2.48 |
| r1_thick | 64 | 2 | 2 | growth 2V / 1V | 0.086 / 0.029 | 0.14 / 0.21 | 0.42 / 0.83 |
| r1_thick | 128 | 4 | 4 | growth 2V / 1V | 0.0003 / 0.011 | 0.27 / 0.33 | 0.076 / 0.15 |

1. **Neither model is independent of the grid position where the layer is
   unresolved or marginal (δ0/h ≲ 2).** Up to λ/h = 128 the spread of the
   growth-rate error over s is comparable to its mean on every case and for
   both models (0.1–3 times the mean), and so it is on the thin cases at
   λ/h = 256 (δ0/h = 1–2). The grid line is not a typical position: it is the
   best for r1_thick (growth 0.03 % and 1.1 % at λ/h = 128 against 8–33 % at
   s = ¼, ½) and for the two-velocity model on r1_thin at λ/h ≤ 32 (3–8 % against
   10–18 %), and the worst for the two-velocity phase speed at density ratio ten.
2. **The density-ratio-10 phase-speed error is a grid-line effect, and so is
   the non-convergence of r10_thin.** The two-velocity phase speed of r10_thin
   is off by 0.07–0.22 ΔU at λ/h = 32–256 on the grid line and by
   0.0003–0.024 ΔU off it, where the η̂(T) error falls from 146–260 % to
   23–64 %. On the grid line the two-velocity growth error does not converge
   (4.7, 12, 23, 7.7 and 71 % at λ/h = 16–256); mid-cell at λ/h = 512
   (δ0_l/h = 2, δ0_g/h = 4) the two-velocity model matches the reference: growth
   error 0.43 %, phase speed 3.2·10⁻⁵ ΔU (the accuracy of the reference, §2) and
   η̂(T) error 1.0 % (|η̂(T)|/|η̂_ref(T)| = 0.990). The one-velocity model is
   still far off at both positions (17 %, 0.017 ΔU and 33 % mid-cell; 12 %,
   0.009 ΔU and 44 % on the grid line).
3. **Symmetry.** The density-ratio-1 cases are symmetric under the point
   reflection about (λ/4, 0), so their phase speed is zero. The mesh keeps this
   symmetry at s = 0, and at s = ½ up to the walls, which the offset moves by
   h/2 (a phase speed of the vortex sheet of 7.5·10⁻⁴ ΔU at λ/h = 16, ∝ h;
   README.md); at s = ¼ the grid itself breaks it. On r1_thin the two-velocity
   phase speed is at most 7·10⁻⁸ ΔU at s = 0 and 0.001 ΔU at s = ½, but up to
   0.057 ΔU at s = ¼ (λ/h = 128). r1_thick drifts at every offset (two-velocity
   phase speed 0.006–0.19 ΔU), so something else breaks its symmetry as well
   (not investigated).
4. **With surface tension the thick cases depend on the position even where the
   layer is resolved.** r1_thick at λ/h = 128 (δ0/h = 4) varies by 27 (2V) and
   32 (1V) points of growth error over s. `lab/no_surface_tension.jl` repeats
   these runs without surface tension (We = ∞, no reference): the growth of |η̂|
   from T/3 to T then varies by 2 % (1V) and 1 % (2V) over the offsets, against
   18 % and 14 % with We = 2 (|η̂(T)|/|η̂(0)| = 4.52, 4.14 and 4.86 with 1V, 4.49,
   4.12 and 4.64 with 2V, at s = 0, ¼, ½). With surface tension the case is close
   to marginal stability (reference growth 0.31, about 1.7 without surface
   tension in these runs), so a small position-dependent error of the capillary
   pressure is amplified: s² ≈ s₀² − σC gives d ln s/d ln σ =
   −(s₀² − s²)/2s² ≈ −15. The two-velocity dependence of the thin layers is of
   another kind: r1_thin at λ/h = 128 without surface tension still differs by a
   factor 1.4 between the offsets at T/3 (|η̂|/|η̂(0)| = 4.5, 4.4 and 6.1).
5. **The one-velocity model depends most on the position** (r10_thin growth
   spread 116–147 points at λ/h = 16–128): on the grid line the cells above and
   below the interface are nearly single-phase and keep a sharp jump, mid-cell
   the mixed cell averages the two phases and smears the layer over a cell
   (r10_thin mid-cell: |η̂(T)|/|η̂_ref(T)| = 0.02–0.05 at λ/h = 16–128). The
   two-velocity model keeps its advantage on the thin cases in the ensemble mean
   at λ/h ≤ 64, but fails mid-cell where δ0/h = 1: r1_thin at λ/h = 128, s = ½,
   has growth and η̂(T) errors of 65 % and 76 % (1V 33 % and 46 %). Its wave
   falls behind the reference from the start and grows ever more slowly
   (|η̂|/|η̂(0)| = 1.38 against 1.51 at t = 0.25, 3.2 against 13.2 at T). At
   λ/h = 256 (δ0/h = 2) the three offsets give |η̂(T)|/|η̂(0)| = 12.3, 11.4 and
   10.9 with 2V and 13.4, 11.0 and 11.0 with 1V.

## 6. Open issues

1. **A position-independent closure.** The CMDGFM closure of a mixed x-face
   takes its jump from two single-phase donor faces that the grid selects (its
   collinear neighbours), so what it infers depends on where the interface lies
   in the cell: on a grid line the face holds a sliver next to its donors,
   mid-cell it is half filled. Candidates are donors anchored to the interface
   (at fixed distances from it instead of at the neighbouring faces) and linking
   the sliver cells of a grid-line interface to their neighbours. Any such change
   should be judged on the grid-position ensemble, not on the grid line.
2. **The two-velocity failure mid-cell at δ0/h = 1** (r1_thin, λ/h = 128,
   s = ½: growth error 65 %).
3. **The density-ratio-10 phase speed on the grid line** (r10_thin:
   0.07–0.22 ΔU at λ/h = 32–256, off the grid line at most 0.024 ΔU).
4. **The capillary position dependence of the near-marginal thick cases**
   (r1_thick at δ0/h = 4: growth-error spread 27–32 points; without surface
   tension the growth from T/3 to T varies by only 1–2 %).

## 7. Outlook

Two changes of the drag were studied and are not part of this benchmark: solving
it with the CMDGFM projection, so that it acts on the closure rows, and other
slip laws. On a closure row the drag can then only relax the jump that the
closure infers anew in every step, so it acts as a factor per step that depends
on Δt rather than as a relaxation in time; and no local slip law fixes the thin
layers: a constant multiple of the viscous conductance has an optimum that
depends on the case and the resolution and follows no local quantity. The
levers for (iii) are the closure (§6) and a representation of the layer's
subgrid thickness.
