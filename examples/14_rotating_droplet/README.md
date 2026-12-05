# 14 – Rotating droplet

A rotating liquid disk can lose its circular shape even when the exterior is at rest. The short verification runs measure how fast an azimuthal wave grows. The gallery movie follows a more rapidly deforming disk beyond the range of linear theory, until its arms shed droplets.

![A rotating disk grows seven arms that curl, narrow and shed satellite droplets](assets/breakup.gif)

*From a nearly circular disk to breakup at `We=93`: colour is liquid speed inside the white PLIC interface and gas speed outside, clipped to the same `0–1.5 U` in every frame.*

## At a glance

| | |
| --- | --- |
| **Physics** | Two-dimensional disk; radius `R=1`, inner rim speed `U=1`, outer base velocity zero, densities `(1, 0.5)`, `We = ρᵢ U² R/σ = 15`. Both viscosities, drag and gravity are zero. The initial radial amplitude is `0.01 R`. |
| **Algorithms** | `TwoVelocityModel(CMDGFMProjection(), nothing)`, geometric VOF, CGFM surface tension and Lax–Wendroff momentum transport. The square `[-4R,4R]²` has free-slip walls. The whole disk and a buffer are on a fixed mesh of width `h=R/n`; blocks outside the fine region are at `2h`. Both regions are refined in the study, without remeshing during a run. |
| **Worth varying** | `mode=3`, `weber=15`, `density_ratio=2` (inner/outer), `amplitude=0.01` (relative to `R`), `cells_per_radius=16` (even, ≥4), `final_time=0.65`, and the two-velocity projection. |
| **Validated against** | The Fourier coefficient of the PLIC radius, not the maximum radius or a sampled velocity. The analytic eigenmode fixes the **initial** interface and velocity only; no interface trajectory is prescribed. |
| **Cost** | Default: 7,168 cells, 39 automatic steps to `t=0.65`, 0.86 s in the already compiled study process. The growth-rate study (1,792, 7,168 and 23,296 cells) took 131 s including compilation and plotting with two Julia threads. The separate breakup simulation used 44,032 cells and 1,202 steps; see below. |

## Run

From the repository root:

```sh
julia --project=examples examples/14_rotating_droplet/rotating_droplet.jl
julia --project=examples examples/make_all_figures.jl --only 17
```

Append `--studio` to the first command for live viewing. In Julia:

```julia
include("examples/14_rotating_droplet/rotating_droplet.jl")
run = run_example(mode=4, cells_per_radius=16)
h = diagnostic_history(run.flow, :amplitude)
(fitted_growth(h; from=0.15), imag(run.frequency))  # measured and theoretical, respectively
run_example(mode=3, weber=3.0)                     # stable capillary wave
```

## From seven arms to breakup

The movie uses a lighter exterior than the short verification runs: `density_ratio=20`, `We=93`, `R=U=1`. The corrected circular dispersion relation below predicts unstable modes 2–11 and a **fastest mode of 7**, with $\omega_+R/U=5.7143+1.9764i$. We seed this single growing eigenmode at `0.01 R`; seeing seven arms is a test of its evolution, **not** evidence of selection from broadband noise. The film uses the nonlinear two-velocity CMDGFM solver, with zero viscosity, no interphase drag and no forcing.

![Recorded early interface next to its measured radius spectrum, peaking at seven against the predicted fastest mode of seven](assets/breakup_mode.png)

*At `t U/R=1.1245`, the PLIC radius spectrum peaks at measured `m=7` (`|A₇|/R=0.08752`); the dashed line is the theoretical fastest mode. After the arms overturn the interface is no longer a radius graph, so we stop interpreting its radius spectrum.*

The refined core $[-3R,3R]^2$ has `R/h=32`: **28.7 cells per initial wavelength** $2\pi R/7$. The square extends to $\pm4R$ with free-slip walls; outside the core the mesh is twice as coarse. The camera stays at $\pm2.75R$, containing more than 99.99999% of the recorded liquid area. A mixed cell is split at its PLIC line for display: the colour is the magnitude of the cell-centred velocity of the phase on the corresponding side, **not** a mixture or a normalized per-frame maximum.

There is a measurable separation, not just a rolled-up interface. Connecting even corner-touching cells that contain *any* liquid, the first stored frame with two or more components of area at least $16h^2$ is at **`t U/R=4.6503`**. There are five such components at `t U/R=6`. Thin ligaments and smaller debris are mesh-dependent; the film does not establish a converged physical pinch-off time or fragment-size distribution.

**Movie cost:** 240 s for advancing, recording and detecting separation (Julia 1.13.4, three Julia threads, one BLAS thread, excluding setup and rendering); liquid-area change $6.7\times10^{-6}R^2$. The 510×430 GIF is 1,608,203 bytes: 81 keyframes at requested spacing `0.075 R/U`, played at 12 fps, with actual completed-step times in the titles. The gallery command above rebuilds both studies. To regenerate only the nonlinear GIF and annotated still:

```sh
julia --project=examples -e 'include("examples/14_rotating_droplet/make_figures.jl"); render_breakup("examples/14_rotating_droplet/assets", record_breakup())'
```

## Circular dispersion relation

Take an **inviscid** inner disk of density $\rho_i$ and an unbounded outer fluid of density $\rho_o$. The base velocities are $u_{\theta i}=\Omega r$, $u_{\theta o}=0$, with $\Omega=U/R$. Radial momentum gives $p'_{0i}(r)=\rho_i\Omega^2r$ and $p'_{0o}=0$; choose $p_{0o}=0$, $p_{0i}=\sigma/R+\rho_i\Omega^2(r^2-R^2)/2$. The circular vortex sheet is a stationary Euler solution with continuous normal velocity and a tangential jump. It is **not** a stationary no-slip viscous liquid–gas interface: that problem develops a shear layer. Zero viscosity and zero interphase drag are deliberate here. The exterior **perturbation** is not identically zero.

Write the surface as $r=R+\operatorname{Re}(a e^{i(m\theta-\omega t)})$, with integer $m\ge1$ and wavelength $2\pi R/m$. Only the *perturbation* is potential: the inner base has constant vorticity $2\Omega$, so linear advection of vorticity preserves zero bulk perturbation vorticity. Harmonic potentials regular at the centre and decaying at infinity are proportional to $(r/R)^m$ and $(R/r)^m$, respectively. With $\delta=\omega-m\Omega$, the kinematic conditions set their interface values to $-iR\delta a/m$ and $iR\omega a/m$. Thus the radial velocity traces are $-i\delta a$ and $-i\omega a$, with $\hat u_{\theta i}=i\hat u_{ri}$ and $\hat u_{\theta o}=-i\hat u_{ro}$.

The tangential momentum equations are $-i\delta\hat u_{\theta i}+2\Omega\hat u_{ri}=-im\hat p_i/(\rho_i R)$ and $-i\omega\hat u_{\theta o}=-im\hat p_o/(\rho_o R)$. They give the Eulerian traces

```math
\hat p_i=\rho_i\frac{R}{m}\delta(\delta+2\Omega)a,\qquad
\hat p_o=-\rho_o\frac{R}{m}\omega^2 a.
```

**Apply Young–Laplace on the displaced circle**, not at the old radius. The outward curvature changes by $-(\eta+\partial_{\theta\theta}\eta)/R^2=(m^2-1)\eta/R^2$ for the modal displacement $\eta$. The inner base pressure also changes. The jump and its quadratic in frequency are therefore

```math
\hat p_i-\hat p_o + \rho_i\Omega^2 R a = \sigma(m^2-1)a/R^2,
```

```math
S\omega^2-2\rho_i(m-1)\Omega\omega +\rho_i m(m-1)\Omega^2
-\sigma m(m^2-1)/R^3=0,\qquad S=\rho_i+\rho_o.
```

With $\alpha=\rho_i/S$, $\beta=\rho_o/S$ the roots are

```math
\omega_\pm=\alpha(m-1)\Omega\ \pm\sqrt{(m-1)\left[
\frac{\sigma}{S R^3}m(m+1)-\alpha(\beta m+\alpha)\Omega^2\right]}.
```

Take the complex square root with nonnegative imaginary part. The growing rate is $\gamma_m=\operatorname{Im}\omega_+$; stable travelling waves have constant linear amplitude. The area mode $m=0$ is excluded, and $m=1$ is a double zero (translation, no exponential growth).

### Which modes grow?

For $m\ge2$ the criterion is $W>W_c(m)$, where $W=\rho_i U^2R/\sigma$ and

```math
W_c(m)=\frac{m(m+1)}{\beta m+\alpha}.
```

This threshold increases with $m$ (the derivative numerator is $\beta m^2+2\alpha m+\alpha>0$). Consequently **all** shapes are spectrally stable for $W\le6/(1+\beta)$; above threshold the unstable integers satisfy $2\le m < (W\beta-1+\sqrt{(W\beta-1)^2+4W\alpha})/2$. Marginal modes have zero exponential rate. In vacuum ($\beta=0$) there can still be a centrifugal instability: $W>m(m+1)$.

Inside the unstable band, $\gamma_m^2 S R^3/\sigma=(m-1)[W(\beta m+\alpha)-m(m+1)]$. Its continuous maximum is at

```math
m_* = \frac{W\beta+\sqrt{(W\beta)^2+3[1+W(\alpha-\beta)]}}{3}.
```

Compare the growth rates of its adjacent integers (restrict to $m\ge2$), rather than rounding or maximizing the imaginary part of *phase speed*. At the example densities the thresholds for $m=2,3,4,5,6$ are $4.5,7.2,10,90/7,15.75$. Hence $W=15$ excites modes 2–5, with mode 4 fastest; $W=3$ excites none.

### Two limiting checks and the discrepancy in the notes

* At $U=0$ the two capillary frequencies are $\pm\sqrt{\sigma m(m^2-1)/(S R^3)}$.
* Put $k=m/R=2\pi/\lambda$, and send $R,m\to\infty$ at fixed $k$, **rim speed** $U$, densities and $\sigma$. The drift tends to $\alpha kU$, and the squared splitting tends to $\sigma k^3/S-\alpha\beta k^2U^2$: exactly the zero-gravity planar Kelvin–Helmholtz dispersion relation, including its unstable branch. Keeping angular speed fixed instead would change the physical jump.

In the author's `app_curved_kh.tex`, line 113 (`ckh.pdf`, eq. 12), the displacement is written $a=\varepsilon R$ and the hats are the coefficients of $\varepsilon$. In **that** normalization the corrected equation is

```math
\hat p^g(R)-\hat p^l(R)=\rho_l U^2-\sigma(m^2-1)/R,
```

not just $-\sigma(m^2-1)/R$. Omitting the displaced centrifugal pressure gives $m-2$ instead of **$m-1$** in the constant rotation term of the quadratic (in the annular notation, $mB-2$ becomes $mB-1$). The corrected disk roots are precisely the PDF's empirically proposed eq. 15, **for general densities**, rather than eq. 14. No imaginary physical displacement is needed to explain the neutral translation. The `.tex` also has transcription errors: `c_2` in lines 155, 160 and 163 is $c^2$; the repeated `i(` in line 81 should give $e^{i(m\theta-\omega t)}$. The disk has a regular centre, not the finite-radius inner wall introduced later in that source: set $\hat R=0$, $B=1$.

The later choice $\hat R=R/4^{1/m}$ holds $B=17/15$ constant by **changing the annulus with the mode**; it does not select the fastest wave on one fixed annulus. Even in the original maximization, the claim that the square root on line 221 is always real fails at $W^*=1$, where its radicand is $(17/15)^2-3<0$. The disk maximization above is used only after establishing instability.

There is a *second*, independent difference in `dispersion.m`: it uses the planar capillary factor $m$ instead of $m-1/m$ in its dimensionless phase-speed discriminant. With $q=\rho_o/\rho_i$ and the same $W$ as above, subtract $(1+q)(1+1/W)/m$ from its `sqrtTerm`: the first part restores the displaced pressure, the second the curvature variation. For its own defaults ($R=0.3$, $U=2\pi R$, $\rho_i=\rho_o=0.5$, $\sigma=0.05$), a Julia port gives the following plus-branch **phase speeds**, $c_+=\omega_+R/m$:

| `m` | MATLAB as written | PDF eq. 14 | Corrected |
| ---: | ---: | ---: | ---: |
| 1 | 1.39399 | 1.33286 | 0 |
| 3 | 1.17842 | 1.12536 | 0.62832 + 0.58747i |
| 8 | 1.64990 | 1.63718 | 1.48657 |

The [test](https://github.com/ronaldremmerswaal/TwoPhaseAMR.jl/blob/main/test/examples/rotating_droplet_example.jl) ports the original discriminant directly and also checks the physical pressure balance, capillary limit, planar limit and integer maximizer independently of that port.

## Measuring the radius wave

Initialize with $a/R=0.01e^{i\pi/4}$, both velocity eigenfunctions and their pressure field, using only the growing branch (a single travelling branch in the stable case). Initializing shape alone would mix the two branches; a short-time fit to its log amplitude would not give the growing eigenvalue. The analytic exterior extends to infinity; the calculation instead has walls at distance $4R$, where its perturbation velocity has fallen by at least $4^{-(m+1)}$. This is a finite-box comparison, not an exact boundary condition for the eigenmode.

At every step sort the PLIC segment midpoints by polar angle and apply cyclic trapezoid quadrature to $A_m=\pi^{-1}\int_0^{2\pi}(r(\theta,t)-R)e^{-im\theta}\,d\theta$. This requires a star-shaped interface. Fit the signed least-squares slope of $\log|A_m|$ at physical times $0.15\le tU/R\le0.65$ on every grid. All runs start with the same amplitude and mesh-independent window. A negative measured rate is damping, not a growing branch. `size=:docs` and `:default` reproduce the same study; [full-precision measurements](assets/growth_rates.csv) accompany the figure.

### Results

![Measured and theoretical growth rates by azimuthal mode and mesh resolution, and amplitude histories of a capillary-stable mode](assets/growth_rates.png)

*Left: each marker is a separate CMDGFM simulation; the dashed line connects only the allowed integer modes. Measured markers are offset horizontally for visibility. Right: the same mesh sequence for a wave on a disk with stronger surface tension. Time and growth rates are in units of `R/U` and `U/R`, respectively.*

Fitted CMDGFM growth rates in units of $U/R$:

| `We` | `m` | Linear theory | `R/h=8` | `R/h=16` | `R/h=32` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 2 | 0.78881 | 0.72526 | 0.76490 | 0.79315 |
| 15 | 3 | 1.07497 | 0.85319 | 1.11164 | 1.07442 |
| 15 | 4 | 1.15470 | 0.54547 | 1.17510 | 1.15179 |
| 15 | 5 | 0.94281 | 0.59583 | 0.90320 | 0.94842 |
| 3 | 3 | 0 | 0.25381 | −0.03435 | 0.01624 |

The coarsest grid puts mode 3 ahead of mode 4; the two finer grids pick the correct fastest mode. On the finest grid all four unstable rates are within **0.60%** of theory. There are about 10 cells per shortest tested wavelength at `R/h=8`, versus 40 at `R/h=32`: fitting a wavelength on the mesh is not enough for an accurate growth rate. For the stable control the apparent rate changes sign and its magnitude falls with refinement. This supports a non-growing travelling wave over the sampled window, not a long-time stability result. These are combined space–time refinements of a finite-amplitude, finite-box calculation, not a claimed asymptotic spatial order.

With `TwoVelocityModel(MimeticProjection(), nothing)` at `We=15`, `m=3`, `R/h=8`, the fitted rate was **0.89634** versus **1.07497** in theory (19 steps). This projection also preserves enough slip to produce growth; one coarse calculation does not establish a convergence rate or rank the projections.

## What carries over to AMR?

On a resolved, nearly circular component, use $R=1/|\kappa|$ and the signed curvature/PLIC normal to decide which phase is inside. In the translating centre frame, a rotating interior and a nearly quiescent exterior give $\Omega=U/R$ from the signed tangential jump. Evaluate the admissible **integer shape modes** $m\ge2$; resolve $\lambda_{\rm most}=2\pi R/m_{\rm most}$ with eight cells if its growth exceeds the rate floor. This replaces a pass/fail test on *one planar wavelength* with a search for a growing mode that actually fits. The continuous cubic maximum needs only its two neighbouring integers. Keep existing block hysteresis, patch levels and the planar relation at zero/negligible curvature.

For a local normal acceleration, the pressure-gradient contribution is $a(\partial_n p_{0i}-\partial_n p_{0o})$ in the jump. With an outward normal, a common body acceleration relative to the translating centre, $g_n=(\mathbf g-\mathbf a_{\rm centre})\cdot\mathbf n$, adds $(\rho_i-\rho_o)g_n(m/R)/S$ to the **signed** growth squared (the negative radicand), *before* maximizing. The $\rho_i U^2/R$ part of the pressure gradient is already included: do not count centripetal acceleration a second time. This recovers the planar gravity term as well as KH at fixed wavelength. Uniform vertical gravity around a curved drop is not a globally axisymmetric radial load: freezing $g_n$ across a wave is a local approximation, not an exact low-mode spectrum.

In dimensional wavenumbers, this proposed local model can be evaluated without subtracting large frequencies. Put $C=1/R=|\kappa|$ and $k=mC$. The signed growth squared is

```math
G_C(k)=-\frac{\sigma}{S}k(k^2-C^2)
+\alpha U^2(k-C)(\beta k+\alpha C)+(\alpha-\beta)g_n k .
```

Its $C=0$ polynomial is exactly the planar criterion's $-D(k)/S^2$. For a curved patch test $m=2$ and the admissible integers neighbouring a continuous maximum of this cubic, refining only if the largest $G_C$ is positive and its square root exceeds the floor. A static external gravity and a pressure-gradient estimate are alternatives, not extra forces to add together.

Curvature and a jump alone do not identify a rotating disk: distinguish common translation from swirl, and check the phase vorticities (inner $\simeq 2\Omega$, outer $\simeq0$) and the geometry over a wave. An exterior vortex, two rotating phases, varying shear or curvature, open sheets, nearby boundaries, unresolved curvature, finite-thickness viscous layers and three-dimensional drops are not covered by this global spectrum. Use the planar law where locally justified, or flag insufficient information rather than labeling an unsupported curved cell stable. This example does **not** change the AMR indicator.

## Files

- [rotating_droplet.jl](rotating_droplet.jl) – initial-value problem, radius coefficient and growth fit.
- [circular_kh.jl](circular_kh.jl) – disk eigenfrequencies, stability threshold and fastest integer mode.
- [make_figures.jl](make_figures.jl) – growth-rate study, nonlinear breakup run, connected liquid areas, movie and annotated spectrum.
