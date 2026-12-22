# What the geometric partition-slope term compensates

Scope: `_layer_momentum` (`K_Γ`). Scripts: `variants.jl` (run-time override, no package edit),
`inviscid.jl`, `stripe.jl` (static). All runs n = 16; `Eη` against the OS reference.

## 1. Verdict

**(a) and (b) are the same thing; not (c).** `K_Γ` is a missing inviscid, convective term: the
cut-position-dependent part of the *unresolved tangential variance flux* of one phase. The ν = 0 gate is a defect.

Derivation. Along a face line, measure r from the interface into the phase (cells). Rows cut the profile
u(r) at a, 1+a, … Centred bin-mean transport carries Σ w ū² along the layer; the exact flux is ∫u² dr, so it
omits V(a) = Σ_rows ∫(u − ū_row)² dr. V is 1-periodic in a; its variation along the layer, −V′(a) ∂ₓa,
is a force coherent with the wave. For the pair (cut slot s, donor d),

  V_(a,1) − V_(1,a) = a/(1+a) (G² − g²),  g = u_d − u_s,  G = gap on the aligned bins [0,1],[1,1+a].

This is exactly Φ of the code: it replaces the between-bin flux of the Cartesian pair by that of
interface-aligned bins (virtual merging of the cut slot into a full cell), so the truncation error no longer
depends on the cut position. With G/g = a (all shear inside the pair) Φ = −a(1−a)g².
Writing −K_Γy out: the term XYᵀ is a centred divergence of the momentum flux ρhωΦ in the donor row; YXᵀ
moves momentum between s and d, Δg = δt(1−a²) g ∂ₓu_d, and returns the work.

Why it is large in KH: the interface sits on a grid line, so each phase has slots of width a = η⁺/h ≪ δ/h
holding the interface velocity next to a full donor: V′(0⁺) = −g², g ≈ 0.93 U∞, the size of the
Bernoulli term ρU²kη itself.

Evidence.

*Static (`stripe.jl`), erf layer, exact bin means; pair law divided by V(a) − V(0) over 12 rows, range over a ∈ [0.01, 0.95]:*

| δ/h | flat/exact | slope/exact |
|---|---|---|
| 1/8 | 1.00–1.01 | 1.00 |
| 1/4 | 1.00–1.03 | 1.00–1.02 |
| 1/2 | 1.04–1.18 | 1.03–1.13 |
| 1 | 1.9–2.1 | 1.5–1.7 |
| 2 | 2.7–4.0 | 1.0–1.9 |

*Decomposition, interface on the grid line (cap = ∞ throughout; equals stock to all digits):*

| Eη | none | stock | X only | Y only | two-point¹ | oracle² |
|---|---|---|---|---|---|---|
| r1_thin | 0.711 | 0.020 | 0.020 | 0.711 | 0.015 | 0.048 |
| r10_thin | 0.695 | 0.071 | 0.071 | 0.695 | 0.071 | 0.068 |
| r1_thick | 0.617 | 1.316 | 1.315 | 0.616 | 1.808 | 0.539 |
| r10_thick | 0.675 | 1.508 | 1.508 | 0.675 | 1.802 | 0.696 |

¹ Φ = −a(1−a)g², atoms a < ½, no third sample. ² exact V-change of the erf base flow, rows s,d,k, flux only.

- The whole effect is the flux XYᵀ; the transpose is inert at linear order.
- Atoms: a ≈ 2·10⁻⁴, |g| = 0.465 = U∞(1−0.56δ/h): the slot holds the interface velocity.
- Third sample and a > ½ atoms are irrelevant for thin layers.
- **Thick cases are not improved in waveform**: amplitude error drops (0.36→0.09, 0.62→0.21) but the
  phase is wrong by +2.7/+2.3 rad; the oracle does not fix them either. Archived histories
  (stress/layer, n = 32, 64): r1_thick 0.41/0.42, 0.21/0.29; r10_thick 0.52/0.34, 0.91/0.79;
  thin 0.58–0.70 / 0.02–0.09. The gain is robust only on the thin cases.

*Viscosity (r1_thin, both ν divided by R, reference recomputed):* R = 10: 0.742 → 0.146; R = 100:
0.736 → 0.126 (R = 100 reference not convergence-checked).

*Inviscid (`inviscid.jl`): ρ 1:1, We 2, frozen layer, ν = 10⁻¹³ (no viscous pinning of slots), cap = ∞;
growth rate of |η| fitted over t ≥ 0.5:*

| layer | reference rate | offset | none | corrected | mean \|g\| (a < ½) |
|---|---|---|---|---|---|
| vortex sheet, δ/h = 1.6·10⁻⁶ | 2.226 (Lamb) | 0 | 2.059 | 2.059 | ≈ 0⁴ |
| | | 0.25 | 2.062 | 2.062 | 0 |
| erf, δ/h = 1/8 | 1.853–1.866 (frozen OS, ν = 7.8·10⁻⁸, 7.8·10⁻⁷) | 0 | 0.389 | 1.729 | 0.465 |
| | | 0.25 | 1.789 | 1.845 | 0.141 |

⁴ 0.12 from two columns at η = 0 with round-off apertures; impulse 60 times below the erf case.

The term acts fully without viscosity (rate error −79 % → −7 %) and is inert on a vortex sheet, where
the uncorrected scheme is within 7.5 % of Lamb. Not tested: slots reborn in inviscid flow.
[INFERENCE] They get the donor velocity (y = v at birth), g = 0, and stay uncorrected.

*Cut position (r1_thin, interface `offset` cells above a grid line):*

| offset | 0 | 0.02 | 0.1 | 0.25 | 0.5 | 0.875 |
|---|---|---|---|---|---|---|
| none | 0.711 | 0.596 | 0.176 | 0.069 | 0.095 | 0.096 |
| stock | 0.020 | 0.208³ | 0.141 | 0.122 | 0.130 | 0.123 |

³ amplitude error 0.006, phase −0.24 (none: −0.17). r10_thin, 0.25: 0.134 → 0.142.

The uncorrected error is grid-locked: 60–70 % for a ≪ δ/h, falling to 7–18 % for a ≳ δ/h. The corrected
error is nearly position-independent (12–14 %), as the derivation predicts, but 3–5 points *worse* than
uncorrected outside the bad zone. At offset 0.25 the term raises the growth in both settings: this
helps the frozen inviscid layer (rate error −3.7 % → −0.8 %) and hurts the diffusing viscous one, whose
baseline already overshoots (gain 14.1 → 15.0, reference 13.2). The cause of that overshoot is not identified.

## 2. Local, orientation-free form

For phase p and every face s with old aperture 0 < A_s < 1 (normal axis e, slot velocity u_s):

1. **Wet end.** The vertex of s wet in p; equivalently direction −sgn(n_p·t̂) t̂ along the face, n_p the
   outward PLIC normal. Skip if the wet segment touches neither or both ends (fold, film).
2. **Donor chain.** d, k: the next same-axis faces across that vertex. Wet lengths ℓ = A h,
   q = ℓ_s/ℓ_d. Require d wet at the shared vertex and q ≤ 1; if 0 < A_d < 1 use the existing two-atom
   weights ω (they involve only these two faces).
3. **Flux** (length × velocity²), g = u_d − u_s, r = u_k − u_d (r = 0 if k is missing):

   β = clamp(q + ½(1−q²) r/g, q, 1) (β = q if rg < 0),  Φ = ℓ_d q/(1+q) (β² − 1) g² ∈ [−ℓ_s(1−q)g², 0].

4. **Assembly.** L, R: same-phase, same-axis neighbours of d through its two cells (wet, same level):

   K_Γ += ω δt ρ_p Φ/(2g) [(e_L − e_R)(e_d − e_s)ᵀ − (e_d − e_s)(e_L − e_R)ᵀ].

   Without direct neighbours, ½(e_L − e_R) → Q̄ᵀ(ê_{c⁻} − ê_{c⁺}), the two cells of d; this kills
   translations only where Q reproduces them.

With ℓ_d = h, axis x, this is the channel code minus cap, column order, wall rows and viscosity ratio.
No normal-angle weight is needed: g² and the wet lengths are measured along the same face line.

**Invariants**, for any frozen c (old state) and the same y in both factors:
- 1ᵀK_Γ = 0 and K_Γ1 = 0 per phase and component: momentum exact, constant states preserved;
- yᵀK_Γy = 0: `eq:momentum:wet-work` unchanged;
- Galilean invariant, quadratic in velocity, ν-free;
- masses, VOF and restored fluxes, pressure constraint untouched;
- skipping an atom is c = 0, so all of the above hold on any subset.

**Validity.** AMR: stencil (s, d, k, L, R) on one level, else skip. Solids: wet lengths only; skip if
d, L or R is dry or the wet end is a solid contact. Folds/films: skipped by rule 1 or q > 1. Oblique
interfaces: admissible, **untested**; only the diagonal flux (e-momentum along e) is modelled.

## 3. Placement

It belongs to momentum transport (already assembled into 𝖳 beside the Reynolds transfer), active for
all ν. Move the switch from `LayerShear` to the Flux MM transport; delete the ν gate, the erf cap
(`b, λ, α, time`) and the ν-ratio check. Self-gating by g replaces them; a ν-free bound, if wanted:
|g| ≤ |jump of the two donors across the interface|.

## 4. Risks, ranked

1. **Benefit confined to a ≲ δ/h**; elsewhere within ±5 points (thin), no waveform gain on thick
   layers. Judge on a cut-position-averaged KH (offsets 0, 0.1, 0.25, 0.5, 0.875), never offset 0 alone.
2. **Partially resolved layers** (δ/h ≥ ½): pair law too large by 1.2–2; phase error on thick KH.
3. **Slot velocity quality.** Φ ∝ g² with g from a slot of vanishing mass; without the erf cap only the
   jump bound limits it. At 1000:1 gas slots are the weak point.
4. **Gap amplification** by the transpose, rate (1−a²)∂ₓu under stretching; unbounded per slot.
5. **Oblique/curved interfaces**: all evidence is axis-aligned with |η| ≪ h.
6. **Skip rules** switch a flux on and off as stencils change; reborn inviscid slots are untested.

## 5. Reproduce

Mandated prefix (`env … flock … julia +1.12.7 --project=P … -t1 --gcthreads=1`), then one of
`variants.jl REFDIR CASE 16 OFFSET RE_SCALE none inf x y local oracle`,
`inviscid.jl 16 OFFSET THICKNESS 1e-13 zero inf`, `stripe.jl`.
The worktree has no `benchmark/Manifest.toml`: P was the original repository's `benchmark` for
`variants.jl` and `stripe.jl` (its src was identical to this tree during those runs), and
`/tmp/geomcorr/env` (same manifest, TwoPhaseAMR path set to this tree) for `inviscid.jl`.
REFDIR: `/tmp/flux-exchange.YTuYnJoU/kh/local-consistency/ship/general-release/history`.
