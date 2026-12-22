# Is the missing piece at tilt the off-diagonal variance flux? No.

Scripts: `static.jl` (tables, 2 min; output in `static.txt`), `checks.jl` (67 assertions, 30 s), `core.jl`.
Plain Julia, no flow run. The single-cell reconstruction and inertia are the package's own source lines;
the grid loops, donors, ties and the present term are transcribed (not cross-checked against the assembled
package matrices: loading the package exceeded the memory limit). Units h = U = 1.

## Verdict

1. **Hypothesis refuted.** At tilt 18–45° the omitted flux that is *coherent with the wave* is almost
   independent of the cut position. Its grid-locked part, the only thing the present term models, falls
   from 0.11–0.15 of ρU²k²ε (tilt 0, thickness/h 1/8–1/2) to 0.006–0.026.
2. **The exact full tensor would hurt.** The subface covariance is large at tilt (spread 0.03–0.13) but
   the part (ii) below cancels it (correlation −0.92 to −0.98 at thickness/h = 1/8). Adding the *exact* covariance, all
   components, raises the rms defect 1.6–2.9 times at 26.6° and 45° for thickness/h ≤ 1/2. The missing off-diagonal
   part is real and irrelevant.
3. **No tensor term is derived.** Lemma 1: no local closure has an order-one coherent target at tilt.
4. **What remains at tilt**: an ordinary truncation defect, decreasing with kh and the same at tilt 0; and a non-wave error that is
   zero at tilt 0 and 45°: a *straight* tilted layer is not steady, because the centred scheme carries a
   spurious cross stress −(h²/48) sin 4θ · ρU′² (§4). The covariance has the wrong sign for it.
5. Optional: a one-line limiter that switches the present term off when the layer is not aligned with a
   row over its own stencil (§5). It removes a demonstrated static harm; benefit in a flow is not shown.

## 1. The omitted flux

Phase p, face f with normal e from cell a to b, wet length ℓ, F = ∫u_e = ℓ u_f per time (unit density),
⟨·⟩_f the wet-face mean, ū_c the exact mean over the phase polygon, q_c = (Q u)_c. The scheme transfers
F(q_a+q_b)/2, so it omits, for component i,

    δΠ_fi = ∫u_e u_i − F (q_a+q_b)_i/2 = (i) + (ii) + (iii)
    (i)   ℓ [⟨u_e u_i⟩_f − u_f ⟨u_i⟩_f]                 subface covariance       (cov)
    (ii)  F [⟨u_i⟩_f − (ū_a+ū_b)_i/2]                    face mean vs cell means  (avg)
    (iii) F [(ū−q)_a + (ū−q)_b]_i/2                      reconstruction           (recon)

Tested with a wave w the force has power Σ_f δΠ_f·((Qw)_b−(Qw)_a); (iv) ("test") is the remaining
difference between ∫Π:∇w and Σ_f ∫_f Π·((Qw)_b−(Qw)_a). On moving faces there is also (v), momentum storage:
∫u·w − wᵀMu and the moving map (∂ₜQ w)ᵀ m Qu.

On smooth fields (i) and (ii) are both second order, of opposite sign, and only their sum is the
truncation error. For u = U(r)t, summed over cut positions and faces, tested by the shear field r t:

    (i) → −(sin 4θ/48) ∫U′²dr,   (ii) → +(sin 4θ/24) ∫U′²dr.                                        (1)

*Derivation.* cov_f = t_e t U′² n_t²/12, with n_t the component of n along the face. The three means in (ii)
expand to −U″n_e²(1/8+1/24) = −U″n_e²/6, and −∫UU″ = ∫U′² since U = 0 at the interface. Sum over both
axes with weight n_e, using Σ t_e n_e n_t² = −sin 4θ/4 and Σ t_e n_e³ = sin 4θ/4. ∎

**What the present term is.** At tilt 0, ⟨u_x⟩_f = ū_x and q_x = ū_x: (ii) and (iii) have no grid-locked
part along the layer and (i) is all of V(a). The term returns V(a) − V(0), i.e. (i), diagonal
component. That identity is special to alignment. At tilt, (i) alone is not the defect.

## 2. Why nothing grid-locked is left at tilt

**Lemma 1 (lattice averaging).** Let a straight layer have tan θ = p/q (coprime), s = √(p²+q²), and let
the long-wave flux per cell be G(o), o = distance of the cell to the interface, G of compact support and G′ of
bounded variation. Per unit interface length the total is V(o) = (1/s) Σ_m G(o + m/s). Then

    |V′(o)| ≤ TV(G′)/s,   V has period 1/s,   V′ ≡ 0 for irrational tan θ.

*Proof.* n·Z² = Z/s, and every value is taken once per length s along the layer. V′ is a Riemann sum with
spacing 1/s of ∫G′ = 0, with error at most (1/s) TV(G′). For irrational slope the offsets are equidistributed. ∎

A displacement η(ξ) = ε cos kξ drives the force V′(o) kε + O(k²) (local offset, plus slope and curvature).
The aligned case, s = 1, is the exceptional one. The Lemma holds for *every* functional of the frozen local
geometry and velocities: for the defect, and equally for whatever a local closure can supply.
It says nothing about sidebands: at small tilt, when one row lasts a fraction of a wavelength or more
(tan θ ≲ h/λ), the layer is locally aligned and the present term keeps its meaning.

## 3. Static falsifier

u = U(r−η)(t + η′n), U = erf(r/d), exact wet-face means on straight-cut geometry; w the decaying potential KH mode
(no pressure work); 16 cells per wavelength; linear response at ε = 0.02 h; 16 cut positions per lattice
period, both phases. Entries: **mean ± spread over cut positions**, power/(ρU²k²εL/2); the exact total is
−0.96. "rest" = rms(defect − term)/rms(defect): below 1 helps.

| tilt | d/h | defect | exact cov (full) | its diagonal | (ii) | present | rest: full cov / present |
|---|---|---|---|---|---|---|---|
| 0 | 1/8 | −0.034 ± 0.109 | −0.003 ± 0.098 | 0.006 ± 0.098 | −0.029 ± 0.010 | −0.001 ± 0.095 | 0.31 / 0.32 |
| 0 | 1/2 | −0.038 ± 0.142 | −0.006 ± 0.129 | 0.010 ± 0.129 | −0.034 ± 0.013 | −0.006 ± 0.117 | 0.24 / 0.28 |
| 0 | 1 | −0.026 ± 0.072 | −0.003 ± 0.064 | 0.009 ± 0.064 | −0.027 ± 0.006 | 0.000 ± 0.008 | 0.32 / 0.96 |
| 18.4 | 1/8 | −0.033 ± 0.009 | −0.011 ± 0.068 | −0.004 ± 0.027 | −0.014 ± 0.069 | −0.001 ± 0.040 | 2.01 / 1.47 |
| 18.4 | 1/2 | −0.034 ± 0.006 | −0.016 ± 0.032 | −0.005 ± 0.019 | −0.016 ± 0.037 | −0.003 ± 0.027 | 0.95 / 1.11 |
| 26.6 | 1/8 | −0.034 ± 0.015 | −0.010 ± 0.090 | −0.009 ± 0.025 | −0.007 ± 0.093 | −0.001 ± 0.044 | 2.53 / 1.54 |
| 26.6 | 1/2 | −0.029 ± 0.011 | −0.017 ± 0.053 | −0.015 ± 0.018 | −0.002 ± 0.059 | 0.000 ± 0.035 | 1.56 / 1.31 |
| 26.6 | 1 | −0.021 ± 0.006 | −0.013 ± 0.020 | −0.011 ± 0.008 | 0.000 ± 0.024 | 0 | 0.85 / 1 |
| 45 | 1/8 | −0.032 ± 0.016 | −0.005 ± 0.110 | −0.012 ± 0.019 | −0.003 ± 0.114 | 0.000 ± 0.089 | 2.85 / 2.35 |
| 45 | 1/2 | −0.021 ± 0.026 | −0.012 ± 0.101 | −0.024 ± 0.019 | 0.016 ± 0.095 | 0.013 ± 0.077 | 2.33 / 1.87 |

(All thicknesses 1/16 … 2 are in `static.txt`; (iii) has spread 0.01–0.04, (iv) is below 0.011.)

- *Mean part.* −0.032 to −0.034 at every tilt (d/h = 1/8); at tilt it is divided by 2.1–3.5 when the wavelength
  doubles (tilt 0: 1.8–5.7, noisy), i.e. ordinary truncation between first and second order in kh. The present term does not touch it, at tilt 0 either.
- *Grid-locked part.* Spread at d/h = 1/8 for s = 1, √2, √5, √10, √17: 0.109, 0.016, 0.015, 0.009, 0.006.
- *Finite amplitude* ε = h/4: spread 0.031 at tilt 0, 0.001–0.002 at 18–27°, 0.006 at 45°; the wave itself
  samples the lattice. The present term's coherent harm then nearly vanishes at 18–27° (rest 0.92–1.03).
- *Why the term can hurt at tilt although less is missing.* Its rows are samples of (i) alone, so its spread
  (0.03–0.09) follows the covariance, not the defect, and nothing in it represents the cancelling (ii).
- *Storage (v).* Largest item at tiny amplitude (0.28 at tilt 0, 0.68–0.84 at tilt, times growth rate/(kU)),
  but its cut-position mean is zero, it is periodic in the offset and falls to 0.11–0.13 at ε = h/2.
  The part in phase with the drive is 0.04–0.05 at 18–27°, as large as the flux defect, and zero at 0 and 45°.
  No variance flux addresses it.

## 4. What is specific to tilt: a straight layer is not steady

The exact force on a straight steady layer is zero. The scheme's is zero at tilt 0 and 45° (symmetry), but
at generic tilt it has an amplitude-independent residual, whose mean along the layer is a cross stress.
Table: rms force wanted on the faces per interface length (ρU²), share supplied (regression), and ∫Π_tn dr
over one phase (ρU²h).

| tilt | d/h | wanted force | share: exact cov / present | stress of the scheme | exact cov adds | present adds |
|---|---|---|---|---|---|---|
| 26.6 | 1/8 | 0.016 | 0.19 / 0.28 | −0.0050 | −0.0014 | +0.0021 |
| 26.6 | 1/2 | 0.039 | 0.35 / 0.46 | −0.0119 | −0.0060 | +0.0059 |
| 26.6 | 1 | 0.030 | 0.33 / 0 | −0.0116 | −0.0069 | 0 |
| 18.4 | 1/8 | 0.019 | 0.22 / 0.32 | −0.0059 | −0.0018 | +0.0018 |
| 45 | 1/8 | 0 | – (cov 0, present 0.006) | 0 | 0 | 0 |

By (1) the scheme's stress on a resolved layer is

    ∫Π_tn dr = −(h²/48) sin 4θ ∫ρU′²dr,                                                               (2)

confirmed to 1–3 % at d/h = 3 and 4 (the covariance alone is still 16–22 % below its limit (1) there). It acts like a viscosity h² sin(4θ) U′/48, down-gradient for one sign of
θU′ and up-gradient for the other (sign flip confirmed at −26.6°). It is second order, not a closure
problem. But for thin layers it is not small: with rate W = ∫Π_tn dr, d(d²/4)/dt = |W|/ρ, so over λ/U = 16 h/U
the 26.6° layer changes d² by 0.32 h² when d² = 0.016 h², and by 0.74 h² at d = h, if the initial rate persisted.
[INFERENCE] That it persists, and that it explains part of the 0.21–0.28, needs a run: **inviscid straight
layers at +26.6° and −26.6°, no wave; compare thickness.** One thins and one thickens if (2) dominates.

## 5. What can be implemented

**No tensor term.** For the record, the structure is not the obstacle. Any frozen scalar c and difference functionals
X, Y with X·1 = Y·1 = 0 per component (cells tested through Qᵀ, or slots) give K = c(XYᵀ − YXᵀ): exact
momentum, zero net work, Galilean invariance. The energy the flux takes from the wave is returned to the *resolved*
gap Y by the transpose; no subcell energy is stored, and none may be claimed. What fails is the target: it is
(i)+(ii)+(iii), whose grid-locked part vanishes by Lemma 1 and whose mean is ordinary truncation.
Steps 3–4 of the assignment (derive, then test a tensor term) are therefore answered by the exact-covariance oracle in §3.

**Optional limiter of the present term** (bound.md §5 unchanged otherwise). The assembly differences Φ
between columns L and R, which presumes that s and d are the same rows of the layer in all three
columns. Enforce that presumption:

    s± , d± = same-phase slots across the high/low cell of s and d (ring entries 1, 2, as for L, R)
    Φ±      = ωΦ of the atom (s±, d±), zero if that atom does not exist
    Φ_lim   = max(ωΦ, Φ₋, Φ₊)            (all are ≤ 0: the smallest magnitude)
    c       = δt ρ_p Φ_lim / (2 (u_d − u_s)),  same K = c(XYᵀ − YXᵀ)

Needs two passes (all Φ, then the assembly); no new data. An atom skipped for a fold, film, solid or level
change counts as Φ = 0, so its neighbours are skipped too; every subset keeps the invariants.
*Proven*: only the scalar c changes, so momentum, zero work, Galilean invariance, equivariance and phase
exchange carry over; |Φ_lim| ≤ |Φ|, so all bounds of bound.md hold (sign, mass-free impulse, zero once the means
admit β = 1); each candidate Φ → 0 as a slot closes or fills, so row changes switch nothing on abruptly; for
three identical columns it is the present term; at |tan θ| ≥ 1/2 a straight interface cannot keep one row over three columns,
so it is zero. *Measured* (coherent rest, limited against present):

| | 0°, 1/8 | 0°, 1/2 | 18.4°, 1/8 | 18.4°, 1/2 | 26.6°, 1/8 | 45°, 1/8 |
|---|---|---|---|---|---|---|
| ε = 0.02 h | 0.31 / 0.32 | 0.30 / 0.28 | 1.00 / 1.47 | 1.27 / 1.11 | 1.00 / 1.54 | 1.00 / 2.35 |
| ε = h/4 | 0.78 / 0.72 | 0.43 / 0.40 | 1.01 / 0.97 | 1.12 / 0.92 | 1.00 / 1.00 | 1.00 / 1.27 |

*Against it*: it also discards the 28–46 % of the straight-layer force that the present term happens to supply with the right
sign (§4), it costs a little at tilt 0 and at 18.4° (d/h = 1/2). [INFERENCE] It should bring the
tilted runs back to plain Flux MM (0.21–0.28), not below. Like the present term it is zero for d/h ≥ 1 up to
sliver cuts (spread 0.008 at tilt 0, d/h = 1), so second order is unaffected.

## 6. Proven, measured, assumed

- **Proven**: the splitting; (1), (2) to leading order; Lemma 1; invariants and bound of the limiter.
- **Measured (static)**: all tables; cancellation of (i) by (ii) on thin layers (no proof of its size).
- **Assumed**: profile attached to the interface and exact face means as data. A flow relaxes to its own slot
  values; growth-velocity cross terms, O(kh) smaller, are left out. Equal densities; tilt error at 1000:1 untested.

**Strongest argument against this note.** It measures the first instant from exact data, projected on one
mode. At tilt the grid-scale forces are not small, only incoherent, and the layer is unstable at short waves too; a term that
fails to help the coherent balance could still act through the evolving profile (§4), or sidebands, or storage. That would be a
different mechanism from the hypothesis, and the ±26.6° straight-layer run separates them.
