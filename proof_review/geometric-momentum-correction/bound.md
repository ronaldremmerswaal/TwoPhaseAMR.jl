# A derived bound for the sliver variance flux

Continues `note.md`; checks in `bound_check.jl`. Units ℓ_d = 1, q = ℓ_s/ℓ_d. u(x) is the phase profile
along the face line, x from the wet end; bins s = [0,q], d = [q,1+q], then k; g = u_d − u_s, r = u_k − u_d.
The aligned bins [0,1], [1,1+q] have gap G = βg, and Φ = ℓ_d q/(1+q)(β² − 1)g² (note §1). With m₂ the
mean of u on [1,1+q],

  G = q g + (1+q)(m₂ − u_d).  (1)

Only m₂ is unknown; the bound is its exact range.

## 1. Admissible range

**Lemma 1 (monotone).** If u is monotone on s ∪ d ∪ k, then q ≤ β ≤ min(1/q, q + (1+q) r/g), for any
length of k; both ends are attained.

*Proof.* Take u nondecreasing. The upper part of d has a mean above the whole: m₂ ≥ u_d. Values in d lie
below values in k: m₂ ≤ u_k. The mean on [q,1] is at least u_s: q m₂ ≤ u_d − (1−q)u_s. Insert in (1);
piecewise-constant profiles give equality. ∎

**Lemma 2 (concave: shear decaying away from the interface).** If also |u′| is nonincreasing, then
q + ½(1−q²) r/g ≤ β ≤ 1.

*Proof.* Such u is a constant plus a positive combination of ramps min(x,c), and g, r, e = m₂ − u_d are
linear in u, so ramps suffice. With t = c − q ≤ 1: r = t²/2, g = t + q/2 − t²/2,
e = r − max(t−1+q, 0)²/2q; for larger c: r ≤ 1, g = (1+q)/2, e = (1−q)/2. Then e ≥ ½(1−q)r is linear
in t after taking roots; (1−q)g − (1+q)e is concave and ≥ 0 at both ends of [0,1−q], and convex with a
double zero at t = 1 beyond. ∎

The lower end is the present slope law: **it is the largest |Φ| any concave monotone profile with these
means can have** (a kink inside the slot plus a linear profile). That is the 1.2–2× over-prediction.

**Total.** Realigning row after row telescopes: V(a) − V(0) = Σ_j q/(1+q)(G_j² − g_j²), term j = 0 being
Φ. By Lemma 2 every term is ≤ 0 for concave monotone layers: ΔV ≤ Φ ≤ 0.

## 2. Bounded flux

Take the admissible value nearest zero: β_b = clamp(q + (1+q) r/g, q, 1).

- **Never over-predicts:** for every monotone profile Φ_b has the sign of the true pair flux and
  |Φ_b| ≤ |Φ|; for concave ones also |Φ_b| ≤ |ΔV|.
- **Thin layer** (r → 0): β_b → q, exact.
- **Resolved layer:** Φ_b = 0 exactly when r/g ≥ (1−q)/(1+q), i.e. when the means admit a monotone
  profile with G = g (a linear profile has r/g = 2/(1+q)). Lipschitz, zero as q → 0 or 1, no switch.
- rg ≤ 0: β = q, the continuous limit r → 0⁺. k missing: zero is admissible, skip.

## 3. Density ratio

**Realizable gap.** If the tangential velocity is monotone through the interface (continuous, or slip of
the same sign), u_s lies between u_d and u_o, the mean of the *other* phase on the same face. So
g ∈ [0, J], J = u_d − u_o; project: ĝ = median(0, g, J). A thin slot faces a nearly full u_o; where u_o is
the thin one, Φ ∝ 1 − q.

**Impulse per unit mass.** With slot mass m_s = ρ_p ℓ_s h the transpose gives

  Δu_s = −c(u_L − u_R)/m_s = (1−β²)/(1+q) · Co · ĝ²/g,  Co = ω δt (u_L − u_R)/2h,

free of ρ_p and ℓ_s: Φ ∝ ℓ_s cancels the mass. Hence |Δu_s| ≤ |Co||J| and cells L, R change by at most
(δt|J|/8h)|J|: a Courant fraction of the realizable range at any density ratio. Outside the range
d(g²)/dt ≤ 2(1−β²)|∂ₓu_d|J², growth like √t instead of exponential (note risk 4).

**Strict guard (optional).** w = Δu_s on the old state. If wJ < 0 (push towards u_o):
c ← c · clamp((J − g) sgn J/|w|, 0, 1); the explicit estimate then stays in hull(u_o, u_d).

## 4. Invariants

K = c(XYᵀ − YXᵀ), X = e_L − e_R, Y = e_d − e_s: 1ᵀX = 1ᵀY = 0 and skewness give 1ᵀK = 0, K1 = 0,
yᵀKy = 0 for **any** scalar c frozen on the old state. ĝ, β_b and the guard change only c;
|Φ_b/g| ≤ ℓ_s(1−q)|ĝ| is finite. Inputs are velocity differences (Galilean).

## 5. Formula to implement

Stencil of note §2 plus u_o (absent ⇒ ĝ = g):

  g = u_d − u_s, r = u_k − u_d, J = u_d − u_o, q = ℓ_s/ℓ_d ≤ 1
  ĝ = median(0, g, J); skip if ĝ = 0 or k is missing
  β = clamp(q + (1+q) r/ĝ, q, 1)
  Φ = ℓ_s/(1+q) (β² − 1) ĝ²  ∈ [−ℓ_s(1−q)ĝ², 0]
  c = ω δt ρ_p Φ/(2g)  (the actual g), then the optional guard
  K_Γ += c[(e_L − e_R)(e_d − e_s)ᵀ − (e_d − e_s)(e_L − e_R)ᵀ]

No viscosity, δ, erf, cap or fitted constant.

## 6. Measured

Erf layer, exact bin means; law / exact (V(a) − V(0), 40 rows), range over a = 0.02…0.98:

| δ/h | slope law (present) | bounded | exact pair term |
|---|---|---|---|
| 1/16 | 1.000–1.001 | 1.000 | 1.000 |
| 1/8 | 1.000–1.004 | 1.000 | 1.000 |
| 1/4 | 1.000–1.021 | 1.000 | 1.000 |
| 1/2 | 1.03–1.13 | 0.82–1.00 | 1.000 |
| 1/√2 | 1.22–1.32 | 0–0.90 | 0.995–0.999 |
| 1 | 1.54–1.66 | 0–0.17 | 0.92–0.98 |
| 2 | 1.02–1.98 | 0 | 0.42–0.64 |

40 000 random monotone and concave piecewise-linear profiles: lemmas, sign safety and telescoped sum
hold to 10⁻¹², every end is reached. Two-sided erf (width ratio ¼…4, amplitude ratio 0.01…100):
g/J ∈ [0,1]. Skew invariants and mass-free kick: round-off. At δ/h = 2 the exact ΔV is the ordinary
second-order term −q(1−q²)u′(0)²/12 (−0.00995 against −0.00974, q = ½); the bounded law leaves it alone.

## 7. Limits and unverified

- **No flow run.** [INFERENCE] KH at n = 16 has δ/h = 0.13–0.17 (thin), 0.5–1.1 (thick): unchanged on
  thin; on thick it fades to "none", where the note's oracle also gives no gain.
- The growth overshoot at offset 0.25 (δ/h = 1/8) is **not** addressed: both laws are exact there.
- δ/h ≈ 0.7–1 is under-corrected by construction; a ramp ending before the aligned line has exactly
  Φ_b, so (g, r, q) cannot do better. Sharper needs a smoothness model or more samples.
- m_s = ρ_p ℓ_s h not checked against the wet mass matrix; the guard is explicit, the transport solve
  implicit; u_o untested at 1000:1 and on oblique interfaces.
