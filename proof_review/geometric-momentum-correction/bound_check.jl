# Checks for bound.md; no package needed. Units: ℓ_d = 1, so a = q.
# 1. erf layer: slope law and bounded law against the exact V(a) − V(0).
# 2. random monotone / concave profiles: admissible ranges of β = G/g.
# 3. two-sided layer: the slot value lies between u_o and u_d.
# 4. skew assembly: invariants and the mass-independent slot kick.
using LinearAlgebra, Random

erf(x) = ccall((:erf, Base.Math.libm), Float64, (Float64,), x)

# Antiderivatives of erf(x/b) and erf(x/b)^2.
function prim(x, b)
    z = x / b
    e, w = erf(z), exp(-z^2) / sqrt(pi)
    return b * (z * e + w - 1 / sqrt(pi)), b * (z * e^2 + 2e * w - sqrt(2 / pi) * erf(sqrt(2) * z))
end
mean(lo, hi, b) = (prim(hi, b)[1] - prim(lo, b)[1]) / (hi - lo)
function variance(lo, hi, b)
    hi > lo || return 0.0
    (p1, p2), (q1, q2) = prim(lo, b), prim(hi, b)
    return q2 - p2 - (q1 - p1)^2 / (hi - lo)
end
total(a, b) = variance(0.0, a, b) + sum(variance(a + j, a + j + 1, b) for j in 0:39)

pairflux(q, β, g) = q / (1 + q) * (β^2 - 1) * g^2
βslope(q, ρ) = clamp(q + (1 - q^2) / 2 * ρ, q, 1.0)
βbound(q, ρ) = clamp(q + (1 + q) * ρ, q, 1.0)

"Bounded flux of bound.md (ℓ_d = 1). `uo`: other phase on the slot face."
function bounded(q, us, ud, uk, uo)
    g = ud - us
    ĝ = sort!([0.0, g, ud - uo])[2]
    iszero(ĝ) && return 0.0
    return pairflux(q, βbound(q, (uk - ud) / ĝ), ĝ)
end

println("1. erf layer, ratio to exact ΔV = V(a) − V(0), range over a = 0.02:0.02:0.98")
println("   δ/h     slope law      bounded        pair term")
for b in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1 / sqrt(2), 1.0, 2.0)
    V0 = total(0.0, b)
    lo, hi = fill(Inf, 3), fill(-Inf, 3)
    for a in 0.02:0.02:0.98
        us, ud, uk = mean(0.0, a, b), mean(a, 1 + a, b), mean(1 + a, 2 + a, b)
        g, ρ = ud - us, (uk - ud) / (ud - us)
        exact = total(a, b) - V0
        G = mean(1.0, 1 + a, b) - mean(0.0, 1.0, b)
        # Symmetric two-phase layer: the other phase fills the rest of the face.
        uo = -mean(0.0, 1 - a, b)
        ratios = (pairflux(a, βslope(a, ρ), g), bounded(a, us, ud, uk, uo), pairflux(a, G / g, g)) ./ exact
        lo .= min.(lo, ratios)
        hi .= max.(hi, ratios)
    end
    f(x) = rpad(round(abs(x) < 5.0e-4 ? 0.0 : x; digits = 3), 5, '0')
    println("   ", rpad(round(b; digits = 4), 8), join((f(lo[m]) * "–" * f(hi[m]) for m in 1:3), "    "))
end
let b = 2.0, a = 0.5
    println("   resolved limit −a(1−a²)u′(0)²/12 at δ/h = 2, a = 1/2: ", -a * (1 - a^2) * (2 / (sqrt(pi) * b))^2 / 12, "  exact ", total(a, b) - total(0.0, b))
end

# Piecewise-linear profile with nodal values v, m nodes per cell: exact moments.
struct Profile
    m::Int
    c1::Vector{Float64}
    c2::Vector{Float64}
end
function Profile(v, m)
    c1, c2 = zeros(length(v)), zeros(length(v))
    for i in 1:(length(v) - 1)
        c1[i + 1] = c1[i] + (v[i] + v[i + 1]) / 2m
        c2[i + 1] = c2[i] + (v[i]^2 + v[i] * v[i + 1] + v[i + 1]^2) / 3m
    end
    return Profile(m, c1, c2)
end
pmean(p, i, j) = (p.c1[j + 1] - p.c1[i + 1]) * p.m / (j - i)
pvar(p, i, j) = j > i ? p.c2[j + 1] - p.c2[i + 1] - (p.c1[j + 1] - p.c1[i + 1])^2 * p.m / (j - i) : 0.0

function random_profiles(rng, trials)
    m, rows = 40, 6
    n = (rows + 1) * m
    worst = zeros(5)             # violations (positive = failed)
    reach = fill(Inf, 4)         # distance to each end (0 = bound attained)
    for trial in 1:trials
        concave = iseven(trial)
        s = zeros(n)             # slopes
        if concave               # sum of ramps min(x, c): nonincreasing slope
            for _ in 1:rand(rng, 1:5)
                s[1:rand(rng, 1:(rand(rng, Bool) ? n - m : 2m))] .+= randexp(rng)
            end
            rand(rng) < 0.3 && (s[1:rand(rng, 1:m)] .+= 50rand(rng))
        else                     # sparse or dense positive jumps
            keep = rand(rng, (0.02, 0.1, 1.0))
            s .= randexp(rng, n) .* (rand(rng, n) .< keep)
            s[(n - m + 1):n] .= 0
        end
        v = cumsum(vcat(0.0, s)) ./ m
        p = Profile(v, m)
        i = rand(rng, 1:(m - 1))
        a = i / m
        us, ud, uk = pmean(p, 0, i), pmean(p, i, i + m), pmean(p, i + m, i + 2m)
        g, r = ud - us, uk - ud
        g > 1.0e-6 * v[end] || continue
        β, ρ = (pmean(p, m, m + i) - pmean(p, 0, m)) / g, r / g
        top = min(1 / a, a + (1 + a) * ρ)
        worst[1] = max(worst[1], a - β, β - top)
        Φ, Φb = pairflux(a, β, 1.0), pairflux(a, βbound(a, ρ), 1.0)
        worst[2] = max(worst[2], -Φ * Φb, abs(Φb) - abs(Φ))
        # Telescoped total: every row realigned in turn.
        Va = pvar(p, 0, i) + sum(pvar(p, i + j * m, i + (j + 1) * m) for j in 0:(rows - 1))
        V0 = sum(pvar(p, j * m, (j + 1) * m) for j in 0:(rows - 1)) + pvar(p, rows * m, rows * m + i)
        terms = map(0:(rows - 1)) do j
            gj = pmean(p, i + j * m, i + (j + 1) * m) - pmean(p, j * m, j * m + i)
            Gj = pmean(p, (j + 1) * m, (j + 1) * m + i) - pmean(p, j * m, (j + 1) * m)
            a / (1 + a) * (Gj^2 - gj^2)
        end
        worst[3] = max(worst[3], abs(sum(terms) - (Va - V0)) / v[end]^2)
        if concave
            worst[4] = max(worst[4], βslope(a, ρ) - β, β - 1)
            worst[5] = max(worst[5], maximum(terms) / g^2, (Va - V0) / g^2 - Φ)
            reach[1] = min(reach[1], β - βslope(a, ρ))
            reach[2] = min(reach[2], min(1.0, top) - β)
        else
            reach[3] = min(reach[3], β - a)
            reach[4] = min(reach[4], top - β)
        end
    end
    return worst, reach
end
worst, reach = random_profiles(Xoshiro(1), 40_000)
println("\n2. random profiles (violations must be round-off; reach 0 = bound attained)")
println("   monotone: q ≤ β ≤ min(1/q, q+(1+q)ρ)          violation ", worst[1], "  reach ", reach[3:4])
println("   monotone: Φ_b Φ ≥ 0 and |Φ_b| ≤ |Φ|            violation ", worst[2])
println("   ΔV = Σ_j row terms                             error     ", worst[3])
println("   concave: β_slope ≤ β ≤ 1                       violation ", worst[4], "  reach ", reach[1:2])
println("   concave: row terms ≤ 0 and ΔV ≤ Φ              violation ", worst[5])
@assert maximum(worst) < 1.0e-9

# Two-sided erf with amplitude α and width λb below the interface.
let worst = 0.0
    for b in (1 / 16, 1 / 4, 1.0, 2.0), λ in (0.25, 1.0, 4.0), α in (0.01, 1.0, 100.0), a in 0.02:0.02:0.98
        us, ud, uo = mean(0.0, a, b), mean(a, 1 + a, b), -α * mean(0.0, 1 - a, λ * b)
        worst = max(worst, -(ud - us) / (ud - uo), (ud - us) / (ud - uo) - 1)
    end
    println("\n3. two-sided layer: g/J in [0,1], violation ", worst)
    @assert worst <= 0
end

# Faces 1..5 = L, R, d, s, bystander.
let rng = Xoshiro(2), X = [1.0, -1, 0, 0, 0], Y = [0.0, 0, 1, -1, 0], y = randn(rng, 5)
    K = randn(rng) * (X * Y' - Y * X')
    println("\n4. skew block: |1ᵀK|, |K1|, |yᵀKy| = ", norm(ones(5)' * K), ", ", norm(K * ones(5)), ", ", abs(y' * K * y))
    @assert norm(ones(5)' * K) + norm(K * ones(5)) + abs(y' * K * y) < 1.0e-14
    # Slot kick −c(u_L − u_R)/m_s against (1−β²)/(1+q) · Co · ĝ²/g, any density and slot width.
    h, dt, D, g, β = 0.1, 0.01, 0.7, 0.4, 0.3
    for ρ in (1.0, 1.0e-3), ℓs in (0.05, 1.0e-9)
        q = ℓs / h
        c = dt * ρ * (ℓs / (1 + q) * (β^2 - 1) * g^2) / 2g
        kick = -c * D / (ρ * ℓs * h)
        @assert kick ≈ (1 - β^2) / (1 + q) * (dt * D / 2h) * g
    end
    println("   slot kick equals (1−β²)/(1+q) · Co · ĝ²/g for ρ ∈ {1, 1e-3}, ℓ_s ∈ {h/2, 1e-8 h}")
end
