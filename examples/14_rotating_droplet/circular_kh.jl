module CircularKH

"""
    frequencies(m, R, U, (ρ_inner, ρ_outer), σ)

The two angular frequencies of `exp(im*(m*θ - ω*t))` for an inviscid disk in
solid-body rotation at angular speed `U/R`, surrounded by an unbounded fluid
at rest. `m` is the integer number of waves around the circle, not `m/R`.
The first root grows when unstable; both are real when stable. Only the
perturbation, not the inner base velocity, has a potential.
"""
function frequencies(m::Integer, R, U, density, σ)
    m >= 1 || throw(ArgumentError("m must be a positive azimuthal mode"))
    ρi, ρo = density
    S = ρi + ρo
    α, β = ρi / S, ρo / S
    Ω = U / R
    drift = α * (m - 1) * Ω
    radicand = (m - 1) * (σ / (S * R^3) * m * (m + 1) - α * (β * m + α) * Ω^2)
    split = sqrt(complex(radicand))
    return drift + split, drift - split
end

"""Radius-based `ρ_inner U² R/σ` at marginal stability of shape mode `m ≥ 2`."""
function critical_weber(m::Integer, density)
    m >= 2 || throw(ArgumentError("m = 1 is a translation, not a shape mode"))
    ρi, ρo = density
    return (ρi + ρo) * m * (m + 1) / (ρo * m + ρi)
end

"""Fastest growing integer shape mode, or `nothing` if none grows (`σ > 0`)."""
function fastest_mode(R, U, density, σ)
    ρi, ρo = density
    W = ρi * U^2 * R / σ
    W > critical_weber(2, density) || return nothing
    α, β = ρi / (ρi + ρo), ρo / (ρi + ρo)
    # The growth rate squared is cubic in m. Its continuous maximum brackets
    # the integer maximum; rounding m* alone need not select the faster mode.
    mstar = (W * β + sqrt((W * β)^2 + 3 * (1 + W * (α - β)))) / 3
    lo = max(2, floor(Int, mstar))
    growth(m) = imag(first(frequencies(m, R, U, density, σ)))
    return growth(lo + 1) > growth(lo) ? lo + 1 : lo
end

end # module CircularKH
