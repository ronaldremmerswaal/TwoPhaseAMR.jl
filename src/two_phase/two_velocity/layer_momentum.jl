# Cell units, measured away from the contact. On short intervals integrate
# directly rather than subtracting nearly equal antiderivatives.
_layer_erf(x) = ccall((:erf, Base.Math.libm), Float64, (Float64,), x)
_layer_erfc(x) = ccall((:erfc, Base.Math.libm), Float64, (Float64,), x)

function _layer_average(f, r, d, b)
    m = 0.0
    for (x, w) in (
            (0.1834346424956498, 0.181341891689181), (0.525532409916329, 0.1568533229389436),
            (0.7966664774136267, 0.1111905172266872), (0.9602898564975363, 0.0506142681451881),
        )
        m += w * (f((r + d * (1 - x) / 2) / b) + f((r + d * (1 + x) / 2) / b))
    end
    return m
end

# Integral of erfc from x to infinity. The cutoff also avoids Inf * 0.
function _layer_tail(x)
    x > 27 && return 0.0
    return exp(-x^2) / sqrt(pi) - x * _layer_erfc(x)
end

# Mean of erf on the third exterior row, not the immediate donor.
function _layer_outer(a, b)
    r = 2 + a
    b >= 4 && return _layer_average(_layer_erf, r, 1.0, b)
    return 1 - b * (_layer_tail(r / b) - _layer_tail((r + 1) / b))
end

# Integral of erfc(r/b)^2 over [0,L]. The far velocity is an admissible
# constant on either partition, so this bounds the change in variance
# per squared amplitude, even when the layer is much thinner than a cell.
function _layer_deficit(L, b)
    b > 2L && return L * _layer_average(x -> _layer_erfc(x)^2, 0.0, L, b)
    x = L / b
    tail = if x > 27
        0.0
    else
        q = _layer_erfc(x)
        2exp(-x^2) / sqrt(pi) * q - x * q^2 - sqrt(2 / pi) * _layer_erfc(sqrt(2) * x)
    end
    return b * ((2 - sqrt(2)) / sqrt(pi) - tail)
end

# Infer the upper amplitude from the third-row jump. Stress continuity
# fixes the relative amplitude α and the diffusivities fix the widths.
function _layer_caps(al, au, jump, b, λ, α)
    (iszero(b) || iszero(jump)) && return (0.0, 0.0)
    bl = λ * b
    den = _layer_outer(au, b) + α * _layer_outer(al, bl)
    iszero(den) && return (0.0, 0.0)
    A = jump / den
    return ((α * A)^2 * _layer_deficit(1 + al, bl), A^2 * _layer_deficit(1 + au, b))
end

# Signed partition difference divided by the donor gap g. The skew
# operator supplies the other factor of g. Clamp before dividing by g.
function _layer_slope(a, g, y, cap)
    (iszero(g) || iszero(cap)) && return 0.0
    B = if signbit(y) != signbit(g)
        a
    elseif abs(y) * ((1 + a) / 2) >= abs(g)
        return 0.0
    else
        clamp(a + (1 - a) * (1 + a) / 2 * (y / g), a, 1.0)
    end
    c = g * (a / (1 + a) * (B - 1) * (B + 1))
    V = abs(c * g)
    return iszero(V) ? 0.0 : min(1.0, cap / V) * c
end

function _layer_sample(A, u, f)
    A[f] > 0 && isfinite(u[f]) || throw(ArgumentError("LayerShear needs a finite wet sample at slot $f"))
    return u[f]
end

# Each path adds c[(L-R)(d-s)' - (d-s)(L-R)'] on the old physical slots.
# Both differences kill phase translations and the transpose cancels work.
function _layer_momentum(old, u, grid, viscosity, dt, time)
    (; x, lower, h) = grid
    A, ρ = old.s.apertures, old.s.density
    nf, n = length(old.s.mesh.faces), size(x, 1)
    all(iszero, viscosity) && return spzeros(2nf, 2nf)
    upper = 3 - lower
    ν = viscosity ./ ρ
    λ = sqrt(ν[lower] / ν[upper])
    α = (ρ[upper] / ρ[lower]) / λ
    b = 2sqrt(ν[upper] * (max(time, 0.0) + dt)) / h
    lo, hi = (lower - 1) * nf, (upper - 1) * nf
    I, J, V = sizehint!(Int[], 16n), sizehint!(Int[], 16n), sizehint!(Float64[], 16n)
    for i in 1:n
        paths = _layer_paths(grid, old.s, i, 0)
        for (row, al, weight) in paths
            # Equal adjacent apertures also give aligned atoms (widths 0 and 1).
            (iszero(al) || isone(al)) && continue
            au = length(paths) == 1 ? A[hi + x[i, row]] : 1 - al
            0 < al < 1 && 0 < au < 1 && weight > 0 || throw(ArgumentError("Degenerate LayerShear cut at ($i,$row)"))
            l = ntuple(m -> _layer_sample(A, u, lo + x[i, row - m + 1]), 4)
            r = ntuple(m -> _layer_sample(A, u, hi + x[i, row + m - 1]), 4)
            caps = _layer_caps(al, au, r[4] - l[4], b, λ, α)
            for k in 1:2
                a, v, p, shift, j = k == 1 ? (al, l, lower, lo, row - 1) : (au, r, upper, hi, row + 1)
                s, d = shift + x[i, row], shift + x[i, j]
                L, R = shift + x[mod1(i - 1, n), j], shift + x[mod1(i + 1, n), j]
                A[L] > 0 && A[R] > 0 || throw(ArgumentError("Dry LayerShear donor neighbour at ($i,$row), phase $p"))
                slope = _layer_slope(a, v[2] - v[1], v[3] - v[2], caps[k])
                c = dt * ρ[p] * h / 2 * weight * slope
                isfinite(c) || throw(ArgumentError("Nonfinite LayerShear impulse at ($i,$row), phase $p"))
                iszero(c) && continue
                push!(I, L, L, R, R, d, s, d, s)
                push!(J, d, s, d, s, L, L, R, R)
                push!(V, c, -c, -c, c, -c, c, c, -c)
            end
        end
    end
    return dropzeros!(WetGeometry.assemble_csc!(nothing, I, J, V, 2nf, 2nf))
end
