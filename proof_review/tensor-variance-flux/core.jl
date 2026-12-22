# Shared machinery of static.jl: exact face data of a displaced shear layer, the scheme's own
# reconstruction Q and inertia M, and the power of momentum fluxes on a KH test mode.
# Plain Julia on a periodic uniform grid. The single-cell metric (pressure point, Gram block, fitted
# block) is NOT rewritten: its source lines are read from the package files, without loading it.
# Units: h = 1, far velocity U = 1, density 1 (every quantity below scales with rho_p).
using LinearAlgebra, Printf, Random
erf(x) = ccall((:erf, Base.Math.libm), Float64, (Float64,), x)

const PROJECTION = joinpath(@__DIR__, "..", "..", "src", "two_phase", "projection")
between(text, a, b) = (i = first(findfirst(a, text)); text[i:prevind(text, first(findnext(b, text, i)))])
let text = read(joinpath(PROJECTION, "mimetic_metric.jl"), String)
    include_string(@__MODULE__, between(text, "@inline function _mimetic_corner", "mutable struct _MimeticAssembly"))
end
const TP = @__MODULE__
let text = read(joinpath(PROJECTION, "wet_geometry.jl"), String)
    include_string(@__MODULE__, between(text, "function gram!(", "\"\"\"Wet metric in fixed"))
end

const GX = (-0.8611363115940526, -0.33998104358485626, 0.33998104358485626, 0.8611363115940526)
const GW = (0.34785484513745385, 0.6521451548625461, 0.6521451548625461, 0.34785484513745385) ./ 2

# tan(tilt) = p/q. Two wavelengths fit in the period P across the layer; the other sheet is P/2 away.
const TILTS = ((0, 1, 32), (1, 3, 100), (1, 2, 72), (1, 1, 46))       # wavelength 16 +- 0.3

struct Layer
    N::Int                      # N^2 cells, periodic
    t::NTuple{2, Float64}
    n::NTuple{2, Float64}
    P::Float64
    k::Float64
    width::Float64
    offset::Float64
    eps::Float64
end
function Layer((p, q, N), width, offset, eps)
    s = hypot(p, q)
    return Layer(N, (q / s, p / s), (-p / s, q / s), N / s, 4pi * s / N, width, offset, eps)
end
period((p, q, N)) = 1 / hypot(p, q)     # offsets repeat with this period
len(l::Layer) = l.N^2 / l.P             # interface length in the box
wrap(r, P) = r - P * round(r / P)
eulerian(l, x, y) = wrap(l.n[1] * x + l.n[2] * y - l.offset, l.P)
eta(l, xi) = l.eps * cos(l.k * xi)
slope(l, xi) = -l.eps * l.k * sin(l.k * xi)
along(l, x, y) = l.t[1] * x + l.t[2] * y
# Signed distance to the displaced sheet; phase 1 (`liquid`) is rho < 0.
rho(l, x, y) = wrap(l.n[1] * x + l.n[2] * y - l.offset - eta(l, along(l, x, y)), l.P)
# Continue each phase smoothly past its two sheets, so that a round-off overhang is harmless.
branch(l, r, p) = p == 1 ? (r > l.P / 4 ? r - l.P : r) : (r < -l.P / 4 ? r + l.P : r)
function velocity(l, x, y, p)
    U = erf(branch(l, rho(l, x, y), p) / l.width)
    e = slope(l, along(l, x, y))
    return U .* (l.t .+ e .* l.n)
end
# w = (d_r psi) t - (d_xi psi) n, psi = exp(-k|r|) cos(k xi - a): potential, decaying, no pressure work.
function mode(l, x, y, a, p)
    r, th = branch(l, eulerian(l, x, y), p), l.k * along(l, x, y) - a
    s = p == 1 ? 1.0 : -1.0
    E = l.k * exp(s * l.k * r)
    return (E * s * cos(th)) .* l.t .+ (E * sin(th)) .* l.n
end

# Wet part of a segment centred at c along axis `d`, from the linear interface; sigma=+-1 is the phase side.
function wetinterval(l, cx, cy, d, p)
    r = rho(l, cx, cy)
    e = slope(l, along(l, cx, cy))
    g = l.n[d] - e * l.t[d]
    s = p == 1 ? -1.0 : 1.0            # phase 1 is rho < 0
    abs(r) >= l.P / 4 && (s = -s; r = wrap(r - l.P / 2, l.P))
    # inside if s*(r + g z) > 0, z in [-1/2, 1/2]
    a, b = s * (r - g / 2), s * (r + g / 2)
    a >= 0 && b >= 0 && return -0.5, 0.5
    a <= 0 && b <= 0 && return a > b ? (-0.5, -0.5) : (0.5, 0.5)
    z = -r / g
    return a < 0 ? (z, 0.5) : (-0.5, z)
end

# Mean of (u_x, u_y, u_n u_x, u_n u_y) and of the normal component of both test modes.
function facemean(l, cx, cy, axis, lo, hi, p)
    d = 3 - axis
    r = rho(l, cx, cy)
    m = abs(r) - 0.8 > 4 * l.width ? 1 : clamp(ceil(Int, 4 * (hi - lo) / l.width), 1, 80)
    acc = zeros(6)
    for i in 1:m, q in 1:4
        z = lo + (hi - lo) * (i - 0.5 + GX[q] / 2) / m
        x, y = d == 1 ? (cx + z, cy) : (cx, cy + z)
        u = velocity(l, x, y, p)
        w = GW[q] / m
        acc[1] += w * u[1]; acc[2] += w * u[2]
        acc[3] += w * u[axis] * u[1]; acc[4] += w * u[axis] * u[2]
        acc[5] += w * mode(l, x, y, 0.0, p)[axis]
        acc[6] += w * mode(l, x, y, pi / 2, p)[axis]
    end
    return acc
end

# Area and mean velocity of the cell polygon of phase p: slices parallel to the interface.
function cellmean(l, cx, cy, p)
    r = rho(l, cx, cy)
    e = slope(l, along(l, cx, cy))
    gx, gy = l.n[1] - e * l.t[1], l.n[2] - e * l.t[2]
    s = p == 1 ? -1.0 : 1.0
    rr = abs(r) >= l.P / 4 ? (s = -s; wrap(r - l.P / 2, l.P)) : r
    A, B = max(abs(gx), abs(gy)) / 2, min(abs(gx), abs(gy)) / 2
    top = A + B
    lo, hi = s > 0 ? (max(-top, -rr), top) : (-top, min(top, -rr))   # level z of gx*x + gy*y
    hi > lo || return 0.0, (0.0, 0.0)
    norm2 = gx^2 + gy^2
    # chord length / |g| at level z; piecewise linear with kinks at +-(A-B)
    chord(z) = (B < 1e-14 ? (abs(z) <= A ? 1 / (2A) : 0.0) :
        abs(z) <= A - B ? 1 / (2A) : max(0.0, (A + B - abs(z)) / (4A * B)))
    cuts = sort!([lo, clamp(-(A - B), lo, hi), clamp(A - B, lo, hi), hi])
    area = ux = uy = 0.0
    for c in 1:3
        a, b = cuts[c], cuts[c + 1]
        b - a > 1e-15 || continue
        m = abs(r) - 0.8 > 4 * l.width ? 1 : clamp(ceil(Int, 4 * (b - a) / l.width), 1, 80)
        for i in 1:m, q in 1:4
            z = a + (b - a) * (i - 0.5 + GX[q] / 2) / m
            w = GW[q] * (b - a) / m * chord(z)
            # chord midpoint
            x, y = midpoint(gx, gy, z)
            u = velocity(l, cx + x, cy + y, p)
            area += w; ux += w * u[1]; uy += w * u[2]
        end
    end
    return area, (ux / area, uy / area)
end
function midpoint(gx, gy, z)
    abs(gx) > abs(gy) && return reverse(midpoint(gy, gx, z))
    # |gy| dominant: y = (z - gx x)/gy in [-1/2,1/2]
    abs(gx) < 1e-14 && return (0.0, z / gy)
    a, b = minmax((z - gy / 2) / gx, (z + gy / 2) / gx)
    x = (max(a, -0.5) + min(b, 0.5)) / 2
    return (x, (z - gx * x) / gy)
end

"Exact power of rho u u : grad w and exact momentum integral of u . w per phase, by layer coordinates."
function exact(l)
    out = zeros(2, 2, 2)                  # (power, storage) x test x phase
    nx = 64
    edges = vcat(range(0, 6 * l.width, 25), range(6 * l.width, l.P / 2, 41)[2:end])
    for i in 1:nx
        xi = 2pi / l.k * (i - 0.5) / nx
        e, h = slope(l, xi), eta(l, xi)
        for p in 1:2, j in 1:(length(edges) - 1), q in 1:4
            s = p == 1 ? -1.0 : 1.0
            c, d = (edges[j] + edges[j + 1]) / 2, (edges[j + 1] - edges[j]) / 2
            z = s * (c + d * GX[q])
            W = GW[q] * 2d * len(l) / nx
            U = erf(z / l.width)
            r = z + h
            E = l.k * exp(-s * l.k * r)     # s=+1: r>0
            for (m, a) in ((1, 0.0), (2, pi / 2))
                th = l.k * xi - a
                wt, wn = -s * E * cos(th), E * sin(th)
                dtt, dtr = s * l.k * E * sin(th), l.k * E * cos(th)      # d_xi, d_r of w_t
                dnt, dnr = l.k * E * cos(th), -s * l.k * E * sin(th)
                out[1, m, p] += W * U^2 * (dtt + e * (dtr + dnt) + e^2 * dnr)
                out[2, m, p] += W * U * (wt + e * wn)
            end
        end
    end
    return out
end


# ---- grid -------------------------------------------------------------------------------------
# Cell (i, j) has centre (i - 1/2, j - 1/2). Face (axis, i, j) is its high face on that axis.
# Sides 1:4 = bottom, right, top, left, outward signs OUT, as in the package.
const OUT = (-1, 1, 1, -1)
sideface(k, i, j, N) = k == 1 ? (2, i, mod1(j - 1, N)) : k == 2 ? (1, i, j) : k == 3 ? (2, i, j) : (1, mod1(i - 1, N), j)
sidecell(k, i, j, N) = k == 1 ? (i, mod1(j - 1, N)) : k == 2 ? (mod1(i + 1, N), j) : k == 3 ? (i, mod1(j + 1, N)) : (mod1(i - 1, N), j)
shift(i, j, axis, m, N) = axis == 1 ? (mod1(i + m, N), j) : (i, mod1(j + m, N))
facecentre(axis, i, j) = axis == 1 ? (Float64(i), j - 0.5) : (i - 0.5, Float64(j))

"""
Arrays over (axis, i, j, p): aperture A, stored normal velocity u, exact face means `mean` and
products `prod` (leading index = component), test modes w (last index). Over (.., i, j, p): exact
cell-phase volume V and mean `ubar`, reconstruction Q (component, side), G, and Gram block B.
`far` cells carry the trivial average.
"""
function state(l::Layer; residual = :normal)
    N = l.N
    A, u = zeros(2, N, N, 2), zeros(2, N, N, 2)
    w, mean, prod = zeros(2, N, N, 2, 2), zeros(2, 2, N, N, 2), zeros(2, 2, N, N, 2)
    low = falses(2, N, N)                      # liquid at the low end of a cut face
    for j in 1:N, i in 1:N, axis in 1:2, p in 1:2
        c = facecentre(axis, i, j)
        lo, hi = wetinterval(l, c..., 3 - axis, p)
        hi - lo > 1.0e-13 || continue
        a = facemean(l, c..., axis, lo, hi, p)
        A[axis, i, j, p] = hi - lo
        mean[1, axis, i, j, p], mean[2, axis, i, j, p] = a[1], a[2]
        prod[1, axis, i, j, p], prod[2, axis, i, j, p] = a[3], a[4]
        u[axis, i, j, p] = a[axis]
        w[axis, i, j, p, 1], w[axis, i, j, p, 2] = a[5], a[6]
        p == 1 && (low[axis, i, j] = lo == -0.5)
    end
    V, ubar = zeros(N, N, 2), zeros(2, N, N, 2)
    Q, G, B = zeros(2, 4, N, N, 2), zeros(2, 2, N, N, 2), zeros(4, 4, N, N, 2)
    donors = Dict{NTuple{4, Int}, NTuple{3, Int}}()        # missing component (d, i, j, p) => face
    segments = _MimeticSegment{Float64}[]
    block, R, sides, lengths = zeros(16, 16), zeros(16, 2), zeros(Int, 16), zeros(16)
    for j in 1:N, i in 1:N
        for p in 1:2
            V[i, j, p], (ubar[1, i, j, p], ubar[2, i, j, p]) = cellmean(l, i - 0.5, j - 0.5, p)
        end
        empty!(segments)
        for k in 1:4
            f = sideface(k, i, j, N)
            start = (k <= 2) ? low[f...] : !low[f...]
            a = A[f..., 1] == 0 ? 0.0 : A[f..., 2] == 0 ? 1.0 : A[f..., 1]
            push!(segments, _MimeticSegment(k, a, 0 < a < 1 && start))
        end
        full = findfirst(p -> all(s -> s.aperture == (p == 1), segments), 1:2)
        if !isnothing(full)
            V[i, j, full] = 1.0
            for k in 1:4
                d = isodd(k) ? 2 : 1
                Q[d, k, i, j, full] = 0.5
                B[k, k, i, j, full] = 0.5
            end
            G[1, 1, i, j, full] = G[2, 2, i, j, full] = 1.0
            continue
        end
        point = _mimetic_pressure_point(segments, _MIMETIC_POINT_MARGIN; require_local = true)
        for p in 1:2
            m, ok = _mimetic_gram_block!(block, sides, lengths, R, segments, p, point...)
            closure = residual === :geometric ? (; lengths, phase = p, ex = point[3], ey = point[4]) : nothing
            g = view(G, :, :, i, j, p)
            m > 0 || continue
            xx, xy, yy, _ = gram!(g, block, R, sides, m, segments, ok, closure)
            for a in 1:m
                ka = sides[a]
                for b in 1:m
                    kb = sides[b]
                    B[ka, kb, i, j, p] = OUT[ka] * OUT[kb] * block[a, b]
                end
                x, y = R[a, 1], R[a, 2]
                Q[1, ka, i, j, p] = OUT[ka] * (xx * x + xy * y)
                Q[2, ka, i, j, p] = OUT[ka] * (xy * x + yy * y)
            end
            V[i, j, p] > 0 || continue
            for d in 1:2
                iszero(g[d, d]) || continue
                best, a = (0, 0, 0), 0.0
                for k in 1:4
                    c = sidecell(k, i, j, N)
                    for q in (3 - d, 5 - d)
                        f = sideface(q, c..., N)
                        A[f..., p] > a && ((best, a) = (f, A[f..., p]))
                    end
                end
                a > 0 && (donors[(d, i, j, p)] = best)
            end
        end
    end
    return (; l, N, A, u, w, mean, prod, V, ubar, Q, G, B, donors)
end

"Reconstructed cell velocities (component, i, j, p) of a face field."
function reconstruct(st, v)
    (; N, Q, donors) = st
    q = zeros(2, N, N, 2)
    for p in 1:2, j in 1:N, i in 1:N, k in 1:4
        x = v[sideface(k, i, j, N)..., p]
        q[1, i, j, p] += Q[1, k, i, j, p] * x
        q[2, i, j, p] += Q[2, k, i, j, p] * x
    end
    for ((d, i, j, p), f) in donors
        q[d, i, j, p] += v[f..., p]
    end
    return q
end

"Inertia form w' M u of one phase: Gram blocks, Q'(V - G)Q and the donor ties."
function inertia(st, w, u, qw, qu, p)
    (; N, A, V, G, B) = st
    total = tie = 0.0
    for j in 1:N, i in 1:N
        V[i, j, p] > 0 || any(k -> A[sideface(k, i, j, N)..., p] > 0, 1:4) || continue
        for a in 1:4, b in 1:4
            z = B[a, b, i, j, p]
            iszero(z) || (total += w[sideface(a, i, j, N)..., p] * z * u[sideface(b, i, j, N)..., p])
        end
        for a in 1:2, b in 1:2
            total += qw[a, i, j, p] * ((a == b) * V[i, j, p] - G[a, b, i, j, p]) * qu[b, i, j, p]
        end
        for axis in 1:2
            a = A[axis, i, j, p]
            0 < a < 0.5 || continue
            d = donor(st, axis, i, j, p)
            tie += (1 - 2a) * _TIE * (w[axis, i, j, p] - w[d..., p]) * (u[axis, i, j, p] - u[d..., p])
        end
    end
    return total, tie
end
const _TIE = 1.0                    # _MIMETIC_TIE_BETA of the package
"Donor of a tie: first ring with a larger aperture, then the second ring, then any wet neighbour."
function donor(st, axis, i, j, p)
    (; A, N) = st
    a = A[axis, i, j, p]
    ring(i, j) = ((axis, shift(i, j, axis, -1, N)...), (axis, shift(i, j, axis, 1, N)...),
        (axis, shift(i, j, 3 - axis, -1, N)...), (axis, shift(i, j, 3 - axis, 1, N)...))
    for bound in (a + 1.0e-12, 0.0)
        best, x = (0, 0, 0), bound
        for f in ring(i, j)
            f != (axis, i, j) && A[f..., p] > x && ((best, x) = (f, A[f..., p]))
        end
        x > bound && return best
        for g in ring(i, j), f in ring(g[2], g[3])
            f != (axis, i, j) && A[f..., p] > x && ((best, x) = (f, A[f..., p]))
        end
        x > bound && return best
    end
    error("isolated wet value")
end

median3(a, b, c) = max(min(a, b), min(max(a, b), c))
"""
Atoms of `_variance_flux_momentum` (src/two_phase/two_velocity/variance_flux.jl) per dt and density:
(; c, L, R, d, s, p) for K = c (X Y' - Y X'), X = e_L - e_R, Y = e_d - e_s.
With `limited`, |Phi| is replaced by its minimum over the three columns L, own, R of the same row
pair (zero if a neighbouring column has no such cut).
"""
function present(st; limited = false)
    (; l, N, A, u) = st
    atoms = NamedTuple[]
    function atom!(s, d, k, q, weight, p)
        L = (d[1], shift(d[2], d[3], d[1], -1, N)...)
        R = (d[1], shift(d[2], d[3], d[1], 1, N)...)
        weight > 0 && all(f -> A[f..., p] > 0, (d, k, L, R)) || return
        g, r = u[d..., p] - u[s..., p], u[k..., p] - u[d..., p]
        gh = A[s..., 3 - p] > 0 ? median3(0.0, g, u[d..., p] - u[s..., 3 - p]) : g
        gh == 0 && return
        beta = r * gh <= 0 ? q : clamp(q + (1 + q) * r / gh, q, 1.0)
        phi = q / (1 + q) * (beta^2 - 1) * gh^2
        phi == 0 || push!(atoms, (; c = weight * phi / 2g, L, R, d, s, p, phi = weight * phi))
        return
    end
    for j in 1:N, i in 1:N, axis in 1:2
        0 < A[axis, i, j, 1] < 1 || continue
        x, y = facecentre(axis, i, j)
        # Phase 2 lies on the high side of the tangent if rho grows along it; the second sheet flips it.
        rises = l.n[3 - axis] - slope(l, along(l, x, y)) * l.t[3 - axis] > 0
        abs(rho(l, x, y)) > l.P / 4 && (rises = !rises)
        for p in 1:2
            dir = rises == (p == 2) ? 1 : -1
            at(m) = (axis, shift(i, j, 3 - axis, m * dir, N)...)
            0 < A[at(-1)..., p] < 1 && continue
            s, d, k = at(0), at(1), at(2)
            As, Ad = A[s..., p], A[d..., p]
            0 < As <= Ad * (1 + 1.0e-13) || continue
            a1 = 1 - Ad + As
            if Ad < 1 - 1.0e-13
                A[k..., p] >= 1 - 1.0e-13 || continue
                atom!(s, d, k, a1, As / a1, p)
                atom!(d, k, at(3), Ad - As, (1 - Ad) / a1, p)
            else
                atom!(s, d, k, a1, As / a1, p)
            end
        end
    end
    limited || return atoms
    table = Dict((a.s, a.d, a.p) => a.phi for a in atoms)
    beside(f, m) = (f[1], shift(f[2], f[3], f[1], m, N)...)
    out = empty(atoms)
    for a in atoms
        phi = max(a.phi, (get(table, (beside(a.s, m), beside(a.d, m), a.p), 0.0) for m in (-1, 1))...)
        phi == 0 || push!(out, (; a..., c = a.c * phi / a.phi, phi))
    end
    return out
end
