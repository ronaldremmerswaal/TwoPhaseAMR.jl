# Shear layers on the interface that the mesh does not resolve.
#
# Every interface segment (the chord of a cut cell, or the wet part of a grid face at
# which a phase ends) carries one two-fluid Rayleigh layer. With z the distance into
# the phase,
#
#   u_l(z) = uI - T D_l / mu_l erf(z / D_l),   u_g(z) = uI + T D_g / mu_g erf(z / D_g)
#
# is the velocity along the segment: velocity and traction 2 T / sqrt(pi) are
# continuous for all parameters. uI, T, D_l, D_g are a weighted least-squares fit
# to the phase velocities of the cells near the segment. The model side of the fit
# applies the reconstruction Q of the scheme to exact aperture averages of the
# profile, so that a straight layer of any slope is reproduced exactly.

"""
    ShearLayerFit

Layer on one interface segment: chord midpoint `point`, unit `normal` from liquid
to gas, chord `length`, interface `velocity` along `layer_tangent(fit)`,
`amplitude[p]` and `thickness[p]` of `u = velocity + amplitude[p] erf(z / thickness[p])`
in phase `p` (1 liquid, 2 gas; `z` is the distance from the segment into the phase),
the interface `traction` (force per length of the gas on the liquid), the
`confidence` in `0..1` (amplitude and traction contain it already; zero where the
profile does not explain the data, extrapolates the velocity of the interface beyond
them or reaches its largest thickness) and the liquid and the gas cell at the segment
(`cells`, equal in a cut cell).
"""
struct ShearLayerFit
    point::NTuple{2, Float64}
    normal::NTuple{2, Float64}
    length::Float64
    velocity::Float64
    traction::Float64
    amplitude::NTuple{2, Float64}
    thickness::NTuple{2, Float64}
    confidence::Float64
    cells::NTuple{2, Int}
end

"Wet segment of slot `f + (p - 1) n` seen from fit `fit`: normalised weight and distances `za`, `zb` of its ends."
struct ShearLayerTrace
    slot::Int
    fit::Int
    weight::Float64
    za::Float64
    zb::Float64
end

"One phase of the local least-squares problem: cells (rows) as combinations of segment averages."
mutable struct _LayerData
    za::Vector{Float64}
    zb::Vector{Float64}
    slot::Vector{Int}
    row::Vector{Int}                # entries (row, segment, coefficient)
    segment::Vector{Int}
    coefficient::Vector{Float64}
    value::Vector{Float64}          # measured tangential cell velocity
    weight::Vector{Float64}
    shape::Vector{Float64}          # segment averages of erf and their derivative in log D
    change::Vector{Float64}
    mean::Vector{Float64}           # the same for the cells
    slope::Vector{Float64}
    reach::Float64                  # largest distance of the faces from the segment
end
_LayerData() = _LayerData(
    Float64[], Float64[], Int[], Int[], Int[], Float64[], Float64[], Float64[],
    Float64[], Float64[], Float64[], Float64[], Inf
)

mutable struct ShearLayerWorkspace
    fits::Vector{ShearLayerFit}
    traces::Vector{ShearLayerTrace}
    dry::Vector{ShearLayerTrace}    # dry slots that the interface may reach in a step
    shift::Vector{Float64}          # way of each segment along its normal in the step
    confidence::Vector{Float64}     # in the layers at every slot, for the slivers of the next geometry
    cells::NTuple{2, Vector{Int}}   # near cells of the current segment per phase
    stamp::Matrix{Int}
    total::Vector{Float64}          # weight sum per slot
    coverage::Vector{Float64}       # window sum per slot
    flags::Vector{Int8}             # end of every cut face at which the liquid lies
    data::NTuple{2, _LayerData}
    gather::SparseMatrixCSC{Float64, Int}   # reconstruction Q by cell row
    index::Vector{Int}
    velocity::Vector{Float64}       # Q u
    impulse::Vector{Float64}        # cell-phase momentum of the correction fluxes
    ends::NTuple{2, Vector{Float64}} # layer velocity of the slots at the start and the end
    carried::Vector{Float64}        # velocity of one layer on the slots as the transport takes it
    seen::Vector{Int}               # the fit for which it has been computed
    cellwise::Vector{Float64}       # Q x, for the stabilisation
    stress::LayerStress
end
ShearLayerWorkspace() = ShearLayerWorkspace(
    ShearLayerFit[], ShearLayerTrace[], ShearLayerTrace[], Float64[], Float64[], (Int[], Int[]), zeros(Int, 0, 0),
    Float64[], Float64[], Int8[], (_LayerData(), _LayerData()), spzeros(0, 0), Int[], Float64[],
    Float64[], (Float64[], Float64[]), Float64[], Int[], Float64[], LayerStress()
)

# ---------------------------------------------------------------- profile

@inline _erf(x::Float64) = ccall((:erf, Base.Math.libm), Float64, (Float64,), x)
const _INV_SQRT_PI = 1 / sqrt(pi)

"Antiderivative of erf that vanishes at 0."
@inline _erf_integral(x) = x * _erf(x) + _INV_SQRT_PI * expm1(-x^2)
"Antiderivative of erf^2."
@inline _erf2_integral(x) =
    (e = _erf(x); x * e^2 + 2_INV_SQRT_PI * exp(-x^2) * e - sqrt(2) * _INV_SQRT_PI * _erf(sqrt(2) * x))

"Average of erf over [a, b] (value at a == b)."
@inline function _erf_mean(a, b)
    d = b - a
    abs(d) < 1.0e-3 || return (_erf_integral(b) - _erf_integral(a)) / d
    m = (a + b) / 2
    return _erf(m) - d^2 / 6 * _INV_SQRT_PI * m * exp(-m^2)
end

"Average of erf^2 over [a, b] minus the square of the average of erf."
@inline function _erf_variance(a, b)
    d = b - a
    if abs(d) < 1.0e-3
        m = (a + b) / 2
        return (2_INV_SQRT_PI * exp(-m^2) * d)^2 / 12
    end
    return max((_erf2_integral(b) - _erf2_integral(a)) / d - _erf_mean(a, b)^2, 0.0)
end

"Average over [a, b] of x erf'(x)."
@inline function _erf_change(a, b)
    # int 2x/sqrt(pi) exp(-x^2) = -exp(-x^2)/sqrt(pi)
    d = b - a
    abs(d) < 1.0e-3 || return _INV_SQRT_PI * (exp(-a^2) - exp(-b^2)) / d
    m = (a + b) / 2
    return 2_INV_SQRT_PI * m * exp(-m^2)
end

"Antiderivative of x erf(x)."
@inline _erf_first(x) = (x^2 / 2 - 0.25) * _erf(x) + x * exp(-x^2) * _INV_SQRT_PI / 2

"First moment of erf about the middle of [a, b], divided by (b - a)^2."
@inline function _erf_moment(a, b)
    d = b - a
    m = (a + b) / 2
    abs(d) < 1.0e-3 && return d / 6 * _INV_SQRT_PI * exp(-m^2)
    return (_erf_first(b) - _erf_first(a) - m * (_erf_integral(b) - _erf_integral(a))) / d^2
end

"Unit tangent of the segment: the direction of the fitted velocity."
@inline layer_tangent(fit::ShearLayerFit) = (fit.normal[2], -fit.normal[1])
"Distance from the segment into phase `p` of the point at offset `(dx, dy)` from the chord midpoint."
@inline layer_distance(fit::ShearLayerFit, p, dx, dy) =
    (p == 1 ? -1.0 : 1.0) * (fit.normal[1] * dx + fit.normal[2] * dy)
"Average of the layer velocity over the distances `za..zb` in phase `p`, relative to the interface velocity."
@inline layer_excess(fit::ShearLayerFit, p, za, zb) =
    (D = fit.thickness[p]; fit.amplitude[p] * _erf_mean(za / D, zb / D))
"Average of the layer velocity over the distances `za..zb` in phase `p`."
@inline layer_mean(fit::ShearLayerFit, p, za, zb) = fit.velocity + layer_excess(fit, p, za, zb)
"Variance of the layer velocity over the distances `za..zb` in phase `p`."
@inline layer_variance(fit::ShearLayerFit, p, za, zb) =
    (D = fit.thickness[p]; fit.amplitude[p]^2 * _erf_variance(za / D, zb / D))
"Derivative of the layer velocity in phase `p` with respect to the distance from the interface."
@inline layer_gradient(fit::ShearLayerFit, p, z) =
    (D = fit.thickness[p]; 2_INV_SQRT_PI * fit.amplitude[p] / D * exp(-(z / D)^2))

# ---------------------------------------------------------------- geometry of the near cells

"Weight along the segment: one at the midpoint, zero at one cell; the weights of a unit lattice add up to one."
@inline _layer_window(s) = abs(s) < 1 ? cospi(s / 2)^2 : 0.0
# The chords of a straight interface are at most sqrt(2) cells long and follow each other:
# at every point of it their windows add up to cos^2(pi sqrt(2) / 4) = 0.197 or more.
const _LAYER_COVERAGE = 0.19
"Weight in the distance from the segment (in cells)."
@inline function _layer_reach(z)
    z < 0 && return max(0.0, 1 + 2z)
    return z <= 1 ? 1.0 : z >= 2.5 ? 0.0 : cospi((z - 1) / 3)^2
end
"""
Weight of a layer in the distance from the segment (in cells), zero where the search for its
cells ends. The fluxes of a straight layer balance in a cell between faces at different
distances, and beyond this weight they are those of the mesh. The difference between the two
acts as a force where the weight changes: it must not fade where the layer still varies on
the scale of a cell, and then slowly, over about the thickness of the layers for which it matters.
"""
@inline function _layer_extent(z)
    z < 0 && return max(0.0, 1 + 2z)
    return z <= 2.5 ? 1.0 : z >= _LAYER_REACH ? 0.0 : cospi((z - 2.5) / (2 * (_LAYER_REACH - 2.5)))^2
end
const _LAYER_REACH = 5.5

@inline _layer_offset(mesh, x, origin) = (
    _wrapped_delta(x[1] - origin[1], mesh.extent[1], mesh.periodic[1]),
    _wrapped_delta(x[2] - origin[2], mesh.extent[2], mesh.periodic[2]),
)

"The wet geometry `s` with `flags`, the end of every cut face at which the liquid lies (`_mimetic_face_sides!`)."
@inline _layer_geometry(s, flags) = merge(s, (; flags))

"Midpoint of the wet part of face slot `i` relative to the segment: distance (positive in the gas), arc length."
@inline function _wet_midpoint(s, fit::ShearLayerFit, i)
    n = length(s.mesh.faces)
    f, p = mod1(i, n), cld(i, n)
    face = s.mesh.faces[f]
    x = _layer_offset(s.mesh, face.center, fit.point)
    # The interface beside a cut face tells at which end of the face its phase lies.
    shift = (1 - s.apertures[i]) / 2 * s.topology.area[f]
    (p == 1) == (s.flags[f] == _MIMETIC_LIQUID_LOW) && (shift = -shift)
    x = face.axis == 1 ? (x[1], x[2] + shift) : (x[1] + shift, x[2])
    tangent = layer_tangent(fit)
    return fit.normal[1] * x[1] + fit.normal[2] * x[2], tangent[1] * x[1] + tangent[2] * x[2]
end

"""
Distances to segment `fit`, into the phase, of the ends of the wet part of face slot `i`.
A face cut by an interface that faces the same way as the segment is wet from that interface
on: the chords of one interface then agree on its distances, although their lines do not
pass through its cut. Any other face, such as one cut by the far side of a film, has the
distances of its wet part from the line of the segment.
"""
@inline function layer_range(s, fit::ShearLayerFit, i)
    n = length(s.mesh.faces)
    f, p = mod1(i, n), cld(i, n)
    across, a = fit.normal[3 - s.mesh.faces[f].axis], s.apertures[i]
    width = a * s.topology.area[f] * abs(across)
    _cut_by_segment(s, fit, f, a) && return 0.0, width
    z = (p == 1 ? -1.0 : 1.0) * _wet_midpoint(s, fit, i)[1]
    return z - width / 2, z + width / 2
end

# The interface that cuts the face faces the same way as the segment.
@inline function _cut_by_segment(s, fit::ShearLayerFit, f, a)
    across = fit.normal[3 - s.mesh.faces[f].axis]
    return a < 1 && (s.flags[f] == _MIMETIC_LIQUID_LOW ? across > 0 : across < 0)
end

"""
    layer_moved(s, fit, i, d) -> za, zb, share

Wet part of face slot `i` after the layer of `fit` has moved by `d` into the phase of the
slot: the distances of its ends and the wet share of the face. The interfaces move with
the layer, the ends of the face do not. A dry slot lies at the distances of its whole
face. `d = 0` gives `layer_range` and the aperture.
"""
@inline function layer_moved(s, fit::ShearLayerFit, i, d)
    n = length(s.mesh.faces)
    f, p = mod1(i, n), cld(i, n)
    face, a = s.mesh.faces[f], s.apertures[i]
    along = s.topology.area[f] * abs(fit.normal[3 - face.axis])     # distances the face spans
    if a > 0
        za, zb = layer_range(s, fit, i)
        iszero(d) && return za, zb, a
    else
        iszero(d) && return 0.0, 0.0, 0.0
        z = layer_distance(fit, p, _layer_offset(s.mesh, face.center, fit.point)...)
        za, zb = z - along / 2, z + along / 2
    end
    near = a > 0 && _cut_by_segment(s, fit, f, a)
    # ends of the face, and the far side of a film where that cuts it
    lo = near ? zb - along : za
    far = 0 < a < 1 && !near ? zb : Inf
    z0 = max(lo + d, a > 0 && !near ? min(za, 0.0) : 0.0)
    z1 = max(min(lo + along + d, far), z0)
    share = along > 1.0e-12s.topology.area[f] ? clamp((z1 - z0) / along, 0.0, 1.0) :
        Float64(lo + d > 0)
    return z0, z1, share
end

"Flow of layer velocity about the middle of the wet part of slot `i` with the range of `layer_moved`."
@inline function _layer_moment(s, fit::ShearLayerFit, i, za, zb, share)
    n = length(s.mesh.faces)
    f, p = mod1(i, n), cld(i, n)
    axis = s.mesh.faces[f].axis
    # the distance into the phase grows or falls along the face
    k = (p == 1 ? -1.0 : 1.0) * fit.normal[3 - axis]
    D = fit.thickness[p]
    return layer_tangent(fit)[axis] * sign(k) * (share * s.topology.area[f])^2 *
        fit.amplitude[p] * _erf_moment(za / D, zb / D)
end

@inline function _layer_cell_ref(mesh, c)
    nx, ny = mesh.block_size
    b, r = divrem(c - 1, nx * ny)
    return CellRef(b + 1, r % nx + 1, r ÷ nx + 1)
end

"Centroid of phase `p` in cell `c`, relative to `origin`."
function _layer_centroid(s, field, c, p, origin)
    ref = _layer_cell_ref(s.mesh, c)
    x = _layer_offset(s.mesh, cellcenter(s.mesh, ref.block, ref.i, ref.j), origin)
    fraction = _conditional_fraction(field, ref)
    0 < fraction < 1 || return x
    open, liquid, _ = _cell_phase_geometry(field, ref)
    part = p == 1 ? liquid : open .- liquid
    part[1] > 0 || return x
    h = s.topology.spacing[c]
    return x[1] + h * part[2] / part[1], x[2] + h * part[3] / part[1]
end

# Cells of phase p near the segment that are connected to it through wet faces
# of that phase: never across another interface or a solid.
function _layer_cells!(work, s, segment, seed, k)
    (; point, normal) = segment
    fit = ShearLayerFit(point, normal, 0.0, 0.0, 0.0, (0.0, 0.0), (1.0, 1.0), 1.0, (0, 0))
    t = s.topology
    n = length(s.mesh.faces)
    for p in 1:2
        cells = empty!(work.cells[p])
        c0 = seed[p]
        c0 > 0 && s.V[c0, p] > 0 || continue
        h = t.spacing[c0]
        push!(cells, c0)
        work.stamp[c0, p] = k
        i = 0
        while i < length(cells)
            c = cells[i += 1]
            for q in 1:4, f in (t.sides[q, c], t.second[q, c])
                f > 0 && s.apertures[f + (p - 1) * n] > 0 || continue
                j = t.face_cells[1, f] == c ? t.face_cells[2, f] : t.face_cells[1, f]
                work.stamp[j, p] != k && s.V[j, p] > 0 || continue
                ref = _layer_cell_ref(s.mesh, j)
                x = _layer_offset(s.mesh, cellcenter(s.mesh, ref.block, ref.i, ref.j), point)
                z = layer_distance(fit, p, x...)
                -1.5h <= z <= _LAYER_REACH * h && abs(normal[2] * x[1] - normal[1] * x[2]) <= 2h || continue
                work.stamp[j, p] = k
                push!(cells, j)
            end
        end
    end
    return work.cells
end

# ---------------------------------------------------------------- fit

# Tangential velocity of the near cells and the segment averages it is made of.
# Qt holds the reconstruction by cell row.
function _layer_data!(work, s, field, Qt, segment)
    (; point, normal) = segment
    fit = ShearLayerFit(point, normal, 0.0, 0.0, 0.0, (0.0, 0.0), (1.0, 1.0), 1.0, (0, 0))
    tangent = layer_tangent(fit)
    n = length(s.mesh.faces)
    count = 0
    for p in 1:2
        d = work.data[p]
        for v in (d.za, d.zb, d.slot, d.row, d.segment, d.coefficient, d.value, d.weight)
            empty!(v)
        end
        d.reach = 0.0
        for c in work.cells[p]
            h = s.topology.spacing[c]
            x = _layer_centroid(s, field, c, p, point)
            z = layer_distance(fit, p, x...) / h
            share = s.V[c, p] / h^2 * _layer_window((tangent[1] * x[1] + tangent[2] * x[2]) / h)
            w = share * _layer_reach(z)
            w > 1.0e-14 || continue
            push!(d.weight, w)
            r = length(d.weight)
            value = far = 0.0
            for e in 1:2
                row = _aperture_row(c, p, e)
                value += tangent[e] * work.velocity[row]
                for k in nzrange(Qt, row)
                    i = rowvals(Qt)[k]
                    q = tangent[e] * nonzeros(Qt)[k] * tangent[s.mesh.faces[mod1(i, n)].axis]
                    iszero(q) && continue
                    j = findfirst(==(i), d.slot)
                    if isnothing(j)
                        push!(d.slot, i)
                        j = length(d.slot)
                        za, zb = layer_range(s, fit, i)
                        push!(d.za, za); push!(d.zb, zb)
                    end
                    push!(d.row, r); push!(d.segment, j); push!(d.coefficient, q)
                    far = max(far, d.zb[j])
                end
            end
            push!(d.value, value)
            # How far the phase goes beside the segment, as far as the data show: to the far
            # end of the faces of its cells. A sliver, or a cell behind the segment, counts
            # by its share.
            d.reach = max(d.reach, min(1.0, 10share * min(1.0, 1 + 2z)) * far)
        end
        isempty(d.weight) && return false
        resize!(d.shape, length(d.slot)); resize!(d.change, length(d.slot))
        resize!(d.mean, length(d.weight)); resize!(d.slope, length(d.weight))
        count += length(d.weight)
    end
    return count >= 4
end

function _layer_shape!(d::_LayerData, D)
    @inbounds for j in eachindex(d.slot)
        a, b = d.za[j] / D, d.zb[j] / D
        d.shape[j] = _erf_mean(a, b)
        d.change[j] = -_erf_change(a, b)
    end
    fill!(d.mean, 0.0); fill!(d.slope, 0.0)
    @inbounds for k in eachindex(d.row)
        d.mean[d.row[k]] += d.coefficient[k] * d.shape[d.segment[k]]
        d.slope[d.row[k]] += d.coefficient[k] * d.change[d.segment[k]]
    end
    return
end

# Residual of the fit and its gradient at u = log D_g and v = log D_l - ratio (equal for
# layers of one age) after elimination of the linear parameters uI and T.
function _layer_objective(data, mu, ratio, prior, u, v)
    D = (exp(v + ratio), exp(u))
    scale = D[1] / mu[1] + D[2] / mu[2]
    S = Sb = Sbb = Su = Sbu = 0.0
    for p in 1:2
        d = data[p]
        _layer_shape!(d, D[p])
        g = (p == 1 ? -1.0 : 1.0) * D[p] / mu[p] / scale
        @inbounds for r in eachindex(d.weight)
            w, b, value = d.weight[r], g * d.mean[r], d.value[r]
            S += w; Sb += w * b; Sbb += w * b^2; Su += w * value; Sbu += w * b * value
        end
    end
    det = S * Sbb - Sb^2
    T = det > 0 ? (S * Sbu - Sb * Su) / det : 0.0
    uI = (Su - T * Sb) / S
    value = prior * (v - u)^2
    gu, gv = -2prior * (v - u), 2prior * (v - u)
    for p in 1:2
        d = data[p]
        g = (p == 1 ? -1.0 : 1.0) * D[p] / mu[p] / scale
        # d log(D_p / scale) / dv = -d log(D_p / scale) / du: the share of the other phase
        share = p == 1 ? D[2] / mu[2] / scale : -D[1] / mu[1] / scale
        @inbounds for r in eachindex(d.weight)
            e = d.value[r] - uI - T * g * d.mean[r]
            value += d.weight[r] * e^2
            q = -2d.weight[r] * e * T * g
            gu += q * ((p == 2 ? d.slope[r] : 0.0) - share * d.mean[r])
            gv += q * (share * d.mean[r] + (p == 1 ? d.slope[r] : 0.0))
        end
    end
    return value, gu, gv, uI, T / scale, D
end

"Smooth step from 0 at `x <= 0` to 1 at `x >= 1`."
@inline _fade(x) = (c = clamp(x, 0.0, 1.0); c^2 * (3 - 2c))

# Step of x = (u, v) in the box lo..hi: Newton, and 0.3 down the gradient where the second
# derivative is not positive. A variable on a bound stays there while the gradient or the
# step leads out.
function _layer_step(x, g, huu, huv, hvv, lo, hi)
    outward(i, d) = d < 0 && x[i] <= lo[i] + 1.0e-9 || d > 0 && x[i] >= hi[i] - 1.0e-9
    free_u, free_v = !outward(1, -g[1]), !outward(2, -g[2])
    det = huu * hvv - huv^2
    if free_u && free_v && huu > 0 && det > 0
        d = (-(hvv * g[1] - huv * g[2]) / det, -(huu * g[2] - huv * g[1]) / det)
        free_u, free_v = !outward(1, d[1]), !outward(2, d[2])
        free_u && free_v && return d
    end
    return (
        !free_u ? 0.0 : huu > 0 ? -g[1] / huu : -copysign(0.3, g[1]),
        !free_v ? 0.0 : hvv > 0 ? -g[2] / hvv : -copysign(0.3, g[2]),
    )
end

# Least squares in uI and T, and in x = (log D_g, log D_l - ratio) a scan along layers of
# one age followed by Newton, each thickness between its own bounds. No thickness is above
# 20 h, nor above 10 times the reach of the data of its phase: a thicker profile is nearly
# straight where it was measured, and its amplitude is far from anything in the data. Data
# that fill the reach of the fit end at least 2 h from the segment. The phase means
# do not show how thin a layer inside one cell is: no thickness is below
# sqrt(4 nu h / |slip|), at least as old as the passage of a cell at the slip velocity,
# unless that is above the upper bound. A layer at its upper bound is no layer.
function _layer_solve(data, mu, nu, h)
    sums = map(d -> (sum(d.weight), sum(r -> d.weight[r] * d.value[r], eachindex(d.weight))), data)
    S, Su = sums[1] .+ sums[2]
    mean = Su / S
    slip = abs(sums[2][2] / sums[2][1] - sums[1][2] / sums[1][1])
    spread = scale = 0.0
    low, high = Inf, -Inf       # of the data
    for d in data, r in eachindex(d.weight)
        spread += d.weight[r] * (d.value[r] - mean)^2
        scale = max(scale, abs(d.value[r]))
        # The value of a sliver is an extrapolation of its faces and may be anything: a cell
        # with less than a tenth of the weight of a full one widens the range only by that share.
        value = mean + min(1.0, 10d.weight[r]) * (d.value[r] - mean)
        low, high = min(low, value), max(high, value)
    end
    spread > (64eps() * scale)^2 * S && data[1].reach > 0 && data[2].reach > 0 || return nothing
    ratio = log(nu[1] / nu[2]) / 2
    prior = 1.0e-3 * spread
    widest = map(d -> log(min(20.0h, 10d.reach)), data)
    hi = (widest[2], widest[1] - ratio)
    lo = min.(log(4nu[2] * h / slip) / 2, hi)
    fit(x) = _layer_objective(data, mu, ratio, prior, x[1], x[2])
    steps = 24
    first_age, last_age = minimum(lo), maximum(hi)
    best, x = Inf, lo
    for i in 0:steps
        z = clamp.(first_age + (last_age - first_age) * i / steps, lo, hi)
        value = fit(z)[1]
        value < best * (1 - 1.0e-12) && ((best, x) = (value, z))
    end
    e = 1.0e-4
    value, gu, gv, uI, T, D = fit(x)
    for _ in 1:40
        up, um = fit((x[1] + e, x[2])), fit((x[1] - e, x[2]))
        vp, vm = fit((x[1], x[2] + e)), fit((x[1], x[2] - e))
        huu, hvv = (up[2] - um[2]) / 2e, (vp[3] - vm[3]) / 2e
        huv = (up[3] - um[3] + vp[2] - vm[2]) / 4e
        d = _layer_step(x, (gu, gv), huu, huv, hvv, lo, hi)
        # at most 0.5 in a logarithm, and not beyond a bound
        room = map((x, d, lo, hi) -> d < 0 ? (lo - x) / d : d > 0 ? (hi - x) / d : Inf, x, d, lo, hi)
        t = min(1.0, 0.5 / maximum(abs, d), minimum(room))
        accepted, moved = false, 0.0
        for _ in 1:8
            next = clamp.(x .+ t .* d, lo, hi)
            trial = fit(next)
            if trial[1] <= value
                accepted, moved = true, maximum(abs, next .- x)
                x = next
                value, gu, gv, uI, T, D = trial
                break
            end
            t /= 2
        end
        accepted && moved > 1.0e-9 || break
    end
    # Fade out where the profile does not explain the data (reversed or oscillating
    # shear), extrapolates the velocity of the interface beyond them, or is as thick as
    # it may be: those velocities belong to the bulk scheme.
    unexplained = (value - prior * (x[2] - x[1])^2) / spread
    overshoot = max(low - uI, uI - high, 0.0)
    within = overshoot > 0 ? _fade(1 - overshoot / (0.1 * (high - low))) : 1.0
    confidence = _fade(1 - unexplained / 0.1) * within * _fade(minimum(hi .- x) / 0.1)
    return uI, T, D, confidence
end

# ---------------------------------------------------------------- all layers

# Vector area of the interface in cut cell `c`, from liquid to gas: the surface of
# the gas in a cell is closed, walls included. The chords of neighbouring cells need
# not meet; the areas of the faces add up over cells.
function _layer_area(s, field, c)
    t, n = s.topology, length(s.mesh.faces)
    area = (0.0, 0.0)
    for q in 1:4, f in (t.sides[q, c], t.second[q, c])
        if f > 0
            side = t.face_cells[1, f] == c ? 1.0 : -1.0
            wet = s.apertures[n + f]
            if insorted(f, s.grid)
                # The interface lies on the face: gas if the liquid is on the other side.
                i, j = t.face_cells[1, f], t.face_cells[2, f]
                wet = (s.V[i, 1] > 0 ? j : i) == c ? 1.0 : 0.0
            end
            axis, flux = s.mesh.faces[f].axis, side * wet * t.area[f]
        elseif f < 0
            wall = s.mesh.boundary_faces[-f]
            axis, flux = wall.axis, wall.side * _phase_boundary_face_apertures(field, -f)[2] * wall.area
        else
            continue
        end
        area = axis == 1 ? (area[1] + flux, area[2]) : (area[1], area[2] + flux)
    end
    return area
end

"""
    shear_layers!(work, s, field, u, density, viscosity) -> work

Fit the layer of every interface segment to the phase velocities `u` on the face
slots of the wet geometry `s`. `work.fits`
holds the layers, `work.traces` the wet face segments near them with normalised
weights: a quantity of face slot `i` is the sum over its traces of
`weight * value(fits[fit], za, zb)`. The weights fall to zero 5.5 cells from the
interface. Without shear, viscosity or enough cells there is no layer.
"""
function shear_layers!(work::ShearLayerWorkspace, wet, field, u, density, viscosity)
    empty!(work.fits); empty!(work.traces); empty!(work.dry)
    s = _layer_geometry(wet, _mimetic_face_sides!(work.flags, field, wet.topology, wet.apertures))
    Qt = work.gather = _cmdgfm_transpose!(work.gather, s.Q, work.index)
    all(>(0), viscosity) || return work
    n, nc = length(s.mesh.faces), size(s.V, 1)
    size(work.stamp, 1) == nc || (work.stamp = zeros(Int, nc, 2))
    fill!(work.stamp, 0)
    fill!(resize!(work.total, 2n), 0.0)
    fill!(resize!(work.coverage, 2n), 0.0)
    fill!(resize!(work.index, 2n), 0)
    mul!(resize!(work.velocity, 4nc), s.Q, u)
    nu = viscosity ./ density
    id = 0
    function segment!(point, normal, chord, seed, traced = true)
        id += 1
        _layer_cells!(work, s, (; point, normal), seed, id)
        _layer_data!(work, s, field, Qt, (; point, normal)) || return
        h = s.topology.spacing[maximum(seed)]
        solution = _layer_solve(work.data, viscosity, nu, h)
        isnothing(solution) && return
        uI, T, D, confidence = solution
        T *= confidence
        fit = ShearLayerFit(
            point, normal, chord, uI, 2_INV_SQRT_PI * T,
            (-T * D[1] / viscosity[1], T * D[2] / viscosity[2]), D, confidence, seed
        )
        push!(work.fits, fit)
        traced && _layer_traces!(work, s, fit, length(work.fits), id, h)
        return
    end
    for c in 1:nc
        s.V[c, 1] > 0 && s.V[c, 2] > 0 || continue
        ref = _layer_cell_ref(s.mesh, c)
        _, _, chord = _cell_phase_geometry(field, ref)
        hypot(chord...) > 0 || continue
        (x, y), normal = WetProjection.contact_chord(field, ref)
        h = s.topology.spacing[c]
        area = _layer_area(s, field, c)
        len = area[1] * normal[1] + area[2] * normal[2]
        len > 1.0e-6h || continue
        center = cellcenter(s.mesh, ref.block, ref.i, ref.j)
        segment!((center[1] + h * x, center[2] + h * y), normal, len, (c, c))
    end
    # Where a phase ends at a face, the interface lies on the wet part of that face: on
    # all of it between pure cells, on a part next to a sliver below the floor of the
    # volume fraction. Without that part the interface would lose length, and the layer
    # traction with it, however small the wave that crosses the grid line. Such a part
    # adds its traction only: the faces near it take their layer from the longer segments
    # beside it, because the part lies on a face and would outweigh them there.
    for slot in s.wet
        f, p = mod1(slot, n), cld(slot, n)
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        (s.V[i, p] > 0) == (s.V[j, p] > 0) && continue
        whole = insorted(f, s.grid)
        whole && p == 2 && continue     # the liquid slot has added this face
        h = s.topology.area[f]
        len = whole ? h : s.apertures[slot] * h
        len > 1.0e-6h || continue
        face = s.mesh.faces[f]
        up = (s.V[i, p] > 0) == (p == 1)
        side = up ? 1.0 : -1.0
        normal = face.axis == 1 ? (side, 0.0) : (0.0, side)
        segment!(face.center, normal, len, up ? (i, j) : (j, i), whole)
    end
    for traces in (work.traces, work.dry), (k, trace) in pairs(traces)
        # A face that the segments barely reach takes only a part of their layer.
        w = trace.weight / work.total[trace.slot] * min(1.0, work.coverage[trace.slot] / _LAYER_COVERAGE)
        z = (trace.za + trace.zb) / 2
        f = mod1(trace.slot, n)
        # A dry slot counts as at the interface: it becomes wet there.
        s.apertures[trace.slot] > 0 || (z = max(z, 0.0))
        traces[k] = ShearLayerTrace(
            trace.slot, trace.fit, w * _layer_extent(z / s.topology.area[f]), trace.za, trace.zb
        )
    end
    return work
end

# Wet faces of the near cells whose segments lie beside the chord of the fit.
function _layer_traces!(work, s, fit, k, id, h)
    t = s.topology
    n = length(s.mesh.faces)
    for p in 1:2, c in work.cells[p], q in 1:4, f in (t.sides[q, c], t.second[q, c])
        f > 0 || continue
        slot = f + (p - 1) * n
        s.apertures[slot] > 0 || continue
        # Visit a face once: from its minus cell if that is a near cell.
        minus = t.face_cells[1, f]
        minus == c || work.stamp[minus, p] != id || continue
        za, zb = layer_range(s, fit, slot)
        # Between two interfaces the near one dominates, by far: the other one tells
        # only the velocity between them and must not dilute the layer.
        z = (za + zb) / 2h
        window = _layer_window(_wet_midpoint(s, fit, slot)[2] / h)
        w = fit.length * window * _layer_extent(z) / (z^2 + 0.01)^2
        w > 1.0e-14 * h || continue
        work.total[slot] += w
        work.coverage[slot] += window
        push!(work.traces, ShearLayerTrace(slot, k, w, za, zb))
    end
    _layer_dry_traces!(work, s, fit, k, id, h)
    return
end

# Dry slots on the faces of the near cells and their neighbours whose whole face lies ahead
# of the segment within one cell: those that the interface can wet in a step.
function _layer_dry_traces!(work, s, fit, k, id, h)
    t = s.topology
    n = length(s.mesh.faces)
    tangent = layer_tangent(fit)
    for p in 1:2, c in work.cells[p], q in 1:4, f in (t.sides[q, c], t.second[q, c])
        f > 0 || continue
        next = t.face_cells[1, f] == c ? t.face_cells[2, f] : t.face_cells[1, f]
        for r in 1:4, g in (t.sides[r, next], t.second[r, next])
            g > 0 || continue
            slot = g + (p - 1) * n
            iszero(s.apertures[slot]) && work.index[slot] != id || continue
            work.index[slot] = id
            face = s.mesh.faces[g]
            x = _layer_offset(s.mesh, face.center, fit.point)
            z = layer_distance(fit, p, x...)
            half = t.area[g] * abs(fit.normal[3 - face.axis]) / 2
            -h < z + half <= 1.0e-8h || continue
            window = _layer_window((tangent[1] * x[1] + tangent[2] * x[2]) / h)
            weight = fit.length * window / 0.01^2
            weight > 1.0e-14h || continue
            work.total[slot] += weight
            work.coverage[slot] += window
            push!(work.dry, ShearLayerTrace(slot, k, weight, z - half, z + half))
        end
    end
    return
end

"""
    layer_flow!(flow, work, s) -> flow

Volume of phase `p` per time that the fitted layers move through every face relative to
the interface: what `flow[p]` lacks of the flow of the phase moves with the interface.
"""
function layer_flow!(flow, work::ShearLayerWorkspace, s)
    foreach(x -> fill!(x, 0.0), flow)
    n = length(s.mesh.faces)
    for trace in work.traces
        fit = work.fits[trace.fit]
        f, p = mod1(trace.slot, n), cld(trace.slot, n)
        flow[p][f] += trace.weight * s.apertures[trace.slot] * s.topology.area[f] *
            layer_tangent(fit)[s.mesh.faces[f].axis] * layer_excess(fit, p, trace.za, trace.zb)
    end
    return flow
end

"""
Velocity difference of the layers between slot `i` and its partner `j` for each
pair `(i, j, stiffness)`, zero without a layer. Every fit gives the difference of
its own profile, in which a uniform velocity cancels.
"""
function layer_differences!(values, work::ShearLayerWorkspace, wet, pairs)
    s = _layer_geometry(wet, work.flags)
    n = length(s.mesh.faces)
    index = fill!(resize!(work.index, 2n), 0)
    for (k, (i, _)) in enumerate(pairs)
        index[i] = k
    end
    fill!(resize!(values, length(pairs)), 0.0)
    total = fill!(resize!(work.total, length(pairs)), 0.0)
    for trace in work.traces
        k = index[trace.slot]
        k > 0 || continue
        fit, p = work.fits[trace.fit], cld(trace.slot, n)
        values[k] += trace.weight * layer_tangent(fit)[s.mesh.faces[mod1(trace.slot, n)].axis] *
            (layer_excess(fit, p, trace.za, trace.zb) - layer_excess(fit, p, layer_range(s, fit, pairs[k][2])...))
        total[k] += trace.weight
    end
    for k in eachindex(values)
        total[k] > 0 && (values[k] /= total[k])
    end
    return values
end

"""
    layer_shifts!(work, s, velocity, dt)

Way of every segment along its normal in `dt`, from the velocity of the interface on the
faces of its cells, zero on a wall.
"""
function layer_shifts!(work::ShearLayerWorkspace, s, velocity, dt)
    t = s.topology
    resize!(work.shift, length(work.fits))
    for (k, fit) in pairs(work.fits)
        x = y = 0.0
        nx = ny = 0
        # the two cells of a segment on a face, or the cut cell twice
        for c in fit.cells, q in 1:4, f in (t.sides[q, c], t.second[q, c])
            iszero(f) && continue
            v = f > 0 ? velocity[f] : 0.0
            if iseven(q)
                x += v
                nx += 1
            else
                y += v
                ny += 1
            end
        end
        work.shift[k] = dt * (fit.normal[1] * x / max(nx, 1) + fit.normal[2] * y / max(ny, 1))
    end
    return work.shift
end

"Confidence in the layers at each of the `n` slots, zero without a layer."
function layer_confidence!(work::ShearLayerWorkspace, n)
    fill!(resize!(work.confidence, n), 0.0)
    for trace in work.traces
        work.confidence[trace.slot] += trace.weight * work.fits[trace.fit].confidence
    end
    return work.confidence
end

# The way of the segment of a trace into the phase of its slot.
@inline _layer_way(work, trace, p) = (p == 1 ? 1.0 : -1.0) * work.shift[trace.fit]

# Layer velocity of slot `i` of segment `fit` at the start and after the way `d`, projected
# on the face. A slot that is dry at one end takes the value of the other.
@inline function _layer_end_values(s, fit, i, d)
    n = length(s.mesh.faces)
    p = cld(i, n)
    za0, zb0, a0 = layer_moved(s, fit, i, 0.0)
    za1, zb1, a1 = layer_moved(s, fit, i, d)
    t = layer_tangent(fit)[s.mesh.faces[mod1(i, n)].axis]
    v0 = a0 > 0 ? t * layer_excess(fit, p, za0, zb0) : 0.0
    v1 = a1 > 0 ? t * layer_excess(fit, p, za1, zb1) : v0
    return a0 > 0 ? v0 : v1, v1
end

# Velocity of the layer of `trace` in the cell of row `r`, at the times at which the transport
# takes the velocities of the faces (`mid_t`: its reconstruction, transposed; `old`, `new`: the
# inertia of the two ends).
function _carried_layer!(work, s, trace, mid_t, r, old, new)
    u = 0.0
    for k in nzrange(mid_t, r)
        slot = rowvals(mid_t)[k]
        if work.seen[slot] != trace.fit
            way = _layer_way(work, trace, cld(slot, length(s.mesh.faces)))
            v0, v1 = _layer_end_values(s, work.fits[trace.fit], slot, way)
            work.carried[slot] = _aperture_centred(old, new, slot) ? (v0 + v1) / 2 : v1
            work.seen[slot] = trace.fit
        end
        u += nonzeros(mid_t)[k] * work.carried[slot]
    end
    return u
end

# Layer velocities of all slots at the start and at the end of the step.
function _layer_ends!(work, s)
    n = length(s.mesh.faces)
    start, finish = work.ends
    fill!(resize!(start, 2n), 0.0)
    fill!(resize!(finish, 2n), 0.0)
    for traces in (work.traces, work.dry), trace in traces
        v0, v1 = _layer_end_values(s, work.fits[trace.fit], trace.slot, _layer_way(work, trace, cld(trace.slot, n)))
        start[trace.slot] += trace.weight * v0
        finish[trace.slot] += trace.weight * v1
    end
    return start, finish
end

"""
    layer_transport!(rhs, work, old, new, flux, density, dt, columns) -> rhs

Add the momentum that the layers have beyond the transport by the mesh from `old` to `new`,
with the layers moving by `work.shift`: `shear_layer_impulse!` and `layer_motion!`. `flux[p]`
are the phase volumes that cross the faces, `columns` the maps of the transport.
"""
function layer_transport!(rhs, work::ShearLayerWorkspace, old, new, flux, density, dt, columns)
    s = _layer_geometry(old.s, work.flags)
    _layer_ends!(work, s)
    impulse = shear_layer_impulse!(work, s, flux, density, dt, columns, old.metric, new.metric)
    # the map with the cells that a flux only passes through, as the transport has it
    mul!(rhs, columns.mid_t, impulse, 1.0, 1.0)
    return layer_motion!(rhs, work, s, old.metric, new.metric, new.s.Q, columns)
end

"""
    shear_layer_impulse!(work, s, flux, density, dt, columns, old, new) -> impulse

Momentum that the layers add to the transport by the mesh, per cell row. Through a wet
segment S with face normal n_f the exact momentum is

  rho int_S u (u . n_f) = rho (Phi <u>_S + |S| (t . n_f) var_S(u) t),

both with the layer at the middle of the step, while the mesh carries the velocities that the
layer has in the cells of `WetTransport.carried`. Phi contains the flow of the layer at the start of
the step. What it gains until the middle closes around every cell part and moves no volume,
but it carries the velocity on the face. The cell velocity of the reconstruction differs from
the mean over the cell by the first moments of the flows through the faces,
`int (s - s_mid) u . n_f ds` along the face: their change is a flux as well. The difference
is a flux of the layer alone. It is conservative, Galilean invariant and zero without shear.
"""
function shear_layer_impulse!(work::ShearLayerWorkspace, s, flux, density, dt, columns, old, new)
    (; mid_t, full) = columns
    n = length(s.mesh.faces)
    impulse = fill!(resize!(work.impulse, size(mid_t, 2)), 0.0)
    fill!(resize!(work.seen, 2n), 0)
    resize!(work.carried, 2n)
    for traces in (work.traces, work.dry), trace in traces
        fit = work.fits[trace.fit]
        f, p = mod1(trace.slot, n), cld(trace.slot, n)
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        axis, a = s.mesh.faces[f].axis, s.apertures[trace.slot]
        d = _layer_way(work, trace, p)
        tangent = layer_tangent(fit)
        F = flux[p][f] * density[p]
        za, zb, share = layer_moved(s, fit, trace.slot, d / 2)
        mean = layer_excess(fit, p, za, zb)
        gained = share * mean - (a > 0 ? a * layer_excess(fit, p, trace.za, trace.zb) : 0.0)
        stress = dt * density[p] * s.topology.area[f] * tangent[axis] * (share * layer_variance(fit, p, za, zb) + gained * mean)
        za1, zb1, share1 = layer_moved(s, fit, trace.slot, d)
        before = a > 0 ? _layer_moment(s, fit, trace.slot, trace.za, trace.zb, a) : 0.0
        moment = density[p] * ((share1 > 0 ? _layer_moment(s, fit, trace.slot, za1, zb1, share1) : 0.0) - before)
        for e in 1:2
            rows = _aperture_row(i, p, e), _aperture_row(j, p, e)
            # A flux moves momentum between two cells that the transport sees. The rounding error
            # of a flux gives an empty cell a velocity, but nothing to carry it.
            any(r -> isempty(nzrange(mid_t, r)) || iszero(old.mass[r]) && iszero(new.mass[r]), rows) && continue
            m = (F * mean + stress) * tangent[e] + (e == 3 - axis ? moment : 0.0)
            for (r, x) in WetTransport.carried(s, full, flux, f, p, e)
                iszero(x) || (m -= x * _carried_layer!(work, s, trace, mid_t, r, old.M, new.M))
            end
            impulse[rows[1]] -= trace.weight * m
            impulse[rows[2]] += trace.weight * m
        end
    end
    return impulse
end

"""
    layer_motion!(rhs, work, s, old, new, new_Q, columns) -> rhs

Two changes of the momentum of the faces that a moving layer makes without a flux.

The metric is `M = Q' m Q + R`. The stabilisation `R` acts on the unseen part of the face data,
and the face means of an inclined layer have such a part. It changes with the moving layer. The
transport tests the momentum of a full cell with `WetTransport.widened`: `R` is what is left.

Where the wet parts change, so does the reconstruction, from Q0 to Q1. Tested with a velocity
v, the momentum of a cell changes by `(m1 P1 - m0 P0) . (Q0 + Q1) v / 2` plus
`(m0 P0 + m1 P1) / 2 . (Q1 - Q0) v`. The first is the balance of the fluxes. For the second the
transport takes the velocities at the end of the step on both cuts, which for a layer that moves
is wrong by half its change during the step.

Both vanish for uniform velocities: the momentum of a phase does not change.
"""
function layer_motion!(rhs, work::ShearLayerWorkspace, s, old, new, new_Q, columns)
    start, finish = work.ends
    (; mid_t, change_t, full) = columns
    row(A, r, x) = sum(k -> nonzeros(A)[k] * x[rowvals(A)[k]], nzrange(A, r); init = 0.0)
    for r in axes(change_t, 2)
        isempty(nzrange(change_t, r)) && continue
        m0, m1 = old.mass[r], new.mass[r]
        middle, turned = row(mid_t, r, finish), row(change_t, r, finish)
        P0 = row(mid_t, r, start) - row(change_t, r, start) / 2
        P1 = middle + turned / 2
        late = (m0 + m1) / 2 * middle + (m1 - m0) / 8 * turned      # what the transport takes
        for k in nzrange(change_t, r)
            rhs[rowvals(change_t)[k]] += nonzeros(change_t)[k] * ((m0 * P0 + m1 * P1) / 2 - late)
        end
    end
    # R_new finish / 2 + R_old (finish / 2 - start)
    finish ./= 2
    start .= finish .- start
    _add_stabilisation!(rhs, work, new, new_Q, finish, s, full)
    return _add_stabilisation!(rhs, work, old, s.Q, start, s, full)
end

"Add `R x` to `rhs`, for the transport with its full cells."
function _add_stabilisation!(rhs, work, metric, Q, x, s = nothing, full = nothing)
    mul!(rhs, metric.M, x, 1.0, 1.0)
    cellwise = mul!(resize!(work.cellwise, size(Q, 1)), Q, x)
    cellwise .*= metric.mass
    mul!(rhs, Q', cellwise, -1.0, 1.0)
    isnothing(full) && return rhs
    for slot in eachindex(rhs), (r, w) in WetTransport.widened(s, full, slot)
        rhs[slot] -= w * cellwise[r]
    end
    return rhs
end

"""
    layer_growth!(rhs, work, wet, metric, density, viscosity, dt) -> rhs

What the stress does not tell of layers that grow by viscosity during `dt`. It is the exact
force on every cell part, but the face velocities of an inclined layer have more than their
cell velocities: the first moments that the reconstruction leaves out
(`shear_layer_impulse!`) and the part that the stabilisation sees (`layer_motion!`).
Both change with the thickness of the layer. Without them the stress would drive the faces
of a flat layer at rest across the interface. The stress of the mesh acts on the faces
themselves: the terms fade with the share of the layer in the stress (`work.stress`).
"""
function layer_growth!(rhs, work::ShearLayerWorkspace, wet, metric, density, viscosity, dt)
    s = _layer_geometry(wet, work.flags)
    n = length(s.mesh.faces)
    impulse = fill!(resize!(work.impulse, size(s.Q, 1)), 0.0)
    change = fill!(resize!(work.ends[1], 2n), 0.0)
    for (; slot, fit, weight, za, zb) in work.traces
        f, p = mod1(slot, n), cld(slot, n)
        axis, a = s.mesh.faces[f].axis, s.apertures[slot]
        now = work.fits[fit]
        # the amplitude contains the confidence already
        share = weight * work.stress.shapes[fit].unresolved * _layer_reach((za + zb) / 2s.topology.area[f])
        share > 0 || continue
        later = _grown(now, viscosity ./ density, dt)
        change[slot] += share * layer_tangent(now)[axis] *
            (layer_excess(later, p, za, zb) - layer_excess(now, p, za, zb))
        rows = map(c -> _aperture_row(c, p, 3 - axis), (s.topology.face_cells[1, f], s.topology.face_cells[2, f]))
        any(r -> isempty(nzrange(work.gather, r)), rows) && continue
        m = share * density[p] * (_layer_moment(s, later, slot, za, zb, a) - _layer_moment(s, now, slot, za, zb, a))
        impulse[rows[1]] -= m
        impulse[rows[2]] += m
    end
    mul!(rhs, s.Q', impulse, 1.0, 1.0)
    return _add_stabilisation!(rhs, work, metric, s.Q, change)
end

"The layer of `fit` after `dt`: a Rayleigh layer keeps its jump."
@inline _grown(fit::ShearLayerFit, nu, dt) = ShearLayerFit(
    fit.point, fit.normal, fit.length, fit.velocity, fit.traction, fit.amplitude,
    sqrt.(fit.thickness .^ 2 .+ 4dt .* nu), fit.confidence, fit.cells
)
