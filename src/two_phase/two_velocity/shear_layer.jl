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
`confidence` in `0..1` (amplitude and traction contain it already) and the liquid
and the gas cell at the segment (`cells`, equal in a cut cell).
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
struct _LayerData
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
end
_LayerData() = _LayerData(
    Float64[], Float64[], Int[], Int[], Int[], Float64[], Float64[], Float64[],
    Float64[], Float64[], Float64[], Float64[]
)

mutable struct ShearLayerWorkspace
    fits::Vector{ShearLayerFit}
    traces::Vector{ShearLayerTrace}
    cells::NTuple{2, Vector{Int}}   # near cells of the current segment per phase
    stamp::Matrix{Int}
    total::Vector{Float64}          # weight sum per slot
    data::NTuple{2, _LayerData}
    gather::SparseMatrixCSC{Float64, Int}   # reconstruction Q by cell row
    index::Vector{Int}
    velocity::Vector{Float64}       # Q u
    impulse::Vector{Float64}        # cell-phase momentum of the correction fluxes
    stress::LayerStress
end
ShearLayerWorkspace() = ShearLayerWorkspace(
    ShearLayerFit[], ShearLayerTrace[], (Int[], Int[]), zeros(Int, 0, 0), Float64[],
    (_LayerData(), _LayerData()), spzeros(0, 0), Int[], Float64[], Float64[], LayerStress()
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
"Weight in the distance from the segment (in cells)."
@inline function _layer_reach(z)
    z < 0 && return max(0.0, 1 + 2z)
    return z <= 1 ? 1.0 : z >= 2.5 ? 0.0 : cospi((z - 1) / 3)^2
end
"""
Weight of the momentum flux of a layer in the distance from the segment (in cells),
zero where the search for its cells ends. On an inclined mesh the fluxes of a straight
layer balance in a cell between faces at different distances: they must not fade
where the layer still varies.
"""
@inline function _layer_extent(z)
    z < 0 && return max(0.0, 1 + 2z)
    return z <= 2.5 ? 1.0 : z >= 3.5 ? 0.0 : cospi((z - 2.5) / 2)^2
end

@inline _layer_offset(mesh, x, origin) = (
    _wrapped_delta(x[1] - origin[1], mesh.extent[1], mesh.periodic[1]),
    _wrapped_delta(x[2] - origin[2], mesh.extent[2], mesh.periodic[2]),
)

"Distances to segment `fit` of the ends of the wet part of face slot `i`. A cut face starts on the interface."
@inline function layer_range(s, fit::ShearLayerFit, i)
    n = length(s.mesh.faces)
    f, p = mod1(i, n), cld(i, n)
    face = s.mesh.faces[f]
    h = s.topology.area[f]
    along = h * abs(fit.normal[3 - face.axis])
    a = s.apertures[i]
    a < 1 && s.apertures[f + (2 - p) * n] > 0 && return 0.0, a * along
    z = layer_distance(fit, p, _layer_offset(s.mesh, face.center, fit.point)...)
    return z - along / 2, z + along / 2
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
                -1.5h <= z <= 3.5h && abs(normal[2] * x[1] - normal[1] * x[2]) <= 2h || continue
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
        for c in work.cells[p]
            h = s.topology.spacing[c]
            x = _layer_centroid(s, field, c, p, point)
            w = s.V[c, p] / h^2 * _layer_reach(layer_distance(fit, p, x...) / h) *
                _layer_window((tangent[1] * x[1] + tangent[2] * x[2]) / h)
            w > 1.0e-14 || continue
            push!(d.weight, w)
            r = length(d.weight)
            value = 0.0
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
                end
            end
            push!(d.value, value)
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

# Residual of the fit and its gradient at log D_g = x and log D_l = x + y + ratio
# after elimination of the linear parameters uI and T.
function _layer_objective(data, mu, ratio, prior, x, y)
    D = (exp(x + y + ratio), exp(x))
    scale = D[1] / mu[1] + D[2] / mu[2]
    S = Sb = Sbb = Su = Sbu = 0.0
    for p in 1:2
        d = data[p]
        _layer_shape!(d, D[p])
        g = (p == 1 ? -1.0 : 1.0) * D[p] / mu[p] / scale
        @inbounds for r in eachindex(d.weight)
            w, b, v = d.weight[r], g * d.mean[r], d.value[r]
            S += w; Sb += w * b; Sbb += w * b^2; Su += w * v; Sbu += w * b * v
        end
    end
    det = S * Sbb - Sb^2
    T = det > 0 ? (S * Sbu - Sb * Su) / det : 0.0
    uI = (Su - T * Sb) / S
    value = prior * y^2
    gx, gy = 0.0, 2prior * y
    for p in 1:2
        d = data[p]
        g = (p == 1 ? -1.0 : 1.0) * D[p] / mu[p] / scale
        # d log(D_p / scale): zero for x, the share of the other phase for y
        share = p == 1 ? D[2] / mu[2] / scale : -D[1] / mu[1] / scale
        @inbounds for r in eachindex(d.weight)
            e = d.value[r] - uI - T * g * d.mean[r]
            value += d.weight[r] * e^2
            q = -2d.weight[r] * e * T * g
            gx += q * d.slope[r]
            gy += q * (share * d.mean[r] + (p == 1 ? d.slope[r] : 0.0))
        end
    end
    return value, gx, gy, uI, T / scale, D
end

# Global scan in one thickness (viscous thickness ratio), then Newton in both. The
# phase means do not show how thin a layer inside one cell is. It is no thinner than
# sqrt(4 nu h / |slip|): at least as old as the passage of a cell at the slip velocity.
# With an infinitesimal slip it is thick, and its stress is left to the mesh.
function _layer_solve(data, mu, nu, h)
    sums = map(d -> (sum(d.weight), sum(r -> d.weight[r] * d.value[r], eachindex(d.weight))), data)
    S, Su = sums[1] .+ sums[2]
    mean = Su / S
    slip = abs(sums[2][2] / sums[2][1] - sums[1][2] / sums[1][1])
    spread = scale = 0.0
    for d in data, r in eachindex(d.weight)
        spread += d.weight[r] * (d.value[r] - mean)^2
        scale = max(scale, abs(d.value[r]))
    end
    spread > (64eps() * scale)^2 * S || return nothing
    ratio = log(nu[1] / nu[2]) / 2
    prior = 1.0e-3 * spread
    hi = log(20.0h) + max(0.0, -ratio)
    lo = min(log(4nu[2] * h / slip) / 2, hi)
    steps = 24
    best, x = Inf, lo
    for i in 0:steps
        z = lo + (hi - lo) * i / steps
        value = _layer_objective(data, mu, ratio, prior, z, 0.0)[1]
        value < best * (1 - 1.0e-12) && ((best, x) = (value, z))
    end
    y = 0.0
    e = 1.0e-4
    value, gx, gy, uI, T, D = _layer_objective(data, mu, ratio, prior, x, y)
    for _ in 1:40
        xp = _layer_objective(data, mu, ratio, prior, x + e, y)
        xm = _layer_objective(data, mu, ratio, prior, x - e, y)
        yp = _layer_objective(data, mu, ratio, prior, x, y + e)
        ym = _layer_objective(data, mu, ratio, prior, x, y - e)
        hxx, hyy = (xp[2] - xm[2]) / 2e, (yp[3] - ym[3]) / 2e
        hxy = (xp[3] - xm[3] + yp[2] - ym[2]) / 4e
        det = hxx * hyy - hxy^2
        dx, dy = if hxx > 0 && det > 0
            -(hyy * gx - hxy * gy) / det, -(hxx * gy - hxy * gx) / det
        else
            -copysign(0.3, gx), hyy > 0 ? -gy / hyy : -copysign(0.3, gy)
        end
        limit = 0.5 / max(abs(dx), abs(dy), 0.5)
        dx, dy = limit * dx, limit * dy
        accepted = false
        for _ in 1:8
            x1 = clamp(x + dx, lo, hi)
            y1 = clamp(y + dy, max(-2.0, lo - x1), 2.0)
            trial = _layer_objective(data, mu, ratio, prior, x1, y1)
            if trial[1] <= value
                accepted = true
                dx, dy = x1 - x, y1 - y
                x, y = x1, y1
                value, gx, gy, uI, T, D = trial
                break
            end
            dx, dy = dx / 2, dy / 2
        end
        accepted && max(abs(dx), abs(dy)) > 1.0e-9 || break
    end
    # Fade out where the profile does not explain the data (reversed or
    # oscillating shear): those velocities belong to the bulk scheme.
    unexplained = (value - prior * y^2) / spread
    c = clamp(1 - unexplained / 0.1, 0.0, 1.0)
    return uI, T, D, c^2 * (3 - 2c)
end

# ---------------------------------------------------------------- all layers

# Vector area of the interface in cut cell `c`, from liquid to gas: the surface of
# the gas in a cell is closed. The chords of neighbouring cells need not meet; the
# areas of the faces add up over cells.
function _layer_area(s, c)
    t, n = s.topology, length(s.mesh.faces)
    area = (0.0, 0.0)
    for q in 1:4, f in (t.sides[q, c], t.second[q, c])
        f > 0 || continue
        side = t.face_cells[1, f] == c ? 1.0 : -1.0
        wet = s.apertures[n + f]
        if insorted(f, s.grid)
            # The interface lies on the face: gas if the liquid is on the other side.
            i, j = t.face_cells[1, f], t.face_cells[2, f]
            wet = (s.V[i, 1] > 0 ? j : i) == c ? 1.0 : 0.0
        end
        flux = side * wet * t.area[f]
        area = s.mesh.faces[f].axis == 1 ? (area[1] + flux, area[2]) : (area[1], area[2] + flux)
    end
    return area
end

"""
    shear_layers!(work, s, field, u, density, viscosity) -> work

Fit the layer of every interface segment to the phase velocities `u` on the face
slots of the wet geometry `s`. `work.fits`
holds the layers, `work.traces` the wet face segments near them with normalised
weights: a quantity of face slot `i` is the sum over its traces of
`weight * value(fits[fit], za, zb)`. The weights fall to zero 3.5 cells from the
interface. Without shear, viscosity or enough cells there is no layer.
"""
function shear_layers!(work::ShearLayerWorkspace, s, field, u, density, viscosity)
    empty!(work.fits); empty!(work.traces)
    Qt = work.gather = _cmdgfm_transpose!(work.gather, s.Q, work.index)
    all(>(0), viscosity) || return work
    n, nc = length(s.mesh.faces), size(s.V, 1)
    size(work.stamp, 1) == nc || (work.stamp = zeros(Int, nc, 2))
    fill!(work.stamp, 0)
    fill!(resize!(work.total, 2n), 0.0)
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
        area = _layer_area(s, c)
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
    for (k, trace) in pairs(work.traces)
        w = trace.weight / work.total[trace.slot]
        z = (trace.za + trace.zb) / 2
        f = mod1(trace.slot, n)
        work.traces[k] = ShearLayerTrace(
            trace.slot, trace.fit, w * _layer_extent(z / s.topology.area[f]), trace.za, trace.zb
        )
    end
    return work
end

# Wet faces of the near cells whose segments lie beside the chord of the fit.
function _layer_traces!(work, s, fit, k, id, h)
    t = s.topology
    n = length(s.mesh.faces)
    tangent = layer_tangent(fit)
    for p in 1:2, c in work.cells[p], q in 1:4, f in (t.sides[q, c], t.second[q, c])
        f > 0 || continue
        slot = f + (p - 1) * n
        s.apertures[slot] > 0 || continue
        # Visit a face once: from its minus cell if that is a near cell.
        minus = t.face_cells[1, f]
        minus == c || work.stamp[minus, p] != id || continue
        face = s.mesh.faces[f]
        x = _layer_offset(s.mesh, face.center, fit.point)
        za, zb = layer_range(s, fit, slot)
        # midpoint of the wet part: move from the face centre to distance (za + zb) / 2
        shift = (za + zb) / 2 - layer_distance(fit, p, x...)
        slope = (p == 1 ? -1.0 : 1.0) * fit.normal[3 - face.axis]
        along = abs(slope) > 1.0e-12 ? shift / slope : 0.0
        x = face.axis == 1 ? (x[1], x[2] + along) : (x[1] + along, x[2])
        # Between two interfaces the near one dominates, by far: the other one tells
        # only the velocity between them and must not dilute the layer.
        z = (za + zb) / 2h
        w = fit.length * _layer_window((tangent[1] * x[1] + tangent[2] * x[2]) / h) *
            _layer_extent(z) / (z^2 + 0.01)^2
        w > 1.0e-14 * h || continue
        work.total[slot] += w
        push!(work.traces, ShearLayerTrace(slot, k, w, za, zb))
    end
    return
end

"""
    interface_velocity!(velocity, work, s, phases, apertures) -> velocity

Velocity of the interface on the faces around it: the flow through the face without
the excess of the fitted layers over the velocity of the interface. It is uniform
along a straight layer, and the flow itself where there is no layer.
"""
function interface_velocity!(velocity, work::ShearLayerWorkspace, s, phases, apertures)
    for f in eachindex(s.mesh.faces)
        velocity[f] = 0.0
        for p in 1:2
            iszero(apertures[p][f]) || (velocity[f] += apertures[p][f] * phases[p].interior[f])
        end
    end
    n = length(s.mesh.faces)
    for trace in work.traces
        fit = work.fits[trace.fit]
        f, p = mod1(trace.slot, n), cld(trace.slot, n)
        velocity[f] -= trace.weight * apertures[p][f] *
            layer_tangent(fit)[s.mesh.faces[f].axis] * layer_excess(fit, p, trace.za, trace.zb)
    end
    return velocity
end

"""
Velocity difference of the layers between slot `i` and its partner `j` for each
pair `(i, j, stiffness)`, zero without a layer. Every fit gives the difference of
its own profile, in which a uniform velocity cancels.
"""
function layer_differences!(values, work::ShearLayerWorkspace, s, pairs)
    n = length(s.mesh.faces)
    index = fill!(resize!(work.index, 2n), 0)
    for (k, (i, _, _)) in enumerate(pairs)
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

"Cell velocity of phase `p` that the reconstruction gives for the layer of `fit`, relative to the interface velocity."
function layer_cell(s, Qt, fit::ShearLayerFit, c, p)
    n = length(s.mesh.faces)
    tangent = layer_tangent(fit)
    return ntuple(2) do e
        x = 0.0
        row = _aperture_row(c, p, e)
        for k in nzrange(Qt, row)
            i = rowvals(Qt)[k]
            x += nonzeros(Qt)[k] * tangent[s.mesh.faces[mod1(i, n)].axis] *
                layer_excess(fit, p, layer_range(s, fit, i)...)
        end
        x
    end
end

"""
    shear_layer_impulse!(work, s, flux, density, dt) -> impulse

Momentum that the unresolved layers add to the central transport of the phase
cells during `dt` (rows as `s.Q`). `flux[p]` are the phase volumes that cross the
faces. Through a wet segment S with face normal n_f the exact momentum is

  rho int_S u (u . n_f) = rho (Phi <u>_S + |S| (t . n_f) var_S(u) t),

while central transport carries Phi (u_i + u_j) / 2. With the residual of the fit
averaged centrally, the difference is a flux of the layer alone. It is
conservative, Galilean invariant and zero without shear.
"""
function shear_layer_impulse!(work::ShearLayerWorkspace, s, flux, density, dt)
    Qt = work.gather
    impulse = fill!(resize!(work.impulse, size(s.Q, 1)), 0.0)
    n = length(s.mesh.faces)
    for trace in work.traces
        fit = work.fits[trace.fit]
        f, p = mod1(trace.slot, n), cld(trace.slot, n)
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        tangent = layer_tangent(fit)
        F = flux[p][f] * density[p]
        mean = layer_excess(fit, p, trace.za, trace.zb)
        a, b = layer_cell(s, Qt, fit, i, p), layer_cell(s, Qt, fit, j, p)
        stress = dt * density[p] * s.apertures[trace.slot] * s.topology.area[f] *
            tangent[s.mesh.faces[f].axis] * layer_variance(fit, p, trace.za, trace.zb)
        for e in 1:2
            m = trace.weight * (F * (mean * tangent[e] - (a[e] + b[e]) / 2) + stress * tangent[e])
            impulse[_aperture_row(i, p, e)] -= m
            impulse[_aperture_row(j, p, e)] += m
        end
    end
    return impulse
end
