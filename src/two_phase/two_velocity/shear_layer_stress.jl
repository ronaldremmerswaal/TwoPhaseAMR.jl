# Viscous stress of the two phase velocities with the fitted interface layers.
#
# With U the phase velocities of the cells, j_k = t . (U_g - U_l) the jump at
# segment k with tangent t and J_k the jump of its layer for unit traction, the
# dissipation is
#
#   u' K u = sum_k c_k len_k / J_k (j_k)^2                        interface traction
#          + sum_S w c_k C_S (t . (U_j - U_i))^2                  layer stress through wet segments
#          + sum_r W_r (e_r R u - sum_k w_rk g_rk j_k)^2          stress rows of the mesh on the rest
#          + sum_k (1 - c_k) len_k / H_k (j_k - h_k . A_k)^2      one velocity for a resolved layer
#
# C_S is the momentum flux of the layer through the wet segment S between cells i
# and j per unit difference of its cell velocities, e_r a strain row of the mesh, R
# the mass-weighted mixture and g_rk the strain that row r sees in a layer of unit
# jump. c_k is the confidence in the fit and fades when the mesh resolves the layer.
# Such a layer needs the stress of the mesh only, and a drag on the part of the jump
# that a smooth flow with the velocity gradient A_k of the face velocities does not
# have; H_k is the jump of a linear profile for unit traction. Where a layer ends the
# third sum turns into (e_r R u)^2, square by square: with share c_r of the layer,
# W_r (c_r (e_r R u - sum)^2 + (1 - c_r) (e_r R u)^2).
#
# The fit only changes positive coefficients: K is symmetric positive semidefinite
# and conserves momentum for any fit. The stresses of a thin straight Rayleigh layer
# are exact in every cell and phase, at any slope. On a linear flow only the stress of
# the mesh acts, none if it is a rotation.

"""
Squares `weight * (values . x[slots])^2` in compressed rows over the independent
unknowns `x`.
"""
struct _SquareRows
    offsets::Vector{Int}
    slots::Vector{Int}
    values::Vector{Float64}
    weights::Vector{Float64}
end
_SquareRows() = _SquareRows([1], Int[], Float64[], Float64[])

function _clear!(rows::_SquareRows)
    resize!(rows.offsets, 1)
    foreach(empty!, (rows.slots, rows.values, rows.weights))
    return rows
end
@inline _entry!(rows, slot, value) = (push!(rows.slots, slot); push!(rows.values, value); nothing)

"Close the open row; its repeated slots are merged."
function _close!(rows, weight)
    first = rows.offsets[end]
    last = first - 1
    for k in first:length(rows.slots)
        slot, value = rows.slots[k], rows.values[k]
        at = first
        while at <= last && rows.slots[at] != slot
            at += 1
        end
        if at > last
            last = at
            rows.slots[at], rows.values[at] = slot, value
        else
            rows.values[at] += value
        end
    end
    resize!(rows.slots, last)
    resize!(rows.values, last)
    push!(rows.offsets, last + 1)
    push!(rows.weights, weight)
    return
end
@inline _entries(rows, r) = rows.offsets[r]:(rows.offsets[r + 1] - 1)

"The layer of a segment in the operator."
struct _LayerShape
    D::NTuple{2, Float64}   # thicknesses, averaged over the step
    weight::Float64         # c_k
    traction::Float64       # per unit jump, 1 / J_k
end

"""
Viscous operator of one step. `layer` holds the squares of the layers and `near` the
stress rows of the mesh around the interface; the other stress rows, with their weight
in `weights`, act on faces with a single velocity, `trace`.
"""
struct LayerStress
    shapes::Vector{_LayerShape}     # of every fit
    parts::Vector{Tuple{Int, Float64}}  # cells that carry the stress of a part, with their shares
    range::Matrix{UnitRange{Int}}       # parts of every cell and phase
    unit::Matrix{Float64}           # unit layer in a cell part, for the fit `fresh`
    fresh::Matrix{Int}
    layer::_SquareRows
    near::_SquareRows
    column::Vector{Int}             # independent unknown of every slot, 0: dry
    trace::Vector{Int}              # unknown of a face with a single velocity
    weights::Vector{Float64}
    face::Vector{Float64}
    strain::Vector{Float64}
    views::Vector{Tuple{Int, Int, Float64, Float64}}    # row, fit, weight, strain of its layer
    seen::Vector{Int}
    stamp::Vector{Int}
    value::Vector{Float64}
    stencil::Vector{Tuple{Int, Float64}}
    vectors::NTuple{7, Vector{Float64}}
end
LayerStress(nc = 0) = LayerStress(
    _LayerShape[], Tuple{Int, Float64}[], fill(1:0, nc, 2), zeros(nc, 2), zeros(Int, nc, 2),
    _SquareRows(), _SquareRows(), Int[], Int[], Float64[], Float64[], Float64[],
    Tuple{Int, Int, Float64, Float64}[], Int[], Int[], Float64[], Tuple{Int, Float64}[],
    ntuple(_ -> Float64[], 7)
)

# ---------------------------------------------------------------- profile

"Mean thickness over a step: gives the exact mean traction of a Rayleigh layer that starts at `D`."
@inline _layer_mid(D, nu, dt) = (D + sqrt(D^2 + 4nu * dt)) / 2

"Average of exp(-x^2) over [a, b]."
@inline function _gauss_mean(a, b)
    d = b - a
    abs(d) < 1.0e-3 || return (_erf(b) - _erf(a)) / (2_INV_SQRT_PI * d)
    m = (a + b) / 2
    return exp(-m^2) * (1 + d^2 / 24 * (4m^2 - 2))
end

"Velocity of the layer with unit traction, relative to the interface, averaged over a wet segment of phase `p`."
@inline _unit_layer(D, mu, p, za, zb) =
    (p == 1 ? -1.0 : 1.0) * sqrt(pi) / 2 * D[p] / mu[p] * _erf_mean(za / D[p], zb / D[p])

# ---------------------------------------------------------------- cell velocities

# Traction on a thin part would reach its phase through faces of very different
# aperture where the interface crosses a grid line. A part below a tenth of a cell
# therefore hands its stress, gradually, to its thicker neighbours of the same
# phase: it enters all differences with their velocity. All of them take a share:
# next to a corner two can be equally thick, and the smallest wave would choose.
function _layer_support!(w, s)
    n, t = length(s.mesh.faces), s.topology
    empty!(w.parts)
    for p in 1:2, c in axes(w.range, 1)
        first, total = length(w.parts) + 1, 0.0
        x = 10s.V[c, p] / t.spacing[c]^2
        own = 0 < x < 1 ? x^2 * (3 - 2x) : 1.0
        push!(w.parts, (c, own))
        own < 1 && for q in 1:4, f in (t.sides[q, c], t.second[q, c])
            f > 0 || continue
            other = t.face_cells[1, f] == c ? t.face_cells[2, f] : t.face_cells[1, f]
            excess = s.apertures[f + (p - 1) * n] * s.V[other, p] - s.V[c, p]
            excess > 0 || continue
            push!(w.parts, (other, excess))
            total += excess
        end
        w.range[c, p] = first:length(w.parts)
        if total > 0
            for k in (first + 1):length(w.parts)
                other, excess = w.parts[k]
                w.parts[k] = (other, (1 - own) * excess / total)
            end
        else
            w.parts[first] = (c, 1.0)
        end
    end
    return
end

"Rows of the reconstruction and their shares in component `d` of the velocity of phase `p` in cell `c`."
@inline _cell_rows(w, c, p, d) =
    ((_aperture_row(cell, p, d), share) for (cell, share) in view(w.parts, w.range[c, p]))

"Midpoint of the wet part of face slot `i` relative to the segment: distance (positive in the gas), arc length."
@inline function _wet_midpoint(s, fit, i)
    n = length(s.mesh.faces)
    f, p = mod1(i, n), cld(i, n)
    face, h, a = s.mesh.faces[f], s.topology.area[f], s.apertures[i]
    x = _layer_offset(s.mesh, face.center, fit.point)
    along, tangent = 3 - face.axis, layer_tangent(fit)
    if a < 1 && s.apertures[f + (2 - p) * n] > 0
        shift = (p == 1 ? -1 : 1) * sign(fit.normal[along]) * (1 - a) / 2 * h
        x = along == 1 ? (x[1] + shift, x[2]) : (x[1], x[2] + shift)
    end
    return fit.normal[1] * x[1] + fit.normal[2] * x[2], tangent[1] * x[1] + tangent[2] * x[2]
end

"Tangential velocity of phase `p` in cell `c` for the layer `D` of fit `k` with unit traction."
function _unit_layer_cell(w, s, Qt, k, fit, D, mu, c, p)
    w.fresh[c, p] == k && return w.unit[c, p]
    n, tangent = length(s.mesh.faces), layer_tangent(fit)
    x = 0.0
    for d in 1:2, (q, share) in _cell_rows(w, c, p, d)
        iszero(share * tangent[d]) && continue
        for e in nzrange(Qt, q)
            i = rowvals(Qt)[e]
            v = share * tangent[d] * nonzeros(Qt)[e] * tangent[s.mesh.faces[mod1(i, n)].axis]
            iszero(v) || (x += v * _unit_layer(D, mu, p, layer_range(s, fit, i)...))
        end
    end
    w.fresh[c, p] = k
    return w.unit[c, p] = x
end

"""
Tangential velocity of phase `p` in cell `c` for the linear profile with unit traction
and for the linear flows `z t`, `s n` and `s t - z n` of the distance `z` and the arc
length `s`. Taken through the reconstruction, they are what the cell sees on any cut.
"""
function _linear_flows_cell(w, s, Qt, fit, mu, c, p)
    n, tangent = length(s.mesh.faces), layer_tangent(fit)
    flows = (0.0, 0.0, 0.0, 0.0)
    for d in 1:2, (q, share) in _cell_rows(w, c, p, d)
        iszero(share * tangent[d]) && continue
        for e in nzrange(Qt, q)
            i = rowvals(Qt)[e]
            v, axis = share * tangent[d] * nonzeros(Qt)[e], s.mesh.faces[mod1(i, n)].axis
            z, l = _wet_midpoint(s, fit, i)
            flows = flows .+ v .* (
                z * tangent[axis] / mu[p], z * tangent[axis], l * fit.normal[axis],
                l * tangent[axis] - z * fit.normal[axis],
            )
        end
    end
    return flows
end

"Entries of `x t . U` for the velocity of phase `p` in cell `c`."
@inline function _tangential!(rows, w, Qt, tangent, c, p, x)
    for d in 1:2, (q, share) in _cell_rows(w, c, p, d)
        v = x * share * tangent[d]
        iszero(v) && continue
        for e in nzrange(Qt, q)
            _entry!(rows, w.column[rowvals(Qt)[e]], v * nonzeros(Qt)[e])
        end
    end
    return
end
@inline function _jump!(rows, w, Qt, fit, x)
    _tangential!(rows, w, Qt, layer_tangent(fit), fit.cells[2], 2, x)
    return _tangential!(rows, w, Qt, layer_tangent(fit), fit.cells[1], 1, -x)
end

# ---------------------------------------------------------------- smooth flow

"""
Faces and weights of the derivative along `direction` of both components of the
velocity at a segment. The derivatives between neighbouring faces are interpolated
bilinearly, so that nothing jumps when the segment moves to the next cell.
"""
function _along!(stencil, s, fit, direction)
    (; sides, face_cells, spacing) = s.topology
    c = fit.cells[2]
    h, ref = spacing[c], _layer_cell_ref(s.mesh, c)
    d = _layer_offset(s.mesh, fit.point, cellcenter(s.mesh, ref.block, ref.i, ref.j))
    position = map(x -> clamp(x / h + 0.5, 0.0, 1.0), d)
    function neighbour(cell, side)
        f = cell > 0 ? sides[side, cell] : 0
        return f > 0 ? face_cells[1, f] + face_cells[2, f] - cell : 0
    end
    empty!(stencil)
    for a in 1:2
        x = direction[a] / h
        iszero(x) && continue
        ends, others = a == 1 ? ((4, 2), (1, 3)) : ((1, 3), (4, 2))
        along, across = position[a], position[3 - a]
        # The component in this direction: derivatives at the cell centres.
        u, v = abs(along - 0.5), abs(across - 0.5)
        beside = neighbour(c, ends[1 + (along > 0.5)])
        above = neighbour(c, others[1 + (across > 0.5)])
        beside > 0 || (u = 0.0)
        above > 0 || (v = 0.0)
        for (cell, weight) in (
                (c, (1 - u) * (1 - v)), (beside, u * (1 - v)), (above, (1 - u) * v),
                (neighbour(above, ends[1 + (along > 0.5)]), u * v),
            )
            cell > 0 && weight > 0 || continue
            low, high = sides[ends[1], cell], sides[ends[2], cell]
            high > 0 && push!(stencil, (high, x * weight))
            low > 0 && push!(stencil, (low, -x * weight))
        end
        # The other component: derivatives at the vertices.
        for (side, weight) in zip(others, (1 - across, across)), (k, share) in ((1, 1 - along), (2, along))
            other, f = neighbour(c, ends[k]), sides[side, c]
            other > 0 && f > 0 && weight * share > 0 || continue
            g = sides[side, other]
            g > 0 || continue
            v = (k == 1 ? -1 : 1) * x * weight * share
            push!(stencil, (g, v), (f, -v))
        end
    end
    return stencil
end

"""
Entries of `x` times a derivative of `component` of the face velocities, the volume means
of the phases. A linear profile along the tangent of `fit` with unit traction has the
value that is returned (per unit `x`).
"""
function _derivative!(rows, w, s, fit, component, stencil, x, mu)
    n, tangent = length(s.mesh.faces), layer_tangent(fit)
    linear = 0.0
    for (f, weight) in stencil
        axis = s.mesh.faces[f].axis
        total = s.apertures[f] + s.apertures[n + f]
        (iszero(component[axis]) || iszero(total)) && continue
        for p in 1:2
            i = f + (p - 1) * n
            v = weight * component[axis] * s.apertures[i] / total
            iszero(v) && continue
            _entry!(rows, w.column[i], x * v)
            linear += v * tangent[axis] * _wet_midpoint(s, fit, i)[1] / mu[p]
        end
    end
    return linear
end

# The jump that a smooth flow does not have. Its stress is continuous, not the slope
# dU_t/dn: the kink of a linear profile at the interface counts as smooth.
function _resolved_square!(w, s, Qt, fit, weight, mu)
    rows, tangent, normal = w.layer, layer_tangent(fit), fit.normal
    profile, across, along, stretch = _linear_flows_cell(w, s, Qt, fit, mu, fit.cells[2], 2) .-
        _linear_flows_cell(w, s, Qt, fit, mu, fit.cells[1], 1)
    profile > 0 || return
    first = length(rows.slots) + 1
    slope = _derivative!(rows, w, s, fit, tangent, _along!(w.stencil, s, fit, normal), 1.0, mu)
    slope > 0 && (across = profile / slope)
    view(rows.values, first:length(rows.values)) .*= -across
    _along!(w.stencil, s, fit, tangent)
    _derivative!(rows, w, s, fit, normal, w.stencil, -along, mu)
    _derivative!(rows, w, s, fit, tangent, w.stencil, -stretch, mu)
    _jump!(rows, w, Qt, fit, 1.0)
    _close!(rows, weight / profile)
    return
end

# ---------------------------------------------------------------- squares

# The mesh resolves a layer of three cells; a layer of one cell needs its profile.
function _layer_shapes!(w, s, Qt, fits, mu, nu, dt)
    fill!(w.fresh, 0)
    empty!(w.shapes)
    for (k, fit) in pairs(fits)
        D = ntuple(p -> _layer_mid(fit.thickness[p], nu[p], dt), 2)
        jump = _unit_layer_cell(w, s, Qt, k, fit, D, mu, fit.cells[2], 2) -
            _unit_layer_cell(w, s, Qt, k, fit, D, mu, fit.cells[1], 1)
        # The phases count by their share of the jump.
        thickness = (D[1]^2 / mu[1] + D[2]^2 / mu[2]) / (D[1] / mu[1] + D[2] / mu[2])
        x = clamp((3 - thickness / s.topology.spacing[fit.cells[1]]) / 2, 0.0, 1.0)
        push!(w.shapes, _LayerShape(D, jump > 0 ? fit.confidence * x^2 * (3 - 2x) : 0.0, 1 / jump))
    end
    return
end

# Tractions at the segments and the stress of the layers through the wet segments near them.
function _layer_squares!(w, s, Qt, layer, mu)
    rows, n = _clear!(w.layer), length(s.mesh.faces)
    for (fit, shape) in zip(layer.fits, w.shapes)
        if shape.weight > 0
            _jump!(rows, w, Qt, fit, 1.0)
            _close!(rows, fit.length * shape.weight * shape.traction)
        end
        shape.weight < 1 && _resolved_square!(w, s, Qt, fit, fit.length * (1 - shape.weight), mu)
    end
    for t in layer.traces
        fit, shape = layer.fits[t.fit], w.shapes[t.fit]
        f, p = mod1(t.slot, n), cld(t.slot, n)
        across = fit.normal[s.mesh.faces[f].axis]
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        shape.weight > 0 && s.V[i, p] > 0 && s.V[j, p] > 0 && !iszero(across) || continue
        h, D = s.topology.area[f], shape.D[p]
        difference = _unit_layer_cell(w, s, Qt, t.fit, fit, shape.D, mu, j, p) -
            _unit_layer_cell(w, s, Qt, t.fit, fit, shape.D, mu, i, p)
        C = s.apertures[t.slot] * h * across * _gauss_mean(t.za / D, t.zb / D) / difference
        0 < C < Inf || continue
        # The profile varies on the scale of its thickness at least.
        C = min(C, 4mu[p] * s.apertures[t.slot] * max(1.0, h / D))
        _tangential!(rows, w, Qt, layer_tangent(fit), j, p, 1.0)
        _tangential!(rows, w, Qt, layer_tangent(fit), i, p, -1.0)
        _close!(rows, t.weight * shape.weight * C)
    end
    return
end

# ---------------------------------------------------------------- stress rows of the mesh

# Unknown of every slot, and of every face with a single velocity.
function _layer_columns!(w, op)
    s, (; column, trace) = op.s, w
    n = length(s.mesh.faces)
    fill!(resize!(column, 2n), 0)
    for j in axes(op.lift, 2), k in nzrange(op.lift, j)
        column[rowvals(op.lift)[k]] = j
    end
    resize!(trace, n)
    for f in 1:n
        both = column[f] > 0 && column[n + f] > 0 && column[f] != column[n + f]
        trace[f] = both ? 0 : max(column[f], column[n + f])
    end
    return
end

"Share of phase `p` in the mixture velocity on face `f`: its mass in the two cells."
@inline function _mixture_share(s, f, p)
    i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
    m = map(q -> s.density[q] * (s.V[i, q] + s.V[j, q]), (1, 2))
    return m[p] / (m[1] + m[2])
end

"Entries of `x R u` for the mixture velocity on face `f`."
@inline function _mixture!(rows, w, s, f, x)
    w.trace[f] > 0 && return _entry!(rows, w.trace[f], x)
    n = length(s.mesh.faces)
    for p in 1:2
        i = f + (p - 1) * n
        w.column[i] > 0 && _entry!(rows, w.column[i], x * _mixture_share(s, f, p))
    end
    return
end

"Mixture velocity on face `f` of the layer `D` of `fit` with unit traction."
@inline function _mixture_layer(w, s, f, fit, D, mu)
    n, t = length(s.mesh.faces), layer_tangent(fit)[s.mesh.faces[f].axis]
    iszero(t) && return 0.0
    value(p) = t * _unit_layer(D, mu, p, layer_range(s, fit, f + (p - 1) * n)...)
    w.trace[f] > 0 && return value(s.apertures[f] > 0 ? 1 : 2)
    return sum(p -> w.column[f + (p - 1) * n] > 0 ? _mixture_share(s, f, p) * value(p) : 0.0, 1:2)
end

"Location of stress row `q`: cell centre for normal rows, mean of the faces for shear rows."
function _stress_location(mesh, nc, strain_transpose, q)
    if q <= 2nc
        ref = _layer_cell_ref(mesh, cld(q, 2))
        return cellcenter(mesh, ref.block, ref.i, ref.j)
    end
    entries = nzrange(strain_transpose, q)
    origin = mesh.faces[rowvals(strain_transpose)[first(entries)]].center
    dx = dy = 0.0
    for k in entries
        d = _layer_offset(mesh, mesh.faces[rowvals(strain_transpose)[k]].center, origin)
        dx += d[1]; dy += d[2]
    end
    return origin[1] + dx / length(entries), origin[2] + dy / length(entries)
end

# Stress rows that see a layer or a mixture of cell velocities. The strain of the
# layers is weighted along the segments like the traces of the faces and faded with
# the distance.
function _near_squares!(w, s, Qt, layer, diffusion, mu)
    rows, mesh = _clear!(w.near), s.mesh
    n, nc = length(mesh.faces), size(s.V, 1)
    (; strain, strain_transpose, stress_weights) = diffusion
    weights = copyto!(resize!(w.weights, length(stress_weights)), stress_weights)
    views = empty!(w.views)
    seen, stamp = fill!(resize!(w.seen, length(weights)), 0), fill!(resize!(w.stamp, n), 0)
    value = resize!(w.value, n)
    total = fill!(resize!(w.strain, length(weights)), 0.0)
    for t in layer.traces       # in the order of the fits
        fit, shape = layer.fits[t.fit], w.shapes[t.fit]
        h, tangent = s.topology.spacing[fit.cells[1]], layer_tangent(fit)
        for e in nzrange(strain, mod1(t.slot, n))
            q = rowvals(strain)[e]
            seen[q] == t.fit && continue
            seen[q] = t.fit
            d = _layer_offset(mesh, _stress_location(mesh, nc, strain_transpose, q), fit.point)
            reach = _layer_reach(abs(fit.normal[1] * d[1] + fit.normal[2] * d[2]) / h)
            weight = fit.length * _layer_window((tangent[1] * d[1] + tangent[2] * d[2]) / h)
            weight > 1.0e-14h || continue
            total[q] += weight
            shape.weight > 0 || continue
            g = 0.0
            for k in nzrange(strain_transpose, q)
                f = rowvals(strain_transpose)[k]
                if stamp[f] != t.fit
                    stamp[f] = t.fit
                    value[f] = shape.traction * _mixture_layer(w, s, f, fit, shape.D, mu)
                end
                g += nonzeros(strain_transpose)[k] * value[f]
            end
            push!(views, (q, t.fit, weight * reach * shape.weight, g))
        end
    end
    for f in 1:n
        w.trace[f] == 0 || continue
        for e in nzrange(strain, f)
            q = rowvals(strain)[e]
            seen[q] == -1 && continue
            seen[q] = -1
            push!(views, (q, 0, 0.0, 0.0))
        end
    end
    sort!(views)
    at = 1
    while at <= length(views)
        q, layered, stop = views[at][1], 0.0, at
        while stop <= length(views) && views[stop][1] == q
            layered += views[stop][3]
            stop += 1
        end
        share = layered > 0 ? layered / total[q] : 0.0
        for (part, own) in ((share, true), (1 - share, false))
            part > 1.0e-12 || continue
            for k in nzrange(strain_transpose, q)
                _mixture!(rows, w, s, rowvals(strain_transpose)[k], nonzeros(strain_transpose)[k])
            end
            for m in at:(stop - 1)
                _, k, weight, g = views[m]
                own && !iszero(weight * g) && _jump!(rows, w, Qt, layer.fits[k], -weight / layered * g)
            end
            _close!(rows, part * stress_weights[q])
        end
        weights[q] = 0.0
        at = stop
    end
    return
end

"Viscous operator `w` for the layers fitted to the velocity on the geometry of `op`."
function _layer_stress!(w::LayerStress, op, model, diffusion, layer, dt)
    s, Qt = op.s, layer.gather
    mu, rho = model.dynamic_viscosity, model.density
    _layer_support!(w, s)
    _layer_columns!(w, op)
    _layer_shapes!(w, s, Qt, layer.fits, mu, mu ./ rho, dt)
    _layer_squares!(w, s, Qt, layer, mu)
    _near_squares!(w, s, Qt, layer, diffusion, mu)
    return w
end

# ---------------------------------------------------------------- step

"The matrix `mass + shift K` with the viscous operator K of `stress`."
struct _LayerViscous{D}
    mass::SparseMatrixCSC{Float64, Int}
    stress::LayerStress
    diffusion::D
    shift::Float64
end

"Add `a K x` to `y`."
function _layer_stress_add!(y, w::LayerStress, diffusion, x, a)
    (; trace, weights) = w
    face, strain = resize!(w.face, length(trace)), resize!(w.strain, length(weights))
    @inbounds for f in eachindex(face)
        face[f] = trace[f] > 0 ? x[trace[f]] : 0.0
    end
    mul!(strain, diffusion.strain, face)
    strain .*= weights
    mul!(face, diffusion.strain_transpose, strain)
    @inbounds for f in eachindex(face)
        trace[f] > 0 && (y[trace[f]] += a * face[f])
    end
    for rows in (w.layer, w.near)
        @inbounds for r in eachindex(rows.weights)
            v = 0.0
            for k in _entries(rows, r)
                v += rows.values[k] * x[rows.slots[k]]
            end
            v *= a * rows.weights[r]
            for k in _entries(rows, r)
                y[rows.slots[k]] += rows.values[k] * v
            end
        end
    end
    return y
end

mul!(y, A::_LayerViscous, x) = _layer_stress_add!(mul!(y, A.mass, x), A.stress, A.diffusion, x, A.shift)

# Block Jacobi: the coupled inertia with the squares of the layers that are stiff
# against it exactly, everything else by its diagonal.
function _layer_block(A::_LayerViscous)
    (; layer, near, trace, weights) = A.stress
    M, strain = A.mass, A.diffusion.strain
    n = size(M, 1)
    diagonal, coupled = zeros(n), falses(n)
    for j in 1:n, k in nzrange(M, j)
        rowvals(M)[k] == j ? (diagonal[j] = nonzeros(M)[k]) : (coupled[j] = true)
    end
    for f in eachindex(trace)
        trace[f] > 0 || continue
        for k in nzrange(strain, f)
            diagonal[trace[f]] += A.shift * weights[rowvals(strain)[k]] * nonzeros(strain)[k]^2
        end
    end
    for r in eachindex(near.weights), k in _entries(near, r)
        diagonal[near.slots[k]] += A.shift * near.weights[r] * near.values[k]^2
    end
    stiff = falses(length(layer.weights))
    for r in eachindex(stiff)
        square(k) = A.shift * layer.weights[r] * layer.values[k]^2
        stiff[r] = any(k -> square(k) > 0.05diagonal[layer.slots[k]], _entries(layer, r))
        for k in _entries(layer, r)
            stiff[r] ? (coupled[layer.slots[k]] = true) : (diagonal[layer.slots[k]] += square(k))
        end
    end
    band = findall(coupled)
    index = zeros(Int, n)
    index[band] = eachindex(band)
    I, J, V = Int[], Int[], Float64[]
    add!(i, j, v) = i <= j && (push!(I, i); push!(J, j); push!(V, v))
    for j in band
        add!(index[j], index[j], diagonal[j])
        for k in nzrange(M, j)
            i = rowvals(M)[k]
            i == j || add!(index[i], index[j], nonzeros(M)[k])
        end
    end
    for r in findall(stiff), k in _entries(layer, r), l in _entries(layer, r)
        v = A.shift * layer.weights[r] * layer.values[k] * layer.values[l]
        add!(index[layer.slots[k]], index[layer.slots[l]], v)
    end
    block = cholesky(Symmetric(sparse(I, J, V, length(band), length(band))))
    diagonal[band] .= 1.0
    return _WetBlock(diagonal, band, block, zeros(length(band)), zeros(length(band)))
end

# Conjugate gradients from zero. The residual is measured in the norm of the
# preconditioner `B`: light parts count as much as heavy ones.
function _layer_solve!(x, A, B, b, stats, tolerance, limit)
    r, z, p, q = map(v -> resize!(v, length(b)), A.stress.vectors[1:4])
    fill!(x, 0.0)
    ldiv!(z, B, copyto!(r, b))
    copyto!(p, z)
    start = square = dot(r, z)
    while square > tolerance^2 * start && stats.cycles < limit
        mul!(q, A, p)
        step = square / dot(p, q)
        @. x += step * p
        @. r -= step * q
        ldiv!(z, B, r)
        previous, square = square, dot(r, z)
        @. p = z + square / previous * p
        stats.cycles += 1
    end
    stats.converged = square <= tolerance^2 * start
    stats.initial_l2 = norm(b)
    stats.initial_linf = stats.residual_scale = norm(b, Inf)
    stats.final_l2 = norm(r)
    stats.final_linf = norm(r, Inf)
    stats.target_linf = tolerance * stats.residual_scale
    stats.converged || error(_solver_failure_message("shear layer diffusion", stats, tolerance))
    return x
end

"Viscous step for the velocity `u` with the layers fitted to it on the geometry of `op`."
function _shear_layer_viscous_step!(u, op, model, phase, dt, layer, limit)
    diffusion = _update_dynamic_viscosity!(phase.diffusion, model.interface, model.dynamic_viscosity)
    nc = size(op.s.V, 1)
    size(layer.stress.range, 1) == nc || (layer.stress = LayerStress(nc))
    w = _layer_stress!(layer.stress, op, model, diffusion, layer, dt)
    # Two stages with one matrix: second order like the midpoint rule, but thin parts
    # relax to their neighbours in much less than a step and must not ring (L-stable).
    g = 1 - 1 / sqrt(2)
    A = _LayerViscous(op.M, w, diffusion, g * dt)
    B = _layer_block(A)
    stats = phase.diffusion_solver.stats
    stats.method = :cg
    stats.preconditioner = :block_jacobi
    stats.cycles = 0
    x = u[op.slots]
    first_stage, second_stage, rhs = map(v -> resize!(v, length(x)), w.vectors[5:7])
    _layer_stress_add!(fill!(rhs, 0.0), w, diffusion, x, -1.0)
    _layer_solve!(first_stage, A, B, rhs, stats, 1.0e-12, limit)
    @. second_stage = x + (1 - g) * dt * first_stage
    _layer_stress_add!(fill!(rhs, 0.0), w, diffusion, second_stage, -1.0)
    _layer_solve!(second_stage, A, B, rhs, stats, 1.0e-12, limit)
    @. x += dt * ((1 - g) * first_stage + g * second_stage)
    return mul!(u, op.lift, x)
end
