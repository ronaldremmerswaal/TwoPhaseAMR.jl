# Viscous stress of the two phase velocities with the fitted interface layers.
#
# With U the phase velocities of the cells, j_k = t . (U_g - U_l) the jump at
# segment k with tangent t and J_k the jump of its layer for unit traction, the
# dissipation is
#
#   u' K u = sum_k c_k len_k / J_k (j_k)^2                        interface traction
#          + sum_S w c_k C_S (t . (U_j - U_i))^2                  layer stress through wet segments
#          + sum_r W_r c_r (e_r R u - sum_k w_rk g_rk j_k)^2      stress of the mesh on the rest
#          + sum_r W_r (1 - c_r) (e_r R u + d_r . F)^2            stress of the mesh, resolved flow
#          + sum_k (1 - c_k) len_k / H_k (j_k - h_k . F_k)^2      one velocity for a resolved layer
#
# C_S is the momentum flux of the layer through the wet segment S between cells i
# and j per unit difference of its cell velocities, e_r a strain row of the mesh, R
# the mass-weighted mixture and g_rk the strain that row r sees in a layer of unit
# jump. c_k is the confidence in the fit and fades when the mesh resolves the layer,
# c_r is its mean around row r and fades with the distance from the interface.
#
# A resolved flow is locally linear, but for the kink of the tangential velocity that a
# jump of the viscosity makes: shear stress, rotation and stretching F_k, measured with
# the face velocities around the segment. Its jump h_k . F_k between the centroids of
# the phases needs no drag, and d_r corrects the strain of the mixture, which is not
# the velocity in the centre of its face.
#
# The fit only changes positive coefficients: K is symmetric positive semidefinite
# and conserves momentum for any fit. The stresses of a thin straight Rayleigh layer
# and those of a linear flow with a kink are exact in every cell and phase, at any
# slope, density and viscosity; a rotation has none.
#
# What the stress cannot tell, how the growth of an inclined layer changes the face
# velocities beyond those of the cells, is a small force of its own (`layer_growth!`).

"""
Linear forms `values . x[slots]` in compressed rows and the weights of their squares.
The slots are independent unknowns, followed by the forms `flows` of `LayerStress`.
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
@inline function _form(rows, r, x)
    v = 0.0
    @inbounds for k in _entries(rows, r)
        v += rows.values[k] * x[rows.slots[k]]
    end
    return v
end
@inline function _scatter!(y, rows, r, v)
    @inbounds for k in _entries(rows, r)
        y[rows.slots[k]] += rows.values[k] * v
    end
    return
end

"The layer of a segment in the operator."
struct _LayerShape
    D::NTuple{2, Float64}   # thicknesses, averaged over the step
    unresolved::Float64     # 0 where the mesh resolves the layer, else up to 1
    weight::Float64         # c_k, with the confidence
    traction::Float64       # per unit jump, 1 / J_k
end

"What stress row `row` sees of the layer of `fit`: weight along the segment, share, strain of a unit jump, correction for resolved flow."
struct _LayerView
    row::Int
    fit::Int
    weight::Float64
    share::Float64
    strain::Float64
    smooth::NTuple{3, Float64}
end
Base.isless(a::_LayerView, b::_LayerView) = isless((a.row, a.fit), (b.row, b.fit))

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
    flows::_SquareRows              # stress, rotation, stretching of the resolved flow at every fit
    layer::_SquareRows
    near::_SquareRows
    column::Vector{Int}             # independent unknown of every slot, 0: dry
    trace::Vector{Int}              # unknown of a face that only pure cells touch, else 0
    pure::BitVector                 # cells of one phase with single-valued faces
    weights::Vector{Float64}
    face::Vector{Float64}
    strain::Vector{Float64}
    views::Vector{_LayerView}
    seen::Vector{Int}
    stamp::Vector{Int}
    value::Vector{Float64}
    stencil::Vector{Tuple{Int, Float64}}
    vectors::NTuple{9, Vector{Float64}}
    factor::_MimeticLDLT{Float64}   # coupled block of the preconditioner
end
LayerStress(nc = 0) = LayerStress(
    _LayerShape[], Tuple{Int, Float64}[], fill(1:0, nc, 2), zeros(nc, 2), zeros(Int, nc, 2),
    _SquareRows(), _SquareRows(), _SquareRows(), Int[], Int[], trues(nc), Float64[], Float64[], Float64[],
    _LayerView[], Int[], Int[], Float64[], Tuple{Int, Float64}[], ntuple(_ -> Float64[], 9),
    _MimeticLDLT(Float64)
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
# aperture where the interface crosses a grid line. A part below a fiftieth of a cell
# therefore hands its stress, gradually, to its thicker neighbours of the same
# phase: it enters all differences with their velocity. All of them take a share:
# next to a corner two can be equally thick, and the smallest wave would choose. A
# part whose faces do not determine both components of its velocity keeps nothing.
function _layer_support!(w, s, Qt)
    n, t = length(s.mesh.faces), s.topology
    complete(c, p) = all(d -> !isempty(nzrange(Qt, _aperture_row(c, p, d))), 1:2)
    empty!(w.parts)
    for p in 1:2, c in axes(w.range, 1)
        first, total = length(w.parts) + 1, 0.0
        x = 50s.V[c, p] / t.spacing[c]^2
        own = 0 < x < 1 ? x^2 * (3 - 2x) : 1.0
        x > 0 && !complete(c, p) && (own = 0.0)
        push!(w.parts, (c, own))
        own < 1 && for q in 1:4, f in (t.sides[q, c], t.second[q, c])
            f > 0 || continue
            other = t.face_cells[1, f] == c ? t.face_cells[2, f] : t.face_cells[1, f]
            excess = s.apertures[f + (p - 1) * n] * s.V[other, p] - s.V[c, p]
            excess > 0 && complete(other, p) || continue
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
The resolved flows in phase `p` at distance `z` and arc length `l` from a segment, component
`axis`: shear flow with unit stress, rotation `l n - z t` and stretching `l t - z n`.
"""
@inline _resolved_flows(fit, viscosity, z, l, axis) = (
    t = layer_tangent(fit)[axis]; n = fit.normal[axis];
    (z * t / viscosity, l * n - z * t, l * t - z * n)
)

"Tangential velocity of phase `p` in cell `c` for these flows, taken through the reconstruction: what the cell sees on any cut."
function _resolved_flows_cell(w, s, Qt, fit, mu, c, p)
    n, tangent = length(s.mesh.faces), layer_tangent(fit)
    flows = (0.0, 0.0, 0.0)
    for d in 1:2, (q, share) in _cell_rows(w, c, p, d)
        iszero(share * tangent[d]) && continue
        for e in nzrange(Qt, q)
            i = rowvals(Qt)[e]
            v = share * tangent[d] * nonzeros(Qt)[e]
            flows = flows .+ v .* _resolved_flows(fit, mu[p], _wet_midpoint(s, fit, i)..., s.mesh.faces[mod1(i, n)].axis)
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
bilinearly, so that nothing jumps when the segment moves to the next cell. They are
taken where the segment is nearest to the centre of its cell: the ends of a chord in a
sliver are uncertain, and the forces would show it.
"""
function _along!(stencil, s, fit, direction)
    (; sides, face_cells, spacing) = s.topology
    c = fit.cells[2]
    h, ref = spacing[c], _layer_cell_ref(s.mesh, c)
    d = _layer_offset(s.mesh, fit.point, cellcenter(s.mesh, ref.block, ref.i, ref.j))
    distance = fit.normal[1] * d[1] + fit.normal[2] * d[2]
    position = map(x -> clamp(x * distance / h + 0.5, 0.0, 1.0), fit.normal)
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
Entries of a derivative of `component` of the face velocities, the volume means of the
phases, and its value for a shear flow with unit stress.
"""
function _derivative!(rows, w, s, fit, component, stencil, mu)
    n, tangent = length(s.mesh.faces), layer_tangent(fit)
    shear = 0.0
    for (f, weight) in stencil
        axis = s.mesh.faces[f].axis
        total = s.apertures[f] + s.apertures[n + f]
        (iszero(component[axis]) || iszero(total)) && continue
        for p in 1:2
            i = f + (p - 1) * n
            v = weight * component[axis] * s.apertures[i] / total
            iszero(v) && continue
            _entry!(rows, w.column[i], v)
            shear += v * tangent[axis] * _wet_midpoint(s, fit, i)[1] / mu[p]
        end
    end
    return shear
end

# The stress is continuous across the interface, not dU_t/dn: with the rotation a it
# is mu (dU_t/dn + a) in either phase.
function _resolved_forms!(w, s, fits, mu)
    rows = _clear!(w.flows)
    for fit in fits
        tangent, normal = layer_tangent(fit), fit.normal
        first = length(rows.slots) + 1
        shear = _derivative!(rows, w, s, fit, tangent, _along!(w.stencil, s, fit, normal), mu)
        stencil = _along!(w.stencil, s, fit, tangent)
        _derivative!(rows, w, s, fit, normal, stencil, mu)
        view(rows.values, first:length(rows.values)) .*= shear > 0 ? 1 / shear : 0.0
        _close!(rows, 0.0)
        for component in (normal, tangent)
            _derivative!(rows, w, s, fit, component, stencil, mu)
            _close!(rows, 0.0)
        end
    end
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
        unresolved = jump > 0 ? x^2 * (3 - 2x) : 0.0
        push!(w.shapes, _LayerShape(D, unresolved, fit.confidence * unresolved, 1 / jump))
    end
    return
end

# Tractions at the segments and the stress of the layers through the wet segments near them.
function _layer_squares!(w, s, Qt, layer, mu)
    rows, n, unknowns = _clear!(w.layer), length(s.mesh.faces), maximum(w.column)
    for (k, fit) in pairs(layer.fits)
        shape = w.shapes[k]
        if shape.weight > 0
            _jump!(rows, w, Qt, fit, 1.0)
            _close!(rows, fit.length * shape.weight * shape.traction)
        end
        shape.weight < 1 || continue
        jump = _resolved_flows_cell(w, s, Qt, fit, mu, fit.cells[2], 2) .-
            _resolved_flows_cell(w, s, Qt, fit, mu, fit.cells[1], 1)
        jump[1] > 0 || continue
        _jump!(rows, w, Qt, fit, 1.0)
        for m in 1:3
            _entry!(rows, unknowns + 3(k - 1) + m, -jump[m])
        end
        _close!(rows, fit.length * (1 - shape.weight) / jump[1])
    end
    for t in layer.traces
        fit, shape = layer.fits[t.fit], w.shapes[t.fit]
        f, p = mod1(t.slot, n), cld(t.slot, n)
        across = fit.normal[s.mesh.faces[f].axis]
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        h, D = s.topology.area[f], shape.D[p]
        weight = t.weight * shape.weight * _layer_reach((t.za + t.zb) / 2h)
        weight > 0 && s.V[i, p] > 0 && s.V[j, p] > 0 && !iszero(across) || continue
        difference = _unit_layer_cell(w, s, Qt, t.fit, fit, shape.D, mu, j, p) -
            _unit_layer_cell(w, s, Qt, t.fit, fit, shape.D, mu, i, p)
        C = s.apertures[t.slot] * h * across * _gauss_mean(t.za / D, t.zb / D) / difference
        0 < C < Inf || continue
        # The profile varies on the scale of its thickness at least: no conductance is above
        # this cap. A quotient beyond it means that the two cells hardly differ in the layer
        # through the segment: it tells no conductance and falls off to zero.
        cap = 4mu[p] * s.apertures[t.slot] * max(1.0, h / D)
        C = min(C, cap^2 / C)
        _tangential!(rows, w, Qt, layer_tangent(fit), j, p, 1.0)
        _tangential!(rows, w, Qt, layer_tangent(fit), i, p, -1.0)
        _close!(rows, weight * C)
    end
    return
end

# ---------------------------------------------------------------- stress rows of the mesh

# Unknown of every slot, and of every face that only pure cells touch.
function _layer_columns!(w, op)
    s, (; column, trace, pure) = op.s, w
    n, (; face_cells) = length(s.mesh.faces), s.topology
    fill!(resize!(column, 2n), 0)
    for j in axes(op.lift, 2), k in nzrange(op.lift, j)
        column[rowvals(op.lift)[k]] = j
    end
    for c in eachindex(pure)
        pure[c] = iszero(s.V[c, 1]) || iszero(s.V[c, 2])
    end
    for f in 1:n
        column[f] > 0 && column[n + f] > 0 && column[f] != column[n + f] || continue
        pure[face_cells[1, f]] = pure[face_cells[2, f]] = false
    end
    resize!(trace, n)
    for f in 1:n
        trace[f] = pure[face_cells[1, f]] && pure[face_cells[2, f]] ? max(column[f], column[n + f]) : 0
    end
    return
end

"Append `x` times the mean of the phase velocities on face `f`, weighted with the masses in its two cells."
@inline function _face_mean!(terms, s, f, x)
    n, i, j = length(s.mesh.faces), s.topology.face_cells[1, f], s.topology.face_cells[2, f]
    mass(p) = s.apertures[f + (p - 1) * n] > 0 ? s.density[p] * (s.V[i, p] + s.V[j, p]) : 0.0
    liquid, gas = mass(1), mass(2)
    liquid > 0 && push!(terms, (f, x * liquid / (liquid + gas)))
    gas > 0 && push!(terms, (n + f, x * gas / (liquid + gas)))
    return
end

"""
Slots and weights of the mass-weighted mixture velocity on face `f`. Next to the
interface the momentum of the scheme sits in the cells (the inertia is not diagonal
there), and a uniform force accelerates all slots alike only if the mixture averages the
velocities of the cells. That smooths the velocity along the axis; the same average of
the face means is replaced by the face mean itself, which leaves the sum of the force.
"""
function _mixture!(terms, w, s, Qt, f)
    n, axis = length(s.mesh.faces), s.mesh.faces[f].axis
    empty!(terms)
    total = 0.0
    for e in 1:2
        c, before = s.topology.face_cells[e, f], total
        for p in 1:2
            mass, i, first = s.density[p] * s.V[c, p], f + (p - 1) * n, length(terms)
            mass > 0 || continue
            if w.pure[c]
                s.apertures[i] > 0 && push!(terms, (i, mass))
            else
                for (q, share) in _cell_rows(w, c, p, axis), k in nzrange(Qt, q)
                    push!(terms, (rowvals(Qt)[k], mass * share * nonzeros(Qt)[k]))
                end
            end
            length(terms) > first && (total += mass)
        end
        low, high = axis == 1 ? (4, 2) : (1, 3)
        g = s.topology.sides[low, c], s.topology.sides[high, c]
        if !w.pure[c] && all(>(0), g)
            _face_mean!(terms, s, f, total - before)
            _face_mean!(terms, s, g[1], (before - total) / 2)
            _face_mean!(terms, s, g[2], (before - total) / 2)
        end
    end
    for k in eachindex(terms)
        terms[k] = (terms[k][1], terms[k][2] / total)
    end
    return terms
end

"Mixture velocity on a face for the layer `D` of `fit` with unit traction."
function _mixture_layer(terms, s, fit, D, mu)
    n, tangent, x = length(s.mesh.faces), layer_tangent(fit), 0.0
    for (i, weight) in terms
        v = weight * tangent[s.mesh.faces[mod1(i, n)].axis]
        iszero(v) || (x += v * _unit_layer(D, mu, cld(i, n), layer_range(s, fit, i)...))
    end
    return x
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

"""
Difference between the resolved flows in the centre of face `f` with viscosity
`viscosity` and their mixture velocity.
"""
function _mixture_error(terms, s, f, fit, viscosity, mu)
    n, mesh = length(s.mesh.faces), s.mesh
    tangent = layer_tangent(fit)
    x = _layer_offset(mesh, mesh.faces[f].center, fit.point)
    z, l = fit.normal[1] * x[1] + fit.normal[2] * x[2], tangent[1] * x[1] + tangent[2] * x[2]
    error = _resolved_flows(fit, viscosity, z, l, mesh.faces[f].axis)
    for (i, weight) in terms
        error = error .- weight .* _resolved_flows(fit, mu[cld(i, n)], _wet_midpoint(s, fit, i)..., mesh.faces[mod1(i, n)].axis)
    end
    return error
end

# Stress rows that see a layer or a cut face. The strain of the layers is weighted
# along the segments like the traces of the faces.
function _near_squares!(w, s, Qt, layer, diffusion, mu)
    rows, mesh, unknowns = _clear!(w.near), s.mesh, maximum(w.column)
    n, nc = length(mesh.faces), size(s.V, 1)
    (; strain, strain_transpose, stress_weights, stress_measures) = diffusion
    weights = copyto!(resize!(w.weights, length(stress_weights)), stress_weights)
    views = empty!(w.views)
    seen, stamp = fill!(resize!(w.seen, length(weights)), 0), fill!(resize!(w.stamp, n), 0)
    value = resize!(w.value, n)
    for t in layer.traces       # in the order of the fits
        fit, shape = layer.fits[t.fit], w.shapes[t.fit]
        h, tangent = s.topology.spacing[fit.cells[1]], layer_tangent(fit)
        _layer_reach((t.za + t.zb) / 2h) > 0 || continue
        for e in nzrange(strain, mod1(t.slot, n))
            q = rowvals(strain)[e]
            seen[q] == t.fit && continue
            seen[q] = t.fit
            d = _layer_offset(mesh, _stress_location(mesh, nc, strain_transpose, q), fit.point)
            weight = fit.length * _layer_window((tangent[1] * d[1] + tangent[2] * d[2]) / h)
            weight > 1.0e-14h || continue
            share = shape.weight * _layer_reach(abs(fit.normal[1] * d[1] + fit.normal[2] * d[2]) / h)
            viscosity = stress_weights[q] / stress_measures[q]
            g, smooth = 0.0, (0.0, 0.0, 0.0)
            for k in nzrange(strain_transpose, q)
                f, x = rowvals(strain_transpose)[k], nonzeros(strain_transpose)[k]
                fresh = share > 0 && stamp[f] != t.fit
                fresh || shape.weight < 1 || (g += share > 0 ? x * value[f] : 0.0; continue)
                terms = _mixture!(w.stencil, w, s, Qt, f)
                if fresh
                    stamp[f] = t.fit
                    value[f] = shape.traction * _mixture_layer(terms, s, fit, shape.D, mu)
                end
                share > 0 && (g += x * value[f])
                shape.weight < 1 && (smooth = smooth .+ x .* _mixture_error(terms, s, f, fit, viscosity, mu))
            end
            push!(views, _LayerView(q, t.fit, weight, share, g, smooth))
        end
    end
    # Every row on a face without a trace, whether it sees a layer or not.
    for f in 1:n
        w.trace[f] == 0 || continue
        for e in nzrange(strain, f)
            q = rowvals(strain)[e]
            seen[q] == -1 && continue
            seen[q] = -1
            push!(views, _LayerView(q, 0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)))
        end
    end
    sort!(views)
    at = 1
    while at <= length(views)
        q, stop = views[at].row, at
        total = layered = 0.0
        while stop <= length(views) && views[stop].row == q
            total += views[stop].weight
            layered += views[stop].weight * views[stop].share
            stop += 1
        end
        c = total > 0 ? layered / total : 0.0
        for (part, thin) in ((c, true), (1 - c, false))
            part > 1.0e-12 || continue
            for k in nzrange(strain_transpose, q)
                for (i, weight) in _mixture!(w.stencil, w, s, Qt, rowvals(strain_transpose)[k])
                    _entry!(rows, w.column[i], weight * nonzeros(strain_transpose)[k])
                end
            end
            for view in Base.view(views, at:(stop - 1))
                iszero(view.weight) && continue
                x = view.weight / (total * part)
                if thin
                    _jump!(rows, w, Qt, layer.fits[view.fit], -x * view.share * view.strain)
                else
                    x *= 1 - w.shapes[view.fit].weight
                    for m in 1:3
                        iszero(view.smooth[m]) || _entry!(rows, unknowns + 3(view.fit - 1) + m, x * view.smooth[m])
                    end
                end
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
    s, Qt = _layer_geometry(op.s, layer.flags), layer.gather
    mu, rho = model.dynamic_viscosity, model.density
    _layer_support!(w, s, Qt)
    _layer_columns!(w, op)
    _layer_shapes!(w, s, Qt, layer.fits, mu, mu ./ rho, dt)
    _resolved_forms!(w, s, layer.fits, mu)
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
    # The unknowns followed by the resolved flows, and the forces on both.
    n, flows = length(x), w.flows
    z = copyto!(resize!(w.vectors[8], n + length(flows.weights)), x)
    force = fill!(resize!(w.vectors[9], length(z)), 0.0)
    @inbounds for r in eachindex(flows.weights)
        z[n + r] = _form(flows, r, x)
    end
    for rows in (w.layer, w.near)
        @inbounds for r in eachindex(rows.weights)
            _scatter!(force, rows, r, a * rows.weights[r] * _form(rows, r, z))
        end
    end
    @inbounds for r in eachindex(flows.weights)
        _scatter!(force, flows, r, force[n + r])
    end
    y .+= view(force, 1:n)
    return y
end

mul!(y, A::_LayerViscous, x) = _layer_stress_add!(mul!(y, A.mass, x), A.stress, A.diffusion, x, A.shift)

# Block Jacobi: the coupled inertia with the squares of the layers that are stiff
# against it exactly, everything else by its diagonal.
function _layer_block(A::_LayerViscous)
    (; flows, layer, near, trace, weights) = A.stress
    M, strain = A.mass, A.diffusion.strain
    n = size(M, 1)
    diagonal, coupled = zeros(n + length(flows.weights)), falses(n)
    for j in 1:n, k in nzrange(M, j)
        rowvals(M)[k] == j ? (diagonal[j] = nonzeros(M)[k]) : (coupled[j] = true)
    end
    for f in eachindex(trace)
        trace[f] > 0 || continue
        for k in nzrange(strain, f)
            diagonal[trace[f]] += A.shift * weights[rowvals(strain)[k]] * nonzeros(strain)[k]^2
        end
    end
    function add_diagonal!(rows, r, weight)
        for k in _entries(rows, r)
            diagonal[rows.slots[k]] += weight * rows.values[k]^2
        end
        return
    end
    foreach(r -> add_diagonal!(near, r, A.shift * near.weights[r]), eachindex(near.weights))
    stiff = falses(length(layer.weights))
    for r in eachindex(stiff)
        weight = A.shift * layer.weights[r]
        stiff[r] = any(k -> layer.slots[k] <= n && weight * layer.values[k]^2 > 0.05diagonal[layer.slots[k]], _entries(layer, r))
        stiff[r] || (add_diagonal!(layer, r, weight); continue)
        for k in _entries(layer, r)
            layer.slots[k] <= n && (coupled[layer.slots[k]] = true)
        end
    end
    foreach(r -> add_diagonal!(flows, r, diagonal[n + r]), eachindex(flows.weights))
    resize!(diagonal, n)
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
        max(layer.slots[k], layer.slots[l]) <= n || continue
        v = A.shift * layer.weights[r] * layer.values[k] * layer.values[l]
        add!(index[layer.slots[k]], index[layer.slots[l]], v)
    end
    factor = A.stress.factor
    isempty(band) || _mimetic_ldlt!(factor, Symmetric(sparse(I, J, V, length(band), length(band))))
    diagonal[band] .= 1.0
    return _WetBlock(diagonal, band, factor, zeros(length(band)), zeros(length(band)))
end

# Conjugate gradients from zero, at most `limit` steps; `stats.cycles` counts those of all
# solves. The residual is measured in the norm of the preconditioner `B`: light parts
# count as much as heavy ones.
function _layer_solve!(x, A, B, b, stats, tolerance, limit)
    r, z, p, q = map(v -> resize!(v, length(b)), A.stress.vectors[1:4])
    fill!(x, 0.0)
    ldiv!(z, B, copyto!(r, b))
    copyto!(p, z)
    start = square = dot(r, z)
    last = stats.cycles + limit
    while square > tolerance^2 * start && stats.cycles < last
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
    growth = layer_growth!(zeros(length(u)), layer, op.s, op.metric, model.density, model.dynamic_viscosity, dt)
    force = op.lift' * growth
    force ./= dt
    first_stage, second_stage, rhs = map(v -> resize!(v, length(x)), w.vectors[5:7])
    _layer_stress_add!(copyto!(rhs, force), w, diffusion, x, -1.0)
    _layer_solve!(first_stage, A, B, rhs, stats, 1.0e-12, limit)
    @. second_stage = x + (1 - g) * dt * first_stage
    _layer_stress_add!(copyto!(rhs, force), w, diffusion, second_stage, -1.0)
    _layer_solve!(second_stage, A, B, rhs, stats, 1.0e-12, limit)
    @. x += dt * ((1 - g) * first_stage + g * second_stage)
    return mul!(u, op.lift, x)
end
