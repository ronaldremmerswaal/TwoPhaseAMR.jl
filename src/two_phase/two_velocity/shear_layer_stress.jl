# Viscous stress of the two phase velocities with the fitted interface layers.
#
# With U the phase velocities of the cells, j_k = t . (U_g - U_l) the jump at
# segment k and J_k the jump of its layer for unit traction, the dissipation is
#
#   u' K u = sum_k (len_k / J_k) j_k^2                            interface traction
#          + sum_S w C_S (t . (U_j - U_i))^2                      layer stress through wet segments
#          + sum_r W_r (1 - c_r) (e_r R u)^2                      stress rows of the mesh
#          + sum_r W_r c_r (e_r R u - sum_k w_rk g_rk j_k / J_k)^2    and the same without the layer
#
# C_S is the momentum flux of the layer through the wet segment S between cells i
# and j per unit difference of its cell velocities, e_r a strain row of the mesh, R
# the mass-weighted mixture and g_rk the strain that row r sees in the unit layer. The
# share c_r of a row fades with its distance from the interface. It must blend the two
# squares: a faded strain inside one square would leave stress of the layer in the
# row, and the row would hand it back to the interface as traction.
# The fitted thicknesses only change positive coefficients: K is symmetric positive
# semidefinite and conserves momentum for any fit. The stresses of a straight
# Rayleigh layer are exact in every cell and phase, at any slope and thickness.
# Without confidence in the fit the profile is linear: series resistances between
# the phase means, the two-fluid scheme of a resolved layer.

"""
One profile of a segment: thicknesses `D` and `scale`, its traction per unit jump
times its share. A fit has two: the fitted layer with the confidence as share, and
a linear profile for the rest.
"""
struct _LayerShare
    D::NTuple{2, Float64}
    scale::Float64
end

"Squares `weight * (values . x[slots])^2` in compressed rows over the independent unknowns `x`."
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

"""
Viscous operator of one step. `layer` holds the squares of the fitted layers and
`near` the stress rows of the mesh around the interface; the other stress rows, with
their weight in `weights`, act on faces with a single velocity, `trace`.
"""
struct LayerStress
    shares::Vector{NTuple{2, _LayerShare}}      # of every fit
    parts::Vector{Tuple{Int, Float64}}  # cells that carry the stress of a part, with their shares
    range::Matrix{UnitRange{Int}}       # parts of every cell and phase
    unit::Matrix{NTuple{2, Float64}}    # unit layers in a cell part for the fit `fresh`
    fresh::Matrix{Int}
    layer::_SquareRows
    near::_SquareRows
    column::Vector{Int}             # independent unknown of every slot, 0: dry
    trace::Vector{Int}              # unknown of a face with a single velocity
    cell::BitVector                 # cells that enter the mixture with their velocity
    weights::Vector{Float64}
    face::Vector{Float64}
    strain::Vector{Float64}
    views::Vector{Tuple{Int, Int, Float64, Float64, Float64}}   # row, fit, weight, strain of the layer, share
    seen::Vector{Int}
    stamp::Vector{Int}
    value::Vector{Float64}
    vectors::NTuple{7, Vector{Float64}}
end
LayerStress(nc = 0) = LayerStress(
    NTuple{2, _LayerShare}[], Tuple{Int, Float64}[], fill(1:0, nc, 2), fill((0.0, 0.0), nc, 2), zeros(Int, nc, 2),
    _SquareRows(), _SquareRows(), Int[], Int[], falses(nc), Float64[], Float64[], Float64[],
    Tuple{Int, Int, Float64, Float64, Float64}[], Int[], Int[], Float64[], ntuple(_ -> Float64[], 7)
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

"Both profiles of a fit in that average, for a unit jump."
@inline _unit_jump((thin, linear)::NTuple{2, _LayerShare}, mu, p, za, zb) =
    thin.scale * _unit_layer(thin.D, mu, p, za, zb) + linear.scale * _unit_layer(linear.D, mu, p, za, zb)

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

"Tangential velocity of phase `p` in cell `c` for unit traction in the two profiles of fit `k`."
function _unit_layer_cell(w, s, Qt, k, fit, mu, c, p)
    w.fresh[c, p] == k && return w.unit[c, p]
    n, tangent = length(s.mesh.faces), layer_tangent(fit)
    thin, linear = w.shares[k]
    x = y = 0.0
    for d in 1:2, (q, share) in _cell_rows(w, c, p, d)
        iszero(share * tangent[d]) && continue
        for e in nzrange(Qt, q)
            i = rowvals(Qt)[e]
            v = share * tangent[d] * nonzeros(Qt)[e] * tangent[s.mesh.faces[mod1(i, n)].axis]
            iszero(v) && continue
            za, zb = layer_range(s, fit, i)
            x += v * _unit_layer(thin.D, mu, p, za, zb)
            y += v * _unit_layer(linear.D, mu, p, za, zb)
        end
    end
    w.fresh[c, p] = k
    return w.unit[c, p] = (x, y)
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

# ---------------------------------------------------------------- squares

function _layer_shares!(w, s, Qt, fits, mu, nu, dt)
    fill!(w.fresh, 0)
    empty!(w.shares)
    for (k, fit) in pairs(fits)
        far = 1.0e4 * maximum(c -> s.topology.spacing[c], fit.cells)
        thin = ntuple(p -> _layer_mid(fit.thickness[p], nu[p], dt), 2)
        push!(w.shares, (_LayerShare(thin, fit.confidence), _LayerShare((far, far), 1 - fit.confidence)))
        gas = _unit_layer_cell(w, s, Qt, k, fit, mu, fit.cells[2], 2)
        liquid = _unit_layer_cell(w, s, Qt, k, fit, mu, fit.cells[1], 1)
        w.shares[k] = map(w.shares[k], gas, liquid) do share, u, v
            _LayerShare(share.D, u > v ? share.scale / (u - v) : 0.0)
        end
    end
    return
end

# Interface traction and the stress of the layers through the wet segments near them.
function _layer_squares!(w, s, Qt, layer, mu)
    rows, n = _clear!(w.layer), length(s.mesh.faces)
    for (k, fit) in pairs(layer.fits)
        scale = w.shares[k][1].scale + w.shares[k][2].scale
        scale > 0 || continue
        _jump!(rows, w, Qt, fit, 1.0)
        _close!(rows, fit.length * scale)
    end
    for t in layer.traces
        fit = layer.fits[t.fit]
        f, p = mod1(t.slot, n), cld(t.slot, n)
        across = fit.normal[s.mesh.faces[f].axis]
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        s.V[i, p] > 0 && s.V[j, p] > 0 && !iszero(across) || continue
        h = s.topology.area[f]
        before = _unit_layer_cell(w, s, Qt, t.fit, fit, mu, i, p)
        after = _unit_layer_cell(w, s, Qt, t.fit, fit, mu, j, p)
        stress = total = 0.0
        for (share, u, v) in zip(w.shares[t.fit], before, after)
            total += share.scale
            flux = s.apertures[t.slot] * h * across * _gauss_mean(t.za / share.D[p], t.zb / share.D[p])
            C = flux / (v - u)
            # The profile varies on the scale of its thickness at least.
            0 < C < Inf && (stress += share.scale * min(C, 4mu[p] * s.apertures[t.slot] * max(1.0, h / share.D[p])))
        end
        stress > 0 || continue
        _tangential!(rows, w, Qt, layer_tangent(fit), j, p, 1.0)
        _tangential!(rows, w, Qt, layer_tangent(fit), i, p, -1.0)
        _close!(rows, t.weight * stress / total)
    end
    return
end

# ---------------------------------------------------------------- stress rows of the mesh

# Next to the interface the momentum of the scheme sits in the cells (the inertia is
# not diagonal there): a uniform force accelerates uniformly only if the mixture
# averages cell velocities. Elsewhere the mixture is the face value itself.
function _layer_columns!(w, op)
    s, (; column, trace, cell) = op.s, w
    n = length(s.mesh.faces)
    fill!(resize!(column, 2n), 0)
    for j in axes(op.lift, 2), k in nzrange(op.lift, j)
        column[rowvals(op.lift)[k]] = j
    end
    for c in eachindex(cell)
        cell[c] = s.V[c, 1] > 0 && s.V[c, 2] > 0
    end
    for f in 1:n
        column[f] > 0 && column[n + f] > 0 && column[f] != column[n + f] || continue
        cell[s.topology.face_cells[1, f]] = cell[s.topology.face_cells[2, f]] = true
    end
    resize!(trace, n)
    for f in 1:n
        near = cell[s.topology.face_cells[1, f]] || cell[s.topology.face_cells[2, f]]
        trace[f] = near ? 0 : max(column[f], column[n + f])
    end
    return
end

"Call `visit(slot, weight)` for the terms of the mixture velocity on face `f`; `pass` 1 returns their mass."
@inline function _mixture_terms(visit, w, s, Qt, f, pass)
    n, axis = length(s.mesh.faces), s.mesh.faces[f].axis
    mass = 0.0
    for e in 1:2, p in 1:2
        c = s.topology.face_cells[e, f]
        m = s.density[p] * s.V[c, p]
        m > 0 || continue
        slot = f + (p - 1) * n
        if w.cell[c]
            rows = _cell_rows(w, c, p, axis)
            all(row -> iszero(row[2]) || isempty(nzrange(Qt, row[1])), rows) && continue
            mass += m
            pass == 1 && continue
            for (q, share) in rows
                iszero(share) && continue
                for k in nzrange(Qt, q)
                    visit(rowvals(Qt)[k], m * share * nonzeros(Qt)[k])
                end
            end
        elseif s.apertures[slot] > 0
            mass += m
            pass == 1 || visit(slot, m)
        end
    end
    return mass
end

"Entries of `x R u` for the mixture velocity on face `f`."
function _mixture!(rows, w, s, Qt, f, x)
    w.trace[f] > 0 && return _entry!(rows, w.trace[f], x)
    mass = _mixture_terms((_, _) -> nothing, w, s, Qt, f, 1)
    mass > 0 && _mixture_terms((slot, m) -> _entry!(rows, w.column[slot], x * m / mass), w, s, Qt, f, 2)
    return
end

"Mixture velocity on face `f` of the layers `shares` of `fit` per unit jump."
function _mixture_layer(w, s, Qt, f, fit, shares, mu)
    n, tangent = length(s.mesh.faces), layer_tangent(fit)
    function value(slot)
        t = tangent[s.mesh.faces[mod1(slot, n)].axis]
        return iszero(t) ? 0.0 : t * _unit_jump(shares, mu, cld(slot, n), layer_range(s, fit, slot)...)
    end
    w.trace[f] > 0 && return value(s.apertures[f] > 0 ? f : n + f)
    sum = Ref(0.0)
    mass = _mixture_terms((slot, m) -> (sum[] += m * value(slot); nothing), w, s, Qt, f, 2)
    return mass > 0 ? sum[] / mass : 0.0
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
    for t in layer.traces       # in the order of the fits
        fit, shares = layer.fits[t.fit], w.shares[t.fit]
        h, tangent = s.topology.spacing[fit.cells[1]], layer_tangent(fit)
        for e in nzrange(strain, mod1(t.slot, n))
            q = rowvals(strain)[e]
            seen[q] == t.fit && continue
            seen[q] = t.fit
            d = _layer_offset(mesh, _stress_location(mesh, nc, strain_transpose, q), fit.point)
            reach = _layer_reach(abs(fit.normal[1] * d[1] + fit.normal[2] * d[2]) / h)
            weight = fit.length * _layer_window((tangent[1] * d[1] + tangent[2] * d[2]) / h) * reach^2
            weight > 1.0e-14h || continue
            g = 0.0
            for k in nzrange(strain_transpose, q)
                f = rowvals(strain_transpose)[k]
                if stamp[f] != t.fit
                    stamp[f] = t.fit
                    value[f] = _mixture_layer(w, s, Qt, f, fit, shares, mu)
                end
                g += nonzeros(strain_transpose)[k] * value[f]
            end
            push!(views, (q, t.fit, weight, g, reach))
        end
    end
    for f in 1:n
        w.trace[f] == 0 || continue
        for e in nzrange(strain, f)
            q = rowvals(strain)[e]
            seen[q] == -1 && continue
            seen[q] = -1
            push!(views, (q, 0, 0.0, 0.0, 0.0))
        end
    end
    sort!(views)
    at = 1
    while at <= length(views)
        q, total, share, stop = views[at][1], 0.0, 0.0, at
        while stop <= length(views) && views[stop][1] == q
            total += views[stop][3]
            share += views[stop][3] * views[stop][5]
            stop += 1
        end
        total > 0 && (share /= total)
        for (part, layered) in ((1 - share, false), (share, true))
            part > 0 || continue
            for k in nzrange(strain_transpose, q)
                _mixture!(rows, w, s, Qt, rowvals(strain_transpose)[k], nonzeros(strain_transpose)[k])
            end
            for m in at:(stop - 1)
                _, k, weight, g, reach = views[m]
                layered && !iszero(weight * g) &&
                    _jump!(rows, w, Qt, layer.fits[k], -weight * reach / (total * share) * g)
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
    _layer_shares!(w, s, Qt, layer.fits, mu, mu ./ rho, dt)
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
