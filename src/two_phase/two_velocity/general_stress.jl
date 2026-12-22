"""
    GeneralShear()

Opt-in viscous coupling for [`FluxMimeticProjection`](@ref).  Select with
`TwoVelocityModel(FluxMimeticProjection(fitted_residual=:geometric), GeneralShear())`.
It replaces the mixture shear and the interphase drag by a Green-type
two-phase stress on arbitrary wet geometry, without a channel, symmetry or
periodicity assumption.  The operator is assembled sparsely from the wet
reconstruction and the existing diffusion strain/interpolation data.

The construction is valid locally: regular full-square vertices and cells
with a planar wet reconstruction use the general stress; cells on level
transitions, at embedded solids, at walls or with a defective/folded
reconstruction fall back cell by cell to the native wet operator.  A
nonzero viscosity on a supported configuration defines a symmetric positive
semidefinite stiffness that conserves a common translation and dissipates
every non-rigid field; both statements hold at the midpoint viscous step.
"""
struct GeneralShear end

const _GeneralRow = SparseVector{Float64, Int}

# Local sparse rows carry only a handful of entries. Combining them through
# the generic SparseVector operations allocates temporaries, copies and
# binary searches per entry; merge the sorted index lists directly instead.
@inline function _row_combine(a::_GeneralRow, b::_GeneralRow, sa::Float64, sb::Float64)
    ia, va = nonzeroinds(a), nonzeros(a)
    ib, vb = nonzeroinds(b), nonzeros(b)
    na, nb = length(ia), length(ib)
    inds = Vector{Int}(undef, na + nb)
    vals = Vector{Float64}(undef, na + nb)
    i = j = used = 1
    @inbounds while i <= na && j <= nb
        ai, bj = ia[i], ib[j]
        if ai < bj
            v = sa * va[i]
            i += 1
            iszero(v) && continue
        elseif bj < ai
            v = sb * vb[j]
            j += 1
            iszero(v) && continue
        else
            v = sa * va[i] + sb * vb[j]
            i += 1
            j += 1
            iszero(v) && continue
        end
        inds[used] = min(ai, bj)
        vals[used] = v
        used += 1
    end
    @inbounds while i <= na
        v = sa * va[i]
        if !iszero(v)
            inds[used] = ia[i]
            vals[used] = v
            used += 1
        end
        i += 1
    end
    @inbounds while j <= nb
        v = sb * vb[j]
        if !iszero(v)
            inds[used] = ib[j]
            vals[used] = v
            used += 1
        end
        j += 1
    end
    resize!(inds, used - 1)
    resize!(vals, used - 1)
    return SparseVector(length(a), inds, vals)
end

@inline _row_add(a::_GeneralRow, b::_GeneralRow) = _row_combine(a, b, 1.0, 1.0)
@inline _row_sub(a::_GeneralRow, b::_GeneralRow) = _row_combine(a, b, 1.0, -1.0)

function _row_scale(a::_GeneralRow, s::Float64)
    inds = nonzeroinds(a)
    va = nonzeros(a)
    outinds = Vector{Int}(undef, length(inds))
    out = Vector{Float64}(undef, length(inds))
    used = 0
    @inbounds for i in eachindex(inds)
        v = s * va[i]
        if !iszero(v)
            used += 1
            outinds[used] = inds[i]
            out[used] = v
        end
    end
    resize!(outinds, used)
    resize!(out, used)
    return SparseVector(length(a), outinds, out)
end

function _row_div(a::_GeneralRow, s::Float64)
    inds = nonzeroinds(a)
    va = nonzeros(a)
    outinds = Vector{Int}(undef, length(inds))
    out = Vector{Float64}(undef, length(inds))
    used = 0
    @inbounds for i in eachindex(inds)
        v = va[i] / s
        if !iszero(v)
            used += 1
            outinds[used] = inds[i]
            out[used] = v
        end
    end
    resize!(outinds, used)
    resize!(out, used)
    return SparseVector(length(a), outinds, out)
end

struct _GeneralVertex
    faces::NTuple{4, Int}        # u below/above, v left/right
    z::NTuple{2, _GeneralRow}    # common endpoint velocity
    halves::NTuple{4, _GeneralRow}
    jump::NTuple{3, _GeneralRow} # liquid minus gas: u_y, v_x, u_x (= -v_y)
    f::NTuple{4, Float64}        # hat-weighted incident liquid lengths
end

struct _GeneralFit
    x::Float64
    y::Float64
    p::NTuple{2, Float64}
    h::Float64
    μ::NTuple{2, Float64}
    w::Float64
    B::Matrix{Float64}
end

@inline _general_fraction(q, c) =
    q.s.V[c, 1] / (q.s.V[c, 1] + q.s.V[c, 2])

@inline _general_mixed(q, c) = min(q.s.V[c, 1], q.s.V[c, 2]) > 0

@inline function _general_harmonic(a, μ)
    a = clamp(a, 0.0, 1.0)
    denominator = a / μ[1] + (1 - a) / μ[2]
    return isfinite(denominator) && denominator > 0 ? inv(denominator) : NaN
end

_general_openface(q, g) = g > 0 &&
    (isnothing(q.field.geometry) || isone(q.field.geometry.aperture[g])) &&
    !iszero(q.col[g] + q.col[g + length(q.a)])

# Effective face data for the affine jet. A face cut by a solid is open on
# one end; its open interval has an actual midpoint and length. Pure-phase
# faces then use that interval exactly, while a mixed partial face (both
# phase slots wet) is not represented by one affine trace and returns
# `nothing`, making the owning cell fall back locally to the native stress.
function _general_face_surrogate(q, g)
    g > 0 || return nothing
    nf = length(q.a)
    iszero(q.col[g] + q.col[g + nf]) && return nothing
    face = q.s.mesh.faces[g]
    geom = q.field.geometry
    if isnothing(geom) || isone(geom.aperture[g])
        return (; center = face.center, area = face.area, axis = face.axis)
    end
    aperture = geom.aperture[g]
    aperture > 0 || return nothing
    l, r = q.col[g], q.col[g + nf]
    l > 0 && r > 0 && l != r && return nothing
    _, _, lo, hi, _, _ = _ls_stag_open_part(geom, face, aperture)
    center = Base.setindex(face.center, (lo + hi) / 2, 3 - face.axis)
    isfinite(center[1]) && isfinite(center[2]) || return nothing
    return (; center, area = face.area * aperture, axis = face.axis)
end

# A fit or transition star that touches a cut cell does not satisfy the
# full-square affine hypothesis.  Fall back locally to the native operator.
function _general_clean_star(q, cells)
    geom = q.field.geometry
    isnothing(geom) && return true
    for c in cells
        1 <= c <= length(q.refs) || return false
        isone(_get(geom.open_fraction, q.refs[c])) || return false
    end
    return true
end

# A transition stress row whose interpolation or facet support touches a
# solid-cut cell belongs to the LS-STAG box closure; keep it native.
function _general_clean_rows(q, d, rr)
    geom = q.field.geometry
    isnothing(geom) && return true
    P, E = d.stress_interpolation_transpose, d.strain_transpose
    nrefs = length(q.refs)
    for r in rr
        for k in nzrange(P, r)
            c = rowvals(P)[k]
            (1 <= c <= nrefs && isone(_get(geom.open_fraction, q.refs[c]))) || return false
        end
        for k in nzrange(E, r)
            iszero(nonzeros(E)[k]) && continue
            g = rowvals(E)[k]
            isnothing(_general_face_surrogate(q, g)) && return false
            for i in 1:2
                c = q.s.topology.face_cells[i, g]
                (1 <= c <= nrefs && isone(_get(geom.open_fraction, q.refs[c]))) || return false
            end
        end
    end
    return true
end

function _general_box_row(d, rr)
    box = d.box_traces
    isnothing(box) && return false
    for patch in box, row in patch.rows
        row in rr && return true
    end
    return false
end

# Stress is tested in the reduced *velocity* coordinates, never on the
# corrected pressure carrier. The mean is by open length, not density.
function _general_traces(op, field)
    s = op.s
    nf = length(s.mesh.faces)
    col = zeros(Int, 2nf)
    for j in axes(op.lift, 2), k in nzrange(op.lift, j)
        col[rowvals(op.lift)[k]] = j
    end
    a = zeros(nf)
    flags = _mimetic_face_sides!(Int8[], field, s.topology, s.apertures)
    rows, cols, vals = Int[], Int[], Float64[]
    split = Int[]
    for f in 1:nf
        l, g = col[f], col[f + nf]
        l == g == 0 && continue
        a[f] = s.apertures[f] / (s.apertures[f] + s.apertures[f + nf])
        if l == g || min(l, g) == 0
            push!(rows, f); push!(cols, max(l, g)); push!(vals, 1.0)
        else
            push!(rows, f, f); push!(cols, l, g); push!(vals, a[f], 1 - a[f]); push!(split, f)
        end
    end
    R = sparse(rows, cols, vals, nf, length(op.slots))
    refs = _cell_references(s.mesh)
    return (;
        s, field, refs, col, a, flags, split, R, Rt = copy(R'),
        grid = BitSet(s.grid),
    )
end

# PLIC n points to gas, t=(ny,-nx). Use the actual line-length-weighted
# distribution of orientations, not a graph direction or a preferred phase.
# Return `nothing` for a degenerate or non-finite reconstruction so the cell
# falls back locally to the native operator.
function _general_plane(q, c)
    field = q.field
    ref = q.refs[c]
    x, y = _get(field.normal_x, ref), _get(field.normal_y, ref)
    r = hypot(x, y)
    (r > 0 && isfinite(r)) || return nothing
    d = _get(field.intercept, ref) / r
    x /= r; y /= r
    isfinite(d) || return nothing
    # projected length on the longer axis
    a, b = max(abs(x), abs(y)), min(abs(x), abs(y))
    L = iszero(b) ? 1 / a :
        (clamp((abs(d) + a / 2) / b, -0.5, 0.5) - clamp((abs(d) - a / 2) / b, -0.5, 0.5)) / a
    isfinite(L) && L > 0 || return nothing
    return (x, y, d, L)
end

function _general_planes(q)
    nc = size(q.s.V, 1)
    planes = Vector{Union{Nothing, NTuple{4, Float64}}}(undef, nc)
    for c in 1:nc
        planes[c] = _general_mixed(q, c) ? _general_plane(q, c) : nothing
    end
    return planes
end

# The half-interval between a wet mean and the vertex sees a linear hat,
# not the colour at its midpoint. Integrating a linear kink gives a² if
# liquid is distant, 1-(1-a)² if adjacent. Both sides use the same z.
function _general_hat(q, f, lower)
    a = clamp(q.a[f], 0.0, 1.0)
    f in q.grid && return a
    return lower == (q.flags[f] == _MIMETIC_LIQUID_LOW) ? a^2 : a * (2 - a)
end

function _general_finite(row::_GeneralRow)
    return all(isfinite, nonzeros(row))
end

function _general_vertex(q, Et, faces, cells, h, μ, planes)
    nslots = size(Et, 1)
    all(g -> g > 0, faces) || return nothing
    f = ntuple(i -> _general_hat(q, faces[i], isodd(i)), 4)
    fy, fx = (f[1] + f[2]) / 2, (f[3] + f[4]) / 2
    fc = sum(c -> _general_fraction(q, c), cells) / 4
    U = ntuple(i -> q.Rt[:, faces[i]], 4)
    du, dv = _row_div(_row_sub(U[2], U[1]), h), _row_div(_row_sub(U[4], U[3]), h)
    normals = NTuple{3, Float64}[]
    for c in cells
        1 <= c <= size(q.s.V, 1) || return nothing
        _general_mixed(q, c) || continue
        p = planes[c]
        isnothing(p) && return nothing
        push!(normals, (p[1], p[2], p[4]))
    end
    for g in faces
        g in q.grid || continue
        push!(normals, q.s.mesh.faces[g].axis == 1 ? (1.0, 0.0, 1.0) : (0.0, 1.0, 1.0))
    end
    if isempty(normals)
        # Pure square vertex: no interface compliance, no strain coupling.
        z = (_row_scale(_row_add(U[1], U[2]), 0.5), _row_scale(_row_add(U[3], U[4]), 0.5))
        halves = (du, du, dv, dv)
        J = ntuple(_ -> spzeros(nslots), 3)
        all(_general_finite, (z..., halves..., J...)) || return nothing
        return _GeneralVertex(faces, z, halves, J, f)
    end
    N = spzeros(nslots)
    for c in cells
        N = _row_add(N, _row_scale(_row_sub(Et[:, 2c - 1], Et[:, 2c]), 0.25))
    end
    # For affine transmission [∇u]=[1/μ] τ t⊗n. Project the MAC strain on
    # nt. Its three samples have DIFFERENT phase fractions; account for
    # these in the compliance. Conflicting PLICs can extrapolate outside
    # the material interval; bound the compliance, not the wet support.
    J = ntuple(_ -> spzeros(nslots), 3)
    total = sum(last, normals; init = 0.0)
    (isfinite(total) && total > 0) || return nothing
    for (x, y, w) in normals
        k, m = y * y - x * x, 2x * y
        F = clamp(k * (y * y * fy - x * x * fx) + m * m * fc, 0.0, 1.0)
        H = _general_harmonic(F, μ)
        isfinite(H) || return nothing
        scale = (w / total) * (inv(μ[1]) - inv(μ[2])) * H
        g = _row_scale(_row_add(_row_scale(_row_add(du, dv), k), _row_scale(N, m)), scale)
        isfinite(norm(g, Inf)) || return nothing
        J = (
            _row_add(J[1], _row_scale(g, y * y)),
            _row_sub(J[2], _row_scale(g, x * x)),
            _row_add(J[3], _row_scale(g, x * y)),
        )
    end
    cy, cx = _row_scale(J[1], (f[1] - f[2]) / 2), _row_scale(J[2], (f[3] - f[4]) / 2)
    halves = (_row_add(du, cy), _row_sub(du, cy), _row_add(dv, cx), _row_sub(dv, cx))
    z = (
        _row_scale(_row_add(_row_add(U[1], U[2]), _row_scale(cy, h)), 0.5),
        _row_scale(_row_add(_row_add(U[3], U[4]), _row_scale(cx, h)), 0.5),
    )
    all(_general_finite, (z..., halves..., J...)) || return nothing
    return _GeneralVertex(faces, z, halves, J, f)
end

# Use the native interpolation to identify actual square MAC quarters.
# Contact intersections at grading, wall and solid Green completions are
# not square vertices. Their original measures/trace elimination are kept.
function _general_vertices(q, d, Et, μ, planes)
    (; s) = q
    t = s.topology
    W, E = d.stress_interpolation_transpose, d.strain_transpose
    data = Dict{Int, _GeneralVertex}()
    endpoint = Dict{Tuple{Int, Int}, Int}()
    nc = size(s.V, 1)
    for r in (2nc + 1):size(E, 2)
        inds = nzrange(W, r)
        length(inds) == 4 && length(nzrange(E, r)) == 4 || continue
        cells = ntuple(j -> rowvals(W)[first(inds) + j - 1], 4)
        all(c -> 1 <= c <= nc, cells) || continue
        h = t.spacing[cells[1]]
        all(c -> t.spacing[c] == h && sum(@view s.V[c, :]) ≈ h * h, cells) || continue
        _general_clean_star(q, cells) || continue
        all(i -> nonzeros(W)[i] ≈ 0.25, inds) && d.stress_measures[r] ≈ h * h || continue
        faces = (0, 0, 0, 0)
        for k in nzrange(E, r)
            g = rowvals(E)[k]
            v = nonzeros(E)[k]
            abs(v) * h ≈ 1 && t.area[g] ≈ h || continue
            j = 2s.mesh.faces[g].axis - (v < 0)
            faces = Base.setindex(faces, g, j)
        end
        any(iszero, faces) && continue
        all(g -> _general_openface(q, g), faces) || continue
        v = _general_vertex(q, Et, faces, cells, h, μ, planes)
        isnothing(v) && continue
        data[r] = v
        for (j, g) in pairs(faces)
            endpoint[g, isodd(j) ? 2 : 1] = r
        end
    end
    return data, endpoint
end

function _general_difference(q, f)
    nf = length(q.a)
    l, g = q.col[f], q.col[f + nf]
    (l > 0 && g > 0 && l != g) || return nothing
    return sparsevec([l, g], [1.0, -1.0], size(q.R, 2))
end

# PLIC lengths on the actual cell boundary, not the two-cell aperture
# average. This is used only for the *contrast* in the tangent derivative.
function _general_edge(x, y, d, k, lo = -0.5, hi = 0.5)
    normal, tangent = iseven(k) ? (x, y) : (y, x)
    sign = k in (2, 3) ? 1 : -1
    a, b = _clip_line_interval(lo, hi, tangent, sign * normal / 2 - d; keep_less = true)
    return (b - a) / (hi - lo)
end

# One edge operator for a regular or hanging incident cell. For the two
# signs in the Green formula, matching the *value* of a linear field is
# not enough: the transpose requires exactly the same trace functional.
function _general_edge_work(q, g, u, v, k, sign, h, b, f, x, y, center)
    g > 0 || return spzeros(size(q.R, 2)), spzeros(size(q.R, 2)), nothing
    axis = iseven(k) ? 1 : 2
    L = q.s.topology.area[g]
    a = q.a[g]
    low = q.flags[g] == _MIMETIC_LIQUID_LOW ? 1 : -1
    jump3 = _row_add(u.jump[3], v.jump[3])
    j = _row_scale(jump3, Float64(axis == 1 ? -1 : 1))
    # A grid-line identification stores two full copies. Its 1/2 mean
    # is not an interior interface crossing along the face: do not infer
    # a kink from an oblique chord at the next vertex.
    cap = g in q.grid ? spzeros(length(j)) : _row_scale(j, low * L * a * (1 - a) / 4)
    U = q.Rt[:, g]
    V = _row_add(_row_scale(_row_add(u.z[3 - axis], v.z[3 - axis]), 0.5), cap)
    measure = sign * L / h^2
    if isnothing(center)
        return _row_scale(V, measure), _row_scale(cap, measure), nothing
    end
    tn, tt = axis == 1 ? (y, -x) : (-x, y)
    D = _row_scale(
        _row_add(
            _row_scale(_row_sub(U, center[axis]), tn),
            _row_scale(_row_sub(V, center[3 - axis]), tt),
        ),
        b - f,
    )
    if 0 < b < 1
        side = (axis == 1 ? y : x) >= 0 ? 1 : -1
        # Distribute the discrepancy from the prescribed face integral
        # as 6s(1-s) on [0,1]. Its partial integral is b²(3-2b).
        function contrast(d, M, jump)
            mean = _row_add(
                _row_scale(_row_add(u.z[d], v.z[d]), 0.5),
                _row_scale(jump, side * L * b * (1 - b) / 4),
            )
            return _row_add(
                _row_scale(_row_sub(u.z[d], v.z[d]), side / 2),
                _row_scale(_row_sub(M, mean), 2b - 1),
            )
        end
        Δn = contrast(axis, U, _row_add(u.jump[axis], v.jump[axis]))
        Δt = contrast(3 - axis, V, j)
        D = _row_add(
            D,
            _row_scale(
                _row_add(_row_scale(Δn, tn), _row_scale(Δt, tt)),
                b * (1 - b),
            ),
        )
    end
    return _row_scale(V, measure), _row_scale(cap, measure), _row_scale(D, measure * tn)
end

# Condensation in a mixed cell. F is the single intrinsic divergence, not
# projected/assumed zero. A_p = Dtt_p follows by Green: the interface
# contributes nothing since t⋅n=0. Thus Dnn_p=F-A_p. Eliminating the one
# common tangential velocity from the two shear integrals gives τ=H*2Dnt.
function _general_cell!(add!, q, Et, c, rr, data, endpoint, μ, planes)
    (; s) = q
    h = s.topology.spacing[c]
    f = _general_fraction(q, c)
    0 < f < 1 || return false
    p = planes[c]
    isnothing(p) && return false
    x, y, d, _ = p
    X, Y = Et[:, 2c - 1], Et[:, 2c]
    sides = s.topology.sides
    all(g -> g > 0, @view sides[:, c]) || return false
    center = (
        _row_scale(_row_add(q.Rt[:, sides[2, c]], q.Rt[:, sides[4, c]]), 0.5),
        _row_scale(_row_add(q.Rt[:, sides[1, c]], q.Rt[:, sides[3, c]]), 0.5),
    )
    nslots = size(Et, 1)
    S = spzeros(nslots)
    fluct = _GeneralRow[]
    for r in rr
        v = data[r]
        i, j = _general_corner(q, c, v)
        z = _row_add(v.halves[i], v.halves[j])
        S = _row_add(S, _row_scale(z, 0.25))
        fluctrow = _row_sub(
            _row_sub(z, _row_scale(v.jump[1], v.f[i] - f)),
            _row_scale(v.jump[2], v.f[j] - f),
        )
        push!(fluct, fluctrow)
    end
    D = spzeros(nslots)
    for k in 1:4
        g = sides[k, c]
        u, v = data[endpoint[g, 1]], data[endpoint[g, 2]]
        sign = k in (2, 3) ? 1 : -1
        _, cap, C = _general_edge_work(
            q, g, u, v, k, sign, h,
            _general_edge(x, y, d, k), f, x, y, center,
        )
        S = _row_add(S, cap)
        D = _row_add(D, C)
    end
    _general_finish!(add!, c, h, f, μ, x, y, X, Y, S, D)
    avg = fluct[1]
    for i in 2:length(fluct)
        avg = _row_add(avg, fluct[i])
    end
    avg = _row_scale(avg, 0.25)
    for z in fluct
        add!(h * h * _general_harmonic(f, μ) / 4, _row_sub(z, avg), :variation, c)
    end
    return true
end

function _general_finish!(add!, c, h, f, μ, x, y, X, Y, S, D)
    A = _row_sub(
        _row_add(_row_scale(X, y * y), _row_scale(Y, x * x)),
        _row_scale(S, x * y),
    )
    G = _row_add(
        _row_scale(S, y * y - x * x),
        _row_scale(_row_sub(X, Y), 2x * y),
    )
    H = _general_harmonic(f, μ)
    add!(h * h * H, G, :shear, c)
    sumXY = _row_add(X, Y)
    for (p, w) in ((1, f), (2, 1 - f))
        scaledD = _row_div(D, w)
        B = p == 1 ? _row_add(A, scaledD) : _row_sub(A, scaledD)
        add!(2h * h * μ[p] * w, B, :tt, c)
        add!(2h * h * μ[p] * w, _row_sub(sumXY, B), :nn, c)
    end
    return nothing
end

@inline function _general_corner(q, c, v)
    sides = q.s.topology.sides
    f1, f3 = v.faces[1], v.faces[3]
    s1, s2, s3, s4 = sides[1, c], sides[2, c], sides[3, c], sides[4, c]
    return ((f1 == s2 || f1 == s4) ? 1 : 2, (f3 == s1 || f3 == s3) ? 3 : 4)
end

function _general_star(q, seed)
    t = q.s.topology
    ids = copy(seed)
    cells = Int[]
    for g in seed, i in 1:2
        c = t.face_cells[i, g]
        c > 0 && !(c in cells) && push!(cells, c)
    end
    for c in cells, k in 1:4, g in (t.sides[k, c], t.second[k, c])
        _general_openface(q, g) && !(g in ids) && push!(ids, g)
    end
    return ids, cells
end

function _general_charts(q, ids, cells, planes)
    mesh = q.s.mesh
    charts = Tuple{Float64, Float64, NTuple{2, Float64}, Float64}[]
    geom = q.field.geometry
    for c in cells
        1 <= c <= length(planes) || continue
        if !isnothing(geom)
            (1 <= c <= length(q.refs) && isone(_get(geom.open_fraction, q.refs[c]))) || continue
        end
        _general_mixed(q, c) || continue
        p = planes[c]
        isnothing(p) && continue
        x, y, d, L = p
        ref = q.refs[c]
        h = q.s.topology.spacing[c]
        X, Y = cellcenter(mesh, ref.block, ref.i, ref.j)
        push!(charts, (x, y, (X + h * d * x, Y + h * d * y), h * L))
    end
    for g in ids
        g in q.grid || continue
        b = mesh.faces[g]
        sur = _general_face_surrogate(q, g)
        isnothing(sur) && continue
        l, r = q.s.topology.face_cells[:, g]
        (l > 0 && r > 0) || continue
        sign = _general_fraction(q, l) > _general_fraction(q, r) ? 1.0 : -1.0
        push!(charts, (b.axis == 1 ? sign : 0.0, b.axis == 2 ? sign : 0.0, sur.center, sur.area))
    end
    return charts
end

# Coordinates are a translation, spin, Dtt, Dnn and shear stress scaled
# by μmin. A pure chart uses unit mobility. Integrate the kink exactly
# along the observed face; no division by a wet aperture.
function _general_jet(mesh, b, axis, x, y, p, h, μ)
    X, Y = ntuple(i -> _wrapped_delta(b.center[i] - p[i], mesh.extent[i], mesh.periodic[i]) / h, 2)
    s, r = y * X - x * Y, x * X + y * Y
    n, t = axis == 1 ? (x, y) : (y, -x)
    w = abs(b.axis == 1 ? y : x) * b.area / (2h)
    cap = abs(r) >= w ? 0.0 : (w - abs(r))^2 / (4w)
    a = minimum(μ) / μ[1]
    d = minimum(μ) / μ[2] - a
    positive = max(0.0, r) + cap
    mean = (Float64(axis == 1), Float64(axis == 2), s * n - r * t, s * t, r * n, t * (a * r + d * positive))
    inc = (b.axis == 1 ? y : x) * b.area / h
    ds = (b.axis == 1 ? -x : y) * b.area / h
    dr = max(0.0, r + inc / 2) - max(0.0, r - inc / 2)
    slope = (0.0, 0.0, ds * n - inc * t, ds * t, inc * n, t * (a * inc + d * dr))
    return mean, slope
end

function _general_fits(q, ids, cells, μ, planes)
    isempty(ids) && return nothing
    mesh = q.s.mesh
    planes_chart = _general_charts(q, ids, cells, planes)
    if isempty(planes_chart)
        l, r = q.s.topology.face_cells[:, first(ids)]
        (l > 0 && r > 0) || return nothing
        push!(planes_chart, (0.0, 1.0, mesh.faces[first(ids)].center, 1.0))
        μ = (1.0, 1.0)
    end
    total = sum(last, planes_chart)
    isfinite(total) && total > 0 || return nothing
    h = maximum(g -> mesh.faces[g].area, ids)
    h > 0 && isfinite(h) || return nothing
    A = Matrix{Float64}(undef, length(ids), 6)
    result = _GeneralFit[]
    μ = (Float64(μ[1]), Float64(μ[2]))
    for (x, y, p, w) in planes_chart
        (isfinite(x) && isfinite(y) && isfinite(w) && w > 0) || return nothing
        @inbounds for (i, g) in pairs(ids)
            b = mesh.faces[g]
            sur = _general_face_surrogate(q, g)
            isnothing(sur) && return nothing
            v, _ = _general_jet(mesh, sur, b.axis, x, y, p, h, μ)
            for k in 1:6
                A[i, k] = v[k]
            end
        end
        all(isfinite, A) || return nothing
        B = try
            pinv(A)
        catch
            return nothing
        end
        all(isfinite, B) || return nothing
        # Reconstructing arbitrary slopes with too few independent
        # components is not an implicit stationary-wall condition.
        norm(B * A - I, Inf) < 1.0e-8 || return nothing
        push!(result, _GeneralFit(x, y, p, h, μ, w / total, B))
    end
    return result
end

# Use the mesh lattice, not floating coordinates, to share a hanging
# endpoint among all incident sides. A full MAC vertex keeps its z.
function _general_combine(q, ids, v)
    n = size(q.Rt, 1)
    Rt = q.Rt
    inds = Int[]
    vals = Float64[]
    sizehint!(inds, 2length(ids))
    sizehint!(vals, 2length(ids))
    @inbounds for (j, g) in pairs(ids)
        x = v[j]
        iszero(x) && continue
        for k in nzrange(Rt, g)
            push!(inds, rowvals(Rt)[k])
            push!(vals, nonzeros(Rt)[k] * x)
        end
    end
    isempty(inds) && return spzeros(n)
    # Sort the tiny index/value list (usually a few entries) in place and
    # combine duplicates, matching a sparse matrix-vector product.
    @inbounds for i in 2:length(inds)
        ki, vi = inds[i], vals[i]
        j = i - 1
        while j >= 1 && inds[j] > ki
            inds[j + 1] = inds[j]
            vals[j + 1] = vals[j]
            j -= 1
        end
        inds[j + 1] = ki
        vals[j + 1] = vi
    end
    used = 1
    @inbounds for i in 2:length(inds)
        if inds[i] == inds[used]
            vals[used] += vals[i]
        else
            used += 1
            inds[used] = inds[i]
            vals[used] = vals[i]
        end
    end
    # Drop exact cancellations and compact in place.
    out = 0
    @inbounds for i in 1:used
        if !iszero(vals[i])
            out += 1
            inds[out] = inds[i]
            vals[out] = vals[i]
        end
    end
    resize!(inds, out)
    resize!(vals, out)
    return SparseVector(n, inds, vals)
end

function _general_hanging_vertices!(q, μ, data, endpoint, affected, planes)
    isempty(affected) && return
    mesh = q.s.mesh
    lattice = _finest_lattice_size(mesh)
    face_keys = Vector{NTuple{2, NTuple{2, Int}}}(undef, length(mesh.faces))
    for g in eachindex(mesh.faces)
        b = mesh.faces[g]
        a, l, r = _face_lattice_geometry(mesh, b, lattice)
        face_keys[g] = (
            _ls_stress_key(mesh, lattice, b.axis == 1 ? (a, l) : (l, a)),
            _ls_stress_key(mesh, lattice, b.axis == 1 ? (a, r) : (r, a)),
        )
    end
    stars = Dict{NTuple{2, Int}, Vector{Int}}()
    t = q.s.topology
    for c in affected, k in 1:4, g in (t.sides[k, c], t.second[k, c])
        g > 0 || continue
        for i in 1:2
            haskey(endpoint, (g, i)) || get!(Vector{Int}, stars, face_keys[g][i])
        end
    end
    for g in eachindex(mesh.faces)
        _general_openface(q, g) || continue
        for i in 1:2
            seed = get(stars, face_keys[g][i], nothing)
            isnothing(seed) || push!(seed, g)
        end
    end
    id = 0
    for (p, seed) in stars
        ids, cells = _general_star(q, seed)
        isempty(ids) && continue
        # Losing even one arm to an embedded wall can remove a whole
        # family of observations (e.g. all remaining x-faces collinear).
        # Complete that open star inward, never through the solid.
        if length(seed) < 4 || any(c -> any(g -> !_general_openface(q, g), @view t.sides[:, c]), cells)
            ids, cells = _general_star(q, ids)
        end
        _general_clean_star(q, cells) || continue
        P = _general_fits(q, ids, cells, μ, planes)
        isnothing(P) && continue
        point = ntuple(i -> mesh.origin[i] + mesh.extent[i] * p[i] / lattice[i], 2)
        store = zeros(length(ids), 5)
        for a in P
            x, y = a.x, a.y
            B = a.B
            for axis in 1:2
                m, _ = _general_jet(mesh, (; center = point, axis, area = 0.0), axis, x, y, a.p, a.h, a.μ)
                @inbounds for k in 1:6
                    wk = a.w * m[k]
                    for i in eachindex(ids)
                        store[i, axis] += wk * B[k, i]
                    end
                end
            end
            scale = a.w * minimum(a.μ) * (inv(a.μ[1]) - inv(a.μ[2])) / a.h
            @inbounds for i in eachindex(ids)
                j = scale * B[6, i]
                store[i, 3] += y * y * j
                store[i, 4] -= x * x * j
                store[i, 5] += x * y * j
            end
        end
        all(isfinite, store) || continue
        id -= 1
        z = ntuple(i -> _general_combine(q, ids, @view(store[:, i])), 2)
        jump = ntuple(i -> _general_combine(q, ids, @view(store[:, i + 2])), 3)
        all(_general_finite, (z..., jump...)) || continue
        data[id] = _GeneralVertex(
            (0, 0, 0, 0), z, ntuple(_ -> spzeros(size(q.Rt, 1)), 4), jump,
            (0.0, 0.0, 0.0, 0.0),
        )
        for g in seed
            if face_keys[g][1] == p
                endpoint[g, 1] = id
            elseif face_keys[g][2] == p
                endpoint[g, 2] = id
            end
        end
    end
    return
end

# For a transition cell, replace its share of each native shear row by
# (i) its Green mean and (ii) the zero-mean part of the same rows on the
# non-affine residual. In a pure affine field these fluctuations vanish,
# even if the native contact was split into several disjoint subvolumes.
function _general_transition!(add!, q, Et, d, c, rr, data, endpoint, μ, planes)
    (; s) = q
    t = s.topology
    _general_box_row(d, rr) && return false
    _general_clean_rows(q, d, rr) || return false
    E = d.strain_transpose
    h = t.spacing[c]
    f = _general_fraction(q, c)
    mix = _general_mixed(q, c)
    if mix
        p = planes[c]
        isnothing(p) && return false
        x, y, a, _ = p
    else
        x, y, a = 0.0, 1.0, 0.0
    end
    X, Y = Et[:, 2c - 1], Et[:, 2c]
    nslots = size(Et, 1)
    S, D = spzeros(nslots), spzeros(nslots)
    center = if mix
        sides = t.sides
        all(g -> g > 0, @view sides[:, c]) || return false
        (q.Rt[:, sides[2, c]], q.Rt[:, sides[1, c]])
    else
        nothing
    end
    refs = Int[]
    for k in 1:4, g in (t.sides[k, c], t.second[k, c])
        g == 0 && continue
        g > 0 && haskey(endpoint, (g, 1)) && haskey(endpoint, (g, 2)) || return false
        push!(refs, g)
        sign = k in (2, 3) ? 1 : -1
        u, v = data[endpoint[g, 1]], data[endpoint[g, 2]]
        lo, hi = _mimetic_face_interval(t, c, k, g, Float64)
        b = mix ? _general_edge(x, y, a, k, lo, hi) : f
        V, _, C = _general_edge_work(q, g, u, v, k, sign, h, b, f, x, y, center)
        S = _row_add(S, V)
        mix && (D = _row_add(D, C))
    end
    H = _general_harmonic(f, μ)
    isfinite(H) || return false
    if mix
        _general_finish!(add!, c, h, f, μ, x, y, X, Y, S, D)
    else
        add!(h * h * H, S, :transition, c)
    end
    length(rr) < 2 && return true
    for r in rr, k in nzrange(E, r)
        g = rowvals(E)[k]
        isnothing(_general_face_surrogate(q, g)) || g in refs || push!(refs, g)
    end
    isempty(refs) && return true
    ids, cells = _general_star(q, refs)
    _general_clean_star(q, cells) || return false
    P = _general_fits(q, ids, cells, μ, planes)
    isnothing(P) && return false
    w = [d.stress_measures[r] * d.stress_interpolation[r, c] for r in rr]
    fluct = _GeneralRow[]
    # The affine jet depends on the face and chart only. Accumulate each
    # face's interpolation coefficients once for all transition rows.
    face_index = Dict{Int, Int}()
    face_list = Int[]
    for r in rr, k in nzrange(E, r)
        g = rowvals(E)[k]
        haskey(face_index, g) && continue
        isnothing(_general_face_surrogate(q, g)) && return false
        push!(face_list, g)
        face_index[g] = length(face_list)
    end
    face_coef = Matrix{Float64}(undef, length(ids), length(face_list))
    z = zeros(length(ids))
    for (fi, g) in pairs(face_list)
        sur = _general_face_surrogate(q, g)
        isnothing(sur) && return false
        axis = s.mesh.faces[g].axis
        cvec = @view face_coef[:, fi]
        fill!(cvec, 0.0)
        for a in P
            m, _ = _general_jet(s.mesh, sur, axis, a.x, a.y, a.p, a.h, a.μ)
            B = a.B
            @inbounds for i in 1:6
                s_i = a.w * m[i]
                for j in eachindex(ids)
                    cvec[j] += s_i * B[i, j]
                end
            end
        end
    end
    for r in rr
        fill!(z, 0.0)
        for k in nzrange(E, r)
            g = rowvals(E)[k]
            cvec = @view face_coef[:, face_index[g]]
            e = nonzeros(E)[k]
            @inbounds for j in eachindex(ids)
                z[j] += e * cvec[j]
            end
        end
        all(isfinite, z) || return false
        push!(fluct, _row_sub(Et[:, r], _general_combine(q, ids, z)))
    end
    total = sum(w)
    isfinite(total) && total > 0 || return false
    avg = _row_scale(fluct[1], w[1])
    for i in 2:length(w)
        avg = _row_add(avg, _row_scale(fluct[i], w[i]))
    end
    avg = _row_div(avg, total)
    for i in eachindex(w)
        add!(w[i] * H, _row_sub(fluct[i], avg), :variation, c)
    end
    return true
end

# A hanging endpoint or wall has no four-way vertex. Reconstruct only
# the relative face moment from neighbouring open means of this component.
# The stencil is topological: it never crosses a closed solid face.
function _general_edge_slope(q, g)
    (; s, field) = q
    mesh, t = s.mesh, s.topology
    1 <= g <= length(mesh.faces) || return nothing
    a = mesh.faces[g].axis
    function center(f)
        b = mesh.faces[f]
        isnothing(field.geometry) && return b.center
        _, _, lo, hi, _, _ = _ls_stag_open_part(field.geometry, b, field.geometry.aperture[f])
        return Base.setindex(b.center, (lo + hi) / 2, 3 - a)
    end
    x = center(g)
    faces = Int[]
    cells = collect(@view t.face_cells[:, g])
    all(c -> c > 0, cells) || return nothing
    for depth in 1:2
        for i in eachindex(cells), k in 1:4, j in (t.sides[k, cells[i]], t.second[k, cells[i]])
            j > 0 && j != g || continue
            iszero(q.col[j] + q.col[j + length(q.a)]) && continue
            b = mesh.faces[j]
            b.axis == a && !(j in faces) && push!(faces, j)
            other = t.face_cells[1, j] == cells[i] ? t.face_cells[2, j] : t.face_cells[1, j]
            depth == 1 && other > 0 && !(other in cells) && push!(cells, other)
        end
    end
    isempty(faces) && return nothing
    L = isnothing(field.geometry) ? t.area[g] : t.area[g] * field.geometry.aperture[g]
    isfinite(L) && L > 0 || return nothing
    X = [
        _wrapped_delta(center(j)[d] - x[d], mesh.extent[d], mesh.periodic[d]) / L
            for j in faces, d in 1:2
    ]
    all(isfinite, X) || return nothing
    B = try
        pinv(X)
    catch
        return nothing
    end
    all(isfinite, B) || return nothing
    norm((B * X)[3 - a, :] - [a == 2, a == 1]) < 1.0e-10 || return nothing
    w = B[3 - a, :]
    isempty(w) && return nothing
    combined = _general_combine(q, faces, w)
    return _row_sub(combined, _row_scale(q.Rt[:, g], sum(w)))
end

function _general_factors(op, model, diffusion)
    μ = model.dynamic_viscosity
    n = length(op.slots)
    ii, jj, vv = Int[], Int[], Float64[]
    W, kind, index = Float64[], Symbol[], Int[]
    invalid = 0
    function add!(w, u, label, c)
        iszero(w) && return
        (w > 0 && isfinite(w)) || (invalid += 1; return)
        entries = nonzeroinds(u)
        isempty(entries) && return
        values = nonzeros(u)
        @inbounds for i in eachindex(entries)
            isfinite(values[i]) || (invalid += 1; return)
        end
        push!(W, w); push!(kind, label); push!(index, c)
        row = length(W)
        @inbounds for i in eachindex(entries)
            v = values[i]
            iszero(v) && continue
            push!(ii, row); push!(jj, entries[i]); push!(vv, v)
        end
        return
    end
    q = _general_traces(op, model.interface)
    (; s) = q
    nc = size(s.V, 1)
    Et = copy(transpose(diffusion.strain * q.R))
    planes = _general_planes(q)
    data, endpoint = _general_vertices(q, diffusion, Et, μ, planes)
    I = diffusion.stress_interpolation
    t = s.topology
    P = diffusion.stress_interpolation_transpose
    replaced = falses(nc)
    transition = Int[]
    incomplete = 0
    function rollback(checkpoint)
        resize!(ii, checkpoint[1]); resize!(jj, checkpoint[2]); resize!(vv, checkpoint[3])
        resize!(W, checkpoint[4]); resize!(kind, checkpoint[5]); resize!(index, checkpoint[6])
        return nothing
    end
    checkpoint() = (length(ii), length(jj), length(vv), length(W), length(kind), length(index))
    for c in 1:nc
        sum(@view s.V[c, :]) > 0 || continue
        rr = [rowvals(I)[k] for k in nzrange(I, c) if rowvals(I)[k] > 2nc]
        sides = @view t.sides[:, c]
        has_sides = all(g -> haskey(endpoint, (g, 1)) && haskey(endpoint, (g, 2)), sides)
        if length(rr) == 4 && all(r -> haskey(data, r), rr) && has_sides
            _general_mixed(q, c) || continue
            p = planes[c]
            if isnothing(p)
                incomplete += 1
                continue
            end
            cp = checkpoint()
            ok = _general_cell!(add!, q, Et, c, rr, data, endpoint, μ, planes)
            if ok
                replaced[c] = true
            else
                rollback(cp)
                incomplete += 1
            end
        elseif sum(@view s.V[c, :]) ≈ t.spacing[c]^2 && !isempty(rr) &&
                all(g -> g == 0 || _general_openface(q, g), (t.sides[:, c]..., t.second[:, c]...)) &&
                (!_general_mixed(q, c) || !isnothing(planes[c]))
            push!(transition, c)
        elseif _general_mixed(q, c)
            incomplete += 1
        end
    end
    _general_hanging_vertices!(q, μ, data, endpoint, transition, planes)
    for c in transition
        ok = true
        for k in 1:4, g in (t.sides[k, c], t.second[k, c])
            g == 0 && continue
            if !(g > 0 && haskey(endpoint, (g, 1)) && haskey(endpoint, (g, 2)))
                ok = false
                break
            end
        end
        cp = checkpoint()
        ok && (ok = _general_transition!(add!, q, Et, diffusion, c, [rowvals(I)[k] for k in nzrange(I, c) if rowvals(I)[k] > 2nc], data, endpoint, μ, planes))
        if ok
            replaced[c] = true
        else
            rollback(cp)
            _general_mixed(q, c) && (incomplete += 1)
        end
    end
    # Every remaining native row is charged once. At square vertices the
    # pure quarters adjoining a mixed cell use the *same* velocity z.
    # Elsewhere retain native LS-STAG/AMR contact work on the mean trace.
    for r in axes(Et, 2)
        if haskey(data, r)
            v = data[r]
            for k in nzrange(P, r)
                c = rowvals(P)[k]
                1 <= c <= nc || continue
                replaced[c] && continue
                i, j = _general_corner(q, c, v)
                w = diffusion.stress_measures[r] * nonzeros(P)[k] * _general_harmonic(_general_fraction(q, c), μ)
                add!(w, _row_add(v.halves[i], v.halves[j]), :corner, c)
            end
        elseif r <= 2nc
            c = cld(r, 2)
            replaced[c] && _general_mixed(q, c) && continue
            add!(diffusion.stress_weights[r], Et[:, r], :native, r)
        else
            w = sum(
                k -> begin
                    c = rowvals(P)[k]
                    (1 <= c <= nc && replaced[c]) ? 0.0 : nonzeros(P)[k]
                end, nzrange(P, r); init = 0.0
            )
            add!(w * diffusion.stress_weights[r], Et[:, r], :native, r)
        end
    end
    # The only extra coordinates at fixed face mean are the relative
    # moments. A continuous two-piece line has mean difference ±Δz/2.
    irregular = 0
    for g in q.split
        a = q.a[g]
        (0 < a < 1) || continue
        b = s.mesh.faces[g]
        low = q.flags[g] == _MIMETIC_LIQUID_LOW ? 1 : -1
        z = nothing
        if haskey(endpoint, (g, 1)) && haskey(endpoint, (g, 2))
            u = data[endpoint[g, 1]]
            v = data[endpoint[g, 2]]
            z = v.z[b.axis] - u.z[b.axis]
        else
            irregular += 1
            z = _general_edge_slope(q, g)
        end
        isnothing(z) && continue
        # The gradient scale is the open length, but the normal footprint
        # is the two incident half depths. Their product equals the face
        # dual area on an open grid (3/2 L² at a coarse--fine interface).
        solid = q.field.geometry
        L = isnothing(solid) ? b.area : b.area * solid.aperture[g]
        (isfinite(L) && L > 0) || continue
        H = _general_harmonic(1 - a, μ)
        isfinite(H) || continue
        drow = _general_difference(q, g)
        isnothing(drow) && continue
        w = 4 * H * a * (1 - a) * (s.face_volume[g] / L^2)
        add!(w, _row_add(drow, _row_scale(z, low / 2)), :moment, g)
    end
    E = dropzeros!(sparse(ii, jj, vv, length(W), n))
    return (; E, W, kind, index, incomplete, irregular, transition, invalid)
end

function _general_stiffness(op, model, diffusion)
    μ = model.dynamic_viscosity
    n = length(op.slots)
    all(iszero, μ) && return spzeros(n, n)
    all(v -> v > 0 && isfinite(v), μ) || return spzeros(n, n)
    F = _general_factors(op, model, diffusion)
    E = F.E
    # Row-scale once and multiply two CSC factors; the lazy adjoint with
    # a Diagonal broadcasts through a much slower generic path.
    scaled = Vector{Float64}(undef, nnz(E))
    @inbounds for column in axes(E, 2), p in nzrange(E, column)
        scaled[p] = nonzeros(E)[p] * F.W[rowvals(E)[p]]
    end
    Ew = SparseMatrixCSC(size(E, 1), size(E, 2), E.colptr, E.rowval, scaled)
    return dropzeros!(sparse(transpose(Ew)) * E)
end

# K acts on active velocities. Use the identity trace in the wet midpoint
# operator to retain its band solve and compensated residual.
function _general_viscous_operator!(work, op, model, diffusion, u, dt)
    K = _general_stiffness(op, model, diffusion)
    n = length(op.slots)
    v, trace = work.pressure.viscous, work.stress
    resize!(v.face_sum, n)
    resize!(v.face_stress, n)
    fill!(resize!(v.product, n), 0.0)
    fill!(resize!(v.drag, n), 0.0)
    fill!(resize!(trace.gas, n), 0)
    fill!(resize!(trace.weight, n), 1.0)
    copyto!(resize!(trace.liquid, n), 1:n)
    copyto!(resize!(trace.face, n), 1:n)
    x = resize!(v.values, n)
    for (j, slot) in pairs(op.slots)
        x[j] = u[slot]
    end
    return _WetViscous(op.M, K, dt / 2, trace, v)
end
