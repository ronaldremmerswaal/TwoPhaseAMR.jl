# OPENBLAS_NUM_THREADS=1 julia --project=. -t1 benchmark/two_velocity/general_interface_stress.jl --check
module GeneralInterfaceStress
using LinearAlgebra, SparseArrays, TwoPhaseAMR
const TP = TwoPhaseAMR
const Row = SparseVector{Float64, Int}
export stiffness, viscous!

# Stress is tested in the reduced *velocity* coordinates, never on the
# corrected pressure carrier. The mean is by open length, not density.
function traces(op, field)
    s = op.s
    nf = length(s.mesh.faces)
    col = zeros(Int, 2nf)
    for j in axes(op.lift, 2), k in nzrange(op.lift, j)
        col[rowvals(op.lift)[k]] = j
    end
    a = zeros(nf)
    flags = TP._mimetic_face_sides!(Int8[], field, s.topology, s.apertures)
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
    refs = TP._cell_references(s.mesh)
    return (; s, field, refs, col, a, flags, split, R, Rt = copy(R'), grid = BitSet(s.grid))
end

# PLIC n points to gas, t=(ny,-nx). Use the actual line-length-weighted
# distribution of orientations, not a graph direction or a preferred phase.
function plane(q, c)
    field = q.field
    ref = q.refs[c]
    x, y = TP._get(field.normal_x, ref), TP._get(field.normal_y, ref)
    r = hypot(x, y)
    r > 0 || error("No PLIC normal in mixed cell $c")
    d = TP._get(field.intercept, ref) / r
    x /= r; y /= r
    # projected length on the longer axis
    a, b = max(abs(x), abs(y)), min(abs(x), abs(y))
    L = iszero(b) ? 1 / a : (clamp((abs(d) + a / 2) / b, -0.5, 0.5) - clamp((abs(d) - a / 2) / b, -0.5, 0.5)) / a
    return x, y, d, L
end

fraction(q, c) = q.s.V[c, 1] / (q.s.V[c, 1] + q.s.V[c, 2])
mixed(q, c) = min(q.s.V[c, 1], q.s.V[c, 2]) > 0
harmonic(a, μ) = inv(a / μ[1] + (1 - a) / μ[2])

struct Vertex
    faces::NTuple{4, Int}   # u below/above, v left/right
    z::NTuple{2, Row}       # common endpoint velocity
    halves::NTuple{4, Row}  # directed derivative from face mean to endpoint
    jump::NTuple{3, Row}    # liquid minus gas: u_y, v_x, u_x (= -v_y)
    f::NTuple{4, Float64}   # hat-weighted incident liquid lengths
end

# The half-interval between a wet mean and the vertex sees a linear hat,
# not the colour at its midpoint. Integrating a linear kink gives a² if
# liquid is distant, 1-(1-a)² if adjacent. Both sides use the same z.
function hat(q, f, lower)
    a = q.a[f]
    f in q.grid && return a
    return lower == (q.flags[f] == TP._MIMETIC_LIQUID_LOW) ? a^2 : a * (2 - a)
end

function vertex(q, Et, faces, cells, h, μ)
    f = ntuple(i -> hat(q, faces[i], isodd(i)), 4)
    fy, fx = (f[1] + f[2]) / 2, (f[3] + f[4]) / 2
    fc = sum(c -> fraction(q, c), cells) / 4
    U = ntuple(i -> q.Rt[:, faces[i]], 4)
    du, dv = (U[2] - U[1]) / h, (U[4] - U[3]) / h
    N = spzeros(size(Et, 1))
    normals = NTuple{3, Float64}[]
    for c in cells
        N += (Et[:, 2c - 1] - Et[:, 2c]) / 4
        mixed(q, c) || continue
        x, y, _, L = plane(q, c)
        push!(normals, (x, y, L))
    end
    for g in faces
        g in q.grid || continue
        push!(normals, q.s.mesh.faces[g].axis == 1 ? (1.0, 0.0, 1.0) : (0.0, 1.0, 1.0))
    end
    # For affine transmission [∇u]=[1/μ] τ t⊗n. Project the MAC strain on
    # nt. Its three samples have DIFFERENT phase fractions; account for
    # these in the compliance. Conflicting PLICs can extrapolate outside
    # the material interval; bound the compliance, not the wet support.
    J = ntuple(_ -> spzeros(size(Et, 1)), 3)
    total = sum(last, normals; init = 0.0)
    for (x, y, w) in normals
        k, m = y * y - x * x, 2x * y
        F = clamp(k * (y * y * fy - x * x * fx) + m * m * fc, 0.0, 1.0)
        g = (w / total) * (inv(μ[1]) - inv(μ[2])) * harmonic(F, μ) * (k * (du + dv) + m * N)
        J = (J[1] + y * y * g, J[2] - x * x * g, J[3] + x * y * g)
    end
    cy, cx = (f[1] - f[2]) / 2 * J[1], (f[3] - f[4]) / 2 * J[2]
    halves = (du + cy, du - cy, dv + cx, dv - cx)
    z = ((U[1] + U[2] + h * cy) / 2, (U[3] + U[4] + h * cx) / 2)
    return Vertex(faces, z, halves, J, f)
end

# Use the native interpolation to identify actual square MAC quarters.
# Contact intersections at grading, wall and solid Green completions are
# not square vertices. Their original measures/trace elimination are kept.
function vertices(q, d, Et, μ)
    (; s) = q
    t = s.topology
    W, E = d.stress_interpolation_transpose, d.strain_transpose
    data = Dict{Int, Vertex}()
    endpoint = Dict{Tuple{Int, Int}, Int}()
    for r in (2size(s.V, 1) + 1):size(E, 2)
        inds = nzrange(W, r)
        length(inds) == 4 && length(nzrange(E, r)) == 4 || continue
        cells = ntuple(j -> rowvals(W)[first(inds) + j - 1], 4)
        h = t.spacing[cells[1]]
        all(c -> t.spacing[c] == h && sum(@view s.V[c, :]) ≈ h * h, cells) || continue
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
        data[r] = vertex(q, Et, faces, cells, h, μ)
        for (j, g) in pairs(faces)
            endpoint[g, isodd(j) ? 2 : 1] = r
        end
    end
    return data, endpoint
end

function difference(q, f)
    l, g = q.col[f], q.col[f + length(q.a)]
    return sparsevec([l, g], [1.0, -1.0], size(q.R, 2))
end

# PLIC lengths on the actual cell boundary, not the two-cell aperture
# average. This is used only for the *contrast* in the tangent derivative.
function edge(x, y, d, k, lo = -0.5, hi = 0.5)
    normal, tangent = iseven(k) ? (x, y) : (y, x)
    sign = k in (2, 3) ? 1 : -1
    a, b = TP._clip_line_interval(lo, hi, tangent, sign * normal / 2 - d; keep_less = true)
    return (b - a) / (hi - lo)
end

# One edge operator for a regular or hanging incident cell. For the two
# signs in the Green formula, matching the *value* of a linear field is
# not enough: the transpose requires exactly the same trace functional.
function edge_work(q, g, u, v, k, sign, h, b, f, x, y, center)
    axis = iseven(k) ? 1 : 2
    L = q.s.topology.area[g]
    a = q.a[g]
    low = q.flags[g] == TP._MIMETIC_LIQUID_LOW ? 1 : -1
    j = (axis == 1 ? -1 : 1) * (u.jump[3] + v.jump[3])
    # A grid-line identification stores two full copies. Its 1/2 mean
    # is not an interior interface crossing along the face: do not infer
    # a kink from an oblique chord at the next vertex.
    cap = g in q.grid ? spzeros(length(j)) : (low * L * a * (1 - a) / 4) * j
    U = q.Rt[:, g]
    V = (u.z[3 - axis] + v.z[3 - axis]) / 2 + cap
    measure = sign * L / h^2
    if isnothing(center)
        return measure * V, measure * cap, nothing
    end
    tn, tt = axis == 1 ? (y, -x) : (-x, y)
    D = (b - f) * (tn * (U - center[axis]) + tt * (V - center[3 - axis]))
    if 0 < b < 1
        side = (axis == 1 ? y : x) >= 0 ? 1 : -1
        # Distribute the discrepancy from the prescribed face integral
        # as 6s(1-s) on [0,1]. Its partial integral is b²(3-2b). Hence
        # the two short sides of a shrinking triangular cut have ONE
        # vertex value; an O(√V) Green numerator would cost O(1) work.
        function contrast(d, M, jump)
            mean = (u.z[d] + v.z[d]) / 2 + (side * L * b * (1 - b) / 4) * jump
            return side / 2 * (u.z[d] - v.z[d]) + (2b - 1) * (M - mean)
        end
        Δn = contrast(axis, U, u.jump[axis] + v.jump[axis])
        Δt = contrast(3 - axis, V, j)
        D += b * (1 - b) * (tn * Δn + tt * Δt)
    end
    return measure * V, measure * cap, (measure * tn) * D
end

# Condensation in a mixed cell. F is the single intrinsic divergence, not
# projected/assumed zero. A_p = Dtt_p follows by Green: the interface
# contributes nothing since t⋅n=0. Thus Dnn_p=F-A_p. Eliminating the one
# common tangential velocity from the two shear integrals gives τ=H*2Dnt.
# This includes the normal viscous work; no additional jump load is added.
function cell!(add!, q, Et, c, rr, data, endpoint, μ)
    (; s) = q
    h = s.topology.spacing[c]
    f = fraction(q, c)
    x, y, d, _ = plane(q, c)
    X, Y = Et[:, 2c - 1], Et[:, 2c]
    sides = s.topology.sides
    center = (
        (q.Rt[:, sides[2, c]] + q.Rt[:, sides[4, c]]) / 2,
        (q.Rt[:, sides[1, c]] + q.Rt[:, sides[3, c]]) / 2,
    )
    S = spzeros(size(Et, 1))
    fluct = Row[]
    # The four corner shears are split into their mean and fluctuations.
    # Subtract the affine transmission kink BEFORE forming the fluctuations.
    for r in rr
        v = data[r]
        i, j = corner(q, c, v)
        z = v.halves[i] + v.halves[j]
        S += z / 4
        push!(fluct, z - (v.f[i] - f) * v.jump[1] - (v.f[j] - f) * v.jump[2])
    end
    D = spzeros(size(Et, 1))
    for k in 1:4
        g = s.topology.sides[k, c]
        u, v = data[endpoint[g, 1]], data[endpoint[g, 2]]
        sign = k in (2, 3) ? 1 : -1
        _, cap, C = edge_work(q, g, u, v, k, sign, h, edge(x, y, d, k), f, x, y, center)
        S += cap
        D += C
    end
    finish!(add!, c, h, f, μ, x, y, X, Y, S, D)
    avg = sum(fluct) / 4
    for z in fluct
        add!(h * h * harmonic(f, μ) / 4, z - avg, :variation, c)
    end
    return
end

function finish!(add!, c, h, f, μ, x, y, X, Y, S, D)
    A = y * y * X + x * x * Y - x * y * S
    G = (y * y - x * x) * S + 2x * y * (X - Y)
    H = harmonic(f, μ)
    add!(h * h * H, G, :shear, c)
    for (p, w) in ((1, f), (2, 1 - f))
        B = p == 1 ? A + D / w : A - D / w
        add!(2h * h * μ[p] * w, B, :tt, c)
        add!(2h * h * μ[p] * w, X + Y - B, :nn, c)
    end
    return
end

function corner(q, c, v)
    sides = q.s.topology.sides
    return (
        v.faces[1] in (sides[2, c], sides[4, c]) ? 1 : 2,
        v.faces[3] in (sides[1, c], sides[3, c]) ? 3 : 4,
    )
end

# At a hanging node there is no pair of collinear incident intervals.
# Instead fit a continuous transmission field on the local open star.
# No other fluid state is evolved: all tests below are the transposes of
# this linear fit. Each distinct incident chord gives one candidate. Their
# length average is a closure at bends, not a simultaneous multi-sheet fit.
function openface(q, g)
    g > 0 || return false
    geom = q.field.geometry
    return (isnothing(geom) || isone(geom.aperture[g])) && !iszero(q.col[g] + q.col[g + length(q.a)])
end

function star(q, seed)
    t = q.s.topology
    ids = copy(seed)
    cells = Int[]
    for g in seed, i in 1:2
        c = t.face_cells[i, g]
        c in cells || push!(cells, c)
    end
    for c in cells,k in 1:4,g in (t.sides[k, c], t.second[k, c])
        openface(q, g) && !(g in ids) && push!(ids, g)
    end
    return ids, cells
end

function charts(q, ids, cells)
    mesh = q.s.mesh
    charts = Tuple{Float64, Float64, NTuple{2, Float64}, Float64}[]
    for c in cells
        mixed(q, c) || continue
        x, y, d, L = plane(q, c)
        ref = q.refs[c]
        h = q.s.topology.spacing[c]
        X, Y = TP.cellcenter(mesh, ref.block, ref.i, ref.j)
        push!(charts, (x, y, (X + h * d * x, Y + h * d * y), h * L))
    end
    for g in ids
        g in q.grid || continue
        b = mesh.faces[g]
        l, r = q.s.topology.face_cells[:, g]
        sign = fraction(q, l) > fraction(q, r) ? 1.0 : -1.0
        push!(charts, (b.axis == 1 ? sign : 0.0, b.axis == 2 ? sign : 0.0, b.center, b.area))
    end
    return charts
end

# Coordinates are a translation, spin, Dtt, Dnn and shear stress scaled
# by μmin. A pure chart uses unit mobility. Integrate the kink exactly
# along the observed face; no division by a wet aperture.
function jet(mesh, b, axis, x, y, p, h, μ)
    X, Y = ntuple(i -> TP._wrapped_delta(b.center[i] - p[i], mesh.extent[i], mesh.periodic[i]) / h, 2)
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

function fits(q, ids, cells, μ)
    mesh = q.s.mesh
    planes = charts(q, ids, cells)
    if isempty(planes)
        push!(planes, (0.0, 1.0, mesh.faces[first(ids)].center, 1.0))
        μ = (1.0, 1.0)
    end
    total = sum(last, planes)
    h = maximum(g -> mesh.faces[g].area, ids)
    A = Matrix{Float64}(undef, length(ids), 6)
    return map(planes) do (x, y, p, w)
        for (i, g) in pairs(ids)
            b = mesh.faces[g]
            v, _ = jet(mesh, b, b.axis, x, y, p, h, μ)
            for k in 1:6
                A[i, k] = v[k]
            end
        end
        B = pinv(A)
        # Reconstructing arbitrary slopes with too few independent
        # components is not an implicit stationary-wall condition.
        norm(B * A - I, Inf) < 1.0e-8 || error("Unresolved affine jet on faces $ids")
        (; x, y, p, h, μ, w = w / total, B)
    end
end

# Use the mesh lattice, not floating coordinates, to share a hanging
# endpoint among all incident sides. A full MAC vertex keeps its z.
function hanging_vertices!(q, μ, data, endpoint, affected)
    isempty(affected) && return
    mesh = q.s.mesh
    lattice = TP._finest_lattice_size(mesh)
    function key(g, k)
        b = mesh.faces[g]
        a, l, r = TP._face_lattice_geometry(mesh, b, lattice)
        p = k == 1 ? l : r
        return TP._ls_stress_key(mesh, lattice, b.axis == 1 ? (a, p) : (p, a))
    end
    stars = Dict{NTuple{2, Int}, Vector{Int}}()
    t = q.s.topology
    for c in affected,k in 1:4,g in (t.sides[k, c], t.second[k, c])
        g > 0 || continue
        for i in 1:2
            haskey(endpoint, (g, i)) || get!(Vector{Int}, stars, key(g, i))
        end
    end
    for g in eachindex(mesh.faces)
        openface(q, g) || continue
        for i in 1:2
            seed = get(stars, key(g, i), nothing)
            isnothing(seed) || push!(seed, g)
        end
    end
    id = 0
    for (p, seed) in stars
        ids, cells = star(q, seed)
        # Losing even one arm to an embedded wall can remove a whole
        # family of observations (e.g. all remaining x-faces collinear).
        # Complete that open star inward, never through the solid.
        if length(seed) < 4 || any(c -> any(g -> !openface(q, g), @view t.sides[:, c]), cells)
            ids, cells = star(q, ids)
        end
        P = fits(q, ids, cells, μ)
        point = ntuple(i -> mesh.origin[i] + mesh.extent[i] * p[i] / lattice[i], 2)
        store = zeros(length(ids), 5)
        for a in P
            x, y = a.x, a.y
            for axis in 1:2
                m, _ = jet(mesh, (; center = point, axis, area = 0.0), axis, x, y, a.p, a.h, a.μ)
                for k in 1:6,i in eachindex(ids)
                    store[i, axis] += a.w * m[k] * a.B[k, i]
                end
            end
            for i in eachindex(ids)
                j = a.w * minimum(a.μ) * (inv(a.μ[1]) - inv(a.μ[2])) / a.h * a.B[6, i]
                store[i, 3] += y * y * j
                store[i, 4] -= x * x * j
                store[i, 5] += x * y * j
            end
        end
        R = q.Rt[:, ids]
        id -= 1
        z = ntuple(i -> R * sparsevec(store[:, i]), 2)
        jump = ntuple(i -> R * sparsevec(store[:, i + 2]), 3)
        data[id] = Vertex((0, 0, 0, 0), z, ntuple(_ -> spzeros(size(R, 1)), 4), jump, (0.0, 0.0, 0.0, 0.0))
        for g in seed
            endpoint[g, key(g, 1) == p ? 1 : 2] = id
        end
    end
    return
end

# For a transition cell, replace its share of each native shear row by
# (i) its Green mean and (ii) the zero-mean part of the same rows on the
# non-affine residual. In a pure affine field these fluctuations vanish,
# even if the native contact was split into several disjoint subvolumes.
function transition!(add!, q, Et, d, c, rr, data, endpoint, μ)
    (; s) = q
    t = s.topology
    h = t.spacing[c]
    f = fraction(q, c)
    mix = mixed(q, c)
    x, y, a, _ = mix ? plane(q, c) : (0.0, 1.0, 0.0, 0.0)
    X, Y = Et[:, 2c - 1], Et[:, 2c]
    S, D = spzeros(size(Et, 1)), spzeros(size(Et, 1))
    center = mix ? (q.Rt[:, t.sides[2, c]], q.Rt[:, t.sides[1, c]]) : nothing
    refs = Int[]
    for k in 1:4,g in (t.sides[k, c], t.second[k, c])
        g == 0 && continue
        push!(refs, g)
        sign = k in (2, 3) ? 1 : -1
        u, v = data[endpoint[g, 1]], data[endpoint[g, 2]]
        lo, hi = TP._mimetic_face_interval(t, c, k, g, Float64)
        b = mix ? edge(x, y, a, k, lo, hi) : f
        V, _, C = edge_work(q, g, u, v, k, sign, h, b, f, x, y, center)
        S += V
        mix && (D += C)
    end
    H = harmonic(f, μ)
    if mix
        finish!(add!, c, h, f, μ, x, y, X, Y, S, D)
    else
        add!(h * h * H, S, :transition, c)
    end
    length(rr) < 2 && return
    E = d.strain_transpose
    for r in rr,k in nzrange(E, r)
        g = rowvals(E)[k]
        openface(q, g) && !(g in refs) && push!(refs, g)
    end
    ids, cells = star(q, refs)
    P = fits(q, ids, cells, μ)
    Q = q.Rt[:, ids]
    w = [d.stress_measures[r] * d.stress_interpolation[r, c] for r in rr]
    fluct = Row[]
    z = zeros(length(ids))
    for r in rr
        fill!(z, 0.0)
        for k in nzrange(E, r)
            g = rowvals(E)[k]
            openface(q, g) || continue
            b = s.mesh.faces[g]
            for a in P
                m, _ = jet(s.mesh, b, b.axis, a.x, a.y, a.p, a.h, a.μ)
                for i in 1:6,j in eachindex(ids)
                    z[j] += a.w * nonzeros(E)[k] * m[i] * a.B[i, j]
                end
            end
        end
        push!(fluct, Et[:, r] - Q * sparsevec(z))
    end
    avg = sum(i -> w[i] * fluct[i], eachindex(w)) / sum(w)
    for i in eachindex(w)
        add!(w[i] * H, fluct[i] - avg, :variation, c)
    end
    return
end

# A hanging endpoint or wall has no four-way vertex. Reconstruct only
# the relative face moment from neighbouring open means of this component.
# The stencil is topological: it never crosses a closed solid face.
function edge_slope(q, g)
    (; s, field) = q
    mesh, t = s.mesh, s.topology
    a = mesh.faces[g].axis
    function center(f)
        b = mesh.faces[f]
        isnothing(field.geometry) && return b.center
        _, _, lo, hi, _, _ = TP._ls_stag_open_part(field.geometry, b, field.geometry.aperture[f])
        return Base.setindex(b.center, (lo + hi) / 2, 3 - a)
    end
    x = center(g)
    faces = Int[]
    cells = collect(@view t.face_cells[:, g])
    for depth in 1:2
        for i in eachindex(cells), k in 1:4, j in (t.sides[k, cells[i]], t.second[k, cells[i]])
            j > 0 && j != g || continue
            iszero(q.col[j] + q.col[j + length(q.a)]) && continue
            b = mesh.faces[j]
            b.axis == a && !(j in faces) && push!(faces, j)
            other = t.face_cells[1, j] == cells[i] ? t.face_cells[2, j] : t.face_cells[1, j]
            depth == 1 && !(other in cells) && push!(cells, other)
        end
    end
    L = isnothing(field.geometry) ? t.area[g] : t.area[g] * field.geometry.aperture[g]
    X = [TP._wrapped_delta(center(j)[d] - x[d], mesh.extent[d], mesh.periodic[d]) / L for j in faces,d in 1:2]
    B = pinv(X)
    norm((B * X)[3 - a, :] - [a == 2, a == 1]) < 1.0e-10 || error("Unresolved wet moment on face $g")
    w = B[3 - a, :]
    return q.Rt[:, faces] * sparsevec(w) - sum(w) * q.Rt[:, g]
end

function factors(op, model, diffusion)
    μ = model.dynamic_viscosity
    n = length(op.slots)
    ii, jj, vv = Int[], Int[], Float64[]
    W, kind, index = Float64[], Symbol[], Int[]
    function add!(w, u, label, c)
        iszero(w) && return
        w > 0 && isfinite(w) || error("Invalid stress measure $w at $label $c")
        push!(W, w); push!(kind, label); push!(index, c)
        for (j, v) in zip(SparseArrays.nonzeroinds(u), nonzeros(u))
            iszero(v) && continue
            push!(ii, length(W)); push!(jj, j); push!(vv, v)
        end
        return
    end
    all(>(0), μ) || throw(ArgumentError("transmission needs two positive viscosities"))
    diffusion.boundary isa FreeSlip || throw(ArgumentError("prototype supports FreeSlip walls"))
    q = traces(op, model.interface)
    (; s) = q
    nc = size(s.V, 1)
    Et = copy(transpose(diffusion.strain * q.R))
    data, endpoint = vertices(q, diffusion, Et, μ)
    I = diffusion.stress_interpolation
    replaced = falses(nc)
    transition = Int[]
    incomplete = 0
    t = s.topology
    for c in 1:nc
        sum(@view s.V[c, :]) > 0 || continue
        rr = [rowvals(I)[k] for k in nzrange(I, c) if rowvals(I)[k] > 2nc]
        if length(rr) == 4 && all(r -> haskey(data, r), rr) &&
                all(g -> haskey(endpoint, (g, 1)) && haskey(endpoint, (g, 2)), @view t.sides[:, c])
            mixed(q, c) || continue
            cell!(add!, q, Et, c, rr, data, endpoint, μ)
            replaced[c] = true
        elseif sum(@view s.V[c, :]) ≈ t.spacing[c]^2 && !isempty(rr) &&
                all(g -> g == 0 || openface(q, g), (t.sides[:, c]..., t.second[:, c]...))
            push!(transition, c)
            replaced[c] = true
        elseif mixed(q, c)
            incomplete += 1
        end
    end
    hanging_vertices!(q, μ, data, endpoint, transition)
    for c in transition
        rr = [rowvals(I)[k] for k in nzrange(I, c) if rowvals(I)[k] > 2nc]
        transition!(add!, q, Et, diffusion, c, rr, data, endpoint, μ)
    end
    # Every remaining native row is charged once. At square vertices the
    # pure quarters adjoining a mixed cell use the *same* velocity z.
    # Elsewhere retain native LS-STAG/AMR contact work on the mean trace.
    P = diffusion.stress_interpolation_transpose
    for r in axes(Et, 2)
        if haskey(data, r)
            v = data[r]
            for k in nzrange(P, r)
                c = rowvals(P)[k]
                replaced[c] && continue
                i, j = corner(q, c, v)
                w = diffusion.stress_measures[r] * nonzeros(P)[k] * harmonic(fraction(q, c), μ)
                add!(w, v.halves[i] + v.halves[j], :corner, c)
            end
        elseif r <= 2nc
            c = cld(r, 2)
            replaced[c] && mixed(q, c) && continue
            add!(diffusion.stress_weights[r], Et[:, r], :native, r)
        else
            w = sum(k -> replaced[rowvals(P)[k]] ? 0.0 : nonzeros(P)[k], nzrange(P, r); init = 0.0)
            add!(w * diffusion.stress_weights[r], Et[:, r], :native, r)
        end
    end
    # The only extra coordinates at fixed face mean are the relative
    # moments. A continuous two-piece line has mean difference ±Δz/2.
    # Resolve only the departure δ: minimize a μl zl² + (1-a) μg zg²
    # at zl-zg=2δ/L, the strain increment between the two wet means.
    # This gives the REVERSED harmonic weight times the aperture variance.
    # Thus a vanishing slot sees its own viscosity, not its neighbour's.
    # This is a stabilization of the unresolved moment, not a drag on
    # the physical mean difference or a second copy of the contact work.
    irregular = 0
    for g in q.split
        a = q.a[g]
        b = s.mesh.faces[g]
        low = q.flags[g] == TP._MIMETIC_LIQUID_LOW ? 1 : -1
        if haskey(endpoint, (g, 1)) && haskey(endpoint, (g, 2))
            z = data[endpoint[g, 2]].z[b.axis] - data[endpoint[g, 1]].z[b.axis]
        else
            irregular += 1
            z = edge_slope(q, g)
        end
        # The gradient scale is the open length, but the normal footprint
        # is the two incident half depths. Their product equals the face
        # dual area on an open grid (3/2 L² at a coarse--fine interface).
        # In a cut by a solid the available open area may be smaller.
        solid = q.field.geometry
        L = isnothing(solid) ? b.area : b.area * solid.aperture[g]
        add!(4harmonic(1 - a, μ) * a * (1 - a) * (s.face_volume[g] / L^2), difference(q, g) + low / 2 * z, :moment, g)
    end
    E = dropzeros!(sparse(ii, jj, vv, length(W), n))
    return (; E, W, kind, index, incomplete, irregular, transition)
end

function stiffness(op, model, diffusion)
    all(iszero, model.dynamic_viscosity) && return spzeros(size(op.M)...)
    (; E, W, incomplete, irregular) = factors(op, model, diffusion)
    if incomplete + irregular > 0
        @warn "Physical-wall contacts retain native wall quadrature; no sharp three-material patch" incomplete irregular maxlog = 1
    end
    return dropzeros!(E' * (Diagonal(W) * E))
end

# Drop-in *replacement* for the wet viscous step, not an extra source.
# The caller has already set up the wet pressure/inertia workspace at op.
function viscous!(u, op, model, phase, dt, work, limit; assemble = stiffness)
    all(iszero, model.dynamic_viscosity) && return u
    d = TP._update_dynamic_viscosity!(phase.diffusion, model.interface, model.dynamic_viscosity)
    K = assemble(op, model, d)
    n = length(op.slots)
    w, t = work.pressure.viscous, work.stress
    resize!(w.face_sum, n); resize!(w.face_stress, n)
    fill!(resize!(w.product, n), 0.0); fill!(resize!(w.drag, n), 0.0)
    fill!(resize!(t.gas, n), 0); fill!(resize!(t.weight, n), 1.0)
    copyto!(resize!(t.face, n), 1:n); copyto!(resize!(t.liquid, n), 1:n)
    x = resize!(w.values, n)
    for (j, i) in pairs(op.slots)
        x[j] = u[i]
    end
    A = TP._WetViscous(op.M, K, dt / 2, t, w)
    rhs = mul!(resize!(work.rhs, n), K, x, -dt, 0.0)
    block = TP._wet_viscous_block!(work, A)
    δ, cycles = TP._wet_krylov!(work, A, rhs, block, true, limit)
    stats = phase.diffusion_solver.stats
    stats.cycles = cycles
    stats.method = :cg
    stats.preconditioner = :band_jacobi
    stats.initial_l2 = norm(rhs)
    stats.initial_linf = stats.residual_scale = norm(rhs, Inf)
    stats.final_l2 = norm(work.residual)
    stats.final_linf = norm(work.residual, Inf)
    stats.target_linf = sqrt(eps()) * stats.residual_scale
    stats.converged = stats.final_linf <= stats.target_linf
    stats.converged || error(TP._solver_failure_message("general interface stress", stats, sqrt(eps())))
    x .+= δ
    return mul!(u, op.lift, x)
end

if abspath(PROGRAM_FILE) == @__FILE__
    @assert startswith(Base.active_project(), pwd()) && startswith(pathof(TwoPhaseAMR), pwd())
    BLAS.set_num_threads(1)
    ARGS == ["--check"] || error("use --check")
    include("general_stress_checks.jl")
    check()
end
end
