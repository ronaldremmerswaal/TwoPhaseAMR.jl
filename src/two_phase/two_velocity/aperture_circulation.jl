# Oriented edges run bottom to top or right to left, so ψ[b] - ψ[a]
# is a volume rate in the positive coordinate direction. Share endpoints
# across periodic seams and between the two halves of a coarse side.
struct _ApertureCirculation
    edges::Vector{NTuple{2, Int}}
    walls::Vector{Int}
    paired::Vector{Bool}
    relative::Vector{Float64}
    ψ::Vector{Float64}
    status::Vector{Int8}
    z::NTuple{2, Vector{Float64}}
end

function _ApertureCirculation(mesh)
    lattice = _finest_lattice_size(mesh)
    vertices = Dict{NTuple{2, Int}, Int}()
    function vertex(x, y)
        i = mesh.periodic[1] && x == lattice[1] ? 0 : x
        j = mesh.periodic[2] && y == lattice[2] ? 0 : y
        return get!(vertices, (i, j), length(vertices) + 1)
    end
    function edge(face)
        line, lo, hi = _face_lattice_geometry(mesh, face, lattice)
        return face.axis == 1 ? (vertex(line, lo), vertex(line, hi)) :
            (vertex(hi, line), vertex(lo, line))
    end
    edges = map(edge, mesh.faces)
    walls = Int[]
    for face in mesh.boundary_faces
        append!(walls, edge(face))
    end
    n, m = length(edges), length(vertices)
    return _ApertureCirculation(
        edges, walls, zeros(Bool, n), zeros(n), zeros(m),
        zeros(Int8, m), (zeros(n), zeros(n))
    )
end

# Interpolate jumps, not velocities: any common velocity field then gives
# exactly zero. Resolve the observed vector along the PLIC tangent (nt,-na)
# in face coordinates. Only independent two-phase traces can donate.
function _aperture_tangent_jump(s, field, u, paired, f)
    t = s.topology
    face = s.mesh.faces[f]
    d, n = face.axis, length(paired)
    na = _averaged_tangent_normal(field, face, d)
    nt = _averaged_tangent_normal(field, face, 3 - d)
    iszero(nt) && return 0.0
    total = weight = 0.0
    for side in 1:2
        c = t.face_cells[side, f]
        for k in (d, d + 2), g in (t.sides[k, c], t.second[k, c])
            g > 0 && paired[g] || continue
            w = t.area[g] * min(s.apertures[g], s.apertures[n + g])
            total += w * (u[g] - u[n + g])
            weight += w
        end
    end
    transverse = iszero(weight) ? 0.0 : total / weight
    return nt * (nt * (u[f] - u[n + f]) - na * transverse) / (na^2 + nt^2)
end

# -1 blocked, 0 unset, 1 contact, 2 extension. Minmod at a vertex bounds
# every incident cut-face speed even when neighbouring traces disagree on
# a sliver. Limiting the face differences instead would break div curl = 0.
@inline function _slip_vote!(work, i, value, kind)
    old = work.status[i]
    return if iszero(old)
        work.ψ[i] = value
        work.status[i] = kind
    elseif old == kind
        x = work.ψ[i]
        work.ψ[i] = signbit(x) == signbit(value) ? copysign(min(abs(x), abs(value)), x) : 0.0
    end
end

function _slip_potential!(work, s, field, p)
    (; edges, paired, relative, ψ, status) = work
    t = s.topology
    offset = (p - 1) * length(edges)
    fill!(status, 0)
    for i in work.walls
        status[i] = -1
    end
    for (f, face) in pairs(s.mesh.faces)
        a, b = edges[f]
        α = s.apertures[offset + f]
        if paired[f]
            low = (_averaged_tangent_normal(field, face, 3 - face.axis) >= 0) == (p == 1)
            at_a = low == (face.axis == 1)
            wet, dry = at_a ? (a, b) : (b, a)
            status[dry] = -1
            _slip_vote!(work, wet, (at_a ? -α : α) * relative[f], 1)
        elseif !isone(α) || s.apertures[length(edges) - offset + f] > 0 ||
                !_slip_open(s, field.geometry, f, p)
            status[a] = status[b] = -1
        end
    end
    # Across a pure edge opposite a parallel cut, continue the same
    # streamfunction slope for one edge only. Never donate an extension.
    for c in axes(t.sides, 2), k in 1:4
        f = t.sides[k, c]
        f > 0 && paired[f] || continue
        g = t.sides[mod1(k + 2, 4), c]
        g > 0 && isone(s.apertures[offset + g]) || continue
        h = t.spacing[c]
        t.spacing[t.face_cells[1, f]] == h == t.spacing[t.face_cells[2, f]] &&
            t.spacing[t.face_cells[1, g]] == h == t.spacing[t.face_cells[2, g]] || continue
        a, b = edges[g]
        if status[a] == 1
            _slip_vote!(work, b, ψ[a] + relative[f], 2)
        elseif status[b] == 1
            _slip_vote!(work, a, ψ[b] - relative[f], 2)
        end
    end
    for i in eachindex(status)
        status[i] <= 0 && (ψ[i] = 0)
    end
    return
end

@inline function _slip_open(s, geometry, f, p)
    i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
    face = s.mesh.faces[f]
    return s.V[i, p] > 0 && s.V[j, p] > 0 && (
        isnothing(geometry) ||
            (
            isone(geometry.aperture[f]) && isone(_get(geometry.open_fraction, face.minus)) &&
                isone(_get(geometry.open_fraction, face.plus))
        )
    )
end

function _subtract_slip_curl!(work::_ApertureCirculation, carrier, op, field, u)
    s = op.s
    (; edges, paired, relative, ψ, z) = work
    n = length(edges)
    for f in eachindex(edges)
        paired[f] = s.apertures[f] > 0 && s.apertures[n + f] > 0 &&
            _slip_open(s, field.geometry, f, 1) && _slip_open(s, field.geometry, f, 2)
    end
    for f in op.shared
        paired[f] = false
    end
    slipping = false
    for f in eachindex(edges)
        paired[f] || continue
        relative[f] = s.topology.area[f] * _aperture_tangent_jump(s, field, u, paired, f)
        slipping |= !iszero(relative[f])
    end
    if !slipping
        fill!(z[1], 0)
        fill!(z[2], 0)
        return 0.0
    end
    maxrate = 0.0
    # Relative to the density-weighted tangential frame, the two phase
    # velocities are opposite multiples of the same intrinsic jump.
    for p in 1:2
        _slip_potential!(work, s, field, p)
        scale = (p == 1 ? s.density[2] : -s.density[1]) / sum(s.density)
        for f in eachindex(edges)
            a, b = edges[f]
            rate = scale * (ψ[b] - ψ[a])
            z[p][f] = rate
            iszero(rate) && continue
            length_wet = s.apertures[(p - 1) * n + f] * s.topology.area[f]
            # WY bounds the remaining sweep. The restored circulation
            # and the full physical carrier still cross the face, even
            # where the two contributions cancel in the sweep velocity.
            speed = carrier[p].interior[f]
            correction = rate / length_wet
            maxrate = max(maxrate, max(abs(speed), abs(correction)) / s.topology.area[f])
            carrier[p].interior[f] = speed - correction
        end
    end
    return maxrate
end
