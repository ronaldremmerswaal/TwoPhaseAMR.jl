"""
Construct a two-segment interface inside a square from its wet face intervals
and phase volume. Used by the geometric aperture projection to form closed
phase polygons when a straight chord would give the wrong volume.
"""
module BentCut

import ..TwoPhaseAMR as TP
using LinearAlgebra

const Point = NTuple{2, Float64}
const Cut = @NamedTuple{a::Point, b::Point, vertex::Point}
cross2(a, b) = a[1] * b[2] - a[2] * b[1]
mid(a, b) = (a .+ b) ./ 2
right(d) = (d[2], -d[1])
inside(p) = maximum(abs, p) < 0.5

# The liquid walks A -> P -> B counterclockwise. Twice the area added
# to the straight polygon is right(B-A) ⋅ (P-mid(A,B)).
function bend(a, b, delta)
    d = b .- a
    m = mid(a, b)
    p = m .+ (2delta / sum(abs2, d)) .* right(d)
    inside(p) && return p
    lo, hi = -Inf, Inf
    for k in 1:2
        if iszero(d[k])
            abs(p[k]) < 0.5 || return nothing
        else
            l, r = minmax((-0.5 - p[k]) / d[k], (0.5 - p[k]) / d[k])
            lo, hi = max(lo, l), min(hi, r)
        end
    end
    lo < hi || return nothing
    q = p .+ ((lo + hi) / 2) .* d
    return inside(q) ? q : nothing
end

# Each edge carries its oriented endpoints for shoelace area, plus the
# integrated outward normal and centroid for an independent N'R check.
function internal(a, b)
    return (a, b, right(b .- a), mid(a, b))
end

function outer(s, phase)
    q, l, g = TP._mimetic_segment_parts(s)
    a, b = s.start == (phase == 1) ? (s.a, q) : (q, s.b)
    return (a, b, TP._mimetic_wetted(s, phase) .* s.normal, phase == 1 ? l : g)
end

function measure(edges)
    area = 0.0
    closure = (0.0, 0.0)
    G = zeros(2, 2)
    for (a, b, normal, center) in edges
        area += cross2(a, b) / 2
        closure = closure .+ normal
        for j in 1:2, i in 1:2
            G[i, j] += normal[i] * center[j]
        end
    end
    return (; area, closure = maximum(abs, closure), G)
end

function reconstruct(sides, fraction)
    # Count phase changes along the square, including transitions precisely
    # at a corner. Only one connected arc of each phase is a simple cut.
    a = b = (0.0, 0.0)
    changes = corners = 0
    for k in 1:4
        s, next = sides[k], sides[mod1(k + 1, 4)]
        if 0 < s.aperture < 1
            q = first(TP._mimetic_segment_parts(s))
            s.start ? (a = q) : (b = q)
            changes += 1
        end
        wet_end = isone(s.aperture) || (s.aperture > 0 && !s.start)
        wet_next = isone(next.aperture) || next.start
        if wet_end != wet_next
            wet_end ? (a = s.b) : (b = s.b)
            changes += 1
            corners += 1
        end
    end
    changes == 0 && return :no_transition
    changes == 2 || return corners > 0 ? :contradictory_corners : :multiple_cuts
    a == b && return :coincident_ends
    liquid = map(s -> outer(s, 1), sides)
    chord = measure((liquid..., internal(a, b)))
    vertex = bend(a, b, fraction - chord.area)
    isnothing(vertex) && return :infeasible_area
    gas = map(s -> outer(s, 2), sides)
    l = measure((liquid..., internal(a, vertex), internal(vertex, b)))
    g = measure((gas..., internal(b, vertex), internal(vertex, a)))
    # Even allowing any centroid for a single integrated flux cannot
    # recover this moment: a constant unit chord tangent has zero flux.
    d = b .- a
    t = d ./ hypot(d...)
    lost = abs(sum(t[i] * (l.G[i, j] - chord.G[i, j]) * t[j] for i in 1:2, j in 1:2))
    return (;
        cut = (; a, b, vertex), before = maximum(abs, chord.G - fraction * I),
        after = max(maximum(abs, l.G - fraction * I), maximum(abs, g.G - (1 - fraction) * I)),
        area = max(abs(l.area - fraction), abs(g.area - (1 - fraction)), abs(l.area + g.area - 1)),
        closure = max(l.closure, g.closure), lost, bend = hypot((vertex .- mid(a, b))...),
    )
end

"""One entry per cell, in mesh reference order. For `:supported` cuts the
liquid boundary runs a → vertex → b, in centred unit-cell coordinates.
`reasons` distinguishes pure cells and each rejected trace."""
function geometry(field)
    isnothing(field.geometry) || throw(ArgumentError("unobstructed mesh required"))
    topology = TP._mimetic_topology(field.mesh)
    allequal(topology.spacing) || throw(ArgumentError("uniform mesh required"))
    liquid, _ = TP._current_phase_face_apertures!(field)
    flags = TP._mimetic_face_sides!(Int8[], field, topology, liquid)
    grid = TP._mimetic_gridline_faces!(Int8[], field)
    return geometry(field, topology, liquid, flags, grid, TP._cell_references(field.mesh))
end

function geometry(field, topology, liquid, flags, grid, refs, walls = TP.WetGeometry.wall_traces(field))
    traces = (; topology, apertures = liquid, flags, identified = grid, walls)
    cells = Vector{Union{Nothing, Cut}}(nothing, length(refs))
    reasons = fill(:pure, length(refs))
    cuts = 0
    before = after = area = closure = lost = maxbend = 0.0
    for (c, ref) in pairs(refs)
        f = TP._conditional_fraction(field, ref)
        mixed = 0 < f < 1
        cuts += mixed
        sides = ntuple(k -> TP.WetGeometry.side(traces, c, k), 4)
        if !mixed
            any(s -> s.aperture != f, sides) && (reasons[c] = :trace_on_pure)
            continue
        end
        result = reconstruct(sides, f)
        if result isa Symbol
            reasons[c] = result
            continue
        end
        # A polygon deviation is defined relative to a Cartesian velocity
        # reconstructed from outer normals. Leave incomplete spans to the
        # algebraic moment space instead of inventing a dry normal.
        if any(p -> any(d -> all(k -> iszero(TP._mimetic_wetted(sides[k], p)), d:2:4), 1:2), 1:2)
            reasons[c] = :missing_normal
            continue
        end
        cells[c] = result.cut
        reasons[c] = :supported
        before, after = max(before, result.before), max(after, result.after)
        area, closure = max(area, result.area), max(closure, result.closure)
        lost, maxbend = max(lost, result.lost), max(maxbend, result.bend)
    end
    rejected = Dict(r => count(==(r), reasons) for r in unique(reasons) if r ∉ (:pure, :supported))
    return (;
        cells, reasons, cuts, supported = count(==(:supported), reasons), rejected,
        before, after, area, closure, lost, maxbend,
    )
end

end
