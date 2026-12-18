"""
    LayerShear(; momentum_correction=false)

Experimental viscous coupling for [`FluxMimeticProjection`](@ref). Select with
`TwoVelocityModel(FluxMimeticProjection(fitted_residual=:geometric), LayerShear())`.
The fitted residual is an independent choice. Replace the
mixture shear and interphase drag by a partially condensed shear stress
on wet intervals; keep the two normal stresses. No extra velocity is evolved.

Use a fixed uniform square mesh, periodic along the layer, with `FreeSlip()`
walls and no solids. Each column must have one transition between the two
phases, spanning at most two adjacent mixed cells, with pure cells at both
walls. Either phase may be on the low side. This is Cartesian shear, not a
rotated traction condition for overturning interfaces. Invalid support
throws `ArgumentError`. If a sweep takes the layer outside this regime,
the step has failed; do not continue from the partially advanced state.

`momentum_correction=true` also applies a bounded, skew correction to the
along-layer momentum flux. It needs three exterior samples on each side of
each cut, wet neighbouring donor faces and a ratio of kinematic viscosities
between 1/4 and 4. The bound assumes a layer diffusing since time zero;
it does not infer a local age. Both changes are inactive at zero viscosity.
"""
struct LayerShear
    momentum_correction::Bool
    LayerShear(; momentum_correction::Bool = false) = new(momentum_correction)
end

const _VelocityCoupling = Union{Nothing, InterphaseDrag, LayerShear, GeneralShear}

function _check_layer_shear(method, field, density, viscosity)
    mesh = field.mesh
    isnothing(field.geometry) && count(identity, mesh.periodic) == 1 &&
        allequal(b.key.level for b in mesh.blocks) || throw(
        ArgumentError("LayerShear requires a uniform channel, periodic in one direction, without solids"),
    )
    if method.momentum_correction && !all(iszero, viscosity)
        ν = viscosity ./ density
        1 / 4 <= ν[1] / ν[2] <= 4 || throw(
            ArgumentError("LayerShear momentum correction requires 1/4 ≤ ν_liquid/ν_gas ≤ 4"),
        )
    end
    return nothing
end

# In local coordinates x is the periodic direction and y runs from the low
# wall to the high wall. x[i,j] is the left face, y[i,j] the top face, of
# the same cell. Walk the topology, independent of block order and origin.
struct _LayerGrid
    topology::_MimeticTopology{Float64}
    axis::Int
    lower::Int
    h::Float64
    x::Matrix{Int}
    y::Matrix{Int}
end

function _LayerGrid(s)
    t = s.topology
    axis = findfirst(identity, s.mesh.periodic)
    bottom, left, top, right = axis == 1 ? (1, 4, 3, 2) : (4, 1, 2, 3)
    nx = length(s.mesh.boundary_faces) ÷ 2
    ny = length(t.spacing) ÷ nx
    x, y = Matrix{Int}(undef, nx, ny), Matrix{Int}(undef, nx, ny - 1)
    start = findfirst(<(0), view(t.sides, bottom, :))
    lower = iszero(s.V[start, 1]) ? 2 : 1
    for j in 1:ny
        c = start
        for i in 1:nx
            x[i, j] = t.sides[left, c]
            j < ny && (y[i, j] = t.sides[top, c])
            c = t.face_cells[2, t.sides[right, c]]
        end
        j < ny && (start = t.face_cells[2, y[1, j]])
    end
    grid = _LayerGrid(t, axis, lower, first(t.spacing), x, y)
    # Reject an unsupported initial geometry before the first VOF sweep.
    # Each subsequent viscous assembly checks the new geometry itself.
    for i in 1:nx
        _layer_paths(grid, s, i, 2)
    end
    return grid
end

function _layer_grid!(work, s)
    isnothing(work) && return _LayerGrid(s)
    grid = work.layer
    if isnothing(grid) || grid.topology !== s.topology
        grid = work.layer = _LayerGrid(s)
    end
    return grid
end

# side=0: aperture quadrature for transport. side=1,2: volume quadrature
# of the two incident half strips for viscous work. Two mixed rows represent
# one graph crossing the grid line, not a second gas/liquid interface.
function _layer_paths(grid, s, i, side)
    (; x, lower, h) = grid
    ny = size(x, 2)
    lo, hi = ny + 1, 0
    prev, first_cut, last_cut = 1.0, 0.0, 0.0
    for j in 1:ny
        f = x[i, j]
        a = if iszero(side)
            nf = length(s.mesh.faces)
            al, au = s.apertures[f + (lower - 1) * nf], s.apertures[f + (2 - lower) * nf]
            abs(al + au - 1) <= 64eps() ||
                throw(ArgumentError("LayerShear requires complementary tangential apertures in column $i"))
            al
        else
            s.V[s.topology.face_cells[side, f], lower] / h^2
        end
        0 <= a <= prev || throw(ArgumentError("LayerShear requires a monotone layer in column $i"))
        if a < 1 && j < lo
            lo, first_cut = j, a
        end
        a > 0 && ((hi, last_cut) = (j, a))
        prev = a
    end
    1 < lo && hi < ny && hi <= lo + 1 || throw(
        ArgumentError("LayerShear needs pure wall rows and at most two adjacent mixed rows in column $i"),
    )
    hi < lo && return ((hi, 1.0, 1.0),)
    if iszero(side) && !(4 <= lo && hi <= ny - 3)
        throw(ArgumentError("LayerShear momentum correction needs three exterior rows on each side of column $i"))
    end
    hi == lo && return ((lo, first_cut, 1.0),)
    below, above = 1 - first_cut, last_cut
    d = below + above
    return ((lo, first_cut - last_cut, below / d), (hi, d, above / d))
end
