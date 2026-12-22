# The primary phase velocities live in the public FaceVelocity pair. Internal
# moments belong to the same evolving state and survive successive calls.
struct ApertureSolver{T, F, P <: AbstractApertureProjection}
    interface::F
    density::NTuple{2, T}
    method::P
end

mutable struct ApertureWorkspace{T, M}
    carrier::NTuple{2, FaceVelocity{T, M}}
    circulation::Union{Nothing, _ApertureCirculation}
    solvers::Union{Nothing, _WetSolvers{M}}
    op::Union{Nothing, NamedTuple}
    spare::Union{Nothing, NamedTuple}
    assembly::Union{Nothing, WetGeometry.AssemblyScratch}
    revision::UInt
    values::Vector{T}
    start::Vector{T}
    layer::ShearLayerWorkspace
    tied::Bool                  # stock sliver inertia (false with ShearLayer)
    # Velocity one step back and acceleration by forces and pressure on the face
    # slots (NaN: dry), and the cell pressure, for a second-order step.
    previous::Vector{T}
    acceleration::Vector{T}
    pressure::Vector{T}
end

"Forget the past: the next step starts first order."
function _restart_aperture_step!(w::ApertureWorkspace)
    empty!(w.previous)
    empty!(w.acceleration)
    empty!(w.pressure)
    return w
end

"""Diagnostics of a flux or geometric mimetic projection. `virtual_cells`
counts cells represented by first moments rather than two actual facets.
`fitted_normal_cells` counts flux-method cells with incompatible Gram data.
`mixture_divergence` measures the WY carrier, `intrinsic_divergence` the
uncorrected aperture flux. `target_defect` is the largest constraint defect
(including internal moment rows), scaled by dt / area. `energy_identity_defect` is
normalised by the predictor's squared norm in the current kinetic metric."""
struct ApertureProjectionStats{T}
    converged::Bool
    iterations::Int
    initial_residual::T
    final_residual::T
    mixture_divergence::T
    intrinsic_divergence::T
    mixture_volume_defect::T
    target_defect::T
    energy_identity_defect::T
    momentum_change::NTuple{2, T}
    phase_values::Int
    gridline_faces::Int
    film_normals::Int
    polygon_cells::Int
    virtual_cells::Int
    fitted_normal_cells::Int
end
_dimensionless_residual(s::ApertureProjectionStats) = s.target_defect

function _validate_two_velocity_projection(method::AbstractApertureProjection, field)
    eltype(field) === Float64 || throw(ArgumentError("aperture projections require Float64"))
    _mimetic_square_cells(field.mesh)
    return if method isa GeometricMimeticProjection
        isnothing(field.geometry) && allequal(b.key.level for b in field.mesh.blocks) ||
            throw(ArgumentError("GeometricMimeticProjection requires a uniform mesh without embedded solids"))
    end
end

_two_velocity_projection_types(p::AbstractApertureProjection, T, M, F) =
    (ApertureSolver{T, F, typeof(p)}, ApertureWorkspace{T, M})
_two_velocity_projection_solver(p::AbstractApertureProjection, field, density) =
    ApertureSolver(field, density, p)
function _two_velocity_projection_workspace(s::ApertureSolver{T}) where {T}
    m = s.interface.mesh
    circulation = s.method isa FluxMimeticProjection ? _ApertureCirculation(m) : nothing
    return ApertureWorkspace{T, typeof(m)}(
        ntuple(_ -> FaceVelocity(m, T), 2),
        circulation, isnothing(circulation) ? nothing : _WetSolvers(s), nothing, nothing,
        isnothing(circulation) ? nothing : WetGeometry.AssemblyScratch(), typemax(UInt), T[], T[],
        ShearLayerWorkspace(), true, T[], T[], T[]
    )
end

function _two_velocity_projection_workspace(s::ApertureSolver, model)
    w = _two_velocity_projection_workspace(s)
    if model.interphase_drag isa ShearLayer
        field = s.interface
        isnothing(field.geometry) && allequal(b.key.level for b in field.mesh.blocks) ||
            throw(ArgumentError("ShearLayer requires a uniform mesh without embedded solids"))
        w.tied = false
    end
    return w
end

const _ApertureState = TwoVelocityFlowWorkspace{<:Any, <:Any, <:Any, <:Any, <:ApertureSolver}
_aperture_project(::Nothing, op, u, dt, tolerance, limit) = GeometricMetric.project(op, u)
_aperture_project(work::_WetSolvers, op, u, dt, tolerance, limit) =
    _wet_project!(work.pressure, op, u, dt, tolerance, limit)

# A gather view is not strided; generic sparse * view dispatch can visit the
# entire dense rectangle. Gather by column instead, without a temporary.
function _aperture_apply(A, u, slots)
    result = zeros(eltype(u), size(A, 1))
    for j in eachindex(slots)
        x = u[slots[j]]
        for k in nzrange(A, j)
            result[rowvals(A)[k]] += nonzeros(A)[k] * x
        end
    end
    return result
end

_aperture_operator!(state::_ApertureState) =
    _aperture_operator!(state.projection_solver, state.projection_workspace)

function _aperture_operator!(s::ApertureSolver, w::ApertureWorkspace)
    field = s.interface
    _current_phase_face_apertures!(field)
    if isnothing(w.op) || w.revision != field.phase_aperture_updates[] ||
            !_mimetic_topology_current(w.op.s.topology, field.mesh)
        if isnothing(w.solvers)
            w.op = GeometricMetric.assemble(field; density = s.density, mode = :mixed)
        else
            pressure = w.solvers.pressure
            scratch = w.solvers.columns.scratch
            # Reclaim only the endpoint before the current one. Transport
            # and work replay still read both ends of this time slab.
            op = WetProjection.assemble(
                field; density = s.density, topology = pressure.topology,
                factor_in_solver = true, scratch, previous = w.spare, work = w.assembly, tied = w.tied
            )
            _wet_pressure_setup!(s, pressure, op, scratch)
            w.spare, w.op = w.op, op
        end
        w.revision = field.phase_aperture_updates[]
    end
    # Replaying the first fixed step can restore the empty initial moment
    # snapshot without invalidating the geometry (a stationary interface).
    if isempty(w.values)
        fill!(resize!(w.values, size(w.op.metric.M, 1)), zero(eltype(w.values)))
    end
    return w.op
end

function _mark_dry_apertures!(velocity, field)
    aperture = _current_phase_face_apertures!(field)
    for p in 1:2, i in eachindex(aperture[p])
        iszero(aperture[p][i]) || continue
        # A clipped trace can be empty on just one side of an open,
        # identified normal. Both copies are needed for its momentum.
        if !isnothing(field.geometry) && aperture[3 - p][i] > 0 &&
                !iszero(_mimetic_gridline_face(field, field.mesh.faces[i], i))
            continue
        end
        velocity[p].interior[i] = NaN
    end
    enforce_no_permeation!(velocity)
    return velocity
end

function _aperture_gather!(values, op, velocity)
    n = length(op.s.mesh.faces)
    fill!(view(values, 1:2n), 0.0)
    for i in op.s.wet
        v = velocity[cld(i, n)].interior[mod1(i, n)]
        isfinite(v) || throw(ArgumentError("missing velocity on wet slot $i"))
        values[i] = v
    end
    return values
end

function _aperture_scatter!(velocity, op, values)
    n = length(op.s.mesh.faces)
    for v in velocity
        fill!(v.interior, NaN)
    end
    for i in op.s.wet
        velocity[cld(i, n)].interior[mod1(i, n)] = values[i]
    end
    return velocity
end

function _aperture_solve!(velocity, pressure, s, w, op, predictor, dt, tolerance, limit)
    result = _aperture_project(w.solvers, op, predictor, dt, tolerance, limit)
    _copy_projection_cell_solution!(pressure, enumerate(result.p ./ dt))
    M = get(op, :inertia, op.metric.M)
    before = M * predictor
    energy = dot(predictor, before)
    change = result.u - predictor
    impulse = M * change
    moment = op.s.Z' * impulse
    defect = iszero(energy) ? 0.0 : -2 * dot(result.u, impulse) / energy
    initial = hasproperty(result, :initial) ? result.initial : norm(_aperture_apply(op.D, predictor, op.slots))
    intrinsic = if s.method isa FluxMimeticProjection
        WetProjection.max_divergence(op.s, op.s.D * result.u)
    else
        result.mixture_divergence
    end
    copyto!(w.values, result.u)
    _aperture_scatter!(velocity, op, result.u)
    return ApertureProjectionStats(
        result.divergence * dt <= tolerance, get(result, :iterations, 1),
        initial, result.residual, result.mixture_divergence, intrinsic, result.mixture_divergence * dt,
        result.divergence * dt, defect, Tuple(moment), length(op.slots),
        length(op.s.grid), length(op.shared) - length(op.s.grid),
        get(op, :polygons, 0), get(op, :virtual, 0), get(op.s, :fitted, 0)
    )
end

function _project_two_velocity!(
        velocity, pressure, solver, workspace, state::_ApertureState,
        dt; tolerance = sqrt(eps(Float64)), max_iterations = 500, time = 0.0,
        pressure_prepared = false
    )
    return project!(
        velocity, pressure, state.projection_solver, dt, state.projection_workspace;
        tolerance, max_iterations
    )
end

function project!(
        velocity::TwoPhaseVelocity, pressure::CellField, s::ApertureSolver,
        dt, w::ApertureWorkspace; tolerance = sqrt(eps(Float64)), max_iterations = 500
    )
    _validate_two_phase_velocity(velocity, s.interface.mesh, eltype(s.interface))
    pressure.mesh === s.interface.mesh || throw(ArgumentError("pressure must share the interface mesh"))
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be finite and positive"))
    max_iterations > 0 || throw(ArgumentError("pressure projection requires a positive iteration limit"))
    op = _aperture_operator!(s, w)
    predictor = _aperture_gather!(w.values, op, velocity)
    enforce_no_permeation!(velocity)
    return _aperture_solve!(
        velocity, pressure, s, w, op, predictor, dt,
        _dimensionless_tolerance(Float64, tolerance), max_iterations
    )
end

# Legacy verification weights are diagnostics only, never kinetic masses.
function _projection_face_data(s::ApertureSolver, w::ApertureWorkspace; storage = nothing)
    mesh = s.interface.mesh
    fields = (; liquid_fraction_x = FaceField{1}(mesh), liquid_fraction_y = FaceField{2}(mesh))
    return _projection_face_data(s, fields; storage)
end
