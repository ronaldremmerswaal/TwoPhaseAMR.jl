# The primary phase face fields are intrinsic velocities. Only the paired
# carrier is passed to the existing, unmodified geometric VOF flux routines.
function _aperture_carrier!(carrier, op, u)
    n = length(op.s.mesh.faces)
    v = _aperture_apply(op.carrier, u, op.slots)
    for p in 1:2
        copyto!(carrier[p].interior, 1, v, (p - 1) * n + 1, n)
    end
    return carrier
end

# Analytic initial data may not satisfy the discrete continuity constraints.
# Project before *both* the CFL and the first sweep. A CFL query alone must
# not update the public velocity or the retained internal moments.
function _aperture_prepare!(velocity, state, op)
    w = state.projection_workspace
    u = _aperture_gather!(w.values, op, velocity)
    n = length(op.s.mesh.faces)
    if any(f -> u[f] != u[n + f], op.shared) ||
            norm(_aperture_apply(op.D, u, op.slots), Inf) >
            128eps(Float64) * first(op.s.topology.spacing) * norm(u, Inf)
        u = _aperture_project(w.solvers, op, u, 1.0, sqrt(eps()), 500).u
    end
    w.start = u
    _aperture_carrier!(w.carrier, op, u)
    rate = isnothing(w.circulation) ? 0.0 :
        _subtract_slip_curl!(w.circulation, w.carrier, op, state.projection_solver.interface, u)
    return w.carrier, rate
end

function _timestep_bound(
        velocity::TwoPhaseVelocity, solver, workspace,
        model::TwoPhaseModel{T, M, F, P}; cfl = 0.45,
    ) where {T, M, F <: AbstractSurfaceTensionMethod, P <: AbstractApertureProjection}
    state = _two_velocity_flow_workspace!(workspace.two_phase, model)
    carrier, rate = _aperture_prepare!(velocity, state, _aperture_operator!(state))
    bound = _two_phase_timestep_bound(carrier, solver, state.advection, model, cfl)
    return iszero(rate) ? bound : min(bound, cfl / rate)
end

# Unchanged, isolated masses admit scalar midpoint elimination even when
# other slots are coupled or change activity.
@inline function _aperture_centred(M, N, j)
    old, new = nzrange(M, j), nzrange(N, j)
    length(old) == length(new) == 1 || return false
    return rowvals(M)[first(old)] == j == rowvals(N)[first(new)] &&
        nonzeros(M)[first(old)] == nonzeros(N)[first(new)]
end

function _aperture_transport(old, new, wy, u, work = nothing, limit = 500, correction = nothing)
    before, after = old.metric, new.metric
    flux = (wy.liquid_flux, wy.gas_flux)
    # Identifying normals is not the disappearance of a phase. Keep both
    # impulses until they are projected together in the new metric.
    M, N = before.M, after.M
    if isnothing(work)
        C = WetTransport.transport(old.s, new.s, before, after, flux)
        isnothing(correction) || (C += correction)
        a = isempty(old.shared) ? old.slots : [old.slots; old.shared .+ length(old.s.mesh.faces)]
        b = isempty(new.shared) ? new.slots : [new.slots; new.shared .+ length(new.s.mesh.faces)]
        rhs = M * u
        slots = a == b ? a : union(a, b)
        # Use the terminal trace on the coupled band. A midpoint on just
        # one end of a disappearing coupling would have indefinite work.
        for j in b
            _aperture_centred(M, N, j) || continue
            for k in nzrange(C, j)
                nonzeros(C)[k] *= 0.5
                rhs[rowvals(C)[k]] -= nonzeros(C)[k] * u[j]
            end
        end
        A = WetGeometry.restrict(N + C, slots)
        v = zeros(length(u))
        v[slots] = A \ rhs[slots]
    else
        slots = empty!(work.union_slots)
        for j in eachindex(u)
            (old.s.apertures[j] > 0 || new.s.apertures[j] > 0) && push!(slots, j)
        end
        rhs = mul!(resize!(work.momentum, length(u)), M, u)
        A = _wet_transport_matrix!(work.columns, slots, old, new, flux, u, rhs, correction)
        v = fill!(resize!(work.padded, length(u)), 0.0)
        band = empty!(work.transport_band)
        reduced = resize!(work.rhs, length(slots))
        for (i, j) in pairs(slots)
            reduced[i] = rhs[j]
            _aperture_centred(M, N, j) || push!(band, i)
        end
        if !isempty(slots)
            factor = isempty(band) ? nothing : lu(WetGeometry.restrict(A, band))
            x, _ = _wet_krylov!(work, A, reduced, _WetBlock(work, A, band, factor), false, limit)
            for (i, j) in pairs(slots)
                v[j] = x[i]
            end
        end
    end
    if !isempty(new.shared)
        mul!(v, new.lift, _aperture_inverse(work, new, new.lift' * (after.M * v)))
    end
    return v
end

# Each phase circulation sums to zero over the whole boundary of every
# cell, not over a single split sweep. Restore it only after BOTH sweeps.
# This changes transported momentum, not the new phase masses.
function _restore_slip_curl!(wy, z, dt)
    for i in eachindex(wy.open_flux)
        l = dt * z[1][i]
        g = dt * z[2][i]
        wy.liquid_flux[i] += l
        wy.gas_flux[i] += g
        wy.open_flux[i] += l + g
    end
    _update_phase_flux_diagnostics!(wy)
    return wy
end

function _aperture_step!(
        velocity, pressure, solver, workspace, state, model, dt, time,
        force, tolerance, cycle_limit, geometry_prepared
    )
    cycle_limit > 0 || throw(ArgumentError("pressure projection requires a positive iteration limit"))
    phase = workspace.two_phase
    w = state.projection_workspace
    geometry_prepared || _check_transport_timestep(velocity, typeof(dt), solver, workspace, dt, model)
    old = w.op
    # Freeze on the old wet supports. The correction never enters a VOF
    # sweep, the restored phase fluxes or the pressure constraint.
    coupling = model.interphase_drag
    correction = if coupling isa LayerShear && !all(iszero, model.dynamic_viscosity)
        grid = _layer_grid!(w.solvers, old.s)
        if coupling.momentum_correction
            _layer_momentum(old, w.start, grid, model.dynamic_viscosity, dt, time)
        end
    end
    projection = model.pressure_projection
    if projection isa FluxMimeticProjection && projection.variance_flux
        variance = _variance_flux_momentum(old, w.start, model.interface, dt)
        correction = isnothing(correction) ? variance : correction + variance
    end
    circulation = w.circulation
    isnothing(circulation) || _advect_slip_scalars!(model.scalars, old, circulation.z, dt)
    _advect_transport_substep!(
        model.interface, w.carrier, dt, state.advection;
        scalars = model.scalars, sweep_order = phase.forward ? (1, 2) : (2, 1)
    )
    isnothing(circulation) || _restore_slip_curl!(state.advection, circulation.z, dt)
    phase.forward = !phase.forward
    op = _aperture_operator!(state)
    v = _aperture_transport(old, op, state.advection, w.start, w.solvers, cycle_limit, correction)
    if !isnothing(force)
        _aperture_scatter!(state.convected, op, v)
        _body_force_substep!(state.convected, dt, time + dt / 2, force)
        _aperture_gather!(v, op, state.convected)
    end
    _aperture_sources!(v, op, model, phase, dt, workspace.unresolved_curvature_faces, w.solvers, cycle_limit)
    enforce_no_permeation!(velocity)
    return _aperture_solve!(velocity, pressure, state.projection_solver, w, op, v, dt, tolerance, cycle_limit)
end
