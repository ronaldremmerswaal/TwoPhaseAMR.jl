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
function _aperture_prepare!(velocity, state, op, model)
    w = state.projection_workspace
    u = _aperture_gather!(w.values, op, velocity)
    n = length(op.s.mesh.faces)
    if any(f -> u[f] != u[n + f], op.shared) ||
            norm(_aperture_apply(op.D, u, op.slots), Inf) >
            128eps(Float64) * first(op.s.topology.spacing) * norm(u, Inf)
        u = _aperture_project(w.solvers, op, u, 1.0, sqrt(eps()), 500).u
    end
    w.start = u
    model.interphase_drag isa ShearLayer && return _shear_layer_prepare!(w, op, model)
    _aperture_carrier!(w.carrier, op, u)
    rate = isnothing(w.circulation) ? 0.0 :
        _subtract_slip_curl!(w.circulation, w.carrier, op, state.projection_solver.interface, u)
    return w.carrier, rate
end

# The carrier and the shear layers of a second-order step belong to the middle
# of the step. Extrapolate the traces that existed one step ago and project them
# on the present apertures, which the interface transport keeps for the whole step.
function _shear_layer_prepare!(w, op, model)
    u = w.start = copy(w.start)
    centred = u
    if length(w.previous) == length(u)
        centred = copy(u)
        for i in op.s.wet
            isfinite(w.previous[i]) && (centred[i] += (u[i] - w.previous[i]) / 2)
        end
        centred = _aperture_project(w.solvers, op, centred, 1.0, sqrt(eps()), 500).u
    end
    _aperture_carrier!(w.carrier, op, centred)
    shear_layers!(
        w.layer, op.s, model.interface, centred, model.density, model.dynamic_viscosity
    )
    return w.carrier, 0.0
end

function _timestep_bound(
        velocity::TwoPhaseVelocity, solver, workspace,
        model::TwoPhaseModel{T, M, F, P}; cfl = 0.45,
    ) where {T, M, F <: AbstractSurfaceTensionMethod, P <: AbstractApertureProjection}
    state = _two_velocity_flow_workspace!(workspace.two_phase, model)
    carrier, rate = _aperture_prepare!(velocity, state, _aperture_operator!(state), model)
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

# The inertia S = M - Q'mQ holds the velocity differences that a cell average
# does not see. Energy-neutral transport lets such a difference grow like the
# inverse root of its weight, without bound at a face that closes. A changing
# weight must not accelerate anything: carry the differences unchanged. S
# annihilates translations, hence this conserves momentum.
function _carry_differences!(rhs, old, new, u)
    stabilisation(op, x) = op.metric.M * x - op.s.Q' * (op.metric.mass .* (op.s.Q * x))
    before = stabilisation(old, u)
    # A newborn trace has no velocity yet: give it the one that S prefers.
    N, x = new.metric.M, copy(u)
    born = [j for j in new.s.wet if !(old.metric.M[j, j] > 0)]
    if !isempty(born)
        fill!(view(x, born), 0.0)
        r = stabilisation(new, x)
        for j in born
            s = N[j, j]
            for k in nzrange(new.s.Q, j)
                s -= new.metric.mass[rowvals(new.s.Q)[k]] * nonzeros(new.s.Q)[k]^2
            end
            s > 1.0e-12 * N[j, j] && (x[j] = -r[j] / s)
        end
    end
    @. rhs -= before / 2
    rhs .+= stabilisation(new, x) ./ 2
    return rhs
end

function _aperture_transport(old, new, wy, u, work = nothing, limit = 500; midpoint = false, impulse = nothing)
    before, after = old.metric, new.metric
    flux = (wy.liquid_flux, wy.gas_flux)
    # Identifying normals is not the disappearance of a phase. Keep both
    # impulses until they are projected together in the new metric.
    M, N = before.M, after.M
    if isnothing(work)
        C = WetTransport.transport(old.s, new.s, before, after, flux)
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
        A = _wet_transport_matrix!(work.columns, slots, old, new, flux, u, rhs, midpoint)
        isnothing(impulse) || mul!(rhs, work.columns.mid', impulse, 1.0, 1.0)
        midpoint && _carry_differences!(rhs, old, new, u)
        v = fill!(resize!(work.padded, length(u)), 0.0)
        band = empty!(work.transport_band)
        reduced = resize!(work.rhs, length(slots))
        for (i, j) in pairs(slots)
            reduced[i] = rhs[j]
            _aperture_centred(M, N, j) || push!(band, i)
        end
        if !isempty(slots)
            factor = isempty(band) ? nothing : lu(WetGeometry.restrict(A, band))
            # Without the stock ties a part can weigh next to nothing. Its velocity
            # is decided afterwards, by its partner: the rounding error of the
            # momentum of a full cell is small enough.
            nf, speed = length(new.s.mesh.faces), norm(u, Inf)
            negligible = midpoint ?
                [new.s.density[cld(j, nf)] * new.s.topology.area[mod1(j, nf)]^2 * speed for j in slots] :
                nothing
            x, _ = _wet_krylov!(work, A, reduced, _WetBlock(work, A, band, factor), false, limit, negligible)
            for (i, j) in pairs(slots)
                v[j] = x[i]
            end
        end
    end
    # A second-order step does this together with the slaving of the slivers.
    if !isempty(new.shared) && !midpoint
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
    model.interphase_drag isa ShearLayer && return _shear_layer_step!(
        velocity, pressure, workspace, state, model, dt, time, force, tolerance, cycle_limit
    )
    old = w.op
    circulation = w.circulation
    isnothing(circulation) || _advect_slip_scalars!(model.scalars, old, circulation.z, dt)
    _advect_transport_substep!(
        model.interface, w.carrier, dt, state.advection;
        scalars = model.scalars, sweep_order = phase.forward ? (1, 2) : (2, 1)
    )
    isnothing(circulation) || _restore_slip_curl!(state.advection, circulation.z, dt)
    phase.forward = !phase.forward
    op = _aperture_operator!(state)
    v = _aperture_transport(old, op, state.advection, w.start, w.solvers, cycle_limit)
    if !isnothing(force)
        _aperture_scatter!(state.convected, op, v)
        _body_force_substep!(state.convected, dt, time + dt / 2, force)
        _aperture_gather!(v, op, state.convected)
    end
    _aperture_sources!(v, op, model, phase, dt, workspace.unresolved_curvature_faces, w.solvers, cycle_limit)
    enforce_no_permeation!(velocity)
    return _aperture_solve!(velocity, pressure, state.projection_solver, w, op, v, dt, tolerance, cycle_limit)
end

# Kick, transport, kick. The acceleration of the last force step (capillarity,
# gravity and pressure on the present geometry) acts for the first half of the
# step before the transport; the same forces on the new geometry supply the
# second half. Adding all of it after the transport would lose the advection of
# half the impulse, a first-order damping of interface waves.
function _shear_layer_step!(
        velocity, pressure, workspace, state, model, dt, time, force, tolerance, cycle_limit
    )
    phase = workspace.two_phase
    w = state.projection_workspace
    old = w.op
    start = w.start
    kick = length(w.acceleration) == length(start)
    u = copy(start)
    if kick
        for i in old.s.wet
            isfinite(w.acceleration[i]) && (u[i] += dt / 2 * w.acceleration[i])
        end
    end
    half = kick ? dt / 2 : dt
    _advect_transport_substep!(
        model.interface, w.carrier, dt, state.advection;
        scalars = model.scalars, sweep_order = phase.forward ? (1, 2) : (2, 1)
    )
    phase.forward = !phase.forward
    flux = (state.advection.liquid_flux, state.advection.gas_flux)
    op = _aperture_operator!(state)
    impulse = shear_layer_impulse!(w.layer, old.s, op.s.V, flux, model.density, dt)
    v = _aperture_transport(old, op, state.advection, u, w.solvers, cycle_limit; midpoint = true, impulse)
    if !isnothing(force)
        _aperture_scatter!(state.convected, op, v)
        _body_force_substep!(state.convected, dt, time + dt / 2, force)
        _aperture_gather!(v, op, state.convected)
    end
    unresolved = workspace.unresolved_curvature_faces
    unresolved[] = 0
    shear_layers!(w.layer, op.s, model.interface, v, model.density, model.dynamic_viscosity)
    _slave_slivers!(v, op, w.layer, w.solvers)
    _shear_layer_viscous_step!(v, op, model, phase, dt, w.layer, cycle_limit)
    _slave_slivers!(v, op, w.layer, w.solvers)
    before = copy(v)
    _aperture_forces!(v, op, model, half, unresolved, w.solvers)
    _keep_slots!(w.previous, old, start)
    enforce_no_permeation!(velocity)
    stats = _aperture_solve!(velocity, pressure, state.projection_solver, w, op, v, half, tolerance, cycle_limit)
    @. before = (w.values - before) / half
    _average_pressure!(before, pressure, w, op, half)
    _keep_slots!(w.acceleration, op, before)
    return stats
end

# The projection finds the pressure impulse that the first half of the step
# lacked: its pressure is too high by as much as the one before was too low, and
# this alternation has no damping. Keep the mean over the whole step, for the
# output and for the first half of the next step.
function _average_pressure!(acceleration, pressure, w, op, dt)
    half = w.solvers.pressure.multiplier
    if length(w.pressure) == length(half)
        surplus = @. (half / dt - w.pressure) / 2
        w.pressure .+= surplus
        _copy_projection_cell_solution!(pressure, enumerate(w.pressure))
        mul!(acceleration, op.lift, _aperture_inverse(w.solvers, op, op.D' * surplus), -1.0, 1.0)
    else
        w.pressure = half ./ dt
    end
    return acceleration
end

# Give the momentum of `v` to the independent unknowns: one velocity for the two
# copies of a normal on a grid-line interface, and slivers that differ from their
# partners like the fitted layer. A sliver has too little mass and too few data for
# a velocity of its own.
function _slave_slivers!(v, op, layer, solvers)
    isempty(op.slivers) && isempty(op.shared) && return v
    difference = layer_differences!(Float64[], layer, op.s, op.slivers)
    momentum = op.metric.M * v
    for (sliver, d) in zip(op.slivers, difference)
        momentum[sliver.slot] += sliver.stiffness * d
        for (j, share) in zip(sliver.partners, sliver.shares)
            j > 0 && (momentum[j] -= sliver.stiffness * share * d)
        end
    end
    return mul!(v, op.lift, _aperture_inverse(solvers, op, op.lift' * momentum))
end

function _keep_slots!(destination, op, values)
    fill!(resize!(destination, length(values)), NaN)
    for i in op.s.wet
        destination[i] = values[i]
    end
    return destination
end
