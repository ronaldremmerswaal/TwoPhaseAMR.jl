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
    _aperture_carrier!(w.carrier, op, u)
    if model.interphase_drag isa ShearLayer
        shear_layers!(w.layer, op.s, model.interface, u, model.density, model.dynamic_viscosity)
        rate = _split_sliding!(w.sliding, w.layer, w.circulation, op, model.interface, u)
        # The sweep velocities are not bounded by those of the phases: the time step has to be.
        return w.carrier, max(rate, 0.5 / stable_timestep(w.sliding.sweep, state.advection; cfl = 0.5))
    end
    rate = isnothing(w.circulation) ? 0.0 :
        _subtract_slip_curl!(w.circulation, w.carrier, op, state.projection_solver.interface, u)
    return w.carrier, rate
end

# Split the flow of each phase into what slides along the interface, the layers and the
# circulation of the slip that they leave, and what the sweeps carry. Returns the largest
# rate of the circulation and of the sliding volumes.
function _split_sliding!(sliding::SlidingPhases, layer, circulation, op, field, u)
    (; phases, sweep, slide, interface, rest) = sliding
    (; apertures, topology) = op.s
    n = length(interface)
    layer_flow!(slide, layer, op.s)
    # On a grid line the face is the interface: nothing slides through it, and both phases
    # have the same velocity there.
    for f in op.s.grid, p in 1:2
        slide[p][f] = 0.0
    end
    copyto!(rest, u)
    fill!(interface, 0.0)
    for p in 1:2, f in 1:n
        i = f + (p - 1) * n
        velocity = phases[p].interior[f]
        if apertures[i] > 0
            excess = slide[p][f] / (apertures[i] * topology.area[f])
            velocity -= excess
            rest[i] -= excess
            interface[f] += apertures[i] * velocity
        end
        sweep[p].interior[f] = velocity
    end
    for f in op.s.grid
        interface[f] /= 2
    end
    _slide_from_upstream!(slide, op.s, field)
    rate = _subtract_slip_curl!(circulation, sweep, op, field, rest)
    for p in 1:2
        slide[p] .+= circulation.z[p]
    end
    return max(rate, _sliding_rate!(sliding, field))
end

# Rate that keeps what slides into a cell and out of it within its open volume for CFL numbers
# up to one half. The sweeps take back the dilation, at most half a cell by their own bound.
# So a cell has something to give of either phase, and the two together are not less than
# what slides out: `_limit_phase_fluxes!` can keep the fractions in bounds.
function _sliding_rate!(sliding, field)
    (; slide, volume) = sliding
    mesh = field.mesh
    nx, ny = mesh.block_size
    foreach(v -> fill!(v, 0.0), volume)
    inflow, outflow = volume
    for (f, face) in pairs(mesh.faces), flux in (slide[1][f], slide[2][f])
        from, to = flux > 0 ? (face.minus, face.plus) : (face.plus, face.minus)
        inflow[_cell_index(to, nx, ny)] += abs(flux)
        outflow[_cell_index(from, nx, ny)] += abs(flux)
    end
    rate = 0.0
    for b in eachindex(mesh.blocks), j in 1:ny, i in 1:nx
        ref = CellRef(b, i, j)
        cell = _cell_index(ref, nx, ny)
        flow = max(inflow[cell], outflow[cell])
        iszero(flow) || (rate = max(rate, flow / _open_volume(field, ref)))
    end
    return rate / 2
end

# The two cells of a face need not agree on its wet part, of which the aperture is the mean.
# A phase slides with the part that its upstream cell sees; where that would change the total
# volume, the two phases share the difference. The correction is zero for a straight interface
# and vanishes with the mesh size for a smooth one. Without it, corrugations of an inclined
# interface that the height functions do not see grow.
function _slide_from_upstream!(slide, s, field)
    n = length(s.mesh.faces)
    for (f, face) in pairs(s.mesh.faces)
        al, ag = s.apertures[f], s.apertures[n + f]
        al > 0 && ag > 0 || continue
        liquid, gas = slide[1][f] / al, slide[2][f] / ag
        seen(flow) = _face_aperture(field, field.geometry, face, flow >= 0 ? face.minus : face.plus)
        change = ((seen(liquid) - al) * liquid + (seen(gas) - al) * gas) / 2
        slide[1][f] += change
        slide[2][f] -= change
    end
    return slide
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

# `layer` adds the momentum of shear layers to the right hand side; the slaving of their
# slivers merges the copies of a normal.
function _aperture_transport(
        old, new, wy, u, work = nothing, limit = 500; layer = nothing, order = isnothing(layer) ? 2 : 4
    )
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
        A = _wet_transport_matrix!(work.columns, slots, old, new, flux, u, rhs; order)
        isnothing(layer) || layer(rhs, work.columns)
        v = fill!(resize!(work.padded, length(u)), 0.0)
        band = empty!(work.transport_band)
        reduced = resize!(work.rhs, length(slots))
        for (i, j) in pairs(slots)
            reduced[i] = rhs[j]
            _aperture_centred(M, N, j) || push!(band, i)
        end
        if !isempty(slots)
            factor = isempty(band) ? nothing : lu(WetGeometry.restrict(A, band))
            # A part of a layer has no tie and can weigh next to nothing. Its velocity
            # is decided afterwards, by its partner: the rounding error of the
            # momentum of a full cell is small enough.
            nf, speed = length(new.s.mesh.faces), norm(u, Inf)
            negligible = isnothing(layer) ? nothing :
                [new.s.density[cld(j, nf)] * new.s.topology.area[mod1(j, nf)]^2 * speed for j in slots]
            x, _ = _wet_krylov!(work, A, reduced, _WetBlock(work, A, band, factor), false, limit, negligible)
            for (i, j) in pairs(slots)
                v[j] = x[i]
            end
        end
    end
    if !isempty(new.shared) && isnothing(layer)
        mul!(v, new.lift, _aperture_inverse(work, new, new.lift' * (after.M * v)))
    end
    return v
end

# Volumes `dt z[p]` of the phases that the sweeps did not carry. A phase circulation sums
# to zero over the whole boundary of every cell, not over a single split sweep: restore it
# only after BOTH sweeps. It changes the transported momentum, not the new phase masses.
function _add_phase_volumes!(wy, z, dt)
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
    layered = model.interphase_drag isa ShearLayer
    circulation = layered ? nothing : w.circulation
    isnothing(circulation) || _advect_slip_scalars!(model.scalars, old, circulation.z, dt)
    if layered
        layer_shifts!(w.layer, old.s, w.sliding.interface, dt)
        old = _tie_again(old, layer_confidence!(w.layer, 2length(old.s.mesh.faces)))
    end
    _advect_transport_substep!(
        model.interface, layered ? w.sliding : w.carrier, dt, state.advection;
        scalars = model.scalars, sweep_order = phase.forward ? (1, 2) : (2, 1)
    )
    isnothing(circulation) || _add_phase_volumes!(state.advection, circulation.z, dt)
    phase.forward = !phase.forward
    layered && (w.revision = typemax(UInt))     # the ties change even if the interface does not
    op = _aperture_operator!(state)
    flux = (state.advection.liquid_flux, state.advection.gas_flux)
    layer = layered ? (rhs, columns) -> layer_transport!(rhs, w.layer, old, op, flux, model.density, dt, columns) : nothing
    order = _transport_order(model.interphase_drag, solver.options.advection.scheme)
    v = _aperture_transport(old, op, state.advection, w.start, w.solvers, cycle_limit; layer, order)
    if !isnothing(force)
        _aperture_scatter!(state.convected, op, v)
        _body_force_substep!(state.convected, dt, time + dt / 2, force)
        _aperture_gather!(v, op, state.convected)
    end
    unresolved = workspace.unresolved_curvature_faces
    layered ? _shear_layer_sources!(v, op, model, phase, dt, unresolved, w, cycle_limit) :
        _aperture_sources!(v, op, model, phase, dt, unresolved, w.solvers, cycle_limit)
    enforce_no_permeation!(velocity)
    return _aperture_solve!(velocity, pressure, state.projection_solver, w, op, v, dt, tolerance, cycle_limit)
end

# The ties of small parts fade with the confidence in the layers, and that at the start of a
# step holds for both of its ends. `op`, the operator of the start, was assembled with that of
# the step before, or with none after a change of the mesh. A tie that is missing at the end
# for this reason alone would leave its momentum to a part that weighs next to nothing: what
# is known about a layer must not change a velocity.
function _tie_again(op, confidence)
    changes = Tuple{Int, Int, Float64}[]
    for (i, j, full, weight) in op.s.ties
        change = (1 - WetGeometry._layer_share(confidence, i, j)) * full - weight
        iszero(change) || push!(changes, (i, j, change))
    end
    isempty(changes) && return op
    M = op.metric.M + WetGeometry.sliver_stiffness(changes, size(op.metric.M, 1))
    return merge(op, (; metric = merge(op.metric, (; M))))
end

# Stress of the layers of the new interface, then the forces. Transport and stress
# leave the velocity of a sliver of a layer to its partner.
function _shear_layer_sources!(v, op, model, phase, dt, unresolved, w, limit)
    unresolved[] = 0
    shear_layers!(w.layer, op.s, model.interface, v, model.density, model.dynamic_viscosity)
    _slave_slivers!(v, op, w.layer, w.solvers)
    _shear_layer_viscous_step!(v, op, model, phase, dt, w.layer, limit)
    _slave_slivers!(v, op, w.layer, w.solvers)
    confidence = layer_confidence!(w.layer, length(v))
    _aperture_forces!(v, op, model, dt, unresolved, w.solvers, confidence)
    empty!(confidence)          # the next geometry gets its own
    return v
end

# Give the momentum of `v` to the independent unknowns: one velocity for the two
# copies of a normal on a grid-line interface, and slivers of layers that differ from
# their partner like the layer. They have too little mass and too few data for a
# velocity of their own.
function _slave_slivers!(v, op, layer, solvers)
    isempty(op.slivers) && isempty(op.shared) && return v
    difference = layer_differences!(Float64[], layer, op.s, op.slivers)
    momentum = op.metric.M * v
    for (k, (i, j, w)) in pairs(op.slivers)
        momentum[i] += w * difference[k]
        momentum[j] -= w * difference[k]
    end
    return mul!(v, op.lift, _aperture_inverse(solvers, op, op.lift' * momentum))
end
