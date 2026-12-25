# Wet geometry removes faces incident to a covered cell and gives each
# identified normal the full open aperture. Geometric has no such mask.
function _source_apertures(s, field)
    hasproperty(s, :apertures) || return _current_phase_face_apertures!(field)
    n = length(s.mesh.faces)
    return view(s.apertures, 1:n), view(s.apertures, (n + 1):2n)
end

_aperture_drag(drag) = drag
_aperture_drag(::ShearLayer) = InterphaseDrag()

# R averages the two intrinsic velocities with the mass fluxes per unit
# velocity on the wet parts of the face. The grid-line normal is already one
# unknown. Internal moments have no trace in R, but remain in the inertia.
function _aperture_dissipation(op, model, diffusion, u)
    s = op.s
    faces = s.mesh.faces
    nf = length(faces)
    n = length(op.slots)
    liquid, gas = _source_apertures(s, model.interface)
    rho = model.density
    cols = zeros(Int, 2nf)
    for (j, i) in pairs(op.slots)
        i <= 2nf && (cols[i] = j)
    end
    # The stress operator has one column per mesh face, including isolated
    # unit rows for eliminated wall normals. Their trace is prescribed zero.
    for f in diffusion.dirichlet_faces
        cols[f] = cols[nf + f] = 0
    end
    rows, columns, weights = Int[], Int[], Float64[]
    ri, rj, rv = Int[], Int[], Float64[]
    drag = _aperture_drag(model.interphase_drag)
    nu = _interphase_viscosity(Float64, rho, model.dynamic_viscosity)
    for (f, face) in pairs(faces)
        l, g = cols[f], cols[nf + f]
        iszero(l + g) && continue
        if iszero(l) || iszero(g)
            push!(rows, f); push!(columns, l + g); push!(weights, 1.0)
            continue
        end
        ml, mg = rho[1] * liquid[f], rho[2] * gas[f]
        push!(rows, f, f); push!(columns, l, g)
        push!(weights, ml / (ml + mg), mg / (ml + mg))
        isnothing(drag) && continue
        # Lag only the slip Reynolds number. Both signs of the traction
        # act at the midpoint, so its work is -W (u_l - u_g)^2.
        W = _interphase_conductance(
            model.interface, face, liquid[f], model.dynamic_viscosity,
            diffusion.averaging, drag.component === :tangential,
        )
        iszero(W) && continue
        reynolds = _interphase_width(s.mesh.blocks, face) * abs(u[f] - u[nf + f]) / nu
        w = W / (1 + reynolds)
        push!(ri, l, g, l, g); push!(rj, l, g, g, l); push!(rv, w, w, -w, -w)
    end
    R = sparse(rows, columns, weights, nf, n)
    K = R' * diffusion.stiffness * R
    return isempty(rv) ? K : K + sparse(ri, rj, rv, n, n)
end

function _wet_viscous_operator!(work, op, model, diffusion, u, dt, averaging)
    (; s, slots) = op
    nf, n = length(s.mesh.faces), length(slots)
    v = work.pressure.viscous
    resize!(v.face_sum, nf)
    resize!(v.face_stress, nf)
    fill!(resize!(v.product, n), 0.0)
    drag = fill!(resize!(v.drag, nf), 0.0)
    x = resize!(v.values, n)
    trace = work.stress
    liquid = fill!(resize!(trace.liquid, nf), 0)
    gas = fill!(resize!(trace.gas, nf), 0)
    face = fill!(resize!(trace.face, n), 0)
    weight = resize!(trace.weight, n)
    for (j, slot) in pairs(slots)
        x[j] = u[slot]
        if slot <= nf
            liquid[slot] = j
        elseif slot <= 2nf
            gas[slot - nf] = j
        end
    end
    for f in diffusion.dirichlet_faces
        liquid[f] = gas[f] = 0
    end
    rho, mu = model.density, model.dynamic_viscosity
    closure = _aperture_drag(model.interphase_drag)
    nu = _interphase_viscosity(Float64, rho, mu)
    for (f, meshface) in pairs(s.mesh.faces)
        l, g = liquid[f], gas[f]
        iszero(l + g) && continue
        if iszero(l) || iszero(g)
            # Includes a single identified normal on a grid-line interface.
            face[l + g] = f
            weight[l + g] = 1.0
            continue
        end
        face[l] = face[g] = f
        al, ag = s.apertures[f], s.apertures[nf + f]
        ml, mg = rho[1] * al, rho[2] * ag
        weight[l], weight[g] = ml / (ml + mg), mg / (ml + mg)
        isnothing(closure) && continue
        W = _interphase_conductance(
            model.interface, meshface, al, mu, averaging,
            closure.component === :tangential
        )
        iszero(W) && continue
        reynolds = _interphase_width(s.mesh.blocks, meshface) * abs(x[l] - x[g]) / nu
        drag[f] = W / (1 + reynolds)
    end
    return _WetViscous(op.M, diffusion.stiffness, dt / 2, trace, v)
end

function _aperture_viscous_step!(u, op, model, phase, dt, work, limit)
    diffusion = _update_dynamic_viscosity!(phase.diffusion, model.interface, model.dynamic_viscosity)
    # Solve for the increment, not a difference of two nearly equal solutions.
    stats = phase.diffusion_solver.stats
    if isnothing(work)
        K = _aperture_dissipation(op, model, diffusion, u)
        A = Symmetric(op.M + (dt / 2) * K)
        x = u[op.slots]
        rhs = K * x
        rhs .*= -dt
        delta = cholesky(A) \ rhs
        stats.method = :cholesky
        stats.preconditioner = :none
        stats.cycles = 1
    else
        A = _wet_viscous_operator!(work, op, model, diffusion, u, dt, diffusion.averaging)
        x = A.work.values
        rhs = _wet_stress_add!(fill!(resize!(work.rhs, length(x)), 0.0), A, x, -dt)
        B = _wet_viscous_block!(work, A)
        delta, stats.cycles = _wet_krylov!(work, A, rhs, B, true, limit)
        stats.method = :cg
        stats.preconditioner = :band_jacobi
    end
    stats.initial_l2 = norm(rhs)
    stats.initial_linf = stats.residual_scale = norm(rhs, Inf)
    # Report the same measured residual that certified the increment.
    residual = isnothing(work) ? mul!(rhs, A, delta, -1.0, 1.0) : work.residual
    stats.final_l2 = norm(residual)
    stats.final_linf = norm(residual, Inf)
    stats.target_linf = sqrt(eps()) * stats.residual_scale
    # The iterative solver returns only what it has accepted: a residual below the target, or
    # one at the level of rounding where the right hand side is too small for that.
    stats.converged = !isnothing(work) || stats.final_linf <= stats.target_linf
    stats.converged || error(_solver_failure_message("aperture diffusion", stats, sqrt(eps())))
    x .+= delta
    return mul!(u, op.lift, x)
end

# Curvature that acts in a cut cell. Every cut face feels the difference between the
# curvatures of its two cells, so each of them counts at full weight; the face curvature
# (`_face_curvature`) leaves out a cell without heights. The fit on which such a cell falls
# back is off by up to 30 % on a drop of six cells per radius. Take the mean of the
# neighbours that do have heights, with the weights of the face curvature. The first row
# along a wall with a contact angle has a curvature of its own (`_contact_line_curvature!`).
# Only there: a mean in all small cells makes an inclined flat interface at rest unstable.
# Force and volume fluxes are transposes of each other, and the derivative of the curvature
# with respect to the volumes has to be symmetric. For columns of cells it is, for a mean
# over neighbours it is not.
function _supported_curvature(s, field, refs, c)
    t = s.topology
    ref = refs[c]
    kappa = _get(field.curvature, ref)
    iszero(_get(field.curvature_quality, ref)) || return kappa
    for wall in 1:4
        isnothing(field.contact_angles[wall]) && continue
        _in_wall_row(field.mesh, field.mesh.blocks[ref.block], ref.i, ref.j, wall) && return kappa
    end
    total = mean = 0.0
    for k in 1:4, f in (t.sides[k, c], t.second[k, c])
        f > 0 || continue
        minus = t.face_cells[1, f]
        other = refs[minus == c ? t.face_cells[2, f] : minus]
        fraction = _conditional_fraction(field, other)
        w = fraction * (1 - fraction) * _get(field.curvature_quality, other)
        w > 0 || continue
        total += w
        mean += w / total * (_get(field.curvature, other) - mean)
    end
    return total > 0 ? mean : kappa
end

# The height-function jump is known at xΓ. Extend Ψ = σκ - [ρ]g⋅xΓ
# from the cut cells by the same C(1-C) neighbour rule as MimeticProjection,
# then refer it to the actual pressure points (including bent-cut points).
function _aperture_potentials(s, model)
    field = model.interface
    refs = _cell_references(s.mesh)
    t = s.topology
    gx, gy = model.gravity
    contrast = model.density[1] - model.density[2]
    hydro = !iszero(contrast) && (!iszero(gx) || !iszero(gy))
    values = hydro ? _fill_height_values!(field) : nothing
    psi = fill(NaN, length(refs))
    weight = zeros(length(refs))
    H = zeros(length(refs))
    for (c, ref) in pairs(refs)
        fraction = _conditional_fraction(field, ref)
        0 < fraction < 1 || continue
        kappa = _supported_curvature(s, field, refs, c)
        isfinite(kappa) || continue
        weight[c] = fraction * (1 - fraction)
        psi[c] = model.sigma * kappa
        if hydro
            x, y = _mimetic_curvature_point(field, values, ref, t.spacing[c])
            psi[c] -= contrast * (gx * x + gy * y)
        end
    end
    for c in eachindex(psi)
        iszero(weight[c]) || continue
        total = 0.0
        for k in 1:4, f in (t.sides[k, c], t.second[k, c])
            f > 0 || continue
            if hasproperty(s, :apertures)
                iszero(s.apertures[f]) && iszero(s.apertures[length(s.mesh.faces) + f]) && continue
            end
            minus = t.face_cells[1, f]
            other = minus == c ? t.face_cells[2, f] : minus
            w = weight[other]
            iszero(w) && continue
            # Incremental mean reproduces a constant jump exactly.
            psi[c] = iszero(total) ? psi[other] : psi[c] + w / (total + w) * (psi[other] - psi[c])
            total += w
        end
    end
    if hydro
        for c in eachindex(psi)
            H[c] = contrast * (gx * s.points[c, 1] + gy * s.points[c, 2])
            psi[c] += H[c]
        end
    end
    return psi, H
end

# Common pressure tests the volume carrier C. For relative capillary work
# the common density tests C and only the excess tests the intrinsic lift L:
# R = (ρmin C + (ρmax - ρmin) L) / ρmax. Use R for donor selection and R'
# for the load. Geometric's Cartesian traces already have C = L.
# `confidence` is that in the shear layers at every slot, `nothing` without layers.
function _aperture_pressure_rhs(op, model, u, unresolved, hydro, confidence = nothing)
    s = op.s
    field = model.interface
    nf = length(s.mesh.faces)
    liquid, gas = _source_apertures(s, field)
    tension = !iszero(model.sigma)
    psi, H = tension ? _aperture_potentials(s, model) : (nothing, nothing)
    gx, gy = model.gravity
    rho_l, rho_g = model.density
    split = rho_l != rho_g
    blend = tension && split && model.pressure_projection isa FluxMimeticProjection
    lo, hi = minmax(rho_l, rho_g)
    # Compute both weights directly, avoiding 1 - lo/hi near equal density.
    shared, excess = blend ? (lo / hi, (hi - lo) / hi) : (0.0, 1.0)
    # Each donor reads only its own face. Reuse the trace for the force,
    # overwriting both entries even on dry and unresolved faces.
    corrected = tension && (!split || blend)
    force = corrected ? _aperture_apply(op.carrier, u, op.slots) : zeros(2nf)
    if blend
        # Apply L without a gather: identified normals take both traces
        # from the liquid slot, including unsupported mixed fragments.
        for i in op.slots
            force[i] = shared * force[i] + excess * u[i]
        end
        for f in op.shared
            force[nf + f] = shared * force[nf + f] + excess * u[f]
        end
    end
    speed = corrected ? force : u
    velocity = ((; interior = view(speed, 1:nf)), (; interior = view(speed, (nf + 1):2nf)))
    booked = split ? zeros(length(u)) : nothing
    for (f, face) in pairs(s.mesh.faces)
        al, ag = liquid[f], gas[f]
        if iszero(al + ag)
            force[f] = force[nf + f] = 0.0
            continue
        end
        m, p = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        # Across a split side or a solid chord the two pressure points need
        # not lie on a face normal. Use the same signed pressure difference
        # as D', even when the shared traces do not close the VOF moment.
        xm = hydro ? gx * s.points[m, 1] + gy * s.points[m, 2] : 0.0
        xp = hydro ? gx * s.points[p, 1] + gy * s.points[p, 2] : 0.0
        work = face.area * (xp - xm)
        cm = _conditional_fraction(field, face.minus)
        cp = _conditional_fraction(field, face.plus)
        im = _mimetic_indicator(model.formulation, cm)
        ip = _mimetic_indicator(model.formulation, cp)
        if (iszero(cm) && isone(cp)) || (isone(cm) && iszero(cp))
            kappa = tension ? _face_curvature(field, face) : 0.0
            isnothing(kappa) && (unresolved[] += 1)
            jump = model.sigma * something(kappa, 0.0) * (ip - im)
            if hydro
                # Integrate each density up to the shared interface.
                xf = gx * face.center[1] + gy * face.center[2]
                rm, rp = isone(cm) ? (rho_l, rho_g) : (rho_g, rho_l)
                jump += rm * (xf - xm) + rp * (xp - xf)
            end
            open = hasproperty(s, :apertures) ? al : al + ag
            force[f] = force[nf + f] = open * jump * face.area / 2
            continue
        end
        # Avoid requiring a curvature where its multiplier vanishes.
        gm = !tension || iszero(im) ? 0.0 : im * psi[m]
        gp = !tension || iszero(ip) ? 0.0 : ip * psi[p]
        lm = !tension || isone(im) ? 0.0 : (im - 1) * psi[m]
        lp = !tension || isone(ip) ? 0.0 : (ip - 1) * psi[p]
        Jg, Jl = face.area * (gp - gm), face.area * (lp - lm)
        resolved = (iszero(al) || isfinite(Jl)) && (iszero(ag) || isfinite(Jg))
        if !resolved
            unresolved[] += 1
            force[f] = force[nf + f] = 0.0
            hydro || continue
            Jl = Jg = 0.0
        elseif iszero(ag)
            force[f], force[nf + f] = al * Jl, 0.0
        elseif iszero(al)
            force[f], force[nf + f] = 0.0, ag * Jg
        elseif tension
            # The force does the work of the interface motion. The volumes that the sweeps
            # carry through the face are those of the donors. Phases that slide with a
            # layer feel the pressure on their own wet part.
            bl, bg = _mimetic_booked_carriers(field, face, velocity, f, al, ag, model.density)
            c = WetGeometry._layer_share(confidence, f, nf + f)
            iszero(c) || ((bl, bg) = (c * al + (1 - c) * bl, (1 - c) * bg))
            Jh = face.area * (H[m] - H[p])
            difference = Jl - Jg - Jh
            force[f] = al * (Jg + Jh) + bl * difference
            force[nf + f] = ag * Jg + bg * difference
        end
        if hydro
            force[f] += al * rho_l * work
            force[nf + f] += ag * rho_g * work
            Jl += rho_l * work
            Jg += rho_g * work
        end
        if split && isfinite(Jl) && isfinite(Jg) && ((tension && resolved) || (al > 0 && ag > 0))
            common = rho_l > rho_g ? Jg : Jl
            cl, cg = al * common, ag * common
            dl, dg = force[f] - cl, force[nf + f] - cg
            booked[f], booked[nf + f] = excess * dl, excess * dg
            force[f], force[nf + f] = cl + shared * dl, cg + shared * dg
        end
    end
    rhs = op.carrier' * force
    split && mul!(rhs, op.lift', booked, 1.0, 1.0)
    return rhs
end

function _aperture_sources!(
        u, op, model::TwoPhaseModel, phase::TwoPhaseFlowWorkspace, dt, unresolved,
        work = nothing, limit = 500
    )
    unresolved[] = 0
    all(iszero, model.dynamic_viscosity) || _aperture_viscous_step!(u, op, model, phase, dt, work, limit)
    return _aperture_forces!(u, op, model, dt, unresolved, work)
end

function _aperture_forces!(u, op, model, dt, unresolved, work, confidence = nothing)
    tension = !iszero(model.sigma)
    gravity = any(!iszero, model.gravity)
    tension || gravity || return u
    hydro = gravity && model.pressure_projection isa FluxMimeticProjection &&
        (!isnothing(model.interface.geometry) || !allequal(op.s.topology.spacing))
    rhs = tension || hydro ? _aperture_pressure_rhs(op, model, u, unresolved, hydro, confidence) :
        zeros(length(op.slots))
    if gravity && !hydro
        # Work of a common acceleration against each reconstructed phase
        # velocity. Q' includes internal modes and the restriction at a wall.
        mass = op.metric.mass
        load = similar(mass)
        for i in eachindex(load)
            load[i] = mass[i] * model.gravity[isodd(i) ? 1 : 2]
        end
        mul!(rhs, op.lift', op.s.Q' * load, 1.0, 1.0)
    end
    # Apply the assembled load as is. A nonzero capillary resultant is a
    # force-discretization error, not an acceleration of the entire domain.
    acceleration = _aperture_inverse(work, op, rhs)
    return mul!(u, op.lift, acceleration, dt, 1.0)
end
