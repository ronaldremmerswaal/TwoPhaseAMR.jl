# The only model-specific data are the fields transported together and their
# weights in the liquid/gas mass sum. Keep the existing schedules, packed
# endpoint fractions and intrinsic velocity storage of each component.
_symmetric_storage(c::MomentumComponentWorkspace) =
    (c.advection, c.old_fraction, c.new_fraction, c.values)
_symmetric_storage(c::PhaseFaceScalar) =
    (c.workspace, c.scratch.liquid_fraction, c.scratch.predicted_liquid, c.scratch.values)

_symmetric_carriers(c::MomentumComponentWorkspace, density) = ((c.value, density),)
_symmetric_carriers(c::PhaseFaceScalar, density) = (
    (c.liquid, (density[1], zero(density[2]))),
    (c.gas, (zero(density[1]), density[2])),
)

# Closed volumes have a *unit* placeholder in the geometry schedule for
# explicit divisions. Here a solid owns neither inertia nor an unknown.
@inline _symmetric_volume(a, ::Nothing, i) = _phase_dual_volume(a.schedule, i)
@inline function _symmetric_volume(a::StaggeredAdvectionWorkspace{Axis}, geometry::GeometryField, i) where {Axis}
    volumes = geometry.dual_volumes[Axis]
    return i <= length(volumes) ? volumes[i] : geometry.boundary_dual_volumes[Axis][i - length(volumes)]
end

@inline _symmetric_density(c, rho) = rho[1] * c + rho[2] * (one(c) - c)
@inline _symmetric_midpoint(c0, c1) = c0 == c1 && (iszero(c0) || isone(c0))

function _symmetric_fractions!(values, component, field)
    _phase_face_average!(component.fraction, field.conditional_fraction, field.geometry)
    _pack_phase_faces!(values, component.fraction)
    @inbounds for i in eachindex(values)
        values[i] = clamp(values[i], zero(eltype(values)), one(eltype(values)))
    end
    return values
end

function _capture_symmetric_momentum!(momentum, source, density)
    _capture_symmetric_component!(momentum.x, momentum.interface, source, density)
    _capture_symmetric_component!(momentum.y, momentum.interface, source, density)
    return nothing
end

function _capture_symmetric_component!(component, interface, source, density)
    a, old, _, _ = _symmetric_storage(component)
    _symmetric_fractions!(old, component, interface)
    for (p, (field, rho)) in pairs(_symmetric_carriers(component, density))
        copyto!(field, source isa FaceVelocity ? source : source[p])
        # Validate before advancing WY. There is deliberately no extension
        # of missing old velocities, including on newly born rows.
        offset = 0
        for values in (field.interior, field.boundary)
            for i in eachindex(values)
                if !isfinite(values[i]) && _symmetric_density(old[offset + i], rho) > 0 &&
                        _symmetric_volume(a, interface.geometry, offset + i) > 0
                    throw(ArgumentError("non-finite active phase velocity in momentum transport"))
                end
            end
            offset += length(values)
        end
    end
    return nothing
end

function _symmetric_scratch!(work::WYAdvectionWorkspace{T}, n) where {T}
    s = work.symmetric_momentum
    if isnothing(s)
        s = work.symmetric_momentum = _SymmetricMomentumScratch{T}(
            ntuple(_ -> Vector{T}(undef, n), 6)..., T[], Vector{Int}(undef, n),
            Int[], Int[], Int[], T[], nothing,
        )
    elseif length(s.inertia) != n
        for v in (s.inertia, s.scale, s.rhs, s.solution, s.residual, s.trace, s.level)
            resize!(v, n)
        end
        isnothing(s.krylov) || (s.krylov = _resize_krylov_workspace!(s.krylov, n))
    end
    empty!(s.transit)
    return s
end

struct _SymmetricMomentumOperator{T, W}
    scratch::_SymmetricMomentumScratch{T}
    advection::W
end
Base.size(A::_SymmetricMomentumOperator) = (length(A.scratch.rhs), length(A.scratch.rhs))
Base.size(A::_SymmetricMomentumOperator, d::Integer) = size(A)[d]
Base.eltype(::_SymmetricMomentumOperator{T}) where {T} = T

@inline function _symmetric_incidence(s, a, k)
    edge = a.dual_faces[k]
    face = a.schedule.faces[edge]
    neighbour = a.dual_signs[k] > 0 ? face.plus : face.minus
    J = a.dual_signs[k] * a.dual_flux[edge]
    return neighbour, max(abs(J), s.dissipation[edge]), (s.dissipation[edge] - J) / 2
end

# A split corner transfer can enter and leave an empty slot in one step.
# Retaining an independent massless multiplier would constrain its neighbours
# even as the through-flux tends to zero. Extend traces instead, then test the
# same flux balance by the transpose. Only rows with *both* masses exactly
# zero are condensed. Breadth-first layers give a local, constant-preserving
# map P also on chains/cycles. A disconnected empty component has no test row.
function _symmetric_transit!(s, a)
    @inbounds for i in eachindex(s.level)
        s.level[i] == -1 || continue
        for k in a.dual_offsets[i]:(a.dual_offsets[i + 1] - 1)
            j, w, _ = _symmetric_incidence(s, a, k)
            if iszero(s.level[j]) && !iszero(w)
                s.level[i] = 1
                push!(s.transit, i)
                break
            end
        end
    end
    # Cache only links to the preceding layer. Every Krylov product applies
    # both P and P' with these same normalized weights.
    offsets = empty!(s.parent_offsets)
    parents = empty!(s.parents)
    weights = empty!(s.parent_weights)
    push!(offsets, 1)
    head = 1
    @inbounds while head <= length(s.transit)
        i = s.transit[head]
        # A massless CTU row satisfies I*y = sum(I_j*y_j). Weighting by
        # absolute flux here would mix DOWNSTREAM velocities into the trace
        # and make a corner transfer discontinuous at exactly zero mass.
        weight = zero(eltype(s.scale))
        links = a.dual_offsets[i]:(a.dual_offsets[i + 1] - 1)
        for k in links
            j, w, incoming = _symmetric_incidence(s, a, k)
            iszero(w) && continue
            if s.level[j] == -1
                s.level[j] = s.level[i] + 1
                push!(s.transit, j)
            elseif s.level[j] == s.level[i] - 1 && incoming > 0
                push!(parents, j)
                push!(weights, incoming)
                weight += incoming
            end
        end
        # A residual flux (e.g. after snapping) may have no donor in the
        # preceding layer. Extend from its connected traces for the work test.
        if iszero(weight)
            for k in links
                j, w, _ = _symmetric_incidence(s, a, k)
                s.level[j] == s.level[i] - 1 && !iszero(w) || continue
                push!(parents, j)
                push!(weights, w)
                weight += w
            end
        end
        for k in offsets[head]:length(weights)
            weights[k] /= weight
        end
        push!(offsets, length(weights) + 1)
        head += 1
    end
    return s
end

function _symmetric_extend!(trace, s)
    @inbounds for (row, i) in pairs(s.transit)
        # Interpolate differences so P reproduces constants bit for bit.
        first = s.parent_offsets[row]
        anchor = trace[s.parents[first]]
        value = zero(eltype(trace))
        for k in (first + 1):(s.parent_offsets[row + 1] - 1)
            value += s.parent_weights[k] * (trace[s.parents[k]] - anchor)
        end
        trace[i] = anchor + value
    end
    return trace
end

function _symmetric_fluctuation!(y, trace, s, a)
    # Subtract each endpoint's mass balance times its trace from the shared
    # impulse J*(y_i+y_j)/2 + D*(y_i-y_j)/2. CTU dissipates D*(y_i-y_j)^2/2.
    @inbounds for (k, face) in pairs(a.schedule.faces)
        i, j = face.minus, face.plus
        J, D = a.dual_flux[k], s.dissipation[k]
        jump = trace[j] - trace[i]
        y[i] += (J - D) * jump / 2
        y[j] += (J + D) * jump / 2
    end
    # P' in reverse topological order, before row scaling.
    @inbounds for row in length(s.transit):-1:1
        value = y[s.transit[row]]
        for k in s.parent_offsets[row]:(s.parent_offsets[row + 1] - 1)
            y[s.parents[k]] += s.parent_weights[k] * value
        end
    end
    return y
end

function mul!(y, A::_SymmetricMomentumOperator, x)
    s, a = A.scratch, A.advection
    trace = isempty(s.transit) ? x : _symmetric_extend!(copyto!(s.trace, x), s)
    @inbounds for i in eachindex(y)
        y[i] = s.inertia[i] * trace[i]
    end
    _symmetric_fluctuation!(y, trace, s, a)
    @inbounds for i in eachindex(y)
        y[i] = iszero(s.level[i]) ? y[i] / s.scale[i] : x[i]
    end
    return y
end

@inline function _symmetric_phase_flux(face, schedule, work, new, liquid, density)
    iszero(density) && return zero(density), zero(density)
    flux = liquid ? work.liquid_flux : work.gas_flux
    J, D = _phase_dual_flux_moments(face, schedule, flux, work.mesh)
    c = min(_phase_fraction(new, face.minus, liquid), _phase_fraction(new, face.plus, liquid))
    return density * J, c < work.ctu_threshold ? density * D : zero(D)
end

# J already contains dt. The two WY sweeps leave disjoint axes of these
# arrays populated; assemble each dual edge ONCE from the completed step.
function _symmetric_system!(A::_SymmetricMomentumOperator{T}, work, rho, old, new, u) where {T}
    s, a = A.scratch, A.advection
    resize!(s.dissipation, length(a.schedule.faces))
    @inbounds for (k, face) in pairs(a.schedule.faces)
        jl, dl = _symmetric_phase_flux(face, a.schedule, work, new, true, rho[1])
        jg, dg = _symmetric_phase_flux(face, a.schedule, work, new, false, rho[2])
        a.dual_flux[k] = jl + jg
        s.dissipation[k] = dl + dg
    end
    # Solve for a trace increment. At birth, where no old velocity exists,
    # use a common translating frame. Its origin cancels from the equation.
    reference = zero(T)
    have_reference = false
    has_transit = false
    @inbounds for i in eachindex(old)
        volume = _symmetric_volume(a, work.interface.geometry, i)
        m0 = volume * _symmetric_density(old[i], rho)
        m1 = volume * _symmetric_density(new[i], rho)
        net = diagonal = zero(T)
        connected = false
        for k in a.dual_offsets[i]:(a.dual_offsets[i + 1] - 1)
            edge = a.dual_faces[k]
            flux = a.dual_signs[k] * a.dual_flux[edge]
            D = s.dissipation[edge]
            net += flux
            diagonal += D - flux
            connected |= !iszero(flux) | !iszero(D)
        end
        if iszero(m0) && iszero(m1)
            s.inertia[i] = zero(T)
            s.level[i] = connected ? -1 : -2
            has_transit |= connected
            continue
        end
        # S measures WY dilation, snaps and roundoff in the actual endpoint
        # masses. Gains carry the frozen old velocity when it exists; losses
        # and births carry the trace. Sum (D - outward J)/2 edge by edge:
        # on a CTU birth the diagonal is the inflow, not half the net gain.
        source = (m1 - m0) + net
        gain = m0 > 0 ? max(source, zero(T)) : zero(T)
        b = m0 + (_symmetric_midpoint(old[i], new[i]) ? m1 : zero(T)) + gain
        scale = abs(b + diagonal / 2)
        iszero(scale) && error("positive staggered phase mass born without a mass flux")
        s.inertia[i] = b
        s.level[i] = 0
        s.scale[i] = scale
        if m0 > 0 && !have_reference
            reference = u[i]
            have_reference = true
        end
    end
    has_transit && _symmetric_transit!(s, a)
    # A y = b u with A = b + F. Write y = r + x, where b r = b u.
    # Form -F r directly, not by subtracting two almost equal momenta.
    # This gives an exactly zero RHS both for free streams and at rest.
    @inbounds for i in eachindex(u)
        s.trace[i] = iszero(s.inertia[i]) ? reference : u[i]
    end
    _symmetric_extend!(s.trace, s)
    _symmetric_fluctuation!(fill!(s.rhs, zero(T)), s.trace, s, a)
    @inbounds for i in eachindex(u)
        s.rhs[i] = iszero(s.level[i]) ? -s.rhs[i] / s.scale[i] : zero(T)
    end
    return reference
end

function _solve_symmetric_momentum!(A::_SymmetricMomentumOperator{T}) where {T}
    s = A.scratch
    x = fill!(s.solution, zero(T))
    initial = norm(s.rhs, Inf)
    iszero(initial) && return x
    k = s.krylov
    if isnothing(k)
        k = s.krylov = Krylov.GmresWorkspace(A, s.rhs; memory = 24)
    end
    # Refine the measured residual in velocity units: a raw momentum norm
    # would permit errors on a light phase or a newly born sliver.
    r = copyto!(s.residual, s.rhs)
    iterations = 0
    while iterations < 256
        Krylov.gmres!(k, A, r; restart = true, atol = zero(T), rtol = sqrt(eps(T)), itmax = 256 - iterations)
        iterations += k.stats.niter
        x .+= k.x
        mul!(r, A, x)
        r .= s.rhs .- r
        norm(r, Inf) <= 32eps(T) * initial && return x
        iszero(k.stats.niter) && break
    end
    error("SymmetryPreserving momentum solve failed after $iterations iterations (scaled residual $(norm(r, Inf)), initial $initial)")
end

function _symmetric_component!(a, work, rho, old, new, values, field)
    s = _symmetric_scratch!(work, length(old))
    A = _SymmetricMomentumOperator(s, a)
    u = _pack_phase_faces!(values, field)
    reference = _symmetric_system!(A, work, rho, old, new, u)
    delta = _solve_symmetric_momentum!(A)
    @inbounds for i in eachindex(u)
        iszero(s.level[i]) || continue
        base = iszero(s.inertia[i]) ? reference : u[i]
        s.trace[i] = base + delta[i]
        u[i] = _symmetric_midpoint(old[i], new[i]) ? base + 2delta[i] : s.trace[i]
    end
    if !isempty(s.transit)
        _symmetric_extend!(s.trace, s)
        @inbounds for i in s.transit
            u[i] = s.trace[i]
        end
    end
    _unpack_phase_faces!(field, u)
    return nothing
end

function _advance_symmetric_momentum!(momentum, work, density)
    _advance_symmetric_component!(momentum.x, work, density)
    _advance_symmetric_component!(momentum.y, work, density)
    return momentum
end

function _advance_symmetric_component!(component, work, density)
    a, old, new, values = _symmetric_storage(component)
    _symmetric_fractions!(new, component, work.interface)
    for (field, rho) in _symmetric_carriers(component, density)
        _symmetric_component!(a, work, rho, old, new, values, field)
    end
    return nothing
end
