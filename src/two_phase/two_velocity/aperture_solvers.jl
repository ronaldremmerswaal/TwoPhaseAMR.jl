# Sparse accumulator for one column of the restricted transport system.
mutable struct _WetColumns
    matrix::SparseMatrixCSC{Float64, Int}
    mid_t::SparseMatrixCSC{Float64, Int}
    change_t::SparseMatrixCSC{Float64, Int}
    mid::SparseMatrixCSC{Float64, Int}
    change::SparseMatrixCSC{Float64, Int}
    skew::SparseMatrixCSC{Float64, Int}
    source::Vector{Float64}
    scratch::WetGeometry.SparseScratch
    cursors::Vector{Int}
    index::Vector{Int}
    touched::Vector{Int}
    stamp::Vector{Int}
    values::Vector{Float64}
end

_WetColumns() = _WetColumns(
    spzeros(0, 0), spzeros(0, 0), spzeros(0, 0),
    spzeros(0, 0), spzeros(0, 0), spzeros(0, 0), Float64[], WetGeometry.SparseScratch(),
    Int[], Int[], Int[], Int[], Float64[]
)

@inline function _wet_add_column!(w, j, A, col, scale)
    iszero(scale) && return
    for k in nzrange(A, col)
        row = rowvals(A)[k]
        if w.stamp[row] != j
            w.stamp[row] = j
            push!(w.touched, row)
            w.values[row] = 0.0
        end
        w.values[row] += scale * nonzeros(A)[k]
    end
    return
end

# Fuse the products of WetTransport.transport with midpoint elimination and
# restriction. Flux has no auxiliary T modes. The two skew terms are applied
# as column updates in the same fixed liquid/gas order as the inertia. With
# `midpoint`, every trace with inertia at both ends of the step is transported
# with the mean of its two values; only births and deaths use the terminal one,
# and parts of very different volume exchange momentum upwind.
function _wet_transport_matrix!(w, slots, old, new, flux, u, rhs, midpoint = false)
    p, q = old.metric, new.metric
    K, source, mid, change = WetTransport.transport_maps(old.s, new.s, p, q, flux, w; upwind = midpoint)
    w.mid_t = _cmdgfm_transpose!(w.mid_t, mid, w.cursors)
    w.change_t = _cmdgfm_transpose!(w.change_t, change, w.cursors)
    n = length(slots)
    index = fill!(resize!(w.index, length(u)), 0)
    fill!(resize!(w.stamp, length(u)), 0)
    resize!(w.values, length(u))
    for (i, j) in pairs(slots)
        index[j] = i
    end
    ptr = resize!(w.matrix.colptr, n + 1)
    rows, values = empty!(rowvals(w.matrix)), empty!(nonzeros(w.matrix))
    ptr[1] = 1
    for (i, j) in pairs(slots)
        empty!(w.touched)
        unchanged = _aperture_centred(p.M, q.M, j)
        centred = unchanged || (midpoint && p.M[j, j] > 0 && q.M[j, j] > 0)
        for k in nzrange(mid, j)
            r, x = rowvals(mid)[k], nonzeros(mid)[k]
            for l in nzrange(K, r)
                _wet_add_column!(w, j, w.mid_t, rowvals(K)[l], nonzeros(K)[l] * x)
            end
            _wet_add_column!(w, j, w.mid_t, r, -source[r] * x / 2)
            _wet_add_column!(w, j, w.change_t, r, -(p.mass[r] + q.mass[r]) * x / 4)
        end
        for k in nzrange(change, j)
            r, x = rowvals(change)[k], nonzeros(change)[k]
            _wet_add_column!(w, j, w.mid_t, r, (p.mass[r] + q.mass[r]) * x / 4)
        end
        if centred
            for row in w.touched
                w.values[row] *= 0.5
                rhs[row] -= w.values[row] * u[j]
            end
            if unchanged
                # M[:,j] == N[:,j], so their difference vanishes exactly.
                _wet_add_column!(w, j, q.M, j, 1.0)
            else
                for (A, scale) in ((p.M, -0.25), (q.M, 0.25)), k in nzrange(A, j)
                    rhs[rowvals(A)[k]] += scale * nonzeros(A)[k] * u[j]
                end
                _wet_add_column!(w, j, p.M, j, 0.25)
                _wet_add_column!(w, j, q.M, j, 0.75)
            end
        else
            _wet_add_column!(w, j, p.M, j, 0.5)
            _wet_add_column!(w, j, q.M, j, 0.5)
        end
        sort!(w.touched)
        for row in w.touched
            iszero(index[row]) && continue
            iszero(w.values[row]) && continue
            push!(rows, index[row]); push!(values, w.values[row])
        end
        ptr[i + 1] = length(rows) + 1
    end
    w.matrix = SparseMatrixCSC(n, n, ptr, rows, values)
    return w.matrix
end

# Each wet phase column has at most one trace in the face stress. Keep
# these maps separate from the native staggered metric's phase weights.
struct _WetStress
    liquid::Vector{Int}
    gas::Vector{Int}
    face::Vector{Int}
    weight::Vector{Float64}
    position::Vector{Int}
    touched::Vector{Int}
end

_WetStress() = _WetStress(Int[], Int[], Int[], Float64[], Int[], Int[])

# The wet carrier changes the columns of D, not the Schur algebra. Keep
# the native band LDLᵀ, symmetric band correction, tree V-cycle and PCG.
mutable struct _WetSolvers{M}
    pressure::MimeticProjectionWorkspace{Float64, M}
    columns::_WetColumns
    gmres::Union{Nothing, Krylov.GmresWorkspace}
    cg::Union{Nothing, Krylov.CgWorkspace}
    union_slots::Vector{Int}
    transport_band::Vector{Int}
    padded::Vector{Float64}
    momentum::Vector{Float64}
    rhs::Vector{Float64}
    residual::Vector{Float64}
    correction::Vector{Float64}
    stress::_WetStress
    block_diagonal::Vector{Float64}
    block_rhs::Vector{Float64}
    block_solution::Vector{Float64}
end

function _WetSolvers(solver)
    pressure = MimeticProjectionWorkspace(MimeticProjectionSolver(solver.interface; density = solver.density))
    return _WetSolvers(
        pressure, _WetColumns(), nothing, nothing, Int[], Int[], Float64[], Float64[],
        Float64[], Float64[], Float64[], _WetStress(), Float64[], Float64[], Float64[]
    )
end

# Assemble only the diagonal-inertia contribution to D M⁻¹ Dᵀ. All other
# columns, including the wider corrected carrier stencils, enter the band.
function _wet_pressure_setup!(solver, w, op, scratch = nothing)
    (; s, M, D, slots) = op
    w.topology = s.topology
    nc, n = size(D)
    nf = length(s.mesh.faces)
    rows = WetProjection.pressure_rows(s, 0; anchors = w.pressure_anchors)
    copyto!(resize!(w.pressure_indices, length(rows)), rows)
    resize!(w.anchor, nc)
    a = w.assembly
    band = empty!(a.band)
    mass = resize!(a.diagonal, n)
    beta = fill!(resize!(w.preconditioner_coefficient, nf), 0.0)
    # Use the *physical* face conductance for the V-cycle. The corrected
    # carrier's wider stencil belongs to the exact Schur product only.
    for (j, slot) in pairs(slots)
        m = mass[j] = M[j, j]
        m > 0 || error("nonpositive wet inertia on slot $slot")
        f = mod1(slot, nf)
        aperture = 0.0
        for k in nzrange(op.lift, j)
            i = rowvals(op.lift)[k]
            aperture += abs(s.D[s.topology.face_cells[1, f], i]) / s.topology.area[f]
        end
        beta[f] += aperture^2 * s.face_volume[f] / m
        if length(nzrange(M, j)) > 1 || length(nzrange(D, j)) != 2
            push!(band, j)
        end
    end
    a.band_matrix = WetGeometry.restrict(M, band)
    if !isempty(band)
        ld = _mimetic_ldlt!(w.band_ldlt, Symmetric(a.band_matrix))
        all(j -> ld.entries[ld.pointers[j]] > 0, eachindex(band)) || error("indefinite wet inertia")
    end
    resize!(w.band_scratch, length(band))
    resize!(w.band_solution, length(band))
    w.divergence_band = D[:, band]
    w.divergence_band_transpose = _cmdgfm_transpose!(
        w.divergence_band_transpose,
        w.divergence_band, w.transpose_cursors
    )
    # A bulk column has two entries. Assemble its rank-one term directly.
    L = w.diagonal_laplacian
    I, J, V = empty!(L.colptr), empty!(rowvals(L)), empty!(nonzeros(L))
    b = 1
    for j in 1:n
        if b <= length(band) && band[b] == j
            b += 1
            continue
        end
        for k in nzrange(D, j), l in nzrange(D, j)
            push!(I, rowvals(D)[k]); push!(J, rowvals(D)[l])
            push!(V, nonzeros(D)[k] * nonzeros(D)[l] / mass[j])
        end
    end
    w.diagonal_laplacian = WetGeometry.assemble_csc!(scratch, I, J, V, nc, nc)
    _mimetic_band_cell_saddle!(w)
    for vector in (
            w.reduced_rhs, w.reduced_solution, w.cg_residual, w.cg_direction,
            w.cg_preconditioned, w.cg_product, w.cg_schur, w.cg_scratch, w.cg_correction,
        )
        resize!(vector, length(rows))
    end
    for vector in (w.cell_scratch, w.cell_product, w.multiplier, w.cell_residual)
        resize!(vector, nc)
    end
    isempty(rows) || _mimetic_preconditioner!(solver, w)
    return w
end

_aperture_inverse(::Nothing, op, rhs) = _aperture_mass_solve(op.M, rhs)
_aperture_inverse(work::_WetSolvers, op, rhs) =
    _mimetic_metric_solve!(work.pressure.force_solution, work.pressure, rhs)

# Respect the requested volume defect, but keep the residual at the local
# flux rounding scale for the next WY sweep. Use the *remaining* velocity
# after projection: near hydrostatic rest even a small spurious motion matters.
function _wet_balanced(s, flux, v)
    scale = 64eps() * norm(v, Inf)
    for c in eachindex(flux)
        abs(flux[c]) <= s.topology.spacing[c] * scale || return false
    end
    return true
end

function _wet_project!(w, op, u, dt, tolerance, limit)
    (; s, D, lift, slots) = op
    v = resize!(w.velocity, length(slots))
    rhs = resize!(w.force_rhs, length(slots))
    delta = resize!(w.force_solution, length(slots))
    # With equal identified traces the predictor is already in range(lift).
    # Avoid an ill-conditioned round trip through M on a tiny aperture.
    nf = length(s.mesh.faces)
    if any(f -> u[f] != u[nf + f], op.shared)
        impulse = mul!(resize!(w.metric_predictor, length(u)), op.inertia, u)
        mul!(rhs, lift', impulse)
        _mimetic_metric_solve!(v, w, rhs)
    else
        for j in eachindex(slots)
            v[j] = u[slots[j]]
        end
    end
    p = fill!(w.multiplier, 0.0)
    flux = mul!(w.cell_residual, D, v)
    initial = norm(flux)
    iterations = 0
    rows = w.pressure_indices
    divergence = WetProjection.max_divergence(s, flux)
    # Refine in velocity rather than recovering from the accumulated pressure:
    # stationary force balances subtract nearly equal, large impulses.
    while !isempty(rows) && iterations < limit
        divergence * dt <= tolerance && _wet_balanced(s, flux, v) && break
        for (i, c) in pairs(rows)
            w.reduced_rhs[i] = -flux[c]
        end
        count = _mimetic_pressure_cg!(w, w.preconditioner, 8eps(), limit - iterations)
        iszero(count) && break
        iterations += count
        dp = fill!(w.cell_scratch, 0.0)
        for (i, c) in pairs(rows)
            dp[c] = w.reduced_solution[i]
            p[c] += dp[c]
        end
        mul!(rhs, D', dp)
        v .+= _mimetic_metric_solve!(delta, w, rhs)
        mul!(flux, D, v)
        previous = divergence
        divergence = WetProjection.max_divergence(s, flux)
        divergence < previous || break
    end
    divergence * dt <= tolerance || error("wet pressure failed after $iterations iterations: defect $(divergence * dt), tolerance $tolerance")
    lifted = mul!(resize!(w.predictor, size(lift, 1)), lift, v)
    return (;
        u = lifted, p, divergence, mixture_divergence = divergence,
        residual = norm(flux), initial, iterations,
    )
end

# Block Jacobi: exact restricted interface solve, scalar bulk. The transport
# block includes both dying and newly born slots; N alone is singular there.
struct _WetBlock{F}
    diagonal::Vector{Float64}
    band::Vector{Int}
    factor::F
    rhs::Vector{Float64}
    solution::Vector{Float64}
end

function _WetBlock(work, A, band, factor)
    d = resize!(work.block_diagonal, size(A, 1))
    for j in eachindex(d)
        d[j] = A[j, j]
    end
    d[band] .= 1.0
    return _WetBlock(
        d, band, factor, resize!(work.block_rhs, length(band)),
        resize!(work.block_solution, length(band))
    )
end

Base.size(B::_WetBlock) = (length(B.diagonal), length(B.diagonal))
Base.eltype(::_WetBlock) = Float64
function ldiv!(x, B::_WetBlock, b)
    for (i, j) in pairs(B.band)
        B.rhs[i] = b[j]
    end
    x .= b ./ B.diagonal
    isempty(B.band) && return x
    if B.factor isa _MimeticLDLT
        _mimetic_ldlt_solve!(B.solution, B.factor, B.rhs)
    else
        ldiv!(B.solution, B.factor, B.rhs)
    end
    for (i, j) in pairs(B.band)
        x[j] = B.solution[i]
    end
    return x
end

struct _WetViscous
    mass::SparseMatrixCSC{Float64, Int}
    stiffness::SparseMatrixCSC{Float64, Int}
    half::Float64
    trace::_WetStress
    work::_MimeticViscousWork{Float64}
end

Base.size(A::_WetViscous) = size(A.mass)
Base.size(A::_WetViscous, d::Integer) = size(A.mass, d)
Base.eltype(::_WetViscous) = Float64

# Add α (Rᵀ Kᵥ R + drag) x. Both phases see the same stress; the
# equal and opposite slip tractions use the frozen conductance.
function _wet_stress_add!(y, A, x, α)
    (; liquid, gas, weight) = A.trace
    (; face_sum, face_stress, drag) = A.work
    for f in eachindex(face_sum)
        l, g = liquid[f], gas[f]
        face_sum[f] = (l == 0 ? 0.0 : weight[l] * x[l]) +
            (g == 0 ? 0.0 : weight[g] * x[g])
    end
    mul!(face_stress, A.stiffness, face_sum)
    for f in eachindex(face_stress)
        l, g = liquid[f], gas[f]
        slip = iszero(drag[f]) ? 0.0 : drag[f] * (x[l] - x[g])
        l == 0 || (y[l] += α * (weight[l] * face_stress[f] + slip))
        g == 0 || (y[g] += α * (weight[g] * face_stress[f] - slip))
    end
    return y
end

function mul!(y, A::_WetViscous, x, α = 1.0, β = 0.0)
    mul!(y, A.mass, x, α, β)
    return _wet_stress_add!(y, A, x, α * A.half)
end

# Near a closing aperture the individual inertial impulses can dwarf
# both b and the stress. Accumulate b - M*x with a compensated dot product
# per row (Ogita, Rump & Oishi, Dot2). FMA recovers the product error and
# TwoSum the scatter error. The increment itself stays in working precision.
function _wet_viscous_residual!(r, A, x)
    M = A.mass
    low = A.work.product  # shared zero-on-entry/exit column scratch
    for j in eachindex(x), k in nzrange(M, j)
        i = rowvals(M)[k]
        a = -nonzeros(M)[k]
        p = a * x[j]
        s = r[i] + p
        z = s - r[i]
        low[i] += ((r[i] - (s - z)) + (p - z)) + fma(a, x[j], -p)
        r[i] = s
    end
    for i in eachindex(r)
        r[i] += low[i]
        low[i] = 0.0
    end
    return _wet_stress_add!(r, A, x, -A.half)
end

# Accumulate one column only for the band factor and componentwise error
# check. A row can occur more than once; consume and clear it on first use.
function _wet_viscous_column!(A, j)
    (; mass, stiffness, half, trace) = A
    (; liquid, gas, weight, face, touched) = trace
    column = A.work.product
    empty!(touched)
    for k in nzrange(mass, j)
        i = rowvals(mass)[k]
        push!(touched, i)
        column[i] = nonzeros(mass)[k]
    end
    f = face[j]
    iszero(f) && return touched
    for k in nzrange(stiffness, f)
        other = rowvals(stiffness)[k]
        value = half * weight[j] * nonzeros(stiffness)[k]
        for i in (liquid[other], gas[other])
            iszero(i) && continue
            push!(touched, i)
            column[i] += weight[i] * value
        end
    end
    w = half * A.work.drag[f]
    if !iszero(w)
        i = j == liquid[f] ? gas[f] : liquid[f]
        push!(touched, j, i)
        column[j] += w
        column[i] -= w
    end
    return touched
end

function _wet_viscous_block!(work, A)
    v = A.work
    (; face, weight, position) = A.trace
    (; band, diagonal) = work.pressure.assembly
    n, nb = length(diagonal), length(band)
    fill!(resize!(position, n), 0)
    for (b, j) in pairs(band)
        position[j] = b
    end
    d = resize!(work.block_diagonal, n)
    for j in eachindex(d)
        f = face[j]
        d[j] = if position[j] > 0
            1.0
        elseif iszero(f)
            diagonal[j]
        else
            diagonal[j] + A.half * (weight[j]^2 * A.stiffness[f, f] + v.drag[f])
        end
    end
    if nb > 0
        I, J, V = empty!(v.band_rows), empty!(v.band_columns), empty!(v.band_values)
        for (b, j) in pairs(band)
            for i in _wet_viscous_column!(A, j)
                value = v.product[i]
                v.product[i] = 0.0
                row = position[i]
                0 < row <= b && !iszero(value) || continue
                push!(I, row); push!(J, b); push!(V, value)
            end
        end
        block = WetGeometry.assemble_csc!(work.columns.scratch, I, J, V, nb, nb)
        _mimetic_ldlt!(v.band_ldlt, Symmetric(block))
    end
    return _WetBlock(
        d, band, v.band_ldlt, resize!(work.block_rhs, nb),
        resize!(work.block_solution, nb)
    )
end

function _wet_krylov!(work, A, rhs, B, symmetric, limit, negligible = nothing)
    n = length(rhs)
    k = symmetric ? work.cg : work.gmres
    if isnothing(k) || isnothing(_resize_krylov_workspace!(k, n))
        if symmetric
            k = work.cg = Krylov.CgWorkspace(A, rhs)
        else
            k = work.gmres = Krylov.GmresWorkspace(A, rhs; memory = 24)
        end
    end
    return _wet_iterations!(work, k, A, rhs, B, limit, negligible)
end

# At a sliver the inverse band can amplify the rounding error in b - A*x
# above the velocity tolerance, even for an exact band solve. Test the
# componentwise backward error without forming abs.(A) or dividing by zero.
# Momenta below `negligible` need no relative accuracy.
function _wet_backward_ok!(scale, A::SparseMatrixCSC, x, b, r, negligible)
    isnothing(negligible) ? (@. scale = abs(b)) : (@. scale = max(abs(b), negligible))
    for j in eachindex(x), k in nzrange(A, j)
        scale[rowvals(A)[k]] += abs(nonzeros(A)[k]) * abs(x[j])
    end
    return _wet_backward_ok(scale, r)
end

function _wet_backward_ok!(scale, A::_WetViscous, x, b, r, _)
    # Combine overlapping mass, stress and drag entries *before* taking
    # absolute values. A global bound could hide a small phase's defect.
    @. scale = abs(b)
    column = A.work.product
    for j in eachindex(x)
        for i in _wet_viscous_column!(A, j)
            scale[i] += abs(column[i]) * abs(x[j])
            column[i] = 0.0
        end
    end
    return _wet_backward_ok(scale, r)
end

function _wet_backward_ok(scale, r)
    for i in eachindex(r)
        isfinite(scale[i]) && abs(r[i]) <= 64eps() * scale[i] || return false
    end
    return true
end

function _wet_iterations!(work, k, A, rhs, B, limit, negligible)
    n = length(rhs)
    r = copyto!(resize!(work.residual, n), rhs)
    x = fill!(resize!(work.correction, n), 0.0)
    iterations = 0
    iszero(rhs) && return x, iterations
    initial = norm(ldiv!(k.x, B, rhs), Inf)
    # A very stiff interface block can hide a momentum residual in B⁻¹r.
    # Enforce the diffusion solver's true-residual tolerance here, while
    # refinement is still possible, as well as checking the light phase.
    target = A isa _WetViscous ? sqrt(eps()) * norm(rhs, Inf) : Inf
    defect = initial
    previous = Inf
    compensated = false
    while iterations < limit
        # Refine the measured residual instead of driving a Krylov
        # recurrence below its own attainable accuracy.
        options = (; M = B, ldiv = true, atol = 0.0, rtol = sqrt(eps()), itmax = limit - iterations)
        if k isa Krylov.CgWorkspace
            Krylov.cg!(k, A, r; options...)
        else
            Krylov.gmres!(k, A, r; options..., restart = true)
        end
        iterations += k.stats.niter
        x .+= k.x
        copyto!(r, rhs)
        if A isa _WetViscous && compensated
            _wet_viscous_residual!(r, A, x)
        else
            mul!(r, A, x, -1.0, 1.0)
        end
        # Keep ordinary refinement until the measured momentum defect
        # stalls above target. Then improve only the residual arithmetic,
        # not the PCG product, preconditioner or stopping criteria.
        momentum = A isa _WetViscous ? norm(r, Inf) : 0.0
        if A isa _WetViscous && !compensated && momentum > target && momentum >= previous
            compensated = true
            _wet_viscous_residual!(copyto!(r, rhs), A, x)
            momentum = norm(r, Inf)
        end
        previous = momentum
        # Check the recomputed residual in velocity units: a raw momentum
        # norm can hide a large error in a light or vanishing phase.
        defect = norm(ldiv!(k.x, B, r), Inf)
        if momentum <= target
            isfinite(initial) && defect <= 64eps() * initial && return x, iterations
            _wet_backward_ok!(k.x, A, x, rhs, r, negligible) && return x, iterations
        end
        iszero(k.stats.niter) && break
    end
    error(
        "wet $(typeof(k)) failed after $iterations iterations " *
            "(scaled residual $(defect / initial), raw residual $(norm(r, Inf)), target $target)"
    )
end
