# Viscous stress of the two phase velocities with the fitted interface layers.
#
# With U = Q u the cell velocities of the phases, j_k = t . (U_g - U_l) the jump at
# segment k and J_k the jump of the layer of segment k for unit traction,
#
#   u' K u = sum_k (len_k / J_k) j_k^2                            interface traction
#          + sum_S w C_S (t . (U_j - U_i))^2                      layer stress through wet segments
#          + sum_S w B_S (t . (U_j - U_i) - dX_S j_k / J_k)^2     thin parts follow the profile
#          + sum_r W_r (e_r R u - sum_k w_rk g_rk j_k / J_k)^2    stress rows of the mesh on the rest
#
# C_S is the momentum flux of the layer through the wet segment S per unit
# difference dX_S of its cell velocities, e_r a strain row of the mesh, R the
# mass-weighted mixture and g_rk the strain that row r sees in the unit layer. The
# fitted thicknesses only change positive coefficients: K is symmetric positive
# semidefinite and conserves momentum for any fit. The stresses of a straight
# Rayleigh layer are exact in every cell and phase, at any slope and thickness.
# Without confidence in the fit the profile is linear: series resistances between
# the phase means, the two-fluid scheme of a resolved layer.

"Mean thickness over a step: gives the exact mean traction of a Rayleigh layer that starts at `D`."
@inline _layer_mid(D, nu, dt) = (D + sqrt(D^2 + 4nu * dt)) / 2

"Average of exp(-x^2) over [a, b]."
@inline function _gauss_mean(a, b)
    d = b - a
    abs(d) < 1.0e-3 || return (_erf(b) - _erf(a)) / (2_INV_SQRT_PI * d)
    m = (a + b) / 2
    return exp(-m^2) * (1 + d^2 / 24 * (4m^2 - 2))
end

"Velocity of the layer with unit traction, relative to the interface, averaged over a wet segment of phase `p`."
@inline _unit_layer(D, mu, p, za, zb) =
    (p == 1 ? -1.0 : 1.0) * sqrt(pi) / 2 * D[p] / mu[p] * _erf_mean(za / D[p], zb / D[p])

"Tangential part of the cell velocity `Q u` of the unit layer of `fit` in cell `c`, phase `p`."
function _unit_layer_cell(s, Qt, fit, D, mu, c, p)
    n = length(s.mesh.faces)
    tangent = layer_tangent(fit)
    x = 0.0
    for e in 1:2, k in nzrange(Qt, _aperture_row(c, p, e))
        i = rowvals(Qt)[k]
        x += tangent[e] * nonzeros(Qt)[k] * tangent[s.mesh.faces[mod1(i, n)].axis] *
            _unit_layer(D, mu, p, layer_range(s, fit, i)...)
    end
    return x
end

"""
One profile of a segment: thicknesses `D` and its `share` per unit traction jump,
`share / J`. A fit has two, the fitted layer with its confidence and a linear
profile for the remainder.
"""
struct _LayerShare
    fit::Int
    D::NTuple{2, Float64}
    scale::Float64
end

function _layer_shares!(shares, s, Qt, fits, mu, nu, dt)
    empty!(shares)
    for (k, fit) in pairs(fits)
        far = 1.0e4 * maximum(c -> s.topology.spacing[c], fit.cells)
        thin = ntuple(p -> _layer_mid(fit.thickness[p], nu[p], dt), 2)
        for (D, share) in ((thin, fit.confidence), ((far, far), 1 - fit.confidence))
            share > 0 || continue
            J = _unit_layer_cell(s, Qt, fit, D, mu, fit.cells[2], 2) -
                _unit_layer_cell(s, Qt, fit, D, mu, fit.cells[1], 1)
            J > 0 && push!(shares, _LayerShare(k, D, share / J))
        end
    end
    return shares
end

# The stress must reach the bulk of the phase where it acts. The faces of a thin
# part share its momentum in proportion to their apertures, however small these
# are, so its velocity is replaced by the one of the thick neighbour of the same
# phase, gradually below half a cell.
function _layer_support(s)
    n, nc = length(s.mesh.faces), size(s.V, 1)
    partner, best = zeros(Int, nc, 2), copy(s.V)
    for p in 1:2, f in 1:n
        a = s.apertures[f + (p - 1) * n]
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        for (c, other) in ((i, j), (j, i))
            a * s.V[other, p] > best[c, p] || continue
            partner[c, p], best[c, p] = other, a * s.V[other, p]
        end
    end
    I, J, V = collect(1:4nc), collect(1:4nc), ones(4nc)
    for p in 1:2, c in 1:nc
        x = 2s.V[c, p] / s.topology.spacing[c]^2
        0 < x < 1 && partner[c, p] > 0 || continue
        own = x^2 * (3 - 2x)
        for d in 1:2
            q = _aperture_row(c, p, d)
            V[q] = own
            push!(I, _aperture_row(partner[c, p], p, d)); push!(J, q); push!(V, 1 - own)
        end
    end
    return sparse(I, J, V, 4nc, 4nc)
end

# Mixture trace of the stress rows. Next to the interface the momentum of the
# scheme sits in the cells (the inertia is not diagonal there), so a uniform force
# accelerates uniformly only if the trace averages cell velocities.
function _layer_mixture(s, Qt)
    n, nc = length(s.mesh.faces), size(s.V, 1)
    near = falses(nc)
    for c in 1:nc
        near[c] = s.V[c, 1] > 0 && s.V[c, 2] > 0
    end
    for f in 1:n
        s.apertures[f] > 0 && s.apertures[n + f] > 0 || continue
        near[s.topology.face_cells[1, f]] = near[s.topology.face_cells[2, f]] = true
    end
    I, J, V = Int[], Int[], Float64[]
    for f in 1:n
        axis = s.mesh.faces[f].axis
        start, total = length(V), 0.0
        for e in 1:2, p in 1:2
            c = s.topology.face_cells[e, f]
            m = s.density[p] * s.V[c, p]
            m > 0 || continue
            if near[c]
                row = nzrange(Qt, _aperture_row(c, p, axis))
                isempty(row) && continue
                for k in row
                    push!(I, f); push!(J, rowvals(Qt)[k]); push!(V, m * nonzeros(Qt)[k])
                end
            else
                slot = f + (p - 1) * n
                s.apertures[slot] > 0 || continue
                push!(I, f); push!(J, slot); push!(V, m)
            end
            total += m
        end
        for k in (start + 1):length(V)
            V[k] /= total
        end
    end
    return sparse(I, J, V, n, 2n)
end

"Matrix of the viscous dissipation on the independent wet slots of `op`."
function _layer_viscous_matrix(op, model, diffusion, layer, u, dt; tie = false, rest = true)
    s = op.s
    n = length(s.mesh.faces)
    mu, rho = model.dynamic_viscosity, model.density
    nu = mu ./ rho
    shear_layers!(layer, s, model.interface, u, rho, mu)
    Qt = layer.gather * _layer_support(s)
    fits = layer.fits
    shares = _layer_shares!(_LayerShare[], s, Qt, fits, mu, nu, dt)
    of = [Int[] for _ in fits]
    for (m, share) in pairs(shares)
        push!(of[share.fit], m)
    end
    I, J, V, W = Int[], Int[], Float64[], Float64[]
    function tangential!(row, tangent, c, p, x)
        for e in 1:2, k in nzrange(Qt, _aperture_row(c, p, e))
            push!(I, row); push!(J, rowvals(Qt)[k]); push!(V, x * tangent[e] * nonzeros(Qt)[k])
        end
        return
    end
    function jump!(row, fit, x)
        tangential!(row, layer_tangent(fit), fit.cells[2], 2, x)
        return tangential!(row, layer_tangent(fit), fit.cells[1], 1, -x)
    end
    # The first rows are the jumps j_k.
    for (k, fit) in pairs(fits)
        push!(W, fit.length * sum(m -> shares[m].scale, of[k]; init = 0.0))
        jump!(k, fit, 1.0)
    end
    for t in layer.traces
        fit = fits[t.fit]
        f, p = mod1(t.slot, n), cld(t.slot, n)
        i, j = s.topology.face_cells[1, f], s.topology.face_cells[2, f]
        a, b = s.V[i, p], s.V[j, p]
        a > 0 && b > 0 || continue
        across = fit.normal[s.mesh.faces[f].axis]
        wet = s.apertures[t.slot] * s.topology.area[f]
        stress = slope = total = 0.0
        for m in of[t.fit]
            share = shares[m]
            flux = wet * across * _gauss_mean(t.za / share.D[p], t.zb / share.D[p])
            difference = _unit_layer_cell(s, Qt, fit, share.D, mu, j, p) -
                _unit_layer_cell(s, Qt, fit, share.D, mu, i, p)
            C = flux / difference
            weight = share.scale
            total += weight
            slope += weight * difference
            0 < C < Inf && (stress += weight * min(C, 4mu[p] * s.apertures[t.slot]))
        end
        total > 0 || continue
        if stress > 0
            push!(W, t.weight * stress / total)
            tangential!(length(W), layer_tangent(fit), j, p, 1.0)
            tangential!(length(W), layer_tangent(fit), i, p, -1.0)
        end
        # Nothing holds a part much thinner than its neighbour but the profile.
        ratio = (a + b)^2 / (4a * b)
        if tie && ratio > 1 + 1.0e-9
            push!(W, t.weight * mu[p] * wet * abs(across) * 2s.topology.area[f] / (a + b) * (min(ratio, 1.0e3)^2 - 1))
            tangential!(length(W), layer_tangent(fit), j, p, 1.0)
            tangential!(length(W), layer_tangent(fit), i, p, -1.0)
            jump!(length(W), fit, -slope)
        end
    end
    A = sparse(I, J, V, length(W), 2n)
    K = A' * Diagonal(W) * A
    if rest
        E = diffusion.strain * _layer_mixture(s, Qt)
        if !isempty(fits)
            G = _layer_row_strain(s, layer, diffusion, E, shares, of, mu)
            E -= G * A[1:length(fits), :]
        end
        K += E' * Diagonal(diffusion.stress_weights) * E
    end
    K = op.lift' * K * op.lift
    return (K + K') / 2
end

# Strain of the layers in the stress rows, per unit jump, weighted along the
# segment like the traces of the faces and faded with the distance.
function _layer_row_strain(s, layer, diffusion, E, shares, of, mu)
    mesh = s.mesh
    n, nc = length(mesh.faces), size(s.V, 1)
    Et, St = copy(transpose(E)), diffusion.strain_transpose
    h = minimum(s.topology.spacing)
    counts = ntuple(d -> round(Int, mesh.extent[d] / h), 2)
    key(x) = ntuple(d -> mod(floor(Int, (x[d] - mesh.origin[d]) / h), counts[d]), 2)
    buckets = Dict{NTuple{2, Int}, Vector{Int}}()
    for (k, fit) in pairs(layer.fits)
        isempty(of[k]) || push!(get!(() -> Int[], buckets, key(fit.point)), k)
    end
    function location(q)
        if q <= 2nc
            ref = _layer_cell_ref(mesh, cld(q, 2))
            return cellcenter(mesh, ref.block, ref.i, ref.j)
        end
        faces = rowvals(St)[nzrange(St, q)]
        o = mesh.faces[first(faces)].center
        x = y = 0.0
        for f in faces
            d = _layer_offset(mesh, mesh.faces[f].center, o)
            x += d[1]; y += d[2]
        end
        return o[1] + x / length(faces), o[2] + y / length(faces)
    end
    I, J, V = Int[], Int[], Float64[]
    found, weight, reach = Int[], Float64[], Float64[]
    for q in axes(St, 2)
        isempty(nzrange(St, q)) && continue
        x = location(q)
        b = key(x)
        empty!(found); empty!(weight); empty!(reach)
        for di in -4:4, dj in -4:4
            for k in get(buckets, (mod(b[1] + di, counts[1]), mod(b[2] + dj, counts[2])), ())
                fit = layer.fits[k]
                d, t = _layer_offset(mesh, x, fit.point), layer_tangent(fit)
                r = _layer_reach(abs(fit.normal[1] * d[1] + fit.normal[2] * d[2]) / h)
                w = fit.length * _layer_window((t[1] * d[1] + t[2] * d[2]) / h) * r^2
                w > 1.0e-14h || continue
                push!(found, k); push!(weight, w); push!(reach, r)
            end
        end
        total = sum(weight; init = 0.0)
        for (m, k) in pairs(found)
            fit = layer.fits[k]
            t = layer_tangent(fit)
            g = 0.0
            for r in nzrange(Et, q)
                i = rowvals(Et)[r]
                range = layer_range(s, fit, i)
                x = sum(m -> shares[m].scale * _unit_layer(shares[m].D, mu, cld(i, n), range...), of[k])
                g += nonzeros(Et)[r] * t[mesh.faces[mod1(i, n)].axis] * x
            end
            iszero(g) && continue
            push!(I, q); push!(J, k); push!(V, weight[m] / total * reach[m] * g)
        end
    end
    return sparse(I, J, V, size(E, 1), length(layer.fits))
end

function _shear_layer_viscous_step!(u, op, model, phase, dt, layer, work, limit)
    diffusion = _update_dynamic_viscosity!(phase.diffusion, model.interface, model.dynamic_viscosity)
    stats = phase.diffusion_solver.stats
    K = _layer_viscous_matrix(op, model, diffusion, layer, u, dt)
    # Two-stage SDIRK, second order and L-stable: thin parts relax to their
    # neighbours in much less than a step and must not ring.
    g = 1 - 1 / sqrt(2)
    A = Symmetric(op.M + (g * dt) * K)
    factor = cholesky(A)
    x = u[op.slots]
    stress = K * x
    first_stage = x - factor \ (g * dt * stress)
    rhs = -g * dt * stress - (1 - g) * dt * (K * first_stage)
    delta = factor \ rhs
    stats.method = :cholesky
    stats.preconditioner = :none
    stats.cycles = 1
    stats.initial_l2 = norm(rhs)
    stats.initial_linf = stats.residual_scale = norm(rhs, Inf)
    residual = mul!(rhs, A, delta, -1.0, 1.0)
    stats.final_l2 = norm(residual)
    stats.final_linf = norm(residual, Inf)
    stats.target_linf = sqrt(eps()) * stats.residual_scale
    stats.converged = stats.final_linf <= stats.target_linf
    stats.converged || error(_solver_failure_message("shear layer diffusion", stats, sqrt(eps())))
    x .+= delta
    return mul!(u, op.lift, x)
end
