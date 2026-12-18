# Cartesian shear on a channel grid. Assemble weighted strain rows directly
# on active slots, so the trial and test traces (including copies of a shared
# normal) are identical. The pressure carrier is not a stress trace.
function _layer_stiffness(op, model, diffusion, work)
    (; s, lift) = op
    grid = _layer_grid!(work, s)
    (; x, y, axis, lower) = grid
    nx, ny = size(x)
    nf, n = length(s.mesh.faces), length(op.slots)
    μ, ρ = model.dynamic_viscosity, model.density
    all(iszero, μ) && return spzeros(n, n)
    col = zeros(Int, 2nf)
    for j in axes(lift, 2), k in nzrange(lift, j)
        col[rowvals(lift)[k]] = j
    end
    Qt = copy(transpose(s.Q))
    rows, cols, vals = Int[], Int[], Float64[]
    weights = Float64[]
    for v in (rows, cols, vals)
        sizehint!(v, 12nx * ny)
    end
    sizehint!(weights, 4nx * ny)
    function add!(j, value)
        push!(rows, length(weights))
        push!(cols, j)
        return push!(vals, value)
    end
    # R: mass-averaged face velocity. Count an identified normal once.
    function mean!(f, scale)
        l, g = col[f], col[nf + f]
        return if iszero(l) || iszero(g) || l == g
            add!(max(l, g), scale)
        else
            ml, mg = ρ[1] * s.apertures[f], ρ[2] * s.apertures[nf + f]
            add!(l, scale * (ml / (ml + mg)))
            add!(g, scale * (mg / (ml + mg)))
        end
    end
    # The first two strain rows per cell are the existing normal stresses.
    Et = diffusion.strain_transpose
    for r in 1:(2nx * ny)
        push!(weights, diffusion.stress_weights[r])
        for k in nzrange(Et, r)
            mean!(rowvals(Et)[k], nonzeros(Et)[k])
        end
    end
    # The two incident traces of one cell average to Q. Recover their
    # difference only with a complete wet pair; a dry address needs the
    # actual reconstruction (which can include a donor), not a zero value.
    function tangent!(f, p, side, scale)
        c = s.topology.face_cells[side, f]
        r = 4(c - 1) + 2(p - 1) + axis
        offset = (p - 1) * nf
        opposite = axis == 1 ? (4, 2) : (1, 3)
        a, b = col[offset + f], col[offset + s.topology.sides[opposite[side], c]]
        indices = nzrange(Qt, r)
        # On an ordinary square Q is exactly the pair mean.
        if a != 0 && b != 0 && length(indices) == 2
            k = first(indices)
            u, v = col[rowvals(Qt)[k]], col[rowvals(Qt)[k + 1]]
            if ((u == a && v == b) || (u == b && v == a)) &&
                    nonzeros(Qt)[k] == nonzeros(Qt)[k + 1] == 0.5
                add!(a, scale)
                return nothing
            end
        end
        translation = 0.0
        for k in indices
            slot, value = rowvals(Qt)[k], nonzeros(Qt)[k]
            offset < slot <= offset + nf && col[slot] != 0 ||
                throw(ArgumentError("LayerShear needs a wet phase reconstruction in cell $c"))
            translation += value * s.Z[slot, axis]
            add!(col[slot], scale * value)
        end
        abs(translation - 1) <= 128eps() ||
            throw(ArgumentError("LayerShear needs a tangential translation in cell $c, phase $p"))
        if a != 0 && b != 0
            add!(a, scale / 2)
            add!(b, -scale / 2)
        end
        return nothing
    end
    function transverse!(i, j, span)
        mean!(y[mod1(i - 1, nx), j], -span)
        return mean!(y[i, j], span)
    end
    # Adjacent wet lengths ha,hb have centroid separation h(a+b)/2.
    # Minimizing the two half-strip energies over a common contact velocity
    # gives (Δu + (a+b)Δv/2)^2 / (a/μ₁ + b/μ₂). There is no wall link.
    for i in 1:nx, side in 1:2
        paths = _layer_paths(grid, s, i, side)
        for (path, (cut, width, weight)) in pairs(paths)
            # Both paths agree outside the two crossing rows. Count that
            # work once, visiting only the differing links on path two.
            lo, hi = first(paths)[1], last(paths)[1]
            extent = path == 1 ? (1:ny) : ((lo - 1):(hi + 1))
            prev = phase = start = 0
            a = 0.0
            for j in extent
                f = x[i, j]
                fraction = j < cut ? 1.0 : j > cut ? 0.0 : width
                for p in (lower, 3 - lower)
                    b = p == lower ? fraction : 1 - fraction
                    iszero(b) && continue
                    if prev != 0
                        first_entry = length(vals) + 1
                        w = lo <= j <= hi + 1 ? weight : 1.0
                        push!(weights, w / (a / μ[phase] + b / μ[p]))
                        tangent!(prev, phase, side, -1.0)
                        tangent!(f, p, side, 1.0)
                        span = (a + b) / 2
                        if prev == f
                            transverse!(i, j - 1, span * (1 - a))
                            transverse!(i, j, span * a)
                        else
                            transverse!(i, j - 1, span)
                        end
                        # A path has at most one piece shorter than h/2.
                        # Keep θ of its two links and put 1-θ on their
                        # series minimum, including BOTH transverse terms.
                        if a < 0.5
                            θ = 2a
                            r = length(weights)
                            series = inv(inv(weights[r - 1]) + inv(weights[r]))
                            weights[r - 1] *= θ
                            weights[r] *= θ
                            push!(weights, (1 - θ) * series)
                            for k in start:length(vals)
                                add!(cols[k], vals[k])
                            end
                        end
                        start = first_entry
                    end
                    prev, phase, a = f, p, b
                end
            end
        end
    end
    scratch = isnothing(work) ? nothing : work.columns.scratch
    J = dropzeros!(WetGeometry.assemble_csc!(scratch, rows, cols, vals, length(weights), n))
    return dropzeros!(J' * (Diagonal(weights) * J))
end

# K already acts on active velocities. Use the identity trace in the wet
# midpoint operator to retain its band solve and compensated residual.
function _layer_viscous_operator!(work, op, model, diffusion, u, dt)
    K = _layer_stiffness(op, model, diffusion, work)
    n = length(op.slots)
    v, trace = work.pressure.viscous, work.stress
    resize!(v.face_sum, n)
    resize!(v.face_stress, n)
    fill!(resize!(v.product, n), 0.0)
    fill!(resize!(v.drag, n), 0.0)
    fill!(resize!(trace.gas, n), 0)
    fill!(resize!(trace.weight, n), 1.0)
    copyto!(resize!(trace.liquid, n), 1:n)
    copyto!(resize!(trace.face, n), 1:n)
    x = resize!(v.values, n)
    for (j, slot) in pairs(op.slots)
        x[j] = u[slot]
    end
    return _WetViscous(op.M, K, dt / 2, trace, v)
end
