# Advance only the divergence-free return flux, on the pre-WY phase volumes.
function _advect_slip_scalars!(scalars, op, z, dt)
    isempty(scalars) && return nothing
    for p in 1:2
        any(!iszero, z[p]) || continue
        _advect_upwind_phase!(scalars, op.s.mesh, view(op.s.V, :, p), p, z[p], dt)
    end
    return nothing
end

# Implicit upwind update of the scalars of phase `p` by the volume rates of the faces,
# (volume + dt outflow) q - dt inflow q_upwind = (volume before the step) q_old, where
# `volume` is the phase volume of every cell after the step.
function _advect_upwind_phase!(scalars, mesh, volume, p, rates, dt)
    # Number only the cells with a flux. Each of them gives volume or receives it: its
    # diagonal is positive, even when the local Courant number is large.
    index = Dict{CellRef, Int}()
    rows, cols, values = Int[], Int[], Float64[]
    for (f, rate) in pairs(rates)
        iszero(rate) && continue
        face = mesh.faces[f]
        i = get!(index, face.minus, length(index) + 1)
        j = get!(index, face.plus, length(index) + 1)
        donor, receiver = rate > 0 ? (i, j) : (j, i)
        push!(rows, receiver)
        push!(cols, donor)
        push!(values, -dt * abs(rate))
    end

    m, n = length(values), length(index)
    refs = Vector{CellRef}(undef, n)
    resize!(values, m + n)
    for (ref, i) in index
        refs[i] = ref
        values[m + i] = volume[_cell_index(ref, mesh.block_size...)]
    end
    for k in 1:m
        values[m + cols[k]] -= values[k]
    end
    append!(rows, 1:n)
    append!(cols, 1:n)
    factor = lu(sparse(rows, cols, values, n, n))

    q = Vector{Float64}(undef, n)
    rhs, increment = similar(q), similar(q)
    for scalar in scalars
        field = p == 1 ? scalar.liquid : scalar.gas
        for i in eachindex(refs)
            q[i] = _get(field, refs[i])
        end
        # The volume before the step is the one after it plus outflow minus inflow:
        # write -dt L_up q in differences, so that a constant has an exactly zero
        # increment, even on tiny cut cells.
        fill!(rhs, 0.0)
        for k in 1:m
            i, j = rows[k], cols[k]
            rhs[i] += values[k] * (q[i] - q[j])
        end
        ldiv!(increment, factor, rhs)
        for i in eachindex(refs)
            _set!(field, q[i] + increment[i], refs[i])
        end
    end
    return nothing
end
