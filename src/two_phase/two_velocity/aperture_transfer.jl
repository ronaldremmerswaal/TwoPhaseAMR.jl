# The AMR phase registry still associates each component with the real interface
# (notably for curl indicators). Only the face buffers and their transfer differ.
struct ApertureAMRFieldBuffer{F, S, W} <: AbstractAMRFieldBuffer
    field::F
    phase::Int
    solver::S
    work::W
end

function _register_aperture_transfer!(amr, velocity, model, workspace)
    if isnothing(workspace)
        solver = _two_velocity_projection_solver(model.pressure_projection, model.interface, model.density)
        work = _two_velocity_projection_workspace(solver, model)
    else
        state = _two_velocity_flow_workspace!(workspace.two_phase, model)
        solver, work = state.projection_solver, state.projection_workspace
    end
    for p in 1:2
        push!(amr.field_buffers, ApertureAMRFieldBuffer(velocity[p], p, solver, work))
    end
    push!(amr.phase_velocities, (velocity[1], velocity[2], model.interface))
    return amr
end

# Called only on an actual topology change, before staging the VOF field.
function _prepare_adaptive_phase_pair!(buffer::ApertureAMRFieldBuffer, amr, liquid, gas, interface)
    _aperture_operator!(buffer.solver, buffer.work)
    fill!(buffer.work.values, 0.0)
    return
end

function _aperture_phase_slots(work, offset, n)
    wet = work.op.s.wet::Vector{Int}
    return view(wet, (searchsortedlast(wet, offset) + 1):searchsortedlast(wet, offset + n))
end

function _stage_field!(buffer::ApertureAMRFieldBuffer, amr::AMRWorkspace)
    n = length(amr.old_faces)
    offset = (buffer.phase - 1) * n
    work = buffer.work
    for i in _aperture_phase_slots(work, offset, n)
        v = buffer.field.interior[i - offset]
        isfinite(v) || throw(ArgumentError("missing velocity on wet slot $i"))
        work.values[i] = v
    end
    return buffer
end

# Copy only coincident traces. The old Q, V and wet-slot numbering are a
# snapshot, whereas old.s.mesh now names the *new* mesh.
function _transfer_face_field!(buffer::ApertureAMRFieldBuffer, amr::AMRWorkspace)
    mesh = amr.mesh
    buffer.phase == 1 && _build_new_face_indices!(amr)
    u = buffer.field
    fill!(resize!(u.interior, length(mesh.faces)), NaN)
    fill!(resize!(u.boundary, length(mesh.boundary_faces)), 0.0)
    lattice = _finest_lattice_size(mesh)
    offset = (buffer.phase - 1) * length(amr.old_faces)
    work = buffer.work
    for i in _aperture_phase_slots(work, offset, length(amr.old_faces))
        face = amr.old_faces[i - offset]
        key = (face.axis, _face_lattice_geometry(mesh, face, lattice, amr.old_blocks)...)
        f = get(amr.new_face_indices, key, 0)
        iszero(f) || (u.interior[f] = work.values[i])
    end
    return u
end

@inline function _aperture_children(blocks, i, j, nx, ny)
    return ntuple(4) do k
        bx, ii = _fine_location(2i - 1 + (k - 1) % 2, nx)
        by, jj = _fine_location(2j - 1 + (k - 1) ÷ 2, ny)
        _cell_index(CellRef(blocks[bx + 2(by - 1)], ii, jj), nx, ny)
    end
end

@inline _aperture_row(c, p, d) = 4(c - 1) + 2(p - 1) + d

# Intersect the two leaf partitions one coarse cell at a time. Restriction
# adds physical impulses; prolongation partitions each parent impulse using
# its children's reconstructed phase volumes, not Cartesian quarters.
function _aperture_cell_impulses(amr, impulse, new)
    target = zeros(size(new.s.Q, 1))
    nx, ny = amr.mesh.block_size
    for (b, block) in pairs(amr.mesh.blocks)
        key = block.key
        same = get(amr.old_indices, key, 0)
        if same != 0
            n = 4nx * ny
            copyto!(target, (b - 1) * n + 1, impulse, (same - 1) * n + 1, n)
            continue
        end
        parent = key.level == 0 ? 0 : get(amr.old_indices, _parent_key(key), 0)
        if parent == 0
            children = map(k -> amr.old_indices[k], _child_keys(key))
            for j in 1:ny, i in 1:nx
                c = _cell_index(CellRef(b, i, j), nx, ny)
                for f in _aperture_children(children, i, j, nx, ny), r in 1:4
                    target[4(c - 1) + r] += impulse[4(f - 1) + r]
                end
            end
        elseif iseven(key.i) && iseven(key.j)
            children = map(k -> amr.new_indices[k], _child_keys(_parent_key(key)))
            for j in 1:ny, i in 1:nx
                c = _cell_index(CellRef(parent, i, j), nx, ny)
                fine = _aperture_children(children, i, j, nx, ny)
                for p in 1:2
                    volume = sum(f -> new.s.V[f, p], fine)
                    if iszero(volume)
                        # Keep a snapped-away phase's impulse until all
                        # recipients have been populated below.
                        for d in 1:2
                            target[_aperture_row(first(fine), p, d)] = impulse[_aperture_row(c, p, d)]
                        end
                        continue
                    end
                    for f in fine, d in 1:2
                        target[_aperture_row(f, p, d)] =
                            (new.s.V[f, p] / volume) * impulse[_aperture_row(c, p, d)]
                    end
                end
            end
        end
    end
    # Conditional-fraction cleanup can snap a restricted sliver to zero.
    # A zero-volume Q row cannot carry its impulse: use the largest adjacent
    # volume of that same phase, never the complementary fluid.
    for c in axes(new.s.V, 1), p in 1:2
        iszero(new.s.V[c, p]) || continue
        i = _aperture_row(c, p, 1)
        iszero(target[i]) && iszero(target[i + 1]) && continue
        t = new.s.topology
        n = length(amr.mesh.faces)
        recipient = c
        for faces in (t.sides, t.second), k in axes(faces, 1)
            f = faces[k, c]
            f > 0 || continue
            iszero(new.s.D[c, f]) && iszero(new.s.D[c, n + f]) && continue
            j = t.face_cells[1, f] == c ? t.face_cells[2, f] : t.face_cells[1, f]
            new.s.V[j, p] > new.s.V[recipient, p] && (recipient = j)
        end
        recipient != c || error("no local phase-$p volume for AMR impulse from cell $c")
        for d in 1:2
            target[_aperture_row(recipient, p, d)] += target[i + d - 1]
            target[i + d - 1] = 0.0
        end
    end
    return target
end

# Condensed wet inertia: only rows incident to an off-diagonal entry need
# a factorization. The other independent normals are scalar SPD solves.
function _aperture_mass_solve(M, rhs)
    A = M isa Symmetric ? parent(M) : M
    coupled = falses(length(rhs))
    for j in eachindex(rhs), k in nzrange(A, j)
        i = rowvals(A)[k]
        if i != j && !iszero(nonzeros(A)[k])
            coupled[i] = coupled[j] = true
        end
    end
    x = similar(rhs)
    for j in eachindex(rhs)
        coupled[j] || (x[j] = rhs[j] / A[j, j])
    end
    band = findall(coupled)
    if !isempty(band)
        block = WetGeometry.restrict(A, band)
        triangle = M isa Symmetric && M.uplo == 'L' ? :L : :U
        x[band] = cholesky(Symmetric(block, triangle)) \ rhs[band]
    end
    return x
end

function _aperture_remap!(values, velocity, op, target, solvers = nothing)
    # Complete the predictor on newly wet traces by averaging only the
    # incident *present* phases. No dry value is ever used as a donor.
    s = op.s
    n = length(s.mesh.faces)
    fill!(resize!(values, 2n), 0.0)
    for i in s.wet
        p, f = cld(i, n), mod1(i, n)
        v = velocity[p].interior[f]
        if isnan(v)
            d = s.mesh.faces[f].axis
            a = _aperture_row(s.topology.face_cells[1, f], p, d)
            b = _aperture_row(s.topology.face_cells[2, f], p, d)
            v = (target[a] + target[b]) / (op.metric.mass[a] + op.metric.mass[b])
        end
        values[i] = v
    end
    # Keep the predictor's reconstruction complement. Its impulse vanishes
    # against free translations, leaving precisely the remapped cell impulse.
    # Solve only for the correction, so unchanged, uncoupled traces stay exact.
    residual = s.Q * values
    @. residual = target - op.metric.mass * residual
    rhs = s.Q' * residual
    if any(f -> values[f] != values[n + f], op.shared)
        # A newly identified normal may have two different predictors. Include
        # the impulse of the discarded difference before lifting the correction.
        for f in op.shared
            j = n + f
            jump = values[j] - values[f]
            values[j] = values[f]
            for k in nzrange(op.inertia, j)
                rhs[rowvals(op.inertia)[k]] += nonzeros(op.inertia)[k] * jump
            end
        end
    end
    mul!(values, op.lift, _aperture_inverse(solvers, op, op.lift' * rhs), 1.0, 1.0)
    return _aperture_scatter!(velocity, op, values)
end

function _finish_adaptive_phase_pair!(buffer::ApertureAMRFieldBuffer, amr, velocity, interface)
    work = buffer.work
    impulse = work.op.s.Q * work.values
    impulse .*= work.op.metric.mass
    work.op = nothing
    new = _aperture_operator!(buffer.solver, work)
    target = _aperture_cell_impulses(amr, impulse, new)
    return _aperture_remap!(work.values, velocity, new, target, work.solvers)
end
