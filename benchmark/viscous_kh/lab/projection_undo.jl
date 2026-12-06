# Claim (a), minimal reproduction: does the CMDGFM projection keep a change of the
# phase-velocity jump that an interphase drag makes before it?
#
#   julia --project=benchmark benchmark/viscous_kh/lab/projection_undo.jl
#
# Uniform mesh n × n on (0,1) × (−½,½), periodic in x, free-slip walls, interface
# y = y0 + a cos 2πx, no surface tension. Predictor A: a vortex sheet (liquid −½,
# gas +½ along x, v = 0) with a smooth perturbation. Predictor B: A after a synthetic
# drag that reduces the jump j = u_g − u_l of every face with two phase values by the
# factor 1 − ε at fixed mixture momentum (the update of InterphaseDrag). Both are
# projected (CMDGFM, tolerance 1e-12) and the end-of-step jumps are compared face by
# face: kept = (j_B⁺ − j_A⁺)/(j_B* − j_A*), 1 if the projection keeps the drag's
# change, 0 if it undoes it. Faces are classified by their row: an absolute row (the
# discrete normal-jump condition with the inference closure, |r| > 1 or ≤ 1), an
# increment row (exactly tangential face, LinearJumpInference), an aligned row (normal
# along the face axis), or no row (the face keeps its jump).
using TwoPhaseAMR, LinearAlgebra, Printf
BLAS.set_num_threads(1)
const TP = TwoPhaseAMR

function sheet_flow(n; y0, a, density)
    mesh = BlockTreeMesh(;
        base_mesh = (n, n), block_size = (8, 8), origin = (0.0, -0.5), extent = (1.0, 1.0),
        periodic = (true, false),
    )
    interface = InterfaceField(mesh, (x, y) -> y - y0 - a * cospi(2x); lipschitz = 1)
    reconstruct!(interface)
    velocity = (FaceVelocity(mesh), FaceVelocity(mesh))
    for (index, face) in pairs(mesh.faces)
        x, y = face.center
        bump = 0.05 * sinpi(2x) * exp(-(y / 0.2)^2)
        velocity[1].interior[index] = face.axis == 1 ? -0.5 + bump : 0.1 * bump
        velocity[2].interior[index] = face.axis == 1 ? 0.5 + bump : 0.1 * bump
    end
    solver = CMDGFMProjectionSolver(interface; density)
    workspace = CMDGFMProjectionWorkspace(solver)
    TP._mark_inactive_phase_velocities!(velocity, interface, workspace.inactive_failures)
    return (; mesh, interface, velocity, solver, workspace)
end

"Synthetic drag: j → (1 − ε) j at fixed mixture momentum on the faces whose staggered
volume holds both phases (where InterphaseDrag acts)."
function synthetic_drag!(velocity, data, ε)
    liquid, gas = velocity[1].interior, velocity[2].interior
    changed = 0
    for index in eachindex(liquid)
        0 < data.liquid_fraction[index] < 1 || continue
        isfinite(liquid[index]) && isfinite(gas[index]) || continue
        m_l, m_g = data.liquid_mass[index], data.gas_mass[index]
        jump = gas[index] - liquid[index]
        change = ε * jump / (m_l + m_g)
        liquid[index] += m_g * change
        gas[index] -= m_l * change
        changed += 1
    end
    return changed
end

"Copy of a two-phase velocity on the same mesh."
copy_velocity(v) = map(v) do f
    g = FaceVelocity(f.mesh)
    copyto!(g.interior, f.interior)
    copyto!(g.boundary, f.boundary)
    g
end

function face_class(stencil)
    TP._incremental_row(stencil) && return "increment row (tangential)"
    stencil.full_remove && return "aligned row (j⁺ = 0)"
    stencil.gas_inference_face > 0 && return "absolute row, |r| > 1 (closure)"
    return "absolute row, |r| ≤ 1 (normal)"
end

function undo_reproduction(n; y0, a, density, ε = 0.1, dt = 1.0e-3, io = stdout)
    A = sheet_flow(n; y0, a, density)
    data = TP._projection_face_data(A.solver, A.workspace)
    vA = copy_velocity(A.velocity)
    vB = copy_velocity(A.velocity)
    changed = synthetic_drag!(vB, data, ε)
    pA = CellField(A.mesh)
    pB = CellField(A.mesh)
    wA = CMDGFMProjectionWorkspace(A.solver)
    wB = CMDGFMProjectionWorkspace(A.solver)
    sA = project!(vA, pA, A.solver, dt, wA; tolerance = 1.0e-12, max_iterations = 2000)
    sB = project!(vB, pB, A.solver, dt, wB; tolerance = 1.0e-12, max_iterations = 2000)
    (sA.converged && sB.converged) || error("projection not converged")
    classes = Dict{String, Vector{Float64}}()
    counts = Dict{String, Int}()
    energy = Dict{String, NTuple{2, Float64}}()   # (drag's change of the jump energy, change kept at the end)
    rows = Dict(stencil.face => stencil for stencil in wB.stencils)
    h2 = (1 / n)^2
    for index in data.mixed
        class = haskey(rows, index) ? face_class(rows[index]) : "no row (keeps its jump)"
        counts[class] = get(counts, class, 0) + 1
        jA0 = A.velocity[2].interior[index] - A.velocity[1].interior[index]
        isfinite(jA0) && abs(jA0) > 1.0e-8 || continue
        jB0 = (1 - ε) * jA0
        jA = vA[2].interior[index] - vA[1].interior[index]
        jB = vB[2].interior[index] - vB[1].interior[index]
        push!(get!(classes, class, Float64[]), (jB - jA) / (jB0 - jA0))
        drag_change = 0.5 * data.relative_mass[index] * (jB0^2 - jA0^2) * h2
        kept = 0.5 * data.relative_mass[index] * (jB^2 - jA^2) * h2
        e = get(energy, class, (0.0, 0.0))
        energy[class] = (e[1] + drag_change, e[2] + kept)
    end
    @printf(
        io, "n = %d, y0 = %.3gh, a = %.3gh, ρ = %s, ε = %g: %d mixed faces dragged; projections %d/%d iterations\n",
        n, y0 * n, a * n, density, ε, changed, sA.iterations, sB.iterations,
    )
    @printf(io, "  %-34s %6s %6s %11s %11s %11s   %s\n", "row of the face", "mixed", "j ≠ 0", "kept: min", "median", "max", "jump energy: drag change / kept at end")
    for class in sort(collect(keys(counts)))
        if haskey(classes, class)
            v = sort(classes[class])
            e = energy[class]
            @printf(io, "  %-34s %6d %6d %11.3e %11.3e %11.3e   %+.3e / %+.3e\n", class, counts[class], length(v), v[1], v[(end + 1) ÷ 2], v[end], e[1], e[2])
        else
            @printf(io, "  %-34s %6d %6d\n", class, counts[class], 0)
        end
    end
    flush(io)
    return classes
end

if abspath(PROGRAM_FILE) == @__FILE__
    for density in ((1.0, 1.0), (1.0, 0.1))
        # the KH configuration: nearly flat, on a grid line (crossing grid rows) and
        # mid-cell, and a tilted interface
        undo_reproduction(64; y0 = 0.0, a = 0.0128 / 64, density)
        undo_reproduction(64; y0 = 0.5 / 64, a = 0.0128 / 64, density)
        undo_reproduction(64; y0 = 0.0, a = 0.02, density)
        # flat interface between grid lines: exactly tangential x-faces
        undo_reproduction(64; y0 = 0.3 / 64, a = 0.0, density)
    end
end
