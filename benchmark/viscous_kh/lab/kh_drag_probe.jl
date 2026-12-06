# Claim (a) on the viscous Kelvin–Helmholtz cases: in every step, how much of the
# interphase drag's change of the phase-velocity jump, and of the kinetic energy, does
# the CMDGFM projection keep?
#
#   julia --project=benchmark -t 8 benchmark/viscous_kh/lab/kh_drag_probe.jl [case] [n] [law] [offset] [time]
#
# The run is the default two-velocity model (method `drag`: CMDGFM with
# InterphaseDrag() after the mixture viscous step), the interface `offset` cells above
# a grid line (default 0), up to `time` (default T/3). law: `slip` (the package's
# Navier-slip law) or `steady` (the same conductance without the slip factor
# 1/(1 + Re_j), the exact exponential decay of the jump at fixed mixture momentum: a
# drag ≈ 10³× stronger on the thin sheets, which makes the projection's response
# visible); default both. In every step the predictor without the drag's change (A)
# is projected as well, with its own workspace, after the flow's own predictor (B),
# and the end-of-step jumps and kinetic energies of A and B are compared per row class
# of the face (see projection_undo.jl). Two internal functions of the package get
# more specific methods in this process only (the drag and the two-velocity
# projection call); they record and call the package's own methods, so the flow is
# the flow without the probe. It is a laboratory.
include(joinpath(@__DIR__, "..", "run.jl"))
const TP = TwoPhaseAMR

const PROBE = (;
    slip = Ref(true), before = Ref{Any}(nothing), after = Ref{Any}(nothing),
    volumes = Ref{Any}(nothing), workspace = Ref{Any}(nothing),
    totals = Dict{String, Vector{Float64}}(), ratios = Dict{String, Vector{Float64}}(),
    steps = Ref(0), energy = zeros(2),
)

snapshot(velocity) = (copy(velocity[1].interior), copy(velocity[2].interior))

"The steady viscous coupling (no slip factor): exact exponential decay of the jump at fixed mixture momentum."
function steady_drag!(velocity, interface, model, operator, dt, drag)
    liquid, gas = velocity[1].interior, velocity[2].interior
    faces = interface.mesh.faces
    for index in eachindex(faces)
        l, g = liquid[index], gas[index]
        isfinite(l) && isfinite(g) || continue
        jump = g - l
        iszero(jump) && continue
        face = faces[index]
        fraction = TP._staggered_liquid_fraction(interface, interface.geometry, face)
        rate = TP._interphase_drag_rate(
            interface, face, fraction, operator.volumes[index], model.density,
            model.dynamic_viscosity, operator.averaging, drag.component === :tangential,
        )
        rate > 0 || continue
        m_l, m_g = model.density[1] * fraction, model.density[2] * (1 - fraction)
        change = (jump - jump * exp(-rate * dt)) / (m_l + m_g)
        liquid[index] = l + m_g * change
        gas[index] = g - m_l * change
    end
    return velocity
end

# More specific than the package's method (dt::Float64): records the predictor
# before and after the drag; the `slip` law is the package's own update.
@eval TwoPhaseAMR function _interphase_drag!(
        velocity::TwoPhaseVelocity, drag::InterphaseDrag, model, operator, dt::Float64,
    )
    Main.PROBE.before[] = Main.snapshot(velocity)
    if Main.PROBE.slip[]
        invoke(
            _interphase_drag!, Tuple{TwoPhaseVelocity, InterphaseDrag, Any, Any, Any},
            velocity, drag, model, operator, dt,
        )
    elseif !(all(iszero, model.dynamic_viscosity) || iszero(dt))
        reconstruct!(model.interface)
        Main.steady_drag!(velocity, model.interface, model, operator, dt, drag)
    end
    Main.PROBE.after[] = Main.snapshot(velocity)
    Main.PROBE.volumes[] = copy(operator.volumes)
    return velocity
end

function row_class(rows, index)
    haskey(rows, index) || return "no row"
    stencil = rows[index]
    TP._incremental_row(stencil) && return "increment row"
    stencil.full_remove && return "aligned row"
    stencil.gas_inference_face > 0 && return "closure row |r|>1"
    return "normal row |r|<=1"
end

kinetic(liquid, gas, data, volumes) = 0.5 * sum(
    volumes[i] * (
        (isfinite(liquid[i]) ? data.liquid_mass[i] * liquid[i]^2 : 0.0) +
            (isfinite(gas[i]) ? data.gas_mass[i] * gas[i]^2 : 0.0)
    ) for i in eachindex(liquid)
)

"Compare the projected predictors A (no drag change) and B (the flow's) face by face."
function record_step!(uA, uB, before, after, data, stencils, volumes)
    rows = Dict(stencil.face => stencil for stencil in stencils)
    for index in data.mixed
        jA0 = before[2][index] - before[1][index]
        jB0 = after[2][index] - after[1][index]
        dj0 = jB0 - jA0
        (isfinite(dj0) && dj0 != 0) || continue
        jA = uA[2].interior[index] - uA[1].interior[index]
        jB = uB[2].interior[index] - uB[1].interior[index]
        class = row_class(rows, index)
        mass = data.relative_mass[index] * volumes[index]
        t = get!(PROBE.totals, class, zeros(4))
        t[1] += 0.5 * mass * (jB0^2 - jA0^2)    # drag's change of the jump energy
        t[2] += 0.5 * mass * (jB^2 - jA^2)      # change kept after the projection
        t[3] += abs(dj0)
        t[4] += abs(jB - jA)
        push!(get!(PROBE.ratios, class, Float64[]), (jB - jA) / dj0)
    end
    PROBE.energy[1] += kinetic(after..., data, volumes) - kinetic(before..., data, volumes)
    PROBE.energy[2] += kinetic(uB[1].interior, uB[2].interior, data, volumes) -
        kinetic(uA[1].interior, uA[2].interior, data, volumes)
    PROBE.steps[] += 1
    return nothing
end

# More specific than the package's method (a CMDGFM flow workspace): the flow's own
# projection is the package's, then the predictor without the drag's change is
# projected with the same solver and its own workspace.
@eval TwoPhaseAMR function _project_two_velocity!(
        velocity, pressure, solver, workspace,
        state::TwoVelocityFlowWorkspace{<:Any, <:Any, <:Any, <:Any, <:CMDGFMProjectionSolver},
        dt; kwargs...
    )
    generic = Tuple{Any, Any, Any, Any, Any, Any}
    before, after = Main.PROBE.before[], Main.PROBE.after[]
    isnothing(before) && return invoke(
        _project_two_velocity!, generic, velocity, pressure, solver, workspace, state, dt;
        kwargs...
    )
    # predictor without the drag's change: the stages after the drag add the same
    # forces and old pressure gradient to both
    uA = map(velocity) do f
        g = FaceVelocity(f.mesh)
        copyto!(g.interior, f.interior)
        copyto!(g.boundary, f.boundary)
        g
    end
    for phase in 1:2, i in eachindex(uA[phase].interior)
        change = after[phase][i] - before[phase][i]
        isfinite(change) && (uA[phase].interior[i] -= change)
    end
    pA = CellField(pressure.mesh)
    foreach(copyto!, pA.blocks, pressure.blocks)
    stats = invoke(
        _project_two_velocity!, generic, velocity, pressure, solver, workspace, state, dt;
        kwargs...
    )
    if isnothing(Main.PROBE.workspace[])
        Main.PROBE.workspace[] = CMDGFMProjectionWorkspace(state.projection_solver)
    end
    counterfactual = TwoVelocityFlowWorkspace(
        state.advection, state.momentum, state.old_velocity, state.convected,
        state.mixture_velocity, state.diffused_mixture, state.projection_solver,
        Main.PROBE.workspace[],
    )
    invoke(
        _project_two_velocity!, generic, uA, pA, solver, workspace, counterfactual, dt;
        merge(values(kwargs), (; pressure_prepared = true))...
    )
    work = state.projection_workspace
    Main.record_step!(
        uA, velocity, before, after, work.pressure_cache.face_data, work.stencils,
        Main.PROBE.volumes[],
    )
    Main.PROBE.before[] = nothing
    return stats
end

function probe(case, n, law; offset = 0.0, until = nothing)
    PROBE.slip[] = law == "slip"
    empty!(PROBE.totals)
    empty!(PROBE.ratios)
    PROBE.steps[] = 0
    PROBE.energy .= 0
    PROBE.workspace[] = nothing
    c = CASES[case]
    flow, observer = flow_case(c, kh_method("drag").model, n; offset, verbose = false)
    final = something(until, c.final_time / 3)
    simulate!(flow, final; observer)
    @printf(
        "%s, λ/h = %d, s = %g, drag law %s, %d steps to t = %.3g, |η̂| = %.12e:\n",
        case, n, offset, law, PROBE.steps[], final, abs(observer.eta[end]),
    )
    @printf(
        "  %-18s %10s %13s %13s %8s %11s %11s\n", "row class", "faces×steps", "ΔE_jump drag", "ΔE_jump kept",
        "kept", "|Δj| kept", "kept/face (median)",
    )
    for class in sort(collect(keys(PROBE.totals)))
        t = PROBE.totals[class]
        r = sort(PROBE.ratios[class])
        @printf(
            "  %-18s %10d %13.4e %13.4e %8.4f %11.4f %11.4f\n", class, length(r), t[1], t[2],
            t[2] / t[1], t[4] / t[3], r[(end + 1) ÷ 2],
        )
    end
    @printf("  kinetic energy: drag change %.4e, difference after the projection %.4e (kept %.4f)\n", PROBE.energy..., PROBE.energy[2] / PROBE.energy[1])
    flush(stdout)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    case = length(ARGS) >= 1 ? ARGS[1] : "r1_thin"
    n = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 64
    laws = length(ARGS) >= 3 ? [ARGS[3]] : ["slip", "steady"]
    offset = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 0.0
    until = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : nothing
    for law in laws
        probe(case, n, law; offset, until)
    end
end
