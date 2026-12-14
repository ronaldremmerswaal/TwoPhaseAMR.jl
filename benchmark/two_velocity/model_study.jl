# Four closures, with the package's own physical diagnostics. These are not
# all the norms of the pressure solve: native Mimetic transports staggered mass.
module ModelStudy
using TwoPhaseAMR

const METHODS = ("one", "cmd", "mm", "flux")
function model(name; drag = InterphaseDrag())
    name == "one" && return OneVelocityModel()
    name == "cmd" && return TwoVelocityModel(CMDGFMProjection(), drag)
    name == "mm" && return TwoVelocityModel(MimeticProjection(), drag)
    name == "flux" && return TwoVelocityModel(FluxMimeticProjection(), drag)
    throw(ArgumentError("unknown model: $name"))
end

function sample(flow)
    state = simulation_state(flow)
    K = diagnostic_value(KineticEnergy(), state)
    G = diagnostic_value(PotentialEnergy(), state)
    S = diagnostic_value(SurfaceEnergy(), state)
    px, py = diagnostic_value(LinearMomentum(), state)
    V = integrate(flow.interface)
    div = diagnostic_value(DivergenceNorm(), state)
    E = K + G + S
    all(isfinite, (K, G, S, E, px, py, V, div)) && min(K, S, div) >= 0 || error("invalid state at t=$(flow.time)")
    return (; step = flow.steps, t = flow.time, cells = ncells(flow.system.mesh), V, K, G, S, E, px, py, div)
end

# PLIC segments are kept separate: do not infer a single-valued graph or
# connect endpoints belonging to different reconstructions at overturning.
function segments(io, case, method, flow)
    for ((x0, y0), (x1, y1)) in plic_segments(flow.interface)
        row(io, (; case, method, t = flow.time, x0, y0, x1, y1))
    end
    return
end

# Plot data only: never replace dry phase values by zero or average away slip.
# The same centred face samples are used for each model, not its kinetic metric.
function fields(io, case, method, flow)
    f = flow.interface
    mesh = f.mesh
    if flow.velocity isa FaceVelocity
        ul, vl = TwoPhaseAMR._cell_centered_velocity(flow.velocity)
        ug, vg = ul, vl
    else
        ul, vl = TwoPhaseAMR._cell_centered_velocity(flow.velocity[1]; interface = f, phase = :liquid)
        ug, vg = TwoPhaseAMR._cell_centered_velocity(flow.velocity[2]; interface = f, phase = :gas)
    end
    for (i, ref) in pairs(TwoPhaseAMR._cell_references(mesh))
        x, y = cellcenter(mesh, ref.block, ref.i, ref.j)
        h = mesh.blocks[ref.block].spacing[1]
        c = TwoPhaseAMR._conditional_fraction(f, ref)
        p = TwoPhaseAMR._get(flow.pressure, ref)
        row(
            io, (;
                case, method, t = flow.time, x, y, h, c,
                ul = c > 0 ? ul[i] : NaN, vl = c > 0 ? vl[i] : NaN,
                ug = c < 1 ? ug[i] : NaN, vg = c < 1 ? vg[i] : NaN, p,
            )
        )
    end
    return
end

function frame(dir, case, method, flow)
    base = joinpath(mkpath(dir), "$case-$method")
    open(io -> fields(io, case, method, flow), base * "-fields.csv", "w")
    open(io -> segments(io, case, method, flow), base * "-segments.csv", "w")
    return nothing
end

function row(io, data::NamedTuple)
    iszero(position(io)) && println(io, join(keys(data), ','))
    return println(io, join(values(data), ','))
end
end
