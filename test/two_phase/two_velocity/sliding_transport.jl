module SlidingTransportTests
using Test, TwoPhaseAMR
const TP = TwoPhaseAMR

layer_model() = TwoVelocityModel(FluxMimeticProjection(), ShearLayer())
periodic_mesh(n; kwargs...) = BlockTreeMesh(; base_mesh = (n, n), block_size = (8, 8), periodic = (true, true), kwargs...)
cells(mesh, field) = [field.blocks[b][i + mesh.halo, j + mesh.halo] for b in eachindex(mesh.blocks) for j in 1:mesh.block_size[2] for i in 1:mesh.block_size[1]]

# A wavy layer that the interface velocity carries across the grid lines while its phases
# slide against each other. Exactly, the wave only translates.
function moving_wave_amplitude(; n = 16, V = 0.4, slip = 0.2, steps = 20)
    h = 1 / n
    mesh = periodic_mesh(n)
    field = InterfaceField(mesh, (x, y) -> max(0.25 - y, y - 0.5 + 0.4h - 0.05h * cospi(4x)); lipschitz = 1.5)
    liquid, gas = FaceVelocity(mesh), FaceVelocity(mesh)
    sliding = TP.SlidingPhases((liquid, gas), mesh)
    for sweep in sliding.sweep, (f, face) in pairs(mesh.faces)
        sweep.interior[f] = face.axis == 1 ? 0.0 : V
    end
    work = WYAdvectionWorkspace(field, (liquid, gas))
    function amplitude()
        column = zeros(n)
        for (b, block) in pairs(mesh.blocks), j in 1:8, i in 1:8
            column[round(Int, (block.origin[1] + (i - 0.5) * h) * n + 0.5)] += h * interior(field.fraction, b)[i, j]
        end
        return abs(sum(column .* cispi.(-4 .* ((1:n) .- 0.5) ./ n)))
    end
    initial = amplitude()
    for k in 1:steps
        TP.reconstruct!(field)
        TP._freeze_phase_apertures!(field, work)
        al, ag = TP._current_phase_face_apertures!(field)
        for (f, face) in pairs(mesh.faces)
            face.axis == 1 || continue
            sliding.slide[1][f] = al[f] * slip * h
            # no net volume of the slip through a cut face
            sliding.slide[2][f] = al[f] > 0 && ag[f] > 0 ? -al[f] * slip * h : 0.0
        end
        TP._advect_transport_substep!(field, sliding, h, work; sweep_order = isodd(k) ? (1, 2) : (2, 1))
    end
    return amplitude() / initial
end

# A row of cells with the liquid fractions `start` and prescribed volumes through its faces;
# face `k` lies between cells `k` and `k + 1`. Returns the liquid through the faces that the
# limiter leaves, and the fractions after the sliding.
function limited_row(start, liquid, open; mirrored = false)
    n = length(start)
    mesh = periodic_mesh(n)
    field = InterfaceField(mesh, (x, y) -> y - 0.5; lipschitz = 1.5)
    velocity = FaceVelocity(mesh)
    sliding = TP.SlidingPhases((velocity, velocity), mesh)
    work = WYAdvectionWorkspace(field, (velocity, velocity))
    place(k) = mirrored ? n + 1 - k : k
    for (b, block) in pairs(mesh.blocks), i in 1:8, j in 1:8
        center = block.origin .+ ((i, j) .- 0.5) ./ n
        abs(center[2] - 3.5 / n) < 1.0e-12 || continue
        interior(sliding.fraction, b)[i, j] = start[place(round(Int, center[1] * n + 0.5))]
    end
    faces = zeros(Int, n)
    for (f, face) in pairs(mesh.faces)
        face.axis == 1 && abs(face.center[2] - 3.5 / n) < 1.0e-12 || continue
        k = mod1(round(Int, face.center[1] * n), n)
        faces[mirrored ? mod1(n - k, n) : k] = f
    end
    volume, sign = 1 / n^2, mirrored ? -1 : 1
    work.open_flux[faces] .= sign * volume .* open
    work.liquid_flux[faces] .= sign * volume .* liquid
    work.gas_flux[faces] .= work.open_flux[faces] .- work.liquid_flux[faces]
    TP._limit_phase_fluxes!(work, sliding)
    through = sign .* work.liquid_flux[faces] ./ volume
    net = open .- circshift(open, 1)
    return through, start .+ (start .> 0.5) .* net .+ circshift(through, 1) .- through
end

# Fractions after a step as long as its bounds allow, in which cell (4, 4) expands: through
# each of its faces liquid slides out and as much gas in, and besides both phases slide out
# with the volume that the sweeps bring back.
function expanding_cell()
    n, h = 8, 1 / 8
    mesh = periodic_mesh(n)
    field = InterfaceField(mesh, (x, y) -> y - 0.5; lipschitz = 1.5)
    start = fill(0.7, n, n)
    start[4, 2], start[4, 4], start[5, 5], start[4, 6] = 1.0, 0.51, 0.75, 0.5
    interior(field.fraction, 1) .= start
    interior(field.conditional_fraction, 1) .= start
    velocity = (FaceVelocity(mesh), FaceVelocity(mesh))
    sliding = TP.SlidingPhases(velocity, mesh)
    work = WYAdvectionWorkspace(field, velocity)
    TP.reconstruct!(field)
    TP._freeze_phase_apertures!(field, work)
    al, ag = TP._current_phase_face_apertures!(field)
    for (f, face) in pairs(mesh.faces)
        from_cell = face.center .- 3.5h
        sum(abs, from_cell) ≈ h / 2 || continue
        out = sign(sum(from_cell))
        exchange = min(al[f], ag[f]) / 2
        for (p, a, volume) in ((1, al[f], exchange), (2, ag[f], -exchange))
            velocity[p].interior[f] = out * volume / a
            sliding.sweep[p].interior[f] = -out / 8
            sliding.slide[p][f] = out * (volume + a / 8) * h
        end
    end
    dt = min(
        stable_timestep(velocity, work; cfl = 0.5), stable_timestep(sliding.sweep, work; cfl = 0.5),
        0.5 / TP._sliding_rate!(sliding, field)
    )
    TP._advect_transport_substep!(field, sliding, dt, work; sweep_order = (1, 2))
    return interior(field.conditional_fraction, 1)
end

# Largest CFL number of a cell for the sweep velocities of the state prepared by `stable_timestep`.
function interface_cfl(flow, dt)
    state = flow.workspace.two_phase.two_velocity[]
    w, work = state.projection_workspace, state.advection
    mesh = flow.system.two_phase.interface.mesh
    apertures = TP._current_phase_face_apertures!(flow.system.two_phase.interface)
    worst = 0.0
    for cell in 1:ncells(mesh)
        inflow = outflow = 0.0
        for k in work.cell_face_offsets[cell]:(work.cell_face_offsets[cell + 1] - 1), p in 1:2
            f = work.cell_faces[k]
            out = work.cell_face_orientations[k] * apertures[p][f] * w.sliding.sweep[p].interior[f] * mesh.faces[f].area
            outflow += max(out, 0)
            inflow += max(-out, 0)
        end
        volume = mesh.blocks[div(cell - 1, prod(mesh.block_size)) + 1].volume
        worst = max(worst, dt * max(inflow, outflow) / volume)
    end
    return worst
end

@testset "sliding transport: phases slide along the moved interface" begin
    @test moving_wave_amplitude() < 1.3
end

# Cell 3 gives more liquid than it holds, and with that its receiver, cell 4, would give more
# gas than it holds. Cut back one after the other, what the two keep would depend on which of
# them comes first.
@testset "sliding transport: the limiter does not depend on the order of the cells" begin
    start = [0.5, 0.5, 0.2, 0.9, 0.5, 0.5, 0.5, 0.5]
    liquid = [0.0, 0.0, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0]
    (through, fraction), (mirrored, _) = (limited_row(start, liquid, fill(0.4, 8); mirrored) for mirrored in (false, true))
    @test through ≈ mirrored atol = 1.0e-12
    @test all(0 .<= fraction .<= 1)
end

# Twelve almost empty cells pass on liquid that none of them has: that shows from one cell to
# the next. The last one gives to a cell that also contracts by the gas that slides in.
@testset "sliding transport: a cell gives no liquid that it loses by contraction" begin
    start = [fill(0.01, 12); 0.55; 0.2; 0.0; 0.0]
    liquid = [fill(0.4, 12); 0.5; 0.0; 0.0; 0.0]
    open = [fill(0.4, 11); 0.9; 0.5; 0.0; 0.0; 0.0]
    @test all(x -> -1.0e-12 <= x <= 1 + 1.0e-12, last(limited_row(start, liquid, open)))
end

@testset "sliding transport: a cell gives no liquid that the sweeps bring later" begin
    @test all(c -> 0 <= c <= 1, expanding_cell())
end

@testset "sliding transport: the time step bound covers the velocities of the sweeps" begin
    # A drop falls onto a pool: after a few steps the interface moves faster than the phases.
    mesh = BlockTreeMesh(; base_mesh = (32, 32), block_size = (8, 8), periodic = (false, false))
    field = InterfaceField(mesh, (x, y) -> min(hypot(x - 0.5, y - 0.65) - 0.12, y - 0.3); lipschitz = 1.5)
    physics = TwoPhase(field; density = (1.0, 1.0e-3), dynamic_viscosity = (1.0e-3, 1.0e-5), surface_tension = 1.0e-4, gravity = (0.0, -1.0))
    rest = (x, y, t, d) -> 0.0
    flow = FlowSimulation(mesh, physics; velocity_model = layer_model(), boundary = FreeSlip(), velocity = (rest, rest))
    for n in 1:6
        dt = stable_timestep(flow)
        @test interface_cfl(flow, dt) <= 0.45 * (1 + 1.0e-6)
        step!(flow, dt)
    end
end

@testset "sliding transport: the mesh adapts" begin
    mesh = BlockTreeMesh(;
        base_mesh = (8, 8), block_size = (4, 4), max_level = 1, periodic = (true, true),
        adaptation = MeshAdaptationOptions(; coarsen_delay = 0),
    )
    # the default floor rounds a fraction in one of the steps, 4e-11 of the volume
    field = InterfaceField(mesh, (x, y) -> hypot(x - 0.48, y - 0.49) - 0.27; lipschitz = 1, fraction_floor = 1.0e-12)
    physics = TwoPhase(field; density = (1.0, 0.1), dynamic_viscosity = (1.0e-4, 1.0e-5), surface_tension = 0.0)
    criterion = InterpolationErrorIndicator(
        field.fraction; E_refine = 2.0, E_coarsen = 1.0,
        minimum_level = 1, maximum_level = 1, xmax = 0.46, t_end = 0.0035
    )
    speed = ((x, y, t, d) -> d == 1 ? 0.6 : -0.4, (x, y, t, d) -> d == 1 ? 0.2 : -0.4)
    flow = FlowSimulation(mesh, physics; velocity_model = layer_model(), velocity = speed, adaptivity = Adaptivity(; criteria = criterion))
    liquid = integrate(field)
    sizes = map(1:6) do n
        step!(flow, 0.001; tolerance = 1.0e-11)
        ncells(mesh)
    end
    @test length(unique(sizes)) > 1     # refined and coarsened
    @test integrate(field) ≈ liquid atol = 1.0e-12
end

# Refines the left half of the mesh in every other step of length `dt`.
struct Blinking{F} <: AbstractRefinementIndicator
    field::F
    dt::Float64
end
TP._indicator_field(indicator::Blinking) = indicator.field
function TP._refinement_labels_at_time!(labels, indicator::Blinking, time)
    fine = isodd(round(Int, time / indicator.dt))
    for (b, block) in pairs(indicator.field.mesh.blocks)
        labels[b] = fine && block.origin[1] < 0.5 ? :refine : :coarsen
    end
    return labels
end

# Right after a change of the mesh nothing is known about the layers. That must not drive the
# small wet parts: with other inertia at the two ends of a step their velocities grew to five
# times those of the stream in 20 changes, and the energy by 16 %.
@testset "sliding transport: a mesh that changes in every step" begin
    dt, steps = 0.004, 20
    mesh = BlockTreeMesh(;
        base_mesh = (16, 16), block_size = (4, 4), max_level = 1, periodic = (true, false),
        adaptation = MeshAdaptationOptions(; coarsen_delay = 0),
    )
    field = InterfaceField(mesh, (x, y) -> y - 0.51 - 0.02cospi(2x); lipschitz = 1.5)
    flow = FlowSimulation(
        mesh, TwoPhase(field; density = (1.0, 0.1), dynamic_viscosity = (1.0e-4, 1.0e-5), surface_tension = 0.0);
        velocity_model = layer_model(), boundary = FreeSlip(), adaptivity = Adaptivity(; criteria = Blinking(field, dt)),
        velocity = ((x, y, t, d) -> d == 1 ? -1.0 : 0.0, (x, y, t, d) -> d == 1 ? 1.0 : 0.0),
    )
    project!(flow; max_cycles = 500)
    energy() = sum(diagnostic_value(KineticEnergy(), simulation_state(flow)))
    start = energy()
    speeds = map(1:steps) do _
        step!(flow, dt; max_cycles = 500)
        diagnostic_value(MaximumVelocity(), simulation_state(flow))
    end
    @test flow.mesh_updates == steps
    @test maximum(speeds) < 1.3
    @test energy() < 1.01start
end

# Inclined stripes whose phases slide past each other, with corners that are flushed many
# times in a step, and a drop carried obliquely through the mesh.
@testset "sliding transport: cell scalars, $name" for (name, steps) in (("sliding stripes", 8), ("carried drop", 40))
    n, sliding = 16, name == "sliding stripes"
    mesh = periodic_mesh(n)
    level = sliding ? (x, y) -> (0.25 - abs(mod(-x + 2y - 0.02 / n, 1.0) - 0.5)) / sqrt(5) :
        (x, y) -> hypot(x - 0.5, y - 0.5) - 0.23
    field = InterfaceField(mesh, level; lipschitz = 1.5)
    wave = (x, y) -> 1 + 0.5sinpi(4x)
    varying = PhaseScalar(field; liquid = wave, gas = wave)
    constant = PhaseScalar(field; liquid = 3.7, gas = -2.0)
    tangent = (2, 1) ./ sqrt(5)
    velocity = sliding ? ((x, y, t, d) -> -0.5tangent[d], (x, y, t, d) -> 0.5tangent[d]) :
        ntuple(_ -> (x, y, t, d) -> (0.7, 0.3)[d], 2)
    physics = TwoPhase(field; density = (1.0, 0.5), dynamic_viscosity = (1.0e-5, 5.0e-6), scalars = (varying, constant))
    flow = FlowSimulation(mesh, physics; velocity_model = layer_model(), velocity)
    content() = [integrate(q, phase) for q in (varying, constant), phase in (:liquid, :gas)]
    before = content()
    for _ in 1:steps
        step!(flow, stable_timestep(flow); max_cycles = 500)
        fraction = cells(mesh, field.conditional_fraction)
        wet = (fraction .> 0, fraction .< 1)
        @test all(x -> abs(x - 3.7) < 1.0e-10, cells(mesh, constant.liquid)[wet[1]])
        @test all(x -> abs(x + 2.0) < 1.0e-10, cells(mesh, constant.gas)[wet[2]])
        # the sweeps of the bulk are second order and overshoot a little
        @test all(x -> 0.4 < x < 1.6, cells(mesh, varying.liquid)[wet[1]])
        @test all(x -> 0.4 < x < 1.6, cells(mesh, varying.gas)[wet[2]])
    end
    @test content() ≈ before atol = 1.0e-9
end

@testset "sliding transport: two viscous phases are required" begin
    mesh = periodic_mesh(8)
    field = InterfaceField(mesh, (x, y) -> y - 0.5; lipschitz = 1)
    physics = TwoPhase(field; density = (1.0, 0.1), dynamic_viscosity = (0.0, 0.0))
    @test_throws ArgumentError FlowSimulation(mesh, physics; velocity_model = layer_model())
end
end
