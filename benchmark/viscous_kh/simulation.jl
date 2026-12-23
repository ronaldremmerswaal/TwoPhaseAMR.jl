# One TwoPhaseAMR simulation of a viscous Kelvin–Helmholtz case (see cases.jl).
#
# The interface and velocity are initialised with the t = 0 Orr–Sommerfeld eigenmode
# (amplitude |η̂(0)| = case.amplitude) on the composite error-function base flow. The
# staggered velocities are averages of the exact field over the vertical extent h of
# the face's control volume:
#   one-velocity: mass-weighted mixture average  Σ_π ρ_π ∫_π u_π / Σ_π ρ_π |π|,
#   two-velocity: phase average ∫_π u_π / |π| over the part occupied by phase π.
# The mesh is static: level L within |y| ≤ band of the interface, one level coarser
# per doubling of the distance (2:1 balanced), base 16 × 16 cells on (0,1) × (−½,½).
# With the grid-position offset s the mesh, refinement included, is moved down by
# s·h: the interface, at y = 0, then lies s cells above a grid line (s = 0: on the
# grid line; the walls move with the mesh, to −½ − s·h and ½ − s·h).

"""A compared velocity model: `name` on the command line and in file names,
`label` in the tables."""
struct KHMethod{M}
    name::String
    label::String
    model::M
end

const METHODS = [
    KHMethod("one", "1V", OneVelocityModel()),
    KHMethod("nodrag", "2V no drag", TwoVelocityModel(CMDGFMProjection(), nothing)),
    # the default two-velocity model: CMDGFM with InterphaseDrag() after the
    # mixture viscous step
    KHMethod("drag", "2V drag", TwoVelocityModel()),
]

function kh_method(name)
    index = findfirst(m -> m.name == name, METHODS)
    isnothing(index) && error("unknown method $name (methods: $(join((m.name for m in METHODS), ", ")))")
    return METHODS[index]
end

# Opt-in corrections need case-specific shear parameters, unlike the stock models.
const SHEAR_METHODS = (
    (name = "oracle", label = "2V oracle", mode = :oracle),
    (name = "fit", label = "2V fit", mode = :fit),
)

"The table label of a stock or an opt-in shear method name."
function kh_label(name)
    index = findfirst(m -> m.name == name, METHODS)
    index === nothing || return METHODS[index].label
    index = findfirst(m -> m.name == name, SHEAR_METHODS)
    isnothing(index) && error(
        "unknown method $name (methods: " *
            join((m.name for m in (METHODS..., SHEAR_METHODS...)), ", ") * ")",
    )
    return SHEAR_METHODS[index].label
end

"""
    kh_method(c, name) -> KHMethod

Stock method `name` (`one`, `nodrag`, `drag`) or, for `oracle`/`fit`, the
two-velocity model whose CMDGFM jump inference is corrected by the case's shear
profile. The shear correction closes over `c`, so those methods are built per
case rather than stored in `METHODS`; the ordinary default `InterphaseDrag()` is
kept.
"""
function kh_method(c::KHCase, name)
    index = findfirst(m -> m.name == name, SHEAR_METHODS)
    isnothing(index) && return kh_method(name)
    spec = SHEAR_METHODS[index]
    inference = LinearJumpInference(; correction = KHShearCorrection(c, spec.mode))
    projection = CMDGFMProjection(; jump_inference = inference)
    return KHMethod(spec.name, spec.label, TwoVelocityModel(; pressure_projection = projection))
end

const BASE_CELLS = 16

function build_mesh(c::KHCase, n; offset = 0.0)
    L = round(Int, log2(n / BASE_CELLS))
    2^L * BASE_CELLS == n || throw(ArgumentError("n must be 16·2^L"))
    # (tolerances: with an offset the block bounds carry rounding errors, and the
    # refined blocks must be those of offset 0, moved)
    target(d) = d <= c.band * (1 + 1.0e-9) ? L : max(0, L - ceil(Int, log2(d / c.band) - 1.0e-9))
    shift = offset * WAVELENGTH / n
    refine = (key, origin, extent) -> begin
        y0, y1 = origin[2] + shift, origin[2] + extent[2] + shift   # relative to the grid line y = −shift
        d = y0 <= 1.0e-12 && y1 >= -1.0e-12 ? 0.0 : min(abs(y0), abs(y1))
        key.level < target(d)
    end
    H = c.height
    return BlockTreeMesh(;
        base_mesh = (BASE_CELLS, round(Int, 2H * BASE_CELLS)), block_size = (8, 8),
        origin = (0.0, -H - shift), extent = (WAVELENGTH, 2H),
        periodic = (true, false), max_level = L, refine,
    )
end

"Nodal stream-function data of the eigenmode for fast evaluation of (φ, Dφ) per phase."
struct ModeProfile
    problem::TwoLayerProblem
    nodal::NTuple{2, NTuple{5, Vector{ComplexF64}}}
    eta::ComplexF64
end

function ModeProfile(p::TwoLayerProblem, X)
    nodal = ntuple(2) do phase
        lay = layer(p, phase)
        φ = X[layer_range(p, phase)]
        (φ, lay.D1 * φ, lay.D2 * φ, lay.D3 * φ, lay.D4 * φ)
    end
    return ModeProfile(p, nodal, X[end])
end

"(φ, Dφ) of layer `phase` at y (cubic Taylor extension across y = 0, only used for |y| ≤ |η̂|)."
function streamfunction(m::ModeProfile, phase, y)
    lay = layer(m.problem, phase)
    φ, Dφ, D2φ, D3φ, D4φ = m.nodal[phase]
    if lay.side * y >= 0
        ξ = _imap(min(abs(y), lay.H), lay.H, lay.stretch)
        return chebinterp(lay.ξ, φ, ξ), chebinterp(lay.ξ, Dφ, ξ)
    end
    return φ[end] + y * Dφ[end] + y^2 / 2 * D2φ[end] + y^3 / 6 * D3φ[end],
        Dφ[end] + y * D2φ[end] + y^2 / 2 * D3φ[end] + y^3 / 6 * D4φ[end]
end

"∫_a^b U∞ erf(y/δ) dy."
erf_integral(U∞, δ, a, b) = U∞ * (
    (b * erf(b / δ) + δ / sqrt(pi) * exp(-(b / δ)^2)) -
        (a * erf(a / δ) + δ / sqrt(pi) * exp(-(a / δ)^2))
)

const GAUSS4 = (
    (-0.8611363115940526, 0.34785484513745385), (-0.33998104358485626, 0.6521451548625461),
    (0.33998104358485626, 0.6521451548625461), (0.8611363115940526, 0.34785484513745385),
)

"∫_a^b of velocity component `axis` of phase `phase` at abscissa x (exact base, Gauss perturbation)."
function phase_integral(c::KHCase, m::ModeProfile, phase, axis, x, a, b, resolution)
    b > a || return 0.0
    k = WAVENUMBER
    e = cis(k * x)
    base = base_flow(c)
    total = axis == 1 ? erf_integral(base.U∞[phase], base.δ0[phase], a, b) : 0.0
    pieces = max(1, ceil(Int, (b - a) / resolution))
    w = (b - a) / pieces
    for q in 1:pieces, (s, g) in GAUSS4
        y = a + (q - 0.5) * w + s * w / 2
        φ, Dφ = streamfunction(m, phase, y)
        total += g * w / 2 * (axis == 1 ? real(Dφ * e) : real(-im * k * φ * e))
    end
    return total
end

"Point value of velocity component `axis` of phase `phase` at (x, y)."
function phase_point(c::KHCase, m::ModeProfile, phase, axis, x, y)
    φ, Dφ = streamfunction(m, phase, y)
    e = cis(WAVENUMBER * x)
    axis == 1 || return real(-im * WAVENUMBER * φ * e)
    base = base_flow(c)
    return base.U∞[phase] * erf(y / base.δ0[phase]) + real(Dφ * e)
end

"""
Initial staggered velocity (callback(s) `(x, y, t, axis)`) for `model`; `h` is the
interface cell size (control-volume height of faces near the interface).
"""
function initial_velocity(c::KHCase, m::ModeProfile, model, h)
    η(x) = real(m.eta * cis(WAVENUMBER * x))
    resolution = minimum(initial_thicknesses(c)) / 2
    parts(x, y) = (lo = y - h / 2; hi = y + h / 2; s = clamp(η(x), lo, hi); (lo, s, hi))
    if model isa OneVelocityModel
        ρ = c.density
        return (x, y, t, axis) -> begin
            lo, s, hi = parts(x, y)
            mom = ρ[1] * phase_integral(c, m, 1, axis, x, lo, s, resolution) +
                ρ[2] * phase_integral(c, m, 2, axis, x, s, hi, resolution)
            mom / (ρ[1] * (s - lo) + ρ[2] * (hi - s))
        end
    end
    tiny = 1.0e-9 * h
    function phase_velocity(phase)
        return (x, y, t, axis) -> begin
            lo, s, hi = parts(x, y)
            a, b = phase == 1 ? (lo, s) : (s, hi)
            if b - a > tiny
                return phase_integral(c, m, phase, axis, x, a, b, resolution) / (b - a)
            end
            # phase absent from this control volume: value at the interface (inactive
            # faces are overwritten with NaN by FlowSimulation)
            return phase_point(c, m, phase, axis, x, s)
        end
    end
    return (phase_velocity(1), phase_velocity(2))
end

"Complex Fourier coefficient η̂ (η = Re(η̂ e^{ikx})) from the liquid volume fractions."
function interface_mode(interface, h)
    mesh = interface.mesh
    k = WAVENUMBER
    s = zero(ComplexF64)
    nx, ny = mesh.block_size
    for (b, leaf) in pairs(mesh.blocks)
        dx, dy = leaf.spacing
        f = interior(interface.fraction, b)
        for j in 1:ny, i in 1:nx
            fij = f[i, j]
            iszero(fij) && continue
            x, _ = cellcenter(mesh, b, i, j)
            s += fij * dy * (cis(-k * (x - dx / 2)) - cis(-k * (x + dx / 2))) / (im * k)
        end
    end
    z = k * h / 2
    return 2 / WAVELENGTH * s / (sin(z) / z)^2
end

mutable struct ModeObserver <: AbstractObserver
    h::Float64
    times::Vector{Float64}
    eta::Vector{ComplexF64}
    last_print::Float64
    urange::Vector{Float64}       # extrema over the run of the finite x-velocities
    frange::Vector{Float64}       # extrema over the run of the volume fractions
    infinite::Int                 # number of ±Inf velocity entries seen
    iterations::Int               # Krylov iterations of all projections
    verbose::Bool
end
ModeObserver(h; verbose = true) = ModeObserver(h, Float64[], ComplexF64[], time(), [Inf, -Inf], [Inf, -Inf], 0, 0, verbose)

"Krylov iterations of one projection (CMDGFM statistics or the one-velocity solver's)."
projection_iterations(stats) = hasproperty(stats, :iterations) ? stats.iterations : stats.cycles

function track_bounds!(o::ModeObserver, state)
    fields = state.velocity isa Tuple ? state.velocity : (state.velocity,)
    mesh = state.interface.mesh
    for f in fields, (i, face) in pairs(mesh.faces)
        face.axis == 1 || continue
        u = f.interior[i]
        isinf(u) && (o.infinite += 1)
        isfinite(u) || continue
        o.urange[1] = min(o.urange[1], u)
        o.urange[2] = max(o.urange[2], u)
    end
    for b in eachindex(mesh.blocks)
        fmin, fmax = extrema(interior(state.interface.fraction, b))
        o.frange[1] = min(o.frange[1], fmin)
        o.frange[2] = max(o.frange[2], fmax)
    end
    return nothing
end

function TwoPhaseAMR.observe!(o::ModeObserver, event::Symbol, state, info)
    (event === :initial || event === :step) || return nothing
    push!(o.times, state.time)
    push!(o.eta, interface_mode(state.interface, o.h))
    track_bounds!(o, state)
    event === :step && (o.iterations += projection_iterations(info.projection))
    if o.verbose && time() - o.last_print > 60
        o.last_print = time()
        @printf("    t = %.4f  |η̂| = %.4e\n", state.time, abs(o.eta[end]))
        flush(stdout)
    end
    return nothing
end

"Rows of x-faces: (y, mean u) per phase field; NaN entries (absent phase) are skipped."
function row_profiles(mesh, fields)
    rows = Dict{Float64, Vector{Vector{Float64}}}()
    for (i, face) in pairs(mesh.faces)
        face.axis == 1 || continue
        y = round(face.center[2]; digits = 12)
        acc = get!(() -> [zeros(2) for _ in fields], rows, y)
        for (q, f) in enumerate(fields)
            u = f.interior[i]
            isfinite(u) || continue
            acc[q][1] += face.area * u
            acc[q][2] += face.area
        end
    end
    ys = sort(collect(keys(rows)))
    return ys, [[rows[y][q][2] > 0 ? rows[y][q][1] / rows[y][q][2] : NaN for y in ys] for q in eachindex(fields)]
end

"""
    flow_case(c, model, n; offset = 0) -> (flow, observer)

The flow of case `c` with `model` on the mesh with interface resolution λ/h = n,
the interface `offset` cells above a grid line, initialised with the t = 0
eigenmode, and the observer of its interface mode.
"""
function flow_case(c::KHCase, model, n; offset = 0.0, verbose = true)
    h = WAVELENGTH / n
    p, ω0, X = initial_mode(c)
    mode = ModeProfile(p, X)
    mesh = build_mesh(c, n; offset)
    A0 = c.amplitude
    interface = InterfaceField(mesh, (x, y) -> y - A0 * cos(WAVENUMBER * x); lipschitz = 1)
    physics = TwoPhase(
        interface; density = c.density, dynamic_viscosity = dynamic_viscosities(c),
        surface_tension = surface_tension(c),
    )
    flow = FlowSimulation(
        mesh, physics; velocity_model = model,
        velocity = initial_velocity(c, mode, model, h), boundary = FreeSlip(),
    )
    return flow, ModeObserver(h; verbose)
end

"File label of a run; the interface on the grid line (offset 0) has no suffix."
run_label(c::KHCase, method::KHMethod, n, offset = 0.0) = run_label(c, method.name, n, offset)
run_label(c::KHCase, method::AbstractString, n, offset = 0.0) =
    "$(c.name)_$(method)_n$(n)" * (iszero(offset) ? "" : "_s$(offset)")

"""
    run_case(c, m, n; output, offset = 0, skip_existing = false) -> label

Simulate case `c` with method `m` at λ/h = n, the interface `offset` cells above a
grid line, to the final time and write <output>/runs/<label>.csv (header with
cells, steps, wall time and bounds; time series of η̂) and <label>_profile.csv
(x-averaged tangential velocity per phase at the final time).
"""
function run_case(c::KHCase, m::KHMethod, n; output, offset = 0.0, skip_existing = false)
    runs = joinpath(output, "runs")
    label = run_label(c, m, n, offset)
    if skip_existing && isfile(joinpath(runs, label * ".csv"))
        println("  skip $label (exists)")
        return label
    end
    mkpath(runs)
    flow, observer = flow_case(c, m.model, n; offset)
    cells = ncells(flow.system.mesh)
    @printf("  run %s: %d cells, h = 1/%d, %d thread(s)\n", label, cells, n, Threads.nthreads())
    flush(stdout)
    failure = ""
    steps = 0
    wall = @elapsed try
        result = simulate!(flow, c.final_time; observer)
        steps = result.total_steps
    catch err
        err isa InterruptException && rethrow()
        failure = first(sprint(showerror, err), 300)
        steps = length(observer.times) - 1
        @printf("  FAILED %s: %s\n", label, failure)
    end
    fields = m.model isa OneVelocityModel ? (flow.velocity,) : flow.velocity
    ys, profiles = row_profiles(flow.system.mesh, fields)
    open(joinpath(runs, label * ".csv"), "w") do io
        @printf(
            io, "# case=%s method=%s n=%d offset=%g cells=%d steps=%d wall=%.3f threads=%d iterations=%d umin=%.6g umax=%.6g fmin=%.6g fmax=%.6g infinite=%d failed=%s\n",
            c.name, m.name, n, offset, cells, steps, wall, Threads.nthreads(), observer.iterations,
            observer.urange..., observer.frange..., observer.infinite, isempty(failure) ? "no" : "yes",
        )
        isempty(failure) || println(io, "# failure: ", replace(failure, '\n' => ' '))
        println(io, "t,eta_re,eta_im")
        for (t, e) in zip(observer.times, observer.eta)
            @printf(io, "%.8f,%.12e,%.12e\n", t, real(e), imag(e))
        end
    end
    open(joinpath(runs, label * "_profile.csv"), "w") do io
        println(io, length(fields) == 1 ? "y,u" : "y,u_liquid,u_gas")
        for (r, y) in enumerate(ys)
            println(io, join((y, (pr[r] for pr in profiles)...), ","))
        end
    end
    @printf("  done %s: %d steps, %.1f s, |η̂(T)| = %.5e\n", label, steps, wall, abs(observer.eta[end]))
    flush(stdout)
    return label
end
