# Linear reference of the viscous Kelvin–Helmholtz cases and the verification of the
# Orr–Sommerfeld solver against published values (see README.md, "Reference").

const REFERENCE_DT = 2.5e-3       # Radau IIA step of the reference IVP
const REFERENCE_OUTPUT_DT = 5.0e-3

reference_path(output, c::KHCase) = joinpath(output, "reference", "$(c.name).csv")

function write_reference(path, times, eta)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "t,eta_re,eta_im")
        for (t, η) in zip(times, eta)
            @printf(io, "%.6f,%.12e,%.12e\n", t, real(η), imag(η))
        end
    end
    return path
end

function read_reference(path)
    t, η = Float64[], ComplexF64[]
    for line in Iterators.drop(eachline(path), 1)
        a = parse.(Float64, split(line, ','))
        push!(t, a[1])
        push!(η, complex(a[2], a[3]))
    end
    return (; t, η)
end

"""
    case_reference(c; output, checks=false, io=stdout) -> (; t, η)

Complex interface amplitude η̂(t) of the linear initial-value reference of case `c`,
cached in `<output>/reference/<case>.csv`. With `checks` the reference is recomputed
and its discretisation is checked: half the time step, 20 more collocation nodes per
layer, and the frozen-base integration of the t = 0 eigenmode against exp(−iω0 t);
the quasi-steady eigenvalues document the effect of the diffusing base flow.
"""
function case_reference(c::KHCase; output, checks = false, io = stdout)
    path = reference_path(output, c)
    !checks && isfile(path) && return read_reference(path)
    T = c.final_time
    times = collect(0:REFERENCE_OUTPUT_DT:T)
    N, β = c.collocation
    ref = reference_history(c; times, N, stretch = β, dt = REFERENCE_DT)
    write_reference(path, times, ref.eta)
    sheet = vortex_sheet_frequency(c)
    @printf(
        io, "%s: ρ = %s, ν = %s, δ0 = %s, U∞ = %s, σ = %.6g, T = %g, |η̂(0)| = %g\n",
        c.name, c.density, kinematic_viscosities(c), initial_thicknesses(c), far_velocities(c),
        surface_tension(c), T, c.amplitude,
    )
    @printf(io, "  vortex sheet (Lamb):    ω = %+.6f %+.6fi\n", real(sheet), imag(sheet))
    @printf(io, "  OS eigenvalue at t = 0: ω = %+.6f %+.6fi\n", real(ref.ω0), imag(ref.ω0))
    @printf(io, "  IVP: |η̂(T)|/|η̂(0)| = %.5f, phase(T) = %+.5f rad\n", abs(ref.eta[end]) / c.amplitude, angle(ref.eta[end] / ref.eta[1]))
    if checks
        for t in range(0, T; length = 5)
            ω, _ = leading_mode(ref.problem, base_flow(c); t)
            @printf(
                io, "  quasi-steady OS at t = %.3f (δ_g = %.5f): ω = %+.6f %+.6fi\n", t,
                thickness(base_flow(c), 2, t), real(ω), imag(ω),
            )
        end
        rel(chk) = maximum(abs.(ref.eta .- chk.eta) ./ abs.(chk.eta))
        half_step = reference_history(c; times, N, stretch = β, dt = REFERENCE_DT / 2)
        more_nodes = reference_history(c; times, N = N + 20, stretch = β, dt = REFERENCE_DT)
        @printf(io, "  IVP time-step check (dt/2): max_t |Δη̂|/|η̂| = %.2e\n", rel(half_step))
        @printf(io, "  IVP collocation check (N + 20): max_t |Δη̂|/|η̂| = %.2e\n", rel(more_nodes))
        p, ω0, X0 = initial_mode(c)
        frozen = integrate(p, base_flow(c; diffusing = false), X0, [T]; dt = REFERENCE_DT)[end, 1]
        @printf(io, "  Radau IIA frozen-base check: |η̂(T)/(η̂(0)e^{-iω0 T}) − 1| = %.2e\n", abs(frozen / (X0[end] * exp(-im * ω0 * T)) - 1))
    end
    flush(io)
    return (; t = times, η = ref.eta)
end

# ---------------------------------------------------------------- verification

"Plane Poiseuille flow, Re = 10⁴, α = 1, as two identical layers (Orszag 1971)."
function poiseuille_wave_speed(N)
    base = FunctionBaseFlow((s, y, t) -> (1 - y^2, -2y, -2.0))
    lay(s) = Layer(s, N, 1.0; density = 1.0, viscosity = 1.0e-4)
    p = TwoLayerProblem(; liquid = lay(-1), gas = lay(1), wavenumber = 1.0, wall = :no_slip)
    ω, _ = eigenmodes(p, base)
    c = ω ./ p.wavenumber
    return c[argmin(abs.(c .- (0.2375 + 0.0037im)))]
end

"""Bagué et al. (2010), Tables I/II: composite erf profile, δ_l = δ_g = 1, U_g = 1,
no-slip walls at L = 6δ, Re_g = 2000; leading ω at α δ_g = π/2 (α c_i = Im ω)."""
function bague_frequency(case, N; α = pi / 2, stretch = 0.0)
    r, m, We_g = case === :A ? (1.0, 0.1, Inf) : case === :B ? (1.0, 0.1, 10.0) :
        case === :C ? (0.1, 0.99, Inf) : (0.1, 0.99, 10.0)
    ρg, μg = 1.0, 1 / 2000
    ρl, μl = ρg / r, μg / m
    σ = isinf(We_g) ? 0.0 : ρg / We_g
    base = ErfBaseFlow(; U∞ = (m, 1.0), δ0 = (1.0, 1.0), ν = (μl / ρl, μg / ρg), diffusing = false)
    p = TwoLayerProblem(;
        liquid = Layer(-1, N, 6.0; stretch, density = ρl, viscosity = μl),
        gas = Layer(1, N, 6.0; stretch, density = ρg, viscosity = μg),
        wavenumber = α, surface_tension = σ, wall = :no_slip,
    )
    ω, _ = leading_mode(p, base)
    return ω
end

"""Lamb (1932, §§267–268): vortex sheet with capillarity and gravity between free-slip
walls at |y| = H, ρ_l(ω − kU_l)² + ρ_g(ω − kU_g)² = (σk³ + gk(ρ_l − ρ_g)) tanh kH."""
function lamb_frequency(; ρ, U, σ, g = 0.0, H = 0.5)
    k = 2pi
    a = sum(ρ)
    b = -2k * (ρ[1] * U[1] + ρ[2] * U[2])
    c = k^2 * (ρ[1] * U[1]^2 + ρ[2] * U[2]^2) - (σ * k^3 + g * k * (ρ[1] - ρ[2])) * tanh(k * H)
    d = sqrt(complex(b^2 - 4a * c))
    return (-b + d) / 2a
end

"OS eigenvalue nearest to Lamb's for a frozen erf layer of thickness δ (both phases ν)."
function thin_layer_frequency(; ρ, U, σ, g = 0.0, δ, ν, N = 100, β = 2.0, H = 0.5)
    base = ErfBaseFlow(; U∞ = (-U[1], U[2]), δ0 = (δ, δ), ν = (ν, ν), diffusing = false)
    p = TwoLayerProblem(;
        liquid = Layer(-1, N, H; stretch = β, density = ρ[1], viscosity = ρ[1] * ν),
        gas = Layer(1, N, H; stretch = β, density = ρ[2], viscosity = ρ[2] * ν),
        wavenumber = 2pi, surface_tension = σ, gravity = g, wall = :free_slip,
    )
    ω, _ = eigenmodes(p, base)
    exact = lamb_frequency(; ρ, U, σ, g, H)
    return exact, ω[argmin(abs.(ω .- exact))]
end

"""
    verify_reference(io) -> Vector of (check, published, computed)

Checks of the Orr–Sommerfeld solver against published values: Orszag's plane
Poiseuille eigenvalue, Bagué et al.'s two-fluid mixing layers A–D and Lamb's
inviscid limits. Prints the detailed values to `io` and returns the summary rows.
"""
function verify_reference(io)
    rows = Tuple{String, String, String}[]
    println(io, "1. Plane Poiseuille, Re = 1e4, α = 1 (Orszag 1971: c = 0.23752649 + 0.00373967i)")
    for N in (40, 60, 80)
        c = poiseuille_wave_speed(N)
        @printf(io, "  N = %3d per layer: c = %.8f %+.8fi\n", N, real(c), imag(c))
        N == 60 && push!(
            rows, (
                "plane Poiseuille Re = 1e4, α = 1, two identical layers (Orszag 1971), c",
                "0.23752649 + 0.00373967i", @sprintf("%.8f %+.8fi", real(c), imag(c)),
            ),
        )
    end
    println(io, "\n2. Bagué et al. 2010, growth rate α c_i δ_g/U_g at αδ_g = π/2, L = 6δ")
    published = Dict(:A => 0.1087018, :B => 0.0937734, :C => 0.200692, :D => 0.188538)
    for case in (:A, :B, :C, :D)
        values = Float64[]   # N ≥ 100
        for (N, β) in ((70, 0.0), (100, 0.0), (70, 3.0), (100, 3.0), (130, 3.0))
            ω = bague_frequency(case, N; stretch = β)
            @printf(io, "  case %s N = %3d β = %.0f: α c_i = %.8f  (α c_r = %+.8f)\n", case, N, β, imag(ω), real(ω))
            N >= 100 && push!(values, imag(ω))
        end
        # A, B: N = 100 without stretching; C, D: spread over N ≥ 100 (collocation
        # round-off, as reported by Bagué et al.)
        computed = case in (:A, :B) ? @sprintf("%.7f", values[1]) :
            @sprintf("%.5f–%.5f", extrema(values)...)
        push!(rows, ("Bagué et al. (2010) Table II case $case, α c_i", string(published[case]), computed))
    end
    println(io, "\n3a. No shear, ν = 1e-6 (Lamb: neutral capillary wave, unstable RT); difference = viscous damping")
    for (label, kw) in (
            ("capillary wave, ρ_l/ρ_g = 10", (; ρ = (1.0, 0.1), U = (0.0, 0.0), σ = 0.01)),
            ("Rayleigh–Taylor, heavy on top", (; ρ = (1.0, 0.1), U = (0.0, 0.0), σ = 0.001, g = -1.0)),
        )
        exact, found = thin_layer_frequency(; kw..., δ = 0.01, ν = 1.0e-6, β = 0.0)
        @printf(io, "  %-32s Lamb ω = %+.6f %+.6fi   OS ω = %+.6f %+.6fi\n", label, real(exact), imag(exact), real(found), imag(found))
        push!(
            rows, (
                "$label, ν = 1e-6 (Lamb), ω", @sprintf("%+.5f %+.5fi", real(exact), imag(exact)),
                @sprintf("%+.5f %+.5fi", real(found), imag(found)),
            ),
        )
    end
    println(io, "\n3b. Shear layer δ → 0 at Re_δ = 2000, We = 2 (Lamb vortex sheet as the limit)")
    for (label, kw) in (
            ("ρ_l/ρ_g = 1", (; ρ = (1.0, 1.0), U = (-0.5, 0.5), σ = 1 / (8pi))),
            ("ρ_l/ρ_g = 10", (; ρ = (1.0, 0.1), U = (-0.5, 0.5), σ = 0.1 / 1.1 / (4pi))),
        )
        for δ in (1 / 32, 1 / 64, 1 / 128, 1 / 256), (N, β) in ((100, 2.0), (120, 3.0))
            exact, found = thin_layer_frequency(; kw..., δ, ν = δ / 2000, N, β)
            @printf(
                io, "  %s kδ = %.4f N = %d β = %g: OS ω = %+.5f %+.5fi   (Lamb %+.5f %+.5fi)\n",
                label, 2pi * δ, N, β, real(found), imag(found), real(exact), imag(exact),
            )
        end
    end
    flush(io)
    return rows
end
