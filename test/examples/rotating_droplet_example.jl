using Test, TwoPhaseAMR

include(joinpath(@__DIR__, "..", "..", "examples", "14_rotating_droplet", "circular_kh.jl"))

@testset "Circular vortex sheet: pressure balance and limiting cases" begin
    R, U, σ = 0.7, 1.3, 0.04
    Ω = U / R
    for density in ((1.2, 0.17), (0.5, 0.5), (1.0, 0.0)), m in (1, 2, 3, 8)
        ρi, ρo = density
        for ω in CircularKH.frequencies(m, R, U, density, σ)
            # Unit radial displacement; Eulerian pressure traces from the
            # tangential momentum equations and the displaced base pressure.
            δ = ω - m * Ω
            pi′ = ρi * R / m * δ * (δ + 2Ω)
            po′ = -ρo * R / m * ω^2
            @test pi′ - po′ + ρi * Ω^2 * R ≈ σ * (m^2 - 1) / R^2 atol = 2.0e-13
        end
        resting = CircularKH.frequencies(m, R, 0.0, density, σ)
        capillary = sqrt(σ * m * (m^2 - 1) / (sum(density) * R^3))
        @test all(isapprox.(resting, (capillary, -capillary)))
    end
    density = (1.0, 0.5)
    @test CircularKH.frequencies(1, R, U, density, σ) == (0, 0)
    # Hold the dimensional wavelength, rim speed, densities and σ fixed.
    # Curvature corrections are O(1/m); check both real and complex roots.
    for k in (2.0, 32.0)
        S = sum(density)
        split = sqrt(complex(σ * k^3 / S - prod(density) * (k * U / S)^2))
        planar = (density[1] * k * U / S) .+ (split, -split)
        m = 10^7
        @test all(isapprox.(CircularKH.frequencies(m, m / k, U, density, σ), planar; rtol = 4.0e-7))
    end
end

@testset "Circular vortex sheet: instability threshold and fastest integer" begin
    density = (1.0, 0.5)
    @test CircularKH.critical_weber(2, density) == 4.5
    @test isnothing(CircularKH.fastest_mode(1, 1, density, 1 / 4.5))
    @test CircularKH.fastest_mode(1, 1, density, 1 / 15) == 4
    for density in ((1.0, 0.0), (1.0, 0.2), (1.0, 4.0)), W in (3.0, 7.3, 19.0, 43.0)
        rates = [imag(first(CircularKH.frequencies(m, 1, 1, density, 1 / W))) for m in 2:64]
        expected = maximum(rates) > 0 ? argmax(rates) + 1 : nothing
        @test CircularKH.fastest_mode(1, 1, density, 1 / W) === expected
    end
end

@testset "Circular vortex sheet: comparison with the author's MATLAB discriminant" begin
    R, ρi, ρo, σ = 0.3, 0.5, 0.5, 0.05
    U = 2pi * R
    W, q = ρi * U^2 * R / σ, ρo / ρi
    for m in (1, 2, 3, 4, 8)
        λ = 2pi * R / m
        # Direct port of dispersion.m, line 16, before either correction.
        matlab = (1 - λ / (2pi * R))^2 - (1 + q) *
            ((1 - λ / (pi * R)) - 2pi * σ / (ρi * U^2 * λ))
        for ω in CircularKH.frequencies(m, R, U, (ρi, ρo), σ)
            c = ω * R / m
            actual = ((1 + q) * c / U - (1 - 1 / m))^2
            @test actual ≈ matlab - (1 + q) * (1 + 1 / W) / m atol = 2.0e-14
        end
    end
end

@testset "Rotating droplet: growth and rotation of the seeded radius mode" begin
    example = load_example(:rotating_droplet)
    m, T = 3, 0.4
    run = call_example(example, :run_example; mode = m, cells_per_radius = 8, final_time = T)
    h = diagnostic_history(run.flow, :amplitude)
    @test run.result.time ≈ T
    @test run.result.pressure.converged
    # The unperturbed disk and a fourfold grid imprint have no third mode.
    # The complex coefficient checks the measured growth AND propagation
    # direction; neither absolute radius nor a standing wave passes this test.
    z = Base.invokelatest(example.radius_mode, run.flow.interface, m)
    reference = 0.01 * cispi(1 / 4) * exp(-im * run.frequency * T)
    @test first(h.values) ≈ 0.01 rtol = 0.06
    @test z ≈ reference rtol = 0.15
    @test Base.invokelatest(example.fitted_growth, h; from = 0.1) ≈ imag(run.frequency) rtol = 0.3
end
