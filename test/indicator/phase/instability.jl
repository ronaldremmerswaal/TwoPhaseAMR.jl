using Test, TwoPhaseAMR

const _instability = TwoPhaseAMR._interfacial_instability
const _WATER_AIR = (density = (1000.0, 1.0), sigma = 0.073, g = 9.81)

# Growth rate of linearised potential flow (thesis appendix, Lamb Art. 267),
# maximised over a fine logarithmic wavenumber grid: an independent check of
# the closed forms.
function _sampled_most_unstable(jump, normal_gravity; density, sigma)
    a = sigma * sum(density)
    b = prod(density) * jump^2
    c = normal_gravity * (density[2]^2 - density[1]^2)
    best_rate, best_wavelength = 0.0, NaN
    for k in exp.(range(log(1.0), log(1.0e5); length = 400_001))
        rate = sqrt(max(-k * (a * k^2 - b * k + c), 0.0)) / sum(density)
        rate > best_rate && ((best_rate, best_wavelength) = (rate, 2pi / k))
    end
    return best_wavelength, best_rate
end

@testset "Planar interfacial instability: most unstable wavelength and growth rate" begin
    (; density, sigma, g) = _WATER_AIR
    rho_sum, rho_product = sum(density), prod(density)
    # Kelvin–Helmholtz with capillarity (no gravity): thesis
    # eq. pt2:intro:wavelength and growth rate k U √(ρ_l ρ_g/3)/(ρ_l+ρ_g).
    for jump in (0.5, 4.0, -9.0)
        wavelength, rate, unstable = _instability(jump, 0.0, density, sigma)
        kh_wavelength = 3pi * sigma * rho_sum / (rho_product * jump^2)
        @test unstable
        @test wavelength ≈ kh_wavelength rtol = 1.0e-14
        @test rate ≈ 2pi / kh_wavelength * abs(jump) * sqrt(rho_product / 3) / rho_sum rtol = 1.0e-14
    end
    # Rayleigh–Taylor (heavy liquid above: η points down, g⋅η > 0), no jump.
    wavelength, rate, unstable = _instability(0.0, g, density, sigma)
    rt_wavelength = sqrt(12pi^2 * sigma / ((density[1] - density[2]) * g))
    k = 2pi / rt_wavelength
    c = g * (density[2]^2 - density[1]^2)
    @test unstable
    @test wavelength ≈ rt_wavelength rtol = 1.0e-14
    @test rate ≈ sqrt(-2c * k / 3) / rho_sum rtol = 1.0e-14
    # The same interface with the liquid below is stable without a jump, and
    # a neutral sheet (no jump, no gravity) has no most unstable mode.
    @test isequal(_instability(0.0, -g, density, sigma), (NaN, 0.0, false))
    @test _instability(0.0, 0.0, density, sigma) == (Inf, 0.0, false)
    # Kelvin–Helmholtz against stabilising gravity: thesis eq. lambda_star with
    # λ_RT² < 0, and an independent maximisation of the growth rate.
    critical = (4sigma * g * (density[1] - density[2]) * rho_sum^2 / rho_product^2)^(1 / 4)
    @test critical ≈ 7.3176 rtol = 1.0e-4  # thesis: |[U]| > 7.3 m/s for water and air
    for jump in (8.0, 12.0, -20.0)
        wavelength, rate, unstable = _instability(jump, -g, density, sigma)
        kh_wavelength = 3pi * sigma * rho_sum / (rho_product * jump^2)
        inverse_rt_squared = -(density[2] - density[1]) * -g / (12pi^2 * sigma)
        thesis = inv(
            1 / (2kh_wavelength) + sqrt((1 / (2kh_wavelength))^2 + inverse_rt_squared)
        )
        sampled_wavelength, sampled_rate = _sampled_most_unstable(jump, -g; density, sigma)
        @test unstable
        @test wavelength ≈ thesis rtol = 1.0e-12
        @test wavelength ≈ sampled_wavelength rtol = 1.0e-4
        @test rate ≈ sampled_rate rtol = 1.0e-8
    end
    # No unstable band below the critical jump; at onset the band is the single
    # capillary–gravity wavelength 2π√(σ/(Δρ g)) with vanishing growth rate.
    below = _instability(critical * (1 - 1.0e-6), -g, density, sigma)
    above = _instability(critical * (1 + 1.0e-6), -g, density, sigma)
    onset_wavelength = 2pi * sqrt(sigma / ((density[1] - density[2]) * g))
    @test !below[3] && below[2] == 0
    @test above[3] && 0 < above[2] < 1.0e-2 * _instability(1.1critical, -g, density, sigma)[2]
    @test above[1] ≈ onset_wavelength rtol = 1.0e-3
    # λ_most is real from b² = 3ac on: at (3/4)^(1/4) times the critical jump,
    # where it is √3 times the onset wavelength. Up to the onset D has a local
    # minimum but no unstable band.
    activation = (3 / 4)^(1 / 4) * critical
    @test activation ≈ 6.8098 rtol = 1.0e-4
    @test isnan(_instability(activation * (1 - 1.0e-9), -g, density, sigma)[1])
    wavelength, rate, unstable = _instability(activation * (1 + 1.0e-9), -g, density, sigma)
    @test wavelength ≈ sqrt(3) * onset_wavelength rtol = 1.0e-3
    @test !unstable && rate == 0
    wavelength, rate, unstable = _instability(0.95critical, -g, density, sigma)
    @test onset_wavelength < wavelength < sqrt(3) * onset_wavelength && !unstable && rate == 0
    # Weak destabilising gravity and a jump combine.
    wavelength, rate, unstable = _instability(3.0, 0.3g, density, sigma)
    sampled_wavelength, sampled_rate = _sampled_most_unstable(3.0, 0.3g; density, sigma)
    @test unstable
    @test wavelength ≈ sampled_wavelength rtol = 1.0e-4
    @test rate ≈ sampled_rate rtol = 1.0e-8
end

# The default jump of the sheet cases lies beyond the onset (7.32 m/s), with
# λ_most = 1.64 cm inside the level-2 window [1.25, 2.5) cm of `_sheet_case`.
const _SHEET_JUMP = 7.4
const _SHEET_Y0 = 0.0503

# A horizontal interface at y0 in a periodic channel, the gas moving at
# `profile(x)` relative to the liquid at rest.
function _sheet_case(;
        jump = _SHEET_JUMP, profile = x -> jump, liquid_below = true, max_level = 4,
        gravity = (0.0, -9.81), y0 = _SHEET_Y0, kwargs...,
    )
    mesh = BlockTreeMesh(;
        base_mesh = (16, 16), block_size = (4, 4), extent = (0.1, 0.1),
        periodic = (true, false), max_level,
        adaptation = MeshAdaptationOptions(coarsen_delay = 0),
    )
    levelset = liquid_below ? ((x, y) -> y - y0) : ((x, y) -> y0 - y)
    interface = InterfaceField(mesh, levelset; lipschitz = 1)
    liquid = FaceVelocity(mesh, (x, y, time, axis) -> 0.0)
    gas_velocity = (x, y, time, axis) -> axis == 1 ? profile(x) : 0.0
    gas = FaceVelocity(mesh, gas_velocity)
    indicator = InstabilityRefinementIndicator(
        interface, (liquid, gas); density = _WATER_AIR.density,
        surface_tension = _WATER_AIR.sigma, gravity, kwargs...,
    )
    return (; mesh, interface, liquid, gas, gas_velocity, indicator, levelset, jump, y0)
end

function _adapt_sheet!(case; passes = 8)
    workspace = AMRWorkspace(case.mesh, case.interface, (case.liquid, case.gas))
    for pass in 1:passes
        adapt!(workspace, case.indicator; step = pass, force = true).changed || break
        initialize!(case.interface, case.levelset; lipschitz = 1)
        set_velocities!(case.liquid, (x, y, time, axis) -> 0.0)
        set_velocities!(case.gas, case.gas_velocity)
    end
    return case.mesh
end

_crosses(block, y0) = block.origin[2] <= y0 <= block.origin[2] + block.extent[2]
_sheet_labels(case) = refinement_labels!(Vector{Symbol}(undef, nblocks(case.mesh)), case.indicator)

@testset "Instability refinement resolves the most unstable wavelength" begin
    case = _sheet_case()
    wavelength, _, _ = _instability(case.jump, -9.81, _WATER_AIR.density, _WATER_AIR.sigma)
    labels = _sheet_labels(case)
    for (b, block) in pairs(case.mesh.blocks)
        @test labels[b] == (_crosses(block, case.y0) ? :refine : :coarsen)
    end
    work = case.indicator.work
    @test count(work.active) == 16
    @test all(w -> isnan(w) || w ≈ wavelength, work.wavelength)
    # Eight cells per λ_most need h ≤ λ_most/8: level 2 of h₀ = 1/160.
    @test 8 * (0.1 / 16) / 2^2 <= wavelength < 8 * (0.1 / 16) / 2^1
    mesh = _adapt_sheet!(case)
    interface_levels = [block.key.level for block in mesh.blocks if _crosses(block, case.y0)]
    @test all(==(2), interface_levels)
    @test _sheet_labels(case) == [_crosses(block, case.y0) ? :keep : :coarsen for block in mesh.blocks]
    # Twice as many cells per wavelength need one more level and the maximum
    # level caps the request.
    @test all(==(3), [b.key.level for b in _adapt_sheet!(_sheet_case(; cells_per_wavelength = 16)).blocks if _crosses(b, case.y0)])
    @test all(==(1), [b.key.level for b in _adapt_sheet!(_sheet_case(; maximum_level = 1)).blocks if _crosses(b, case.y0)])
    # On the level-2 sheet N = 4 gives e = 0.38, inside the hysteresis band
    # [coarsen_ratio, 1], and N = 2 gives e = 0.19, which coarsens.
    for (cells, expected) in ((4, :keep), (2, :coarsen))
        other = InstabilityRefinementIndicator(
            case.interface, (case.liquid, case.gas); density = _WATER_AIR.density,
            surface_tension = _WATER_AIR.sigma, gravity = (0.0, -9.81),
            cells_per_wavelength = cells,
        )
        labels = refinement_labels!(Vector{Symbol}(undef, nblocks(mesh)), other)
        @test all(b -> labels[b] == (_crosses(mesh.blocks[b], case.y0) ? expected : :coarsen), eachindex(labels))
    end
end

@testset "Instability estimate on a tilted interface with anisotropic cells" begin
    # Liquid below a line at angle θ on 2:1 cells: η = (-sin θ, cos θ), the
    # tangent τ is η turned by π/2, and the gas moves along -τ at the jump
    # speed plus a normal component that the estimate must ignore.
    theta, speed, normal_speed = 0.3, 7.4, 2.0
    mesh = BlockTreeMesh(;
        base_mesh = (16, 16), block_size = (4, 4), extent = (0.2, 0.1),
        periodic = (false, false), max_level = 1,
    )
    levelset(x, y) = (y - 0.05) * cos(theta) - (x - 0.1) * sin(theta)
    interface = InterfaceField(mesh, levelset; lipschitz = 1)
    liquid = FaceVelocity(mesh, (x, y, time, axis) -> 0.0)
    gas = FaceVelocity(
        mesh, (x, y, time, axis) -> axis == 1 ?
            speed * cos(theta) - normal_speed * sin(theta) :
            speed * sin(theta) + normal_speed * cos(theta),
    )
    indicator = InstabilityRefinementIndicator(
        interface, (liquid, gas); density = _WATER_AIR.density,
        surface_tension = _WATER_AIR.sigma, gravity = (0.0, -9.81),
    )
    refinement_labels!(Vector{Symbol}(undef, nblocks(mesh)), indicator)
    work = indicator.work
    normal_gravity = -9.81 * cos(theta)
    wavelength, _, _ = _instability(-speed, normal_gravity, _WATER_AIR.density, _WATER_AIR.sigma)
    # Interface cells away from the walls, where the PLIC normals are exact.
    nx, ny = mesh.block_size
    interior = [
        (b - 1) * nx * ny + (j - 1) * nx + i for (b, block) in pairs(mesh.blocks), j in 1:ny, i in 1:nx
            if !isnan(work.jump[(b - 1) * nx * ny + (j - 1) * nx + i]) &&
            0.03 < block.origin[1] + (i - 0.5) * block.spacing[1] < 0.17
    ]
    @test length(interior) >= 16
    @test all(index -> isapprox(work.jump[index], -speed; rtol = 1.0e-10), interior)
    @test all(index -> isapprox(work.normal_gravity[index], normal_gravity; rtol = 1.0e-10), interior)
    @test all(index -> isapprox(work.wavelength[index], wavelength; rtol = 1.0e-10), interior)
    @test all(index -> work.active[index], interior)
end

@testset "Instability refinement leaves stable interfaces alone" begin
    labels = Vector{Symbol}(undef, 16)
    # Well below the critical jump gravity and capillarity stabilise every
    # mode and λ_most does not exist.
    stable = _sheet_case(; jump = 5.0)
    @test all(==(:coarsen), refinement_labels!(labels, stable.indicator))
    @test !any(stable.indicator.work.active)
    @test all(isnan, stable.indicator.work.wavelength)
    # Without a jump only the heavy-over-light orientation is unstable.
    @test all(==(:coarsen), refinement_labels!(labels, _sheet_case(; jump = 0.0).indicator))
    overturned = _sheet_case(; jump = 0.0, liquid_below = false)
    @test count(==(:refine), refinement_labels!(labels, overturned.indicator)) == 4
    rt_wavelength = sqrt(12pi^2 * 0.073 / (999 * 9.81))
    @test all(w -> isnan(w) || w ≈ rt_wavelength, overturned.indicator.work.wavelength)
    # A growth-rate floor above the fastest growth ignores the unstable sheet.
    _, rate, _ = _instability(_SHEET_JUMP, -9.81, _WATER_AIR.density, _WATER_AIR.sigma)
    @test count(==(:refine), refinement_labels!(labels, _sheet_case(; minimum_growth_rate = 0.9rate).indicator)) == 4
    @test all(==(:coarsen), refinement_labels!(labels, _sheet_case(; minimum_growth_rate = 1.1rate).indicator))
    # Time window and region restrict the request like the other criteria.
    windowed = _sheet_case(; t_init = 1, t_end = 2)
    @test all(==(:coarsen), refinement_labels!(labels, windowed.indicator; time = 0))
    @test count(==(:refine), refinement_labels!(labels, windowed.indicator; time = 1.5)) == 4
    @test all(==(:coarsen), refinement_labels!(labels, _sheet_case(; ymin = 0.08).indicator))
end

@testset "Instability refinement switches on before the unstable band opens" begin
    # 7 m/s lies between the activation (6.81 m/s) and the onset (7.32 m/s):
    # λ_most is real but no mode grows, and the sheet is refined already.
    labels = Vector{Symbol}(undef, 16)
    case = _sheet_case(; jump = 7.0)
    wavelength, rate, unstable = _instability(7.0, -9.81, _WATER_AIR.density, _WATER_AIR.sigma)
    @test !unstable && rate == 0
    @test count(==(:refine), refinement_labels!(labels, case.indicator)) == 4
    work = case.indicator.work
    @test count(work.active) == 16
    @test all(index -> work.wavelength[index] ≈ wavelength && work.growth_rate[index] == 0, findall(work.active))
    @test all(==(2), [b.key.level for b in _adapt_sheet!(case).blocks if _crosses(b, case.y0)])
    # Any positive growth-rate floor waits for the band.
    @test all(==(:coarsen), refinement_labels!(labels, _sheet_case(; jump = 7.0, minimum_growth_rate = 1.0e-6).indicator))
    @test all(==(:coarsen), refinement_labels!(labels, _sheet_case(; jump = 6.7).indicator))
end

@testset "Instability refinement keeps its minimum level" begin
    for uniform_level in (false, true)
        case = _sheet_case(; jump = 5.0, minimum_level = 1, uniform_level)
        @test all(==(:refine), _sheet_labels(case))
        @test all(block -> block.key.level == 1, _adapt_sheet!(case).blocks)
        @test all(==(:keep), _sheet_labels(case))
    end
end

@testset "Instability refinement ignores drops smaller than the unstable wave" begin
    # Heavy fluid around a light bubble: its upper half is heavy over light,
    # but the Rayleigh–Taylor wave λ_RT = 1/2 does not fit on a bubble of
    # radius 0.06 (|κ|λ_most > 2π), so only the large bubble is refined.
    density, gravity = (1000.0, 1.0), (0.0, -1.0)
    sigma = 0.25 * 999 / (12pi^2)
    @test _instability(0.0, 1.0, density, sigma)[1] ≈ 0.5
    function bubble_labels(radius; kwargs...)
        mesh = BlockTreeMesh(;
            base_mesh = (64, 64), block_size = (8, 8), periodic = (false, false),
            max_level = 1,
        )
        levelset(x, y) = radius - hypot(x - 0.5, y - 0.5)
        interface = InterfaceField(mesh, levelset; lipschitz = 1)
        still = (FaceVelocity(mesh, (x, y, t, a) -> 0.0), FaceVelocity(mesh, (x, y, t, a) -> 0.0))
        indicator = InstabilityRefinementIndicator(
            interface, still; density, surface_tension = sigma, gravity,
            cells_per_wavelength = 64, kwargs...,
        )
        labels = refinement_labels!(Vector{Symbol}(undef, nblocks(mesh)), indicator)
        return labels, indicator.work, mesh
    end
    # With h|κ| = 0.26 the small bubble counts as resolved only for fewer
    # than 3.8 cells per radius; then its wave does not fit.
    labels, work, _ = bubble_labels(0.06; cells_per_radius = 2)
    @test all(==(:coarsen), labels)
    @test any(isfinite, work.wavelength) && !any(work.active)
    # With the default eight cells per radius it is unresolved and skipped.
    labels, work, _ = bubble_labels(0.06)
    @test all(==(:coarsen), labels) && all(isnan, work.wavelength)
    labels, work, mesh = bubble_labels(0.3)
    refined = [mesh.blocks[b] for b in eachindex(labels) if labels[b] == :refine]
    @test !isempty(refined)
    @test all(block -> block.origin[2] >= 0.5, refined)
end

@testset "Instability refinement leaves unresolved interfaces to the curvature criterion" begin
    # A sub-cell liquid drop in gas moving at 20 m/s, where a planar sheet
    # would ask for λ_most ≈ 1.7 mm: the height functions cannot resolve the
    # drop, so the instability criterion does nothing and the curvature
    # criterion refines it.
    mesh = BlockTreeMesh(;
        base_mesh = (16, 16), block_size = (4, 4), extent = (0.1, 0.1),
        periodic = (true, false), max_level = 2,
    )
    h = 0.1 / 16
    levelset(x, y) = hypot(x - 0.0507, y - 0.0498) - 0.6h
    interface = InterfaceField(mesh, levelset; lipschitz = 1)
    liquid = FaceVelocity(mesh, (x, y, time, axis) -> 0.0)
    gas = FaceVelocity(mesh, (x, y, time, axis) -> axis == 1 ? 20.0 : 0.0)
    indicator = InstabilityRefinementIndicator(
        interface, (liquid, gas); density = _WATER_AIR.density,
        surface_tension = _WATER_AIR.sigma, gravity = (0.0, -9.81),
    )
    labels = refinement_labels!(Vector{Symbol}(undef, nblocks(mesh)), indicator)
    @test any(block -> any(c -> 0 < c < 1, interior(interface.conditional_fraction, block)), 1:nblocks(mesh))
    @test all(==(:coarsen), labels)
    @test all(isnan, indicator.work.jump) && !any(indicator.work.active)
    curvature = refinement_labels!(Vector{Symbol}(undef, nblocks(mesh)), CurvatureRefinementIndicator(interface))
    @test count(==(:refine), curvature) >= 1
end

_interface_levels(mesh) = unique(block.key.level for block in mesh.blocks if _crosses(block, _SHEET_Y0))

@testset "Uniform instability level over a patch" begin
    # The jump varies along the sheet, so that per-block levels would differ;
    # the uniform option gives every interface block of the patch one level,
    # that of the smallest λ_most, which the largest jump, 12 m/s at the end of
    # the sheet, sets.
    graded(x) = 8.0 + 40.0 * x
    @test length(_interface_levels(_adapt_sheet!(_sheet_case(; profile = graded)))) > 1
    @test _interface_levels(_adapt_sheet!(_sheet_case(; profile = graded, uniform_level = true))) == [4]
    # Only the first block column (x ≤ 0.025) is unstable. Its patch takes the
    # interface blocks that touch it, the last column through the periodic
    # boundary, and those within `uniform_distance`, here also the third.
    function refined_columns(distance)
        case = _sheet_case(;
            profile = x -> x <= 0.025 ? _SHEET_JUMP : 3.0,
            uniform_level = true, uniform_distance = distance,
        )
        labels = _sheet_labels(case)
        return sort([round(Int, block.origin[1] / 0.025) + 1 for (b, block) in pairs(case.mesh.blocks) if labels[b] == :refine])
    end
    @test refined_columns(0.0) == [1, 2, 4]
    @test refined_columns(0.03) == [1, 2, 3, 4]
    # Two unstable pieces meet at the periodic boundary: the first column
    # (7.2 m/s, λ_most = 1.84 cm) alone needs level 2, the last (8.6 m/s,
    # λ_most = 1.05 cm) level 3, and their common patch gives both level 3.
    pieces(x) = x <= 0.025 || x >= 0.0995 ? 7.2 : x >= 0.075 ? 8.6 : 3.0
    @test 8 * (0.1 / 16) / 2^2 <= _instability(7.2, -9.81, _WATER_AIR.density, _WATER_AIR.sigma)[1]
    mesh = _adapt_sheet!(_sheet_case(; profile = pieces, uniform_level = true))
    ends = [b.key.level for b in mesh.blocks if _crosses(b, _SHEET_Y0) && !(0.025 <= b.origin[1] < 0.075)]
    @test !isempty(ends) && all(==(3), ends)
end

@testset "Instability indicator finds the phase pair of the AMR workspace" begin
    case = _sheet_case()
    single = InstabilityRefinementIndicator(
        case.interface, case.liquid; density = _WATER_AIR.density,
        surface_tension = _WATER_AIR.sigma, gravity = (0.0, -9.81),
    )
    @test_throws ArgumentError refinement_labels!(Vector{Symbol}(undef, nblocks(case.mesh)), single)
    workspace = AMRWorkspace(case.mesh, case.interface, (case.liquid, case.gas))
    @test count(==(:refine), refinement_labels!(workspace, single)) == 4
    # A one-velocity workspace has no pair to resolve.
    shared = AMRWorkspace(case.mesh, case.interface, case.liquid)
    @test_throws ArgumentError refinement_labels!(shared, single)
    physics = TwoPhase(
        case.interface; density = _WATER_AIR.density, dynamic_viscosity = (0.0, 0.0),
        surface_tension = _WATER_AIR.sigma, gravity = (0.0, -9.81),
    )
    from_physics = InstabilityRefinementIndicator(physics, (case.liquid, case.gas))
    @test from_physics.surface_tension == 0.073 && from_physics.gravity == (0.0, -9.81)
    @test refinement_labels!(Vector{Symbol}(undef, nblocks(case.mesh)), from_physics) ==
        refinement_labels!(Vector{Symbol}(undef, nblocks(case.mesh)), case.indicator)
    pair = (case.liquid, case.gas)
    keywords = (; density = _WATER_AIR.density, surface_tension = 0.073)
    @test_throws ArgumentError InstabilityRefinementIndicator(case.interface, pair; density = (1.0, 0.0), surface_tension = 0.073)
    @test_throws ArgumentError InstabilityRefinementIndicator(case.interface, pair; density = _WATER_AIR.density, surface_tension = 0.0)
    @test_throws ArgumentError InstabilityRefinementIndicator(case.interface, pair; keywords..., coarsen_ratio = 0.5)
    @test_throws ArgumentError InstabilityRefinementIndicator(case.interface, pair; keywords..., cells_per_wavelength = 0)
    @test_throws ArgumentError InstabilityRefinementIndicator(case.interface, pair; keywords..., minimum_growth_rate = -1)
    @test_throws ArgumentError InstabilityRefinementIndicator(case.interface, pair; keywords..., maximum_level = 5)
    @test_throws ArgumentError InstabilityRefinementIndicator(case.interface, 1.0; keywords...)
end
