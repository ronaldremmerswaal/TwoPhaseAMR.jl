"""
Per-cell values of the last [`InstabilityRefinementIndicator`](@ref)
evaluation, indexed like `visualization_values` (block-major, then `j`, then
`i`) and `NaN` outside resolved interface cells: `jump` and `normal_gravity`
of the local vortex sheet, `wavelength` its most unstable wavelength (`NaN`
also where that does not exist) and `growth_rate` the linear growth rate of
that wavelength (zero where no unstable band exists). `active` marks the cells
that request resolution.
"""
mutable struct InstabilityWorkspace{T}
    liquid::CenteredVelocityWorkspace{T}
    gas::CenteredVelocityWorkspace{T}
    jump::Vector{T}
    normal_gravity::Vector{T}
    wavelength::Vector{T}
    growth_rate::Vector{T}
    active::Vector{Bool}
    block_wavelength::Vector{T}
    interface_block::Vector{Bool}
end

InstabilityWorkspace(::Type{T}) where {T} = InstabilityWorkspace(
    CenteredVelocityWorkspace(T), CenteredVelocityWorkspace(T),
    T[], T[], T[], T[], Bool[], T[], Bool[],
)

"""
    InstabilityRefinementIndicator(interface, velocity; density, surface_tension,
        gravity=(0, 0), cells_per_wavelength=8, coarsen_ratio=1/3,
        cells_per_radius=8, minimum_growth_rate=0, uniform_level=false,
        uniform_distance=0, minimum_level=0,
        maximum_level=interface.mesh.max_level, t_init=-Inf, t_end=Inf,
        xmin=-Inf, xmax=Inf, ymin=-Inf, ymax=Inf)
    InstabilityRefinementIndicator(physics::TwoPhase, velocity; kwargs...)

Resolve the most unstable wavelength of the interface, `λ_most`, with
`cells_per_wavelength` cells: the thesis' λ_most-AMR (criterion
"Instability"). `velocity` is the `(liquid, gas)` pair of a two-velocity flow,
or one of its phase velocities when the pair is registered with `interface`
in the AMR workspace, as `FlowSimulation` does. One velocity has no jump at
the interface; use [`VorticityRefinementIndicator`](@ref) there. The
`TwoPhase` form takes `density`, `surface_tension` and `gravity` from
`physics`.

The criterion considers the open cells with `0 < conditional fraction < 1`
whose interface is resolved in the sense of
[`CurvatureRefinementIndicator`](@ref) with the same `cells_per_radius`: a
valid LHF stencil, no filament, a finite curvature `κ` and
`max(dx, dy) |κ| cells_per_radius <= 1`. Unresolved interfaces, such as
sub-cell drops, cannot trigger wavelength-based refinement; resolving them is
the curvature criterion's task. Each considered cell is a planar vortex
sheet with unit normal `η` (PLIC normal, from liquid into gas), tangential velocity jump
`U = (u_gas - u_liquid)⋅τ` of the cell-centred phase velocities and normal
gravity `g_η = g⋅η`. Linearised potential flow gives the growth rate
`s(k) = sqrt(max(0, -D(k)))/(ρ_l+ρ_g)` of a mode with wavenumber `k`, with
`D(k) = a k^3 - b k^2 + c k`, `a = σ(ρ_l+ρ_g)`, `b = ρ_l ρ_g U^2` and
`c = g_η (ρ_g^2 - ρ_l^2)`. The larger stationary wavenumber of `D`,
`k_most = (b + sqrt(b^2 - 3ac))/(3a)`, gives `λ_most = 2π/k_most`. The
wavelength is finite if `c < 0` or `b^2 >= 3ac` with `k_most > 0`. This is
the Kelvin–Helmholtz wavelength `3πσ(ρ_l+ρ_g)/(ρ_l ρ_g U^2)` for `c = 0`
and nonzero jump, and the Rayleigh–Taylor wavelength for `U = 0` and
`c < 0` (heavy fluid on top). A cell is *active* if `λ_most` is finite,
its growth rate `s(k_most)` is at least `minimum_growth_rate`, and the wave
fits on the interface, `|κ| λ_most <= 2π` (the planar analysis does not apply
to drops and bubbles smaller than the wave). The active cells of a block give
`e = cells_per_wavelength * max(dx, dy) / λ_most` (largest over the block);
the block refines if `e > 1` and coarsens if `e < coarsen_ratio`
(`0 < 2coarsen_ratio < 1` provides hysteresis) or if it holds no active cell.

Activation: modes grow only in an unstable band, `D(k) < 0` for some `k > 0`,
which exists if `c < 0` or `b^2 > 4ac`. Against stabilising gravity the band
opens at zero growth rate at `k_most`, but the criterion switches on earlier:
at `(3/4)^(1/4) ≈ 0.93` times the critical jump
(water and air: 6.8 instead of 7.3 m/s), requesting `√3` times the onset
wavelength `2π sqrt(σ/(|g_η| (ρ_l - ρ_g)))`. The mesh follows the request one
level per adaptation: without destabilising gravity and with time steps
limited by the jump at CFL number `C`, an adaptation interval of `n` steps
lets the resolved mode grow by at most
`4πnC sqrt(ρ_l ρ_g/3)/(cells_per_wavelength (ρ_l+ρ_g))` e-folds, 0.06 for
water and air with `n = 5`, `C = 0.45` and eight cells per wavelength, but 0.9
at a density ratio of 3, where a shorter `update_interval` keeps the mesh in
step. A positive `minimum_growth_rate = G/T` restricts the refinement to cells
whose fastest mode e-folds at least `G` times within a horizon `T`, such as
the remaining time to an impact; as the growth rate rises like the square root
of the jump's excess over the onset (water and air: 18 s⁻¹ at 2 % above it),
such a floor delays the activation past the onset.
The activation has no hysteresis, since below `b^2 = 3ac` no wavelength is
left to resolve: blocks released by a jump that falls back below it coarsen
once the mesh's `coarsen_delay` has passed.

With `uniform_level = true`, connect each block containing an active cell to
blocks holding a considered interface cell within `uniform_distance`
(distance between block rectangles, including across periodic boundaries).
Each resulting patch requests a common level set by its smallest `λ_most`
with the same thresholds; it keeps its finest current level while that level
lies within them. This avoids level transitions through the unstable part of
the interface (such transitions perturbed the solution in the thesis).

The gravity is the static one: an accelerating interface (a free-falling
jet) feels `g - a`, so the Rayleigh–Taylor part overestimates the instability
there. The criterion is active for `t_init <= time <= t_end`, enforces its
level bounds independently of the estimate, and requests `:coarsen` outside
the closed spatial region.
"""
struct InstabilityRefinementIndicator{F <: InterfaceField, V, T} <:
    AbstractRefinementIndicator
    field::F
    velocity::V
    density::NTuple{2, T}
    surface_tension::T
    gravity::NTuple{2, T}
    cells_per_wavelength::T
    coarsen_ratio::T
    cells_per_radius::T
    minimum_growth_rate::T
    uniform_level::Bool
    uniform_distance::T
    minimum_level::Int
    maximum_level::Int
    t_init::T
    t_end::T
    region::NTuple{4, T}
    work::InstabilityWorkspace{T}
end

function InstabilityRefinementIndicator(
        field::InterfaceField{T}, velocity; density, surface_tension,
        gravity = (0, 0), cells_per_wavelength = 8, coarsen_ratio = 1 / 3,
        cells_per_radius = 8, minimum_growth_rate = 0, uniform_level = false,
        uniform_distance = 0,
        minimum_level = 0, maximum_level = field.mesh.max_level,
        t_init = -Inf, t_end = Inf,
        xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf,
    ) where {T}
    velocity isa FaceVelocity || velocity isa TwoPhaseVelocity || throw(
        ArgumentError("velocity must be a (liquid, gas) pair or one of its phase velocities")
    )
    phases = velocity isa FaceVelocity ? (velocity,) : velocity
    all(phase -> phase.mesh === field.mesh, phases) ||
        throw(ArgumentError("instability velocity and interface must share a mesh"))
    density isa Tuple && length(density) == 2 &&
        all(rho -> rho isa Real && isfinite(rho) && rho > 0, density) ||
        throw(ArgumentError("density must be a (liquid, gas) tuple of finite positive values"))
    surface_tension isa Real && isfinite(surface_tension) && surface_tension > 0 ||
        throw(ArgumentError("surface_tension must be finite and positive: without it no wavelength is most unstable"))
    gravity isa Tuple && length(gravity) == 2 &&
        all(g -> g isa Real && isfinite(g), gravity) ||
        throw(ArgumentError("gravity must be a two-tuple of finite values"))
    isfinite(cells_per_wavelength) && cells_per_wavelength > 0 ||
        throw(ArgumentError("cells_per_wavelength must be finite and positive"))
    isfinite(coarsen_ratio) && 0 < 2coarsen_ratio < 1 ||
        throw(ArgumentError("coarsen_ratio must satisfy 0 < 2coarsen_ratio < 1"))
    isfinite(cells_per_radius) && cells_per_radius > 0 ||
        throw(ArgumentError("cells_per_radius must be finite and positive"))
    isfinite(minimum_growth_rate) && minimum_growth_rate >= 0 ||
        throw(ArgumentError("minimum_growth_rate must be finite and nonnegative"))
    uniform_level isa Bool || throw(ArgumentError("uniform_level must be a Bool"))
    isfinite(uniform_distance) && uniform_distance >= 0 ||
        throw(ArgumentError("uniform_distance must be finite and nonnegative"))
    lower_level, upper_level = _refinement_levels(field.mesh, minimum_level, maximum_level)
    start_time, end_time = _refinement_window(T, t_init, t_end)
    return InstabilityRefinementIndicator(
        field, velocity, T.(density), T(surface_tension), T.(gravity),
        T(cells_per_wavelength), T(coarsen_ratio), T(cells_per_radius),
        T(minimum_growth_rate),
        uniform_level, T(uniform_distance), lower_level, upper_level,
        start_time, end_time, _refinement_region(T, xmin, xmax, ymin, ymax),
        InstabilityWorkspace(T),
    )
end

InstabilityRefinementIndicator(physics::TwoPhase, velocity; kwargs...) =
    InstabilityRefinementIndicator(
    physics.interface, velocity; density = physics.density,
    surface_tension = physics.surface_tension.coefficient,
    gravity = physics.gravity, kwargs...,
)

_indicator_field(indicator::InstabilityRefinementIndicator) = indicator.field

"""
    _interfacial_instability(jump, normal_gravity, density, surface_tension)

Linear stability of a planar vortex sheet between liquid and gas with
tangential velocity jump `jump`, normal gravity `normal_gravity = g⋅η` (`η`
from liquid into gas), `density = (ρ_l, ρ_g)` and `surface_tension > 0`
(thesis, appendix "Linear stability analysis"). Returns
`(wavelength, growth_rate, unstable)`: the most unstable wavelength `2π/k_most`
(`NaN` if `D'` has no real root, `Inf` if the sheet is neutral), the growth
rate of that mode (zero unless `unstable`) and whether an unstable band
exists.
"""
@inline function _interfacial_instability(jump, normal_gravity, density, surface_tension)
    rho_liquid, rho_gas = density
    rho_sum = rho_liquid + rho_gas
    a = surface_tension * rho_sum
    b = rho_liquid * rho_gas * jump^2
    c = normal_gravity * (rho_gas^2 - rho_liquid^2)
    T = typeof(a * b * c)
    unstable = c < 0 || (b > 0 && b^2 > 4a * c)
    discriminant = b^2 - 3a * c
    discriminant < 0 && return (T(NaN), zero(T), false)
    k = (b + sqrt(discriminant)) / (3a)
    k > 0 || return (T(Inf), zero(T), false)
    dispersion = k * ((a * k - b) * k + c)
    growth = unstable ? sqrt(max(-dispersion, zero(T))) / rho_sum : zero(T)
    return (T(2pi) / k, growth, unstable)
end

# Unit normal of a cell's PLIC plane in physical coordinates, from liquid into
# gas: the stored normal is given in cell-local coordinates.
@inline function _physical_normal(normal_x, normal_y, (dx, dy))
    mx, my = normal_x / dx, normal_y / dy
    magnitude = hypot(mx, my)
    return mx / magnitude, my / magnitude
end

# Tangential velocity jump `(du, dv)⋅τ` and normal gravity `g⋅η` of the vortex
# sheet with unit normal `η` (from liquid into gas); `τ` is `η` turned by π/2.
@inline _vortex_sheet(du, dv, (ex, ey), gravity) =
    (dv * ex - du * ey, gravity[1] * ex + gravity[2] * ey)

# Whether a resolved interface cell requests its `λ_most`: the wavelength is
# real, its growth rate reaches the floor and the wave fits on the interface.
@inline _instability_requested(wavelength, growth_rate, curvature, minimum_growth_rate) =
    isfinite(wavelength) && growth_rate >= minimum_growth_rate &&
    abs(curvature) * wavelength <= 2pi

function refinement_labels!(
        labels::AbstractVector{Symbol},
        indicator::InstabilityRefinementIndicator;
        time = 0, velocity = indicator.velocity,
    )
    mesh = indicator.field.mesh
    length(labels) == nblocks(mesh) ||
        throw(DimensionMismatch("one label is required per block"))
    if !_indicator_active(indicator, time)
        fill!(labels, :coarsen)
        return labels
    end
    velocity isa TwoPhaseVelocity || throw(
        ArgumentError(
            "InstabilityRefinementIndicator needs both phase velocities: pass the (liquid, gas) pair or register it with the interface in the AMR workspace"
        )
    )
    _instability_cell_values!(indicator, velocity[1], velocity[2])
    if indicator.uniform_level
        _uniform_instability_labels!(labels, indicator)
    else
        _instability_block_labels!(labels, indicator)
    end
    return _apply_refinement_region!(labels, indicator)
end

_refinement_labels_at_time!(
    labels, indicator::InstabilityRefinementIndicator, time
) = refinement_labels!(labels, indicator; time)

function _adaptive_refinement_labels!(
        workspace, indicator::InstabilityRefinementIndicator, time
    )
    velocity = indicator.velocity
    if velocity isa FaceVelocity
        for (liquid, gas, interface) in workspace.phase_velocities
            interface === indicator.field || continue
            (velocity === liquid || velocity === gas) || continue
            velocity = (liquid, gas)
            break
        end
    end
    return refinement_labels!(workspace.indicator_labels, indicator; time, velocity)
end

function _instability_cell_values!(
        indicator::InstabilityRefinementIndicator{F, V, T}, liquid, gas
    ) where {F, V, T}
    interface = indicator.field
    mesh = interface.mesh
    reconstruct!(interface)
    heights = _fill_height_values!(interface)
    geometry = interface.geometry
    work = indicator.work
    liquid_x, liquid_y = _cell_centered_velocity!(work.liquid, liquid, interface, geometry, :liquid)
    gas_x, gas_y = _cell_centered_velocity!(work.gas, gas, interface, geometry, :gas)
    count = ncells(mesh)
    for values in (work.jump, work.normal_gravity, work.wavelength, work.growth_rate)
        resize!(values, count)
        fill!(values, T(NaN))
    end
    resize!(work.active, count)
    fill!(work.active, false)
    nx, ny = mesh.block_size
    h = mesh.halo
    density, sigma, gravity = indicator.density, indicator.surface_tension, indicator.gravity
    floor_rate, radius_cells = indicator.minimum_growth_rate, indicator.cells_per_radius
    _parallel_for(nblocks(mesh); work = _block_work()) do b
        block = mesh.blocks[b]
        conditional = @inbounds interface.conditional_fraction.blocks[b]
        normal_x = @inbounds interface.normal_x.blocks[b]
        normal_y = @inbounds interface.normal_y.blocks[b]
        curvature = @inbounds interface.curvature.blocks[b]
        open = isnothing(geometry) ? nothing : @inbounds geometry.open_fraction.blocks[b]
        offset = (b - 1) * nx * ny
        @inbounds for j in 1:ny, i in 1:nx
            ii, jj = i + h, j + h
            isnothing(open) || open[ii, jj] > 0 || continue
            zero(T) < conditional[ii, jj] < one(T) || continue
            # An unresolved interface is left to the curvature criterion.
            _curvature_cell_error(
                heights[b], curvature, i, j, h, block.spacing, radius_cells
            ) <= 1 || continue
            index = offset + (j - 1) * nx + i
            jump, normal_gravity = _vortex_sheet(
                gas_x[index] - liquid_x[index], gas_y[index] - liquid_y[index],
                _physical_normal(normal_x[ii, jj], normal_y[ii, jj], block.spacing),
                gravity,
            )
            isfinite(jump) || continue
            wavelength, growth, _ = _interfacial_instability(
                jump, normal_gravity, density, sigma
            )
            work.jump[index] = jump
            work.normal_gravity[index] = normal_gravity
            work.wavelength[index] = wavelength
            work.growth_rate[index] = growth
            work.active[index] = _instability_requested(
                wavelength, growth, curvature[ii, jj], floor_rate
            )
        end
    end
    return work
end

function _instability_block_labels!(labels, indicator)
    mesh = indicator.field.mesh
    work = indicator.work
    nx, ny = mesh.block_size
    cells = nx * ny
    resolution = indicator.cells_per_wavelength
    _parallel_for(nblocks(mesh); work = _block_work()) do b
        block = mesh.blocks[b]
        spacing = maximum(block.spacing)
        estimate = zero(resolution)
        for index in ((b - 1) * cells + 1):(b * cells)
            @inbounds work.active[index] || continue
            estimate = max(estimate, resolution * spacing / @inbounds(work.wavelength[index]))
        end
        level = block.key.level
        labels[b] = if level < indicator.minimum_level
            :refine
        elseif level > indicator.maximum_level
            :coarsen
        elseif estimate > 1 && level < indicator.maximum_level
            :refine
        elseif estimate < indicator.coarsen_ratio &&
                _indicator_can_coarsen(level, indicator.minimum_level)
            :coarsen
        else
            :keep
        end
    end
    return labels
end

# The coarsest level whose cells resolve `wavelength` and the finest one that
# does not over-resolve it: the error-label thresholds 1 and `coarsen_ratio`.
function _instability_level_band(indicator, wavelength)
    mesh = indicator.field.mesh
    root_spacing = maximum(mesh.extent ./ mesh.base_mesh)
    resolution_error(level) =
        indicator.cells_per_wavelength * root_spacing / (2^level * wavelength)
    required = 0
    while resolution_error(required) > 1 && required < mesh.max_level
        required += 1
    end
    retained = 0
    while resolution_error(retained + 1) >= indicator.coarsen_ratio &&
            retained < mesh.max_level
        retained += 1
    end
    return required, max(required, retained)
end

@inline function _block_distance(mesh, block::LeafBlock, other::LeafBlock)
    distance = ntuple(2) do axis
        separation = _wrapped_delta(
            block.origin[axis] + block.extent[axis] / 2 -
                other.origin[axis] - other.extent[axis] / 2,
            mesh.extent[axis], mesh.periodic[axis],
        )
        max(abs(separation) - (block.extent[axis] + other.extent[axis]) / 2, zero(separation))
    end
    return hypot(distance...)
end

function _instability_patch_root(parent, index)
    while parent[index] != index
        parent[index] = parent[parent[index]]
        index = parent[index]
    end
    return index
end

function _uniform_instability_labels!(labels, indicator::InstabilityRefinementIndicator{F, V, T}) where {F, V, T}
    mesh = indicator.field.mesh
    work = indicator.work
    nx, ny = mesh.block_size
    cells = nx * ny
    blocks = nblocks(mesh)
    resize!(work.block_wavelength, blocks)
    resize!(work.interface_block, blocks)
    xmin, xmax, ymin, ymax = indicator.region
    for (b, block) in pairs(mesh.blocks)
        x, y = block.origin
        inside = !(
            x > xmax || x + block.extent[1] < xmin ||
                y > ymax || y + block.extent[2] < ymin
        )
        wavelength = T(Inf)
        interface = false
        for index in ((b - 1) * cells + 1):(b * cells)
            isnan(work.jump[index]) && continue
            interface = true
            work.active[index] && (wavelength = min(wavelength, work.wavelength[index]))
        end
        work.block_wavelength[b] = inside ? wavelength : T(Inf)
        work.interface_block[b] = inside && interface
    end
    active = [b for b in 1:blocks if isfinite(work.block_wavelength[b])]
    candidates = [b for b in 1:blocks if work.interface_block[b]]
    parent = collect(1:blocks)
    # Touching blocks are at distance zero up to the round-off of their centres.
    reach = indicator.uniform_distance + 64eps(T) * maximum(mesh.extent)
    for seed in active, other in candidates
        seed == other && continue
        _block_distance(mesh, mesh.blocks[seed], mesh.blocks[other]) <= reach || continue
        seed_root = _instability_patch_root(parent, seed)
        other_root = _instability_patch_root(parent, other)
        seed_root == other_root || (parent[other_root] = seed_root)
    end
    patch_wavelength = Dict{Int, T}()
    patch_level = Dict{Int, Int}()
    for b in active
        root = _instability_patch_root(parent, b)
        patch_wavelength[root] = min(get(patch_wavelength, root, T(Inf)), work.block_wavelength[b])
    end
    for b in candidates
        root = _instability_patch_root(parent, b)
        haskey(patch_wavelength, root) || continue
        patch_level[root] = max(get(patch_level, root, 0), mesh.blocks[b].key.level)
    end
    for (root, wavelength) in patch_wavelength
        required, retained = _instability_level_band(indicator, wavelength)
        target = clamp(get(patch_level, root, 0), required, retained)
        patch_level[root] = clamp(target, indicator.minimum_level, indicator.maximum_level)
    end
    for (b, block) in pairs(mesh.blocks)
        level = block.key.level
        root = _instability_patch_root(parent, b)
        target = work.interface_block[b] || isfinite(work.block_wavelength[b]) ?
            get(patch_level, root, -1) : -1
        labels[b] = if level < indicator.minimum_level
            :refine
        elseif level > indicator.maximum_level
            :coarsen
        elseif target >= 0 && level < target
            :refine
        elseif target >= 0 && level == target
            :keep
        elseif _indicator_can_coarsen(level, indicator.minimum_level)
            :coarsen
        else
            :keep
        end
    end
    return labels
end
