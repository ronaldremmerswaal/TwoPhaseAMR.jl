# julia --project=. -t1 benchmark/two_velocity/study_arc_shape.jl --study OUTDIR
module StudyArc_shape
    using TwoPhaseAMR
    include("model_study.jl")
    using .ModelStudy: row

    const BASE = 0.473
    const A = 0.05
    const PEAK = A * (2pi)^2
    height(x) = BASE + A * cospi(2x)
    mean_height(a, b) = BASE + A * cospi(a + b) * sinc(b - a)
    curvature(x) = PEAK * cospi(2x) / (1 + (2pi * A * sinpi(2x))^2)^(3 / 2)

    # Reflect onto the decreasing half-wave. Since |H'| < 1, each column
    # crosses at most one horizontal grid line. Integrate both pieces exactly.
    function fractions(n)
        mesh = BlockTreeMesh(;
            base_mesh = (n, n), block_size = (n, n), periodic = (true, false),
            origin = (0.0, 0.0), extent = (1.0, 1.0)
        )
        f = CellField(mesh, Float64; init = 0.0)
        C = interior(f, 1)
        h = 1 / n
        for i in 1:n
            a = min(i - 1, n - i) * h
            b = a + h
            j = floor(Int, height(b) / h) + 1
            C[i, 1:(j - 1)] .= 1
            y = j * h
            if height(a) > y
                t = acos((y - BASE) / A) / (2pi)
                C[i, j + 1] = (t - a) * (mean_height(a, t) - y) / h^2
                C[i, j] = 1 - (b - t) * (y - mean_height(t, b)) / h^2
            else
                C[i, j] = (mean_height(a, b) - (j - 1) * h) / h
            end
            @assert isapprox(h * sum(@view C[i, :]), mean_height(a, b); atol = 4eps(), rtol = 0)
        end
        return f
    end

    function measure(summary, profile, f, n, curvature_method, ordinary)
        field = InterfaceField(f; curvature_method)
        C = interior(field, 1)
        h = 1 / n
        sumsq = linf = 0.0
        approximate = 0
        for i in 1:n
            x = (i - 0.5) * h
            exact = curvature(x)
            kappa = NaN
            for j in 1:n
                0 < C[i, j] < 1 || continue
                ref = TwoPhaseAMR.CellRef(1, i, j)
                # Positive coverage excludes neighbour extension; require local
                # heights away from walls, not a GHF or contact-angle fallback.
                @assert TwoPhaseAMR._arc_interior(field, ref)
                @assert interior(field.reconstruction, 1)[i, j] == 1 &&
                    interior(field.curvature_quality, 1)[i, j] > 0 "height fallback at $ref"
                value = interior(field.curvature, 1)[i, j]
                @assert isfinite(value)
                if isfinite(kappa)
                    @assert isapprox(value, kappa; atol = 1.0e-9, rtol = 0) "inconsistent column $i"
                    continue
                end
                kappa = value
                if curvature_method === :lhf
                    ordinary[i] = kappa
                else
                    # The arc solver's shallow/infeasible-fit branch returns the
                    # monotone inverse of the leading column-averaging correction.
                    slope = interior(field.normal_x, 1)[i, j] / interior(field.normal_y, 1)[i, j]
                    approx = ordinary[i] / sqrt(1 + 0.75 * (h * ordinary[i] * hypot(1, slope))^2)
                    approximate += isapprox(kappa, approx; rtol = 8eps())
                end
            end
            @assert isfinite(kappa) "no mixed cell in column $i"
            err = (kappa - exact) / PEAK
            sumsq += err^2
            linf = max(linf, abs(err))
            row(profile, (; n, curvature_method, x, kappa, exact))
        end
        row(summary, (; n, h, curvature_method, l2 = sqrt(sumsq / n), linf))
        return curvature_method === :integrated_arc && println("n=$n: $approximate/$n columns match the arc approximation; no height fallbacks")
    end

    function main(args)
        length(args) == 2 && args[1] in ("--smoke", "--study") || error("--smoke|--study OUTDIR")
        dir = mkpath(args[2])
        return open(joinpath(dir, "arc_shape.csv"), "w") do summary
            open(joinpath(dir, "arc_profile.csv"), "w") do profile
                for n in (args[1] == "--smoke" ? (32,) : (16, 32, 64, 128, 256))
                    f = fractions(n)
                    ordinary = Vector{Float64}(undef, n)
                    for method in (:lhf, :integrated_arc)
                        measure(summary, profile, f, n, method, ordinary)
                    end
                end
            end
        end
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && StudyArc_shape.main(ARGS)
