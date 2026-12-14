# The radius enters the initial data and diagnostics, never the force routine.
# julia --project=benchmark -t1 benchmark/two_velocity/study_circle.jl --study OUTDIR
module StudyCircle
    using LinearAlgebra, TwoPhaseAMR
    include("study_balances.jl")
    const TP = TwoPhaseAMR
    const MS = StudyBalances.ModelStudy

    function measure(data, summary, controls, dir, n, curvature_method)
        r = StudyBalances.R
        # The same fractions, normals and pressure indicators feed both estimates.
        flow, _ = StudyBalances.setup(:static_drop, "flux", n; curvature_method)
        phase, model = flow.workspace.two_phase, flow.system.two_phase
        op = TP._aperture_operator!(TP._two_velocity_flow_workspace!(phase, model))
        mesh, field = flow.system.mesh, flow.interface
        refs = TP._cell_references(mesh)
        psi, _ = TP._aperture_potentials(op.s, model)
        missing = Ref(0)
        load = TP._aperture_pressure_rhs(op, model, zeros(size(op.lift, 1)), missing, false)
        p = similar(psi)
        max_error = 0.0
        for (i, c) in pairs(refs)
            C = TP._conditional_fraction(field, c)
            p[i] = TP._mimetic_indicator(model.formulation, C) * model.sigma / r
            0 < C < 1 || continue
            x, y = cellcenter(mesh, c.block, c.i, c.j)
            theta = atan(y - StudyBalances.C[2], x - StudyBalances.C[1])
            kappa = TP._get(field.curvature, c)
            @assert isfinite(kappa) && psi[i] == model.sigma * kappa
            max_error = max(max_error, abs(kappa * r - 1))
            MS.row(
                data, (;
                    n, curvature_method, x, y, theta, C, kappa, exact = 1 / r,
                    quality = TP._get(field.curvature_quality, c),
                )
            )
        end
        force_error = norm(load + op.D' * p, Inf) / norm(load, Inf)
        resultant = norm(op.s.Z[op.slots, :]' * load)
        @assert iszero(missing[]) && isfinite(force_error)
        MS.row(summary, (; n, curvature_method, max_error, force_error, resultant))
        n <= 64 || return
        for method in MS.METHODS
            run, exact = StudyBalances.setup(:static_drop, method, n; curvature_method)
            @assert all(c -> isequal(TP._get(field.curvature, c), TP._get(run.interface.curvature, c)), refs)
            result = StudyBalances.run_case(:static_drop, method, n, run, exact)
            MS.row(controls, (; curvature_method, result...))
            n == 64 && MS.frame(dir, "circle_$curvature_method", method, run)
        end
        return
    end

    function main(args)
        BLAS.set_num_threads(1)
        length(args) == 2 && args[1] in ("--smoke", "--study") || error("--smoke|--study OUTDIR")
        dir = mkpath(args[2])
        return open(joinpath(dir, "curvature.csv"), "w") do data
            open(joinpath(dir, "circle_load.csv"), "w") do summary
                open(joinpath(dir, "circle_control.csv"), "w") do controls
                    for n in (args[1] == "--smoke" ? (32,) : (16, 32, 64, 128)), k in (:lhf, :integrated_arc)
                        measure(data, summary, controls, dir, n, k)
                    end
                end
            end
        end
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && StudyCircle.main(ARGS)
