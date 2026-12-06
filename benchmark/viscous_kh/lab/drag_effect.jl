# How much does the interphase drag change the viscous Kelvin–Helmholtz runs? From the
# stored runs of run.jl (methods `nodrag` and `drag`): the largest difference of the
# interface-mode series η̂(t) over the run, relative to the largest |η̂| of the run
# without drag, and the growth-rate and η̂(T) errors of both, per case, λ/h and
# grid-position offset s.
#
#   julia --project=benchmark benchmark/viscous_kh/lab/drag_effect.jl [output]
include(joinpath(@__DIR__, "..", "run.jl"))

"Largest |b(t) − a(t)| over the times of `a`, with `b` interpolated linearly in t."
function series_difference(a, b)
    largest = 0.0
    for (t, η) in zip(a.t, a.η)
        j = clamp(searchsortedlast(b.t, t), 1, length(b.t) - 1)
        θ = clamp((t - b.t[j]) / (b.t[j + 1] - b.t[j]), 0.0, 1.0)
        largest = max(largest, abs((1 - θ) * b.η[j] + θ * b.η[j + 1] - η))
    end
    return largest
end

function drag_effect(output)
    nodrag, drag = kh_method("nodrag"), kh_method("drag")
    println("| case | λ/h | δ0_l/h | δ0_g/h | s | steps (no drag / drag) | max_t |η̂_drag − η̂_nodrag| / max_t |η̂_nodrag| | growth error: no drag / drag | η̂(T) error: no drag / drag |")
    println("|---|---:|---:|---:|---:|---|---:|---|---|")
    for name in CASE_ORDER
        c = CASES[name]
        ref = case_reference(c; output)
        δ0 = initial_thicknesses(c)
        for n in (16, 32, 64, 128, 256, 512), s in (0.0, 0.25, 0.5)
            paths = (joinpath(output, "runs", run_label(c, m, n, s) * ".csv") for m in (nodrag, drag))
            all(isfile, paths) || continue
            a, b = read_series.(paths)
            e = (case_errors(c, nodrag, n, ref; output, offset = s), case_errors(c, drag, n, ref; output, offset = s))
            @printf(
                "| %s | %d | %.3g | %.3g | %g | %s / %s | %.1e | %.4g / %.4g | %.4g / %.4g |\n",
                name, n, (δ0 .* n)..., s, a.meta["steps"], b.meta["steps"],
                series_difference(a, b) / maximum(abs, a.η),
                e[1].growth_err, e[2].growth_err, e[1].amp_err, e[2].amp_err,
            )
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    drag_effect(length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "output"))
end
