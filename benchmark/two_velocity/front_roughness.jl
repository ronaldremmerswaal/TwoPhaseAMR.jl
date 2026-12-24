# julia --project=. benchmark/two_velocity/front_roughness.jl [--upper] OUT.csv DIR1 DIR2 ...
# For lgpi_frames.jl --matched. All lengths below are in mm. The heights
# integrate *every* liquid component, not a fitted or single-valued contour.
module FrontRoughness
    using LinearAlgebra

    const Point = NTuple{2, Float64}
    const square = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
    const r = inv(sqrt(2.0))
    const tol = 64eps(1000.0) # mm, allowing for subtraction of domain coordinates

    # Convex half-plane clip. On a mixed square the two transitions also give
    # the actual chord, including cuts passing exactly through opposite corners.
    function clip!(out, poly, nx, ny, a, cuts = nothing)
        empty!(out)
        isempty(poly) && return out
        x, y = last(poly)
        d = nx * x + ny * y - a
        for (u, v) in poly
            e = nx * u + ny * v - a
            if (d <= 0) != (e <= 0)
                t = d / (d - e)
                p = (x + t * (u - x), y + t * (v - y))
                push!(out, p)
                isnothing(cuts) || push!(cuts, p)
            end
            e <= 0 && push!(out, (u, v))
            x, y, d = u, v, e
        end
        return out
    end

    function area(poly)
        length(poly) < 3 && return 0.0
        x, y = last(poly)
        twice = 0.0
        for (u, v) in poly
            twice += x * v - y * u
            x, y = u, v
        end
        return abs(twice) / 2
    end

    function tip(cells)
        best = (Inf, Inf)
        cuts, poly = Point[], Point[]
        for (x, y, h, c, nx, ny, a) in cells
            0 < c < 1 || continue
            empty!(cuts)
            clip!(poly, square, nx, ny, a, cuts)
            length(cuts) == 2 && cuts[1] != cuts[2] || continue
            ym = y + h * (cuts[1][2] + cuts[2][2]) / 2
            # The overturning nose can descend below 295 mm. Keep the
            # wall-side lower free surface out, not the bottom of the nose.
            275 + tol < ym < 345 - tol || continue
            for (u, v) in cuts
                p = (x + h * u, y + h * v)
                # Break ties at shared faces by the lower endpoint.
                if p[1] < best[1] - tol || (abs(p[1] - best[1]) <= tol && p[2] < best[2])
                    best = p
                end
            end
        end
        return isfinite(first(best)) ? best : (NaN, NaN)
    end

    # Tip-relative coordinates: horizontal shoulder or 45-degree nose.
    bounds(yt, upper) = upper ? (14, 94, 1.0, 370.0 - yt) : (4, 36, -20.0, 20.0)
    rotate(u, v) = (r * (u + v), r * (v - u))

    function profile(cells, xt, yt; upper = false)
        left, right, low, high = bounds(yt, upper)
        width = right - left
        heights = fill(upper ? 0.0 : low, width) # liquid area / 1 mm, offset for the nose
        coverage = bottom = top = hmax = 0.0
        mixed = reversed = 0
        box, tmp, strip, liquid, bin = ntuple(_ -> Point[], 5)
        for (x, y, h, c, nx, ny, a) in cells
            s, q = upper ? (x - xt, y - yt) : rotate(x - xt, y - yt)
            radius = upper ? h / 2 : r * h
            left - radius < s < right + radius && low - radius < q < high + radius || continue
            # Every overlapping square counts on the shoulder, even if its
            # centre lies outside. Preserve the nose's centre-based census.
            if 0 < c < 1 && (upper || (left - tol <= s < right - tol && abs(q) <= high + tol))
                hmax = max(hmax, h)
                mixed += 1
                reversed += ny < (upper ? 0.0 : nx) # liquid toward increasing q
            end
            empty!(box)
            for (u, v) in square
                push!(box, upper ? (s + h * u, q + h * v) : (s + radius * (u + v), q + radius * (v - u)))
            end
            clip!(tmp, box, -1, 0, -left)
            clip!(strip, tmp, 1, 0, right)
            clip!(tmp, strip, 0, -1, -low)
            clip!(strip, tmp, 0, 1, high)
            coverage += area(strip) # missing gas cells must not count as dry
            c <= 0 && continue
            # Express the local plane in (s,q), including the cell-centre shift.
            ns, nq = upper ? (nx, ny) : rotate(nx, ny)
            wet = c >= 1 ? strip : clip!(liquid, strip, ns, nq, h * a + ns * s + nq * q)
            q - radius < low + 1 && (bottom += area(clip!(tmp, wet, 0, 1, low + 1)))
            q + radius > high - 1 && (top += area(clip!(tmp, wet, 0, -1, 1 - high)))
            for k in max(left, floor(Int, s - radius)):min(right - 1, ceil(Int, s + radius) - 1)
                clip!(tmp, wet, -1, 0, -k)
                heights[k - left + 1] += area(clip!(bin, tmp, 1, 0, k + 1))
            end
        end
        return (; heights, hmax, mixed, reversed, coverage, bottom = bottom / width, top = top / width)
    end

    # Unit gain at wavelength 2d, not a Fourier amplitude. No padding or wrap.
    difference(z, i, d) = (z[i - 2d] - 4z[i - d] + 6z[i] - 4z[i + d] + z[i + 2d]) / 16
    function roughness(z, d)
        span = (1 + 2d):(length(z) - 2d)
        return sqrt(sum(i -> difference(z, i, d)^2, span) / length(span))
    end

    function detrended(z)
        x = range(-1.0, 1.0; length = length(z))
        A = [t^j for t in x, j in 0:3]
        return norm(z - A * (A \ z)) / sqrt(length(z))
    end

    function measure(cells, finest; upper = false)
        x, y = tip(cells)
        p = profile(cells, x, y; upper)
        left, right, low, high = bounds(y, upper)
        reason = !isfinite(x) ? "no_tip" :
            !(15 - tol <= x < 95 - tol) ? "tip_outside" :
            abs(p.coverage - (right - left) * (high - low)) > 1.0e-8 ? "incomplete_strip" :
            p.mixed == 0 ? "no_mixed_cells" :
            abs(p.hmax - finest) > tol ? "not_finest" :
            upper && p.reversed > 0 ? "downward_cut" :
            p.bottom < 0.99999 - tol ? "bottom_not_wet" :
            p.top > 1.0e-5 + tol ? "top_not_dry" : "ok"
        valid = reason == "ok"
        lags = upper ? (3, 4, 5, 8) : (3, 4, 5)
        rms = map(d -> valid ? roughness(p.heights, d) : NaN, lags)
        return (
            x, y, p.mixed == 0 ? NaN : p.hmax, valid, reason, rms...,
            valid ? detrended(p.heights) : NaN, p.mixed, p.reversed, p.bottom, p.top,
        )
    end

    function frame(path)
        cells = NTuple{7, Float64}[]
        open(path) do io
            readline(io) == "x,y,h,alpha,nx,ny,a,block" || error("unexpected frame header: $path")
            for line in eachline(io)
                row = split(line, ',')
                x, y, h, c, nx, ny, a = ntuple(i -> parse(Float64, row[i]), 7)
                push!(cells, (1000x, 1000y, 1000h, c, nx, ny, a))
            end
        end
        return cells
    end

    function history(dir)
        leaves = Tuple{Float64, Int, Int, Int}[]
        for line in Iterators.drop(eachline(joinpath(dir, "leaves.csv")), 1)
            t, l, i, j = split(line, ',')
            push!(leaves, (parse(Float64, t), parse(Int, l), parse(Int, i), parse(Int, j)))
        end
        isempty(leaves) && error("empty leaf history: $dir")
        return sort!(leaves)
    end

    function run(out, dirs; upper = false)
        leaves = history(first(dirs))
        for dir in Iterators.drop(dirs, 1)
            history(dir) == leaves || error("different leaf histories (times or keys): $(first(dirs)) and $dir")
        end
        # Scale-20 LGPI has 40 base cells per metre. Use the measured level at
        # the actual frame time, not the finest spacing found in the strip.
        # Sorting by (time,level,i,j) puts the finest leaf last at each time.
        schedule = unique(first, Iterators.reverse(leaves))
        return open(out, "w") do io
            println(
                io, "method,step,request,actual,xtip_mm,ytip_mm,hmax_mm,valid,reason,rms6_mm,rms8_mm,rms10_mm,",
                upper ? "rms16_mm," : "", "cubic_rms_mm,mixed,reversed,bottom_wet,top_wet"
            )
            for dir in dirs
                method = last(splitpath(abspath(dir)))
                previous = -1
                result = nothing
                for line in Iterators.drop(eachline(joinpath(dir, "times.csv")), 1)
                    request, actual, step = split(line, ',')
                    k = parse(Int, step)
                    if k != previous
                        t = parse(Float64, actual)
                        idx = findfirst(leaf -> leaf[1] <= t, schedule)
                        isnothing(idx) && error("frame precedes leaf history: $dir step $k")
                        result = measure(frame(joinpath(dir, "frame-$k.csv")), 25.0 / 2^schedule[idx][2]; upper)
                        previous = k
                    end
                    # Several requests can share a step. Keep the requested rows,
                    # but never aggregate them as independent measurements.
                    println(io, join((method, step, request, actual, result...), ','))
                end
            end
        end
    end

    function smoke()
        # A descending nose must win over the higher shoulder, not the wall.
        @assert tip(
            [
                (25.0, 302.0, 1.0, 0.5, -1.0, 0.0, 0.0), (19.0, 290.0, 1.0, 0.5, -1.0, 0.0, 0.0),
                (0.5, 246.0, 1.0, 0.5, 0.0, 1.0, 0.0),
            ]
        ) == (19.0, 289.5)
        # y = x + 260 passes through opposite cell corners. The open midpoint
        # condition puts the tip at x=15, the accepted left boundary.
        cells = [
            (x + 0.5, y + 0.5, 1.0, clamp(x + 260.5 - y, 0, 1), -1.0, 1.0, 0.0)
                for x in 0:56 for y in 260:316
        ]
        @assert tip(cells) == (15.0, 275.0)
        p = profile(cells, tip(cells)...)
        @assert maximum(abs, p.heights) < 1.0e-10 && measure(cells, 1.0)[4]
        @assert measure(cells, 0.5)[5] == "not_finest"
        @assert measure(filter(c -> c[2] < 310, cells), 1.0)[5] == "incomplete_strip"
        for d in 3:5
            z = [sinpi(i / d) for i in 1:32]
            span = (1 + 2d):(32 - 2d)
            @assert maximum(i -> abs(difference(z, i, d) - z[i]), span) < 1.0e-13
            @assert roughness(z, d) ≈ norm(view(z, span)) / sqrt(length(span))
        end
        @assert detrended([t^3 - 2t for t in range(-1, 1; length = 32)]) < 1.0e-13
        mktempdir() do root
            dirs = [mkdir(joinpath(root, string(i))) for i in 1:2]
            for (i, dir) in pairs(dirs)
                write(joinpath(dir, "leaves.csv"), "time,level,i,j\n0,1,$i,0\n")
            end
            try
                run(joinpath(root, "out.csv"), dirs)
                error("accepted unequal histories")
            catch err
                occursin("different leaf histories", sprint(showerror, err)) || rethrow()
            end
            dir = first(dirs)
            write(joinpath(dir, "times.csv"), "request,actual,step,dt,cells\n0.1,0.2,2,0.2,1\n0.2,0.2,2,0.2,1\n")
            write(joinpath(dir, "frame-2.csv"), "x,y,h,alpha,nx,ny,a,block\n0.1,0.3,0.0125,1,1,0,0.5,1\n")
            out = joinpath(root, "out.csv")
            run(out, [dir])
            rows = readlines(out)
            @assert length(rows) == 3 && all(line -> occursin(",false,no_tip,", line), rows[2:end])
        end
        return println("FrontRoughness smoke passed")
    end

    function main(args)
        args == ["--smoke"] && return smoke()
        upper = !isempty(args) && first(args) == "--upper"
        i = upper ? 2 : 1
        length(args) > i && !any(startswith("--"), @view args[i:end]) ||
            error("usage: front_roughness.jl [--upper] OUT.csv DIR1 DIR2 ...")
        return run(args[i], args[(i + 1):end]; upper)
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && FrontRoughness.main(ARGS)
