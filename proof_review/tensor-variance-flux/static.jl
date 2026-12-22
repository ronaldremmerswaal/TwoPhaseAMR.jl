# Static falsifier of the full-tensor hypothesis. Plain Julia, no package. From the repository root:
#   env OPENBLAS_NUM_THREADS=1 julia +1.12.7 --startup-file=no --heap-size-hint=700M -t1 \
#       proof_review/tensor-variance-flux/static.jl
include("core.jl")

const NAMES = ("exact", "defect", "cov", "cov_diag", "avg", "recon", "test", "present", "limited")
const COUNT = length(NAMES)

"Power of the flux omitted by the scheme on both test modes, split; momentum defects; test-side maps."
function powers(st)
    (; l, N, A, u, w, mean, prod, ubar, V) = st
    ex = exact(l)
    out = zeros(COUNT, 2, 2)                    # item x test x phase
    qu = reconstruct(st, u)
    qw = ntuple(m -> reconstruct(st, view(w, :, :, :, :, m)), 2)
    for p in 1:2, m in 1:2
        out[1, m, p] = ex[1, m, p]
        out[2, m, p] = out[7, m, p] = ex[1, m, p]
    end
    for p in 1:2, j in 1:N, i in 1:N, axis in 1:2
        a = A[axis, i, j, p]
        a > 0 || continue
        i2, j2 = shift(i, j, axis, 1, N)
        F = a * u[axis, i, j, p]
        for m in 1:2, d in 1:2
            dw = qw[m][d, i2, j2, p] - qw[m][d, i, j, p]
            q = (qu[d, i, j, p] + qu[d, i2, j2, p]) / 2
            b = ((V[i, j, p] > 0 ? ubar : qu)[d, i, j, p] + (V[i2, j2, p] > 0 ? ubar : qu)[d, i2, j2, p]) / 2
            avg, flux = mean[d, axis, i, j, p], prod[d, axis, i, j, p]
            cov = a * (flux - u[axis, i, j, p] * avg)
            out[2, m, p] -= F * q * dw
            out[3, m, p] += cov * dw
            d == axis && (out[4, m, p] += cov * dw)
            out[5, m, p] += F * (avg - b) * dw
            out[6, m, p] += F * (b - q) * dw
            out[7, m, p] -= a * flux * dw
        end
    end
    for limited in (false, true), (; c, L, R, d, s, p) in present(st; limited), m in 1:2      # power of -K u
        W, U = view(w, :, :, :, p, m), view(u, :, :, :, p)
        out[8 + limited, m, p] += c * ((W[d...] - W[s...]) * (U[L...] - U[R...]) - (W[L...] - W[R...]) * (U[d...] - U[s...]))
    end
    S = zeros(2, 2)
    for p in 1:2, m in 1:2
        total, tie = inertia(st, view(w, :, :, :, :, m), u, qw[m], qu, p)
        S[m, p] = ex[2, m, p] - total - tie
    end
    return (; out, S, qu, qw)
end

"""Linear response to the displacement: powers over rho U^2 k^2 eps L/2 and, last row, the
storage and moving-Q defect over rho U k eps L/2 (multiply by growth rate/(k U) to add it)."""
function response(tilt, width, offset, eps; residual = :normal)
    lp, lm = Layer(tilt, width, offset, eps), Layer(tilt, width, offset, -eps)
    sp, sm = state(lp; residual), state(lm; residual)
    a, b = powers(sp), powers(sm)
    scale = eps * lp.k^2 * len(lp)
    R = zeros(COUNT + 1, 2, 2)
    R[1:COUNT, :, :] .= (a.out .- b.out) ./ scale
    for p in 1:2, m in 1:2
        dq = 0.0
        for j in 1:lp.N, i in 1:lp.N, d in 1:2
            va, vb = sp.V[i, j, p], sm.V[i, j, p]
            va > 0 && vb > 0 || continue
            dq += (a.qw[m][d, i, j, p] - b.qw[m][d, i, j, p]) * (va * a.qu[d, i, j, p] + vb * b.qu[d, i, j, p]) / 2
        end
        R[COUNT + 1, m, p] = (a.S[m, p] - b.S[m, p] + dq) / (scale / lp.k)
    end
    return R
end

"Q' applied to cell vectors."
function tested(st, q)
    (; N, Q, donors) = st
    v = zeros(2, N, N, 2)
    for p in 1:2, j in 1:N, i in 1:N, k in 1:4
        v[sideface(k, i, j, N)..., p] += Q[1, k, i, j, p] * q[1, i, j, p] + Q[2, k, i, j, p] * q[2, i, j, p]
    end
    for ((d, i, j, p), f) in donors
        v[f..., p] += q[d, i, j, p]
    end
    return v
end

"""Straight layer, eps = 0: a steady Euler solution, so the exact cell-phase force is zero.
Face-tested forces: wanted from a correction, supplied by the exact subface covariance, by the
present and by the limited term: sizes (4), shares (3), and powers on the shear field r t (4), i.e.
the cross stress Pi_tn integrated over the phase."""
function base(tilt, width, offset; residual = :normal)
    l = Layer(tilt, width, offset, 0.0)
    st = state(l; residual)
    (; N, A, u, mean, prod) = st
    qu = reconstruct(st, u)
    fd, fc = zeros(2, N, N, 2), zeros(2, N, N, 2)
    for p in 1:2, j in 1:N, i in 1:N, axis in 1:2
        a = A[axis, i, j, p]
        a > 0 || continue
        i2, j2 = shift(i, j, axis, 1, N)
        for d in 1:2
            cov = a * (prod[d, axis, i, j, p] - u[axis, i, j, p] * mean[d, axis, i, j, p])
            dev = -a * u[axis, i, j, p] * (qu[d, i, j, p] + qu[d, i2, j2, p]) / 2    # exact total is zero
            fd[d, i, j, p] -= dev; fd[d, i2, j2, p] += dev
            fc[d, i, j, p] -= cov; fc[d, i2, j2, p] += cov
        end
    end
    D, C = tested(st, fd), tested(st, fc)
    K = map((false, true)) do limited
        F = zero(D)
        for (; c, L, R, d, s, p) in present(st; limited)
            g, x = u[d..., p] - u[s..., p], u[L..., p] - u[R..., p]
            F[L..., p] -= c * g; F[R..., p] += c * g
            F[d..., p] += c * x; F[s..., p] -= c * x
        end
        F
    end
    w = zeros(2, N, N, 2)
    for p in 1:2, j in 1:N, i in 1:N, axis in 1:2
        lo, hi = wetinterval(l, facecentre(axis, i, j)..., 3 - axis, p)
        z = (lo + hi) / 2
        x, y = facecentre(axis, i, j) .+ (axis == 1 ? (0.0, z) : (z, 0.0))
        r = branch(l, eulerian(l, x, y), p)
        abs(r) < l.P / 4 && (w[axis, i, j, p] = r * l.t[axis])
    end
    band(F, p) = norm(view(F, :, :, :, p)) / sqrt(len(l))
    corr(F, p) = dot(view(F, :, :, :, p), view(D, :, :, :, p)) / dot(view(D, :, :, :, p), view(D, :, :, :, p))
    W(F, p) = sum(w[I] * F[I] for I in CartesianIndices(F) if I[4] == p) / len(l)
    all = (D, C, K...)
    return [(band.(all, p)..., corr.(all[2:4], p)..., W.(all, p)...) for p in 1:2]
end

avg(x) = sum(x) / length(x)
dev(x) = sqrt(sum(abs2, x .- avg(x)) / length(x))
rms(x) = sqrt(avg(abs2.(x)))

const WIDTHS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0)
label((p, q, N)) = rpad(@sprintf("%.1f", atand(p / q)), 5)
offsets(tilt, count) = ((o - 0.5) / count * period(tilt) for o in 1:count)

"""Mean over cut positions and spread over them (`grid-locked` part) of the wave-tested response.
A term helps where mean and spread of defect - term are smaller than those of the defect."""
function coherent(tilts = TILTS; count = 16, eps = 0.02, residual = :normal, widths = WIDTHS)
    println("\n[A] wave-tested power / (rho U^2 k^2 eps L/2): mean +- spread over cut positions; eps/h = $eps, block = $residual")
    println("    exact total = -0.96; defect = exact - scheme = cov + avg + recon + test (note.md section 1)")
    println("tilt  d/h    |     defect      |  subface cov    |  its diagonal   |      avg        |   cov+avg       |     recon       | present term    | limited term    | rest: cov / present / limited (rms over rms defect)")
    for tilt in tilts, width in widths
        X = [response(tilt, width, o, eps; residual) for o in offsets(tilt, count)]
        g(i) = [R[i, 2, p] for R in X for p in 1:2]
        D = g(2)
        cell(x) = @sprintf("%7.3f +-%6.3f", avg(x), dev(x))
        left(x) = @sprintf("%5.2f", rms(D .- x) / rms(D))
        println(join((label(tilt) * @sprintf(" %-6.4g", width), map(cell, (D, g(3), g(4), g(5), g(3) .+ g(5), g(6), g(8), g(9)))..., join(left.((g(3), g(8), g(9))), " ")), " | "))
    end
end

"Stored-momentum defect: same unit after multiplication by (growth rate)/(k U)."
function storage(; count = 16, width = 1 / 8)
    println("\n[C] d/h = $width: stored momentum and moving-Q defect / (rho U k eps L/2), cos and sin test, mean +- spread; flux defect for comparison")
    for tilt in TILTS, residual in (:normal, :geometric), eps in (0.02, 0.25, 0.5)
        X = [response(tilt, width, o, eps; residual) for o in offsets(tilt, count)]
        a, b, d = ([R[i, m, p] for R in X for p in 1:2] for (i, m) in ((COUNT + 1, 1), (COUNT + 1, 2), (2, 2)))
        @printf("%s %-10s eps %.2f | cos %7.3f +-%6.3f | sin %7.3f +-%6.3f | flux %7.3f +-%6.3f\n", label(tilt), residual, eps, avg(a), dev(a), avg(b), dev(b), avg(d), dev(d))
    end
end

function steady(tilts = TILTS; count = 16, widths = WIDTHS)
    println("\n[B] straight steady layer: wanted force on the faces, rms per interface length (rho U^2); share supplied by exact cov and by the terms;")
    println("    cross stress integrated over the phase, int Pi_tn dr/(rho U^2 h), of the scheme (exact: 0) and added by each candidate")
    println("tilt  d/h    | wanted | cov: size share | present: size share | limited: size share | stress: scheme    cov   present  limited")
    for tilt in tilts, width in widths
        X = reduce(vcat, [base(tilt, width, o) for o in offsets(tilt, count)])
        g(i) = avg([x[i] for x in X])
        share(i) = g(1) < 1.0e-9 ? "  -  " : @sprintf("%5.2f", g(i))
        @printf("%s %-6.4g | %6.4f | %7.4f %s | %7.4f %s | %7.4f %s | %9.5f %9.5f %9.5f %9.5f\n", label(tilt), width,
            g(1), g(2), share(5), g(3), share(6), g(4), share(7), -g(8), g(9), g(10), g(11))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    coherent()
    println("\nfinite amplitude:"); coherent(; eps = 0.25, widths = (1 / 8, 1 / 2))
    println("\ntwice the wavelength (32 h):"); coherent(Tuple((p, q, 2N) for (p, q, N) in TILTS); count = 8, widths = (1 / 8, 1 / 2))
    println("\nsmall tilts:"); coherent(((1, 20, 640), (1, 10, 322), (1, 5, 163), (1, 4, 132)); count = 4, widths = (1 / 8,))
    storage()
    steady()
    println("\nopposite tilt:"); steady(((-1, 2, 72),); widths = (1 / 8, 1 / 2))
end
