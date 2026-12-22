# Assertions behind note.md; about 30 s, plain Julia. From the repository root:
#   env OPENBLAS_NUM_THREADS=1 julia +1.12.7 --startup-file=no --heap-size-hint=700M -t1 \
#       proof_review/tensor-variance-flux/checks.jl
include("static.jl")
using Test

@testset "tensor variance flux" begin
    tilt = TILTS[3]
    st = state(Layer(tilt, 1 / 8, 0.1, 0.02))
    @testset "reconstruction" begin
        for d in 1:2
            v = zero(st.u); v[d, :, :, :] .= 1
            q = reconstruct(st, v)
            @test all(abs(q[d, i, j, p] - 1) + abs(q[3 - d, i, j, p]) < 1e-12
                for i in 1:st.N, j in 1:st.N, p in 1:2 if st.V[i, j, p] > 0)
            for p in 1:2
                @test sum(inertia(st, v, v, q, q, p)) ≈ sum(st.V[:, :, p]) rtol = 1e-10
            end
        end
    end
    @testset "volume: exact face means are solenoidal on cells of a straight sheet" begin
        s0 = state(Layer(tilt, 1 / 8, 0.1, 0.0))
        F = s0.A .* s0.u
        @test maximum(abs(sum(OUT[k] * F[sideface(k, i, j, s0.N)..., p] for k in 1:4))
            for i in 1:s0.N, j in 1:s0.N, p in 1:2) < 1e-10
    end
    @testset "splitting is complete" begin
        x = powers(st).out
        @test maximum(abs, x[2, :, :] .- sum(x[3:7, :, :] .* [1, 0, 1, 1, 1]; dims = 1)[1, :, :]) < 1e-11
    end
    @testset "skew matrix of both terms" for limited in (false, true), t in (TILTS[1], TILTS[2])
        s1 = state(Layer(t, 1 / 4, 0.1 * period(t), 0.1))
        atoms = present(s1; limited)
        @test !isempty(atoms)
        rng = Xoshiro(1)
        x, y = randn(rng, size(s1.u)), randn(rng, size(s1.u))
        form(a, b) = sum(c * ((a[L..., p] - a[R..., p]) * (b[d..., p] - b[s..., p]) -
            (a[d..., p] - a[s..., p]) * (b[L..., p] - b[R..., p])) for (; c, L, R, d, s, p) in atoms)
        @test abs(form(y, y)) < 1e-12 && abs(form(x, y) + form(y, x)) < 1e-12
        e = zero(x); e[1, :, :, 2] .= 1
        @test abs(form(e, y)) + abs(form(y, e)) < 1e-12
        boosted = merge(s1, (; u = s1.u .+ 0.7))
        @test all(isapprox(a.c, b.c; atol = 1e-11) for (a, b) in zip(atoms, present(boosted; limited)))
        # |Phi| never grows
        full = Dict((a.s, a.d, a.p) => a.phi for a in present(s1))
        @test all(full[(a.s, a.d, a.p)] <= a.phi <= 0 for a in atoms)
    end
    @testset "hypothesis refuted" begin
        fields(t, w) = (X = [response(t, w, o, 0.02) for o in offsets(t, 16)]; i -> [R[i, 2, p] for R in X for p in 1:2])
        for w in (1 / 8, 1 / 2)
            a = fields(TILTS[1], w)
            @test dev(a(2)) > 0.1 && rms(a(2) .- a(3)) < 0.35 * rms(a(2)) && rms(a(2) .- a(8)) < 0.35 * rms(a(2))
            for t in TILTS[2:4]
                g = fields(t, w)
                @test dev(g(2)) < dev(a(2)) / 5                       # little is grid-locked
                @test dev(g(3) .+ g(5)) < 0.6 * dev(g(3))             # the covariance is mostly cancelled
                @test rms(g(2) .- g(8)) > rms(g(2))                   # the present term does not help
            end
            for t in TILTS[3:4]
                g = fields(t, w)
                @test rms(g(2) .- g(3)) > 1.5 * rms(g(2))             # nor does the exact full tensor
                @test rms(g(9)) < 0.01 * rms(g(2))                    # the limited term is off
            end
        end
    end
    @testset "position-independent part vanishes with kh" begin
        m(t) = avg([R[2, 2, p] for R in [response(t, 1 / 2, o, 0.02) for o in offsets(t, 8)] for p in 1:2])
        for (p, q, N) in TILTS[2:3]
            @test 2 < m((p, q, N)) / m((p, q, 2N)) < 4.5
        end
    end
    @testset "integrated cross stress of a straight layer = -(h^2/48) sin(4 tilt) int U'^2 dr" begin
        for (p, q, N) in ((1, 3, 200), (1, 2, 144)), w in (3.0, 4.0)
            X = reduce(vcat, [base((p, q, N), w, o) for o in offsets((p, q, N), 4)])
            exactint = 4 / (pi * w^2) * w * sqrt(pi / 8)
            predicted = -sin(4 * atan(p / q)) / 48 * exactint
            scheme, cov = -avg([x[8] for x in X]), avg([x[9] for x in X])
            @printf("  tilt %.1f d/h %.0f: scheme %.5f predicted %.5f, exact covariance would add %.5f\n",
                atand(p / q), w, scheme, predicted, cov)
            @test scheme ≈ predicted rtol = 0.06
            @test cov < 0                                             # wrong sign: the wanted addition is > 0
        end
        a, b = base((1, 2, 72), 1 / 8, 0.1), base((-1, 2, 72), 1 / 8, 0.1)
        @test avg([x[8] for x in a]) ≈ -avg([x[8] for x in b]) rtol = 0.1
    end
end
