using Distributions, LinearAlgebra, Random, Statistics

@testset "Resamplers" begin
    Random.seed!(1)
    w = normalize(rand(7) .^ 3, 1)
    for n in (7, 6, 20)
        ind = systematic(w, n)
        @test length(ind) == n && issorted(ind) && all(1 .≤ ind .≤ length(w))
        # The number of copies of index j is within one of n⋅wⱼ
        copies = [count(==(j), ind) for j in eachindex(w)]
        @test all(abs.(copies .- n .* w) .< 1)
    end
    @test length(systematic(w)) == length(w)
    @test length(multinomial(w)) == length(w)

    # multinomial: the frequencies of the indices are the weights (4 standard errors)
    n = 100_000
    ind = multinomial(w, n)
    @test length(ind) == n
    freq = [count(==(j), ind) / n for j in eachindex(w)]
    @test all(abs.(freq .- w) .≤ 4 .* sqrt.(w .* (1 .- w) ./ n))
end

@testset "PGAS" begin
    # Local level model: x₀ ~ N(m₀, P₀), xₜ = xₜ₋₁ + vₜ, vₜ ~ N(0, q), yₜ ~ N(xₜ, r). The
    # smoothing distributions p(xₜ | y₁:T) are normal with means and variances from the Kalman
    # filter and the Rauch–Tung–Striebel smoother.
    Random.seed!(2)
    T, m₀, P₀, q, r = 10, 0.0, 1.0, 0.5, 0.2
    y = cumsum(sqrt(q) * randn(T)) .+ sqrt(r) * randn(T)
    prior = Normal(m₀, sqrt(P₀))
    transition(θ, x, t) = Normal(x, sqrt(q))
    observation(θ, x, t) = Normal(x, sqrt(r))

    # Kalman filter and RTS smoother; index t + 1 is time t = 0, …, T
    m, P, mpred, Ppred = zeros(T + 1), zeros(T + 1), zeros(T + 1), zeros(T + 1)
    m[1], P[1] = m₀, P₀
    for t in 1:T
        mpred[t + 1], Ppred[t + 1] = m[t], P[t] + q
        K = Ppred[t + 1] / (Ppred[t + 1] + r)
        m[t + 1] = mpred[t + 1] + K * (y[t] - mpred[t + 1])
        P[t + 1] = (1 - K) * Ppred[t + 1]
    end
    msmooth, Psmooth = copy(m), copy(P)
    for t in T:-1:1
        G = P[t] / Ppred[t + 1]
        msmooth[t] = m[t] + G * (msmooth[t + 1] - mpred[t + 1])
        Psmooth[t] = P[t] + G^2 * (Psmooth[t + 1] - Ppred[t + 1])
    end

    @testset "With a reference path, only the N − 1 free particles are resampled" begin
        N = 10
        X = zeros(N, 1, T + 1)
        requested = Int[]
        spy(w, n) = (push!(requested, n); systematic(w, n))
        Xref = PGASsimulate!(X, y, 1, N, nothing, prior, transition, observation, prior,
                             spy)
        @test !isempty(requested) && all(==(N), requested)       # no reference: N
        empty!(requested)
        PGASsimulate!(X, y, 1, N, nothing, prior, transition, observation, prior, spy,
                      Matrix(Xref))
        @test !isempty(requested) && all(==(N - 1), requested)   # reference: N − 1
    end

    @testset "ess_threshold: resampling at every step by default, less often with 0.5" begin
        N = 10
        X = zeros(N, 1, T + 1)
        calls = Ref(0)
        counting(w, n) = (calls[] += 1; multinomial(w, n))
        Xref = Matrix(PGASsimulate!(X, y, 1, N, nothing, prior, transition, observation,
                                    prior, counting))
        calls[] = 0
        PGASsimulate!(X, y, 1, N, nothing, prior, transition, observation, prior, counting,
                      Xref)
        @test calls[] == T                       # every step t = 1, …, T
        total = 0
        for _ in 1:20
            calls[] = 0
            PGASsimulate!(X, y, 1, N, nothing, prior, transition, observation, prior,
                          counting, Xref; ess_threshold = 0.5)
            total += calls[]
        end
        @test total < 20T
    end

    # A reference path so far from the free particles that weights and transition densities
    # underflow to zero when they are not kept on the log scale.
    @testset "Reference path far from the free particles" begin
        N = 10
        X = zeros(N, 1, T + 1)
        nFailure = Ref(0)
        Xref = fill(1000.0, T + 1, 1)
        for threshold in (1.0, 0.5), _ in 1:20
            PGASsimulate!(X, y, 1, N, nothing, prior, transition, observation, prior,
                          multinomial, Xref; nFailure, ess_threshold = threshold)
        end
        @test nFailure[] == 0

        # At x = 50 the weight of the reference particle underflows (log weight ≈ -1250), but
        # with a transition variance of 0.01 the free particles are far less likely ancestors
        # (log density ≈ -125 000): the reference particle must keep its own path.
        Xref = fill(50.0, T + 1, 1)
        PGASsimulate!(X, zeros(T), 1, N, nothing, prior, (θ, x, t) -> Normal(x, 0.1),
                      (θ, x, t) -> Normal(x, 1), prior, multinomial, Xref; nFailure)
        @test nFailure[] == 0
        @test X[N, :, :]' == Xref
    end

    # Without resampling the weights accumulate over time. Here y₁ and y₂ favour different
    # particles, so that every product of the two weights underflows.
    @testset "Accumulated weights do not underflow" begin
        N = 100
        X = zeros(N, 1, 3)
        nFailure = Ref(0)
        PGASsimulate!(X, [1.0, -1.0], 1, N, nothing, prior, (θ, x, t) -> Normal(x, 1e-3),
                      (θ, x, t) -> Normal(x, 0.01), prior, multinomial;
                      nFailure, ess_threshold = 0.0)
        @test nFailure[] == 0
    end

    # PGAS with few particles must target the smoothing distribution exactly. The mean and
    # second moment of every xₜ are compared with the closed form, with standard errors from
    # the spread of independent chains (valid however slowly a chain mixes). Before 1.4.0,
    # ancestor sampling in steps without resampling failed this with |z| ≈ 20. Systematic
    # resampling is not tested: it is not exact in the conditional particle filter (|z| ≈ 9
    # here when resampling at every step).
    @testset "PGAS draws from the smoothing distribution: ess_threshold = $threshold" for
            threshold in (1.0, 0.5)
        resampler = multinomial
        N, nchains, ndraws, nburn = 10, 40, 2000, 100
        chainmeans = zeros(T + 1, 2, nchains)        # E(xₜ) and E(xₜ²) per chain
        for c in 1:nchains
            X = zeros(N, 1, T + 1)
            x = Matrix(PGASsimulate!(X, y, 1, N, nothing, prior, transition, observation,
                                     prior, resampler; ess_threshold = threshold))
            s1, s2 = zeros(T + 1), zeros(T + 1)
            for k in 1:(nburn + ndraws)
                x = Matrix(PGASsimulate!(X, y, 1, N, nothing, prior, transition,
                                         observation, prior, resampler, x;
                                         ess_threshold = threshold))
                if k > nburn
                    s1 .+= x[:, 1]
                    s2 .+= x[:, 1] .^ 2
                end
            end
            chainmeans[:, 1, c] = s1 / ndraws
            chainmeans[:, 2, c] = s2 / ndraws
        end
        estimate = dropdims(mean(chainmeans; dims = 3); dims = 3)
        se = dropdims(std(chainmeans; dims = 3); dims = 3) / sqrt(nchains)
        exact = [msmooth (Psmooth .+ msmooth .^ 2)]
        @test maximum(abs.(estimate .- exact) ./ se) ≤ 4
    end
end
