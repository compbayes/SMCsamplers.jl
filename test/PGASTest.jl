using Distributions, LinearAlgebra, Random, Statistics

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

    # PGAS with few particles must target the smoothing distribution exactly. The mean and
    # second moment of every xₜ are compared with the closed form, with standard errors from
    # the spread of independent chains (valid however slowly a chain mixes).
    @testset "PGAS draws from the smoothing distribution: $name" for (name, resampler) in
            (("systematic", systematic), ("multinomial", multinomial))
        N, nchains, ndraws, nburn = 10, 40, 2000, 100
        chainmeans = zeros(T + 1, 2, nchains)        # E(xₜ) and E(xₜ²) per chain
        for c in 1:nchains
            X = zeros(N, 1, T + 1)
            x = Matrix(PGASsimulate!(X, y, 1, N, nothing, prior, transition, observation,
                                     prior, resampler))
            s1, s2 = zeros(T + 1), zeros(T + 1)
            for k in 1:(nburn + ndraws)
                x = Matrix(PGASsimulate!(X, y, 1, N, nothing, prior, transition,
                                         observation, prior, resampler, x))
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
