# Effective sample size
function ESS(w)
    return 1 / sum(w .^ 2)
end

# Normalized weights from unnormalized log weights. The largest log weight is subtracted before
# exponentiating, so that the weights cannot all underflow to zero.
function normalize_logweights(logweights)
    w = exp.(logweights .- maximum(logweights))
    return w / sum(w)
end

"""
    multinomial(w, n = length(w))

`n` ancestor indices drawn independently from the normalized weights `w`.
"""
function multinomial(w, n = length(w))
    return rand(Categorical(w), n)
end

"""
    systematic(w, n = length(w))

`n` ancestor indices by systematic resampling from the normalized weights `w`: one uniform
draw u ~ U(0, 1/n) and the `n` evenly spaced points u, u + 1/n, …, u + (n − 1)/n, each
selecting the index whose interval of the cumulative weights contains it. The number of
copies of index j differs from n⋅wⱼ by less than one. The indices are returned sorted.

Not exact in the conditional particle filter of PGAS (Chopin and Singh, 2015); use
`multinomial` there.
"""
function systematic(w, n = length(w))
    u = rand() / n
    w_cum = cumsum(w)
    w_cum[end] = 1.0
    j = 1
    ind = zeros(Int, n)
    for i in 1:n
        while u > w_cum[j]
            j += 1
        end
        ind[i] = j
        u += 1 / n
    end
    return ind
end

# Kullback-Leibler divergence for multivariate Gaussian distributions
function KLD(μ0, Σ0, μ1, Σ1)
    k = length(μ0)
    Δμ = μ1 - μ0
    invΣ1 = inv(Σ1)
    tr_term = tr(invΣ1 * Σ0)
    quad_term = Δμ' * invΣ1 * Δμ
    logdet0 = logdet(Σ0)[1]
    logdet1 = logdet(Σ1)[1]

    return 0.5 * (tr_term + quad_term - k + logdet1 - logdet0)
end

# Helper function to make groups of equal size, last group may be smaller
function splitEqualGroups(y, X, covSel, nPerGroup)
    nParamObs = length(covSel) # number of parameters in observation model
    nElements = length(y)
    Y = Vector{Vector{eltype(y)}}()
    Z = [Vector{Matrix{eltype(X)}}() for j in 1:nParamObs] # Z[j] is covs in j:th obs param 
    i = 1
    while i <= nElements
        push!(Y, y[i:min(i + nPerGroup - 1, nElements)])
        for j in 1:nParamObs
            if !isempty(covSel[j]) && !isnothing(covSel[j])
                push!(Z[j], X[i:min(i + nPerGroup - 1, nElements), covSel[j]])
            end
        end
        i += nPerGroup
    end
    groupSizes = length.(Y)
    Xselected = [X[:, covSel[j]] for j in 1:nParamObs]

    return Y, Z, Xselected, groupSizes
end

# TODO: remove this since it is deprecated and not used anywhere?
# Helper function to make groups of equal size, last group may be smaller
function splitEqualGroups(y, X, nPerGroup)
    if typeof(X) <: Vector && (length(X) != length(y))
        nParamObs = length(X) # number of parameters in observation model > 1
    else
        nParamObs = 1
        X = [X]  # artificially wrap X in a vector. Code below now works for both cases
    end
    nElements = length(y)
    Y = Vector{Vector{eltype(y)}}()
    Z = Vector(undef, nParamObs)    # Z[j] holds the covariates in j:th obs model parameter
    for j in 1:nParamObs
        if !isnothing(X[j]) && !isempty(X[j])
            Z[j] = Vector{Matrix{eltype(X[j])}}()
        else
            Z[j] = nothing
        end
    end
    i = 1
    while i <= nElements
        push!(Y, y[i:min(i + nPerGroup - 1, nElements)])
        for j in 1:nParamObs
            if !isempty(X[j]) && !isnothing(X[j])
                push!(Z[j], X[j][i:min(i + nPerGroup - 1, nElements), :]) # add covSel[j] to index columns for j:th obs model parameter
            end
        end
        i += nPerGroup
    end
    groupSizes = length.(Y)
    if nParamObs == 1 # back to original format if only one parameter in obs model
        Z = Z[1]
    end
    return Y, Z, groupSizes
end
