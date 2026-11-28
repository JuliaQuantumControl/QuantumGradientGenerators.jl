# SPDX-FileCopyrightText: © 2026 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

# Splitting a gradient generator into groups of derivatives that are
# propagated independently (`split_gradgen`), and combining the resulting
# gradient vectors (`combine_gradvecs`, `combine_gradvecs!`)

using Test
using LinearAlgebra: norm
using StableRNGs: StableRNG
using StaticArrays: SVector
using QuantumPropagators:
    hamiltonian, propagate, init_prop, prop_step!, ExpProp, Cheby, Newton
using QuantumPropagators.Controls: get_parameters, evaluate, StaticParameter
using QuantumPropagators.ParameterizedFunctions: CRABFunction
using QuantumControlTestUtils.RandomObjects: random_matrix, random_state_vector
using QuantumGradientGenerators:
    GradGenerator,
    GradVector,
    split_gradgen,
    combine_gradvecs,
    combine_gradvecs!,
    frozen_internalnorm,
    flat_internalnorm
using QuantumGradientGenerators: _split_ranges
import ExponentialUtilities
import OrdinaryDiffEq
using OrdinaryDiffEq: Vern9


const T = 5.0
const N = 4


# The maximum norm of the difference between the states and gradient states
# of two gradient vectors
function max_diff(Ψ₁::GradVector, Ψ₂::GradVector)
    @assert length(Ψ₁.grad_states) == length(Ψ₂.grad_states)
    diffs = [norm(Ψ₁.state - Ψ₂.state)]
    for (Φ₁, Φ₂) in zip(Ψ₁.grad_states, Ψ₂.grad_states)
        push!(diffs, norm(Φ₁ - Φ₂))
    end
    return maximum(diffs)
end


# Whether the states and gradient states of two gradient vectors are identical
# (for copies; propagation results are compared with `max_diff`, since the
# rounding errors of BLAS and other libraries can depend on, e.g., the memory
# alignment of the vectors)
bitwise_equal(Ψ₁::GradVector, Ψ₂::GradVector) =
    (Ψ₁.state == Ψ₂.state) && (Ψ₁.grad_states == Ψ₂.grad_states)


# The central finite-difference derivative of `propagate(Ψ₀, H, tlist; kwargs...)`
# with respect to each element of the parameters `u` of `H`
function fd_derivs(Ψ₀, H, tlist, u; h = 1e-5, kwargs...)
    derivs = Vector{Vector{ComplexF64}}(undef, length(u))
    for n in eachindex(u)
        u₀ = u[n]
        u[n] = u₀ + h
        Ψ_plus = propagate(Ψ₀, H, tlist; kwargs...)
        u[n] = u₀ - h
        Ψ_minus = propagate(Ψ₀, H, tlist; kwargs...)
        u[n] = u₀
        derivs[n] = (Ψ_plus - Ψ_minus) / 2h
    end
    return derivs
end


# A Hamiltonian with a static parameter block `p` (of which `p[2]` does not
# enter the Hamiltonian, so that its derivative is dropped), five CRAB
# coefficients, and a control that is not a parameter
function parameterized_hamiltonian(rng; N = N)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ĥ₂ = random_matrix(N; hermitian = true, rng)
    p = [0.3, 0.7, -0.2]
    shape(t) = 0.3 * sin(π * t / T)^2
    crab = CRABFunction(2; frequencies = [0.8, 1.9], guess = t -> 0.1, shape, rng)
    ϵ(t) = 0.2 * sin(π * t / T)^2
    return hamiltonian(
        Ĥ₀,
        (Ĥ₁, StaticParameter(p, 1)),
        (Ĥ₂, StaticParameter(p, 3)),
        (Ĥ₁, crab),
        (Ĥ₂, ϵ)
    )
end


# Propagate each group separately (on the current thread) and combine
propagate_split(Gs, Ψs, tlist; kwargs...) =
    combine_gradvecs([propagate(Ψs[g], Gs[g], tlist; kwargs...) for g in eachindex(Gs)])


@testset "Split ranges" begin

    for K = 0:13, n = 1:16
        ranges = _split_ranges(K, n)
        @test ranges isa Vector{UnitRange{Int}}
        if K == 0
            @test ranges == [1:0]
        else
            @test length(ranges) == min(n, K)
            @test reduce(vcat, collect.(ranges)) == collect(1:K)  # in order
            sizes = length.(ranges)
            @test all(>=(1), sizes)
            @test maximum(sizes) - minimum(sizes) <= 1
            @test issorted(sizes; rev = true)  # larger groups first
        end
    end
    @test _split_ranges(10, 4) == [1:3, 4:6, 7:8, 9:10]
    @test _split_ranges(10, 1) == [1:10]
    @test _split_ranges(3, 8) == [1:1, 2:2, 3:3]
    @test _split_ranges(6, 3) == [1:2, 3:4, 5:6]
    @test_throws ArgumentError _split_ranges(5, 0)
    @test_throws ArgumentError _split_ranges(5, -1)
    @test_throws ArgumentError _split_ranges(0, 0)
    @test_throws ArgumentError _split_ranges(-1, 2)

end


@testset "Split generator" begin

    rng = StableRNG(2001)
    H = parameterized_hamiltonian(rng)
    u = get_parameters(H)
    @test length(u) == 8
    # Without `p[2]` (dropped) and the first CRAB coefficient (not selected)
    G = GradGenerator(H; wrt = u, select = [1, 2, 3, 5, 6, 7, 8])
    @test G.wrt_indices == [1, 3, 5, 6, 7, 8]
    K = length(G.wrt_indices)

    for n = 1:8
        Gs = split_gradgen(G, n)
        @test Gs isa Vector{<:GradGenerator}
        @test length(Gs) == min(n, K)
        @test reduce(vcat, [Gᵢ.wrt_indices for Gᵢ in Gs]) == G.wrt_indices
        ranges = _split_ranges(K, n)
        for (g, r) in enumerate(ranges)
            @test Gs[g].wrt_indices == G.wrt_indices[r]
            @test Gs[g].H === G.H
            @test Gs[g].wrt === G.wrt
            @test length(Gs[g].derivs) == length(r)
            @test all(Gs[g].derivs[j] === G.derivs[k] for (j, k) in enumerate(r))
        end
    end
    Gs = split_gradgen(G, 4)
    @test [Gᵢ.wrt_indices for Gᵢ in Gs] == [[1, 3], [5, 6], [7], [8]]

    # A single derivative
    G = GradGenerator(H; wrt = u, select = [3])
    Gs = split_gradgen(G, 4)
    @test length(Gs) == 1
    @test Gs[1].wrt_indices == [3]
    @test Gs[1].derivs[1] === G.derivs[1]

    # Gradient generator for the controls (the default `wrt`)
    G = GradGenerator(H)
    K = length(G.wrt_indices)
    @test K > 1
    Gs = split_gradgen(G, 2)
    @test length(Gs) == 2
    @test all(Gᵢ.wrt === G.wrt for Gᵢ in Gs)
    @test reduce(vcat, [Gᵢ.derivs for Gᵢ in Gs]) == G.derivs

    # No derivatives
    G = GradGenerator(H; wrt = u, select = [2])
    @test isempty(G.wrt_indices)
    Gs = split_gradgen(G, 4)
    @test length(Gs) == 1
    @test Gs[1] === G
    Ψ = GradVector(random_state_vector(N; rng), G)
    Gs, Ψs = split_gradgen(G, Ψ, 4)
    @test Gs[1] === G
    @test length(Ψs) == 1
    @test Ψs[1].state == Ψ.state
    @test Ψs[1].state !== Ψ.state
    @test isempty(Ψs[1].grad_states)

    @test_throws ArgumentError split_gradgen(G, 0)
    @test_throws ArgumentError split_gradgen(G, Ψ, 0)

end


@testset "Split and combine vectors" begin

    rng = StableRNG(2002)
    H = parameterized_hamiltonian(rng)
    G = GradGenerator(H; wrt = get_parameters(H))
    @test G.wrt_indices == [1, 3, 4, 5, 6, 7, 8]
    K = length(G.wrt_indices)
    state = random_state_vector(N; rng)
    grad_states = [random_state_vector(N; rng) for _ = 1:K]
    Ψ = GradVector{K,Vector{ComplexF64}}(state, grad_states)

    for n = 1:8
        Gs, Ψs = split_gradgen(G, Ψ, n)
        @test length(Gs) == length(Ψs) == min(n, K)
        @test [Gᵢ.wrt_indices for Gᵢ in Gs] == [Gᵢ.wrt_indices for Gᵢ in split_gradgen(G, n)]
        for g in eachindex(Gs)
            r = _split_ranges(K, n)[g]
            @test Ψs[g] isa GradVector{length(r),Vector{ComplexF64}}
            @test Ψs[g].state == Ψ.state
            @test Ψs[g].grad_states == Ψ.grad_states[r]
            # No aliasing: every group propagates its own vector
            @test Ψs[g].state !== Ψ.state
            @test all(Ψs[g].grad_states[j] !== Ψ.grad_states[k] for (j, k) in enumerate(r))
        end
        if length(Ψs) > 1
            @test Ψs[1].state !== Ψs[2].state
        end
        Ψ_combined = combine_gradvecs(Ψs)
        @test Ψ_combined isa typeof(Ψ)
        @test Ψ_combined.state == Ψ.state
        @test Ψ_combined.grad_states == Ψ.grad_states
        @test Ψ_combined.state !== Ψs[1].state
        @test all(Ψ_combined.grad_states[k] !== Ψ.grad_states[k] for k = 1:K)

        Ψ_target = GradVector(random_state_vector(N; rng), K)
        @test combine_gradvecs!(Ψ_target, Ψs) === Ψ_target
        @test Ψ_target.state == Ψ.state
        @test Ψ_target.grad_states == Ψ.grad_states
    end

    # The state is taken from the first group
    Gs, Ψs = split_gradgen(G, Ψ, 2)
    Ψs[2].state .= 0
    @test combine_gradvecs(Ψs).state == Ψ.state

    # Errors
    @test_throws ArgumentError split_gradgen(G, Ψ, 0)
    @test_throws DimensionMismatch split_gradgen(G, GradVector(state, K - 1), 2)
    @test_throws DimensionMismatch split_gradgen(G, GradVector(state, K + 1), 2)
    @test_throws DimensionMismatch combine_gradvecs!(GradVector(state, K - 1), Ψs)
    @test_throws "7 gradient states in total" combine_gradvecs!(
        GradVector(state, K + 1),
        Ψs
    )
    @test_throws ArgumentError combine_gradvecs(GradVector{0,Vector{ComplexF64}}[])
    @test_throws ArgumentError combine_gradvecs!(Ψ, GradVector{0,Vector{ComplexF64}}[])
    Ψs_mixed = [Ψs[1], GradVector(ComplexF32.(state), 2)]
    @test_throws ArgumentError combine_gradvecs(Ψs_mixed)
    @test_throws ArgumentError combine_gradvecs([Ψs[1], Ψ.state])
    @test_throws ArgumentError combine_gradvecs!(Ψ, [Ψs[1], Ψ.state])

    # Any vector of gradient vectors, e.g., from collecting results on threads
    Ψs_any = Any[Ψs...]
    @test bitwise_equal(combine_gradvecs(Ψs_any), Ψ)
    Ψ_target = GradVector(random_state_vector(N; rng), K)
    @test bitwise_equal(combine_gradvecs!(Ψ_target, Ψs_any), Ψ)

    # States of the wrong size
    Gs_large, Ψs_large = split_gradgen(G, GradVector(random_state_vector(2N; rng), K), 2)
    @test_throws DimensionMismatch combine_gradvecs!(GradVector(state, K), Ψs_large)
    @test_throws "must have size (4,), not (8,)" combine_gradvecs!(
        GradVector(state, K),
        Ψs_large
    )
    @test_throws DimensionMismatch combine_gradvecs!(
        GradVector(random_state_vector(2N; rng), K),
        Ψs
    )
    @test_throws DimensionMismatch combine_gradvecs([Ψs[1], Ψs_large[2]])
    Ψs_bad = deepcopy(Ψs)
    Ψs_bad[2].grad_states[1] = random_state_vector(2N; rng)
    @test_throws DimensionMismatch combine_gradvecs(Ψs_bad)
    @test_throws DimensionMismatch combine_gradvecs!(GradVector(state, K), Ψs_bad)

    # Immutable states
    Ψ_static = GradVector(SVector{N}(state), K)
    Gs, Ψs = split_gradgen(G, Ψ_static, 3)
    Ψ_combined = combine_gradvecs(Ψs)
    @test Ψ_combined isa typeof(Ψ_static)
    @test Ψ_combined.state == Ψ_static.state
    @test_throws ArgumentError combine_gradvecs!(Ψ_static, Ψs)
    @test_throws "Use `combine_gradvecs` instead" combine_gradvecs!(Ψ_static, Ψs)

end


@testset "Propagate split groups" begin

    rng = StableRNG(2003)
    H = parameterized_hamiltonian(rng)
    u = get_parameters(H)
    G = GradGenerator(H; wrt = u, select = [1, 2, 3, 5, 6, 7, 8])
    @test G.wrt_indices == [1, 3, 5, 6, 7, 8]
    Ψ₀ = GradVector(random_state_vector(N; rng), G)
    tlist = collect(range(0, T; length = 101))

    # The propagation of the state does not depend on the gradient states:
    # the groups give the same result up to rounding errors, for `ExpProp`
    # from the evaluation of the matrix exponential for a different matrix
    for n in (2, 4, 6)
        Ψ = propagate(Ψ₀, G, tlist; method = ExpProp)
        Gs, Ψs = split_gradgen(G, Ψ₀, n)
        @test max_diff(propagate_split(Gs, Ψs, tlist; method = ExpProp), Ψ) < 1e-12
    end
    # For `Cheby` with the spectral range from an exact diagonalization (for a
    # Hilbert space dimension of at most 32), every group performs the same
    # operations on its state and gradient states as the full propagation
    @assert N <= 32
    for n in (2, 4, 6)
        Ψ = propagate(Ψ₀, G, tlist; method = Cheby)
        Gs, Ψs = split_gradgen(G, Ψ₀, n)
        Ψ_split = [propagate(Ψs[g], Gs[g], tlist; method = Cheby) for g in eachindex(Gs)]
        @test max_diff(combine_gradvecs(Ψ_split), Ψ) < 1e-13
        @test maximum(norm(Ψg.state - Ψ.state) for Ψg in Ψ_split) < 1e-13
    end

    # The gradient is the derivative of the propagated state
    Gs, Ψs = split_gradgen(G, Ψ₀, 4)
    Ψ = propagate_split(Gs, Ψs, tlist; method = ExpProp)
    dΨ_fd = fd_derivs(Ψ₀.state, H, tlist, u; method = ExpProp)
    scale = maximum(norm, dΨ_fd)
    @test maximum(
        norm(Ψ.grad_states[k] - dΨ_fd[n]) for (k, n) in enumerate(G.wrt_indices)
    ) / scale < 1e-8

    # ODE solver with the frozen norm: the time steps depend only on the state
    ode_kwargs = (; method = OrdinaryDiffEq, alg = Vern9(), reltol = 1e-8, abstol = 1e-8)
    for internalnorm in (nothing, frozen_internalnorm)
        kwargs = isnothing(internalnorm) ? ode_kwargs : (; ode_kwargs..., internalnorm)
        Ψ = propagate(Ψ₀, G, [0.0, T]; kwargs...)
        Gs, Ψs = split_gradgen(G, Ψ₀, 4)
        @test max_diff(propagate_split(Gs, Ψs, [0.0, T]; kwargs...), Ψ) < 1e-13
    end

    # Krylov methods and the ODE solver with the flat norm: the Krylov
    # subspace and the time steps depend on the gradient states, so the
    # results agree only within the tolerance of the propagator
    Ψ_exact = propagate(Ψ₀, G, tlist; method = ExpProp)
    for method in (Newton, ExponentialUtilities)
        Gs, Ψs = split_gradgen(G, Ψ₀, 4)
        @test max_diff(propagate_split(Gs, Ψs, tlist; method), Ψ_exact) < 1e-10
    end
    kwargs = (; ode_kwargs..., internalnorm = flat_internalnorm)
    Ψ = propagate(Ψ₀, G, [0.0, T]; kwargs...)
    Gs, Ψs = split_gradgen(G, Ψ₀, 4)
    Ψ_split = [propagate(Ψs[g], Gs[g], [0.0, T]; kwargs...) for g in eachindex(Gs)]
    @test max_diff(combine_gradvecs(Ψ_split), Ψ) < 1e-6
    @test maximum(norm(Ψg.state - Ψ.state) for Ψg in Ψ_split) < 1e-6

end


@testset "Propagate split groups with Cheby (N > 32)" begin

    # Above a Hilbert space dimension of 32, `Cheby` estimates the spectral
    # range with an Arnoldi iteration from a random starting vector, so the
    # spectral range and the result differ slightly between the groups
    N_large = 40
    rng = StableRNG(2005)
    H = parameterized_hamiltonian(rng; N = N_large)
    G = GradGenerator(H; wrt = get_parameters(H))
    Ψ₀ = GradVector(random_state_vector(N_large; rng), G)
    tlist = collect(range(0, T; length = 101))
    Ψ_exact = propagate(Ψ₀, G, tlist; method = ExpProp)
    Gs, Ψs = split_gradgen(G, Ψ₀, 3)
    Ψ = propagate_split(Gs, Ψs, tlist; method = Cheby)
    @test max_diff(Ψ, Ψ_exact) < 1e-10

    # With an explicit spectral range, the groups perform the same operations as
    # the full propagation
    E_min, E_max = (-10.0, 10.0)
    Ψ_full = propagate(Ψ₀, G, tlist; method = Cheby, E_min, E_max)
    Ψ_split = [
        propagate(Ψs[g], Gs[g], tlist; method = Cheby, E_min, E_max) for g in eachindex(Gs)
    ]
    @test max_diff(combine_gradvecs(Ψ_split), Ψ_full) < 1e-12
    @test maximum(norm(Ψg.state - Ψ_full.state) for Ψg in Ψ_split) < 1e-12
    @test max_diff(Ψ_full, Ψ_exact) < 1e-10

end


@testset "Threaded propagation (nthreads = $(Threads.nthreads()))" begin

    rng = StableRNG(2004)
    H = parameterized_hamiltonian(rng)
    G = GradGenerator(H; wrt = get_parameters(H))
    K = length(G.wrt_indices)
    Ψ₀ = GradVector(random_state_vector(N; rng), G)
    tlist = collect(range(0, T; length = 101))
    G_op_before = Array(evaluate(G, tlist, 50))
    n = max(Threads.nthreads(), 4)

    for method in (ExpProp, Cheby)
        Gs, Ψs = split_gradgen(G, Ψ₀, n)
        Ψ_serial = propagate_split(Gs, Ψs, tlist; method)
        Ψs_threaded = similar(Ψs)
        Threads.@threads for g in eachindex(Gs)
            Ψs_threaded[g] = propagate(Ψs[g], Gs[g], tlist; method)
        end
        @test max_diff(combine_gradvecs(Ψs_threaded), Ψ_serial) < 1e-13
    end

    # With `init_prop` and `prop_step!`, mapping the gradient states directly
    # into the gradient with respect to all variables
    Gs, Ψs = split_gradgen(G, Ψ₀, n)
    gradient = [zero(Ψ₀.state) for _ in G.wrt]
    Threads.@threads for g in eachindex(Gs)
        propagator = init_prop(Ψs[g], Gs[g], tlist; method = Cheby)
        for _ = 1:(length(tlist)-1)
            prop_step!(propagator)
        end
        for (j, k) in enumerate(Gs[g].wrt_indices)
            gradient[k] = propagator.state.grad_states[j]
        end
    end
    Ψ = propagate(Ψ₀, G, tlist; method = Cheby)
    @test maximum(
        norm(gradient[k] - Ψ.grad_states[j]) for (j, k) in enumerate(G.wrt_indices)
    ) < 1e-12
    @test norm(gradient[2]) == 0.0  # dropped derivative

    # Evaluating the sub-generators on different threads does not change `G`
    @test Array(evaluate(G, tlist, 50)) == G_op_before

end
