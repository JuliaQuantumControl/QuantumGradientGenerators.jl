# SPDX-FileCopyrightText: © 2026 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

# Evaluation of a `GradGenerator` into a `GradgenOperator`, and in-place
# updates of the `GradgenOperator` with `evaluate!`, also concurrently on
# several threads

using Test
using LinearAlgebra: norm
using StableRNGs: StableRNG
using StaticArrays: SMatrix
using QuantumPropagators: hamiltonian
using QuantumPropagators.Controls: get_parameters, evaluate, evaluate!, StaticParameter
using QuantumPropagators.ParameterizedFunctions: CRABFunction
using QuantumPropagators.Interfaces: check_generator
using QuantumControlTestUtils.RandomObjects: random_matrix, random_state_vector
using QuantumGradientGenerators: GradGenerator, GradgenOperator, GradVector


const N = 4
const T = 5.0


# A Hamiltonian with five control parameters: the derivatives with respect to
# the four coefficients of a CRAB function are time-dependent, and the
# derivative with respect to a `StaticParameter` is a static matrix
function parameterized_hamiltonian(rng)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ĥ₂ = random_matrix(N; hermitian = true, rng)
    crab = CRABFunction(
        2;
        frequencies = [0.8, 1.9],
        shape = t -> sin(π * t / T)^2,
        parameters = [0.5, -0.3, 0.2, 0.4],
    )
    return hamiltonian(Ĥ₀, (Ĥ₁, crab), (Ĥ₂, StaticParameter([0.3])))
end


# The distance between the results of applying the gradient generators `G₁`
# and `G₂` to the gradient vector `Ψ`
dist(G₁, G₂, Ψ) = norm(G₁ * Ψ - G₂ * Ψ)


@testset "In-place evaluation of derivatives" begin

    rng = StableRNG(3141592)
    H = parameterized_hamiltonian(rng)
    G_of_t = GradGenerator(H; wrt = get_parameters(H))
    @test length(G_of_t.derivs) == 5
    static = [k for (k, μ) in enumerate(G_of_t.derivs) if μ isa Matrix]
    @test length(static) == 1
    Ψ = GradVector(random_state_vector(N; rng), G_of_t)
    tlist = collect(range(0, T; length = 101))

    for (args, args′) in (((tlist, 1), (tlist, 50)), ((0.3,), (2.1,)))
        G = evaluate(G_of_t, args...)
        H_op = G.H
        derivs = copy(G.derivs)  # the same objects as in `G.derivs`
        @test evaluate!(G, G_of_t, args′...) === G
        @test G.H === H_op
        @test all(G.derivs[k] === derivs[k] for k in eachindex(derivs))
        @test all(G.derivs[k] === G_of_t.derivs[k] for k in static)
        @test dist(G, evaluate(G_of_t, args′...), Ψ) < 1e-12
        @test dist(G, evaluate(G_of_t, args...), Ψ) > 0.1  # the update did something
    end

    # The in-place evaluation fulfills the requirements of the interface,
    # also for derivatives of different types
    @test check_generator(
        G_of_t;
        state = Ψ,
        tlist,
        for_pwc = true,
        for_time_continuous = true
    )

end


@testset "Independent evaluations" begin

    rng = StableRNG(2718281)
    H = parameterized_hamiltonian(rng)
    G_of_t = GradGenerator(H; wrt = get_parameters(H))
    Ψ = GradVector(random_state_vector(N; rng), G_of_t)
    tlist = collect(range(0, T; length = 101))

    G₁ = evaluate(G_of_t, tlist, 1)
    G₂ = evaluate(G_of_t, tlist, 1)
    for (k, μ) in enumerate(G_of_t.derivs)
        if μ isa Matrix  # static: shared with `G_of_t`, never written
            @test G₁.derivs[k] === G₂.derivs[k] === μ
        else
            @test G₁.derivs[k] !== G₂.derivs[k]
        end
    end
    @test G₁.H !== G₂.H
    Φ₁ = G₁ * Ψ
    evaluate!(G₂, G_of_t, tlist, 50)
    @test norm(G₁ * Ψ - Φ₁) < 1e-14
    @test dist(G₂, evaluate(G_of_t, tlist, 50), Ψ) < 1e-12

end


@testset "Concurrent evaluation (nthreads=$(Threads.nthreads()))" begin

    # Several trajectories with the same dynamical generator, each with its
    # own `GradGenerator` (as in GRAPE) or sharing one, and each propagator
    # with its own `GradgenOperator`
    rng = StableRNG(1618033)
    H = parameterized_hamiltonian(rng)
    u = get_parameters(H)
    G_of_t_shared = GradGenerator(H; wrt = u)
    generators = [isodd(i) ? G_of_t_shared : GradGenerator(H; wrt = u) for i = 1:8]
    tlist = collect(range(0, T; length = 101))
    ops = [evaluate(G_of_t, tlist, 1) for G_of_t in generators]
    final = [10 * i for i in eachindex(ops)]

    Threads.@threads for i in eachindex(ops)
        for n = 1:(length(tlist)-1)
            evaluate!(ops[i], generators[i], tlist, n)
        end
        evaluate!(ops[i], generators[i], tlist, final[i])
    end

    Ψ = GradVector(random_state_vector(N; rng), G_of_t_shared)
    for i in eachindex(ops)
        @test dist(ops[i], evaluate(generators[i], tlist, final[i]), Ψ) < 1e-12
    end

end


@testset "Derivative without in-place evaluation" begin

    rng = StableRNG(1414213)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    ϵ(t) = sin(t)
    a(t) = 2 * sin(t)
    H = hamiltonian(Ĥ₀, (Ĥ₁, ϵ))
    # A time-dependent derivative that evaluates to an (immutable) SMatrix
    μ = ((SMatrix{N,N}(Ĥ₁), a),)
    G_of_t = GradGenerator(H, [μ], [ϵ])
    tlist = collect(range(0, T; length = 101))

    G = evaluate(G_of_t, tlist, 1)
    @test G.derivs[1] isa SMatrix
    evaluate!(G, G_of_t, tlist, 50)
    @test norm(G.derivs[1] - evaluate(μ, tlist, 50)) < 1e-14
    @test norm(G.derivs[1] - evaluate(μ, tlist, 1)) > 0.1

    Ψ = GradVector(random_state_vector(N; rng), G_of_t)
    @test check_generator(
        G_of_t;
        state = Ψ,
        tlist,
        for_pwc = true,
        for_time_continuous = true
    )

end


@testset "Mismatched number of derivatives in evaluate!" begin

    rng = StableRNG(1732050)
    H = parameterized_hamiltonian(rng)
    u = get_parameters(H)
    G_of_t = GradGenerator(H; wrt = u)
    G_of_t_1 = GradGenerator(H; wrt = u, select = [1])
    tlist = collect(range(0, T; length = 101))
    G = evaluate(G_of_t_1, tlist, 1)
    @test_throws DimensionMismatch evaluate!(G, G_of_t, tlist, 2)

end
