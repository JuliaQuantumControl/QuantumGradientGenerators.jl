# SPDX-FileCopyrightText: © 2026 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

using Test
using LinearAlgebra: norm
using StableRNGs: StableRNG
using QuantumPropagators: hamiltonian, propagate, ExpProp
using QuantumPropagators.Controls: evaluate, get_parameters, StaticParameter
using QuantumPropagators.ParameterizedFunctions: CRABFunction
using QuantumControlTestUtils.RandomObjects: random_matrix, random_state_vector
using QuantumGradientGenerators: GradGenerator, GradVector
import ExponentialUtilities


@testset "ExponentialUtilities (inplace=$inplace)" for inplace in (true, false)

    # The Krylov propagation of ExponentialUtilities allocates its result with
    # `similar(Ψ, T)`, which is a `GradVector`, and passes it to `expv!`
    Ĥ₀ = ComplexF64[0 0 0; 0 1.0 0; 0 0 2.1]
    Ĥ₁ = ComplexF64[0 1 0; 1 0 √2; 0 √2 0]
    ϵ(t) = 0.3 * sin(π * t / 5)^2
    G = GradGenerator(hamiltonian(Ĥ₀, (Ĥ₁, ϵ)))
    tlist = collect(range(0, 5; length = 51))
    Ψ₀ = ComplexF64[1, 0, 0]

    Ψ_exact = propagate(GradVector(Ψ₀, 1), G, tlist; method = ExpProp)
    Ψ = propagate(GradVector(Ψ₀, 1), G, tlist; method = ExponentialUtilities, inplace)
    @test Ψ isa GradVector{1,Vector{ComplexF64}}
    @test norm(Ψ.state - Ψ_exact.state) < 1e-12
    @test norm(Ψ.grad_states[1] - Ψ_exact.grad_states[1]) < 1e-12

end


@testset "ExponentialUtilities with mixed derivatives (inplace=$inplace)" for inplace in
                                                                              (true, false)

    # The derivatives with respect to a static parameter (a matrix) and with
    # respect to the CRAB coefficients (an `Operator` after evaluation) have
    # different types, so the type of the derivatives in the evaluated
    # `GradgenOperator` is abstract. ExponentialUtilities allocates its Krylov
    # subspace with `eltype` of the operator, which must still be concrete.
    rng = StableRNG(2365923)
    Ĥ₀ = random_matrix(4; hermitian = true, rng)
    Ĥ₁ = random_matrix(4; hermitian = true, rng)
    Ĥ₂ = random_matrix(4; hermitian = true, rng)
    p = [0.3]
    crab =
        CRABFunction(2; frequencies = [0.8, 1.9], guess = t -> 0.1, shape = t -> 0.3, rng)
    H = hamiltonian(Ĥ₀, (Ĥ₁, StaticParameter(p, 1)), (Ĥ₂, crab))
    G = GradGenerator(H; wrt = get_parameters(H))
    tlist = collect(range(0, 5; length = 21))

    Ĝ = evaluate(G, tlist, 1)
    @test !isconcretetype(eltype(Ĝ.derivs))
    @test eltype(Ĝ) ≡ ComplexF64
    @test eltype(similar(Ĝ)) ≡ ComplexF64

    Ψ₀ = GradVector(random_state_vector(4; rng), G)
    Ψ_exact = propagate(Ψ₀, G, tlist; method = ExpProp)
    Ψ = propagate(Ψ₀, G, tlist; method = ExponentialUtilities, inplace)
    @test norm(Ψ.state - Ψ_exact.state) < 1e-10
    @test maximum(
        k -> norm(Ψ.grad_states[k] - Ψ_exact.grad_states[k]),
        eachindex(Ψ.grad_states)
    ) < 1e-10

end
