# SPDX-FileCopyrightText: © 2026 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

# Gradient generators for the derivatives with respect to control parameters
# (`GradGenerator(H; wrt = parameters)`) and with respect to a given list of
# controls (`GradGenerator(H; wrt = controls)`), for a subset of the variables
# (`select`), and without the derivatives that are `nothing`

using Test
using LinearAlgebra: norm, dot, mul!
using StableRNGs: StableRNG
using QuantumPropagators: hamiltonian, propagate, ExpProp, Cheby
using QuantumPropagators.Controls:
    get_controls, get_parameters, combine_parameters, evaluate, StaticParameter
using QuantumPropagators.ParameterizedFunctions: CRABFunction, VariedFrequencyCRABFunction
using QuantumPropagators.Interfaces: supports_matrix_interface
using QuantumControl.Interfaces: check_generator
using QuantumControlTestUtils.RandomObjects: random_matrix, random_state_vector
using QuantumGradientGenerators: GradGenerator, GradgenOperator, GradVector
using RecursiveArrayTools: ArrayPartition
import OrdinaryDiffEq
using OrdinaryDiffEq: Vern9


const T = 5.0
const N = 4


# The central finite-difference derivative of `propagate(Ψ₀, H, tlist; kwargs...)`
# with respect to each element of the parameters `u` of `H`. The parameters are
# perturbed in place and restored afterwards.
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


# The maximum error of the gradient states of `Ψ` for the gradient generator
# `G`, relative to the derivatives `derivs[n]` with respect to all variables
# `G.wrt[n]`, normalized to the largest derivative. The gradient state
# `Ψ.grad_states[k]` is the derivative with respect to `G.wrt[G.wrt_indices[k]]`.
function max_rel_error(Ψ, derivs, G)
    @assert length(Ψ.grad_states) == length(G.wrt_indices)
    scale = maximum(norm, derivs)
    errors = (norm(Ψ.grad_states[k] - derivs[n]) for (k, n) in enumerate(G.wrt_indices))
    return maximum(errors) / scale
end


# The indices of the variables in `G.wrt` for which `G` has no derivative
dropped_indices(G) = setdiff(eachindex(G.wrt), G.wrt_indices)


@testset "StaticParameter" begin

    rng = StableRNG(1001)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ĥ₂ = random_matrix(N; hermitian = true, rng)
    Ψ₀ = random_state_vector(N; rng)
    tlist = collect(range(0, T; length = 101))

    # Only the first and third elements of `p` enter the generator, so the
    # derivative with respect to `p[2]` is dropped
    p = [0.3, 0.7, -0.2]
    ϵ(t) = 0.2 * sin(π * t / T)^2
    H = hamiltonian(Ĥ₀, (Ĥ₁, StaticParameter(p, 1)), (Ĥ₂, StaticParameter(p, 3)), (Ĥ₁, ϵ))

    u = get_parameters(H)
    @test u isa ArrayPartition
    G = GradGenerator(H; wrt = u)
    @test G.wrt === u
    @test G.wrt_indices == [1, 3]
    @test G.derivs == [Ĥ₁, Ĥ₂]
    @test get_controls(G) == get_controls(H)
    @test get_parameters(G) == u

    Ψ = propagate(GradVector(Ψ₀, G), G, tlist; method = ExpProp)
    @test length(Ψ.grad_states) == 2
    @test norm(Ψ.state - propagate(Ψ₀, H, tlist; method = ExpProp)) < 1e-12
    dΨ_fd = fd_derivs(Ψ₀, H, tlist, u; method = ExpProp)
    @test norm(dΨ_fd[2]) == 0.0  # the dropped derivative is zero
    @test max_rel_error(Ψ, dΨ_fd, G) < 1e-8

    # The gradient generator remains valid when the parameters change
    p .= [-0.1, 0.4, 0.5]
    Ψ = propagate(GradVector(Ψ₀, G), G, tlist; method = ExpProp)
    @test max_rel_error(Ψ, fd_derivs(Ψ₀, H, tlist, u; method = ExpProp), G) < 1e-8

    # Problem-level parameters with a block that `H` does not hold
    q = [1.0, 2.0]
    u_problem = combine_parameters(q, u)
    G = GradGenerator(H; wrt = u_problem)
    @test G.wrt === u_problem
    @test G.wrt_indices == [3, 5]
    @test G.derivs == [Ĥ₁, Ĥ₂]
    Ψ = propagate(GradVector(Ψ₀, G), G, tlist; method = ExpProp)
    dΨ_fd = fd_derivs(Ψ₀, H, tlist, u_problem; method = ExpProp)
    @test dropped_indices(G) == [1, 2, 4]
    @test all(norm(dΨ_fd[n]) == 0.0 for n in dropped_indices(G))
    @test max_rel_error(Ψ, dΨ_fd, G) < 1e-8

    # A single block
    G = GradGenerator(H; wrt = combine_parameters(p))
    @test G.wrt_indices == [1, 3]
    @test G.wrt.x === (p,)

end


@testset "Selected parameters" begin

    rng = StableRNG(1007)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ĥ₂ = random_matrix(N; hermitian = true, rng)
    Ψ₀ = random_state_vector(N; rng)
    tlist = collect(range(0, T; length = 101))

    p = [0.3, 0.7, -0.2]
    shape(t) = 0.3 * sin(π * t / T)^2
    crab = CRABFunction(1; frequencies = [0.8], guess = t -> 0.1, shape, rng)
    H = hamiltonian(
        Ĥ₀,
        (Ĥ₁, StaticParameter(p, 1)),
        (Ĥ₂, StaticParameter(p, 3)),
        (Ĥ₁, crab)
    )
    u = get_parameters(H)
    @test length(u) == 6  # p, and c₀, one cosine and one sine coefficient
    G_full = GradGenerator(H; wrt = u)
    @test G_full.wrt_indices == [1, 3, 4, 5, 6]

    # An element-level subset of the block `p`, plus a CRAB coefficient. The
    # order of `select` does not matter, and `p[2]` is dropped since `H` does
    # not depend on it.
    G = GradGenerator(H; wrt = u, select = [5, 3, 2])
    @test G.wrt === u
    @test G.wrt.x[1] === p
    @test G.wrt_indices == [3, 5]
    @test G.derivs[1] == Ĥ₂
    for method in (ExpProp, Cheby)
        Ψ_full = propagate(GradVector(Ψ₀, G_full), G_full, tlist; method)
        Ψ = propagate(GradVector(Ψ₀, G), G, tlist; method)
        @test norm(Ψ.state - Ψ_full.state) < 1e-12
        for (k, n) in enumerate(G.wrt_indices)
            k_full = findfirst(==(n), G_full.wrt_indices)
            @test norm(Ψ.grad_states[k] - Ψ_full.grad_states[k_full]) < 1e-12
        end
    end
    Ψ = propagate(GradVector(Ψ₀, G), G, tlist; method = ExpProp)
    @test max_rel_error(Ψ, fd_derivs(Ψ₀, H, tlist, u; method = ExpProp), G) < 1e-8

    # All selected derivatives dropped
    G = GradGenerator(H; wrt = u, select = [2])
    @test G.wrt_indices == Int[]
    @test isempty(G.derivs)

    # With the same `select`, the keyword and the positional form agree
    @test GradGenerator(H, u; select = [3, 1]).wrt_indices == [1, 3]

end


@testset "CRAB parameters" begin

    rng = StableRNG(1002)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ψ₀ = random_state_vector(N; rng)
    tlist = collect(range(0, T; length = 201))
    shape(t) = 0.3 * sin(π * t / T)^2

    crab = CRABFunction(
        2;
        frequencies = [0.8, 1.9],
        guess = t -> 0.1,
        shape,
        rng,
        random_amplitude = true,
    )
    H = hamiltonian(Ĥ₀, (Ĥ₁, crab))
    u = get_parameters(H)
    @test length(u) == 5  # c₀, two cosine and two sine coefficients
    G = GradGenerator(H; wrt = u)
    @test G.wrt === u
    @test G.wrt_indices == 1:5

    # Piecewise-constant propagation: the gradient is the exact derivative of
    # the propagated state
    Ψ = propagate(GradVector(Ψ₀, G), G, tlist; method = ExpProp)
    @test max_rel_error(Ψ, fd_derivs(Ψ₀, H, tlist, u; method = ExpProp), G) < 1e-8

    # Time-continuous propagation with an ODE solver
    ode_kwargs = (; method = OrdinaryDiffEq, alg = Vern9(), reltol = 1e-12, abstol = 1e-12)
    Ψ = propagate(GradVector(Ψ₀, G), G, [0.0, T]; ode_kwargs...)
    dΨ_fd = fd_derivs(Ψ₀, H, [0.0, T], u; h = 1e-4, ode_kwargs...)
    @test max_rel_error(Ψ, dΨ_fd, G) < 1e-6

end


@testset "VariedFrequencyCRABFunction parameters" begin

    rng = StableRNG(1003)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ψ₀ = random_state_vector(N; rng)
    tlist = collect(range(0, T; length = 201))
    shape(t) = 0.3 * sin(π * t / T)^2

    crab = VariedFrequencyCRABFunction(2; frequencies = [0.8, 1.9], shape, rng)
    H = hamiltonian(Ĥ₀, (Ĥ₁, crab))
    u = get_parameters(H)
    @test length(u) == 6  # two cosine, two sine, and two frequency parameters
    G = GradGenerator(H; wrt = u)
    @test G.wrt_indices == 1:6

    Ψ = propagate(GradVector(Ψ₀, G), G, tlist; method = ExpProp)
    @test max_rel_error(Ψ, fd_derivs(Ψ₀, H, tlist, u; method = ExpProp), G) < 1e-8

    ode_kwargs = (; method = OrdinaryDiffEq, alg = Vern9(), reltol = 1e-12, abstol = 1e-12)
    Ψ = propagate(GradVector(Ψ₀, G), G, [0.0, T]; ode_kwargs...)
    dΨ_fd = fd_derivs(Ψ₀, H, [0.0, T], u; h = 1e-4, ode_kwargs...)
    @test max_rel_error(Ψ, dΨ_fd, G) < 1e-6

end


@testset "Controls in a different order, and subsets" begin

    # The scenario of GRAPE issue #129: the trajectories of a control problem
    # depend on the problem's controls in a different order, or on a subset of
    # them. The gradient states must map to the problem's controls.

    rng = StableRNG(1004)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ĥ₂ = random_matrix(N; hermitian = true, rng)
    Ψ₀ = random_state_vector(N; rng)
    ϵ₁(t) = 0.2
    ϵ₂(t) = -0.3
    controls = (ϵ₁, ϵ₂)
    dt = 0.7
    tlist = [0.0, dt]
    vals = IdDict(ϵ₁ => 0.2, ϵ₂ => -0.3)

    # The derivative of a single time step with respect to each control value
    function fd_control_derivs(H; h = 1e-6)
        derivs = Vector{Vector{ComplexF64}}()
        for ϵ in controls
            vals_plus = IdDict(vals..., ϵ => vals[ϵ] + h)
            vals_minus = IdDict(vals..., ϵ => vals[ϵ] - h)
            U_plus = exp(-1im * Array(evaluate(H, tlist, 1; vals_dict = vals_plus)) * dt)
            U_minus = exp(-1im * Array(evaluate(H, tlist, 1; vals_dict = vals_minus)) * dt)
            push!(derivs, (U_plus - U_minus) * Ψ₀ / 2h)
        end
        return derivs
    end

    function propagate_step(G)
        Ψ = GradVector(Ψ₀, G)
        G_op = evaluate(G, tlist, 1; vals_dict = vals)
        Ψ_full = exp(-1im * Array(G_op) * dt) * convert(Vector{ComplexF64}, Ψ)
        return convert(typeof(Ψ), Ψ_full)
    end

    # The gradient with respect to each of the problem's `controls`, from the
    # gradient states of `Ψ` for the gradient generator `G`. For a control that
    # the trajectory does not depend on, the gradient is zero.
    function control_gradient(Ψ, G)
        @assert G.wrt == collect(controls)
        grad = [zero(Ψ.state) for _ in controls]
        for (k, l) in enumerate(G.wrt_indices)
            grad[l] = Ψ.grad_states[k]
        end
        return grad
    end

    H_swapped = hamiltonian(Ĥ₀, (Ĥ₂, ϵ₂), (Ĥ₁, ϵ₁))
    @test get_controls(H_swapped) == (ϵ₂, ϵ₁)
    G = GradGenerator(H_swapped; wrt = controls)
    @test G.wrt == [ϵ₁, ϵ₂]
    @test G.wrt isa Vector
    @test G.wrt_indices == [1, 2]
    @test G.derivs == [Ĥ₁, Ĥ₂]
    Ψ = propagate_step(G)
    @test max_rel_error(Ψ, fd_control_derivs(H_swapped), G) < 1e-8
    # Without `wrt`, the gradient states are in the order of the controls of
    # the generator
    @test GradGenerator(H_swapped).derivs == [Ĥ₂, Ĥ₁]
    @test GradGenerator(H_swapped).wrt == [ϵ₂, ϵ₁]
    @test GradGenerator(H_swapped).wrt_indices == [1, 2]

    H_subset = hamiltonian(Ĥ₀, (Ĥ₂, ϵ₂))
    G = GradGenerator(H_subset; wrt = controls)
    @test G.wrt == [ϵ₁, ϵ₂]
    @test G.wrt_indices == [2]
    @test G.derivs == [Ĥ₂]
    Ψ = propagate_step(G)
    @test length(Ψ.grad_states) == 1
    dΨ_fd = fd_control_derivs(H_subset)
    @test norm(dΨ_fd[1]) == 0.0
    grad = control_gradient(Ψ, G)
    @test norm(grad[1]) == 0.0
    @test norm(grad[2] - dΨ_fd[2]) / norm(dΨ_fd[2]) < 1e-8

    # Also with a vector of controls, and for a propagation with ExpProp (on
    # two time steps, which for constant controls is the same as one step)
    G = GradGenerator(H_subset; wrt = [ϵ₁, ϵ₂])
    @test G.wrt == [ϵ₁, ϵ₂]
    @test G.wrt_indices == [2]
    Ψ = propagate(GradVector(Ψ₀, G), G, [0.0, dt / 2, dt]; method = ExpProp)
    @test max_rel_error(Ψ, fd_control_derivs(H_subset), G) < 1e-8

    @test check_generator(
        G;
        state = GradVector(Ψ₀, G),
        tlist = collect(range(0, T; length = 11)),
        for_gradient_optimization = false
    )

end


@testset "Keyword and positional wrt" begin

    # `GradGenerator(H; wrt)` is the public interface, and forwards to the
    # positional `GradGenerator(H, wrt)`
    rng = StableRNG(1004)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ĥ₂ = random_matrix(N; hermitian = true, rng)
    p = [0.3, 0.7]
    ϵ₁(t) = 0.2
    ϵ₂(t) = -0.1
    ϵ₃(t) = 0.0
    H = hamiltonian(Ĥ₀, (Ĥ₁, StaticParameter(p, 1)), (Ĥ₂, ϵ₂), (Ĥ₁, ϵ₁))

    controls = (ϵ₁, ϵ₂, ϵ₃)
    G_kw = GradGenerator(H; wrt = controls)
    G_pos = GradGenerator(H, controls)
    @test G_kw.derivs == G_pos.derivs == [Ĥ₁, Ĥ₂]
    @test G_kw.wrt == G_pos.wrt == [ϵ₁, ϵ₂, ϵ₃]
    @test G_kw.wrt_indices == G_pos.wrt_indices == [1, 2]

    u = combine_parameters([1.0], get_parameters(H))
    G_kw = GradGenerator(H; wrt = u)
    G_pos = GradGenerator(H, u)
    @test G_kw.derivs == G_pos.derivs == [Ĥ₁]
    @test G_kw.wrt === G_pos.wrt === u
    @test G_kw.wrt_indices == G_pos.wrt_indices == [2]

    # The default `wrt` are the controls of `H`, which `H` all depends on
    G_default = GradGenerator(H)
    @test G_default.derivs == GradGenerator(H; wrt = get_controls(H)).derivs
    @test G_default.wrt == collect(get_controls(H))
    @test G_default.wrt_indices == 1:length(get_controls(H))

end


@testset "Invalid wrt" begin

    rng = StableRNG(1005)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    pulse = rand(rng, 10)
    H = hamiltonian(Ĥ₀, (Ĥ₁, pulse))

    # A vector of real numbers (e.g., a single pulse, or a parameter block) is
    # neither a list of controls nor the parameters
    @test_throws ArgumentError GradGenerator(H; wrt = pulse)
    @test_throws "pass `(ϵ,)`" GradGenerator(H; wrt = pulse)
    @test_throws "combine_parameters(block)" GradGenerator(H; wrt = [0.1, 0.2])
    @test GradGenerator(H; wrt = (pulse,)).derivs == [Ĥ₁]

    @test_throws DimensionMismatch GradGenerator(H, [Ĥ₁], (pulse, pulse))
    G = GradGenerator(H, [Ĥ₁], (pulse,))
    @test G.wrt === (pulse,)
    @test G.wrt_indices == [1]

end


@testset "Explicit derivatives" begin

    rng = StableRNG(1008)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ĥ₂ = random_matrix(N; hermitian = true, rng)
    ϵ₁(t) = 0.2
    ϵ₂(t) = -0.3
    ϵ₃(t) = 0.1
    H = hamiltonian(Ĥ₀, (Ĥ₁, ϵ₁), (Ĥ₂, ϵ₃))
    wrt = (ϵ₁, ϵ₂, ϵ₃)

    # Derivatives for all of `wrt`, with `nothing` for `ϵ₂`
    G = GradGenerator(H, [Ĥ₁, nothing, Ĥ₂], wrt)
    @test G.wrt === wrt
    @test G.wrt_indices == [1, 3]
    @test G.derivs == [Ĥ₁, Ĥ₂]
    @test G.derivs isa Vector{Matrix{ComplexF64}}
    G = GradGenerator(H, [Ĥ₁, nothing, Ĥ₂], wrt; select = [3, 2])
    @test G.wrt_indices == [3]
    @test G.derivs == [Ĥ₂]

    # Derivatives for given indices
    G = GradGenerator(H, [Ĥ₂], wrt, [3])
    @test G.wrt_indices == [3]
    @test G.derivs == [Ĥ₂]
    G = GradGenerator(H, Matrix{ComplexF64}[], wrt, Int[])
    @test isempty(G.wrt_indices)
    @test G.derivs isa Vector{Matrix{ComplexF64}}
    @test_throws DimensionMismatch GradGenerator(H, [Ĥ₁], wrt, [1, 3])
    @test_throws "must be sorted" GradGenerator(H, [Ĥ₂, Ĥ₁], wrt, [3, 1])
    @test_throws "must be unique" GradGenerator(H, [Ĥ₁, Ĥ₁], wrt, [1, 1])
    @test_throws "range 1:3" GradGenerator(H, [Ĥ₁], wrt, [4])
    @test_throws "must not be `nothing`" GradGenerator(H, [nothing], wrt, [2])

end


@testset "Invalid select" begin

    rng = StableRNG(1009)
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    p = [0.3, 0.7]
    ϵ(t) = 0.2
    H = hamiltonian(Ĥ₀, (Ĥ₁, StaticParameter(p, 1)), (Ĥ₁, ϵ))
    u = get_parameters(H)

    for wrt in (u, (ϵ,))
        @test_throws ArgumentError GradGenerator(H; wrt, select = [0])
        @test_throws "range 1:$(length(wrt))" GradGenerator(H; wrt, select = [3])
        @test_throws "must be unique" GradGenerator(H; wrt, select = [1, 1])
        @test_throws "must be integers" GradGenerator(H; wrt, select = [1.0])
    end
    @test_throws ArgumentError GradGenerator(H, [Ĥ₁, nothing], u; select = [3])

end


@testset "GradgenOperator without derivatives" begin

    rng = StableRNG(1006)
    Ĥ = random_matrix(N; hermitian = true, rng)
    μ̂ = random_matrix(N; rng)
    Ψ₀ = random_state_vector(N; rng)
    tlist = collect(range(0, T; length = 51))

    @test_throws ArgumentError GradgenOperator(Ĥ, [μ̂, nothing])

    # A gradient generator for which all derivatives are dropped only
    # propagates the state
    ϵ(t) = 0.2 * sin(π * t / T)^2
    ϵ_other(t) = 0.0
    H = hamiltonian(Ĥ, (μ̂ + μ̂', ϵ))
    G_of_t = GradGenerator(H; wrt = (ϵ_other,))
    @test isempty(G_of_t.wrt_indices)
    @test isempty(G_of_t.derivs)
    Ψ = GradVector(Ψ₀, G_of_t)
    @test Ψ isa GradVector{0}
    @test isempty(Ψ.grad_states)
    @test length(Ψ) == N
    @test convert(Vector{ComplexF64}, Ψ) == Ψ₀

    G = evaluate(G_of_t, tlist, 1)
    @test G isa GradgenOperator{0}
    @test size(G) == (N, N)
    @test supports_matrix_interface(typeof(G))
    @test eltype(G) == ComplexF64
    @test Array(G) == Array(evaluate(H, tlist, 1))
    Φ = G * Ψ
    @test Φ.state ≈ Array(G) * Ψ₀
    @test mul!(similar(Ψ), G, Ψ).state ≈ Φ.state
    @test mul!(zeros(ComplexF64, N), G, Ψ₀, true, false) ≈ Φ.state
    @test dot(Ψ, G, Ψ) ≈ dot(Ψ₀, Array(G), Ψ₀)

    for method in (ExpProp, Cheby)
        Ψ = propagate(GradVector(Ψ₀, G_of_t), G_of_t, tlist; method)
        @test isempty(Ψ.grad_states)
        @test norm(Ψ.state - propagate(Ψ₀, H, tlist; method)) < 1e-12
    end
    ode_kwargs = (; method = OrdinaryDiffEq, alg = Vern9(), reltol = 1e-10, abstol = 1e-10)
    Ψ = propagate(GradVector(Ψ₀, G_of_t), G_of_t, tlist; ode_kwargs...)
    @test norm(Ψ.state - propagate(Ψ₀, H, tlist; ode_kwargs...)) < 1e-8

end


@testset "dot with an Operator" begin

    rng = StableRNG(1010)
    Ĥ = random_matrix(N; rng)
    μ̂₁ = random_matrix(N; rng)
    ϵ(t) = 0.4
    ϵ_other(t) = 0.0
    G = evaluate(GradGenerator(hamiltonian(Ĥ, (μ̂₁, ϵ)); wrt = (ϵ_other, ϵ)), 0.0)
    @test length(G.derivs) == 1
    Ψ = GradVector(random_state_vector(N; rng), 1)
    Φ = GradVector(random_state_vector(N; rng), 1)
    Ψ.grad_states[1] .= random_state_vector(N; rng)
    Φ.grad_states[1] .= random_state_vector(N; rng)
    @test dot(Φ, G, Ψ) ≈ dot(Φ, G * Ψ)
    @test dot(Φ, G, Ψ) ≈
          dot(convert(Vector{ComplexF64}, Φ), Array(G) * convert(Vector{ComplexF64}, Ψ))

end
