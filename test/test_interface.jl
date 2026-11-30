# SPDX-FileCopyrightText: © 2022 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

using Test
using QuantumPropagators.Generators: hamiltonian
using QuantumPropagators.Controls: get_controls
using QuantumControlTestUtils.RandomObjects: random_matrix, random_state_vector
using QuantumControl.Interfaces: check_generator
using QuantumPropagators.Interfaces:
    check_state, check_operator, supports_matrix_interface, supports_vector_interface
using QuantumGradientGenerators: GradGenerator, GradVector, GradgenOperator
using StaticArrays: SVector, SMatrix, MVector
using LinearAlgebra: LinearAlgebra, norm, dot, mul!, I
using StableRNGs: StableRNG


@testset "GradVector Interface" begin

    rng = StableRNG(1179926107)
    N = 10
    Ψ₀ = random_state_vector(N; rng)
    Ψ = GradVector(Ψ₀, 2)
    # Non-zero gradient states: with zero gradient states, any norm of a
    # GradVector equals the norm of its state, so `check_state` could not
    # detect a `norm` that is inconsistent with `dot`
    for l in eachindex(Ψ.grad_states)
        Ψ.grad_states[l] .= random_state_vector(N; rng)
    end
    @test check_state(Ψ)

    @test norm(2.2 * Ψ - Ψ * 2.2) < 1e-14

end


@testset "GradVector Interface (Static)" begin

    rng = StableRNG(2188051723)
    N = 10
    Ψ₀ = SVector{N,ComplexF64}(random_state_vector(N; rng))
    Ψ = GradVector(Ψ₀, 2)
    # Non-zero gradient states: with zero gradient states, any norm of a
    # GradVector equals the norm of its state, so `check_state` could not
    # detect a `norm` that is inconsistent with `dot`
    for l in eachindex(Ψ.grad_states)
        Ψ.grad_states[l] = SVector{N,ComplexF64}(random_state_vector(N; rng))
    end
    @test check_state(Ψ)

    @test norm(2.2 * Ψ - Ψ * 2.2) < 1e-14

    Ψ2 = similar(Ψ)
    @test Ψ2 isa GradVector{2,<:MVector}

    # We've had propagators use code like
    #
    #   v0::ST = similar(Ψ::ST)
    #
    # which relies on being able to convert mutable types back to their
    # immutable version
    Ψ3 = convert(typeof(Ψ), Ψ2)
    @test typeof(Ψ3) == typeof(Ψ)

end


@testset "GradGenerator Interface" begin

    rng = StableRNG(3031820470)
    N = 10
    Ĥ₀ = random_matrix(N; hermitian = true, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, rng)
    Ĥ₂ = random_matrix(N; hermitian = true, rng)
    ϵ₁(t) = cos(t)
    ϵ₂(t) = sin(t)
    Ĥ_of_t = hamiltonian(Ĥ₀, (Ĥ₁, ϵ₁), (Ĥ₂, ϵ₂))

    tlist = collect(range(0, 10; length = 101))

    G_of_t = GradGenerator(Ĥ_of_t)

    Ψ₀ = random_state_vector(N; rng)
    Ψ = GradVector(Ψ₀, length(get_controls(G_of_t)))

    @test check_generator(
        G_of_t;
        state = Ψ,
        tlist,
        for_time_continuous = true,
        for_gradient_optimization = false
    )

end


@testset "GradGenerator Interface (Static)" begin

    rng = StableRNG(1911203795)
    N = 10
    Ĥ₀ = SMatrix{N,N,ComplexF64}(random_matrix(N; hermitian = true, rng))
    Ĥ₁ = SMatrix{N,N,ComplexF64}(random_matrix(N; hermitian = true, rng))
    Ĥ₂ = SMatrix{N,N,ComplexF64}(random_matrix(N; hermitian = true, rng))
    ϵ₁(t) = cos(t)
    ϵ₂(t) = sin(t)
    Ĥ_of_t = hamiltonian(Ĥ₀, (Ĥ₁, ϵ₁), (Ĥ₂, ϵ₂))

    tlist = collect(range(0, 10; length = 101))

    G_of_t = GradGenerator(Ĥ_of_t)

    Ψ₀ = SVector{N,ComplexF64}(random_state_vector(N; rng))
    Ψ = GradVector(Ψ₀, length(get_controls(G_of_t)))

    @test check_generator(
        G_of_t;
        state = Ψ,
        tlist,
        for_time_continuous = true,
        for_gradient_optimization = false
    )

end


@testset "GradgenOperator Matrix Interface" begin

    rng = StableRNG(3317751223)
    N = 5
    L = 2
    H = Matrix{ComplexF64}(I, N, N)
    μ = [rand(rng, ComplexF64, N, N) for _ = 1:L]
    G = GradgenOperator{L,Matrix{ComplexF64},Matrix{ComplexF64}}(H, μ)
    Ψ = GradVector(rand(rng, ComplexF64, N), L)

    # supports_matrix_interface reports true for matrix-backed GradgenOperator
    @test supports_matrix_interface(typeof(G))

    # check_operator passes the full matrix interface check including for_expval
    @test check_operator(G; state = Ψ, for_expval = true)

    # getindex is consistent with the dense Array representation
    dense = Array(G)
    @test all(G[i, j] ≈ dense[i, j] for i = 1:size(G, 1), j = 1:size(G, 2))

    # length
    @test length(G) == prod(size(G))

    # iterate visits elements in column-major order, consistent with vec(Array(G))
    @test all(collect(G) .≈ vec(dense))

    # 3-arg mul! agrees with 5-arg mul!(Φ, G, Ψ, true, false)
    Φ1 = GradVector(zeros(ComplexF64, N), L)
    Φ2 = GradVector(zeros(ComplexF64, N), L)
    mul!(Φ1, G, Ψ)
    mul!(Φ2, G, Ψ, true, false)
    @test norm(Φ1 - Φ2) < 1e-14

    # 3-arg dot(Ψ, G, Φ) matches dot(Ψ, G * Φ)
    Φ = GradVector(rand(rng, ComplexF64, N), L)
    @test dot(Ψ, G, Φ) ≈ dot(Ψ, G * Φ)
    # ... also with non-zero gradient states, which the derivatives couple
    Ψ₁ = GradVector(rand(rng, ComplexF64, N), L)
    Φ₁ = GradVector(rand(rng, ComplexF64, N), L)
    for l = 1:L
        Ψ₁.grad_states[l] .= rand(rng, ComplexF64, N)
        Φ₁.grad_states[l] .= rand(rng, ComplexF64, N)
    end
    @test dot(Ψ₁, G, Φ₁) ≈ dot(Ψ₁, G * Φ₁)
    @test dot(Ψ₁, G, Φ₁) ≈
          dot(convert(Vector{ComplexF64}, Ψ₁), dense * convert(Vector{ComplexF64}, Φ₁))

    # similar(G) returns a dense Array of the same eltype and size (matching Operator pattern)
    G_sim = similar(G)
    @test G_sim isa Array{eltype(G)}
    @test size(G_sim) == size(G)

    # similar(G, S) returns a dense Array of type S with matching size
    @test similar(G, Float64) isa Array{Float64}
    @test size(similar(G, Float64)) == size(G)

    # similar(G, dims) returns a dense Array with given dims
    @test similar(G, (3, 4)) isa Array{eltype(G)}
    @test size(similar(G, (3, 4))) == (3, 4)

    # similar(G, S, dims) returns a dense Array of type S with given dims
    @test similar(G, Float64, (3, 4)) isa Array{Float64}
    @test size(similar(G, Float64, (3, 4))) == (3, 4)

end


@testset "GradgenOperator flat-vector mul!" begin

    rng = StableRNG(1602052280)
    N = 5
    L = 2
    H = rand(rng, ComplexF64, N, N)
    μ = [rand(rng, ComplexF64, N, N) for _ = 1:L]
    G = GradgenOperator{L,Matrix{ComplexF64},Matrix{ComplexF64}}(H, μ)
    dense = Array(G)

    # Flat-vector layout: [Ψ′₁ | Ψ′₂ | ... | Ψ′_L | Ψ_state]
    Ψ_flat = rand(rng, ComplexF64, N * (L + 1))
    Φ_ref = dense * Ψ_flat

    # 3-arg mul! agrees with the dense matrix-vector product
    Φ1 = zeros(ComplexF64, N * (L + 1))
    mul!(Φ1, G, Ψ_flat)
    @test norm(Φ1 - Φ_ref) < 1e-14

    # 5-arg mul! with α=true, β=false matches the 3-arg result
    Φ2 = zeros(ComplexF64, N * (L + 1))
    mul!(Φ2, G, Ψ_flat, true, false)
    @test norm(Φ2 - Φ_ref) < 1e-14

    # 5-arg mul! with non-trivial α, β: Φ ← α * G * Ψ + β * Φ
    α = 2.3 + 0.7im
    β = 1.5 - 0.3im
    Φ3 = rand(rng, ComplexF64, N * (L + 1))
    Φ3_init = copy(Φ3)
    mul!(Φ3, G, Ψ_flat, α, β)
    @test norm(Φ3 - (α * Φ_ref + β * Φ3_init)) < 1e-13

    # works with views (the actual ExponentialUtilities use case)
    V = rand(rng, ComplexF64, N * (L + 1), 4)
    mul!(view(V, :, 2), G, view(V, :, 1))
    @test norm(view(V, :, 2) - dense * view(V, :, 1)) < 1e-14

end


@testset "GradVector Vector Interface" begin

    rng = StableRNG(2618946253)
    N = 5
    L = 2
    Ψ₀ = rand(rng, ComplexF64, N)
    gradvec = GradVector(Ψ₀, L)
    # Non-zero gradient states: with zero gradient states, any norm of a
    # GradVector equals the norm of its state, so `check_state` could not
    # detect a `norm` that is inconsistent with `dot`
    for l in eachindex(gradvec.grad_states)
        gradvec.grad_states[l] .= rand(rng, ComplexF64, N)
    end

    # supports_vector_interface is true for Vector-backed GradVector
    @test supports_vector_interface(typeof(gradvec))

    # check_state passes full vector interface check
    @test check_state(gradvec)

    # size is 1D with total length
    @test size(gradvec) == (N * (L + 1),)
    @test size(gradvec) == (length(gradvec),)

    # getindex is consistent with convert_gradvec_to_dense layout:
    # [grad_states[1]; grad_states[2]; ...; grad_states[L]; state]
    dense = convert(Vector{ComplexF64}, gradvec)
    @test all(gradvec[k] == dense[k] for k = 1:length(gradvec))

    # iterate visits elements consistent with getindex
    @test all(collect(gradvec) .== dense)

    # eachindex covers all valid indices
    @test eachindex(gradvec) == 1:length(gradvec)
    @test all(gradvec[k] == dense[k] for k in eachindex(gradvec))

    # setindex! round-trips through getindex
    gradvec2 = GradVector(copy(Ψ₀), L)
    for k = 1:length(gradvec2)
        gradvec2[k] = gradvec[k]
    end
    @test all(gradvec2[k] == gradvec[k] for k = 1:length(gradvec))

    # similar(gradvec, S) returns a gradient vector with element type S and the
    # same block structure
    @test similar(gradvec, ComplexF32) isa GradVector{L,Vector{ComplexF32}}
    @test eltype(similar(gradvec, ComplexF32)) == ComplexF32
    @test length(similar(gradvec, ComplexF32)) == length(gradvec)

    # similar(gradvec, dims) returns a plain Array with same eltype and given dims
    @test similar(gradvec, (3, 4)) isa Array{eltype(gradvec)}
    @test size(similar(gradvec, (3, 4))) == (3, 4)

end


@testset "GradVector Vector Interface (Static)" begin

    rng = StableRNG(167987434)
    N = 5
    L = 2
    Ψ₀ = SVector{N,ComplexF64}(rand(rng, ComplexF64, N))
    gradvec = GradVector(Ψ₀, L)
    # Non-zero gradient states: with zero gradient states, any norm of a
    # GradVector equals the norm of its state, so `check_state` could not
    # detect a `norm` that is inconsistent with `dot`
    for l in eachindex(gradvec.grad_states)
        gradvec.grad_states[l] = SVector{N,ComplexF64}(rand(rng, ComplexF64, N))
    end

    # SVector-backed GradVector: supports_vector_interface follows the component type
    @test supports_vector_interface(typeof(gradvec))

    # check_state passes (SVector is inplace=false, so setindex! is not checked)
    @test check_state(gradvec)

    # getindex is consistent with the dense layout
    dense = convert(Vector{ComplexF64}, gradvec)
    @test all(gradvec[k] == dense[k] for k = 1:length(gradvec))

end


@testset "GradVector without Vector Interface" begin

    rng = StableRNG(4252840018)
    N = 5
    L = 2
    # Matrix is not an AbstractVector, so supports_vector_interface returns false
    Ψ₀ = rand(rng, ComplexF64, N, N)
    gradvec = GradVector(Ψ₀, L)

    @test !supports_vector_interface(typeof(gradvec))

    # check_state still passes via the basic (non-vector) state interface
    @test check_state(gradvec)

    # Vector interface methods must throw an error when not supported
    @test_throws "does not support the vector interface" gradvec[1]
    @test_throws "does not support the vector interface" (gradvec[1] = 0.0)
    @test_throws "does not support the vector interface" size(gradvec)
    @test_throws "does not support the vector interface" length(gradvec)
    @test_throws "does not support the vector interface" iterate(gradvec)
    @test_throws "does not support the vector interface" eachindex(gradvec)

end



# A wrapper type with no supports_matrix_interface declaration (defaults to false)
struct NonMatrixOp
    data::Matrix{ComplexF64}
end

@testset "GradgenOperator without Matrix Interface" begin

    rng = StableRNG(1276996367)
    N = 5
    L = 2
    H = NonMatrixOp(rand(rng, ComplexF64, N, N))
    μ = [NonMatrixOp(rand(rng, ComplexF64, N, N)) for _ = 1:L]
    G = GradgenOperator{L,NonMatrixOp,NonMatrixOp}(H, μ)

    @test !supports_matrix_interface(typeof(G))

    # Matrix interface methods must throw an error when not supported
    @test_throws "does not support the matrix interface" G[1, 1]
    @test_throws "does not support the matrix interface" length(G)
    @test_throws "does not support the matrix interface" iterate(G)

end


@testset "Mismatched number of derivatives" begin

    rng = StableRNG(1180)
    N = 4
    Ĥ = random_matrix(N; rng)
    μ̂₁ = random_matrix(N; rng)
    μ̂₂ = random_matrix(N; rng)
    G = GradgenOperator(Ĥ, [μ̂₁, μ̂₂])
    Ψ₀ = random_state_vector(N; rng)
    Ψ₁ = GradVector(Ψ₀, 1)
    Ψ₂ = GradVector(Ψ₀, 2)
    Ψ₃ = GradVector(Ψ₀, 3)

    # Fewer and more gradient states than derivatives
    for Ψ in (Ψ₁, Ψ₃)
        @test_throws DimensionMismatch mul!(similar(Ψ), G, Ψ)
        @test_throws DimensionMismatch mul!(similar(Ψ), G, Ψ, 1.0, 0.0)
        @test_throws DimensionMismatch mul!(similar(Ψ₂), G, Ψ)
        @test_throws DimensionMismatch mul!(similar(Ψ), G, Ψ₂)
        @test_throws DimensionMismatch G * Ψ
        @test_throws DimensionMismatch dot(Ψ, G, Ψ)
        @test_throws DimensionMismatch dot(Ψ₂, G, Ψ)
        @test_throws DimensionMismatch dot(Ψ, Ψ₂)
        @test_throws DimensionMismatch copyto!(similar(Ψ₂), Ψ)
        @test_throws DimensionMismatch LinearAlgebra.axpy!(1.0, Ψ, copy(Ψ₂))
        @test_throws DimensionMismatch similar(Ψ₂) .= Ψ .+ Ψ₂
        @test_throws DimensionMismatch Ψ .+ Ψ₂
        # flat vectors, as in the Krylov methods of ExponentialUtilities
        v = convert(Vector{ComplexF64}, Ψ)
        @test_throws DimensionMismatch mul!(similar(v), G, v, true, false)
        @test_throws DimensionMismatch mul!(zeros(ComplexF64, 3N), G, v)
    end
    @test_throws "a GradgenOperator with 2 derivatives, a GradVector with 3" G * Ψ₃
    @test_throws "requires length $(3N)" mul!(
        zeros(ComplexF64, 3N),
        G,
        zeros(ComplexF64, 4N)
    )

    # Matching numbers
    @test (G * Ψ₂) isa GradVector{2}
    @test dot(Ψ₂, G, Ψ₂) ≈ dot(Ψ₂, G * Ψ₂)
    v = convert(Vector{ComplexF64}, Ψ₂)
    @test mul!(similar(v), G, v) ≈ Array(G) * v

    @test_throws DimensionMismatch GradgenOperator{3,typeof(Ĥ),typeof(μ̂₁)}(Ĥ, [μ̂₁, μ̂₂])
    @test_throws DimensionMismatch GradVector{1,typeof(Ψ₀)}(Ψ₀, [Ψ₀, Ψ₀])

end
