# SPDX-FileCopyrightText: © 2026 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

import QuantumControl.QuantumPropagators.Interfaces: supports_inplace


# The contiguous ranges of the `n` groups for `K` derivatives: `min(n, K)`
# ranges that cover `1:K` in order, with sizes that differ by at most one, and
# the larger groups first. For `K = 0`, a single empty range.
function _split_ranges(K::Integer, n::Integer)
    if n < 1
        throw(ArgumentError("The number of groups must be at least 1, not $n"))
    end
    if K < 0
        throw(ArgumentError("The number of derivatives must not be negative, not $K"))
    end
    (K == 0) && return [1:0]
    p = min(n, K)
    q, num_larger = divrem(K, p)
    ranges = Vector{UnitRange{Int}}(undef, p)
    start = 1
    for g = 1:p
        len = (g <= num_larger) ? (q + 1) : q
        ranges[g] = start:(start+len-1)
        start += len
    end
    return ranges
end


_sub_gradgen(G::GradGenerator, r) = GradGenerator(G.H, G.derivs[r], G.wrt, G.wrt_indices[r])


@doc raw"""Split a gradient generator into groups of derivatives.

```julia
Gs = split_gradgen(G, n)
```

splits the [`GradGenerator`](@ref) `G` with ``K`` = `length(G.wrt_indices)`
derivatives into a vector `Gs` of `min(n, K)` gradient generators that can be
propagated independently, e.g., in parallel on different threads. The
derivatives of `G` are split into contiguous groups, in order, with sizes that
differ by at most one, and the larger groups first. For example, ``K = 10``
derivatives and `n = 4` result in groups of 3, 3, 2, and 2 derivatives. For
`n > K`, there are `K` groups of a single derivative, so that
`split_gradgen(G, Threads.nthreads())` always works. Without any derivatives
(``K = 0``), the result is `[G]`. A value of `n` smaller than one throws an
`ArgumentError`.

Each `Gs[g]` has the same dynamical generator `G.H` and the same variables
`G.wrt` as `G`, with a subset `Gs[g].wrt_indices` of `G.wrt_indices` and the
corresponding derivatives in `Gs[g].derivs`. The derivatives are not
recomputed: `Gs[g].H`, `Gs[g].wrt`, and the elements of `Gs[g].derivs` are the
same objects (`===`) as in `G`. This is safe for propagating the groups on
different threads, since evaluating a `GradGenerator` with
[`evaluate`](@extref QuantumPropagators.Controls.evaluate) or
[`evaluate!`](@extref QuantumPropagators.Controls.evaluate!) only reads `G.H`
and the derivatives, and writes into the [`GradgenOperator`](@ref) that each
group creates for itself. This relies on the requirements for evaluating
`G.H` and the derivatives that
[`QuantumPropagators.Interfaces.check_generator`](@extref) describes, see
[`GradgenOperator`](@ref).

For a [`GradVector`](@ref) `Ψs[g]` of `Gs[g]`, the gradient state
`Ψs[g].grad_states[j]` is the derivative with respect to
`G.wrt[Gs[g].wrt_indices[j]]`. The gradient states of each group can thus be
mapped directly into a gradient with respect to all variables `G.wrt`.
Alternatively, [`combine_gradvecs`](@ref) concatenates the gradient states of
all groups into a single `GradVector` for `G`, in the order of
`G.wrt_indices`.

```julia
Gs, Ψs = split_gradgen(G, Ψ, n)
```

also splits a gradient vector `Ψ` for `G`, with `K` gradient states, into a
vector `Ψs` of gradient vectors for the generators in `Gs`. Each `Ψs[g]` has a
copy of `Ψ.state` and copies of the gradient states for the derivatives in
`Gs[g]`. Without any derivatives (``K = 0``), the result is `[G], [copy(Ψ)]`.
A `Ψ` with a number of gradient states other than `K` throws a
`DimensionMismatch`.

Propagating each `Ψs[g]` under `Gs[g]` and combining the results gives the
same result as propagating `Ψ` under `G` if the operations of the propagator
do not depend on the gradient states. This is the case for `ExpProp`, for
`Cheby` with the same spectral range in all groups, and for an ODE solver with
[`frozen_internalnorm`](@ref) (the default for a `GradVector`). `Cheby` uses
the same spectral range in all groups with explicit `E_min` and `E_max`, or
with the default `specrange_method = :auto` for a Hilbert space dimension of
at most 32, for which QuantumPropagators obtains the spectral range from an
exact diagonalization. The result is then identical up to floating-point
rounding. For Krylov propagation (`Newton`, or ExponentialUtilities) and for
an ODE solver with [`flat_internalnorm`](@ref), the Krylov subspace or the
adaptive time steps depend on all gradient states in a group, so the results
of the groups agree with the propagation of `Ψ` only within the tolerance of
the propagator. In particular, the states `Ψs[g].state` of the different
groups then differ slightly. The same holds for `Cheby` in a larger Hilbert
space, where `specrange_method = :auto` estimates the spectral range with an
Arnoldi iteration from a random starting vector.

See [Splitting and Parallelization](@ref QGG-Splitting) for the theory, a cost
model for the speedup, and guidance on choosing the number of groups.
"""
function split_gradgen(G::GradGenerator, n::Integer)
    ranges = _split_ranges(length(G.wrt_indices), n)
    isempty(G.wrt_indices) && return [G]
    return [_sub_gradgen(G, r) for r in ranges]
end


function split_gradgen(
    G::GradGenerator,
    Ψ::GradVector{num_derivs,T},
    n::Integer
) where {num_derivs,T}
    K = length(G.wrt_indices)
    if num_derivs != K
        msg = "The gradient vector has $num_derivs gradient states, but the gradient generator has $K derivatives"
        throw(DimensionMismatch(msg))
    end
    ranges = _split_ranges(K, n)
    (K == 0) && return [G], [copy(Ψ)]
    Gs = [_sub_gradgen(G, r) for r in ranges]
    # The number of derivatives (a type parameter of `GradVector`) differs by
    # one between the groups, so `Ψs` generally has an abstract element type.
    # This is not a problem for performance, since the propagation of each
    # group is behind a function barrier.
    Ψs = [
        GradVector{length(r),T}(copy(Ψ.state), T[copy(Ψ.grad_states[k]) for k in r]) for
        r in ranges
    ]
    return Gs, Ψs
end


# Check that `Ψs` is a non-empty vector of gradient vectors whose states and
# gradient states all have the size `sz` (by default, the size of the first
# state)
function _check_groups(Ψs, sz = nothing)
    if isempty(Ψs)
        throw(ArgumentError("At least one gradient vector is required"))
    end
    for Ψ in Ψs
        if !(Ψ isa GradVector)
            throw(ArgumentError("Expected gradient vectors, not $(typeof(Ψ))"))
        end
    end
    sz = isnothing(sz) ? size(Ψs[1].state) : sz
    for Ψ in Ψs
        for Φ in (Ψ.state, Ψ.grad_states...)
            if size(Φ) != sz
                msg = "All states and gradient states must have size $sz, not $(size(Φ))"
                throw(DimensionMismatch(msg))
            end
        end
    end
end


"""Combine the gradient vectors of a split gradient generator.

```julia
Ψ = combine_gradvecs(Ψs)
```

returns a new [`GradVector`](@ref) `Ψ` with a copy of the state
`Ψs[1].state`, and copies of the gradient states of all `Ψs[g]`, in order.
All gradient vectors in `Ψs` must have states of the same type and size. For
states of different types, for an empty `Ψs`, or for elements of `Ψs` that are
not gradient vectors, it throws an `ArgumentError`, and for states of
different sizes, a `DimensionMismatch`.

If `Ψs` are the (propagated) gradient vectors of the groups from
`Gs, Ψs = split_gradgen(G, Ψ₀, n)`, see [`split_gradgen`](@ref), the result
`Ψ` is a gradient vector for `G`: `Ψ.grad_states[k]` is the derivative with
respect to `G.wrt[G.wrt_indices[k]]`. The states `Ψs[g].state` of the
different groups are not checked for consistency: after a propagation, they
may differ within the tolerance of the propagator, and `Ψ.state` is the state
from the first group.

See also [`combine_gradvecs!`](@ref) for combining into an existing gradient
vector.
"""
function combine_gradvecs(Ψs::AbstractVector)
    _check_groups(Ψs)
    T = typeof(Ψs[1].state)
    for Ψ in Ψs
        if !(Ψ isa GradVector{<:Any,T})
            msg = "All gradient vectors must have states of the same type, $T, not $(typeof(Ψ.state))"
            throw(ArgumentError(msg))
        end
    end
    grad_states = T[copy(Ψ′) for Ψ in Ψs for Ψ′ in Ψ.grad_states]
    return GradVector{length(grad_states),T}(copy(Ψs[1].state), grad_states)
end


"""Combine the gradient vectors of a split gradient generator in place.

```julia
combine_gradvecs!(Ψ, Ψs)
```

copies the state `Ψs[1].state` and the gradient states of all `Ψs[g]` into an
existing gradient vector `Ψ` (e.g., to reuse it in every iteration of an
optimization), and returns `Ψ`. The result is the same as for
[`combine_gradvecs`](@ref). This requires that `Ψ` supports in-place
operations
([`QuantumPropagators.Interfaces.supports_inplace`](@extref)). Otherwise, it
throws an `ArgumentError`; use `combine_gradvecs` instead. It also throws an
`ArgumentError` for an empty `Ψs` or for elements of `Ψs` that are not
gradient vectors. If the total number of gradient states in `Ψs` does not
match the number of gradient states in `Ψ`, or if any state or gradient state
in `Ψs` has a different size than `Ψ.state`, it throws a `DimensionMismatch`.
"""
function combine_gradvecs!(
    Ψ::GradVector{num_derivs,T},
    Ψs::AbstractVector
) where {num_derivs,T}
    _check_groups(Ψs, size(Ψ.state))
    if !supports_inplace(typeof(Ψ))
        msg = "`combine_gradvecs!` requires a gradient vector that supports in-place operations, not one with states of type $T. Use `combine_gradvecs` instead."
        throw(ArgumentError(msg))
    end
    total = sum(Ψg -> length(Ψg.grad_states), Ψs)
    if total != num_derivs
        msg = "The gradient vectors have $total gradient states in total, but the target has $num_derivs"
        throw(DimensionMismatch(msg))
    end
    copyto!(Ψ.state, Ψs[1].state)
    k = 0
    for Ψg in Ψs
        for Ψ′ in Ψg.grad_states
            k += 1
            copyto!(Ψ.grad_states[k], Ψ′)
        end
    end
    return Ψ
end
