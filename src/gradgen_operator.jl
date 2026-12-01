# SPDX-FileCopyrightText: © 2022 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

using Random: GLOBAL_RNG
import QuantumControl.QuantumPropagators: _exp_prop_convert_operator
import QuantumControl.QuantumPropagators.Controls: get_controls
import QuantumControl.QuantumPropagators.SpectralRange: random_state
import QuantumControl.QuantumPropagators.Interfaces:
    supports_inplace, supports_matrix_interface


@doc raw"""Static gradient generator.

```julia
using QuantumPropagators.Controls: evaluate

G = evaluate(G_of_t::GradGenerator, args...; vals_dict)

G = GradgenOperator(H, derivs)
```

is the gradient generator ``G[\hat{H}]`` for specific values of all controls,
obtained by evaluating a time-dependent [`GradGenerator`](@ref), or directly
from a static dynamical generator `H` (``\hat{H}``) and a vector `derivs` of
static derivatives ``\hat{μ}_k`` of ``\hat{H}`` with respect to real
variables ``x_k`` (controls or control parameters). These are available as
`G.H` and `G.derivs`. A derivative must not be `nothing`. The derivatives may
be empty, for a gradient generator that only propagates the state.

The resulting object can be multiplied directly with a gradient vector
[`GradVector`](@ref), e.g., in the process of evaluating a piecewise-constant
time propagation.

```julia
using QuantumPropagators.Controls: evaluate!

evaluate!(G, G_of_t, args...; vals_dict)
```

updates a `G` obtained from `evaluate(G_of_t, …)` in place, for another point
in time or other values in `vals_dict`, and returns `G`. It evaluates `G.H` and
each derivative in `G.derivs` in place with
[`evaluate!`](@extref QuantumPropagators.Controls.evaluate!). A derivative
that does not support in-place evaluation (see
[`supports_inplace`](@extref QuantumPropagators.Interfaces.supports_inplace)),
e.g., a `StaticArrays.SMatrix`, is replaced in `G.derivs` with a new
evaluation instead. This requires that `G.H` supports in-place evaluation.

A static derivative evaluates to itself, so `G.derivs[k]` is then the same
object as `G_of_t.derivs[k]`, and `evaluate!` does not write to it. Likewise
for a static `G.H`. Thus, several propagators may evaluate the same `G_of_t`
into their own `GradgenOperator`, also on different threads, e.g., for several
trajectories that have the same dynamical generator. This relies on the
requirements of
[`QuantumPropagators.Interfaces.check_generator`](@extref) for the in-place
evaluation of `G_of_t.H` and of every derivative, and on evaluation not having
side effects. A single `GradgenOperator` must not be evaluated by several
threads at the same time.

Since ``G`` is block upper-triangular with ``\hat{H}`` in all diagonal blocks,
its eigenvalues are those of ``\hat{H}``. Accordingly, `eigvals`, `tr`, `det`,
and `specrange` (and thus the spectral range used by the Chebychev propagator)
are evaluated from `G.H`, see the
[Properties of the gradient generator](@ref Background-Properties).
"""
struct GradgenOperator{num_derivs,HT,DT}
    H::HT
    derivs::Vector{DT}

    function GradgenOperator{num_derivs,HT,DT}(H, derivs) where {num_derivs,HT,DT}
        if length(derivs) != num_derivs
            msg = "A GradgenOperator{$num_derivs} requires $num_derivs derivatives, not $(length(derivs))"
            throw(DimensionMismatch(msg))
        end
        new{num_derivs,HT,DT}(H, derivs)
    end
end


function GradgenOperator(H, derivs)
    if any(isnothing, derivs)
        throw(ArgumentError("The derivatives in a GradgenOperator must not be `nothing`"))
    end
    derivs = _derivs_vector(derivs, H)
    num_derivs = length(derivs)
    HT = typeof(H)
    DT = eltype(derivs)
    return GradgenOperator{num_derivs,HT,DT}(H, derivs)
end


function get_controls(::GradgenOperator)
    return Tuple([])
end


function random_state(G::GradgenOperator; rng = GLOBAL_RNG, _...)
    state = random_state(G.H; rng)
    num_derivs = length(G.derivs)
    grad_states = [random_state(G.H; rng) for _ in eachindex(G.derivs)]
    return GradVector{num_derivs,typeof(state)}(state, grad_states)
end


_exp_prop_convert_operator(::GradgenOperator) = Matrix{ComplexF64}

supports_inplace(::Type{GradgenOperator{N,HT,DT}}) where {N,HT,DT} = supports_inplace(HT)
# Note: `evaluate!` for `GradgenOperator` evaluates each derivative in place if
# it supports in-place evaluation, and otherwise assigns a new evaluation to
# `derivs[k]`. Thus, only the dynamical generator `HT` needs to support
# in-place evaluation. This also covers derivatives of different types, for
# which `DT` is abstract.

supports_matrix_interface(::Type{<:GradgenOperator{N,HT,DT}}) where {N,HT,DT} =
    supports_matrix_interface(HT) && supports_matrix_interface(DT)
