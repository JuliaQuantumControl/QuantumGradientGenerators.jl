# SPDX-FileCopyrightText: © 2022 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

import QuantumControl.QuantumPropagators.Controls: evaluate, evaluate!
import QuantumControl.QuantumPropagators.Interfaces: supports_inplace


function evaluate(G::GradgenOperator, args...; kwargs...)
    return G
end


function evaluate!(
    G::GradgenOperator,
    G_of_t::GradGenerator,
    args::Vararg{Any,N};
    kwargs...
) where {N}
    if length(G.derivs) != length(G_of_t.derivs)
        msg = "The GradgenOperator has $(length(G.derivs)) derivatives, but the GradGenerator has $(length(G_of_t.derivs))"
        throw(DimensionMismatch(msg))
    end
    evaluate!(G.H, G_of_t.H, args...; kwargs...)
    for (k, μ) in enumerate(G_of_t.derivs)
        _evaluate_deriv!(G.derivs, k, μ, args...; kwargs...)
    end
    return G
end


# Update `derivs[k]` to the evaluation of the derivative `μ`: in place if
# `derivs[k]` supports it, and otherwise by assigning a new evaluation (e.g.,
# for an immutable `SMatrix`). A static derivative evaluates to `μ` itself,
# for which `evaluate!(μ, μ, …)` does nothing.
function _evaluate_deriv!(derivs, k, μ, args::Vararg{Any,N}; kwargs...) where {N}
    op = derivs[k]
    if supports_inplace(op)
        evaluate!(op, μ, args...; kwargs...)
    else
        derivs[k] = evaluate(μ, args...; kwargs...)
    end
    return nothing
end


function evaluate(G_of_t::GradGenerator, args::Vararg{Any,N}; kwargs...) where {N}
    H = evaluate(G_of_t.H, args...; kwargs...)
    derivs = [evaluate(μ, args...; kwargs...) for μ ∈ G_of_t.derivs]
    return GradgenOperator(H, derivs)
end
