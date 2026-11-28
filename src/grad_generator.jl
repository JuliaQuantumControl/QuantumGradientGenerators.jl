# SPDX-FileCopyrightText: © 2022 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

using QuantumControl.Controls: get_control_derivs, get_parameter_derivs
using RecursiveArrayTools: ArrayPartition
import QuantumControl.QuantumPropagators.Controls: get_controls
import QuantumControl.QuantumPropagators.Controls: get_parameters
import QuantumControl.QuantumPropagators: _exp_prop_convert_operator


@doc raw"""Time-dependent gradient generator.

```julia
G_of_t = GradGenerator(H; wrt = get_controls(H), select = 1:length(wrt))
```

for a time-dependent dynamical generator `H` (a Hamiltonian or Liouvillian
``\hat{H}(t)``) constructs the gradient generator ``G[\hat{H}](t)`` for the
derivatives with respect to real variables in `wrt`. These are either controls
``ϵ_l(t)`` or control parameters ``u_n``. The resulting object contains `H` in
`G_of_t.H` and `wrt` in `G_of_t.wrt`. The gradient generator includes the
derivatives with respect to ``K`` of the variables in `wrt`, ``x_k =``
`wrt[G_of_t.wrt_indices[k]]`, with the (sorted) indices `G_of_t.wrt_indices`
and the derivatives ``\hat{μ}_k(t) = \partial \hat{H}/\partial x_k`` in
`G_of_t.derivs`. For a gradient vector `Ψ = GradVector(Ψ₀, G_of_t)`, see
[`GradVector`](@ref), `Ψ.grad_states[k]` is the derivative with respect to
`G_of_t.wrt[G_of_t.wrt_indices[k]]`.

By default, the variables are the controls of `H`, as obtained from
[`get_controls(H)`](@extref QuantumPropagators.Controls.get_controls), and
`G_of_t.wrt_indices` is `1:length(wrt)`.

If `wrt` is a tuple or vector of controls, the derivatives are the control
derivatives from
[`get_control_derivs(H, wrt)`](@extref QuantumControl.Controls.get_control_derivs),
and `G_of_t.wrt` is `collect(wrt)`. This is for gradients with respect to the
controls of a control problem, where each trajectory may depend on a
different subset of the controls, in a different order.

If `wrt` is a set of control parameters (a `RecursiveArrayTools.ArrayPartition`,
as returned by
[`get_parameters`](@extref QuantumPropagators.Controls.get_parameters)), the
derivatives are the parameter derivatives from
[`get_parameter_derivs(H, wrt)`](@extref QuantumControl.Controls.get_parameter_derivs),
and `G_of_t.wrt` is `wrt` itself. This is for gradients with respect to the
control parameters, e.g., `wrt = get_parameters(H)`, or
`wrt = get_parameters(problem)` for a control problem. The derivatives
evaluate to the current values of the parameters, so `G_of_t` remains valid
when the values in `wrt` change, e.g., in an optimization. To obtain the
derivatives with respect to the parameters in a single parameter block
`block`, pass `wrt = combine_parameters(block)`. Any other vector of real
numbers as `wrt` throws an `ArgumentError`.

With `select`, a vector of indices into `wrt`, the gradient generator
includes only the derivatives with respect to the variables `wrt[select]`,
e.g., for some of the elements of a parameter block. Indices that are out of
range or that occur more than once throw an `ArgumentError`.

The gradient generator never includes the derivative with respect to a
variable that `H` does not depend on (a derivative of `nothing` from
`get_control_derivs` or `get_parameter_derivs`), e.g., a control or a
parameter of another trajectory of a control problem. The gradient state for
that variable would remain zero, so the derivative is zero. Thus,
`G_of_t.wrt_indices` may have fewer elements than `select`.

For ``K`` derivatives, the gradient generator encodes the block matrix

```math
G[\hat{H}] = \begin{pmatrix}
    \hat{H}  &  0       &  \dots   &  0        &  \hat{μ}_1 \\
    0        &  \hat{H} &  \dots   &  0        &  \hat{μ}_2 \\
    \vdots   &          &  \ddots  &           &  \vdots      \\
    0        &  0       &  \dots   &  \hat{H}  &  \hat{μ}_K \\
    0        &  0       &  \dots   &  0        &  \hat{H}
\end{pmatrix}\,.
```

For a dynamical generator ``\hat{H}(t) = \hat{H}_0 + \sum_l ϵ_l(t) \hat{H}_l``
and derivatives with respect to the controls, ``\hat{μ}_l = \hat{H}_l``. The
derivatives may be time-dependent, e.g., for non-linear controls, and the
derivatives with respect to control parameters generally are.

Plugging in values for the controls with
[`evaluate`](@extref QuantumPropagators.Controls.evaluate) results in a static
[`GradgenOperator`](@ref).

```julia
G_of_t = GradGenerator(H, derivs, wrt; select = 1:length(wrt))
```

constructs the gradient generator directly from a vector `derivs` of
derivatives (static operators, time-dependent generators that can be
evaluated with [`evaluate`](@extref QuantumPropagators.Controls.evaluate), or
`nothing`), with `derivs[n]` the derivative with respect to `wrt[n]`. The
variables `wrt` are stored as-is. As above, the gradient generator includes
the derivatives for the indices in `select` that are not `nothing`.

```julia
G_of_t = GradGenerator(H, derivs, wrt, wrt_indices)
```

constructs the gradient generator from the derivatives `derivs[k]` with
respect to `wrt[wrt_indices[k]]`, for sorted indices `wrt_indices`. None of
the derivatives may be `nothing`.
"""
struct GradGenerator{HT,DT,WT}
    H::HT
    derivs::Vector{DT}
    wrt::WT
    wrt_indices::Vector{Int}

    function GradGenerator(
        H::HT,
        derivs::AbstractVector,
        wrt::WT,
        wrt_indices::AbstractVector{<:Integer}
    ) where {HT,WT}
        if length(derivs) != length(wrt_indices)
            msg = "The number of derivatives ($(length(derivs))) does not match the number of indices in `wrt_indices` ($(length(wrt_indices)))"
            throw(DimensionMismatch(msg))
        end
        _check_indices(wrt_indices, length(wrt), "wrt_indices")
        if !issorted(wrt_indices)
            throw(ArgumentError("The indices `wrt_indices` must be sorted"))
        end
        if any(isnothing, derivs)
            msg = "The derivatives must not be `nothing`. To drop the derivatives that are `nothing`, use `GradGenerator(H, derivs, wrt)` with `derivs` for all of `wrt`."
            throw(ArgumentError(msg))
        end
        derivs = _derivs_vector(collect(derivs), H)
        DT = eltype(derivs)
        new{HT,DT,WT}(H, derivs, wrt, collect(Int, wrt_indices))
    end

end


# A vector of derivatives with a concrete element type, if possible. This is
# `derivs` itself if it is a `Vector` with a concrete element type. Without any
# derivatives, the element type is that of `H`, which is a valid derivative.
function _derivs_vector(derivs, H)
    DT = eltype(derivs)
    if isconcretetype(DT) && (DT !== Nothing)
        return derivs isa Vector ? derivs : collect(derivs)
    elseif isempty(derivs)
        return typeof(H)[]
    else
        return [μ for μ in derivs]  # narrows the element type
    end
end


# Throw an `ArgumentError` unless `indices` are unique indices in `1:n`
function _check_indices(indices, n, name)
    for k in indices
        if !(k isa Integer)
            msg = "Invalid index $(repr(k)) in `$name`: the indices must be integers"
            throw(ArgumentError(msg))
        end
        if !(1 <= k <= n)
            msg = "Invalid index $k in `$name`: the indices must be in the range 1:$n"
            throw(ArgumentError(msg))
        end
    end
    if !allunique(indices)
        throw(ArgumentError("The indices in `$name` must be unique"))
    end
end


function GradGenerator(H, derivs::AbstractVector, wrt; select = 1:length(wrt))
    if length(derivs) != length(wrt)
        msg = "The number of derivatives ($(length(derivs))) does not match the number of variables in `wrt` ($(length(wrt)))"
        throw(DimensionMismatch(msg))
    end
    _check_indices(select, length(wrt), "select")
    wrt_indices = sort([n for n in select if !isnothing(derivs[n])])
    return GradGenerator(H, [derivs[n] for n in wrt_indices], wrt, wrt_indices)
end


GradGenerator(H; wrt = get_controls(H), select = 1:length(wrt)) =
    GradGenerator(H, wrt; select)


function GradGenerator(H, controls; select = 1:length(controls))
    controls = collect(controls)
    return GradGenerator(H, get_control_derivs(H, controls), controls; select)
end


function GradGenerator(H, parameters::ArrayPartition; select = 1:length(parameters))
    return GradGenerator(H, get_parameter_derivs(H, parameters), parameters; select)
end

# Without this method, `GradGenerator(H, parameters)` would be ambiguous
# for the (usual) `ArrayPartition` of real numbers
function GradGenerator(H, parameters::ArrayPartition{<:Real}; select = 1:length(parameters))
    return GradGenerator(H, get_parameter_derivs(H, parameters), parameters; select)
end


function GradGenerator(H, values::AbstractVector{<:Real}; select = nothing)
    msg = "`GradGenerator(H; wrt)` requires `wrt` to be a tuple or vector of controls, or the control parameters as returned by `get_parameters`, but received a vector of $(length(values)) real numbers. For a single control `ϵ`, pass `(ϵ,)`. For the parameters in a single parameter block `block`, pass `combine_parameters(block)`."
    throw(ArgumentError(msg))
end


function get_controls(G_of_t::GradGenerator)
    return get_controls(G_of_t.H)
end


function get_parameters(G_of_t::GradGenerator)
    return get_parameters(G_of_t.H)
end


_exp_prop_convert_operator(::GradGenerator) = Matrix{ComplexF64}
