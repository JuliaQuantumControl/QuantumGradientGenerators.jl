<!--
SPDX-FileCopyrightText: © 2022 Michael Goerz <mail@michaelgoerz.net>

SPDX-License-Identifier: MIT OR CC0-1.0
-->

# Release Notes

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Also see the [GitHub Releases](https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases).


## [Unreleased]

* Changed: The field `control_derivs` of `GradGenerator` and `GradgenOperator` is now `derivs`, since the derivatives may be with respect to controls or control parameters. To adapt, replace `G.control_derivs` with `G.derivs` for any gradient generator `G`
* Changed: The field `controls` of `GradGenerator` is now `wrt`. It holds the controls or the parameters with respect to which the derivatives are taken. For `GradGenerator(H)`, it is the vector of the controls of `H`, as before. To adapt, replace `G.controls` with `G.wrt`, or use `get_controls(G)` for the controls of the dynamical generator
* Changed: The third type parameter of `GradGenerator` is now the type of `wrt` (e.g., `Vector{Function}`) instead of the element type of the controls. This only affects code that specifies the type parameters of a `GradGenerator` explicitly
* Changed: RecursiveArrayTools is now a dependency instead of a weak dependency, and the methods for ODE solvers that were in the RecursiveArrayTools extension are now part of the package
* Changed: Operations on a gradient generator and gradient vectors, or on several gradient vectors, throw a `DimensionMismatch` if the number of derivatives does not match the number of gradient states: `mul!`, `*`, `dot`, `axpy!`, `copyto!`, and broadcasting, as well as `mul!` for flat vectors (in the Krylov methods of ExponentialUtilities) of the wrong length. Before, `mul!` ignored extra derivatives, or threw a `BoundsError`. The constructors `GradVector{num_derivs,T}(state, grad_states)` and `GradgenOperator{num_derivs,HT,DT}(H, derivs)` check that `num_derivs` matches the number of gradient states or derivatives
* Changed: `evaluate!(G, G_of_t, args...)` for a `GradgenOperator` `G` now updates each derivative in `G.derivs` in place, instead of replacing it with a new evaluation. For time-dependent derivatives, e.g., with respect to control parameters, this avoids allocating a new operator for every derivative at every time step. A derivative that does not support in-place evaluation (e.g., an `SMatrix`) is still replaced. Several `GradgenOperator`s from the same `GradGenerator` can be evaluated independently, also on different threads
* Changed: `dot(Ψ, G, Φ)` for gradient vectors `Ψ`, `Φ` and a `GradgenOperator` `G` no longer allocates the intermediate gradient vector `G * Φ`
* Added: The keyword arguments `wrt` and `select` of `GradGenerator`, with the defaults `GradGenerator(H; wrt = get_controls(H), select = 1:length(wrt))`. The gradient generator holds the given `wrt` as `G.wrt` (a tuple of controls is collected into a vector), and includes only the derivatives with respect to the variables in `wrt` at the indices in `select`, e.g., for some of the elements of a parameter block. Invalid indices in `select` throw an `ArgumentError`
* Added: The field `wrt_indices` of `GradGenerator`, with the sorted indices in `G.wrt` of the variables for which `G` includes a derivative. The gradient states of a gradient vector for `G` are the derivatives with respect to the variables in `G.wrt` at the indices in `G.wrt_indices`, in the same order. A `GradGenerator` never includes the derivative with respect to a variable that the dynamical generator does not depend on (a derivative that is `nothing`), since the corresponding gradient state would remain zero. For `GradGenerator(H)`, `G.wrt_indices` is `1:length(G.wrt)`, so the gradient states correspond to the controls of `H`, as before
* Added: `GradVector(state, G)` for a `GradGenerator` `G`, with one gradient state for each index in `G.wrt_indices`
* Added: `GradGenerator(H; wrt = controls)` for the gradient generator with respect to the given tuple or vector of controls, in the given order, using `get_control_derivs(H, controls)`. Unlike `GradGenerator(H)`, `G.wrt_indices` then maps the gradient states to the controls of a control problem, even if a trajectory depends on its controls in a different order, or only on some of them
* Added: `GradGenerator(H; wrt = parameters)` for the gradient generator with respect to the control parameters (a `RecursiveArrayTools.ArrayPartition`, e.g., `get_parameters(H)` or `get_parameters(problem)`), using `get_parameter_derivs(H, parameters)` from QuantumControl. Propagating a gradient vector under this gradient generator yields the derivatives of the propagated state with respect to all control parameters at once, as in GOAT. The derivatives evaluate to the current values of the parameters, so the gradient generator remains valid while an optimizer changes the parameters. A vector of real numbers (e.g., a pulse, or a single parameter block) as `wrt` throws an `ArgumentError`. For a single block, pass `wrt = combine_parameters(block)`
* Added: `GradGenerator(H, derivs, wrt; select)`, to construct a gradient generator from given derivatives with respect to all variables in `wrt`, dropping the derivatives that are `nothing`, and `GradGenerator(H, derivs, wrt, wrt_indices)`, for derivatives with respect to the variables in `wrt` at the indices `wrt_indices`
* Added: A how-to guide in the documentation for gradients with respect to control parameters. The "Background" page now states that the theory applies to derivatives with respect to any real variables, including control parameters, and that a gradient generator can drop the zero blocks for the controls or parameters of a control problem that a trajectory does not depend on
* Added: `split_gradgen(G, n)`, to split a `GradGenerator` into up to `n` gradient generators for contiguous groups of its derivatives, which can be propagated independently, e.g., in parallel on threads. The sub-generators share the dynamical generator, the variables `wrt`, and the derivatives with `G`, and their `wrt_indices` map their gradient states to the variables in `G.wrt`. The method `split_gradgen(G, Ψ, n)` also splits a matching `GradVector` into independent copies for the groups
* Added: `combine_gradvecs(Ψs)` and `combine_gradvecs!(Ψ, Ψs)`, to combine the gradient vectors of the groups from `split_gradgen` into a gradient vector for the original gradient generator, in a new `GradVector` or in place
* Added: A page "Splitting and Parallelization" in the documentation, with the theory of splitting a gradient generator, a cost model for the speedup, and guidance on choosing the number of groups, and a how-to guide for propagating a gradient vector in parallel. A benchmark is in the `benchmark` folder of the repository, with a README and a Pluto notebook that shows its results
* Fixed: `eltype` of a `GradgenOperator` whose derivatives have different types, e.g., for the derivatives with respect to a `StaticParameter` and the coefficients of a `CRABFunction`, is now the element type of its components instead of `Any`. Before, the propagation of a gradient vector under such a gradient generator with the Krylov method of ExponentialUtilities (`method = ExponentialUtilities`) threw a `MethodError`, and `similar` returned an `Array{Any}`
* Removed: `copyto!(dest, src)` for two `GradgenOperator`s. It made `dest` share the derivatives of `src`, so that an in-place evaluation of one would change the other. No propagation method uses it. To get a `GradgenOperator` for another point in time, use `evaluate!(G, G_of_t, args...)`
* Removed: `isreal` for a `GradgenOperator`. No propagation method uses it, and it threw a `MethodError` for a dynamical generator or derivative that is an `Operator` of QuantumPropagators. Code that needs it can check `isreal` for `G.H` and for each element of `G.derivs`


## [v0.2.1] — 2026-11-27

* Changed: QuantumGradientGenerators now requires QuantumControl 0.12 (and thus QuantumPropagators 0.10)


## [v0.2.0] — 2026-11-22

* Changed: The field `G` of `GradGenerator` and `GradgenOperator` is now `H`, and the field `control_deriv_ops` of `GradgenOperator` is now `control_derivs`, the same name as in `GradGenerator`. To adapt, replace `G.G` with `G.H` and `G.control_deriv_ops` with `G.control_derivs` for any gradient generator `G`. The positional arguments of the `GradgenOperator` constructor are unchanged
* Changed: The documentation uses a simplified notation that matches the field names: the dynamical generator `H`, the control derivatives `control_derivs` (μ̂ₗ), the gradient generator `G`, and the gradient vector `Ψ` with the state `Ψ.state` and the gradient states `Ψ.grad_states` (Ψ′ₗ)
* Changed: `specrange` for a `GradgenOperator` now computes the spectral range of the dynamical generator `G.H`, which is the spectral range of the gradient generator. This is more efficient, and it avoids estimating the spectral range of a non-normal matrix with the `:arnoldi` method. With `method=:auto`, the choice between `:diag` and `:arnoldi` is based on the size of `G.H`
* Changed: `similar(Ψ, S)` for a `GradVector` now returns a `GradVector` with element type `S`, instead of a flat `Vector{S}`. Code that needs a flat vector should allocate it explicitly, e.g., with `Vector{S}(undef, length(Ψ))`
* Added: An overview of the gradient generator and the gradient vector in the documentation
* Added: A "Background" page in the documentation that proves that propagating a gradient vector under a gradient generator yields the exact derivatives of the propagated state, interprets gradient vectors as dual numbers in forward-mode automatic differentiation, and extends the theory to time-dependent generators and to arbitrary control parameters (the basis for GOAT-type methods)
* Added: `eigvals`, `tr`, and `det` for a `GradgenOperator`, evaluated from the dynamical generator `G.H`
* Added: A section about the properties of the gradient generator (spectrum, Jordan structure, non-normality, adjoint), and a discussion of the "flat", "frozen", and "full dual" semantics of propagating gradient vectors with different numerical methods, on the "Background" page of the documentation
* Added: How-to guides in the documentation for the backward propagation of gradient vectors, for gradient vectors with the Chebychev propagator, and for controlling the time steps of an adaptive ODE solver for gradient vectors
* Added: A `GradVector` can now be propagated with the ODE solvers of [OrdinaryDiffEq](https://github.com/SciML/OrdinaryDiffEq.jl), e.g., with `propagate(Ψ, G, tlist; method = OrdinaryDiffEq)`. Broadcasting over `GradVector`s and scalars operates on the state and the gradient states separately (together with an array, a `GradVector` still acts as a flat vector), and extensions for DiffEqBase and RecursiveArrayTools provide the remaining methods that the solvers require. By default, an adaptive solver estimates its error from the state only (the "frozen" semantics), so the state is the same as in a propagation without gradients, and the result matches forward-mode automatic differentiation with ForwardDiff through OrdinaryDiffEq
* Added: `frozen_internalnorm` and `flat_internalnorm`, to select the error norm of an adaptive ODE solver for a `GradVector` via `internalnorm`. With `flat_internalnorm`, the error estimate includes the gradient states
* Fixed: `isreal` for a `GradgenOperator` no longer throws a `MethodError`
* Fixed: The in-place propagation of a `GradVector` with the ExponentialUtilities propagator of QuantumPropagators (`method = ExponentialUtilities`), via an extension for ExponentialUtilities
* Fixed: `norm(Ψ)` for a `GradVector` is now the Euclidean norm of the block vector, consistent with `dot`. Previously, it was the sum of the norms of the state and the gradient states. As a consequence, `check_normalization=true` in the Chebychev propagator of QuantumPropagators, which is not valid for gradient vectors, now fails instead of passing by accident. Code that relied on the previous value can compute it as `norm(Ψ.state) + sum(norm, Ψ.grad_states)`


## [v0.1.10] — 2026-09-16

* Changed: The minimum supported Julia version is now 1.10 (LTS)
* Fixed: `eachindex` is now defined for a `GradVector` that supports the vector interface. This is required for propagation with ExponentialUtilities ≥ 1.34
* Fixed: The lower compat bound for `QuantumControl` is now 0.11.4. Earlier versions of `QuantumControl` allow `QuantumPropagators` < 0.9, which lacks `supports_matrix_interface`


## [v0.1.9] — 2026-06-20

* Added: `size` and `eltype` for gradient-generator operators [[#17], [#23]]
* Added: Matrix and vector interfaces for gradient-generator operators and vectors [[#18]]
* Added: An extension for [ArrayInterface.jl](https://github.com/JuliaArrays/ArrayInterface.jl) [[#19]]
* Added: A simplified constructor for `GradgenOperator` [[#20]]
* Added: Conversion between compatible `GradVector`s [[#21]]
* Added: Flat matrix-vector multiplication [[#22]]
* Added: Per-file copyright and licensing information following the [REUSE specification](https://reuse.software). Source code remains under the MIT License; documentation is additionally available under `CC-BY-4.0`, and trivial files under `CC0-1.0`.


## [v0.1.8] — 2024-09-04

* Removed: The dependency on `QuantumControlBase`; `QuantumGradientGenerators` is now self-contained


## [v0.1.7] — 2024-07-27

* Added: Support for the in-place interface


## [v0.1.6] — 2024-04-21

* Added: Support for `get_parameters`


## [v0.1.5] — 2024-01-22

* Changed: Compatibility with `QuantumControlBase` 0.9


## [v0.1.4] — 2024-01-08

* Added: An `rng` argument to `random_state`


## [v0.1.3] — 2023-10-06

* Changed: The minimum supported Julia version is now 1.9


## [v0.1.2] — 2023-05-15

* Fixed: The linalg interface


## [v0.1.1] — 2023-02-16

* Changed: `QuantumPropagators` is now an indirect dependency


## [v0.1.0] — 2023-01-28

Initial public release

[Unreleased]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/compare/v0.2.1..HEAD
[v0.2.1]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.2.1
[v0.2.0]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.2.0
[v0.1.10]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.10
[v0.1.9]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.9
[v0.1.8]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.8
[v0.1.7]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.7
[v0.1.6]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.6
[v0.1.5]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.5
[v0.1.4]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.4
[v0.1.3]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.3
[v0.1.2]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.2
[v0.1.1]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.1
[v0.1.0]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/releases/tag/v0.1.0
[#17]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/pull/17
[#18]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/pull/18
[#19]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/pull/19
[#20]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/pull/20
[#21]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/pull/21
[#22]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/pull/22
[#23]: https://github.com/JuliaQuantumControl/QuantumGradientGenerators.jl/pull/23
