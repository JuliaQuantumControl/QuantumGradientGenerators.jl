# SPDX-FileCopyrightText: © 2026 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT

# Benchmark of splitting a gradient generator into `n` groups with
# `split_gradgen` and propagating the gradient vectors of the groups in
# parallel on `n` threads, compared with propagating a single gradient vector
# under the full gradient generator.
#
# Run `make benchmark` in the `benchmark` folder (or `make benchmark` in the
# root of the package). This instantiates the `benchmark`
# environment and runs this script with 8 threads (`make benchmark
# BENCHMARK_THREADS=4` for a different number). The full benchmark took 19
# minutes on an Apple M4 Max with Apple Accelerate. To run it directly from the
# root of the package, e.g., with 8 threads:
#
#     julia -t 8 --project=benchmark benchmark/split_gradgen.jl
#
# By default, the benchmark uses an accelerated BLAS library: Apple Accelerate
# on macOS (via AppleAccelerate), and MKL on other x86_64 systems (via MKL). Set the
# environment variable `ACCELERATED_BLAS=0` (`make benchmark ACCELERATED_BLAS=0`)
# to use Julia's default OpenBLAS instead. The BLAS library only affects dense
# operators.
#
# The benchmark runs with a single BLAS thread on every Julia thread, see
# `set_single_blas_thread`, and stops with an error otherwise. The results are
# written to `benchmark/results/split_gradgen.csv`, with one row per
# benchmark, and the metadata of the run (times in UTC, versions, machine,
# options) to `benchmark/results/split_gradgen.toml`. The rows are written as
# the benchmarks finish, so an interrupted run leaves the results up to that
# point. The notebook `benchmark/split_gradgen_results.jl` (`make notebook`)
# shows the results as tables and plots.
#
# Optional command line arguments restrict the benchmark, and `--output` writes
# the results to a different CSV file (with the metadata in a TOML file of the
# same name), relative to the current working directory, e.g.,
#
#     julia -t 8 --project=benchmark benchmark/split_gradgen.jl --N=10,100 --K=2,8 --n=2,4 --storage=sparse --method=Cheby,Newton --output=benchmark/results/subset.csv
#
# The notebook only finds results in the `benchmark/results` folder.
#
# The columns of the CSV file are
#
# * `storage`, `method`: the storage of the operators (`dense` or `sparse`) and
#   the propagation method (a key of `METHODS`)
# * `N`, `K`, `n`: the dimension of the Hilbert space, the number of
#   derivatives, and the number of threads (one group per thread)
# * `r_mul`: the runtime of applying a derivative relative to the runtime of
#   applying the dynamical generator (matrix-vector products only)
# * `r`: the effective relative cost of a derivative in the propagation,
#   `(t_full - (K + 1) * t_state) / (K * t_state)`
# * `t_state`, `t_full`, `t_threads`: the runtime in seconds of propagating the
#   state alone, of propagating the gradient vector under the full gradient
#   generator, and of propagating the `n` groups in parallel on `n` threads
# * `measured`: the measured speedup `t_full / t_threads`
# * `ideal`: the ideal speedup of the cost model for the effective `r`

# Limit every numerical library to a single thread per call, on every Julia
# thread, before any of them is loaded. The Julia threads over the groups are
# the only level of parallelization. See also `set_single_blas_thread`.
for name in ("VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    ENV[name] = "1"
end

# Load an accelerated BLAS library before anything else uses BLAS
const ACCELERATED_BLAS = (get(ENV, "ACCELERATED_BLAS", "1") != "0")
if ACCELERATED_BLAS
    if Sys.isapple()
        import AppleAccelerate
    elseif Sys.ARCH === :x86_64
        import MKL
    else
        @warn "No accelerated BLAS library for $(Sys.ARCH): using OpenBLAS"
    end
end

using LinearAlgebra: BLAS, mul!
using Dates: now, UTC, Second
import TOML
using BenchmarkTools: @belapsed
using StableRNGs: StableRNG
import QuantumPropagators
using QuantumPropagators: hamiltonian, propagate, Cheby, Newton
using QuantumPropagators.Controls: evaluate
using QuantumControlTestUtils.RandomObjects: random_matrix, random_state_vector
import QuantumGradientGenerators
using QuantumGradientGenerators: GradGenerator, GradVector, split_gradgen
import ExponentialUtilities
import OrdinaryDiffEq
using OrdinaryDiffEq: Tsit5


const T = 5.0
const NT = 21  # number of points in the time grid


const OUTPUT = joinpath(@__DIR__, "results", "split_gradgen.csv")


# Parse `--name=a,b,c` command line arguments into a dict of string vectors
function parse_args(args)
    opts = Dict{String,Vector{String}}()
    for arg in args
        m = match(r"^--([a-zA-Z]+)=(.*)$", arg)
        isnothing(m) && error("Invalid argument $(repr(arg))")
        opts[m.captures[1]] = split(m.captures[2], ",")
    end
    return opts
end


function make_problem(N, K, storage; rng = StableRNG(N + K))
    # The sparse operators have about 10 (Ĥ₀) and 2 (Ĥ₁, derivatives)
    # non-zero elements per row
    density₀ = (storage == :dense) ? 1.0 : min(1.0, 10 / N)
    density₁ = (storage == :dense) ? 1.0 : min(1.0, 2 / N)
    if (storage == :sparse) && (density₀ == 1.0)
        return nothing  # too small to be sparse
    end
    Ĥ₀ = random_matrix(N; hermitian = true, density = density₀, rng)
    Ĥ₁ = random_matrix(N; hermitian = true, density = density₁, spectral_radius = 0.2, rng)
    derivs = [
        random_matrix(N; hermitian = true, density = density₁, spectral_radius = 0.2, rng) for _ = 1:K
    ]
    ϵ(t) = 0.5 * sin(π * t / T)^2
    H = hamiltonian(Ĥ₀, (Ĥ₁, ϵ))
    G = GradGenerator(H, derivs, collect(1:K))
    Ψ₀ = GradVector(random_state_vector(N; rng), G)
    return G, Ψ₀
end


# The runtime of applying a derivative relative to applying Ĥ(t), in the
# middle of the time grid (where the control is non-zero)
function mul_cost_ratio(G, tlist)
    Ĥ = evaluate(G.H, tlist, length(tlist) ÷ 2)
    μ̂ = G.derivs[1]
    ψ = random_state_vector(size(μ̂, 1))
    ϕ = similar(ψ)
    t_H = @belapsed mul!($ϕ, $Ĥ, $ψ) seconds = 1
    t_μ = @belapsed mul!($ϕ, $μ̂, $ψ) seconds = 1
    return t_μ / t_H
end


function model_speedup(K, n, r)
    m = cld(K, min(n, K))
    return (K + 1 + r * K) / (m + 1 + r * m)
end


function propagate_threaded(Gs, Ψs, tlist; kwargs...)
    results = Vector{Any}(undef, length(Gs))
    Threads.@threads for g in eachindex(Gs)
        results[g] = propagate(Ψs[g], Gs[g], tlist; kwargs...)
    end
    return results
end


# Time `f()` as the minimum over several runs, within a time budget of about
# one second (at least one run, after a warm-up run)
timeit(f) = @belapsed $f() evals = 1 samples = 100 seconds = 1


const METHODS = Dict(
    "Cheby" => (; method = Cheby),
    "Newton" => (; method = Newton),
    "Krylov" => (; method = ExponentialUtilities),
    "ODE" => (; method = OrdinaryDiffEq, alg = Tsit5(), reltol = 1e-8, abstol = 1e-8,),
)


const METHOD_DESCRIPTIONS = Dict(
    "Cheby" => "the Chebychev propagator (`method = Cheby`)",
    "Newton" => "the Newton propagator (`method = Newton`)",
    "Krylov" => "the Krylov propagation of ExponentialUtilities (`method = ExponentialUtilities`)",
    "ODE" => "the ODE solver `Tsit5` of OrdinaryDiffEq (`method = OrdinaryDiffEq`), with the default `frozen_internalnorm` and a tolerance of ``10^{-8}``",
)


# Run the benchmarks and call `on_row(row)` for each result, as it finishes
function run_benchmarks(on_row; Ns, Ks, ns, storages, methods)
    tlist = collect(range(0, T; length = NT))
    # `r_mul` depends only on the problem, not on the method
    r_mul_cache = Dict{Tuple{Symbol,Int,Int},Float64}()
    for storage in storages, method in methods, N in Ns, K in Ks
        problem = make_problem(N, K, storage)
        isnothing(problem) && continue
        G, Ψ₀ = problem
        kwargs = METHODS[method]
        r_mul = get!(() -> mul_cost_ratio(G, tlist), r_mul_cache, (storage, N, K))
        t_state = timeit(() -> propagate(Ψ₀.state, G.H, tlist; kwargs...))
        t_full = timeit(() -> propagate(Ψ₀, G, tlist; kwargs...))
        # Propagating the gradient vector under the full gradient generator
        # costs `K + 1` state propagations plus `K` derivatives at a relative
        # cost `r` each
        r = (t_full - (K + 1) * t_state) / (K * t_state)
        for n in ns
            (n > K) && continue
            Gs, Ψs = split_gradgen(G, Ψ₀, n)
            t_threaded = timeit(() -> propagate_threaded(Gs, Ψs, tlist; kwargs...))
            row = (;
                storage,
                method,
                N,
                K,
                n,
                r_mul,
                r,
                t_state,
                t_full,
                t_threads = t_threaded,
                measured = t_full / t_threaded,
                ideal = model_speedup(K, n, r),
            )
            on_row(row)
            @info "Finished benchmark" row...
        end
    end
end


const COLUMNS = (
    :storage,
    :method,
    :N,
    :K,
    :n,
    :r_mul,
    :r,
    :t_state,
    :t_full,
    :t_threads,
    :measured,
    :ideal,
)


# The name of the library that provides the BLAS routines for complex dense
# matrices, e.g., "Accelerate" or "libopenblas64_.0.3.30.dylib"
function blas_library()
    lib = BLAS.lbt_find_backing_library("zgemv_", :ilp64)
    return isnothing(lib) ? "unknown" : basename(lib.libname)
end


# Call `f` on the current thread and on every thread that `Threads.@threads`
# uses, and return the results
function on_all_threads(f)
    results = Vector{Any}(undef, Threads.nthreads())
    Threads.@threads :static for i in eachindex(results)
        results[i] = f()
    end
    return [f(), results...]
end


# The number of threads per call to BLAS: the largest number for a call from
# any of the Julia threads
function blas_threads()
    if isdefined(@__MODULE__, :AppleAccelerate)
        return maximum(on_all_threads(() -> Int(AppleAccelerate.get_num_threads())))
    else
        return BLAS.get_num_threads()
    end
end


# Use a single BLAS thread for every call to BLAS, so that BLAS does not start
# threads of its own on top of the Julia threads over the groups. Accelerate
# ignores `BLAS.set_num_threads`, uses all cores by default, and keeps a
# separate setting for every thread that calls it. The environment variable
# `VECLIB_MAXIMUM_THREADS` (set at the top of this script) limits all threads;
# setting the number on every Julia thread covers a variable that did not take
# effect.
function set_single_blas_thread()
    BLAS.set_num_threads(1)
    if isdefined(@__MODULE__, :AppleAccelerate)
        on_all_threads(() -> AppleAccelerate.set_num_threads(1))
    end
    n = blas_threads()
    if n != 1
        msg = "The BLAS library $(blas_library()) uses $n threads per call instead of a single one"
        error(msg)
    end
end


function write_metadata(file; started, finished = nothing, options)
    versions = Dict(
        "QuantumGradientGenerators" => string(pkgversion(QuantumGradientGenerators)),
        "QuantumPropagators" => string(pkgversion(QuantumPropagators)),
        "ExponentialUtilities" => string(pkgversion(ExponentialUtilities)),
        "OrdinaryDiffEq" => string(pkgversion(OrdinaryDiffEq)),
    )
    for name in (:AppleAccelerate, :MKL)
        if isdefined(@__MODULE__, name)
            versions[string(name)] = string(pkgversion(getfield(@__MODULE__, name)))
        end
    end
    data = Dict{String,Any}(
        "started" => started,
        "julia" => string(VERSION),
        "versions" => versions,
        "cpu" => Sys.cpu_info()[1].model,
        "cpu_threads" => Sys.CPU_THREADS,
        "os" => string(Sys.KERNEL),
        "arch" => string(Sys.ARCH),
        "threads" => Threads.nthreads(),
        "blas_threads" => blas_threads(),
        "accelerated_blas" => ACCELERATED_BLAS,
        "blas" => blas_library(),
        "time_steps" => NT - 1,
        "T" => T,
        "options" => options,
        "methods" =>
            Dict(method => METHOD_DESCRIPTIONS[method] for method in options["method"]),
    )
    isnothing(finished) || (data["finished"] = finished)
    open(file, "w") do io
        TOML.print(io, data; sorted = true)
    end
end


function write_row(io, row)
    println(io, join([string(getfield(row, col)) for col in COLUMNS], ","))
    flush(io)
end


function main(args = ARGS)
    opts = parse_args(args)
    Ns = parse.(Int, get(opts, "N", ["10", "100", "1000"]))
    Ks = parse.(Int, get(opts, "K", ["2", "5", "10", "20", "40"]))
    ns = filter(<=(Threads.nthreads()), parse.(Int, get(opts, "n", ["2", "4", "8"])))
    storages = get(opts, "storage", ["dense", "sparse"])
    methods = get(opts, "method", ["Cheby", "Newton", "Krylov", "ODE"])
    output = abspath(only(get(opts, "output", [OUTPUT])))
    if isempty(ns)
        error("The benchmark requires at least 2 threads, e.g., `julia -t 8`")
    end
    if !endswith(output, ".csv")
        error("The output file must have the extension .csv, not $(repr(output))")
    end
    metadata_file = splitext(output)[1] * ".toml"
    options =
        Dict("N" => Ns, "K" => Ks, "n" => ns, "storage" => storages, "method" => methods)
    # A single BLAS thread, so that BLAS does not compete with the threads over
    # the groups (and the full propagation does not use BLAS threads that the
    # split propagation cannot use)
    set_single_blas_thread()
    started = round(now(UTC), Second)
    mkpath(dirname(output))
    write_metadata(metadata_file; started, options)
    open(output, "w") do io
        println(io, join(COLUMNS, ","))
        run_benchmarks(; Ns, Ks, ns, storages = Symbol.(storages), methods) do row
            write_row(io, row)
        end
    end
    write_metadata(metadata_file; started, finished = round(now(UTC), Second), options)
    @info "Wrote $output and $metadata_file"
end


if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
