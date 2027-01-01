<!--
SPDX-FileCopyrightText: © 2026 Michael Goerz <mail@michaelgoerz.net>

SPDX-License-Identifier: MIT OR CC-BY-4.0
-->

# Benchmarks

This folder has a benchmark of splitting a gradient generator into groups with `split_gradgen` and propagating the gradient vectors of the groups, with one group per thread. See [Splitting and Parallelization](https://juliaquantumcontrol.github.io/QuantumGradientGenerators.jl/dev/splitting/) in the documentation for the theory and the cost model.

The benchmark covers dense and sparse random operators, the propagation methods `Cheby`, `Newton`, the Krylov propagation of ExponentialUtilities, and the ODE solver `Tsit5`, and a range of Hilbert space dimensions `N`, numbers of derivatives `K`, and numbers of threads `n`. With a single BLAS thread, it measures the runtime of propagating the state alone, the gradient vector under the full gradient generator, and the groups in parallel on `n` threads. From these runtimes, it obtains the speedup and the effective relative cost `r` of a derivative, and the ideal speedup of the cost model for that `r`.


## Running the benchmark

In this folder, run

```
make benchmark
```

This instantiates the `benchmark` environment (Julia ≥ 1.11) and runs `split_gradgen.jl` with 8 threads. Run `make help` for all targets. The `make benchmark` target takes the following variables:

* `BENCHMARK_THREADS`: the number of Julia threads, e.g., `make benchmark BENCHMARK_THREADS=4`
* `ACCELERATED_BLAS`: by default, the benchmark uses Apple Accelerate on macOS, and MKL on other x86_64 systems, for dense operators. Use `make benchmark ACCELERATED_BLAS=0` for Julia's default OpenBLAS.
* `ARGS`: command line arguments for the script that restrict the benchmark, or write the results to a different file, e.g., `make benchmark ARGS="--N=10,100 --method=Cheby --output=results/subset.csv"`. A relative `--output` path is relative to the current working directory, which is the `benchmark` folder for `make benchmark`.

The comments at the top of `split_gradgen.jl` list all arguments and the columns of the results.

The Julia threads over the groups are the only level of parallelization. The script limits every numerical library to a single thread per call, by setting `VECLIB_MAXIMUM_THREADS`, `MKL_NUM_THREADS`, and `OMP_NUM_THREADS` to 1 before it loads them, and by setting the number of BLAS threads on every Julia thread. It stops with an error if any Julia thread still has more than one BLAS thread. The metadata of a run records the number as `blas_threads`.


## Results

The results go to `results/split_gradgen.csv`, with the metadata of the run (versions, machine, options) in `results/split_gradgen.toml`. The rows are written as the benchmarks finish, so an interrupted run keeps its results. The results are not committed to the repository, since they depend on the machine. With `--output`, results from several machines can be kept side by side. The notebook only finds results in the `results` folder.

The Pluto notebook `split_gradgen_results.jl` shows the results of a run selected from the `results` folder as tables and plots, with menus and sliders to select what is shown. Open it with

```
make notebook
```

The notebook has its own environment, managed by Pluto.


## Interpreting the results

The benchmark uses random operators with a fixed sparsity, so it only indicates trends. How much splitting gains depends on the machine (cores, caches, memory bandwidth, and the BLAS library) and on the problem (Hilbert space dimension, operator types and sparsity, and propagator). The measured speedup can fall short of the ideal speedup of the cost model, or exceed it. Run the benchmark on the machine where the propagation will run, and also time the propagation of the actual problem with and without splitting. Compare absolute runtimes: the setup with the largest speedup is not necessarily the fastest.
