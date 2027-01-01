# SPDX-FileCopyrightText: © 2026 Michael Goerz <mail@michaelgoerz.net>
#
# SPDX-License-Identifier: MIT OR CC0-1.0

.PHONY: help benchmark notebook clean distclean
.DEFAULT_GOAL := help

JULIA ?= julia

# The number of threads for `make benchmark`
BENCHMARK_THREADS ?= 8

# Use an accelerated BLAS library (Apple Accelerate on macOS, MKL on x86_64).
# Set to 0 for Julia's default OpenBLAS: `make benchmark ACCELERATED_BLAS=0`
ACCELERATED_BLAS ?= 1

# A single thread per call for every numerical library. The script sets the
# same variables itself; here, they also apply to libraries that Julia loads
# at startup
SINGLE_THREADED = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# Additional arguments for the benchmark script, e.g.,
# `make benchmark ARGS="--N=10,100 --method=Cheby"`
ARGS ?=

define PRINT_HELP_JLSCRIPT
rx = r"^([a-z0-9A-Z_-]+):.*?##[ ]+(.*)$$"
for line in eachline()
    m = match(rx, line)
    if !isnothing(m)
        target, help = m.captures
        println("$$(rpad(target, 20)) $$help")
    end
end
endef
export PRINT_HELP_JLSCRIPT

# Instantiate the `benchmark` environment (the current folder). This requires
# Julia >= 1.11, for the `[sources]` entry of the package itself.
define INSTANTIATE_JLSCRIPT
import Pkg
if VERSION < v"1.11"
    error("The benchmark environment requires Julia >= 1.11, not $$VERSION")
end
Pkg.activate(".")
Pkg.resolve()
Pkg.instantiate()
endef
export INSTANTIATE_JLSCRIPT

# Run Pluto from a temporary environment, for the notebook given as the first
# argument. The notebook has its own environment, managed by Pluto.
define PLUTO_JLSCRIPT
import Pkg
Pkg.activate(; temp = true, io = devnull)
Pkg.add("Pluto"; io = devnull)
import Pluto
Pluto.run(; notebook = ARGS[1])
endef
export PLUTO_JLSCRIPT


help:  ## Show this help
	@$(JULIA) --startup-file=no -e "$$PRINT_HELP_JLSCRIPT" < $(MAKEFILE_LIST)

Manifest.toml: Project.toml
	$(JULIA) --startup-file=no -e "$$INSTANTIATE_JLSCRIPT"
	@touch $@

benchmark: Manifest.toml  ## Run the benchmarks and write the results to ./results
	ACCELERATED_BLAS=$(ACCELERATED_BLAS) $(SINGLE_THREADED) $(JULIA) --project=. --startup-file=no --threads=$(BENCHMARK_THREADS) split_gradgen.jl $(ARGS)

notebook:  ## Open the notebook that shows the results in Pluto
	$(JULIA) --startup-file=no -e "$$PLUTO_JLSCRIPT" split_gradgen_results.jl

clean:  ## Remove the output cache of the notebook (but not the results)
	rm -f split_gradgen_results.jl.pluto-cache.toml

distclean: clean  ## Also remove Manifest.toml (but not the results)
	rm -f Manifest.toml
