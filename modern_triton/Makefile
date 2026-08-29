# Modern Transformer in Triton (LLaMA-style decoder-only)
#
# There is nothing to build: Triton compiles each kernel to PTX on its first
# call, for the GPU that is actually present, and caches the result under
# ~/.triton.  That is the whole of the "ARCHFLAGS" problem ../modern has to
# solve in its Makefile -- no `-arch=compute_90`, no JIT-vs-SASS choice, no
# build that breaks on a GPU newer than the toolkit.  The cost is paid at the
# other end: the first call at every new *shape* compiles and autotunes, which
# `make run` prints as its `jit` lines.
#
# The autotune sweep re-runs in every process even when the compiled code is
# cached, so timings should be read from the second run, not the first.
# abspath: invoking the venv through a relative path makes CPython warn about
# sys.prefix on every run.
PYTHON ?= $(firstword $(abspath $(wildcard ../.venv/bin/python)) python3)

all: test

deps:
	$(PYTHON) -m pip install torch numpy

test:
	$(PYTHON) test_kernels.py

run:
	$(PYTHON) main.py

run-tf32:
	$(PYTHON) main.py --tf32

run-tc:
	$(PYTHON) main.py --tc

# Drop the compiled-kernel cache, to time a cold start.
clean:
	rm -rf __pycache__ .pytest_cache

distclean: clean
	rm -rf $(HOME)/.triton/cache

.PHONY: all deps test run run-tf32 run-tc clean distclean
