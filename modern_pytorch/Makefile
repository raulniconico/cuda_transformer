# Modern Transformer in PyTorch (LLaMA-style decoder-only), TorchScript-compiled
#
# There is nothing to build, and unlike ../modern_triton there is nothing to
# autotune either: every operation in this folder is a call into a library that
# was compiled when torch was built.  The only compilation left is the one the
# folder is about -- `torch.jit.script` turning the module into a TorchScript
# graph (~0.1 s), and, on the `run-compile` target, inductor generating Triton
# kernels for it (~10 s the first time, then cached in /tmp/torchinductor_$USER).
#
# abspath: invoking the venv through a relative path makes CPython warn about
# sys.prefix on every run.
PYTHON ?= $(firstword $(abspath $(wildcard ../.venv/bin/python)) python3)

all: test

deps:
	$(PYTHON) -m pip install torch numpy

test:
	$(PYTHON) test_ops.py

# the default: torch.jit.script, fp32
run:
	$(PYTHON) main.py

run-eager:
	$(PYTHON) main.py --mode eager

run-compile:
	$(PYTHON) main.py --mode compile

# fp32 I/O with the matmuls on the TF32 tensor cores
run-tf32:
	$(PYTHON) main.py --tf32

# fp16 projections through torch.autocast
run-tc:
	$(PYTHON) main.py --tc

clean:
	rm -rf __pycache__ .pytest_cache

# Drop inductor's generated-kernel cache, to time a cold torch.compile.
distclean: clean
	rm -rf /tmp/torchinductor_$(USER)

.PHONY: all deps test run run-eager run-compile run-tf32 run-tc clean distclean
