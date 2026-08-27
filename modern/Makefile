# Modern CUDA Transformer (LLaMA-style decoder-only)
#
# ARCH: PTX for compute_90 by default, JIT-compiled by the driver for whatever
# GPU is present -- this keeps the build working on GPUs newer than the
# installed toolkit (e.g. sm_120 Blackwell with CUDA 12.4).  For a fixed GPU,
# `make ARCHFLAGS="-arch=sm_86"` produces a real SASS binary and skips the JIT.
# The tensor-core path needs sm_70 or newer.
ARCHFLAGS ?= -arch=compute_90 -code=compute_90
NVCC      ?= nvcc
NVCCFLAGS := -O3 -std=c++17 -lineinfo $(ARCHFLAGS)

KERNELS := gemm.cu norm.cu swiglu.cu attn_io.cu flash_attn.cu sampling.cu embed.cu
KOBJS   := $(KERNELS:.cu=.o)

all: transformer test_kernels

%.o: %.cu kernels.cuh common.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

model.o: model.cu model.h kernels.cuh common.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

transformer: main.cu model.o $(KOBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@

test_kernels: test_kernels.cu $(KOBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@

test: test_kernels
	./test_kernels

run: transformer
	./transformer

run-tc: transformer
	./transformer --tc

clean:
	rm -f *.o transformer test_kernels

.PHONY: all clean test run run-tc
