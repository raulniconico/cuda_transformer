# CUDA-Toolkit Transformer (cuBLAS / CUB / cuRAND / CUDA Graphs)
#
# CUDA_HOME selects the toolkit whose *libraries* are linked.  This matters a
# lot more here than in ../modern: the hand-written kernels there are compiled
# from source for the target GPU, while cuBLAS is a binary, and a cuBLAS that
# predates the GPU has to fall back to JIT-compiling its sm_90 PTX -- which on
# this Blackwell part costs 3.3x on fp32 and 5.7x on fp16 against the same
# calls made into a cuBLAS that ships real sm_120 kernels.  The Makefile
# therefore picks the newest toolkit it can find for the libraries, while
# still compiling with whichever nvcc is on PATH.
CUDA_HOME ?= $(firstword $(wildcard /usr/local/cuda-13.0 /usr/local/cuda-12.9 \
             /usr/local/cuda-12.8 /usr/local/cuda) /usr)

ARCHFLAGS ?= -arch=compute_90 -code=compute_90
NVCC      ?= nvcc
# Note: only the *libraries* come from CUDA_HOME.  The headers stay those of
# the nvcc on PATH -- the cuBLAS C API is stable across major versions, while
# mixing two toolkits' crt/ headers is not.
NVCCFLAGS := -O3 -std=c++17 -lineinfo $(ARCHFLAGS)
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcublas -lcublasLt -lcurand \
             -Xlinker -rpath -Xlinker $(CUDA_HOME)/lib64

KERNELS := blas.cu norm.cu attn.cu elementwise.cu sampling.cu
KOBJS   := $(KERNELS:.cu=.o)

all: transformer test_kernels

%.o: %.cu kernels.cuh common.cuh blas.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

model.o: model.cu model.h kernels.cuh common.cuh blas.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

transformer: main.cu model.o $(KOBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

test_kernels: test_kernels.cu model.o $(KOBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

test: test_kernels
	./test_kernels

run: transformer
	./transformer

run-tf32: transformer
	./transformer --tf32

run-tc: transformer
	./transformer --tc

clean:
	rm -f *.o transformer test_kernels

.PHONY: all clean test run run-tf32 run-tc
