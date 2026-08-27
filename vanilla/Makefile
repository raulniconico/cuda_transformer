# Vanilla CUDA Transformer
#
# ARCH: by default we emit PTX for compute_90 and let the driver JIT-compile it
# for whatever GPU is present.  That keeps the build working on GPUs newer than
# the installed toolkit (e.g. an sm_120 Blackwell part with CUDA 12.4, which
# cannot be targeted with -arch=sm_120).  For a fixed, known GPU prefer
# `make ARCHFLAGS="-arch=sm_86"` to get a real SASS binary and skip JIT.
ARCHFLAGS ?= -arch=compute_90 -code=compute_90
NVCC      ?= nvcc
NVCCFLAGS := -O3 -std=c++17 -lineinfo $(ARCHFLAGS)

KERNELS := gemm.cu elementwise.cu layernorm.cu activation.cu softmax.cu \
           embedding.cu attention.cu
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

clean:
	rm -f *.o transformer test_kernels

.PHONY: all clean test run
