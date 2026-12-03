NVCC ?= nvcc
ARCH ?= -arch=sm_89
FLAGS := -O3 -std=c++17 -lineinfo $(ARCH) -Xptxas -v

.PHONY: all run clean
all: build/bench_kernels

build/bench_kernels: bench_kernels.cu kernels.cuh | build
	$(NVCC) $(FLAGS) $< -o $@ -lcublas

build:
	mkdir -p build

run: all
	./build/bench_kernels

clean:
	rm -rf build
