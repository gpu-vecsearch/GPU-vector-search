.PHONY: v1 v1_1 v1_2 v2 v3 v4 v4-simple v4-4x4 v5 v6 v6q v6f clean test-v3 test-v4 test-v4-simple test-v4-4x4 test-v5 test-v6 test-v6q test-v6f data micro tc h2d cublas

# ---------------------------------------------------------------------------
# Toolchain
# ---------------------------------------------------------------------------
CXX ?= g++
NVCC ?= nvcc
# Default covers Ampere (A100 sm_80, RTX 30xx sm_86) and Ada (RTX 4000 Ada sm_89),
# plus sm_89 PTX for JIT on newer GPUs. Volta (sm_70) is not supported by CUDA 13.
# Override for a specific GPU, e.g. `make v3 CUDA_ARCH=-arch=sm_89`.
CUDA_ARCH ?= -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_86,code=sm_86 \
             -gencode arch=compute_89,code=[sm_89,compute_89]
CXXFLAGS ?= -O3 -std=c++17 -march=native -Wall -Wextra
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo
CPPFLAGS := -Iinclude
SIMDFLAGS ?= -fopenmp-simd

BUILD := build

# ---------------------------------------------------------------------------
# Shared sources
# ---------------------------------------------------------------------------
COMMON_SRC := src/common/fvecs.cpp src/common/recall.cpp src/common/timer.cpp
BENCH_SRC := bench/bench.cpp $(COMMON_SRC)
BENCH_DEPS := $(BENCH_SRC) include/search.h include/fvecs.h include/recall.h include/timer.h
TOPK_SRC := src/cuda/topk.cu
CUDA_HEADERS := include/topk.cuh include/cuda_check.cuh
V5_HEADERS := src/cuda/v5_tiled.cuh
CPU_TOPK_SRC := src/common/cpu_topk.cpp
CPU_HEADERS := include/cpu_topk.h

# `make vN` builds the benchmark binary build/bench_vN (plus tests, if any).
# Each binary links bench.cpp with exactly one version's search().
v1: $(BUILD)/bench_v1
v1_1: $(BUILD)/bench_v1_1
v1_2: $(BUILD)/bench_v1_2
v2: $(BUILD)/bench_v2
v3: $(BUILD)/bench_v3 $(BUILD)/test_v3
v4: $(BUILD)/bench_v4 $(BUILD)/test_v4
v4-simple: $(BUILD)/bench_v4-simple $(BUILD)/test_v4-simple
v4-4x4: $(BUILD)/bench_v4-4x4 $(BUILD)/test_v4-4x4
v5: $(BUILD)/bench_v5
v6: $(BUILD)/bench_v6 $(BUILD)/test_v6
# v6 with the query-major block order (-DV6_QUERY_MAJOR; see v6_wmma.cu).
v6q: $(BUILD)/bench_v6q $(BUILD)/test_v6q
# v6 with the distance matrix replaced by on-chip top-k for k <= 32 (-DV6_FUSED).
v6f: $(BUILD)/bench_v6f $(BUILD)/test_v6f

$(BUILD):
	mkdir -p $(BUILD)

# --- CPU versions ----------------------------------------------------------
# V1.0: Original serial baseline
$(BUILD)/bench_v1: $(BENCH_DEPS) src/cpu/v1_serial.cpp $(CPU_TOPK_SRC) $(CPU_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(SIMDFLAGS) $(CPPFLAGS) -DBENCH_VERSION='"v1"' -o $@ $(BENCH_SRC) src/cpu/v1_serial.cpp $(CPU_TOPK_SRC)

# V1.1: SIMD optimization
$(BUILD)/bench_v1_1: $(BENCH_DEPS) src/cpu/v1_1_simd.cpp $(CPU_TOPK_SRC) $(CPU_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(SIMDFLAGS) $(CPPFLAGS) -DBENCH_VERSION='"v1.1"' -o $@ $(BENCH_SRC) src/cpu/v1_1_simd.cpp $(CPU_TOPK_SRC)

# V1.2: Cache blocking + SIMD
$(BUILD)/bench_v1_2: $(BENCH_DEPS) src/cpu/v1_2_blocked.cpp $(CPU_TOPK_SRC) $(CPU_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(SIMDFLAGS) $(CPPFLAGS) -DBENCH_VERSION='"v1.2"' -o $@ $(BENCH_SRC) src/cpu/v1_2_blocked.cpp $(CPU_TOPK_SRC)

# V2: OpenMP + Cache blocking + SIMD
$(BUILD)/bench_v2: $(BENCH_DEPS) src/cpu/v2_omp.cpp $(CPU_TOPK_SRC) $(CPU_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -fopenmp $(CPPFLAGS) -DBENCH_VERSION='"v2"' -o $@ $(BENCH_SRC) src/cpu/v2_omp.cpp $(CPU_TOPK_SRC)

# --- CUDA versions ---------------------------------------------------------
$(BUILD)/bench_v3: $(BENCH_DEPS) src/cuda/v3_naive.cu $(TOPK_SRC) $(CUDA_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DBENCH_VERSION='"v3"' -o $@ \
		$(BENCH_SRC) src/cuda/v3_naive.cu $(TOPK_SRC)

$(BUILD)/bench_v4: $(BENCH_DEPS) src/cuda/v4_tiled.cu $(TOPK_SRC) $(CUDA_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DBENCH_VERSION='"v4"' -o $@ \
		$(BENCH_SRC) src/cuda/v4_tiled.cu $(TOPK_SRC)

# v4 with the one-output-per-thread tiled kernel instead of register blocking,
# built as its own binary so results are never mixed up with bench_v4.
$(BUILD)/bench_v4-simple: $(BENCH_DEPS) src/cuda/v4_tiled.cu $(TOPK_SRC) $(CUDA_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DV4_SIMPLE_TILING -DBENCH_VERSION='"v4-simple"' -o $@ \
		$(BENCH_SRC) src/cuda/v4_tiled.cu $(TOPK_SRC)

# v4 with the earlier 4 x 4 register-blocked kernel (dist_regtile_kernel), which
# produced the results labelled v4-4x4.
$(BUILD)/bench_v4-4x4: $(BENCH_DEPS) src/cuda/v4_tiled.cu $(TOPK_SRC) $(CUDA_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DV4_REGTILE_4X4 -DBENCH_VERSION='"v4-4x4"' -o $@ \
		$(BENCH_SRC) src/cuda/v4_tiled.cu $(TOPK_SRC)

$(BUILD)/bench_v5:$(BENCH_DEPS) src/cuda/v5_fused.cu $(V5_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DBENCH_VERSION='"v5"' -o $@ \
		$(BENCH_SRC) src/cuda/v5_fused.cu

$(BUILD)/bench_v5_direct: $(BENCH_DEPS) src/cuda/v5_fused.cu $(V5_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DV5_DIRECT_DISTANCE -DBENCH_VERSION='"v5-direct"' -o $@ \
		$(BENCH_SRC) src/cuda/v5_fused.cu

$(BUILD)/bench_v6: $(BENCH_DEPS) src/cuda/v6_wmma.cu $(TOPK_SRC) $(CUDA_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DBENCH_VERSION='"v6"' -o $@ \
		$(BENCH_SRC) src/cuda/v6_wmma.cu $(TOPK_SRC)

$(BUILD)/bench_v6q: $(BENCH_DEPS) src/cuda/v6_wmma.cu $(TOPK_SRC) $(CUDA_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DV6_QUERY_MAJOR -DBENCH_VERSION='"v6q"' -o $@ \
		$(BENCH_SRC) src/cuda/v6_wmma.cu $(TOPK_SRC)

$(BUILD)/bench_v6f: $(BENCH_DEPS) src/cuda/v6_wmma.cu $(TOPK_SRC) $(CUDA_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DV6_FUSED -DBENCH_VERSION='"v6f"' -o $@ \
		$(BENCH_SRC) src/cuda/v6_wmma.cu $(TOPK_SRC)

# --- Tests -----------------------------------------------------------------
$(BUILD)/v5_gpu_check: tests/v5_gpu_check.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) -o $@ $<

$(BUILD)/v5_gpu_pick: tests/v5_gpu_pick.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) -o $@ $<

$(BUILD)/test_v3: tests/test_search.cpp src/cuda/v3_naive.cu $(TOPK_SRC) $(CUDA_HEADERS) include/search.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ \
		tests/test_search.cpp src/cuda/v3_naive.cu $(TOPK_SRC)

test-v3: $(BUILD)/test_v3
	./$(BUILD)/test_v3

$(BUILD)/test_v4: tests/test_search.cpp src/cuda/v4_tiled.cu $(TOPK_SRC) $(CUDA_HEADERS) include/search.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ \
		tests/test_search.cpp src/cuda/v4_tiled.cu $(TOPK_SRC)

test-v4: $(BUILD)/test_v4
	./$(BUILD)/test_v4

$(BUILD)/test_v4-simple: tests/test_search.cpp src/cuda/v4_tiled.cu $(TOPK_SRC) $(CUDA_HEADERS) include/search.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DV4_SIMPLE_TILING -o $@ \
		tests/test_search.cpp src/cuda/v4_tiled.cu $(TOPK_SRC)

test-v4-simple: $(BUILD)/test_v4-simple
	./$(BUILD)/test_v4-simple

$(BUILD)/test_v4-4x4: tests/test_search.cpp src/cuda/v4_tiled.cu $(TOPK_SRC) $(CUDA_HEADERS) include/search.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DV4_REGTILE_4X4 -o $@ \
		tests/test_search.cpp src/cuda/v4_tiled.cu $(TOPK_SRC)

test-v4-4x4: $(BUILD)/test_v4-4x4
	./$(BUILD)/test_v4-4x4

$(BUILD)/test_v5: tests/v5_correctness.cpp src/cuda/v5_fused.cu $(V5_HEADERS) include/search.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ \
		tests/v5_correctness.cpp src/cuda/v5_fused.cu

$(BUILD)/test_v5_shared: tests/test_search.cpp src/cuda/v5_fused.cu $(V5_HEADERS) include/search.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ \
		tests/test_search.cpp src/cuda/v5_fused.cu

# Run only inside an authorized GPU compute allocation.
test-v5: $(BUILD)/test_v5 $(BUILD)/test_v5_shared
	./$(BUILD)/test_v5
	./$(BUILD)/test_v5_shared 10000 8 128 10

$(BUILD)/test_v6: tests/test_search.cpp src/cuda/v6_wmma.cu $(TOPK_SRC) $(CUDA_HEADERS) include/search.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ \
		tests/test_search.cpp src/cuda/v6_wmma.cu $(TOPK_SRC)

test-v6: $(BUILD)/test_v6
	./$(BUILD)/test_v6

$(BUILD)/test_v6q: tests/test_search.cpp src/cuda/v6_wmma.cu $(TOPK_SRC) $(CUDA_HEADERS) include/search.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DV6_QUERY_MAJOR -o $@ \
		tests/test_search.cpp src/cuda/v6_wmma.cu $(TOPK_SRC)

test-v6q: $(BUILD)/test_v6q
	./$(BUILD)/test_v6q

$(BUILD)/test_v6f: tests/test_search.cpp src/cuda/v6_wmma.cu $(TOPK_SRC) $(CUDA_HEADERS) include/search.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -DV6_FUSED -o $@ \
		tests/test_search.cpp src/cuda/v6_wmma.cu $(TOPK_SRC)

test-v6f: $(BUILD)/test_v6f
	./$(BUILD)/test_v6f

# --- Reference measurements (not versions) ---------------------------------
# Roofline ceilings you can actually reach, and the cuBLAS GEMM baseline.
micro: $(BUILD)/bandwidth $(BUILD)/fma $(BUILD)/tc_check
tc: $(BUILD)/tc_check
h2d: $(BUILD)/h2d_check
cublas: $(BUILD)/cublas_gemm

$(BUILD)/bandwidth: micro/bandwidth.cu include/csv_append.h include/cuda_check.cuh | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ micro/bandwidth.cu

$(BUILD)/fma: micro/fma.cu include/csv_append.h include/cuda_check.cuh | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ micro/fma.cu

# Tensor Core availability check + FP16 WMMA throughput ceiling (v6's compute roof).
$(BUILD)/tc_check: micro/tc_check.cu include/csv_append.h include/cuda_check.cuh | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ micro/tc_check.cu

# Pageable host-to-device copy speed after large device frees (v6 warm-call slowdown).
$(BUILD)/h2d_check: micro/h2d_check.cu include/cuda_check.cuh | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ micro/h2d_check.cu

$(BUILD)/cublas_gemm: baselines/cublas_gemm.cu include/csv_append.h include/cuda_check.cuh | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) $(CPPFLAGS) -o $@ baselines/cublas_gemm.cu -lcublas

# --- Data ------------------------------------------------------------------
data:
	bash scripts/get_sift1m.sh

clean:
	rm -rf $(BUILD)
