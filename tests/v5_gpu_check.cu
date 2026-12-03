// Run only in a Slurm GPU allocation. CUDA applies CUDA_VISIBLE_DEVICES before
// assigning device ordinals; nvidia-smi physical indices need not match them.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void checked(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    if (!std::getenv("SLURM_JOB_ID") || argc != 2) {
        std::fprintf(stderr, "Run inside a Slurm allocation with the required GPU name as one argument.\n");
        return 1;
    }
    int count = 0, device = 0;
    checked(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    std::printf("CUDA-visible device count=%d\n", count);
    if (count != 1) {
        std::fprintf(stderr, "Expected exactly one CUDA-visible GPU for this single-GPU job. Check Slurm device isolation.\n");
        return 1;
    }
    checked(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    checked(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    char pci[32]{};
    checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), device), "cudaDeviceGetPCIBusId");
    std::printf("CUDA device=%d name=%s compute_cap=%d.%d memory_bytes=%zu pci_bus_id=%s\n",
                device, properties.name, properties.major, properties.minor,
                properties.totalGlobalMem, pci);
    std::printf("CUDA device UUID=GPU-");
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) std::putchar('-');
        std::printf("%02x", static_cast<unsigned char>(properties.uuid.bytes[i]));
    }
    std::putchar('\n');
    std::fflush(stdout);
    // Diagnostic profiling may accept either Ada model, while ordinary
    // benchmark callers continue to require one exact model name.
    const bool either_ada = std::strcmp(argv[1], "either-ada") == 0;
    const bool matches = either_ada
        ? (std::strcmp(properties.name, "NVIDIA RTX 4000 Ada Generation") == 0 ||
           std::strcmp(properties.name, "NVIDIA RTX 4000 SFF Ada Generation") == 0)
        : std::strcmp(properties.name, argv[1]) == 0;
    if (!matches) {
        std::fprintf(stderr, "WRONG GPU: CUDA reports '%s'; require '%s'. No V5 tests or benchmarks were run.\n",
                     properties.name, argv[1]);
        return 3;
    }
    std::puts("GPU check ok: CUDA confirms the required model");
    return 0;
}
