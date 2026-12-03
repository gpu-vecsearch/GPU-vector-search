// Run only in a Slurm allocation that holds one or more GPUs. Lists every GPU
// in this allocation and prints, as the last stdout line, the UUID of the first
// one whose name matches argv[1]. The job then sets CUDA_VISIBLE_DEVICES to that
// UUID, so only an allocated card is ever used. Exit 3 means no card matched.
// Used because Slurm labels full-size and SFF RTX 4000 Ada cards identically.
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

static void format_uuid(const cudaDeviceProp& properties, char (&out)[48]) {
    int at = std::snprintf(out, sizeof(out), "GPU-");
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) out[at++] = '-';
        at += std::snprintf(out + at, sizeof(out) - at, "%02x",
                            static_cast<unsigned char>(properties.uuid.bytes[i]));
    }
}

int main(int argc, char** argv) {
    if (!std::getenv("SLURM_JOB_ID") || argc != 2) {
        std::fprintf(stderr, "Run inside a Slurm allocation with the required GPU name as one argument.\n");
        return 1;
    }
    int count = 0;
    checked(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    std::fprintf(stderr, "allocated CUDA devices=%d\n", count);
    const char* chosen = nullptr;
    static char uuids[64][48];
    for (int device = 0; device < count && device < 64; ++device) {
        cudaDeviceProp properties{};
        checked(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        char pci[32]{};
        checked(cudaDeviceGetPCIBusId(pci, sizeof(pci), device), "cudaDeviceGetPCIBusId");
        format_uuid(properties, uuids[device]);
        std::fprintf(stderr, "  device %d: %s pci=%s %s\n", device, properties.name, pci, uuids[device]);
        if (!chosen && std::strcmp(properties.name, argv[1]) == 0) chosen = uuids[device];
    }
    if (!chosen) {
        std::fprintf(stderr, "NO MATCHING GPU: none of the allocated cards is '%s'.\n", argv[1]);
        return 3;
    }
    std::printf("%s\n", chosen);
    return 0;
}
