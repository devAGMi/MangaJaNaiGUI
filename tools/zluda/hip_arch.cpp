#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
    int count = 0;
    hipError_t result = hipGetDeviceCount(&count);
    if (result != hipSuccess || count <= 0) {
        std::fprintf(stderr, "HIP device enumeration failed: %s (count=%d)\n",
                     hipGetErrorString(result), count);
        return 1;
    }
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        result = hipGetDeviceProperties(&prop, i);
        if (result != hipSuccess) {
            std::fprintf(stderr, "HIP device %d: %s\n", i, hipGetErrorString(result));
            return 1;
        }
        // Stable TSV fields: index, architecture, warp size, device name.
        std::printf("%d\t%s\t%d\t%s\n", i, prop.gcnArchName, prop.warpSize, prop.name);
    }
    return 0;
}
