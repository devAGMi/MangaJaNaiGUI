#include <hip/hip_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

static bool debug_enabled() {
    const char* value = std::getenv("AJI_ZLUDA_DEBUG");
    return value && std::strcmp(value, "1") == 0;
}

static bool cuda_library(const char* path) {
    if (!path) return false;
    const char* name = std::strrchr(path, '/');
    name = name ? name + 1 : path;
    for (const char* prefix : {"libnvcuda.so", "libcuda.so"}) {
        size_t n = std::strlen(prefix);
        if (std::strncmp(name, prefix, n) == 0 &&
            (name[n] == '\0' || name[n] == '.')) return true;
    }
    return false;
}

extern "C" hipError_t hipGetDevicePropertiesR0600(
    hipDeviceProp_tR0600* prop, int device
) {
    using Function = hipError_t (*)(hipDeviceProp_tR0600*, int);
    static auto original = reinterpret_cast<Function>(
        dlsym(RTLD_NEXT, "hipGetDevicePropertiesR0600"));
    const bool debug = debug_enabled();
    if (debug)
        std::fprintf(stderr, "[ARCH-FIX] Function intercepted, device=%d\n", device);
    if (!original) {
        std::fprintf(stderr, "[ARCH-FIX] dlsym failed\n");
        return hipErrorUnknown;
    }
    hipError_t result = original(prop, device);
    if (debug || result != hipSuccess)
        std::fprintf(stderr, "[ARCH-FIX] HIP status=%d\n", static_cast<int>(result));
    if (result != hipSuccess || !prop) return result;
    Dl_info caller{};
    dladdr(__builtin_return_address(0), &caller);
    if (debug)
        std::fprintf(stderr, "[ARCH-FIX] caller=%s arch=%s\n",
            caller.dli_fname ? caller.dli_fname : "unknown", prop->gcnArchName);
    // Only the exact RDNA1 suffix observed to break ZLUDA's numeric parser.
    // Leave ROCm libraries and all other architectures unchanged.
    if (cuda_library(caller.dli_fname) &&
        std::strcmp(prop->gcnArchName, "gfx1010:xnack-") == 0) {
        std::strcpy(prop->gcnArchName, "gfx1010");
        if (debug)
            std::fprintf(stderr, "[ARCH-FIX] Architecture normalized: gfx1010\n");
    }
    return result;
}
