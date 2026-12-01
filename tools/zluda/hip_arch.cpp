#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
    hipDeviceProp_t prop{};

    hipError_t result = hipGetDeviceProperties(&prop, 0);

    if (result != hipSuccess) {
        printf("HIP error: %s\n", hipGetErrorString(result));
        return 1;
    }

    printf("GPU: %s\n", prop.name);
    printf("gcnArchName: %s\n", prop.gcnArchName);
    printf("warpSize: %d\n", prop.warpSize);

    return 0;
}