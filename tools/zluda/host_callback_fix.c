/* Diagnostic only: synchronous replacement for ORT's host-buffer cleanup.
 * Linux CUDA Runtime ABI, no link-time dependency on HIP or CUDA.
 * Do not use with CUDA graph capture or concurrent inference tests.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*sync_fn)(void *);
typedef int (*launch_fn)(void *, void (*)(void *), void *);

int cudaLaunchHostFunc(void *stream, void (*callback)(void *), void *data)
{
    Dl_info caller = {0};
    const char *name = NULL;
    if (dladdr(__builtin_return_address(0), &caller) && caller.dli_fname) {
        name = strrchr(caller.dli_fname, '/');
        name = name ? name + 1 : caller.dli_fname;
    }
    void *runtime = dlopen("libcudart.so.12", RTLD_NOW | RTLD_NOLOAD);
    if (!runtime) {
        fprintf(stderr, "[HOST-FIX] CUDA runtime not loaded\n");
        return 801;
    }
    int result = 801;
    Dl_info target = {0};
    /* Limit to the tested ORT provider and a callback from that same ELF. */
    if (name && strcmp(name, "libonnxruntime_providers_cuda.so") == 0 &&
        callback && dladdr((void *)callback, &target) &&
        target.dli_fbase == caller.dli_fbase) {
        sync_fn sync = (sync_fn)dlsym(runtime, "cudaStreamSynchronize");
        if (sync) {
            result = sync(stream);
            if (result == 0) {
                const char *debug = getenv("AJI_ZLUDA_DEBUG");
                if (debug && strcmp(debug, "1") == 0)
                    fprintf(stderr, "[HOST-FIX] Stream synchronized; executing ORT callback\n");
                callback(data);
            } else {
                fprintf(stderr, "[HOST-FIX] Stream synchronization failed: %d\n", result);
            }
        }
    } else {
        launch_fn launch = (launch_fn)dlsym(runtime, "cudaLaunchHostFunc");
        if (launch && launch != cudaLaunchHostFunc)
            result = launch(stream, callback, data);
    }
    dlclose(runtime);
    return result;
}
