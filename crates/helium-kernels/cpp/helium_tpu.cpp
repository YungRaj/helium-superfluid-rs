// Google Cloud TPU backend via OpenXLA PJRT C API (dynamically loads libtpu.so).
#include <cstdint>
#include <cstdio>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace {

struct PjrtContext {
    void* lib = nullptr;
    const void* api = nullptr;
    bool initialized = false;

    PjrtContext() {
#if defined(__linux__)
        lib = dlopen("libtpu.so", RTLD_LAZY);
        if (!lib) return;
        using GetPjrtApiFn = const void* (*)();
        auto fn = reinterpret_cast<GetPjrtApiFn>(dlsym(lib, "GetPjrtApi"));
        if (!fn) return;
        api = fn();
        initialized = (api != nullptr);
#endif
    }
};

PjrtContext& tpu_ctx() {
    static PjrtContext ctx;
    return ctx;
}

} // namespace

extern "C" {

int32_t hsf_tpu_available(void) {
    return tpu_ctx().initialized ? 1 : 0;
}

} // extern "C"
