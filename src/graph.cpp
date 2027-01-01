#include "internal.hpp"
#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#elif defined(_WIN64)
#include <windows.h>
#endif

// TRT replay requires fixed addresses including the scalar timestep. A capture
// belongs to its session. A full acoustic block and a shorter tail recur on long requests.
struct Capture {
    L shape;
    Ort::Allocator allocator;
    Ort::Value x, step;
    shared_ptr<Ort::Value> output;
    Ort::IoBinding binding;
    Capture(Ort::Session &s, const L &dims)
        : shape(dims),
          allocator(s, Ort::MemoryInfo("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault)),
          x(Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size())),
          step(Ort::Value::CreateTensor<int32_t>(allocator, shape.data(), 1)),
          output(make_shared<Ort::Value>(
              Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size()))),
          binding(s) {
        binding.BindInput("x", x);
        binding.BindInput("step", step);
        binding.BindOutput("out", *output);
    }
};

Map gsv_engine::replay(const string &key, const T &x, const T &step) {
#if (defined(__linux__) && !defined(__ANDROID__)) || defined(_WIN64)
    using Copy = int (*)(void *, const void *, size_t, int);
    struct Runtime {
#ifdef _WIN64
        HMODULE handle = nullptr;
        Copy copy = nullptr;
        Runtime() {
            // Only borrow a runtime that ORT has already loaded. Do not search
            // application paths or choose between multiple CUDA major versions.
            HMODULE v13 = GetModuleHandleW(L"cudart64_13.dll");
            HMODULE v12 = GetModuleHandleW(L"cudart64_12.dll");
            require(!(v13 && v12), "Ambiguous CUDA runtime for CUDA Graph");
            if ((v13 || v12) &&
                GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                                   reinterpret_cast<LPCWSTR>(v13 ? v13 : v12), &handle))
                copy = reinterpret_cast<Copy>(GetProcAddress(handle, "cudaMemcpy"));
        }
        ~Runtime() {
            if (handle)
                FreeLibrary(handle);
        }
#else
        void *handle = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_NOLOAD);
        Copy copy = nullptr;
        Runtime() {
            if (!handle)
                handle = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
            if (handle)
                copy = reinterpret_cast<Copy>(dlsym(handle, "cudaMemcpy"));
        }
        ~Runtime() {
            if (handle)
                dlclose(handle);
        }
#endif
    };
    require(x.device && x.shape.size() == 3 && x.shape[0] == 1 && x.shape[2] == 1024 &&
                x.shape[1] > 0 && x.shape[1] <= 1000,
            "Invalid CUDA Graph input");
    // The two slots own independent sessions and bindings. Keep the full block
    // stable when successive requests change only the length of the tail.
    const auto &primary = captures[key];
    bool alternate = primary && primary->shape != x.shape && !optsJson.at("lowMemory").get<bool>();
    const string tail = key + ":tail";
    if (alternate && !captures.count(tail)) {
        // Do not retain another engine if there is little headroom for its workspace.
        const auto memory = resources();
        const auto weight = fs::file_size(paths.at(key)) >> 20;
        alternate = memory.value("gpuFreeMiB", 0ULL) > weight + 1024 &&
                    memory.value("freeMiB", 0ULL) > weight + 1024;
    }
    const string slot = alternate ? tail : key;
    auto &capture = captures[slot];
    if (capture && capture->shape != x.shape) {
        capture.reset();
        sessions.erase(slot);
    }
    auto &s = session(key, alternate);
#ifdef _WIN64
    // Release the temporary module reference before returning to the host.
    // DLL teardown runs under the Windows loader lock.
    Runtime cuda;
#else
    static Runtime cuda;
#endif
    require(cuda.copy, "CUDA runtime unavailable");
    if (!capture)
        capture = make_shared<Capture>(s, x.shape);
    auto &c = *capture;
    require(!cuda.copy(c.x.GetTensorMutableData<float>(), x.device->GetTensorData<float>(),
                       size_t(x.shape[1]) * 1024 * sizeof(float), 3) &&
                !cuda.copy(c.step.GetTensorMutableData<int32_t>(), &get<I>(step.data).at(0),
                           sizeof(int32_t), 1),
            "CUDA Graph input copy failed");
    s.Run(Ort::RunOptions{nullptr}, c.binding);
    T out;
    out.shape = x.shape;
    out.device = c.output;
    return {{"out", std::move(out)}};
#else
    throw runtime_error("CUDA Graph requires Linux or Windows x64");
#endif
}
