#include "internal.hpp"
#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#endif

// TRT replay requires fixed addresses including the scalar timestep. A capture
// belongs to its session. Keep only the most recent shape for each fused group.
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
#if defined(__linux__) && !defined(__ANDROID__)
    using Copy = int (*)(void *, const void *, size_t, int);
    struct Runtime {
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
    };
    require(x.device && x.shape.size() == 3 && x.shape[0] == 1 && x.shape[2] == 1024 &&
                x.shape[1] > 0 && x.shape[1] <= 1000,
            "Invalid CUDA Graph input");
    auto &capture = captures[key];
    if (capture && capture->shape != x.shape) {
        capture.reset();
        sessions.erase(key);
    }
    auto &s = session(key);
    static Runtime cuda;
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
    throw runtime_error("CUDA Graph currently requires Linux");
#endif
}
