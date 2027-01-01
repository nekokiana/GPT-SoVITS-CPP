#include "internal.hpp"
#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#elif defined(_WIN64)
#include <windows.h>
#endif

#if (defined(__linux__) && !defined(__ANDROID__)) || defined(_WIN64)
namespace {
// Borrow the CUDA runtime already used by the provider. Never load a path from a request.
struct Runtime {
    using Copy = int (*)(void *, const void *, size_t, int);
    using Copy2D = int (*)(void *, size_t, const void *, size_t, size_t, size_t, int);
    using Fill = int (*)(void *, int, size_t);
#ifdef _WIN64
    HMODULE handle = nullptr;
    auto symbol(const char *name) { return GetProcAddress(handle, name); }
    ~Runtime() {
        if (handle)
            FreeLibrary(handle);
    }
#else
    void *handle = nullptr;
    auto symbol(const char *name) { return dlsym(handle, name); }
    ~Runtime() {
        if (handle)
            dlclose(handle);
    }
#endif
    Copy copy = nullptr;
    Copy2D rows = nullptr;
    Fill fill = nullptr;
    Runtime() {
#ifdef _WIN64
        HMODULE v13 = GetModuleHandleW(L"cudart64_13.dll");
        HMODULE v12 = GetModuleHandleW(L"cudart64_12.dll");
        require(!(v13 && v12), "Ambiguous CUDA runtime for CUDA Graph");
        if (v13 || v12)
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                               reinterpret_cast<LPCWSTR>(v13 ? v13 : v12), &handle);
#else
        handle = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_NOLOAD);
        if (!handle)
            handle = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
#endif
        if (handle) {
            copy = reinterpret_cast<Copy>(symbol("cudaMemcpy"));
            rows = reinterpret_cast<Copy2D>(symbol("cudaMemcpy2D"));
            fill = reinterpret_cast<Fill>(symbol("cudaMemset"));
        }
    }
};
constexpr int window = gsv_engine::graphWindow;
constexpr size_t width = 32 * sizeof(float), heads = 24 * 2 * 16;
template <class A> Ort::Value tensorOn(Ort::Allocator &allocator, const L &dims) {
    return Ort::Value::CreateTensor<A>(allocator, dims.data(), dims.size());
}
} // namespace
// The prefill keeps its natural length. One fixed-width session handles every
// single-token step up to the window, then the ordinary decoder takes over.
struct DecodeGraph {
    Runtime cuda;
    Ort::Allocator allocator;
    Ort::Value ids, positions, bert, mask, logits, present;
    shared_ptr<Ort::Value> past;
    Ort::IoBinding binding;
    F bias;
    explicit DecodeGraph(Ort::Session &s)
        : allocator(s, Ort::MemoryInfo("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault)),
          ids(tensorOn<int32_t>(allocator, {1})), positions(tensorOn<int32_t>(allocator, {1})),
          bert(tensorOn<float>(allocator, {1, 1024})),
          mask(tensorOn<float>(allocator, {1, window + 1})),
          logits(tensorOn<float>(allocator, {1, 1025})),
          present(tensorOn<float>(allocator, {24, 2, 16, window + 1, 32})),
          past(make_shared<Ort::Value>(tensorOn<float>(allocator, {24, 2, 16, window, 32}))),
          binding(s), bias(window + 1) {
        require(cuda.copy && cuda.rows && cuda.fill, "CUDA runtime unavailable for GPT replay");
        require(!cuda.fill(bert.GetTensorMutableData<float>(), 0, 1024 * sizeof(float)),
                "Cannot initialize GPT replay");
        binding.BindInput("ids", ids);
        binding.BindInput("positions", positions);
        binding.BindInput("bert", bert);
        binding.BindInput("mask", mask);
        binding.BindInput("past", *past);
        binding.BindOutput("logits", logits);
        binding.BindOutput("present", present);
    }
};
#endif

Map gsv_engine::decodeStep(int id, int position, const T &input, int length, bool first) {
#if (defined(__linux__) && !defined(__ANDROID__)) || defined(_WIN64)
    checkpoint();
    ++calls;
    require(input.device && length > 0 && length < window, "Invalid GPT graph state");
    if (!decoder)
        guardMemory(512ULL << 20);
    auto &s = session("gpt-step");
    if (!decoder)
        decoder = make_shared<DecodeGraph>(s);
    auto &d = *decoder;
    auto *kv = d.past->GetTensorMutableData<float>();
    if (first) {
        require(input.shape == L{24, 2, 16, length, 32}, "Invalid GPT prefill shape");
        require(!d.cuda.fill(kv, 0, heads * window * width) &&
                    !d.cuda.rows(kv, window * width, input.device->GetTensorData<float>(),
                                 length * width, length * width, heads, 3),
                "Cannot initialize GPT KV cache");
        fill(d.bias.begin(), d.bias.end(), -10000.f);
        fill(d.bias.begin() + 1, d.bias.begin() + length, 0.f);
        d.bias.back() = 0;
    } else {
        d.bias[length - 1] = 0;
    }
    require(!d.cuda.copy(d.ids.GetTensorMutableData<int32_t>(), &id, sizeof(id), 1) &&
                !d.cuda.copy(d.positions.GetTensorMutableData<int32_t>(), &position,
                             sizeof(position), 1) &&
                !d.cuda.copy(d.mask.GetTensorMutableData<float>(), d.bias.data(),
                             d.bias.size() * sizeof(float), 1),
            "GPT graph input copy failed");
    s.Run(Ort::RunOptions{nullptr}, d.binding);
    Map result;
    result["logits"] = T(F(1025), {1, 1025});
    // The graph appends at the last column. Copy only that column back into
    // the next unmasked slot of each layer/head, preserving all earlier KV.
    require(!d.cuda.copy(result.at("logits").f().data(), d.logits.GetTensorData<float>(),
                         1025 * sizeof(float), 2) &&
                !d.cuda.rows(kv + length * 32, window * width,
                             d.present.GetTensorData<float>() + window * 32, (window + 1) * width,
                             width, heads, 3),
            "GPT graph output copy failed");
    result["present"].device = d.past;
    result["present"].shape = {24, 2, 16, window, 32};
    ++graphSteps;
    return result;
#else
    throw runtime_error("GPT replay requires Linux or Windows x64");
#endif
}
