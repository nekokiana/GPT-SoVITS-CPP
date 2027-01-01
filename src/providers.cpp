#include "internal.hpp"
#include <cstdlib>
#ifdef _WIN32
#include <windows.h>
#endif

namespace {
// OrtEnv may be shared by multiple engines. Never load a plugin named by an HTTP client.
void webgpu(gsv_engine &engine, Ort::SessionOptions &config, bool vulkan) {
    static mutex registration;
    lock_guard<mutex> guard(registration);
#ifdef _WIN32
    if (vulkan && !engine.vulkanLoader) {
        // Dawn may fail to resolve the bare loader name on Windows (error 87).
        // Take one reference per engine, even when ORT shares an existing plugin.
        HMODULE loader = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!loader) {
            const DWORD error = GetLastError();
            throw runtime_error("Cannot load vulkan-1.dll from System32 (Windows error " +
                                to_string(error) + "). Check the Vulkan driver.");
        }
        engine.vulkanLoader.reset(loader, [](HMODULE module) { FreeLibrary(module); });
    }
#endif
    auto &env = engine.env;
    auto devices = [&] {
        vector<Ort::ConstEpDevice> result;
        for (auto d : env.GetEpDevices())
            if (string(d.EpName()) == "WebGpuExecutionProvider") {
                result.push_back(d);
                break;
            }
        return result;
    };
    auto available = devices();
    if (available.empty()) {
        const char *path = getenv("GSV_WEBGPU_LIBRARY");
        require(path && fs::u8path(path).is_absolute() && fs::is_regular_file(fs::u8path(path)),
                "Set GSV_WEBGPU_LIBRARY to an absolute path to the ONNX Runtime WebGPU plugin");
        env.RegisterExecutionProviderLibrary("gsv_webgpu", fs::u8path(path).native());
        available = devices();
    }
    require(!available.empty(), "No WebGPU device available");
    unordered_map<string, string> settings;
    if (vulkan)
        settings["dawnBackendType"] = "Vulkan";
    config.AppendExecutionProvider_V2(env, available, settings);
}

void tensorrt(Ort::SessionOptions &config, bool half, const string &hash) {
    const auto &api = Ort::GetApi();
    OrtTensorRTProviderOptionsV2 *raw = nullptr;
    Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&raw));
    unique_ptr<OrtTensorRTProviderOptionsV2, decltype(api.ReleaseTensorRTProviderOptions)> options(
        raw, api.ReleaseTensorRTProviderOptions);
    const char *cache = getenv("GSV_TRT_CACHE");
    if (cache)
        require(fs::u8path(cache).is_absolute() && fs::is_directory(fs::u8path(cache)),
                "GSV_TRT_CACHE must be an existing absolute directory");
    string folder;
    if (cache) {
        auto path = fs::u8path(cache) / hash;
        fs::create_directories(path);
        folder = path.u8string();
        cache = folder.c_str();
    }
    const char *keys[] = {
        "trt_fp16_enable",       "trt_max_workspace_size",  "trt_builder_optimization_level",
        "trt_min_subgraph_size", "trt_engine_cache_enable", "trt_engine_cache_path"};
    const char *values[] = {half ? "1" : "0",  "536870912",       "1", "8",
                            cache ? "1" : "0", cache ? cache : ""};
    Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(raw, keys, values, cache ? 6 : 4));
    config.AppendExecutionProvider_TensorRT_V2(*options);
}
void cuda(Ort::SessionOptions &config, bool decoder) {
    const auto &api = Ort::GetApi();
    OrtCUDAProviderOptionsV2 *raw = nullptr;
    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
    unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)> options(
        raw, api.ReleaseCUDAProviderOptions);
    // Dynamic lengths and dozens of separate graphs make exhaustive cuDNN searches expensive.
    const char *keys[] = {"cudnn_conv_algo_search", "arena_extend_strategy",
                          "do_copy_in_default_stream", "use_tf32", "cudnn_conv_use_max_workspace"};
    // GPT changes KV length on each token. Pool variable-sized temporaries
    // instead of allocating and freeing a new CUDA block for each shape.
    const char *values[] = {"HEURISTIC", decoder ? "kNextPowerOfTwo" : "kSameAsRequested", "1", "1",
                            "0"};
    Ort::ThrowOnError(
        api.UpdateCUDAProviderOptions(raw, keys, values, sizeof(keys) / sizeof(*keys)));
    config.AppendExecutionProvider_CUDA_V2(*options);
}
} // namespace

bool gsv_engine::cudaBinding() const {
    return (optsJson.at("backend") == "cuda" && !getenv("GSV_CUDA_BASELINE")) ||
           optsJson.at("backend") == "tensorrt";
}

Ort::Session &gsv_engine::session(const string &key) {
    auto &s = sessions[key];
    if (!s) {
        checkpoint();
        guardMemory(fs::file_size(paths.at(key)));
        auto config = opts.Clone();
        const string backend = optsJson.at("backend");
        // Keep the language frontend in system RAM on CUDA to leave room for the acoustic model.
        const bool frontend =
            key == "g2pw" || key.rfind("bert-", 0) == 0 || key == "en-g2p" ||
            (optsJson["version"] == "v5turbo" &&
             (key == "hubert" || key == "reference" || key == "prompt" ||
              (optsJson["profile"] == "standard" &&
               (key == "bridge" || key == "encoder" || key == "condition" ||
                (key == "vocoder" && resources().value("gpuTotalMiB", 0) < 10240)))));
        if (backend == "tensorrt" && key.rfind("dit-group-", 0) == 0)
            tensorrt(config, optsJson.at("profile") == "fp16", graphHashes.at(key));
        if (cudaBinding() && !frontend)
            cuda(config, key == "gpt");
        else if (backend == "cuda" && !frontend)
            config.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
        else if (backend == "webgpu" || backend == "vulkan")
            webgpu(*this, config, backend == "vulkan");
        else if (backend == "coreml")
            config.AppendExecutionProvider("CoreML", {});
        else if (backend == "xnnpack")
            config.AppendExecutionProvider("XNNPACK", {});
        s = make_unique<Ort::Session>(env, paths.at(key).c_str(), config);
        ++sessionCreates;
    }
    return *s;
}
