#include "internal.hpp"
#include <cstdlib>

namespace {
// OrtEnv may be shared by multiple engines. Never load a plugin named by an HTTP client.
void webgpu(Ort::Env &env, Ort::SessionOptions &config, bool vulkan) {
    static mutex registration;
    lock_guard<mutex> guard(registration);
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

void cuda(Ort::SessionOptions &config) {
    const auto &api = Ort::GetApi();
    OrtCUDAProviderOptionsV2 *raw = nullptr;
    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
    unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)> options(
        raw, api.ReleaseCUDAProviderOptions);
    // Dynamic lengths and dozens of separate graphs make exhaustive cuDNN searches expensive.
    const char *keys[] = {"cudnn_conv_algo_search", "arena_extend_strategy",
                          "do_copy_in_default_stream", "use_tf32"};
    const char *values[] = {"HEURISTIC", "kSameAsRequested", "1", "1"};
    Ort::ThrowOnError(api.UpdateCUDAProviderOptions(raw, keys, values, 4));
    config.AppendExecutionProvider_CUDA_V2(*options);
}
} // namespace

bool gsv_engine::cudaBinding() const {
    return optsJson.at("backend") == "cuda" && !getenv("GSV_CUDA_BASELINE");
}

Ort::Session &gsv_engine::session(const string &key) {
    auto &s = sessions[key];
    if (!s) {
        auto config = opts.Clone();
        const string backend = optsJson.at("backend");
        if (cudaBinding())
            cuda(config);
        else if (backend == "cuda")
            config.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
        else if (backend == "webgpu" || backend == "vulkan")
            webgpu(env, config, backend == "vulkan");
        else if (backend == "coreml")
            config.AppendExecutionProvider("CoreML", {});
        else if (backend == "xnnpack")
            config.AppendExecutionProvider("XNNPACK", {});
        s = make_unique<Ort::Session>(env, paths.at(key).c_str(), config);
    }
    return *s;
}
