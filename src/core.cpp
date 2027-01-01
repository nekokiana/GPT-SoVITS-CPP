#include "internal.hpp"
#include <thread>
#include <zlib.h>
static thread_local char errorText[2048]{};
static int failure(const char *msg) noexcept {
    snprintf(errorText, sizeof(errorText), "%s", msg);
    fprintf(stderr, "[gsv] %s\n", errorText);
    fflush(stderr);
    return -1;
}
static const string defaults =
    R"({"modelId":"default","version":"v2ProPlus","backend":"auto","lowMemory":false,"profile":"standard","prompt":"","text":"","promptLang":"all_zh","targetLang":"all_zh","refFree":false,"speed":1,"pause":0.3,"topK":15,"topP":1,"temperature":1,"repetition":1.35,"seed":-1,"freeze":false,"steps":4,"cfg":0,"useG2pw":true,"ditCache":"off","ditFront":-1,"ditThreshold":0.02,"ditWarmup":8,"ditDownsample":4})";
static J options(const char *raw, size_t count, const J &inherit = nullptr) {
    J o = J::parse(defaults), input = J::parse(raw);
    if (inherit.is_object())
        o.update(inherit);
    require(input.is_object(), "options must be a JSON object");
    for (auto &[k, v] : input.items()) {
        // Accept saved v0.3 preview settings with replay disabled.
        if (k == "cudaGraph") {
            require(v.is_boolean() && !v.get<bool>(),
                    "CUDA Graph was removed. Omit cudaGraph and use TensorRT directly.");
            continue;
        }
        require(o.contains(k), "Unknown option: " + k);
        require(o[k].type() == v.type() || (o[k].is_number() && v.is_number()),
                "Invalid type: " + k);
        o[k] = v;
    }
    auto range = [&](string key, double lo, double hi, bool integer = false) {
        double v = o.at(key);
        require(v >= lo && v <= hi && (!integer || floor(v) == v), "Out of range: " + key);
    };
    range("speed", .6, 1.65);
    range("pause", .01, 1);
    range("topK", 1, 100, true);
    range("topP", 0, 1);
    range("temperature", 0, 1);
    range("repetition", 0, 2);
    range("seed", -1, 4294967295., true);
    range("cfg", 0, 2);
    range("ditFront", -1, 21, true);
    range("ditWarmup", 0, 32, true);
    range("ditThreshold", 0, 1e308);
    range("ditDownsample", 1, 1000, true);
    auto choice = [&](string k, J list) {
        require(find(list.begin(), list.end(), o[k]) != list.end(), "Unsupported " + k);
    };
    choice("steps", {4, 8, 16, 32});
    choice("ditCache", {"off", "auto", "f4", "f8", "f16"});
    choice("backend", {"cpu", "auto", "cuda", "tensorrt", "vulkan", "webgpu", "coreml", "xnnpack"});
    choice("version", {"v2ProPlus", "v5turbo"});
    choice("profile", {"standard", "fp16", "fp32"});
    require(o["profile"] == "standard" || o["version"] == "v5turbo",
            "Native DiT profiles require v5turbo");
    require(o["backend"] != "tensorrt" || o["profile"] != "standard",
            "TensorRT requires a native DiT profile");

    for (auto k : {"promptLang", "targetLang"})
        choice(k, {"all_zh", "zh", "en", "all_ja", "ja", "all_yue", "yue", "all_ko", "ko", "auto",
                   "auto_yue"});
    auto present = [&](string k) {
        auto s = o[k].get<string>();
        require(s.size() <= 16384, "Text too long");
        return s.find_first_not_of(" \t\r\n") != string::npos;
    };
    if (!count) {
        present("text");
        present("prompt");
        return o;
    }
    require(present("text"), "Empty text");
    bool prompt = present("prompt");
    if (o["version"] == "v5turbo")
        require(prompt && count == 1 && !o["refFree"].get<bool>(),
                "v5turbo needs one WAV and a prompt");
    if (o["seed"] == -1)
        o["seed"] = random_device{}();
    return o;
}
gsv_engine::gsv_engine(const char *dir) : root(fs::absolute(fs::u8path(dir))) {
    require(fs::is_regular_file(root / "gpt/manifest.json"), "Missing gpt/manifest.json");
    registry.emplace("default", root);
    env.DisableTelemetryEvents();
    opts.SetIntraOpNumThreads(max(1u, min(4u, thread::hardware_concurrency())));
    opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
    opts.DisableCpuMemArena();
}
void gsv_engine::load(string version) {
    paths.clear();
    for (auto name : {string("gpt"), version}) {
        auto dir = root / name;
        ifstream in(dir / "manifest.json");
        require(bool(in), "Missing " + name + " manifest");
        J m = J::parse(in);
        require(m.at("version") == name && m.at("format") == 1, "Incompatible manifest");
        for (auto &[k, item] : m.at("files").items()) {
            string file = item.at("file");
            require(file.find_first_not_of(
                        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") ==
                            string::npos &&
                        file != ".." && !file.empty(),
                    "Invalid resource filename");
            auto p = dir / file;
            require(fs::is_regular_file(p) && fs::file_size(p) == item.at("bytes").get<uint64_t>(),
                    "Missing or truncated " + file);
            paths[k] = p;
        }
        if (name == "gpt") {
            require(m.at("layers") == 24 && m.at("heads") == 16 && m.at("headSize") == 32 &&
                        m.at("textVocabulary") == 732 && m.at("positionOffset") == 4000 &&
                        m.at("eos") == 1024,
                    "Unsupported GPT layout");
        } else {
            require(m.at("sampleRate") == (version == "v5turbo" ? 48000 : 32000),
                    "Bad sample rate");
            if (version == "v5turbo")
                require(m.at("dit").size() == 22, "Expected 22 DiT blocks");
        }
    }
}
J &gsv_engine::dict(string key) {
    if (dicts.count(key))
        return dicts.at(key);
    ifstream in(paths.at(key), ios::binary);
    if (paths.at(key).extension() != ".pack")
        return dicts[key] = J::parse(in);
    return dicts[key] = J::parse(unpack(key));
}
string gsv_engine::unpack(string key) {
    ifstream in(paths.at(key), ios::binary);
    string src((istreambuf_iterator<char>(in)), {}), out;
    z_stream z{};
    z.avail_in = src.size();
    z.next_in = (Bytef *)src.data();
    require(inflateInit2(&z, 31) == Z_OK, "Cannot initialize gzip");
    int rc;
    char buf[32768];
    do {
        z.next_out = (Bytef *)buf;
        z.avail_out = sizeof buf;
        rc = inflate(&z, Z_NO_FLUSH);
        out.append(buf, sizeof buf - z.avail_out);
    } while (rc == Z_OK && out.size() < 128 * 1024 * 1024);
    inflateEnd(&z);
    require(rc == Z_STREAM_END, "Bad dictionary");
    return out;
}
Map gsv_engine::run(const string &key, const map<string, const T *> &inputs,
                    const Ort::Value *present) {
    checkpoint();
    ++calls;
    if (calls.load() % 128 == 0 && !reclaim && key == "gpt")
        guardMemory();
    auto *s = &session(key);
    const bool web = optsJson.at("backend") == "webgpu" || optsJson.at("backend") == "vulkan";
    const bool bind =
        (cudaBinding() || web) &&
        (key == "gpt" || key.rfind("dit-", 0) == 0 || key == "cache-sub" || key == "cache-diff" ||
         (key == "condition" && (web || optsJson.at("profile") != "standard")));
    Ort::IoBinding binding(nullptr);
    if (bind)
        binding = Ort::IoBinding(*s);
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    vector<const char *> names, outputs;
    vector<Ort::Value> args;
    for (auto &[name, t] : inputs) {
        if (t->device) {
            require(bind, "Unexpected GPU tensor in CPU graph");
            binding.BindInput(name.c_str(), *t->device);
            continue;
        }
        names.push_back(name.c_str());
        visit(
            [&](auto &a) {
                using A = typename decay_t<decltype(a)>::value_type;
                require(accumulate(t->shape.begin(), t->shape.end(), int64_t(1),
                                   multiplies<int64_t>()) == int64_t(a.size()),
                        "Invalid shape: " + name);
                args.push_back(Ort::Value::CreateTensor<A>(mem, const_cast<A *>(a.data()), a.size(),
                                                           t->shape.data(), t->shape.size()));
            },
            t->data);
    }
    Ort::AllocatorWithDefaultOptions allocator;
    vector<Ort::AllocatedStringPtr> owned;
    for (size_t i = 0; i < s->GetOutputCount(); i++) {
        owned.push_back(s->GetOutputNameAllocated(i, allocator));
        outputs.push_back(owned.back().get());
    }
    vector<Ort::Value> values;
    if (bind) {
        // Keep the GPT KV cache, DiT hidden states and residuals on device. Only
        // logits, the drift scalar and final velocity are consumed on the host.
        Ort::MemoryInfo gpu(web ? "WebGPU_Buffer" : "Cuda", OrtDeviceAllocator, 0,
                            OrtMemTypeDefault);
        for (size_t i = 0; i < names.size(); ++i)
            binding.BindInput(names[i], args[i]);
        for (const char *output : outputs) {
            const bool host =
                key == "dit-head" || !strcmp(output, "logits") || !strcmp(output, "drift");
            if (present && !strcmp(output, "present"))
                binding.BindOutput(output, *present);
            else
                binding.BindOutput(output, host ? mem : gpu);
        }
        Ort::RunOptions run;
        if (reclaim && !web)
            run.AddConfigEntry("memory.enable_memory_arena_shrinkage", "gpu:0");
        s->Run(run, binding);
        values = binding.GetOutputValues();
    } else {
        values = s->Run(Ort::RunOptions{nullptr}, names.data(), args.data(), args.size(),
                        outputs.data(), outputs.size());
    }
    Map result;
    for (size_t i = 0; i < values.size(); i++) {
        auto meta = values[i].GetTensorTypeAndShapeInfo();
        auto n = meta.GetElementCount();
        auto &t = result[outputs[i]];
        t.shape = meta.GetShape();
        if (values[i].GetTensorMemoryInfo().GetDeviceType() == OrtMemoryInfoDeviceType_GPU) {
            t.device = make_shared<Ort::Value>(std::move(values[i]));
        } else if (meta.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            auto p = values[i].GetTensorData<float>();
            t.data = F(p, p + n);
        } else {
            require(meta.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                    "Unexpected output type");
            auto p = values[i].GetTensorData<int32_t>();
            t.data = I(p, p + n);
        }
    }
    return result;
}
unsigned gsv_abi_version() { return 1; }
const char *gsv_defaults() { return defaults.c_str(); }
const char *gsv_error() { return errorText; }
gsv_engine *gsv_create(const char *dir) {
    try {
        require(OrtGetApiBase()->GetApi(ORT_API_VERSION) != nullptr,
                "ONNX Runtime 1.22 or newer required");
        require(dir && *dir, "Missing model directory");
        return new gsv_engine(dir);
    } catch (const exception &e) {
        failure(e.what());
        return nullptr;
    } catch (...) {
        failure("Initialization failed");
        return nullptr;
    }
}
void gsv_release(gsv_result *r) {
    if (r) {
        delete[] static_cast<const uint8_t *>(r->wav.data);
        *r = {};
    }
}
void gsv_destroy(gsv_engine *e) { delete e; }
namespace {
template <class Fn> int checked(gsv_engine *e, Fn fn) noexcept {
    try {
        require(e, "Missing engine");
        lock_guard<mutex> guard(e->lock);
        e->cancelled = false;
        e->calls = 0;
        e->progress = 0;
        bool touched = false;
        try {
            fn(touched);
            errorText[0] = 0;
            return 0;
        } catch (...) {
            // Validation errors are handled before changing the resident model.
            if (touched) {
                e->reset();
                e->preset.clear();
                {
                    lock_guard<mutex> guard(e->snapshotLock);
                    e->snapshot = nullptr;
                }
                e->publish("empty");
            }
            throw;
        }
    } catch (const exception &ex) {
        return failure(ex.what());
    } catch (...) {
        return failure("Unknown runtime failure");
    }
}
} // namespace
int gsv_register_model(gsv_engine *e, const char *id, const char *path) {
    return checked(e, [&](bool &) {
        require(id && *id && strlen(id) <= 96 && path && *path, "Invalid model registration");
        const auto folder = fs::absolute(fs::u8path(path));
        require(fs::is_regular_file(folder / "gpt/manifest.json"), "Missing gpt/manifest.json");
        require(e->registry.emplace(id, folder).second, "Duplicate model ID");
        e->publish(e->active.is_null() ? "empty" : "ready");
    });
}
static vector<Voice> decode(const gsv_bytes *clips, size_t n) {
    require(n <= 17 && (!n || clips), "Invalid clips");
    vector<Voice> voices;
    size_t total = 0;
    for (size_t i = 0; i < n; i++) {
        require(clips[i].size <= 64 * 1024 * 1024 - total, "Reference clips exceed 64 MiB");
        total += clips[i].size;
        voices.push_back(readWav(clips[i]));
    }
    return voices;
}
int gsv_set_reference(gsv_engine *e, const gsv_bytes *clips, size_t n) {
    return checked(e, [&](bool &) {
        auto voices = decode(clips, n);
        e->preset = std::move(voices);
        e->reference = {};
    });
}
// Missing provider libraries or an exhausted GPU can surface as late as
// the first Run. Manual backend requests always surface the original error.
static bool retryCpu(gsv_engine *e, const exception &error) {
    if (e->cancelled || !e->requested.is_object() || !e->active.is_object() ||
        e->requested.at("backend") != "auto" || e->active.at("backend") != "tensorrt")
        return false;
    if (!dynamic_cast<const Ort::Exception *>(&error) &&
        string(error.what()) != "Insufficient GPU memory")
        return false;
    fprintf(stderr, "[gsv] Automatic TensorRT failed, retrying on CPU: %s\n", error.what());
    return true;
}
int gsv_load(gsv_engine *e, const char *json) {
    return checked(e, [&](bool &touched) {
        require(json, "Missing model options");
        auto settings = options(json, 0);
        require(e->registry.count(settings.at("modelId").get<string>()), "Unknown modelId");
        touched = true;
        try {
            e->select(settings, true);
        } catch (const exception &error) {
            if (!retryCpu(e, error))
                throw;
            e->select(settings, true, true);
        }
        e->loadedDefaults = J::parse(json);
        e->loadedDefaults.erase("cudaGraph");
    });
}
int gsv_unload(gsv_engine *e) {
    return checked(e, [&](bool &touched) {
        touched = true;
        e->reset();
        e->preset.clear();
        e->publish("empty");
    });
}
void gsv_cancel(gsv_engine *e) {
    if (e)
        e->cancelled = true;
}
const char *gsv_status(gsv_engine *e) {
    static thread_local string result;
    try {
        require(e, "Missing engine");
        J info;
        {
            lock_guard<mutex> guard(e->snapshotLock);
            info = e->snapshot;
        }
        if (info.is_null())
            info = {{"state", "empty"}, {"sessions", 0}, {"models", J::array({"default"})}};
        info["calls"] = e->calls.load();
        info["progress"] = e->progress.load();
        info["device"] = resources();
        result = info.dump(-1, ' ', false, J::error_handler_t::replace);
        return result.c_str();
    } catch (const exception &ex) {
        failure(ex.what());
    } catch (...) {
        failure("Status unavailable");
    }
    return nullptr;
}
int gsv_synthesize(gsv_engine *e, const char *json, const gsv_bytes *clips, size_t n,
                   gsv_result *out) {
    if (out)
        *out = {};
    return checked(e, [&](bool &touched) {
        using Clock = chrono::steady_clock;
        auto start = Clock::now();
        require(json && out && (n || (!clips && !e->preset.empty())),
                "Missing reference or invalid arguments");
        // ABI v1 treats each request as independent. Only gsv_load installs defaults.
        auto settings = options(json, n ? n : e->preset.size(), e->loadedDefaults);
        require(e->registry.count(settings.at("modelId").get<string>()), "Unknown modelId");
        auto voices = n ? decode(clips, n) : e->preset;
        touched = true;
        bool reused = false;
        auto run = [&](bool fallback) {
            e->select(settings, false, fallback);
            e->optsJson = settings;
            e->optsJson.update(e->active);
            e->guardMemory();
            e->progress = 4;
            e->publish("running");
            e->hits = e->total = e->eligible = 0;
            e->minDrift = 0;
            return e->infer(voices, reused);
        };
        F audio;
        try {
            audio = run(false);
        } catch (const exception &error) {
            if (!retryCpu(e, error))
                throw;
            voices = n ? decode(clips, n) : e->preset;
            audio = run(true);
        }
        auto &o = e->optsJson;
        e->checkpoint();
        uint32_t rate = o["version"] == "v2ProPlus" ? 32000 : 48000;
        auto data = wave(audio, rate);
        auto p = make_unique<uint8_t[]>(data.size());
        memcpy(p.get(), data.data(), data.size());
        double seconds = chrono::duration<double>(Clock::now() - start).count();
        double length = double(audio.size()) / rate;
        e->metrics = {{"latencyMs", seconds * 1000},
                      {"backend", o["backend"]},
                      {"profile", o["profile"]},
                      {"audioSeconds", length},
                      {"rtf", seconds / length},
                      {"speed", length / seconds},
                      {"steps", o["version"] == "v5turbo" ? o["steps"] : J(nullptr)},
                      {"referenceHit", e->referenceHit},
                      {"cacheHits", e->hits},
                      {"cacheEligible", e->eligible},
                      {"cacheMinDrift", e->eligible ? J(e->minDrift) : J(nullptr)},
                      {"cacheThreshold", o["ditThreshold"]},
                      {"evaluations", e->total},
                      {"seed", o["seed"]}};
        if (o["lowMemory"].get<bool>())
            e->releaseSessions();
        e->progress = 100;
        e->publish("ready");
        *out = {{p.release(), data.size()}, rate,    o["seed"].get<uint32_t>(),
                uint32_t(reused),           e->hits, e->total};
    });
}
