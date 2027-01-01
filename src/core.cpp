#include "internal.hpp"
#include <thread>
#include <zlib.h>
static thread_local string errorText;
static const string defaults =
    R"({"version":"v2ProPlus","backend":"auto","prompt":"","text":"","promptLang":"all_zh","targetLang":"all_zh","refFree":false,"speed":1,"pause":0.3,"topK":15,"topP":1,"temperature":1,"repetition":1.35,"seed":-1,"freeze":false,"steps":4,"cfg":0,"useG2pw":true,"ditCache":"off","ditFront":-1,"ditThreshold":0.02,"ditWarmup":8,"ditDownsample":4})";
static J options(const char *raw, size_t count) {
    J o = J::parse(defaults), input = J::parse(raw);
    require(input.is_object(), "options must be a JSON object");
    for (auto &[k, v] : input.items()) {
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
    choice("backend", {"cpu", "auto", "cuda", "vulkan", "webgpu", "coreml", "xnnpack"});
    choice("version", {"v2ProPlus", "v5turbo"});
    for (auto k : {"promptLang", "targetLang"})
        choice(k, {"all_zh", "zh", "en", "all_ja", "ja", "all_yue", "yue", "all_ko", "ko", "auto",
                   "auto_yue"});
    auto present = [&](string k) {
        auto s = o[k].get<string>();
        require(s.size() <= 16384, "Text too long");
        return s.find_first_not_of(" \t\r\n") != string::npos;
    };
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
Map gsv_engine::run(const string &key, const map<string, const T *> &inputs) {
    auto *s = &session(key);
    const bool bind = cudaBinding() && (key == "gpt" || key.rfind("dit-", 0) == 0 ||
                                       key == "cache-sub" || key == "cache-diff");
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
        Ort::MemoryInfo gpu("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
        for (size_t i = 0; i < names.size(); ++i)
            binding.BindInput(names[i], args[i]);
        for (const char *output : outputs) {
            const bool host = key == "dit-head" || !strcmp(output, "logits") || !strcmp(output, "drift");
            binding.BindOutput(output, host ? mem : gpu);
        }
        s->Run(Ort::RunOptions{nullptr}, binding);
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
const char *gsv_error() { return errorText.c_str(); }
gsv_engine *gsv_create(const char *dir) {
    try {
        require(OrtGetApiBase()->GetApi(ORT_API_VERSION) != nullptr,
                "ONNX Runtime 1.22 or newer required");
        require(dir && *dir, "Missing model directory");
        return new gsv_engine(dir);
    } catch (const exception &e) {
        errorText = e.what();
        return nullptr;
    } catch (...) {
        errorText = "Initialization failed";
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
int gsv_synthesize(gsv_engine *e, const char *json, const gsv_bytes *clips, size_t n,
                   gsv_result *out) {
    if (out)
        *out = {};
    try {
        require(e && json && clips && out && n >= 1 && n <= 17, "Invalid arguments");
        lock_guard<mutex> guard(e->lock);
        auto &o = e->optsJson;
        o = options(json, n);
        vector<Voice> voices;
        for (size_t i = 0; i < n; i++)
            voices.push_back(readWav(clips[i]));
        e->load(o["version"]);
        bool reused = false;
        e->hits = e->total = 0;
        F audio;
        try {
            audio = e->infer(voices, reused);
        } catch (...) {
            e->sessions.clear();
            throw;
        }
        e->sessions.clear();
        uint32_t rate = o["version"] == "v2ProPlus" ? 32000 : 48000;
        auto data = wave(audio, rate);
        auto p = new uint8_t[data.size()];
        memcpy(p, data.data(), data.size());
        *out = {{p, data.size()}, rate,    o["seed"].get<uint32_t>(),
                uint32_t(reused), e->hits, e->total};
        return 0;
    } catch (const exception &ex) {
        errorText = ex.what();
        return -1;
    } catch (...) {
        errorText = "Synthesis failed";
        return -1;
    }
}
