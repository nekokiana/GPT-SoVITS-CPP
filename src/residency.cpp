#include "internal.hpp"
#include <array>
#include <picosha2.h>

void gsv_engine::reset() noexcept {
    releaseSessions();
    paths.clear();
    graphHashes.clear();
    loadedDefaults = nullptr;
    dicts.clear();
    string().swap(japanese);
    reference = {};
    history = {};
    requested = active = nullptr;
    metrics = nullptr;
    optsJson = nullptr;
    progress = 0;
    reclaim = false;
    referenceHit = false;
}
void gsv_engine::checkpoint() const {
    if (cancelled.load())
        throw runtime_error("Cancelled");
}
void gsv_engine::publish(const char *state) {
    J s = {{"state", state},
           {"model", active},
           {"requested", requested},
           {"sessions", sessions.size()},
           {"created", sessionCreates},
           {"last", metrics}};
    lock_guard<mutex> guard(snapshotLock);
    s["models"] = J::array();
    for (const auto &entry : registry)
        s["models"].push_back(entry.first);
    snapshot.swap(s);
}
int gsv_engine::groupEnd(int start, int stop) const {
    if (!paths.count("dit-group-" + to_string(start)))
        return start + 1;
    int end = start == 0 ? 4 : start == 4 ? 8 : start == 8 ? 16 : 22;
    return end <= stop ? end : start + 1;
}
static string digest(const fs::path &file) {
    ifstream in(file, ios::binary);
    picosha2::hash256_one_by_one hash;
    array<unsigned char, 65536> buf;
    while (in) {
        in.read((char *)buf.data(), buf.size());
        hash.process(buf.begin(), buf.begin() + in.gcount());
    }
    require(in.eof(), "Cannot read native graph");
    hash.finish();
    return picosha2::get_hash_hex_string(hash);
}
void gsv_engine::select(const J &settings, bool eager, bool fallback) {
    J intent;
    for (auto name : {"modelId", "version", "backend", "profile", "lowMemory"})
        intent[name] = settings.at(name);
    // Decide once per load. The resident model's own allocations must not
    // cause a switch to CPU on its next request.
    if (intent != requested || fallback) {
        auto saved = fallback ? loadedDefaults : J(nullptr);
        reset();
        loadedDefaults = std::move(saved);
        root = registry.at(intent.at("modelId").get<string>());
        requested = intent;
        J model = intent;
        if (intent["backend"] == "auto") {
            model["backend"] = "cpu";
            if (!fallback && intent["version"] == "v5turbo" && autoTensorRT()) {
                const string profile = intent["profile"] == "fp16" ? "fp16" : "fp32";
                if (fs::is_regular_file(root / "v5turbo" / ("native-" + profile + ".json"))) {
                    model["backend"] = "tensorrt";
                    model["profile"] = profile;
                }
            }
        }
        active = model;
        optsJson = model;
        publish("loading");
        load(model["version"]);
        string profile = model["profile"];
        if (profile != "standard") {
            auto folder = root / "v5turbo";
            string base = "native-" + profile;
            ifstream manifest(folder / (base + ".json"));
            require(bool(manifest), "Missing " + base +
                                        ".json. For stock models run gsv-download "
                                        "--models <model-dir> --version v5turbo --native " +
                                        profile +
                                        ". For custom weights run tools.web_onnx.native.");
            J spec = J::parse(manifest);
            J source = J::parse(ifstream(folder / "manifest.json"));
            require(spec.at("format") == 1 && spec.at("precision") == profile,
                    "Invalid native profile");
            for (int i = 0; i < 22; i++)
                require(spec.at("source").at(i) ==
                            source.at("files").at("dit-" + to_string(i)).at("sha256"),
                        "Native profile belongs to different weights");
            for (int i : {0, 4, 8, 16}) {
                checkpoint();
                auto key = "dit-group-" + to_string(i);
                auto path = folder / (base + "-" + to_string(i) + ".onnx");
                auto &item = spec.at("files").at(key);
                require(item.at("file") == path.filename().string() &&
                            fs::file_size(path) == item.at("bytes") &&
                            digest(path) == item.at("sha256"),
                        "Native graph verification failed");
                paths[key] = path;
                graphHashes[key] = item.at("sha256").get<string>();
            }
        }
    }
    if (eager) {
        const auto &model = active;
        publish("loading");
        if (model["lowMemory"].get<bool>()) {
            session("gpt");
            publish("ready");
            return;
        }
        for (auto k : {"gpt", "encoder", "reference", "prompt", "hubert"})
            session(k);
        if (model["version"] == "v2ProPlus") {
            session("speaker");
            session("decoder");
        } else {
            for (auto k : {"bridge", "condition", "dit-trunk", "dit-head", "vocoder"})
                session(k);
            for (int k = 0; k < 22;) {
                int next = groupEnd(k, 22);
                session((next == k + 1 ? "dit-" : "dit-group-") + to_string(k));
                k = next;
            }
        }
        publish("ready");
    }
}
