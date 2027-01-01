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
    active = nullptr;
    metrics = nullptr;
    optsJson = nullptr;
    explicitLoad = false;
    referenceHit = false;
}
void gsv_engine::checkpoint() const {
    if (cancelled.load())
        throw runtime_error("Cancelled");
}
void gsv_engine::publish(const char *state) {
    J s = {{"state", state},
           {"model", active},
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
void gsv_engine::select(const J &settings, bool eager) {
    J model;
    for (auto name : {"modelId", "version", "backend", "profile", "cudaGraph", "lowMemory"})
        model[name] = settings.at(name);
    if (model != active) {
        reset();
        root = registry.at(model.at("modelId").get<string>());
        active = model;
        optsJson = model;
        publish("loading");
        load(model["version"]);
        string profile = model["profile"];
        if (profile != "standard") {
            auto folder = root / "v5turbo";
            string base = "native-" + profile;
            ifstream manifest(folder / (base + ".json"));
            require(bool(manifest), "Missing " + base + ".json. Run tools.web_onnx.native first");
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
        publish("loading");
        if (model["lowMemory"].get<bool>()) {
            session("gpt");
            explicitLoad = true;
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
        explicitLoad = true;
        publish("ready");
    }
}
