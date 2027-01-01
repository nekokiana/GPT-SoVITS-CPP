#pragma once
#include "gsv.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <memory>
#include <mutex>
#include <numeric>
#include <onnxruntime_cxx_api.h>
#include <random>
#include <thread>
#include <utility>
#include <variant>
#include <vector>
using namespace std;
namespace fs = std::filesystem;
using J = nlohmann::json;
using F = vector<float>;
using I = vector<int32_t>;
using L = vector<int64_t>;
inline void require(bool b, string msg) {
    if (!b)
        throw runtime_error(msg);
}
struct T {
    variant<F, I, L> data;
    L shape;
    // GPU intermediate. Its owning session outlives this inference request.
    shared_ptr<Ort::Value> device;
    T() = default;
    template <typename A> T(vector<A> x, L dims) : data(std::move(x)), shape(std::move(dims)) {}
    F &f() { return get<F>(data); }
    I &i() { return get<I>(data); }
};
using Map = map<string, T>;
struct Voice {
    F low, high;
};
Voice readWav(gsv_bytes);
vector<uint8_t> wave(const F &, int);
F spectrum(const F &, int, int, int);
F speaker(const F &, const F &);
F mel(const F &, const F &);
struct Features {
    I phones;
    F bert;
};
struct History {
    string key;
    vector<I> phones, codes;
};
J resources();
struct Reference {
    vector<Voice> clips;
    string key;
    Features transcript;
    I codes;
    F style, features, conditioning;
};
struct DecodeGraph;
struct gsv_engine {
    fs::path root;
    map<string, fs::path> registry;
    vector<Voice> preset;
    J loadedDefaults;
    map<string, string> graphHashes;
    mutex lock;
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "gsv"};
    Ort::SessionOptions opts;
    map<string, unique_ptr<Ort::Session>> sessions;
    shared_ptr<DecodeGraph> decoder;
    static constexpr int graphWindow = 640;
    Map decodeStep(int id, int position, const T &past, int length, bool first);
    void releaseSessions() noexcept {
        decoder.reset();
        sessions.clear();
    }
    map<string, J> dicts;
    string japanese;
    string unpack(string);
    map<string, fs::path> paths;
    J optsJson;
    History history;
    Reference reference;
    J active, metrics;
    mutex snapshotLock;
    J snapshot;
    atomic<bool> cancelled{false};
    atomic<unsigned> calls{0}, progress{0};
    bool referenceHit = false, reclaim = false;
    size_t sessionCreates = 0;
    void guardMemory(uint64_t bytes = 0) const;
    void reset() noexcept;
    void select(const J &settings, bool eager);
    void publish(const char *state);
    void checkpoint() const;
    int groupEnd(int start, int stop) const;

    uint32_t hits = 0, total = 0, eligible = 0, graphSteps = 0;
    float minDrift = 0;
    explicit gsv_engine(const char *);
    void load(string version);
    J &dict(string key);
    bool cudaBinding() const;
    Ort::Session &session(const string &key);
    Map run(const string &key, const map<string, const T *> &inputs,
            const Ort::Value *present = nullptr);
    Features process(string text, string lang);
    F infer(vector<Voice> &, bool &);
};
inline T tensor(F x, int64_t channels) {
    auto n = int64_t(x.size()) / channels;
    return T(std::move(x), {1, channels, n});
}
inline T ints(I x) {
    int64_t n = x.size();
    return T(std::move(x), {1, n});
}
inline T vec(I x) {
    int64_t n = x.size();
    return T(std::move(x), {n});
}
