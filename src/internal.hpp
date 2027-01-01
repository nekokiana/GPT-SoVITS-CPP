#pragma once
#include "gsv.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <mutex>
#include <numeric>
#include <onnxruntime_cxx_api.h>
#include <random>
#include <variant>
#include <vector>
#include <utility>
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
    // CUDA-only intermediate. Its owning session outlives this inference request.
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
struct gsv_engine {
    fs::path root;
    mutex lock;
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "gsv"};
    Ort::SessionOptions opts;
    map<string, unique_ptr<Ort::Session>> sessions;
    map<string, J> dicts;
    string japanese;
    string unpack(string);
    map<string, fs::path> paths;
    J optsJson;
    History history;
    uint32_t hits = 0, total = 0;
    explicit gsv_engine(const char *);
    void load(string version);
    J &dict(string key);
    bool cudaBinding() const;
    Ort::Session &session(const string &key);
    Map run(const string &key, const map<string, const T *> &inputs);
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
