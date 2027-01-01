#pragma once
#include "gsv.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <json.hpp>
#include <memory>
#include <set>
#ifdef _WIN32
#include <windows.h>
#endif
using namespace std;
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Args = vector<string>;
static void check(bool ok, const string &msg) {
    if (!ok)
        throw runtime_error(msg);
}
static int execute(const Args &);
#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
    SetConsoleOutputCP(CP_UTF8);
    Args args;
    for (int i = 1; i < argc; i++)
        args.push_back(fs::path(argv[i]).u8string());
#else
int main(int argc, char **argv) {
#if defined(__linux__) && !defined(__ANDROID__)
    // Bound per-handle workspace for the 22 DiT sessions. Honor explicit tuning.
    setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8", 0);
#endif
    Args args(argv + 1, argv + argc);
#endif
    try {
        return execute(args);
    } catch (const exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
static string loadFile(const fs::path &path) {
    ifstream in(path, ios::binary);
    check(bool(in) && fs::file_size(path) <= 50 * 1024 * 1024,
          "Cannot read or too large: " + path.u8string());
    return string(istreambuf_iterator<char>(in), {});
}
struct Engine {
    unique_ptr<gsv_engine, decltype(&gsv_destroy)> ptr;
    void addModels(const Args &models) {
        for (auto &entry : models) {
            auto sep = entry.find('=');
            check(sep != string::npos, "Expected --model-dir NAME=PATH");
            if (gsv_register_model(ptr.get(), entry.substr(0, sep).c_str(),
                                   entry.substr(sep + 1).c_str()))
                throw runtime_error(gsv_error());
        }
    }
    explicit Engine(const string &dir) : ptr(gsv_create(dir.c_str()), gsv_destroy) {
        check(bool(ptr), gsv_error());
    }
};
struct Output {
    gsv_result data{};
    Output(Engine &e, const Json &options, const Args &files) {
        vector<gsv_bytes> clips;
        for (auto &file : files)
            clips.push_back({file.data(), file.size()});
        if (gsv_synthesize(e.ptr.get(), options.dump().c_str(), clips.data(), clips.size(), &data))
            throw runtime_error(gsv_error());
    }
    Json metrics(const Engine &engine) const {
        const auto *status = gsv_status(engine.ptr.get());
        check(status != nullptr, gsv_error());
        return Json::parse(status).at("last");
    }
    Output(const Output &) = delete;
    Output &operator=(const Output &) = delete;
    ~Output() { gsv_release(&data); }
};
static void assignOption(Json &o, const string &k, const string &v) {
    static const Json defaults = Json::parse(gsv_defaults());
    if (k == "reference" || k == "output" || (defaults.contains(k) && defaults.at(k).is_string()))
        o[k] = v;
    else {
        check(k == "extra" || k == "cudaGraph" || defaults.contains(k), "Unknown field: " + k);
        o[k] = Json::parse(v);
    }
}
