#include "app.hpp"
#include "catalog.hpp"
#include <array>
#include <chrono>
#include <curl/curl.h>
#include <picosha2.h>
#include <thread>
static bool valid(const fs::path &file, const Json &item) {
    if (!fs::is_regular_file(file) || fs::file_size(file) != item.at("bytes").get<uint64_t>())
        return false;
    ifstream in(file, ios::binary);
    picosha2::hash256_one_by_one hash;
    array<unsigned char, 65536> buf;
    while (in) {
        in.read((char *)buf.data(), buf.size());
        hash.process(buf.begin(), buf.begin() + in.gcount());
    }
    hash.finish();
    return in.eof() && picosha2::get_hash_hex_string(hash) == item.at("sha256");
}
struct Sink {
    ofstream stream;
    uint64_t left;
};
static size_t receive(char *p, size_t size, size_t count, void *data) {
    auto &sink = *static_cast<Sink *>(data);
    auto n = size * count;
    if (n > sink.left)
        return 0;
    sink.left -= n;
    sink.stream.write(p, n);
    return sink.stream ? n : 0;
}
static void fetch(const string &url, const fs::path &dest, const Json &item) {
    unique_ptr<CURL, decltype(&curl_easy_cleanup)> h(curl_easy_init(), curl_easy_cleanup);
    check(bool(h), "Cannot initialize curl");
    auto tmp = dest;
    tmp += ".part";
    check(!fs::is_symlink(tmp), "Refusing symlink");
    Sink sink{ofstream(tmp, ios::binary), item.at("bytes").get<uint64_t>()};
    check(bool(sink.stream), "Cannot open download");
    auto set = [&](CURLoption k, auto v) {
        check(curl_easy_setopt(h.get(), k, v) == CURLE_OK, "Unsupported libcurl option");
    };
    set(CURLOPT_USERAGENT, "GPT-SoVITS-CPP/" GSV_VERSION);
    set(CURLOPT_URL, url.c_str());
    set(CURLOPT_PROTOCOLS_STR, "https");
    set(CURLOPT_REDIR_PROTOCOLS_STR, "https");
    set(CURLOPT_FOLLOWLOCATION, 1L);
    set(CURLOPT_MAXREDIRS, 8L);
    set(CURLOPT_FAILONERROR, 1L);
    set(CURLOPT_CONNECTTIMEOUT, 30L);
    set(CURLOPT_LOW_SPEED_TIME, 90L);
    set(CURLOPT_LOW_SPEED_LIMIT, 512L);
    set(CURLOPT_WRITEFUNCTION, receive);
    set(CURLOPT_WRITEDATA, &sink);
    auto rc = curl_easy_perform(h.get());
    sink.stream.close();
    long status = 0;
    curl_easy_getinfo(h.get(), CURLINFO_RESPONSE_CODE, &status);
    check(rc == CURLE_OK, string(curl_easy_strerror(rc)) + " (HTTP " + to_string(status) + ")");
    check(bool(sink.stream) && valid(tmp, item), "Downloaded file failed SHA-256");
    fs::rename(tmp, dest);
}
static void install(const fs::path &folder, const fs::path &path, const string &name, const Json &m,
                    const string &base, bool verify) {
    for (auto &[key, item] : m.at("files").items()) {
        string file = item.at("file");
        check(!file.empty() && file != ".." &&
                  file.find_first_not_of(
                      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") ==
                      string::npos,
              "Bad asset name");
        auto dest = folder / file;
        if (valid(dest, item)) {
            cout << "OK " << name << "/" << file << endl;
            continue;
        }
        check(!verify, "Missing or corrupt " + file);
        cout << "Downloading " << name << "/" << file << " (" << item.at("bytes") << " bytes)"
             << endl;
        for (int attempt = 0;; attempt++) {
            try {
                fetch(base + name + "/" + file, dest, item);
                break;
            } catch (const exception &ex) {
                if (attempt >= 2)
                    throw;
                cerr << ex.what() << ", retrying " << file << endl;
                this_thread::sleep_for(chrono::seconds(1 << attempt));
            }
        }
    }
    if (!verify && !fs::exists(path)) {
        auto temp = path;
        temp += ".part";
        check(!fs::is_symlink(temp), "Refusing symlink");
        ofstream out(temp, ios::binary);
        out << m.dump(2) << '\n';
        out.close();
        check(bool(out), "Manifest write failed");
        fs::rename(temp, path);
    }
}
#ifdef GSV_GPU_PACKAGE
static constexpr auto defaultNative = "all";
#else
static constexpr auto defaultNative = "none";
#endif
static int execute(const Args &args) {
    string dir = "models", version = "all",
           base = "https://modelscope.cn/models/leletxh/GPT-SoVITS-ONNX/resolve/master/";
    bool verify = false, explicitNative = false;
    string native = defaultNative;
    for (size_t i = 0; i < args.size(); i++) {
        auto k = args[i];
        if (k == "--help") {
            cout << "gsv-download [--models DIR] [--version all|v2ProPlus|v5turbo] [--verify] "
                    "[--base HTTPS_URL] [--native none|fp32|fp16|all]\n"
                 << "Default v5turbo native profiles: " << defaultNative << "\n"
                 << "GPU packages require a separate NVIDIA driver, CUDA 13, cuDNN 9 and "
                    "optionally TensorRT 10. See docs/GPU.md.\n";
            return 0;
        }
        if (k == "--verify") {
            verify = true;
            continue;
        }
        check(++i < args.size(), "Missing argument");
        if (k == "--models")
            dir = args[i];
        else if (k == "--version")
            version = args[i];
        else if (k == "--native") {
            native = args[i];
            explicitNative = true;
        } else if (k == "--base")
            base = args[i];
        else
            throw runtime_error("Unknown option: " + k);
    }
    check(version == "all" || version == "v2ProPlus" || version == "v5turbo",
          "Unsupported version");
    check(native == "all" || native == "none" || native == "fp16" || native == "fp32",
          "Use --native none|fp32|fp16|all");
    check(version != "v2ProPlus" || !explicitNative || native == "none",
          "Native profiles require v5turbo");
    check(base.rfind("https://", 0) == 0, "Use an HTTPS base URL");
    if (base.back() != '/')
        base += "/";
    check(curl_global_init(CURL_GLOBAL_DEFAULT) == CURLE_OK, "Curl initialization failed");
    struct Cleanup {
        ~Cleanup() { curl_global_cleanup(); }
    } cleanup;
#ifdef GSV_GPU_PACKAGE
    cout << "GPU acceleration requires a separate NVIDIA driver, CUDA 13 and cuDNN 9. "
            "TensorRT profiles also require TensorRT 10. See docs/GPU.md."
         << endl;
#endif
    auto packages = Json::parse(catalog);
    for (auto &[name, m] : packages.items()) {
        if (name != "gpt" && version != "all" && name != version)
            continue;
        auto folder = fs::u8path(dir) / name;
        auto path = folder / "manifest.json";
        if (!verify)
            fs::create_directories(folder);
        if (fs::exists(path)) {
            auto local = Json::parse(loadFile(path));
            if (verify) {
                check(local.at("version") == name && local.at("format") == 1, "Bad manifest");
                for (auto &asset : m.at("files").items())
                    check(local.at("files").contains(asset.key()),
                          "Incomplete manifest: " + asset.key());
                m = local;
            } else
                check(local == m,
                      "Different model manifest. Use a separate directory for stock downloads.");
        } else
            check(!verify, "Missing " + name + " manifest");
        install(folder, path, name, m, base, verify);
        if (name != "v5turbo" || native == "none")
            continue;
        auto profiles = Json::parse(nativeCatalog);
        for (auto &[precision, spec] : profiles.items()) {
            if (native != "all" && native != precision)
                continue;
            auto profilePath = folder / ("native-" + precision + ".json");
            if (fs::exists(profilePath)) {
                auto local = Json::parse(loadFile(profilePath));
                if (verify) {
                    check(local.at("format") == 1 && local.at("precision") == precision,
                          "Bad native manifest: " + precision);
                    for (auto &[key, item] : spec.at("files").items())
                        check(local.at("files").at(key).at("file") == item.at("file"),
                              "Bad native graph name: " + key);
                    spec = local;
                } else
                    check(local == spec, "Different native profile. Keep custom models separate.");
            } else
                check(!verify, "Missing native-" + precision + ".json");
            for (int j = 0; j < 22; ++j)
                check(spec.at("source").at(j) ==
                          m.at("files").at("dit-" + to_string(j)).at("sha256"),
                      "Native profile belongs to different weights");
            install(folder, profilePath, name, spec, base, verify);
        }
    }
    return 0;
}
