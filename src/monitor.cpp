#include "auto_backend.hpp"
#include "internal.hpp"
#include <cstdlib>
#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <windows.h>

// psapi.h requires the Windows SDK types above.
#include <psapi.h>
#endif

namespace {
constexpr uint64_t MiB = 1024 * 1024;
uint64_t limit(const char *key, uint64_t fallback) {
    const char *raw = getenv(key);
    if (!raw || !*raw)
        return fallback;
    size_t pos = 0;
    auto value = stoull(raw, &pos);
    require(pos == strlen(raw) && value <= 1024 * 1024, "Invalid memory limit");
    return value;
}
#if (defined(__linux__) && !defined(__ANDROID__)) || defined(_WIN64)
struct Nvml {
#ifdef _WIN64
    HMODULE lib = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    void *lib = dlopen("libnvidia-ml.so.1", RTLD_LOCAL | RTLD_LAZY);
#endif
    void *device = nullptr;
    bool started = false;
    struct Memory {
        unsigned long long total, free, used;
    };
    // nvmlMemory_v2_t distinguishes driver reservations from allocations.
    struct MemoryV2 {
        unsigned version;
        unsigned long long total, reserved, free, used;
    };
    template <class F> F symbol(const char *name) {
#ifdef _WIN64
        return lib ? reinterpret_cast<F>(GetProcAddress(lib, name)) : nullptr;
#else
        return lib ? reinterpret_cast<F>(dlsym(lib, name)) : nullptr;
#endif
    }
    Nvml() {
        auto init = symbol<int (*)()>("nvmlInit_v2");
        auto get = symbol<int (*)(unsigned, void **)>("nvmlDeviceGetHandleByIndex_v2");
        if (init && get && init() == 0) {
            started = true;
            if (get(0, &device))
                device = nullptr;
        }
    }
    ~Nvml() {
        auto shutdown = symbol<int (*)()>("nvmlShutdown");
        if (started && shutdown)
            shutdown();
        if (lib) {
#ifdef _WIN64
            FreeLibrary(lib);
#else
            dlclose(lib);
#endif
        }
    }
    void query(J &j) {
        if (!device)
            return;
        char gpu[128]{};
        auto name = symbol<int (*)(void *, char *, unsigned)>("nvmlDeviceGetName");
        auto mem = symbol<int (*)(void *, Memory *)>("nvmlDeviceGetMemoryInfo");
        auto memV2 = symbol<int (*)(void *, MemoryV2 *)>("nvmlDeviceGetMemoryInfo_v2");
        MemoryV2 current{};
        current.version = sizeof(MemoryV2) | (2u << 24);
        Memory m{};
        if (name && !name(device, gpu, sizeof(gpu)))
            j["gpu"] = gpu;
        if (memV2 && !memV2(device, &current)) {
            j["gpuReservedMiB"] = current.reserved / MiB;
            m = {current.total, current.free, current.used};
        } else if (!mem || mem(device, &m)) {
            return;
        }
        if (m.total) {
            j["gpuUsedMiB"] = m.used / MiB;
            j["gpuTotalMiB"] = m.total / MiB;
            j["gpuFreeMiB"] = m.free / MiB;
        }
    }
};
#endif
} // namespace
J resources() {
    J j = {{"threads", thread::hardware_concurrency()},
           {"ort", OrtGetApiBase()->GetVersionString()}};
#if (defined(__linux__) && !defined(__ANDROID__)) || defined(_WIN64)
    static Nvml nv;
    nv.query(j);
#endif
#if defined(_WIN32)
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        j["freeMiB"] = mem.ullAvailPhys / MiB;
        j["totalMiB"] = mem.ullTotalPhys / MiB;
    }
    PROCESS_MEMORY_COUNTERS proc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &proc, sizeof(proc)))
        j["rssMiB"] = proc.WorkingSetSize / MiB;
    if (const char *cpu = getenv("PROCESSOR_IDENTIFIER"))
        j["cpu"] = cpu;
#elif defined(__linux__) && !defined(__ANDROID__)
    string line;
    ifstream cpu("/proc/cpuinfo");
    while (getline(cpu, line))
        if (line.rfind("model name", 0) == 0) {
            j["cpu"] = line.substr(line.find(':') + 2);
            break;
        }
    ifstream mem("/proc/meminfo");
    while (getline(mem, line)) {
        if (line.rfind("MemAvailable:", 0) == 0)
            j["freeMiB"] = stoull(line.substr(13)) / 1024;
        if (line.rfind("MemTotal:", 0) == 0)
            j["totalMiB"] = stoull(line.substr(9)) / 1024;
    }
    uint64_t pages, rss;
    if (ifstream("/proc/self/statm") >> pages >> rss)
        j["rssMiB"] = rss * sysconf(_SC_PAGESIZE) / MiB;
    uint64_t cap, used;
    if ((ifstream("/sys/fs/cgroup/memory.max") >> cap) &&
        (ifstream("/sys/fs/cgroup/memory.current") >> used))
        j["freeMiB"] =
            min<uint64_t>(j.value("freeMiB", UINT64_MAX), (cap > used ? cap - used : 0) / MiB);
#endif
    return j;
}
bool autoTensorRT() {
#if (defined(__linux__) && !defined(__ANDROID__)) || defined(_WIN64)
    const char *visible = getenv("CUDA_VISIBLE_DEVICES");
    if (visible && string(visible) != "0")
        return false; // NVML index zero may no longer match CUDA device zero.
    auto info = resources();
    if (!gsv::supportsAutoTensorRT(info.value("gpu", string()), info.value("gpuFreeMiB", 0ULL),
                                   limit("GSV_VRAM_RESERVE_MIB", 384)))
        return false;
    auto providers = Ort::GetAvailableProviders();
    return find(providers.begin(), providers.end(), "TensorrtExecutionProvider") !=
               providers.end() &&
           find(providers.begin(), providers.end(), "CUDAExecutionProvider") != providers.end();
#else
    return false;
#endif
}
void gsv_engine::guardMemory(uint64_t bytes) const {
    auto r = resources();
    auto need = bytes / MiB;
    auto cap = limit("GSV_MAX_RSS_MIB", 0);
    require(!cap || r.value("rssMiB", 0ULL) + need < cap, "RSS budget reached");
    require(r.value("freeMiB", UINT64_MAX) > limit("GSV_RAM_RESERVE_MIB", 512) + need,
            "Insufficient available memory");
    const char *visible = getenv("CUDA_VISIBLE_DEVICES");
    if (cudaBinding() && (!visible || string(visible) == "0"))
        require(r.value("gpuFreeMiB", UINT64_MAX) > limit("GSV_VRAM_RESERVE_MIB", 384) + need,
                "Insufficient GPU memory");
}
