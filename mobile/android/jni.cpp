#include "gsv.h"
#include <cstring>
#include <jni.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::string read(JNIEnv *env, jbyteArray bytes, int limit) {
    if (!bytes || env->GetArrayLength(bytes) > limit)
        throw std::invalid_argument("Invalid buffer length");
    std::string result(env->GetArrayLength(bytes), 0);
    env->GetByteArrayRegion(bytes, 0, result.size(), reinterpret_cast<jbyte *>(result.data()));
    if (env->ExceptionCheck())
        throw std::runtime_error("Copy failed");
    return result;
}
struct Clips {
    std::vector<std::string> storage;
    std::vector<gsv_bytes> input;
    Clips(JNIEnv *env, jobjectArray wavs) {
        int n = wavs ? env->GetArrayLength(wavs) : 0;
        if (n > 17)
            throw std::invalid_argument("Expected up to 17 WAVs");
        storage.resize(n);
        int remaining = 64 * 1024 * 1024;
        for (int i = 0; i < n; i++) {
            auto b = static_cast<jbyteArray>(env->GetObjectArrayElement(wavs, i));
            storage[i] = read(env, b, remaining);
            remaining -= static_cast<int>(storage[i].size());
            env->DeleteLocalRef(b);
            input.push_back({storage[i].data(), storage[i].size()});
        }
    }
    const gsv_bytes *data() const { return input.empty() ? nullptr : input.data(); }
};
void fail(JNIEnv *env, const char *message) {
    if (env->ExceptionCheck())
        return;
    // ThrowNew expects modified UTF-8. Keep diagnostic bytes ASCII-safe.
    char safe[2048]{};
    std::strncpy(safe, message, sizeof(safe) - 1);
    for (auto &c : safe)
        if (static_cast<unsigned char>(c) > 127)
            c = '?';
    auto type = env->FindClass("java/lang/IllegalArgumentException");
    if (type)
        if (type)
            env->ThrowNew(type, safe);
}
} // namespace
extern "C" JNIEXPORT jlong JNICALL Java_io_github_nekokiana_gsv_Gsv_open(JNIEnv *env, jclass,
                                                                         jbyteArray path) {
    try {
        auto engine = gsv_create(read(env, path, 65536).c_str());
        if (!engine)
            fail(env, gsv_error());
        return reinterpret_cast<jlong>(engine);
    } catch (const std::exception &ex) {
        fail(env, ex.what());
        return 0;
    }
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_io_github_nekokiana_gsv_Gsv_run(JNIEnv *env, jclass,
                                                                             jlong handle,
                                                                             jbyteArray options,
                                                                             jobjectArray wavs) {
    try {
        Clips clips(env, wavs);
        gsv_result out{};
        if (gsv_synthesize(reinterpret_cast<gsv_engine *>(handle),
                           read(env, options, 65536).c_str(), clips.data(), clips.input.size(),
                           &out)) {
            fail(env, gsv_error());
            return nullptr;
        }
        auto result = env->NewByteArray(out.wav.size);
        if (result)
            env->SetByteArrayRegion(result, 0, out.wav.size,
                                    static_cast<const jbyte *>(out.wav.data));
        gsv_release(&out);
        return result;
    } catch (const std::exception &ex) {
        fail(env, ex.what());
        return nullptr;
    }
}
extern "C" JNIEXPORT void JNICALL Java_io_github_nekokiana_gsv_Gsv_destroy(JNIEnv *, jclass,
                                                                           jlong handle) {
    gsv_destroy(reinterpret_cast<gsv_engine *>(handle));
}

extern "C" JNIEXPORT void JNICALL Java_io_github_nekokiana_gsv_Gsv_register(JNIEnv *env, jclass,
                                                                            jlong handle,
                                                                            jbyteArray id,
                                                                            jbyteArray dir) {
    try {
        auto name = read(env, id, 96), path = read(env, dir, 65536);
        if (gsv_register_model(reinterpret_cast<gsv_engine *>(handle), name.c_str(), path.c_str()))
            fail(env, gsv_error());
    } catch (const std::exception &ex) {
        fail(env, ex.what());
    }
}
extern "C" JNIEXPORT void JNICALL Java_io_github_nekokiana_gsv_Gsv_loadModel(JNIEnv *env, jclass,
                                                                             jlong handle,
                                                                             jbyteArray opts) {
    try {
        if (gsv_load(reinterpret_cast<gsv_engine *>(handle), read(env, opts, 65536).c_str()))
            fail(env, gsv_error());
    } catch (const std::exception &ex) {
        fail(env, ex.what());
    }
}
extern "C" JNIEXPORT void JNICALL Java_io_github_nekokiana_gsv_Gsv_unloadModel(JNIEnv *env, jclass,
                                                                               jlong handle) {
    if (gsv_unload(reinterpret_cast<gsv_engine *>(handle)))
        fail(env, gsv_error());
}
extern "C" JNIEXPORT void JNICALL Java_io_github_nekokiana_gsv_Gsv_store(JNIEnv *env, jclass,
                                                                         jlong handle,
                                                                         jobjectArray wavs) {
    try {
        Clips clips(env, wavs);
        if (gsv_set_reference(reinterpret_cast<gsv_engine *>(handle), clips.data(),
                              clips.input.size()))
            fail(env, gsv_error());
    } catch (const std::exception &ex) {
        fail(env, ex.what());
    }
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_io_github_nekokiana_gsv_Gsv_snapshot(JNIEnv *env,
                                                                                  jclass,
                                                                                  jlong handle) {
    auto s = gsv_status(reinterpret_cast<gsv_engine *>(handle));
    if (!s) {
        fail(env, gsv_error());
        return nullptr;
    }
    auto size = static_cast<jsize>(std::strlen(s));
    auto bytes = env->NewByteArray(size);
    if (bytes)
        env->SetByteArrayRegion(bytes, 0, size, reinterpret_cast<const jbyte *>(s));
    return bytes;
}
