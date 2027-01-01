#include "gsv.h"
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
void fail(JNIEnv *env, const char *message) {
    if (env->ExceptionCheck())
        return;
    // ThrowNew expects modified UTF-8. Keep diagnostic bytes ASCII-safe.
    std::string safe(message);
    for (auto &c : safe)
        if (static_cast<unsigned char>(c) > 127)
            c = '?';
    auto type = env->FindClass("java/lang/IllegalArgumentException");
    if (type)
        env->ThrowNew(type, safe.c_str());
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
        int n = wavs ? env->GetArrayLength(wavs) : 0;
        if (n < 1 || n > 17)
            throw std::invalid_argument("Expected 1-17 WAVs");
        std::vector<std::string> storage(n);
        std::vector<gsv_bytes> input;
        for (int i = 0; i < n; i++) {
            auto b = static_cast<jbyteArray>(env->GetObjectArrayElement(wavs, i));
            storage[i] = read(env, b, 50 * 1024 * 1024);
            env->DeleteLocalRef(b);
            input.push_back({storage[i].data(), storage[i].size()});
        }
        gsv_result out{};
        if (gsv_synthesize(reinterpret_cast<gsv_engine *>(handle),
                           read(env, options, 65536).c_str(), input.data(), n, &out)) {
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
