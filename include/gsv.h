#pragma once
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32) && !defined(GSV_STATIC)
#ifdef GSV_BUILD
#define GSV_API __declspec(dllexport)
#else
#define GSV_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define GSV_API __attribute__((visibility("default")))
#else
#define GSV_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct gsv_engine gsv_engine;
typedef struct {
    const void *data;
    size_t size;
} gsv_bytes;
typedef struct {
    gsv_bytes wav;
    uint32_t rate, seed, reused, hits, evaluations;
} gsv_result;
GSV_API unsigned gsv_abi_version(void);
// UTF-8 directory. Returns NULL on failure. Last error is thread-local.
GSV_API gsv_engine *gsv_create(const char *models);
GSV_API const char *gsv_error(void);
GSV_API const char *gsv_defaults(void);
// Explicitly load one configuration. A subsequent synthesis inherits its model fields.
// Loading an identical configuration is idempotent. Unload before replacing files.
GSV_API int gsv_load(gsv_engine *, const char *json);
GSV_API int gsv_unload(gsv_engine *);
// Thread-local UTF-8 JSON, valid until the next status call on this thread.
GSV_API const char *gsv_status(gsv_engine *);
// Cooperative cancellation at the next graph boundary. Never destroys the handle.
GSV_API void gsv_cancel(gsv_engine *);
// clips[0] is the reference WAV. Additional WAVs provide v2ProPlus timbre.
// Calls on one engine serialize. All inputs are borrowed for this call only.
// Return 0 on success. Release every successful result before reuse.
GSV_API int gsv_synthesize(gsv_engine *, const char *json, const gsv_bytes *clips, size_t count,
                           gsv_result *out);
GSV_API void gsv_release(gsv_result *result);
// Do not destroy an engine while calls are active.
GSV_API void gsv_destroy(gsv_engine *);
#ifdef __cplusplus
}
#endif
