#ifndef MEGUVIZ_CORE_H
#define MEGUVIZ_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(MEGUVIZ_STATIC)
  #define MVZ_API
#elif defined(_WIN32)
  #if defined(MEGUVIZ_BUILDING_DLL)
    #define MVZ_API __declspec(dllexport)
  #else
    #define MVZ_API __declspec(dllimport)
  #endif
#else
  #define MVZ_API __attribute__((visibility("default")))
#endif

typedef struct MvzEngine MvzEngine;

typedef struct MvzR0Result {
    float prob_ai_r0;
    float prob_promo_r0;
    float logit_ai_r0;
    float logit_promo_r0;
    float p_defer_ai_r0;
    float p_defer_pr_r0;
    float support_pairs;
    float spoof_flag;
    int32_t clean_chars;
} MvzR0Result;

typedef struct MvzPrediction {
    float prob_ai;
    float prob_promo;
    float logit_ai;
    float logit_promo;
    int32_t exit_rung_ai;   /* 0=R0, 2=T2/T2.5, 3=T3, 4=T4, 5=DynaSeam LongDoc */
    int32_t exit_rung_pr;   /* Decoupled independent Promo exit rung */
    int32_t clean_chars;
    float spoof_flag;
} MvzPrediction;

/* Library version string ("1.5.0-heavenloop"). */
MVZ_API const char* mvz_version(void);

/*
 * Create a MeguvizCAC v1.5.0 decoupled cascade engine from a release directory containing:
 *   - manifest.json
 *   - bili_picky_bpe_12k.json
 *   - charlm_v150.bin (optional; loaded if present)
 *   - v150_r0_apexchar_fp32.onnx
 *   - v150_t2_heaven_fp32.onnx, v150_t3_heaven_fp32.onnx, v150_t4_heaven_fp32.onnx, v150_dynaseam_fp32.onnx
 *
 * ort_lib_path_utf8: path to onnxruntime.dll / libonnxruntime.so / libonnxruntime.dylib
 *                    (pass NULL or "" to search standard system library paths).
 * Returns 0 on success, non-zero on error.
 */
MVZ_API int mvz_engine_create(
    const char* release_dir_utf8,
    const char* ort_lib_path_utf8,
    int32_t intra_op_threads,
    MvzEngine** out_engine,
    char* err_buf,
    size_t err_buf_len
);

/* Destroy an engine and release all ONNX Runtime sessions and memory. */
MVZ_API void mvz_engine_destroy(MvzEngine* engine);

/* Ultra-fast R0-only ApexCharNano inference (sub-millisecond CPU latency). */
MVZ_API int mvz_engine_predict_r0(
    MvzEngine* engine,
    const char* text_utf8,
    MvzR0Result* out_result
);

/*
 * Full Zero-PII Pre-Canonicalized, Dual-Axis Decoupled 5-Stage Cascade inference:
 *   force_full:  0 = production cascade (R0 early exit enabled per manifest policy), 1 = always run deep
 *   force_depth: 0 = adaptive T2/T2.5 -> T3 -> T4 per manifest policy, 2/3/4 = force exact loop depth
 */
MVZ_API int mvz_engine_predict_full(
    MvzEngine* engine,
    const char* text_utf8,
    int32_t force_full,
    int32_t force_depth,
    MvzPrediction* out_pred
);

/* Return last error message recorded on this engine handle (never NULL). */
MVZ_API const char* mvz_engine_last_error(const MvzEngine* engine);

#ifdef __cplusplus
}
#endif

#endif /* MEGUVIZ_CORE_H */
