# `libmeguviz_core` — Cross-Platform C++20 Inference Library for MeguvizCAC v1.5.0

Zero-dependency C++20 native inference library (with a stable Pure-C ABI for Android JNI, iOS Swift/Obj-C, Windows C#/WinRT, Rust FFI, and Linux services) implementing the full **MeguvizCAC v1.5.0-HeavenLoop** Zero-PII decoupled dual-axis cascade (`R0 -> T2 -> T2.5 -> T3 -> T4 -> DynaSeam`).

## Architecture & Modules

| Module | File(s) | Responsibility |
| --- | --- | --- |
| **Pure-C ABI & Cascade Engine** | `include/meguviz/meguviz_core.h`, `src/meguviz_core.cpp` | Stable FFI boundary (`mvz_engine_create`, `mvz_engine_predict_r0`, `mvz_engine_predict_full`, `mvz_engine_destroy`). Pre-canonicalizes BEFORE length routing (`C1 === 0.0`) and latches AI/Promo R0 exits independently (`F6 === 0.0`). |
| **MGVZ9 / MGVZ8 Weight Unpacker** | `include/meguviz/mgvz9_loader.hpp`, `src/mgvz9_loader.cpp` | Bit-exact pure-C++20 parser + IEEE-754 FP16->FP32 + W8 row-wise + W4 nibble-packed group-wise dequantizer (`max_abs_diff === 0.0` vs Python). |
| **CompactCharLMV150 (`MGLM140`)** | `include/meguviz/charlm_v150.hpp`, `src/charlm_v150.cpp` | Zero-copy binary loader + sorted `std::lower_bound` 1–4 char-LM LLR lookup (`extract_9d` + non-ASCII `cp >= 128` BPE-offset aligned 8-ch local LLR). |
| **Zero-PII Frontend + BPE + 56-d** | `include/meguviz/text_features.hpp`, `src/text_features.cpp` | Exact `canonicalize_zero_pii_v150` (unbounded `@handles`, UTS #39 confusables, astral math folding, 214 Kangxi radicals, contact IDs), `ApexChar` R0 1/2/3-gram hasher + 17-d struct, `BiliPickyBPETokenizer` (`bili_picky_bpe_12k.json` with exact char offsets), Engram 2/3-gram hashers, 56-d macro-stylometry, `plan_long_chunks_v11`, and `SplineTempLut`. |
| **Dynamic ORT C-API v17 Loader** | `include/meguviz/ort_dynamic.hpp`, `src/ort_dynamic.cpp` | Loads `onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib` at runtime via `OrtGetApiBase()->GetApi(17)` (zero build-time SDK download!) and filters session feeds dynamically against active ONNX inputs. |

> **Note on `.skel.onnx` Re-hydration**: Direct 5-stage FP32 ONNX sessions (`v150_*_fp32.onnx`) work out-of-the-box today. Because PyTorch ONNX export emits anonymous transposed initializers (e.g. `onnx::MatMul_458`) inside `.skel.onnx`, full boot-time `.skel.onnx + MGVZ9` weight re-hydration requires emitting a compact `skel_bind_map` in the exporter (planned follow-up once `v1.5.0-r1` completes).

## Build Instructions

### Windows (MSVC 2022/2026 + CMake)
```cmd
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
cmake -S d:\DevArea\MeguvizModel\cpp\libmeguviz_core -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

### Linux / macOS
```bash
cmake -S cpp/libmeguviz_core -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Android NDK (arm64-v8a)
```bash
cmake -S cpp/libmeguviz_core -B build-android ^
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake ^
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 ^
  -DMEGUVIZ_BUILD_SHARED=ON -DMEGUVIZ_BUILD_TESTS=OFF
cmake --build build-android -j
```
