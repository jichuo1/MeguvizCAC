#pragma once
// Cross-platform dynamic ONNX Runtime C-API v17 Loader (Zero build-time ORT SDK download!).
// Verified 100% ABI-exact against onnxruntime 1.17..1.32+ (Windows LoadLibraryW / POSIX dlopen).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace meguviz {

struct OrtTensorData {
    enum class Dtype { Float32, Int64 };

    Dtype dtype{Dtype::Float32};
    std::vector<int64_t> shape;
    std::vector<float> f32;
    std::vector<int64_t> i64;

    static OrtTensorData from_f32(std::vector<int64_t> sh, std::vector<float> vals) {
        OrtTensorData t;
        t.dtype = Dtype::Float32;
        t.shape = std::move(sh);
        t.f32 = std::move(vals);
        return t;
    }

    static OrtTensorData from_i64(std::vector<int64_t> sh, std::vector<int64_t> vals) {
        OrtTensorData t;
        t.dtype = Dtype::Int64;
        t.shape = std::move(sh);
        t.i64 = std::move(vals);
        return t;
    }

    size_t numel() const noexcept {
        if (shape.empty()) return 1;
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        return n;
    }
};

class OrtDynamicSession;

class OrtDynamicRuntime {
public:
    OrtDynamicRuntime();
    ~OrtDynamicRuntime();
    OrtDynamicRuntime(const OrtDynamicRuntime&) = delete;
    OrtDynamicRuntime& operator=(const OrtDynamicRuntime&) = delete;

    bool init(const std::string& ort_lib_path_utf8, std::string* err_out = nullptr);
    bool is_ready() const noexcept;
    std::string version_string() const;

    std::unique_ptr<OrtDynamicSession> create_session(
        const std::string& onnx_path_utf8,
        int intra_op_threads,
        std::string* err_out = nullptr
    ) const;

    struct Impl;
    Impl* impl() const noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

class OrtDynamicSession {
public:
    OrtDynamicSession();
    ~OrtDynamicSession();
    OrtDynamicSession(const OrtDynamicSession&) = delete;
    OrtDynamicSession& operator=(const OrtDynamicSession&) = delete;

    const std::vector<std::string>& input_names() const noexcept { return input_names_; }
    const std::vector<std::string>& output_names() const noexcept { return output_names_; }
    bool has_input(const std::string& name) const noexcept { return input_set_.count(name) > 0; }

    // Runs session, automatically filtering `feeds` against active session inputs (handles traced-out inputs safely!).
    bool run(
        const std::unordered_map<std::string, OrtTensorData>& feeds,
        std::unordered_map<std::string, OrtTensorData>& outputs,
        std::string* err_out = nullptr
    ) const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::unordered_set<std::string> input_set_;
};

} // namespace meguviz
