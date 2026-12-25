#pragma once
// Pure C++20 MGVZ9 / MGVZ8 Weight Bundle Loader (clean W4/W8/FP16 -> FP32 bit-exact unpacker).

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace meguviz {

struct MgvzTensorMeta {
    std::string name;
    std::string q_mode; // "fp16", "w8", "w4"
    int group_size{0};
    std::vector<int64_t> shape;
    size_t s_offset{0};
    size_t s_bytes{0};
    size_t q_offset{0};
    size_t q_bytes{0};

    size_t numel() const noexcept {
        if (shape.empty()) return 1;
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        return n;
    }
};

struct MgvzTensorFP32 {
    std::string name;
    std::string q_mode;
    int group_size{0};
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// Exact IEEE-754 binary16 -> binary32 conversion (zero hardware F16C requirement, exact across platforms).
float fp16_to_fp32(uint16_t h) noexcept;

class MgvzBundle {
public:
    bool load_file(const std::string& path, std::string* err_out = nullptr);
    bool load_buffer(std::vector<uint8_t>&& raw_bytes, std::string* err_out = nullptr);

    const std::string& format() const noexcept { return format_; }
    size_t tensor_count() const noexcept { return metas_.size(); }
    const std::vector<MgvzTensorMeta>& metas() const noexcept { return metas_; }
    const MgvzTensorMeta* find_meta(const std::string& name) const noexcept;

    // Bit-exact dequantization matching Python `_unpack_w4_tensor` / `_unpack_w8_tensor` / `float16 -> float32`.
    bool unpack_tensor(const std::string& name, MgvzTensorFP32& out, std::string* err_out = nullptr) const;
    bool unpack_tensor(const MgvzTensorMeta& meta, MgvzTensorFP32& out, std::string* err_out = nullptr) const;
    bool unpack_all(std::unordered_map<std::string, MgvzTensorFP32>& out, std::string* err_out = nullptr) const;

private:
    std::vector<uint8_t> raw_;
    std::string format_;
    std::vector<MgvzTensorMeta> metas_;
    std::unordered_map<std::string, size_t> name_to_idx_;
};

} // namespace meguviz
