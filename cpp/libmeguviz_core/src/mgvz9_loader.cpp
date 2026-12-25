#include "meguviz/mgvz9_loader.hpp"
#include "meguviz/json_min.hpp"

#include <cstring>
#include <fstream>

namespace meguviz {

float fp16_to_fp32(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            // Subnormal binary16 -> normalize to binary32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            uint32_t f_exp = exp + (127u - 15u);
            f_bits = sign | (f_exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        // Inf or NaN
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        uint32_t f_exp = exp + (127u - 15u);
        f_bits = sign | (f_exp << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(float));
    return out;
}

static uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

static uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

bool MgvzBundle::load_file(const std::string& path, std::string* err_out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err_out) *err_out = "Failed to open MGVZ bundle: " + path;
        return false;
    }
    std::streamsize sz = f.tellg();
    if (sz < 12) {
        if (err_out) *err_out = "MGVZ bundle too small: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        if (err_out) *err_out = "Failed to read MGVZ bundle: " + path;
        return false;
    }
    return load_buffer(std::move(buf), err_out);
}

bool MgvzBundle::load_buffer(std::vector<uint8_t>&& raw_bytes, std::string* err_out) {
    raw_ = std::move(raw_bytes);
    metas_.clear();
    name_to_idx_.clear();
    format_.clear();

    if (raw_.size() < 12) {
        if (err_out) *err_out = "MGVZ buffer shorter than 12 bytes";
        return false;
    }
    bool is_v9 = (std::memcmp(raw_.data(), "MGVZ9", 5) == 0);
    bool is_v8 = (std::memcmp(raw_.data(), "MGVZ8", 5) == 0);
    if (!is_v9 && !is_v8) {
        if (err_out) *err_out = "Invalid MGVZ magic (expected MGVZ9 or MGVZ8)";
        return false;
    }

    uint32_t hlen = read_u32_le(raw_.data() + 8);
    if (12ull + hlen > raw_.size()) {
        if (err_out) *err_out = "MGVZ JSON header extends past EOF";
        return false;
    }

    JsonValue hdr;
    try {
        std::string_view jsv(reinterpret_cast<const char*>(raw_.data() + 12), hlen);
        hdr = parse_json(jsv);
    } catch (const std::exception& ex) {
        if (err_out) *err_out = std::string("MGVZ header JSON parse error: ") + ex.what();
        return false;
    }

    if (const auto* fmt = hdr.find("format")) {
        format_ = fmt->as_string();
    }
    const auto* tensors = hdr.find("tensors");
    if (!tensors || !tensors->is_array()) {
        if (err_out) *err_out = "MGVZ header missing 'tensors' array";
        return false;
    }

    size_t pos = 12ull + hlen;
    const auto& arr = tensors->as_array();
    metas_.reserve(arr.size());

    for (const auto& item : arr) {
        MgvzTensorMeta m;
        if (const auto* v = item.find("name")) m.name = v->as_string();
        if (const auto* v = item.find("q")) m.q_mode = v->as_string();
        if (const auto* v = item.find("g")) m.group_size = static_cast<int>(v->as_int(0));
        if (const auto* sh = item.find("shape"); sh && sh->is_array()) {
            for (const auto& d : sh->as_array()) {
                m.shape.push_back(d.as_int(0));
            }
        }
        m.s_bytes = static_cast<size_t>(item.find("s_bytes") ? item.find("s_bytes")->as_int(0) : 0);
        m.q_bytes = static_cast<size_t>(item.find("q_bytes") ? item.find("q_bytes")->as_int(0) : 0);
        m.s_offset = pos;
        m.q_offset = pos + m.s_bytes;
        pos += m.s_bytes + m.q_bytes;
        if (pos > raw_.size()) {
            if (err_out) *err_out = "MGVZ tensor payload truncated at: " + m.name;
            return false;
        }
        name_to_idx_[m.name] = metas_.size();
        metas_.push_back(std::move(m));
    }

    return true;
}

const MgvzTensorMeta* MgvzBundle::find_meta(const std::string& name) const noexcept {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return nullptr;
    return &metas_[it->second];
}

bool MgvzBundle::unpack_tensor(const std::string& name, MgvzTensorFP32& out, std::string* err_out) const {
    const MgvzTensorMeta* m = find_meta(name);
    if (!m) {
        if (err_out) *err_out = "Tensor not found in MGVZ bundle: " + name;
        return false;
    }
    return unpack_tensor(*m, out, err_out);
}

bool MgvzBundle::unpack_tensor(const MgvzTensorMeta& m, MgvzTensorFP32& out, std::string* err_out) const {
    const size_t n = m.numel();
    out.name = m.name;
    out.q_mode = m.q_mode;
    out.group_size = m.group_size;
    out.shape = m.shape;
    out.data.resize(n);

    const uint8_t* s_ptr = raw_.data() + m.s_offset;
    const uint8_t* q_ptr = raw_.data() + m.q_offset;

    if (m.q_mode == "fp16") {
        if (m.q_bytes < n * 2) {
            if (err_out) *err_out = "FP16 buffer too small for " + m.name;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            out.data[i] = fp16_to_fp32(read_u16_le(q_ptr + i * 2));
        }
        return true;
    }

    if (m.q_mode == "w8") {
        if (m.q_bytes < n) {
            if (err_out) *err_out = "W8 buffer too small for " + m.name;
            return false;
        }
        if (m.shape.size() < 2) {
            if (m.s_bytes < 2) {
                if (err_out) *err_out = "W8 1D scale buffer missing for " + m.name;
                return false;
            }
            const float sc = fp16_to_fp32(read_u16_le(s_ptr));
            for (size_t i = 0; i < n; ++i) {
                out.data[i] = static_cast<float>(static_cast<int8_t>(q_ptr[i])) * sc;
            }
            return true;
        }
        const size_t cols = static_cast<size_t>(m.shape.back());
        const size_t rows = (cols > 0) ? (n / cols) : 0;
        if (m.s_bytes < rows * 2) {
            if (err_out) *err_out = "W8 row scale buffer too small for " + m.name;
            return false;
        }
        for (size_t r = 0; r < rows; ++r) {
            const float sc = fp16_to_fp32(read_u16_le(s_ptr + r * 2));
            const size_t base = r * cols;
            for (size_t c = 0; c < cols; ++c) {
                out.data[base + c] = static_cast<float>(static_cast<int8_t>(q_ptr[base + c])) * sc;
            }
        }
        return true;
    }

    if (m.q_mode == "w4") {
        const size_t gs = static_cast<size_t>(m.group_size > 0 ? m.group_size : 64);
        const size_t n_groups = (n + gs - 1) / gs;
        const size_t need_packed = (n + 1) / 2;
        if (m.s_bytes < n_groups * 2 || m.q_bytes < need_packed) {
            if (err_out) *err_out = "W4 scale/nibble buffer too small for " + m.name;
            return false;
        }
        // Pre-decode group scales once
        std::vector<float> scales(n_groups);
        for (size_t g = 0; g < n_groups; ++g) {
            scales[g] = fp16_to_fp32(read_u16_le(s_ptr + g * 2));
        }
        for (size_t i = 0; i < n; ++i) {
            uint8_t byte = q_ptr[i >> 1];
            int nib = (i & 1u) == 0 ? static_cast<int>(byte & 0x0Fu) : static_cast<int>((byte >> 4) & 0x0Fu);
            out.data[i] = static_cast<float>(nib - 8) * scales[i / gs];
        }
        return true;
    }

    if (err_out) *err_out = "Unknown quantization mode '" + m.q_mode + "' in " + m.name;
    return false;
}

bool MgvzBundle::unpack_all(std::unordered_map<std::string, MgvzTensorFP32>& out, std::string* err_out) const {
    out.clear();
    out.reserve(metas_.size());
    for (const auto& m : metas_) {
        MgvzTensorFP32 t;
        if (!unpack_tensor(m, t, err_out)) return false;
        out.emplace(m.name, std::move(t));
    }
    return true;
}

} // namespace meguviz
