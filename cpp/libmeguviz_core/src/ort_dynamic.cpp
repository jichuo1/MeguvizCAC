#include "meguviz/ort_dynamic.hpp"

#include <cstring>

#if defined(_WIN32)
  #include <windows.h>
  #define MVZ_ORT_CALL __stdcall
  using MvzPathChar = wchar_t;
#else
  #include <dlfcn.h>
  #define MVZ_ORT_CALL
  using MvzPathChar = char;
#endif

namespace meguviz {

namespace {

// Minimal ABI-frozen ORT C API v17 declarations (indices 0..100 verified live against ORT 1.17..1.32+).
constexpr uint32_t kOrtApiVersion = 17;
constexpr int kOrtLogWarning = 2;
constexpr int kOrtLogError = 3;
constexpr int kOrtEnableAll = 99;
constexpr int kOrtArenaAllocator = 0;
constexpr int kOrtMemTypeDefault = 0;
constexpr int kOrtTensorFloat = 1;
constexpr int kOrtTensorInt64 = 7;

struct OrtApiBaseRaw {
    const void*(MVZ_ORT_CALL* GetApi)(uint32_t version);
    const char*(MVZ_ORT_CALL* GetVersionString)(void);
};

using FnOrtGetApiBase = const OrtApiBaseRaw*(MVZ_ORT_CALL*)(void);

struct OrtFnTable {
    using FnGetErrorCode = int(MVZ_ORT_CALL*)(const void* status);
    using FnGetErrorMessage = const char*(MVZ_ORT_CALL*)(const void* status);
    using FnCreateEnv = void*(MVZ_ORT_CALL*)(int log_level, const char* logid, void** out);
    using FnCreateSession = void*(MVZ_ORT_CALL*)(const void* env, const MvzPathChar* path, const void* opts, void** out);
    using FnRun = void*(MVZ_ORT_CALL*)(
        void* sess, const void* run_opts,
        const char* const* input_names, const void* const* inputs, size_t input_len,
        const char* const* output_names, size_t output_len, void** outputs
    );
    using FnCreateSessionOptions = void*(MVZ_ORT_CALL*)(void** out);
    using FnSetGraphOpt = void*(MVZ_ORT_CALL*)(void* opts, int level);
    using FnSetIntraOp = void*(MVZ_ORT_CALL*)(void* opts, int threads);
    using FnSessGetInCount = void*(MVZ_ORT_CALL*)(const void* sess, size_t* out);
    using FnSessGetOutCount = void*(MVZ_ORT_CALL*)(const void* sess, size_t* out);
    using FnSessGetInName = void*(MVZ_ORT_CALL*)(const void* sess, size_t idx, void* alloc, char** out);
    using FnSessGetOutName = void*(MVZ_ORT_CALL*)(const void* sess, size_t idx, void* alloc, char** out);
    using FnCreateTensorWithData = void*(MVZ_ORT_CALL*)(
        const void* mem_info, void* p_data, size_t p_data_len,
        const int64_t* shape, size_t shape_len, int elem_type, void** out
    );
    using FnGetTensorMutableData = void*(MVZ_ORT_CALL*)(void* val, void** out);
    using FnGetTensorElementType = void*(MVZ_ORT_CALL*)(const void* info, int* out);
    using FnGetDimensionsCount = void*(MVZ_ORT_CALL*)(const void* info, size_t* out);
    using FnGetDimensions = void*(MVZ_ORT_CALL*)(const void* info, int64_t* out, size_t len);
    using FnGetTensorTypeAndShape = void*(MVZ_ORT_CALL*)(const void* val, void** out);
    using FnCreateCpuMemoryInfo = void*(MVZ_ORT_CALL*)(int alloc_type, int mem_type, void** out);
    using FnAllocatorFree = void*(MVZ_ORT_CALL*)(void* alloc, void* p);
    using FnGetDefaultAlloc = void*(MVZ_ORT_CALL*)(void** out);
    using FnRelease = void(MVZ_ORT_CALL*)(void* ptr);

    FnGetErrorCode GetErrorCode{nullptr};
    FnGetErrorMessage GetErrorMessage{nullptr};
    FnCreateEnv CreateEnv{nullptr};
    FnCreateSession CreateSession{nullptr};
    FnRun Run{nullptr};
    FnCreateSessionOptions CreateSessionOptions{nullptr};
    FnSetGraphOpt SetGraphOpt{nullptr};
    FnSetIntraOp SetIntraOp{nullptr};
    FnSessGetInCount SessGetInCount{nullptr};
    FnSessGetOutCount SessGetOutCount{nullptr};
    FnSessGetInName SessGetInName{nullptr};
    FnSessGetOutName SessGetOutName{nullptr};
    FnCreateTensorWithData CreateTensorWithData{nullptr};
    FnGetTensorMutableData GetTensorMutableData{nullptr};
    FnGetTensorElementType GetTensorElementType{nullptr};
    FnGetDimensionsCount GetDimensionsCount{nullptr};
    FnGetDimensions GetDimensions{nullptr};
    FnGetTensorTypeAndShape GetTensorTypeAndShape{nullptr};
    FnCreateCpuMemoryInfo CreateCpuMemoryInfo{nullptr};
    FnAllocatorFree AllocatorFree{nullptr};
    FnGetDefaultAlloc GetDefaultAlloc{nullptr};
    FnRelease ReleaseEnv{nullptr};
    FnRelease ReleaseStatus{nullptr};
    FnRelease ReleaseMemoryInfo{nullptr};
    FnRelease ReleaseSession{nullptr};
    FnRelease ReleaseValue{nullptr};
    FnRelease ReleaseShapeInfo{nullptr};
    FnRelease ReleaseSessionOptions{nullptr};

    void bind_from_vtable(const void* api_ptr) noexcept {
        const auto* s = reinterpret_cast<void* const*>(api_ptr);
        GetErrorCode = reinterpret_cast<FnGetErrorCode>(s[1]);
        GetErrorMessage = reinterpret_cast<FnGetErrorMessage>(s[2]);
        CreateEnv = reinterpret_cast<FnCreateEnv>(s[3]);
        CreateSession = reinterpret_cast<FnCreateSession>(s[7]);
        Run = reinterpret_cast<FnRun>(s[9]);
        CreateSessionOptions = reinterpret_cast<FnCreateSessionOptions>(s[10]);
        SetGraphOpt = reinterpret_cast<FnSetGraphOpt>(s[23]);
        SetIntraOp = reinterpret_cast<FnSetIntraOp>(s[24]);
        SessGetInCount = reinterpret_cast<FnSessGetInCount>(s[30]);
        SessGetOutCount = reinterpret_cast<FnSessGetOutCount>(s[31]);
        SessGetInName = reinterpret_cast<FnSessGetInName>(s[36]);
        SessGetOutName = reinterpret_cast<FnSessGetOutName>(s[37]);
        CreateTensorWithData = reinterpret_cast<FnCreateTensorWithData>(s[49]);
        GetTensorMutableData = reinterpret_cast<FnGetTensorMutableData>(s[51]);
        GetTensorElementType = reinterpret_cast<FnGetTensorElementType>(s[60]);
        GetDimensionsCount = reinterpret_cast<FnGetDimensionsCount>(s[61]);
        GetDimensions = reinterpret_cast<FnGetDimensions>(s[62]);
        GetTensorTypeAndShape = reinterpret_cast<FnGetTensorTypeAndShape>(s[65]);
        CreateCpuMemoryInfo = reinterpret_cast<FnCreateCpuMemoryInfo>(s[69]);
        AllocatorFree = reinterpret_cast<FnAllocatorFree>(s[76]);
        GetDefaultAlloc = reinterpret_cast<FnGetDefaultAlloc>(s[78]);
        ReleaseEnv = reinterpret_cast<FnRelease>(s[92]);
        ReleaseStatus = reinterpret_cast<FnRelease>(s[93]);
        ReleaseMemoryInfo = reinterpret_cast<FnRelease>(s[94]);
        ReleaseSession = reinterpret_cast<FnRelease>(s[95]);
        ReleaseValue = reinterpret_cast<FnRelease>(s[96]);
        ReleaseShapeInfo = reinterpret_cast<FnRelease>(s[99]);
        ReleaseSessionOptions = reinterpret_cast<FnRelease>(s[100]);
    }

    bool check_status(void* st, const char* ctx, std::string* err_out) const {
        if (!st) return true;
        const char* msg = GetErrorMessage ? GetErrorMessage(st) : "unknown ORT error";
        if (err_out) *err_out = std::string(ctx) + ": " + (msg ? msg : "unknown");
        if (ReleaseStatus) ReleaseStatus(st);
        return false;
    }
};

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), needed);
    return w;
}
#endif

} // namespace

struct OrtDynamicRuntime::Impl {
#if defined(_WIN32)
    HMODULE lib{nullptr};
#else
    void* lib{nullptr};
#endif
    const OrtApiBaseRaw* base{nullptr};
    OrtFnTable fn;
    void* env{nullptr};
    void* mem_info{nullptr};
    void* default_alloc{nullptr};

    ~Impl() {
        if (mem_info && fn.ReleaseMemoryInfo) fn.ReleaseMemoryInfo(mem_info);
        if (env && fn.ReleaseEnv) fn.ReleaseEnv(env);
        if (lib) {
#if defined(_WIN32)
            FreeLibrary(lib);
#else
            dlclose(lib);
#endif
        }
    }
};

struct OrtDynamicSession::Impl {
    const OrtDynamicRuntime::Impl* rt{nullptr};
    void* sess{nullptr};
    ~Impl() {
        if (sess && rt && rt->fn.ReleaseSession) {
            rt->fn.ReleaseSession(sess);
        }
    }
};

OrtDynamicRuntime::OrtDynamicRuntime() : impl_(std::make_unique<Impl>()) {}
OrtDynamicRuntime::~OrtDynamicRuntime() = default;

bool OrtDynamicRuntime::init(const std::string& ort_lib_path_utf8, std::string* err_out) {
#if defined(_WIN32)
    std::wstring wpath = ort_lib_path_utf8.empty() ? L"onnxruntime.dll" : utf8_to_wide(ort_lib_path_utf8);
    impl_->lib = LoadLibraryW(wpath.c_str());
    if (!impl_->lib) {
        if (err_out) *err_out = "LoadLibraryW failed for: " + (ort_lib_path_utf8.empty() ? "onnxruntime.dll" : ort_lib_path_utf8);
        return false;
    }
    auto get_base = reinterpret_cast<FnOrtGetApiBase>(GetProcAddress(impl_->lib, "OrtGetApiBase"));
#else
    const char* lpath = ort_lib_path_utf8.empty()
#if defined(__APPLE__)
        ? "libonnxruntime.dylib"
#else
        ? "libonnxruntime.so"
#endif
        : ort_lib_path_utf8.c_str();
    impl_->lib = dlopen(lpath, RTLD_NOW | RTLD_LOCAL);
    if (!impl_->lib) {
        const char* de = dlerror();
        if (err_out) *err_out = std::string("dlopen failed for ") + lpath + ": " + (de ? de : "");
        return false;
    }
    auto get_base = reinterpret_cast<FnOrtGetApiBase>(dlsym(impl_->lib, "OrtGetApiBase"));
#endif

    if (!get_base) {
        if (err_out) *err_out = "Symbol OrtGetApiBase not found in ONNX Runtime library";
        return false;
    }
    impl_->base = get_base();
    if (!impl_->base || !impl_->base->GetApi) {
        if (err_out) *err_out = "OrtGetApiBase returned invalid base struct";
        return false;
    }
    const void* api_ptr = impl_->base->GetApi(kOrtApiVersion);
    if (!api_ptr) {
        if (err_out) *err_out = "ORT GetApi(17) returned nullptr (library too old?)";
        return false;
    }
    impl_->fn.bind_from_vtable(api_ptr);

    if (!impl_->fn.check_status(impl_->fn.CreateEnv(kOrtLogError, "meguviz_core", &impl_->env), "CreateEnv", err_out))
        return false;
    if (!impl_->fn.check_status(impl_->fn.CreateCpuMemoryInfo(kOrtArenaAllocator, kOrtMemTypeDefault, &impl_->mem_info), "CreateCpuMemoryInfo", err_out))
        return false;
    if (!impl_->fn.check_status(impl_->fn.GetDefaultAlloc(&impl_->default_alloc), "GetDefaultAlloc", err_out))
        return false;
    return true;
}

bool OrtDynamicRuntime::is_ready() const noexcept {
    return impl_ && impl_->env != nullptr;
}

std::string OrtDynamicRuntime::version_string() const {
    if (!impl_ || !impl_->base || !impl_->base->GetVersionString) return "";
    const char* v = impl_->base->GetVersionString();
    return v ? std::string(v) : "";
}

std::unique_ptr<OrtDynamicSession> OrtDynamicRuntime::create_session(
    const std::string& onnx_path_utf8,
    int intra_op_threads,
    std::string* err_out
) const {
    if (!is_ready()) {
        if (err_out) *err_out = "OrtDynamicRuntime not initialized";
        return nullptr;
    }
    const auto& fn = impl_->fn;
    void* opts = nullptr;
    if (!fn.check_status(fn.CreateSessionOptions(&opts), "CreateSessionOptions", err_out)) return nullptr;

    auto release_opts = [&]() {
        if (opts && fn.ReleaseSessionOptions) fn.ReleaseSessionOptions(opts);
    };

    if (!fn.check_status(fn.SetIntraOp(opts, intra_op_threads > 0 ? intra_op_threads : 1), "SetIntraOp", err_out)) {
        release_opts();
        return nullptr;
    }
    if (!fn.check_status(fn.SetGraphOpt(opts, kOrtEnableAll), "SetGraphOpt", err_out)) {
        release_opts();
        return nullptr;
    }

    void* raw_sess = nullptr;
#if defined(_WIN32)
    std::wstring wp = utf8_to_wide(onnx_path_utf8);
    void* st = fn.CreateSession(impl_->env, wp.c_str(), opts, &raw_sess);
#else
    void* st = fn.CreateSession(impl_->env, onnx_path_utf8.c_str(), opts, &raw_sess);
#endif
    release_opts();
    if (!fn.check_status(st, "CreateSession", err_out)) return nullptr;

    auto s = std::make_unique<OrtDynamicSession>();
    s->impl_->rt = impl_.get();
    s->impl_->sess = raw_sess;

    size_t nin = 0, nout = 0;
    if (!fn.check_status(fn.SessGetInCount(raw_sess, &nin), "SessGetInCount", err_out)) return nullptr;
    if (!fn.check_status(fn.SessGetOutCount(raw_sess, &nout), "SessGetOutCount", err_out)) return nullptr;

    for (size_t i = 0; i < nin; ++i) {
        char* nm = nullptr;
        if (!fn.check_status(fn.SessGetInName(raw_sess, i, impl_->default_alloc, &nm), "SessGetInName", err_out)) return nullptr;
        std::string name(nm ? nm : "");
        fn.AllocatorFree(impl_->default_alloc, nm);
        s->input_names_.push_back(name);
        s->input_set_.insert(std::move(name));
    }
    for (size_t i = 0; i < nout; ++i) {
        char* nm = nullptr;
        if (!fn.check_status(fn.SessGetOutName(raw_sess, i, impl_->default_alloc, &nm), "SessGetOutName", err_out)) return nullptr;
        s->output_names_.emplace_back(nm ? nm : "");
        fn.AllocatorFree(impl_->default_alloc, nm);
    }
    return s;
}

OrtDynamicSession::OrtDynamicSession() : impl_(std::make_unique<Impl>()) {}
OrtDynamicSession::~OrtDynamicSession() = default;

bool OrtDynamicSession::run(
    const std::unordered_map<std::string, OrtTensorData>& feeds,
    std::unordered_map<std::string, OrtTensorData>& outputs,
    std::string* err_out
) const {
    outputs.clear();
    if (!impl_ || !impl_->sess || !impl_->rt) {
        if (err_out) *err_out = "Invalid OrtDynamicSession";
        return false;
    }
    const auto& fn = impl_->rt->fn;

    std::vector<const char*> in_names;
    std::vector<void*> in_vals;
    in_names.reserve(input_names_.size());
    in_vals.reserve(input_names_.size());

    auto cleanup_inputs = [&]() {
        for (void* v : in_vals) {
            if (v) fn.ReleaseValue(v);
        }
    };

    for (const std::string& req_name : input_names_) {
        auto it = feeds.find(req_name);
        if (it == feeds.end()) {
            cleanup_inputs();
            if (err_out) *err_out = "Missing required ONNX input tensor: " + req_name;
            return false;
        }
        const OrtTensorData& td = it->second;
        void* val = nullptr;
        void* st = nullptr;
        if (td.dtype == OrtTensorData::Dtype::Float32) {
            st = fn.CreateTensorWithData(
                impl_->rt->mem_info,
                const_cast<float*>(td.f32.data()),
                td.f32.size() * sizeof(float),
                td.shape.data(),
                td.shape.size(),
                kOrtTensorFloat,
                &val
            );
        } else {
            st = fn.CreateTensorWithData(
                impl_->rt->mem_info,
                const_cast<int64_t*>(td.i64.data()),
                td.i64.size() * sizeof(int64_t),
                td.shape.data(),
                td.shape.size(),
                kOrtTensorInt64,
                &val
            );
        }
        if (!fn.check_status(st, "CreateTensorWithData", err_out)) {
            cleanup_inputs();
            return false;
        }
        in_names.push_back(req_name.c_str());
        in_vals.push_back(val);
    }

    std::vector<const char*> out_names;
    out_names.reserve(output_names_.size());
    for (const std::string& nm : output_names_) out_names.push_back(nm.c_str());
    std::vector<void*> out_vals(output_names_.size(), nullptr);

    void* st = fn.Run(
        impl_->sess,
        nullptr,
        in_names.data(),
        in_vals.data(),
        in_vals.size(),
        out_names.data(),
        out_names.size(),
        out_vals.data()
    );
    cleanup_inputs();
    if (!fn.check_status(st, "OrtSession::Run", err_out)) {
        for (void* v : out_vals) if (v) fn.ReleaseValue(v);
        return false;
    }

    bool ok = true;
    for (size_t i = 0; i < out_vals.size(); ++i) {
        void* v = out_vals[i];
        void* shape_info = nullptr;
        if (!fn.check_status(fn.GetTensorTypeAndShape(v, &shape_info), "GetTensorTypeAndShape", err_out)) {
            ok = false;
            break;
        }
        int elem_type = 0;
        size_t ndim = 0;
        fn.GetTensorElementType(shape_info, &elem_type);
        fn.GetDimensionsCount(shape_info, &ndim);
        std::vector<int64_t> dims(ndim, 0);
        if (ndim > 0) fn.GetDimensions(shape_info, dims.data(), ndim);
        fn.ReleaseShapeInfo(shape_info);

        size_t numel = 1;
        for (int64_t d : dims) numel *= static_cast<size_t>(d);

        void* raw_data = nullptr;
        if (!fn.check_status(fn.GetTensorMutableData(v, &raw_data), "GetTensorMutableData", err_out)) {
            ok = false;
            break;
        }

        OrtTensorData td;
        td.shape = std::move(dims);
        if (elem_type == kOrtTensorInt64) {
            td.dtype = OrtTensorData::Dtype::Int64;
            td.i64.resize(numel);
            if (numel > 0) std::memcpy(td.i64.data(), raw_data, numel * sizeof(int64_t));
        } else {
            td.dtype = OrtTensorData::Dtype::Float32;
            td.f32.resize(numel);
            if (numel > 0) std::memcpy(td.f32.data(), raw_data, numel * sizeof(float));
        }
        outputs.emplace(output_names_[i], std::move(td));
    }

    for (void* v : out_vals) {
        if (v) fn.ReleaseValue(v);
    }
    return ok;
}

} // namespace meguviz
