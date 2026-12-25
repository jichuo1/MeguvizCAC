// Native training counterpart of the opposed_feedback arm in paradiseloop_pilot.py.
#include <torch/torch.h>
#include <ATen/ops/_foreach_add.h>
#include <ATen/ops/_foreach_mul.h>
#include <ATen/ops/_foreach_norm.h>
#include <ATen/ops/_fused_adamw.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

using torch::Tensor;
namespace nn = torch::nn;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr int width = 32, window = 8, blocks = 16, vocab = 4096;

enum class Read { dense, top2, random2 };

struct Pilot : nn::Module {
    bool opposed, feedback;
    nn::Embedding chars{nullptr};
    Tensor positions, roles, decay, offset;
    nn::Linear values{nullptr}, mix{nullptr}, q{nullptr}, k{nullptr}, up{nullptr}, down{nullptr},
        coarse_head{nullptr}, local_out{nullptr}, fine_head{nullptr};
    nn::LayerNorm n_scan{nullptr}, n_role{nullptr}, n_block{nullptr};
    nn::Conv1d local_dw{nullptr};

    Pilot(bool opposed = true, bool feedback = true) : opposed(opposed), feedback(feedback) {
        chars = register_module("char", nn::Embedding(nn::EmbeddingOptions(vocab, width).padding_idx(0)));
        positions = register_parameter("positions", torch::randn({blocks, width}) * 0.03);
        roles = register_parameter("roles", torch::randn({4, width}) * 0.15);
        values = register_module("values", nn::Linear(width, 2 * width));
        decay = register_parameter("decay", torch::tensor({0.2f, 0.8f}));
        mix = register_module("mix", nn::Linear(2 * width, width));
        n_scan = register_module("n_scan", nn::LayerNorm(nn::LayerNormOptions({width})));
        q = register_module("q", nn::Linear(nn::LinearOptions(width, width).bias(false)));
        k = register_module("k", nn::Linear(nn::LinearOptions(width, width).bias(false)));
        up = register_module("up", nn::Linear(width, width));
        down = register_module("down", nn::Linear(width, width));
        n_role = register_module("n_role", nn::LayerNorm(nn::LayerNormOptions({width})));
        n_block = register_module("n_block", nn::LayerNorm(nn::LayerNormOptions({width})));
        coarse_head = register_module("coarse_head", nn::Linear(4 * width, 2));
        local_dw = register_module("local_dw",
                                   nn::Conv1d(nn::Conv1dOptions(width, width, 3).padding(1).groups(width)));
        local_out = register_module("local_out", nn::Linear(2 * width, width));
        fine_head = register_module("fine_head", nn::Linear(width, 2));
        auto index = torch::arange(blocks);
        offset = register_buffer("offset", index.unsqueeze(1) - index.unsqueeze(0));
    }

    Tensor lane(const Tensor& x, const Tensor& rate, const Tensor& distance) {
        auto weights = (1 - rate) * rate.pow((distance - 1).clamp_min(0)) * (distance > 0);
        return weights.matmul(x);
    }

    std::pair<Tensor, Tensor> forward(const Tensor& ids, Read policy, const Tensor& priority) {
        auto n = ids.size(0);
        auto mask = ids.reshape({n, blocks, window}).ne(0);
        auto valid = mask.any(-1);
        auto words = chars(ids).reshape({n, blocks, window, width});
        auto h = (words * mask.unsqueeze(-1)).sum(2) / mask.sum(2, true).clamp_min(1);
        h = (h + positions) * valid.unsqueeze(-1);
        auto lanes = (values(h) * valid.unsqueeze(-1)).chunk(2, -1);
        auto rate = decay.sigmoid();
        auto context = torch::cat(
            {lane(lanes[0], rate[0], offset), lane(lanes[1], rate[1], opposed ? -offset : offset)}, -1);
        h = n_scan(h + mix(context)) * valid.unsqueeze(-1);
        auto affinity = [&](const Tensor& z, const Tensor& x) {
            return q(z).matmul(k(x).transpose(1, 2)) / std::sqrt(width);
        };
        auto z0 = roles.expand({n, -1, -1});
        auto a0 = affinity(z0, h);
        auto read = a0.masked_fill(~valid.unsqueeze(1), -1e4).softmax(-1);
        auto z1 = n_role(z0 + read.matmul(up(h)));
        auto back = a0.softmax(1).transpose(1, 2).matmul(down(feedback ? z1 : z0));
        auto h1 = n_block(h + back) * valid.unsqueeze(-1);
        auto a1 = affinity(z1, h1).masked_fill(~valid.unsqueeze(1), -1e4);
        auto z2 = n_role(z1 + a1.softmax(-1).matmul(up(h1)));
        auto coarse = coarse_head(z2.flatten(1));
        auto relevance = a1.reshape({n, 2, 2, blocks}).logsumexp(2);
        auto choose = valid;
        if (policy != Read::dense) {
            auto rank = policy == Read::random2 ? priority : relevance.softmax(-1).amax(1);
            auto ix = std::get<1>(rank.masked_fill(~valid, -1e4).topk(2, 1));
            choose = torch::zeros_like(valid).scatter_(1, ix, true) & valid;
        }
        auto selected = choose.nonzero();
        auto rows = selected.select(1, 0), cols = selected.select(1, 1);
        auto local_words = words.index({rows, cols});
        auto ok = mask.index({rows, cols}).unsqueeze(-1);
        auto feat = torch::gelu(local_dw(local_words.transpose(1, 2)).transpose(1, 2)) * ok;
        auto avg = feat.sum(1) / ok.sum(1).clamp_min(1);
        auto peak = feat.masked_fill(~ok, -1e4).amax(1);
        auto local = fine_head(torch::gelu(local_out(torch::cat({avg, peak}, 1)) + h1.index({rows, cols})));
        auto per_block = h1.new_zeros({n, blocks, 2}).index_put_({rows, cols}, local);
        auto gate = relevance.masked_fill(~choose.unsqueeze(1), -1e4).softmax(-1);
        return {coarse, coarse + (gate * per_block.transpose(1, 2)).sum(-1)};
    }
};

auto load_tensors(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    TORCH_CHECK(in, "Cannot open tensor pack: ", file.string());
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    return torch::pickle_load(bytes).toGenericDict();
}

Tensor masked_bce(const Tensor& logits, const Tensor& y, const Tensor& weight) {
    auto valid = y >= 0;
    auto loss =
        torch::binary_cross_entropy_with_logits(logits, y.clamp_min(0), {}, weight, torch::Reduction::None);
    return ((loss * valid).sum(0) / valid.sum(0).clamp_min(1)).mean();
}

// Matched to torch.optim.AdamW(fused=True) on the installed FP32/CUDA backend.
struct FusedAdamW {
    std::vector<Tensor> mean, variance, iterations;

    void update(const std::vector<Tensor>& params) {
        torch::NoGradGuard guard;
        std::vector<Tensor> grads;
        for (const auto& param : params) {
            TORCH_CHECK(param.grad().defined() && param.is_cuda() && param.scalar_type() == torch::kFloat,
                        "The fused pilot expects a dense CUDA FP32 gradient for every parameter");
            grads.push_back(param.grad());
        }
        if (iterations.empty()) {
            for (const auto& param : params) {
                mean.push_back(torch::zeros_like(param));
                variance.push_back(torch::zeros_like(param));
                iterations.push_back(torch::zeros({}, param.options()));
            }
        }
        auto norm = torch::stack(at::_foreach_norm(grads, 2)).norm(2);
        at::_foreach_mul_(grads, (2.0 / (norm + 1e-6)).clamp_max(1));
        at::_foreach_add_(iterations, 1);
        at::_fused_adamw_(params, grads, mean, variance, {}, iterations, 0.002, 0.9, 0.999, 0.01, 1e-8, false,
                          false);
    }
};

Tensor predict(Pilot& model, const Tensor& ids, const Tensor& pri, const Tensor& index) {
    torch::NoGradGuard guard;
    std::vector<Tensor> output;
    for (auto ix : index.split(192)) {
        output.push_back(model.forward(ids.index_select(0, ix), Read::top2, pri.index_select(0, ix)).second);
    }
    return torch::cat(output).cpu();
}

void run(int argc, char** argv) {
    bool fused = false;
    std::string arm = "opposed_feedback";
    int positional = 4;
    while (positional < argc && !std::string_view(argv[positional]).starts_with("--")) ++positional;
    for (int i = positional; i < argc; ++i) {
        std::string_view opt = argv[i];
        if (opt == "--fused")
            fused = true;
        else if (opt == "--arm" && i + 1 < argc)
            arm = argv[++i];
        else
            TORCH_CHECK(false, "Unknown or incomplete pilot option ", opt);
    }
    argc = std::min(argc, positional);
    TORCH_CHECK(arm == "opposed_feedback" || arm == "opposed_static" || arm == "forward_static" ||
                    arm == "forward_feedback",
                "Unknown pilot arm");
    TORCH_CHECK(argc >= 4 && argc <= 6,
                "Usage: pl_pilot PACK.pt OUT_DIR cpu|cuda [INIT.pt|-] [MAX_STEPS] [--arm NAME] [--fused]");
    torch::Device device(argv[3]);
    TORCH_CHECK(device.is_cpu() || device.is_cuda(), "Expected cpu or cuda");
    TORCH_CHECK(!device.is_cuda() || torch::cuda::is_available(), "CUDA unavailable");
    TORCH_CHECK(!fused || device.is_cuda(), "Fused pilot training requires CUDA");
    const int limit = argc == 6 ? std::stoi(argv[5]) : std::numeric_limits<int>::max();
    TORCH_CHECK(limit > 0, "MAX_STEPS must be positive");
    fs::path out = argv[2];
    fs::create_directories(out);
    torch::set_num_threads(1);
    auto& context = at::globalContext();
    context.setAllowTF32CuBLAS(false);
    context.setAllowTF32CuDNN(false);
    context.setBenchmarkCuDNN(false);
    context.setDeterministicCuDNN(true);
    auto data = load_tensors(argv[1]);
    auto field = [&](const char* name) { return data.at(name).toTensor().to(device); };
    auto ids = field("ids").to(torch::kLong), y = field("labels"), pri = field("priorities");
    auto orders = field("orders"), eval = field("evaluation");
    auto batch = data.at("batch").toTensor().item<int64_t>();
    TORCH_CHECK(data.at("version").toTensor().item<int>() == 1 && orders.dim() == 2 && orders.size(0) > 0 &&
                    orders.size(1) > 0 && batch > 0 && eval.numel() > 0 && ids.dim() == 2 &&
                    ids.size(1) == window * blocks && y.sizes() == torch::IntArrayRef({ids.size(0), 2}) &&
                    pri.sizes() == torch::IntArrayRef({ids.size(0), blocks}),
                "Invalid pilot pack");
    torch::manual_seed(data.at("seed").toTensor().item<int64_t>());
    Pilot model(arm.starts_with("opposed"), arm.ends_with("feedback"));
    if (argc >= 5 && std::string(argv[4]) != "-") {
        auto initial = load_tensors(argv[4]);
        torch::NoGradGuard guard;
        for (auto& item : model.named_parameters()) {
            auto value = initial.at(item.key()).toTensor();
            TORCH_CHECK(value.sizes() == item.value().sizes(), "Initial shape mismatch for ", item.key());
            item.value().copy_(value);
        }
    }
    model.to(device);
    auto params = model.parameters();
    auto probe = eval.slice(0, 0, 32);
    auto before = predict(model, ids, pri, probe);
    auto synchronize = [&] {
        if (device.is_cuda()) torch::cuda::synchronize();
    };
    synchronize();
    int steps = 0;
    Tensor first_loss;
    const auto start = Clock::now();
    double first_update_seconds = 0;
    torch::optim::AdamW optimizer(params, torch::optim::AdamWOptions(0.002).weight_decay(0.01));
    FusedAdamW fused_optimizer;
    auto fit_labels = y.index_select(0, orders[0]);
    auto weight = ((fit_labels == 0).sum(0) / (fit_labels == 1).sum(0).clamp_min(1)).sqrt().clamp(1, 10);
    for (int epoch = 0; epoch < orders.size(0) && steps < limit; ++epoch) {
        for (auto ix : orders[epoch].split(batch)) {
            Read policy = Read::dense;
            if (epoch > 0 && steps % 4 == 1) policy = Read::top2;
            if (epoch > 0 && steps % 4 == 3) policy = Read::random2;
            auto [coarse, decision] = model.forward(ids.index_select(0, ix), policy, pri.index_select(0, ix));
            auto target = y.index_select(0, ix);
            auto loss = masked_bce(decision, target, weight) + 0.35 * masked_bce(coarse, target, weight);
            if (steps == 0) first_loss = loss.detach();
            optimizer.zero_grad();
            loss.backward();
            if (fused) {
                fused_optimizer.update(params);
            } else {
                nn::utils::clip_grad_norm_(params, 2.0);
                optimizer.step();
            }
            if (steps == 0) {
                synchronize();
                first_update_seconds = std::chrono::duration<double>(Clock::now() - start).count();
            }
            if (++steps == limit) break;
        }
    }
    synchronize();
    double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    auto trained = predict(model, ids, pri, eval);
    auto file = (out / "checkpoint.pt").string();
    torch::serialize::OutputArchive checkpoint;
    model.save(checkpoint);
    checkpoint.write("training_arm", c10::IValue(arm));
    checkpoint.save_to(file);
    Pilot restored(model.opposed, model.feedback);
    restored.to(device);
    torch::serialize::InputArchive reader;
    reader.load_from(file, device);
    restored.load(reader);
    auto reloaded = predict(restored, ids, pri, eval);
    TORCH_CHECK(torch::equal(trained, reloaded), "Checkpoint changed evaluation logits");
    c10::Dict<std::string, Tensor> result;
    result.insert("before", before);
    result.insert("scores", trained);
    result.insert("first_loss", first_loss.cpu());
    result.insert("steps", torch::tensor(steps));
    result.insert("train_seconds", torch::tensor(seconds, torch::kDouble));
    result.insert("first_update_seconds", torch::tensor(first_update_seconds, torch::kDouble));
    auto bytes = torch::pickle_save(result);
    std::ofstream stream(out / "result.pt", std::ios::binary);
    stream.write(bytes.data(), bytes.size());
    stream.close();
    TORCH_CHECK(stream, "Failed to write result");
    std::cout << "updates=" << steps << " seconds=" << std::setprecision(8) << seconds
              << " checkpoint_rows=" << reloaded.size(0) << "\n";
}

int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
