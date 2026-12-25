#include "source_model.h"
#include "promo.h"
#include "score.h"
#include <chrono>
#include <charconv>
#include <fstream>
#include <iostream>
#include <random>

namespace fs = std::filesystem;
// A failed or interrupted fit cannot replace a previous complete model.
class StagedFile {
    fs::path target, dir, file;

  public:
    std::ofstream out;
    explicit StagedFile(const fs::path& to) : target(to) {
        std::random_device random;
        do {
            dir = target.parent_path() / (".pl-train-" + std::to_string(random()));
        } while (!fs::create_directory(dir));
        file = dir / "output";
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(file, std::ios::binary);
    }
    void commit() {
        out.close();
        fs::rename(file, target);
    }
    ~StagedFile() {
        out.exceptions(std::ios::goodbit);
        if (out.is_open()) out.close();
        std::error_code ec;
        fs::remove(file, ec);
        fs::remove(dir, ec);
    }
};
bool same(const fs::path& a, const fs::path& b) {
    return fs::absolute(a).lexically_normal() == fs::absolute(b).lexically_normal() ||
           (fs::exists(a) && fs::exists(b) && fs::equivalent(a, b));
}
int main(int argc, char** argv) {
    try {
        if (argc < 4)
            throw std::runtime_error("Usage: pl_train sequence|source|promo PACK MODEL or "
                                     "score-source|score-promo MODEL PACK OUTPUT [--actions-only]");
        std::string mode = argv[1];
        if (mode == "score-joint") {
            if (argc < 6 || same(argv[2], argv[5]) || same(argv[3], argv[5]) || same(argv[4], argv[5]))
                throw std::runtime_error("Expected SOURCE_MODEL PROMO_MODEL PACK OUTPUT with distinct output");
            bool actions = false, measure = false;
            for (int i = 6; i < argc; ++i) {
                std::string_view flag = argv[i];
                if (flag == "--actions-only") actions = true;
                else if (flag == "--work") measure = true;
                else throw std::runtime_error("Unexpected joint scoring option");
            }
            JointWork work;
            StagedFile output(argv[5]);
            score_joint(argv[2], argv[3], argv[4], output.out, actions, work);
            output.commit();
            if (measure)
                std::cout << "{\"full_positions\":" << work.full_positions << ",\"source_positions\":"
                          << work.source_positions << ",\"shared_positions\":" << work.shared_positions << "}\n";
            return 0;
        }
        if (mode == "score-source" || mode == "score-promo" || mode == "trace-source") {
            if (argc < 5 || same(argv[2], argv[4]) || same(argv[3], argv[4]))
                throw std::runtime_error("Expected MODEL PACK OUTPUT [--actions-only], with distinct output");
            SourceProfile profile = SourceProfile::both;
            bool actions = false, measure = false;
            for (int i = 5; i < argc; ++i) {
                std::string_view flag = argv[i];
                if (flag == "--actions-only") actions = true;
                else if (flag == "--work" && mode != "score-promo") measure = true;
                else if (flag == "--profile" && mode != "score-promo" && i + 1 < argc) {
                    std::string_view name = argv[++i];
                    if (name == "standard") profile = SourceProfile::standard;
                    else if (name == "recall") profile = SourceProfile::recall;
                    else throw std::runtime_error("Expected standard or recall");
                } else throw std::runtime_error("Unexpected score option");
            }
            SequenceWork work;
            StagedFile output(argv[4]);
            score_native(argv[2], argv[3], output.out, mode == "score-promo", actions,
                         mode == "trace-source", profile, measure ? &work : nullptr);
            output.commit();
            if (measure)
                std::cout << "{\"positions\":" << work.positions << ",\"computed_contexts\":" << work.computed_contexts
                          << ",\"indexed\":" << (work.indexed ? "true" : "false") << "}\n";
            return 0;
        }
        unsigned workers = 2;
        std::string_view lexical_fit = "plain";
        int short_share = -1;
        int positional = 4;
        if (argc > 4 && !std::string_view(argv[4]).starts_with("--")) ++positional;
        for (int i = positional; i < argc; ++i) {
            std::string_view flag = argv[i];
            if (++i == argc) throw std::runtime_error("Missing training option value");
            std::string_view value = argv[i];
            if (flag == "--threads" && value.size() == 1 && value[0] >= '1' && value[0] <= '4')
                workers = static_cast<unsigned>(value[0] - '0');
            else if (flag == "--short-share" && mode == "source") {
                auto [end, err] = std::from_chars(value.data(), value.data() + value.size(), short_share);
                if (err != std::errc{} || end != value.data() + value.size() || short_share < 0 || short_share > 100)
                    throw std::runtime_error("Expected --short-share percent from 0 to 100");
            } else if (flag == "--lexical" && mode == "source" &&
                     (value == "plain" || value == "weighted" || value == "balanced" ||
                      value == "balanced-weighted" || value == "hardness" || value == "weighted-hardness"))
                lexical_fit = value;
            else throw std::runtime_error("Unknown training option or value");
        }
        argc = positional;
        if (argc > 5) throw std::runtime_error("Unexpected argument to training task");
        if (mode != "sequence" && mode != "source" && mode != "promo")
            throw std::runtime_error("Unknown training task");
        if (mode == "promo" && argc != 4)
            throw std::runtime_error("Promotion training does not write OOF features");
        if (same(argv[2], argv[3]) || (argc == 5 && (same(argv[2], argv[4]) || same(argv[3], argv[4]))))
            throw std::runtime_error("Training input and outputs must differ");
        auto start = std::chrono::steady_clock::now();
        StagedFile artifact(argv[3]);
        Matrix audit(0, 0);
        if (mode == "promo")
            fit_promo(argv[2], artifact.out);
        else
            fit_source(read_rows(argv[2], RowFormat::source), mode == "source", artifact.out,
                       argc == 5 ? &audit : nullptr, workers, lexical_fit, short_share);
        if (argc == 5) {
            StagedFile output(argv[4]);
            output.out.write(reinterpret_cast<const char*>(audit.data.data()),
                             audit.data.size() * sizeof(double));
            output.commit();
        }
        artifact.commit();
        std::cout << mode << " seconds="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << "\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
