#include "sequence.h"
#include <chrono>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Usage: pl_sequence TRAIN.bin MODEL.bin");
        if (std::filesystem::exists(argv[2]) && std::filesystem::equivalent(argv[1], argv[2]))
            throw std::runtime_error("Input and output must differ");
        const auto data = read_rows(argv[1]);
        Rows rows;
        for (const auto& row : data) rows.push_back(&row);
        const auto start = std::chrono::steady_clock::now();
        auto model = fit_sequence(rows);
        std::ofstream out(argv[2], std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        write_sequence(out, model);
        out.close();
        std::cout << "rows=" << rows.size() << " fit_and_write_seconds="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << "\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
