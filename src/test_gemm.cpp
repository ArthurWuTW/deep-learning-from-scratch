#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "gemm.h"
#include "tensor.h"

#ifndef GEMM_DATA_DIR
#define GEMM_DATA_DIR "tests/data/gemm"
#endif

namespace {

struct GemmCase {
    int m;
    int n;
    int k;
};

// Must match SHAPES in scripts/generate_reference.py.
// Covers tile-aligned and non-tile-aligned (odd) dimensions.
const GemmCase kCases[] = {
    {256, 256, 256},
    {512, 128, 256},
    {129, 251, 131},
    {1000, 999, 997},
};

constexpr double kMaxAbsError = 1e-5;

bool loadBin(const std::string& path, std::vector<float>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<std::size_t>(size) / sizeof(float));
    in.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(out.size() * sizeof(float)));
    return in.good();
}

std::string caseDir(const GemmCase& c) {
    return std::string(GEMM_DATA_DIR) + "/m" + std::to_string(c.m) + "_n" + std::to_string(c.n) +
           "_k" + std::to_string(c.k);
}

bool runCase(const GemmCase& shape) {
    const std::string dir = caseDir(shape);
    std::vector<float> a_host, b_host, c_ref;
    if (!loadBin(dir + "/a.bin", a_host) || !loadBin(dir + "/b.bin", b_host) ||
        !loadBin(dir + "/c_ref.bin", c_ref)) {
        std::printf("  [FAIL] missing reference .bin in %s (run scripts/generate_reference.py)\n",
                    dir.c_str());
        return false;
    }
    if (a_host.size() != static_cast<std::size_t>(shape.m) * shape.k ||
        b_host.size() != static_cast<std::size_t>(shape.k) * shape.n ||
        c_ref.size() != static_cast<std::size_t>(shape.m) * shape.n) {
        std::printf("  [FAIL] reference .bin size mismatch\n");
        return false;
    }

    Tensor a(shape.m, shape.k);
    Tensor b(shape.k, shape.n);
    Tensor c(shape.m, shape.n);
    a.copyFromHost(a_host.data());
    b.copyFromHost(b_host.data());

    gemm(a, b, c);

    const std::vector<float> c_out = c.copyToHost();
    double max_abs_error = 0.0;
    for (std::size_t i = 0; i < c_out.size(); ++i) {
        max_abs_error =
            std::max(max_abs_error,
                     std::abs(static_cast<double>(c_out[i]) - static_cast<double>(c_ref[i])));
    }
    const bool ok = max_abs_error < kMaxAbsError;
    std::printf("  max_abs_error = %.3e  [%s]\n", max_abs_error, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    int failures = 0;
    for (const GemmCase& c : kCases) {
        std::printf("GEMM %d x %d x %d\n", c.m, c.n, c.k);
        if (!runCase(c)) {
            ++failures;
        }
    }
    if (failures > 0) {
        std::printf("FAILED: %d of %zu case(s)\n", failures, sizeof(kCases) / sizeof(kCases[0]));
        return 1;
    }
    std::printf("All GEMM cases passed (max_abs_error < 1e-5)\n");
    return 0;
}
