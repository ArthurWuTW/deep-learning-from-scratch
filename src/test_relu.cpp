#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "relu.h"
#include "tensor.h"

#ifndef RELU_DATA_DIR
#define RELU_DATA_DIR "tests/data/relu"
#endif

namespace {

struct ReluCase {
    int rows;
    int cols;
};

// Must match SHAPES in scripts/generate_relu_reference.py.
// Covers MNIST scale and non-tile-aligned (odd) dimensions.
const ReluCase kCases[] = {
    {64, 256},
    {65, 257},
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

std::string caseDir(const ReluCase& c) {
    return std::string(RELU_DATA_DIR) + "/r" + std::to_string(c.rows) + "_c" +
           std::to_string(c.cols);
}

double maxAbsError(const std::vector<float>& out, const std::vector<float>& ref) {
    double max_abs_error = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        max_abs_error =
            std::max(max_abs_error,
                     std::abs(static_cast<double>(out[i]) - static_cast<double>(ref[i])));
    }
    return max_abs_error;
}

bool check(const char* name, const std::vector<float>& out, const std::vector<float>& ref) {
    const double err = maxAbsError(out, ref);
    const bool ok = err < kMaxAbsError;
    std::printf("    %-3s max_abs_error = %.3e  [%s]\n", name, err, ok ? "PASS" : "FAIL");
    return ok;
}

bool runCase(const ReluCase& shape) {
    const std::string dir = caseDir(shape);
    std::vector<float> z_host, da_host;
    std::vector<float> a_ref, dz_ref;
    if (!loadBin(dir + "/z.bin", z_host) || !loadBin(dir + "/da.bin", da_host) ||
        !loadBin(dir + "/a_ref.bin", a_ref) || !loadBin(dir + "/dz_ref.bin", dz_ref)) {
        std::printf("  [FAIL] missing reference .bin in %s (run scripts/generate_relu_reference.py)\n",
                    dir.c_str());
        return false;
    }
    if (z_host.size() != static_cast<std::size_t>(shape.rows) * shape.cols ||
        da_host.size() != static_cast<std::size_t>(shape.rows) * shape.cols ||
        a_ref.size() != static_cast<std::size_t>(shape.rows) * shape.cols ||
        dz_ref.size() != static_cast<std::size_t>(shape.rows) * shape.cols) {
        std::printf("  [FAIL] reference .bin size mismatch\n");
        return false;
    }

    ReLU relu;
    Tensor z(shape.rows, shape.cols);
    z.copyFromHost(z_host.data());
    const Tensor a = relu.forward(z);

    Tensor da(shape.rows, shape.cols);
    da.copyFromHost(da_host.data());
    const Tensor dz = relu.backward(da);

    bool ok = true;
    ok = check("A", a.copyToHost(), a_ref) && ok;
    ok = check("dZ", dz.copyToHost(), dz_ref) && ok;
    return ok;
}

}  // namespace

int main() {
    int failures = 0;
    for (const ReluCase& c : kCases) {
        std::printf("ReLU rows=%d cols=%d\n", c.rows, c.cols);
        if (!runCase(c)) {
            ++failures;
        }
    }
    if (failures > 0) {
        std::printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("All ReLU checks passed (max_abs_error < 1e-5)\n");
    return 0;
}
