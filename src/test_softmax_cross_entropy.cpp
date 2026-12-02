#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "softmax_cross_entropy.h"
#include "tensor.h"

#ifndef SOFTMAX_CE_DATA_DIR
#define SOFTMAX_CE_DATA_DIR "tests/data/softmax_cross_entropy"
#endif

namespace {

struct SoftmaxCeCase {
    int batch;
    int classes;
};

// Must match SHAPES in scripts/generate_softmax_cross_entropy_reference.py.
// Covers MNIST scale and non-tile-aligned (odd) dimensions.
const SoftmaxCeCase kCases[] = {
    {64, 10},
    {65, 11},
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

std::string caseDir(const SoftmaxCeCase& c) {
    return std::string(SOFTMAX_CE_DATA_DIR) + "/b" + std::to_string(c.batch) + "_c" +
           std::to_string(c.classes);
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
    std::printf("    %-5s max_abs_error = %.3e  [%s]\n", name, err, ok ? "PASS" : "FAIL");
    return ok;
}

bool runCase(const SoftmaxCeCase& shape) {
    const std::string dir = caseDir(shape);
    std::vector<float> z_host, y_host;
    std::vector<float> p_ref, loss_ref, dz_ref;
    if (!loadBin(dir + "/z.bin", z_host) || !loadBin(dir + "/y.bin", y_host) ||
        !loadBin(dir + "/p_ref.bin", p_ref) || !loadBin(dir + "/loss_ref.bin", loss_ref) ||
        !loadBin(dir + "/dz_ref.bin", dz_ref)) {
        std::printf("  [FAIL] missing reference .bin in %s "
                    "(run scripts/generate_softmax_cross_entropy_reference.py)\n",
                    dir.c_str());
        return false;
    }
    if (z_host.size() != static_cast<std::size_t>(shape.batch) * shape.classes ||
        y_host.size() != static_cast<std::size_t>(shape.batch) ||
        p_ref.size() != static_cast<std::size_t>(shape.batch) * shape.classes ||
        loss_ref.size() != 1 ||
        dz_ref.size() != static_cast<std::size_t>(shape.batch) * shape.classes) {
        std::printf("  [FAIL] reference .bin size mismatch\n");
        return false;
    }

    SoftmaxCrossEntropy loss;
    Tensor z(shape.batch, shape.classes);
    z.copyFromHost(z_host.data());
    Tensor y(shape.batch, 1);
    y.copyFromHost(y_host.data());
    const Tensor p = loss.forward(z, y);
    const Tensor dz = loss.backward();

    bool ok = true;
    ok = check("P", p.copyToHost(), p_ref) && ok;
    ok = check("loss", loss.loss().copyToHost(), loss_ref) && ok;
    ok = check("dZ", dz.copyToHost(), dz_ref) && ok;
    return ok;
}

}  // namespace

int main() {
    int failures = 0;
    for (const SoftmaxCeCase& c : kCases) {
        std::printf("SoftmaxCrossEntropy batch=%d classes=%d\n", c.batch, c.classes);
        if (!runCase(c)) {
            ++failures;
        }
    }
    if (failures > 0) {
        std::printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("All SoftmaxCrossEntropy checks passed (max_abs_error < 1e-5)\n");
    return 0;
}
