#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "sgd.h"
#include "tensor.h"

#ifndef SGD_DATA_DIR
#define SGD_DATA_DIR "tests/data/sgd"
#endif

namespace {

struct SgdCase {
    int dim;
};

// Must match DIMS in scripts/generate_sgd_reference.py.
// Second case covers a non-tile-aligned (odd) dimension.
const SgdCase kCases[] = {
    {256},
    {257},
};

// Must match LR / MOMENTUM / STEPS in scripts/generate_sgd_reference.py.
constexpr float kLr = 0.01f;
constexpr float kMomentum = 0.9f;
constexpr int kSteps = 3;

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

std::string caseDir(const SgdCase& c) {
    return std::string(SGD_DATA_DIR) + "/d" + std::to_string(c.dim);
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

bool check(const std::string& name, const std::vector<float>& out, const std::vector<float>& ref) {
    const double err = maxAbsError(out, ref);
    const bool ok = err < kMaxAbsError;
    std::printf("    %-12s max_abs_error = %.3e  [%s]\n", name.c_str(), err, ok ? "PASS" : "FAIL");
    return ok;
}

// Runs kSteps updates of one optimizer variant and checks the parameter
// after every step (momentum state must persist across steps).
bool runVariant(const std::string& name, const std::vector<float>& w0_host,
                const std::vector<float>& dw_host, const std::vector<std::vector<float>>& refs,
                int dim, float momentum) {
    SGD sgd(kLr, momentum);
    Tensor w(dim, 1);
    w.copyFromHost(w0_host.data());
    Tensor dw(dim, 1);
    dw.copyFromHost(dw_host.data());

    bool ok = true;
    for (int step = 1; step <= kSteps; ++step) {
        sgd.update(w, dw);
        const std::string label = name + " step " + std::to_string(step);
        ok = check(label, w.copyToHost(), refs[step - 1]) && ok;
    }
    return ok;
}

bool runCase(const SgdCase& shape) {
    const std::string dir = caseDir(shape);
    std::vector<float> w0_host, dw_host;
    std::vector<std::vector<float>> plain_refs(kSteps), mom_refs(kSteps);
    if (!loadBin(dir + "/w0.bin", w0_host) || !loadBin(dir + "/dw.bin", dw_host)) {
        std::printf("  [FAIL] missing reference .bin in %s (run scripts/generate_sgd_reference.py)\n",
                    dir.c_str());
        return false;
    }
    for (int step = 1; step <= kSteps; ++step) {
        if (!loadBin(dir + "/w" + std::to_string(step) + "_ref.bin", plain_refs[step - 1]) ||
            !loadBin(dir + "/w" + std::to_string(step) + "_mom_ref.bin", mom_refs[step - 1])) {
            std::printf("  [FAIL] missing reference .bin in %s (run scripts/generate_sgd_reference.py)\n",
                        dir.c_str());
            return false;
        }
    }
    if (w0_host.size() != static_cast<std::size_t>(shape.dim) ||
        dw_host.size() != static_cast<std::size_t>(shape.dim)) {
        std::printf("  [FAIL] reference .bin size mismatch\n");
        return false;
    }

    bool ok = true;
    ok = runVariant("plain", w0_host, dw_host, plain_refs, shape.dim, 0.0f) && ok;
    ok = runVariant("momentum", w0_host, dw_host, mom_refs, shape.dim, kMomentum) && ok;
    return ok;
}

}  // namespace

int main() {
    int failures = 0;
    for (const SgdCase& c : kCases) {
        std::printf("SGD dim=%d (lr=%.2f, momentum=%.1f, %d steps)\n", c.dim, kLr, kMomentum,
                    kSteps);
        if (!runCase(c)) {
            ++failures;
        }
    }
    if (failures > 0) {
        std::printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("All SGD checks passed (max_abs_error < 1e-5)\n");
    return 0;
}
