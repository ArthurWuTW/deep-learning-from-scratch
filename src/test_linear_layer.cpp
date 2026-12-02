#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "linear_layer.h"
#include "tensor.h"

#ifndef LINEAR_DATA_DIR
#define LINEAR_DATA_DIR "tests/data/linear_layer"
#endif

namespace {

struct LinearCase {
    int batch;
    int in_features;
    int out_features;
};

// Must match SHAPES in scripts/generate_linear_reference.py.
// Covers MNIST scale and non-tile-aligned (odd) dimensions.
const LinearCase kCases[] = {
    {64, 784, 256},
    {65, 785, 257},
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

std::string caseDir(const LinearCase& c) {
    return std::string(LINEAR_DATA_DIR) + "/b" + std::to_string(c.batch) + "_in" +
           std::to_string(c.in_features) + "_out" + std::to_string(c.out_features);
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

bool runCase(const LinearCase& shape) {
    const std::string dir = caseDir(shape);
    std::vector<float> x_host, w_host, b_host, dy_host;
    std::vector<float> y_ref, dx_ref, dw_ref, db_ref;
    if (!loadBin(dir + "/x.bin", x_host) || !loadBin(dir + "/w.bin", w_host) ||
        !loadBin(dir + "/b.bin", b_host) || !loadBin(dir + "/dy.bin", dy_host) ||
        !loadBin(dir + "/y_ref.bin", y_ref) || !loadBin(dir + "/dx_ref.bin", dx_ref) ||
        !loadBin(dir + "/dw_ref.bin", dw_ref) || !loadBin(dir + "/db_ref.bin", db_ref)) {
        std::printf("  [FAIL] missing reference .bin in %s (run scripts/generate_linear_reference.py)\n",
                    dir.c_str());
        return false;
    }
    if (x_host.size() != static_cast<std::size_t>(shape.batch) * shape.in_features ||
        w_host.size() != static_cast<std::size_t>(shape.in_features) * shape.out_features ||
        b_host.size() != static_cast<std::size_t>(shape.out_features) ||
        dy_host.size() != static_cast<std::size_t>(shape.batch) * shape.out_features ||
        y_ref.size() != static_cast<std::size_t>(shape.batch) * shape.out_features ||
        dx_ref.size() != static_cast<std::size_t>(shape.batch) * shape.in_features ||
        dw_ref.size() != static_cast<std::size_t>(shape.in_features) * shape.out_features ||
        db_ref.size() != static_cast<std::size_t>(shape.out_features)) {
        std::printf("  [FAIL] reference .bin size mismatch\n");
        return false;
    }

    LinearLayer layer(shape.in_features, shape.out_features);
    Tensor w(shape.in_features, shape.out_features);
    Tensor b(1, shape.out_features);
    w.copyFromHost(w_host.data());
    b.copyFromHost(b_host.data());
    layer.setWeight(w);
    layer.setBias(b);

    Tensor x(shape.batch, shape.in_features);
    x.copyFromHost(x_host.data());
    const Tensor y = layer.forward(x);

    Tensor dy(shape.batch, shape.out_features);
    dy.copyFromHost(dy_host.data());
    const Tensor dx = layer.backward(dy);

    bool ok = true;
    ok = check("Y", y.copyToHost(), y_ref) && ok;
    ok = check("dX", dx.copyToHost(), dx_ref) && ok;
    ok = check("dW", layer.weightGrad().copyToHost(), dw_ref) && ok;
    ok = check("db", layer.biasGrad().copyToHost(), db_ref) && ok;
    return ok;
}

// He init sanity check: W in U(-sqrt(1/fan_in), sqrt(1/fan_in)), b = 0.
bool checkHeInit() {
    const int in_features = 784;
    const int out_features = 256;
    LinearLayer layer(in_features, out_features);
    const float limit = std::sqrt(1.0f / static_cast<float>(in_features));
    const std::vector<float> w = layer.weight().copyToHost();
    const std::vector<float> b = layer.bias().copyToHost();
    bool ok = !w.empty() && !b.empty();
    for (float v : w) {
        ok = ok && (v >= -limit && v <= limit);
    }
    for (float v : b) {
        ok = ok && (v == 0.0f);
    }
    std::printf("    He init (W in U(-%.4f, %.4f), b = 0): [%s]\n", limit, limit,
                ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    int failures = 0;
    std::printf("LinearLayer He initialization\n");
    if (!checkHeInit()) {
        ++failures;
    }
    for (const LinearCase& c : kCases) {
        std::printf("LinearLayer batch=%d in=%d out=%d\n", c.batch, c.in_features, c.out_features);
        if (!runCase(c)) {
            ++failures;
        }
    }
    if (failures > 0) {
        std::printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("All LinearLayer checks passed (max_abs_error < 1e-5)\n");
    return 0;
}
