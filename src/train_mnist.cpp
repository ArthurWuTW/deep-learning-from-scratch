#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "linear_layer.h"
#include "mnist.h"
#include "relu.h"
#include "sgd.h"
#include "softmax_cross_entropy.h"
#include "tensor.h"

#ifndef MNIST_DATA_DIR
#define MNIST_DATA_DIR "data/mnist"
#endif

#ifndef MODEL_DIR
#define MODEL_DIR "models/mnist"
#endif

namespace {

constexpr int kInput = 784;
constexpr int kHidden = 256;
constexpr int kClasses = 10;
constexpr int kBatch = 64;
constexpr int kDefaultEpochs = 10;
constexpr float kLearningRate = 0.1f;
constexpr float kMomentum = 0.9f;
constexpr float kMinTestAccuracy = 0.975f;
constexpr unsigned kSeed = 42;

float readLoss(const SoftmaxCrossEntropy& loss_fn) {
    return loss_fn.loss().copyToHost().front();
}

// Saves a tensor as raw little-endian FP32 (project .bin convention).
bool saveTensor(const Tensor& t, const std::string& path) {
    const std::vector<float> host = t.copyToHost();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(host.data()),
              static_cast<std::streamsize>(host.size() * sizeof(float)));
    return out.good();
}

// Copies dataset rows indices[first + i] into x (count x 784) and the
// matching labels into y (count x 1).
void copyBatch(const MnistDataset& dataset, const std::vector<int>& indices, int first, int count,
               Tensor& x, Tensor& y) {
    std::vector<float> x_host(static_cast<std::size_t>(count) * kInput);
    std::vector<float> y_host(count);
    for (int i = 0; i < count; ++i) {
        const int idx = indices[first + i];
        std::copy(dataset.images().begin() + static_cast<std::size_t>(idx) * kInput,
                  dataset.images().begin() + static_cast<std::size_t>(idx + 1) * kInput,
                  x_host.begin() + static_cast<std::size_t>(i) * kInput);
        y_host[i] = static_cast<float>(dataset.labels()[idx]);
    }
    x.copyFromHost(x_host.data());
    y.copyFromHost(y_host.data());
}

// Test-set accuracy: forward in chunks, argmax of the logits vs. the label.
float evaluate(LinearLayer& fc1, ReLU& relu, LinearLayer& fc2, const MnistDataset& dataset) {
    constexpr int kEvalBatch = 1000;
    int correct = 0;
    for (int offset = 0; offset < dataset.numImages(); offset += kEvalBatch) {
        const int count = std::min(kEvalBatch, dataset.numImages() - offset);
        Tensor x(count, kInput);
        std::vector<float> x_host(static_cast<std::size_t>(count) * kInput);
        for (int i = 0; i < count; ++i) {
            const int idx = offset + i;
            std::copy(dataset.images().begin() + static_cast<std::size_t>(idx) * kInput,
                      dataset.images().begin() + static_cast<std::size_t>(idx + 1) * kInput,
                      x_host.begin() + static_cast<std::size_t>(i) * kInput);
        }
        x.copyFromHost(x_host.data());

        const Tensor h1 = fc1.forward(x);
        const Tensor h2 = relu.forward(h1);
        const Tensor logits = fc2.forward(h2);
        const std::vector<float> l = logits.copyToHost();
        for (int i = 0; i < count; ++i) {
            int pred = 0;
            for (int c = 1; c < kClasses; ++c) {
                if (l[static_cast<std::size_t>(i) * kClasses + c] >
                    l[static_cast<std::size_t>(i) * kClasses + pred]) {
                    pred = c;
                }
            }
            if (pred == dataset.labels()[offset + i]) {
                ++correct;
            }
        }
    }
    return static_cast<float>(correct) / static_cast<float>(dataset.numImages());
}

}  // namespace

int main(int argc, char** argv) {
    int epochs = kDefaultEpochs;
    if (argc > 1) {
        epochs = std::atoi(argv[1]);
        if (epochs <= 0) {
            std::cerr << "usage: train_mnist [num_epochs]\n";
            return 1;
        }
    }

    const MnistDataset train =
        MnistDataset::load(std::string(MNIST_DATA_DIR) + "/train-images-idx3-ubyte",
                           std::string(MNIST_DATA_DIR) + "/train-labels-idx1-ubyte");
    const MnistDataset test =
        MnistDataset::load(std::string(MNIST_DATA_DIR) + "/t10k-images-idx3-ubyte",
                           std::string(MNIST_DATA_DIR) + "/t10k-labels-idx1-ubyte");

    std::cout << "MNIST: " << train.numImages() << " train, " << test.numImages() << " test\n";
    std::cout << "Model: Linear(784, 256) -> ReLU -> Linear(256, 10) -> SoftmaxCE\n";
    std::cout << "SGD lr=" << kLearningRate << " momentum=" << kMomentum << ", batch=" << kBatch
              << ", epochs=" << epochs << "\n";

    LinearLayer fc1(kInput, kHidden);
    ReLU relu;
    LinearLayer fc2(kHidden, kClasses);
    SoftmaxCrossEntropy loss_fn;
    SGD sgd(kLearningRate, kMomentum);

    std::vector<int> indices(train.numImages());
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rng(kSeed);

    std::cout << "initial test accuracy: " << 100.0 * evaluate(fc1, relu, fc2, test) << "%\n";

    float test_accuracy = 0.0f;
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(indices.begin(), indices.end(), rng);

        const auto start = std::chrono::steady_clock::now();
        double epoch_loss = 0.0;
        int num_batches = 0;
        for (int offset = 0; offset < train.numImages(); offset += kBatch) {
            const int count = std::min(kBatch, train.numImages() - offset);
            Tensor x(count, kInput);
            Tensor y(count, 1);
            copyBatch(train, indices, offset, count, x, y);

            // Forward: Linear -> ReLU -> Linear -> SoftmaxCE (mean loss).
            const Tensor h1 = fc1.forward(x);
            const Tensor h2 = relu.forward(h1);
            const Tensor logits = fc2.forward(h2);
            loss_fn.forward(logits, y);

            // Backward.
            const Tensor dlogits = loss_fn.backward();
            const Tensor dh2 = fc2.backward(dlogits);
            const Tensor dh1 = relu.backward(dh2);
            fc1.backward(dh1);

            // SGD step.
            sgd.update(fc1.weight(), fc1.weightGrad());
            sgd.update(fc1.bias(), fc1.biasGrad());
            sgd.update(fc2.weight(), fc2.weightGrad());
            sgd.update(fc2.bias(), fc2.biasGrad());

            // Zero grad.
            fc1.zeroGrad();
            fc2.zeroGrad();

            const float batch_loss = readLoss(loss_fn);
            if (!std::isfinite(batch_loss)) {
                std::cerr << "NaN/Inf loss at epoch " << epoch << ", batch " << num_batches
                          << "\n";
                return 1;
            }
            epoch_loss += batch_loss;
            ++num_batches;
        }
        const auto end = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(end - start).count();
        const float mean_loss = static_cast<float>(epoch_loss / num_batches);
        test_accuracy = evaluate(fc1, relu, fc2, test);
        std::cout << "epoch " << epoch << "/" << epochs << ": avg loss " << mean_loss
                  << ", test acc " << 100.0 * test_accuracy << "% (" << seconds << "s)\n";
    }

    std::filesystem::create_directories(MODEL_DIR);
    if (!saveTensor(fc1.weight(), std::string(MODEL_DIR) + "/fc1_weight.bin") ||
        !saveTensor(fc1.bias(), std::string(MODEL_DIR) + "/fc1_bias.bin") ||
        !saveTensor(fc2.weight(), std::string(MODEL_DIR) + "/fc2_weight.bin") ||
        !saveTensor(fc2.bias(), std::string(MODEL_DIR) + "/fc2_bias.bin")) {
        std::cerr << "failed to save model to " << MODEL_DIR << "\n";
        return 1;
    }
    std::cout << "model saved to " << MODEL_DIR << "/ (fc1_weight, fc1_bias, fc2_weight, "
              << "fc2_bias .bin)\n";

    std::cout << "Final test accuracy: " << 100.0 * test_accuracy << "%\n";
    if (test_accuracy < kMinTestAccuracy) {
        std::cerr << "FAIL: test accuracy " << 100.0 * test_accuracy << "% < "
                  << 100.0 * kMinTestAccuracy << "%\n";
        return 1;
    }
    std::cout << "PASS: test accuracy >= " << 100.0 * kMinTestAccuracy << "%\n";
    return 0;
}
