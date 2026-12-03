#pragma once

#include <cstddef>
#include <string>
#include <vector>

// MNIST dataset loaded from the raw idx binary files (big-endian headers).
// Images: num_images x 784, row-major, normalized to [0, 1].
// Labels: num_images integer class indices in [0, 9].
class MnistDataset {
public:
    static constexpr int kPixels = 28 * 28;

    // Reads and validates both idx files. Throws std::runtime_error on I/O
    // or format errors.
    static MnistDataset load(const std::string& images_path, const std::string& labels_path);

    int numImages() const { return static_cast<int>(m_labels.size()); }
    const std::vector<float>& images() const { return m_images; }
    const std::vector<int>& labels() const { return m_labels; }

private:
    std::vector<float> m_images;  // num_images * kPixels
    std::vector<int> m_labels;    // num_images
};
