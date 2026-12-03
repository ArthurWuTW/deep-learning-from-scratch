#include "mnist.h"

#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace {

// The idx headers are big-endian. Assemble the value byte by byte so the
// result is correct on any host endianness (byte-swap on little-endian).
uint32_t readU32BE(std::ifstream& in, const char* what) {
    uint8_t buf[4];
    in.read(reinterpret_cast<char*>(buf), sizeof(buf));
    if (!in) {
        throw std::runtime_error(std::string("MNIST: failed to read ") + what);
    }
    return (static_cast<uint32_t>(buf[0]) << 24) | (static_cast<uint32_t>(buf[1]) << 16) |
           (static_cast<uint32_t>(buf[2]) << 8) | static_cast<uint32_t>(buf[3]);
}

}  // namespace

MnistDataset MnistDataset::load(const std::string& images_path, const std::string& labels_path) {
    std::ifstream images(images_path, std::ios::binary);
    if (!images) {
        throw std::runtime_error("MNIST: cannot open " + images_path);
    }
    std::ifstream labels(labels_path, std::ios::binary);
    if (!labels) {
        throw std::runtime_error("MNIST: cannot open " + labels_path);
    }

    // Image header: magic 2051, count, rows, cols (all big-endian).
    if (readU32BE(images, "image magic") != 2051) {
        throw std::runtime_error("MNIST: bad image magic number");
    }
    const uint32_t num_images = readU32BE(images, "image count");
    const uint32_t rows = readU32BE(images, "image rows");
    const uint32_t cols = readU32BE(images, "image cols");
    if (rows != 28 || cols != 28) {
        throw std::runtime_error("MNIST: expected 28x28 images");
    }

    // Label header: magic 2049, count (all big-endian).
    if (readU32BE(labels, "label magic") != 2049) {
        throw std::runtime_error("MNIST: bad label magic number");
    }
    const uint32_t num_labels = readU32BE(labels, "label count");
    if (num_labels != num_images) {
        throw std::runtime_error("MNIST: image/label count mismatch");
    }

    const std::size_t pixels = static_cast<std::size_t>(rows) * cols;
    const std::size_t total = static_cast<std::size_t>(num_images) * pixels;

    std::vector<uint8_t> raw(total);
    images.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(total));
    if (!images) {
        throw std::runtime_error("MNIST: failed to read image pixels");
    }

    std::vector<uint8_t> raw_labels(num_images);
    labels.read(reinterpret_cast<char*>(raw_labels.data()),
                static_cast<std::streamsize>(num_images));
    if (!labels) {
        throw std::runtime_error("MNIST: failed to read labels");
    }

    MnistDataset dataset;
    dataset.m_images.resize(total);
    for (std::size_t i = 0; i < total; ++i) {
        dataset.m_images[i] = static_cast<float>(raw[i]) / 255.0f;
    }
    dataset.m_labels.resize(num_images);
    for (uint32_t i = 0; i < num_images; ++i) {
        dataset.m_labels[i] = raw_labels[i];
    }
    return dataset;
}
