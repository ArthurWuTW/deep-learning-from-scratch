# deep-learning-from-scratch

A C++ project for implementing deep learning from scratch.

## Project Structure

```
.
├── CMakeLists.txt
├── src/            # Main source code
├── include/        # Public headers
├── examples/       # (removed)
├── tests/          # CTest unit tests
├── docs/           # Documentation
└── third_party/    # External dependencies
```

## Requirements

- CMake >= 3.16
- C++17 compatible compiler (GCC, Clang, MSVC)

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The target GPU is selected with `-DCUDA_TARGET_GPU=<auto|rtx4060ti|dgxspark>`:

| Value       | Target                          |
|-------------|---------------------------------|
| `auto`      | detect local GPU (falls back to `sm_80` without a GPU) |
| `rtx4060ti` | NVIDIA GeForce RTX 4060 Ti (`sm_89`) |
| `dgxspark`  | NVIDIA DGX Spark / GB10 (`sm_121`) (default) |

Example: `cmake -S . -B build -DCUDA_TARGET_GPU=dgxspark`

An explicit `-DCMAKE_CUDA_ARCHITECTURES=<sm_XX>` always takes precedence.

## Run

```bash
./build/main
```

## Tests

```bash
ctest --test-dir build --output-on-failure
```
