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

## Run

```bash
./build/main
```

## Tests

```bash
ctest --test-dir build --output-on-failure
```
