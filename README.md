# gresub

A CMake-based project for CUDA and C++ development.

## Build Instructions

```bash
mkdir build
cd build
cmake ..
make
```

Note: The project is configured for CUDA compute capability 7.5. To change this for your GPU, modify the `CMAKE_CUDA_ARCHITECTURES` value in CMakeLists.txt before building.

## Run

```bash
./bin/gresub
```