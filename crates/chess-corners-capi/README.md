# chess-corners-capi

Stable C ABI for the [`chess-corners`](../chess-corners) chessboard-corner
detector, packaged as a normal native library (shared or static) with a
CMake package config and a pkg-config file. A thin, header-only C++17
wrapper (`chess_corners.hpp`) sits on top of the flat C header
(`chess_corners.h`) for idiomatic `std::vector` / exception-based usage;
every call marshals straight through to the C ABI, so the two layers
cannot drift.

This crate is not published to crates.io — it ships to C/C++ consumers
via CMake or pkg-config, not `cargo add`.

## Install

**CMake**, from a git tag; it needs `cargo` and CMake 3.20 or newer:

```cmake
include(FetchContent)
FetchContent_Declare(chess-corners
  GIT_REPOSITORY https://github.com/VitalyVorobyev/chess-corners-rs
  GIT_TAG v3.0.0
  SOURCE_SUBDIR crates/chess-corners-capi)
FetchContent_MakeAvailable(chess-corners)

add_executable(detect detect.cpp)
target_compile_features(detect PRIVATE cxx_std_17)
target_link_libraries(detect PRIVATE chess-corners::chess-corners)
```

An installed copy is found with `find_package(chess-corners CONFIG REQUIRED)`;
[book §10.2](../../book/src/part-10-cpp-bindings.md#102-installing) says how to install one.

**pkg-config:** for non-CMake build systems, a `chess-corners` module is
installed alongside the library:

```sh
cc detect.c $(pkg-config --cflags --libs chess-corners) -o detect
```

## C++ example

```cpp
#include "chess_corners.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    std::uint32_t width = /* image width  */;
    std::uint32_t height = /* image height */;
    std::vector<std::uint8_t> pixels = /* width * height grayscale bytes */;

    try {
        std::vector<chess_corners::Corner> corners =
            chess_corners::detect(pixels, width, height, chess_corners::Config::balanced());
        std::printf("detected %zu corners\n", corners.size());
    } catch (const chess_corners::Error& err) {
        std::fprintf(stderr, "detection failed (status %d): %s\n",
                     static_cast<int>(err.status()), err.what());
        return 1;
    }
    return 0;
}
```

`balanced()` is for chessboard squares of 7 px and more, PuzzleBoard squares of
20 px and more, and ChArUco squares of 40 px and more.
[Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need)
lists the other cases.

A complete, buildable version of this example (self-contained, no
image-decode dependency) lives at
[`examples/cpp/detect.cpp`](examples/cpp/detect.cpp).

For video, padded rows or a region of interest, create a
`chess_corners::Detector` once and call its `detect` for each image
(`cc_detector_create` and `cc_detector_detect_u8` in C). It keeps its buffers
between images.

See [book Part X: C++ bindings](../../book/src/part-10-cpp-bindings.md)
for the full guide — ownership rules, presets, error handling, and the
ABI-version safety check.

## License

MIT
