# C and C++

The library builds to a normal native library, shared or static, with two headers:
`chess_corners.h`, a stable C interface, and `chess_corners.hpp`, a thin C++17 wrapper around it
with `std::vector`, exceptions and automatic cleanup. C++ has no binary interface that all
compilers share, so the library exports C only, and the wrapper is compiled into your program.

## Installing

Building needs `cargo` ([rustup](https://rustup.rs)) and CMake 3.20 or newer.

**From a git tag (`FetchContent`).** CMake downloads the release and builds
it while it configures your project:

```cmake
include(FetchContent)
FetchContent_Declare(chess-corners
  GIT_REPOSITORY https://github.com/VitalyVorobyev/chess-corners-rs
  GIT_TAG v3.0.0
  SOURCE_SUBDIR crates/chess-corners-capi)
FetchContent_MakeAvailable(chess-corners)
```

Add `set(BUILD_SHARED_LIBS ON)` before it for a shared library.

**As an installed package (`find_package`).** Build and install it once:

```sh
git clone --branch v3.0.0 --depth 1 \
    https://github.com/VitalyVorobyev/chess-corners-rs
cmake -S chess-corners-rs/crates/chess-corners-capi -B build \
    -DCMAKE_INSTALL_PREFIX=$HOME/chess-corners
cmake --build build
cmake --install build
```

Then give your project `-DCMAKE_PREFIX_PATH=$HOME/chess-corners` and write:

```cmake
find_package(chess-corners CONFIG REQUIRED)
```

Both ways give the same target to link, which brings the headers along:

```cmake
add_executable(detect detect.cpp)
target_compile_features(detect PRIVATE cxx_std_17)   # the C++ header is C++17
target_link_libraries(detect PRIVATE chess-corners::chess-corners)
```

**Without CMake in your project.** The installed package has a `pkg-config` module:

```sh
cc detect.c $(pkg-config --cflags --libs chess-corners) -o detect
```

## The C++ wrapper

Take a `Config` preset and call `detect`. The image is 8-bit gray, row by row,
`width * height` bytes.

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
        chess_corners::Config config = chess_corners::Config::balanced();

        std::vector<chess_corners::Corner> corners =
            chess_corners::detect(pixels, width, height, config);

        for (const chess_corners::Corner& c : corners) {
            if (c.has_orientation) {
                std::printf(
                    "(%.2f, %.2f) response=%.3f  "
                    "axis0=%.3f rad (se %.3f)  axis1=%.3f rad (se %.3f)\n",
                    c.x, c.y, c.response,
                    c.axes[0].angle, c.axes[0].fit_std_error,
                    c.axes[1].angle, c.axes[1].fit_std_error);
            } else {
                std::printf("(%.2f, %.2f) response=%.3f  (orientation skipped)\n",
                            c.x, c.y, c.response);
            }
        }
    } catch (const chess_corners::Error& err) {
        std::fprintf(stderr, "detection failed (status %d): %s\n",
                     static_cast<int>(err.status()), err.what());
        return 1;
    }
    return 0;
}
```

The presets are `fast()`, `balanced()` and `thorough()`;
[Which config do I need?](using-the-detector.md#which-config-do-i-need) says which one fits.
The fields of a `Config` are public, so a preset can be changed before
detection:

```cpp
config.threshold = 100.0f;                 // cluttered background
config.orientation = CC_ORIENTATION_NONE;  // the axes are not used
```

There is nothing to free. An error is a `chess_corners::Error`, whose `what()` describes it
and whose `status()` is the `cc_status` below. If the pixels are not in a `std::vector`, pass a
`const std::uint8_t*` instead.

### A sequence of images

For video, or for images with padded rows, create a `Detector` once. It keeps its
buffers between images, whatever their size:

```cpp
chess_corners::Detector detector(chess_corners::Config::fast());

while (next_frame(frame)) {
    // `stride` is the distance in bytes between two rows; leave it out when
    // the rows have no padding. An OpenCV image has it in `mat.step`.
    auto corners =
        detector.detect(frame.data, frame.width, frame.height, frame.stride);

    // Only a part of the image; the coordinates stay those of the full image.
    auto in_roi = detector.detect(frame.data, frame.width, frame.height,
                                  chess_corners::Roi{100, 80, 400, 300}, frame.stride);
}
```

A `Detector` can be moved but not copied. [Region of interest](using-the-detector.md#region-of-interest)
says which corners an ROI returns.

## The C interface

Build a `cc_config`, call `cc_detect_u8`, read the result, and free it:

```c
#include "chess_corners.h"

#include <stdint.h>
#include <stdio.h>

int main(void) {
    uint32_t width = /* image width  */;
    uint32_t height = /* image height */;
    const uint8_t *pixels = /* width * height grayscale bytes */;

    cc_config cfg = cc_config_balanced();  /* or cc_config_fast(), ... */

    cc_result result;
    cc_status status = cc_detect_u8(pixels, width, height, &cfg, &result);
    if (status != CC_OK) {
        /* On any error status, *out is left untouched: nothing to free. */
        fprintf(stderr, "detection failed: %s\n", cc_status_str(status));
        return 1;
    }

    for (size_t i = 0; i < result.len; ++i) {
        const cc_corner *c = &result.corners[i];
        printf("(%.2f, %.2f) response=%.3f\n", c->x, c->y, c->response);
        /* c->axes[0..1] are valid only when c->has_orientation == 1. */
    }

    /* The library owns result.corners. Release it exactly once. */
    cc_result_free(&result);
    return 0;
}
```

Who owns what:

- On `CC_OK`, `result` owns an array of corners. Release it with `cc_result_free`. Calling that
  twice does no harm: the first call sets `corners` to null and `len` to zero.
- On any other status, `result` is left untouched, so there is nothing to free.
- The text from `cc_status_str` is static. Do not free it.

For a sequence of images, use a detector handle instead of `cc_detect_u8`:

```c
cc_detector *detector = NULL;
cc_status status = cc_detector_create(&cfg, &detector);  /* copies cfg */

/* For each image; a stride of 0 means that the rows have no padding. */
status = cc_detector_detect_u8(detector, pixels, width, height, stride, &result);
/* ... read result ... */
cc_result_free(&result);

cc_detector_destroy(detector);
```

`cc_detector_detect_u8_roi` takes the bounds `x0, y0, x1, y1` before `&result` and
searches only there. A stride below the width is `CC_ERR_DIMENSION_MISMATCH`, and
an empty ROI is `CC_ERR_INVALID_ROI`. A result does not depend on the handle: free
it with `cc_result_free`, before or after `cc_detector_destroy`.

Use the handle for padded rows and for a region of interest. It is hardly faster than
`cc_detect_u8`: keeping the buffers saves 2 to 3% per frame, 0.36 instead of 0.37 ms
for `testimages/mid.png` resized to 640×480 and 3.3 instead of 3.4 ms for
`testimages/large.png` resized to 1920×1080 (`cc_config_balanced()`, Apple M4 Pro).

## Configuration fields

`cc_config`, and with it the C++ `Config`, holds the settings of the
[configuration reference](using-the-detector.md#configuration-reference). Start from a preset and
set only what you need:

| Field | Values |
|---|---|
| `threshold` | an absolute floor on the response, `>= 0` |
| `scale` | `CC_SCALE_HALF`, `_FULL`, `_DOUBLE`, `_TRIPLE`, `_QUADRUPLE` |
| `refiner` | `CC_IMAGE_REFINER_SADDLE_POINT`, or `CC_IMAGE_REFINER_NONE` for the center of mass of the response |
| `refiner_radius` | half-size of the refiner's window in pixels, `1` to `255`; ignored without a refiner |
| `on_reject` | `CC_ON_REJECT_DROP` or `CC_ON_REJECT_KEEP_CENTER_OF_MASS`; no effect without a refiner |
| `orientation` | `CC_ORIENTATION_RING_FIT`, `_DISK_FIT`, or `_NONE` |

An unknown tag in any field, or a number out of range, is `CC_ERR_INVALID_CONFIG`. This
includes a `cc_config` filled with zeros, because no scale is zero.

## Corner fields

`cc_corner`, and with it the C++ `Corner`, has the fields described in
[What a corner contains](using-the-detector.md#what-a-corner-contains), and
`has_orientation` in addition. With `CC_ORIENTATION_NONE` it is `0`, and both `axes` are filled
with zeros. Check it before you read them.

## Threads

The library has no global state. You can call `cc_detect_u8` from several threads without
locking. A `cc_detector`, or a C++ `Detector`, serves one thread at a time, so give each thread
its own.

## Version check

A header of one version with the library of another would read the wrong memory. The C++
wrapper compares the two and throws `std::runtime_error` if they do not match: in the function
`detect`, and when a `Detector` is created. `chess_corners::check_abi()` does the same at a time
of your choice.
In C, compare `cc_abi_version()` with the number that you built against, 11 in 3.0, and stop if they
differ.
