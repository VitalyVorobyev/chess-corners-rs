# Part X: C++ bindings

The detector core is written in Rust, but most calibration and
robotics codebases that consume chessboard corners are C or C++. This
chapter shows how to call the detector from both languages, what to
install, and the ownership rules that keep the language boundary safe.

## 10.1 Why a C ABI with a thin C++ header

C++ has no stable ABI across compilers, standard-library versions, or
even build flags, so a Rust library cannot hand C++ types across the
link boundary directly. The portable lowest common denominator is a
**C ABI**: flat structs, integer status codes, and explicit ownership.
Every language and every native package manager already knows how to
link against C. Exposing the detector through a C header
(`chess_corners.h`) therefore reaches the widest set of consumers and
keeps the Rust side self-contained — the boundary stays small, stable,
and easy to audit.

A raw C ABI is, by design, spartan: you pass pointers, check an
integer status, and free whatever the library allocated. To recover
C++ ergonomics without giving up that portable core, the package also
ships a header-only C++17 wrapper (`chess_corners.hpp`). It adds
`std::vector` returns, value-type corners, exceptions instead of
status codes, and RAII cleanup — and it carries no detection logic of
its own. Every call marshals straight to the C ABI, so the C++ layer
cannot drift from the C one.

In short:

- **Link from anything** — the C ABI is the universal contract.
- **Write idiomatic C++** — the header adds vectors, exceptions, RAII.
- **Pure Rust build** — no C++ toolchain is required to build the
  library itself.

## 10.2 Installing

The library builds to a normal native library (shared or static) with
a CMake package config and a pkg-config file, so you integrate it the
same way you integrate any C/C++ dependency.

**CMake (`find_package`).** Point `CMAKE_PREFIX_PATH` at the install
prefix and link the imported target:

```cmake
find_package(chess-corners CONFIG REQUIRED)

add_executable(detect detect.cpp)
target_compile_features(detect PRIVATE cxx_std_17)   # the C++ header is C++17
target_link_libraries(detect PRIVATE chess-corners::chess-corners)
```

The imported target carries its own include directories, so both
`chess_corners.h` and `chess_corners.hpp` land on the include path as
soon as you link it.

**pkg-config.** For non-CMake build systems, a `chess-corners`
pkg-config module is installed alongside the library:

```sh
cc detect.c $(pkg-config --cflags --libs chess-corners) -o detect
```

**vcpkg.** An overlay port under `ports/` integrates the library into
vcpkg-based projects. It is not in the vcpkg registry yet, so consume
it as an overlay (`--overlay-ports`) from a vcpkg manifest.

## 10.3 Using the library from C++

Include `chess_corners.hpp`, pick a `Config` preset, and call
`detect`. The image is 8-bit, row-major grayscale — exactly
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

`Config` has the same presets as the other languages: `fast()`, `balanced()`,
`thorough()`, `chess()`, `radon()` and `radon_multiscale()`. `balanced()` is for
chessboard squares of 7 px and more, and ChArUco squares of 40 px and more;
[Which config do I need?](part-02-using-the-detector.md#21-which-config-do-i-need)
lists the other cases. Its fields are public, so a preset can be changed before
detection:

```cpp
config.threshold = 100.0f;                        // cluttered background
config.orientation_method = CC_ORIENTATION_NONE;  // the axes are not used
```

A few things the wrapper does for you:

- **RAII, no manual free.** `detect` returns a `std::vector<Corner>`
  of value-type corners. The heap buffer the C ABI allocated is
  released by an internal guard before `detect` returns — even if
  marshalling throws partway — so there is nothing for you to free.
- **Exceptions instead of status codes.** A non-success status from
  the C ABI becomes a `chess_corners::Error`, whose `what()` is the
  library's own description and whose `status()` returns the
  underlying `cc_status`. Catch `chess_corners::Error` for detection
  failures, or the broader `std::runtime_error` to also catch an ABI
  mismatch (see §10.5).
- **Two `detect` overloads.** The `std::vector<std::uint8_t>` overload
  shown here validates the buffer length for you; a
  `const std::uint8_t*` overload takes a raw pointer plus dimensions
  when you already own the buffer.

### 10.3.1 A sequence of images

For video, or for images with padded rows, create a `Detector` once. It keeps its
buffers between images, whatever their size:

```cpp
chess_corners::Detector detector(chess_corners::Config::fast());

while (next_frame(frame)) {
    // `stride` is the distance in bytes between two rows; leave it out when
    // the rows have no padding. An OpenCV image has it in `mat.step`.
    auto corners = detector.detect(frame.data, frame.width, frame.height, frame.stride);

    // Only a part of the image; the coordinates stay those of the full image.
    auto in_roi = detector.detect(frame.data, frame.width, frame.height,
                                  chess_corners::Roi{100, 80, 400, 300}, frame.stride);
}
```

A `Detector` can be moved but not copied, and it releases its buffers when it goes
out of scope. [§2.8](part-02-using-the-detector.md#28-detecting-inside-a-region-of-interest)
says which corners an ROI returns.

## 10.4 Using the library from plain C

The C path is the same pipeline without the conveniences: you build a
`cc_config`, call `cc_detect_u8`, read the result, and free it.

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

The ownership contract is the part to get right:

- On `CC_OK`, `result` owns a heap-allocated corner array. You must
  release it with `cc_result_free` exactly once. `cc_result_free` is
  null-safe and idempotent — after it runs, `corners` is null and
  `len` is zero.
- On any error status, `*out` is left untouched, so there is nothing
  to free; handle the error and return.
- `cc_status_str` returns a static, NUL-terminated description that
  you must **not** free.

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

## 10.5 Notes

**Reentrancy and threading.** The library has no global state. You can call
`cc_detect_u8` from several threads without locking. A `cc_detector` (and the
C++ `Detector`) serves one thread at a time, so give each thread its own.

**ABI-version guard.** The library reports its ABI revision through
`cc_abi_version()`, and the C++ header pins the revision it was
written against (`chess_corners::CHESS_CORNERS_ABI_VERSION`).
`chess_corners::detect` calls `check_abi()` before every detection, and
`Detector` when it is created. It throws `std::runtime_error` on a mismatch, so a header that no longer
matches the linked library fails loudly instead of reading a stale
struct layout. You can also call `chess_corners::check_abi()` once at
startup. In plain C, compare `cc_abi_version()` against the value you
built against and refuse to proceed if they differ.

**Configuration surface.** `cc_config` (and the C++ `Config`) expose every
`DetectorConfig` knob except the localizers' tuning, the saddle-point
refiner's acceptance limits, and the pyramid's minimum level size and
refinement radius, which keep the library defaults.
The fields group by applicability:

- **Both strategies:** `strategy`, `threshold`, `nms_radius`,
  `min_cluster_size`, `orientation_method`, `multiscale` with its
  `pyramid_levels` (`2` to `255`, or `0` for the strategy's preset: three for
  ChESS, two for Radon), `merge_radius`, `upscale_factor`, and
  the image refiner `refiner`: `CC_IMAGE_REFINER_NONE` (`0`, the ChESS
  preset and a zero-initialised `cc_config`) keeps each detector's own
  localizer — the ChESS center of mass, the Radon peak fit — and
  `CC_IMAGE_REFINER_SADDLE_POINT` (every other preset) refines the corners
  of either detector on the image ([Part V](part-05-refiners.md)).
  `refiner_radius` is the half-size of its window in pixels, `1` to `255`,
  or `0` for the default of 2.
- **ChESS only:** `chess_ring` (`CC_CHESS_RING_CANONICAL` for the
  paper's radius-5 ring, or `CC_CHESS_RING_BROAD` for radius-10), and
  `on_refiner_reject`: `CC_ON_REFINER_REJECT_DROP` (`0`, every preset but
  `cc_config_thorough()`, and a zero-initialised `cc_config`) drops a corner the image refiner
  rejects, `CC_ON_REFINER_REJECT_KEEP_CENTER_OF_MASS` gives it, and a
  corner the refiner does not converge on, its center-of-mass position.
- **Radon only:** `ray_radius`, `image_upsample`, `response_blur_radius`,
  and `peak_fit` (`CC_PEAK_FIT_GAUSSIAN` — the Radon default — or
  `CC_PEAK_FIT_PARABOLIC`).

Fields that do not apply are ignored: those of the other `strategy`,
`pyramid_levels` while `multiscale` is `0`, and `refiner_radius` while
`refiner` is `CC_IMAGE_REFINER_NONE`. So it is safe to start from any preset
and set only what you need.

**Upscaling and validation.** `upscale_factor` is `0` to disable
upscaling (the explicit off-state), or `2`/`3`/`4` to bilinearly upscale
the input by that factor before detection; output coordinates are rescaled
back to the input pixel frame. Any other value (including `1`) is rejected
with `CC_ERR_UPSCALE`. An unknown enum tag in any field, or a value that
makes no sense (such as a Radon `threshold` above `1` or a negative
`merge_radius`), is rejected with `CC_ERR_INVALID_CONFIG`. In both cases `cc_detect_u8` returns the status
without allocating a result — invalid configuration never panics or reads
past the struct.

**Config threshold.** `cc_config` carries a single `threshold` field —
just a `float`, with no separate kind tag and no threshold-kind
constants. ChESS reads it as an absolute floor on the raw response
(default `60`; `30` in `thorough` and `chess`); the Radon presets read it as a fraction in `[0, 1]` of
the per-frame maximum (default `0.28`). See [Part III §3.3.1](part-03-chess-detector.md#331-thresholding-and-nms)
and [Part IV §4.4](part-04-radon-detector.md#44-peak-fit-pipeline).

**Corner fields.** `cc_corner` (and the C++ `Corner`) mirror the Rust
`CornerDescriptor`: a subpixel `x`, `y` in full-resolution input
pixels, a raw detector `response`, and two local grid `axes`, each
carrying an `angle` and `fit_std_error`, the standard error of the axis
fit (a fit-quality score, not a calibrated error bound), both in
radians. The polarity convention is identical on every binding:
`axes[0].angle` lies in `[0, π)` and `axes[1].angle` in
`(axes[0].angle, axes[0].angle + π)`, with the counter-clockwise arc
between them crossing a dark sector. The `axes` are valid only when
`has_orientation` is `1` (the default); selecting `CC_ORIENTATION_NONE`
skips the per-corner fit, sets `has_orientation` to `0`, and zeroes
`axes`. The covariance and noise fields, their `Uncertainty` setting and
`cc_estimate_noise_sigma_u8` are deprecated
([Part VIII](part-08-uncertainty.md)). See
[Part I §1.4](part-01-orientation.md#14-the-cornerdescriptor-output)
for the field semantics and
[Part III §3.4](part-03-chess-detector.md#34-corner-descriptors) for
the fit math.

---

Next: [Part XI: Contributing](part-11-contributing.md) — how to file
issues, add tests and datasets, and propose new algorithms.
