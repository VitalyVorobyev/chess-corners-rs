#ifndef CHESS_CORNERS_HPP
#define CHESS_CORNERS_HPP

#pragma once

// Header-only C++17 convenience wrapper over the chess-corners C ABI
// (chess_corners.h). It adds RAII ownership of the detector result,
// std::vector returns, value-type corners, and exceptions instead of status
// codes. It contains no detection logic: every call marshals to the C ABI.

#include "chess_corners.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace chess_corners {

/// ABI revision this header was written against.
///
/// Checked against `cc_abi_version()` before each detection (see
/// `check_abi()`); a mismatch means the header and the linked library are
/// incompatible and detection throws rather than reading a stale layout.
inline constexpr std::uint32_t CHESS_CORNERS_ABI_VERSION = 11;

/// One local grid-axis direction with the standard error of its fit.
///
/// `angle` and `fit_std_error` are in radians, matching `cc_axis`.
/// `fit_std_error` is the residual-based least-squares standard error of the
/// axis fit: a fit-quality score (larger is less reliable), not a calibrated
/// error bound.
struct Axis {
    float angle = 0.0f;
    float fit_std_error = 0.0f;
};

/// One detected corner in full-resolution image pixels.
///
/// `axes` follow the joint polarity convention of the C ABI: `axes[0].angle`
/// lies in `[0, pi)` and `axes[1].angle` in `(axes[0].angle, axes[0].angle +
/// pi)`. They are only meaningful when `has_orientation` is `true`; when the
/// orientation fit was skipped (`CC_ORIENTATION_NONE`) `has_orientation` is
/// `false` and `axes` is zeroed.
struct Corner {
    float x = 0.0f;
    float y = 0.0f;
    float response = 0.0f;
    std::array<Axis, 2> axes{};
    bool has_orientation = true;
};

/// Exception thrown when a C entry point returns a non-`CC_OK` status.
///
/// Carries the originating `cc_status` and, as the `what()` message, the
/// library's own `cc_status_str` description. An ABI-version mismatch is
/// reported separately as a plain `std::runtime_error` (it is a linkage fault,
/// not a detection status); both derive from `std::runtime_error`, so a single
/// `catch (const std::runtime_error&)` covers either.
class Error : public std::runtime_error {
public:
    explicit Error(cc_status status)
        : std::runtime_error(describe(status)), status_(status) {}

    /// The underlying C status code.
    [[nodiscard]] cc_status status() const noexcept { return status_; }

private:
    static std::string describe(cc_status status) {
        const char* text = cc_status_str(status);
        return text != nullptr ? std::string(text) : std::string("unknown status");
    }

    cc_status status_;
};

/// Detector configuration: a `cc_config` whose fields are set.
///
/// Start from a preset (`Config::fast()`, `Config::thorough()`, ...) and change
/// the fields your images need; `cc_config` describes them. The
/// default-constructed `Config` is `Config::balanced()`.
struct Config : cc_config {
    Config() noexcept : cc_config(cc_config_default()) {}

    /// Wrap a C-level configuration.
    static Config from_c(const cc_config& c) noexcept { return Config(c); }

    /// The C-level configuration.
    [[nodiscard]] cc_config to_c() const noexcept { return *this; }

    /// Default configuration: `balanced()`.
    static Config default_() noexcept { return Config(); }
    /// Search at half resolution: the fastest level on large images, for
    /// chessboard squares of 14 px and more, ChArUco squares of 80 px and more.
    static Config fast() noexcept { return Config(cc_config_fast()); }
    /// Search at full resolution: the default level, for chessboard squares of
    /// 7 px and more, PuzzleBoard squares of 20 px and more, ChArUco squares of
    /// 40 px and more.
    static Config balanced() noexcept { return Config(cc_config_balanced()); }
    /// Search at double resolution: the slowest level, for chessboard squares
    /// of 5 px and more, ChArUco squares of 20 px and more. It finds smaller
    /// squares; its positions are better only beside markers and dots, and on
    /// small squares.
    static Config thorough() noexcept { return Config(cc_config_thorough()); }

private:
    explicit Config(const cc_config& c) noexcept : cc_config(c) {}
};

/// Throw unless the linked library's ABI matches this header.
///
/// Called automatically by `detect`; exposed so callers can validate linkage
/// explicitly (e.g. at startup). Throws `std::runtime_error` on mismatch.
inline void check_abi() {
    const std::uint32_t lib = cc_abi_version();
    if (lib != CHESS_CORNERS_ABI_VERSION) {
        throw std::runtime_error(
            "chess_corners: ABI version mismatch (header " +
            std::to_string(CHESS_CORNERS_ABI_VERSION) + ", library " +
            std::to_string(lib) + ")");
    }
}

namespace detail {

/// RAII owner of a `cc_result`; frees it (null-safe, idempotent) on scope exit,
/// including during stack unwinding.
class ResultGuard {
public:
    ResultGuard() noexcept : result_{nullptr, 0} {}
    ~ResultGuard() { cc_result_free(&result_); }

    ResultGuard(const ResultGuard&) = delete;
    ResultGuard& operator=(const ResultGuard&) = delete;
    ResultGuard(ResultGuard&&) = delete;
    ResultGuard& operator=(ResultGuard&&) = delete;

    cc_result* ptr() noexcept { return &result_; }
    [[nodiscard]] const cc_result& get() const noexcept { return result_; }

private:
    cc_result result_;
};

/// Copy the corners out of `result`.
inline std::vector<Corner> to_corners(const cc_result& result) {
    std::vector<Corner> corners;
    corners.reserve(result.len);
    for (std::size_t i = 0; i < result.len; ++i) {
        const cc_corner& src = result.corners[i];
        Corner dst;
        dst.x = src.x;
        dst.y = src.y;
        dst.response = src.response;
        dst.axes[0] = Axis{src.axes[0].angle, src.axes[0].fit_std_error};
        dst.axes[1] = Axis{src.axes[1].angle, src.axes[1].fit_std_error};
        dst.has_orientation = src.has_orientation != 0;
        corners.push_back(dst);
    }
    return corners;
}

}  // namespace detail

/// Detect corners in an 8-bit, row-major grayscale image without padding
/// between the rows. For a sequence of images, or padded rows, use a
/// `Detector`.
///
/// `pixels` must point to at least `width * height` readable bytes. Throws
/// `chess_corners::Error` if the C ABI returns a non-`CC_OK` status, or
/// `std::runtime_error` on an ABI-version mismatch.
inline std::vector<Corner> detect(const std::uint8_t* pixels,
                                  std::uint32_t width,
                                  std::uint32_t height,
                                  const Config& config = Config()) {
    check_abi();

    const cc_config c = config.to_c();
    detail::ResultGuard guard;
    const cc_status status = cc_detect_u8(pixels, width, height, &c, guard.ptr());
    if (status != CC_OK) {
        throw Error(status);
    }

    return detail::to_corners(guard.get());
}

/// Detect corners in a contiguous grayscale buffer.
///
/// Throws `chess_corners::Error` (`CC_ERR_DIMENSION_MISMATCH`) if `pixels`
/// holds fewer than `width * height` bytes.
inline std::vector<Corner> detect(const std::vector<std::uint8_t>& pixels,
                                  std::uint32_t width,
                                  std::uint32_t height,
                                  const Config& config = Config()) {
    if (pixels.size() < static_cast<std::size_t>(width) * static_cast<std::size_t>(height)) {
        throw Error(CC_ERR_DIMENSION_MISMATCH);
    }
    return detect(pixels.data(), width, height, config);
}

/// A rectangle of the image in pixels: `x0 <= x < x1` and `y0 <= y < y1`.
struct Roi {
    std::uint32_t x0;
    std::uint32_t y0;
    std::uint32_t x1;
    std::uint32_t y1;
};

/// A detector that keeps its buffers between images (`cc_detector`).
///
/// Images may differ in size from call to call. It can be moved, not copied.
/// Use it in one thread at a time; different detectors may run in parallel.
class Detector {
public:
    /// Throws `chess_corners::Error` if `config` is invalid, or
    /// `std::runtime_error` on an ABI-version mismatch.
    explicit Detector(const Config& config = Config()) {
        check_abi();
        const cc_config c = config.to_c();
        cc_detector* handle = nullptr;
        const cc_status status = cc_detector_create(&c, &handle);
        if (status != CC_OK) {
            throw Error(status);
        }
        handle_.reset(handle);
    }

    /// Detect corners in an 8-bit, row-major grayscale image.
    ///
    /// `pixels` must point to `height` rows of `width` readable bytes,
    /// `stride` bytes apart; `0` stands for `width`. Throws
    /// `chess_corners::Error` if the C ABI returns a non-`CC_OK` status.
    std::vector<Corner> detect(const std::uint8_t* pixels,
                               std::uint32_t width,
                               std::uint32_t height,
                               std::size_t stride = 0) {
        detail::ResultGuard guard;
        const cc_status status =
            cc_detector_detect_u8(handle_.get(), pixels, width, height, stride, guard.ptr());
        return corners(status, guard);
    }

    /// Detect corners inside `roi` only: those the whole image gives there, in
    /// full-image coordinates (see `cc_detector_detect_u8_roi`). Throws
    /// `CC_ERR_INVALID_ROI` when `roi` is empty.
    std::vector<Corner> detect(const std::uint8_t* pixels,
                               std::uint32_t width,
                               std::uint32_t height,
                               const Roi& roi,
                               std::size_t stride = 0) {
        detail::ResultGuard guard;
        const cc_status status =
            cc_detector_detect_u8_roi(handle_.get(), pixels, width, height, stride, roi.x0,
                                      roi.y0, roi.x1, roi.y1, guard.ptr());
        return corners(status, guard);
    }

private:
    struct Destroy {
        void operator()(cc_detector* handle) const noexcept { cc_detector_destroy(handle); }
    };

    static std::vector<Corner> corners(cc_status status, const detail::ResultGuard& result) {
        if (status != CC_OK) {
            throw Error(status);
        }
        return detail::to_corners(result.get());
    }

    std::unique_ptr<cc_detector, Destroy> handle_;
};

}  // namespace chess_corners

#endif  // CHESS_CORNERS_HPP
