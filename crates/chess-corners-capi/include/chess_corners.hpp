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
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace chess_corners {

/// ABI revision this header was written against.
///
/// Checked against `cc_abi_version()` before each detection (see
/// `check_abi()`); a mismatch means the header and the linked library are
/// incompatible and detection throws rather than reading a stale layout.
inline constexpr std::uint32_t CHESS_CORNERS_ABI_VERSION = 10;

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

/// Symmetric 2x2 covariance of a corner position, in px^2, matching
/// `cc_covariance`. Deprecated, see `Uncertainty`.
struct Covariance {
    float xx = 0.0f;
    float xy = 0.0f;
    float yy = 0.0f;
};

/// One detected corner in full-resolution image pixels.
///
/// `axes` follow the joint polarity convention of the C ABI: `axes[0].angle`
/// lies in `[0, pi)` and `axes[1].angle` in `(axes[0].angle, axes[0].angle +
/// pi)`. They are only meaningful when `has_orientation` is `true`; when the
/// orientation fit was skipped (`CC_ORIENTATION_NONE`) `has_orientation` is
/// `false` and `axes` is zeroed.
///
/// `position_covariance` is the covariance of `(x, y)` in px^2 (white-noise
/// scatter plus the localizer's systematic error; see `cc_corner`). It is
/// set under `CC_UNCERTAINTY_PROPAGATED` for every localizer (a ChESS
/// saddle-point refinement only when it converged), and not under
/// `CC_UNCERTAINTY_OFF` (the default) or on upscaled input. Deprecated, see
/// `Uncertainty`.
struct Corner {
    float x = 0.0f;
    float y = 0.0f;
    float response = 0.0f;
    std::array<Axis, 2> axes{};
    bool has_orientation = true;
    std::optional<Covariance> position_covariance;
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

/// Which position uncertainty each corner reports, and the image noise
/// level behind it: `cc_config::uncertainty` with its noise fields.
///
/// `Uncertainty::off()` (the default) reports no position covariance and
/// skips the noise estimate. `Uncertainty::propagated(noise_sigma)` reports
/// one per corner; `noise_sigma` is the image's pixel-noise standard
/// deviation in gray levels (rounding included), used to express the
/// covariances in px^2, and empty estimates it from each image (see
/// `estimate_noise_sigma`). Positions are identical under both.
///
/// Deprecated: the position covariance does not tell accurate corners from
/// inaccurate ones. Use one constant: the localization error of the
/// saddle-point refiner is about 0.05 px per axis on real images.
/// Reprojection residuals are larger; take their scale from your own fit. The compiler warns where the
/// covariance is switched on.
class Uncertainty {
public:
    /// No position covariance (the default).
    Uncertainty() noexcept = default;

    /// No position covariance and no noise estimate.
    static Uncertainty off() noexcept { return Uncertainty(); }

    /// A position covariance on every corner whose localizer reports one,
    /// with a known noise sigma, or the per-image estimate when empty. A
    /// negative or non-finite sigma makes detection throw
    /// `CC_ERR_INVALID_CONFIG`.
    [[deprecated(
        "the position covariance does not tell accurate corners from inaccurate ones; use one "
        "constant: the localization error of the saddle-point refiner is about 0.05 px per axis "
        "on real images")]]
    static Uncertainty propagated(std::optional<float> noise_sigma = std::nullopt) noexcept {
        return Uncertainty(CC_UNCERTAINTY_PROPAGATED, noise_sigma);
    }

    /// Whether corners report a position covariance.
    [[nodiscard]] bool is_propagated() const noexcept {
        return tag_ == CC_UNCERTAINTY_PROPAGATED;
    }

    /// The known noise sigma, or empty when it is estimated per image (or
    /// the uncertainty is off).
    [[nodiscard]] std::optional<float> noise_sigma() const noexcept { return noise_sigma_; }

    friend bool operator==(const Uncertainty& a, const Uncertainty& b) noexcept {
        return a.tag_ == b.tag_ && a.noise_sigma_ == b.noise_sigma_;
    }
    friend bool operator!=(const Uncertainty& a, const Uncertainty& b) noexcept {
        return !(a == b);
    }

private:
    friend struct Config;

    Uncertainty(cc_uncertainty_t tag, std::optional<float> noise_sigma) noexcept
        : tag_(tag), noise_sigma_(noise_sigma) {}

    // The noise fields are read only under `CC_UNCERTAINTY_PROPAGATED`. An
    // unknown tag is kept, so detection reports `CC_ERR_INVALID_CONFIG`.
    static Uncertainty from_c(const cc_config& c) noexcept {
        if (c.uncertainty == CC_UNCERTAINTY_PROPAGATED && c.has_noise_sigma != 0) {
            return Uncertainty(c.uncertainty, c.noise_sigma);
        }
        return Uncertainty(c.uncertainty, std::nullopt);
    }

    void to_c(cc_config& c) const noexcept {
        c.uncertainty = tag_;
        c.has_noise_sigma = noise_sigma_.has_value() ? 1u : 0u;
        c.noise_sigma = noise_sigma_.value_or(0.0f);
    }

    cc_uncertainty_t tag_ = CC_UNCERTAINTY_OFF;
    std::optional<float> noise_sigma_;
};

/// Flat detector configuration mirroring `cc_config`.
///
/// Start from a preset (`Config::fast()`, `Config::thorough()`, ...) and tweak the
/// public members. The default-constructed `Config` is `Config::balanced()`.
///
/// `multiscale` switches coarse-to-fine detection on. Start from
/// `Config::fast()`, which has it on with two levels.
///
/// `refiner` is one of the `CC_IMAGE_REFINER_*` tags; `CC_IMAGE_REFINER_NONE`
/// leaves corners at the center of mass of the response. `refiner_radius` is the half-size of the
/// saddle-point window in pixels, `1` to `255`, or `0` for its default (`2`);
/// it has no effect without a refiner.
///
/// `on_refiner_reject` is one of the `CC_ON_REFINER_REJECT_*` tags: what a
/// ChESS detection does with a corner the image refiner rejects or does not
/// converge on. Every preset but `Config::thorough()` selects
/// `CC_ON_REFINER_REJECT_DROP`.
///
/// `uncertainty` selects the position covariance and its noise level (see
/// `Uncertainty`); every preset selects `Uncertainty::off()`. Deprecated.
///
/// Deprecated, because 3.0 fixes them at the values of the presets:
/// `nms_radius` (2), `min_cluster_size` (2), `merge_radius` (3 px),
/// `pyramid_levels` (2) and `chess_ring` (canonical). Deprecated with the Radon
/// detector (see `CC_STRATEGY_RADON`): `ray_radius`, `image_upsample`,
/// `response_blur_radius` and `peak_fit`.
struct Config {
    cc_strategy_t strategy;
    float threshold;
    std::uint32_t nms_radius;
    std::uint32_t min_cluster_size;
    cc_image_refiner_t refiner;
    cc_orientation_method_t orientation_method;
    std::uint32_t multiscale;
    float merge_radius;
    std::uint32_t upscale_factor;
    cc_chess_ring_t chess_ring;
    std::uint32_t ray_radius;
    std::uint32_t image_upsample;
    std::uint32_t response_blur_radius;
    cc_peak_fit_t peak_fit;
    Uncertainty uncertainty;
    cc_on_refiner_reject_t on_refiner_reject;
    std::uint32_t pyramid_levels;
    std::uint32_t refiner_radius;

    /// The default configuration, `Config::balanced()`.
    Config() noexcept : Config(from_c(cc_config_default())) {}

    /// Wrap a C-level configuration.
    static Config from_c(const cc_config& c) noexcept {
        Config out{Uninit{}};
        out.strategy = c.strategy;
        out.threshold = c.threshold;
        out.nms_radius = c.nms_radius;
        out.min_cluster_size = c.min_cluster_size;
        out.refiner = c.refiner;
        out.orientation_method = c.orientation_method;
        out.multiscale = c.multiscale;
        out.merge_radius = c.merge_radius;
        out.upscale_factor = c.upscale_factor;
        out.chess_ring = c.chess_ring;
        out.ray_radius = c.ray_radius;
        out.image_upsample = c.image_upsample;
        out.response_blur_radius = c.response_blur_radius;
        out.peak_fit = c.peak_fit;
        out.uncertainty = Uncertainty::from_c(c);
        out.on_refiner_reject = c.on_refiner_reject;
        out.pyramid_levels = c.pyramid_levels;
        out.refiner_radius = c.refiner_radius;
        return out;
    }

    /// Lower to the C-level configuration consumed by `cc_detect_u8`.
    [[nodiscard]] cc_config to_c() const noexcept {
        cc_config c;
        c.strategy = strategy;
        c.threshold = threshold;
        c.nms_radius = nms_radius;
        c.min_cluster_size = min_cluster_size;
        c.refiner = refiner;
        c.orientation_method = orientation_method;
        c.multiscale = multiscale;
        c.merge_radius = merge_radius;
        c.upscale_factor = upscale_factor;
        c.chess_ring = chess_ring;
        c.ray_radius = ray_radius;
        c.image_upsample = image_upsample;
        c.response_blur_radius = response_blur_radius;
        c.peak_fit = peak_fit;
        uncertainty.to_c(c);
        c.on_refiner_reject = on_refiner_reject;
        c.pyramid_levels = pyramid_levels;
        c.refiner_radius = refiner_radius;
        return c;
    }

    /// Default configuration: `balanced()`.
    static Config default_() noexcept { return from_c(cc_config_default()); }
    /// ChESS seeded at half resolution: the fastest level on large images,
    /// for chessboard squares of 14 px and more, ChArUco squares of 80 px and more.
    static Config fast() noexcept { return from_c(cc_config_fast()); }
    /// ChESS at full resolution: the default level, for chessboard squares of
    /// 7 px and more, PuzzleBoard squares of 20 px and more, ChArUco squares of
    /// 40 px and more.
    static Config balanced() noexcept { return from_c(cc_config_balanced()); }
    /// ChESS at double resolution: the slowest level, for chessboard squares
    /// of 5 px and more, ChArUco squares of 20 px and more. It finds smaller
    /// squares; its positions are better only beside markers and dots, and on
    /// small squares.
    static Config thorough() noexcept { return from_c(cc_config_thorough()); }
    /// The ChESS detector alone: single-scale, with no image refiner.
    static Config chess() noexcept { return from_c(cc_config_chess()); }
    /// Three-level coarse-to-fine ChESS preset without an image refiner.
    [[deprecated(
        "use Config::balanced(), or Config::fast() for chessboards with squares of 14 px or "
        "more")]]
    static Config chess_multiscale() noexcept { return from_c(cc_config_chess_multiscale()); }
    // The C functions are deprecated too: warn the caller, not every file that
    // includes this header.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    /// Radon detector. Deprecated, see `CC_STRATEGY_RADON`.
    [[deprecated("use Config::thorough(); see CC_STRATEGY_RADON")]]
    static Config radon() noexcept { return from_c(cc_config_radon()); }
    /// Radon seeded at half resolution. Deprecated, see `CC_STRATEGY_RADON`.
    [[deprecated("use Config::thorough(); see CC_STRATEGY_RADON")]]
    static Config radon_multiscale() noexcept { return from_c(cc_config_radon_multiscale()); }
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

private:
    // Tag used by the default constructor to build an uninitialized aggregate
    // before copying preset fields in, without recursing into `Config()`.
    struct Uninit {};
    explicit Config(Uninit) noexcept {}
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
    ResultGuard() noexcept : result_{nullptr, 0, 0, 0.0f} {}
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
        if (src.has_position_covariance != 0) {
            dst.position_covariance = Covariance{src.position_covariance.xx,
                                                 src.position_covariance.xy,
                                                 src.position_covariance.yy};
        }
        corners.push_back(dst);
    }
    return corners;
}

}  // namespace detail

/// Detect corners in an 8-bit, row-major grayscale image without padding
/// between the rows. For a sequence of images, or padded rows, use a
/// `Detector`.
///
/// `pixels` must point to at least `width * height` readable bytes. When
/// `noise_sigma` is non-null it receives the image noise sigma, in gray
/// levels, the corners' position covariances were computed with
/// (the known sigma of `Uncertainty::propagated`, or the per-image estimate
/// `estimate_noise_sigma` returns), or `std::nullopt` when no corner has a covariance; deprecated, see
/// `Uncertainty`. Throws
/// `chess_corners::Error` if the C ABI returns a non-`CC_OK` status, or
/// `std::runtime_error` on an ABI-version mismatch.
inline std::vector<Corner> detect(const std::uint8_t* pixels,
                                  std::uint32_t width,
                                  std::uint32_t height,
                                  const Config& config = Config(),
                                  std::optional<float>* noise_sigma = nullptr) {
    check_abi();

    const cc_config c = config.to_c();
    detail::ResultGuard guard;
    const cc_status status = cc_detect_u8(pixels, width, height, &c, guard.ptr());
    if (status != CC_OK) {
        throw Error(status);
    }

    const cc_result& result = guard.get();
    std::vector<Corner> corners = detail::to_corners(result);
    if (noise_sigma != nullptr) {
        *noise_sigma = result.has_noise_sigma != 0 ? std::optional<float>(result.noise_sigma)
                                                   : std::nullopt;
    }
    return corners;
}

/// Estimate the pixel-noise standard deviation of an 8-bit, row-major
/// grayscale image, in gray levels: the per-image estimate detection uses
/// under `Uncertainty::propagated()` without a known sigma. Empty when the image is smaller than
/// 4x4 or has too few structure-free areas. `pixels` must point to at least
/// `width * height` readable bytes. Throws `chess_corners::Error` on a
/// non-`CC_OK` status, or `std::runtime_error` on an ABI-version mismatch.
[[deprecated(
    "it serves only the deprecated position covariance; to weight corners, use one constant: the "
    "localization error of the saddle-point refiner is about 0.05 px per axis on real images")]]
inline std::optional<float> estimate_noise_sigma(const std::uint8_t* pixels,
                                                 std::uint32_t width,
                                                 std::uint32_t height) {
    check_abi();
    float sigma = 0.0f;
    std::uint32_t has_sigma = 0;
    // The C function is deprecated too: warn the caller, not every file that
    // includes this header.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    const cc_status status =
        cc_estimate_noise_sigma_u8(pixels, width, height, &sigma, &has_sigma);
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    if (status != CC_OK) {
        throw Error(status);
    }
    return has_sigma != 0 ? std::optional<float>(sigma) : std::nullopt;
}

/// Detect corners in a contiguous grayscale buffer.
///
/// Throws `chess_corners::Error` (`CC_ERR_DIMENSION_MISMATCH`) if `pixels`
/// holds fewer than `width * height` bytes.
inline std::vector<Corner> detect(const std::vector<std::uint8_t>& pixels,
                                  std::uint32_t width,
                                  std::uint32_t height,
                                  const Config& config = Config(),
                                  std::optional<float>* noise_sigma = nullptr) {
    if (pixels.size() < static_cast<std::size_t>(width) * static_cast<std::size_t>(height)) {
        throw Error(CC_ERR_DIMENSION_MISMATCH);
    }
    return detect(pixels.data(), width, height, config, noise_sigma);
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
