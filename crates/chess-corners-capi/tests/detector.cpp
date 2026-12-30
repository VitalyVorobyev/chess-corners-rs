// The reusable detector through the C++ wrapper: it returns what the one-shot
// call returns, for images of changing size, padded rows and an ROI.

#include "chess_corners.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <utility>
#include <vector>

using chess_corners::Config;
using chess_corners::Corner;
using chess_corners::Detector;

static_assert(!std::is_copy_constructible_v<Detector> && !std::is_copy_assignable_v<Detector>);
static_assert(std::is_nothrow_move_constructible_v<Detector> &&
              std::is_nothrow_move_assignable_v<Detector>);

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        ++failures;
    }
}

template <typename F>
void check_throws(cc_status status, F&& call, const char* what) {
    try {
        call();
        check(false, what);
    } catch (const chess_corners::Error& error) {
        check(error.status() == status, what);
    }
}

bool same(const std::vector<Corner>& a, const std::vector<Corner>& b) {
    bool ok = a.size() == b.size();
    for (std::size_t i = 0; ok && i < a.size(); ++i) {
        ok = a[i].x == b[i].x && a[i].y == b[i].y && a[i].response == b[i].response &&
             a[i].axes[0].angle == b[i].axes[0].angle;
    }
    return ok;
}

// A checkerboard of 16 px squares. The buffer ends with the last pixel, so a
// read of the padding after the last row is out of bounds.
std::vector<std::uint8_t> board(std::uint32_t width, std::uint32_t height, std::size_t stride) {
    std::vector<std::uint8_t> image(stride * (height - 1) + width, 77u);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            image[y * stride + x] = (x / 16 + y / 16) % 2 == 0 ? 220 : 30;
        }
    }
    return image;
}

}  // namespace

int main() {
    const std::uint32_t sizes[][2] = {{160, 128}, {480, 360}, {96, 200}, {480, 360}, {3, 3}};
    for (const Config& config : {Config::fast(), Config::balanced(), Config::thorough()}) {
        Detector detector(config);
        for (const auto& [w, h] : sizes) {
            const auto image = board(w, h, w);
            const auto expected = chess_corners::detect(image, w, h, config);
            check((w < 96) == expected.empty(), "corners on the board");
            check(same(detector.detect(image.data(), w, h), expected), "contiguous image");
            check(same(detector.detect(image.data(), w, h, w), expected), "stride == width");
            const std::size_t stride = w + 13;
            const auto padded = board(w, h, stride);
            check(same(detector.detect(padded.data(), w, h, stride), expected), "padded rows");

            const chess_corners::Roi roi{w / 4, h / 4, w / 4 + w / 2, h};
            std::size_t inside = 0;
            for (const Corner& c : expected) {
                inside += c.x >= roi.x0 && c.x < roi.x1 && c.y >= roi.y0 && c.y < roi.y1;
            }
            const auto found = detector.detect(image.data(), w, h, roi);
            check(found.size() == inside, "ROI");
            check(same(detector.detect(padded.data(), w, h, roi, stride), found), "padded ROI");
        }
    }

    const auto image = board(128, 128, 128);
    Detector first;
    const auto expected = first.detect(image.data(), 128, 128);
    Detector second = std::move(first);
    check(same(second.detect(image.data(), 128, 128), expected), "moved detector");
    first = Detector(Config::fast());
    check(!first.detect(image.data(), 128, 128).empty(), "assigned after a move");

    check_throws(CC_ERR_NULL_POINTER, [&] { second.detect(nullptr, 128, 128); }, "null image");
    check_throws(CC_ERR_DIMENSION_MISMATCH, [&] { second.detect(image.data(), 128, 128, 127); },
                 "stride below the width");
    check_throws(CC_ERR_DIMENSION_MISMATCH, [&] { second.detect(image.data(), 0, 128); },
                 "zero width");
    check_throws(CC_ERR_INVALID_ROI,
                 [&] { second.detect(image.data(), 128, 128, chess_corners::Roi{9, 0, 9, 9}); },
                 "empty ROI");
    Config invalid;
    invalid.threshold = -1.0f;
    check_throws(CC_ERR_INVALID_CONFIG, [&] { Detector rejected(invalid); }, "invalid config");
    check(same(second.detect(image.data(), 128, 128), expected), "usable after errors");

    std::printf("reusable detector: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
