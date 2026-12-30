// The deprecated position covariance through the C++ wrapper: switched on, a
// corner carries it with its noise level; switched off, it does not.

#include "chess_corners.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <vector>

int main() {
    constexpr std::uint32_t size = 128;
    std::vector<std::uint8_t> image(size * size);
    for (std::uint32_t i = 0; i < size * size; ++i) {
        image[i] = (i / size / 16 + i % size / 16) % 2 == 0 ? 255 : 0;
    }
    chess_corners::Config config;
    config.uncertainty = chess_corners::Uncertainty::propagated(1.0f);
    std::optional<float> noise_sigma;
    const auto on = chess_corners::detect(image, size, size, config, &noise_sigma);
    config.uncertainty = chess_corners::Uncertainty::off();
    const auto off = chess_corners::detect(image, size, size, config);
    // The saturated board has no structure-free area to estimate the noise on.
    const bool ok = !on.empty() && on.front().position_covariance &&
                    on.front().position_covariance->xx > 0.0f && noise_sigma == 1.0f &&
                    off.size() == on.size() && !off.front().position_covariance &&
                    !chess_corners::estimate_noise_sigma(image.data(), size, size);
    std::printf("covariance through the wrapper: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
