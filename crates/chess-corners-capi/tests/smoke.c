/*
 * Minimal C smoke test for the chess-corners C ABI.
 *
 * Not built by Cargo. Compile and run it against the built cdylib, e.g. on
 * macOS from the workspace root:
 *
 *   cargo build -p chess-corners-capi --release
 *   clang crates/chess-corners-capi/tests/smoke.c \
 *       -I crates/chess-corners-capi/include \
 *       -L target/release -lchess_corners_capi \
 *       -o target/release/cc_smoke
 *   DYLD_LIBRARY_PATH=target/release target/release/cc_smoke
 *
 * On Linux substitute LD_LIBRARY_PATH for DYLD_LIBRARY_PATH.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "chess_corners.h"

int main(void) {
    const uint32_t w = 128, h = 128;
    uint8_t *img = (uint8_t *)calloc((size_t)w * (size_t)h, 1);
    if (img == NULL) {
        return 2;
    }
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            if (((x / 16u) + (y / 16u)) % 2u == 0u) {
                img[(size_t)y * (size_t)w + (size_t)x] = 255;
            }
        }
    }

    cc_config cfg = cc_config_default();
    cc_result out = {NULL, 0};
    cc_status st = cc_detect_u8(img, w, h, &cfg, &out);
    if (st != CC_OK) {
        fprintf(stderr, "cc_detect_u8 failed: %s\n", cc_status_str(st));
        free(img);
        return 1;
    }

    printf("abi=%u detected=%zu corners\n", cc_abi_version(), out.len);
    if (out.len == 0 || out.corners == NULL) {
        fprintf(stderr, "expected a non-empty detection on the checkerboard\n");
        cc_result_free(&out);
        free(img);
        return 1;
    }

    cc_result_free(&out);
    if (out.corners != NULL || out.len != 0) {
        fprintf(stderr, "cc_result_free did not clear the result\n");
        free(img);
        return 3;
    }

    /* An unknown tag in any field and a number out of range are an error. */
    cc_config invalid[7];
    for (size_t i = 0; i < 7; ++i) {
        invalid[i] = cc_config_default();
    }
    invalid[0].scale = 99;
    invalid[1].refiner = 99;
    invalid[2].on_reject = 99;
    invalid[3].orientation = 99;
    invalid[4].threshold = -1.0f;
    invalid[5].refiner_radius = 256;
    invalid[6] = (cc_config){0};
    cc_result ignored = {NULL, 0};
    for (size_t i = 0; i < 7; ++i) {
        if (cc_detect_u8(img, w, h, &invalid[i], &ignored) != CC_ERR_INVALID_CONFIG) {
            fprintf(stderr, "invalid config %zu was not rejected\n", i);
            free(img);
            return 4;
        }
    }

    /* Each level detects; the default is the balanced one. */
    const cc_config levels[3] = {cc_config_fast(), cc_config_balanced(),
                                 cc_config_thorough()};
    for (size_t i = 0; i < 3; ++i) {
        cc_result level_out = {NULL, 0};
        const cc_status level_st = cc_detect_u8(img, w, h, &levels[i], &level_out);
        const size_t found = level_out.len;
        cc_result_free(&level_out);
        if (level_st != CC_OK || found < 49) {
            fprintf(stderr, "level %zu found %zu corners\n", i, found);
            free(img);
            return 13;
        }
    }
    if (levels[0].scale != CC_SCALE_HALF || levels[1].scale != CC_SCALE_FULL ||
        levels[2].scale != CC_SCALE_DOUBLE || cc_config_default().scale != CC_SCALE_FULL) {
        fprintf(stderr, "a level preset has the wrong scale\n");
        free(img);
        return 13;
    }

    /* Without a refiner its other settings are not looked at. */
    cc_config no_refiner = cc_config_default();
    no_refiner.refiner = CC_IMAGE_REFINER_NONE;
    no_refiner.refiner_radius = 0;
    cc_result off_out = {NULL, 0};
    const cc_status off_st = cc_detect_u8(img, w, h, &no_refiner, &off_out);
    const size_t off_found = off_out.len;
    cc_result_free(&off_out);
    if (off_st != CC_OK || off_found < 49) {
        fprintf(stderr, "without a refiner: %zu corners\n", off_found);
        free(img);
        return 14;
    }

    /* A handle gives the corners of the one-shot call, frame after frame, for
     * padded rows (the lower right quarter of the image) and in an ROI. */
    const cc_config handle_cfg = cc_config_default();
    cc_detector *detector = NULL;
    if (cc_detector_create(&handle_cfg, &detector) != CC_OK || detector == NULL) {
        fprintf(stderr, "cc_detector_create failed\n");
        free(img);
        return 16;
    }
    int handle_ok = 1;
    for (int frame = 0; frame < 3; ++frame) {
        cc_result whole = {NULL, 0}, part = whole, roi = whole;
        handle_ok = handle_ok &&
                    cc_detector_detect_u8(detector, img, w, h, 0, &whole) == CC_OK &&
                    whole.len == 49 &&
                    cc_detector_detect_u8(detector, img + 64 * w + 64, 64, 64, w, &part) == CC_OK &&
                    part.len == 9 &&
                    cc_detector_detect_u8_roi(detector, img, w, h, 0, 60, 60, 128, 128, &roi) ==
                        CC_OK &&
                    roi.len == 16;
        for (size_t i = 0; handle_ok && i < roi.len; ++i) {
            handle_ok = roi.corners[i].x >= 60.0f && roi.corners[i].y >= 60.0f;
        }
        cc_result_free(&whole);
        cc_result_free(&part);
        cc_result_free(&roi);
    }
    cc_result untouched = {NULL, 0};
    handle_ok = handle_ok &&
                cc_detector_detect_u8(NULL, img, w, h, 0, &untouched) == CC_ERR_NULL_POINTER &&
                cc_detector_detect_u8(detector, img, w, h, w - 1, &untouched) ==
                    CC_ERR_DIMENSION_MISMATCH &&
                cc_detector_detect_u8_roi(detector, img, w, h, 0, 9, 9, 9, 20, &untouched) ==
                    CC_ERR_INVALID_ROI &&
                untouched.corners == NULL;
    cc_detector_destroy(detector);
    cc_detector_destroy(NULL);
    if (!handle_ok) {
        fprintf(stderr, "the detector handle failed\n");
        free(img);
        return 17;
    }

    free(img);
    printf("smoke OK\n");
    return 0;
}
