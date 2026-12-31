//! What each speed/accuracy level promises, checked on boards with exactly
//! known corners: the smallest cell it handles, its localization error, how
//! many false corners it reports, and that a slower level finds at least the
//! corners of a faster one. Radon has its own, smaller guard. The images in
//! `testimages/` are checked against the reference corners of their boards.
//!
//! The bounds are this test's own measured values plus the margin stated at
//! each constant, wide enough for numerically different but equivalent code
//! (SIMD, `rayon`) and too narrow for a loss of accuracy. To see the measured
//! values, run with `-- --nocapture`. `examples/levels_report.rs` measures the
//! same configurations on a finer matrix, with their run times.

// It guards the deprecated Radon presets too.
#![allow(deprecated)]

use std::sync::OnceLock;

use chess_corners::{Detector, DetectorConfig};
use rayon::prelude::*;

#[path = "common/accuracy.rs"]
mod accuracy;
#[path = "common/levels.rs"]
mod levels;
#[path = "common/photos.rs"]
mod photos;

use accuracy::{
    detect, render_board, render_texture, Condition, Score, BLURRED, DEFOCUSED, LOW_CONTRAST,
    POSES, SHARP,
};
use photos::{Photo, PhotoScore, PHOTOS};

/// Smallest image on which `fast` gets its two pyramid levels, px.
const BOARD_SIZE: usize = 256;
const TEXTURE_SIZE: usize = 512;
/// The smallest cell of each level (14, 7, 5), and sizes between and above.
const CELLS: [u32; 5] = [5, 7, 10, 14, 20];

/// The scores of `N` configurations on one board.
struct Case<const N: usize> {
    condition: &'static str,
    cell: u32,
    pose: &'static str,
    scores: [Score; N],
}

/// Score `configs` on every board; the orientation fit does not move corners.
fn score_boards<const N: usize>(
    configs: [DetectorConfig; N],
    conditions: &[Condition],
    cells: &[u32],
) -> Vec<Case<N>> {
    let configs = configs.map(DetectorConfig::without_orientation);
    // One aligned pose is enough here: the others differ in phase only.
    let poses = || {
        POSES
            .iter()
            .filter(|p| !matches!(p.name, "aligned_a" | "aligned_c"))
    };
    let boards: Vec<_> = conditions
        .iter()
        .flat_map(|condition| cells.iter().map(move |&cell| (condition, cell)))
        .flat_map(|(condition, cell)| poses().map(move |pose| (condition, cell, pose)))
        .collect();
    boards
        .into_par_iter()
        .map(|(condition, cell, pose)| {
            let board = render_board(BOARD_SIZE, cell, condition, pose);
            Case {
                condition: condition.name,
                cell,
                pose: pose.name,
                scores: configs
                    .map(|config| Score::of(&board, &detect(&config, &board.image, BOARD_SIZE))),
            }
        })
        .collect()
}

/// The levels on every board of this test, computed once.
fn level_cases() -> &'static [Case<3>] {
    static CASES: OnceLock<Vec<Case<3>>> = OnceLock::new();
    CASES.get_or_init(|| {
        let conditions = [SHARP, BLURRED, DEFOCUSED, LOW_CONTRAST];
        score_boards(levels::levels().map(|(_, c)| c), &conditions, &CELLS)
    })
}

/// Limits on a configuration's scores under one condition.
struct Bounds {
    condition: &'static str,
    /// Recall on each single board.
    min_recall: f64,
    /// RMS error per axis over all boards, px.
    max_rms: f64,
    /// False corners per true corner over all boards.
    max_false_rate: f64,
}

const fn bounds(
    condition: &Condition,
    min_recall: f64,
    max_rms: f64,
    max_false_rate: f64,
) -> Bounds {
    Bounds {
        condition: condition.name,
        min_recall,
        max_rms,
        max_false_rate,
    }
}

/// Check configuration `index` of `cases` on the boards with cells of at
/// least `min_cell` px.
fn check<const N: usize>(
    name: &str,
    cases: &[Case<N>],
    index: usize,
    min_cell: u32,
    bounds: &[Bounds],
) {
    for b in bounds {
        let label = format!("{name}, {}, cells >= {min_cell} px", b.condition);
        let mut pooled = Score::default();
        let mut worst = (f64::INFINITY, String::new());
        for case in cases {
            if case.condition != b.condition || case.cell < min_cell {
                continue;
            }
            let score = &case.scores[index];
            if score.recall() < worst.0 {
                worst = (score.recall(), format!("{} px, {}", case.cell, case.pose));
            }
            pooled.merge(score);
        }
        let rms = pooled.rms_per_axis().expect("some corner is found");
        eprintln!(
            "{label}: worst recall {:.4} ({}), rms {rms:.4} px, p95 {:.4} px, false {:.4}",
            worst.0,
            worst.1,
            pooled.p95().expect("some corner is found"),
            pooled.false_rate(),
        );
        assert!(worst.0 >= b.min_recall, "{label}: recall {worst:?}");
        assert!(rms <= b.max_rms, "{label}: rms {rms:.4} px");
        assert!(
            pooled.false_rate() <= b.max_false_rate,
            "{label}: {:.4} false corners per true corner",
            pooled.false_rate()
        );
    }
}

/// Every level finds the corners of every board from its smallest cell up,
/// and places them accurately. `fast` at 12 px and `balanced` at 6 px lose the
/// sheared board; 5 px, where `thorough` still works, is the smallest tested.
///
/// Margins: at least 0.01 on recall (0.02 at low contrast), 25% on the RMS
/// error, 0.005 on the false-corner rate. `thorough` has a wider bound on
/// blurred boards: its refiner's window is 5×5 px, which fits the smallest
/// cells, against 7×7 px for the other two.
#[test]
fn levels_reach_their_smallest_cell() {
    let contracts = [
        (
            14,
            [
                bounds(&SHARP, 0.99, 0.0165, 0.005),
                bounds(&BLURRED, 0.99, 0.0305, 0.005),
                bounds(&LOW_CONTRAST, 0.97, 0.165, 0.005),
            ],
        ),
        (
            7,
            [
                bounds(&SHARP, 0.99, 0.0165, 0.005),
                bounds(&BLURRED, 0.99, 0.0320, 0.005),
                bounds(&LOW_CONTRAST, 0.97, 0.160, 0.005),
            ],
        ),
        (
            5,
            [
                bounds(&SHARP, 0.99, 0.0177, 0.005),
                bounds(&BLURRED, 0.98, 0.0473, 0.005),
                bounds(&LOW_CONTRAST, 0.97, 0.166, 0.0085),
            ],
        ),
    ];
    for (i, ((name, _), (min_cell, bounds))) in
        levels::levels().into_iter().zip(contracts).enumerate()
    {
        check(name, level_cases(), i, min_cell, &bounds);
    }
}

/// A slower level finds at least as many corners as the next faster one, for
/// every condition and cell size (pooled over the poses), to within 0.005:
/// one or two corners of the boards with the fewest.
#[test]
fn recall_does_not_drop_from_level_to_level() {
    let levels = levels::levels();
    for boards in level_cases().chunk_by(|a, b| (a.condition, a.cell) == (b.condition, b.cell)) {
        let (condition, cell) = (boards[0].condition, boards[0].cell);
        let recall = [0, 1, 2].map(|i| {
            let mut pooled = Score::default();
            boards.iter().for_each(|b| pooled.merge(&b.scores[i]));
            pooled.recall()
        });
        eprintln!("{condition}, {cell} px: recall {recall:.4?}");
        for i in 0..2 {
            assert!(
                recall[i + 1] >= recall[i] - 0.005,
                "{condition}, {cell} px: {} {:.4} < {} {:.4}",
                levels[i + 1].0,
                recall[i + 1],
                levels[i].0,
                recall[i],
            );
        }
    }
}

/// Truth and detections share one coordinate convention: with a sharp lens
/// the mean signed error is near zero for every level. Taking pixel corners
/// for pixel centres would show as 0.5 px (0.25 px in the upscaled image).
#[test]
fn detections_are_centred_on_the_truth() {
    for (i, (name, _)) in levels::levels().iter().enumerate() {
        let mut pooled = Score::default();
        for case in level_cases() {
            if case.condition == SHARP.name && case.cell >= 14 {
                pooled.merge(&case.scores[i]);
            }
        }
        let [x, y] = pooled.mean_offset().expect("some corner is found");
        eprintln!("{name}: mean offset ({x:.4}, {y:.4}) px");
        assert!(
            x.abs() < 0.01 && y.abs() < 0.01,
            "{name}: mean offset ({x:.4}, {y:.4}) px"
        );
    }
}

/// False corners on a texture without a board, per megapixel, within 25% of
/// the measured 120, 1295 and 5693. The texture is busy and has full
/// contrast, so these are high rates, for comparing the levels rather than
/// for predicting a scene.
#[test]
fn levels_limit_false_corners_on_texture() {
    let seeds = [1, 2];
    let megapixels = (seeds.len() * TEXTURE_SIZE * TEXTURE_SIZE) as f64 / 1e6;
    let max = [150.0, 1620.0, 7100.0];
    for ((name, config), max) in levels::levels().into_iter().zip(max) {
        let config = config.without_orientation();
        let count: usize = seeds
            .into_par_iter()
            .map(|seed| detect(&config, &render_texture(TEXTURE_SIZE, seed), TEXTURE_SIZE).len())
            .sum();
        let rate = count as f64 / megapixels;
        eprintln!("{name}: {rate:.0} false corners per megapixel");
        assert!(rate <= max, "{name}: {rate:.0} false corners per megapixel");
    }
}

/// The Radon presets, at a small and a larger cell. Margins as for the
/// levels; the blurred single-scale row also reports false corners along the
/// edges of the larger cells (0.022 per true corner).
#[test]
fn radon_presets_keep_their_accuracy() {
    let cases = score_boards(
        [DetectorConfig::radon(), DetectorConfig::radon_multiscale()],
        &[SHARP, BLURRED],
        &[8, 16],
    );
    let contracts = [
        (
            "radon",
            [
                bounds(&SHARP, 0.99, 0.0175, 0.005),
                bounds(&BLURRED, 0.99, 0.0392, 0.027),
            ],
        ),
        (
            "radon_multiscale",
            [
                bounds(&SHARP, 0.99, 0.0175, 0.005),
                bounds(&BLURRED, 0.99, 0.0392, 0.0062),
            ],
        ),
    ];
    for (i, (name, bounds)) in contracts.into_iter().enumerate() {
        check(name, &cases, i, 8, &bounds);
    }
}

fn score_photo(photo: &Photo, config: DetectorConfig, gray: &[u8]) -> (usize, PhotoScore) {
    let corners = Detector::new(config.without_orientation())
        .expect("valid config")
        .detect_u8(gray, photo.image.width(), photo.image.height())
        .expect("image matches its size");
    (corners.len(), photo.score(&corners))
}

/// Recall, false corners and median error of every level on the images in
/// `testimages/`.
///
/// The counts are deterministic on one machine; the small margins on them,
/// and 25% on the error, are for equivalent code on another. `fast` finds
/// nothing on `small`, whose squares are half the size it needs on a ChArUco
/// board. The eight false corners of `thorough` on `mid` are seven letters of
/// the printed caption and one point on the sheet's edge.
#[test]
fn levels_on_the_test_images() {
    // Per level: corners found at least, false corners at most, detections in
    // markers at most, median error at most.
    let small = [
        (0, 0, 5, None),
        (108, 3, 52, Some(0.24)),
        (107, 8, 80, Some(0.19)),
    ];
    let mid = [
        (77, 0, 0, Some(0.15)),
        (77, 0, 0, Some(0.15)),
        (77, 10, 0, Some(0.12)),
    ];
    let large = [
        (368, 2, 182, Some(0.072)),
        (370, 3, 215, Some(0.072)),
        (369, 5, 215, Some(0.076)),
    ];
    for (photo, bounds) in PHOTOS.map(Photo::load).iter().zip([small, mid, large]) {
        let gray = photo.image.to_luma8();
        for ((level, config), (min_found, max_false, max_in_markers, max_median)) in
            levels::levels().into_iter().zip(bounds)
        {
            let (count, PhotoScore { board, in_markers }) = score_photo(photo, config, &gray);
            let (found, median) = (board.errors.len(), board.median());
            let label = format!(
                "{}, {level}: {count} corners, {found} of {} on the board, {in_markers} in \
                 markers, {} false, median error {median:.3?} px",
                photo.name, board.truth, board.false_corners
            );
            eprintln!("{label}");
            assert!(found >= min_found, "{label}");
            assert!(board.false_corners <= max_false, "{label}");
            assert!(in_markers <= max_in_markers, "{label}");
            assert!(
                max_median.is_none_or(|max| median.is_some_and(|m| m <= max)),
                "{label}"
            );
        }
    }
}

/// `mid` shows a plain chessboard with 77 inner corners, and `fast` and
/// `balanced` return those and nothing else, however the colour image is
/// turned into gray.
#[test]
fn mid_has_exactly_its_77_corners_under_every_gray_conversion() {
    let photo = Photo::load("mid");
    let rgb = photo.image.to_rgb8();
    let conversions = [
        ("Rec.601", [0.299, 0.587, 0.114]),
        ("Rec.709", [0.2126, 0.7152, 0.0722]),
        ("average", [1.0 / 3.0; 3]),
        ("green", [0.0, 1.0, 0.0]),
    ];
    for (conversion, weights) in conversions {
        let gray: Vec<u8> = rgb
            .pixels()
            .map(|p| {
                let sum: f64 = (0..3).map(|c| weights[c] * f64::from(p[c])).sum();
                sum.round() as u8
            })
            .collect();
        for (level, config) in &levels::levels()[..2] {
            let (count, score) = score_photo(&photo, *config, &gray);
            assert_eq!(
                (count, score.board.errors.len()),
                (77, 77),
                "{level}, {conversion}: corners returned, corners of the board"
            );
        }
    }
}
