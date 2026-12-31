// The CLI offers the deprecated ring until 3.0.
#![allow(deprecated)]

use anyhow::Result;
use chess_corners::{ChessRing, OnRefinerReject};
use clap::{Parser, Subcommand};
use serde::de::DeserializeOwned;
use std::path::PathBuf;

mod commands;

#[cfg(not(feature = "tracing"))]
mod logger;
#[cfg(not(feature = "tracing"))]
use log::LevelFilter;
#[cfg(not(feature = "tracing"))]
use std::str::FromStr;

use commands::{
    apply_overrides, load_config, run_detection, DetectionOverrides, Level, RefinerSel,
};

#[cfg(feature = "tracing")]
use tracing_subscriber::fmt::format::FmtSpan;
#[cfg(feature = "tracing")]
use tracing_subscriber::util::SubscriberInitExt;
#[cfg(feature = "tracing")]
use tracing_subscriber::{fmt, EnvFilter};

#[derive(Parser)]
#[command(author, version, about = "ChESS detector CLI", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run detection from a config JSON (single or multiscale).
    ///
    /// The detector configuration is the file's "detector" block, or the
    /// --level preset, or the library default. The other flags then override
    /// single settings of it.
    Run {
        /// Path to config JSON.
        config: PathBuf,
        /// Detector configuration by speed/accuracy level: `fast` for chessboard
        /// squares of 14 px and more (ChArUco: 80 px), `balanced` (the library
        /// default) for 7 px (PuzzleBoard: 20 px, ChArUco: 40 px), `thorough` for
        /// 5 px (ChArUco: 20 px). Not allowed when the config file has a
        /// "detector" block.
        #[arg(long, value_enum)]
        level: Option<Level>,
        /// Override pyramid levels (1 => single scale, >=2 => multiscale).
        /// Deprecated: for a pyramid use --level fast, which has 2 levels; for a
        /// single scale leave this out.
        #[arg(long)]
        pyramid_levels: Option<u8>,
        /// Override pyramid min size. Deprecated: 3.0 fixes it at 128.
        #[arg(long)]
        pyramid_min_size: Option<u32>,
        /// Override refinement radius (coarse pixels). Deprecated: 3.0 fixes it
        /// at 3.
        #[arg(long)]
        refinement_radius: Option<u32>,
        /// Override merge radius. Deprecated: 3.0 fixes it at 3 px.
        #[arg(long)]
        merge_radius: Option<f32>,
        /// Output JSON path override.
        #[arg(long)]
        output_json: Option<PathBuf>,
        /// Output overlay PNG path override.
        #[arg(long)]
        output_png: Option<PathBuf>,
        /// Acceptance threshold override. ChESS reads it as an absolute
        /// floor on the raw response (non-negative, native score units);
        /// the deprecated Radon detector as a fraction in `[0, 1]` of the
        /// per-frame response maximum.
        #[arg(long)]
        threshold: Option<f32>,
        /// Override the ChESS ring (`canonical` or `broad`). Deprecated: 3.0
        /// keeps the canonical ring only; for blurred boards lower the
        /// threshold instead.
        #[arg(long)]
        chess_ring: Option<String>,
        /// NMS radius override. Deprecated: 3.0 fixes it at 2.
        #[arg(long)]
        nms_radius: Option<u32>,
        /// Min cluster size override. Deprecated: 3.0 fixes it at 2.
        #[arg(long)]
        min_cluster_size: Option<u32>,
        /// Override the image refiner (`none`, or `saddle_point` with its
        /// default radius of 2); `none` keeps the detector's own subpixel
        /// localizer.
        #[arg(long)]
        refiner: Option<String>,
        /// What a ChESS detection does with a corner the image refiner
        /// rejects or does not converge on (`drop` or `keep_center_of_mass`).
        /// Has no effect without an image refiner.
        #[arg(long)]
        on_refiner_reject: Option<String>,
        /// Integer upscale factor (2, 3, or 4). If set, enables
        /// pre-pipeline bilinear upscaling. Pass `0` or omit to leave
        /// the JSON config value unchanged.
        #[arg(long)]
        upscale_factor: Option<u32>,
        /// Print how many corner candidates there were, and how many each
        /// stage of the detection dropped.
        #[arg(long)]
        report: bool,
        /// Emit tracing in JSON format.
        #[cfg(feature = "tracing")]
        #[arg(long)]
        json_trace: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Run {
            config,
            level,
            pyramid_levels,
            pyramid_min_size,
            refinement_radius,
            merge_radius,
            output_json,
            output_png,
            threshold,
            chess_ring,
            nms_radius,
            min_cluster_size,
            refiner,
            on_refiner_reject,
            upscale_factor,
            report,
            #[cfg(feature = "tracing")]
            json_trace,
        } => {
            #[cfg(feature = "tracing")]
            init_tracing(json_trace);
            let mut cfg = load_config(&config, level)?;
            let overrides = DetectionOverrides {
                pyramid_levels,
                pyramid_min_size,
                refinement_radius,
                merge_radius,
                output_json,
                output_png,
                threshold,
                chess_ring: parse_flag_enum::<ChessRing>(chess_ring.as_deref())?,
                nms_radius,
                min_cluster_size,
                refiner: parse_flag_enum::<RefinerSel>(refiner.as_deref())?,
                on_refiner_reject: parse_flag_enum::<OnRefinerReject>(
                    on_refiner_reject.as_deref(),
                )?,
                upscale_factor,
            };
            apply_overrides(&mut cfg, overrides);

            #[cfg(not(feature = "tracing"))]
            {
                let log_level = cfg
                    .log_level
                    .as_deref()
                    .map(LevelFilter::from_str)
                    .transpose()?
                    .unwrap_or(LevelFilter::Info);
                logger::init_with_level(log_level)?;
            }
            run_detection(cfg, report)
        }
    }
}

fn parse_flag_enum<T>(value: Option<&str>) -> Result<Option<T>>
where
    T: DeserializeOwned,
{
    match value {
        Some(raw) => {
            let json = format!("\"{raw}\"");
            let parsed = serde_json::from_str(&json)?;
            Ok(Some(parsed))
        }
        None => Ok(None),
    }
}

#[cfg(feature = "tracing")]
fn init_tracing(json: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    if json {
        let _ = fmt()
            .with_env_filter(filter)
            .with_span_events(FmtSpan::CLOSE)
            .json()
            .flatten_event(true)
            .finish()
            .try_init();
    } else {
        let _ = fmt()
            .with_env_filter(filter)
            .with_span_events(FmtSpan::CLOSE)
            .with_timer(fmt::time::Uptime::default())
            .finish()
            .try_init();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_flag_parses_every_level() {
        for (name, expected) in [
            ("fast", Level::Fast),
            ("balanced", Level::Balanced),
            ("thorough", Level::Thorough),
        ] {
            let cli = Cli::try_parse_from(["chess-corners", "run", "c.json", "--level", name])
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let Commands::Run { level, .. } = cli.command;
            assert_eq!(level, Some(expected));
        }
        assert!(
            Cli::try_parse_from(["chess-corners", "run", "c.json", "--level", "best"]).is_err()
        );
    }
}
