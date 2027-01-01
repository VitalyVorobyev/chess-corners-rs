use anyhow::Result;
use chess_corners::{OnReject, SearchScale};
use clap::{Parser, Subcommand};
use serde::de::{value::Error as NameError, DeserializeOwned, IntoDeserializer};
use std::path::PathBuf;

mod commands;

#[cfg(not(feature = "tracing"))]
mod logger;
#[cfg(not(feature = "tracing"))]
use log::LevelFilter;
#[cfg(not(feature = "tracing"))]
use std::str::FromStr;

use commands::{apply_overrides, load_config, run_detection, DetectionOverrides, Level};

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
    /// Run detection from a config JSON.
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
        /// Output JSON path override.
        #[arg(long)]
        output_json: Option<PathBuf>,
        /// Output overlay PNG path override.
        #[arg(long)]
        output_png: Option<PathBuf>,
        /// Acceptance threshold override: an absolute floor on the raw
        /// response (non-negative, native score units).
        #[arg(long)]
        threshold: Option<f32>,
        /// Resolution at which corners are searched, relative to the image:
        /// `half`, `full`, `double`, `triple` or `quadruple`.
        #[arg(long, value_parser = parse_name::<SearchScale>)]
        scale: Option<SearchScale>,
        /// Half-size in pixels of the image refiner's patch (1..=255).
        #[arg(long)]
        refiner_radius: Option<i32>,
        /// What happens to a corner the image refiner rejects or does not
        /// converge on: `drop` or `keep_center_of_mass`.
        #[arg(long, value_parser = parse_name::<OnReject>)]
        on_reject: Option<OnReject>,
        /// Keep every corner at the center of mass of the response instead of
        /// refining it on the image.
        #[arg(long, conflicts_with_all = ["refiner_radius", "on_reject"])]
        no_refiner: bool,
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
            output_json,
            output_png,
            threshold,
            scale,
            refiner_radius,
            on_reject,
            no_refiner,
            report,
            #[cfg(feature = "tracing")]
            json_trace,
        } => {
            #[cfg(feature = "tracing")]
            init_tracing(json_trace);
            let mut cfg = load_config(&config, level)?;
            let overrides = DetectionOverrides {
                output_json,
                output_png,
                threshold,
                scale,
                refiner_radius,
                on_reject,
                no_refiner,
            };
            apply_overrides(&mut cfg, overrides)?;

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

/// Read a flag's value as the config file names it.
fn parse_name<T: DeserializeOwned>(name: &str) -> Result<T, NameError> {
    T::deserialize(name.into_deserializer())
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

    #[test]
    fn no_refiner_conflicts_with_the_settings_of_one() {
        let parse = |flags: &[&str]| {
            Cli::try_parse_from(["chess-corners", "run", "c.json"].iter().chain(flags)).is_ok()
        };
        assert!(parse(&["--no-refiner", "--scale", "quadruple"]));
        assert!(parse(&[
            "--refiner-radius",
            "1",
            "--on-reject",
            "keep_center_of_mass"
        ]));
        assert!(!parse(&["--scale", "huge"]));
        assert!(!parse(&["--no-refiner", "--refiner-radius", "1"]));
        assert!(!parse(&["--no-refiner", "--on-reject", "drop"]));
    }
}
