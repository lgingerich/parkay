//! Project tasks for parkay: checks, benchmarking, fuzzing, assembly, and profiling.
//!
//! Run `cargo xtask help` for usage. Commands shell out to cargo, `cargo-fuzz`,
//! `cargo-show-asm`, `samply`, `git`, and macOS tools. Long output goes to a log file
//! under `target/xtask/`, and the terminal gets a short summary, so a command's result
//! costs a few lines to read.

mod asm;
mod bench;
mod check;
mod clean;
mod fuzz;
mod layers;
mod profile;
mod status;
mod util;

use std::env;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[cfg(test)]
pub(crate) use util::TempDir;
pub(crate) use util::{
    ChildGuard, Lock, cargo, collect_panic_block, lock, output, output_checked, parse_name,
    read_lock_owner, rel_path, root, run, run_logged, run_logged_fresh, tail, xtask_dir,
};

#[derive(Parser)]
#[command(
    name = "cargo xtask",
    about = "Project tasks for parkay: checks, benchmarking, fuzzing, assembly, and profiling."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the CI checks in order and stop at the first failure.
    Check(check::Args),
    /// Build and run Criterion benchmarks with machine checks and provenance.
    Bench(bench::Args),
    /// Print a comparison table of saved benchmark baselines.
    Report(bench::ReportArgs),
    /// Record the working tree (untracked files included) as `refs/xtask/NAME`.
    Snapshot(bench::SnapshotArgs),
    /// Run cargo-fuzz targets in parallel, replay saved artifacts, or minimize corpora.
    Fuzz(fuzz::Args),
    /// Show a function's assembly, or save it and diff against a later build.
    Asm(asm::Args),
    /// Profile one benchmark with samply or macOS `sample` (`--text` / `--breakdown`).
    Profile(profile::Args),
    /// Show saved baselines, snapshots, reference status, asm/profile saves, and fuzz state.
    Status,
    /// Remove transient xtask logs/caches or explicitly named saved artifacts.
    Clean(clean::Args),
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(2).collect();
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Check(args) => check::check(&args),
        Commands::Bench(args) => bench::bench(&args, &raw_args),
        Commands::Report(args) => bench::report(&args),
        Commands::Snapshot(args) => bench::snapshot(&args),
        Commands::Fuzz(args) => fuzz::fuzz(&args),
        Commands::Asm(args) => asm::asm(&args),
        Commands::Profile(args) => profile::profile(&args, &raw_args),
        Commands::Status => {
            status::status();
            Ok(())
        }
        Commands::Clean(args) => clean::clean(&args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("xtask: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory, Parser};

    use super::{Cli, Lock, parse_name};
    use crate::util::lock_holder_message;

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn cli_accepts_valid_modes_and_rejects_conflicts() {
        // The accepted side of each rule below, so a rule cannot reject too much.
        let ok_cases: &[&[&str]] = &[
            &["xtask", "check", "--fast", "--filter", "test(tail)"],
            &["xtask", "bench", "--against", "base", "--save", "exp"],
            &["xtask", "bench", "--bench", "thrift", "--reference"],
            &[
                "xtask",
                "bench",
                "--bench",
                "column",
                "--reference",
                "--entry",
                "int32",
            ],
            &["xtask", "fuzz", "--all", "--replay"],
            &["xtask", "fuzz", "--all", "--minimize"],
            &[
                "xtask",
                "profile",
                "--entry",
                "medium",
                "--workload",
                "open",
                "--breakdown",
            ],
            &["xtask", "asm", "--save", "before"],
            &["xtask", "asm", "skip_nested", "--full"],
        ];
        for case in ok_cases {
            assert!(Cli::try_parse_from(*case).is_ok(), "should parse: {case:?}");
        }
        let bad_cases: &[&[&str]] = &[
            &["xtask", "bench", "--rounds", "4"],
            &["xtask", "bench", "--against", "base"],
            &["xtask", "bench", "--reference", "--save", "x"],
            &["xtask", "bench", "--reference", "--files", "dir"],
            &["xtask", "bench", "--list", "--save", "x"],
            &["xtask", "bench", "--baseline", "x"],
            &["xtask", "bench", "--kernels"],
            &["xtask", "bench", "^medium/"],
            &["xtask", "fuzz", "--all", "--replay", "--seconds", "10"],
            &["xtask", "fuzz", "--all", "--minimize", "--seconds", "10"],
            &["xtask", "fuzz", "--all", "--minimize", "--replay"],
            &["xtask", "profile", "--entry", "medium"],
            &["xtask", "asm", "--rust", "--save", "x"],
            &["xtask", "asm", "--full", "--diff", "x"],
        ];
        for case in bad_cases {
            assert!(
                Cli::try_parse_from(*case).is_err(),
                "should reject: {case:?}"
            );
        }
    }

    #[test]
    fn parse_name_blocks_traversal_bad_prefixes_and_reserved_paired_suffixes() {
        for ok in ["base", "v1.2_a-b", "foo.alpha", "foo.c", "foo.a1b"] {
            assert!(parse_name(ok).is_ok(), "{ok} should be valid");
        }
        for bad in [
            "", ".", "..", ".hidden", "-flag", "a..b", "a/b", "../x", "foo.a", "foo.b", "foo.a1",
            "foo.b12",
        ] {
            assert!(parse_name(bad).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn lock_holder_reports_active_measurement_or_accurate_fallback() {
        assert_eq!(
            lock_holder_message(Lock::Build, Some("pid 42: cargo xtask bench")),
            "a measurement is running (pid 42: cargo xtask bench)"
        );
        assert_eq!(
            lock_holder_message(Lock::Measure, Some("pid 42: cargo xtask bench")),
            "a measurement is running (pid 42: cargo xtask bench)"
        );
        assert_eq!(
            lock_holder_message(Lock::Build, None),
            "a measurement is running"
        );
        assert_eq!(
            lock_holder_message(Lock::Measure, None),
            "another cargo xtask check, fuzz, or asm run is running"
        );
    }
}
