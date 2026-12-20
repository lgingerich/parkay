//! `bench`, `report`, and `snapshot`: measuring, and knowing what was measured.
//!
//! A benchmark result is only as good as two facts recorded beside it: which code ran
//! and what else the machine was doing. `bench` checks the machine before measuring,
//! records both facts in `target/xtask/runs/NAME.txt`, and runs the bench binaries
//! directly, so cargo's build lock is free while it measures. `--against` compares two
//! versions of the code in alternating rounds on the same machine, because drift
//! between runs minutes apart is as large as many of the changes being judged.
//!
//! When the two sides' harnesses differ only in a fixture generator, `--against` compares
//! the entries whose inputs are proven identical on both sides and leaves out the rest
//! (see `harness.rs`). The arrow-rs reference is saved and judged result by result (see
//! `reference.rs`).

pub(crate) mod git;
mod harness;
pub(crate) mod machine;
mod reference;
mod report;

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime};

use crate::{Lock, cargo, lock, output_checked, parse_name, rel_path, run_logged, tail, xtask_dir};

pub use git::{SnapshotArgs, snapshot};
pub use harness::cached_fingerprints;
pub use reference::{Now, References};
pub use report::{ReportArgs, report};

use git::{Tree, export, git as run_git, resolve, working_tree};
use harness::{
    Comparison, Fingerprints, HarnessDifference, differing_harness_paths, harness_key,
    save_benchmark_list,
};
use machine::{KeepAwake, conditions, local_time, refuse_if_noisy, settle, sleeps_between};
use reference::RunFacts;
use report::{Record, problems_note, slept_note, table};

/// Default alternating rounds for `--against`: 6 rounds is the minimum for a two-sided
/// paired sign test to reach `p <= 0.05` (`2 / 2^6 = 0.031`).
const ROUNDS_DEFAULT: u32 = 6;
pub const ROUNDS_MAX: u32 = 20;

/// The baseline name plain `bench` runs (without `--save` or `--reference`) save under.
const LATEST: &str = "latest";

/// The baseline name the arrow-rs reference is saved under.
pub const REFERENCE: &str = "reference";

/// The compute-bound control workload run in every group to detect CPU clock drift.
pub const CONTROL: &str = "scan";

/// The group of benchmark `name` (`GROUP/WORKLOAD`).
pub fn group_of(name: &str) -> &str {
    name.rsplit_once('/').map_or("", |(group, _)| group)
}

/// Which Criterion bench target to build and run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, clap::ValueEnum)]
pub enum BenchTarget {
    /// Opening files and planning queries over the corpus (`benches/metadata.rs`).
    #[default]
    Metadata,
    /// Thrift compact-protocol reader kernel benchmarks (`benches/thrift.rs`).
    Thrift,
    /// Reading column chunks into caller buffers (`benches/column.rs`).
    Column,
    /// Page-index/Bloom pruning, row selection, and predicate filtering (`benches/pruning.rs`).
    Pruning,
    /// End-to-end `parkay-arrow` record-batch reads (`crates/parkay-arrow/benches/arrow_read.rs`).
    Arrow,
}

impl BenchTarget {
    /// Every bench target.
    pub const ALL: [Self; 5] = [
        Self::Metadata,
        Self::Thrift,
        Self::Column,
        Self::Pruning,
        Self::Arrow,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metadata => "metadata",
            Self::Thrift => "thrift",
            Self::Column => "column",
            Self::Pruning => "pruning",
            Self::Arrow => "arrow",
        }
    }

    /// Workspace package that defines this bench target.
    pub const fn cargo_package(self) -> &'static str {
        match self {
            Self::Metadata | Self::Thrift | Self::Column | Self::Pruning => "parkay",
            Self::Arrow => "parkay-arrow",
        }
    }

    /// Cargo `--bench` target name inside [`Self::cargo_package`].
    pub const fn cargo_bench_name(self) -> &'static str {
        match self {
            Self::Arrow => "arrow_read",
            Self::Metadata | Self::Thrift | Self::Column | Self::Pruning => self.as_str(),
        }
    }

    /// Repository-relative path to this target's bench source file.
    pub fn source_path(self) -> String {
        match self {
            Self::Arrow => "crates/parkay-arrow/benches/arrow_read.rs".to_owned(),
            Self::Metadata | Self::Thrift | Self::Column | Self::Pruning => {
                format!("crates/parkay/benches/{}.rs", self.as_str())
            }
        }
    }

    pub const fn needs_internals(self) -> bool {
        matches!(self, Self::Thrift)
    }

    /// The prefix this target's benchmark groups carry, which is how a saved benchmark
    /// is told apart from another target's. `metadata` groups carry none.
    pub const fn group_prefix(self) -> &'static str {
        match self {
            Self::Metadata => "",
            Self::Thrift => "thrift_",
            Self::Column => "column_",
            Self::Pruning => "pruning_",
            Self::Arrow => "arrow_",
        }
    }

    pub fn from_benchmark_name(name: &str) -> Self {
        if name.starts_with(Self::Thrift.group_prefix()) {
            Self::Thrift
        } else if name.starts_with(Self::Column.group_prefix()) {
            Self::Column
        } else if name.starts_with(Self::Pruning.group_prefix()) {
            Self::Pruning
        } else if name.starts_with(Self::Arrow.group_prefix()) {
            Self::Arrow
        } else {
            Self::Metadata
        }
    }

    /// The command that saves this target's arrow-rs reference.
    pub const fn reference_command(self) -> &'static str {
        match self {
            Self::Metadata => "cargo xtask bench --reference",
            Self::Thrift => "cargo xtask bench --reference --bench thrift",
            Self::Column => "cargo xtask bench --reference --bench column",
            Self::Pruning => "cargo xtask bench --reference --bench pruning",
            Self::Arrow => "cargo xtask bench --reference --bench arrow",
        }
    }
}

/// A name from a paired `--against` run: a round set (`NAME.a`, `NAME.b`) or one of its
/// rounds (`NAME.a3`, `NAME.b3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundName<'a> {
    pub base: &'a str,
    pub side: char,
    /// The round number, or `None` for the round set itself.
    pub round: Option<u32>,
}

impl<'a> RoundName<'a> {
    pub fn parse(name: &'a str) -> Option<Self> {
        let (base, suffix) = name.rsplit_once('.')?;
        if base.is_empty() {
            return None;
        }
        let mut chars = suffix.chars();
        let side = chars.next().filter(|side| matches!(side, 'a' | 'b'))?;
        let digits = chars.as_str();
        let round = if digits.is_empty() {
            None
        } else if digits.bytes().all(|byte| byte.is_ascii_digit()) {
            Some(digits.parse().ok()?)
        } else {
            return None;
        };
        Some(Self { base, side, round })
    }

    /// True for a round set (`NAME.a`), false for one of its rounds (`NAME.a3`).
    pub const fn is_set(self) -> bool {
        self.round.is_none()
    }
}

impl fmt::Display for BenchTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(clap::Args)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "clap CLI flags for bench modes"
)]
pub struct Args {
    /// Bench target to build and measure.
    #[arg(long, value_enum, default_value_t = BenchTarget::Metadata)]
    pub bench: BenchTarget,
    /// Comma-separated corpus entry (group) names, such as `medium,nested`.
    #[arg(long, value_name = "NAMES")]
    pub entry: Option<String>,
    /// Comma-separated workload names, such as `open_all`.
    #[arg(long, value_name = "NAMES")]
    pub workload: Option<String>,
    /// Save the run as baseline NAME.
    #[arg(
        long,
        value_name = "NAME",
        value_parser = parse_name,
        conflicts_with = "reference"
    )]
    pub save: Option<String>,
    /// Measure REF (commit, branch, or `snapshot` name) against the working tree in
    /// alternating rounds. Needs `--save NAME`. If the sides' fixture generators differ
    /// (`bench-support/src/columns.rs` under `--bench column`), compares only the entries
    /// whose fixtures are identical on both sides and lists the rest; any other harness
    /// difference refuses.
    #[arg(
        long,
        value_name = "REF",
        requires = "save",
        conflicts_with = "reference"
    )]
    pub against: Option<String>,
    /// Alternating rounds for `--against` (>= 6 needed for `p <= 0.05` sign test).
    #[arg(
        long,
        default_value_t = ROUNDS_DEFAULT,
        value_parser = clap::value_parser!(u32).range(1..=i64::from(ROUNDS_MAX)),
        requires = "against"
    )]
    pub rounds: u32,
    /// Shorten warm-up and measurement of an unpaired run (1 s / 3 s); explore with it,
    /// decide with `--against`, whose rounds always use those times.
    #[arg(long, conflicts_with = "against")]
    pub quick: bool,
    /// Add the footer and page index of every `.parquet` file in DIR.
    #[arg(long, value_name = "DIR")]
    pub files: Option<PathBuf>,
    /// Measure even when machine hygiene checks report problems (recorded in provenance).
    #[arg(long)]
    pub allow_noisy: bool,
    /// Run only arrow-rs and floor benchmarks and save them as `reference`. With
    /// `--entry`/`--workload`, refreshes just those results; each saved result is judged
    /// current or stale on its own. Not with `--files`: a reference is judged against the
    /// built-in corpus, and those files change outside the checkout.
    #[arg(long, conflicts_with = "files")]
    pub reference: bool,
    /// List the exact benchmarks that would run and exit without measuring.
    #[arg(
        long,
        conflicts_with_all = ["save", "against", "rounds", "quick", "allow_noisy"]
    )]
    pub list: bool,
}

fn validate_args(args: &Args) -> Result<(), String> {
    if args.save.as_deref() == Some(REFERENCE) {
        return Err(format!(
            "`{REFERENCE}` is reserved for `--reference`; choose another --save NAME"
        ));
    }
    Ok(())
}

/// Lists `(group, workload, path)` for every benchmark directory under `criterion`,
/// skipping Criterion's `report/` directory and non-directories.
pub(crate) fn criterion_bench_dirs(criterion: &Path) -> Vec<(String, String, PathBuf)> {
    let mut dirs = Vec::new();
    for group in std::fs::read_dir(criterion).into_iter().flatten().flatten() {
        let group_path = group.path();
        if !group_path.is_dir() {
            continue;
        }
        let Ok(group_name) = group.file_name().into_string() else {
            continue;
        };
        if group_name == "report" {
            continue;
        }
        for bench in std::fs::read_dir(&group_path)
            .into_iter()
            .flatten()
            .flatten()
        {
            let bench_path = bench.path();
            if !bench_path.is_dir() {
                continue;
            }
            let Ok(workload) = bench.file_name().into_string() else {
                continue;
            };
            dirs.push((group_name.clone(), workload, bench_path));
        }
    }
    dirs
}

fn run_name(args: &Args) -> String {
    if args.reference {
        format!("{REFERENCE}-{}", args.bench)
    } else {
        args.save.as_deref().unwrap_or(LATEST).to_owned()
    }
}

pub fn canonicalize_files(files: Option<&Path>) -> Result<Option<PathBuf>, String> {
    files
        .map(|dir| {
            std::fs::canonicalize(dir).map_err(|e| format!("--files {}: {e}", rel_path(dir)))
        })
        .transpose()
}

fn list_benchmarks(
    bench: BenchTarget,
    filter: Option<&str>,
    files: Option<&Path>,
    reference: bool,
) -> Result<(), String> {
    let _lock = lock(Lock::Build, "bench --list")?;
    let log = fresh_log("list")?;
    let binary = build_bench(&crate::root(), None, None, bench, &log)?;
    let side = Side {
        label: "b",
        tree: working_tree()?,
        package: crate::root(),
        binary,
    };
    let selection = select(&side, filter, files, reference)?;
    selection.require_measurable(filter, reference)?;
    save_benchmark_list(
        bench,
        &harness_key(&side.tree, bench, files)?,
        &selection.everything,
    );
    // Listing stays quick: the reference is judged with fingerprints a bench run cached.
    let now = Now::of(&side.tree, bench, cached_fingerprints(&side.tree, bench))?;
    let references = References::load(bench, now);
    print_selection_note(&selection, &selection.chosen, &references, reference);
    for name in &selection.chosen {
        println!("{name}");
    }
    Ok(())
}

pub fn bench(args: &Args, raw_args: &[String]) -> Result<(), String> {
    validate_args(args)?;
    let filter = filter_regex(args.entry.as_deref(), args.workload.as_deref(), args.bench)?;
    let files = canonicalize_files(args.files.as_deref())?;

    if args.list {
        return list_benchmarks(
            args.bench,
            filter.as_deref(),
            files.as_deref(),
            args.reference,
        );
    }

    let label = format!("bench {}", raw_args.join(" "));
    let _lock = lock(Lock::Measure, label.trim_end())?;
    let name = run_name(args);
    let name = name.as_str();
    let log = fresh_log(name)?;

    // Refuse early, before a build that can take minutes, if the sides cannot be compared
    // or the machine is unusable.
    let Trees {
        working,
        against,
        difference,
    } = resolve_trees(args)?;
    refuse_if_noisy(&conditions(), args.allow_noisy)?;

    let sides = build_sides(working, against, args.bench, &log)?;
    let run_base = RunSettingsBase {
        bench: args.bench,
        filter: filter.as_deref(),
        files: files.as_deref(),
        log: &log,
    };
    let Plan {
        selection,
        comparison,
        mut references,
        harness_key: hkey,
    } = plan(&sides, &difference, args.reference, &run_base)?;
    let chosen = comparison
        .as_ref()
        .map_or(&selection.chosen, |comparison| &comparison.compared);
    print_selection_note(&selection, chosen, &references, args.reference);

    let measured = settle(args.allow_noisy)?;
    clear_previous_run(args, name, chosen, &mut references)?;

    let started_at = SystemTime::now();
    let started = local_time();
    let _awake = KeepAwake::start();
    let criterion_filter = criterion_filter(chosen);
    let run_settings = RunSettings {
        filter: &criterion_filter,
        bench: args.bench,
        short_times: args.quick || args.against.is_some(),
        files: files.as_deref(),
        log: &log,
    };
    if args.against.is_some() {
        alternate(&sides, args.rounds, name, &run_settings)?;
    } else {
        let baseline = if args.reference { REFERENCE } else { name };
        measure(&sides[0], baseline, &run_settings)?;
    }
    let finished = local_time();
    let slept = sleeps_between(&started, &finished);

    let record_path = Record {
        name,
        bench: args.bench,
        args: raw_args,
        started: &started,
        finished: &finished,
        sides: &sides,
        quick: args.quick,
        rounds: args.against.as_ref().map(|_| args.rounds),
        conditions: &measured,
        allow_noisy: args.allow_noisy,
        slept: &slept,
        log: &log,
        harness_key: hkey,
        comparison: comparison.as_ref(),
    }
    .write()?;
    println!("recorded: {}", rel_path(&record_path));
    if args.reference {
        let problems = problems_note(&measured.problems);
        let slept_note = slept_note(&slept);
        let run = RunFacts {
            started: &started,
            problems: &problems,
            slept: &slept_note,
        };
        references.record(chosen, &run)?;
    }

    check_slept(&slept)?;
    let sets = result_sets(args, name);
    println!();
    table(&sets, Some(started_at), false, false)
}

/// Removes what an earlier run saved under `name`. The provenance record goes first, so
/// a failed or interrupted run cannot leave an old record beside partial results. A
/// reference run replaces only the results it is about to measure (`chosen`), or all of
/// them when unfiltered, and forgets their records before removing them.
fn clear_previous_run(
    args: &Args,
    name: &str,
    chosen: &[String],
    references: &mut References,
) -> Result<(), String> {
    let criterion = crate::root().join("target/criterion");
    let filtered = args.entry.is_some() || args.workload.is_some();
    if args.reference {
        references.forget(filtered.then_some(chosen))?;
    }
    drop(std::fs::remove_file(
        xtask_dir("runs")?.join(format!("{name}.txt")),
    ));
    let stale = match (args.reference, filtered) {
        (true, true) => chosen
            .iter()
            .map(|benchmark| criterion.join(benchmark).join(REFERENCE))
            .collect(),
        (true, false) => baseline_dirs(&criterion, Baselines::Reference(args.bench)),
        (false, _) => baseline_dirs(&criterion, Baselines::Named(name)),
    };
    for dir in stale {
        drop(std::fs::remove_dir_all(dir));
    }
    Ok(())
}

fn check_slept(slept: &[String]) -> Result<(), String> {
    if !slept.is_empty() {
        return Err(format!(
            "the machine slept during the run ({}); its results are not valid. \
             Keep the lid open and the machine on AC power, and run it again.",
            slept.join(", ")
        ));
    }
    Ok(())
}

fn fresh_log(name: &str) -> Result<PathBuf, String> {
    let log = xtask_dir("bench")?.join(format!("{name}.log"));
    // A stale log from an earlier run with this name would be appended to.
    drop(std::fs::remove_file(&log));
    Ok(log)
}

/// The trees a run measures: the working tree (side `b`), and for `--against`, side `a`.
struct Trees {
    working: Tree,
    against: Option<Tree>,
    /// How the two sides' harnesses differ.
    difference: HarnessDifference,
}

/// Resolves the trees a run measures, and refuses a paired run whose harnesses differ
/// so that no entry could be compared, before anything is built or measured.
fn resolve_trees(args: &Args) -> Result<Trees, String> {
    let working = working_tree()?;
    let mut difference = HarnessDifference::Identical;
    let against = if let Some(reference) = args.against.as_deref() {
        let commit = resolve(reference)?;
        let tree = Tree {
            hash: run_git(&["rev-parse", &format!("{commit}^{{tree}}")])?,
            commit,
            dirty: false,
        };
        difference = HarnessDifference::of(
            &differing_harness_paths(&tree, &working, args.bench)?,
            args.bench,
        );
        if let Some(refusal) = difference.refusal(args.bench) {
            return Err(refusal);
        }
        if tree.hash != working.hash && same_codegen_inputs(&tree, &working) {
            println!(
                "warning: side a and side b have different trees, but `crates/`, `Cargo.toml`, and \
                 `Cargo.lock` are identical (no codegen change expected in `{}`)",
                args.bench
            );
        }
        Some(tree)
    } else {
        None
    };
    Ok(Trees {
        working,
        against,
        difference,
    })
}

/// Builds the bench binary of the `working` tree and of `against`, if any, returned as
/// side `a` (if any), then `b`.
fn build_sides(
    working: Tree,
    against: Option<Tree>,
    bench: BenchTarget,
    log: &Path,
) -> Result<Vec<Side>, String> {
    println!("building benchmarks (log: {})", rel_path(log));
    let side_b = Side {
        label: "b",
        tree: working,
        package: crate::root(),
        binary: build_bench(&crate::root(), None, None, bench, log)?,
    };
    let Some(tree_a) = against else {
        return Ok(vec![side_b]);
    };

    let package_a = export(&tree_a.commit)?;
    // Build side `a` in its own target directory so Cargo cannot collide with side `b`'s
    // executable path or reuse side `b`'s artifact.
    let target_a = xtask_dir("against-target")?;
    let binary_a = build_bench(&package_a, Some(&target_a), None, bench, log)?;
    if binary_a == side_b.binary {
        return Err(format!(
            "internal error: both --against sides resolved to the same binary ({})",
            rel_path(&binary_a)
        ));
    }
    let side_a = Side {
        label: "a",
        tree: tree_a,
        package: package_a,
        binary: binary_a,
    };
    Ok(vec![side_a, side_b])
}

/// True when `crates/`, `Cargo.toml`, and `Cargo.lock` have identical git tree/blob hashes
/// between `a` and `b` (for example, when only docs, tests, or `xtask/` changed).
fn same_codegen_inputs(a: &Tree, b: &Tree) -> bool {
    ["crates", "Cargo.toml", "Cargo.lock"].iter().all(|path| {
        let rev_a = run_git(&["rev-parse", &format!("{}:{path}", a.hash)]).ok();
        let rev_b = run_git(&["rev-parse", &format!("{}:{path}", b.hash)]).ok();
        rev_a.is_some() && rev_a == rev_b
    })
}

/// What a measuring run settles before it measures.
struct Plan {
    /// What the working tree (side `b`) lists and chooses.
    selection: Selection,
    /// For a paired run across differing fixture generators, what it compares.
    comparison: Option<Comparison>,
    /// The saved reference, judged against the working tree.
    references: References,
    /// The working tree's harness key.
    harness_key: String,
}

/// Selects the benchmarks of the last of `sides` (the working tree), fingerprints its
/// fixtures, loads the saved reference, and, when the sides' fixture generators differ,
/// classifies the entries the run can compare.
fn plan(
    sides: &[Side],
    difference: &HarnessDifference,
    reference: bool,
    run: &RunSettingsBase<'_>,
) -> Result<Plan, String> {
    let active_side = &sides[sides.len() - 1];
    let selection = select(active_side, run.filter, run.files, reference)?;
    selection.require_measurable(run.filter, reference)?;
    let harness_key = harness_key(&active_side.tree, run.bench, run.files)?;
    save_benchmark_list(run.bench, &harness_key, &selection.everything);
    let fingerprints = side_fingerprints(active_side, run.bench, run.log);
    let comparison = match difference {
        HarnessDifference::Fixtures { generator } => Some(compare_shared_entries(
            &sides[0],
            &selection,
            fingerprints.as_ref(),
            generator,
            run,
        )?),
        HarnessDifference::Identical | HarnessDifference::Shared { .. } => None,
    };
    let now = Now::of(&active_side.tree, run.bench, fingerprints)?;
    Ok(Plan {
        selection,
        comparison,
        references: References::load(run.bench, now),
        harness_key,
    })
}

/// What every bench binary run of one invocation shares, for listing and probing side `a`.
struct RunSettingsBase<'a> {
    bench: BenchTarget,
    filter: Option<&'a str>,
    files: Option<&'a Path>,
    log: &'a Path,
}

/// The fingerprints of `side`'s fixtures, or `None` (with a warning) when the probe
/// fails: then results are keyed by the whole harness and no entry is comparable.
fn side_fingerprints(side: &Side, bench: BenchTarget, log: &Path) -> Option<Fingerprints> {
    match harness::fingerprints(&side.package, &side.tree, bench, log) {
        Ok(fingerprints) => fingerprints,
        Err(message) => {
            println!("warning: side {}: {message}", side.label);
            None
        }
    }
}

/// Classifies the benchmarks selected on both sides of a paired run whose fixture
/// generators differ, prints what is compared and what is left out and why, and refuses
/// when nothing is comparable.
fn compare_shared_entries(
    side_a: &Side,
    selection_b: &Selection,
    fingerprints_b: Option<&Fingerprints>,
    generator: &'static str,
    run: &RunSettingsBase<'_>,
) -> Result<Comparison, String> {
    let selection_a = select(side_a, run.filter, run.files, false)?;
    let fingerprints_a = side_fingerprints(side_a, run.bench, run.log).unwrap_or_default();
    let comparison = Comparison::classify(
        generator,
        &selection_a.chosen,
        &selection_b.chosen,
        &fingerprints_a,
        fingerprints_b.unwrap_or(&Fingerprints::new()),
    );
    println!("{}", comparison.statement());
    for line in comparison.summary_lines() {
        println!("  {line}");
    }
    if comparison
        .compared
        .iter()
        .all(|name| Role::of(name) == Role::Control)
    {
        return Err(
            "no entry is comparable between the sides (see the reasons above); \
             nothing was measured"
                .into(),
        );
    }
    Ok(comparison)
}

fn result_sets(args: &Args, name: &str) -> Vec<String> {
    if args.against.is_some() {
        vec![format!("{name}.a"), format!("{name}.b")]
    } else if args.reference {
        vec![REFERENCE.to_owned()]
    } else {
        vec![name.to_owned()]
    }
}

/// Saved Criterion baseline directories, selected by what saved them.
#[derive(Clone, Copy)]
pub enum Baselines<'a> {
    /// `reference/` in every group of one bench target.
    Reference(BenchTarget),
    /// Plain `NAME/` and the paired rounds `NAME.a<N>/` and `NAME.b<N>/`.
    Named(&'a str),
}

/// The existing directories under `criterion` that `selection` names. Saving under a
/// name removes all of them first, so switching between plain and paired `--against`
/// runs under one name cannot leave orphaned baselines; `clean` removes the same set.
pub fn baseline_dirs(criterion: &Path, selection: Baselines<'_>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for (group_name, _, bench_dir) in criterion_bench_dirs(criterion) {
        match selection {
            Baselines::Reference(bench) => {
                let dir = bench_dir.join(REFERENCE);
                if BenchTarget::from_benchmark_name(&group_name) == bench && dir.is_dir() {
                    dirs.push(dir);
                }
            }
            Baselines::Named(name) => {
                for entry in std::fs::read_dir(&bench_dir)
                    .into_iter()
                    .flatten()
                    .flatten()
                {
                    let Ok(entry_name) = entry.file_name().into_string() else {
                        continue;
                    };
                    let is_member = entry_name == name
                        || RoundName::parse(&entry_name)
                            .is_some_and(|round| round.base == name && !round.is_set());
                    let path = entry.path();
                    if is_member && path.is_dir() {
                        dirs.push(path);
                    }
                }
            }
        }
    }
    dirs
}

/// Builds a Criterion regex from comma-separated `--entry` (group) and `--workload`
/// names, matched whole. Under `thrift`, `--entry medium` matches both `medium` and
/// `thrift_medium`; under `column`, a name matches with or without `column_`.
pub fn filter_regex(
    entries: Option<&str>,
    workloads: Option<&str>,
    bench: BenchTarget,
) -> Result<Option<String>, String> {
    let alternatives = |names: &str| -> Result<String, String> {
        let names: Vec<String> = names
            .split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(escape)
            .collect();
        if names.is_empty() {
            return Err("--entry and --workload need at least one name".into());
        }
        Ok(format!("(?:{})", names.join("|")))
    };
    let entry_prefix = match bench {
        BenchTarget::Metadata => "",
        BenchTarget::Thrift => "(?:thrift_)?",
        BenchTarget::Column => "(?:column_)?",
        BenchTarget::Pruning => "(?:pruning_)?",
        BenchTarget::Arrow => "(?:arrow_)?",
    };
    match (entries, workloads) {
        (Some(entries), Some(workloads)) => Ok(Some(format!(
            "^{entry_prefix}{}/{}$",
            alternatives(entries)?,
            alternatives(workloads)?
        ))),
        (Some(entries), None) => Ok(Some(format!("^{entry_prefix}{}/", alternatives(entries)?))),
        (None, Some(workloads)) => Ok(Some(format!("/{}$", alternatives(workloads)?))),
        (None, None) => Ok(None),
    }
}

/// Settings shared by every bench binary run of one `bench` invocation.
struct RunSettings<'a> {
    /// The criterion filter naming exactly the selected benchmarks.
    filter: &'a str,
    bench: BenchTarget,
    /// Warm up for 1 s and measure for 3 s, not Criterion's 3 s and 5 s. Paired rounds
    /// always do: their verdict comes from the median over rounds and a sign test, not
    /// from the precision within one round. The same tree paired against itself gave
    /// the same noise and no false verdict at both settings (see `docs/perf/README.md`).
    short_times: bool,
    files: Option<&'a Path>,
    log: &'a Path,
}

/// One version of the code under measurement: `a` is `--against`, `b` the working tree.
pub struct Side {
    pub label: &'static str,
    pub tree: Tree,
    pub package: PathBuf,
    pub binary: PathBuf,
}

/// Runs both sides in alternating rounds, `ab` then `ba`, so slow drift in the
/// machine falls on both sides alike.
fn alternate(sides: &[Side], rounds: u32, name: &str, run: &RunSettings<'_>) -> Result<(), String> {
    let (a, b) = (&sides[0], &sides[1]);
    for round in 1..=rounds {
        let order = if round % 2 == 1 { [a, b] } else { [b, a] };
        for side in order {
            let saved = format!("{name}.{}{round}", side.label);
            measure(side, &saved, run)?;
        }
    }
    Ok(())
}

/// Runs one bench binary, saving its results under Criterion baseline `baseline`, with
/// output appended to the log.
fn measure(side: &Side, baseline: &str, run: &RunSettings<'_>) -> Result<(), String> {
    let mut command = bench_command(&side.package, &side.binary, run.files);
    command
        .arg("--bench")
        // HTML reports take time after each benchmark and nobody reads them here.
        .arg("--noplot")
        .arg(run.filter)
        .args(["--save-baseline", baseline]);
    if run.short_times {
        command.args(["--warm-up-time", "1", "--measurement-time", "3"]);
    }
    let bench_name = run.bench.as_str();
    let started = Instant::now();
    let passed = run_logged(&mut command, run.log)?;
    println!(
        "  {baseline:<20} {bench_name:<10} {:>6.1}s",
        started.elapsed().as_secs_f64()
    );
    if passed {
        Ok(())
    } else {
        let text = std::fs::read_to_string(run.log).unwrap_or_default();
        Err(format!(
            "bench `{bench_name}` failed:\n{}\nfull output: {}",
            tail(&text, 20),
            rel_path(run.log)
        ))
    }
}

/// Sets the Criterion and corpus paths shared by bench and profile commands, and the
/// `--files DIR` whose footers join the corpus.
pub fn bench_env(command: &mut Command, files: Option<&Path>) {
    command
        .env("CRITERION_HOME", crate::root().join("target/criterion"))
        .env(
            "PARKAY_CORPUS_DIR",
            crate::root().join("target/bench-corpus"),
        );
    if let Some(files) = files {
        command.env("PARKAY_BENCH_DIR", files);
    }
}

/// A command running `side`'s bench binary as `cargo bench` would: from its package,
/// with results and the corpus in this checkout's `target/`, whichever side it is.
pub fn bench_command(package: &Path, binary: &Path, files: Option<&Path>) -> Command {
    let mut command = Command::new(binary);
    command.current_dir(package);
    bench_env(&mut command, files);
    command
}

/// The benchmarks in `binary` that the Criterion regex `filter` matches (all of them
/// without one).
pub fn benchmark_names(
    package: &Path,
    binary: &Path,
    files: Option<&Path>,
    filter: Option<&str>,
) -> Result<Vec<String>, String> {
    let mut command = bench_command(package, binary, files);
    command.args(["--bench", "--list"]).args(filter);
    let listing = output_checked(&mut command, "listing the benchmarks")?;
    Ok(listing
        .lines()
        .filter_map(|line| line.strip_suffix(": benchmark"))
        .map(str::to_owned)
        .collect())
}

/// Builds bench target `bench` in `package` and returns its binary. `profile`
/// overrides cargo's `bench` profile. Only passes `--features internals` for targets
/// that require it (`thrift`), so `metadata` compiles against parkay's public API.
pub fn build_bench(
    package: &Path,
    target_dir: Option<&Path>,
    profile: Option<&str>,
    bench: BenchTarget,
    log: &Path,
) -> Result<PathBuf, String> {
    let bench_name = bench.cargo_bench_name();
    let mut command = cargo();
    command.current_dir(package).args([
        "bench",
        "--locked",
        "--no-run",
        "-p",
        bench.cargo_package(),
        "--bench",
        bench_name,
    ]);
    if let Some(profile) = profile {
        command.args(["--profile", profile]);
    }
    if bench.needs_internals() {
        command.args(["--features", "internals"]);
    }
    command.arg("--message-format=json-render-diagnostics");
    if let Some(target_dir) = target_dir {
        command.env("CARGO_TARGET_DIR", target_dir);
    }
    let out = command
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to run cargo: {e}"))?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    append(log, &stderr)?;
    if !out.status.success() {
        return Err(format!(
            "building the benchmarks in {} failed:\n{}\nfull output: {}",
            rel_path(package),
            tail(&stderr, 20),
            rel_path(log)
        ));
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(bench_artifact)
        .find_map(|(name, binary)| (name == bench_name).then_some(binary))
        .ok_or_else(|| format!("cargo built no binary for bench `{bench_name}`"))
}

/// What a benchmark is for, from its name's last part.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// parkay's code: what runs by default.
    Parkay,
    /// Another reader doing the same work (`arrow_*`): saved once with `--reference`.
    Reference,
    /// A floor no reader can beat (`memcpy`, or `decompress` for a codec's own speed):
    /// context, saved with the reference.
    Floor,
    /// `scan`: a compute-bound floor that runs in every run as the control for drift.
    Control,
}

impl Role {
    pub fn of(name: &str) -> Self {
        let workload = name.rsplit('/').next().unwrap_or(name);
        if workload.starts_with("arrow_") {
            Self::Reference
        } else if workload == CONTROL {
            Self::Control
        } else if workload == "memcpy" || workload == "decompress" {
            Self::Floor
        } else {
            Self::Parkay
        }
    }
}

/// The benchmarks one side lists for a run.
struct Selection {
    /// Every benchmark matching the filter, in every role.
    matched: Vec<String>,
    /// The ones to run: those matching the filter in the roles the run is for, plus the
    /// control of every selected group.
    chosen: Vec<String>,
    /// Every benchmark the side has.
    everything: Vec<String>,
}

impl Selection {
    /// Refuses a run that would measure nothing but controls.
    fn require_measurable(&self, filter: Option<&str>, reference: bool) -> Result<(), String> {
        if self
            .chosen
            .iter()
            .all(|name| Role::of(name) == Role::Control)
        {
            return Err(format!(
                "no {} benchmark matches {}",
                if reference { "reference" } else { "parkay" },
                filter.map_or_else(|| "the corpus".to_owned(), |f| format!("`{f}`"))
            ));
        }
        Ok(())
    }
}

/// Lists `side`'s benchmarks and chooses those a run with `filter` measures.
fn select(
    side: &Side,
    filter: Option<&str>,
    files: Option<&Path>,
    reference: bool,
) -> Result<Selection, String> {
    let list = |pattern| benchmark_names(&side.package, &side.binary, files, pattern);
    let matched = list(filter)?;
    let everything = list(None)?;
    let mut chosen: Vec<String> = matched
        .iter()
        .filter(|name| match Role::of(name) {
            Role::Parkay => !reference,
            Role::Reference | Role::Floor => reference,
            Role::Control => true,
        })
        .cloned()
        .collect();
    // Every group measured gets its control, even when the filter names workloads only.
    for name in &everything {
        let in_chosen = chosen.iter().any(|c| group_of(c) == group_of(name));
        if Role::of(name) == Role::Control && in_chosen && !chosen.contains(name) {
            chosen.push(name.clone());
        }
    }
    Ok(Selection {
        matched,
        chosen,
        everything,
    })
}

/// The Criterion filter naming exactly `names`.
fn criterion_filter(names: &[String]) -> String {
    let names: Vec<String> = names.iter().map(|name| escape(name)).collect();
    format!("^(?:{})$", names.join("|"))
}

/// Says how many benchmarks run and, for a parkay run, whether the arrow-rs and floor
/// results shown beside them come from a current saved reference, result by result.
fn print_selection_note(
    selection: &Selection,
    chosen: &[String],
    references: &References,
    reference: bool,
) {
    let skipped: Vec<&str> = selection
        .matched
        .iter()
        .map(String::as_str)
        .filter(|name| matches!(Role::of(name), Role::Reference | Role::Floor))
        .filter(|name| !chosen.iter().any(|chosen| chosen == name))
        .collect();
    let summary = references.summary(skipped.iter().copied());
    let note = if skipped.is_empty() || reference {
        String::new()
    } else if let Some(command) = summary.refresh_command(references.bench()) {
        format!(
            " (skipping {} arrow-rs and floor benchmarks; saved reference: {}; refresh: \
             `{command}`)",
            skipped.len(),
            summary.describe(SUMMARY_GROUPS_MAX)
        )
    } else {
        format!(
            " ({} arrow-rs and floor benchmarks come from the current saved reference)",
            skipped.len()
        )
    };
    println!("running {} benchmarks{note}", chosen.len());
}

/// Groups named per freshness in a one-line reference summary before the rest are counted.
pub const SUMMARY_GROUPS_MAX: usize = 8;

/// `name` with regex metacharacters escaped.
fn escape(name: &str) -> String {
    let mut escaped = String::with_capacity(name.len());
    for c in name.chars() {
        if r"\.+*?()|[]{}^$".contains(c) {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

/// A bench target's name and binary from one line of cargo's JSON messages.
fn bench_artifact(line: &str) -> Option<(String, PathBuf)> {
    let message: serde_json::Value = serde_json::from_str(line).ok()?;
    if message["reason"] != "compiler-artifact" {
        return None;
    }
    let target = &message["target"];
    if !target["kind"]
        .as_array()?
        .iter()
        .any(|kind| kind == "bench")
    {
        return None;
    }
    let name = target["name"].as_str()?.to_owned();
    let executable = message["executable"].as_str()?;
    Some((name, PathBuf::from(executable)))
}

fn append(log: &Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    std::fs::File::options()
        .create(true)
        .append(true)
        .open(log)
        .and_then(|mut file| file.write_all(text.as_bytes()))
        .map_err(|e| format!("{}: {e}", rel_path(log)))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        Args, Baselines, BenchTarget, REFERENCE, Role, RoundName, baseline_dirs, bench_artifact,
        criterion_filter, filter_regex, group_of, validate_args,
    };
    use crate::TempDir;

    fn base_args() -> Args {
        Args {
            bench: BenchTarget::Metadata,
            entry: None,
            workload: None,
            save: None,
            against: None,
            rounds: 6,
            quick: false,
            files: None,
            allow_noisy: false,
            reference: false,
            list: false,
        }
    }

    #[test]
    fn reference_accepts_entry_and_workload_subsets() {
        let mut with_entry = base_args();
        with_entry.reference = true;
        with_entry.entry = Some("medium".into());
        assert_eq!(validate_args(&with_entry).err(), None);

        let mut with_workload = base_args();
        with_workload.reference = true;
        with_workload.workload = Some("open".into());
        assert_eq!(validate_args(&with_workload).err(), None);

        let mut saved_as_reference = base_args();
        saved_as_reference.save = Some(REFERENCE.into());
        assert!(validate_args(&saved_as_reference).is_err());
    }

    #[test]
    fn criterion_filter_names_exactly_the_chosen_benchmarks() {
        let chosen = vec!["column_int32/read".to_owned(), "column_a.b/scan".to_owned()];
        assert_eq!(
            criterion_filter(&chosen),
            r"^(?:column_int32/read|column_a\.b/scan)$"
        );
        assert_eq!(group_of("column_int32/read"), "column_int32");
        assert_eq!(group_of("ungrouped"), "");
    }

    #[test]
    fn round_name_parses_sets_and_rounds_only() {
        let parse = RoundName::parse;
        assert_eq!(
            parse("v1.2.a12"),
            Some(RoundName {
                base: "v1.2",
                side: 'a',
                round: Some(12)
            })
        );
        assert!(parse("exp.b").is_some_and(RoundName::is_set));
        assert!(parse("exp.a1").is_some_and(|name| !name.is_set()));
        for not_round in [
            "exp",
            ".a",
            "exp.c",
            "exp.alpha",
            "exp.a1b",
            "exp.a99999999999",
        ] {
            assert_eq!(parse(not_round), None, "{not_round}");
        }
    }

    #[test]
    fn baseline_dirs_select_both_run_modes_and_reference_groups() {
        let dir = TempDir::new("bench-clear");
        let meta_bench = dir.join("medium/open");
        let stale_meta_bench = dir.join("removed_group/open");
        let thrift_bench = dir.join("thrift_medium/skip");
        for p in [
            meta_bench.join("exp"),
            meta_bench.join("exp.a1"),
            meta_bench.join("exp.b1"),
            meta_bench.join("other"),
            meta_bench.join(REFERENCE),
            stale_meta_bench.join(REFERENCE),
            thrift_bench.join(REFERENCE),
        ] {
            assert_eq!(
                std::fs::create_dir_all(&p).err().map(|e| e.to_string()),
                None
            );
        }

        let sorted = |mut dirs: Vec<PathBuf>| {
            dirs.sort();
            dirs
        };
        // Saving plain or paired under `exp` selects BOTH plain `exp/` and paired `exp.{a,b}*`.
        assert_eq!(
            sorted(baseline_dirs(&dir, Baselines::Named("exp"))),
            vec![
                meta_bench.join("exp"),
                meta_bench.join("exp.a1"),
                meta_bench.join("exp.b1"),
            ]
        );

        // A metadata reference selects all metadata groups (including stale ones),
        // without touching thrift groups.
        assert_eq!(
            sorted(baseline_dirs(
                &dir,
                Baselines::Reference(BenchTarget::Metadata)
            )),
            vec![meta_bench.join(REFERENCE), stale_meta_bench.join(REFERENCE)]
        );
    }

    #[test]
    fn filter_supports_default_and_kernel_entries() {
        assert_eq!(
            filter_regex(
                Some("medium,nested"),
                Some("open_all"),
                BenchTarget::Metadata
            ),
            Ok(Some("^(?:medium|nested)/(?:open_all)$".to_owned()))
        );
        assert_eq!(
            filter_regex(Some("medium,nested"), Some("skip"), BenchTarget::Thrift),
            Ok(Some("^(?:thrift_)?(?:medium|nested)/(?:skip)$".to_owned()))
        );
        assert_eq!(
            filter_regex(Some("flat_numeric_zstd"), Some("read"), BenchTarget::Arrow),
            Ok(Some(
                "^(?:arrow_)?(?:flat_numeric_zstd)/(?:read)$".to_owned()
            ))
        );
        assert_eq!(
            BenchTarget::from_benchmark_name("arrow_flat_numeric_zstd/read"),
            BenchTarget::Arrow
        );
        assert_eq!(BenchTarget::Arrow.cargo_package(), "parkay-arrow");
        assert_eq!(BenchTarget::Arrow.cargo_bench_name(), "arrow_read");
        assert_eq!(filter_regex(None, None, BenchTarget::Metadata), Ok(None));
    }

    #[test]
    fn role_classifies_scan_as_control_and_memcpy_as_floor() {
        assert!(Role::of("medium/scan") == Role::Control);
        assert!(Role::of("thrift_medium/memcpy") == Role::Floor);
        assert!(Role::of("medium/arrow_open") == Role::Reference);
        assert!(Role::of("medium/open") == Role::Parkay);
    }

    #[test]
    fn bench_artifact_reads_bench_executables_only() {
        let non_artifact = r#"{"reason":"compiler-message","target":{"kind":["bench"],"name":"metadata"},"executable":"/a"}"#;
        assert!(bench_artifact(non_artifact).is_none());

        let artifact = r#"{"reason":"compiler-artifact","target":{"kind":["bench"],"name":"metadata"},"executable":"/tmp/my\\path\/\"q\"\t\u0041\uD83D\uDE00/metadata-123"}"#;
        assert_eq!(
            bench_artifact(artifact),
            Some((
                "metadata".to_owned(),
                PathBuf::from("/tmp/my\\path/\"q\"\tA\u{1F600}/metadata-123")
            ))
        );
    }
}
