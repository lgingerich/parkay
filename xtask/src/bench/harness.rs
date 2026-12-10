//! What a benchmark runs besides the code under test, and the proof that an entry runs
//! the same benchmark in two trees.
//!
//! The harness is the bench file, `bench-support`, the locked dependencies, and the
//! testdata submodule. Two trees whose harnesses are identical run the same benchmarks on
//! the same inputs. When they differ, an entry can still be shown to run the same
//! benchmark in both, at file level plus a fingerprint:
//!
//! - Every harness file must be identical except the bench target's fixture generator
//!   (`bench-support/src/columns.rs` for `column`). The bench file is one body shared by
//!   every entry, so a change to it cannot be attributed to some entries and not others:
//!   any change there leaves no entry comparable.
//! - The generator's effect on each entry is captured instead by a fingerprint of what it
//!   generates: a probe program built against the tree's own `bench-support` writes every
//!   entry's fixture and hashes its bytes and its descriptor (the `ColumnFixture` fields
//!   the bench reads). Equal fingerprints mean equal inputs.
//!
//! The limit of this proof: the generator module must only build inputs. Code in it that
//! ran inside a timed loop would not be covered by the fingerprint.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use crate::{cargo, output, output_checked, rel_path, run_logged, tail, xtask_dir};

use super::git::{Tree, git as run_git};
use super::{BenchTarget, Role, group_of};

/// Submodule path holding external testdata fixtures, hashed when present.
const TESTDATA_PATH: &str = "testdata/parquet-testing";

/// The harness paths of `bench`: the bench file, `bench-support` (and with it the corpus
/// generators), the locked dependencies, and the testdata submodule.
fn harness_paths(bench: BenchTarget) -> [String; 4] {
    [
        "Cargo.lock".to_owned(),
        "bench-support".to_owned(),
        format!("benches/{bench}.rs"),
        TESTDATA_PATH.to_owned(),
    ]
}

/// A bench target's fixture generator, and the program that fingerprints what it writes.
struct FixtureProbe {
    /// The harness file whose effect on each entry the fingerprint captures.
    generator: &'static str,
    /// The probe's `main.rs`: prints `GROUP\tFINGERPRINT` for every entry.
    main: &'static str,
}

/// Hashes everything `benches/column.rs` takes from a `ColumnFixture`: its descriptor and
/// the file it writes. The group name is the bench's (`column_NAME`).
const COLUMN_PROBE_MAIN: &str = r#"//! Written by `cargo xtask bench`: fingerprints every column-read fixture.
use std::hash::{DefaultHasher, Hash, Hasher};

fn main() {
    for fixture in bench_support::columns::column_fixtures() {
        let mut hasher = DefaultHasher::new();
        fixture.values_size.hash(&mut hasher);
        format!("{:?}", fixture.codec).hash(&mut hasher);
        fixture.has_crc.hash(&mut hasher);
        fixture.bench_utf8.hash(&mut hasher);
        fixture.bench_dict_codes.hash(&mut hasher);
        fixture.file().hash(&mut hasher);
        println!("column_{}\t{:016x}", fixture.name, hasher.finish());
    }
}
"#;

/// The fixture probe of `bench`, or `None` when its entries are not fingerprinted: then
/// any harness difference leaves no entry comparable.
// Note: `metadata` and `thrift` share the footer corpus (`corpus.rs`, `fixtures.rs`,
// `lib.rs`), which changes rarely; fingerprint it the same way if adding entries there
// starts to cost paired runs.
const fn fixture_probe(bench: BenchTarget) -> Option<FixtureProbe> {
    match bench {
        BenchTarget::Column => Some(FixtureProbe {
            generator: "bench-support/src/columns.rs",
            main: COLUMN_PROBE_MAIN,
        }),
        BenchTarget::Metadata | BenchTarget::Thrift | BenchTarget::Pruning => None,
    }
}

/// The harness files that differ between trees `a` and `b`, one path per file.
pub fn differing_harness_paths(
    a: &Tree,
    b: &Tree,
    bench: BenchTarget,
) -> Result<Vec<String>, String> {
    let paths = harness_paths(bench);
    let mut args = vec!["diff-tree", "-r", "--name-only", &a.hash, &b.hash, "--"];
    args.extend(paths.iter().map(String::as_str));
    Ok(run_git(&args)?
        .lines()
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect())
}

/// How two trees' harnesses differ.
#[derive(Debug, PartialEq, Eq)]
pub enum HarnessDifference {
    /// The harness is the same: every benchmark is comparable.
    Identical,
    /// Only the fixture generator differs: each entry whose fingerprint is the same in
    /// both trees is comparable.
    Fixtures { generator: &'static str },
    /// Files outside the fixture generator differ (or the bench target has none): no
    /// entry can be shown to run the same benchmark in both trees.
    Shared {
        differing: Vec<String>,
        generator: Option<&'static str>,
    },
}

impl HarnessDifference {
    pub fn of(differing: &[String], bench: BenchTarget) -> Self {
        if differing.is_empty() {
            return Self::Identical;
        }
        let generator = fixture_probe(bench).map(|probe| probe.generator);
        let outside: Vec<String> = differing
            .iter()
            .filter(|path| Some(path.as_str()) != generator)
            .cloned()
            .collect();
        match generator {
            Some(generator) if outside.is_empty() => Self::Fixtures { generator },
            _ => Self::Shared {
                differing: outside,
                generator,
            },
        }
    }

    /// Why a paired run cannot compare anything, for [`Self::Shared`].
    pub fn refusal(&self, bench: BenchTarget) -> Option<String> {
        let Self::Shared {
            differing,
            generator,
        } = self
        else {
            return None;
        };
        let rule = match generator {
            Some(generator) => format!(
                "entries can be compared across differing harnesses only when nothing but \
                 the fixture generator `{generator}` differs, because the rest of the \
                 harness is shared by every entry"
            ),
            None => format!("the `{bench}` bench does not fingerprint its entries' fixtures"),
        };
        Some(format!(
            "--against sides differ in {}; no entry can be shown to run the same benchmark \
             on both sides ({rule}). Comparing different inputs or workloads is invalid.",
            differing.join(", ")
        ))
    }
}

/// Hash of `parts` as 16 hex digits.
pub fn hash_hex(parts: impl Hash) -> String {
    let mut hasher = std::hash::DefaultHasher::new();
    parts.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

type FileEntryFingerprint = (String, u64, Option<(u64, u32)>);

/// Sorted `(filename, len, mtime)` fingerprint for all regular `.parquet` files in `--files DIR`.
fn files_fingerprint(files: Option<&Path>) -> Result<Option<Vec<FileEntryFingerprint>>, String> {
    let Some(dir) = files else {
        return Ok(None);
    };
    let read_dir = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", rel_path(dir)))?;
    let mut entries = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|e| format!("{}: {e}", rel_path(dir)))?;
        let path = entry.path();
        if path.is_file() && path.extension().is_some_and(|ext| ext == "parquet") {
            let meta = entry
                .metadata()
                .map_err(|e| format!("{}: {e}", rel_path(&path)))?;
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                .map(|d| (d.as_secs(), d.subsec_nanos()));
            entries.push((
                entry.file_name().to_string_lossy().into_owned(),
                meta.len(),
                modified,
            ));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(Some(entries))
}

/// Hash of the whole harness of `tree` and the optional `--files` directory. Two runs
/// with different harness keys did not measure the same workloads or inputs.
pub fn harness_key(
    tree: &Tree,
    bench: BenchTarget,
    files: Option<&Path>,
) -> Result<String, String> {
    let [lock, support, bench_file, testdata] = harness_paths(bench);
    let mut parts = vec![bench.as_str().to_owned()];
    for path in [lock, support, bench_file] {
        parts.push(run_git(&["rev-parse", &format!("{}:{path}", tree.hash)])?);
    }
    if let Ok(testdata) = run_git(&["rev-parse", &format!("{}:{testdata}", tree.hash)]) {
        parts.push(testdata);
    }
    let extra_files = files_fingerprint(files)?;
    let mut hasher = std::hash::DefaultHasher::new();
    parts.as_slice().hash(&mut hasher);
    extra_files.as_deref().hash(&mut hasher);
    Ok(format!("{:016x}", hasher.finish()))
}

/// Hash of the harness of `tree` without its fixture generator: what every entry shares.
/// With an equal shared key and an equal fingerprint, an entry runs the same benchmark.
pub fn shared_harness_key(tree: &Tree, bench: BenchTarget) -> Result<String, String> {
    let generator = fixture_probe(bench).map(|probe| probe.generator);
    let paths = harness_paths(bench);
    let mut args = vec!["ls-tree", "-r", &tree.hash, "--"];
    args.extend(paths.iter().map(String::as_str));
    let listing = run_git(&args)?;
    let shared: Vec<&str> = listing
        .lines()
        .filter(|line| line.split_once('\t').map(|(_, path)| path) != generator)
        .collect();
    Ok(hash_hex((bench.as_str(), shared)))
}

/// Fingerprint of each entry's fixture, by benchmark group.
pub type Fingerprints = BTreeMap<String, String>;

/// `target/xtask/harness/`, which caches what a harness lists and generates. Both are
/// functions of the harness, so they are named by its key and never go stale.
fn cache_dir() -> PathBuf {
    crate::root().join("target/xtask/harness")
}

/// The fingerprint cache file of `tree`'s harness: the probe's output depends on the
/// harness, `Cargo.toml` (the `parquet` features), the toolchain, and the probe itself.
fn fingerprints_path(tree: &Tree, bench: BenchTarget) -> Result<Option<PathBuf>, String> {
    let Some(probe) = fixture_probe(bench) else {
        return Ok(None);
    };
    let harness = harness_key(tree, bench, None)?;
    let manifest = run_git(&["rev-parse", &format!("{}:Cargo.toml", tree.hash)])?;
    let rustc = output(Command::new("rustc").arg("-vV")).unwrap_or_default();
    let key = hash_hex((harness, manifest, rustc, probe.main));
    Ok(Some(
        cache_dir().join(format!("{bench}-{key}.fingerprints")),
    ))
}

/// The cached fingerprints of `tree`'s fixtures, if a bench run has made them.
pub fn cached_fingerprints(tree: &Tree, bench: BenchTarget) -> Option<Fingerprints> {
    let path = fingerprints_path(tree, bench).ok()??;
    let text = std::fs::read_to_string(path).ok()?;
    Some(parse_fingerprints(&text))
}

/// Fingerprints of every entry the `bench-support` in `package` (the checkout of `tree`)
/// generates for `bench`, from the cache or by building and running the probe. `None`
/// when `bench` has no fixture probe.
pub fn fingerprints(
    package: &Path,
    tree: &Tree,
    bench: BenchTarget,
    log: &Path,
) -> Result<Option<Fingerprints>, String> {
    let Some(path) = fingerprints_path(tree, bench)? else {
        return Ok(None);
    };
    if let Ok(text) = std::fs::read_to_string(&path) {
        return Ok(Some(parse_fingerprints(&text)));
    }
    let Some(probe) = fixture_probe(bench) else {
        return Ok(None);
    };
    let text = run_probe(package, &probe, log)?;
    let parsed = parse_fingerprints(&text);
    if parsed.is_empty() {
        return Err(format!(
            "the fixture probe printed no fingerprints; see {}",
            rel_path(log)
        ));
    }
    std::fs::create_dir_all(cache_dir()).map_err(|e| format!("{}: {e}", rel_path(&path)))?;
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", rel_path(&path)))?;
    Ok(Some(parsed))
}

fn parse_fingerprints(text: &str) -> Fingerprints {
    text.lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(group, fingerprint)| (group.to_owned(), fingerprint.to_owned()))
        .collect()
}

/// Builds the probe against `package`'s `bench-support`, with `package`'s locked
/// dependencies and `parquet` features, in release (so the fixtures have their full size,
/// as in a bench build), and returns its output.
fn run_probe(package: &Path, probe: &FixtureProbe, log: &Path) -> Result<String, String> {
    let dir = xtask_dir("probe")?;
    let source = dir.join("src");
    std::fs::create_dir_all(&source).map_err(|e| format!("{}: {e}", rel_path(&source)))?;
    let write = |path: PathBuf, text: &str| {
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", rel_path(&path)))
    };
    write(source.join("main.rs"), probe.main)?;
    write(dir.join("Cargo.toml"), &probe_manifest(package)?)?;
    let lock = package.join("Cargo.lock");
    std::fs::copy(&lock, dir.join("Cargo.lock"))
        .map_err(|e| format!("{}: {e}", rel_path(&lock)))?;

    println!(
        "fingerprinting the fixtures of {} (once per harness)",
        rel_path(&package.join("bench-support"))
    );
    let mut build = cargo();
    build
        .args(["build", "--release", "--manifest-path"])
        .arg(dir.join("Cargo.toml"))
        .env("CARGO_TARGET_DIR", xtask_dir("probe-target")?);
    if !run_logged(&mut build, log)? {
        let text = std::fs::read_to_string(log).unwrap_or_default();
        return Err(format!(
            "building the fixture probe against {} failed:\n{}\nfull output: {}",
            rel_path(package),
            tail(&text, 20),
            rel_path(log)
        ));
    }
    let binary = xtask_dir("probe-target")?.join("release/xtask-fixture-probe");
    output_checked(
        Command::new(&binary).current_dir(package),
        "the fixture probe",
    )
}

/// The probe's manifest: `bench-support` from `package`, and `parquet` with the features
/// `package`'s bench build gives it, so it writes the fixtures that build writes.
fn probe_manifest(package: &Path) -> Result<String, String> {
    let manifest = package.join("Cargo.toml");
    let mut metadata = cargo();
    metadata
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(&manifest);
    let metadata = output_checked(&mut metadata, "cargo metadata")?;
    let metadata: serde_json::Value =
        serde_json::from_str(&metadata).map_err(|e| format!("cargo metadata: {e}"))?;
    let manifest_text = manifest.to_string_lossy();
    let parquet = metadata["packages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|member| member["manifest_path"].as_str() == Some(&manifest_text))
        .flat_map(|member| member["dependencies"].as_array().into_iter().flatten())
        .find(|dependency| dependency["name"] == "parquet");
    let mut text = String::from(
        "[package]\nname = \"xtask-fixture-probe\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\
         publish = false\n\n# Not a member of the measured checkout's workspace.\n[workspace]\n\n\
         [dependencies]\n",
    );
    let _ = writeln!(
        text,
        "bench-support = {{ path = {} }}",
        toml_string(&package.join("bench-support").to_string_lossy())
    );
    if let Some(parquet) = parquet {
        let features: Vec<String> = parquet["features"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_str)
            .map(toml_string)
            .collect();
        let _ = writeln!(
            text,
            "parquet = {{ version = {}, default-features = {}, features = [{}] }}",
            toml_string(parquet["req"].as_str().unwrap_or("*")),
            parquet["uses_default_features"].as_bool().unwrap_or(true),
            features.join(", ")
        );
    }
    Ok(text)
}

/// `value` as a TOML basic string.
fn toml_string(value: &str) -> String {
    format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
}

/// The cached benchmark list of the harness with key `harness`.
fn benchmarks_path(bench: BenchTarget, harness: &str) -> PathBuf {
    cache_dir().join(format!("{bench}-{harness}.benchmarks"))
}

/// Saves every benchmark name a harness lists, so `status` and `report` know which
/// reference results it has without building it.
pub fn save_benchmark_list(bench: BenchTarget, harness: &str, names: &[String]) {
    let path = benchmarks_path(bench, harness);
    // A cache: losing it only makes `status` and `report` say less.
    drop(std::fs::create_dir_all(cache_dir()));
    drop(std::fs::write(path, names.join("\n")));
}

/// The benchmarks the harness with key `harness` lists, if a bench run has listed it.
pub fn cached_benchmark_list(bench: BenchTarget, harness: &str) -> Option<Vec<String>> {
    let text = std::fs::read_to_string(benchmarks_path(bench, harness)).ok()?;
    Some(text.lines().map(str::to_owned).collect())
}

/// Why a selected benchmark was left out of a paired run across differing harnesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LeftOut {
    /// Side `a` (`--against`) has no such benchmark.
    MissingOnA,
    /// The working tree (side `b`) has no such benchmark.
    MissingOnB,
    /// The entry's fixture differs between the sides.
    InputsDiffer,
    /// A side's probe did not fingerprint the entry.
    Unproven,
}

impl LeftOut {
    pub const fn label(self) -> &'static str {
        match self {
            Self::MissingOnA => "missing on side a",
            Self::MissingOnB => "missing on side b",
            Self::InputsDiffer => "inputs differ",
            Self::Unproven => "inputs not fingerprinted",
        }
    }
}

/// Which selected benchmarks a paired run across differing harnesses compares.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Comparison {
    pub generator: &'static str,
    /// Benchmarks that exist on both sides with identical inputs.
    pub compared: Vec<String>,
    pub left_out: Vec<(String, LeftOut)>,
}

impl Comparison {
    /// Classifies the benchmarks selected on either side (`selected_a`, `selected_b`)
    /// using each side's fingerprints. A group's control is compared only beside at least
    /// one of the group's own benchmarks; otherwise it is left out for their reason.
    pub fn classify(
        generator: &'static str,
        selected_a: &[String],
        selected_b: &[String],
        fingerprints_a: &Fingerprints,
        fingerprints_b: &Fingerprints,
    ) -> Self {
        let on_a: BTreeSet<&str> = selected_a.iter().map(String::as_str).collect();
        let on_b: BTreeSet<&str> = selected_b.iter().map(String::as_str).collect();
        let mut verdicts: BTreeMap<&str, Option<LeftOut>> = BTreeMap::new();
        for &name in on_a.union(&on_b) {
            let left_out = if !on_a.contains(name) {
                Some(LeftOut::MissingOnA)
            } else if !on_b.contains(name) {
                Some(LeftOut::MissingOnB)
            } else {
                let group = group_of(name);
                match (fingerprints_a.get(group), fingerprints_b.get(group)) {
                    (Some(a), Some(b)) if a == b => None,
                    (Some(_), Some(_)) => Some(LeftOut::InputsDiffer),
                    _ => Some(LeftOut::Unproven),
                }
            };
            verdicts.insert(name, left_out);
        }
        // Each group's reason for leaving out a control whose group compares nothing.
        let mut group_reason: BTreeMap<&str, Option<LeftOut>> = BTreeMap::new();
        for (&name, verdict) in &verdicts {
            if Role::of(name) != Role::Control {
                let reason = group_reason.entry(group_of(name)).or_insert(*verdict);
                if verdict.is_none() {
                    *reason = None;
                }
            }
        }
        let mut comparison = Self {
            generator,
            ..Self::default()
        };
        for (name, verdict) in verdicts {
            let verdict = if Role::of(name) == Role::Control && verdict.is_none() {
                group_reason
                    .get(group_of(name))
                    .copied()
                    .unwrap_or(Some(LeftOut::MissingOnA))
            } else {
                verdict
            };
            match verdict {
                None => comparison.compared.push(name.to_owned()),
                Some(reason) => comparison.left_out.push((name.to_owned(), reason)),
            }
        }
        comparison
    }

    /// The groups compared, and the benchmarks left out by reason, a whole group named
    /// once when all its selected benchmarks share the reason.
    pub fn summary_lines(&self) -> Vec<String> {
        let compared_groups: BTreeSet<&str> =
            self.compared.iter().map(|name| group_of(name)).collect();
        let mut lines = vec![format!(
            "compared: {} ({} benchmarks)",
            compared_groups.into_iter().collect::<Vec<_>>().join(", "),
            self.compared.len()
        )];
        let mut by_reason: BTreeMap<LeftOut, BTreeMap<&str, Vec<&str>>> = BTreeMap::new();
        for (name, reason) in &self.left_out {
            by_reason
                .entry(*reason)
                .or_default()
                .entry(group_of(name))
                .or_default()
                .push(name);
        }
        for (reason, groups) in by_reason {
            let items: Vec<String> = groups
                .into_iter()
                .flat_map(|(group, names)| {
                    let whole = self
                        .compared
                        .iter()
                        .chain(self.left_out.iter().map(|(name, _)| name))
                        .filter(|name| group_of(name) == group)
                        .count()
                        == names.len();
                    if whole {
                        vec![group.to_owned()]
                    } else {
                        names.into_iter().map(str::to_owned).collect()
                    }
                })
                .collect();
            lines.push(format!(
                "left out, {}: {}",
                reason.label(),
                items.join(", ")
            ));
        }
        lines
    }

    /// The one-line statement printed before the run and kept in its record.
    pub fn statement(&self) -> String {
        format!(
            "shared entries only: the harness differs between the sides in `{}`, so only \
             benchmarks whose fixtures are identical on both sides are compared",
            self.generator
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BenchTarget, Comparison, Fingerprints, HarnessDifference, LeftOut, files_fingerprint,
    };
    use crate::TempDir;

    const GENERATOR: &str = "bench-support/src/columns.rs";

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|name| (*name).to_owned()).collect()
    }

    fn fingerprints(list: &[(&str, &str)]) -> Fingerprints {
        list.iter()
            .map(|(group, fingerprint)| ((*group).to_owned(), (*fingerprint).to_owned()))
            .collect()
    }

    #[test]
    fn harness_difference_allows_only_the_fixture_generator_to_differ() {
        assert_eq!(
            HarnessDifference::of(&[], BenchTarget::Column),
            HarnessDifference::Identical
        );
        assert_eq!(
            HarnessDifference::of(&names(&[GENERATOR]), BenchTarget::Column),
            HarnessDifference::Fixtures {
                generator: GENERATOR
            }
        );
        let bench_file = HarnessDifference::of(
            &names(&[GENERATOR, "benches/column.rs"]),
            BenchTarget::Column,
        );
        assert_eq!(
            bench_file,
            HarnessDifference::Shared {
                differing: names(&["benches/column.rs"]),
                generator: Some(GENERATOR),
            }
        );
        let refusal = bench_file.refusal(BenchTarget::Column).unwrap_or_default();
        assert!(refusal.contains("benches/column.rs"), "{refusal}");
        // A target without a fixture probe cannot compare across any difference.
        let metadata = HarnessDifference::of(
            &names(&["bench-support/src/corpus.rs"]),
            BenchTarget::Metadata,
        );
        assert!(matches!(
            metadata,
            HarnessDifference::Shared {
                generator: None,
                ..
            }
        ));
        assert_eq!(
            HarnessDifference::Identical.refusal(BenchTarget::Column),
            None
        );
    }

    #[test]
    fn classify_compares_shared_entries_and_names_each_exclusion_reason() {
        let selected_a = names(&[
            "column_int32/read",
            "column_int32/scan",
            "column_changed/read",
            "column_changed/scan",
            "column_removed/read",
            "column_removed/scan",
            "column_unproven/read",
            "column_unproven/scan",
        ]);
        let selected_b = names(&[
            "column_int32/read",
            "column_int32/scan",
            "column_changed/read",
            "column_changed/scan",
            "column_new/read",
            "column_new/scan",
            "column_unproven/read",
            "column_unproven/scan",
        ]);
        let fingerprints_a = fingerprints(&[
            ("column_int32", "1"),
            ("column_changed", "2"),
            ("column_removed", "3"),
        ]);
        let fingerprints_b = fingerprints(&[
            ("column_int32", "1"),
            ("column_changed", "9"),
            ("column_new", "4"),
            ("column_unproven", "5"),
        ]);
        let comparison = Comparison::classify(
            GENERATOR,
            &selected_a,
            &selected_b,
            &fingerprints_a,
            &fingerprints_b,
        );
        assert_eq!(
            comparison.compared,
            names(&["column_int32/read", "column_int32/scan"])
        );
        let reason = |name: &str| {
            comparison
                .left_out
                .iter()
                .find(|(left_out, _)| left_out == name)
                .map(|(_, reason)| *reason)
        };
        assert_eq!(reason("column_new/read"), Some(LeftOut::MissingOnA));
        assert_eq!(reason("column_removed/read"), Some(LeftOut::MissingOnB));
        assert_eq!(reason("column_changed/read"), Some(LeftOut::InputsDiffer));
        assert_eq!(reason("column_unproven/read"), Some(LeftOut::Unproven));
        // A control is left out with its group when the group compares nothing.
        assert_eq!(reason("column_changed/scan"), Some(LeftOut::InputsDiffer));
        assert_eq!(comparison.left_out.len(), 8);

        let lines = comparison.summary_lines();
        assert_eq!(lines[0], "compared: column_int32 (2 benchmarks)");
        assert!(lines.contains(&"left out, missing on side a: column_new".to_owned()));
        assert!(lines.contains(&"left out, inputs differ: column_changed".to_owned()));
    }

    #[test]
    fn classify_compares_nothing_when_every_entry_is_new_or_changed() {
        let comparison = Comparison::classify(
            GENERATOR,
            &names(&["column_a/read", "column_a/scan"]),
            &names(&["column_a/read", "column_a/scan", "column_b/read"]),
            &fingerprints(&[("column_a", "1")]),
            &fingerprints(&[("column_a", "2"), ("column_b", "3")]),
        );
        assert_eq!(comparison.compared, Vec::<String>::new());
        assert_eq!(comparison.left_out.len(), 3);
    }

    #[test]
    fn files_fingerprint_tracks_sorted_parquet_files_and_skips_dirs() {
        let dir = TempDir::new("bench-files");
        assert_eq!(
            std::fs::write(dir.join("b.parquet"), b"1234")
                .err()
                .map(|e| e.to_string()),
            None
        );
        assert_eq!(
            std::fs::write(dir.join("a.parquet"), b"12")
                .err()
                .map(|e| e.to_string()),
            None
        );
        assert_eq!(
            std::fs::create_dir(dir.join("spark_table.parquet"))
                .err()
                .map(|e| e.to_string()),
            None
        );
        assert_eq!(
            std::fs::write(dir.join("ignore.txt"), b"zzz")
                .err()
                .map(|e| e.to_string()),
            None
        );
        let Ok(Some(fp)) = files_fingerprint(Some(&dir)) else {
            panic!("expected fingerprint for temp dir");
        };
        let names: Vec<(&str, u64)> = fp.iter().map(|(n, len, _)| (n.as_str(), *len)).collect();
        assert_eq!(names, vec![("a.parquet", 2), ("b.parquet", 4)]);
        assert_eq!(files_fingerprint(None), Ok(None));
    }
}
