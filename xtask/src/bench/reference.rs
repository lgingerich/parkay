//! The saved arrow-rs reference, one result at a time.
//!
//! `--reference` saves arrow-rs and the floors under Criterion baseline `reference`. Each
//! saved result is listed in `target/xtask/runs/reference-BENCH.entries` with the key of
//! what it measured: the machine, the toolchain, `Cargo.toml`, and the entry's input.
//! Where the bench fingerprints its fixtures, the input is the harness shared by every
//! entry plus the entry's fixture fingerprint, so adding or changing one entry leaves the
//! others current; elsewhere it is the whole harness. A filtered `--reference` refreshes
//! exactly the results it ran, and each result is judged current or stale on its own.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use crate::{output, rel_path};

use super::git::{Tree, git as run_git};
use super::harness::{
    Fingerprints, cached_benchmark_list, harness_key, hash_hex, shared_harness_key,
};
use super::machine::machine;
use super::{BenchTarget, REFERENCE, Role, criterion_bench_dirs, group_of};

/// Whether a saved reference result still measures what this checkout would.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Freshness {
    Current,
    /// The machine, toolchain, `Cargo.toml`, or the entry's input changed since it was
    /// saved (or the entry left the corpus).
    Stale,
    /// Saved with a fixture fingerprint, but the fixture generator changed since and the
    /// current fixtures have not been fingerprinted yet (any `bench` run does it).
    Unverified,
    /// Saved, but with no record of how.
    Unrecorded,
    /// The current harness has the benchmark, but no result is saved.
    Missing,
}

impl Freshness {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Stale => "STALE",
            Self::Unverified => "unverified",
            Self::Unrecorded => "no record",
            Self::Missing => "missing",
        }
    }
}

/// How one saved result was measured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// [`reference_key`] of the run that saved it.
    key: String,
    /// The fixture fingerprint of the entry, or `None` where the input key was the whole
    /// harness.
    fingerprint: Option<String>,
    /// The whole harness key, so a fingerprint can be trusted while it is unchanged.
    harness_key: String,
    pub started: String,
    /// The machine problems of the run, or `none`.
    pub problems: String,
    /// When the machine slept during the run, or `no`.
    pub slept: String,
}

/// Facts about the checkout that saved results are judged against.
pub struct Now {
    /// The machine, the toolchain, and `Cargo.toml`.
    ///
    /// Simplification: all of `Cargo.toml` is hashed, though only its bench and release
    /// profiles and the `parquet` dependency change the reference build, so a lint or
    /// metadata edit also marks the reference stale. Parse those sections out if
    /// re-measuring after such edits costs too much.
    environment_key: String,
    shared_key: String,
    harness_key: String,
    /// The key a whole-set reference record kept before results were tracked one by one.
    whole_set_key: String,
    /// Every entry's fixture fingerprint, when known.
    fingerprints: Option<Fingerprints>,
}

impl Now {
    pub fn of(
        tree: &Tree,
        bench: BenchTarget,
        fingerprints: Option<Fingerprints>,
    ) -> Result<Self, String> {
        let harness_key = harness_key(tree, bench, None)?;
        let manifest = run_git(&["rev-parse", &format!("{}:Cargo.toml", tree.hash)])?;
        let rustc = output(Command::new("rustc").arg("-vV")).unwrap_or_default();
        let machine = machine();
        Ok(Self {
            environment_key: hash_hex((&machine, &rustc, &manifest)),
            shared_key: shared_harness_key(tree, bench)?,
            whole_set_key: hash_hex((harness_key.as_str(), machine, rustc, manifest)),
            harness_key,
            fingerprints,
        })
    }

    /// The input key of `group`: the shared harness and its fingerprint, or the whole
    /// harness without one.
    fn input_key(&self, fingerprint: Option<&str>) -> String {
        match fingerprint {
            Some(fingerprint) => hash_hex(("fixture", &self.shared_key, fingerprint)),
            None => hash_hex(("harness", &self.harness_key)),
        }
    }

    fn reference_key(&self, fingerprint: Option<&str>) -> String {
        hash_hex((&self.environment_key, self.input_key(fingerprint)))
    }

    /// An entry for `name` saved now.
    fn entry(&self, name: &str, run: &RunFacts<'_>) -> Entry {
        let fingerprint = self
            .fingerprints
            .as_ref()
            .and_then(|fingerprints| fingerprints.get(group_of(name)))
            .cloned();
        Entry {
            key: self.reference_key(fingerprint.as_deref()),
            fingerprint,
            harness_key: self.harness_key.clone(),
            started: run.started.to_owned(),
            problems: run.problems.to_owned(),
            slept: run.slept.to_owned(),
        }
    }

    /// The freshness of saved result `name` with record `entry`.
    fn freshness(&self, name: &str, entry: Option<&Entry>) -> Freshness {
        let Some(entry) = entry else {
            return Freshness::Unrecorded;
        };
        let fingerprint = match entry.fingerprint.as_deref() {
            None => None,
            Some(saved) => match &self.fingerprints {
                Some(fingerprints) => match fingerprints.get(group_of(name)) {
                    Some(current) => Some(current.as_str()),
                    None => return Freshness::Stale,
                },
                // The same harness generates the same fixtures.
                None if entry.harness_key == self.harness_key => Some(saved),
                None => return Freshness::Unverified,
            },
        };
        if entry.key == self.reference_key(fingerprint) {
            Freshness::Current
        } else {
            Freshness::Stale
        }
    }
}

/// What a reference run records beside each result it saved.
pub struct RunFacts<'a> {
    pub started: &'a str,
    pub problems: &'a str,
    pub slept: &'a str,
}

/// The saved reference of one bench target, result by result.
pub struct References {
    bench: BenchTarget,
    now: Now,
    entries: BTreeMap<String, Entry>,
    /// Benchmarks with a saved result.
    saved: BTreeSet<String>,
    /// Every benchmark the current harness has, when a bench run has listed it.
    listed: Option<BTreeSet<String>>,
}

fn entries_path(bench: BenchTarget) -> PathBuf {
    crate::root().join(format!("target/xtask/runs/{REFERENCE}-{bench}.entries"))
}

/// The run record of the latest reference run of `bench`.
fn record_path(bench: BenchTarget) -> PathBuf {
    crate::root().join(format!("target/xtask/runs/{REFERENCE}-{bench}.txt"))
}

impl References {
    /// The saved reference of `bench`, judged against `now`. Results saved before they
    /// were tracked one by one are taken from the whole-set record: current results if it
    /// is current, stale ones otherwise.
    pub fn load(bench: BenchTarget, now: Now) -> Self {
        let criterion = crate::root().join("target/criterion");
        let saved: BTreeSet<String> = criterion_bench_dirs(&criterion)
            .into_iter()
            .filter(|(group, _, dir)| {
                BenchTarget::from_benchmark_name(group) == bench
                    && dir.join(REFERENCE).join("estimates.json").is_file()
            })
            .map(|(group, workload, _)| format!("{group}/{workload}"))
            .collect();
        let entries = match std::fs::read_to_string(entries_path(bench)) {
            Ok(text) => parse_entries(&text),
            Err(_) => std::fs::read_to_string(record_path(bench)).map_or_else(
                |_| BTreeMap::new(),
                |record| migrate_whole_set(&record, &saved, &now),
            ),
        };
        let listed =
            cached_benchmark_list(bench, &now.harness_key).map(|names| names.into_iter().collect());
        Self {
            bench,
            now,
            entries,
            saved,
            listed,
        }
    }

    pub const fn bench(&self) -> BenchTarget {
        self.bench
    }

    pub fn freshness(&self, name: &str) -> Freshness {
        if self.saved.contains(name) {
            self.now.freshness(name, self.entries.get(name))
        } else {
            Freshness::Missing
        }
    }

    /// The record of saved result `name`, if any.
    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.get(name)
    }

    /// Every arrow-rs and floor benchmark that is saved or that the current harness lists.
    pub fn tracked(&self) -> Vec<&str> {
        self.saved
            .iter()
            .chain(self.listed.iter().flatten())
            .map(String::as_str)
            .filter(|name| matches!(Role::of(name), Role::Reference | Role::Floor))
            .collect::<BTreeSet<&str>>()
            .into_iter()
            .collect()
    }

    /// Whether the current harness has been listed, so missing results are known.
    pub const fn is_listed(&self) -> bool {
        self.listed.is_some()
    }

    /// Whether the current harness has benchmark `name`, as far as is known.
    pub fn lists(&self, name: &str) -> bool {
        self.listed
            .as_ref()
            .is_some_and(|listed| listed.contains(name))
    }

    pub fn summary<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> Summary {
        let mut summary = Summary::default();
        for name in names {
            let freshness = self.freshness(name);
            *summary.counts.entry(freshness).or_default() += 1;
            if freshness != Freshness::Current {
                summary
                    .groups
                    .entry(freshness)
                    .or_default()
                    .insert(group_of(name).to_owned());
            }
        }
        summary
    }

    /// Forgets the results a reference run is about to replace: `names`, or every result
    /// when `None`, and writes the index, so results it fails to save are never taken
    /// for the old ones.
    pub fn forget(&mut self, names: Option<&[String]>) -> Result<(), String> {
        match names {
            Some(names) => {
                for name in names {
                    self.entries.remove(name);
                }
            }
            None => self.entries.clear(),
        }
        self.write()
    }

    /// Records `names`, which a reference run just saved, and writes the index.
    /// Records those of `names` that a reference run just saved, and writes the index.
    pub fn record(&mut self, names: &[String], run: &RunFacts<'_>) -> Result<(), String> {
        let criterion = crate::root().join("target/criterion");
        for name in names {
            let saved = criterion.join(name).join(REFERENCE).join("estimates.json");
            if saved.is_file() {
                let entry = self.now.entry(name, run);
                self.entries.insert(name.clone(), entry);
                self.saved.insert(name.clone());
            }
        }
        self.write()
    }

    fn write(&self) -> Result<(), String> {
        let path = entries_path(self.bench);
        std::fs::write(&path, format_entries(&self.entries))
            .map_err(|e| format!("{}: {e}", rel_path(&path)))
    }
}

/// Counts of results by freshness, and the groups holding results that are not current.
#[derive(Debug, Default)]
pub struct Summary {
    counts: BTreeMap<Freshness, usize>,
    groups: BTreeMap<Freshness, BTreeSet<String>>,
}

impl Summary {
    /// `28 current, 2 STALE (column_a, column_b), 1 missing (column_c)`, naming at most
    /// `groups_max` groups per freshness.
    pub fn describe(&self, groups_max: usize) -> String {
        let mut parts = Vec::new();
        for (freshness, count) in &self.counts {
            let mut part = format!("{count} {}", freshness.label());
            if let Some(groups) = self.groups.get(freshness) {
                let mut named: Vec<&str> =
                    groups.iter().take(groups_max).map(String::as_str).collect();
                let more = groups.len().saturating_sub(groups_max);
                let more = format!("+{more} more");
                if groups.len() > groups_max {
                    named.push(&more);
                }
                let _ = write!(part, " in {}", named.join(", "));
            }
            parts.push(part);
        }
        parts.join(", ")
    }

    /// Whether any result summarized is current.
    pub fn has_current(&self) -> bool {
        self.counts.contains_key(&Freshness::Current)
    }

    /// The command that refreshes every result that is not current, or `None` if all are.
    pub fn refresh_command(&self, bench: BenchTarget) -> Option<String> {
        let groups: BTreeSet<&str> = self.groups.values().flatten().map(String::as_str).collect();
        if groups.is_empty() {
            return None;
        }
        let entries: Vec<&str> = groups
            .into_iter()
            .map(|group| group.strip_prefix(bench.group_prefix()).unwrap_or(group))
            .collect();
        Some(format!(
            "{} --entry {}",
            bench.reference_command(),
            entries.join(",")
        ))
    }
}

/// One line per saved result: name, key, fingerprint (`-` for none), harness key,
/// started, problems, and slept, separated by tabs.
fn format_entries(entries: &BTreeMap<String, Entry>) -> String {
    let mut text = String::new();
    for (name, entry) in entries {
        let _ = writeln!(
            text,
            "{name}\t{}\t{}\t{}\t{}\t{}\t{}",
            entry.key,
            entry.fingerprint.as_deref().unwrap_or("-"),
            entry.harness_key,
            entry.started,
            entry.problems,
            entry.slept
        );
    }
    text
}

fn parse_entries(text: &str) -> BTreeMap<String, Entry> {
    text.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            let [
                name,
                key,
                fingerprint,
                harness_key,
                started,
                problems,
                slept,
            ] = fields[..]
            else {
                return None;
            };
            Some((
                name.to_owned(),
                Entry {
                    key: key.to_owned(),
                    fingerprint: (fingerprint != "-").then(|| fingerprint.to_owned()),
                    harness_key: harness_key.to_owned(),
                    started: started.to_owned(),
                    problems: problems.to_owned(),
                    slept: slept.to_owned(),
                },
            ))
        })
        .collect()
}

/// Entries for the `saved` results of a run record that kept one `reference_key` for the
/// whole set. That run saved every result there is (it cleared the others first), so each
/// is as current as the set: re-keyed as measured now if the set's key is still current,
/// and stale otherwise.
// Note: needed only until every bench target's reference has been saved once since
// results were tracked one by one; delete it then.
fn migrate_whole_set(record: &str, saved: &BTreeSet<String>, now: &Now) -> BTreeMap<String, Entry> {
    let field = |key: &str| {
        record
            .lines()
            .find_map(|line| line.strip_prefix(key)?.strip_prefix(": "))
            .unwrap_or("")
    };
    let Some(whole_set_key) = record
        .lines()
        .find_map(|line| line.strip_prefix("reference_key: "))
    else {
        return BTreeMap::new();
    };
    let run = RunFacts {
        started: field("started"),
        problems: field("problems"),
        slept: field("slept"),
    };
    saved
        .iter()
        .map(|name| {
            let entry = if whole_set_key == now.whole_set_key {
                now.entry(name, &run)
            } else {
                Entry {
                    key: format!("whole-set {whole_set_key}"),
                    fingerprint: None,
                    harness_key: field("harness_key").to_owned(),
                    started: run.started.to_owned(),
                    problems: run.problems.to_owned(),
                    slept: run.slept.to_owned(),
                }
            };
            (name.clone(), entry)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{
        BenchTarget, Freshness, Now, References, RunFacts, Summary, format_entries,
        migrate_whole_set, parse_entries,
    };
    use crate::bench::harness::Fingerprints;

    const RUN: RunFacts<'static> = RunFacts {
        started: "2026-11-30 05:46:48",
        problems: "none",
        slept: "no",
    };

    fn now(harness: &str, fingerprints: Option<&[(&str, &str)]>) -> Now {
        Now {
            environment_key: "machine".to_owned(),
            shared_key: "shared".to_owned(),
            harness_key: harness.to_owned(),
            whole_set_key: format!("whole {harness}"),
            fingerprints: fingerprints.map(|list| {
                list.iter()
                    .map(|(group, fingerprint)| ((*group).to_owned(), (*fingerprint).to_owned()))
                    .collect::<Fingerprints>()
            }),
        }
    }

    fn references(now: Now, saved: &[&str]) -> References {
        References {
            bench: BenchTarget::Column,
            now,
            entries: BTreeMap::new(),
            saved: saved.iter().map(|name| (*name).to_owned()).collect(),
            listed: None,
        }
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|name| (*name).to_owned()).collect()
    }

    /// Records `names` in `references` without writing the index.
    fn record(references: &mut References, list: &[&str]) {
        for name in list {
            let entry = references.now.entry(name, &RUN);
            references.entries.insert((*name).to_owned(), entry);
        }
    }

    #[test]
    fn filtered_save_refreshes_exactly_the_results_it_ran() {
        // A full save under harness `h1`.
        let fingerprints = [("column_a", "fa"), ("column_b", "fb")];
        let mut saved = references(
            now("h1", Some(&fingerprints)),
            &["column_a/arrow_read", "column_b/arrow_read"],
        );
        record(&mut saved, &["column_a/arrow_read", "column_b/arrow_read"]);

        // The generator changed: `column_b`'s fixture differs and `column_c` is new.
        let changed = [("column_a", "fa"), ("column_b", "fb2"), ("column_c", "fc")];
        let mut later = references(
            now("h2", Some(&changed)),
            &["column_a/arrow_read", "column_b/arrow_read"],
        );
        later.entries = saved.entries.clone();
        assert_eq!(later.freshness("column_a/arrow_read"), Freshness::Current);
        assert_eq!(later.freshness("column_b/arrow_read"), Freshness::Stale);
        assert_eq!(later.freshness("column_c/arrow_read"), Freshness::Missing);

        // A filtered save of `column_b` and `column_c` refreshes just those.
        later.saved.insert("column_c/arrow_read".to_owned());
        record(&mut later, &["column_b/arrow_read", "column_c/arrow_read"]);
        for name in [
            "column_a/arrow_read",
            "column_b/arrow_read",
            "column_c/arrow_read",
        ] {
            assert_eq!(later.freshness(name), Freshness::Current, "{name}");
        }
        assert_eq!(later.entries["column_a/arrow_read"].harness_key, "h1");
    }

    #[test]
    fn freshness_reports_stale_unverified_unrecorded_and_missing_individually() {
        let mut saved = references(
            now("h1", Some(&[("column_a", "fa"), ("column_b", "fb")])),
            &["column_a/arrow_read", "column_b/memcpy"],
        );
        record(&mut saved, &["column_a/arrow_read", "column_b/memcpy"]);

        // The same harness without fingerprints at hand: the saved ones still hold.
        let mut same = references(
            now("h1", None),
            &["column_a/arrow_read", "column_b/memcpy", "column_c/memcpy"],
        );
        same.entries = saved.entries.clone();
        assert_eq!(same.freshness("column_a/arrow_read"), Freshness::Current);
        assert_eq!(same.freshness("column_c/memcpy"), Freshness::Unrecorded);
        assert_eq!(same.freshness("column_d/memcpy"), Freshness::Missing);

        // Another harness, not yet fingerprinted: never presented as current.
        let mut unknown = references(now("h2", None), &["column_a/arrow_read"]);
        unknown.entries = saved.entries.clone();
        assert_eq!(
            unknown.freshness("column_a/arrow_read"),
            Freshness::Unverified
        );

        // An entry that left the corpus, and another machine.
        let mut removed = references(
            now("h2", Some(&[("column_b", "fb")])),
            &["column_a/arrow_read"],
        );
        removed.entries = saved.entries.clone();
        assert_eq!(removed.freshness("column_a/arrow_read"), Freshness::Stale);
        let mut machine = now("h1", Some(&[("column_a", "fa")]));
        machine.environment_key = "other machine".to_owned();
        let mut moved = references(machine, &["column_a/arrow_read"]);
        moved.entries = saved.entries.clone();
        assert_eq!(moved.freshness("column_a/arrow_read"), Freshness::Stale);

        // A whole-harness entry (no fingerprint) is stale once anything in it changes.
        let mut whole = references(now("h1", None), &["column_a/arrow_read"]);
        record(&mut whole, &["column_a/arrow_read"]);
        let mut changed = references(
            now("h2", Some(&[("column_a", "fa")])),
            &["column_a/arrow_read"],
        );
        changed.entries = whole.entries.clone();
        assert_eq!(changed.freshness("column_a/arrow_read"), Freshness::Stale);

        let summary = same.summary(["column_a/arrow_read", "column_c/memcpy", "column_d/memcpy"]);
        assert_eq!(
            summary.describe(8),
            "1 current, 1 no record in column_c, 1 missing in column_d"
        );
        assert_eq!(
            summary.describe(0),
            "1 current, 1 no record in +1 more, 1 missing in +1 more"
        );
        assert_eq!(
            summary.refresh_command(BenchTarget::Column).as_deref(),
            Some("cargo xtask bench --reference --bench column --entry c,d")
        );
        assert_eq!(
            Summary::default().refresh_command(BenchTarget::Column),
            None
        );
    }

    #[test]
    fn whole_set_records_migrate_current_or_stale() {
        let record = "name: reference-column\nstarted: 2026-11-30 05:46:48\n\
                      harness_key: h1\nreference_key: whole h1\nproblems: none\nslept: no\n";
        let saved: BTreeSet<String> = names(&["column_a/arrow_read"]).into_iter().collect();
        let current = now("h1", Some(&[("column_a", "fa")]));
        let migrated = migrate_whole_set(record, &saved, &current);
        assert_eq!(
            current.freshness("column_a/arrow_read", migrated.get("column_a/arrow_read")),
            Freshness::Current
        );
        assert_eq!(
            migrated["column_a/arrow_read"].started,
            "2026-11-30 05:46:48"
        );

        let later = now("h2", Some(&[("column_a", "fa")]));
        let stale = migrate_whole_set(record, &saved, &later);
        assert_eq!(
            later.freshness("column_a/arrow_read", stale.get("column_a/arrow_read")),
            Freshness::Stale
        );
        assert!(migrate_whole_set("name: x\n", &saved, &current).is_empty());
    }

    #[test]
    fn entries_round_trip_through_the_index_format() {
        let mut saved = references(
            now("h1", Some(&[("column_a", "fa")])),
            &["column_a/arrow_read", "column_b/memcpy"],
        );
        record(&mut saved, &["column_a/arrow_read", "column_b/memcpy"]);
        let parsed = parse_entries(&format_entries(&saved.entries));
        assert_eq!(parsed, saved.entries);
        assert_eq!(parsed["column_b/memcpy"].fingerprint, None);
    }
}
