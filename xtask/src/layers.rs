//! `cargo xtask check`'s `layers` step: enforces the `src/` layer DAG in `ARCHITECTURE.md`.
//!
//! Every non-test path anchored at `crate::`, `super::`, or `self::` in `src/**/*.rs` is
//! resolved to the module it lands in (by the files on disk) and checked against [`RULES`].
//! A tiny lexer drops comments, string and char literals, `pub(...)` visibility paths, and
//! `#[cfg(test)]` items, so doc links and test helpers never count as dependencies.
//!
//! The layer DAG is enforced unconditionally with no exceptions.

use std::path::{Path, PathBuf};

use crate::rel_path;

/// One layer unit: a module subtree, what it may import from the rest of the crate, and
/// which gated external crates it may name.
struct Rule {
    /// Module path relative to the crate root, such as `encoding` or `encoding::plain`.
    unit: &'static str,
    /// Each direct child module is its own unit with this rule's lists, so siblings may
    /// not import each other unless a more specific rule allows it.
    isolate_children: bool,
    /// Allowed targets outside the unit, as patterns: `m::**` (module `m` or any module
    /// under it), `m::*` (items directly in `m`, not its submodules), or `m::{A, B}`
    /// (only items `A` and `B` directly in `m`).
    allow: &'static [&'static [&'static str]],
    /// Entries of [`GATED_CRATES`] this unit may name.
    gated: &'static [&'static str],
}

/// Layer rules and root re-exports for one workspace library crate.
struct CrateSpec {
    /// Repository-relative source root (e.g. `crates/parkay/src`).
    src_dir: &'static str,
    /// Per-module layer rules for this crate.
    rules: &'static [Rule],
    /// Items re-exported at the crate root, mapped to the module that defines them.
    root_reexports: &'static [(&'static str, &'static str)],
    /// External crates confined to particular layers in this crate.
    gated_crates: &'static [&'static str],
}

/// External crates confined to particular layers in `parkay`: Arrow-specific validation
/// belongs in Layer 3, cryptographic backends belong in Layer 1 `crypto/`, and `frse`
/// belongs in Layer 2 `encoding::frse_codec`.
const PARKAY_GATED_CRATES: &[&str] = &["simdutf8", "aes", "aes_gcm", "ctr", "frse"];

/// Allowed imports for every Layer 2 encoding: wire-level vocabulary, primitives, encoding
/// errors, and the small helpers in `encoding/mod.rs`.
const ENCODING_BASE: &[&str] = &[
    "types::**",
    "errors::{RleError, DeltaError, DeltaByteArrayError, AlpError, FrseError}",
    "primitives::**",
    "encoding::*",
];

/// The Parquet spec stores `DELTA_LENGTH_BYTE_ARRAY` lengths and `DELTA_BYTE_ARRAY`
/// prefix and suffix lengths as `DELTA_BINARY_PACKED`, so those encodings compose it.
const ENCODING_DELTA_LENGTHS: &[&str] = &["encoding::delta_binary_packed::**"];

/// The 4-layer DAG import matrix for `crates/parkay/src` (`ARCHITECTURE.md`):
/// Layers 0–2 are Common (never import `read` or `write`), and Layer 3 separates
/// `read::*` from `write::*` cleanly. A file belongs to the rule with the longest
/// matching `unit`; anything inside its own unit is allowed.
const RULES: &[Rule] = &[
    // Layer 0: vocabulary, bounds, and public errors.
    Rule {
        unit: "types",
        isolate_children: false,
        allow: &[],
        gated: &[],
    },
    Rule {
        unit: "limits",
        isolate_children: false,
        allow: &[],
        gated: &[],
    },
    Rule {
        unit: "errors",
        isolate_children: false,
        allow: &[&["types::**", "thrift::{ThriftError, VarintTarget}"]],
        gated: &[],
    },
    // Layer 1: format-agnostic primitives and the Thrift wire protocol.
    Rule {
        unit: "primitives",
        isolate_children: false,
        allow: &[],
        gated: &[],
    },
    Rule {
        unit: "thrift",
        isolate_children: false,
        allow: &[&["primitives::varint::**"]],
        gated: &[],
    },
    Rule {
        unit: "crypto",
        isolate_children: false,
        allow: &[&["errors::{CryptoError}"]],
        gated: &["aes", "aes_gcm", "ctr"],
    },
    Rule {
        unit: "variant",
        isolate_children: false,
        allow: &[&["errors::{VariantError}"]],
        gated: &[],
    },
    // Layer 2: shared format structures, ordering, conversions, page framing, and pure encodings.
    Rule {
        unit: "schema",
        isolate_children: false,
        allow: &[&[
            "types::**",
            "limits::**",
            "errors::**",
            "primitives::**",
            "thrift::**",
        ]],
        gated: &[],
    },
    Rule {
        unit: "order",
        isolate_children: false,
        allow: &[&["types::**", "errors::**", "primitives::**"]],
        gated: &[],
    },
    Rule {
        unit: "convert",
        isolate_children: false,
        allow: &[&["types::**", "errors::**", "primitives::**"]],
        gated: &[],
    },
    Rule {
        unit: "index",
        isolate_children: false,
        allow: &[&[
            "types::**",
            "limits::**",
            "errors::**",
            "primitives::**",
            "thrift::**",
            "crypto::**",
            "order::**",
        ]],
        gated: &[],
    },
    Rule {
        unit: "page",
        isolate_children: false,
        allow: &[&[
            "types::**",
            "limits::**",
            "errors::{PageError, PageStructure, WriteError}",
            "thrift::**",
            "crypto::**",
        ]],
        gated: &[],
    },
    Rule {
        unit: "encoding",
        isolate_children: true,
        allow: &[ENCODING_BASE],
        gated: &[],
    },
    Rule {
        unit: "encoding::delta_length_byte_array",
        isolate_children: false,
        allow: &[ENCODING_BASE, ENCODING_DELTA_LENGTHS],
        gated: &[],
    },
    Rule {
        unit: "encoding::delta_byte_array",
        isolate_children: false,
        allow: &[ENCODING_BASE, ENCODING_DELTA_LENGTHS],
        gated: &[],
    },
    Rule {
        unit: "encoding::frse_codec",
        isolate_children: false,
        allow: &[ENCODING_BASE],
        gated: &["frse"],
    },
    // Layer 3 (Read): public sans-I/O reading subsystems (acyclic: metadata -> pruning -> column).
    Rule {
        unit: "read",
        isolate_children: false,
        allow: &[],
        gated: &[],
    },
    Rule {
        unit: "read::metadata",
        isolate_children: false,
        allow: &[&[
            "types::**",
            "limits::**",
            "errors::**",
            "primitives::**",
            "thrift::**",
            "crypto::**",
            "schema::*",
            "index::*",
        ]],
        gated: &[],
    },
    Rule {
        unit: "read::pruning",
        isolate_children: false,
        allow: &[&[
            "types::**",
            "limits::**",
            "errors::**",
            "primitives::**",
            "thrift::**",
            "crypto::**",
            "schema::*",
            "order::**",
            "index::*",
            "read::metadata::*",
        ]],
        gated: &[],
    },
    Rule {
        unit: "read::column",
        isolate_children: false,
        // `read::metadata::*` and `read::pruning::*` admit only what those modules export
        // at their roots: their public APIs. Layer 3 remains acyclic (`metadata -> pruning -> column`).
        allow: &[&[
            "types::**",
            "limits::**",
            "errors::**",
            "primitives::**",
            "crypto::**",
            "schema::*",
            "order::**",
            "convert::**",
            "index::*",
            "page::**",
            "encoding::**",
            "read::metadata::*",
            "read::pruning::*",
        ]],
        gated: &["simdutf8"],
    },
    // Layer 3 (Write): public sans-I/O writing subsystem (isolated from `read::*`).
    Rule {
        unit: "write",
        isolate_children: false,
        allow: &[&[
            "types::**",
            "limits::**",
            "errors::**",
            "primitives::**",
            "thrift::**",
            "crypto::**",
            "schema::*",
            "order::**",
            "convert::**",
            "index::*",
            "page::**",
            "encoding::**",
        ]],
        gated: &["simdutf8"],
    },
];

/// Items `crates/parkay/src/lib.rs` re-exports at the crate root, mapped to the module
/// that defines them.
const ROOT_REEXPORTS: &[(&str, &str)] = &[
    ("Limits", "limits"),
    ("BLOOM_FILTER_SIZE_MAX_DEFAULT", "limits"),
    ("FOOTER_SIZE_MAX_DEFAULT", "limits"),
    ("PAGE_HEADER_SIZE_MAX_DEFAULT", "limits"),
    ("PAGE_INDEX_SIZE_MAX_DEFAULT", "limits"),
    ("PAGE_SIZE_MAX_DEFAULT", "limits"),
    ("SCHEMA_DEPTH_MAX_DEFAULT", "limits"),
];

/// Common / Read / Write isolation rules for `crates/parkay-arrow/src`.
const ARROW_RULES: &[Rule] = &[
    Rule {
        unit: "error",
        isolate_children: false,
        allow: &[],
        gated: &[],
    },
    Rule {
        unit: "variant",
        isolate_children: false,
        allow: &[&["error::*"]],
        gated: &[],
    },
    Rule {
        unit: "schema",
        isolate_children: false,
        allow: &[&["error::*"]],
        gated: &[],
    },
    Rule {
        unit: "read",
        isolate_children: false,
        allow: &[&["error::*", "variant::*", "schema::**"]],
        gated: &[],
    },
    Rule {
        unit: "write",
        isolate_children: false,
        allow: &[&["error::*", "variant::*", "schema::**"]],
        gated: &[],
    },
];

const ARROW_ROOT_REEXPORTS: &[(&str, &str)] = &[("ArrowError", "error")];

/// Common / Read / Write / Orchestrator isolation rules for `crates/parkay-datafusion/src`.
const DATAFUSION_RULES: &[Rule] = &[
    Rule {
        unit: "options",
        isolate_children: false,
        allow: &[],
        gated: &[],
    },
    Rule {
        unit: "read",
        isolate_children: false,
        allow: &[&["options::*"]],
        gated: &[],
    },
    Rule {
        unit: "write",
        isolate_children: false,
        allow: &[&["options::*"]],
        gated: &[],
    },
    Rule {
        unit: "format",
        isolate_children: false,
        allow: &[&["options::*", "read::**", "write::**"]],
        gated: &[],
    },
    Rule {
        unit: "table",
        isolate_children: false,
        allow: &[&["options::*", "format::*", "read::**", "write::**"]],
        gated: &[],
    },
];

const DATAFUSION_ROOT_REEXPORTS: &[(&str, &str)] = &[];

const CRATE_SPECS: &[CrateSpec] = &[
    CrateSpec {
        src_dir: "crates/parkay/src",
        rules: RULES,
        root_reexports: ROOT_REEXPORTS,
        gated_crates: PARKAY_GATED_CRATES,
    },
    CrateSpec {
        src_dir: "crates/parkay-arrow/src",
        rules: ARROW_RULES,
        root_reexports: ARROW_ROOT_REEXPORTS,
        gated_crates: &[],
    },
    CrateSpec {
        src_dir: "crates/parkay-datafusion/src",
        rules: DATAFUSION_RULES,
        root_reexports: DATAFUSION_ROOT_REEXPORTS,
        gated_crates: &[],
    },
];

/// Checks every workspace library crate (`parkay`, `parkay-arrow`, `parkay-datafusion`)
/// against its layer DAG rules, printing a report on failure.
pub fn check_layers(root: &Path) -> Result<(), String> {
    let mut violations = Vec::new();
    for spec in CRATE_SPECS {
        violations.extend(scan_crate_with_spec(&root.join(spec.src_dir), spec)?);
    }
    if violations.is_empty() {
        return Ok(());
    }
    println!("FAIL layers");
    for violation in &violations {
        println!(
            "  {}:{}: `{}` may not use `{}`",
            violation.file, violation.line, violation.unit, violation.target
        );
    }
    println!(
        "  hint: the allowed imports per layer are in {}; see ARCHITECTURE.md",
        rel_path(&crate::root().join("xtask/src/layers.rs"))
    );
    Err("check failed at `layers`".into())
}

/// A use of a target that no rule allows.
#[derive(Debug, PartialEq, Eq)]
struct Violation {
    /// Repository-relative file, such as `src/encoding/plain.rs`.
    file: String,
    line: u32,
    unit: String,
    target: String,
}

fn scan_crate_with_spec(src: &Path, spec: &CrateSpec) -> Result<Vec<Violation>, String> {
    let files = source_files(src)?;
    let mut test_modules = Vec::new();
    let mut scanned = Vec::new();
    for file in &files {
        let Some(module) = module_path(src, file) else {
            continue;
        };
        let text = std::fs::read_to_string(file)
            .map_err(|e| format!("failed to read {}: {e}", file.display()))?;
        let scan = scan_tokens(&tokenize(&text), &module, spec.gated_crates);
        for child in &scan.test_children {
            let mut path = module.clone();
            path.push(child.clone());
            test_modules.push(path);
        }
        scanned.push((file, module, scan));
    }

    let mut violations = Vec::new();
    for (file, module, scan) in scanned {
        if test_modules.iter().any(|test| module.starts_with(test)) {
            continue;
        }
        let file_name = format!("{}/{}", spec.src_dir, relative_display(src, file));
        let Some((unit, rule)) = rule_for_in(spec.rules, &module) else {
            violations.push(Violation {
                file: file_name,
                line: 1,
                unit: module.join("::"),
                target: "(no layer rule; add this module to RULES)".into(),
            });
            continue;
        };
        let unit_name = unit.join("::");
        for reference in scan.references {
            let target = match resolve(src, &reference.segments, spec.root_reexports) {
                Ok(target) => target,
                Err(message) => {
                    violations.push(Violation {
                        file: file_name.clone(),
                        line: reference.line,
                        unit: unit_name.clone(),
                        target: message,
                    });
                    continue;
                }
            };
            if target.module.starts_with(&unit) || rule_allows(rule, &target) {
                continue;
            }
            violations.push(Violation {
                file: file_name.clone(),
                line: reference.line,
                unit: unit_name.clone(),
                target: target.to_string(),
            });
        }
        for (line, name) in scan.gated {
            if rule.gated.contains(&name.as_str()) {
                continue;
            }
            violations.push(Violation {
                file: file_name.clone(),
                line,
                unit: unit_name.clone(),
                target: name,
            });
        }
    }
    Ok(violations)
}

#[cfg(test)]
fn scan_crate(src: &Path) -> Result<Vec<Violation>, String> {
    scan_crate_with_spec(
        src,
        &CrateSpec {
            src_dir: "src",
            rules: RULES,
            root_reexports: ROOT_REEXPORTS,
            gated_crates: PARKAY_GATED_CRATES,
        },
    )
}

/// Every `.rs` file under `src`, sorted, so reports are stable.
fn source_files(src: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut stack = vec![src.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("failed to read {}: {e}", dir.display()))?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() && !path.is_symlink() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

fn relative_display(src: &Path, file: &Path) -> String {
    file.strip_prefix(src)
        .unwrap_or(file)
        .to_string_lossy()
        .replace('\\', "/")
}

/// The module a file defines (`src/encoding/rle.rs` is `encoding::rle`, a `mod.rs` is its
/// directory). `None` for `lib.rs`, the crate root that wires the layers together.
fn module_path(src: &Path, file: &Path) -> Option<Vec<String>> {
    let relative = file.strip_prefix(src).ok()?;
    let mut module: Vec<String> = relative
        .with_extension("")
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if module.last().is_some_and(|last| last == "mod") {
        module.pop();
    }
    if module == ["lib"] {
        return None;
    }
    Some(module)
}

/// The rule a module falls under and its unit (the rule's module, or its child when the
/// rule isolates children).
fn rule_for_in(rules: &'static [Rule], module: &[String]) -> Option<(Vec<String>, &'static Rule)> {
    let rule = rules
        .iter()
        .filter(|rule| module.starts_with(&segments(rule.unit)))
        .max_by_key(|rule| rule.unit.split("::").count())?;
    let mut unit = segments(rule.unit);
    if rule.isolate_children
        && let Some(child) = module.get(unit.len())
    {
        unit.push(child.clone());
    }
    Some((unit, rule))
}

#[cfg(test)]
fn rule_for(module: &[String]) -> Option<(Vec<String>, &'static Rule)> {
    rule_for_in(RULES, module)
}

fn segments(path: &str) -> Vec<String> {
    path.split("::").map(str::to_owned).collect()
}

/// What a path names: the deepest file module it reaches, and the first segment past it.
#[derive(Debug, PartialEq, Eq)]
struct Target {
    module: Vec<String>,
    item: Option<String>,
}

impl std::fmt::Display for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.module.join("::"))?;
        if let Some(item) = &self.item {
            write!(f, "::{item}")?;
        }
        Ok(())
    }
}

/// Resolves an absolute path (segments after `crate::`) against the module files on disk.
fn resolve(src: &Path, path: &[String], root_reexports: &[(&str, &str)]) -> Result<Target, String> {
    let mut module = Vec::new();
    let mut dir = src.to_path_buf();
    for segment in path {
        // Guard against case-insensitive filesystems (macOS/Windows) matching a PascalCase
        // re-exported type (e.g. `pruning::Predicate`) to a snake_case file (`predicate.rs`).
        let is_module = segment
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c == '_')
            && (dir.join(format!("{segment}.rs")).is_file()
                || dir.join(segment).join("mod.rs").is_file());
        if !is_module {
            break;
        }
        module.push(segment.clone());
        dir.push(segment);
    }
    let item = path.get(module.len()).cloned();
    if !module.is_empty() {
        return Ok(Target { module, item });
    }
    // A crate-root path: only the re-exports in `lib.rs` are known.
    let Some(item) = item else {
        return Err("`crate` itself".into());
    };
    let Some(&(_, owner)) = root_reexports.iter().find(|(name, _)| *name == item) else {
        return Err(format!(
            "crate::{item} (unknown root item; add it to ROOT_REEXPORTS)"
        ));
    };
    Ok(Target {
        module: vec![owner.to_owned()],
        item: Some(item),
    })
}

fn rule_allows(rule: &Rule, target: &Target) -> bool {
    rule.allow
        .iter()
        .flat_map(|group| group.iter())
        .any(|pattern| pattern_allows(pattern, target))
}

fn pattern_allows(pattern: &str, target: &Target) -> bool {
    if let Some(module) = pattern.strip_suffix("::**") {
        return target.module.starts_with(&segments(module));
    }
    if let Some(module) = pattern.strip_suffix("::*") {
        return target.module == segments(module);
    }
    if let Some((module, items)) = pattern.split_once("::{")
        && let Some(items) = items.strip_suffix('}')
    {
        let Some(item) = &target.item else {
            return false;
        };
        return target.module == segments(module) && items.split(',').any(|i| i.trim() == item);
    }
    panic!("malformed layer pattern `{pattern}`");
}

// ---------------------------------------------------------------------------------------
// Lexing and scanning.

#[derive(Debug, PartialEq, Eq)]
enum Kind {
    Ident(String),
    /// `::`
    PathSep,
    Punct(char),
}

#[derive(Debug)]
struct Token {
    kind: Kind,
    line: u32,
}

/// Splits Rust source into identifiers, `::`, and single-character punctuation, dropping
/// whitespace, comments, lifetimes, and string, byte-string, raw-string, and char literals.
fn tokenize(text: &str) -> Vec<Token> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens = Vec::new();
    let mut line = 1;
    let mut index = 0;
    while index < chars.len() {
        let c = chars[index];
        let next = chars.get(index + 1).copied();
        if c == '\n' {
            line += 1;
            index += 1;
        } else if c.is_whitespace() {
            index += 1;
        } else if c == '/' && next == Some('/') {
            while index < chars.len() && chars[index] != '\n' {
                index += 1;
            }
        } else if c == '/' && next == Some('*') {
            index = skip_block_comment(&chars, index, &mut line);
        } else if c == '"' {
            index = skip_string(&chars, index + 1, &mut line);
        } else if c == '\'' {
            index = skip_quote(&chars, index);
        } else if c == '_' || c.is_alphanumeric() {
            let start = index;
            while index < chars.len() && (chars[index] == '_' || chars[index].is_alphanumeric()) {
                index += 1;
            }
            let word: String = chars[start..index].iter().collect();
            index = lex_after_word(&chars, &word, index, &mut line, &mut tokens);
        } else if c == ':' && next == Some(':') {
            tokens.push(Token {
                kind: Kind::PathSep,
                line,
            });
            index += 2;
        } else {
            tokens.push(Token {
                kind: Kind::Punct(c),
                line,
            });
            index += 1;
        }
    }
    tokens
}

/// Handles a word that may prefix a literal (`b"`, `b'`, `r"`, `r#"`, `br#"`, `c"`) or a
/// raw identifier (`r#type`); otherwise pushes it as an identifier. Returns the next index.
fn lex_after_word(
    chars: &[char],
    word: &str,
    index: usize,
    line: &mut u32,
    tokens: &mut Vec<Token>,
) -> usize {
    let next = chars.get(index).copied();
    let is_raw_prefix = matches!(word, "r" | "br" | "cr");
    let is_plain_prefix = matches!(word, "b" | "c");
    if (is_raw_prefix || is_plain_prefix) && next == Some('"') {
        if is_raw_prefix {
            return skip_raw_string(chars, index, line).0;
        }
        return skip_string(chars, index + 1, line);
    }
    if word == "b" && next == Some('\'') {
        return skip_quote(chars, index);
    }
    if is_raw_prefix && next == Some('#') {
        let (end, was_string) = skip_raw_string(chars, index, line);
        if was_string {
            return end;
        }
        // A raw identifier: `r#name` is the identifier `name`.
        let start = index + 1;
        let mut ident_end = start;
        while ident_end < chars.len()
            && (chars[ident_end] == '_' || chars[ident_end].is_alphanumeric())
        {
            ident_end += 1;
        }
        tokens.push(Token {
            kind: Kind::Ident(chars[start..ident_end].iter().collect()),
            line: *line,
        });
        return ident_end;
    }
    tokens.push(Token {
        kind: Kind::Ident(word.to_owned()),
        line: *line,
    });
    index
}

/// Skips a (nestable) block comment starting at `index`; returns the index after it.
fn skip_block_comment(chars: &[char], mut index: usize, line: &mut u32) -> usize {
    let mut depth = 0_usize;
    while index < chars.len() {
        let pair = (chars[index], chars.get(index + 1).copied());
        if pair == ('/', Some('*')) {
            depth += 1;
            index += 2;
        } else if pair == ('*', Some('/')) {
            depth -= 1;
            index += 2;
            if depth == 0 {
                return index;
            }
        } else {
            if chars[index] == '\n' {
                *line += 1;
            }
            index += 1;
        }
    }
    index
}

/// Skips a string body starting after its opening quote; returns the index after the
/// closing quote.
fn skip_string(chars: &[char], mut index: usize, line: &mut u32) -> usize {
    while index < chars.len() {
        match chars[index] {
            '\\' => index += 2,
            '"' => return index + 1,
            '\n' => {
                *line += 1;
                index += 1;
            }
            _ => index += 1,
        }
    }
    index
}

/// At `#`s or `"` after a raw prefix: skips `#*"..."#*` and returns (index after, true),
/// or (index, false) when no quote follows the hashes (a raw identifier).
fn skip_raw_string(chars: &[char], start: usize, line: &mut u32) -> (usize, bool) {
    let mut index = start;
    let mut hashes = 0;
    while chars.get(index) == Some(&'#') {
        hashes += 1;
        index += 1;
    }
    if chars.get(index) != Some(&'"') {
        return (start, false);
    }
    index += 1;
    while index < chars.len() {
        if chars[index] == '\n' {
            *line += 1;
        }
        if chars[index] == '"' && (1..=hashes).all(|n| chars.get(index + n) == Some(&'#')) {
            return (index + 1 + hashes, true);
        }
        index += 1;
    }
    (index, true)
}

/// At a `'`: skips a char literal (`'x'`, `'\n'`, `'\u{1F}'`) or a lifetime (`'a`).
fn skip_quote(chars: &[char], index: usize) -> usize {
    let after = index + 1;
    if chars.get(after) == Some(&'\\') {
        let mut end = after + 2;
        while end < chars.len() && chars[end] != '\'' {
            end += 1;
        }
        return end + 1;
    }
    if chars.get(after + 1) == Some(&'\'') {
        return after + 2;
    }
    let mut end = after;
    while end < chars.len() && (chars[end] == '_' || chars[end].is_alphanumeric()) {
        end += 1;
    }
    end
}

/// A path anchored at `crate`, `super`, or `self`, resolved to segments from the crate root.
#[derive(Debug, PartialEq, Eq)]
struct Reference {
    line: u32,
    segments: Vec<String>,
}

#[derive(Debug, Default)]
struct Scan {
    references: Vec<Reference>,
    /// Gated external crates named, with their lines.
    gated: Vec<(u32, String)>,
    /// Child modules declared as `#[cfg(test)] mod name;`, whose files are test-only.
    test_children: Vec<String>,
}

fn ident(token: Option<&Token>) -> Option<&str> {
    match token.map(|t| &t.kind) {
        Some(Kind::Ident(name)) => Some(name.as_str()),
        _ => None,
    }
}

fn is_punct(token: Option<&Token>, c: char) -> bool {
    token.is_some_and(|t| t.kind == Kind::Punct(c))
}

fn is_path_sep(token: Option<&Token>) -> bool {
    token.is_some_and(|t| t.kind == Kind::PathSep)
}

/// Collects references from a file's tokens, skipping `#[cfg(test)]` items and `pub(...)`.
fn scan_tokens(tokens: &[Token], file_module: &[String], gated_crates: &[&str]) -> Scan {
    let mut scan = Scan::default();
    // Inline `mod name { .. }` blocks, with the brace depth inside each.
    let mut inline: Vec<(String, usize)> = Vec::new();
    let mut depth = 0_usize;
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        if is_cfg_test(tokens, index) {
            let (end, child) = skip_item(tokens, index + 7);
            if let Some(child) = child {
                scan.test_children.push(child);
            }
            index = end;
            continue;
        }
        match &token.kind {
            Kind::Punct('{') => depth += 1,
            Kind::Punct('}') => {
                depth = depth.saturating_sub(1);
                if inline.last().is_some_and(|&(_, inner)| depth < inner) {
                    inline.pop();
                }
            }
            Kind::Ident(name) if name == "pub" && is_punct(tokens.get(index + 1), '(') => {
                index = skip_group(tokens, index + 1);
                continue;
            }
            Kind::Ident(name) if name == "mod" && is_punct(tokens.get(index + 2), '{') => {
                if let Some(child) = ident(tokens.get(index + 1)) {
                    depth += 1;
                    inline.push((child.to_owned(), depth));
                    index += 3;
                    continue;
                }
            }
            Kind::Ident(name) if gated_crates.contains(&name.as_str()) => {
                scan.gated.push((token.line, name.clone()));
            }
            Kind::Ident(name)
                if matches!(name.as_str(), "crate" | "super" | "self")
                    && is_path_sep(tokens.get(index + 1)) =>
            {
                let mut module = file_module.to_vec();
                module.extend(inline.iter().map(|(child, _)| child.clone()));
                index = parse_path_tree(tokens, index, &module, &mut scan.references);
                continue;
            }
            _ => {}
        }
        index += 1;
    }
    scan
}

/// Whether `#[cfg(test)]` starts at `index`.
fn is_cfg_test(tokens: &[Token], index: usize) -> bool {
    is_punct(tokens.get(index), '#')
        && is_punct(tokens.get(index + 1), '[')
        && ident(tokens.get(index + 2)) == Some("cfg")
        && is_punct(tokens.get(index + 3), '(')
        && ident(tokens.get(index + 4)) == Some("test")
        && is_punct(tokens.get(index + 5), ')')
        && is_punct(tokens.get(index + 6), ']')
}

/// Skips the item starting at `index` (after its `#[cfg(test)]`): further attributes, then
/// up to a `;` or a closing `}` at depth zero. Returns the index after it and, for
/// `mod name;`, the module's name.
fn skip_item(tokens: &[Token], mut index: usize) -> (usize, Option<String>) {
    while is_punct(tokens.get(index), '#') && is_punct(tokens.get(index + 1), '[') {
        index = skip_group(tokens, index + 1);
    }
    let start = index;
    let mut depth = 0_usize;
    while index < tokens.len() {
        match tokens[index].kind {
            Kind::Punct('(' | '[' | '{') => depth += 1,
            Kind::Punct(')' | ']') => depth = depth.saturating_sub(1),
            Kind::Punct('}') => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return (index + 1, None);
                }
            }
            Kind::Punct(';') if depth == 0 => {
                let child = module_declaration(&tokens[start..index]);
                return (index + 1, child);
            }
            _ => {}
        }
        index += 1;
    }
    (index, None)
}

/// The name in `[pub[(..)]] mod name`, if `tokens` are exactly that.
fn module_declaration(tokens: &[Token]) -> Option<String> {
    let [.., mod_keyword, name] = tokens else {
        return None;
    };
    if ident(Some(mod_keyword)) != Some("mod") {
        return None;
    }
    ident(Some(name)).map(str::to_owned)
}

/// Skips a bracketed group whose opening `(`, `[`, or `{` is at `index`.
fn skip_group(tokens: &[Token], mut index: usize) -> usize {
    let mut depth = 0_usize;
    while index < tokens.len() {
        match tokens[index].kind {
            Kind::Punct('(' | '[' | '{') => depth += 1,
            Kind::Punct(')' | ']' | '}') => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return index + 1;
                }
            }
            _ => {}
        }
        index += 1;
    }
    index
}

/// Parses a path or use tree starting at its anchor (`crate`, `super`, or `self`) at
/// `index`, pushing every leaf path resolved from the crate root. Returns the index after
/// it. Use-tree groups nest with an explicit stack, not recursion.
fn parse_path_tree(
    tokens: &[Token],
    mut index: usize,
    module: &[String],
    references: &mut Vec<Reference>,
) -> usize {
    let mut base = Vec::new();
    match ident(tokens.get(index)) {
        Some("crate") => index += 1,
        Some("self") => {
            base = module.to_vec();
            index += 1;
        }
        _ => {
            base = module.to_vec();
            while ident(tokens.get(index)) == Some("super") {
                base.pop();
                index += 1;
                if is_path_sep(tokens.get(index)) && ident(tokens.get(index + 1)) == Some("super") {
                    index += 1;
                }
            }
        }
    }
    let mut prefixes = vec![base.clone()];
    let mut current = base;
    let mut pending = false;
    let mut expect_segment = false;
    let mut last_line = tokens.get(index).map_or(0, |t| t.line);
    while index < tokens.len() {
        let token = &tokens[index];
        match &token.kind {
            Kind::PathSep => expect_segment = true,
            Kind::Ident(name) if expect_segment => {
                expect_segment = false;
                if name == "self" && prefixes.len() > 1 {
                    // `{self, ..}` names the group's prefix itself.
                    pending = true;
                } else {
                    current.push(name.clone());
                    pending = true;
                    last_line = token.line;
                }
            }
            Kind::Ident(name) if name == "as" => {
                // `path as alias`: the alias is not a path segment.
                index += 2;
                continue;
            }
            Kind::Punct('*') if expect_segment => {
                expect_segment = false;
                current.push("*".into());
                pending = true;
            }
            Kind::Punct('{') if expect_segment => {
                prefixes.push(current.clone());
                pending = false;
            }
            Kind::Punct(',') if prefixes.len() > 1 => {
                if pending {
                    references.push(Reference {
                        line: last_line,
                        segments: current.clone(),
                    });
                }
                pending = false;
                expect_segment = true;
                current.clone_from(&prefixes[prefixes.len() - 1]);
            }
            Kind::Punct('}') if prefixes.len() > 1 => {
                if pending {
                    references.push(Reference {
                        line: last_line,
                        segments: current.clone(),
                    });
                }
                pending = false;
                expect_segment = false;
                prefixes.pop();
                current.clone_from(&prefixes[prefixes.len() - 1]);
            }
            _ => break,
        }
        index += 1;
    }
    if pending {
        references.push(Reference {
            line: last_line,
            segments: current,
        });
    }
    index
}

#[cfg(test)]
mod tests {
    use super::{
        CRATE_SPECS, Kind, PARKAY_GATED_CRATES, Reference, Target, module_path, pattern_allows,
        rule_for, scan_crate, scan_tokens, tokenize,
    };
    use crate::TempDir;
    use std::path::Path;

    fn strings(path: &[&str]) -> Vec<String> {
        path.iter().map(|s| (*s).to_owned()).collect()
    }

    fn idents(text: &str) -> Vec<String> {
        tokenize(text)
            .into_iter()
            .filter_map(|t| match t.kind {
                Kind::Ident(name) => Some(name),
                _ => None,
            })
            .collect()
    }

    fn paths(text: &str, module: &[&str]) -> Vec<Vec<String>> {
        scan_tokens(&tokenize(text), &strings(module), PARKAY_GATED_CRATES)
            .references
            .into_iter()
            .map(|r| r.segments)
            .collect()
    }

    #[test]
    fn lexer_drops_comments_literals_and_lifetimes() {
        let text = r#"
            // crate::a
            /* crate::b /* nested crate::c */ */
            /// [`crate::d`]
            let s = "crate::e \" crate::f";
            let r = r"crate::g";
            let b = b"crate::h";
            let c = 'x';
            let q = '\'';
            let u = '\u{1F600}';
            fn f<'a>(x: &'a str) {}
            let r#type = r;
        "#;
        assert_eq!(
            idents(text),
            strings(&[
                "let", "s", "let", "r", "let", "b", "let", "c", "let", "q", "let", "u", "fn", "f",
                "x", "str", "let", "type", "r"
            ])
        );
    }

    #[test]
    fn lexer_counts_lines_inside_comments_and_strings() {
        // The raw string's inner `"` is not followed by `#`, so it does not end it.
        let tokens = tokenize("/* a\nb */ \"x\ny\" r#\"\n\" crate\"# end");
        let idents: Vec<_> = tokens.iter().map(|t| (&t.kind, t.line)).collect();
        assert_eq!(idents, vec![(&Kind::Ident("end".into()), 4)]);
    }

    #[test]
    fn use_trees_expand_to_leaf_paths() {
        let text = "use crate::errors::{self, A, b::{C, D as E}, F};\n\
                    use crate::primitives::*;\n\
                    use crate::errors::FooterUnsupported as Unsupported;\n\
                    let x = crate::errors::DecodeError::LevelsInvalid { at: 1 };\n\
                    f(crate::limits::Limits::default());";
        assert_eq!(
            paths(text, &["column", "page"]),
            vec![
                strings(&["errors"]),
                strings(&["errors", "A"]),
                strings(&["errors", "b", "C"]),
                strings(&["errors", "b", "D"]),
                strings(&["errors", "F"]),
                strings(&["primitives", "*"]),
                strings(&["errors", "FooterUnsupported"]),
                strings(&["errors", "DecodeError", "LevelsInvalid"]),
                strings(&["limits", "Limits", "default"]),
            ]
        );
    }

    #[test]
    fn super_and_self_resolve_against_file_and_inline_modules() {
        let text = "use super::super::convert::f;\n\
                    use self::g;\n\
                    mod inner { use super::h; use super::super::i; }\n\
                    use super::j;";
        assert_eq!(
            paths(text, &["encoding", "delta_byte_array", "decimal"]),
            vec![
                strings(&["encoding", "convert", "f"]),
                strings(&["encoding", "delta_byte_array", "decimal", "g"]),
                strings(&["encoding", "delta_byte_array", "decimal", "h"]),
                strings(&["encoding", "delta_byte_array", "i"]),
                strings(&["encoding", "delta_byte_array", "j"]),
            ]
        );
    }

    #[test]
    fn scanner_skips_test_items_and_visibility_and_records_test_children() {
        let text = "#[cfg(test)]\nmod tests;\n\
                    #[cfg(test)]\n#[expect(x)]\npub(crate) mod test_support;\n\
                    #[cfg(test)]\nmod inline { use crate::thrift::X; }\n\
                    #[cfg(test)]\nuse crate::thrift::Y;\n\
                    #[cfg(any(test, feature = \"internals\"))]\nuse crate::thrift::Z;\n\
                    pub(in crate::metadata) fn f() { simdutf8::basic::from_utf8(b); }";
        let scan = scan_tokens(
            &tokenize(text),
            &strings(&["read", "metadata"]),
            PARKAY_GATED_CRATES,
        );
        assert_eq!(scan.test_children, strings(&["tests", "test_support"]));
        assert_eq!(
            scan.references,
            vec![Reference {
                line: 11,
                segments: strings(&["thrift", "Z"]),
            }]
        );
        assert_eq!(scan.gated, vec![(12, "simdutf8".to_owned())]);
    }

    #[test]
    fn rules_pick_the_most_specific_unit_and_isolate_encoding_children() {
        let unit = |module: &[&str]| rule_for(&strings(module)).map(|(unit, _)| unit);
        assert_eq!(unit(&["encoding"]), Some(strings(&["encoding"])));
        assert_eq!(
            unit(&["encoding", "plain"]),
            Some(strings(&["encoding", "plain"]))
        );
        assert_eq!(
            unit(&["encoding", "delta_byte_array", "variable"]),
            Some(strings(&["encoding", "delta_byte_array"]))
        );
        assert_eq!(
            unit(&["read", "metadata", "wire", "statistics"]),
            Some(strings(&["read", "metadata"]))
        );
        assert_eq!(unit(&["read"]), Some(strings(&["read"])));
        assert_eq!(unit(&["write", "column"]), Some(strings(&["write"])));
        assert_eq!(unit(&["unknown"]), None);
    }

    #[test]
    fn patterns_match_trees_direct_items_and_named_items() {
        let target = |module: &[&str], item: Option<&str>| Target {
            module: strings(module),
            item: item.map(str::to_owned),
        };
        assert!(pattern_allows(
            "types::**",
            &target(&["types"], Some("Encoding"))
        ));
        assert!(pattern_allows(
            "page::**",
            &target(&["page", "header"], Some("PageKind"))
        ));
        assert!(pattern_allows(
            "metadata::*",
            &target(&["metadata"], Some("ChunkFacts"))
        ));
        assert!(!pattern_allows(
            "metadata::*",
            &target(&["metadata", "wire"], None)
        ));
        assert!(pattern_allows(
            "errors::{A, B}",
            &target(&["errors"], Some("B"))
        ));
        assert!(!pattern_allows(
            "errors::{A, B}",
            &target(&["errors"], Some("C"))
        ));
        assert!(!pattern_allows(
            "errors::{A, B}",
            &target(&["errors"], None)
        ));
        // Every pattern in every crate's rule table parses.
        for spec in CRATE_SPECS {
            for rule in spec.rules {
                for pattern in rule.allow.iter().flat_map(|group| group.iter()) {
                    pattern_allows(pattern, &target(&["x"], None));
                }
            }
        }
    }

    #[test]
    fn module_paths_follow_files() {
        let src = Path::new("/r/src");
        let module = |file: &str| module_path(src, &src.join(file));
        assert_eq!(module("lib.rs"), None);
        assert_eq!(module("errors.rs"), Some(strings(&["errors"])));
        assert_eq!(module("encoding/mod.rs"), Some(strings(&["encoding"])));
        assert_eq!(
            module("encoding/delta_byte_array/fixed.rs"),
            Some(strings(&["encoding", "delta_byte_array", "fixed"]))
        );
    }

    fn write(base: &Path, file: &str, text: &str) {
        let path = base.join(file);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create dir");
        }
        std::fs::write(path, text).expect("write file");
    }

    #[test]
    fn crate_scan_reports_violations() {
        let base = TempDir::new("layers");
        let src = base.join("src");
        write(&src, "lib.rs", "mod errors; mod encoding; mod primitives;");
        write(
            &src,
            "errors.rs",
            "pub struct RleError; pub struct DecodeError;",
        );
        write(&src, "primitives/mod.rs", "pub fn fill() {}");
        write(
            &src,
            "encoding/mod.rs",
            "mod plain; mod rle;\n#[cfg(test)]\nmod tests;\npub struct ValueWidth;",
        );
        write(
            &src,
            "encoding/plain.rs",
            "use crate::errors::RleError;\nuse crate::primitives::fill;\n\
             use super::ValueWidth;\nuse super::rle::Decoder;\nuse crate::errors::DecodeError;",
        );
        write(&src, "encoding/rle.rs", "pub struct Decoder;");
        write(
            &src,
            "encoding/tests.rs",
            "use crate::encoding::plain::Anything;",
        );

        let violations = scan_crate(&src).expect("scan");
        let found: Vec<_> = violations
            .iter()
            .map(|v| (v.file.as_str(), v.line, v.unit.as_str(), v.target.as_str()))
            .collect();
        assert_eq!(
            found,
            vec![
                (
                    "src/encoding/plain.rs",
                    4,
                    "encoding::plain",
                    "encoding::rle::Decoder"
                ),
                (
                    "src/encoding/plain.rs",
                    5,
                    "encoding::plain",
                    "errors::DecodeError"
                ),
            ]
        );
    }

    #[test]
    fn crate_scan_rejects_unknown_modules_and_root_items() {
        let base = TempDir::new("layers-unknown");
        let src = base.join("src");
        write(&src, "lib.rs", "mod brand_new; mod read;");
        write(&src, "brand_new.rs", "");
        write(&src, "read/column/mod.rs", "use crate::Mystery;");
        let violations = scan_crate(&src).expect("scan");
        let targets: Vec<_> = violations.iter().map(|v| v.target.as_str()).collect();
        assert_eq!(
            targets,
            vec![
                "(no layer rule; add this module to RULES)",
                "crate::Mystery (unknown root item; add it to ROOT_REEXPORTS)",
            ]
        );
    }
}
