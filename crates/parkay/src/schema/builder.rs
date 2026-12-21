//! Ergonomic, iterative builder for validated Parquet [`Schema`]s.
//!
//! Produces the exact [`Schema`] representation decoded by the reader so schema geometry,
//! level ceilings (`<= u8::MAX`), and `SchemaElement` wire layout never diverge.

use crate::errors::SchemaBuildError;
use crate::limits::Limits;
use crate::types::{LogicalType, PhysicalType, Repetition, TimeUnit};

use super::{NodeData, Schema};

/// Exact maximum decimal precision `floor(log10(2^(8*n - 1) - 1))` for
/// `FIXED_LEN_BYTE_ARRAY(n)` for `n = 1..=32` (indexed by `n - 1`).
const FLBA_MAX_DECIMAL_PRECISION: [i32; 32] = [
    2, 4, 6, 9, 11, 14, 16, 18, 21, 23, 26, 28, 31, 33, 35, 38, 40, 43, 45, 47, 50, 52, 55, 57, 59,
    62, 64, 67, 69, 71, 74, 76,
];

/// Maximum decimal precision that fits in a `FIXED_LEN_BYTE_ARRAY` of `byte_len` bytes.
#[must_use]
const fn max_decimal_precision_for_fixed_len(byte_len: u32) -> i32 {
    if byte_len == 0 {
        return 0;
    }
    if byte_len <= 32 {
        return FLBA_MAX_DECIMAL_PRECISION[(byte_len - 1) as usize];
    }
    // `2^(8n - 1)` is never a power of 10, so `floor(log10(2^(8n-1) - 1)) == floor((8n-1) * log10(2))`.
    // Using 1_000_000_000 scaled `log10(2) = 0.3010299956639812` fits in `u128` without overflow.
    let bits = (byte_len as u128) * 8 - 1;
    let digits = (bits * 301_029_995) / 1_000_000_000;
    if digits > i32::MAX as u128 {
        i32::MAX
    } else {
        digits as i32
    }
}

/// Minimum `FIXED_LEN_BYTE_ARRAY` byte length needed to store a signed decimal with
/// `precision` digits (`1..=76`).
#[must_use]
pub const fn min_fixed_len_for_decimal_precision(precision: i32) -> Option<u32> {
    if precision < 1 {
        return None;
    }
    let mut idx = 0;
    while idx < FLBA_MAX_DECIMAL_PRECISION.len() {
        if precision <= FLBA_MAX_DECIMAL_PRECISION[idx] {
            return Some((idx + 1) as u32);
        }
        idx += 1;
    }
    None
}

/// Specification of one leaf column to add to a [`SchemaBuilder`] or [`GroupBuilder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafSpec {
    name: String,
    physical_type: PhysicalType,
    repetition: Repetition,
    type_length: Option<u32>,
    logical_type: Option<LogicalType>,
    field_id: Option<i32>,
    crs: Option<String>,
}

impl LeafSpec {
    /// Creates a new leaf column specification.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        physical_type: PhysicalType,
        repetition: Repetition,
    ) -> Self {
        Self {
            name: name.into(),
            physical_type,
            repetition,
            type_length: None,
            logical_type: None,
            field_id: None,
            crs: None,
        }
    }

    /// Sets the byte length for a [`PhysicalType::FixedLenByteArray`] column.
    #[must_use]
    pub const fn with_type_length(mut self, type_length: u32) -> Self {
        self.type_length = Some(type_length);
        self
    }

    /// Sets the column's [`LogicalType`].
    #[must_use]
    pub const fn with_logical_type(mut self, logical_type: LogicalType) -> Self {
        self.logical_type = Some(logical_type);
        self
    }

    /// Sets the optional Parquet `field_id`.
    #[must_use]
    pub const fn with_field_id(mut self, field_id: i32) -> Self {
        self.field_id = Some(field_id);
        self
    }

    /// Sets the optional CRS string for [`LogicalType::Geometry`] or
    /// [`LogicalType::Geography`].
    #[must_use]
    pub fn with_crs(mut self, crs: impl Into<String>) -> Self {
        self.crs = Some(crs.into());
        self
    }
}

/// Specification of one inner group node to add to a [`SchemaBuilder`] or [`GroupBuilder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupSpec {
    name: String,
    repetition: Repetition,
    logical_type: Option<LogicalType>,
    field_id: Option<i32>,
}

impl GroupSpec {
    /// Creates a new group specification.
    #[must_use]
    pub fn new(name: impl Into<String>, repetition: Repetition) -> Self {
        Self {
            name: name.into(),
            repetition,
            logical_type: None,
            field_id: None,
        }
    }

    /// Sets the group's [`LogicalType`] (for example, [`LogicalType::List`],
    /// [`LogicalType::Map`], or [`LogicalType::Variant`]).
    #[must_use]
    pub const fn with_logical_type(mut self, logical_type: LogicalType) -> Self {
        self.logical_type = Some(logical_type);
        self
    }

    /// Sets the optional Parquet `field_id`.
    #[must_use]
    pub const fn with_field_id(mut self, field_id: i32) -> Self {
        self.field_id = Some(field_id);
        self
    }
}

/// Internal accumulator shared by [`SchemaBuilder`] and [`GroupBuilder`].
#[derive(Debug)]
struct BuilderState {
    names: String,
    nodes: Vec<NodeData>,
    leaves: Vec<u32>,
    crs_entries: Vec<(u32, Box<str>)>,
    depth_limit: u8,
    depth_max: u8,
    error: Option<SchemaBuildError>,
}

impl BuilderState {
    fn new(root_name: &str, depth_limit: u8) -> Self {
        let mut names = String::with_capacity(root_name.len().saturating_add(64));
        names.push_str(root_name);
        let name_end = u32::try_from(names.len()).unwrap_or(u32::MAX);
        let root = NodeData {
            name_end,
            parent: 0,
            child_count: 0,
            type_length: None,
            field_id: None,
            logical_type: None,
            physical_type: None,
            repetition: None,
            definition_level: 0,
            repetition_level: 0,
        };
        Self {
            names,
            nodes: vec![root],
            leaves: Vec::new(),
            crs_entries: Vec::new(),
            depth_limit,
            depth_max: 0,
            error: None,
        }
    }

    fn set_err(&mut self, err: SchemaBuildError) {
        if self.error.is_none() {
            self.error = Some(err);
        }
    }

    fn node_name(&self, index: u32) -> &str {
        let idx = index as usize;
        let start = if idx == 0 {
            0
        } else {
            self.nodes[idx - 1].name_end as usize
        };
        let end = self.nodes[idx].name_end as usize;
        &self.names[start..end]
    }

    fn has_sibling_named(&self, parent: u32, name: &str) -> bool {
        // Scan existing direct children of `parent`. Most schemas have small groups,
        // and checking direct siblings avoids allocating a HashSet per group.
        self.nodes
            .iter()
            .enumerate()
            .skip(1)
            .any(|(i, node)| node.parent == parent && self.node_name(i as u32) == name)
    }

    fn push_node(
        &mut self,
        parent: u32,
        name: &str,
        depth: u32,
        node: NodeData,
        crs: Option<String>,
    ) -> Option<u32> {
        if self.error.is_some() {
            return None;
        }
        if depth > u32::from(self.depth_limit) {
            self.set_err(SchemaBuildError::DepthExceeded {
                depth,
                limit: u32::from(self.depth_limit),
            });
            return None;
        }
        if self.has_sibling_named(parent, name) {
            self.set_err(SchemaBuildError::DuplicateFieldName {
                name: name.to_owned(),
            });
            return None;
        }
        let Ok(index) = u32::try_from(self.nodes.len()) else {
            self.set_err(SchemaBuildError::TooManyNodes);
            return None;
        };
        if i32::try_from(self.nodes.len() + 1).is_err() {
            self.set_err(SchemaBuildError::TooManyNodes);
            return None;
        }
        let Some(new_name_len) = self.names.len().checked_add(name.len()) else {
            self.set_err(SchemaBuildError::TooManyNodes);
            return None;
        };
        let Ok(name_end) = u32::try_from(new_name_len) else {
            self.set_err(SchemaBuildError::TooManyNodes);
            return None;
        };
        self.names.push_str(name);
        let mut node = node;
        node.name_end = name_end;
        self.nodes.push(node);
        self.nodes[parent as usize].child_count += 1;
        let depth_u8 = depth as u8;
        if depth_u8 > self.depth_max {
            self.depth_max = depth_u8;
        }
        if let Some(crs) = crs {
            self.crs_entries.push((index, crs.into_boxed_str()));
        }
        Some(index)
    }

    fn add_leaf_to(&mut self, parent: u32, parent_depth: u32, spec: LeafSpec) {
        if self.error.is_some() {
            return;
        }
        if let Err(err) = validate_leaf_spec(&spec) {
            self.set_err(err);
            return;
        }
        let parent_node = self.nodes[parent as usize];
        let def_inc = u8::from(spec.repetition != Repetition::Required);
        let rep_inc = u8::from(spec.repetition == Repetition::Repeated);
        let Some(definition_level) = parent_node.definition_level.checked_add(def_inc) else {
            self.set_err(SchemaBuildError::LevelOverflow { name: spec.name });
            return;
        };
        let Some(repetition_level) = parent_node.repetition_level.checked_add(rep_inc) else {
            self.set_err(SchemaBuildError::LevelOverflow { name: spec.name });
            return;
        };
        let node = NodeData {
            name_end: 0,
            parent,
            child_count: 0,
            type_length: spec.type_length,
            field_id: spec.field_id,
            logical_type: spec.logical_type,
            physical_type: Some(spec.physical_type),
            repetition: Some(spec.repetition),
            definition_level,
            repetition_level,
        };
        if let Some(index) = self.push_node(parent, &spec.name, parent_depth + 1, node, spec.crs) {
            self.leaves.push(index);
        }
    }

    fn add_group_to(
        &mut self,
        parent: u32,
        parent_depth: u32,
        spec: GroupSpec,
        body: impl FnOnce(&mut GroupBuilder<'_>),
    ) {
        if self.error.is_some() {
            return;
        }
        if let Err(err) = validate_group_spec(&spec) {
            self.set_err(err);
            return;
        }
        let parent_node = self.nodes[parent as usize];
        let def_inc = u8::from(spec.repetition != Repetition::Required);
        let rep_inc = u8::from(spec.repetition == Repetition::Repeated);
        let Some(definition_level) = parent_node.definition_level.checked_add(def_inc) else {
            self.set_err(SchemaBuildError::LevelOverflow { name: spec.name });
            return;
        };
        let Some(repetition_level) = parent_node.repetition_level.checked_add(rep_inc) else {
            self.set_err(SchemaBuildError::LevelOverflow { name: spec.name });
            return;
        };
        let node = NodeData {
            name_end: 0,
            parent,
            child_count: 0,
            type_length: None,
            field_id: spec.field_id,
            logical_type: spec.logical_type,
            physical_type: None,
            repetition: Some(spec.repetition),
            definition_level,
            repetition_level,
        };
        let Some(group_idx) = self.push_node(parent, &spec.name, parent_depth + 1, node, None)
        else {
            return;
        };
        let mut child_builder = GroupBuilder {
            state: self,
            node_index: group_idx,
            depth: parent_depth + 1,
        };
        body(&mut child_builder);
        if self.error.is_none() && self.nodes[group_idx as usize].child_count == 0 {
            self.set_err(SchemaBuildError::EmptyGroup { name: spec.name });
        }
    }
}

/// Validates a leaf specification's `physical_type`, `type_length`, `logical_type`, and `crs`.
fn validate_leaf_spec(spec: &LeafSpec) -> Result<(), SchemaBuildError> {
    match spec.physical_type {
        PhysicalType::FixedLenByteArray => match spec.type_length {
            None | Some(0) => {
                return Err(SchemaBuildError::MissingFixedLen {
                    name: spec.name.clone(),
                });
            }
            Some(len) if len > i32::MAX as u32 => {
                return Err(SchemaBuildError::InvalidFixedLen {
                    name: spec.name.clone(),
                    length: len,
                });
            }
            Some(_) => {}
        },
        other => {
            if spec.type_length.is_some() {
                return Err(SchemaBuildError::UnexpectedFixedLen {
                    name: spec.name.clone(),
                    physical_type: other,
                });
            }
        }
    }

    if spec.crs.is_some()
        && !matches!(
            spec.logical_type,
            Some(LogicalType::Geometry | LogicalType::Geography { .. })
        )
    {
        return Err(SchemaBuildError::UnexpectedCrs {
            name: spec.name.clone(),
        });
    }

    let Some(logical) = spec.logical_type else {
        return Ok(());
    };
    validate_leaf_logical_type(&spec.name, spec.physical_type, spec.type_length, logical)
}

fn validate_decimal_spec(
    name: &str,
    physical: PhysicalType,
    type_length: Option<u32>,
    precision: i32,
    scale: i32,
) -> Result<(), SchemaBuildError> {
    let max_p = match physical {
        PhysicalType::Int32 => 9,
        PhysicalType::Int64 => 18,
        PhysicalType::FixedLenByteArray => {
            max_decimal_precision_for_fixed_len(type_length.unwrap_or(0))
        }
        PhysicalType::ByteArray => i32::MAX,
        _ => {
            return Err(SchemaBuildError::InvalidDecimal {
                name: name.to_owned(),
                precision,
                scale,
                physical_type: physical,
            });
        }
    };
    if precision < 1 || precision > max_p || scale < 0 || scale > precision {
        return Err(SchemaBuildError::InvalidDecimal {
            name: name.to_owned(),
            precision,
            scale,
            physical_type: physical,
        });
    }
    Ok(())
}

fn validate_leaf_logical_type(
    name: &str,
    physical: PhysicalType,
    type_length: Option<u32>,
    logical: LogicalType,
) -> Result<(), SchemaBuildError> {
    let invalid = |detail: &'static str| SchemaBuildError::InvalidLogicalType {
        name: name.to_owned(),
        logical_type: logical,
        detail,
    };
    match logical {
        LogicalType::String | LogicalType::Enum | LogicalType::Json | LogicalType::Bson => {
            if physical != PhysicalType::ByteArray {
                return Err(invalid("requires BYTE_ARRAY physical type"));
            }
        }
        LogicalType::Date if physical != PhysicalType::Int32 => {
            return Err(invalid("DATE requires INT32 physical type"));
        }
        LogicalType::Time {
            unit: TimeUnit::Milliseconds,
            ..
        } if physical != PhysicalType::Int32 => {
            return Err(invalid("TIME(MILLIS) requires INT32 physical type"));
        }
        LogicalType::Time {
            unit: TimeUnit::Microseconds | TimeUnit::Nanoseconds,
            ..
        } if physical != PhysicalType::Int64 => {
            return Err(invalid("TIME(MICROS/NANOS) requires INT64 physical type"));
        }
        LogicalType::Timestamp { .. } if physical != PhysicalType::Int64 => {
            return Err(invalid("TIMESTAMP requires INT64 physical type"));
        }
        LogicalType::Integer {
            bit_width: 8 | 16 | 32,
            ..
        } if physical != PhysicalType::Int32 => {
            return Err(invalid("8/16/32-bit INTEGER requires INT32 physical type"));
        }
        LogicalType::Integer { bit_width: 64, .. } if physical != PhysicalType::Int64 => {
            return Err(invalid("64-bit INTEGER requires INT64 physical type"));
        }
        LogicalType::Decimal { scale, precision } => {
            validate_decimal_spec(name, physical, type_length, precision, scale)?;
        }
        LogicalType::Uuid
            if physical != PhysicalType::FixedLenByteArray || type_length != Some(16) =>
        {
            return Err(invalid("UUID requires FIXED_LEN_BYTE_ARRAY(16)"));
        }
        LogicalType::Float16
            if physical != PhysicalType::FixedLenByteArray || type_length != Some(2) =>
        {
            return Err(invalid("FLOAT16 requires FIXED_LEN_BYTE_ARRAY(2)"));
        }
        LogicalType::Interval
            if physical != PhysicalType::FixedLenByteArray || type_length != Some(12) =>
        {
            return Err(invalid("INTERVAL requires FIXED_LEN_BYTE_ARRAY(12)"));
        }
        LogicalType::Geometry | LogicalType::Geography { .. }
            if physical != PhysicalType::ByteArray =>
        {
            return Err(invalid("GEOMETRY/GEOGRAPHY requires BYTE_ARRAY"));
        }
        LogicalType::Uuid
        | LogicalType::Float16
        | LogicalType::Interval
        | LogicalType::Geometry
        | LogicalType::Geography { .. }
        | LogicalType::Date
        | LogicalType::Time { .. }
        | LogicalType::Timestamp { .. }
        | LogicalType::Integer {
            bit_width: 8 | 16 | 32 | 64,
            ..
        }
        | LogicalType::Unknown
        | LogicalType::File => {}
        LogicalType::Integer { .. } => {
            return Err(invalid("INTEGER bit_width must be 8, 16, 32, or 64"));
        }
        LogicalType::List
        | LogicalType::Map
        | LogicalType::MapKeyValue
        | LogicalType::Variant { .. } => {
            return Err(invalid("logical type is only valid on a group node"));
        }
        LogicalType::Unrecognized => {
            return Err(SchemaBuildError::UnrecognizedLogicalType {
                name: name.to_owned(),
            });
        }
    }
    Ok(())
}

fn validate_group_spec(spec: &GroupSpec) -> Result<(), SchemaBuildError> {
    let Some(logical) = spec.logical_type else {
        return Ok(());
    };
    match logical {
        LogicalType::List
        | LogicalType::Map
        | LogicalType::MapKeyValue
        | LogicalType::Variant { .. } => Ok(()),
        LogicalType::Unrecognized => Err(SchemaBuildError::UnrecognizedLogicalType {
            name: spec.name.clone(),
        }),
        other => Err(SchemaBuildError::InvalidLogicalType {
            name: spec.name.clone(),
            logical_type: other,
            detail: "logical type is only valid on a leaf column",
        }),
    }
}

/// Scoped builder for an inner group node inside a [`SchemaBuilder`].
#[derive(Debug)]
pub struct GroupBuilder<'a> {
    state: &'a mut BuilderState,
    node_index: u32,
    depth: u32,
}

impl GroupBuilder<'_> {
    /// Adds a leaf column to this group.
    pub fn add_leaf(&mut self, spec: LeafSpec) -> &mut Self {
        self.state.add_leaf_to(self.node_index, self.depth, spec);
        self
    }

    /// Adds a nested group to this group, populating its children in `body`.
    pub fn add_group(
        &mut self,
        spec: GroupSpec,
        body: impl FnOnce(&mut GroupBuilder<'_>),
    ) -> &mut Self {
        self.state
            .add_group_to(self.node_index, self.depth, spec, body);
        self
    }

    /// Adds a standard 3-level Parquet `LIST` group (`<name> [LIST]` -> `list [REPEATED]`
    /// -> `<element>`).
    pub fn add_list(
        &mut self,
        name: impl Into<String>,
        repetition: Repetition,
        element: impl FnOnce(&mut GroupBuilder<'_>),
    ) -> &mut Self {
        let outer = GroupSpec::new(name, repetition).with_logical_type(LogicalType::List);
        self.add_group(outer, |list_outer| {
            list_outer.add_group(GroupSpec::new("list", Repetition::Repeated), element);
        })
    }

    /// Adds a standard Parquet `MAP` group (`<name> [MAP]` -> `key_value [REPEATED]` ->
    /// `key [REQUIRED]` + optional `value`).
    pub fn add_map(
        &mut self,
        name: impl Into<String>,
        repetition: Repetition,
        key: LeafSpec,
        value: Option<impl FnOnce(&mut GroupBuilder<'_>)>,
    ) -> &mut Self {
        if key.repetition != Repetition::Required {
            self.state.set_err(SchemaBuildError::InvalidLogicalType {
                name: key.name.clone(),
                logical_type: LogicalType::Map,
                detail: "MAP key must have Repetition::Required",
            });
            return self;
        }
        let outer = GroupSpec::new(name, repetition).with_logical_type(LogicalType::Map);
        self.add_group(outer, |map_outer| {
            map_outer.add_group(GroupSpec::new("key_value", Repetition::Repeated), |kv| {
                kv.add_leaf(key);
                if let Some(build_val) = value {
                    build_val(kv);
                }
            });
        })
    }
}

/// Ergonomic builder for constructing validated Parquet [`Schema`]s.
///
/// ```
/// use parkay::schema::{LeafSpec, SchemaBuilder};
/// use parkay::types::{LogicalType, PhysicalType, Repetition};
///
/// let schema = SchemaBuilder::new("root")
///     .add_leaf(LeafSpec::new("id", PhysicalType::Int64, Repetition::Required))
///     .add_leaf(
///         LeafSpec::new("name", PhysicalType::ByteArray, Repetition::Optional)
///             .with_logical_type(LogicalType::String),
///     )
///     .build()
///     .unwrap();
/// assert_eq!(schema.column_count(), 2);
/// ```
#[derive(Debug)]
pub struct SchemaBuilder {
    state: BuilderState,
}

impl SchemaBuilder {
    /// Creates a new schema builder with the given root message name and default
    /// [`Limits`].
    #[must_use]
    pub fn new(root_name: impl AsRef<str>) -> Self {
        Self::with_limits(root_name, Limits::new())
    }

    /// Creates a new schema builder honoring `limits.schema_depth_max()`.
    #[must_use]
    pub fn with_limits(root_name: impl AsRef<str>, limits: Limits) -> Self {
        Self {
            state: BuilderState::new(root_name.as_ref(), limits.schema_depth_max()),
        }
    }

    /// Adds a top-level leaf column.
    #[must_use]
    pub fn add_leaf(mut self, spec: LeafSpec) -> Self {
        self.state.add_leaf_to(0, 0, spec);
        self
    }

    /// Adds a top-level leaf column by mutable reference (useful in loops).
    pub fn push_leaf(&mut self, spec: LeafSpec) -> &mut Self {
        self.state.add_leaf_to(0, 0, spec);
        self
    }

    /// Adds a top-level group node, populating its children in `body`.
    #[must_use]
    pub fn add_group(mut self, spec: GroupSpec, body: impl FnOnce(&mut GroupBuilder<'_>)) -> Self {
        self.state.add_group_to(0, 0, spec, body);
        self
    }

    /// Adds a top-level group node by mutable reference.
    pub fn push_group(
        &mut self,
        spec: GroupSpec,
        body: impl FnOnce(&mut GroupBuilder<'_>),
    ) -> &mut Self {
        self.state.add_group_to(0, 0, spec, body);
        self
    }

    /// Adds a top-level 3-level Parquet `LIST` column.
    #[must_use]
    pub fn add_list(
        mut self,
        name: impl Into<String>,
        repetition: Repetition,
        element: impl FnOnce(&mut GroupBuilder<'_>),
    ) -> Self {
        let outer = GroupSpec::new(name, repetition).with_logical_type(LogicalType::List);
        self.state.add_group_to(0, 0, outer, |list_outer| {
            list_outer.add_group(GroupSpec::new("list", Repetition::Repeated), element);
        });
        self
    }

    /// Adds a top-level Parquet `MAP` column.
    #[must_use]
    pub fn add_map(
        mut self,
        name: impl Into<String>,
        repetition: Repetition,
        key: LeafSpec,
        value: Option<impl FnOnce(&mut GroupBuilder<'_>)>,
    ) -> Self {
        if key.repetition != Repetition::Required {
            self.state.set_err(SchemaBuildError::InvalidLogicalType {
                name: key.name.clone(),
                logical_type: LogicalType::Map,
                detail: "MAP key must have Repetition::Required",
            });
            return self;
        }
        let outer = GroupSpec::new(name, repetition).with_logical_type(LogicalType::Map);
        self.state.add_group_to(0, 0, outer, |map_outer| {
            map_outer.add_group(GroupSpec::new("key_value", Repetition::Repeated), |kv| {
                kv.add_leaf(key);
                if let Some(build_val) = value {
                    build_val(kv);
                }
            });
        });
        self
    }

    /// Validates and finalizes the [`Schema`].
    ///
    /// # Errors
    ///
    /// Returns [`SchemaBuildError`] if the root has no children or any added node
    /// violated Parquet schema invariants.
    pub fn build(self) -> Result<Schema, SchemaBuildError> {
        if let Some(err) = self.state.error {
            return Err(err);
        }
        if self.state.nodes[0].child_count == 0 {
            return Err(SchemaBuildError::EmptyRoot);
        }
        let crs_entries = if self.state.crs_entries.is_empty() {
            None
        } else {
            Some(Box::new(self.state.crs_entries))
        };
        Ok(Schema {
            names: self.state.names,
            nodes: self.state.nodes,
            leaves: self.state.leaves,
            crs_entries,
            footer_prefix_bytes: Box::new([]),
            footer_prefix_version: 0,
            depth_max: self.state.depth_max,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::wire::{schema_decode, schema_encode};
    use crate::thrift::{CompactReader, CompactWriter};
    use crate::types::EdgeInterpolationAlgorithm;

    fn sample_all_types_schema() -> Schema {
        SchemaBuilder::new("parquet_schema")
            .add_leaf(
                LeafSpec::new("id", PhysicalType::Int64, Repetition::Required).with_field_id(1),
            )
            .add_leaf(
                LeafSpec::new("name", PhysicalType::ByteArray, Repetition::Optional)
                    .with_logical_type(LogicalType::String)
                    .with_field_id(2),
            )
            .add_leaf(
                LeafSpec::new(
                    "dec128",
                    PhysicalType::FixedLenByteArray,
                    Repetition::Optional,
                )
                .with_type_length(16)
                .with_logical_type(LogicalType::Decimal {
                    scale: 4,
                    precision: 38,
                }),
            )
            .add_leaf(
                LeafSpec::new("ts_utc", PhysicalType::Int64, Repetition::Optional)
                    .with_logical_type(LogicalType::Timestamp {
                        adjusted_to_utc: true,
                        unit: TimeUnit::Microseconds,
                    }),
            )
            .add_leaf(
                LeafSpec::new("ts_local_ns", PhysicalType::Int64, Repetition::Optional)
                    .with_logical_type(LogicalType::Timestamp {
                        adjusted_to_utc: false,
                        unit: TimeUnit::Nanoseconds,
                    }),
            )
            .add_leaf(
                LeafSpec::new(
                    "uuid",
                    PhysicalType::FixedLenByteArray,
                    Repetition::Required,
                )
                .with_type_length(16)
                .with_logical_type(LogicalType::Uuid),
            )
            .add_leaf(
                LeafSpec::new("f16", PhysicalType::FixedLenByteArray, Repetition::Optional)
                    .with_type_length(2)
                    .with_logical_type(LogicalType::Float16),
            )
            .add_leaf(
                LeafSpec::new(
                    "interval",
                    PhysicalType::FixedLenByteArray,
                    Repetition::Optional,
                )
                .with_type_length(12)
                .with_logical_type(LogicalType::Interval),
            )
            .add_leaf(
                LeafSpec::new("geom", PhysicalType::ByteArray, Repetition::Optional)
                    .with_logical_type(LogicalType::Geometry)
                    .with_crs("EPSG:4326"),
            )
            .add_leaf(
                LeafSpec::new("geog", PhysicalType::ByteArray, Repetition::Optional)
                    .with_logical_type(LogicalType::Geography {
                        algorithm: EdgeInterpolationAlgorithm::Karney,
                    }),
            )
            .add_list("tags", Repetition::Optional, |list| {
                list.add_leaf(
                    LeafSpec::new("element", PhysicalType::ByteArray, Repetition::Optional)
                        .with_logical_type(LogicalType::String),
                );
            })
            .add_map(
                "attrs",
                Repetition::Optional,
                LeafSpec::new("key", PhysicalType::ByteArray, Repetition::Required)
                    .with_logical_type(LogicalType::String),
                Some(|kv: &mut GroupBuilder<'_>| {
                    kv.add_leaf(LeafSpec::new(
                        "value",
                        PhysicalType::Int32,
                        Repetition::Optional,
                    ));
                }),
            )
            .build()
            .unwrap()
    }

    #[test]
    fn builder_and_wire_roundtrip_all_logical_types_and_nesting() {
        let schema = sample_all_types_schema();

        let mut buf = Vec::new();
        schema_encode(&schema, &mut CompactWriter::new(&mut buf));
        let mut reader = CompactReader::new(&buf, 0);
        let decoded = schema_decode(&mut reader, Limits::new()).unwrap();
        assert_eq!(reader.position(), buf.len());
        assert_eq!(decoded, schema);
        assert_eq!(
            decoded.column_by_path(&["geom"]).unwrap().crs(),
            Some("EPSG:4326")
        );
        assert_eq!(
            decoded
                .column_by_path(&["tags", "list", "element"])
                .unwrap()
                .definition_level_max(),
            3
        );
        assert_eq!(
            decoded
                .column_by_path(&["tags", "list", "element"])
                .unwrap()
                .repetition_level_max(),
            1
        );
    }

    #[test]
    fn builder_rejects_invalid_schemas() {
        assert_eq!(
            SchemaBuilder::new("root").build(),
            Err(SchemaBuildError::EmptyRoot)
        );
        assert!(matches!(
            SchemaBuilder::new("root")
                .add_group(GroupSpec::new("empty", Repetition::Optional), |_| {})
                .build(),
            Err(SchemaBuildError::EmptyGroup { .. })
        ));
        assert!(matches!(
            SchemaBuilder::new("root")
                .add_leaf(LeafSpec::new(
                    "dup",
                    PhysicalType::Int32,
                    Repetition::Required
                ))
                .add_leaf(LeafSpec::new(
                    "dup",
                    PhysicalType::Int64,
                    Repetition::Required
                ))
                .build(),
            Err(SchemaBuildError::DuplicateFieldName { .. })
        ));
        assert!(matches!(
            SchemaBuilder::new("root")
                .add_leaf(LeafSpec::new(
                    "flba0",
                    PhysicalType::FixedLenByteArray,
                    Repetition::Required
                ))
                .build(),
            Err(SchemaBuildError::MissingFixedLen { .. })
        ));
        assert!(matches!(
            SchemaBuilder::new("root")
                .add_leaf(
                    LeafSpec::new("dec_bad", PhysicalType::Int32, Repetition::Required)
                        .with_logical_type(LogicalType::Decimal {
                            scale: 2,
                            precision: 10
                        })
                )
                .build(),
            Err(SchemaBuildError::InvalidDecimal { .. })
        ));
        assert_eq!(min_fixed_len_for_decimal_precision(38), Some(16));
        assert_eq!(min_fixed_len_for_decimal_precision(76), Some(32));
        assert_eq!(max_decimal_precision_for_fixed_len(16), 38);
        assert_eq!(max_decimal_precision_for_fixed_len(32), 76);
    }
}
