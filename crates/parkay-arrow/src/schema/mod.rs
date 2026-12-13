//! Arrow schema resolution, embedded `"ARROW:schema"` IPC decoding, projection, and
//! compiled read planning.

mod ipc;
mod merge;
mod parquet;

use std::collections::HashSet;
use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Fields, Schema as ArrowSchema, SchemaRef, TimeUnit};
use parkay::column::{BinaryLayout, Chunk, ReadOptions};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Request, Schema as ParquetSchema,
};

use self::ipc::decode_arrow_schema;
use self::merge::{PlanCompiler, attach_ancestor_to_first_leaf};
use self::parquet::ParquetTree;
use crate::ArrowError;

/// Controls whether dictionary-encoded Parquet columns are preserved as Arrow
/// [`DataType::Dictionary`] arrays or materialized.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DictionaryPolicy {
    /// Preserve dictionary encoding whenever `"ARROW:schema"` declares
    /// `DataType::Dictionary`; materialize otherwise.
    #[default]
    FollowSchema,
    /// Preserve dictionary encoding for any column chunk whose Parquet footer proves every
    /// data page is dictionary-encoded (`Chunk::is_dictionary_encoded()`), even when
    /// `"ARROW:schema"` is absent.
    Preserve,
    /// Always materialize dictionary pages into flat values, even if `"ARROW:schema"`
    /// declared `DataType::Dictionary`.
    Materialize,
}

/// Configuration governing Parquet-to-Arrow schema resolution and leaf read options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrowSchemaOptions {
    use_arrow_schema: bool,
    binary_layout: BinaryLayout,
    dictionary_policy: DictionaryPolicy,
    int96_time_unit: TimeUnit,
    preserve_narrow_decimals: bool,
    verify_checksums: bool,
}

impl ArrowSchemaOptions {
    /// Default options:
    /// - Uses embedded `"ARROW:schema"` when present.
    /// - Maps Parquet `BYTE_ARRAY` without `"ARROW:schema"` to 32-bit `Utf8`/`Binary`.
    /// - `DictionaryPolicy::FollowSchema`.
    /// - `INT96` timestamps map to `Timestamp(Nanosecond, None)`.
    /// - `INT32`/`INT64` decimals without `"ARROW:schema"` map to `Decimal128` (matching `arrow-rs`).
    /// - Page CRC-32 checksums verified when present.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            use_arrow_schema: true,
            binary_layout: BinaryLayout::Offsets32,
            dictionary_policy: DictionaryPolicy::FollowSchema,
            int96_time_unit: TimeUnit::Nanosecond,
            preserve_narrow_decimals: false,
            verify_checksums: true,
        }
    }

    /// Sets whether embedded `"ARROW:schema"` metadata is decoded when present.
    #[must_use]
    pub const fn with_use_arrow_schema(mut self, use_arrow_schema: bool) -> Self {
        self.use_arrow_schema = use_arrow_schema;
        self
    }

    /// Whether embedded `"ARROW:schema"` metadata is decoded when present.
    #[must_use]
    pub const fn use_arrow_schema(&self) -> bool {
        self.use_arrow_schema
    }

    /// Sets the default Arrow layout for Parquet `BYTE_ARRAY` columns when `"ARROW:schema"`
    /// is absent (`Offsets32` → `Utf8`/`Binary`, `Offsets64` → `LargeUtf8`/`LargeBinary`,
    /// `View` → `Utf8View`/`BinaryView`).
    #[must_use]
    pub const fn with_binary_layout(mut self, binary_layout: BinaryLayout) -> Self {
        self.binary_layout = binary_layout;
        self
    }

    /// The default [`BinaryLayout`] for `BYTE_ARRAY` columns without `"ARROW:schema"`.
    #[must_use]
    pub const fn binary_layout(&self) -> BinaryLayout {
        self.binary_layout
    }

    /// Sets the [`DictionaryPolicy`].
    #[must_use]
    pub const fn with_dictionary_policy(mut self, policy: DictionaryPolicy) -> Self {
        self.dictionary_policy = policy;
        self
    }

    /// The configured [`DictionaryPolicy`].
    #[must_use]
    pub const fn dictionary_policy(&self) -> DictionaryPolicy {
        self.dictionary_policy
    }

    /// Sets the Arrow [`TimeUnit`] used for legacy Parquet `INT96` timestamps when
    /// `"ARROW:schema"` does not specify one.
    #[must_use]
    pub const fn with_int96_time_unit(mut self, unit: TimeUnit) -> Self {
        self.int96_time_unit = unit;
        self
    }

    /// The Arrow [`TimeUnit`] used for `INT96` timestamps.
    #[must_use]
    pub const fn int96_time_unit(&self) -> TimeUnit {
        self.int96_time_unit
    }

    /// When `true`, Parquet `INT32` / `INT64` decimals without `"ARROW:schema"` map
    /// zero-copy to `Decimal32` / `Decimal64` instead of widening to `Decimal128`.
    #[must_use]
    pub const fn with_preserve_narrow_decimals(mut self, preserve: bool) -> Self {
        self.preserve_narrow_decimals = preserve;
        self
    }

    /// Whether `INT32`/`INT64` decimals without `"ARROW:schema"` map to `Decimal32`/`Decimal64`.
    #[must_use]
    pub const fn preserve_narrow_decimals(&self) -> bool {
        self.preserve_narrow_decimals
    }

    /// Sets whether page CRC-32 checksums are verified while decoding chunks.
    #[must_use]
    pub const fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.verify_checksums = verify;
        self
    }

    /// Whether page CRC-32 checksums are verified while decoding chunks.
    #[must_use]
    pub const fn verify_checksums(&self) -> bool {
        self.verify_checksums
    }
}

impl Default for ArrowSchemaOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Which columns to project from an [`ArrowSchemaPlan`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Projection {
    /// Read every column in the schema.
    #[default]
    All,
    /// Project top-level Arrow fields by zero-based index (order is preserved).
    Columns(Vec<usize>),
    /// Project top-level Arrow fields by name (order is preserved).
    Names(Vec<String>),
    /// Project by Parquet leaf column index (`0..schema.column_count()`), pruning any
    /// top-level or nested struct fields whose leaves are all excluded.
    Leaves(Vec<usize>),
}

/// Which kind of [`parkay::column::AncestorOutput`] a driver leaf populates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AncestorPlanKind {
    Validity,
    Offsets32,
    Offsets64,
}

/// One ancestor buffer driven by a [`LeafPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AncestorPlan {
    pub(crate) ancestor_id: usize,
    pub(crate) node_index: u32,
    pub(crate) kind: AncestorPlanKind,
}

/// How dictionary encoding should be handled for one leaf column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DictionaryMode {
    /// Materialize into flat Arrow values.
    Materialize,
    /// Schema requires `DataType::Dictionary(key_type, value_type)`.
    SchemaDictionary(DataType),
    /// Preserve dictionary encoding if `chunk.is_dictionary_encoded()`, else materialize.
    PreserveIfEncoded,
}

/// Post-decode conversion applied only when Arrow's physical layout differs from
/// `parkay`'s native wire output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LeafConversion {
    /// Zero-copy: `parkay` already wrote exact Arrow physical bytes.
    Identity,
    /// Narrow `i32` -> 1-byte `i8`/`u8` (when Parquet lacked `INT_8`/`UINT_8` logical type).
    Int32ToNarrow1,
    /// Narrow `i32` -> 2-byte `i16`/`u16` (when Parquet lacked `INT_16`/`UINT_16` logical type).
    Int32ToNarrow2,
    /// Widen `i32` days -> `i64` milliseconds (`* 86_400_000`).
    Int32ToDate64,
    /// Sign-extend `i32` decimal -> `i64` (`Decimal64`).
    Int32ToDecimal64,
    /// Sign-extend `i32` decimal -> `i128` (`Decimal128`).
    Int32ToDecimal128,
    /// Sign-extend `i64` decimal -> `i128` (`Decimal128`).
    Int64ToDecimal128,
    /// Narrow `i128` decimal (from `FLBA`) -> `i32` (`Decimal32`).
    Decimal128ToDecimal32,
    /// Narrow `i128` decimal (from `FLBA`) -> `i64` (`Decimal64`).
    Decimal128ToDecimal64,
    /// Divide `i64` timestamp in-place by divisor (`1_000`, `1_000_000`, `1_000_000_000`).
    ScaleInt64Div(i64),
    /// Parquet 12-byte `INTERVAL` -> Arrow `IntervalYearMonth` (`i32` months).
    IntervalFlba12ToYearMonth,
    /// Parquet 12-byte `INTERVAL` -> Arrow `IntervalDayTime` (`(i32 days, i32 millis)`).
    IntervalFlba12ToDayTime,
    /// Parquet 12-byte `INTERVAL` -> Arrow `IntervalMonthDayNano` (16 bytes).
    IntervalFlba12ToMonthDayNano,
    /// Parquet `UNKNOWN` / Arrow `Null`.
    NullOnly,
}

/// Execution plan for one projected Parquet leaf column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LeafPlan {
    pub(crate) leaf_id: usize,
    pub(crate) column_index: u32,
    pub(crate) node_index: u32,
    pub(crate) data_type: DataType,
    pub(crate) nullable: bool,
    pub(crate) read_options: ReadOptions,
    pub(crate) dictionary_mode: DictionaryMode,
    pub(crate) conversion: LeafConversion,
    pub(crate) ancestors: Vec<AncestorPlan>,
}

/// Recursive assembly plan mirroring one Arrow [`Field`] in the output schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FieldPlan {
    Leaf {
        field: FieldRef,
        leaf_id: usize,
    },
    Null {
        field: FieldRef,
        leaf_id: Option<usize>,
    },
    Struct {
        field: FieldRef,
        children: Vec<Self>,
        validity_ancestor: Option<usize>,
        parquet_node: Option<u32>,
    },
    List {
        field: FieldRef,
        item: Box<Self>,
        offsets_ancestor: usize,
        validity_ancestor: Option<usize>,
        large: bool,
        view: bool,
        repeated_node: u32,
        outer_node: u32,
    },
    FixedSizeList {
        field: FieldRef,
        item: Box<Self>,
        size: i32,
        offsets_ancestor: usize,
        validity_ancestor: Option<usize>,
        repeated_node: u32,
        outer_node: u32,
    },
    Map {
        field: FieldRef,
        entries_field: FieldRef,
        key: Box<Self>,
        value: Box<Self>,
        offsets_ancestor: usize,
        validity_ancestor: Option<usize>,
        ordered: bool,
        entries_node: u32,
        outer_node: u32,
    },
}

impl FieldPlan {
    pub(crate) fn field(&self) -> &FieldRef {
        match self {
            Self::Leaf { field, .. }
            | Self::Null { field, .. }
            | Self::Struct { field, .. }
            | Self::List { field, .. }
            | Self::FixedSizeList { field, .. }
            | Self::Map { field, .. } => field,
        }
    }
}

/// Resolved Arrow schema together with the compiled Parquet column/ancestor read plan.
#[derive(Debug, Clone)]
pub struct ArrowSchemaPlan {
    arrow_schema: SchemaRef,
    fields: Vec<FieldPlan>,
    leaves: Vec<LeafPlan>,
    leaf_columns: Vec<u32>,
    ancestor_count: usize,
}

impl ArrowSchemaPlan {
    /// Resolves the Arrow schema and read plan from a Parquet file's `metadata` and
    /// `parquet_schema` under `options`.
    ///
    /// # Errors
    ///
    /// Returns an error if embedded `"ARROW:schema"` metadata is malformed, incompatible
    /// with `parquet_schema`, or uses an unsupported type.
    pub fn try_new(
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        let embedded = if options.use_arrow_schema() {
            decode_arrow_schema(metadata)?
        } else {
            None
        };
        let mut plan = Self::from_parts(parquet_schema, embedded, options)?;
        if options.dictionary_policy() == DictionaryPolicy::Preserve {
            plan.promote_all_dictionary_columns(metadata, parquet_schema)?;
        }
        Ok(plan)
    }

    fn promote_all_dictionary_columns(
        &mut self,
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
    ) -> Result<(), ArrowError> {
        let rg_count = metadata.row_group_count();
        let col_count = parquet_schema.column_count();
        if rg_count == 0 || col_count == 0 {
            return Ok(());
        }
        let mut facts = ChunkFacts::new();
        let request = Request::new(Columns::All, 0..rg_count)
            .with_location()
            .with_data_page_encodings();
        metadata.extract(&request, &mut facts)?;

        let mut all_dict = vec![true; col_count as usize];
        for col in 0..col_count {
            let Some(node) = parquet_schema.column(col) else {
                all_dict[col as usize] = false;
                continue;
            };
            for rg in 0..rg_count {
                let slot = ChunkSlot {
                    row_group: rg,
                    column: col,
                };
                let is_dict = facts
                    .location(slot)
                    .and_then(|loc| Chunk::new(node, loc).ok())
                    .is_some_and(|chunk| chunk.is_dictionary_encoded());
                if !is_dict {
                    all_dict[col as usize] = false;
                    break;
                }
            }
        }

        let mut changed = false;
        for leaf in &mut self.leaves {
            if leaf.dictionary_mode == DictionaryMode::PreserveIfEncoded {
                if all_dict[leaf.column_index as usize]
                    && !matches!(
                        leaf.data_type,
                        DataType::Boolean | DataType::Null | DataType::Dictionary(_, _)
                    )
                {
                    let dict_dt = DataType::Dictionary(
                        Box::new(DataType::Int32),
                        Box::new(leaf.data_type.clone()),
                    );
                    leaf.data_type = dict_dt;
                    leaf.dictionary_mode = DictionaryMode::SchemaDictionary(DataType::Int32);
                    changed = true;
                } else {
                    leaf.dictionary_mode = DictionaryMode::Materialize;
                }
            }
        }
        if changed {
            for plan in &mut self.fields {
                sync_field_types_from_leaves(plan, &self.leaves);
            }
            let new_fields: Fields = self.fields.iter().map(|p| Arc::clone(p.field())).collect();
            self.arrow_schema = Arc::new(ArrowSchema::new_with_metadata(
                new_fields,
                self.arrow_schema.metadata().clone(),
            ));
        }
        Ok(())
    }

    /// Resolves the Arrow schema and read plan from `parquet_schema` alone (ignoring any
    /// embedded `"ARROW:schema"` metadata).
    ///
    /// # Errors
    ///
    /// Returns an error if `parquet_schema` contains an unsupported type.
    pub fn from_parquet_schema(
        parquet_schema: &ParquetSchema,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        Self::from_parts(parquet_schema, None, options)
    }

    fn from_parts(
        parquet_schema: &ParquetSchema,
        embedded: Option<ArrowSchema>,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        let tree = ParquetTree::new(parquet_schema);
        let compiler = PlanCompiler::new(&tree, options);
        let (schema, fields, leaves) = compiler.compile(embedded)?;
        Ok(Self::finalize(Arc::new(schema), fields, leaves))
    }

    fn finalize(arrow_schema: SchemaRef, fields: Vec<FieldPlan>, leaves: Vec<LeafPlan>) -> Self {
        let mut leaf_columns: Vec<u32> = leaves.iter().map(|l| l.column_index).collect();
        leaf_columns.sort_unstable();
        leaf_columns.dedup();
        let ancestor_count = leaves
            .iter()
            .flat_map(|l| l.ancestors.iter().map(|a| a.ancestor_id + 1))
            .max()
            .unwrap_or(0);
        Self {
            arrow_schema,
            fields,
            leaves,
            leaf_columns,
            ancestor_count,
        }
    }

    /// The resolved Apache Arrow [`SchemaRef`].
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        &self.arrow_schema
    }

    /// Sorted, deduplicated Parquet leaf column indices required to materialize this plan.
    ///
    /// Pass directly to [`parkay::metadata::Columns::Indices`] for O(projected) metadata
    /// extraction on wide tables.
    #[must_use]
    pub fn leaf_columns(&self) -> &[u32] {
        &self.leaf_columns
    }

    /// Returns a projected copy of this plan reading only the columns selected by
    /// `projection`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidProjection`] if any index or field name is out of
    /// bounds, missing, or duplicated.
    pub fn project(&self, projection: &Projection) -> Result<Self, ArrowError> {
        match projection {
            Projection::All => Ok(self.clone()),
            Projection::Columns(indices) => self.project_top_level(indices),
            Projection::Names(names) => {
                let mut indices = Vec::with_capacity(names.len());
                for name in names {
                    let Some(idx) = self
                        .arrow_schema
                        .fields()
                        .iter()
                        .position(|f| f.name() == name)
                    else {
                        return Err(ArrowError::InvalidProjection {
                            reason: format!("field `{name}` not found in Arrow schema"),
                        });
                    };
                    indices.push(idx);
                }
                self.project_top_level(&indices)
            }
            Projection::Leaves(leaf_indices) => self.project_leaves(leaf_indices),
        }
    }

    fn project_top_level(&self, indices: &[usize]) -> Result<Self, ArrowError> {
        let mut seen = HashSet::with_capacity(indices.len());
        let mut selected_plans = Vec::with_capacity(indices.len());
        for &idx in indices {
            let Some(plan) = self.fields.get(idx) else {
                return Err(ArrowError::InvalidProjection {
                    reason: format!(
                        "column index {idx} out of range for schema with {} fields",
                        self.fields.len()
                    ),
                });
            };
            if !seen.insert(idx) {
                return Err(ArrowError::InvalidProjection {
                    reason: format!("duplicate column index {idx} in projection"),
                });
            }
            selected_plans.push(plan.clone());
        }
        Ok(self.rebuild_projected(selected_plans))
    }

    fn project_leaves(&self, leaf_indices: &[usize]) -> Result<Self, ArrowError> {
        let mut keep_cols = HashSet::with_capacity(leaf_indices.len());
        for &col in leaf_indices {
            let Ok(col_u32) = u32::try_from(col) else {
                return Err(ArrowError::InvalidProjection {
                    reason: format!("leaf index {col} exceeds u32::MAX"),
                });
            };
            if self.leaf_columns.binary_search(&col_u32).is_err() {
                return Err(ArrowError::InvalidProjection {
                    reason: format!("Parquet leaf column index {col} is not in this schema plan"),
                });
            }
            keep_cols.insert(col_u32);
        }
        let mut selected = Vec::new();
        for plan in &self.fields {
            if let Some(pruned) = prune_plan_by_leaves(plan, &self.leaves, &keep_cols) {
                selected.push(pruned);
            }
        }
        Ok(self.rebuild_projected(selected))
    }

    /// Re-indexes leaves densely (`0..projected_leaves`) and re-assigns every ancestor's
    /// driver leaf so projecting out the first child of a struct/map cleanly shifts
    /// ancestor ownership to the first surviving leaf.
    fn rebuild_projected(&self, mut plans: Vec<FieldPlan>) -> Self {
        let mut ctx = RemapContext {
            old_leaves: &self.leaves,
            new_leaves: Vec::new(),
            next_ancestor_id: 0,
        };
        for plan in &mut plans {
            ctx.remap_plan(plan);
        }
        let new_fields: Fields = plans.iter().map(|p| Arc::clone(p.field())).collect();
        let new_schema = Arc::new(ArrowSchema::new_with_metadata(
            new_fields,
            self.arrow_schema.metadata().clone(),
        ));
        Self::finalize(new_schema, plans, ctx.new_leaves)
    }

    pub(crate) fn fields(&self) -> &[FieldPlan] {
        &self.fields
    }

    pub(crate) fn leaves(&self) -> &[LeafPlan] {
        &self.leaves
    }

    #[expect(dead_code, reason = "consumed by nested assembly in Increment 3.5")]
    pub(crate) const fn ancestor_count(&self) -> usize {
        self.ancestor_count
    }
}

fn with_data_type(field: &Field, data_type: DataType) -> FieldRef {
    Arc::new(
        Field::new(field.name(), data_type, field.is_nullable())
            .with_metadata(field.metadata().clone()),
    )
}

fn sync_field_types_from_leaves(plan: &mut FieldPlan, leaves: &[LeafPlan]) {
    match plan {
        FieldPlan::Leaf { field, leaf_id } => {
            let dt = &leaves[*leaf_id].data_type;
            if field.data_type() != dt {
                *field = with_data_type(field, dt.clone());
            }
        }
        FieldPlan::Null { .. } => {}
        FieldPlan::Struct {
            field, children, ..
        } => {
            for child in children.iter_mut() {
                sync_field_types_from_leaves(child, leaves);
            }
            let sub: Fields = children.iter().map(|c| Arc::clone(c.field())).collect();
            *field = with_data_type(field, DataType::Struct(sub));
        }
        FieldPlan::List {
            field,
            item,
            large,
            view,
            ..
        } => {
            sync_field_types_from_leaves(item, leaves);
            let dt = match (*large, *view) {
                (false, false) => DataType::List(Arc::clone(item.field())),
                (true, false) => DataType::LargeList(Arc::clone(item.field())),
                (false, true) => DataType::ListView(Arc::clone(item.field())),
                (true, true) => DataType::LargeListView(Arc::clone(item.field())),
            };
            *field = with_data_type(field, dt);
        }
        FieldPlan::FixedSizeList {
            field, item, size, ..
        } => {
            sync_field_types_from_leaves(item, leaves);
            let dt = DataType::FixedSizeList(Arc::clone(item.field()), *size);
            *field = with_data_type(field, dt);
        }
        FieldPlan::Map {
            field,
            entries_field,
            key,
            value,
            ordered,
            ..
        } => {
            sync_field_types_from_leaves(key, leaves);
            sync_field_types_from_leaves(value, leaves);
            let entry_sub = Fields::from(vec![Arc::clone(key.field()), Arc::clone(value.field())]);
            *entries_field = with_data_type(entries_field, DataType::Struct(entry_sub));
            *field = with_data_type(field, DataType::Map(Arc::clone(entries_field), *ordered));
        }
    }
}

fn prune_plan_by_leaves(
    plan: &FieldPlan,
    old_leaves: &[LeafPlan],
    keep_cols: &HashSet<u32>,
) -> Option<FieldPlan> {
    match plan {
        FieldPlan::Leaf { field, leaf_id } => keep_cols
            .contains(&old_leaves[*leaf_id].column_index)
            .then(|| FieldPlan::Leaf {
                field: Arc::clone(field),
                leaf_id: *leaf_id,
            }),
        FieldPlan::Null { field, leaf_id } => leaf_id
            .filter(|id| keep_cols.contains(&old_leaves[*id].column_index))
            .map(|id| FieldPlan::Null {
                field: Arc::clone(field),
                leaf_id: Some(id),
            }),
        FieldPlan::Struct {
            field,
            children,
            validity_ancestor,
            parquet_node,
        } => {
            let kept: Vec<FieldPlan> = children
                .iter()
                .filter_map(|c| prune_plan_by_leaves(c, old_leaves, keep_cols))
                .collect();
            if kept.is_empty() {
                return None;
            }
            let sub: Fields = kept.iter().map(|c| Arc::clone(c.field())).collect();
            Some(FieldPlan::Struct {
                field: with_data_type(field, DataType::Struct(sub)),
                children: kept,
                validity_ancestor: *validity_ancestor,
                parquet_node: *parquet_node,
            })
        }
        FieldPlan::List {
            field,
            item,
            offsets_ancestor,
            validity_ancestor,
            large,
            view,
            repeated_node,
            outer_node,
        } => {
            let kept = prune_plan_by_leaves(item, old_leaves, keep_cols)?;
            let dt = match (*large, *view) {
                (false, false) => DataType::List(Arc::clone(kept.field())),
                (true, false) => DataType::LargeList(Arc::clone(kept.field())),
                (false, true) => DataType::ListView(Arc::clone(kept.field())),
                (true, true) => DataType::LargeListView(Arc::clone(kept.field())),
            };
            Some(FieldPlan::List {
                field: with_data_type(field, dt),
                item: Box::new(kept),
                offsets_ancestor: *offsets_ancestor,
                validity_ancestor: *validity_ancestor,
                large: *large,
                view: *view,
                repeated_node: *repeated_node,
                outer_node: *outer_node,
            })
        }
        FieldPlan::FixedSizeList {
            field,
            item,
            size,
            offsets_ancestor,
            validity_ancestor,
            repeated_node,
            outer_node,
        } => {
            let kept = prune_plan_by_leaves(item, old_leaves, keep_cols)?;
            let dt = DataType::FixedSizeList(Arc::clone(kept.field()), *size);
            Some(FieldPlan::FixedSizeList {
                field: with_data_type(field, dt),
                item: Box::new(kept),
                size: *size,
                offsets_ancestor: *offsets_ancestor,
                validity_ancestor: *validity_ancestor,
                repeated_node: *repeated_node,
                outer_node: *outer_node,
            })
        }
        FieldPlan::Map { key, value, .. } => {
            let has_key = prune_plan_by_leaves(key, old_leaves, keep_cols).is_some();
            let has_val = prune_plan_by_leaves(value, old_leaves, keep_cols).is_some();
            (has_key || has_val).then(|| plan.clone())
        }
    }
}

struct RemapContext<'a> {
    old_leaves: &'a [LeafPlan],
    new_leaves: Vec<LeafPlan>,
    next_ancestor_id: usize,
}

impl RemapContext<'_> {
    fn attach_ancestor(
        &mut self,
        subtrees: &[&FieldPlan],
        node_index: u32,
        kind: AncestorPlanKind,
    ) -> Option<usize> {
        let id = self.next_ancestor_id;
        self.next_ancestor_id += 1;
        let anc = AncestorPlan {
            ancestor_id: id,
            node_index,
            kind,
        };
        for &sub in subtrees {
            if attach_ancestor_to_first_leaf(&mut self.new_leaves, std::slice::from_ref(sub), anc) {
                return Some(id);
            }
        }
        None
    }

    fn attach_repeated(
        &mut self,
        subtrees: &[&FieldPlan],
        repeated_node: u32,
        outer_node: u32,
        offsets_kind: AncestorPlanKind,
        offsets_ancestor: &mut usize,
        validity_ancestor: &mut Option<usize>,
    ) {
        if let Some(id) = self.attach_ancestor(subtrees, repeated_node, offsets_kind) {
            *offsets_ancestor = id;
        }
        if validity_ancestor.is_some() {
            *validity_ancestor =
                self.attach_ancestor(subtrees, outer_node, AncestorPlanKind::Validity);
        }
    }

    fn remap_leaf(&mut self, leaf_id: &mut usize) {
        let mut leaf = self.old_leaves[*leaf_id].clone();
        leaf.leaf_id = self.new_leaves.len();
        leaf.ancestors.clear();
        *leaf_id = leaf.leaf_id;
        self.new_leaves.push(leaf);
    }

    fn remap_plan(&mut self, plan: &mut FieldPlan) {
        match plan {
            FieldPlan::Leaf { leaf_id, .. } => self.remap_leaf(leaf_id),
            FieldPlan::Null { leaf_id, .. } => {
                if let Some(id) = leaf_id {
                    self.remap_leaf(id);
                }
            }
            FieldPlan::Struct {
                children,
                validity_ancestor,
                parquet_node,
                ..
            } => {
                for child in children.iter_mut() {
                    self.remap_plan(child);
                }
                if validity_ancestor.is_some()
                    && let Some(node_index) = *parquet_node
                {
                    let refs: Vec<&FieldPlan> = children.iter().collect();
                    *validity_ancestor =
                        self.attach_ancestor(&refs, node_index, AncestorPlanKind::Validity);
                }
            }
            FieldPlan::List {
                item,
                offsets_ancestor,
                validity_ancestor,
                large,
                repeated_node,
                outer_node,
                ..
            } => {
                self.remap_plan(item);
                let kind = if *large {
                    AncestorPlanKind::Offsets64
                } else {
                    AncestorPlanKind::Offsets32
                };
                self.attach_repeated(
                    &[item.as_ref()],
                    *repeated_node,
                    *outer_node,
                    kind,
                    offsets_ancestor,
                    validity_ancestor,
                );
            }
            FieldPlan::FixedSizeList {
                item,
                offsets_ancestor,
                validity_ancestor,
                repeated_node,
                outer_node,
                ..
            } => {
                self.remap_plan(item);
                self.attach_repeated(
                    &[item.as_ref()],
                    *repeated_node,
                    *outer_node,
                    AncestorPlanKind::Offsets32,
                    offsets_ancestor,
                    validity_ancestor,
                );
            }
            FieldPlan::Map {
                key,
                value,
                offsets_ancestor,
                validity_ancestor,
                entries_node,
                outer_node,
                ..
            } => {
                self.remap_plan(key);
                self.remap_plan(value);
                self.attach_repeated(
                    &[key.as_ref(), value.as_ref()],
                    *entries_node,
                    *outer_node,
                    AncestorPlanKind::Offsets32,
                    offsets_ancestor,
                    validity_ancestor,
                );
            }
        }
    }
}
