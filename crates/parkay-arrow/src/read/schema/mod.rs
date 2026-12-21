//! Arrow schema resolution, embedded `"ARROW:schema"` IPC decoding, projection, and
//! compiled read planning.

mod merge;
mod parquet;

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

/// Maximum nesting depth permitted during Arrow/Parquet schema tree walks (matching
/// Parquet's `u8` level encoding ceiling).
pub(super) const SCHEMA_DEPTH_MAX: u16 = u8::MAX as u16 + 1;

use arrow_schema::{DataType, Field, FieldRef, Fields, Schema as ArrowSchema, SchemaRef, TimeUnit};
use parkay::read::column::{BinaryLayout, Chunk, ReadOptions};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, Request};
use parkay::schema::Schema as ParquetSchema;

use self::merge::PlanCompiler;
use self::parquet::ParquetTree;
use crate::ArrowError;
use crate::schema::ipc::{ARROW_SCHEMA_KEY, decode_arrow_schema_base64};

fn decode_arrow_schema(metadata: &Metadata) -> Result<Option<ArrowSchema>, ArrowError> {
    let mut encoded: Option<&str> = None;
    for kv in metadata.key_value_metadata() {
        let kv = kv?;
        if kv.key() == ARROW_SCHEMA_KEY {
            encoded = kv.value();
            break;
        }
    }
    let Some(encoded) = encoded else {
        return Ok(None);
    };
    decode_arrow_schema_base64(encoded)
}

/// Controls whether dictionary-encoded Parquet columns are preserved as Arrow
/// [`DataType::Dictionary`] arrays or materialized.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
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

/// Configuration governing Parquet-to-Arrow schema resolution.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent public schema resolution flags"
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowSchemaOptions {
    use_arrow_schema: bool,
    binary_layout: BinaryLayout,
    binary_as_string: bool,
    force_view_types: bool,
    dictionary_policy: DictionaryPolicy,
    int96_time_unit: TimeUnit,
    int96_timezone: Option<Arc<str>>,
    preserve_narrow_decimals: bool,
    schema: Option<SchemaRef>,
}

impl ArrowSchemaOptions {
    /// Default options:
    /// - Uses embedded `"ARROW:schema"` when present.
    /// - Maps Parquet `BYTE_ARRAY` without `"ARROW:schema"` to 32-bit `Utf8`/`Binary`.
    /// - `binary_as_string`: `false` (unannotated `BYTE_ARRAY` maps to binary).
    /// - `DictionaryPolicy::FollowSchema`.
    /// - `INT96` timestamps map to `Timestamp(Nanosecond, None)`.
    /// - `INT32`/`INT64` decimals without `"ARROW:schema"` map to `Decimal128` (matching `arrow-rs`).
    /// - `schema`: `None` (no caller-supplied schema override).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            use_arrow_schema: true,
            binary_layout: BinaryLayout::Offsets32,
            binary_as_string: false,
            force_view_types: false,
            dictionary_policy: DictionaryPolicy::FollowSchema,
            int96_time_unit: TimeUnit::Nanosecond,
            int96_timezone: None,
            preserve_narrow_decimals: false,
            schema: None,
        }
    }

    /// Sets whether embedded `"ARROW:schema"` metadata is decoded when present (default: `true`).
    ///
    /// Setting this to `false` mirrors `arrow-rs`'s `with_skip_arrow_metadata(true)`.
    #[must_use]
    pub fn with_use_arrow_schema(mut self, use_arrow_schema: bool) -> Self {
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
    pub fn with_binary_layout(mut self, binary_layout: BinaryLayout) -> Self {
        self.binary_layout = binary_layout;
        self
    }

    /// The default [`BinaryLayout`] for `BYTE_ARRAY` columns without `"ARROW:schema"`.
    #[must_use]
    pub const fn binary_layout(&self) -> BinaryLayout {
        self.binary_layout
    }

    /// When `true`, maps unannotated Parquet `BYTE_ARRAY` columns (no logical/converted
    /// type) to UTF-8 string types (`Utf8`/`LargeUtf8`/`Utf8View` per [`Self::binary_layout`])
    /// instead of binary types when `"ARROW:schema"` is absent.
    #[must_use]
    pub fn with_binary_as_string(mut self, binary_as_string: bool) -> Self {
        self.binary_as_string = binary_as_string;
        self
    }

    /// Whether unannotated `BYTE_ARRAY` columns map to UTF-8 string types when
    /// `"ARROW:schema"` is absent.
    #[must_use]
    pub const fn binary_as_string(&self) -> bool {
        self.binary_as_string
    }

    /// When `true`, rewrites `Utf8`/`LargeUtf8` to `Utf8View` and `Binary`/`LargeBinary` to
    /// `BinaryView` even when embedded `"ARROW:schema"` metadata is present (mirroring
    /// `DataFusion`'s `schema_force_view_types`).
    #[must_use]
    pub fn with_force_view_types(mut self, force: bool) -> Self {
        self.force_view_types = force;
        self
    }

    /// Whether string/binary types are forced to `Utf8View`/`BinaryView` even with
    /// embedded `"ARROW:schema"` metadata.
    #[must_use]
    pub const fn force_view_types(&self) -> bool {
        self.force_view_types
    }

    /// Sets the [`DictionaryPolicy`].
    #[must_use]
    pub fn with_dictionary_policy(mut self, policy: DictionaryPolicy) -> Self {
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
    pub fn with_int96_time_unit(mut self, unit: TimeUnit) -> Self {
        self.int96_time_unit = unit;
        self
    }

    /// The Arrow [`TimeUnit`] used for `INT96` timestamps.
    #[must_use]
    pub const fn int96_time_unit(&self) -> TimeUnit {
        self.int96_time_unit
    }

    /// Sets an optional timezone (e.g. `Some(Arc::from("UTC"))`) attached to legacy Parquet
    /// `INT96` timestamps when `"ARROW:schema"` does not specify one.
    #[must_use]
    pub fn with_int96_timezone(mut self, timezone: Option<Arc<str>>) -> Self {
        self.int96_timezone = timezone;
        self
    }

    /// The optional timezone attached to `INT96` timestamps.
    #[must_use]
    pub fn int96_timezone(&self) -> Option<&str> {
        self.int96_timezone.as_deref()
    }

    pub(crate) fn int96_timezone_arc(&self) -> Option<Arc<str>> {
        self.int96_timezone.clone()
    }

    /// When `true`, Parquet `INT32` / `INT64` decimals without `"ARROW:schema"` map
    /// zero-copy to `Decimal32` / `Decimal64` instead of widening to `Decimal128`.
    #[must_use]
    pub fn with_preserve_narrow_decimals(mut self, preserve: bool) -> Self {
        self.preserve_narrow_decimals = preserve;
        self
    }

    /// Whether `INT32`/`INT64` decimals without `"ARROW:schema"` map to `Decimal32`/`Decimal64`.
    #[must_use]
    pub const fn preserve_narrow_decimals(&self) -> bool {
        self.preserve_narrow_decimals
    }

    /// Supplies an explicit target Arrow [`SchemaRef`], bypassing embedded `"ARROW:schema"`
    /// metadata decoding and reconciling the supplied fields directly against the Parquet
    /// schema (matching by `"PARQUET:field_id"` first, then by name).
    #[must_use]
    pub fn with_schema(mut self, schema: SchemaRef) -> Self {
        self.schema = Some(schema);
        self
    }

    /// Returns the caller-supplied target Arrow [`SchemaRef`], if any.
    #[must_use]
    pub const fn schema(&self) -> Option<&SchemaRef> {
        self.schema.as_ref()
    }
}

impl Default for ArrowSchemaOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Which columns to project from an [`ArrowSchemaPlan`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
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
    Leaves(Vec<u32>),
}

impl Projection {
    /// Projects top-level Arrow fields by zero-based index (preserving order).
    #[must_use]
    pub fn columns(indices: impl IntoIterator<Item = usize>) -> Self {
        Self::Columns(indices.into_iter().collect())
    }

    /// Projects top-level Arrow fields by name (preserving order).
    #[must_use]
    pub fn names(names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::Names(names.into_iter().map(Into::into).collect())
    }

    /// Projects by Parquet leaf column index (`0..schema.column_count()`), pruning any
    /// top-level or nested struct fields whose leaves are all excluded.
    #[must_use]
    pub fn leaves(leaf_indices: impl IntoIterator<Item = u32>) -> Self {
        Self::Leaves(leaf_indices.into_iter().collect())
    }
}

/// Which kind of [`parkay::read::column::AncestorOutput`] a driver leaf populates.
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

/// List container kind, replacing interchangeable `(large, view)` booleans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ListKind {
    List,
    LargeList,
    ListView,
    LargeListView,
}

impl ListKind {
    pub(crate) fn data_type(self, item: FieldRef) -> DataType {
        match self {
            Self::List => DataType::List(item),
            Self::LargeList => DataType::LargeList(item),
            Self::ListView => DataType::ListView(item),
            Self::LargeListView => DataType::LargeListView(item),
        }
    }

    pub(crate) const fn offsets_kind(self) -> AncestorPlanKind {
        match self {
            Self::List | Self::ListView => AncestorPlanKind::Offsets32,
            Self::LargeList | Self::LargeListView => AncestorPlanKind::Offsets64,
        }
    }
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
    /// Sign-extend `i32` decimal -> `i256` (`Decimal256`).
    Int32ToDecimal256,
    /// Sign-extend `i64` decimal -> `i256` (`Decimal256`).
    Int64ToDecimal256,
    /// Sign-extend `i128` decimal (from `FLBA` / `BYTE_ARRAY`) -> `i256` (`Decimal256`).
    Decimal128ToDecimal256,
    /// Narrow `i128` decimal (from `FLBA`) -> `i32` (`Decimal32`).
    Decimal128ToDecimal32,
    /// Narrow `i128` decimal (from `FLBA`) -> `i64` (`Decimal64`).
    Decimal128ToDecimal64,
    /// Divide `i32` time value in-place by divisor (`1_000`).
    ScaleInt32Div(i32),
    /// Divide `i64` timestamp/time value in-place by divisor (`1_000`, `1_000_000`, `1_000_000_000`).
    ScaleInt64Div(i64),
    /// Multiply `i64` timestamp/time value in-place by factor (`1_000`, `1_000_000`).
    ScaleInt64Mul(i64),
    /// Parquet 12-byte `INTERVAL` -> Arrow `IntervalYearMonth` (`i32` months).
    IntervalFlba12ToYearMonth,
    /// Parquet 12-byte `INTERVAL` -> Arrow `IntervalDayTime` (`(i32 days, i32 millis)`).
    IntervalFlba12ToDayTime,
    /// Parquet 12-byte `INTERVAL` -> Arrow `IntervalMonthDayNano` (16 bytes).
    IntervalFlba12ToMonthDayNano,
    /// Parquet `UNKNOWN` / Arrow `Null`.
    NullOnly,
}

impl LeafConversion {
    /// Returns `true` when this conversion allocates a new Arrow output buffer rather than
    /// handing the decoded `parkay` buffer directly to Arrow, allowing the caller to reuse
    /// its decoded scratch buffer across batches.
    pub(crate) const fn allocates_output(self) -> bool {
        !matches!(
            self,
            Self::Identity
                | Self::NullOnly
                | Self::ScaleInt32Div(_)
                | Self::ScaleInt64Div(_)
                | Self::ScaleInt64Mul(_)
        )
    }
}

/// Execution plan for one projected Parquet leaf column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LeafPlan {
    pub(crate) column_index: u32,
    pub(crate) data_type: DataType,
    pub(crate) nullable: bool,
    pub(crate) read_options: ReadOptions,
    pub(crate) conversion: LeafConversion,
    pub(crate) ancestors: Vec<AncestorPlan>,
}

impl LeafPlan {
    /// Returns the underlying value [`DataType`] (unwrapping `Dictionary(_, value)`).
    pub(crate) fn value_type(&self) -> &DataType {
        match &self.data_type {
            DataType::Dictionary(_, val) => val.as_ref(),
            other => other,
        }
    }
}

/// Validity ancestor binding state on a container [`FieldPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValidityBinding {
    /// Required container (no validity bitmap needed).
    Required,
    /// Optional container awaiting [`wire_ancestors`] assignment.
    Pending,
    /// Optional container wired to `ancestor_id`.
    Bound(usize),
}

impl ValidityBinding {
    pub(crate) const fn is_optional(self) -> bool {
        !matches!(self, Self::Required)
    }

    pub(crate) const fn bound_id(self) -> Option<usize> {
        match self {
            Self::Required => None,
            Self::Pending => {
                debug_assert!(
                    false,
                    "ValidityBinding::Pending must be wired before assembly"
                );
                None
            }
            Self::Bound(id) => Some(id),
        }
    }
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
        validity_ancestor: ValidityBinding,
        parquet_node: Option<u32>,
    },
    List {
        field: FieldRef,
        item: Box<Self>,
        offsets_ancestor: usize,
        validity_ancestor: ValidityBinding,
        kind: ListKind,
        repeated_node: u32,
        outer_node: u32,
    },
    FixedSizeList {
        field: FieldRef,
        item: Box<Self>,
        size: i32,
        offsets_ancestor: usize,
        validity_ancestor: ValidityBinding,
        repeated_node: u32,
        outer_node: u32,
    },
    Map {
        field: FieldRef,
        entries_field: FieldRef,
        key: Box<Self>,
        value: Box<Self>,
        offsets_ancestor: usize,
        validity_ancestor: ValidityBinding,
        ordered: bool,
        entries_node: u32,
        outer_node: u32,
    },
    /// Virtual non-null `Int64` column carrying each surviving row's 0-based file-wide
    /// row index (`0..file_rows`), synthesized during batch assembly with zero Parquet I/O.
    FileRowIndex {
        field: FieldRef,
    },
    /// Virtual non-null `Int32` column carrying each surviving row's 0-based Parquet row
    /// group index (`0..row_group_count`), synthesized during batch assembly with zero I/O.
    RowGroupIndex {
        field: FieldRef,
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
            | Self::Map { field, .. }
            | Self::FileRowIndex { field }
            | Self::RowGroupIndex { field } => field,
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
    pending_dictionary_preserve: bool,
}

/// Shared lazy `DictionaryPolicy::Preserve` wrapper around [`ArrowSchemaPlan`].
///
/// Caches `Some(resolved)` only when dictionary inspection succeeds, so callers invoking
/// `arrow_schema()` / `plan()` before `build()` share the resolved plan without ever
/// masking a resolution error during [`Self::into_resolved`].
#[derive(Debug, Clone)]
pub(crate) struct LazySchemaPlan {
    base: Arc<ArrowSchemaPlan>,
    resolved: Arc<OnceLock<Option<Arc<ArrowSchemaPlan>>>>,
}

impl LazySchemaPlan {
    pub(crate) fn new(base: Arc<ArrowSchemaPlan>) -> Self {
        Self {
            base,
            resolved: Arc::new(OnceLock::new()),
        }
    }

    pub(crate) const fn base(&self) -> &Arc<ArrowSchemaPlan> {
        &self.base
    }

    pub(crate) fn resolve(
        &self,
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
    ) -> &ArrowSchemaPlan {
        if !self.base.has_pending_dictionary_preserve() {
            return &self.base;
        }
        self.resolved
            .get_or_init(|| {
                let mut resolved = (*self.base).clone();
                resolved
                    .resolve_dictionary_preservation(metadata, parquet_schema)
                    .ok()
                    .map(|()| Arc::new(resolved))
            })
            .as_deref()
            .unwrap_or(&self.base)
    }

    pub(crate) fn into_resolved(
        self,
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
    ) -> Result<Arc<ArrowSchemaPlan>, ArrowError> {
        if !self.base.has_pending_dictionary_preserve() {
            return Ok(self.base);
        }
        if let Some(Some(resolved)) = self.resolved.get() {
            return Ok(Arc::clone(resolved));
        }
        let mut resolved = (*self.base).clone();
        resolved.resolve_dictionary_preservation(metadata, parquet_schema)?;
        Ok(Arc::new(resolved))
    }

    pub(crate) fn project(
        &self,
        projection: &Projection,
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
    ) -> Result<Self, ArrowError> {
        // Reuse an already-resolved plan when present so projecting after inspecting
        // `arrow_schema()` avoids re-scanning `encoding_stats`; otherwise project the
        // unresolved base first so dictionary inspection is O(projected).
        if let Some(Some(resolved)) = self.resolved.get() {
            return Ok(Self::new(Arc::new(resolved.project(projection)?)));
        }
        let mut projected = self.base.project(projection)?;
        projected.resolve_dictionary_preservation(metadata, parquet_schema)?;
        Ok(Self::new(Arc::new(projected)))
    }

    pub(crate) fn map_virtual_column(
        &self,
        f: impl FnOnce(&ArrowSchemaPlan) -> Result<ArrowSchemaPlan, ArrowError>,
    ) -> Result<Self, ArrowError> {
        let source = self
            .resolved
            .get()
            .and_then(Option::as_ref)
            .unwrap_or(&self.base);
        Ok(Self::new(Arc::new(f(source)?)))
    }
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
        let mut plan = Self::try_new_deferred(metadata, parquet_schema, options)?;
        plan.resolve_dictionary_preservation(metadata, parquet_schema)?;
        Ok(plan)
    }

    /// Compiles the Arrow schema and read plan without eagerly scanning per-row-group
    /// column encodings for [`DictionaryPolicy::Preserve`].
    ///
    /// Callers must call [`Self::resolve_dictionary_preservation`] (typically after
    /// [`Self::project`]) before relying on dictionary-promoted [`DataType::Dictionary`]
    /// types, so wide tables inspect only projected columns (`O(projected)`).
    pub(crate) fn try_new_deferred(
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        let (embedded, supplied) = if let Some(schema) = options.schema() {
            (Some(schema.as_ref().clone()), true)
        } else if options.use_arrow_schema() {
            (decode_arrow_schema(metadata)?, false)
        } else {
            (None, false)
        };
        let pending_dictionary_preserve = options.dictionary_policy() == DictionaryPolicy::Preserve
            && metadata.row_group_count() > 0;
        Self::from_parts(
            parquet_schema,
            embedded,
            supplied,
            options,
            pending_dictionary_preserve,
        )
    }

    /// Resolves the Arrow schema and read plan from `parquet_schema` alone (ignoring any
    /// embedded `"ARROW:schema"` metadata).
    ///
    /// Without file metadata, `DictionaryPolicy::Preserve` has no per-row-group encoding
    /// statistics to inspect, so columns decode materialized unless explicitly typed.
    ///
    /// # Errors
    ///
    /// Returns an error if `parquet_schema` contains an unsupported type.
    pub fn from_parquet_schema(
        parquet_schema: &ParquetSchema,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        let (embedded, supplied) = match options.schema() {
            Some(schema) => (Some(schema.as_ref().clone()), true),
            None => (None, false),
        };
        Self::from_parts(parquet_schema, embedded, supplied, options, false)
    }

    fn from_parts(
        parquet_schema: &ParquetSchema,
        embedded: Option<ArrowSchema>,
        supplied: bool,
        options: ArrowSchemaOptions,
        pending_dictionary_preserve: bool,
    ) -> Result<Self, ArrowError> {
        let (embedded, effective_options) = if !supplied && options.force_view_types {
            (
                embedded.as_ref().map(force_view_types_in_schema),
                options.with_binary_layout(BinaryLayout::View),
            )
        } else {
            (embedded, options)
        };
        let tree = ParquetTree::new(parquet_schema);
        let compiler = PlanCompiler::new(&tree, &effective_options);
        let (schema, fields, leaves) = compiler.compile(embedded)?;
        Self::finalize(
            Arc::new(schema),
            fields,
            leaves,
            pending_dictionary_preserve,
        )
    }

    fn finalize(
        arrow_schema: SchemaRef,
        mut fields: Vec<FieldPlan>,
        mut leaves: Vec<LeafPlan>,
        pending_dictionary_preserve: bool,
    ) -> Result<Self, ArrowError> {
        let ancestor_count = wire_ancestors(&mut fields, &mut leaves)?;
        let mut leaf_columns: Vec<u32> = leaves.iter().map(|l| l.column_index).collect();
        leaf_columns.sort_unstable();
        leaf_columns.dedup();
        Ok(Self {
            arrow_schema,
            fields,
            leaves,
            leaf_columns,
            ancestor_count,
            pending_dictionary_preserve,
        })
    }

    /// Returns `true` if [`DictionaryPolicy::Preserve`] encoding inspection has not yet
    /// been resolved for this plan's leaves.
    pub(crate) const fn has_pending_dictionary_preserve(&self) -> bool {
        self.pending_dictionary_preserve
    }

    /// Resolves deferred [`DictionaryPolicy::Preserve`] promotion for only the leaves
    /// present in this plan (`O(projected)` on projected plans).
    pub(crate) fn resolve_dictionary_preservation(
        &mut self,
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
    ) -> Result<(), ArrowError> {
        if !self.pending_dictionary_preserve {
            return Ok(());
        }
        let candidate_cols: Vec<u32> = self
            .leaves
            .iter()
            .filter(|leaf| {
                !matches!(
                    leaf.data_type,
                    DataType::Dictionary(_, _) | DataType::Boolean | DataType::Null
                )
            })
            .map(|leaf| leaf.column_index)
            .collect();
        let dict_cols =
            detect_dictionary_columns_for_leaves(metadata, parquet_schema, &candidate_cols)?;
        if !dict_cols.is_empty() {
            let mut promoted = vec![false; self.leaves.len()];
            let mut any_promoted = false;
            for (leaf_id, leaf) in self.leaves.iter_mut().enumerate() {
                if !matches!(
                    leaf.data_type,
                    DataType::Dictionary(_, _) | DataType::Boolean | DataType::Null
                ) && dict_cols.contains(&leaf.column_index)
                {
                    let inner = leaf.data_type.clone();
                    leaf.data_type =
                        DataType::Dictionary(Box::new(DataType::Int32), Box::new(inner));
                    promoted[leaf_id] = true;
                    any_promoted = true;
                }
            }
            if any_promoted {
                for field_plan in &mut self.fields {
                    promote_field_plan_dictionaries(field_plan, &self.leaves, &promoted);
                }
                let new_fields: Fields =
                    self.fields.iter().map(|p| Arc::clone(p.field())).collect();
                self.arrow_schema = Arc::new(ArrowSchema::new_with_metadata(
                    new_fields,
                    self.arrow_schema.metadata().clone(),
                ));
            }
        }
        self.pending_dictionary_preserve = false;
        Ok(())
    }

    /// The resolved Apache Arrow [`SchemaRef`].
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        &self.arrow_schema
    }

    /// Sorted, deduplicated Parquet leaf column indices required to materialize this plan.
    ///
    /// Pass directly to [`parkay::read::metadata::Columns::Indices`] for O(projected) metadata
    /// extraction on wide tables.
    #[must_use]
    pub fn leaf_columns(&self) -> &[u32] {
        &self.leaf_columns
    }

    /// Returns the Parquet leaf column index for a top-level scalar Arrow field named
    /// `arrow_field_name`, resolved through this plan's compiled field mapping (including
    /// `PARQUET:field_id` matching from embedded `"ARROW:schema"` metadata).
    ///
    /// Returns `None` if no top-level field matches `arrow_field_name`, or if the field is
    /// nested or `DataType::Null`.
    #[must_use]
    pub fn flat_leaf_column(&self, arrow_field_name: &str) -> Option<u32> {
        self.fields.iter().find_map(|plan| match plan {
            FieldPlan::Leaf { field, leaf_id } if field.name() == arrow_field_name => {
                Some(self.leaves[*leaf_id].column_index)
            }
            FieldPlan::Leaf { .. }
            | FieldPlan::Null { .. }
            | FieldPlan::Struct { .. }
            | FieldPlan::List { .. }
            | FieldPlan::FixedSizeList { .. }
            | FieldPlan::Map { .. }
            | FieldPlan::FileRowIndex { .. }
            | FieldPlan::RowGroupIndex { .. } => None,
        })
    }

    /// Returns the underlying value [`DataType`] (unwrapping any `Dictionary(_, V)`) for a
    /// top-level scalar Arrow field named `arrow_field_name`.
    #[must_use]
    pub fn flat_leaf_value_type(&self, arrow_field_name: &str) -> Option<&DataType> {
        self.fields.iter().find_map(|plan| match plan {
            FieldPlan::Leaf { field, leaf_id } if field.name() == arrow_field_name => {
                Some(self.leaves[*leaf_id].value_type())
            }
            FieldPlan::Leaf { .. }
            | FieldPlan::Null { .. }
            | FieldPlan::Struct { .. }
            | FieldPlan::List { .. }
            | FieldPlan::FixedSizeList { .. }
            | FieldPlan::Map { .. }
            | FieldPlan::FileRowIndex { .. }
            | FieldPlan::RowGroupIndex { .. } => None,
        })
    }

    /// Returns `true` if this plan includes any virtual metadata columns
    /// (`file_row_index` or `row_group_index`).
    #[must_use]
    pub fn has_virtual_columns(&self) -> bool {
        self.fields.iter().any(|plan| {
            matches!(
                plan,
                FieldPlan::FileRowIndex { .. } | FieldPlan::RowGroupIndex { .. }
            )
        })
    }

    /// Returns all Parquet leaf column indices belonging to top-level Arrow field
    /// `field_index`, or `None` if `field_index` is out of bounds.
    ///
    /// Returns an empty `Vec` for zero-leaf fields such as `DataType::Null` without a
    /// backing Parquet leaf or virtual columns.
    #[must_use]
    pub fn field_leaf_columns(&self, field_index: usize) -> Option<Vec<u32>> {
        let plan = self.fields.get(field_index)?;
        let mut out = Vec::new();
        collect_field_plan_leaves(plan, &self.leaves, &mut out, 0);
        Some(out)
    }

    /// Resolves a nested struct field path (for example `["outer", "inner"]`) beneath
    /// top-level Arrow field `field_index` to its Parquet leaf column indices.
    ///
    /// Returns `None` if `field_index` is out of bounds or any path component does not
    /// resolve through a `Struct` field.
    #[must_use]
    pub fn field_path_leaf_columns(
        &self,
        field_index: usize,
        struct_path: &[&str],
    ) -> Option<Vec<u32>> {
        let mut current = self.fields.get(field_index)?;
        for &segment in struct_path {
            let FieldPlan::Struct { children, .. } = current else {
                return None;
            };
            current = children
                .iter()
                .find(|child| child.field().name() == segment)?;
        }
        let mut out = Vec::new();
        collect_field_plan_leaves(current, &self.leaves, &mut out, 0);
        Some(out)
    }

    /// Computes the subset of Parquet leaf column indices under top-level Arrow field
    /// `field_index` consumed when casting that field to a narrower nested `target_type`
    /// (for example `List<Struct<a, b, c>>` cast to `List<Struct<a>>`).
    ///
    /// Returns `Some(kept)` only when clipping is safe and strictly reduces the number of
    /// leaves read; returns `None` when every leaf is needed or the types cannot be clipped.
    #[must_use]
    pub fn field_clipped_leaf_columns(
        &self,
        field_index: usize,
        target_type: &DataType,
    ) -> Option<Vec<u32>> {
        let plan = self.fields.get(field_index)?;
        let mut full = Vec::new();
        collect_field_plan_leaves(plan, &self.leaves, &mut full, 0);
        if full.len() <= 1 {
            return None;
        }
        let mut kept = Vec::new();
        if !collect_clipped_plan_leaves(plan, target_type, &self.leaves, &mut kept, 0) {
            return None;
        }
        if kept.is_empty() || kept.len() >= full.len() {
            return None;
        }
        Some(kept)
    }

    /// Returns a copy of this plan with a virtual non-null `Int64` column appended that
    /// reports each surviving row's 0-based file-wide row index.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidProjection`] if `name` collides with an existing
    /// top-level field in this plan.
    pub fn with_row_index_column(&self, name: impl Into<String>) -> Result<Self, ArrowError> {
        let name = name.into();
        let field = Arc::new(Field::new(name, DataType::Int64, false));
        self.append_virtual_field(FieldPlan::FileRowIndex { field })
    }

    /// Returns a copy of this plan with a virtual non-null `Int32` column appended that
    /// reports each surviving row's 0-based Parquet row group index.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidProjection`] if `name` collides with an existing
    /// top-level field in this plan.
    pub fn with_row_group_index_column(&self, name: impl Into<String>) -> Result<Self, ArrowError> {
        let name = name.into();
        let field = Arc::new(Field::new(name, DataType::Int32, false));
        self.append_virtual_field(FieldPlan::RowGroupIndex { field })
    }

    fn append_virtual_field(&self, virtual_plan: FieldPlan) -> Result<Self, ArrowError> {
        let col_name = virtual_plan.field().name();
        if self.arrow_schema.index_of(col_name).is_ok() {
            return Err(ArrowError::InvalidProjection {
                reason: format!("virtual column `{col_name}` already exists in Arrow schema"),
            });
        }
        let mut fields = self.fields.clone();
        fields.push(virtual_plan);
        let new_fields: Fields = fields.iter().map(|p| Arc::clone(p.field())).collect();
        let new_schema = Arc::new(ArrowSchema::new_with_metadata(
            new_fields,
            self.arrow_schema.metadata().clone(),
        ));
        Ok(Self {
            arrow_schema: new_schema,
            fields,
            leaves: self.leaves.clone(),
            leaf_columns: self.leaf_columns.clone(),
            ancestor_count: self.ancestor_count,
            pending_dictionary_preserve: self.pending_dictionary_preserve,
        })
    }

    /// Returns the top-level Arrow field index matching `arrow_field_name`, if present.
    #[must_use]
    pub fn field_index(&self, arrow_field_name: &str) -> Option<usize> {
        self.arrow_schema.index_of(arrow_field_name).ok()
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
        self.rebuild_projected(selected_plans)
    }

    fn project_leaves(&self, leaf_indices: &[u32]) -> Result<Self, ArrowError> {
        let mut keep_cols = HashSet::with_capacity(leaf_indices.len());
        for &col in leaf_indices {
            if self.leaf_columns.binary_search(&col).is_err() {
                return Err(ArrowError::InvalidProjection {
                    reason: format!("Parquet leaf column index {col} is not in this schema plan"),
                });
            }
            keep_cols.insert(col);
        }
        let mut selected = Vec::new();
        for plan in &self.fields {
            if let Some(pruned) = prune_plan_by_leaves(plan, &self.leaves, &keep_cols) {
                selected.push(pruned);
            }
        }
        self.rebuild_projected(selected)
    }

    /// Re-indexes leaves densely (`0..projected_leaves`) and re-assigns every ancestor's
    /// driver leaf via [`wire_ancestors`] so projecting out the first child of a
    /// struct/map cleanly shifts ancestor ownership to the first surviving leaf.
    fn rebuild_projected(&self, mut plans: Vec<FieldPlan>) -> Result<Self, ArrowError> {
        let mut new_leaves = Vec::new();
        for plan in &mut plans {
            remap_leaf_ids(plan, &self.leaves, &mut new_leaves);
        }
        let new_fields: Fields = plans.iter().map(|p| Arc::clone(p.field())).collect();
        let new_schema = Arc::new(ArrowSchema::new_with_metadata(
            new_fields,
            self.arrow_schema.metadata().clone(),
        ));
        Self::finalize(
            new_schema,
            plans,
            new_leaves,
            self.pending_dictionary_preserve,
        )
    }

    pub(crate) fn fields(&self) -> &[FieldPlan] {
        &self.fields
    }

    pub(crate) fn leaves(&self) -> &[LeafPlan] {
        &self.leaves
    }

    pub(crate) const fn ancestor_count(&self) -> usize {
        self.ancestor_count
    }
}

pub(super) fn with_data_type(field: &Field, data_type: DataType) -> FieldRef {
    Arc::new(
        Field::new(field.name(), data_type, field.is_nullable())
            .with_metadata(field.metadata().clone()),
    )
}

fn is_chunk_dictionary_encoded(
    facts: &ChunkFacts,
    parquet_schema: &ParquetSchema,
    slot: ChunkSlot,
    column: u32,
) -> bool {
    let Some(node) = parquet_schema.column(column) else {
        return false;
    };
    facts
        .location(slot)
        .and_then(|loc| Chunk::new(node, loc).ok())
        .is_some_and(|chunk| chunk.is_dictionary_encoded())
}

/// Inspects footer `encoding_stats` across row groups for `columns` to find which leaf
/// columns are 100% dictionary-encoded throughout the file.
///
/// Checks row group 0 first so non-dictionary columns are eliminated immediately without
/// scanning remaining row groups.
fn detect_dictionary_columns_for_leaves(
    metadata: &Metadata,
    parquet_schema: &ParquetSchema,
    columns: &[u32],
) -> Result<HashSet<u32>, ArrowError> {
    let rg_count = metadata.row_group_count();
    if rg_count == 0 || columns.is_empty() {
        return Ok(HashSet::new());
    }

    let mut survivors: Vec<u32> = columns
        .iter()
        .copied()
        .filter(|&col| parquet_schema.column(col).is_some())
        .collect();
    survivors.sort_unstable();
    survivors.dedup();
    if survivors.is_empty() {
        return Ok(HashSet::new());
    }

    let mut facts = ChunkFacts::new();
    let rg0_request = Request::new(Columns::Indices(&survivors), 0..1)
        .with_location()
        .with_data_page_encodings();
    metadata.extract(&rg0_request, &mut facts)?;

    let mut next_survivors = Vec::with_capacity(survivors.len());
    for (pos, &col) in survivors.iter().enumerate() {
        let slot = ChunkSlot {
            row_group: 0,
            column: pos as u32,
        };
        if is_chunk_dictionary_encoded(&facts, parquet_schema, slot, col) {
            next_survivors.push(col);
        }
    }
    survivors = next_survivors;
    if survivors.is_empty() || rg_count == 1 {
        return Ok(survivors.into_iter().collect());
    }

    let rest_request = Request::new(Columns::Indices(&survivors), 1..rg_count)
        .with_location()
        .with_data_page_encodings();
    metadata.extract(&rest_request, &mut facts)?;

    let rest_rgs = rg_count - 1;
    let mut all_dict = HashSet::with_capacity(survivors.len());
    for (pos, &col) in survivors.iter().enumerate() {
        if (0..rest_rgs).all(|rel_rg| {
            let slot = ChunkSlot {
                row_group: rel_rg,
                column: pos as u32,
            };
            is_chunk_dictionary_encoded(&facts, parquet_schema, slot, col)
        }) {
            all_dict.insert(col);
        }
    }
    Ok(all_dict)
}

/// Updates [`FieldPlan`] Arrow [`Field`]s in place after promoting one or more leaves to
/// `DataType::Dictionary(Int32, V)`. Recursion depth is bounded by `SCHEMA_DEPTH_MAX`.
fn promote_field_plan_dictionaries(
    plan: &mut FieldPlan,
    leaves: &[LeafPlan],
    promoted: &[bool],
) -> bool {
    match plan {
        FieldPlan::Leaf { field, leaf_id } => {
            if promoted[*leaf_id] {
                *field = with_data_type(field, leaves[*leaf_id].data_type.clone());
                true
            } else {
                false
            }
        }
        FieldPlan::Null { .. }
        | FieldPlan::FileRowIndex { .. }
        | FieldPlan::RowGroupIndex { .. } => false,
        FieldPlan::Struct {
            field, children, ..
        } => {
            let mut changed = false;
            for child in children.iter_mut() {
                changed |= promote_field_plan_dictionaries(child, leaves, promoted);
            }
            if changed {
                let sub: Fields = children.iter().map(|c| Arc::clone(c.field())).collect();
                *field = with_data_type(field, DataType::Struct(sub));
            }
            changed
        }
        FieldPlan::List {
            field, item, kind, ..
        } => {
            if promote_field_plan_dictionaries(item, leaves, promoted) {
                let dt = kind.data_type(Arc::clone(item.field()));
                *field = with_data_type(field, dt);
                true
            } else {
                false
            }
        }
        FieldPlan::FixedSizeList {
            field, item, size, ..
        } => {
            if promote_field_plan_dictionaries(item, leaves, promoted) {
                let dt = DataType::FixedSizeList(Arc::clone(item.field()), *size);
                *field = with_data_type(field, dt);
                true
            } else {
                false
            }
        }
        FieldPlan::Map {
            field,
            entries_field,
            key,
            value,
            ordered,
            ..
        } => {
            let key_changed = promote_field_plan_dictionaries(key, leaves, promoted);
            let value_changed = promote_field_plan_dictionaries(value, leaves, promoted);
            if key_changed || value_changed {
                let entry_fields =
                    Fields::from(vec![Arc::clone(key.field()), Arc::clone(value.field())]);
                *entries_field = with_data_type(entries_field, DataType::Struct(entry_fields));
                *field = with_data_type(field, DataType::Map(Arc::clone(entries_field), *ordered));
                true
            } else {
                false
            }
        }
    }
}

fn collect_field_plan_leaves(
    plan: &FieldPlan,
    leaves: &[LeafPlan],
    out: &mut Vec<u32>,
    depth: u16,
) {
    if depth >= SCHEMA_DEPTH_MAX {
        return;
    }
    match plan {
        FieldPlan::Leaf { leaf_id, .. } => out.push(leaves[*leaf_id].column_index),
        FieldPlan::Null {
            leaf_id: Some(id), ..
        } => out.push(leaves[*id].column_index),
        FieldPlan::Null { leaf_id: None, .. }
        | FieldPlan::FileRowIndex { .. }
        | FieldPlan::RowGroupIndex { .. } => {}
        FieldPlan::Struct { children, .. } => {
            for child in children {
                collect_field_plan_leaves(child, leaves, out, depth + 1);
            }
        }
        FieldPlan::List { item, .. } | FieldPlan::FixedSizeList { item, .. } => {
            collect_field_plan_leaves(item, leaves, out, depth + 1);
        }
        FieldPlan::Map { key, value, .. } => {
            collect_field_plan_leaves(key, leaves, out, depth + 1);
            collect_field_plan_leaves(value, leaves, out, depth + 1);
        }
    }
}

/// Walks `plan` and `target` in parallel, pushing Parquet leaves consumed by a name-based
/// nested cast into `kept`. Returns `false` if any level cannot be safely clipped (for
/// example, a struct with zero overlapping fields or an unsupported wrapper mismatch).
fn collect_clipped_plan_leaves(
    plan: &FieldPlan,
    target: &DataType,
    leaves: &[LeafPlan],
    kept: &mut Vec<u32>,
    depth: u16,
) -> bool {
    if depth >= SCHEMA_DEPTH_MAX {
        return false;
    }
    match (plan, target) {
        (FieldPlan::Struct { children, .. }, DataType::Struct(target_fields)) => {
            let before = kept.len();
            for child in children {
                let Some(target_child) = target_fields
                    .iter()
                    .find(|tf| tf.name() == child.field().name())
                else {
                    continue;
                };
                let child_before = kept.len();
                if !collect_clipped_plan_leaves(
                    child,
                    target_child.data_type(),
                    leaves,
                    kept,
                    depth + 1,
                ) {
                    return false;
                }
                if kept.len() == child_before {
                    return false;
                }
            }
            kept.len() > before
        }
        (
            FieldPlan::List { item, .. },
            DataType::List(t_item)
            | DataType::LargeList(t_item)
            | DataType::ListView(t_item)
            | DataType::LargeListView(t_item),
        ) => collect_clipped_plan_leaves(item, t_item.data_type(), leaves, kept, depth + 1),
        (FieldPlan::FixedSizeList { item, size, .. }, DataType::FixedSizeList(t_item, t_size))
            if *size == *t_size =>
        {
            collect_clipped_plan_leaves(item, t_item.data_type(), leaves, kept, depth + 1)
        }
        (FieldPlan::Leaf { leaf_id, .. }, _) => {
            kept.push(leaves[*leaf_id].column_index);
            true
        }
        (FieldPlan::Null { .. } | FieldPlan::Map { .. }, _) => {
            collect_field_plan_leaves(plan, leaves, kept, depth);
            true
        }
        _ => false,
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
            kind,
            repeated_node,
            outer_node,
        } => {
            let kept = prune_plan_by_leaves(item, old_leaves, keep_cols)?;
            let dt = kind.data_type(Arc::clone(kept.field()));
            Some(FieldPlan::List {
                field: with_data_type(field, dt),
                item: Box::new(kept),
                offsets_ancestor: *offsets_ancestor,
                validity_ancestor: *validity_ancestor,
                kind: *kind,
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
        FieldPlan::Map { .. } => prune_map_by_leaves(plan, old_leaves, keep_cols),
        FieldPlan::FileRowIndex { .. } | FieldPlan::RowGroupIndex { .. } => Some(plan.clone()),
    }
}

fn prune_map_by_leaves(
    plan: &FieldPlan,
    old_leaves: &[LeafPlan],
    keep_cols: &HashSet<u32>,
) -> Option<FieldPlan> {
    let FieldPlan::Map {
        field,
        entries_field,
        key,
        value,
        offsets_ancestor,
        validity_ancestor,
        ordered,
        entries_node,
        outer_node,
    } = plan
    else {
        return None;
    };
    let kept_key = prune_plan_by_leaves(key, old_leaves, keep_cols);
    let kept_val = prune_plan_by_leaves(value, old_leaves, keep_cols);
    if kept_key.is_none() && kept_val.is_none() {
        return None;
    }
    // Arrow Map always requires both key and value children, while preserving any nested
    // subfield pruning applied inside `key` or `value` (e.g. `Map<K, Struct<a, b, c>>`).
    let new_key = kept_key.unwrap_or_else(|| (**key).clone());
    let new_val = kept_val.unwrap_or_else(|| (**value).clone());
    let entry_fields = Fields::from(vec![
        Arc::clone(new_key.field()),
        Arc::clone(new_val.field()),
    ]);
    let new_entries = with_data_type(entries_field, DataType::Struct(entry_fields));
    let new_map_field = with_data_type(field, DataType::Map(Arc::clone(&new_entries), *ordered));
    Some(FieldPlan::Map {
        field: new_map_field,
        entries_field: new_entries,
        key: Box::new(new_key),
        value: Box::new(new_val),
        offsets_ancestor: *offsets_ancestor,
        validity_ancestor: *validity_ancestor,
        ordered: *ordered,
        entries_node: *entries_node,
        outer_node: *outer_node,
    })
}

fn remap_leaf_ids(plan: &mut FieldPlan, old_leaves: &[LeafPlan], new_leaves: &mut Vec<LeafPlan>) {
    let mut remap_one = |leaf_id: &mut usize| {
        let mut leaf = old_leaves[*leaf_id].clone();
        leaf.ancestors.clear();
        *leaf_id = new_leaves.len();
        new_leaves.push(leaf);
    };
    match plan {
        FieldPlan::Leaf { leaf_id, .. } => remap_one(leaf_id),
        FieldPlan::Null { leaf_id, .. } => {
            if let Some(id) = leaf_id {
                remap_one(id);
            }
        }
        FieldPlan::Struct { children, .. } => {
            for child in children {
                remap_leaf_ids(child, old_leaves, new_leaves);
            }
        }
        FieldPlan::List { item, .. } | FieldPlan::FixedSizeList { item, .. } => {
            remap_leaf_ids(item, old_leaves, new_leaves);
        }
        FieldPlan::Map { key, value, .. } => {
            remap_leaf_ids(key, old_leaves, new_leaves);
            remap_leaf_ids(value, old_leaves, new_leaves);
        }
        FieldPlan::FileRowIndex { .. } | FieldPlan::RowGroupIndex { .. } => {}
    }
}

/// Canonical single-driver ancestor wiring pass shared by initial schema compilation and
/// projection rebuilding.
fn wire_ancestors(fields: &mut [FieldPlan], leaves: &mut [LeafPlan]) -> Result<usize, ArrowError> {
    for leaf in leaves.iter_mut() {
        leaf.ancestors.clear();
    }
    let mut next_id = 0_usize;
    for plan in fields {
        wire_plan_ancestors(plan, leaves, &mut next_id)?;
    }
    Ok(next_id)
}

fn attach_ancestor(
    subtrees: &[&FieldPlan],
    leaves: &mut [LeafPlan],
    next_id: &mut usize,
    node_index: u32,
    kind: AncestorPlanKind,
) -> Option<usize> {
    let leaf_id = subtrees
        .iter()
        .find_map(|sub| merge::first_leaf_id(std::slice::from_ref(*sub)))?;
    let id = *next_id;
    *next_id += 1;
    leaves[leaf_id].ancestors.push(AncestorPlan {
        ancestor_id: id,
        node_index,
        kind,
    });
    Some(id)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper mutating repeated container ancestor slots in place"
)]
fn wire_repeated_ancestors(
    field_name: &str,
    subtrees: &[&FieldPlan],
    leaves: &mut [LeafPlan],
    next_id: &mut usize,
    repeated_node: u32,
    outer_node: u32,
    offsets_kind: AncestorPlanKind,
    offsets_ancestor: &mut usize,
    validity_ancestor: &mut ValidityBinding,
) -> Result<(), ArrowError> {
    let Some(id) = attach_ancestor(subtrees, leaves, next_id, repeated_node, offsets_kind) else {
        return Err(ArrowError::UnsupportedType {
            field: field_name.to_owned(),
            reason: "repeated container subtree contains no Parquet leaf columns".to_owned(),
        });
    };
    *offsets_ancestor = id;
    if validity_ancestor.is_optional() {
        *validity_ancestor = attach_ancestor(
            subtrees,
            leaves,
            next_id,
            outer_node,
            AncestorPlanKind::Validity,
        )
        .map_or(ValidityBinding::Required, ValidityBinding::Bound);
    }
    Ok(())
}

fn wire_plan_ancestors(
    plan: &mut FieldPlan,
    leaves: &mut [LeafPlan],
    next_id: &mut usize,
) -> Result<(), ArrowError> {
    match plan {
        FieldPlan::Leaf { .. }
        | FieldPlan::Null { .. }
        | FieldPlan::FileRowIndex { .. }
        | FieldPlan::RowGroupIndex { .. } => Ok(()),
        FieldPlan::Struct {
            children,
            validity_ancestor,
            parquet_node,
            ..
        } => {
            for child in children.iter_mut() {
                wire_plan_ancestors(child, leaves, next_id)?;
            }
            if validity_ancestor.is_optional() {
                *validity_ancestor = parquet_node
                    .and_then(|node_index| {
                        let refs: Vec<&FieldPlan> = children.iter().collect();
                        attach_ancestor(
                            &refs,
                            leaves,
                            next_id,
                            node_index,
                            AncestorPlanKind::Validity,
                        )
                    })
                    .map_or(ValidityBinding::Required, ValidityBinding::Bound);
            }
            Ok(())
        }
        FieldPlan::List {
            field,
            item,
            offsets_ancestor,
            validity_ancestor,
            kind,
            repeated_node,
            outer_node,
        } => {
            wire_plan_ancestors(item, leaves, next_id)?;
            wire_repeated_ancestors(
                field.name(),
                &[item.as_ref()],
                leaves,
                next_id,
                *repeated_node,
                *outer_node,
                kind.offsets_kind(),
                offsets_ancestor,
                validity_ancestor,
            )
        }
        FieldPlan::FixedSizeList {
            field,
            item,
            offsets_ancestor,
            validity_ancestor,
            repeated_node,
            outer_node,
            ..
        } => {
            wire_plan_ancestors(item, leaves, next_id)?;
            wire_repeated_ancestors(
                field.name(),
                &[item.as_ref()],
                leaves,
                next_id,
                *repeated_node,
                *outer_node,
                AncestorPlanKind::Offsets32,
                offsets_ancestor,
                validity_ancestor,
            )
        }
        FieldPlan::Map {
            field,
            key,
            value,
            offsets_ancestor,
            validity_ancestor,
            entries_node,
            outer_node,
            ..
        } => {
            wire_plan_ancestors(key, leaves, next_id)?;
            wire_plan_ancestors(value, leaves, next_id)?;
            wire_repeated_ancestors(
                field.name(),
                &[key.as_ref(), value.as_ref()],
                leaves,
                next_id,
                *entries_node,
                *outer_node,
                AncestorPlanKind::Offsets32,
                offsets_ancestor,
                validity_ancestor,
            )
        }
    }
}

fn force_view_types_in_schema(schema: &ArrowSchema) -> ArrowSchema {
    let fields: Vec<FieldRef> = schema
        .fields()
        .iter()
        .map(|f| force_view_types_in_field(f, 0))
        .collect();
    ArrowSchema::new_with_metadata(fields, schema.metadata().clone())
}

fn force_view_types_in_field(field: &FieldRef, depth: u16) -> FieldRef {
    if depth >= SCHEMA_DEPTH_MAX {
        return Arc::clone(field);
    }
    let new_ty = force_view_types_in_type(field.data_type(), depth + 1);
    if &new_ty == field.data_type() {
        Arc::clone(field)
    } else {
        Arc::new(field.as_ref().clone().with_data_type(new_ty))
    }
}

fn force_view_types_in_type(dt: &DataType, depth: u16) -> DataType {
    if depth >= SCHEMA_DEPTH_MAX {
        return dt.clone();
    }
    match dt {
        DataType::Utf8 | DataType::LargeUtf8 => DataType::Utf8View,
        DataType::Binary | DataType::LargeBinary => DataType::BinaryView,
        DataType::List(item) => DataType::List(force_view_types_in_field(item, depth)),
        DataType::LargeList(item) => DataType::LargeList(force_view_types_in_field(item, depth)),
        DataType::ListView(item) => DataType::ListView(force_view_types_in_field(item, depth)),
        DataType::LargeListView(item) => {
            DataType::LargeListView(force_view_types_in_field(item, depth))
        }
        DataType::FixedSizeList(item, len) => {
            DataType::FixedSizeList(force_view_types_in_field(item, depth), *len)
        }
        DataType::Struct(fields) => DataType::Struct(
            fields
                .iter()
                .map(|f| force_view_types_in_field(f, depth))
                .collect(),
        ),
        DataType::Map(entries, sorted) => {
            DataType::Map(force_view_types_in_field(entries, depth), *sorted)
        }
        DataType::Dictionary(k, v) => {
            DataType::Dictionary(k.clone(), Box::new(force_view_types_in_type(v, depth + 1)))
        }
        other => other.clone(),
    }
}
