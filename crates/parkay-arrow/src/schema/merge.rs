//! Reconciling an Arrow [`Schema`](arrow_schema::Schema) (either decoded from
//! `"ARROW:schema"` or derived from Parquet) against a [`ParquetTree`] and compiling the
//! [`FieldPlan`] / [`LeafPlan`] execution plan.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{
    DataType, FieldRef, Fields, IntervalUnit, Schema as ArrowSchema, TimeUnit as ArrowTimeUnit,
};
use parkay::column::{BinaryLayout, ReadOptions};
use parkay::metadata::Node;
use parkay::types::{LogicalType, PhysicalType, Repetition, TimeUnit as ParquetTimeUnit};

use super::parquet::{
    ListLayout, ParquetTree, arrow_field_id, classify_list_group, classify_map_group,
    parquet_node_to_arrow_field,
};
use super::{
    ArrowSchemaOptions, DictionaryPolicy, FieldPlan, LeafConversion, LeafPlan, ListKind,
    SCHEMA_DEPTH_MAX, ValidityBinding, with_data_type,
};
use crate::ArrowError;

/// Internal builder collecting leaves and ancestor slots while walking the schema tree.
pub(crate) struct PlanCompiler<'a> {
    tree: &'a ParquetTree<'a>,
    options: ArrowSchemaOptions,
    all_dict_columns: Option<&'a [bool]>,
    leaves: Vec<LeafPlan>,
}

impl<'a> PlanCompiler<'a> {
    pub(crate) fn new(
        tree: &'a ParquetTree<'a>,
        options: ArrowSchemaOptions,
        all_dict_columns: Option<&'a [bool]>,
    ) -> Self {
        Self {
            tree,
            options,
            all_dict_columns,
            leaves: Vec::new(),
        }
    }

    pub(crate) fn compile(
        mut self,
        embedded_arrow: Option<ArrowSchema>,
    ) -> Result<(ArrowSchema, Vec<FieldPlan>, Vec<LeafPlan>), ArrowError> {
        let top_nodes = self.tree.children(0);
        let (fields, plans, metadata) = if let Some(arrow_schema) = embedded_arrow {
            let (matched_fields, matched_plans) =
                self.match_struct_children("root", top_nodes, arrow_schema.fields(), 0)?;
            (
                matched_fields,
                matched_plans,
                arrow_schema.metadata().clone(),
            )
        } else {
            let mut fields = Vec::with_capacity(top_nodes.len());
            let mut plans = Vec::with_capacity(top_nodes.len());
            for &node_idx in top_nodes {
                let field = Arc::new(parquet_node_to_arrow_field(
                    self.tree,
                    node_idx,
                    self.options,
                    0,
                )?);
                let plan = self.compile_node(node_idx, &field, 0)?;
                fields.push(Arc::clone(plan.field()));
                plans.push(plan);
            }
            (
                Fields::from(fields),
                plans,
                arrow_schema::Metadata::default(),
            )
        };
        let resolved_schema = ArrowSchema::new_with_metadata(fields, metadata);
        Ok((resolved_schema, plans, self.leaves))
    }

    /// Initial validity binding for containers; [`super::wire_ancestors`] assigns the
    /// final `ancestor_id` and driver leaf in `ArrowSchemaPlan::finalize`.
    fn optional_validity_marker(&self, node_idx: u32) -> ValidityBinding {
        if self.tree.node(node_idx).repetition() == Some(Repetition::Optional) {
            ValidityBinding::Pending
        } else {
            ValidityBinding::Required
        }
    }

    /// Matches a group's Parquet children against an Arrow `Fields` list: by
    /// `PARQUET:field_id` first when present on Arrow fields, then by name.
    fn match_struct_children(
        &mut self,
        parent_name: &str,
        parquet_children: &[u32],
        arrow_fields: &Fields,
        depth: u16,
    ) -> Result<(Fields, Vec<FieldPlan>), ArrowError> {
        // Index Parquet children by field_id and by name for O(1) matching.
        let mut by_id: HashMap<i32, u32> = HashMap::new();
        let mut by_name: HashMap<&str, u32> = HashMap::new();
        for &child_idx in parquet_children {
            let node = self.tree.node(child_idx);
            if let Some(id) = node.field_id() {
                by_id.insert(id, child_idx);
            }
            by_name.entry(node.name()).or_insert(child_idx);
        }

        let mut out_fields = Vec::with_capacity(arrow_fields.len());
        let mut out_plans = Vec::with_capacity(arrow_fields.len());

        for arrow_field in arrow_fields {
            let matched_idx = arrow_field_id(arrow_field)
                .and_then(|id| by_id.get(&id).copied())
                .or_else(|| by_name.get(arrow_field.name().as_str()).copied());

            if let Some(node_idx) = matched_idx {
                let effective_field = self.apply_policy_to_field(arrow_field);
                let plan = self.compile_node(node_idx, &effective_field, depth)?;
                out_fields.push(Arc::clone(plan.field()));
                out_plans.push(plan);
            } else if matches!(arrow_field.data_type(), DataType::Null) {
                // Arrow Null fields may have no Parquet column in some writers.
                let field = Arc::clone(arrow_field);
                out_plans.push(FieldPlan::Null {
                    field: Arc::clone(&field),
                    leaf_id: None,
                });
                out_fields.push(field);
            } else if let DataType::Struct(sub) = arrow_field.data_type()
                && sub.is_empty()
            {
                // Empty structs have no Parquet leaves.
                let field = Arc::clone(arrow_field);
                out_plans.push(FieldPlan::Struct {
                    field: Arc::clone(&field),
                    children: Vec::new(),
                    validity_ancestor: ValidityBinding::Required,
                    parquet_node: None,
                });
                out_fields.push(field);
            } else {
                return Err(ArrowError::IncompatibleSchema {
                    field: format!("{parent_name}.{}", arrow_field.name()),
                    arrow_type: arrow_field.data_type().clone(),
                    reason: "field from ARROW:schema not found in Parquet schema".to_owned(),
                });
            }
        }

        Ok((Fields::from(out_fields), out_plans))
    }

    /// Applies `DictionaryPolicy::Materialize` when stripping dictionary wrappers from
    /// an embedded Arrow schema field.
    fn apply_policy_to_field(&self, field: &FieldRef) -> FieldRef {
        if self.options.dictionary_policy() == DictionaryPolicy::Materialize
            && let DataType::Dictionary(_, value_type) = field.data_type()
        {
            return with_data_type(field, (**value_type).clone());
        }
        Arc::clone(field)
    }

    fn compile_node(
        &mut self,
        node_idx: u32,
        arrow_field: &FieldRef,
        depth: u16,
    ) -> Result<FieldPlan, ArrowError> {
        if depth > SCHEMA_DEPTH_MAX {
            return Err(ArrowError::UnsupportedType {
                field: arrow_field.name().clone(),
                reason: "schema nesting depth exceeds maximum".to_owned(),
            });
        }
        let is_list_type = matches!(
            arrow_field.data_type(),
            DataType::List(_)
                | DataType::LargeList(_)
                | DataType::ListView(_)
                | DataType::LargeListView(_)
                | DataType::FixedSizeList(_, _)
        );
        // Only Arrow List types may bind directly to a `REPEATED` Parquet node (bare 1-level /
        // 2-level lists); binding any non-list Arrow type to a repeated column would misalign rows.
        if !is_list_type && self.tree.node(node_idx).repetition() == Some(Repetition::Repeated) {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: "REPEATED Parquet node requires a List Arrow type".to_owned(),
            });
        }
        match arrow_field.data_type() {
            DataType::Struct(child_fields) => {
                self.compile_struct(node_idx, arrow_field, child_fields, depth)
            }
            DataType::List(item_field) => {
                self.compile_list(node_idx, arrow_field, item_field, ListKind::List, depth)
            }
            DataType::LargeList(item_field) => self.compile_list(
                node_idx,
                arrow_field,
                item_field,
                ListKind::LargeList,
                depth,
            ),
            DataType::ListView(item_field) => {
                self.compile_list(node_idx, arrow_field, item_field, ListKind::ListView, depth)
            }
            DataType::LargeListView(item_field) => self.compile_list(
                node_idx,
                arrow_field,
                item_field,
                ListKind::LargeListView,
                depth,
            ),
            DataType::FixedSizeList(item_field, size) => {
                self.compile_fixed_size_list(node_idx, arrow_field, item_field, *size, depth)
            }
            DataType::Map(entries_field, ordered) => {
                self.compile_map(node_idx, arrow_field, entries_field, *ordered, depth)
            }
            DataType::Null => Ok(self.compile_null(node_idx, arrow_field)),
            _ => self.compile_leaf(node_idx, arrow_field),
        }
    }

    fn compile_null(&mut self, node_idx: u32, arrow_field: &FieldRef) -> FieldPlan {
        if let Some(col_idx) = self.tree.leaf_column(node_idx) {
            let leaf_id = self.leaves.len();
            self.leaves.push(LeafPlan {
                column_index: col_idx,
                data_type: DataType::Null,
                nullable: true,
                read_options: ReadOptions::new()
                    .with_verify_checksums(self.options.verify_checksums())
                    .with_encoded_pushdown(self.options.encoded_pushdown()),
                conversion: LeafConversion::NullOnly,
                ancestors: Vec::new(),
            });
            FieldPlan::Null {
                field: Arc::clone(arrow_field),
                leaf_id: Some(leaf_id),
            }
        } else {
            FieldPlan::Null {
                field: Arc::clone(arrow_field),
                leaf_id: None,
            }
        }
    }

    fn compile_struct(
        &mut self,
        node_idx: u32,
        arrow_field: &FieldRef,
        child_fields: &Fields,
        depth: u16,
    ) -> Result<FieldPlan, ArrowError> {
        if self.tree.is_leaf(node_idx) {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: "Arrow Struct cannot map to a Parquet leaf column".to_owned(),
            });
        }
        let parquet_children = self.tree.children(node_idx);
        let (matched_fields, child_plans) = self.match_struct_children(
            arrow_field.name(),
            parquet_children,
            child_fields,
            depth + 1,
        )?;
        let rebuilt_field = with_data_type(arrow_field, DataType::Struct(matched_fields));
        let validity_ancestor = self.optional_validity_marker(node_idx);
        Ok(FieldPlan::Struct {
            field: rebuilt_field,
            children: child_plans,
            validity_ancestor,
            parquet_node: Some(node_idx),
        })
    }

    fn compile_list(
        &mut self,
        node_idx: u32,
        arrow_field: &FieldRef,
        item_field: &FieldRef,
        kind: ListKind,
        depth: u16,
    ) -> Result<FieldPlan, ArrowError> {
        let (repeated_node, item_plan) =
            self.compile_list_body(node_idx, arrow_field, item_field, depth)?;
        let rebuilt_field =
            with_data_type(arrow_field, kind.data_type(Arc::clone(item_plan.field())));
        Ok(FieldPlan::List {
            field: rebuilt_field,
            item: Box::new(item_plan),
            offsets_ancestor: 0,
            validity_ancestor: self.optional_validity_marker(node_idx),
            kind,
            repeated_node,
            outer_node: node_idx,
        })
    }

    fn compile_fixed_size_list(
        &mut self,
        node_idx: u32,
        arrow_field: &FieldRef,
        item_field: &FieldRef,
        size: i32,
        depth: u16,
    ) -> Result<FieldPlan, ArrowError> {
        if size < 0 {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: format!("negative FixedSizeList size {size}"),
            });
        }
        let (repeated_node, item_plan) =
            self.compile_list_body(node_idx, arrow_field, item_field, depth)?;
        let rebuilt_field = with_data_type(
            arrow_field,
            DataType::FixedSizeList(Arc::clone(item_plan.field()), size),
        );
        Ok(FieldPlan::FixedSizeList {
            field: rebuilt_field,
            item: Box::new(item_plan),
            size,
            offsets_ancestor: 0,
            validity_ancestor: self.optional_validity_marker(node_idx),
            repeated_node,
            outer_node: node_idx,
        })
    }

    fn compile_list_body(
        &mut self,
        node_idx: u32,
        arrow_field: &FieldRef,
        item_field: &FieldRef,
        depth: u16,
    ) -> Result<(u32, FieldPlan), ArrowError> {
        let effective_item = self.apply_policy_to_field(item_field);
        let node = self.tree.node(node_idx);
        // Bare REPEATED leaf or bare REPEATED group (legacy 1-level / 2-level without LIST wrapper).
        if node.repetition() == Some(Repetition::Repeated) {
            let item_plan = if self.tree.is_leaf(node_idx) {
                if matches!(effective_item.data_type(), DataType::Null) {
                    self.compile_null(node_idx, &effective_item)
                } else {
                    self.compile_leaf(node_idx, &effective_item)?
                }
            } else if let DataType::Struct(sub_fields) = effective_item.data_type() {
                let (matched, children) = self.match_struct_children(
                    effective_item.name(),
                    self.tree.children(node_idx),
                    sub_fields,
                    depth + 1,
                )?;
                FieldPlan::Struct {
                    field: with_data_type(&effective_item, DataType::Struct(matched)),
                    children,
                    validity_ancestor: ValidityBinding::Required,
                    parquet_node: Some(node_idx),
                }
            } else {
                return Err(ArrowError::IncompatibleSchema {
                    field: arrow_field.name().clone(),
                    arrow_type: arrow_field.data_type().clone(),
                    reason: "bare repeated Parquet group requires Struct list item".to_owned(),
                });
            };
            return Ok((node_idx, item_plan));
        }

        // Standard 3-level or legacy 2-level/1-level under a `LIST` group.
        let Some(layout) = classify_list_group(self.tree, node_idx) else {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: "Parquet node is not a valid LIST or REPEATED field".to_owned(),
            });
        };
        match layout {
            ListLayout::ThreeLevel {
                repeated_node,
                element_node,
            } => {
                let item_plan = self.compile_node(element_node, &effective_item, depth + 1)?;
                Ok((repeated_node, item_plan))
            }
            ListLayout::TwoLevelStruct { repeated_node } => {
                let DataType::Struct(sub_fields) = effective_item.data_type() else {
                    // Some writers name the repeated group `"array"` even when wrapping a
                    // single primitive element; handle 1-child repeated group gracefully!
                    let rep_children = self.tree.children(repeated_node);
                    if rep_children.len() == 1 {
                        let item_plan =
                            self.compile_node(rep_children[0], &effective_item, depth + 1)?;
                        return Ok((repeated_node, item_plan));
                    }
                    return Err(ArrowError::IncompatibleSchema {
                        field: arrow_field.name().clone(),
                        arrow_type: arrow_field.data_type().clone(),
                        reason: "2-level Parquet list requires Struct element type".to_owned(),
                    });
                };
                let (matched, children) = self.match_struct_children(
                    effective_item.name(),
                    self.tree.children(repeated_node),
                    sub_fields,
                    depth + 1,
                )?;
                let item_plan = FieldPlan::Struct {
                    field: with_data_type(&effective_item, DataType::Struct(matched)),
                    children,
                    validity_ancestor: ValidityBinding::Required,
                    parquet_node: Some(repeated_node),
                };
                Ok((repeated_node, item_plan))
            }
            ListLayout::OneLevel { repeated_node } => {
                let item_plan = if matches!(effective_item.data_type(), DataType::Null) {
                    self.compile_null(repeated_node, &effective_item)
                } else {
                    self.compile_leaf(repeated_node, &effective_item)?
                };
                Ok((repeated_node, item_plan))
            }
        }
    }

    fn compile_map(
        &mut self,
        node_idx: u32,
        arrow_field: &FieldRef,
        entries_field: &FieldRef,
        ordered: bool,
        depth: u16,
    ) -> Result<FieldPlan, ArrowError> {
        let DataType::Struct(entry_fields) = entries_field.data_type() else {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: "Arrow Map entries field must be a 2-field Struct".to_owned(),
            });
        };
        if entries_field.is_nullable() {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: "Arrow Map entries field must be non-nullable".to_owned(),
            });
        }
        if entry_fields.len() != 2 {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: format!(
                    "Arrow Map entries must have 2 fields, found {}",
                    entry_fields.len()
                ),
            });
        }
        if entry_fields[0].is_nullable() {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: "Arrow Map key field must be non-nullable".to_owned(),
            });
        }
        let Some((entries_idx, key_idx, val_idx)) = classify_map_group(self.tree, node_idx) else {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: "Parquet node is not a valid MAP group".to_owned(),
            });
        };
        let key_field = self.apply_policy_to_field(&entry_fields[0]);
        let val_field = self.apply_policy_to_field(&entry_fields[1]);
        let map_key_plan = self.compile_node(key_idx, &key_field, depth + 1)?;
        let map_val_plan = self.compile_node(val_idx, &val_field, depth + 1)?;
        let offsets_ancestor = 0;
        let validity_ancestor = self.optional_validity_marker(node_idx);
        let rebuilt_entries = with_data_type(
            entries_field,
            DataType::Struct(Fields::from(vec![
                Arc::clone(map_key_plan.field()),
                Arc::clone(map_val_plan.field()),
            ])),
        );
        let rebuilt_field = with_data_type(
            arrow_field,
            DataType::Map(Arc::clone(&rebuilt_entries), ordered),
        );
        Ok(FieldPlan::Map {
            field: rebuilt_field,
            entries_field: rebuilt_entries,
            key: Box::new(map_key_plan),
            value: Box::new(map_val_plan),
            offsets_ancestor,
            validity_ancestor,
            ordered,
            entries_node: entries_idx,
            outer_node: node_idx,
        })
    }

    fn compile_leaf(
        &mut self,
        node_idx: u32,
        arrow_field: &FieldRef,
    ) -> Result<FieldPlan, ArrowError> {
        let Some(col_idx) = self.tree.leaf_column(node_idx) else {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: "Arrow leaf type cannot map to a Parquet group".to_owned(),
            });
        };
        let node = self.tree.node(node_idx);
        let (effective_dt, value_type) = match arrow_field.data_type() {
            DataType::Dictionary(key_type, val_type) => {
                validate_dictionary_key(arrow_field.name(), key_type)?;
                (arrow_field.data_type().clone(), (**val_type).clone())
            }
            other => {
                let promote = self
                    .all_dict_columns
                    .is_some_and(|cols| cols.get(col_idx as usize).copied().unwrap_or(false))
                    && !matches!(other, DataType::Boolean | DataType::Null);
                let dt = if promote {
                    DataType::Dictionary(Box::new(DataType::Int32), Box::new(other.clone()))
                } else {
                    other.clone()
                };
                (dt, other.clone())
            }
        };

        let (binary_layout, validate_utf8, conversion) =
            resolve_leaf_mapping(node, &value_type, arrow_field.name())?;

        let read_options = ReadOptions::new()
            .with_verify_checksums(self.options.verify_checksums())
            .with_encoded_pushdown(self.options.encoded_pushdown())
            .with_validate_utf8(validate_utf8)
            .with_binary_layout(binary_layout);

        let nullable = node.repetition() == Some(Repetition::Optional);
        let leaf_id = self.leaves.len();
        let resolved_field = if *arrow_field.data_type() == effective_dt {
            Arc::clone(arrow_field)
        } else {
            with_data_type(arrow_field, effective_dt.clone())
        };
        self.leaves.push(LeafPlan {
            column_index: col_idx,
            data_type: effective_dt,
            nullable,
            read_options,
            conversion,
            ancestors: Vec::new(),
        });
        Ok(FieldPlan::Leaf {
            field: resolved_field,
            leaf_id,
        })
    }
}

fn validate_dictionary_key(field_name: &str, key_type: &DataType) -> Result<(), ArrowError> {
    if matches!(
        key_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    ) {
        Ok(())
    } else {
        Err(ArrowError::IncompatibleSchema {
            field: field_name.to_owned(),
            arrow_type: key_type.clone(),
            reason: "unsupported Arrow Dictionary key type".to_owned(),
        })
    }
}

/// Validates that `node`'s Parquet physical/logical type can be decoded into `arrow_type`
/// and returns `(BinaryLayout, validate_utf8, LeafConversion)`.
fn resolve_leaf_mapping(
    node: Node<'_>,
    arrow_type: &DataType,
    field_name: &str,
) -> Result<(BinaryLayout, bool, LeafConversion), ArrowError> {
    let Some(physical) = node.physical_type() else {
        return Err(ArrowError::IncompatibleSchema {
            field: field_name.to_owned(),
            arrow_type: arrow_type.clone(),
            reason: "missing physical type".to_owned(),
        });
    };
    match physical {
        PhysicalType::Boolean if *arrow_type == DataType::Boolean => {
            Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
        }
        PhysicalType::Float if *arrow_type == DataType::Float32 => {
            Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
        }
        PhysicalType::Double if *arrow_type == DataType::Float64 => {
            Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
        }
        PhysicalType::Int32 => resolve_int32_mapping(node, arrow_type, field_name),
        PhysicalType::Int64 => resolve_int64_mapping(node, arrow_type, field_name),
        PhysicalType::Int96 => resolve_int96_mapping(arrow_type, field_name),
        PhysicalType::ByteArray => resolve_byte_array_mapping(node, arrow_type, field_name),
        PhysicalType::FixedLenByteArray => resolve_flba_mapping(node, arrow_type, field_name),
        _ => Err(incompat_leaf(node, physical, arrow_type, field_name)),
    }
}

fn incompat_leaf(
    node: Node<'_>,
    physical: PhysicalType,
    arrow_type: &DataType,
    field_name: &str,
) -> ArrowError {
    ArrowError::IncompatibleSchema {
        field: field_name.to_owned(),
        arrow_type: arrow_type.clone(),
        reason: format!(
            "cannot map Parquet {physical:?} ({:?}) to Arrow {arrow_type}",
            node.logical_type()
        ),
    }
}

fn resolve_int32_mapping(
    node: Node<'_>,
    arrow_type: &DataType,
    field_name: &str,
) -> Result<(BinaryLayout, bool, LeafConversion), ArrowError> {
    // Match `parkay::column::Chunk`'s exact emitted slot width for INT32 logical types:
    // `INT_8`/`UINT_8` emit 1-byte slots, `INT_16`/`UINT_16` emit 2-byte slots, and all
    // other `INT32` columns emit 4-byte slots.
    let conv = match node.logical_type() {
        Some(LogicalType::Integer { bit_width: 8, .. }) => match arrow_type {
            DataType::Int8 | DataType::UInt8 => LeafConversion::Identity,
            _ => {
                return Err(incompat_leaf(
                    node,
                    PhysicalType::Int32,
                    arrow_type,
                    field_name,
                ));
            }
        },
        Some(LogicalType::Integer { bit_width: 16, .. }) => match arrow_type {
            DataType::Int16 | DataType::UInt16 => LeafConversion::Identity,
            _ => {
                return Err(incompat_leaf(
                    node,
                    PhysicalType::Int32,
                    arrow_type,
                    field_name,
                ));
            }
        },
        _ => match arrow_type {
            DataType::Int8 | DataType::UInt8 => LeafConversion::Int32ToNarrow1,
            DataType::Int16 | DataType::UInt16 => LeafConversion::Int32ToNarrow2,
            DataType::Int32 | DataType::UInt32 | DataType::Date32 => LeafConversion::Identity,
            DataType::Decimal32(p, s) if decimal_compatible(node, *p, *s, 9) => {
                LeafConversion::Identity
            }
            DataType::Time32(arrow_unit) => match (node.logical_type(), *arrow_unit) {
                (
                    Some(LogicalType::Time {
                        unit: ParquetTimeUnit::Milliseconds,
                        ..
                    }),
                    ArrowTimeUnit::Second,
                ) => LeafConversion::ScaleInt32Div(1_000),
                (_, ArrowTimeUnit::Second | ArrowTimeUnit::Millisecond) => LeafConversion::Identity,
                _ => {
                    return Err(incompat_leaf(
                        node,
                        PhysicalType::Int32,
                        arrow_type,
                        field_name,
                    ));
                }
            },
            DataType::Date64 => LeafConversion::Int32ToDate64,
            DataType::Decimal64(p, s) if decimal_compatible(node, *p, *s, 18) => {
                LeafConversion::Int32ToDecimal64
            }
            DataType::Decimal128(p, s) if decimal_compatible(node, *p, *s, 38) => {
                LeafConversion::Int32ToDecimal128
            }
            DataType::Decimal256(p, s) if decimal_compatible(node, *p, *s, 76) => {
                LeafConversion::Int32ToDecimal256
            }
            _ => {
                return Err(incompat_leaf(
                    node,
                    PhysicalType::Int32,
                    arrow_type,
                    field_name,
                ));
            }
        },
    };
    Ok((BinaryLayout::Offsets32, false, conv))
}

/// Validates that a Parquet decimal node can losslessly map to an Arrow decimal with
/// `(arrow_precision, arrow_scale)` and width ceiling `max_precision`.
fn decimal_compatible(
    node: Node<'_>,
    arrow_precision: u8,
    arrow_scale: i8,
    max_precision: u8,
) -> bool {
    if arrow_precision == 0 || arrow_precision > max_precision {
        return false;
    }
    match node.logical_type() {
        Some(LogicalType::Decimal { precision, scale }) => {
            scale == i32::from(arrow_scale)
                && (1..=i32::from(max_precision)).contains(&precision)
                && precision <= i32::from(arrow_precision)
        }
        None => true,
        Some(_) => false,
    }
}

fn resolve_int64_mapping(
    node: Node<'_>,
    arrow_type: &DataType,
    field_name: &str,
) -> Result<(BinaryLayout, bool, LeafConversion), ArrowError> {
    let conv = match arrow_type {
        DataType::Int64 | DataType::UInt64 | DataType::Date64 | DataType::Duration(_) => {
            LeafConversion::Identity
        }
        DataType::Decimal64(p, s) if decimal_compatible(node, *p, *s, 18) => {
            LeafConversion::Identity
        }
        DataType::Time64(arrow_unit) => match (node.logical_type(), *arrow_unit) {
            (
                Some(LogicalType::Time {
                    unit: ParquetTimeUnit::Milliseconds,
                    ..
                }),
                ArrowTimeUnit::Microsecond,
            )
            | (
                Some(LogicalType::Time {
                    unit: ParquetTimeUnit::Microseconds,
                    ..
                }),
                ArrowTimeUnit::Nanosecond,
            ) => LeafConversion::ScaleInt64Mul(1_000),
            (
                Some(LogicalType::Time {
                    unit: ParquetTimeUnit::Milliseconds,
                    ..
                }),
                ArrowTimeUnit::Nanosecond,
            ) => LeafConversion::ScaleInt64Mul(1_000_000),
            (
                Some(LogicalType::Time {
                    unit: ParquetTimeUnit::Nanoseconds,
                    ..
                }),
                ArrowTimeUnit::Microsecond,
            ) => LeafConversion::ScaleInt64Div(1_000),
            (_, ArrowTimeUnit::Microsecond | ArrowTimeUnit::Nanosecond) => LeafConversion::Identity,
            _ => {
                return Err(incompat_leaf(
                    node,
                    PhysicalType::Int64,
                    arrow_type,
                    field_name,
                ));
            }
        },
        DataType::Timestamp(arrow_unit, _) => {
            resolve_timestamp_conversion(node.logical_type(), *arrow_unit)
        }
        DataType::Decimal128(p, s) if decimal_compatible(node, *p, *s, 38) => {
            LeafConversion::Int64ToDecimal128
        }
        DataType::Decimal256(p, s) if decimal_compatible(node, *p, *s, 76) => {
            LeafConversion::Int64ToDecimal256
        }
        _ => {
            return Err(incompat_leaf(
                node,
                PhysicalType::Int64,
                arrow_type,
                field_name,
            ));
        }
    };
    Ok((BinaryLayout::Offsets32, false, conv))
}

fn resolve_timestamp_conversion(
    logical_type: Option<LogicalType>,
    arrow_unit: ArrowTimeUnit,
) -> LeafConversion {
    let Some(LogicalType::Timestamp { unit, .. }) = logical_type else {
        return LeafConversion::Identity;
    };
    match (unit, arrow_unit) {
        (ParquetTimeUnit::Milliseconds, ArrowTimeUnit::Second)
        | (ParquetTimeUnit::Microseconds, ArrowTimeUnit::Millisecond)
        | (ParquetTimeUnit::Nanoseconds, ArrowTimeUnit::Microsecond) => {
            LeafConversion::ScaleInt64Div(1_000)
        }
        (ParquetTimeUnit::Microseconds, ArrowTimeUnit::Second)
        | (ParquetTimeUnit::Nanoseconds, ArrowTimeUnit::Millisecond) => {
            LeafConversion::ScaleInt64Div(1_000_000)
        }
        (ParquetTimeUnit::Nanoseconds, ArrowTimeUnit::Second) => {
            LeafConversion::ScaleInt64Div(1_000_000_000)
        }
        (ParquetTimeUnit::Milliseconds, ArrowTimeUnit::Microsecond)
        | (ParquetTimeUnit::Microseconds, ArrowTimeUnit::Nanosecond) => {
            LeafConversion::ScaleInt64Mul(1_000)
        }
        (ParquetTimeUnit::Milliseconds, ArrowTimeUnit::Nanosecond) => {
            LeafConversion::ScaleInt64Mul(1_000_000)
        }
        _ => LeafConversion::Identity,
    }
}

fn resolve_int96_mapping(
    arrow_type: &DataType,
    field_name: &str,
) -> Result<(BinaryLayout, bool, LeafConversion), ArrowError> {
    let DataType::Timestamp(unit, _) = arrow_type else {
        return Err(ArrowError::IncompatibleSchema {
            field: field_name.to_owned(),
            arrow_type: arrow_type.clone(),
            reason: format!("cannot map Parquet INT96 to Arrow {arrow_type}"),
        });
    };
    let conv = match unit {
        ArrowTimeUnit::Nanosecond => LeafConversion::Identity,
        ArrowTimeUnit::Microsecond => LeafConversion::ScaleInt64Div(1_000),
        ArrowTimeUnit::Millisecond => LeafConversion::ScaleInt64Div(1_000_000),
        ArrowTimeUnit::Second => LeafConversion::ScaleInt64Div(1_000_000_000),
    };
    Ok((BinaryLayout::Offsets32, false, conv))
}

fn resolve_wide_decimal_mapping(
    node: Node<'_>,
    physical: PhysicalType,
    precision: i32,
    arrow_type: &DataType,
    field_name: &str,
) -> Result<(BinaryLayout, bool, LeafConversion), ArrowError> {
    match arrow_type {
        DataType::Decimal128(p, s)
            if (1..=38).contains(&precision) && decimal_compatible(node, *p, *s, 38) =>
        {
            Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
        }
        DataType::Decimal32(p, s)
            if (1..=9).contains(&precision) && decimal_compatible(node, *p, *s, 9) =>
        {
            Ok((
                BinaryLayout::Offsets32,
                false,
                LeafConversion::Decimal128ToDecimal32,
            ))
        }
        DataType::Decimal64(p, s)
            if (1..=18).contains(&precision) && decimal_compatible(node, *p, *s, 18) =>
        {
            Ok((
                BinaryLayout::Offsets32,
                false,
                LeafConversion::Decimal128ToDecimal64,
            ))
        }
        DataType::Decimal256(p, s)
            if (1..=38).contains(&precision) && decimal_compatible(node, *p, *s, 76) =>
        {
            Ok((
                BinaryLayout::Offsets32,
                false,
                LeafConversion::Decimal128ToDecimal256,
            ))
        }
        DataType::Decimal256(p, s)
            if (39..=76).contains(&precision) && decimal_compatible(node, *p, *s, 76) =>
        {
            Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
        }
        _ => Err(incompat_leaf(node, physical, arrow_type, field_name)),
    }
}

fn resolve_byte_array_mapping(
    node: Node<'_>,
    arrow_type: &DataType,
    field_name: &str,
) -> Result<(BinaryLayout, bool, LeafConversion), ArrowError> {
    // `parkay` converts `BYTE_ARRAY` with `LogicalType::Decimal` into fixed-width 16-byte
    // (`precision <= 38`) or 32-byte (`39..=76`) integers, not variable-width bytes.
    if let Some(LogicalType::Decimal { precision, .. }) = node.logical_type() {
        return resolve_wide_decimal_mapping(
            node,
            PhysicalType::ByteArray,
            precision,
            arrow_type,
            field_name,
        );
    }
    match arrow_type {
        DataType::Utf8 => Ok((BinaryLayout::Offsets32, true, LeafConversion::Identity)),
        DataType::LargeUtf8 => Ok((BinaryLayout::Offsets64, true, LeafConversion::Identity)),
        DataType::Utf8View => Ok((BinaryLayout::View, true, LeafConversion::Identity)),
        DataType::Binary => Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity)),
        DataType::LargeBinary => Ok((BinaryLayout::Offsets64, false, LeafConversion::Identity)),
        DataType::BinaryView => Ok((BinaryLayout::View, false, LeafConversion::Identity)),
        _ => Err(incompat_leaf(
            node,
            PhysicalType::ByteArray,
            arrow_type,
            field_name,
        )),
    }
}

fn resolve_flba_mapping(
    node: Node<'_>,
    arrow_type: &DataType,
    field_name: &str,
) -> Result<(BinaryLayout, bool, LeafConversion), ArrowError> {
    let incompat = |reason: &str| ArrowError::IncompatibleSchema {
        field: field_name.to_owned(),
        arrow_type: arrow_type.clone(),
        reason: reason.to_owned(),
    };
    // `parkay` converts `FLBA` with `LogicalType::Decimal` into 16-byte (`precision <= 38`)
    // or 32-byte (`39..=76`) integers, never raw FLBA bytes.
    if let Some(LogicalType::Decimal { precision, .. }) = node.logical_type() {
        return resolve_wide_decimal_mapping(
            node,
            PhysicalType::FixedLenByteArray,
            precision,
            arrow_type,
            field_name,
        );
    }
    match arrow_type {
        DataType::FixedSizeBinary(expected) => {
            if node.type_length().and_then(|w| i32::try_from(w).ok()) == Some(*expected) {
                Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
            } else {
                Err(incompat(&format!(
                    "FIXED_LEN_BYTE_ARRAY width {:?} does not match FixedSizeBinary({expected})",
                    node.type_length()
                )))
            }
        }
        DataType::Float16 => {
            if node.type_length() == Some(2) {
                Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
            } else {
                Err(incompat("Float16 requires FIXED_LEN_BYTE_ARRAY(2)"))
            }
        }
        DataType::Interval(unit) => {
            if node.type_length() != Some(12) {
                return Err(incompat("Interval requires FIXED_LEN_BYTE_ARRAY(12)"));
            }
            let conv = match unit {
                IntervalUnit::YearMonth => LeafConversion::IntervalFlba12ToYearMonth,
                IntervalUnit::DayTime => LeafConversion::IntervalFlba12ToDayTime,
                IntervalUnit::MonthDayNano => LeafConversion::IntervalFlba12ToMonthDayNano,
            };
            Ok((BinaryLayout::Offsets32, false, conv))
        }
        _ => Err(incompat_leaf(
            node,
            PhysicalType::FixedLenByteArray,
            arrow_type,
            field_name,
        )),
    }
}

/// Returns the `leaf_id` of the first leaf inside `plans`, if any.
pub(crate) fn first_leaf_id(plans: &[FieldPlan]) -> Option<usize> {
    for plan in plans {
        if let Some(id) = first_leaf_in_plan(plan) {
            return Some(id);
        }
    }
    None
}

fn first_leaf_in_plan(plan: &FieldPlan) -> Option<usize> {
    match plan {
        FieldPlan::Leaf { leaf_id, .. } => Some(*leaf_id),
        FieldPlan::Null { leaf_id, .. } => *leaf_id,
        FieldPlan::Struct { children, .. } => first_leaf_id(children),
        FieldPlan::List { item, .. } | FieldPlan::FixedSizeList { item, .. } => {
            first_leaf_in_plan(item)
        }
        FieldPlan::Map { key, value, .. } => {
            first_leaf_in_plan(key).or_else(|| first_leaf_in_plan(value))
        }
    }
}
