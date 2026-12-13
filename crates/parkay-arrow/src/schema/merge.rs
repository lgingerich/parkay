//! Reconciling an Arrow [`Schema`](arrow_schema::Schema) (either decoded from
//! `"ARROW:schema"` or derived from Parquet) against a [`ParquetTree`] and compiling the
//! [`FieldPlan`] / [`LeafPlan`] execution plan.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{
    DataType, Field, FieldRef, Fields, IntervalUnit, Schema as ArrowSchema,
    TimeUnit as ArrowTimeUnit,
};
use parkay::column::{BinaryLayout, ReadOptions};
use parkay::metadata::Node;
use parkay::types::{LogicalType, PhysicalType, Repetition, TimeUnit as ParquetTimeUnit};

use super::parquet::{
    ListLayout, ParquetTree, arrow_field_id, classify_list_group, classify_map_group,
    parquet_node_to_arrow_field,
};
use super::{
    AncestorPlan, AncestorPlanKind, ArrowSchemaOptions, DictionaryMode, DictionaryPolicy,
    FieldPlan, LeafConversion, LeafPlan,
};
use crate::ArrowError;

/// Internal builder collecting leaves and ancestor slots while walking the schema tree.
pub(crate) struct PlanCompiler<'a> {
    tree: &'a ParquetTree<'a>,
    options: ArrowSchemaOptions,
    leaves: Vec<LeafPlan>,
    next_ancestor_id: usize,
}

impl<'a> PlanCompiler<'a> {
    pub(crate) fn new(tree: &'a ParquetTree<'a>, options: ArrowSchemaOptions) -> Self {
        Self {
            tree,
            options,
            leaves: Vec::new(),
            next_ancestor_id: 0,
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
                fields.push(field);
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

    fn alloc_ancestor_id(&mut self) -> usize {
        let id = self.next_ancestor_id;
        self.next_ancestor_id += 1;
        id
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
                out_fields.push(effective_field);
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
                    validity_ancestor: None,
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
            return Arc::new(
                Field::new(field.name(), (**value_type).clone(), field.is_nullable())
                    .with_metadata(field.metadata().clone()),
            );
        }
        Arc::clone(field)
    }

    fn compile_node(
        &mut self,
        node_idx: u32,
        arrow_field: &FieldRef,
        depth: u16,
    ) -> Result<FieldPlan, ArrowError> {
        if usize::from(depth) > usize::from(u8::MAX) + 1 {
            return Err(ArrowError::UnsupportedType {
                field: arrow_field.name().clone(),
                reason: "schema nesting depth exceeds maximum".to_owned(),
            });
        }
        match arrow_field.data_type() {
            DataType::Struct(child_fields) => {
                self.compile_struct(node_idx, arrow_field, child_fields, depth)
            }
            DataType::List(item_field) => {
                self.compile_list(node_idx, arrow_field, item_field, false, false, depth)
            }
            DataType::LargeList(item_field) => {
                self.compile_list(node_idx, arrow_field, item_field, true, false, depth)
            }
            DataType::ListView(item_field) => {
                self.compile_list(node_idx, arrow_field, item_field, false, true, depth)
            }
            DataType::LargeListView(item_field) => {
                self.compile_list(node_idx, arrow_field, item_field, true, true, depth)
            }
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
                leaf_id,
                column_index: col_idx,
                node_index: node_idx,
                data_type: DataType::Null,
                nullable: true,
                read_options: ReadOptions::new()
                    .with_verify_checksums(self.options.verify_checksums()),
                dictionary_mode: DictionaryMode::Materialize,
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
        let rebuilt_field = Arc::new(
            Field::new(
                arrow_field.name(),
                DataType::Struct(matched_fields),
                arrow_field.is_nullable(),
            )
            .with_metadata(arrow_field.metadata().clone()),
        );
        let node = self.tree.node(node_idx);
        let needs_validity = node.repetition() == Some(Repetition::Optional);
        let validity_ancestor = if needs_validity {
            let id = self.alloc_ancestor_id();
            let attached = attach_ancestor_to_first_leaf(
                &mut self.leaves,
                &child_plans,
                AncestorPlan {
                    ancestor_id: id,
                    node_index: node_idx,
                    kind: AncestorPlanKind::Validity,
                },
            );
            attached.then_some(id)
        } else {
            None
        };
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
        large: bool,
        view: bool,
        depth: u16,
    ) -> Result<FieldPlan, ArrowError> {
        let (repeated_node, item_plan) =
            self.compile_list_body(node_idx, arrow_field, item_field, depth)?;
        let offsets_id = self.alloc_ancestor_id();
        let offsets_kind = if large {
            AncestorPlanKind::Offsets64
        } else {
            AncestorPlanKind::Offsets32
        };
        if !attach_ancestor_to_first_leaf(
            &mut self.leaves,
            std::slice::from_ref(&item_plan),
            AncestorPlan {
                ancestor_id: offsets_id,
                node_index: repeated_node,
                kind: offsets_kind,
            },
        ) {
            return Err(ArrowError::UnsupportedType {
                field: arrow_field.name().clone(),
                reason: "list element subtree contains no Parquet leaf columns".to_owned(),
            });
        }
        let outer_node = self.tree.node(node_idx);
        let needs_validity = outer_node.repetition() == Some(Repetition::Optional);
        let validity_ancestor = if needs_validity {
            let id = self.alloc_ancestor_id();
            let attached = attach_ancestor_to_first_leaf(
                &mut self.leaves,
                std::slice::from_ref(&item_plan),
                AncestorPlan {
                    ancestor_id: id,
                    node_index: node_idx,
                    kind: AncestorPlanKind::Validity,
                },
            );
            attached.then_some(id)
        } else {
            None
        };
        Ok(FieldPlan::List {
            field: Arc::clone(arrow_field),
            item: Box::new(item_plan),
            offsets_ancestor: offsets_id,
            validity_ancestor,
            large,
            view,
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
        let offsets_id = self.alloc_ancestor_id();
        if !attach_ancestor_to_first_leaf(
            &mut self.leaves,
            std::slice::from_ref(&item_plan),
            AncestorPlan {
                ancestor_id: offsets_id,
                node_index: repeated_node,
                kind: AncestorPlanKind::Offsets32,
            },
        ) {
            return Err(ArrowError::UnsupportedType {
                field: arrow_field.name().clone(),
                reason: "FixedSizeList element subtree contains no Parquet leaf columns".to_owned(),
            });
        }
        let outer_node = self.tree.node(node_idx);
        let needs_validity = outer_node.repetition() == Some(Repetition::Optional);
        let validity_ancestor = if needs_validity {
            let id = self.alloc_ancestor_id();
            let attached = attach_ancestor_to_first_leaf(
                &mut self.leaves,
                std::slice::from_ref(&item_plan),
                AncestorPlan {
                    ancestor_id: id,
                    node_index: node_idx,
                    kind: AncestorPlanKind::Validity,
                },
            );
            attached.then_some(id)
        } else {
            None
        };
        Ok(FieldPlan::FixedSizeList {
            field: Arc::clone(arrow_field),
            item: Box::new(item_plan),
            size,
            offsets_ancestor: offsets_id,
            validity_ancestor,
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
                self.compile_leaf(node_idx, &effective_item)?
            } else if let DataType::Struct(sub_fields) = effective_item.data_type() {
                let (matched, children) = self.match_struct_children(
                    effective_item.name(),
                    self.tree.children(node_idx),
                    sub_fields,
                    depth + 1,
                )?;
                FieldPlan::Struct {
                    field: Arc::new(
                        Field::new(
                            effective_item.name(),
                            DataType::Struct(matched),
                            effective_item.is_nullable(),
                        )
                        .with_metadata(effective_item.metadata().clone()),
                    ),
                    children,
                    validity_ancestor: None,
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
                    field: Arc::new(
                        Field::new(
                            effective_item.name(),
                            DataType::Struct(matched),
                            effective_item.is_nullable(),
                        )
                        .with_metadata(effective_item.metadata().clone()),
                    ),
                    children,
                    validity_ancestor: None,
                    parquet_node: Some(repeated_node),
                };
                Ok((repeated_node, item_plan))
            }
            ListLayout::OneLevel { repeated_node } => {
                let item_plan = self.compile_leaf(repeated_node, &effective_item)?;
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
        let Some((entries_idx, key_idx, val_idx)) = classify_map_group(self.tree, node_idx) else {
            return Err(ArrowError::IncompatibleSchema {
                field: arrow_field.name().clone(),
                arrow_type: arrow_field.data_type().clone(),
                reason: "Parquet node is not a valid MAP group".to_owned(),
            });
        };
        let key_field = self.apply_policy_to_field(&entry_fields[0]);
        let val_field = self.apply_policy_to_field(&entry_fields[1]);
        let key_plan = self.compile_node(key_idx, &key_field, depth + 1)?;
        let val_plan = self.compile_node(val_idx, &val_field, depth + 1)?;

        let offsets_id = self.alloc_ancestor_id();
        let entry_slice = [key_plan, val_plan];
        if !attach_ancestor_to_first_leaf(
            &mut self.leaves,
            &entry_slice,
            AncestorPlan {
                ancestor_id: offsets_id,
                node_index: entries_idx,
                kind: AncestorPlanKind::Offsets32,
            },
        ) {
            return Err(ArrowError::UnsupportedType {
                field: arrow_field.name().clone(),
                reason: "Map entries contain no Parquet leaf columns".to_owned(),
            });
        }
        let outer_node = self.tree.node(node_idx);
        let needs_validity = outer_node.repetition() == Some(Repetition::Optional);
        let validity_ancestor = if needs_validity {
            let id = self.alloc_ancestor_id();
            let attached = attach_ancestor_to_first_leaf(
                &mut self.leaves,
                &entry_slice,
                AncestorPlan {
                    ancestor_id: id,
                    node_index: node_idx,
                    kind: AncestorPlanKind::Validity,
                },
            );
            attached.then_some(id)
        } else {
            None
        };
        let [map_key_plan, map_val_plan] = entry_slice;
        Ok(FieldPlan::Map {
            field: Arc::clone(arrow_field),
            entries_field: Arc::clone(entries_field),
            key: Box::new(map_key_plan),
            value: Box::new(map_val_plan),
            offsets_ancestor: offsets_id,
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
        let (value_type, dictionary_mode) = match arrow_field.data_type() {
            DataType::Dictionary(key_type, val_type) => {
                validate_dictionary_key(arrow_field.name(), key_type)?;
                (
                    (**val_type).clone(),
                    DictionaryMode::SchemaDictionary((**key_type).clone()),
                )
            }
            other => {
                let mode = match self.options.dictionary_policy() {
                    DictionaryPolicy::Preserve => DictionaryMode::PreserveIfEncoded,
                    DictionaryPolicy::FollowSchema | DictionaryPolicy::Materialize => {
                        DictionaryMode::Materialize
                    }
                };
                (other.clone(), mode)
            }
        };

        let (binary_layout, validate_utf8, conversion) =
            resolve_leaf_mapping(node, &value_type, arrow_field.name())?;

        let read_options = ReadOptions::new()
            .with_verify_checksums(self.options.verify_checksums())
            .with_validate_utf8(validate_utf8)
            .with_binary_layout(binary_layout);

        let nullable = node.repetition() == Some(Repetition::Optional);
        let leaf_id = self.leaves.len();
        self.leaves.push(LeafPlan {
            leaf_id,
            column_index: col_idx,
            node_index: node_idx,
            data_type: arrow_field.data_type().clone(),
            nullable,
            read_options,
            dictionary_mode,
            conversion,
            ancestors: Vec::new(),
        });
        Ok(FieldPlan::Leaf {
            field: Arc::clone(arrow_field),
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
    let conv = match arrow_type {
        DataType::Int8 | DataType::UInt8 => {
            if matches!(
                node.logical_type(),
                Some(LogicalType::Integer { bit_width: 8, .. })
            ) {
                LeafConversion::Identity
            } else {
                LeafConversion::Int32ToNarrow1
            }
        }
        DataType::Int16 | DataType::UInt16 => {
            if matches!(
                node.logical_type(),
                Some(LogicalType::Integer { bit_width: 16, .. })
            ) {
                LeafConversion::Identity
            } else {
                LeafConversion::Int32ToNarrow2
            }
        }
        DataType::Int32
        | DataType::UInt32
        | DataType::Date32
        | DataType::Time32(ArrowTimeUnit::Second | ArrowTimeUnit::Millisecond)
        | DataType::Decimal32(_, _) => LeafConversion::Identity,
        DataType::Date64 => LeafConversion::Int32ToDate64,
        DataType::Decimal64(_, _) => LeafConversion::Int32ToDecimal64,
        DataType::Decimal128(_, _) => LeafConversion::Int32ToDecimal128,
        _ => {
            return Err(incompat_leaf(
                node,
                PhysicalType::Int32,
                arrow_type,
                field_name,
            ));
        }
    };
    Ok((BinaryLayout::Offsets32, false, conv))
}

fn resolve_int64_mapping(
    node: Node<'_>,
    arrow_type: &DataType,
    field_name: &str,
) -> Result<(BinaryLayout, bool, LeafConversion), ArrowError> {
    let conv = match arrow_type {
        DataType::Int64
        | DataType::UInt64
        | DataType::Date64
        | DataType::Time64(ArrowTimeUnit::Microsecond | ArrowTimeUnit::Nanosecond)
        | DataType::Duration(_)
        | DataType::Decimal64(_, _) => LeafConversion::Identity,
        DataType::Timestamp(arrow_unit, _) => match (node.logical_type(), *arrow_unit) {
            (
                Some(LogicalType::Timestamp {
                    unit: ParquetTimeUnit::Milliseconds,
                    ..
                }),
                ArrowTimeUnit::Second,
            ) => LeafConversion::ScaleInt64Div(1_000),
            (
                Some(LogicalType::Timestamp {
                    unit: ParquetTimeUnit::Microseconds,
                    ..
                }),
                ArrowTimeUnit::Second,
            ) => LeafConversion::ScaleInt64Div(1_000_000),
            (
                Some(LogicalType::Timestamp {
                    unit: ParquetTimeUnit::Nanoseconds,
                    ..
                }),
                ArrowTimeUnit::Second,
            ) => LeafConversion::ScaleInt64Div(1_000_000_000),
            _ => LeafConversion::Identity,
        },
        DataType::Decimal128(_, _) => LeafConversion::Int64ToDecimal128,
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

fn resolve_byte_array_mapping(
    node: Node<'_>,
    arrow_type: &DataType,
    field_name: &str,
) -> Result<(BinaryLayout, bool, LeafConversion), ArrowError> {
    match arrow_type {
        DataType::Utf8 => Ok((BinaryLayout::Offsets32, true, LeafConversion::Identity)),
        DataType::LargeUtf8 => Ok((BinaryLayout::Offsets64, true, LeafConversion::Identity)),
        DataType::Utf8View => Ok((BinaryLayout::View, true, LeafConversion::Identity)),
        DataType::Binary => Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity)),
        DataType::LargeBinary => Ok((BinaryLayout::Offsets64, false, LeafConversion::Identity)),
        DataType::BinaryView => Ok((BinaryLayout::View, false, LeafConversion::Identity)),
        DataType::Decimal128(p, _)
            if matches!(node.logical_type(), Some(LogicalType::Decimal { .. })) && *p <= 38 =>
        {
            Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
        }
        DataType::Decimal256(p, _)
            if matches!(node.logical_type(), Some(LogicalType::Decimal { .. })) && *p <= 76 =>
        {
            Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
        }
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
        DataType::Decimal128(p, _)
            if matches!(node.logical_type(), Some(LogicalType::Decimal { .. })) && *p <= 38 =>
        {
            Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
        }
        DataType::Decimal256(p, _)
            if matches!(node.logical_type(), Some(LogicalType::Decimal { .. })) && *p <= 76 =>
        {
            Ok((BinaryLayout::Offsets32, false, LeafConversion::Identity))
        }
        DataType::Decimal32(p, _)
            if matches!(node.logical_type(), Some(LogicalType::Decimal { .. })) && *p <= 9 =>
        {
            Ok((
                BinaryLayout::Offsets32,
                false,
                LeafConversion::Decimal128ToDecimal32,
            ))
        }
        DataType::Decimal64(p, _)
            if matches!(node.logical_type(), Some(LogicalType::Decimal { .. })) && *p <= 18 =>
        {
            Ok((
                BinaryLayout::Offsets32,
                false,
                LeafConversion::Decimal128ToDecimal64,
            ))
        }
        _ => Err(incompat_leaf(
            node,
            PhysicalType::FixedLenByteArray,
            arrow_type,
            field_name,
        )),
    }
}

/// Finds the first leaf in `plans` and attaches `ancestor` to it, returning `true` if a
/// driver leaf was found.
pub(crate) fn attach_ancestor_to_first_leaf(
    leaves: &mut [LeafPlan],
    plans: &[FieldPlan],
    ancestor: AncestorPlan,
) -> bool {
    if let Some(leaf_id) = first_leaf_in_plans(plans) {
        leaves[leaf_id].ancestors.push(ancestor);
        true
    } else {
        false
    }
}

fn first_leaf_in_plans(plans: &[FieldPlan]) -> Option<usize> {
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
        FieldPlan::Struct { children, .. } => first_leaf_in_plans(children),
        FieldPlan::List { item, .. } | FieldPlan::FixedSizeList { item, .. } => {
            first_leaf_in_plan(item)
        }
        FieldPlan::Map { key, value, .. } => {
            first_leaf_in_plan(key).or_else(|| first_leaf_in_plan(value))
        }
    }
}
