//! Sans-I/O row-group decoder producing Apache Arrow [`RecordBatch`]es directly from
//! caller-supplied column-chunk bytes.

use std::ops::Range;
use std::sync::Arc;

use arrow_array::{ArrayRef, NullArray, RecordBatch};
use arrow_schema::{DataType, SchemaRef};
use parkay::Limits;
use parkay::column::{Chunk, ChunkBytes, Codecs, ColumnReader, RowSelection};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Request, Schema as ParquetSchema,
};

use crate::ArrowError;
use crate::array::dict::{
    LoadedDictionary, decode_dictionary_batch, decode_fallback_dictionary_batch, load_dictionary,
};
use crate::array::leaf::{BatchWindow, DecodedLeaf, decode_leaf_batch};
use crate::schema::{ArrowSchemaPlan, DictionaryMode, FieldPlan};
use crate::unchecked;

/// Supplies already-fetched Parquet column chunk bytes to a [`RowGroupDecoder`].
///
/// Implement this for zero-copy in-memory buffers (`&[u8]`, `Bytes`), coalesced I/O
/// fetches, or async/object-store prefetch maps.
pub trait ChunkDataSource {
    /// Returns the fetched bytes covering `column`'s chunk range in the active row group.
    ///
    /// Returning `None` causes [`RowGroupDecoder::next_batch`] to fail with
    /// [`ArrowError::MissingBytes`].
    fn chunk_bytes(&self, column: u32) -> Option<ChunkBytes<'_>>;
}

impl ChunkDataSource for &[u8] {
    #[inline]
    fn chunk_bytes(&self, _column: u32) -> Option<ChunkBytes<'_>> {
        Some(ChunkBytes::new(self, 0))
    }
}

impl ChunkDataSource for Vec<u8> {
    #[inline]
    fn chunk_bytes(&self, _column: u32) -> Option<ChunkBytes<'_>> {
        Some(ChunkBytes::new(self.as_slice(), 0))
    }
}

/// Per-leaf dictionary decoding state inside a [`RowGroupDecoder`].
#[derive(Debug)]
enum LeafDictionary {
    /// Materialized flat values.
    Materialized,
    /// All pages in this chunk are dictionary-encoded: load once via `read_dictionary`,
    /// then read narrow integer codes on each batch.
    Preserved {
        key_type: DataType,
        loaded: Option<LoadedDictionary>,
    },
    /// Schema requires `Dictionary(key_type, V)` on a chunk whose Parquet pages fell back
    /// from dictionary encoding: decode materialized values and dictionary-encode per batch.
    Fallback,
}

/// Per-leaf runtime state inside a [`RowGroupDecoder`].
#[derive(Debug)]
struct LeafRuntime {
    column_index: u32,
    chunk: Chunk,
    reader: ColumnReader,
    dictionary: LeafDictionary,
}

/// Sans-I/O decoder for one row group of a Parquet file.
///
/// Extracts only the projected columns' chunk metadata (`O(projected)` on wide tables),
/// advertises their exact file byte ranges via [`Self::chunk_ranges`], and decodes
/// [`RecordBatch`]es directly into 64-byte-aligned Arrow buffers with zero intermediate
/// copies.
#[derive(Debug)]
pub struct RowGroupDecoder {
    plan: Arc<ArrowSchemaPlan>,
    parquet_schema: Arc<ParquetSchema>,
    leaves: Vec<LeafRuntime>,
    codecs: Codecs,
    row_group_rows: u64,
    rows_read: u64,
    selection: Option<Vec<u8>>,
}

impl RowGroupDecoder {
    /// Prepares a decoder for `row_group` under `plan`.
    ///
    /// # Errors
    ///
    /// Returns an error if `row_group` is out of range, metadata extraction fails, or
    /// any projected chunk cannot be opened.
    pub fn try_new(
        plan: Arc<ArrowSchemaPlan>,
        parquet_schema: Arc<ParquetSchema>,
        metadata: &Metadata,
        row_group: usize,
        limits: &Limits,
    ) -> Result<Self, ArrowError> {
        let rg_count = metadata.row_group_count() as usize;
        let Ok(rg_u32) = u32::try_from(row_group) else {
            return Err(ArrowError::InvalidRowGroup {
                index: row_group,
                row_group_count: rg_count,
            });
        };
        let Some(row_group_rows) = metadata.row_group_row_count(rg_u32) else {
            return Err(ArrowError::InvalidRowGroup {
                index: row_group,
                row_group_count: rg_count,
            });
        };

        let leaf_cols = plan.leaf_columns();
        let mut facts = ChunkFacts::new();
        if !leaf_cols.is_empty() {
            let request = Request::new(Columns::Indices(leaf_cols), rg_u32..rg_u32 + 1)
                .with_location()
                .with_data_page_encodings();
            metadata.extract(&request, &mut facts)?;
        }

        let mut leaves = Vec::with_capacity(plan.leaves().len());
        for leaf_plan in plan.leaves() {
            let Ok(col_pos) = leaf_cols.binary_search(&leaf_plan.column_index) else {
                return Err(ArrowError::InvalidProjection {
                    reason: format!("missing column {} in leaf_columns", leaf_plan.column_index),
                });
            };
            let slot = ChunkSlot {
                row_group: 0,
                column: col_pos as u32,
            };
            let Some(location) = facts.location(slot) else {
                return Err(ArrowError::InvalidProjection {
                    reason: format!(
                        "missing chunk location for row group {row_group}, column {}",
                        leaf_plan.column_index
                    ),
                });
            };
            let Some(col_node) = parquet_schema.column(leaf_plan.column_index) else {
                return Err(ArrowError::InvalidProjection {
                    reason: format!("missing schema node for column {}", leaf_plan.column_index),
                });
            };
            let chunk = Chunk::new(col_node, location)?;
            let (read_options, dictionary) = match &leaf_plan.dictionary_mode {
                DictionaryMode::SchemaDictionary(key_type) => {
                    if chunk.is_dictionary_encoded() {
                        (
                            leaf_plan.read_options.with_dictionary_codes(true),
                            LeafDictionary::Preserved {
                                key_type: key_type.clone(),
                                loaded: None,
                            },
                        )
                    } else {
                        (leaf_plan.read_options, LeafDictionary::Fallback)
                    }
                }
                DictionaryMode::PreserveIfEncoded => {
                    if chunk.is_dictionary_encoded() {
                        (
                            leaf_plan.read_options.with_dictionary_codes(true),
                            LeafDictionary::Preserved {
                                key_type: DataType::Int32,
                                loaded: None,
                            },
                        )
                    } else {
                        (leaf_plan.read_options, LeafDictionary::Materialized)
                    }
                }
                DictionaryMode::Materialize => {
                    (leaf_plan.read_options, LeafDictionary::Materialized)
                }
            };
            let mut reader = ColumnReader::new();
            reader.begin(&chunk, limits, read_options);
            leaves.push(LeafRuntime {
                column_index: leaf_plan.column_index,
                chunk,
                reader,
                dictionary,
            });
        }

        Ok(Self {
            plan,
            parquet_schema,
            leaves,
            codecs: Codecs::new(),
            row_group_rows,
            rows_read: 0,
            selection: None,
        })
    }

    /// Attaches an LSB-first row-selection bitmask covering all [`Self::row_group_rows`]
    /// rows of this row group.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidRowSelection`] if the bitmask is too short or the
    /// row group exceeds `u32::MAX` rows.
    pub fn with_row_selection(mut self, bitmask: Vec<u8>) -> Result<Self, ArrowError> {
        let Ok(rows_u32) = u32::try_from(self.row_group_rows) else {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!(
                    "row group row count {} exceeds u32::MAX",
                    self.row_group_rows
                ),
            });
        };
        let _ = RowSelection::new(&bitmask, rows_u32)?;
        self.selection = Some(bitmask);
        Ok(self)
    }

    /// The resolved Arrow [`SchemaRef`] of batches emitted by this decoder.
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.plan.arrow_schema()
    }

    /// Total rows in this row group.
    #[must_use]
    pub const fn row_group_rows(&self) -> u64 {
        self.row_group_rows
    }

    /// Remaining rows not yet decoded in this row group.
    #[must_use]
    pub const fn remaining_rows(&self) -> u64 {
        self.row_group_rows.saturating_sub(self.rows_read)
    }

    /// Exact file byte ranges of every projected column chunk in this row group.
    pub fn chunk_ranges(&self) -> impl Iterator<Item = (u32, Range<u64>)> + '_ {
        self.leaves
            .iter()
            .map(|leaf| (leaf.column_index, leaf.chunk.byte_range()))
    }

    /// Decodes the next [`RecordBatch`] of up to `batch_size` rows from `source`.
    ///
    /// Returns `Ok(None)` when every row in the row group has been consumed.
    ///
    /// # Errors
    ///
    /// Returns an error if `source` is missing bytes for a projected column, if Parquet
    /// decoding fails, or if Arrow batch construction fails.
    pub fn next_batch(
        &mut self,
        source: &impl ChunkDataSource,
        batch_size: usize,
    ) -> Result<Option<RecordBatch>, ArrowError> {
        let batch_cap = batch_size.max(1);
        loop {
            let remaining = self.remaining_rows();
            if remaining == 0 {
                return Ok(None);
            }
            let step_rows = remaining.min(batch_cap as u64).min(u64::from(u32::MAX)) as u32;
            let row_offset = self.rows_read;

            let batch_selection = if let Some(ref mask) = self.selection {
                let total_u32 = self.row_group_rows as u32;
                let full = RowSelection::new(mask, total_u32)?;
                let sub = full.slice(row_offset as u32, step_rows);
                if sub.is_none_or(|s| !s.any_selected()) {
                    // Fast skip: no rows selected in this window.
                    self.skip_leaves(source, step_rows)?;
                    self.rows_read += u64::from(step_rows);
                    continue;
                }
                sub
            } else {
                None
            };

            let mut decoded_leaves: Vec<DecodedLeaf> = Vec::with_capacity(self.leaves.len());
            for (rt, leaf_plan) in self.leaves.iter_mut().zip(self.plan.leaves()) {
                let Some(bytes) = source.chunk_bytes(rt.column_index) else {
                    let range = rt.chunk.byte_range();
                    return Err(ArrowError::MissingBytes {
                        column: rt.column_index,
                        start: range.start,
                        end: range.end,
                    });
                };
                let window = BatchWindow {
                    batch_rows: step_rows,
                    selection: batch_selection,
                };
                let decoded = match &mut rt.dictionary {
                    LeafDictionary::Materialized => decode_leaf_batch(
                        &mut rt.reader,
                        &rt.chunk,
                        bytes,
                        &mut self.codecs,
                        &self.parquet_schema,
                        leaf_plan,
                        window,
                    )?,
                    LeafDictionary::Preserved { key_type, loaded } => {
                        let dict = if let Some(existing) = loaded {
                            existing
                        } else {
                            let loaded_dict = load_dictionary(
                                &mut rt.reader,
                                &rt.chunk,
                                bytes,
                                &mut self.codecs,
                                leaf_plan,
                            )?;
                            loaded.insert(loaded_dict)
                        };
                        decode_dictionary_batch(
                            &mut rt.reader,
                            bytes,
                            &mut self.codecs,
                            &self.parquet_schema,
                            leaf_plan,
                            (dict, key_type),
                            window,
                        )?
                    }
                    LeafDictionary::Fallback => decode_fallback_dictionary_batch(
                        &mut rt.reader,
                        &rt.chunk,
                        bytes,
                        &mut self.codecs,
                        &self.parquet_schema,
                        leaf_plan,
                        window,
                    )?,
                };
                decoded_leaves.push(decoded);
            }

            self.rows_read += u64::from(step_rows);
            let output_rows =
                batch_selection.map_or(step_rows as usize, |sel| sel.selected_count() as usize);
            let columns = assemble_top_level(self.plan.fields(), &decoded_leaves, output_rows)?;
            let batch = unchecked::record_batch(
                Arc::clone(self.plan.arrow_schema()),
                columns,
                output_rows,
            )?;
            return Ok(Some(batch));
        }
    }

    fn skip_leaves(&mut self, source: &impl ChunkDataSource, rows: u32) -> Result<(), ArrowError> {
        for rt in &mut self.leaves {
            let Some(bytes) = source.chunk_bytes(rt.column_index) else {
                let range = rt.chunk.byte_range();
                return Err(ArrowError::MissingBytes {
                    column: rt.column_index,
                    start: range.start,
                    end: range.end,
                });
            };
            let _ = rt.reader.skip(bytes, &mut self.codecs, rows)?;
        }
        Ok(())
    }
}

fn assemble_top_level(
    fields: &[FieldPlan],
    decoded_leaves: &[DecodedLeaf],
    row_count: usize,
) -> Result<Vec<ArrayRef>, ArrowError> {
    let mut columns = Vec::with_capacity(fields.len());
    for field_plan in fields {
        let array = match field_plan {
            FieldPlan::Leaf { leaf_id, .. } => Arc::clone(&decoded_leaves[*leaf_id].array),
            FieldPlan::Null { leaf_id, .. } => {
                if let Some(id) = leaf_id {
                    Arc::clone(&decoded_leaves[*id].array)
                } else {
                    Arc::new(NullArray::new(row_count))
                }
            }
            other => {
                return Err(ArrowError::UnsupportedType {
                    field: other.field().name().clone(),
                    reason: "nested/repeated assembly arrives in Increment 3.5".to_owned(),
                });
            }
        };
        columns.push(array);
    }
    Ok(columns)
}
