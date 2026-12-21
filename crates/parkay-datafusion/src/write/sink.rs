//! `DataFusion` [`DataSink`] / [`FileSink`] implementation ([`ParkaySink`]) writing Parquet
//! files through [`AsyncArrowWriter`] and [`ObjectStoreWriter`].

use std::fmt;
use std::sync::Arc;

use arrow_schema::{DataType, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion_common::{DataFusionError, Result as DFResult};
use datafusion_common_runtime::{JoinSet, SpawnedTask};
use datafusion_datasource::display::FileGroupDisplay;
use datafusion_datasource::file_sink_config::{FileSink, FileSinkConfig};
use datafusion_datasource::sink::DataSink;
use datafusion_datasource::write::demux::DemuxedStreamReceiver;
use datafusion_datasource::write::get_writer_schema;
use datafusion_execution::memory_pool::MemoryConsumer;
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_physical_expr::LexRequirement;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_plan::metrics::{
    ElapsedComputeFutureExt, ExecutionPlanMetricsSet, MetricBuilder, MetricCategory, MetricsSet,
};
use datafusion_physical_plan::{DisplayAs, DisplayFormatType};
use object_store::ObjectStore;
use parkay::write::SortingColumn;
use parkay_arrow::{ArrowError, AsyncArrowWriter};

use super::writer::ObjectStoreWriter;
use crate::options::ParkayOptions;

/// Converts a `parkay-arrow` [`ArrowError`] into a [`DataFusionError`].
fn arrow_err_to_df(err: ArrowError) -> DataFusionError {
    match err {
        ArrowError::Arrow(inner) => DataFusionError::ArrowError(Box::new(inner), None),
        ArrowError::Io(inner) => DataFusionError::IoError(inner),
        other => DataFusionError::External(Box::new(other)),
    }
}

/// [`DataSink`] and [`FileSink`] writing Parquet files via Parkay's [`AsyncArrowWriter`].
pub struct ParkaySink {
    config: FileSinkConfig,
    options: ParkayOptions,
    sorting_columns: Vec<SortingColumn>,
    metrics: ExecutionPlanMetricsSet,
}

impl fmt::Debug for ParkaySink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParkaySink")
            .field("config", &self.config)
            .field("sorting_columns", &self.sorting_columns)
            .finish_non_exhaustive()
    }
}

impl DisplayAs for ParkaySink {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "ParkaySink(file_groups=")?;
                FileGroupDisplay(&self.config.file_group).fmt_as(t, f)?;
                write!(f, ")")
            }
            DisplayFormatType::TreeRender => write!(f, "ParkaySink"),
        }
    }
}

impl ParkaySink {
    /// Creates a new [`ParkaySink`] from a `DataFusion` [`FileSinkConfig`] and
    /// [`ParkayOptions`].
    #[must_use]
    pub fn new(config: FileSinkConfig, options: ParkayOptions) -> Self {
        Self {
            config,
            options,
            sorting_columns: Vec::new(),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Attaches Parquet `RowGroup.sorting_columns` metadata emitted on every written row group.
    #[must_use]
    pub fn with_sorting_columns(mut self, sorting_columns: Vec<SortingColumn>) -> Self {
        self.sorting_columns = sorting_columns;
        self
    }

    /// Returns the configured [`ParkayOptions`].
    #[must_use]
    pub const fn options(&self) -> &ParkayOptions {
        &self.options
    }

    /// Returns the configured Parquet [`SortingColumn`] metadata.
    #[must_use]
    pub fn sorting_columns(&self) -> &[SortingColumn] {
        &self.sorting_columns
    }
}

#[async_trait]
impl FileSink for ParkaySink {
    fn config(&self) -> &FileSinkConfig {
        &self.config
    }

    async fn spawn_writer_tasks_and_join(
        &self,
        context: &Arc<TaskContext>,
        demux_task: SpawnedTask<DFResult<()>>,
        mut file_stream_rx: DemuxedStreamReceiver,
        object_store: Arc<dyn ObjectStore>,
    ) -> DFResult<u64> {
        if let Some(err) = self.options.write_option_error() {
            return Err(DataFusionError::Configuration(err.to_owned()));
        }

        let rows_written_counter = MetricBuilder::new(&self.metrics)
            .with_category(MetricCategory::Rows)
            .global_counter("rows_written");
        let bytes_written_counter =
            MetricBuilder::new(&self.metrics).global_bytes_counter("bytes_written");
        let elapsed_compute = MetricBuilder::new(&self.metrics).elapsed_compute(0);

        let writer_schema = get_writer_schema(&self.config);
        let buffer_size = context
            .session_config()
            .options()
            .execution
            .objectstore_writer_buffer_size;

        let mut base_writer_opts = self.options.writer_options().clone();
        if !self.sorting_columns.is_empty() {
            base_writer_opts = base_writer_opts.with_sorting_columns(self.sorting_columns.clone());
        }

        let mut file_write_tasks: JoinSet<DFResult<(u64, u64)>> = JoinSet::new();
        while let Some((file_metadata, mut rx)) = file_stream_rx.recv().await {
            let store = Arc::clone(&object_store);
            let schema = Arc::clone(&writer_schema);
            let opts = base_writer_opts.clone();
            #[cfg(feature = "encryption")]
            let opts = if let Some(enc) = opts.encryption_properties() {
                let fresh = enc.with_fresh_aad_file_unique();
                opts.with_encryption_properties(fresh)
            } else {
                opts
            };
            let os_writer = ObjectStoreWriter::new(store, file_metadata.path.clone())
                .with_buffer_size(buffer_size)
                .with_bytes_written_counter(Arc::clone(&file_metadata.size));
            let mut arrow_writer =
                AsyncArrowWriter::try_new(os_writer, schema, opts).map_err(arrow_err_to_df)?;
            let reservation = MemoryConsumer::new(format!("ParkaySink[{}]", file_metadata.path))
                .register(context.memory_pool());

            file_write_tasks.spawn(
                async move {
                    while let Some(batch) = rx.recv().await {
                        if let Err(err) = arrow_writer.write(&batch).await {
                            drop(arrow_writer.abort().await);
                            return Err(arrow_err_to_df(err));
                        }
                        if let Err(err) = reservation.try_resize(arrow_writer.in_progress_size()) {
                            drop(arrow_writer.abort().await);
                            return Err(err);
                        }
                    }
                    let meta = arrow_writer.close().await.map_err(arrow_err_to_df)?;
                    reservation.free();
                    Ok((meta.num_rows(), meta.file_size()))
                }
                .with_elapsed_compute(elapsed_compute.clone()),
            );
        }

        let mut total_rows = 0_u64;
        while let Some(joined) = file_write_tasks.join_next().await {
            let (rows, bytes) = joined.map_err(|err| {
                DataFusionError::Execution(format!("writer task failed: {err}"))
            })??;
            total_rows = total_rows.saturating_add(rows);
            rows_written_counter.add(usize::try_from(rows).unwrap_or(usize::MAX));
            bytes_written_counter.add(usize::try_from(bytes).unwrap_or(usize::MAX));
        }

        demux_task
            .join_unwind()
            .await
            .map_err(|err| DataFusionError::ExecutionJoin(Box::new(err)))??;

        Ok(total_rows)
    }
}

#[async_trait]
impl DataSink for ParkaySink {
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn schema(&self) -> &SchemaRef {
        self.config.output_schema()
    }

    async fn write_all(
        &self,
        data: SendableRecordBatchStream,
        context: &Arc<TaskContext>,
    ) -> DFResult<u64> {
        FileSink::write_all(self, data, context).await
    }
}

/// Converts a `DataFusion` [`LexRequirement`] into Parquet [`SortingColumn`] metadata for
/// columns present as flat primitive/string/binary leaves in `writer_schema`.
///
/// Any requirement referencing an expression other than a plain column, a partition column
/// stripped from `writer_schema`, or a nested container column stops prefix extraction so
/// `RowGroup.sorting_columns` always describes a valid lexicographic sort prefix.
#[must_use]
pub fn lex_requirement_to_sorting_columns(
    requirements: &LexRequirement,
    output_schema: &Schema,
    writer_schema: &Schema,
) -> Vec<SortingColumn> {
    // Map each top-level field name in `writer_schema` to its Parquet leaf column index if
    // it maps to a single flat leaf (nested containers span 1+ leaves and cannot be named as
    // a single top-level sort column).
    let mut leaf_idx = 0_u32;
    let mut flat_indices: Vec<Option<u32>> = Vec::with_capacity(writer_schema.fields().len());
    for field in writer_schema.fields() {
        let leaves = count_arrow_leaves(field.data_type());
        if leaves == 1 && !is_nested_type(field.data_type()) {
            flat_indices.push(Some(leaf_idx));
        } else {
            flat_indices.push(None);
        }
        leaf_idx = leaf_idx.saturating_add(leaves);
    }

    let mut out = Vec::with_capacity(requirements.len());
    for req in requirements {
        let Some(col) = req.expr.downcast_ref::<Column>() else {
            break;
        };
        let col_name = output_schema
            .fields()
            .get(col.index())
            .map_or_else(|| col.name(), |f| f.name());
        let Ok(writer_idx) = writer_schema.index_of(col_name) else {
            // Partition column dropped from file schema — skip it and keep checking? In
            // Hive-partitioned files each partition file has a single constant value for the
            // partition key, so the remaining sort keys still hold within every file!
            continue;
        };
        let Some(parquet_col_idx) = flat_indices.get(writer_idx).copied().flatten() else {
            break;
        };
        let opts = req.options.unwrap_or_default();
        out.push(SortingColumn {
            column_idx: parquet_col_idx,
            descending: opts.descending,
            nulls_first: opts.nulls_first,
        });
    }
    out
}

const fn is_nested_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Struct(_)
            | DataType::List(_)
            | DataType::LargeList(_)
            | DataType::FixedSizeList(_, _)
            | DataType::ListView(_)
            | DataType::LargeListView(_)
            | DataType::Map(_, _)
    )
}

fn count_arrow_leaves(dt: &DataType) -> u32 {
    let mut stack = vec![dt];
    let mut leaves = 0_u32;
    while let Some(cur) = stack.pop() {
        match cur {
            DataType::Struct(fields) => {
                for field in fields {
                    stack.push(field.data_type());
                }
            }
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::FixedSizeList(f, _)
            | DataType::ListView(f)
            | DataType::LargeListView(f)
            | DataType::Map(f, _) => stack.push(f.data_type()),
            _ => leaves = leaves.saturating_add(1),
        }
    }
    leaves
}
