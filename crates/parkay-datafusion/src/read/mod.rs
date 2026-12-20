//! `DataFusion` Parquet scan & reading subsystems.

pub(crate) mod access_plan;
pub(crate) mod cache;
pub(crate) mod coercion;
pub(crate) mod filter;
pub(crate) mod metrics;
pub(crate) mod morsel;
pub(crate) mod projection;
pub(crate) mod pruning;
pub(crate) mod reader;
pub(crate) mod source;
pub(crate) mod stats;
pub(crate) mod virtual_column;

pub use access_plan::{ParkayAccessPlan, RowGroupAccess};
pub use metrics::ParkayFileMetrics;
#[cfg(feature = "encryption")]
pub use reader::ParkayEncryptionFactory;
pub use reader::{
    DefaultParkayFileReaderFactory, ObjectStoreReader, ParkayFileReaderFactory,
    ParkayFileSchemaProvider,
};
pub use source::ParkaySource;
pub use virtual_column::{
    ParkayVirtualColumn, ROW_GROUP_INDEX_EXTENSION_NAME, ROW_NUMBER_EXTENSION_NAME,
};
