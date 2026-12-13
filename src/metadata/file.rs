//! [`Metadata`]: what is kept of one file after it is opened, and the accessors that
//! read it.

use super::types::{KeyValue, SortingColumn};
use super::utils::{FooterBuffer, footer_u32};
use super::wire::file_metadata::{
    Footer, RowGroup, StructList, column_order_decode, created_by_decode, sorting_column_decode,
};
use super::wire::key_value::key_value_decode;
use crate::errors::{FooterError, Structure};
use crate::types::ColumnOrder;

/// The metadata of one file: its footer, kept as bytes, and a directory of where each
/// column chunk's metadata is in them.
///
/// What belongs to the file as a whole is decoded when the file is opened and read
/// through the accessors here. What is recorded per column chunk is decoded on request,
/// by [`Metadata::extract`], into storage the caller owns.
///
/// Metadata is immutable and holds no reference to anything else, so it can be kept in a
/// cache and shared between threads, wrapped in whatever the caller shares things with.
#[derive(Debug)]
pub struct Metadata {
    /// The retained footer bytes after any trimmed leading version+schema prefix, paired
    /// with the trimmed prefix length so error offsets stay relative to
    /// [`Self::footer_offset`].
    pub(super) footer: FooterBuffer,
    pub(super) file_size: u64,
    pub(super) footer_offset: u64,
    pub(super) version: i32,
    pub(super) row_count: u64,
    pub(super) column_count: u32,
    /// The footer directory: where each column chunk starts in `footer`, row group by
    /// row group, `column_count` entries for each.
    pub(super) chunk_positions: Box<[u32]>,
    pub(super) row_groups: Box<[RowGroup]>,
    /// Where the writer's name starts in `footer`.
    pub(super) created_by: Option<u32>,
    /// Where the list of column orders starts in `footer`.
    pub(super) column_orders: Option<u32>,
    /// Where the list of key-value pairs starts in `footer`.
    pub(super) key_values: Option<u32>,
}

impl Metadata {
    pub(super) fn new(footer: &[u8], decoded: Footer, file_size: u64, footer_offset: u64) -> Self {
        let footer = FooterBuffer::new(footer, decoded.prefix_len);
        let mut chunk_positions = decoded.chunk_positions;
        let mut row_groups = decoded.row_groups;
        if footer.prefix_len() > 0 {
            for position in &mut chunk_positions {
                *position = footer.relative_offset(*position);
            }
            for row_group in &mut row_groups {
                if row_group.has(RowGroup::HAS_SORTING_COLUMNS) {
                    row_group.sorting_columns = footer.relative_offset(row_group.sorting_columns);
                }
            }
        }
        let rebase = |position: Option<u32>| position.map(|pos| footer.relative_offset(pos));
        Self {
            created_by: rebase(decoded.created_by),
            column_orders: rebase(decoded.column_orders),
            key_values: rebase(decoded.key_value_metadata),
            footer,
            file_size,
            footer_offset,
            version: decoded.version,
            row_count: decoded.row_count,
            column_count: decoded.column_count,
            chunk_positions: chunk_positions.into_boxed_slice(),
            row_groups: row_groups.into_boxed_slice(),
        }
    }

    /// The format version the file states.
    #[must_use]
    pub const fn version(&self) -> i32 {
        self.version
    }

    /// The number of rows in the file, as the footer states it.
    #[must_use]
    pub const fn row_count(&self) -> u64 {
        self.row_count
    }

    /// The number of row groups.
    #[must_use]
    pub fn row_group_count(&self) -> u32 {
        footer_u32(self.row_groups.len())
    }

    /// The number of leaf columns. Every row group has one column chunk for each.
    #[must_use]
    pub const fn column_count(&self) -> u32 {
        self.column_count
    }

    /// The number of rows in a row group. `None` if the file has no such row group.
    #[must_use]
    pub fn row_group_row_count(&self, row_group: u32) -> Option<u64> {
        Some(self.row_groups.get(row_group as usize)?.row_count)
    }

    /// The uncompressed size of a row group's data, as the footer states it. `None` if
    /// the file has no such row group.
    #[must_use]
    pub fn row_group_byte_size(&self, row_group: u32) -> Option<u64> {
        Some(self.row_groups.get(row_group as usize)?.total_byte_size)
    }

    /// Byte offset from the start of the file to the first page of a row group, where the
    /// footer states it. `None` if the file has no such row group or the footer omits it.
    #[must_use]
    pub fn row_group_file_offset(&self, row_group: u32) -> Option<u64> {
        let group = self.row_groups.get(row_group as usize)?;
        group
            .has(RowGroup::HAS_FILE_OFFSET)
            .then_some(group.file_offset)
    }

    /// The compressed size of a row group's data, where the footer states it. `None` if
    /// the file has no such row group or the footer omits it.
    #[must_use]
    pub fn row_group_compressed_size(&self, row_group: u32) -> Option<u64> {
        let group = self.row_groups.get(row_group as usize)?;
        group
            .has(RowGroup::HAS_TOTAL_COMPRESSED_SIZE)
            .then_some(group.total_compressed_size)
    }

    /// The ordinal of a row group in the file, where the footer states it. `None` if the
    /// file has no such row group or the footer omits it.
    #[must_use]
    pub fn row_group_ordinal(&self, row_group: u32) -> Option<i16> {
        let group = self.row_groups.get(row_group as usize)?;
        group.has(RowGroup::HAS_ORDINAL).then_some(group.ordinal)
    }

    /// The sort order of a row group's rows, decoded as they are read. `None` if the
    /// file has no such row group or the row group specifies no sorting columns.
    ///
    /// # Errors
    ///
    /// Returns an error if the sorting-columns list header is malformed. Opening a file
    /// passes over the list without decoding it.
    pub fn row_group_sorting_columns(
        &self,
        row_group: u32,
    ) -> Result<Option<SortingColumns<'_>>, FooterError> {
        let Some(group) = self.row_groups.get(row_group as usize) else {
            return Ok(None);
        };
        if !group.has(RowGroup::HAS_SORTING_COLUMNS) {
            return Ok(None);
        }
        let list = StructList::open(&self.footer, group.sorting_columns, Structure::RowGroup, 4)?;
        Ok(Some(SortingColumns {
            list,
            column_count: self.column_count,
        }))
    }

    /// The name and version of the writer, where the file states it. Decoded from the
    /// footer on each call.
    ///
    /// # Errors
    ///
    /// Returns an error if the name is not valid UTF-8. Opening a file does not check
    /// it.
    pub fn created_by(&self) -> Result<Option<&str>, FooterError> {
        let Some(position) = self.created_by else {
            return Ok(None);
        };
        created_by_decode(&self.footer, position).map(Some)
    }

    /// How the minimum and maximum of each column's statistics are ordered, one for
    /// each leaf column in order, decoded as they are read. `None` if the file states
    /// no orders.
    ///
    /// # Errors
    ///
    /// Returns an error if the file does not state one order for each leaf column.
    /// Opening a file does not check that.
    pub fn column_orders(&self) -> Result<Option<ColumnOrders<'_>>, FooterError> {
        let Some(position) = self.column_orders else {
            return Ok(None);
        };
        let list = StructList::open(&self.footer, position, Structure::FileMetaData, 7)?;
        if list.remaining() != self.column_count {
            return Err(FooterError::ColumnOrderCount {
                found: list.remaining(),
                expected: self.column_count,
            });
        }
        Ok(Some(ColumnOrders { list }))
    }

    /// The file's key-value pairs, decoded as they are read.
    #[must_use]
    pub fn key_value_metadata(&self) -> KeyValues<'_> {
        KeyValues::new(&self.footer, self.key_values)
    }

    /// The size of the file, as given when it was opened.
    #[must_use]
    pub const fn file_size(&self) -> u64 {
        self.file_size
    }

    /// Where the footer starts in the file. Add it to an offset in a
    /// [`FooterError`] for a position in the file.
    #[must_use]
    pub const fn footer_offset(&self) -> u64 {
        self.footer_offset
    }

    /// The bytes of memory this metadata holds.
    #[must_use]
    pub fn memory_size(&self) -> u64 {
        // Summed as `usize`, which cannot overflow for memory that exists, then widened.
        (size_of::<Self>()
            + self.footer.len()
            + self.chunk_positions.len() * size_of::<u32>()
            + self.row_groups.len() * size_of::<RowGroup>()) as u64
    }

    /// The bytes of the footer at `offset`, `size` long. `None` if they are not within
    /// this footer, which means the position came from another file's metadata.
    pub(super) fn footer_bytes(&self, offset: u32, size: u32) -> Option<&[u8]> {
        self.footer.get(offset, size)
    }
}

/// The column orders of a file, one for each leaf column. See
/// [`Metadata::column_orders`].
///
/// Opening a file passes over the orders without decoding them, so a malformed one is
/// reported here, by the item that reaches it, and ends the iteration.
#[derive(Debug, Clone)]
pub struct ColumnOrders<'a> {
    list: StructList<'a>,
}

impl Iterator for ColumnOrders<'_> {
    type Item = Result<ColumnOrder, FooterError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.list.decode_next(column_order_decode)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.list.remaining() as usize))
    }
}

/// The sorting columns of a row group, decoded one at a time as they are read. See
/// [`Metadata::row_group_sorting_columns`].
///
/// Opening a file passes over the sorting columns without decoding them, so a malformed
/// entry or out-of-range column index is reported here, by the item that reaches it, and
/// ends the iteration.
#[derive(Debug, Clone)]
pub struct SortingColumns<'a> {
    list: StructList<'a>,
    column_count: u32,
}

impl Iterator for SortingColumns<'_> {
    type Item = Result<SortingColumn, FooterError>;

    fn next(&mut self) -> Option<Self::Item> {
        let column_count = self.column_count;
        self.list
            .decode_next(|reader| sorting_column_decode(reader, column_count))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.list.remaining() as usize;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for SortingColumns<'_> {}

/// Internal state of [`KeyValues`]: empty, decoding a list of pairs, or holding a
/// deferred list-header error to yield once on the first `next()`.
#[derive(Debug, Clone)]
enum KeyValuesState<'a> {
    Empty,
    List(StructList<'a>),
    HeaderError(FooterError),
}

/// The key-value pairs of a file's metadata, decoded one at a time as they are read.
///
/// Opening a file passes over the pairs without decoding them, so a malformed list
/// header or pair is reported here, by the item that reaches it, and ends the iteration.
#[derive(Debug, Clone)]
pub struct KeyValues<'a> {
    state: KeyValuesState<'a>,
}

impl<'a> KeyValues<'a> {
    fn new(footer: &'a FooterBuffer, position: Option<u32>) -> Self {
        let state = match position
            .map(|position| StructList::open(footer, position, Structure::FileMetaData, 5))
        {
            Some(Ok(list)) => KeyValuesState::List(list),
            Some(Err(error)) => KeyValuesState::HeaderError(error),
            None => KeyValuesState::Empty,
        };
        Self { state }
    }
}

impl<'a> Iterator for KeyValues<'a> {
    type Item = Result<KeyValue<'a>, FooterError>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.state {
            KeyValuesState::Empty => None,
            KeyValuesState::List(list) => list.decode_next(key_value_decode),
            KeyValuesState::HeaderError(_) => {
                let KeyValuesState::HeaderError(error) =
                    std::mem::replace(&mut self.state, KeyValuesState::Empty)
                else {
                    return None;
                };
                Some(Err(error))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let upper = match &self.state {
            KeyValuesState::Empty => 0,
            KeyValuesState::List(list) => list.remaining() as usize,
            KeyValuesState::HeaderError(_) => 1,
        };
        (0, Some(upper))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thrift::ElementType;
    use crate::thrift::test_support::{Value, encoded};

    #[test]
    fn key_values_reports_non_empty_non_struct_list() {
        let bytes = encoded(&Value::List(ElementType::I32, vec![Value::I32(1)]));
        let footer = FooterBuffer::new(&bytes, 0);
        let mut iter = KeyValues::new(&footer, Some(0));
        assert_eq!(iter.size_hint(), (0, Some(1)));
        assert_eq!(
            iter.next(),
            Some(Err(FooterError::InvalidValue {
                structure: Structure::FileMetaData,
                field: 5,
                offset: 0,
            }))
        );
        assert_eq!(iter.next(), None);
        assert_eq!(iter.size_hint(), (0, Some(0)));

        // An empty placeholder list (0x00) is still accepted as empty.
        let empty_footer = FooterBuffer::new(&[0x00], 0);
        let mut empty = KeyValues::new(&empty_footer, Some(0));
        assert_eq!(empty.next(), None);
    }
}
