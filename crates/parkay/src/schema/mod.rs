//! The schema of a Parquet file: its tree of fields and its leaf columns.
//!
//! The footer stores the schema as a flat list of elements in depth-first order, each
//! saying how many children it has. [`Schema`] keeps that list, with every name in one
//! validated string, and adds what a reader needs from the tree: each node's parent and
//! the definition and repetition levels of each leaf column.

mod builder;
mod wire;

pub use crate::errors::SchemaBuildError;
pub use builder::{
    GroupBuilder, GroupSpec, LeafSpec, SchemaBuilder, min_fixed_len_for_decimal_precision,
};
pub(crate) use wire::{schema_decode, schema_encode_elements};

use crate::types::{LogicalType, PhysicalType, Repetition};

/// A count or offset within a schema or footer that fits in `u32`.
#[inline]
pub(super) fn footer_u32(value: usize) -> u32 {
    debug_assert!(u32::try_from(value).is_ok());
    value as u32
}

/// What the schema keeps for one node of the tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct NodeData {
    /// Where this node's name ends in [`Schema::names`]. It starts where the previous
    /// node's name ends.
    pub(super) name_end: u32,
    /// Index of the parent node. The root is its own parent.
    pub(super) parent: u32,
    pub(super) child_count: u32,
    pub(super) type_length: Option<u32>,
    pub(super) field_id: Option<i32>,
    pub(super) logical_type: Option<LogicalType>,
    /// Set for leaf columns only.
    pub(super) physical_type: Option<PhysicalType>,
    pub(super) repetition: Option<Repetition>,
    pub(super) definition_level: u8,
    pub(super) repetition_level: u8,
}

/// The schema of a file.
///
/// A schema is its own value, separate from a file's
/// [`Metadata`](crate::read::metadata::Metadata), because files in one dataset usually
/// share one. [`open`](crate::read::metadata::open) takes a schema from an earlier file
/// and recognizes a footer that begins with the same bytes, without decoding the schema
/// again.
#[derive(Debug, Clone)]
pub struct Schema {
    /// Every node's name, one after another, in the order of `nodes`.
    pub(super) names: String,
    /// The tree in depth-first order. The root is first.
    pub(super) nodes: Vec<NodeData>,
    /// Indices into `nodes` of the leaf columns, in order.
    pub(super) leaves: Vec<u32>,
    /// Optional CRS strings for geospatial nodes, sorted by node index. `None` for
    /// schemas without custom CRS annotations (zero allocation in the common case).
    pub(super) crs_entries: Option<Box<Vec<(u32, Box<str>)>>>,
    /// Leading footer bytes (up to the end of the schema) this schema was decoded from.
    /// Empty when that footer did not begin with its version and schema.
    pub(super) footer_prefix_bytes: Box<[u8]>,
    /// Format version stated in `footer_prefix_bytes` (only meaningful when non-empty).
    pub(super) footer_prefix_version: i32,
    /// Deepest nesting level present in `nodes` (0 for root-only, 1 for top-level
    /// columns). Checked against [`Limits::schema_depth_max`](crate::Limits) when this
    /// schema is reused across files.
    pub(super) depth_max: u8,
}

impl PartialEq for Schema {
    fn eq(&self, other: &Self) -> bool {
        self.names == other.names
            && self.nodes == other.nodes
            && self.leaves == other.leaves
            && self.crs_entries == other.crs_entries
    }
}

impl Eq for Schema {}

impl Schema {
    /// The number of nodes in the tree, including the root.
    #[must_use]
    pub fn node_count(&self) -> u32 {
        footer_u32(self.nodes.len())
    }

    /// The node at `index` in depth-first order. Index 0 is the root.
    #[must_use]
    pub fn node(&self, index: u32) -> Option<Node<'_>> {
        (index < self.node_count()).then_some(Node {
            schema: self,
            index,
        })
    }

    /// The number of leaf columns. Every row group has one column chunk for each.
    #[must_use]
    pub fn column_count(&self) -> u32 {
        footer_u32(self.leaves.len())
    }

    /// The leaf column at `index`, in the order column chunks are stored.
    #[must_use]
    pub fn column(&self, index: u32) -> Option<Node<'_>> {
        let leaf = *self.leaves.get(index as usize)?;
        self.node(leaf)
    }

    /// Iterates over every leaf column in the order column chunks are stored.
    pub fn columns(&self) -> impl ExactSizeIterator<Item = Node<'_>> {
        self.leaves.iter().map(|&index| Node {
            schema: self,
            index,
        })
    }

    /// The first leaf column whose path from the top-level field matches `path`.
    ///
    /// Returns `None` if `path` is empty or no leaf column has that exact path.
    #[must_use]
    pub fn column_by_path(&self, path: &[&str]) -> Option<Node<'_>> {
        if path.is_empty() {
            return None;
        }
        self.columns().find(|node| {
            let mut current = *node;
            for &segment in path.iter().rev() {
                let Some(parent) = current.parent() else {
                    return false;
                };
                if current.name() != segment {
                    return false;
                }
                current = parent;
            }
            current.parent().is_none()
        })
    }

    /// The bytes of memory this schema holds.
    #[must_use]
    pub fn memory_size(&self) -> u64 {
        // Summed as `usize`, which cannot overflow for memory that exists, then widened.
        let prefix_cap = self.footer_prefix_bytes.len();
        let crs_bytes = self.crs_entries.as_ref().map_or(0, |entries| {
            size_of::<Vec<(u32, Box<str>)>>()
                + entries.capacity() * size_of::<(u32, Box<str>)>()
                + entries.iter().map(|(_, crs)| crs.len()).sum::<usize>()
        });
        (size_of::<Self>()
            + self.names.capacity()
            + self.nodes.capacity() * size_of::<NodeData>()
            + self.leaves.capacity() * size_of::<u32>()
            + crs_bytes
            + prefix_cap) as u64
    }

    /// Records the leading bytes of the footer this schema came from, so a later footer
    /// that begins with the same bytes is known to hold the same schema.
    pub(crate) fn set_footer_prefix(&mut self, footer_prefix: &[u8], version: i32) {
        debug_assert!(self.footer_prefix_bytes.is_empty());
        if !footer_prefix.is_empty() {
            self.footer_prefix_bytes = footer_prefix.into();
            self.footer_prefix_version = version;
        }
    }

    /// The leading footer bytes this schema is recognized by, and the format version
    /// they state. `None` when this schema cannot be recognized by its bytes.
    pub(crate) fn footer_prefix(&self) -> Option<(&[u8], i32)> {
        if self.footer_prefix_bytes.is_empty() {
            None
        } else {
            Some((&self.footer_prefix_bytes, self.footer_prefix_version))
        }
    }

    /// Deepest nesting level in this schema.
    pub(crate) const fn depth_max(&self) -> u8 {
        self.depth_max
    }

    fn data(&self, index: u32) -> &NodeData {
        // A `Node` is only made for an index within the tree.
        &self.nodes[index as usize]
    }
}

/// One node of a schema: the root, a group, or a leaf column.
#[derive(Debug, Clone, Copy)]
pub struct Node<'a> {
    schema: &'a Schema,
    index: u32,
}

impl<'a> Node<'a> {
    /// This node's index in depth-first order. The root is 0.
    #[must_use]
    pub const fn index(&self) -> u32 {
        self.index
    }

    /// The field's name.
    #[must_use]
    pub fn name(&self) -> &'a str {
        let start = match self.index.checked_sub(1) {
            Some(previous) => self.schema.data(previous).name_end,
            None => 0,
        };
        let end = self.schema.data(self.index).name_end;
        &self.schema.names[start as usize..end as usize]
    }

    /// The names from the top-level field down to this node. Empty for the root.
    #[must_use]
    pub fn path(&self) -> Vec<&'a str> {
        let mut names = Vec::new();
        let mut node = *self;
        while let Some(parent) = node.parent() {
            names.push(node.name());
            node = parent;
        }
        names.reverse();
        names
    }

    /// Returns `true` if this node's path from the top-level field, joined by `'.'`,
    /// equals `dotted_path`, without allocating.
    #[must_use]
    pub fn matches_dotted_path(&self, dotted_path: &str) -> bool {
        let mut remaining = dotted_path;
        let mut current = *self;
        let Some(mut parent) = current.parent() else {
            return remaining.is_empty();
        };
        loop {
            let Some(prefix) = remaining.strip_suffix(current.name()) else {
                return false;
            };
            remaining = prefix;
            current = parent;
            match current.parent() {
                Some(next_parent) => {
                    let Some(before_dot) = remaining.strip_suffix('.') else {
                        return false;
                    };
                    remaining = before_dot;
                    parent = next_parent;
                }
                None => return remaining.is_empty(),
            }
        }
    }

    /// The node this one is a child of. `None` for the root.
    #[must_use]
    pub fn parent(&self) -> Option<Self> {
        if self.index == 0 {
            return None;
        }
        Some(Self {
            schema: self.schema,
            index: self.schema.data(self.index).parent,
        })
    }

    /// The number of children. Zero for a leaf column.
    #[must_use]
    pub fn child_count(&self) -> u32 {
        self.schema.data(self.index).child_count
    }

    /// How values are stored, for a leaf column. `None` for the root and for groups.
    #[must_use]
    pub fn physical_type(&self) -> Option<PhysicalType> {
        self.schema.data(self.index).physical_type
    }

    /// The length of each value, for a fixed-length byte array column.
    #[must_use]
    pub fn type_length(&self) -> Option<u32> {
        self.schema.data(self.index).type_length
    }

    /// Whether the field is required, optional, or repeated. `None` for the root only.
    #[must_use]
    pub fn repetition(&self) -> Option<Repetition> {
        self.schema.data(self.index).repetition
    }

    /// What the field's values mean, where the file says.
    #[must_use]
    pub fn logical_type(&self) -> Option<LogicalType> {
        self.schema.data(self.index).logical_type
    }

    /// The field id a table format assigned to this field, where the file has one.
    #[must_use]
    pub fn field_id(&self) -> Option<i32> {
        self.schema.data(self.index).field_id
    }

    /// The definition level of a value that is present at this node: the number of
    /// optional and repeated fields on the path to it, itself included.
    #[must_use]
    pub fn definition_level_max(&self) -> u8 {
        self.schema.data(self.index).definition_level
    }

    /// The number of repeated fields on the path to this node, itself included.
    #[must_use]
    pub fn repetition_level_max(&self) -> u8 {
        self.schema.data(self.index).repetition_level
    }

    /// The custom coordinate reference system (CRS) string for a
    /// [`LogicalType::Geometry`] or [`LogicalType::Geography`] node, if set in the
    /// footer. When absent on a geospatial node, the Parquet specification defaults
    /// the CRS to `"OGC:CRS84"`.
    #[must_use]
    pub fn crs(&self) -> Option<&'a str> {
        let entries = self.schema.crs_entries.as_deref()?;
        let pos = entries
            .binary_search_by_key(&self.index, |&(node_index, _)| node_index)
            .ok()?;
        Some(&entries[pos].1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_schema(footer_prefix: Vec<u8>, version: i32) -> Schema {
        Schema {
            names: String::from("roota"),
            nodes: vec![
                NodeData {
                    name_end: 4,
                    parent: 0,
                    child_count: 1,
                    type_length: None,
                    field_id: None,
                    logical_type: None,
                    physical_type: None,
                    repetition: None,
                    definition_level: 0,
                    repetition_level: 0,
                },
                NodeData {
                    name_end: 5,
                    parent: 0,
                    child_count: 0,
                    type_length: None,
                    field_id: None,
                    logical_type: None,
                    physical_type: Some(PhysicalType::Int32),
                    repetition: Some(Repetition::Required),
                    definition_level: 0,
                    repetition_level: 0,
                },
            ],
            leaves: vec![1],
            crs_entries: None,
            footer_prefix_bytes: footer_prefix.into_boxed_slice(),
            footer_prefix_version: version,
            depth_max: 1,
        }
    }

    #[test]
    fn schema_equality_ignores_wire_prefix_and_version() {
        let v1_cached = sample_schema(vec![0x15, 0x02], 1);
        let v2_cached = sample_schema(vec![0x15, 0x04], 2);
        let uncached = sample_schema(Vec::new(), 0);
        assert_eq!(v1_cached, v2_cached);
        assert_eq!(v1_cached, uncached);
        assert_eq!(v2_cached, uncached);

        let mut different_name = sample_schema(vec![0x15, 0x02], 1);
        different_name.names = String::from("rootb");
        assert_ne!(v1_cached, different_name);
    }

    fn nested_schema() -> Schema {
        // root -> { a (leaf 0), user -> { id (leaf 1), name (leaf 2) } }
        Schema {
            names: String::from("rootauseridname"),
            nodes: vec![
                NodeData {
                    name_end: 4, // "root"
                    parent: 0,
                    child_count: 2,
                    type_length: None,
                    field_id: None,
                    logical_type: None,
                    physical_type: None,
                    repetition: None,
                    definition_level: 0,
                    repetition_level: 0,
                },
                NodeData {
                    name_end: 5, // "a"
                    parent: 0,
                    child_count: 0,
                    type_length: None,
                    field_id: None,
                    logical_type: None,
                    physical_type: Some(PhysicalType::Int32),
                    repetition: Some(Repetition::Required),
                    definition_level: 0,
                    repetition_level: 0,
                },
                NodeData {
                    name_end: 9, // "user"
                    parent: 0,
                    child_count: 2,
                    type_length: None,
                    field_id: None,
                    logical_type: None,
                    physical_type: None,
                    repetition: Some(Repetition::Optional),
                    definition_level: 1,
                    repetition_level: 0,
                },
                NodeData {
                    name_end: 11, // "id"
                    parent: 2,
                    child_count: 0,
                    type_length: None,
                    field_id: None,
                    logical_type: None,
                    physical_type: Some(PhysicalType::Int64),
                    repetition: Some(Repetition::Required),
                    definition_level: 1,
                    repetition_level: 0,
                },
                NodeData {
                    name_end: 15, // "name"
                    parent: 2,
                    child_count: 0,
                    type_length: None,
                    field_id: None,
                    logical_type: None,
                    physical_type: Some(PhysicalType::ByteArray),
                    repetition: Some(Repetition::Optional),
                    definition_level: 2,
                    repetition_level: 0,
                },
            ],
            leaves: vec![1, 3, 4],
            crs_entries: None,
            footer_prefix_bytes: Box::new([]),
            footer_prefix_version: 0,
            depth_max: 2,
        }
    }

    #[test]
    fn columns_and_path_lookups() {
        let schema = nested_schema();
        let cols: Vec<_> = schema.columns().collect();
        assert_eq!(schema.columns().len(), 3);
        assert_eq!(cols[0].name(), "a");
        assert_eq!(cols[1].name(), "id");
        assert_eq!(cols[2].name(), "name");

        assert_eq!(schema.column_by_path(&["a"]).map(|n| n.index()), Some(1));
        assert_eq!(
            schema.column_by_path(&["user", "id"]).map(|n| n.index()),
            Some(3)
        );
        assert_eq!(
            schema.column_by_path(&["user", "name"]).map(|n| n.index()),
            Some(4)
        );
        assert!(schema.column_by_path(&[]).is_none());
        assert!(schema.column_by_path(&["user"]).is_none());
        assert!(schema.column_by_path(&["id"]).is_none());
        assert!(schema.column_by_path(&["extra", "user", "id"]).is_none());

        assert!(cols[0].matches_dotted_path("a"));
        assert!(!cols[0].matches_dotted_path("user.a"));
        assert!(cols[1].matches_dotted_path("user.id"));
        assert!(!cols[1].matches_dotted_path("id"));
        assert!(!cols[1].matches_dotted_path("extra.user.id"));
        assert!(!cols[1].matches_dotted_path("user.id.extra"));
        assert!(
            schema
                .node(0)
                .is_some_and(|root| root.matches_dotted_path(""))
        );
        assert!(
            schema
                .node(0)
                .is_some_and(|root| !root.matches_dotted_path("root"))
        );
    }
}
