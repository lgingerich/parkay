//! Structural template matching to skip repeated column chunks without reparsing Thrift.
//!
//! Because Thrift has no length prefixes, `open` normally walks every byte of every
//! `ColumnChunk`. [`CompactReader::skip_marking`] records a bitmask of the bits parsing
//! actually inspects; any later chunk of the same column matching its template under that
//! mask follows identical parse steps and ends at the same offset. Varying integer/binary
//! lengths are stepped over and remembered, and an alternate slot preserves a column's
//! previous template for alternating shapes (e.g., all-null vs. non-null row groups).
//!
//! Any mismatch falls back to full parsing, so template skipping accepts and rejects
//! identically to parsing (cross-checked in debug, test, and fuzz builds).

mod compare;

use std::num::{NonZeroU16, NonZeroU32};

use self::compare::{Stepped, VARIABLE_COUNT_MAX, Variable, matched_end, stepped_end};
use super::utils::footer_u32;
use crate::errors::FooterError;
use crate::thrift::{CompactReader, ElementType, Marks};

/// What the pass keeps for one column.
#[derive(Debug, Clone, Copy)]
struct Template {
    /// Where the template chunk starts in the footer.
    position: u32,
    /// The template chunk's length, or `None` when the column has no template.
    size: Option<NonZeroU32>,
    /// Where the template's marks start in the mask.
    mask_start: u32,
    /// Where the template's binaries start in the list of binaries.
    binaries_start: u32,
    /// How many binaries the template has there.
    binaries_count: u32,
    /// Chunks of the column that matched a template.
    hits: u32,
    /// Chunks of the column that were compared with a template and did not match.
    misses: u32,
    /// One-based index into [`Templates::alternates`] for a column's previous template,
    /// or `None` if it has none. Always `None` for entries stored inside `alternates`.
    alternate: Option<NonZeroU16>,
    /// How many of `variables` are in use.
    variable_count: u8,
    /// The stretches of the template whose lengths vary, in order.
    variables: [Variable; VARIABLE_COUNT_MAX],
}

const _: () = assert!(size_of::<Template>() == 64);

impl Template {
    const NONE: Self = Self {
        position: 0,
        size: None,
        mask_start: 0,
        binaries_start: 0,
        binaries_count: 0,
        hits: 0,
        misses: 0,
        alternate: None,
        variable_count: 0,
        variables: [Variable { start: 0, end: 0 }; VARIABLE_COUNT_MAX],
    };

    /// Misses before a column is judged. Below this it has not been seen enough.
    const MISSES_MIN: u32 = 3;

    /// Whether the column's chunks have differed from their templates too often for
    /// another template to be worth building.
    const fn misses_too_often(&self) -> bool {
        self.misses >= Self::MISSES_MIN && self.misses > self.hits
    }

    /// The stretches of the template whose lengths vary, in order.
    fn variables(&self) -> &[Variable] {
        self.variables
            .get(..usize::from(self.variable_count))
            .unwrap_or_default()
    }

    /// Adds `found`, stretches a chunk was just seen to differ in, to the stretches
    /// whose lengths vary. Returns whether there was room for them all; if not,
    /// nothing is added.
    fn variables_add(&mut self, found: &[Variable]) -> bool {
        let mut merged = [Variable::default(); VARIABLE_COUNT_MAX];
        let mut count = 0;
        let mut ours = self.variables().iter().copied().peekable();
        let mut theirs = found.iter().copied().peekable();
        // Both are in order. Every round takes one from either, so there are no more
        // rounds than stretches.
        loop {
            let next = match (ours.peek(), theirs.peek()) {
                (Some(our), Some(their)) if our.start == their.start => {
                    theirs.next();
                    ours.next()
                }
                (Some(our), Some(their)) if our.start < their.start => ours.next(),
                (_, Some(_)) => theirs.next(),
                (Some(_), None) => ours.next(),
                (None, None) => break,
            };
            let (Some(next), Some(slot)) = (next, merged.get_mut(count)) else {
                return false;
            };
            *slot = next;
            count += 1;
        }
        // One integer or binary each, so no two overlap.
        debug_assert!(merged[..count].is_sorted_by(|a, b| a.end <= b.start));
        self.variables = merged;
        self.variable_count = u8::try_from(count).unwrap_or(u8::MAX);
        true
    }
}

/// The templates of one pass over a footer.
///
/// Building a template costs a little more than parsing its chunk (`docs/perf/open.md`)
/// and is wasted if no later chunk matches it. What bounds that waste is per column: a
/// column whose chunks keep differing from their templates stops getting new ones after
/// [`Template::MISSES_MIN`] misses, so a footer in which nothing ever matches costs at
/// most that many templates for each column, and the mask stays below the footer's
/// length.
#[derive(Debug)]
pub(super) struct Templates {
    /// One for each column, in order. Filled as the first row group is passed over.
    columns: Vec<Template>,
    /// Previous templates parked by columns that changed shape, indexed by
    /// `Template::alternate - 1`.
    alternates: Vec<Template>,
    /// The marks of every template built, one after another.
    marks: Marks,
    /// The most bytes of mask to keep: the footer's remaining length, so mask memory
    /// stays proportional to the footer.
    mask_size_max: usize,
    /// The most columns to keep a template for.
    column_count_max: usize,
    /// Columns that have a template now.
    live_count: usize,
    /// Row groups begun so far.
    row_groups_begun: u32,
    /// Row groups still to come after the one being passed over.
    row_groups_left: u32,
    /// Chunks that matched only by being compared a second time, stepping over the
    /// lengths found to differ. Counted for the tests, which check that this stays
    /// rare: it costs several times what a match in the first comparison does.
    #[cfg(test)]
    stepped_count: u32,
}

impl Templates {
    /// The fewest row groups for which templates are used: a template needs a later
    /// chunk to be compared with.
    const ROW_GROUPS_MIN: u32 = 2;

    /// The smallest list of row groups, in bytes, for which templates are used. Below
    /// this the memory the templates need costs more to get than they can save.
    const FOOTER_SIZE_MIN: usize = 4096;

    /// The fewest row groups that must still come for a template to be replaced when
    /// an integer has grown. Building a template costs a little more than parsing a
    /// chunk, and stepping over one length costs a small part of that, so replacing
    /// pays only over many chunks.
    const DRIFT_ROW_GROUPS_LEFT_MIN: u32 = 32;

    /// The list of columns may grow to the footer's remaining length divided by this.
    /// That is room for every column whose chunks take up twice what its entry in the
    /// list does, which a real column's chunks do in two row groups.
    ///
    /// A footer can claim a column for every byte it has, in chunks of a byte each.
    /// These bounds keep what the templates use to about the footer's own length.
    const COLUMNS_SIZE_DIVISOR: usize = 2;

    /// Templates for a list of `row_group_count` row groups that takes up at most
    /// `footer_size_left` bytes, if there is enough of it for them to pay.
    pub(super) fn for_row_groups(footer_size_left: usize, row_group_count: u32) -> Option<Self> {
        if row_group_count < Self::ROW_GROUPS_MIN || footer_size_left < Self::FOOTER_SIZE_MIN {
            return None;
        }
        Some(Self::new(footer_size_left, row_group_count))
    }

    /// Templates for a list of `row_group_count` row groups that takes up at most
    /// `footer_size_left` bytes.
    pub(super) fn new(footer_size_left: usize, row_group_count: u32) -> Self {
        debug_assert!(row_group_count >= Self::ROW_GROUPS_MIN);
        Self {
            columns: Vec::new(),
            alternates: Vec::new(),
            marks: Marks::new(),
            mask_size_max: footer_size_left,
            column_count_max: footer_size_left / Self::COLUMNS_SIZE_DIVISOR / size_of::<Template>(),
            live_count: 0,
            row_groups_begun: 0,
            row_groups_left: row_group_count,
            #[cfg(test)]
            stepped_count: 0,
        }
    }

    /// Finds where every column chunk of the next row group starts.
    ///
    /// The chunks, one for each entry of `chunk_positions`, begin at `start`. Where
    /// each one starts is written to its entry, and where the last one ends is
    /// returned.
    pub(super) fn chunks_locate(
        &mut self,
        footer: &[u8],
        start: usize,
        chunk_positions: &mut [u32],
    ) -> Result<usize, FooterError> {
        self.row_group_begin();
        if self.is_idle() {
            chunks_parse(footer, start, chunk_positions)
        } else {
            self.columns_locate(0, footer, start, chunk_positions)
        }
    }

    /// Says that the chunks of the next row group follow.
    pub(super) const fn row_group_begin(&mut self) {
        self.row_groups_begun = self.row_groups_begun.saturating_add(1);
        self.row_groups_left = self.row_groups_left.saturating_sub(1);
    }

    /// Whether the templates have nothing more to do: no column has one, and none can
    /// get one.
    ///
    /// After the first row group every column has been offered a template. A column
    /// without one now was refused by a bound that never loosens: too many misses, or
    /// a full mask.
    pub(super) const fn is_idle(&self) -> bool {
        self.row_groups_begun > 1 && self.live_count == 0
    }

    /// Returns where the chunk of `column` that starts at `start` ends.
    #[cfg(test)]
    pub(super) fn chunk_end(
        &mut self,
        column: u32,
        footer: &[u8],
        start: usize,
    ) -> Result<usize, FooterError> {
        self.columns_locate(column, footer, start, &mut [0])
    }

    /// [`Self::chunks_locate`] for the chunks of the columns from `column_first` on.
    ///
    /// Accepts and rejects exactly what [`CompactReader::skip`] does chunk by chunk,
    /// and returns the position `skip` would leave its reader at after the last.
    fn columns_locate(
        &mut self,
        column_first: u32,
        footer: &[u8],
        start: usize,
        chunk_positions: &mut [u32],
    ) -> Result<usize, FooterError> {
        if self.columns.is_empty() {
            // The first row group: room for every column that may get a template, and
            // for RG 0's marks, made once and not as the columns are met.
            let column_reserve = chunk_positions.len().min(self.column_count_max);
            self.columns.reserve_exact(column_reserve);
            let row_group_count =
                usize::try_from(self.row_groups_begun.saturating_add(self.row_groups_left))
                    .unwrap_or(usize::MAX)
                    .max(1);
            let mask_reserve = (self.mask_size_max / row_group_count).min(self.mask_size_max);
            let binaries_reserve = column_reserve
                .saturating_mul(3)
                .min(self.mask_size_max / size_of::<u32>());
            self.marks.reserve(mask_reserve, binaries_reserve);
        }
        let mut position = start;
        let mut located = 0;
        // Every round locates at least one chunk, so there are no more rounds than
        // chunks.
        while located < chunk_positions.len() {
            let column = column_first as usize + located;
            let has_template = self
                .columns
                .get(column)
                .is_some_and(|template| template.size.is_some());
            if has_template {
                // A run of chunks that match their templates (or their parked
                // alternates), which is most chunks of most files.
                let run = Run {
                    templates: self.columns.get_mut(column..).unwrap_or_default(),
                    alternates: &mut self.alternates,
                    footer,
                    mask: self.marks.mask(),
                    chunk_positions: &mut chunk_positions[located..],
                }
                .pass(position);
                debug_assert!(run.end >= position);
                position = run.end;
                located += run.chunk_count;
                if run.chunk_count > 0 {
                    continue;
                }
                // The first chunk of the run does not match its template as it is.
            }
            chunk_positions[located] = footer_u32(position);
            position = self.chunk_end_slowly(footer_u32(column), footer, position)?;
            located += 1;
        }
        Ok(position)
    }

    /// Where the chunk of `column` that starts at `start` ends, for a chunk that does
    /// not match a template as the template is: the column has none, or the chunk
    /// differs from it somewhere the template does not expect.
    ///
    /// Accepts and rejects exactly what [`CompactReader::skip`] does, and returns the
    /// position `skip` would leave its reader at.
    fn chunk_end_slowly(
        &mut self,
        column: u32,
        footer: &[u8],
        start: usize,
    ) -> Result<usize, FooterError> {
        let index = column as usize;
        if index >= self.columns.len() {
            if index >= self.column_count_max {
                return skip_end(footer, start);
            }
            // Columns come in order in every row group, so a new one is always the next.
            debug_assert_eq!(index, self.columns.len());
            self.columns.push(Template::NONE);
        }
        let template = self.columns[index];
        if template.size.is_some() {
            if let Some(end) = self.try_step(index, footer, start) {
                return Ok(end);
            }
            // The column's chunks have changed. Keep the old template in the alternate
            // slot if a replacement is built, in case the column alternates between two
            // shapes (for example, all-null and non-null row groups).
            self.columns[index].misses = template.misses.saturating_add(1);
            if self.may_build(self.columns[index]) {
                self.park_alternate(index);
                return self.template_build(index, footer, start);
            }
            // Only evict the existing template if this column misses too often or no row
            // groups remain. When `may_build` refused only because the mask/binaries
            // budget is full, keep the healthy template alive for subsequent row groups.
            if self.columns[index].misses_too_often() || self.row_groups_left == 0 {
                self.columns[index].size = None;
                self.columns[index].alternate = None;
                self.live_count = self.live_count.saturating_sub(1);
            }
            return skip_end(footer, start);
        }
        if self.may_build(self.columns[index]) {
            self.template_build(index, footer, start)
        } else {
            skip_end(footer, start)
        }
    }

    /// Tries stepping over differing lengths against column `index`'s primary template,
    /// then against its parked alternate. If the alternate matches, swaps it into the
    /// primary slot so `learn` updates it.
    fn try_step(&mut self, index: usize, footer: &[u8], start: usize) -> Option<usize> {
        let primary = self.columns[index];
        let stepped = if let Some(stepped) = stepped_end(&primary, footer, &self.marks, start) {
            stepped
        } else {
            let alt_slot = usize::from(primary.alternate?.get() - 1);
            let alternate = self.alternates[alt_slot];
            let stepped = stepped_end(&alternate, footer, &self.marks, start)?;
            swap_alternate(&mut self.columns[index], &mut self.alternates[alt_slot]);
            stepped
        };
        debug_assert_eq!(skip_end(footer, start).ok(), Some(stepped.end));
        self.columns[index].hits = self.columns[index].hits.saturating_add(1);
        #[cfg(test)]
        {
            self.stepped_count += 1;
        }
        self.learn(index, footer, start, &stepped);
        Some(stepped.end)
    }

    /// Saves column `index`'s current template into its alternate slot, if within the
    /// template memory bound.
    fn park_alternate(&mut self, index: usize) {
        let parked = Template {
            alternate: None,
            ..self.columns[index]
        };
        if let Some(alt_slot) = self.columns[index].alternate {
            self.alternates[usize::from(alt_slot.get() - 1)] = parked;
            return;
        }
        if self.columns.len() + self.alternates.len() < self.column_count_max
            && let Ok(slot) = u16::try_from(self.alternates.len() + 1)
            && let Some(slot) = NonZeroU16::new(slot)
        {
            self.alternates.push(parked);
            self.columns[index].alternate = Some(slot);
        }
    }

    /// Takes in what a chunk that matched by stepping over lengths showed about its
    /// column: those lengths vary. The template remembers them, so that the next
    /// chunk is compared around them. If it has no room for more, the column's chunks
    /// have drifted away from it, and the chunk at `start` replaces it.
    fn learn(&mut self, index: usize, footer: &[u8], start: usize, stepped: &Stepped) {
        // An integer that has grown stays grown if it is a file offset. When the
        // template has no varying lengths yet, replacing it restores zero-variable
        // comparison; when it already tracks varying lengths (such as string bounds or
        // fluctuating counts), keeping those avoids discarding learned state on every
        // fluctuation.
        // Note: always remembering the lengths instead was measured 20% slower on
        // `many_row_groups/open` (`docs/perf/open.md`, baseline `tpl-drift`).
        let has_drifted = stepped.integer_grew
            && self.columns[index].variable_count == 0
            && self.row_groups_left >= Self::DRIFT_ROW_GROUPS_LEFT_MIN;
        if !has_drifted && self.columns[index].variables_add(stepped.variables()) {
            return;
        }
        if self.may_build(self.columns[index]) {
            let rebuilt = self.template_build(index, footer, start);
            // The chunk was just found to parse, and to end where it does.
            debug_assert_eq!(rebuilt.ok(), Some(stepped.end));
        } else if has_drifted {
            // No template may be built now. Remembering the lengths is the next best.
            self.columns[index].variables_add(stepped.variables());
        }
    }

    /// Whether the chunk about to be parsed should become its column's template.
    const fn may_build(&self, template: Template) -> bool {
        // A template in the last row group has nothing left to be compared with.
        if self.row_groups_left == 0 || template.misses_too_often() {
            return false;
        }
        if self.marks.mask().len() >= self.mask_size_max {
            return false;
        }
        // A binary takes at least a byte of footer and four bytes here.
        self.marks.binaries().len() < self.mask_size_max / size_of::<u32>()
    }

    /// Parses the chunk of column `index` that starts at `start`, makes it the
    /// column's template, and returns where it ends.
    fn template_build(
        &mut self,
        index: usize,
        footer: &[u8],
        start: usize,
    ) -> Result<usize, FooterError> {
        let mask_start = self.marks.mask().len();
        let binaries_start = self.marks.binaries().len();
        let mut reader = CompactReader::new(footer, start);
        let marked = reader.skip_marking(ElementType::Struct, &mut self.marks);
        // Marking accepts what parsing accepts, and ends where parsing ends.
        debug_assert_eq!(
            skip_end(footer, start).ok(),
            marked.ok().map(|()| reader.position())
        );
        marked?;
        let end = reader.position();
        let size = end - start;
        debug_assert_eq!(self.marks.mask().len(), mask_start + size);
        let template = &mut self.columns[index];
        if template.size.is_none() {
            self.live_count += 1;
        }
        template.position = footer_u32(start);
        template.size = NonZeroU32::new(footer_u32(size));
        // The mask and the list of binaries are kept below the footer's length.
        template.mask_start = footer_u32(mask_start);
        template.binaries_start = footer_u32(binaries_start);
        template.binaries_count = footer_u32(self.marks.binaries().len() - binaries_start);
        template.variable_count = 0;
        Ok(end)
    }
}

#[cfg(test)]
impl Templates {
    /// Chunks of `column` that matched a template.
    pub(super) fn hit_count(&self, column: u32) -> u32 {
        self.columns[column as usize].hits
    }

    /// Chunks of `column` that were compared with a template and did not match.
    pub(super) fn miss_count(&self, column: u32) -> u32 {
        self.columns[column as usize].misses
    }

    /// Whether `column` has a template for its next chunk to be compared with.
    pub(super) fn has_template(&self, column: u32) -> bool {
        self.columns[column as usize].size.is_some()
    }

    /// How many lengths the template of `column` remembers as varying.
    pub(super) fn variable_count(&self, column: u32) -> u8 {
        self.columns[column as usize].variable_count
    }

    /// Chunks that matched only by being compared a second time.
    pub(super) const fn stepped_count(&self) -> u32 {
        self.stepped_count
    }

    /// Where the template chunk of `column` starts, if the column has a template.
    pub(super) fn template_start(&self, column: u32) -> Option<usize> {
        let template = self.columns[column as usize];
        template.size.map(|_| template.position as usize)
    }
}

/// Swaps a column's primary template with its parked alternate, keeping the column's
/// `hits`, `misses`, and `alternate` slot index on the primary and clearing `alternate`
/// on the parked copy.
#[inline]
fn swap_alternate(primary: &mut Template, alternate: &mut Template) {
    debug_assert_eq!(alternate.alternate, None);
    let old_primary = *primary;
    let old_alternate = *alternate;
    *primary = Template {
        hits: old_primary.hits,
        misses: old_primary.misses,
        alternate: old_primary.alternate,
        ..old_alternate
    };
    *alternate = Template {
        alternate: None,
        ..old_primary
    };
}

/// The column chunks of a row group from some column on, with what is needed to pass
/// over those that match their templates.
struct Run<'a> {
    /// The templates of those columns. Fewer than the chunks, if the later columns
    /// have no template yet.
    templates: &'a mut [Template],
    /// Parked alternate templates for columns that alternate between two shapes.
    alternates: &'a mut [Template],
    footer: &'a [u8],
    /// The whole mask, which the templates point into.
    mask: &'a [u8],
    /// Where to write the position of each chunk passed over.
    chunk_positions: &'a mut [u32],
}

/// How far a [`Run`] got.
struct RunEnd {
    /// Chunks passed over.
    chunk_count: usize,
    /// Where the last of them ends in the footer.
    end: usize,
}

impl Run<'_> {
    /// Passes over chunks, from the one that starts at `start`, for as long as each
    /// matches its column's template or parked alternate.
    // The loop that most of the pass's time goes to on a file of many row groups. It
    // is its own function, over slices and integers, so that its few values stay in
    // registers: inlined into the pass, they were kept on the stack
    // (`docs/perf/open.md`).
    #[inline(never)]
    fn pass(self, start: usize) -> RunEnd {
        let mut position = start;
        let mut chunk_count = 0;
        for (template, chunk_position) in self.templates.iter_mut().zip(self.chunk_positions) {
            let end = if let Some(end) = matched_end(template, self.footer, self.mask, position) {
                end
            } else {
                let Some(alt_slot) = template.alternate else {
                    break;
                };
                let Some(alternate) = self.alternates.get_mut(usize::from(alt_slot.get() - 1))
                else {
                    break;
                };
                let Some(end) = matched_end(alternate, self.footer, self.mask, position) else {
                    break;
                };
                swap_alternate(template, alternate);
                end
            };
            // Parsing takes the same steps over this chunk as over the template.
            debug_assert_eq!(skip_end(self.footer, position).ok(), Some(end));
            *chunk_position = footer_u32(position);
            template.hits = template.hits.saturating_add(1);
            position = end;
            chunk_count += 1;
        }
        RunEnd {
            chunk_count,
            end: position,
        }
    }
}

/// Finds where each of a run of chunks starts by parsing them. Where each one starts
/// is written to its entry of `chunk_positions`, and where the last ends is returned.
// Note: its own function for the same reason as `Run::pass`. This loop is all of opening
// a file whose chunks cannot be compared, and inlined into the pass its speed moved by a
// tenth with unrelated changes to the pass (`docs/perf/open.md`).
#[inline(never)]
pub(super) fn chunks_parse(
    footer: &[u8],
    start: usize,
    chunk_positions: &mut [u32],
) -> Result<usize, FooterError> {
    let mut reader = CompactReader::new(footer, start);
    for chunk_position in chunk_positions {
        *chunk_position = footer_u32(reader.position());
        reader.skip(ElementType::Struct)?;
    }
    Ok(reader.position())
}

/// Where the struct that starts at `start` ends, by parsing it.
fn skip_end(footer: &[u8], start: usize) -> Result<usize, FooterError> {
    let mut reader = CompactReader::new(footer, start);
    reader.skip(ElementType::Struct)?;
    Ok(reader.position())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encodes a 5-byte Thrift compact struct with two i32 fields (field ids 1 and 2).
    fn struct_fields_1_2() -> [u8; 5] {
        // delta 1, I32 (5) -> 0x15, val 1 -> 0x02; delta 1, I32 -> 0x15, val 1 -> 0x02; stop 0x00.
        [0x15, 0x02, 0x15, 0x02, 0x00]
    }

    /// Encodes a 5-byte Thrift compact struct with two i32 fields (field ids 2 and 3).
    fn struct_fields_2_3() -> [u8; 5] {
        // delta 2, I32 (5) -> 0x25, val 1 -> 0x02; delta 1, I32 -> 0x15, val 1 -> 0x02; stop 0x00.
        [0x25, 0x02, 0x15, 0x02, 0x00]
    }

    #[test]
    fn full_mask_budget_keeps_healthy_template_alive_across_single_miss() {
        let shape_a = struct_fields_1_2();
        let shape_b = struct_fields_2_3();
        let mut footer = Vec::new();
        let mut bounds = vec![0_usize];
        // Row groups 0, 1, 3, 4 have shape A; row group 2 is an outlier with shape B.
        for chunk in [shape_a, shape_a, shape_b, shape_a, shape_a] {
            footer.extend_from_slice(&chunk);
            bounds.push(footer.len());
        }
        // Budget permits building 1 template (`shape_a.len() >= size_of::<u32>()`), then
        // fills the mask so no replacement can be built when row group 2 misses.
        let mut templates = Templates::new(128, 5);
        templates.mask_size_max = shape_a.len();
        for bound in bounds.windows(2) {
            let mut pos = [u32::MAX];
            let end = templates
                .chunks_locate(&footer, bound[0], &mut pos)
                .unwrap();
            assert_eq!(end, bound[1]);
        }
        // Template from RG 0 matched RG 1, missed RG 2 without being evicted, and then
        // matched RG 3 and RG 4.
        assert!(templates.has_template(0));
        assert_eq!(templates.miss_count(0), 1);
        assert_eq!(templates.hit_count(0), 3);
    }

    #[test]
    fn run_pass_promotes_matching_alternate_to_primary() {
        let shape_a = struct_fields_1_2();
        let shape_b = struct_fields_2_3();
        let mut footer = Vec::new();
        let mut bounds = vec![0_usize];
        // RG 0: A (primary = A)
        // RG 1: B (misses A, parks A as alternate, primary = B)
        // RG 2: A (in Run::pass, hits alternate A and promotes A back to primary)
        // RG 3: A (hits primary A directly)
        for chunk in [shape_a, shape_b, shape_a, shape_a] {
            footer.extend_from_slice(&chunk);
            bounds.push(footer.len());
        }
        let mut templates = Templates::new(1024, 4);
        let locate = |state: &mut Templates, rg: usize| {
            let mut pos = [u32::MAX];
            let end = state.chunks_locate(&footer, bounds[rg], &mut pos).unwrap();
            assert_eq!(end, bounds[rg + 1]);
            assert_eq!(pos[0], bounds[rg] as u32);
        };

        locate(&mut templates, 0);
        assert_eq!(templates.template_start(0), Some(bounds[0]));

        locate(&mut templates, 1);
        assert_eq!(templates.template_start(0), Some(bounds[1]));
        assert_eq!(templates.miss_count(0), 1);
        assert_eq!(templates.alternates.len(), 1);
        assert_eq!(templates.alternates[0].position, bounds[0] as u32);
        assert_eq!(templates.alternates[0].alternate, None);

        // RG 2 matches alternate A in Run::pass and promotes A back to primary.
        locate(&mut templates, 2);
        assert_eq!(templates.template_start(0), Some(bounds[0]));
        assert_eq!(templates.alternates[0].position, bounds[1] as u32);
        assert_eq!(templates.alternates[0].alternate, None);
        assert_eq!(templates.hit_count(0), 1);
        assert_eq!(templates.miss_count(0), 1);

        // RG 3 hits primary A directly.
        locate(&mut templates, 3);
        assert_eq!(templates.template_start(0), Some(bounds[0]));
        assert_eq!(templates.hit_count(0), 2);
        assert_eq!(templates.miss_count(0), 1);
    }

    #[test]
    fn stepped_end_skips_known_variables_and_learns_beyond_resync_max() {
        use crate::thrift::test_support::{Value, encoded};

        // Struct with 10 i32 fields; value 1 encodes in 1 byte, value 200 in 2 bytes.
        let make_chunk = |wide_mask: u16| -> Vec<u8> {
            let fields = (1_i16..=10)
                .map(|id| {
                    let val = if (wide_mask & (1 << (id - 1))) != 0 {
                        200
                    } else {
                        1
                    };
                    (id, Value::I32(val))
                })
                .collect();
            encoded(&Value::Struct(fields))
        };

        let rg0 = make_chunk(0b00_0000_0000); // all 1-byte
        let rg1 = make_chunk(0b00_0001_1111); // first 5 grow to 2 bytes (5 new)
        let rg2 = make_chunk(0b11_1111_1111); // all 10 are 2 bytes (5 known + 5 new = 10 > 8)
        let rg3 = make_chunk(0b00_0111_1111); // 5 known + 2 new = 7 <= 8

        let mut footer = Vec::new();
        let mut bounds = vec![0_usize];
        for chunk in [&rg0, &rg1, &rg2, &rg3] {
            footer.extend_from_slice(chunk);
            bounds.push(footer.len());
        }

        // row_group_count = 10 < DRIFT_ROW_GROUPS_LEFT_MIN (32), so RG 1 remembers the 5
        // variables rather than rebuilding.
        let mut templates = Templates::new(4096, 10);
        let mut pos = [u32::MAX];
        assert_eq!(
            templates
                .chunks_locate(&footer, bounds[0], &mut pos)
                .unwrap(),
            bounds[1]
        );
        assert_eq!(templates.variable_count(0), 0);

        assert_eq!(
            templates
                .chunks_locate(&footer, bounds[1], &mut pos)
                .unwrap(),
            bounds[2]
        );
        assert_eq!(templates.variable_count(0), 5);
        assert_eq!(templates.template_start(0), Some(bounds[0]));

        // RG 2 differs in all 10 fields (> RESYNC_COUNT_MAX = 8), but 5 are already
        // known, so stepped_end skips those 5 and reports only the 5 new ones.
        let stepped = stepped_end(&templates.columns[0], &footer, &templates.marks, bounds[2])
            .expect("stepped_end should skip 5 known variables and discover 5 new ones");
        assert_eq!(stepped.end, bounds[3]);
        assert_eq!(stepped.variables().len(), 5);

        // RG 3 differs in the 5 known + 2 new fields (7 <= VARIABLE_COUNT_MAX = 8), so
        // chunks_locate merges the 2 new variables into the template.
        assert_eq!(
            templates
                .chunks_locate(&footer, bounds[3], &mut pos)
                .unwrap(),
            bounds[4]
        );
        assert_eq!(templates.variable_count(0), 7);
        assert_eq!(templates.template_start(0), Some(bounds[0]));
    }
}
