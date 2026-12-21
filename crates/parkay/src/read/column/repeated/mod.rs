//! A repeated column's two level streams turned into offsets and validity, a block of up
//! to 64 entries at a time ("Levels to offsets, in bulk" in
//! `docs/subsystems/columns.md`).
//!
//! One rule gives every array's length: an entry opens a slot at depth `j` when its
//! repetition level is `<= j` and its definition level is `>= D_j` (`D_0 = 0`). Rows are
//! the slots of depth 0, and the leaf's slots are those of depth `R`, the chunk's maximum
//! repetition level. Each block of entries becomes 64-bit masks, one bit an entry, and
//! every buffer is a few word operations on them: no step looks at one entry at a time.
//!
//! - `block.rs`: paired block masks (`LevelBlocks`), validity/offset bit & ramp writers,
//!   budget cutting (`Cut`, [`WalkStop`]), and [`SlotLevel`].
//! - `walk.rs`: cursor tracking, bulk repeated-run fast path, the 64-entry block walk
//!   (`walk_levels_with`), and [`decode_repeated`].

mod block;
#[cfg(test)]
mod tests;
mod walk;

pub(super) use block::{SlotLevel, WalkStop};
pub(super) use walk::{LeafLevels, RepeatedLevelsInput, WalkBudget, WalkProgress, decode_repeated};
