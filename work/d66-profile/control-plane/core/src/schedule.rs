//! Scalar reference bounds for speculative rollback. Page ownership, journal
//! writes and actual reclamation happen outside the verified Rust crate.

/// Retain the first row even when no token was emitted, unless the step was empty.
#[inline]
pub fn spec_valid_rows(rows: u32, emitted: u32) -> u32 {
    if emitted >= rows {
        return rows;
    }
    if emitted == 0 { 1 } else { emitted }
}

/// Bound journal reads by the rejected suffix and the circular buffer capacity.
#[inline]
pub fn journal_restore_count(rejected: u32, window: u32) -> u32 {
    if rejected < window { rejected } else { window }
}

/// First page wholly beyond the kept prefix, or `u64::MAX` (release nothing)
/// for invalid dimensions or an overflowing end position.
#[inline]
pub fn spec_page_rollback_first(p0: u64, keep: u64, window: u64) -> u64 {
    if (keep == 0) | (window == 0) | (p0 > u64::MAX - keep) {
        return u64::MAX;
    }
    (p0 + keep - 1) / window + 1
}
