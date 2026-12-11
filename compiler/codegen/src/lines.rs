//! Source locations of machine instructions (debug info): a backend keeps
//! one [`whizzler_ir::pack_loc`] location per machine instruction, in a table
//! parallel to its instruction list (empty without debug info), and its
//! emitter turns the changes of location into line-table rows.
//!
//! The table is best effort: a pass that removes instructions passes its
//! mask to [`compact_locs`]; a table that no longer has the length of the
//! instruction list is dropped, and the rows fall back to one per block
//! and per call.

/// After a pass removed the instructions `gone` marks (`now` are left):
/// removes their entries from `locs`. Nothing to do without debug info
/// (`locs` is empty) or when the pass removed nothing.
pub fn compact_locs(locs: &mut Vec<u64>, gone: &[bool], now: usize) {
    if locs.is_empty() || locs.len() == now {
        return;
    }
    let mut k = 0;
    locs.retain(|_| {
        let keep = !gone.get(k).copied().unwrap_or(false);
        k += 1;
        keep
    });
    if locs.len() != now {
        locs.clear();
    }
}

/// A line-table row for the code emitted from offset `at` on, at `loc`:
/// nothing when `loc` is none (0) or is the location in effect (`cur`).
/// A row no code was emitted for is replaced.
#[inline]
pub fn line_row(lines: &mut Vec<(u32, u64)>, cur: &mut u64, at: u32, loc: u64) {
    if loc == 0 || loc == *cur {
        return;
    }
    *cur = loc;
    match lines.last_mut() {
        Some(l) if l.0 == at => l.1 = loc,
        _ => lines.push((at, loc)),
    }
}
