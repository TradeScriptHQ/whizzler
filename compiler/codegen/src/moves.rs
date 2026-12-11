//! Parallel-move sequentialization.
//!
//! A parallel move `{d1 <- s1, d2 <- s2, ...}` reads every source before
//! writing any destination. [`sequentialize`] turns it into an equivalent
//! sequence of ordinary moves, breaking cycles with a single scratch
//! location ([`Loc::Scratch`], a register the ISA reserves for this). Each
//! move carries a tag (the register allocator uses the value's
//! [`crate::RegClass`], so the ISA knows how many bits to copy); the move
//! saving a location into the scratch gets the tag of the value it saves.

use crate::reg::PReg;

/// A value location after register allocation.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Loc {
    Reg(PReg),
    /// A spill slot: offset in 8-byte units from the start of the spill
    /// area (which the ISA aligns to 16 bytes). Values of class
    /// [`crate::RegClass::Vector`] take two units at an even index.
    Stack(u32),
    /// The ISA's reserved scratch register (an integer register wide enough
    /// to hold any 64-bit value). The register allocator never leaves a
    /// `Vector`-class move with this location: it breaks 128-bit cycles
    /// through a dedicated 16-byte spill slot instead.
    Scratch,
    /// A spilled rematerializable value (vreg number): a "load" from it
    /// recomputes the value (e.g. re-materializes a constant). Only ever a
    /// move source.
    Remat(u32),
}

/// Sequentializes the parallel move `moves` (`(src, dst, tag)` triples with
/// distinct destinations) and appends the result to `out`. `work` is
/// scratch space.
pub fn sequentialize<T: Copy + std::fmt::Debug>(
    moves: &[(Loc, Loc, T)],
    work: &mut Vec<(Loc, Loc, T)>,
    out: &mut Vec<(Loc, Loc, T)>,
) {
    sequence(moves, work, out, |_, _| false);
}

/// As in [`sequentialize`], with permission to reuse a completed register
/// copy when its tag describes the same value width as the pending read.
pub(crate) fn sequentialize_with_fanout<T: Copy + std::fmt::Debug + Eq>(
    moves: &[(Loc, Loc, T)],
    work: &mut Vec<(Loc, Loc, T)>,
    out: &mut Vec<(Loc, Loc, T)>,
) {
    sequence(moves, work, out, |a, b| a == b);
}

fn sequence<T: Copy + std::fmt::Debug>(
    moves: &[(Loc, Loc, T)],
    work: &mut Vec<(Loc, Loc, T)>,
    out: &mut Vec<(Loc, Loc, T)>,
    can_reuse: impl Fn(T, T) -> bool,
) {
    let start = out.len();
    work.clear();
    work.extend(moves.iter().copied().filter(|(s, d, _)| s != d));
    debug_assert!(
        {
            let mut ds: Vec<Loc> = work.iter().map(|m| m.1).collect();
            let n = ds.len();
            ds.sort_by_key(|l| format!("{l:?}"));
            ds.dedup();
            ds.len() == n
        },
        "parallel move with duplicate destinations: {moves:?}"
    );
    while !work.is_empty() {
        // Emit any move whose destination is not read by another pending move.
        let mut progressed = false;
        let mut i = 0;
        while i < work.len() {
            let d = work[i].1;
            if !work.iter().any(|m| m.0 == d) {
                out.push(work.swap_remove(i));
                progressed = true;
            } else {
                i += 1;
            }
        }
        if progressed {
            continue;
        }
        // The remaining moves are cycles with one reader of each
        // destination. A completed fanout still holds the initial value
        // of that source, and its destination will not be written again.
        // Only search small bundles to bound the extra work.
        if moves.len() <= 32
            && let Some((reader, backup)) = out[start..].iter().find_map(|&(src, dst, tag)| {
                if !matches!(dst, Loc::Reg(_)) {
                    return None;
                }
                let reader = work.iter().position(|m| m.0 == src && can_reuse(tag, m.2))?;
                Some((reader, dst))
            })
        {
            work[reader].0 = backup;
            continue;
        }
        // Only cycles remain: save one destination in the scratch location
        // (with the tag of the value it holds, i.e. of a move reading it)
        // and redirect its readers.
        let d = work[0].1;
        let tag = work.iter().find(|m| m.0 == d).map_or(work[0].2, |m| m.2);
        out.push((d, Loc::Scratch, tag));
        for m in work.iter_mut() {
            if m.0 == d {
                m.0 = Loc::Scratch;
            }
        }
    }
}
