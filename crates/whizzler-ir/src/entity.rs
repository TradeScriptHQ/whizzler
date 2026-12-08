//! Dense `u32` entity handles. Everything in whizzler IR is an index into a flat
//! `Vec`, so passes never chase pointers and functions are cheap to clone and
//! send across threads.

use std::fmt;

macro_rules! entity {
    ($(#[$m:meta])* $name:ident, $prefix:literal) => {
        $(#[$m])*
        #[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);

        impl $name {
            pub const INVALID: Self = $name(u32::MAX);
            #[inline(always)]
            pub fn new(i: usize) -> Self {
                debug_assert!(i < u32::MAX as usize);
                $name(i as u32)
            }
            #[inline(always)]
            pub fn index(self) -> usize {
                self.0 as usize
            }
            #[inline(always)]
            pub fn is_valid(self) -> bool {
                self.0 != u32::MAX
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                if self.is_valid() { write!(f, concat!($prefix, "{}"), self.0) } else { f.write_str(concat!($prefix, "?")) }
            }
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Debug::fmt(self, f)
            }
        }
    };
}

entity!(
    /// An SSA value: an instruction result or a block parameter.
    Value, "v"
);
entity!(
    /// An instruction.
    Inst, "i"
);
entity!(
    /// A basic block.
    Block, "block"
);
entity!(
    /// A function-local stack slot.
    StackSlot, "ss"
);
entity!(
    /// A function signature used by `call_indirect`.
    SigRef, "sig"
);
entity!(
    /// A switch table referenced by a `switch` terminator.
    SwitchRef, "jt"
);
entity!(
    /// A function declared in a [`crate::Module`].
    FuncId, "fn"
);
entity!(
    /// A data object declared in a [`crate::Module`].
    DataId, "data"
);

/// A reference to a module-level symbol.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Symbol {
    Func(FuncId),
    Data(DataId),
}

/// A growable, fixed-capacity bit set used by analyses.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct BitSet {
    words: smallvec::SmallVec<[u64; 2]>,
}

impl BitSet {
    pub fn new(n: usize) -> Self {
        BitSet { words: smallvec::smallvec![0; n.div_ceil(64)] }
    }
    #[inline]
    pub fn insert(&mut self, i: usize) -> bool {
        let (w, b) = (i / 64, 1u64 << (i % 64));
        let was = self.words[w] & b != 0;
        self.words[w] |= b;
        !was
    }
    #[inline]
    pub fn remove(&mut self, i: usize) {
        self.words[i / 64] &= !(1u64 << (i % 64));
    }
    #[inline]
    pub fn contains(&self, i: usize) -> bool {
        self.words.get(i / 64).is_some_and(|w| w & (1u64 << (i % 64)) != 0)
    }
    pub fn clear(&mut self) {
        self.words.iter_mut().for_each(|w| *w = 0);
    }
    pub fn reset(&mut self, n: usize) {
        let len = n.div_ceil(64);
        self.words.clear();
        self.words.resize(len, 0);
    }
    /// `self |= other`; returns true if anything changed.
    pub fn union_with(&mut self, other: &BitSet) -> bool {
        let mut changed = false;
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            let n = *a | *b;
            changed |= n != *a;
            *a = n;
        }
        changed
    }
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let t = w.trailing_zeros() as usize;
                w &= w - 1;
                Some(wi * 64 + t)
            })
        })
    }
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }
    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }
}

impl fmt::Debug for BitSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}
