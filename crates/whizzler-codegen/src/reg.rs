//! Register handles shared by every ISA and the register allocator.
//!
//! A [`Reg`] is either a physical register ([`PReg`], numbered by the ISA in
//! `0..PREG_LIMIT`) or a virtual register ([`VReg`]). Machine instructions
//! are created with virtual registers (plus a few physical ones for ABI
//! constraints); the allocator rewrites every virtual register into a
//! physical one.

use std::fmt;

/// Physical register numbers are below this limit; virtual registers above.
pub const PREG_LIMIT: u32 = 128;

/// Register class of a virtual register: which register bank it lives in
/// and how wide its value is.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
#[repr(u8)]
pub enum RegClass {
    Int = 0,
    /// Scalar float (at most 64 significant bits).
    Float = 1,
    /// 128-bit vector value in the float/SIMD bank. Allocated together with
    /// `Float` (same physical registers), but every move copies all 128
    /// bits, spill slots are 16 bytes (16-byte aligned) and the registers in
    /// [`crate::RegEnv::partially_saved`] count as clobbered by calls.
    Vector = 2,
}

impl RegClass {
    pub const ALL: [RegClass; 3] = [RegClass::Int, RegClass::Float, RegClass::Vector];
    /// Number of register banks.
    pub const NUM_BANKS: usize = 2;
    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }
    /// Register bank (index into [`crate::RegEnv::allocatable`]). Classes of
    /// one bank share physical registers and are allocated together.
    #[inline]
    pub fn bank(self) -> usize {
        match self {
            RegClass::Int => 0,
            RegClass::Float | RegClass::Vector => 1,
        }
    }
    /// Spill-slot size in 8-byte units.
    #[inline]
    pub fn slot_units(self) -> u32 {
        if self == RegClass::Vector { 2 } else { 1 }
    }
}

/// A physical register, numbered by the ISA.
#[derive(Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PReg(pub u8);

impl PReg {
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Debug for PReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "p{}", self.0)
    }
}

/// A virtual register.
#[derive(Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(pub u32);

impl VReg {
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Debug for VReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

/// A physical or virtual register.
#[derive(Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Reg(u32);

impl Reg {
    #[inline]
    pub const fn preg(p: PReg) -> Reg {
        Reg(p.0 as u32)
    }
    #[inline]
    pub const fn vreg(v: VReg) -> Reg {
        Reg(v.0 + PREG_LIMIT)
    }
    #[inline]
    pub fn is_virtual(self) -> bool {
        self.0 >= PREG_LIMIT
    }
    #[inline]
    pub fn as_preg(self) -> Option<PReg> {
        (self.0 < PREG_LIMIT).then_some(PReg(self.0 as u8))
    }
    #[inline]
    pub fn as_vreg(self) -> Option<VReg> {
        (self.0 >= PREG_LIMIT).then(|| VReg(self.0 - PREG_LIMIT))
    }
    /// Physical register number; panics on a virtual register.
    #[inline]
    pub fn to_preg(self) -> PReg {
        debug_assert!(!self.is_virtual(), "unallocated virtual register {self:?}");
        PReg(self.0 as u8)
    }
    #[inline]
    pub fn bits(self) -> u32 {
        self.0
    }
}

impl fmt::Debug for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.as_vreg() {
            Some(v) => write!(f, "{v:?}"),
            None => write!(f, "{:?}", self.to_preg()),
        }
    }
}

impl From<PReg> for Reg {
    fn from(p: PReg) -> Reg {
        Reg::preg(p)
    }
}
impl From<VReg> for Reg {
    fn from(v: VReg) -> Reg {
        Reg::vreg(v)
    }
}

/// A set of physical registers.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct PRegSet(pub [u64; 2]);

impl PRegSet {
    pub const EMPTY: PRegSet = PRegSet([0, 0]);
    #[inline]
    pub const fn with(self, p: PReg) -> PRegSet {
        let mut s = self;
        s.0[(p.0 >> 6) as usize] |= 1 << (p.0 & 63);
        s
    }
    #[inline]
    pub fn insert(&mut self, p: PReg) {
        self.0[(p.0 >> 6) as usize] |= 1 << (p.0 & 63);
    }
    #[inline]
    pub fn remove(&mut self, p: PReg) {
        self.0[(p.0 >> 6) as usize] &= !(1 << (p.0 & 63));
    }
    #[inline]
    pub fn contains(&self, p: PReg) -> bool {
        self.0[(p.0 >> 6) as usize] & (1 << (p.0 & 63)) != 0
    }
    #[inline]
    pub fn union(self, o: PRegSet) -> PRegSet {
        PRegSet([self.0[0] | o.0[0], self.0[1] | o.0[1]])
    }
    #[inline]
    pub fn intersect(self, o: PRegSet) -> PRegSet {
        PRegSet([self.0[0] & o.0[0], self.0[1] & o.0[1]])
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0[0] == 0 && self.0[1] == 0
    }
    pub fn iter(self) -> impl Iterator<Item = PReg> {
        (0..2usize).flat_map(move |w| {
            let mut bits = self.0[w];
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let t = bits.trailing_zeros();
                bits &= bits - 1;
                Some(PReg((w as u32 * 64 + t) as u8))
            })
        })
    }
}

impl fmt::Debug for PRegSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

/// How an instruction accesses a register operand.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum OperandKind {
    /// Read at the start of the instruction.
    Use,
    /// Written at the end of the instruction; may share a register with a
    /// `Use` whose live range ends here.
    Def,
    /// Written before all uses are read: never shares a register with a use.
    EarlyDef,
}

/// A register operand of a machine instruction, as seen by the allocator.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Operand {
    pub reg: Reg,
    pub kind: OperandKind,
}

impl Operand {
    #[inline]
    pub fn new(reg: Reg, kind: OperandKind) -> Self {
        Operand { reg, kind }
    }
}
