//! # whizzler-codegen
//!
//! The target-independent machine layer of whizzler:
//!
//! * [`TargetIsa`]: the object-safe interface every instruction-set backend
//!   implements (`whizzler-aarch64`, later `whizzler-x86_64`, ...). A backend turns
//!   one IR [`whizzler_ir::Function`] into a [`CompiledFunction`]: machine code
//!   bytes plus symbolic [`Reloc`]ations and unwind information.
//! * [`Triple`]: target triple parsing.
//! * [`regalloc`]: a linear-scan register allocator with live-range
//!   splitting, written against a tiny register description ([`RegEnv`]) so
//!   every ISA can reuse it.
//! * [`legalize`]: target-independent IR-to-IR legalization (splitting
//!   `i128` into 64-bit halves).
//!
//! The registry that maps a triple to a concrete ISA lives in the `whizzler`
//! facade crate (it depends on all backends; this crate must not).

pub mod isa;
pub mod legalize;
pub mod lines;
pub mod moves;
pub mod reg;
pub mod regalloc;
pub mod stack_protect;
pub mod tls;
pub mod triple;

pub use isa::*;
pub use reg::*;
pub use regalloc::{Edit, Loc, RaBlock, RaFunc, RaInst, RaOutput, RegAllocator, RegEnv};
pub use tls::{TlsModel, TlsOptions};
pub use triple::*;
