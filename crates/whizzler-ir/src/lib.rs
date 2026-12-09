//! # whizzler IR
//!
//! The intermediate representation of the whizzler compiler backend: a compact,
//! index-based SSA form with block parameters, designed for fast
//! construction (directly from rustc MIR), cheap cloning (for inlining) and
//! data-parallel compilation (each [`Function`] is independent; a
//! [`ModuleDecls`] is shared read-only).
//!
//! Layering:
//! * `whizzler-ir` (this crate): data structures, builder, text format, verifier, CFG analyses.
//! * `whizzler-opt`: target-independent optimization passes.
//! * `whizzler-codegen`: target-independent machine layer (ISA trait, register allocation).
//! * `whizzler-aarch64`, ...: instruction selection and encoding per ISA.
//! * `whizzler-object`: object file emission (Mach-O, ...).

pub mod analysis;
pub mod body_cache;
pub mod builder;
pub mod crc;
mod entity;
mod function;
mod inst;
mod module;
pub mod print;
pub mod sidecar;
pub mod threads;
mod types;
pub mod unwind;
pub mod verify;
pub(crate) mod wire;

pub use entity::*;
pub use function::*;
pub use inst::*;
pub use module::*;
pub use types::*;

/// Deterministic binary encoding of a [`FuncDecl`] for content-addressed caching.
pub fn encode_func_decl_into(buf: &mut Vec<u8>, d: &FuncDecl) {
    let mut w = wire::Writer::new(buf);
    wire::write_func_decl(&mut w, d);
}

/// Deterministic binary encoding of a [`Function`] (including locations) for
/// content-addressed caching.
pub fn encode_function_into(buf: &mut Vec<u8>, f: &Function) {
    let mut w = wire::Writer::new(buf);
    wire::write_function(&mut w, f, true);
}
