//! Stack-smashing protection (rustc's `-Z stack-protector`).
//!
//! [`protect`] runs right before instruction selection (after optimization
//! and i128 legalization) on a function whose
//! [`Function::stack_protector`] asks for it. It rewrites a copy so that:
//!
//! * the entry block stores the platform's guard value in a dedicated
//!   8-byte *canary* slot (a volatile store);
//! * every `return` first reloads the canary (volatile) and the guard,
//!   compares them and, when they differ, branches to one cold block that
//!   calls the failure handler (`__stack_chk_fail()`, or
//!   `__security_check_cookie(canary)` on Windows MSVC) and traps.
//!
//! The guard is read by a `call` of the reserved function id
//! `libcall_func_id(LibCall::StackChkGuard)` with signature `() -> i64`. It
//! is not a call: the ISA lowers it in place to the platform's guard load
//! ([`GUARD_CALL`]): `___stack_chk_guard` through the GOT on Darwin,
//! `__stack_chk_guard` through the GOT on Linux AArch64, `%fs:0x28` on
//! Linux x86-64, `__security_cookie` on Windows MSVC.
//!
//! The ISA's frame layout puts the canary slot above every other stack slot
//! (right below the callee-saved registers, the saved frame pointer and the
//! return address), so a buffer overflowing upward overwrites the canary
//! before anything the epilogue restores. The check sits between a call in
//! tail position and its `return`, so a protected function makes no tail
//! calls: its frame (and canary) stays alive until the check ran.

use whizzler_ir::*;

use crate::isa::LibCall;
use crate::legalize::libcall_func_id;

/// The pseudo-call that loads the guard value (see the module docs).
pub const GUARD_CALL: LibCall = LibCall::StackChkGuard;

/// Smallest buffer `StackProtector::Basic` protects (LLVM's
/// `ssp-buffer-size`).
pub const BASIC_BUFFER_SIZE: u32 = 8;

/// The failure handler of a target.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum FailHandler {
    /// `__stack_chk_fail()` (Darwin, Linux, MinGW).
    StackChkFail,
    /// `__security_check_cookie(canary)` (Windows MSVC): it compares the
    /// argument with `__security_cookie` and reports the failure.
    SecurityCheckCookie,
}

/// Does `f` get a canary? `Basic` looks for a stack slot shaped like a
/// byte buffer (alignment 1, at least [`BASIC_BUFFER_SIZE`] bytes),
/// `Strong` for any stack slot, `All` takes every function.
pub fn needs_canary(f: &Function) -> bool {
    if f.ptr_32 {
        // No 32-bit target implements a guard load (WebAssembly has no
        // addressable native stack frame to protect).
        return false;
    }
    match f.stack_protector {
        StackProtector::None => false,
        StackProtector::Basic => f.slots.iter().any(|s| s.align <= 1 && s.size >= BASIC_BUFFER_SIZE),
        StackProtector::Strong => f.slots.iter().any(|s| s.size > 0),
        StackProtector::All => true,
    }
}

/// The protected copy of `f` and its canary slot, or `None` when `f` needs
/// no canary (see [`needs_canary`]) or never returns.
pub fn protect(f: &Function, fail: FailHandler) -> Option<(Function, StackSlot)> {
    if !needs_canary(f) {
        return None;
    }
    let entry = f.entry_block()?;
    let returns: Vec<Block> = f
        .layout
        .iter()
        .copied()
        .filter(|&b| f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Return { .. })))
        .collect();
    if returns.is_empty() {
        // Nothing would ever check the canary.
        return None;
    }
    let mut g = f.clone();
    let slot = g.create_stack_slot(8, 8);
    let flags = MemFlags(MemFlags::VOLATILE.0 | MemFlags::STACK.0 | MemFlags::ALIGNED.0 | MemFlags::NOTRAP.0);
    let guard_id = libcall_func_id(GUARD_CALL);

    // Prologue: canary = guard.
    let load_guard = g.make_inst(InstData::Call { callee: guard_id, args: ValueList::EMPTY }, &[Type::I64]);
    let guard = g.first_result(load_guard);
    let addr_inst = g.make_inst(InstData::StackAddr { slot, offset: 0 }, &[Type::I64]);
    let addr = g.first_result(addr_inst);
    let store = g.make_inst(InstData::Store { flags, value: guard, addr, offset: 0 }, &[]);
    g.blocks[entry.index()].insts.splice(0..0, [load_guard, addr_inst, store]);

    // The shared failure block.
    let fail_block = g.create_block();
    g.blocks[fail_block.index()].cold = true;
    let fail_args: Vec<Value> = match fail {
        FailHandler::StackChkFail => Vec::new(),
        FailHandler::SecurityCheckCookie => vec![g.append_block_param(fail_block, Type::I64)],
    };
    let (handler, sig) = match fail {
        FailHandler::StackChkFail => (LibCall::StackChkFail, Signature::new(&[], &[])),
        FailHandler::SecurityCheckCookie => (LibCall::SecurityCheckCookie, Signature::new(&[Type::I64], &[])),
    };
    debug_assert_eq!(crate::legalize::libcall_signature(handler), sig);
    let args = g.make_list(&fail_args);
    let call = g.make_inst(InstData::Call { callee: libcall_func_id(handler), args }, &[]);
    let trap = g.make_inst(InstData::Trap { code: TrapCode(0) }, &[]);
    g.blocks[fail_block.index()].insts.extend([call, trap]);

    // Epilogues: check before every `return`.
    for b in returns {
        let ret = g.blocks[b.index()].insts.pop().expect("block ends in a return");
        let ok = g.create_block();
        g.blocks[ok.index()].cold = g.blocks[b.index()].cold;
        g.blocks[ok.index()].insts.push(ret);
        let addr_inst = g.make_inst(InstData::StackAddr { slot, offset: 0 }, &[Type::I64]);
        let addr = g.first_result(addr_inst);
        let canary_inst = g.make_inst(InstData::Load { ty: Type::I64, flags, addr, offset: 0 }, &[Type::I64]);
        let canary = g.first_result(canary_inst);
        let load_guard = g.make_inst(InstData::Call { callee: guard_id, args: ValueList::EMPTY }, &[Type::I64]);
        let guard = g.first_result(load_guard);
        let cmp = g.make_inst(InstData::Icmp { cc: IntCC::Ne, args: [canary, guard] }, &[Type::I8]);
        let smashed = g.first_result(cmp);
        let then_args: &[Value] = if fail_args.is_empty() { &[] } else { &[canary] };
        let then_dest = g.block_call(fail_block, then_args);
        let else_dest = g.block_call(ok, &[]);
        let br = g.make_inst(InstData::Brif { cond: smashed, then_dest, else_dest }, &[]);
        g.blocks[b.index()].insts.extend([addr_inst, canary_inst, load_guard, cmp, br]);
        // The return keeps its place in the block order.
        let at = g.layout.iter().position(|&x| x == b).expect("return block in layout");
        g.layout.insert(at + 1, ok);
        if let Some(at) = g.emit_order.iter().position(|&x| x == b) {
            g.emit_order.insert(at + 1, ok);
        }
    }
    g.layout.push(fail_block);
    if !g.emit_order.is_empty() {
        g.emit_order.push(fail_block);
    }
    Some((g, slot))
}
