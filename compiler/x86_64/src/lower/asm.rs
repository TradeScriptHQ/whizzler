//! Inline `asm!` blocks: operands in fixed registers around the code, like a call without the call.

use super::*;
use crate::asm::{AsmArg, parse};

impl Lower<'_> {
    pub(super) fn lower_asm(&mut self, inst: Inst, desc: &str, args: &[Value]) -> R<()> {
        let f = self.f;
        let Some(d) = parse(desc) else {
            return Err(CodegenError::Invalid(format!("malformed inline assembly descriptor {desc}")));
        };
        if d.args.len() != args.len() || d.rets.len() != f.inst_results(inst).count() {
            return Err(CodegenError::Invalid(format!("inline assembly {desc}: operand count")));
        }
        let mut uses = PRegSet::EMPTY;
        let mut moves: SmallVec<[(Reg, Reg, Type); 8]> = SmallVec::new();
        let mut syms: SmallVec<[Option<(RelocTarget, i32)>; 8]> = SmallVec::new();
        for (&a, spec) in args.iter().zip(&d.args) {
            match *spec {
                AsmArg::Sym => {
                    let Some(&InstData::SymbolAddr { sym, offset }) = f.value_inst_data(f.resolve(a)) else {
                        return unsupported("inline assembly symbol operand that is not a symbol address");
                    };
                    let (target, _) = self.symbol_target(sym)?;
                    self.consume(a);
                    syms.push(Some((target, offset)));
                }
                AsmArg::Reg(ty, p) => {
                    if self.value_type(a) != ty {
                        return Err(CodegenError::Invalid(format!("inline assembly {desc}: operand type {}", self.value_type(a))));
                    }
                    let r = self.value_reg(a);
                    moves.push((Reg::preg(p), r, ty));
                    uses.insert(p);
                    syms.push(None);
                }
            }
        }
        let relocs = d
            .relocs
            .iter()
            .map(|r| {
                let (target, offset) = syms[r.arg].expect("parse checks relocation operands");
                whizzler_codegen::Reloc { offset: r.offset, kind: r.kind, target, addend: r.addend + i64::from(offset) }
            })
            .collect();
        for (p, r, ty) in moves {
            self.emit(copy_inst(ty, p, r));
        }
        let mut defs = PRegSet::EMPTY;
        for &(_, p) in &d.rets {
            defs.insert(p);
        }
        let clobbers = d.clobbers.union(defs);
        self.c.asm_regs = self.c.asm_regs.union(clobbers).union(uses);
        self.c.has_calls |= d.stack;
        let info = self.push_call_info(CallInfo { uses, defs, clobbers, vararg_xmm: None, nounwind: true });
        let idx = self.c.asm.len() as u32;
        self.c.asm.push((d.code, relocs));
        self.emit(MInst::Asm { idx, info });
        for (r, &(ty, p)) in f.inst_results(inst).zip(&d.rets) {
            if self.c.uses[r.index()] == 0 {
                continue;
            }
            let rd = self.value_vreg(r);
            self.emit(copy_inst(ty, rd, Reg::preg(p)));
        }
        Ok(())
    }
}
