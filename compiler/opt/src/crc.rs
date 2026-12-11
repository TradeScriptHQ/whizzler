//! Fold eight reflected CRC feedback steps over a byte to two nibble lookups.
//! A 16-entry table occupies 64 bytes. The polynomial comes from the IR.
use crate::{OptLevel, PassCtx, dce, util::make_single_result_inst};
use whizzler_ir::*;

fn byte_step(f: &Function, args: [Value; 2]) -> Option<(Value, u32)> {
    let (state, poly) =
        whizzler_ir::crc::reflected_byte(f, args, |v| f.iconst_value(v).map(|n| u64::from(n as u32)))?;
    // Only introduce a lookup when a byte feeds the running checksum.
    whizzler_ir::crc::byte_input(f, state).map(|_| (state, poly))
}

fn table(decls: &mut ModuleDecls, poly: u32) -> DataId {
    // The table address never escapes. Let object writers fold it like other
    // anonymous read-only allocations and omit its local symbol.
    let mut name = format!("__whizzler_alloc.crc4_{poly:08x}");
    while decls.data_by_name(&name).is_some() || decls.func_by_name(&name).is_some() {
        name.push('_');
    }
    let id = decls.declare_data(&name, Linkage::Local, DataKind::ReadOnly);
    let mut bytes = Vec::with_capacity(64);
    for mut n in 0..16u32 {
        for _ in 0..4 {
            n = (n >> 1) ^ (poly & 0u32.wrapping_sub(n & 1));
        }
        bytes.extend(n.to_le_bytes());
    }
    // Keep every entry in the same 64-byte cache line.
    decls.define_data(id, 64, bytes, Vec::new());
    id
}

fn replace(f: &mut Function, block: Block, end: Inst, mut state: Value, table: DataId, poly: u32) {
    let mut seq = Vec::new();
    let mut emit = |d, ty| {
        let (inst, value) = make_single_result_inst(f, d, ty);
        seq.push(inst);
        value
    };
    let base = emit(
        InstData::SymbolAddr {
            sym: Symbol::Data(table),
            offset: 0,
        },
        Type::PTR,
    );
    let mask = emit(
        InstData::Iconst {
            ty: Type::I32,
            imm: 15,
        },
        Type::I32,
    );
    let four = emit(
        InstData::Iconst {
            ty: Type::I32,
            imm: 4,
        },
        Type::I32,
    );
    let scale = emit(
        InstData::Iconst {
            ty: Type::PTR,
            imm: 2,
        },
        Type::PTR,
    );
    // One step is s' = (s >> 4) ^ table[s & 15]. For IEEE, the
    // low nibble of table[i] is (i << 2) & 15. Compute the second
    // index from the original state so the loads can issue together.
    let second = if poly == 0xedb8_8320 {
        let two = emit(InstData::Iconst { ty: Type::I32, imm: 2 }, Type::I32);
        let low = emit(InstData::Binary { op: BinaryOp::Ishl, args: [state, two] }, Type::I32);
        let high = emit(InstData::Binary { op: BinaryOp::Ushr, args: [state, four] }, Type::I32);
        Some(emit(InstData::Binary { op: BinaryOp::Bxor, args: [low, high] }, Type::I32))
    } else {
        None
    };
    for index in [None, second] {
        let nibble = emit(
            InstData::Binary {
                op: BinaryOp::Band,
                args: [index.unwrap_or(state), mask],
            },
            Type::I32,
        );
        let index = emit(
            InstData::Unary {
                op: UnaryOp::Uext,
                ty: Type::PTR,
                arg: nibble,
            },
            Type::PTR,
        );
        let off = emit(
            InstData::Binary {
                op: BinaryOp::Ishl,
                args: [index, scale],
            },
            Type::PTR,
        );
        let addr = emit(
            InstData::Binary {
                op: BinaryOp::Iadd,
                args: [base, off],
            },
            Type::PTR,
        );
        let entry = emit(
            InstData::Load {
                addr,
                offset: 0,
                ty: Type::I32,
                flags: MemFlags::READONLY.with(MemFlags::NOTRAP),
            },
            Type::I32,
        );
        let shifted = emit(
            InstData::Binary {
                op: BinaryOp::Ushr,
                args: [state, four],
            },
            Type::I32,
        );
        state = emit(
            InstData::Binary {
                op: BinaryOp::Bxor,
                args: [shifted, entry],
            },
            Type::I32,
        );
    }
    let pos = f.block_insts(block).iter().position(|&i| i == end).unwrap();
    f.blocks[block.index()].insts.splice(pos..pos, seq);
    f.replace_uses(f.first_result(end), state);
}

pub fn run(m: &mut Module, level: OptLevel) {
    let mut tables = std::collections::BTreeMap::new();
    for f in m.bodies.iter_mut().flatten() {
        let mut matches = Vec::new();
        for (b, i) in f.layout_insts() {
            if let InstData::Binary {
                op: BinaryOp::Bxor,
                args,
            } = *f.inst(i)
                && f.value_type(f.first_result(i)) == Type::I32
                && let Some((state, poly)) = byte_step(f, args)
            {
                matches.push((b, i, state, poly));
            }
        }
        if matches.is_empty() {
            continue;
        }
        for (b, i, state, poly) in matches {
            let id = *tables
                .entry(poly)
                .or_insert_with(|| table(&mut m.decls, poly));
            replace(f, b, i, state, id, poly);
        }
        f.resolve_all_aliases();
        let cx = PassCtx { decls: &m.decls, level, attrs: None };
        dce::run(f, &cx);
        // The late rewrite introduces a symbol address after the usual LICM pass.
        crate::licm::run(f, &cx);
    }
}
