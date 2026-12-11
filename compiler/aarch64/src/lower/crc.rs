//! Select CRC32B for eight unrolled reflected polynomial steps.
use super::*;

impl Lower<'_> {
    pub(super) fn lower_crc_byte(&mut self, rd: Reg, a: Value, b: Value) -> bool {
        let Some((state, poly)) = whizzler_ir::crc::reflected_byte(self.f, [a, b], |v| self.iconst(v))
        else {
            return false;
        };
        let op = if poly == 0xedb8_8320 {
            AluOp::Crc32b
        } else {
            AluOp::Crc32cb
        };
        // CRC32B includes the byte XOR. When the IR supplies a full
        // accumulator instead, advance it with a zero byte.
        let inputs = self
            .f
            .value_inst(state)
            .filter(|d| self.c.inst_block[d.index()] == self.cur_block)
            .and_then(|_| whizzler_ir::crc::byte_input(self.f, state));
        let (acc, byte) = inputs.map_or((state, None), |(acc, byte)| (acc, Some(byte)));
        self.c.uses[self.f.resolve(acc).index()] += 1;
        let rm = if let Some(byte) = byte {
            self.c.uses[self.f.resolve(byte).index()] += 1;
            self.value_reg(byte)
        } else {
            zero_reg()
        };
        self.consume(a);
        self.consume(b);
        let rn = self.value_reg(acc);
        self.emit(MInst::AluRRR {
            op,
            sz: Size::W,
            rd,
            rn,
            rm,
        });
        true
    }
}
