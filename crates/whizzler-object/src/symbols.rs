//! Symbols of a module's declarations, created on first use (ELF and COFF
//! writers). `Import` declarations only become undefined symbols when a
//! relocation refers to them: an unused declaration must not make the link
//! fail.

use whizzler_codegen::RelocTarget;
use whizzler_ir::{DataId, DataKind, FuncId, Linkage, ModuleDecls};
use object::write::{Object, Symbol, SymbolId, SymbolSection};
use object::{SymbolFlags, SymbolKind, SymbolScope};
use rustc_hash::FxHashMap;

pub(crate) struct Symbols<'a> {
    decls: &'a ModuleDecls,
    /// Scope given to undefined symbols.
    undefined_scope: SymbolScope,
    /// Per function declaration; the writer fills in the defined ones.
    pub(crate) funcs: Vec<Option<SymbolId>>,
    /// Per data declaration; the writer fills in the defined ones.
    pub(crate) datas: Vec<Option<SymbolId>>,
    /// Runtime-library symbols (memcpy, __udivti3, ...) that no declaration names.
    extra: FxHashMap<&'static str, SymbolId>,
}

impl<'a> Symbols<'a> {
    pub(crate) fn new(decls: &'a ModuleDecls, undefined_scope: SymbolScope) -> Self {
        Symbols {
            decls,
            undefined_scope,
            funcs: vec![None; decls.funcs.len()],
            datas: vec![None; decls.datas.len()],
            extra: FxHashMap::default(),
        }
    }

    fn undefined(&self, name: &str, kind: SymbolKind, weak: bool) -> Symbol {
        let (raw, _) = crate::parse_symbol_name(name);
        Symbol {
            name: raw.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind,
            scope: self.undefined_scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        }
    }

    pub(crate) fn func(&mut self, obj: &mut Object<'_>, f: FuncId) -> SymbolId {
        if let Some(s) = self.funcs[f.index()] {
            return s;
        }
        let decl = self.decls.func(f);
        let s = obj.add_symbol(self.undefined(&decl.name, SymbolKind::Text, decl.linkage == Linkage::WeakImport));
        self.funcs[f.index()] = Some(s);
        s
    }

    pub(crate) fn data(&mut self, obj: &mut Object<'_>, d: DataId) -> SymbolId {
        if let Some(s) = self.datas[d.index()] {
            return s;
        }
        let decl = self.decls.data(d);
        let kind = if decl.kind == DataKind::ThreadLocal { SymbolKind::Tls } else { SymbolKind::Data };
        let s = obj.add_symbol(self.undefined(&decl.name, kind, decl.linkage == Linkage::WeakImport));
        self.datas[d.index()] = Some(s);
        s
    }

    pub(crate) fn target(&mut self, obj: &mut Object<'_>, t: RelocTarget) -> SymbolId {
        match t {
            RelocTarget::Func(f) => self.func(obj, f),
            RelocTarget::Data(d) => self.data(obj, d),
            RelocTarget::LibCall(lc) => {
                let n = lc.symbol_name();
                if let Some(f) = self.decls.func_by_name(n) {
                    let s = self.func(obj, f);
                    // A compiler-generated libcall is a strong reference, even
                    // when a source-level weak pointer also names this function.
                    if self.decls.func(f).linkage == Linkage::WeakImport {
                        obj.symbol_mut(s).weak = false;
                    }
                    return s;
                }
                if let Some(d) = self.decls.data_by_name(n) {
                    let s = self.data(obj, d);
                    if self.decls.data(d).linkage == Linkage::WeakImport {
                        obj.symbol_mut(s).weak = false;
                    }
                    return s;
                }
                if let Some(&s) = self.extra.get(n) {
                    return s;
                }
                let kind = if lc.is_data() { SymbolKind::Data } else { SymbolKind::Text };
                let s = obj.add_symbol(self.undefined(n, kind, false));
                self.extra.insert(n, s);
                s
            }
            RelocTarget::WasmStackPointer | RelocTarget::WasmIndirectTable | RelocTarget::WasmType(_) | RelocTarget::WasmUmulhi64 => {
                unreachable!("Wasm relocation target in ELF/COFF symbol table")
            }
        }
    }
}
