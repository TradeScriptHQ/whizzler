//! Constants, statics, vtables and other data objects.

use whizzler_ir::{DataId, DataKind, DataReloc, Linkage, Symbol as IrSym, Type, Value};
use rustc_abi::Size;
use rustc_attr_ir::{Linkage as RLinkage, lang_items::LangItem};
use rustc_const_eval::interpret::CTFE_ALLOC_SALT;
use rustc_hir::def_id::DefId;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mir::interpret::{AllocId, GlobalAlloc, InitChunk, Scalar, alloc_range, read_target_uint};
use rustc_middle::mir::{ConstOperand, ConstValue};
use rustc_middle::ty::layout::{FnAbiOf, HasTypingEnv};
use rustc_middle::ty::{self, ExistentialTraitRef, Instance, Ty};
use rustc_hir::Mutability;

use crate::base::{FullyMonomorphizedLayoutCx, FunctionCx, ModuleCx, TodoItem};
use crate::place::{CPlace, CValue, Pointer};

pub(crate) fn eval_constant<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, constant: &ConstOperand<'tcx>) -> (ConstValue, Ty<'tcx>) {
    let cv = fx.monomorphize(constant.const_);
    let val = cv.eval(fx.tcx, fx.typing_env(), constant.span).expect("erroneous constant missed by mono item collection");
    (val, cv.ty())
}

pub(crate) fn codegen_constant_operand<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, constant: &ConstOperand<'tcx>) -> CValue<'tcx> {
    let (val, ty) = eval_constant(fx, constant);
    codegen_const_value(fx, val, ty)
}

pub(crate) fn write_constant_operand<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, lval: CPlace<'tcx>, constant: &ConstOperand<'tcx>) {
    let (val, ty) = eval_constant(fx, constant);
    if !write_const_without_uninit(fx, lval, val) {
        let value = codegen_const_value(fx, val, ty);
        lval.write_cvalue(fx, value);
    }
}

/// Uninitialized bytes a constant kept in memory must hold before its copy
/// is split into its initialized parts, and how many parts at most.
const UNINIT_SPLIT_MIN: u64 = 32;
const UNINIT_SPLIT_PARTS: usize = 4;

/// Writes the constant to the memory place `lval` without its
/// uninitialized bytes, when that saves a copy; `false` when the caller has
/// to write it as any other value.
///
/// A constant with uninitialized bytes is a data object whose bytes there
/// are arbitrary: copying them is work nothing can observe.
/// `[const { MaybeUninit::uninit() }; N]`, an empty `heapless`-style vector
/// (a length and `N` uninitialized elements) or `Option::<Big>::None` as a
/// promoted constant are written field by field into a temporary, and the
/// temporary is moved again: with the whole constant copied in, the
/// optimizer sees a slot filled by a `memcpy` and keeps both copies; with
/// only its initialized bytes, it sees a few stores it can send straight to
/// the final destination. Nothing is written for a constant that has no
/// initialized byte.
fn write_const_without_uninit<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, lval: CPlace<'tcx>, val: ConstValue) -> bool {
    let ConstValue::Indirect { alloc_id, offset } = val else { return false };
    let Some(dst) = lval.try_to_ptr() else { return false };
    let layout = lval.layout();
    let size = layout.size;
    if size == Size::ZERO {
        return false;
    }
    let GlobalAlloc::Memory(alloc) = fx.tcx.global_alloc(alloc_id) else { return false };
    let alloc = alloc.inner();
    if offset + size > alloc.size() {
        return false;
    }
    let mut parts: smallvec::SmallVec<[(u64, u64); UNINIT_SPLIT_PARTS]> = smallvec::SmallVec::new();
    let mut init = 0;
    for chunk in alloc.init_mask().range_as_init_chunks(alloc_range(offset, size)) {
        if let InitChunk::Init(r) = chunk {
            let (start, len) = (r.start.bytes() - offset.bytes(), r.end.bytes() - r.start.bytes());
            init += len;
            if parts.len() == UNINIT_SPLIT_PARTS {
                return false;
            }
            parts.push((start, len));
        }
    }
    if parts.is_empty() {
        return true;
    }
    // The scalar representations are loaded and stored as values.
    if !matches!(layout.backend_repr, rustc_abi::BackendRepr::Memory { .. }) || size.bytes() - init < UNINIT_SPLIT_MIN {
        return false;
    }
    // A pointer is one initialized part or none.
    let src = pointer_for_allocation(fx, alloc_id);
    let src = Pointer::new(src).offset_i64(fx, offset.bytes() as i64);
    for (start, len) in parts {
        let (to, from) = (dst.offset_i64(fx, start as i64), src.offset_i64(fx, start as i64));
        fx.emit_memcpy(to, from, len, 1);
    }
    true
}

pub(crate) fn codegen_const_value<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, const_val: ConstValue, ty: Ty<'tcx>) -> CValue<'tcx> {
    let layout = fx.layout_of(ty);
    assert!(layout.is_sized(), "unsized const value");
    if layout.is_zst() {
        return CValue::zst(layout);
    }
    match const_val {
        ConstValue::ZeroSized => unreachable!(),
        ConstValue::Scalar(x) => match x {
            Scalar::Int(int) => {
                let bits = int.to_bits(int.size());
                match layout.backend_repr {
                    rustc_abi::BackendRepr::Scalar(_) => CValue::const_val(fx, layout, bits),
                    _ => {
                        // E.g. a struct with a single integer field but Memory repr.
                        let ty = Type::int(int.size().bits() as u32).expect("odd scalar size");
                        let v = fx.iconst_bits(ty, bits);
                        let place = CPlace::new_stack_slot(fx, layout);
                        place.to_ptr().store(fx, v, whizzler_ir::MemFlags::trusted());
                        place.to_cvalue(fx)
                    }
                }
            }
            Scalar::Ptr(ptr, _size) => {
                let (prov, offset) = ptr.prov_and_relative_offset();
                let alloc_id = prov.alloc_id();
                let base = match fx.tcx.global_alloc(alloc_id) {
                    GlobalAlloc::Memory(alloc) => {
                        if alloc.inner().len() == 0 {
                            fx.bcx.iconst(fx.pointer_type(), alloc.inner().align.bytes() as i64)
                        } else {
                            let id = data_id_for_alloc_id(fx.mcx, alloc_id, alloc.inner().mutability);
                            fx.symbol_addr(IrSym::Data(id))
                        }
                    }
                    GlobalAlloc::Function { instance, .. } => {
                        let id = fx.mcx.get_func(instance);
                        fx.symbol_addr(IrSym::Func(id))
                    }
                    GlobalAlloc::VTable(ty, dyn_ty) => {
                        let tr = dyn_ty.principal().map(|p| fx.tcx.instantiate_bound_regions_with_erased(p));
                        vtable_addr(fx, ty, tr)
                    }
                    GlobalAlloc::TypeId { .. } => {
                        let v = fx.const_scalar_value(layout, offset.bytes() as u128);
                        return CValue::by_val(v, layout);
                    }
                    GlobalAlloc::Static(def_id) => {
                        let id = data_id_for_static(fx.mcx, def_id, false);
                        if fx.tcx.codegen_fn_attrs(def_id).flags.contains(CodegenFnAttrFlags::THREAD_LOCAL) {
                            fx.bcx.tls_addr(id)
                        } else if dllimport_static(fx.tcx, def_id) {
                            // The DLL's import library provides an address slot for data.
                            // Load the base first so field offsets apply to the pointee.
                            let name = format!("__imp_{}", fx.mcx.module.decls.data(id).name);
                            let slot = fx.mcx.module.declare_data(&name, Linkage::Import, DataKind::ReadOnly);
                            let addr = fx.symbol_addr(IrSym::Data(slot));
                            fx.bcx.load(fx.pointer_type(), whizzler_ir::MemFlags::trusted(), addr, 0)
                        } else {
                            fx.symbol_addr(IrSym::Data(id))
                        }
                    }
                };
                let val = if offset.bytes() != 0 { fx.bcx.iadd_imm(base, offset.bytes() as i64) } else { base };
                CValue::by_val(val, layout)
            }
        },
        ConstValue::Indirect { alloc_id, offset } => {
            let p = pointer_for_allocation(fx, alloc_id);
            CValue::by_ref(Pointer::new(p).offset_i64(fx, offset.bytes() as i64), layout)
        }
        ConstValue::Slice { alloc_id, meta } => {
            let ptr = pointer_for_allocation(fx, alloc_id);
            let len = fx.bcx.iconst(fx.pointer_type(), meta as i64);
            CValue::by_val_pair(ptr, len, layout)
        }
    }
}

fn pointer_for_allocation(fx: &mut FunctionCx<'_, '_, '_>, alloc_id: AllocId) -> Value {
    let alloc = fx.tcx.global_alloc(alloc_id).unwrap_memory();
    let id = data_id_for_alloc_id(fx.mcx, alloc_id, alloc.inner().mutability);
    fx.symbol_addr(IrSym::Data(id))
}

pub(crate) fn pointer_for_anonymous_str(fx: &mut FunctionCx<'_, '_, '_>, msg: &str) -> Value {
    let alloc_id = fx.tcx.allocate_bytes_dedup(msg.as_bytes(), CTFE_ALLOC_SALT);
    pointer_for_allocation(fx, alloc_id)
}

pub(crate) fn data_id_for_alloc_id(mcx: &mut ModuleCx<'_>, alloc_id: AllocId, mutability: Mutability) -> DataId {
    if let Some(&id) = mcx.anon_allocs.get(&alloc_id) {
        return id;
    }
    let kind = if mutability.is_mut() { DataKind::Writable } else { DataKind::ReadOnly };
    let name = format!("__whizzler_alloc.{}", mcx.anon_allocs.len());
    let id = mcx.module.declare_data(&name, Linkage::Local, kind);
    mcx.anon_allocs.insert(alloc_id, id);
    mcx.todo.push(TodoItem::Alloc(alloc_id));
    id
}

pub(crate) fn vtable_addr<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    ty: Ty<'tcx>,
    trait_ref: Option<ExistentialTraitRef<'tcx>>,
) -> Value {
    let alloc_id = fx.tcx.vtable_allocation((ty, trait_ref));
    let id = data_id_for_alloc_id(fx.mcx, alloc_id, Mutability::Not);
    fx.symbol_addr(IrSym::Data(id))
}

fn dllimport_static(tcx: ty::TyCtxt<'_>, def_id: DefId) -> bool {
    if !tcx.sess.target.is_like_windows {
        return false;
    }
    if tcx.is_foreign_item(def_id)
        && !tcx.codegen_fn_attrs(def_id).flags.contains(CodegenFnAttrFlags::EXTERNALLY_IMPLEMENTABLE_ITEM)
    {
        return tcx.native_library(def_id).is_some_and(|lib| lib.kind.is_dllimport());
    }
    // An upstream Rust crate can be linked as either an rlib or a DLL.
    crate::is_win64(&tcx.sess.target)
        && !def_id.is_local()
        && !tcx.sess.opts.cg.linker_plugin_lto.enabled()
        && !tcx.is_codegened_item(def_id)
}

fn static_linkage(tcx: ty::TyCtxt<'_>, def_id: DefId) -> Linkage {
    let attrs = tcx.codegen_fn_attrs(def_id);
    if let Some(linkage) = attrs.linkage {
        match linkage {
            RLinkage::External => Linkage::Export,
            RLinkage::Internal => Linkage::Local,
            RLinkage::ExternalWeak | RLinkage::WeakAny | RLinkage::WeakODR => Linkage::Weak,
            l => tcx.dcx().fatal(format!("unsupported static linkage {l:?}")),
        }
    } else if tcx.is_reachable_non_generic(def_id) {
        Linkage::Export
    } else {
        Linkage::Hidden
    }
}

/// Rust gives the foreign static the address of a private pointer-sized cell.
fn weak_import_cell<'tcx>(mcx: &mut ModuleCx<'tcx>, instance: Instance<'tcx>, name: &str) -> DataId {
    let tcx = mcx.tcx;
    let ty = instance.ty(tcx, ty::TypingEnv::fully_monomorphized());
    let target = if let ty::Adt(adt, args) = ty.kind()
        && tcx.is_lang_item(adt.did(), LangItem::Option)
        && let ty::FnPtr(sig, header) = args.type_at(0).kind()
    {
        let abi = FullyMonomorphizedLayoutCx(tcx).fn_abi_of_fn_ptr(sig.with(*header), ty::List::empty());
        IrSym::Func(mcx.module.declare_func(name, crate::abi::signature_from_fn_abi(tcx, abi), Linkage::WeakImport))
    } else {
        IrSym::Data(mcx.module.declare_data(name, Linkage::WeakImport, DataKind::ReadOnly))
    };
    *mcx.weak_import_cells.entry(target).or_insert_with(|| {
        // The loader initializes this slot to zero when the weak reference is unresolved.
        let align = tcx.data_layout.pointer_align().bytes() as u32;
        let bytes = vec![0; tcx.data_layout.pointer_size().bytes() as usize];
        mcx.module.decls.anon_data(DataKind::Writable, align, bytes, vec![DataReloc { offset: 0, target, addend: 0 }])
    })
}

fn macho_initializer(section: &str) -> Option<DataKind> {
    let mut fields = section.split(',').map(str::trim);
    let segment = fields.next()?;
    if fields.next()? != "__mod_init_func" {
        return None;
    }
    match (segment, fields.next(), fields.next(), fields.next()) {
        ("__DATA", None, None, None) => Some(DataKind::MachOInitFuncs),
        ("__DATA", Some("mod_init_funcs"), None | Some("" | "none"), None) => Some(DataKind::MachOInitFuncs),
        ("__DATA_CONST", Some("mod_init_funcs"), None | Some("" | "none"), None) => Some(DataKind::MachOConstInitFuncs),
        _ => None,
    }
}

pub(crate) fn data_id_for_static(mcx: &mut ModuleCx<'_>, def_id: DefId, definition: bool) -> DataId {
    if let Some(&(id, was_def)) = mcx.statics.get(&def_id)
        && (was_def || !definition)
    {
        return id;
    }
    let tcx = mcx.tcx;
    let attrs = tcx.codegen_fn_attrs(def_id);
    let instance = Instance::mono(tcx, def_id);
    let symbol_name = crate::instance_symbol_name(tcx, instance);
    if attrs.import_linkage == Some(RLinkage::ExternalWeak) {
        if !matches!(tcx.sess.target.binary_format, rustc_target::spec::BinaryFormat::Elf | rustc_target::spec::BinaryFormat::Wasm) {
            tcx.dcx().fatal(format!("extern_weak static `{symbol_name}` requires ELF or Wasm in rustc_codegen_whizzler"));
        }
        if attrs.flags.contains(CodegenFnAttrFlags::THREAD_LOCAL) {
            tcx.dcx().fatal(format!("extern_weak thread-local static `{symbol_name}` is unsupported in rustc_codegen_whizzler"));
        }
        let id = weak_import_cell(mcx, instance, symbol_name);
        mcx.statics.insert(def_id, (id, true));
        return id;
    }
    if attrs.import_linkage.is_some() {
        tcx.dcx().fatal(format!("static `{symbol_name}` with #[linkage] import is not supported by rustc_codegen_whizzler"));
    }
    let tls = attrs.flags.contains(CodegenFnAttrFlags::THREAD_LOCAL);
    let linkage = if definition { static_linkage(tcx, def_id) } else { Linkage::Import };
    // The anonymous statics made for nested allocations of a static's
    // initializer have no type; their mutability says where they live.
    let nested = matches!(tcx.def_kind(def_id), rustc_hir::def::DefKind::Static { nested: true, .. });
    let kind = if tls {
        DataKind::ThreadLocal
    } else if tcx.sess.target.binary_format == rustc_target::spec::BinaryFormat::MachO
        && let Some(kind) = attrs.link_section.and_then(|s| macho_initializer(s.as_str()))
    {
        kind
    } else if nested {
        if tcx.is_mutable_static(def_id) { DataKind::Writable } else { DataKind::ReadOnly }
    } else if tcx.is_mutable_static(def_id) || !tcx.type_of(def_id).skip_binder().is_freeze(tcx, ty::TypingEnv::fully_monomorphized()) {
        DataKind::Writable
    } else {
        DataKind::ReadOnly
    };
    if mcx.module.decls.func_by_name(symbol_name).is_some() {
        tcx.dcx().fatal(format!("`{symbol_name}` declared as both a static and a function"));
    }
    let id = mcx.module.declare_data(symbol_name, linkage, kind);
    if definition {
        if attrs.flags.contains(CodegenFnAttrFlags::USED_COMPILER) || attrs.flags.contains(CodegenFnAttrFlags::USED_LINKER) {
            mcx.module.decls.datas[id.index()].used = true;
        }
        if let Some(section) = attrs.link_section {
            if tls {
                tcx.dcx().fatal(format!(
                    "thread-local static `{symbol_name}` with #[link_section = \"{}\"] is not supported by rustc_codegen_whizzler",
                    section.as_str()
                ));
            }
            if !kind.is_macho_initializer() {
                mcx.module.decls.datas[id.index()].section = Some(section.as_str().to_string());
            }
        }
    }
    mcx.statics.insert(def_id, (id, definition));
    id
}

pub(crate) fn codegen_static(mcx: &mut ModuleCx<'_>, def_id: DefId) {
    mcx.todo.push(TodoItem::Static(def_id));
    define_all_allocs(mcx);
}

pub(crate) fn codegen_tls_ref<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    def_id: DefId,
    layout: rustc_middle::ty::layout::TyAndLayout<'tcx>,
) -> CValue<'tcx> {
    let ptr = if !def_id.is_local() && fx.tcx.needs_thread_local_shim(def_id) {
        let instance = ty::Instance { def: ty::InstanceKind::Shim(ty::ShimKind::ThreadLocal(def_id)), args: ty::GenericArgs::empty() };
        let id = fx.mcx.get_func(instance);
        let inst = fx.bcx.call(id, &[], &[fx.pointer_type()]);
        fx.bcx.func.first_result(inst)
    } else {
        let id = data_id_for_static(fx.mcx, def_id, false);
        fx.bcx.tls_addr(id)
    };
    CValue::by_val(ptr, layout)
}

/// Emits the contents of every allocation/static referenced so far.
pub(crate) fn define_all_allocs(mcx: &mut ModuleCx<'_>) {
    let tcx = mcx.tcx;
    while let Some(item) = mcx.todo.pop() {
        if !mcx.done.insert(item) {
            continue;
        }
        let (data_id, alloc) = match item {
            TodoItem::Alloc(alloc_id) => {
                let alloc = match tcx.global_alloc(alloc_id) {
                    GlobalAlloc::Memory(a) => a,
                    _ => unreachable!(),
                };
                (data_id_for_alloc_id(mcx, alloc_id, alloc.inner().mutability), alloc)
            }
            TodoItem::Static(def_id) => {
                let alloc = tcx.eval_static_initializer(def_id).unwrap();
                let id = data_id_for_static(mcx, def_id, true);
                if alloc.inner().mutability == Mutability::Mut
                    && mcx.module.decls.data(id).kind == DataKind::ReadOnly
                {
                    mcx.module.decls.datas[id.index()].kind = DataKind::Writable;
                }
                // The same import works with static linkage: the rlib supplies
                // an address cell for each externally visible definition.
                let decl = mcx.module.decls.data(id);
                if crate::is_win64(&tcx.sess.target)
                    && !tcx.sess.opts.cg.linker_plugin_lto.enabled()
                    && (tcx.crate_types().contains(&rustc_structures::CrateType::Rlib)
                        || tcx.sess.lto() == rustc_session::config::Lto::Thin)
                    && matches!(decl.linkage, Linkage::Export | Linkage::Weak | Linkage::Hidden)
                    && decl.kind != DataKind::ThreadLocal
                {
                    let name = format!("__imp_{}", decl.name);
                    // An rlib fixes this pointer at link time, including for a mutable pointee.
                    let cell = mcx.module.declare_data(&name, decl.linkage, DataKind::ReadOnly);
                    let reloc = DataReloc { offset: 0, target: IrSym::Data(id), addend: 0 };
                    mcx.module.decls.define_data(cell, 8, vec![0; 8], vec![reloc]);
                }
                (id, alloc)
            }
        };
        let alloc = alloc.inner();
        let mut bytes = alloc.inspect_with_uninit_and_ptr_outside_interpreter(0..alloc.len()).to_vec();
        let mut relocs = Vec::new();
        let ptr_size = tcx.data_layout.pointer_size();
        for &(offset, prov) in alloc.provenance().ptrs().iter() {
            let alloc_id = prov.alloc_id();
            let off = offset.bytes() as usize;
            let addend = read_target_uint(tcx.data_layout.endian, &bytes[off..off + ptr_size.bytes() as usize]).unwrap();
            let target = match tcx.global_alloc(alloc_id) {
                GlobalAlloc::Function { instance, .. } => IrSym::Func(mcx.get_func(instance)),
                GlobalAlloc::Memory(target_alloc) => {
                    IrSym::Data(data_id_for_alloc_id(mcx, alloc_id, target_alloc.inner().mutability))
                }
                GlobalAlloc::VTable(ty, dyn_ty) => {
                    let tr = dyn_ty.principal().map(|p| tcx.instantiate_bound_regions_with_erased(p));
                    let vt = tcx.vtable_allocation((ty, tr));
                    IrSym::Data(data_id_for_alloc_id(mcx, vt, Mutability::Not))
                }
                GlobalAlloc::TypeId { .. } => continue,
                GlobalAlloc::Static(def_id) => {
                    if tcx.codegen_fn_attrs(def_id).flags.contains(CodegenFnAttrFlags::THREAD_LOCAL) {
                        tcx.dcx().fatal(format!("allocation {alloc_id:?} references thread-local static {def_id:?}"));
                    }
                    IrSym::Data(data_id_for_static(mcx, def_id, false))
                }
            };
            bytes[off..off + ptr_size.bytes() as usize].fill(0);
            relocs.push(DataReloc { offset: off as u32, target, addend: addend as i64 });
        }
        let kind = mcx.module.decls.data(data_id).kind;
        if kind == DataKind::Writable && relocs.is_empty() && bytes.iter().all(|&b| b == 0) {
            mcx.module.decls.datas[data_id.index()].kind = DataKind::Zeroed;
        }
        mcx.module.decls.define_data(data_id, alloc.align.bytes() as u32, bytes, relocs);
    }
}

#[allow(dead_code)]
fn _size(_: Size) {}
