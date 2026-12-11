//! Calling convention: rustc `FnAbi` -> whizzler signatures, function prelude,
//! calls, returns and drops.

use whizzler_ir::{AbiParam, ArgExt, Block, IntCC, MemFlags, Signature, Symbol as IrSym, Type, Value};
use rustc_abi::{BackendRepr, CanonAbi, ExternAbi, FieldIdx, Reg, RegKind, Size};
use rustc_index::IndexVec;
use rustc_middle::mir::{self, BasicBlock, Local, Operand, Place, RETURN_PLACE};
use rustc_middle::ty::layout::{FnAbiOf, HasTypingEnv, TyAndLayout};
use rustc_index::Idx;
use rustc_middle::ty::{self, Instance, InstanceKind, ShimKind, Ty, TyCtxt};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_span::Spanned;
use rustc_target::callconv::{ArgAbi, ArgAttribute, ArgAttributes, ArgExtension, CastTarget, FnAbi, IndirectMode, PassMode};
use smallvec::{SmallVec, smallvec};

use crate::base::{FunctionCx, LocalInfo, codegen_operand, codegen_place, pointer_type, scalar_to_ir};
use crate::place::{CPlace, CValue, Pointer, codegen_ice};

fn reg_type(reg: Reg) -> Type {
    match (reg.kind, reg.size.bytes()) {
        (RegKind::Integer, 1) => Type::I8,
        (RegKind::Integer, 2) => Type::I16,
        (RegKind::Integer, 3..=4) => Type::I32,
        (RegKind::Integer, 5..=8) => Type::I64,
        (RegKind::Integer, 9..=16) => Type::I128,
        (RegKind::Float, 2) => Type::F16,
        (RegKind::Float, 4) => Type::F32,
        // Short vector members use the same FP-register carriers as a
        // standalone SIMD argument. No floating-point conversion takes place.
        (RegKind::Float, 8) | (RegKind::Vector { .. }, 8) => Type::F64,
        (RegKind::Vector { .. }, 16) => Type::V128,
        _ => panic!("rustc_codegen_whizzler: unsupported ABI register {reg:?}"),
    }
}

fn arg_extension_of(attrs: ArgAttributes) -> ArgExt {
    match attrs.arg_ext {
        ArgExtension::None => ArgExt::None,
        ArgExtension::Zext => ArgExt::Zext,
        ArgExtension::Sext => ArgExt::Sext,
    }
}

/// `(offset, type)` of each register a cast value is split into.
fn cast_target_to_params(cast: &CastTarget) -> SmallVec<[(Size, Type); 4]> {
    if let Some(offset_from_start) = cast.rest_offset {
        assert_eq!(cast.prefix.len(), 1);
        let first = reg_type(cast.prefix[0]);
        let second = reg_type(cast.rest.unit);
        return smallvec![(Size::ZERO, first), (offset_from_start, second)];
    }
    let (rest_count, rem_bytes) = if cast.rest.unit.size.bytes() == 0 {
        (0, 0)
    } else {
        (cast.rest.total.bytes() / cast.rest.unit.size.bytes(), cast.rest.total.bytes() % cast.rest.unit.size.bytes())
    };
    let mut res = SmallVec::new();
    let mut offset = Size::ZERO;
    let units = cast.prefix.iter().copied().chain((0..rest_count).map(|_| cast.rest.unit));
    for reg in units {
        let ty = reg_type(reg);
        res.push((offset, ty));
        offset += Size::from_bytes(ty.bytes());
    }
    if rem_bytes != 0 {
        assert_eq!(cast.rest.unit.kind, RegKind::Integer);
        res.push((offset, reg_type(Reg { kind: RegKind::Integer, size: Size::from_bytes(rem_bytes) })));
    }
    res
}

pub(crate) fn arg_param_count(mode: &PassMode) -> usize {
    match mode {
        PassMode::Ignore => 0,
        #[cfg(whizzler_rustc_1_102)]
        PassMode::Direct(_) | PassMode::Indirect { .. } => 1,
        #[cfg(whizzler_rustc_1_102)]
        PassMode::Pair(..) | PassMode::IndirectUnsized { .. } => 2,
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Direct(_) | PassMode::Indirect { meta_attrs: None, .. } => 1,
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Pair(..) | PassMode::Indirect { meta_attrs: Some(_), .. } => 2,
        PassMode::Cast { cast, pad_i32_count } => *pad_i32_count as usize + cast_target_to_params(cast).len(),
    }
}

fn arg_abi_params<'tcx>(tcx: TyCtxt<'tcx>, arg: &ArgAbi<'tcx, Ty<'tcx>>) -> SmallVec<[AbiParam; 2]> {
    match arg.mode {
        PassMode::Ignore => smallvec![],
        PassMode::Direct(attrs) => match arg.layout.backend_repr {
            BackendRepr::Scalar(s) => smallvec![AbiParam::with_extension(scalar_to_ir(tcx, s), arg_extension_of(attrs))],
            BackendRepr::SimdVector { .. } => smallvec![AbiParam::new(crate::simd::simd_abi_type(tcx, arg.layout))],
            _ => tcx.dcx().fatal(format!("rustc_codegen_whizzler: unsupported direct argument {:?}", arg.layout.ty)),
        },
        PassMode::Pair(a_attrs, b_attrs) => match arg.layout.backend_repr {
            BackendRepr::ScalarPair { a, b, .. } => smallvec![
                AbiParam::with_extension(scalar_to_ir(tcx, a), arg_extension_of(a_attrs)),
                AbiParam::with_extension(scalar_to_ir(tcx, b), arg_extension_of(b_attrs)),
            ],
            _ => codegen_ice(format_args!("pair pass mode on {:?}", arg.layout.ty)),
        },
        PassMode::Cast { ref cast, pad_i32_count } => {
            let mut v: SmallVec<[AbiParam; 2]> = (0..pad_i32_count).map(|_| AbiParam::new(Type::I32)).collect();
            v.extend(cast_target_to_params(cast).into_iter().map(|(_, t)| AbiParam::new(t)));
            v
        }
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => {
            let ptr = pointer_type(tcx);
            smallvec![AbiParam::new(ptr), AbiParam::new(ptr)]
        }
        PassMode::Indirect { attrs, mode, .. } => {
            let ptr = pointer_type(tcx);
            if mode == IndirectMode::OnStack {
                if tcx.sess.target.arch != rustc_target::spec::Arch::X86_64 || tcx.sess.target.is_like_windows {
                    tcx.dcx().fatal("rustc_codegen_whizzler: byval arguments require a SysV x86-64 target");
                }
                let size = u32::try_from(arg.layout.size.bytes()).unwrap_or_else(|_| tcx.dcx().fatal("byval argument too large"));
                let align = attrs.pointee_align.unwrap_or(crate::layout_align(arg.layout)).bytes() as u32;
                return smallvec![AbiParam { ty: ptr, ext: ArgExt::None, purpose: whizzler_ir::ArgPurpose::ByVal { size, align } }];
            }
            // rustc: the callee "can capture the address of the argument,
            // but not the provenance".
            let purpose = if attrs.regular.contains(rustc_target::callconv::ArgAttribute::CapturesAddress) {
                whizzler_ir::ArgPurpose::ByRef
            } else {
                whizzler_ir::ArgPurpose::Normal
            };
            smallvec![AbiParam { ty: ptr, ext: arg_extension_of(attrs), purpose }]
        }
        #[cfg(whizzler_rustc_1_102)]
        PassMode::IndirectUnsized { .. } => {
            let ptr = pointer_type(tcx);
            smallvec![AbiParam::new(ptr), AbiParam::new(ptr)]
        }
    }
}

fn ret_abi_params<'tcx>(tcx: TyCtxt<'tcx>, ret: &ArgAbi<'tcx, Ty<'tcx>>) -> (Option<AbiParam>, Vec<AbiParam>) {
    match ret.mode {
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => codegen_ice(format_args!("unsized return value")),
        PassMode::Indirect { .. } => (Some(AbiParam::sret_for(pointer_type(tcx))), vec![]),
        #[cfg(whizzler_rustc_1_102)]
        PassMode::IndirectUnsized { .. } => codegen_ice(format_args!("unsized return value")),
        _ => (None, arg_abi_params(tcx, ret).into_vec()),
    }
}

/// What holds for the memory behind a pointer parameter while the function
/// runs.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct PointerFacts {
    /// Memory accessed through it is accessed through no other pointer, if
    /// something writes that memory.
    pub noalias: bool,
    /// The bytes that stay readable until the function returns.
    pub dereferenceable: u32,
    /// Nothing changes those bytes.
    pub readonly: bool,
}

impl PointerFacts {
    /// `pointee_size` alone is a promise about function entry: a `Box` can
    /// be freed (and its memory unmapped) by the function. Only with
    /// `NoFree` do the bytes stay valid wherever a load of them is placed.
    /// Without `NonNull` (`Option<&T>`) the promise needs a null check.
    fn new(attrs: &ArgAttributes) -> Self {
        let has = |a| attrs.regular.contains(a);
        let stays = has(ArgAttribute::NonNull | ArgAttribute::NoFree);
        PointerFacts {
            noalias: has(ArgAttribute::NoAlias),
            dereferenceable: if stays { u32::try_from(attrs.pointee_size.bytes()).unwrap_or(u32::MAX) } else { 0 },
            readonly: stays && has(ArgAttribute::NoAlias | ArgAttribute::ReadOnly),
        }
    }
}

/// The facts of each parameter `mode` takes, one per
/// [`arg_param_count`]. Nothing is known about the parts of a cast value.
fn mode_facts(mode: &PassMode) -> SmallVec<[PointerFacts; 2]> {
    match mode {
        PassMode::Ignore => smallvec![],
        #[cfg(whizzler_rustc_1_102)]
        PassMode::Direct(attrs) | PassMode::Indirect { attrs, .. } => smallvec![PointerFacts::new(attrs)],
        #[cfg(whizzler_rustc_1_102)]
        PassMode::Pair(a, b) | PassMode::IndirectUnsized { attrs: a, meta_attrs: b } => {
            smallvec![PointerFacts::new(a), PointerFacts::new(b)]
        }
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Direct(attrs) | PassMode::Indirect { attrs, meta_attrs: None, .. } => smallvec![PointerFacts::new(attrs)],
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Pair(a, b) | PassMode::Indirect { attrs: a, meta_attrs: Some(b), .. } => {
            smallvec![PointerFacts::new(a), PointerFacts::new(b)]
        }
        PassMode::Cast { .. } => smallvec![PointerFacts::default(); arg_param_count(mode)],
    }
}

/// The facts of every parameter of a (non-variadic) function, in the order
/// of [`signature_from_fn_abi`]: the return slot first.
pub(crate) fn for_each_pointer_fact<'tcx>(
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    limit: usize,
    mut f: impl FnMut(u32, PointerFacts),
) {
    let mut idx = 0usize;
    if matches!(fn_abi.ret.mode, PassMode::Indirect { .. }) {
        if idx >= limit {
            return;
        }
        let sret = PointerFacts {
            // It starts out uninitialized: there is nothing to preserve.
            readonly: false,
            ..mode_facts(&fn_abi.ret.mode)[0]
        };
        f(idx as u32, sret);
        idx += 1;
    }
    for arg in &fn_abi.args {
        for facts in mode_facts(&arg.mode) {
            if idx >= limit {
                return;
            }
            f(idx as u32, facts);
            idx += 1;
        }
    }
}

/// Windows variadic functions have no HFA/HVA argument class. A named
/// or unnamed aggregate occupies whole integer words, or is passed by
/// pointer above 16 bytes.
fn call_arg_abi<'a, 'tcx>(
    tcx: TyCtxt<'tcx>,
    c_variadic: bool,
    arg: &'a ArgAbi<'tcx, Ty<'tcx>>,
) -> std::borrow::Cow<'a, ArgAbi<'tcx, Ty<'tcx>>> {
    use rustc_target::callconv::Uniform;
    if !c_variadic || !tcx.sess.target.is_like_windows || tcx.sess.target.arch != rustc_target::spec::Arch::AArch64 {
        return std::borrow::Cow::Borrowed(arg);
    }
    let PassMode::Cast { ref cast, .. } = arg.mode else { return std::borrow::Cow::Borrowed(arg) };
    if !cast.rest.is_consecutive {
        return std::borrow::Cow::Borrowed(arg);
    }
    let mut adjusted = ArgAbi::new(arg.layout, |_, _| ArgAttributes::new());
    if arg.layout.size.bytes() > 16 {
        adjusted.make_indirect();
    } else {
        let unit = if arg.layout.align.bytes() >= 16 { Reg::i128() } else { Reg::i64() };
        adjusted.cast_to(Uniform::new(unit, arg.layout.size));
    }
    std::borrow::Cow::Owned(adjusted)
}

/// LLVM legalizes a direct fp128 in the Rust ABI to a Win64 pointer (sret
/// for results). rustc already makes the same adjustment for extern "C".
pub(crate) fn native_fn_abi<'tcx>(tcx: TyCtxt<'tcx>, abi: &'tcx FnAbi<'tcx, Ty<'tcx>>) -> &'tcx FnAbi<'tcx, Ty<'tcx>> {
    if !crate::is_win64(&tcx.sess.target) {
        return abi;
    }
    let direct_quad = |a: &ArgAbi<'tcx, Ty<'tcx>>| matches!(a.mode, PassMode::Direct(_))
        && matches!(a.layout.backend_repr, BackendRepr::Scalar(s) if matches!(s.primitive(), rustc_abi::Primitive::Float(rustc_abi::Float::F128)));
    if !std::iter::once(&abi.ret).chain(abi.args.iter()).any(direct_quad) {
        return abi;
    }
    if matches!(abi.conv, CanonAbi::X86(rustc_abi::X86Call::SysV64)) {
        tcx.dcx().fatal("rustc_codegen_whizzler: direct SysV64 f128 is not supported");
    }
    let mut abi = abi.clone();
    for arg in std::iter::once(&mut abi.ret).chain(abi.args.iter_mut()) {
        if direct_quad(arg) { arg.make_indirect(); }
    }
    tcx.arena.alloc(abi)
}

pub(crate) fn signature_from_fn_abi<'tcx>(tcx: TyCtxt<'tcx>, fn_abi: &FnAbi<'tcx, Ty<'tcx>>) -> Signature {
    let call_conv = match fn_abi.conv {
        CanonAbi::Rust | CanonAbi::RustCold | CanonAbi::C | CanonAbi::Custom => whizzler_ir::CallConv::Default,
        CanonAbi::X86(rustc_abi::X86Call::SysV64) if tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 => {
            if tcx.sess.target.is_like_windows { whizzler_ir::CallConv::SysV64 } else { whizzler_ir::CallConv::Default }
        }
        CanonAbi::X86(rustc_abi::X86Call::Win64)
            if tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 && tcx.sess.target.is_like_windows => whizzler_ir::CallConv::Default,
        c => tcx.dcx().fatal(format!("rustc_codegen_whizzler: calling convention {c:?} is not supported")),
    };
    let (ret_ptr, returns) = ret_abi_params(tcx, &fn_abi.ret);
    let mut params: Vec<AbiParam> = ret_ptr.into_iter().collect();
    let groups = tcx.sess.target.arch == rustc_target::spec::Arch::AArch64
        && !(tcx.sess.target.is_like_windows && fn_abi.c_variadic);
    let mut args = fn_abi.args.iter().map(|arg| {
        let arg = call_arg_abi(tcx, fn_abi.c_variadic, arg);
        let mut parts = arg_abi_params(tcx, &arg);
        if groups
            && let PassMode::Cast { ref cast, pad_i32_count: 0 } = arg.mode
            && cast.prefix.is_empty()
            && !parts.is_empty()
        {
            let stride = cast.rest.unit.size.bytes() as u8;
            if parts.len() > 1 || parts[0].ty.bytes() < u32::from(stride) {
                parts[0].purpose = whizzler_ir::ArgPurpose::Aggregate { members: parts.len() as u8, stride };
            }
        }
        parts
    });
    for fixed in args.by_ref().take(fn_abi.fixed_count as usize) {
        params.extend(fixed);
    }
    // The calling convention still applies to named arguments when the
    // caller supplies no optional arguments (notably floats on WinARM64).
    let variadic_from = fn_abi.c_variadic.then_some(params.len() as u16);
    for rest in args {
        params.extend(rest);
    }
    Signature { params, returns, call_conv, variadic_from }
}

// --------------------------------------------------------------- prelude

fn make_local_place<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, local: Local, info: LocalInfo<'tcx>) -> CPlace<'tcx> {
    let layout = info.layout;
    if layout.is_unsized() {
        fx.tcx.dcx().span_fatal(fx.mir.local_decls[local].source_info.span, "unsized locals are not supported");
    }
    if !info.needs_address {
        match layout.backend_repr {
            BackendRepr::Scalar(_) => return CPlace::new_var(fx, layout),
            BackendRepr::ScalarPair { .. } => return CPlace::new_var_pair(fx, layout),
            _ => {}
        }
    }
    CPlace::new_stack_slot(fx, layout)
}

fn cvalue_for_param<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    arg_abi: &ArgAbi<'tcx, Ty<'tcx>>,
    params: &mut &[Value],
) -> Option<CValue<'tcx>> {
    let (vals, rest) = params.split_at(arg_param_count(&arg_abi.mode));
    *params = rest;
    Some(match arg_abi.mode {
        PassMode::Ignore => return None,
        PassMode::Direct(_) => fx.mark_value(CValue::by_val(vals[0], arg_abi.layout)),
        PassMode::Pair(..) => fx.mark_value(CValue::by_val_pair(vals[0], vals[1], arg_abi.layout)),
        PassMode::Cast { ref cast, pad_i32_count } => {
            from_casted_value(fx, &vals[pad_i32_count as usize..], arg_abi.layout, &cast_target_to_params(cast))
        }
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => CValue::by_ref_unsized(Pointer::new(vals[0]), vals[1], arg_abi.layout),
        PassMode::Indirect { .. } => CValue::by_ref(Pointer::new(vals[0]), arg_abi.layout),
        #[cfg(whizzler_rustc_1_102)]
        PassMode::IndirectUnsized { .. } => CValue::by_ref_unsized(Pointer::new(vals[0]), vals[1], arg_abi.layout),
    })
}

pub(crate) fn has_pointer_varargs(tcx: TyCtxt<'_>) -> bool {
    (tcx.sess.target.is_like_darwin || tcx.sess.target.is_like_windows) && tcx.sess.target.arch == rustc_target::spec::Arch::AArch64
        || crate::is_win64(&tcx.sess.target)
        || tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32
}

pub(crate) fn codegen_fn_prelude<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, start_block: Block, locals: IndexVec<Local, LocalInfo<'tcx>>) {
    let block_params: SmallVec<[Value; 8]> = SmallVec::from_slice(fx.bcx.func.block_params(start_block));
    let mut params = block_params.as_slice();

    let ret_layout = fx.fn_abi.ret.layout;
    let ret_place = match fx.fn_abi.ret.mode {
        PassMode::Indirect { .. } => CPlace::for_ptr(Pointer::new(*params.split_off_first().unwrap()), ret_layout),
        _ => make_local_place(fx, RETURN_PLACE, locals[RETURN_PLACE]),
    };
    assert_eq!(fx.local_map.push(ret_place), RETURN_PLACE);

    if fx.fn_abi.c_variadic && !has_pointer_varargs(fx.tcx) {
        fx.tcx.dcx().span_fatal(fx.mir.span, "defining C-variadic functions is not supported by rustc_codegen_whizzler");
    }

    let fn_abi = fx.fn_abi;
    let mut arg_abis = fn_abi.args.iter();
    for local in fx.mir.args_iter() {
        let info = locals[local];
        let place = if fn_abi.c_variadic && local.index() == fn_abi.args.len() + 1 {
            let layout = info.layout;
            let slot = fx.create_stack_slot(layout.size.bytes() as u32, layout.align.bytes() as u32);
            let first = fx.bcx.variadic_start();
            slot.store(fx, first, MemFlags::default());
            CPlace::for_ptr(slot, layout)
        } else if Some(local) == fx.mir.spread_arg {
            let ty::Tuple(tys) = info.layout.ty.kind() else { codegen_ice(format_args!("spread arg isn't a tuple")) };
            let place = make_local_place(fx, local, info);
            for i in 0..tys.len() {
                if let Some(v) = cvalue_for_param(fx, arg_abis.next().unwrap(), &mut params) {
                    let field = place.place_field(fx, FieldIdx::new(i));
                    field.write_cvalue(fx, v);
                }
            }
            place
        } else {
            let arg_abi = call_arg_abi(fx.tcx, fn_abi.c_variadic, arg_abis.next().unwrap());
            let value = cvalue_for_param(fx, &arg_abi, &mut params);
            // An indirect argument already lives in the caller's storage.
            if let Some(v) = value && let Some((addr, meta)) = v.try_to_ptr() {
                match meta {
                    Some(meta) => CPlace::for_ptr_with_extra(addr, meta, v.layout()),
                    None => CPlace::for_ptr(addr, v.layout()),
                }
            } else {
                let place = make_local_place(fx, local, info);
                if let Some(v) = value {
                    place.write_cvalue(fx, v);
                }
                place
            }
        };
        assert_eq!(fx.local_map.push(place), local);
    }
    if fx.instance.def.requires_caller_location(fx.tcx) {
        let arg_abi = arg_abis.next().unwrap();
        fx.caller_location = cvalue_for_param(fx, arg_abi, &mut params);
    }
    assert!(arg_abis.next().is_none(), "ArgAbi left behind");
    assert!(params.is_empty(), "param left behind");

    for local in fx.mir.vars_and_temps_iter() {
        let place = make_local_place(fx, local, locals[local]);
        assert_eq!(fx.local_map.push(place), local);
    }
}

// ----------------------------------------------------- casts across the ABI

/// A register-to-register bitcast suffices when the ABI carriers cover
/// exactly the same bytes as the scalar(s) in the Rust value.
fn cast_scalar_types(tcx: TyCtxt<'_>, layout: TyAndLayout<'_>, parts: &[(Size, Type)]) -> Option<(Type, Option<Type>)> {
    let component = |s, carrier: Type| crate::base::try_scalar_to_ir(tcx, s).filter(|ty| ty.bytes() == carrier.bytes());
    match (layout.backend_repr, parts) {
        (BackendRepr::Scalar(s), [(Size::ZERO, t)]) => Some((component(s, *t)?, None)),
        (BackendRepr::ScalarPair { a, b, b_offset }, [(Size::ZERO, ta), (off, tb)]) if *off == b_offset => {
            Some((component(a, *ta)?, Some(component(b, *tb)?)))
        }
        _ => None,
    }
}

/// Disjoint accesses for the last, partially occupied ABI register. The
/// supported ABIs put the first byte in the low bits of the register.
fn partial_reg_chunks(bytes: u64) -> impl Iterator<Item = (i64, Type)> {
    debug_assert!(bytes < 16);
    let mut offset = 0;
    [Type::I64, Type::I32, Type::I16, Type::I8].into_iter().filter_map(move |ty| {
        (bytes & u64::from(ty.bytes()) != 0).then(|| {
            let start = offset;
            offset += i64::from(ty.bytes());
            (start, ty)
        })
    })
}

fn to_casted_value<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, arg: CValue<'tcx>, cast: &CastTarget) -> SmallVec<[Value; 2]> {
    let parts = cast_target_to_params(cast);
    if let Some((a, b)) = arg.try_scalar_pair()
        && let Some((_, Some(_))) = cast_scalar_types(fx.tcx, arg.layout(), &parts)
    {
        return smallvec![fx.bitcast_to(a, parts[0].1), fx.bitcast_to(b, parts[1].1)];
    }
    if let Some(v) = arg.try_scalar() && let [(Size::ZERO, ty)] = parts.as_slice()
        && fx.bcx.value_type(v).bytes() == ty.bytes() && arg.layout().size.bytes() == u64::from(ty.bytes())
    {
        return smallvec![fx.bitcast_to(v, *ty)];
    }
    let (ptr, meta) = arg.force_stack(fx);
    assert!(meta.is_none());
    let size = arg.layout().size.bytes();
    parts.into_iter()
        .map(|(offset, ty)| {
            let addr = ptr.offset_i64(fx, offset.bytes() as i64);
            let available = size.saturating_sub(offset.bytes());
            if available >= u64::from(ty.bytes()) {
                return addr.load(fx, ty, MemFlags::default());
            }
            let int_ty = ty.as_int();
            let mut acc = None;
            for (off, chunk) in partial_reg_chunks(available) {
                let v = addr.offset_i64(fx, off).load(fx, chunk, MemFlags::default());
                let v = fx.bcx.int_cast(v, int_ty, false);
                acc = Some(if let Some(lo) = acc {
                    let sh = fx.bcx.iconst(int_ty, off * 8);
                    let hi = fx.bcx.ishl(v, sh);
                    fx.bcx.bor(lo, hi)
                } else {
                    v
                });
            }
            let bits = acc.unwrap_or_else(|| fx.bcx.iconst(int_ty, 0));
            fx.bitcast_to(bits, ty)
        })
        .collect()
}

fn store_casted_value(fx: &mut FunctionCx<'_, '_, '_>, ptr: Pointer, size: Size, parts: &[(Size, Type)], vals: &[Value]) {
    for (&(offset, ty), &v) in parts.iter().zip(vals) {
        let addr = ptr.offset_i64(fx, offset.bytes() as i64);
        let available = size.bytes().saturating_sub(offset.bytes());
        if available >= u64::from(ty.bytes()) {
            addr.store(fx, v, MemFlags::default());
        } else {
            // The destination can be a packed field immediately followed
            // by live data. Only store the bytes belonging to the field.
            let bits = fx.bitcast_to(v, ty.as_int());
            for (off, chunk) in partial_reg_chunks(available) {
                let piece = if off == 0 {
                    bits
                } else {
                    let sh = fx.bcx.iconst(ty.as_int(), off * 8);
                    fx.bcx.ushr(bits, sh)
                };
                let piece = fx.bcx.int_cast(piece, chunk, false);
                addr.offset_i64(fx, off).store(fx, piece, MemFlags::default());
            }
        }
    }
}

fn from_casted_value<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    vals: &[Value],
    layout: TyAndLayout<'tcx>,
    parts: &[(Size, Type)],
) -> CValue<'tcx> {
    if let Some((ta, tb)) = cast_scalar_types(fx.tcx, layout, parts) {
        let a = fx.bitcast_to(vals[0], ta);
        let value = match tb {
            Some(tb) => CValue::by_val_pair(a, fx.bitcast_to(vals[1], tb), layout),
            None => CValue::by_val(a, layout),
        };
        return fx.mark_value(value);
    }
    // This private copy can be padded to fit the final register, e.g.
    // store a single i64 when taking the address of a seven-byte argument.
    let abi_size = parts.iter().map(|(o, ty)| o.bytes() + u64::from(ty.bytes())).max().unwrap_or(0);
    let size = abi_size.max(layout.size.bytes());
    let size = u32::try_from(size).unwrap_or_else(|_| fx.tcx.dcx().fatal("rustc_codegen_whizzler: ABI temporary too large"));
    let ptr = fx.create_stack_slot(size, layout.align.bytes().max(8) as u32);
    for (&(offset, _), &v) in parts.iter().zip(vals) {
        ptr.offset_i64(fx, offset.bytes() as i64).store(fx, v, MemFlags::default());
    }
    CValue::by_ref(ptr, layout)
}

/// Values to pass for one argument.
fn adjust_arg_for_abi<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    arg: CValue<'tcx>,
    arg_abi: &ArgAbi<'tcx, Ty<'tcx>>,
    is_owned: bool,
) -> SmallVec<[Value; 2]> {
    match arg_abi.mode {
        PassMode::Ignore => smallvec![],
        PassMode::Direct(_) => {
            let v = arg.load_scalar(fx);
            let want = arg_abi_params(fx.tcx, arg_abi)[0].ty;
            smallvec![fx.bitcast_to(v, want)]
        }
        PassMode::Pair(..) => {
            let (a, b) = arg.load_scalar_pair(fx);
            smallvec![a, b]
        }
        PassMode::Cast { ref cast, pad_i32_count } => {
            let mut v: SmallVec<[Value; 2]> = (0..pad_i32_count).map(|_| fx.bcx.iconst(Type::I32, 0)).collect();
            v.extend(to_casted_value(fx, arg, cast));
            v
        }
        PassMode::Indirect { mode: IndirectMode::OnStack, .. } => {
            // The native caller copies these bytes to its outgoing frame.
            let (ptr, _) = arg.force_stack(fx);
            smallvec![ptr.get_addr(fx)]
        }
        #[cfg(whizzler_rustc_1_102)]
        PassMode::Indirect { .. } | PassMode::IndirectUnsized { .. } => {
            if is_owned {
                match arg.force_stack(fx) {
                    (ptr, None) => smallvec![ptr.get_addr(fx)],
                    (ptr, Some(meta)) => smallvec![ptr.get_addr(fx), meta],
                }
            } else {
                // The callee owns the argument storage: pass a copy.
                let place = CPlace::new_stack_slot(fx, arg.layout());
                place.write_cvalue(fx, arg);
                smallvec![place.to_ptr().get_addr(fx)]
            }
        }
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Indirect { .. } => {
            if is_owned {
                match arg.force_stack(fx) {
                    (ptr, None) => smallvec![ptr.get_addr(fx)],
                    (ptr, Some(meta)) => smallvec![ptr.get_addr(fx), meta],
                }
            } else {
                // The callee owns the argument storage: pass a copy.
                let place = CPlace::new_stack_slot(fx, arg.layout());
                place.write_cvalue(fx, arg);
                smallvec![place.to_ptr().get_addr(fx)]
            }
        }
    }
}

// ----------------------------------------------------------------- calls

#[derive(Copy, Clone)]
enum CallTarget {
    Direct(whizzler_ir::FuncId),
    Indirect(Value),
}

fn emit_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    target: CallTarget,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    args: &[Value],
) -> SmallVec<[Value; 2]> {
    let inst = match target {
        CallTarget::Direct(id) if !fn_abi.c_variadic => {
            let rets: SmallVec<[Type; 2]> = fx.mcx.module.decls.func(id).sig.returns.iter().map(|r| r.ty).collect();
            fx.bcx.call(id, args, &rets)
        }
        CallTarget::Direct(id) => {
            let sig = signature_from_fn_abi(fx.tcx, fn_abi);
            let sig = fx.bcx.func.import_signature(sig);
            let addr = fx.symbol_addr(IrSym::Func(id));
            fx.bcx.call_indirect(sig, addr, args)
        }
        CallTarget::Indirect(callee) => {
            let sig = signature_from_fn_abi(fx.tcx, fn_abi);
            let sig = fx.bcx.func.import_signature(sig);
            fx.bcx.call_indirect(sig, callee, args)
        }
    };
    let results = fx.bcx.func.inst_results(inst).collect();
    crate::base::invoke_after_call(fx, fn_abi.can_unwind);
    results
}

/// Calls `f` with the sret pointer (if any), then stores the call results into `ret_place`.
fn with_call_return_arg<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    ret_abi: &ArgAbi<'tcx, Ty<'tcx>>,
    ret_place: CPlace<'tcx>,
    f: impl FnOnce(&mut FunctionCx<'_, '_, 'tcx>, Option<Value>) -> SmallVec<[Value; 2]>,
) {
    let (tmp_place, ret_ptr) = match ret_abi.mode {
        PassMode::Indirect { .. } => match ret_place.try_to_ptr() {
            Some(p) => (None, Some(p.get_addr(fx))),
            None => {
                let place = CPlace::new_stack_slot(fx, ret_abi.layout);
                let a = place.to_ptr().get_addr(fx);
                (Some(place), Some(a))
            }
        },
        _ => (None, None),
    };
    let results = f(fx, ret_ptr);
    match ret_abi.mode {
        PassMode::Ignore => {}
        PassMode::Direct(_) => {
            let v = fx.mark_value(CValue::by_val(results[0], ret_abi.layout));
            ret_place.write_cvalue(fx, v)
        }
        PassMode::Pair(..) => {
            let v = fx.mark_value(CValue::by_val_pair(results[0], results[1], ret_abi.layout));
            ret_place.write_cvalue(fx, v)
        }
        PassMode::Cast { ref cast, .. } => {
            let parts = cast_target_to_params(cast);
            if let Some(dst) = ret_place.try_to_ptr() {
                store_casted_value(fx, dst, ret_place.layout().size, &parts, &results);
            } else {
                let v = from_casted_value(fx, &results, ret_place.layout(), &parts);
                ret_place.write_cvalue(fx, v);
            }
        }
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => codegen_ice(format_args!("unsized return")),
        PassMode::Indirect { .. } => {
            if let Some(tmp) = tmp_place {
                let v = tmp.to_cvalue(fx);
                ret_place.write_cvalue(fx, v);
            }
        }
        #[cfg(whizzler_rustc_1_102)]
        PassMode::IndirectUnsized { .. } => codegen_ice(format_args!("unsized return")),
    }
}

pub(crate) fn codegen_terminator_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    source_info: mir::SourceInfo,
    func: &Operand<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    destination: Place<'tcx>,
    target: Option<BasicBlock>,
) {
    let target = target.map(|t| fx.get_block(t));
    codegen_terminator_call_to_block(fx, source_info, func, args, destination, target)
}

pub(crate) fn codegen_terminator_call_to_block<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    source_info: mir::SourceInfo,
    func: &Operand<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    destination: Place<'tcx>,
    target: Option<Block>,
) {
    let func = codegen_operand(fx, func);
    let fn_sig = func.layout().ty.fn_sig(fx.tcx);
    let ret_place = codegen_place(fx, destination);

    let instance = if let ty::FnDef(def_id, fn_args) = *func.layout().ty.kind() {
        let instance =
            Instance::expect_resolve(fx.tcx, fx.typing_env(), def_id, fn_args.no_bound_vars().unwrap(), source_info.span);
        if rustc_codegen_ssa::base::is_call_from_compiler_builtins_to_upstream_monomorphization(fx.tcx, instance) {
            fx.bcx.trap(2);
            return;
        }
        match instance.def {
            InstanceKind::Intrinsic(_) => {
                match crate::intrinsics::codegen_intrinsic_call(fx, instance, args, ret_place, target, source_info) {
                    Ok(()) => return,
                    Err(instance) => Some(instance),
                }
            }
            InstanceKind::LlvmIntrinsic(_) => {
                let name = crate::link_name(fx.tcx, fx.tcx.symbol_name(instance).name);
                crate::simd::codegen_llvm_intrinsic_call(fx, name, args, ret_place, source_info.span);
                match target {
                    Some(t) => fx.bcx.jump(t, &[]),
                    None => fx.bcx.trap(1),
                }
                return;
            }
            InstanceKind::Shim(ShimKind::DropGlue(_, None)) => {
                match target {
                    Some(t) => fx.bcx.jump(t, &[]),
                    None => fx.bcx.trap(1),
                }
                return;
            }
            InstanceKind::Item(_) => {
                if crate::simd::codegen_x86_std_detect_call(fx, instance, args, ret_place, target) {
                    return;
                }
                Some(instance)
            }
            _ => Some(instance),
        }
    } else {
        None
    };

    let extra_args = &args[fn_sig.inputs().skip_binder().len()..];
    let extra_args = fx
        .tcx
        .mk_type_list_from_iter(extra_args.iter().map(|a| fx.monomorphize(a.node.ty(fx.mir, fx.tcx))));
    let fn_abi = match instance {
        Some(inst) => fx.fn_abi_of_instance(inst, extra_args),
        None => fx.fn_abi_of_fn_ptr(fn_sig, extra_args),
    };

    let fn_abi = native_fn_abi(fx.tcx, fn_abi);
    let is_cold = fn_sig.abi() == ExternAbi::RustCold
        || instance.is_some_and(|i| fx.tcx.codegen_instance_attrs(i.def).flags.contains(CodegenFnAttrFlags::COLD));
    if is_cold {
        let b = fx.bcx.current_block().unwrap();
        fx.bcx.set_cold(b);
    }

    // Untuple the "rust-call" argument pack.
    struct CallArg<'tcx> {
        value: CValue<'tcx>,
        is_owned: bool,
    }
    let mut call_args: SmallVec<[CallArg<'tcx>; 4]> = if fn_sig.abi() == ExternAbi::RustCall {
        let (self_arg, pack) = match args {
            [pack] => (None, pack),
            [self_arg, pack] => (Some(self_arg), pack),
            _ => codegen_ice(format_args!("rust-call abi requires one or two arguments")),
        };
        let mut v = SmallVec::new();
        if let Some(s) = self_arg {
            v.push(CallArg { value: codegen_operand(fx, &s.node), is_owned: matches!(s.node, Operand::Move(_)) });
        }
        let pack_v = codegen_operand(fx, &pack.node);
        let ty::Tuple(tys) = pack_v.layout().ty.kind() else { codegen_ice(format_args!("rust-call pack isn't a tuple")) };
        for i in 0..tys.len() {
            v.push(CallArg { value: pack_v.value_field(fx, FieldIdx::new(i)), is_owned: matches!(pack.node, Operand::Move(_)) });
        }
        v
    } else {
        args.iter()
            .map(|a| CallArg { value: codegen_operand(fx, &a.node), is_owned: matches!(a.node, Operand::Move(_)) })
            .collect()
    };

    if instance.is_some_and(|i| i.def.requires_caller_location(fx.tcx)) {
        let loc = fx.get_caller_location(source_info);
        call_args.push(CallArg { value: loc, is_owned: false });
    }
    assert_eq!(fn_abi.args.len(), call_args.len(), "argument count mismatch for {:?}", instance);

    let (call_target, first_arg_override) = match instance {
        Some(Instance { def: InstanceKind::Virtual(_, idx), .. }) => {
            let (ptr, method) = get_ptr_and_method_ref(fx, call_args[0].value, idx);
            (CallTarget::Indirect(method), Some(ptr.get_addr(fx)))
        }
        Some(instance) => (CallTarget::Direct(fx.mcx.get_func(instance)), None),
        None => {
            let f = func.load_scalar(fx);
            (CallTarget::Indirect(f), None)
        }
    };

    with_call_return_arg(fx, &fn_abi.ret, ret_place, |fx, ret_ptr| {
        let mut vals: SmallVec<[Value; 8]> = ret_ptr.into_iter().collect();
        vals.extend(first_arg_override);
        let skip = usize::from(first_arg_override.is_some());
        for (i, a) in call_args.into_iter().enumerate().skip(skip) {
            let arg_abi = call_arg_abi(fx.tcx, fn_abi.c_variadic, &fn_abi.args[i]);
            vals.extend(adjust_arg_for_abi(fx, a.value, &arg_abi, a.is_owned));
        }
        if fn_abi.c_variadic && fn_abi.conv != CanonAbi::C {
            fx.tcx.dcx().span_fatal(source_info.span, "variadic call for non-C ABI");
        }
        emit_call(fx, call_target, fn_abi, &vals)
    });

    match target {
        Some(t) => fx.bcx.jump(t, &[]),
        None => fx.bcx.trap(1),
    }
}

/// Splits a `dyn Trait` receiver into `(data pointer, method pointer)`.
fn get_ptr_and_method_ref<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, mut arg: CValue<'tcx>, idx: usize) -> (Pointer, Value) {
    if let BackendRepr::Scalar(_) = arg.layout().backend_repr {
        while !arg.layout().ty.is_raw_ptr() && !arg.layout().ty.is_ref() {
            let (idx, _) = arg.layout().non_1zst_field(fx).expect("DispatchFromDyn type with more than one field");
            arg = arg.value_field(fx, idx);
        }
    }
    let (ptr, vtable) = if let BackendRepr::ScalarPair { .. } = arg.layout().backend_repr {
        let (p, v) = arg.load_scalar_pair(fx);
        (Pointer::new(p), v)
    } else {
        let (p, v) = arg.try_to_ptr().unwrap();
        (p, v.unwrap())
    };
    let method = crate::base::vtable_entry(fx, vtable, idx);
    (ptr, method)
}

pub(crate) fn codegen_drop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    source_info: mir::SourceInfo,
    drop_place: CPlace<'tcx>,
    target: BasicBlock,
) {
    let ty = drop_place.layout().ty;
    let drop_instance = Instance::resolve_drop_glue(fx.tcx, ty);
    let ret_block = fx.get_block(target);
    if let InstanceKind::Shim(ShimKind::DropGlue(_, None)) = drop_instance.def {
        fx.bcx.jump(ret_block, &[]);
        return;
    }
    match ty.kind() {
        ty::Dynamic(..) => {
            let (ptr, vtable) = drop_place.to_ptr_unsized();
            let ptr = ptr.get_addr(fx);
            let drop_fn = crate::base::vtable_entry(fx, vtable, ty::COMMON_VTABLE_ENTRIES_DROPINPLACE);
            let is_null = fx.bcx.icmp_imm(IntCC::Eq, drop_fn, 0);
            let cont = fx.bcx.create_block();
            fx.bcx.brif(is_null, ret_block, &[], cont, &[]);
            fx.bcx.switch_to_block(cont);
            fx.bcx.seal_block(cont);
            let virtual_drop =
                Instance { def: InstanceKind::Virtual(drop_instance.def_id(), 0), args: drop_instance.args };
            let fn_abi = fx.fn_abi_of_instance(virtual_drop, ty::List::empty());
            emit_call(fx, CallTarget::Indirect(drop_fn), fn_abi, &[ptr]);
            fx.bcx.jump(ret_block, &[]);
        }
        _ => {
            let fn_abi = fx.fn_abi_of_instance(drop_instance, ty::List::empty());
            let arg_value = drop_place.place_ref(fx, fx.layout_of(Ty::new_mut_ref(fx.tcx, fx.tcx.lifetimes.re_erased, ty)));
            let mut args = adjust_arg_for_abi(fx, arg_value, &fn_abi.args[0], true);
            if drop_instance.def.requires_caller_location(fx.tcx) {
                let loc = fx.get_caller_location(source_info);
                args.extend(adjust_arg_for_abi(fx, loc, &fn_abi.args[1], false));
            }
            let id = fx.mcx.get_func(drop_instance);
            emit_call(fx, CallTarget::Direct(id), fn_abi, &args);
            fx.bcx.jump(ret_block, &[]);
        }
    }
}

pub(crate) fn codegen_return(fx: &mut FunctionCx<'_, '_, '_>) {
    let fn_abi = fx.fn_abi;
    match fn_abi.ret.mode {
        #[cfg(not(whizzler_rustc_1_102))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => codegen_ice(format_args!("unsized return")),
        PassMode::Ignore | PassMode::Indirect { .. } => fx.bcx.ret(&[]),
        #[cfg(whizzler_rustc_1_102)]
        PassMode::IndirectUnsized { .. } => codegen_ice(format_args!("unsized return")),
        PassMode::Direct(_) => {
            let place = fx.get_local_place(RETURN_PLACE);
            let v = place.to_cvalue(fx).load_scalar(fx);
            let want = fx.bcx.func.sig.returns[0].ty;
            let v = fx.bitcast_to(v, want);
            fx.bcx.ret(&[v]);
        }
        PassMode::Pair(..) => {
            let place = fx.get_local_place(RETURN_PLACE);
            let (a, b) = place.to_cvalue(fx).load_scalar_pair(fx);
            fx.bcx.ret(&[a, b]);
        }
        PassMode::Cast { ref cast, .. } => {
            let place = fx.get_local_place(RETURN_PLACE);
            let v = place.to_cvalue(fx);
            let vals = to_casted_value(fx, v, cast);
            fx.bcx.ret(&vals);
        }
    }
}

#[allow(dead_code)]
fn _assert_layout_helpers<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, t: Ty<'tcx>) -> TyAndLayout<'tcx> {
    fx.layout_of(t)
}
