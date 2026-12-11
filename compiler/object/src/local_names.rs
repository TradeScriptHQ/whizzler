//! Preserve the Rust v0 item path of object-local functions. The optional
//! instantiating crate disambiguates copies that can meet at link time.

use whizzler_codegen::CompiledFunction;
use whizzler_ir::{FuncId, Linkage, ModuleDecls};
use rustc_hash::FxHashMap;

fn item_path(name: &str) -> Option<&str> {
    if !name.starts_with("_R") || name.contains(['.', '$']) {
        return None;
    }
    // rustc emits the instantiating crate either literally (a disambiguated
    // crate-root) or as a backreference. Validate both complete paths with
    // the v0 parser: these letters can also occur inside an identifier.
    let candidates = [name.rfind("Cs"), name.rfind('B')];
    let mut name_valid = None;
    for at in candidates.into_iter().flatten() {
        let prefix = &name[..at];
        if rustc_demangle::try_demangle(prefix).is_ok() {
            if *name_valid.get_or_insert_with(|| rustc_demangle::try_demangle(name).is_ok()) {
                return Some(prefix);
            }
            return None;
        }
    }
    None
}

pub(crate) fn local_names<'a>(
    decls: &'a ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    fcanon: &[u32],
) -> FxHashMap<FuncId, &'a str> {
    let mut names = FxHashMap::default();
    if !decls.whole_program || decls.debug.is_some() {
        return names;
    }
    let mut owners = FxHashMap::default();
    for (k, (id, _)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        let d = decls.func(*id);
        if d.linkage == Linkage::Local
            && let Some(path) = item_path(&d.name)
            && decls.func_by_name(path).is_none()
            && decls.data_by_name(path).is_none()
        {
            // Reserve the shortened name for one definition. Keeping the
            // longest removable suffix saves the most string-table bytes.
            owners
                .entry(path)
                .and_modify(|owner| {
                    if decls.func(*owner).name.len() < d.name.len() {
                        *owner = *id;
                    }
                })
                .or_insert(*id);
        }
    }
    for (name, owner) in owners {
        names.insert(owner, name);
    }
    names
}
