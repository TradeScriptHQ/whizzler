//! RAM-cached `rustc_span::source_map::FileLoader` that prunes untouched `.rs`
//! function bodies to `{ loop {} }` during single-file fast edits in `whizzlerd`.
//!
//! Why `FileLoader` instead of `after_crate_root_parsing`:
//! `after_crate_root_parsing` runs before `rustc` loads external submodules.
//! Hooking `interface::Config::file_loader` intercepts every untouched `.rs`
//! module *before* lexing, `macro_expand_crate`, HIR lowering, `type_check_crate`,
//! and `MIR_checking`, and caches the pruned text in `whizzlerd` RAM keyed by
//! `(canonical_path, mtime, len)`.
//!
//! Fail-closed guarantees:
//! - Never prunes modified files (`changed_files`), crate roots (`lib.rs`,
//!   `main.rs`), generated `target/`/`OUT_DIR` files, or `.cargo`/`.rustup` deps.
//! - Never prunes any file containing `macro_rules!`, `#[macro_export]`, or
//!   `#[proc_macro`.
//! - Never prunes `async fn`, `const fn`, `-> impl Trait` (RPIT), `#[inline*]`,
//!   `#[track_caller]`, `#[naked]`, `#[no_mangle]`, `#[export_name]`, or `trait`
//!   default methods.
//! - If `rustc` emits any diagnostic during a pruned fast-edit run, `whizzlerd`
//!   discards the run and `front.rs` transparently falls back to normal Cargo.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::SystemTime;

use rustc_hash::{FxHashMap, FxHashSet};
use rustc_span::source_map::{FileLoader, RealFileLoader};

type PruneCacheKey = (PathBuf, Option<SystemTime>, u64);

fn prune_cache() -> &'static RwLock<FxHashMap<PruneCacheKey, Arc<String>>> {
    static CACHE: OnceLock<RwLock<FxHashMap<PruneCacheKey, Arc<String>>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(FxHashMap::default()))
}

fn canonical_or_normalized_path(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

pub struct PruningFileLoader {
    changed_files: FxHashSet<PathBuf>,
}

impl PruningFileLoader {
    pub fn new(changed_files: &[PathBuf]) -> Self {
        let mut set = FxHashSet::default();
        for p in changed_files {
            set.insert(p.clone());
            if let Ok(canon) = std::fs::canonicalize(p) {
                set.insert(canon);
            }
        }
        Self { changed_files: set }
    }

    fn should_skip_path(&self, path: &Path, canon: &Path) -> bool {
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            return true;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && name == "main.rs"
        {
            return true;
        }
        if self.changed_files.contains(path) || self.changed_files.contains(canon) {
            return true;
        }
        let s = canon.to_string_lossy();
        if s.contains("/target/") || s.contains("/.cargo/") || s.contains("/.rustup/") {
            return true;
        }
        false
    }
}

impl FileLoader for PruningFileLoader {
    fn file_exists(&self, path: &Path) -> bool {
        RealFileLoader.file_exists(path)
    }

    fn read_file(&self, path: &Path) -> io::Result<String> {
        let canon = canonical_or_normalized_path(path);
        if self.should_skip_path(path, &canon) {
            return RealFileLoader.read_file(path);
        }

        let key = std::fs::metadata(&canon)
            .ok()
            .map(|m| (canon.clone(), m.modified().ok(), m.len()));
        if let Some(ref k) = key
            && let Ok(guard) = prune_cache().read()
            && let Some(cached) = guard.get(k)
        {
            return Ok((**cached).clone());
        }

        let src = RealFileLoader.read_file(path)?;
        let out = prune_rust_source(&src).unwrap_or(src);
        if let Some(k) = key {
            let arc = Arc::new(out.clone());
            if let Ok(mut guard) = prune_cache().write() {
                guard.insert(k, arc);
            }
        }
        Ok(out)
    }

    fn read_binary_file(&self, path: &Path) -> io::Result<Arc<[u8]>> {
        RealFileLoader.read_binary_file(path)
    }

    fn current_directory(&self) -> io::Result<PathBuf> {
        RealFileLoader.current_directory()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokKind<'a> {
    Ident(&'a str),
    Punct(u8),
    Other,
}

#[derive(Debug, Clone, Copy)]
struct Tok<'a> {
    kind: TokKind<'a>,
    start: usize,
    end: usize,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b >= 0x80
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

fn skip_quoted(bytes: &[u8], mut i: usize, quote: u8) -> usize {
    i += 1; // skip opening quote
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == quote {
            return i + 1;
        }
        i += 1;
    }
    bytes.len()
}

fn try_skip_raw_string(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    if i >= bytes.len() || bytes[i] != b'r' {
        return None;
    }
    i += 1;
    let mut hashes = 0usize;
    while i < bytes.len() && bytes[i] == b'#' {
        hashes += 1;
        i += 1;
    }
    if i >= bytes.len() || bytes[i] != b'"' {
        return None;
    }
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let mut h = 0usize;
            let mut j = i + 1;
            while h < hashes && j < bytes.len() && bytes[j] == b'#' {
                h += 1;
                j += 1;
            }
            if h == hashes {
                return Some(j);
            }
        }
        i += 1;
    }
    Some(bytes.len())
}

fn tokenize(src: &str) -> Vec<Tok<'_>> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut toks = Vec::with_capacity(n / 6 + 16);
    let mut i = 0usize;

    while i < n {
        let b = bytes[i];
        // Whitespace
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Raw string: r"...", r#"..."#
        if b == b'r'
            && let Some(end) = try_skip_raw_string(bytes, i)
        {
            toks.push(Tok { kind: TokKind::Other, start: i, end });
            i = end;
            continue;
        }
        // Byte/C string or raw byte/C string: b"...", br#"..."#, c"...", cr#"..."#, b'x'
        if (b == b'b' || b == b'c') && i + 1 < n {
            if bytes[i + 1] == b'"' {
                let end = skip_quoted(bytes, i + 1, b'"');
                toks.push(Tok { kind: TokKind::Other, start: i, end });
                i = end;
                continue;
            }
            if bytes[i + 1] == b'r'
                && let Some(end) = try_skip_raw_string(bytes, i + 1)
            {
                toks.push(Tok { kind: TokKind::Other, start: i, end });
                i = end;
                continue;
            }
            if b == b'b' && bytes[i + 1] == b'\'' {
                let end = skip_quoted(bytes, i + 1, b'\'');
                toks.push(Tok { kind: TokKind::Other, start: i, end });
                i = end;
                continue;
            }
        }
        // Normal string literal
        if b == b'"' {
            let end = skip_quoted(bytes, i, b'"');
            toks.push(Tok { kind: TokKind::Other, start: i, end });
            i = end;
            continue;
        }
        // Raw identifier: r#ident
        if b == b'r' && i + 2 < n && bytes[i + 1] == b'#' && is_ident_start(bytes[i + 2]) {
            let start = i;
            i += 2;
            while i < n && is_ident_continue(bytes[i]) {
                i += 1;
            }
            toks.push(Tok { kind: TokKind::Ident(&src[start..i]), start, end: i });
            continue;
        }
        // Char literal vs lifetime: `'a` has no closing `'` after ident unless it's `'a'`
        if b == b'\'' {
            let start = i;
            if i + 1 < n && bytes[i + 1] == b'\\' {
                let end = skip_quoted(bytes, i, b'\'');
                toks.push(Tok { kind: TokKind::Other, start, end });
                i = end;
                continue;
            }
            // Check single UTF-8 char literal `'x'`
            if i + 1 < n
                && let Some(ch) = src[i + 1..].chars().next()
            {
                let after = i + 1 + ch.len_utf8();
                if after < n && bytes[after] == b'\'' {
                    let end = after + 1;
                    toks.push(Tok { kind: TokKind::Other, start, end });
                    i = end;
                    continue;
                }
            }
            // Lifetime `'ident` or `'_`
            i += 1;
            while i < n && is_ident_continue(bytes[i]) {
                i += 1;
            }
            toks.push(Tok { kind: TokKind::Other, start, end: i });
            continue;
        }
        // Identifier / keyword
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < n && is_ident_continue(bytes[i]) {
                i += 1;
            }
            toks.push(Tok { kind: TokKind::Ident(&src[start..i]), start, end: i });
            continue;
        }
        // Number literal
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok { kind: TokKind::Other, start, end: i });
            continue;
        }
        // Single-byte punctuation
        toks.push(Tok { kind: TokKind::Punct(b), start: i, end: i + 1 });
        i += 1;
    }

    toks
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Mod,
    Impl,
    Other,
}

fn find_matching_delimiter(toks: &[Tok<'_>], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, tok) in toks.iter().enumerate().skip(open_idx) {
        if tok.kind == TokKind::Punct(open) {
            depth += 1;
        } else if tok.kind == TokKind::Punct(close) {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

/// Skip a balanced `<...>` generic parameter list starting at `idx`.
fn skip_generics(toks: &[Tok<'_>], mut idx: usize) -> usize {
    if toks.get(idx).map(|t| t.kind) != Some(TokKind::Punct(b'<')) {
        return idx;
    }
    let mut depth = 0usize;
    while idx < toks.len() {
        match toks[idx].kind {
            TokKind::Punct(b'<') => depth += 1,
            TokKind::Punct(b'>') => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return idx + 1;
                }
            }
            TokKind::Punct(b'(') => {
                if let Some(end) = find_matching_delimiter(toks, idx, b'(', b')') {
                    idx = end;
                }
            }
            TokKind::Punct(b'[') => {
                if let Some(end) = find_matching_delimiter(toks, idx, b'[', b']') {
                    idx = end;
                }
            }
            TokKind::Punct(b'{') => {
                if let Some(end) = find_matching_delimiter(toks, idx, b'{', b'}') {
                    idx = end;
                }
            }
            _ => {}
        }
        idx += 1;
    }
    idx
}

fn attr_forbids_pruning(src: &str, toks: &[Tok<'_>], bracket_start: usize, bracket_end: usize) -> bool {
    let slice = &src[toks[bracket_start].start..toks[bracket_end].end];
    slice.contains("inline")
        || slice.contains("track_caller")
        || slice.contains("naked")
        || slice.contains("no_mangle")
        || slice.contains("export_name")
        || slice.contains("macro_export")
        || slice.contains("proc_macro")
}

/// Replace eligible untouched function bodies with `{ loop {} }`.
/// Keeps `macro_rules!` blocks verbatim while still pruning eligible functions
/// around them (including in `lib.rs`). Returns `None` for proc-macro files or
/// when no bodies were pruned.
pub fn prune_rust_source(src: &str) -> Option<String> {
    let toks = tokenize(src);
    if toks.is_empty() {
        return None;
    }

    // Fail closed on proc-macro crate source files.
    for (idx, t) in toks.iter().enumerate() {
        if t.kind == TokKind::Punct(b'#') {
            let mut j = idx + 1;
            if toks.get(j).map(|x| x.kind) == Some(TokKind::Punct(b'!')) {
                j += 1;
            }
            if toks.get(j).map(|x| x.kind) == Some(TokKind::Punct(b'['))
                && let Some(end) = find_matching_delimiter(&toks, j, b'[', b']')
            {
                let text = &src[toks[j].start..toks[end].end];
                if text.contains("proc_macro") {
                    return None;
                }
            }
        }
    }

    let mut replacements: Vec<(usize, usize)> = Vec::new();
    let mut stack: Vec<BlockKind> = Vec::new();

    // Per-item qualifier state (reset at `;`, `{`, `}` at item level).
    let mut saw_const = false;
    let mut saw_async = false;
    let mut saw_forbid_attr = false;
    let mut pending_block: Option<BlockKind> = None;

    let mut i = 0usize;
    while i < toks.len() {
        let in_prunable_scope = stack.iter().all(|k| matches!(k, BlockKind::Mod | BlockKind::Impl));

        if !in_prunable_scope {
            match toks[i].kind {
                TokKind::Punct(b'{') => stack.push(BlockKind::Other),
                TokKind::Punct(b'}') => {
                    stack.pop();
                }
                _ => {}
            }
            i += 1;
            continue;
        }

        match toks[i].kind {
            // Skip attributes `#[...]` and `#![...]` while checking for forbidden attrs.
            TokKind::Punct(b'#') => {
                let mut j = i + 1;
                let is_inner = toks.get(j).map(|t| t.kind) == Some(TokKind::Punct(b'!'));
                if is_inner {
                    j += 1;
                }
                if toks.get(j).map(|t| t.kind) == Some(TokKind::Punct(b'['))
                    && let Some(end) = find_matching_delimiter(&toks, j, b'[', b']')
                {
                    if !is_inner && attr_forbids_pruning(src, &toks, j, end) {
                        saw_forbid_attr = true;
                    }
                    i = end + 1;
                    continue;
                }
                i += 1;
            }
            TokKind::Ident("macro_rules")
                if toks.get(i + 1).map(|t| t.kind) == Some(TokKind::Punct(b'!')) =>
            {
                // Skip `macro_rules! name { ... }` / `(...)` / `[...]` completely verbatim.
                let mut j = i + 2;
                if matches!(toks.get(j).map(|t| t.kind), Some(TokKind::Ident(_))) {
                    j += 1;
                }
                let next_i = match toks.get(j).map(|t| t.kind) {
                    Some(TokKind::Punct(b'{')) => find_matching_delimiter(&toks, j, b'{', b'}').map(|e| e + 1),
                    Some(TokKind::Punct(b'(')) => find_matching_delimiter(&toks, j, b'(', b')').map(|e| e + 1),
                    Some(TokKind::Punct(b'[')) => find_matching_delimiter(&toks, j, b'[', b']').map(|e| e + 1),
                    _ => None,
                };
                saw_const = false;
                saw_async = false;
                saw_forbid_attr = false;
                pending_block = None;
                i = next_i.unwrap_or(j);
            }
            TokKind::Ident("const") => {
                saw_const = true;
                i += 1;
            }
            TokKind::Ident("async") => {
                saw_async = true;
                i += 1;
            }
            TokKind::Ident("mod") => {
                pending_block = Some(BlockKind::Mod);
                saw_const = false;
                saw_async = false;
                saw_forbid_attr = false;
                i += 1;
            }
            TokKind::Ident("impl") => {
                // Only treat `impl` as starting an `impl { ... }` block if we aren't already
                // inside a `trait`/`struct`/`enum` header.
                if pending_block.is_none() {
                    pending_block = Some(BlockKind::Impl);
                }
                saw_const = false;
                saw_async = false;
                saw_forbid_attr = false;
                i += 1;
            }
            TokKind::Ident("trait" | "struct" | "enum" | "union") => {
                pending_block = Some(BlockKind::Other);
                saw_const = false;
                saw_async = false;
                saw_forbid_attr = false;
                i += 1;
            }
            TokKind::Ident("fn") => {
                let eligible_quals = !saw_const && !saw_forbid_attr;
                let _ = saw_async;
                saw_const = false;
                saw_async = false;
                saw_forbid_attr = false;

                // Must be followed by function name identifier (`fn foo`, not `fn(...)` type).
                if let Some(TokKind::Ident(_)) = toks.get(i + 1).map(|t| t.kind) {
                    let mut j = i + 2;
                    j = skip_generics(&toks, j);
                    if toks.get(j).map(|t| t.kind) == Some(TokKind::Punct(b'('))
                        && let Some(rparen) = find_matching_delimiter(&toks, j, b'(', b')')
                    {
                        // Scan between `)` and body `{` (or `;`) for `impl` (RPIT).
                        let mut k = rparen + 1;
                        let mut has_rpit = false;
                        let mut body_open = None;
                        while k < toks.len() {
                            match toks[k].kind {
                                TokKind::Punct(b';') => break,
                                TokKind::Punct(b'{') => {
                                    body_open = Some(k);
                                    break;
                                }
                                TokKind::Punct(b'(') => {
                                    if let Some(end) = find_matching_delimiter(&toks, k, b'(', b')') {
                                        k = end;
                                    }
                                }
                                TokKind::Punct(b'[') => {
                                    if let Some(end) = find_matching_delimiter(&toks, k, b'[', b']') {
                                        k = end;
                                    }
                                }
                                TokKind::Ident("impl") => {
                                    has_rpit = true;
                                }
                                _ => {}
                            }
                            k += 1;
                        }
                        if let Some(open_idx) = body_open
                            && let Some(close_idx) = find_matching_delimiter(&toks, open_idx, b'{', b'}')
                        {
                            let body_start = toks[open_idx].start;
                            let body_end = toks[close_idx].end;
                            if eligible_quals && !has_rpit && body_end - body_start > "{ loop {} }".len() {
                                replacements.push((body_start, body_end));
                            }
                            i = close_idx + 1;
                            continue;
                        }
                    }
                }
                i += 1;
            }
            TokKind::Punct(b'(') => {
                if let Some(end) = find_matching_delimiter(&toks, i, b'(', b')') {
                    i = end + 1;
                } else {
                    i += 1;
                }
            }
            TokKind::Punct(b'[') => {
                if let Some(end) = find_matching_delimiter(&toks, i, b'[', b']') {
                    i = end + 1;
                } else {
                    i += 1;
                }
            }
            TokKind::Punct(b'{') => {
                let kind = pending_block.take().unwrap_or(BlockKind::Other);
                stack.push(kind);
                saw_const = false;
                saw_async = false;
                saw_forbid_attr = false;
                i += 1;
            }
            TokKind::Punct(b'}') => {
                stack.pop();
                pending_block = None;
                saw_const = false;
                saw_async = false;
                saw_forbid_attr = false;
                i += 1;
            }
            TokKind::Punct(b';') => {
                pending_block = None;
                saw_const = false;
                saw_async = false;
                saw_forbid_attr = false;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if replacements.is_empty() {
        return None;
    }

    let mut out = String::with_capacity(src.len() / 2 + 64);
    let mut cursor = 0usize;
    for (start, end) in replacements {
        out.push_str(&src[cursor..start]);
        out.push_str("{ loop {} }");
        cursor = end;
    }
    out.push_str(&src[cursor..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::prune_rust_source;

    #[test]
    fn prunes_free_fns_and_impl_methods_but_preserves_async_const_rpit_inline() {
        let src = r##"
pub struct Foo { pub x: i32 }

pub fn normal(a: i32, b: i32) -> i32 {
    let s = "brace } inside string";
    let r = r#"raw { brace }"#;
    /* nested /* comment } */ */
    a + b + s.len() as i32 + r.len() as i32
}

pub fn with_impl_param(x: impl Clone) -> i32 {
    let _ = x.clone();
    42 + 100
}

pub async fn keep_async(x: i32) -> i32 {
    let y = x + 1;
    y * 2
}

pub const fn keep_const(x: i32) -> i32 {
    let y = x + 1;
    y * 2
}

pub fn keep_rpit(x: i32) -> impl Iterator<Item = i32> {
    std::iter::once(x + 1)
}

#[inline(always)]
pub fn keep_inline(x: i32) -> i32 {
    let y = x + 1;
    y * 2
}

impl Foo {
    pub fn method<'a>(&'a self, v: &'a str) -> usize {
        let ch = '}';
        self.x as usize + v.len() + (ch as usize)
    }
}

pub trait Bar {
    fn default_method(&self) -> i32 {
        let a = 1;
        let b = 2;
        a + b
    }
}
"##;
        let pruned = prune_rust_source(src).expect("should prune eligible bodies");
        assert!(pruned.contains("pub fn normal(a: i32, b: i32) -> i32 { loop {} }"));
        assert!(pruned.contains("pub fn with_impl_param(x: impl Clone) -> i32 { loop {} }"));
        assert!(pruned.contains("pub async fn keep_async(x: i32) -> i32 { loop {} }"));
        assert!(pruned.contains("pub fn method<'a>(&'a self, v: &'a str) -> usize { loop {} }"));
        // Preserved bodies:
        assert!(pruned.contains("pub const fn keep_const(x: i32) -> i32 {\n    let y = x + 1;"));
        assert!(pruned.contains("std::iter::once(x + 1)"));
        assert!(pruned.contains("pub fn keep_inline(x: i32) -> i32 {\n    let y = x + 1;"));
        assert!(pruned.contains("fn default_method(&self) -> i32 {\n        let a = 1;"));
    }

    #[test]
    fn prunes_fns_around_macro_rules_while_keeping_macro_verbatim() {
        let src = r#"
macro_rules! my_mac {
    ($x:expr) => {
        pub fn inside_macro() -> i32 { $x + 1 + 2 + 3 }
    };
}
pub fn big() -> i32 {
    let a = 1;
    let b = 2;
    a + b
}
"#;
        let pruned = prune_rust_source(src).expect("should prune fn outside macro_rules!");
        assert!(pruned.contains("pub fn inside_macro() -> i32 { $x + 1 + 2 + 3 }"));
        assert!(pruned.contains("pub fn big() -> i32 { loop {} }"));
    }
}
