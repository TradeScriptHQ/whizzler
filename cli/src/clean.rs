// Added by Ataraxy Labs, 2026. Licensed as the rest of this tree (LICENSE-*).
//! Does a work tree hold exactly a commit's tree? Answered from git's index and the files, without starting git, for
//! [`crate::replay`].
//!
//! `git status` answers the same question, but right after a checkout every file carries the same second as the index,
//! so git cannot trust its stat data: it reads and hashes every file again, on one core (the Whizzle repository's
//! 8,468 files on an M4 Pro: about 480 ms, against 45 ms once git has refreshed its index). Here the files whose stat
//! data cannot be trusted, by git's own rule, are hashed on every core. The
//! answer is only ever "clean", "ask git" or "never": anything this reader does not know (another index format, a
//! split or sparse index, submodules, an untracked or ignored file, a file whose content is not its blob, as with
//! end-of-line conversion) goes back to `git status`.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::io::Read;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

#[derive(Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Every file the commit holds, with its content and mode, and nothing else (but the target directory).
    Clean,
    /// Ask `git status`.
    Unknown,
    /// git itself does not look at some files (assume-unchanged, skip-worktree) or has a conflict: never replay.
    Never,
}

struct Entry {
    path: Vec<u8>,
    mode: u32,
    oid: [u8; 20],
    /// ctime s, ctime ns, mtime s, mtime ns, dev, ino, mode, uid, gid, size: as git wrote them
    stat: [u32; 10],
}

/// Whether `work_tree`, whose git directory is `git_dir`, holds exactly the tree `tree` (hex). `skip` holds paths
/// relative to the work tree that may hold anything (the target directory). Also returns how many files were hashed.
pub fn check(work_tree: &Path, git_dir: &Path, tree: &str, skip: &[Vec<u8>]) -> (Verdict, usize) {
    // git would read another index, or another tree
    if ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY"].iter().any(|v| std::env::var_os(v).is_some()) {
        return (Verdict::Unknown, 0);
    }
    let Ok(mut file) = fs::File::open(git_dir.join("index")) else { return (Verdict::Unknown, 0) };
    // the timestamp of the very bytes read: git trusts stat data only for files changed before this second
    let Ok(md) = file.metadata() else { return (Verdict::Unknown, 0) };
    let mut data = Vec::with_capacity(md.len() as usize);
    if file.read_to_end(&mut data).is_err() {
        return (Verdict::Unknown, 0);
    }
    let entries = match parse_git_index(&data) {
        Ok(e) => e,
        Err(v) => return (v, 0),
    };
    if crate::sha256::hex(&tree_id(&entries)) != tree {
        return (Verdict::Unknown, 0);
    }
    let index_second = md.mtime() as u32;
    let tracked: HashSet<&[u8]> = entries.iter().map(|e| e.path.as_slice()).collect();
    let bad = AtomicBool::new(false);
    let next = AtomicUsize::new(0);
    let hashed = AtomicUsize::new(0);
    let threads = if entries.len() < 256 { 0 } else { std::thread::available_parallelism().map_or(4, |n| n.get()).min(16) };
    let work = || {
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let start = next.fetch_add(32, Relaxed);
            if start >= entries.len() || bad.load(Relaxed) {
                return;
            }
            for e in &entries[start..(start + 32).min(entries.len())] {
                match unchanged(work_tree, e, index_second, &mut buf) {
                    Some(h) => {
                        if h {
                            hashed.fetch_add(1, Relaxed);
                        }
                    }
                    None => {
                        bad.store(true, Relaxed);
                        return;
                    }
                }
            }
        }
    };
    let only = std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(work);
        }
        // meanwhile: nothing on disk that git does not track
        let only = only_tracked(work_tree, &tracked, skip, &bad);
        if !only {
            bad.store(true, Relaxed);
        }
        if threads == 0 {
            work();
        }
        only
    });
    let verdict = if only && !bad.load(Relaxed) { Verdict::Clean } else { Verdict::Unknown };
    (verdict, hashed.load(Relaxed))
}

/// The entries of a git index, versions 2 to 4, in their order. `Err` for what this reader does not know.
fn parse_git_index(data: &[u8]) -> Result<Vec<Entry>, Verdict> {
    use Verdict::*;
    if data.len() < 32 {
        return Err(Unknown);
    }
    let (body, sum) = data.split_at(data.len() - 20);
    // the checksum also catches an index another git process was writing while it was read (all zero: not written)
    if sum.iter().all(|&b| b == 0) || sha1(&[body]) != sum {
        return Err(Unknown);
    }
    let be32 = |b: &[u8]| u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    if &body[..4] != b"DIRC" {
        return Err(Unknown);
    }
    let version = be32(&body[4..8]);
    if !(2..=4).contains(&version) {
        return Err(Unknown);
    }
    let count = be32(&body[8..12]) as usize;
    let mut entries: Vec<Entry> = Vec::with_capacity(count.min(1 << 20));
    let mut off = 12;
    for _ in 0..count {
        let start = off;
        let fixed = body.get(off..off + 62).ok_or(Unknown)?;
        let stat: [u32; 10] = std::array::from_fn(|i| be32(&fixed[i * 4..]));
        let oid: [u8; 20] = fixed[40..60].try_into().unwrap();
        let flags = u16::from_be_bytes([fixed[60], fixed[61]]);
        off += 62;
        if flags & 0x8000 != 0 || flags & 0x3000 != 0 {
            return Err(Never); // assume-valid (git does not look at the file), or a conflict stage
        }
        if flags & 0x4000 != 0 {
            let ext = body.get(off..off + 2).filter(|_| version >= 3).ok_or(Unknown)?;
            let ext = u16::from_be_bytes([ext[0], ext[1]]);
            off += 2;
            if ext & 0x6000 != 0 {
                return Err(Never); // skip-worktree or intent-to-add
            }
            if ext != 0 {
                return Err(Unknown);
            }
        }
        let path = if version == 4 {
            // the previous entry's path, less some bytes at its end, then this entry's own
            let (strip, n) = decode_offset_varint(body.get(off..).ok_or(Unknown)?).ok_or(Unknown)?;
            off += n;
            let rest = body.get(off..).ok_or(Unknown)?;
            let nul = memchr::memchr(0, rest).ok_or(Unknown)?;
            let prev = entries.last().map_or(&[][..], |e| e.path.as_slice());
            let keep = prev.len().checked_sub(strip).ok_or(Unknown)?;
            let mut p = prev[..keep].to_vec();
            p.extend_from_slice(&rest[..nul]);
            off += nul + 1;
            p
        } else {
            let rest = body.get(off..).ok_or(Unknown)?;
            let nul = memchr::memchr(0, rest).ok_or(Unknown)?;
            // padded with one to eight NULs to a multiple of eight bytes
            off = start + ((off - start + nul + 8) & !7);
            rest[..nul].to_vec()
        };
        let named = (flags & 0xFFF) as usize;
        if (named < 0xFFF && named != path.len()) || !matches!(stat[6], 0o100644 | 0o100755 | 0o120000) {
            return Err(Unknown); // submodules, sparse directories
        }
        if path.split(|&b| b == b'/').any(|c| c.is_empty() || c == b"." || c == b".." || c == b".git")
            || entries.last().is_some_and(|e| e.path >= path)
        {
            return Err(Unknown);
        }
        entries.push(Entry { path, mode: stat[6], oid, stat });
    }
    // optional extensions (an upper-case first letter) say nothing about the files; any other, such as a split
    // index's `link` or a sparse index's `sdir`, is a format this reader does not know
    while off < body.len() {
        let head = body.get(off..off + 8).ok_or(Unknown)?;
        if !head[0].is_ascii_uppercase() {
            return Err(Unknown);
        }
        off = off.checked_add(8 + be32(&head[4..]) as usize).ok_or(Unknown)?;
    }
    if off != body.len() {
        return Err(Unknown);
    }
    Ok(entries)
}

/// git's offset varint (index version 4): `None` when malformed. Returns the value and the bytes it took.
fn decode_offset_varint(b: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    let mut c = *b.first()?;
    let mut val = (c & 127) as usize;
    while c & 128 != 0 {
        i += 1;
        c = *b.get(i)?;
        val = val.checked_add(1)?.checked_mul(128)? + (c & 127) as usize;
    }
    Some((val, i + 1))
}

/// The id of the tree the entries make, as `git write-tree` names it.
fn tree_id(entries: &[Entry]) -> [u8; 20] {
    fn build(entries: &[Entry], depth: usize) -> [u8; 20] {
        let mut body = Vec::new();
        let mut i = 0;
        while i < entries.len() {
            let rest = &entries[i].path[depth..];
            match memchr::memchr(b'/', rest) {
                None => {
                    let mode: &[u8] = match entries[i].mode {
                        0o100755 => b"100755",
                        0o120000 => b"120000",
                        _ => b"100644",
                    };
                    body.extend_from_slice(mode);
                    body.push(b' ');
                    body.extend_from_slice(rest);
                    body.push(0);
                    body.extend_from_slice(&entries[i].oid);
                    i += 1;
                }
                Some(slash) => {
                    let prefix = &entries[i].path[..depth + slash + 1];
                    let j = i + entries[i..].iter().take_while(|e| e.path.starts_with(prefix)).count();
                    let sub = build(&entries[i..j], depth + slash + 1);
                    body.extend_from_slice(b"40000 ");
                    body.extend_from_slice(&rest[..slash]);
                    body.push(0);
                    body.extend_from_slice(&sub);
                    i = j;
                }
            }
        }
        sha1(&[format!("tree {}\0", body.len()).as_bytes(), &body])
    }
    build(entries, 0)
}

/// Whether the file is the entry's: `Some(hashed)` when it is, `None` when it is not or cannot be read.
fn unchanged(root: &Path, e: &Entry, index_second: u32, buf: &mut [u8]) -> Option<bool> {
    let path = root.join(OsStr::from_bytes(&e.path));
    let md = fs::symlink_metadata(&path).ok()?;
    let link = e.mode == 0o120000;
    if link != md.file_type().is_symlink() || (!link && !md.is_file()) {
        return None;
    }
    if !link && (md.mode() & 0o100 != 0) != (e.mode == 0o100755) {
        return None;
    }
    let s = &e.stat;
    let same = s[0] == md.ctime() as u32
        && s[1] == md.ctime_nsec() as u32
        && s[2] == md.mtime() as u32
        && s[3] == md.mtime_nsec() as u32
        && s[5] == md.ino() as u32
        && s[7] == md.uid()
        && s[8] == md.gid()
        && s[9] == md.size() as u32;
    // git's rule: stat data is trusted only for a file last changed before the second the index was written in
    if same && s[2] < index_second {
        return Some(false);
    }
    let mut h = Sha1::new();
    if link {
        let target = fs::read_link(&path).ok()?.into_os_string().into_vec();
        h.update(format!("blob {}\0", target.len()).as_bytes());
        h.update(&target);
    } else {
        let mut f = fs::File::open(&path).ok()?;
        h.update(format!("blob {}\0", md.len()).as_bytes());
        let mut read = 0u64;
        loop {
            let n = f.read(buf).ok()?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            read += n as u64;
        }
        if read != md.len() {
            return None;
        }
    }
    (h.finish() == e.oid).then_some(true)
}

/// Whether every file under the work tree is one git tracks (but `.git` and `skip`). Stops at the first other file,
/// or when `stop` is set.
fn only_tracked(root: &Path, tracked: &HashSet<&[u8]>, skip: &[Vec<u8>], stop: &AtomicBool) -> bool {
    let mut dirs: Vec<Vec<u8>> = vec![Vec::new()];
    while let Some(rel) = dirs.pop() {
        if stop.load(Relaxed) {
            return false;
        }
        let dir = if rel.is_empty() { root.to_path_buf() } else { root.join(OsStr::from_bytes(&rel)) };
        let Ok(list) = fs::read_dir(&dir) else { return false };
        for ent in list {
            let Ok(ent) = ent else { return false };
            let name = ent.file_name();
            let name = name.as_bytes();
            if name == b".git" {
                if rel.is_empty() {
                    continue;
                }
                return false; // a repository inside this one
            }
            let mut path = rel.clone();
            if !path.is_empty() {
                path.push(b'/');
            }
            path.extend_from_slice(name);
            let Ok(ft) = ent.file_type() else { return false };
            if ft.is_dir() {
                if !skip.contains(&path) {
                    dirs.push(path);
                }
            } else if skip.contains(&path) {
                continue;
            } else if !(ft.is_file() || ft.is_symlink()) || !tracked.contains(path.as_slice()) {
                return false;
            }
        }
    }
    true
}

fn sha1(parts: &[&[u8]]) -> [u8; 20] {
    let mut h = Sha1::new();
    for p in parts {
        h.update(p);
    }
    h.finish()
}

/// SHA-1, as git names objects with it. Plain: whoever can write a file of the work tree to collide with its blob
/// gets the build of the committed file, not one of theirs.
struct Sha1 {
    h: [u32; 5],
    buf: [u8; 64],
    n: usize,
    len: u64,
}

impl Sha1 {
    fn new() -> Sha1 {
        Sha1 { h: [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0], buf: [0; 64], n: 0, len: 0 }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        if self.n > 0 {
            let take = (64 - self.n).min(data.len());
            self.buf[self.n..self.n + take].copy_from_slice(&data[..take]);
            self.n += take;
            data = &data[take..];
            if self.n < 64 {
                return;
            }
            let block = self.buf;
            compress(&mut self.h, &block);
            self.n = 0;
        }
        let mut blocks = data.chunks_exact(64);
        for block in &mut blocks {
            compress(&mut self.h, block.try_into().unwrap());
        }
        let rest = blocks.remainder();
        self.buf[..rest.len()].copy_from_slice(rest);
        self.n = rest.len();
    }

    fn finish(mut self) -> [u8; 20] {
        let bits = self.len.wrapping_mul(8);
        let zeros = if self.n < 56 { 55 - self.n } else { 119 - self.n };
        let mut pad = [0u8; 64];
        pad[0] = 0x80;
        self.update(&pad[..1 + zeros]);
        self.update(&bits.to_be_bytes());
        let mut out = [0u8; 20];
        for (i, w) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}

fn compress(h: &mut [u32; 5], block: &[u8; 64]) {
    let mut w = [0u32; 80];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
    }
    for i in 16..80 {
        w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
    }
    let [mut a, mut b, mut c, mut d, mut e] = *h;
    macro_rules! round {
        ($f:expr, $k:expr, $i:expr) => {{
            let t = a.rotate_left(5).wrapping_add($f).wrapping_add(e).wrapping_add($k).wrapping_add(w[$i]);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }};
    }
    for i in 0..20 {
        round!((b & c) | (!b & d), 0x5A82_7999, i);
    }
    for i in 20..40 {
        round!(b ^ c ^ d, 0x6ED9_EBA1, i);
    }
    for i in 40..60 {
        round!((b & c) | (b & d) | (c & d), 0x8F1B_BCDC, i);
    }
    for i in 60..80 {
        round!(b ^ c ^ d, 0xCA62_C1D6, i);
    }
    for (x, y) in h.iter_mut().zip([a, b, c, d, e]) {
        *x = x.wrapping_add(y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn sha1_names_objects_as_git_does() {
        let hex = |b: [u8; 20]| crate::sha256::hex(&b);
        assert_eq!(hex(sha1(&[b"abc"])), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(hex(sha1(&[b""])), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hex(sha1(&[b"blob 6\0", b"hello\n"])), "ce013625030ba8dba906f756967f9e9ca394464a");
        let a = vec![b'a'; 1_000_000];
        assert_eq!(hex(sha1(&[&a[..1], &a[1..63], &a[63..]])), "34aa973cd4c4daa4f61eeb2bdbad27316534016f");
    }

    /// A fresh clone is clean, by git's own tree id; an edit, an untracked file or an assumed-unchanged file is not.
    #[test]
    fn a_fresh_checkout_is_clean_and_an_edit_is_not() {
        let git = |dir: &Path, args: &[&str]| {
            Command::new("git").arg("-C").arg(dir).args(args).env("GIT_CONFIG_GLOBAL", "/dev/null").output().ok().filter(|o| o.status.success())
        };
        let dir = std::env::temp_dir().join(format!("whizzler-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src/a-b")).unwrap();
        if git(&dir, &["init", "-q"]).is_none() {
            return; // no git here
        }
        fs::write(dir.join("Cargo.toml"), "[package]\n").unwrap();
        fs::write(dir.join("src/a.rs"), "fn a() {}\n").unwrap();
        fs::write(dir.join("src/a-b/c.rs"), "").unwrap();
        fs::write(dir.join("src/a.b"), "x").unwrap();
        fs::write(dir.join("run.sh"), "#!/bin/sh\n").unwrap();
        std::os::unix::fs::symlink("src/a.rs", dir.join("link")).unwrap();
        fs::set_permissions(dir.join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        git(&dir, &["add", "-A"]).unwrap();
        git(&dir, &["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]).unwrap();
        let tree = String::from_utf8(git(&dir, &["rev-parse", "HEAD^{tree}"]).unwrap().stdout).unwrap().trim().to_string();
        let gd = dir.join(".git");
        assert_eq!(check(&dir, &gd, &tree, &[]).0, Verdict::Clean);
        fs::create_dir_all(dir.join("target/debug")).unwrap();
        fs::write(dir.join("target/debug/x"), "").unwrap();
        assert_eq!(check(&dir, &gd, &tree, &[b"target".to_vec()]).0, Verdict::Clean);
        fs::write(dir.join("src/new.rs"), "").unwrap();
        assert_eq!(check(&dir, &gd, &tree, &[b"target".to_vec()]).0, Verdict::Unknown);
        fs::remove_file(dir.join("src/new.rs")).unwrap();
        fs::write(dir.join("src/a.rs"), "fn b() {}\n").unwrap();
        assert_eq!(check(&dir, &gd, &tree, &[b"target".to_vec()]).0, Verdict::Unknown);
        git(&dir, &["update-index", "--assume-unchanged", "src/a.rs"]).unwrap();
        assert_eq!(check(&dir, &gd, &tree, &[b"target".to_vec()]).0, Verdict::Never);
        let _ = fs::remove_dir_all(&dir);
    }
}
