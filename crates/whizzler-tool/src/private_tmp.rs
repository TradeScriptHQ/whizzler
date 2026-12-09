//! Private temporary directories.
//!
//! A file at a predictable path in a shared temporary directory (`/tmp`)
//! can be squatted by another local user: a symlink planted there sends a
//! write to a file of the victim's choosing. A [`PrivateDir`] is created
//! fresh (`mkdir` never follows a symlink and fails on any existing entry),
//! readable by its owner only, and removed with its contents when dropped.
//!
//! On Unix the parent directory must also be safe to create in: private to
//! the current user, or sticky like `/tmp`. Otherwise another user could
//! rename the fresh directory away and put their own in its place.

use std::fs::{self, File};
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io;
#[cfg(unix)]
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// A fresh directory only its owner can open, removed on drop.
///
/// On Unix it is created with mode `0700` under a random name, in a parent
/// that is either owned by the current user and not writable by group or
/// others, or has the sticky bit set (like `/tmp`): no other user can then
/// remove or replace the entry. A world- or group-writable parent without
/// the sticky bit is refused with [`io::ErrorKind::PermissionDenied`].
///
/// On Windows no such check is made: [`std::env::temp_dir`] defaults to the
/// per-user `%LOCALAPPDATA%\Temp`, and the directory relies on that
/// directory's ACL. whizzler's FIFO broker, the main user of this type, is
/// Unix-only.
#[derive(Debug)]
pub struct PrivateDir {
    path: PathBuf,
}

impl PrivateDir {
    /// A new directory `whizzler-<tag>-…` in the system's temporary directory.
    pub fn new(tag: &str) -> io::Result<PrivateDir> {
        PrivateDir::new_in(&std::env::temp_dir(), tag)
    }

    /// A new directory `whizzler-<tag>-…` in `parent`, under a name nobody
    /// could have guessed ahead: never an entry that was already there.
    pub fn new_in(parent: &Path, tag: &str) -> io::Result<PrivateDir> {
        check_parent(parent)?;
        let mut last = None;
        for _ in 0..64 {
            let path = parent.join(format!("whizzler-{tag}-{:032x}", random_u128()));
            match create_private_dir(&path) {
                Ok(()) => return Ok(PrivateDir { path }),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = Some(e),
                Err(e) => return Err(e),
            }
        }
        Err(last.unwrap_or_else(|| io::Error::other("no fresh temporary directory")))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Leave the directory and its contents on disk.
    pub fn keep(mut self) -> PathBuf {
        std::mem::take(&mut self.path)
    }

    /// Creates the file `name` in the directory, failing if anything
    /// (a symlink included) is already there.
    pub fn create_file(&self, name: &str) -> io::Result<File> {
        let mut options = File::options();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options.open(self.path.join(name))
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        // Does not follow symlinks inside the directory.
        if !self.path.as_os_str().is_empty() {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// The directory `parent/name`, made with mode `0700` unless it is there,
/// that only the current user can use. Unlike a [`PrivateDir`] its path is
/// predictable, so the user's other processes find it again (and it is
/// never removed): `parent` must pass the same check as for a
/// `PrivateDir`, and what is already at the path must pass
/// [`check_user_dir`], or the call fails without touching it.
#[cfg(unix)]
pub(crate) fn user_dir_in(parent: &Path, name: &str) -> io::Result<PathBuf> {
    check_parent(parent)?;
    let path = parent.join(name);
    match create_private_dir(&path) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    check_user_dir(&path)?;
    Ok(path)
}

/// Is `path` a directory (not a symlink to one) owned by the current user
/// with no group or other permission bits? Fails with
/// [`io::ErrorKind::PermissionDenied`] if it is not.
#[cfg(unix)]
pub(crate) fn check_user_dir(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::symlink_metadata(path)?;
    // SAFETY: `geteuid` has no preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    if meta.is_dir() && meta.uid() == euid && meta.mode() & 0o077 == 0 {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!(
            "{} is not a directory private to the current user (mode {:o}, uid {}{})",
            path.display(),
            meta.mode() & 0o7777,
            meta.uid(),
            if meta.file_type().is_symlink() { ", a symlink" } else { "" }
        ),
    ))
}

/// Refuses a parent another user could rename entries out of: on Unix it
/// must be a directory owned by the current user with no group or other
/// write bit, or a sticky directory owned by root or the current user.
/// Symlinks to the parent are followed.
#[cfg(unix)]
fn check_parent(parent: &Path) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(parent)?;
    if !meta.is_dir() {
        return Err(io::Error::new(io::ErrorKind::NotADirectory, format!("{} is not a directory", parent.display())));
    }
    let mode = meta.mode();
    let uid = meta.uid();
    // SAFETY: `geteuid` has no preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    let private = uid == euid && mode & 0o022 == 0;
    let sticky = mode & 0o1000 != 0 && (uid == 0 || uid == euid);
    if private || sticky {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "temporary directory {} (mode {:o}, uid {}) is not private or root/self-owned sticky; set TMPDIR to a private directory",
                parent.display(),
                mode & 0o7777,
                uid
            ),
        ))
    }
}

#[cfg(not(unix))]
fn check_parent(_parent: &Path) -> io::Result<()> {
    Ok(())
}

/// 128 unpredictable bits: from `/dev/urandom` on Unix, otherwise (or if
/// that fails) from the per-process random keys of [`RandomState`] mixed
/// with the process id, a counter and the time.
pub(crate) fn random_u128() -> u128 {
    #[cfg(unix)]
    {
        let mut bytes = [0u8; 16];
        if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut bytes)).is_ok() {
            return u128::from_ne_bytes(bytes);
        }
    }
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let half = |salt: u64| {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(salt);
        h.write_u32(std::process::id());
        h.write_u64(n);
        h.write_u128(nanos);
        h.finish()
    };
    (u128::from(half(0)) << 64) | u128::from(half(1))
}

/// `mkdir path` with mode `0700`: fails if `path` exists, even as a
/// dangling symlink.
fn create_private_dir(path: &Path) -> io::Result<()> {
    let builder = fs::DirBuilder::new();
    #[cfg(unix)]
    let builder = {
        let mut builder = builder;
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder
    };
    builder.create(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A test parent directory private to the current user, whatever the umask.
    fn parent_dir(name: &str) -> PathBuf {
        let dir = crate::store::test_dir(name);
        #[cfg(unix)]
        fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        dir
    }

    #[test]
    fn private_dirs_are_fresh_owner_only_and_removed_on_drop() {
        let parent = parent_dir("private-tmp-fresh");
        let a = PrivateDir::new_in(&parent, "t").unwrap();
        let b = PrivateDir::new_in(&parent, "t").unwrap();
        assert_ne!(a.path(), b.path());
        let meta = fs::symlink_metadata(a.path()).unwrap();
        assert!(meta.is_dir());
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&meta.permissions()) & 0o777, 0o700);
        a.create_file("x").unwrap().write_all(b"data").unwrap();
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&fs::metadata(a.path().join("x")).unwrap().permissions()) & 0o777, 0o600);
        let (pa, pb) = (a.path().to_path_buf(), b.path().to_path_buf());
        drop((a, b));
        assert!(!pa.exists() && !pb.exists());
        fs::remove_dir_all(&parent).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn planted_symlinks_are_not_followed() {
        let parent = parent_dir("private-tmp-symlink");
        let victim = parent.join("victim");
        fs::write(&victim, b"keep").unwrap();
        // A symlink squatting the directory's path: `mkdir` refuses it.
        let squat = parent.join("squat");
        std::os::unix::fs::symlink(&victim, &squat).unwrap();
        assert_eq!(create_private_dir(&squat).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        // A symlink squatting a file's path: not opened through.
        let dir = PrivateDir::new_in(&parent, "t").unwrap();
        std::os::unix::fs::symlink(&victim, dir.path().join("out.o")).unwrap();
        assert_eq!(dir.create_file("out.o").unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        // Removing the directory removes the symlink, not what it points to.
        drop(dir);
        assert_eq!(fs::read(&victim).unwrap(), b"keep");
        fs::remove_dir_all(&parent).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn user_dirs_are_found_again_and_refused_unless_private() {
        use std::os::unix::fs::PermissionsExt;
        let parent = parent_dir("private-tmp-user-dir");
        let dir = user_dir_in(&parent, "mine").unwrap();
        assert_eq!(dir, parent.join("mine"));
        assert_eq!(fs::symlink_metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
        fs::write(dir.join("kept"), b"x").unwrap();
        // The same directory, contents and all, the next time.
        assert_eq!(user_dir_in(&parent, "mine").unwrap(), dir);
        assert!(dir.join("kept").is_file());
        // Others can read or write it: refused, and left as it is.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(user_dir_in(&parent, "mine").unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o755);
        // A symlink to a private directory, or a file: refused.
        let target = user_dir_in(&parent, "target").unwrap();
        std::os::unix::fs::symlink(&target, parent.join("link")).unwrap();
        assert_eq!(user_dir_in(&parent, "link").unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        fs::write(parent.join("file"), b"x").unwrap();
        assert_eq!(user_dir_in(&parent, "file").unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        // A parent others can rename entries out of: refused, nothing made.
        let shared = parent.join("shared");
        fs::create_dir(&shared).unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o777)).unwrap();
        assert_eq!(user_dir_in(&shared, "mine").unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert!(!shared.join("mine").exists());
        fs::remove_dir_all(&parent).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn shared_parents_need_the_sticky_bit() {
        use std::os::unix::fs::PermissionsExt;
        let root = parent_dir("private-tmp-parent");
        let shared = root.join("shared");
        fs::create_dir(&shared).unwrap();
        let set_mode = |mode| fs::set_permissions(&shared, fs::Permissions::from_mode(mode)).unwrap();
        // World-writable without the sticky bit: refused, nothing created.
        set_mode(0o777);
        assert_eq!(PrivateDir::new_in(&shared, "t").unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(fs::read_dir(&shared).unwrap().count(), 0);
        set_mode(0o775);
        assert_eq!(PrivateDir::new_in(&shared, "t").unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        // Sticky like `/tmp`, or private to the owner: accepted.
        set_mode(0o1777);
        drop(PrivateDir::new_in(&shared, "t").unwrap());
        set_mode(0o700);
        drop(PrivateDir::new_in(&shared, "t").unwrap());
        fs::remove_dir_all(&root).unwrap();
    }
}
