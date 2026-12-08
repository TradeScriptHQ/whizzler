//! How many threads this process may use, and the worker pools that stay
//! within it.
//!
//! The backend usually runs in one of many rustc processes. A pool with a
//! thread per core in each of them is cores x rustcs threads, so every pool
//! of the backend goes through [`run`], which only uses the threads
//! the process was given:
//!
//! * under a FIFO jobserver (`CARGO_MAKEFLAGS=--jobserver-auth=fifo:...`:
//!   what `whizzler` gives each rustc, and GNU make 4.4), one thread per token
//!   besides the calling thread. Workers join as tokens become available and
//!   give them back when they are done;
//! * under the pipe jobserver plain cargo makes (`--jobserver-auth=R,W`), the
//!   same, with the tokens read by a helper thread (see [`Pipe`]): the pipe
//!   is shared with cargo and the other rustcs, so its descriptors stay
//!   blocking, and only the helper ever waits on them, never past the end of
//!   a pool. With
//!   `WHIZZLER_NO_JOBSERVER_THREADS=1`, the calling thread only, as before;
//! * under any other jobserver, the calling thread only;
//! * without a jobserver, every core, shared by all the pools of the process.
//!
//! `WHIZZLER_CODEGEN_THREADS=<n>` is the limit where there can be extra threads:
//! under a FIFO or pipe jobserver, they still need tokens, and under any
//! other one there are none to be had, whatever the variable says.
//!
//! What is compiled does not depend on any of this.

use std::any::Any;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Duration;

/// How often a pool that could use more threads asks for one.
const POLL: Duration = Duration::from_millis(3);

#[derive(Debug, PartialEq, Eq)]
struct Config {
    /// The most threads one pool uses.
    cap: usize,
    /// The same when `fifo` cannot be opened.
    without_fifo: usize,
    fifo: Option<PathBuf>,
    /// The descriptors of an inherited pipe jobserver: (read, write). They
    /// are not this process's own: [`Pipe::open`] duplicates them.
    pipe: Option<(i32, i32)>,
}

fn configure(var: impl Fn(&str) -> Option<String>, cores: usize) -> Config {
    let explicit = var("WHIZZLER_CODEGEN_THREADS").and_then(|v| v.trim().parse().ok()).filter(|&n: &usize| n > 0);
    // The variables jobserver clients read, in their order.
    let flags = ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].iter().find_map(|name| var(name));
    let auth = flags.as_deref().and_then(|flags| {
        // (As in make, the last one wins.)
        flags.split_whitespace().rev().find_map(|f| f.strip_prefix("--jobserver-auth=").or_else(|| f.strip_prefix("--jobserver-fds=")))
    });
    let shared = auth.is_some() || var("CARGO_MAKEFLAGS").is_some();
    // Under a jobserver no token can be taken from, an extra thread would be
    // one `make -j` does not know of.
    let without_fifo = if auth.is_some() { 1 } else { explicit.unwrap_or(if shared { 1 } else { cores }) };
    // The A/B switch back to one thread on a pipe.
    let pipe_threads = var("WHIZZLER_NO_JOBSERVER_THREADS").is_none_or(|v| v.trim() == "0");
    let pipe = auth.filter(|_| pipe_threads).and_then(|a| {
        let (read, write) = a.split_once(',')?;
        Some((read.trim().parse().ok().filter(|&fd: &i32| fd >= 0)?, write.trim().parse().ok().filter(|&fd: &i32| fd >= 0)?))
    });
    match auth.and_then(|a| a.strip_prefix("fifo:")) {
        Some(path) => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: Some(path.into()), pipe: None },
        None if pipe.is_some() => Config { cap: explicit.unwrap_or(cores), without_fifo, fifo: None, pipe },
        None => Config { cap: without_fifo, without_fifo, fifo: None, pipe: None },
    }
}

/// The open file description is this process's own, unlike that of an
/// inherited pipe: not blocking here does not change it for the others.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn open_fifo(path: &std::path::Path) -> Option<File> {
    use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};
    let file = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(path).ok()?;
    file.metadata().is_ok_and(|m| m.file_type().is_fifo()).then_some(file)
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
fn open_fifo(_: &std::path::Path) -> Option<File> {
    None
}

/// A pipe jobserver shared with cargo and the other rustcs.
///
/// Its open file description is inherited: making it non-blocking here would
/// make it non-blocking for cargo and every sibling too, so it stays as it
/// is, and only a helper thread reads it. A blocking read can always take a
/// byte, even after `poll` said there was one (a sibling can take that one
/// first), and a byte it takes is a token this process must give back before
/// it ends. So:
///
/// * the helper reads only while a pool wants a thread ([`Pipe::want`]) and
///   the process has room for one more: the tokens of the process (`ready`
///   and `taken`) never exceed the extra threads it may run, whatever the
///   number of pools;
/// * when the last pool stops wanting, it does not return before the helper
///   is out of its read: it interrupts the read with `SIGUSR1` (as the
///   `jobserver` crate rustc uses does: in rustc, its handler, which does not
///   restart reads, is already there) until the helper is back, with or
///   without a token, and that token is back in the pipe;
/// * tokens are written back without the lock held.
///
/// Between pools no read is pending and every token is back, so a process
/// that ends once its pools are done keeps none. The calling thread of a pool
/// has the token of the process and never waits for one.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct Pipe {
    shared: std::sync::Arc<PipeShared>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct PipeShared {
    /// This process's own duplicates of the inherited descriptors.
    read: std::os::fd::OwnedFd,
    write: std::os::fd::OwnedFd,
    /// The most tokens the process holds at once: its extra threads.
    room: usize,
    state: Mutex<PipeState>,
    changed: Condvar,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
#[derive(Default)]
struct PipeState {
    /// The pools that want more threads.
    wanted: usize,
    /// Tokens read and not taken yet: at most `wanted`.
    ready: Vec<u8>,
    /// Tokens taken from `ready` and not given back yet.
    taken: usize,
    /// The helper is in a read, or has a token it is giving back.
    busy: bool,
    helper: Option<JoinHandle<()>>,
    /// The helper must end: the `Pipe` is dropped.
    closing: bool,
    /// The pipe broke: no helper reads it any more.
    closed: bool,
}

/// How often a pool that ends interrupts the helper's read again, in case
/// the signal came just before the read.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
const INTERRUPT_EVERY: Duration = Duration::from_millis(1);

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
enum Got {
    Token(u8),
    Interrupted,
    Closed,
}

/// Whether the handler of `SIGUSR1` now interrupts a read and stays: not the
/// default (which ends the process), not ignored, and neither restarting
/// reads nor reset to the default once it ran (`SA_RESETHAND`: the next
/// signal would end the process). `None` when there is none yet; else the
/// handler too.
///
/// macOS does not report `SA_RESETHAND` (`sigaction` leaves it out of
/// `sa_flags`), so there a handler that passes may still reset itself: see
/// [`interrupts`] for how that is never relied on.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn handler() -> Option<(libc::sighandler_t, bool)> {
    // SAFETY: `sigaction` only reports into a live structure.
    unsafe {
        let mut cur: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(libc::SIGUSR1, std::ptr::null(), &mut cur) != 0 {
            return Some((libc::SIG_IGN, false));
        }
        match cur.sa_sigaction {
            libc::SIG_DFL => None,
            libc::SIG_IGN => Some((libc::SIG_IGN, false)),
            action => Some((action, cur.sa_flags & (libc::SA_RESTART | libc::SA_RESETHAND) == 0)),
        }
    }
}

/// The handler of `SIGUSR1` that [`interrupts`] accepted (installed, or
/// found and trusted); `SIG_DFL` until then. A signal is only ever sent to
/// it: one installed since may reset itself even where `sigaction` does not
/// tell (macOS).
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
static ACCEPTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(libc::SIG_DFL);

/// Whether a `SIGUSR1` now goes to the handler [`interrupts`] accepted, and
/// that handler still interrupts a read and stays.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn accepted() -> bool {
    matches!(handler(), Some((action, true)) if action != libc::SIG_DFL && action == ACCEPTED.load(Ordering::SeqCst))
}

/// Set by [`trust_existing_sigusr1`].
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
static TRUSTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells this crate that a `SIGUSR1` handler already installed in this
/// process (or installed later by the host, before the first pool) interrupts
/// reads and never resets itself, like the one of the `jobserver` crate that
/// rustc installs. Call it before the first pool.
///
/// Only macOS needs it: there `sigaction` does not report `SA_RESETHAND`, so
/// a handler this crate did not install is not used without it (the pipe
/// jobserver then gives no extra thread) rather than risk a second signal to
/// a handler that reset itself, which would end the process. Elsewhere the
/// flags are checked and this does nothing.
pub fn trust_existing_sigusr1() {
    #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
    TRUSTED.store(true, Ordering::SeqCst);
}

/// Whether `SIGUSR1` interrupts the helper's read: with no handler yet, this
/// installs one that does nothing and does not restart reads (the one of the
/// `jobserver` crate is the same); one that is ignored, restarts reads or
/// resets itself cannot be used, and then there is no helper. On macOS,
/// where a handler that resets itself cannot be told apart, one this did not
/// install is used only after [`trust_existing_sigusr1`]: otherwise no
/// `SIGUSR1` is ever sent.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
fn interrupts() -> bool {
    extern "C" fn nothing(_: libc::c_int) {}
    static INTERRUPTS: OnceLock<bool> = OnceLock::new();
    // SAFETY: `sigaction` with live structures; the handler does nothing.
    *INTERRUPTS.get_or_init(|| {
        let (action, usable) = handler().unwrap_or_else(|| unsafe {
            let mut new: libc::sigaction = std::mem::zeroed();
            new.sa_sigaction = nothing as extern "C" fn(libc::c_int) as libc::sighandler_t;
            libc::sigemptyset(&mut new.sa_mask);
            let installed = libc::sigaction(libc::SIGUSR1, &new, std::ptr::null_mut()) == 0;
            (new.sa_sigaction, installed)
        });
        let usable = usable && (action == nothing as extern "C" fn(libc::c_int) as libc::sighandler_t || cfg!(not(target_vendor = "apple")) || TRUSTED.load(Ordering::SeqCst));
        if usable {
            ACCEPTED.store(action, Ordering::SeqCst);
        }
        usable
    })
}

/// The pipe `fd` is an end of, as `proc_pidfdinfo` describes it: (this end,
/// the other end).
#[cfg(target_vendor = "apple")]
fn pipe_ends(fd: &std::os::fd::OwnedFd) -> Option<(u64, u64)> {
    use std::os::fd::AsRawFd;
    /// `struct pipe_fdinfo` of `<sys/proc_info.h>`: `proc_fileinfo` (24
    /// bytes), then `pipe_info`, whose `vinfo_stat` (136 bytes) comes before
    /// `pipe_handle` and `pipe_peerhandle`.
    #[repr(C)]
    struct PipeFdInfo {
        _fileinfo: [u8; 24],
        _stat: [u8; 136],
        handle: u64,
        peer: u64,
        _status: i32,
        _reserved: i32,
    }
    const PROC_PIDFDPIPEINFO: libc::c_int = 6;
    const SIZE: libc::c_int = size_of::<PipeFdInfo>() as libc::c_int;
    const _: () = assert!(SIZE == 184);
    // SAFETY: plain integers; `proc_pidfdinfo` fills at most `SIZE` bytes.
    unsafe {
        let mut info: PipeFdInfo = std::mem::zeroed();
        let n = libc::proc_pidfdinfo(libc::getpid(), fd.as_raw_fd(), PROC_PIDFDPIPEINFO, (&raw mut info).cast(), SIZE);
        (n == SIZE && info.handle != 0).then_some((info.handle, info.peer))
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl PipeShared {
    fn lock(&self) -> std::sync::MutexGuard<'_, PipeState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the helper should get one more token.
    fn wants(&self, state: &PipeState) -> bool {
        !state.closing && !state.closed && state.ready.len() < state.wanted && state.ready.len() + state.taken < self.room
    }

    /// Never with the lock held. (On a description another process made
    /// non-blocking, a full pipe is waited for: the token is not dropped.)
    fn write(&self, token: u8) {
        use std::os::fd::AsRawFd;
        let fd = self.write.as_raw_fd();
        loop {
            // SAFETY: one byte from a live buffer to a descriptor this owns.
            if unsafe { libc::write(fd, (&raw const token).cast(), 1) } == 1 {
                return;
            }
            match std::io::Error::last_os_error().kind() {
                std::io::ErrorKind::Interrupted => {}
                std::io::ErrorKind::WouldBlock => {
                    let mut poll = libc::pollfd { fd, events: libc::POLLOUT, revents: 0 };
                    // SAFETY: one valid `pollfd`.
                    if unsafe { libc::poll(&mut poll, 1, -1) } < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                        return;
                    }
                }
                _ => return,
            }
        }
    }

    /// Waits for a token until `SIGUSR1`. (On a description another process
    /// made non-blocking, `poll` waits instead.)
    fn read(&self) -> Got {
        use std::os::fd::AsRawFd;
        let fd = self.read.as_raw_fd();
        loop {
            let mut token = 0u8;
            // SAFETY: one byte into a live buffer from a descriptor this owns.
            match unsafe { libc::read(fd, (&raw mut token).cast(), 1) } {
                1 => return Got::Token(token),
                0 => return Got::Closed,
                _ => match std::io::Error::last_os_error().kind() {
                    std::io::ErrorKind::Interrupted => return Got::Interrupted,
                    std::io::ErrorKind::WouldBlock => {}
                    _ => return Got::Closed,
                },
            }
            let mut poll = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid `pollfd`.
            if unsafe { libc::poll(&mut poll, 1, -1) } < 0 {
                return match std::io::Error::last_os_error().kind() {
                    std::io::ErrorKind::Interrupted => Got::Interrupted,
                    _ => Got::Closed,
                };
            }
        }
    }

    fn helper(&self) {
        // SAFETY: a live signal set; only unblocks `SIGUSR1` on this thread.
        let unblocked = unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGUSR1);
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut()) == 0
        };
        let mut state = self.lock();
        if !unblocked {
            // A read nothing could interrupt: none.
            state.closed = true;
            self.changed.notify_all();
            return;
        }
        loop {
            while !state.closing && !self.wants(&state) {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            if state.closing {
                return;
            }
            state.busy = true;
            drop(state);
            let got = self.read();
            state = self.lock();
            match got {
                Got::Token(token) if self.wants(&state) => state.ready.push(token),
                Got::Token(token) => {
                    // Still busy: the pool that waits for the helper waits
                    // for this too.
                    drop(state);
                    self.write(token);
                    state = self.lock();
                }
                Got::Interrupted => {}
                Got::Closed => state.closed = true,
            }
            state.busy = false;
            self.changed.notify_all();
            if state.closed {
                // No token will come: the pools go on with what they have.
                return;
            }
        }
    }

    /// Until the helper is out of its read and has given back what it read,
    /// when no pool wants a token any more.
    ///
    /// If something else changed the handler of `SIGUSR1` since
    /// [`interrupts`] accepted it (to any other handler: one that resets
    /// itself cannot be told apart on macOS), no signal is sent: the helper reads no more after
    /// the read it is in (`closed`), and this returns with it still `busy`.
    fn settle<'a>(&'a self, mut state: std::sync::MutexGuard<'a, PipeState>) -> std::sync::MutexGuard<'a, PipeState> {
        use std::os::unix::thread::JoinHandleExt;
        while state.busy && (state.wanted == 0 || state.closing) {
            if !accepted() {
                state.closed = true;
                break;
            }
            if let Some(helper) = &state.helper {
                // SAFETY: the helper is running while it is busy, and
                // `SIGUSR1` still has the accepted handler, which interrupts
                // its read (checked just above).
                unsafe { libc::pthread_kill(helper.as_pthread_t() as libc::pthread_t, libc::SIGUSR1) };
            }
            state = self.changed.wait_timeout(state, INTERRUPT_EVERY).unwrap_or_else(|e| e.into_inner()).0;
        }
        state
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Pipe {
    /// Only the two ends of one pipe this process has, which it duplicates:
    /// what they are cannot change under it. `room` is the most tokens it
    /// takes at once.
    fn open((read, write): (i32, i32), room: usize) -> Option<Pipe> {
        use std::os::fd::{FromRawFd, OwnedFd};
        if !interrupts() {
            return None;
        }
        // SAFETY: `F_DUPFD_CLOEXEC` on any number only fails or makes a new
        // descriptor, which nothing else owns; the status flags the
        // duplicate shares are left as they are.
        let dup = |fd| unsafe {
            let new = libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0);
            (new >= 0).then(|| OwnedFd::from_raw_fd(new))
        };
        let (read, write) = (dup(read)?, dup(write)?);
        // SAFETY: `fcntl` and `fstat` on a descriptor this owns only report.
        let describe = |fd: &OwnedFd| unsafe {
            use std::os::fd::AsRawFd;
            let mut stat: libc::stat = std::mem::zeroed();
            let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
            (flags >= 0 && libc::fstat(fd.as_raw_fd(), &mut stat) == 0 && stat.st_mode & libc::S_IFMT == libc::S_IFIFO).then_some((stat, flags & libc::O_ACCMODE))
        };
        let ((read_stat, read_mode), (write_stat, write_mode)) = (describe(&read)?, describe(&write)?);
        // Both ends of a pipe (and a FIFO) are one inode, except on macOS,
        // where each end of a pipe is one of its own and knows the other.
        let same = (read_stat.st_dev, read_stat.st_ino) == (write_stat.st_dev, write_stat.st_ino);
        #[cfg(target_vendor = "apple")]
        let same = same || matches!((pipe_ends(&read), pipe_ends(&write)), (Some((r, r_peer)), Some((w, w_peer))) if r_peer == w && w_peer == r);
        let readable = matches!(read_mode, libc::O_RDONLY | libc::O_RDWR);
        let writable = matches!(write_mode, libc::O_WRONLY | libc::O_RDWR);
        (same && readable && writable).then(|| Pipe {
            shared: std::sync::Arc::new(PipeShared {
                read,
                write,
                room,
                state: Mutex::new(PipeState::default()),
                changed: Condvar::new(),
            }),
        })
    }

    /// Does not wait.
    fn take(&self) -> Option<u8> {
        let mut state = self.shared.lock();
        let token = state.ready.pop()?;
        state.taken += 1;
        drop(state);
        self.shared.changed.notify_all();
        Some(token)
    }

    /// A token [`Pipe::take`] gave.
    fn give(&self, token: u8) {
        self.shared.write(token);
        self.shared.lock().taken -= 1;
        self.shared.changed.notify_all();
    }

    /// Has the helper read tokens until the guard is dropped.
    fn want(&self) -> Want<'_> {
        let mut state = self.shared.lock();
        state.wanted += 1;
        if state.helper.is_none() && !state.closed {
            let shared = self.shared.clone();
            state.helper = std::thread::Builder::new().name("whizzler-jobserver".into()).spawn(move || shared.helper()).ok();
        }
        drop(state);
        self.shared.changed.notify_all();
        Want(self)
    }
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Drop for Pipe {
    /// Ends the helper; the descriptors are closed with the last reference.
    fn drop(&mut self) {
        let shared = &self.shared;
        let mut state = shared.lock();
        state.closing = true;
        shared.changed.notify_all();
        let mut state = shared.settle(state);
        let helper = state.helper.take();
        // A helper still in a read nothing can interrupt is left to end on
        // its own (it has its reference to the descriptors).
        let stuck = state.busy;
        let back = std::mem::take(&mut state.ready);
        drop(state);
        for token in back {
            shared.write(token);
        }
        if let Some(helper) = helper.filter(|_| !stuck) {
            let _ = helper.join();
        }
    }
}

/// A pool that wants more threads.
#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
struct Want<'a>(&'a Pipe);

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
impl Drop for Want<'_> {
    fn drop(&mut self) {
        let shared = &self.0.shared;
        let mut state = shared.lock();
        state.wanted -= 1;
        // Tokens no pool takes go back now, not when the process ends.
        let keep = state.ready.len().min(state.wanted);
        let back = state.ready.split_off(keep);
        // Still the process's until they are in the pipe, as in `give`.
        state.taken += back.len();
        shared.changed.notify_all();
        drop(shared.settle(state));
        for &token in &back {
            shared.write(token);
        }
        if !back.is_empty() {
            shared.lock().taken -= back.len();
            shared.changed.notify_all();
        }
    }
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
enum Pipe {}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
impl Pipe {
    fn open(_: (i32, i32), _: usize) -> Option<Pipe> {
        None
    }
    fn take(&self) -> Option<u8> {
        match *self {}
    }
    fn give(&self, _: u8) {
        match *self {}
    }
    fn want(&self) {
        match *self {}
    }
}

struct Budget {
    /// Persistent workers are dropped first so every worker exits before
    /// `fifo` / `pipe` are closed (matters for non-`'static` test budgets).
    pool: WorkerPool,
    cap: usize,
    /// Threads the pools added to the ones that called them.
    extra: Arc<AtomicUsize>,
    fifo: Option<Arc<File>>,
    pipe: Option<Arc<Pipe>>,
}

/// The right to run one more thread.
struct Permit {
    extra: Arc<AtomicUsize>,
    fifo: Option<Arc<File>>,
    pipe: Option<Arc<Pipe>>,
    token: Option<u8>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        if let Some(token) = self.token {
            if let Some(fifo) = &self.fifo {
                let mut f = &**fifo;
                let _ = f.write_all(&[token]);
            } else if let Some(pipe) = &self.pipe {
                pipe.give(token);
            }
        }
        self.extra.fetch_sub(1, Ordering::Release);
    }
}

struct RunSync {
    active: AtomicUsize,
    finished: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    done_lock: Mutex<()>,
    done_cv: Condvar,
    /// Notifies a waiting grower thread as soon as the calling thread or any
    /// worker finishes.
    grow_lock: Mutex<bool>,
    grow_cv: Condvar,
}

impl RunSync {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            active: AtomicUsize::new(0),
            finished: AtomicBool::new(false),
            panic: Mutex::new(None),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            grow_lock: Mutex::new(false),
            grow_cv: Condvar::new(),
        })
    }

    fn mark_finished(&self) {
        if !self.finished.swap(true, Ordering::Release) {
            *self.grow_lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.grow_cv.notify_all();
        }
    }

    fn worker_done(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.done_cv.notify_all();
        }
    }

    fn wait_all(&self) {
        if self.active.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut g = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.active.load(Ordering::Acquire) != 0 {
            g = self.done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[derive(Clone, Copy)]
struct TaskPtr(*const (dyn Fn() + Sync));

// SAFETY: points to a `Sync` closure on the calling thread's stack, alive for
// the entire `Budget::run` call, which joins the grower and waits for
// `sync.active == 0` before returning.
unsafe impl Send for TaskPtr {}

struct Job {
    task: TaskPtr,
    permit: Permit,
    sync: Arc<RunSync>,
}

struct PoolState {
    queue: VecDeque<Job>,
    idle: usize,
    spawned: usize,
    closing: bool,
}

struct PoolInner {
    max_workers: usize,
    state: Mutex<PoolState>,
    wake: Condvar,
}

struct WorkerPool {
    inner: Arc<PoolInner>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl WorkerPool {
    fn new(max_workers: usize) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                max_workers,
                state: Mutex::new(PoolState {
                    queue: VecDeque::new(),
                    idle: 0,
                    spawned: 0,
                    closing: false,
                }),
                wake: Condvar::new(),
            }),
            threads: Mutex::new(Vec::new()),
        }
    }

    fn dispatch(&self, job: Job) {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let need_spawn = state.queue.len() >= state.idle && state.spawned < self.inner.max_workers && !state.closing;
        if need_spawn {
            state.spawned += 1;
        }
        state.queue.push_back(job);
        if !need_spawn {
            self.inner.wake.notify_one();
            return;
        }
        drop(state);

        let inner = self.inner.clone();
        match std::thread::Builder::new().name("whizzler-worker".into()).spawn(move || worker_loop(inner)) {
            Ok(handle) => {
                self.threads.lock().unwrap_or_else(|e| e.into_inner()).push(handle);
            }
            Err(_) => {
                let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                state.spawned -= 1;
                if let Some(job) = state.queue.pop_back() {
                    drop(state);
                    // Drop permit before signaling worker_done.
                    let sync = job.sync;
                    drop(job.permit);
                    sync.worker_done();
                } else {
                    self.inner.wake.notify_one();
                }
            }
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.closing = true;
            self.inner.wake.notify_all();
        }
        let threads = std::mem::take(&mut *self.threads.lock().unwrap_or_else(|e| e.into_inner()));
        for handle in threads {
            let _ = handle.join();
        }
    }
}

fn worker_loop(inner: Arc<PoolInner>) {
    struct WorkerDone<'a> {
        sync: &'a RunSync,
        permit: Option<Permit>,
    }

    impl Drop for WorkerDone<'_> {
        fn drop(&mut self) {
            // Stop the grower before it can re-acquire the released permit.
            self.sync.mark_finished();
            drop(self.permit.take());
            self.sync.worker_done();
        }
    }

    loop {
        let job = {
            let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = state.queue.pop_front() {
                    break job;
                }
                if state.closing {
                    return;
                }
                state.idle += 1;
                state = inner.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                state.idle -= 1;
            }
        };
        let Job { task, permit, sync } = job;
        let _done = WorkerDone { sync: &sync, permit: Some(permit) };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `Budget::run` waits for `sync.active == 0` before returning.
            unsafe { (*task.0)() };
        }));
        if let Err(payload) = res {
            let mut slot = sync.panic.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            } else {
                drop(slot);
                if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))) {
                    // This payload may also panic when dropped. Keep the worker alive.
                    std::mem::forget(payload);
                }
            }
        }
    }
}

impl Budget {
    fn new(config: Config) -> Budget {
        let fifo = config.fifo.as_deref().and_then(open_fifo).map(Arc::new);
        let pipe = if fifo.is_none() { config.pipe.and_then(|fds| Pipe::open(fds, config.cap.saturating_sub(1))).map(Arc::new) } else { None };
        let cap = if fifo.is_some() || pipe.is_some() { config.cap } else { config.without_fifo };
        Budget {
            pool: WorkerPool::new(cap.saturating_sub(1)),
            cap,
            extra: Arc::new(AtomicUsize::new(0)),
            fifo,
            pipe,
        }
    }

    fn make_permit(&self, token: Option<u8>) -> Permit {
        Permit {
            extra: self.extra.clone(),
            fifo: self.fifo.clone(),
            pipe: self.pipe.clone(),
            token,
        }
    }

    /// Does not wait.
    fn try_permit(&self) -> Option<Permit> {
        self.extra.try_update(Ordering::Acquire, Ordering::Relaxed, |n| (n + 1 < self.cap).then_some(n + 1)).ok()?;
        let mut permit = self.make_permit(None);
        if let Some(fifo) = &self.fifo {
            let mut f = &**fifo;
            let mut byte = [0];
            match f.read(&mut byte) {
                Ok(1) => permit.token = Some(byte[0]),
                _ => return None,
            }
        } else if let Some(pipe) = &self.pipe {
            permit.token = Some(pipe.take()?);
        }
        Some(permit)
    }

    /// Acquire up to `want` permits without blocking (single syscall for FIFO).
    fn try_permits(&self, want: usize, out: &mut Vec<Permit>) {
        if want == 0 {
            return;
        }
        let available = |n| self.cap.saturating_sub(1).saturating_sub(n);
        let Ok(previous) = self.extra.try_update(Ordering::Acquire, Ordering::Relaxed, |n| {
            let take = want.min(available(n));
            (take != 0).then_some(n + take)
        }) else {
            return;
        };
        let reserved = want.min(available(previous));
        if let Some(fifo) = &self.fifo {
            let mut buf = [0u8; 64];
            let mut left = reserved;
            let mut got = 0usize;
            let mut f = &**fifo;
            while left > 0 {
                let chunk = left.min(buf.len());
                match f.read(&mut buf[..chunk]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        for &tok in &buf[..n] {
                            out.push(self.make_permit(Some(tok)));
                        }
                        got += n;
                        left -= n;
                        if n < chunk {
                            break;
                        }
                    }
                }
            }
            if got < reserved {
                self.extra.fetch_sub(reserved - got, Ordering::Release);
            }
        } else if let Some(pipe) = &self.pipe {
            let mut got = 0usize;
            for _ in 0..reserved {
                match pipe.take() {
                    Some(tok) => {
                        out.push(self.make_permit(Some(tok)));
                        got += 1;
                    }
                    None => break,
                }
            }
            if got < reserved {
                self.extra.fetch_sub(reserved - got, Ordering::Release);
            }
        } else {
            for _ in 0..reserved {
                out.push(self.make_permit(None));
            }
        }
    }

    /// `f` on a thread of its own, which has its permit until it ends.
    fn try_spawn<T: Send + 'static>(&'static self, f: impl FnOnce() -> T + Send + 'static) -> Option<JoinHandle<T>> {
        let permit = self.try_permit()?;
        std::thread::Builder::new()
            .spawn(move || {
                let _permit = permit;
                f()
            })
            .ok()
    }

    fn run(&self, max: usize, worker: impl Fn() + Sync) -> usize {
        let max = max.min(self.cap);
        if max <= 1 {
            worker();
            return 1;
        }
        let sync = RunSync::new();
        let started = AtomicUsize::new(1);
        let task_ref: &(dyn Fn() + Sync) = &worker;
        // Erase lifetime for dispatch into the persistent worker pool.
        // SAFETY: `WaitAll` below guarantees `sync.wait_all()` runs before
        // `Budget::run` exits on both normal return and unwind.
        let task_ptr = TaskPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync), *const (dyn Fn() + Sync)>(task_ref as *const _)
        });

        let dispatch_permits = |permits: &mut Vec<Permit>| {
            for permit in permits.drain(..) {
                started.fetch_add(1, Ordering::Relaxed);
                sync.active.fetch_add(1, Ordering::AcqRel);
                self.pool.dispatch(Job { task: task_ptr, permit, sync: sync.clone() });
            }
        };

        let want = self.pipe.as_deref().map(Pipe::want);
        let mut permits = Vec::with_capacity(max - 1);
        self.try_permits(max - 1, &mut permits);
        dispatch_permits(&mut permits);

        struct WaitAll<'a>(&'a RunSync);
        impl Drop for WaitAll<'_> {
            fn drop(&mut self) {
                self.0.mark_finished();
                self.0.wait_all();
            }
        }
        struct MarkFinished<'a>(&'a RunSync);
        impl Drop for MarkFinished<'_> {
            fn drop(&mut self) {
                self.0.mark_finished();
            }
        }

        // Declared outside `std::thread::scope` so that if a grower thread is
        // spawned, `scope` joins the grower (after `_mark` signals it) BEFORE
        // `_wait` waits for all dispatched pool workers to finish.
        let _wait = WaitAll(&sync);

        let caller_res = if started.load(Ordering::Relaxed) < max {
            let sync_ref = &sync;
            let started_ref = &started;
            std::thread::scope(|s| {
                s.spawn(move || {
                    let _want = want;
                    let mut more = Vec::new();
                    let mut over = sync_ref.grow_lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !*over && started_ref.load(Ordering::Relaxed) < max {
                        over = sync_ref.grow_cv.wait_timeout(over, POLL).unwrap_or_else(|e| e.into_inner()).0;
                        if *over {
                            break;
                        }
                        let cur = started_ref.load(Ordering::Relaxed);
                        if cur < max {
                            self.try_permits(max - cur, &mut more);
                            for permit in more.drain(..) {
                                started_ref.fetch_add(1, Ordering::Relaxed);
                                sync_ref.active.fetch_add(1, Ordering::AcqRel);
                                self.pool.dispatch(Job { task: task_ptr, permit, sync: sync_ref.clone() });
                            }
                        }
                    }
                });
                let _mark = MarkFinished(&sync);
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(&worker))
            })
        } else {
            #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
            drop(want);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(&worker))
        };

        drop(_wait);

        // `WaitAll` has dropped, so all pool workers have finished and released
        // their permits.
        if let Err(payload) = caller_res {
            std::panic::resume_unwind(payload);
        }
        if let Some(payload) = sync.panic.lock().unwrap_or_else(|e| e.into_inner()).take() {
            std::panic::resume_unwind(payload);
        }
        started.load(Ordering::Relaxed)
    }
}

fn budget() -> &'static Budget {
    static BUDGET: OnceLock<Budget> = OnceLock::new();
    BUDGET.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        Budget::new(configure(|name| std::env::var(name).ok().filter(|v| !v.is_empty()), cores))
    })
}

/// The most threads a pool of this process can have. One: there is no
/// point in preparing work for several.
pub fn limit() -> usize {
    budget().cap
}

/// Runs `worker` on the calling thread and, while the process has threads to
/// spare, on others: at most `max` in all. `worker` takes its work from a
/// queue the threads share and returns when there is none left: the number of
/// threads can be one, and can grow until the calling thread returns from it.
/// Returns how many there were.
pub fn run(max: usize, worker: impl Fn() + Sync) -> usize {
    budget().run(max, worker)
}

/// Runs `f` ahead, on another thread, if the process has one to spare now.
/// The pools `f` runs count that thread as their calling one.
pub fn try_spawn<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<JoinHandle<T>> {
    budget().try_spawn(f)
}

/// [`run`] on exactly `threads` threads: for a caller that was told how many.
pub fn run_exactly(threads: usize, worker: impl Fn() + Sync) {
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(&worker);
        }
        worker();
    });
}
