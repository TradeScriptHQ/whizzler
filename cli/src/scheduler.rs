//! One CPU budget for every `whizzler` build of the machine.
//!
//! Cargo's jobserver bounds one build. Several builds at once (worktrees,
//! agents) would each use every core, so each rustc the wrapper starts also
//! holds one of the machine's slots: the files
//! `$WHIZZLER_HOME/scheduler/slots/<n>`, locked while the slot is held. The
//! kernel drops the lock of processes that die, however they die: a slot
//! cannot leak, and needs no cleanup. (The process ids in the file are only
//! meaningful while the file is locked.)
//!
//! The compiler that uses a slot holds it too: it inherits the locked
//! descriptors, so that a wrapper killed without its rustc does not free a
//! slot that is in use. (Windows does not share locks with children: there,
//! the compiler is in a job that ends with its wrapper, and cargo in one that
//! ends with the front-end.)
//!
//! A build uses the first `slots` files, as many as its power mode gives the
//! machine (`power.rs`). They are taken from the last one down, so that a
//! `max` build leaves the first ones to an `eco` build while it can.
//!
//! ## Threads of one rustc
//!
//! rustc takes a jobserver token per extra thread (parallel front-end,
//! codegen workers), and so do whizzler's pools (`whizzler_ir::threads`). Cargo's
//! tokens are per build, so the wrapper gives rustc a jobserver of its own:
//! a FIFO whose tokens are machine slots the wrapper took for it
//! ([`Broker`]). Slots are added while rustc uses the ones it has, and taken
//! back when another rustc waits for its first. The slots of one build,
//! first and extra ones, are also bounded by its `-j`: a second set of files
//! in the build's own directory, `$WHIZZLER_HOME/scheduler/builds/<id>`, which
//! the front-end removes (or the next one, if it could not). Whoever uses the
//! directory (the front-end, cargo, a wrapper, its rustc) holds a shared lock
//! on its `owner` file, and it is only removed under an exclusive one.
//!
//! Under a jobserver from outside (`make -j`), rustc keeps that one: its
//! threads are the ones that jobserver has tokens for.
//!
//! Anything that fails here costs the scheduling, not the build.

// What only the brokers use.
#![cfg_attr(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")), allow(dead_code))]

use std::fs::{self, File, TryLockError};
use std::io::{self, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DIR: &str = "__WHIZZLER_SCHEDULER";
const SLOTS: &str = "__WHIZZLER_SCHEDULER_SLOTS";
const BUILD: &str = "__WHIZZLER_SCHEDULER_BUILD";
const JOBS: &str = "__WHIZZLER_SCHEDULER_JOBS";
/// Set when cargo uses a jobserver from outside.
const JOBSERVER: &str = "__WHIZZLER_SCHEDULER_JOBSERVER";
/// Set for what runs inside a rustc that holds a slot: a build started from
/// a proc-macro would wait for slots its own rustc holds.
const HELD: &str = "__WHIZZLER_SCHEDULER_HELD";

/// How long a wrapper sleeps between two attempts at first, and at most.
const WAIT: (Duration, Duration) = (Duration::from_millis(1), Duration::from_millis(20));
/// How long it waits before it looks at who holds the slots.
const SUSPICION: Duration = Duration::from_secs(3);

fn open(path: &Path) -> io::Result<File> {
    File::options().create(true).truncate(false).read(true).write(true).open(path)
}

/// `Ok(false)`: somebody else has it.
fn try_lock(file: &File) -> io::Result<bool> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(TryLockError::WouldBlock) => Ok(false),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

/// Is the file locked by somebody?
fn is_locked(path: &Path) -> bool {
    open(path).is_ok_and(|f| match try_lock(&f) {
        Ok(true) => f.unlock().is_err(),
        other => other.is_ok(),
    })
}

/// Lets the programs this process starts from now on have `file`, and with it
/// the locks on it (they belong to the open file, not to the process). On
/// purpose, rustc's linker too: it uses the slot's CPU until the link is done.
#[cfg(unix)]
fn share_with_children(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: a descriptor of ours. (A failure only costs the sharing.)
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, 0) };
}

#[cfg(not(unix))]
fn share_with_children(_: &File) {}

/// An open lock file.
#[derive(Debug)]
struct Handle {
    file: File,
    /// Locked by this process, through this handle: locking it again would
    /// succeed.
    held: AtomicBool,
}

impl Handle {
    fn new(file: File) -> Arc<Handle> {
        Arc::new(Handle { file, held: AtomicBool::new(false) })
    }

    fn try_lock(self: &Arc<Handle>) -> io::Result<Option<Slot>> {
        if self.held.swap(true, Ordering::Acquire) {
            return Ok(None);
        }
        match try_lock(&self.file) {
            Ok(true) => Ok(Some(Slot(self.clone()))),
            other => {
                self.held.store(false, Ordering::Release);
                other.map(|_| None)
            }
        }
    }

    fn lock_shared(self: &Arc<Handle>) -> io::Result<Slot> {
        self.file.lock_shared()?;
        self.held.store(true, Ordering::Relaxed);
        Ok(Slot(self.clone()))
    }
}

/// A lock. Held until dropped, or until this process and those that share
/// the file end.
#[derive(Debug)]
struct Slot(Arc<Handle>);

impl Slot {
    /// Notes another process that holds it.
    fn note(&self, pid: u32) {
        let _ = writeln!(&self.0.file, "{pid}");
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Closing the file is not enough while another process has a copy
        // of the descriptor: one that is being started, or one a compiler
        // left behind.
        let _ = self.0.file.unlock();
        self.0.held.store(false, Ordering::Release);
    }
}

/// How many files of a pool are kept open for one rustc's extra threads, at
/// most: it inherits the descriptors.
const KEPT_OPEN: usize = 64;

/// A set of `n` locks: the files `0..n` of a directory.
#[derive(Clone, Debug)]
struct Pool {
    dir: PathBuf,
    n: usize,
    /// The files to use, if they have to be these open ones.
    open: Option<Arc<[Arc<Handle>]>>,
}

impl Pool {
    fn new(dir: PathBuf, n: usize) -> Pool {
        Pool { dir, n: n.max(1), open: None }
    }

    fn handle(&self, k: usize) -> io::Result<Arc<Handle>> {
        Ok(Handle::new(open(&self.dir.join(k.to_string()))?))
    }

    /// The same files, kept open ([`KEPT_OPEN`] of them).
    fn kept_open(&self) -> io::Result<Pool> {
        let open: io::Result<_> = (0..self.n).rev().take(KEPT_OPEN).map(|k| self.handle(k)).collect();
        Ok(Pool { open: Some(open?), ..self.clone() })
    }

    /// Does not wait.
    fn try_acquire(&self) -> io::Result<Option<Slot>> {
        let count = self.open.as_ref().map_or(self.n, |open| open.len());
        for i in 0..count {
            let handle = match &self.open {
                Some(open) => open[i].clone(),
                None => self.handle(self.n - 1 - i)?,
            };
            if let Some(slot) = handle.try_lock()? {
                // Whatever a dead holder left is overwritten.
                let file = &mut &handle.file;
                let _ = file.set_len(0).and_then(|()| file.rewind());
                slot.note(std::process::id());
                return Ok(Some(slot));
            }
        }
        Ok(None)
    }

    /// The processes that hold slots.
    fn holders(&self) -> Vec<u32> {
        (0..self.n)
            .map(|k| self.dir.join(k.to_string()))
            .filter(|path| is_locked(path))
            .filter_map(|path| fs::read_to_string(path).ok())
            .flat_map(|pids| pids.split_whitespace().filter_map(|pid| pid.parse().ok()).collect::<Vec<_>>())
            .collect()
    }
}

/// The right to run one thread.
#[derive(Debug)]
pub struct Permit {
    build: Option<Slot>,
    machine: Slot,
}

#[derive(Clone, Debug)]
pub struct Scheduler {
    root: PathBuf,
    machine: Pool,
    build: Option<Pool>,
    /// Kept open by brokers so [`Scheduler::contended`] probes `flock` without
    /// `open`/`close` syscalls on every tick. Never shared with child processes.
    waiting: Option<Arc<File>>,
}

impl Scheduler {
    fn new(root: &Path, slots: usize, build: Option<(&Path, usize)>) -> Scheduler {
        Scheduler {
            root: root.into(),
            machine: Pool::new(root.join("slots"), slots),
            build: build.filter(|(dir, _)| dir.is_dir()).map(|(dir, n)| Pool::new(dir.into(), n)),
            waiting: None,
        }
    }

    /// The same, with the files of the slots open.
    fn kept_open(&self) -> io::Result<Scheduler> {
        let waiting = open(&self.root.join("waiting")).ok().map(Arc::new);
        Ok(Scheduler {
            root: self.root.clone(),
            machine: self.machine.kept_open()?,
            build: self.build.as_ref().map(Pool::kept_open).transpose()?,
            waiting,
        })
    }

    fn share_with_children(&self) {
        for handle in [Some(&self.machine), self.build.as_ref()].into_iter().flatten().filter_map(|pool| pool.open.as_ref()).flat_map(|open| open.iter()) {
            share_with_children(&handle.file);
        }
    }

    /// The scheduler the front-end set up for this build, and the lock that
    /// keeps the build's directory.
    fn from_env() -> Option<(Scheduler, Option<Slot>)> {
        if std::env::var_os(HELD).is_some() {
            return None;
        }
        let number = |name: &str| std::env::var(name).ok()?.parse().ok();
        let build = std::env::var_os(BUILD).map(PathBuf::from).zip(number(JOBS));
        let alive = build.as_ref().and_then(|(dir, _)| pin_build_dir(dir));
        let build = build.as_ref().filter(|_| alive.is_some()).map(|(dir, n)| (dir.as_path(), *n));
        Some((Scheduler::new(Path::new(&std::env::var_os(DIR)?), number(SLOTS)?, build), alive))
    }

    /// Does not wait.
    fn try_acquire(&self) -> io::Result<Option<Permit>> {
        let build = match &self.build {
            Some(pool) => match pool.try_acquire()? {
                None => return Ok(None),
                slot => slot,
            },
            None => None,
        };
        Ok(self.machine.try_acquire()?.map(|slot| Permit { build, machine: slot }))
    }

    fn acquire(&self) -> io::Result<Permit> {
        let started = Instant::now();
        let mut checked = started;
        let mut waiting = None;
        let mut pause = WAIT.0;
        loop {
            if let Some(permit) = self.try_acquire()? {
                return Ok(permit);
            }
            if waiting.is_none() {
                // Seen by the brokers ([`Scheduler::contended`]).
                waiting = Some(Handle::new(open(&self.root.join("waiting"))?).lock_shared()?);
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(WAIT.1);
            // A build stopped from its terminal keeps its slots for as
            // long as it is stopped, and uses no CPU.
            if checked.elapsed() >= SUSPICION {
                checked = Instant::now();
                if stopped(&self.machine.holders()) {
                    return Err(io::Error::other("a holder of a slot is stopped"));
                }
            }
        }
    }

    /// Does a rustc wait for its first slot?
    fn contended(&self) -> bool {
        // (Two brokers that look at the same time can take each other for
        // one: they are wrong until they look again.)
        if let Some(f) = &self.waiting {
            return match try_lock(f) {
                Ok(true) => f.unlock().is_err(),
                other => other.is_ok(),
            };
        }
        is_locked(&self.root.join("waiting"))
    }
}

/// Keeps the directory of a build from being removed. None: it was.
fn pin_build_dir(dir: &Path) -> Option<Slot> {
    let owner = dir.join("owner");
    let file = File::options().read(true).write(true).open(&owner).ok()?;
    let slot = Handle::new(file).lock_shared().ok()?;
    // It can have been removed until the lock was ours.
    owner.exists().then_some(slot)
}

/// Is one of these processes stopped (`^Z`, SIGSTOP)? On Linux, from
/// `/proc` (a slim container has no `ps`).
#[cfg(target_os = "linux")]
fn stopped(pids: &[u32]) -> bool {
    pids.iter().any(|pid| fs::read(format!("/proc/{pid}/stat")).is_ok_and(|bytes| proc_stat_stopped(&String::from_utf8_lossy(&bytes))))
}

/// The state in `/proc/<pid>/stat` follows the command name, which is in
/// parentheses and may hold any character: `T` stopped, `t` traced.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn proc_stat_stopped(stat: &str) -> bool {
    stat.rsplit_once(')').is_some_and(|(_, rest)| rest.trim_start().starts_with(['T', 't']))
}

#[cfg(all(unix, not(target_os = "linux")))]
fn stopped(pids: &[u32]) -> bool {
    let list: Vec<String> = pids.iter().map(u32::to_string).collect();
    !list.is_empty()
        && Command::new("ps")
            .args(["-o", "stat=", "-p", &list.join(",")])
            .output()
            .is_ok_and(|out| String::from_utf8_lossy(&out.stdout).lines().any(|l| l.trim_start().starts_with(['T', 't'])))
}

#[cfg(not(unix))]
fn stopped(_: &[u32]) -> bool {
    false
}

/// The slot and the extra threads of one rustc. Dropped once it ended.
#[derive(Debug, Default)]
pub struct Lease {
    #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
    broker: Option<Broker>,
    permit: Option<Permit>,
    alive: Option<Slot>,
    #[cfg(windows)]
    job: Option<job::Job>,
}

impl Lease {
    /// Waits for a slot, for a rustc this wrapper is about to start.
    pub fn acquire() -> Lease {
        match Scheduler::from_env() {
            Some((scheduler, alive)) => Lease::from_scheduler(&scheduler, alive, std::env::var_os(JOBSERVER).is_some()),
            None => Lease::default(),
        }
    }

    /// `jobserver`: rustc has one that is not cargo's own.
    fn from_scheduler(scheduler: &Scheduler, alive: Option<Slot>, jobserver: bool) -> Lease {
        let Ok(permit) = scheduler.acquire() else { return Lease::default() };
        // Targets where rustc's FIFO is known to behave; elsewhere, rustc
        // keeps the jobserver of cargo.
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        let broker = if jobserver { None } else { Broker::start(scheduler) };
        #[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
        let _ = jobserver;
        Lease {
            #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
            broker,
            permit: Some(permit),
            alive,
            #[cfg(windows)]
            job: None,
        }
    }

    /// Starts the rustc, which holds what this lease does for as long as it
    /// runs.
    pub fn spawn(&mut self, cmd: &mut Command) -> io::Result<Child> {
        let Some(permit) = &self.permit else { return cmd.spawn() };
        cmd.env(HELD, "1");
        for slot in [Some(&permit.machine), permit.build.as_ref(), self.alive.as_ref()].into_iter().flatten() {
            share_with_children(&slot.0.file);
        }
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        if let Some(broker) = &self.broker {
            broker.scheduler.share_with_children();
            cmd.env("CARGO_MAKEFLAGS", format!("-j --jobserver-auth=fifo:{}", broker.fifo.display()));
        }
        #[cfg(not(windows))]
        let child = cmd.spawn()?;
        permit.machine.note(child.id());
        Ok(child)
    }
}


/// Cargo, started by [`Build::spawn`].
pub struct Cargo {
    pub child: Child,
    #[cfg(windows)]
    _job: Option<job::Job>,
}

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
use broker::Broker;

#[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
mod broker {
    use super::*;
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::{Condvar, Mutex};
    use std::thread::JoinHandle;

    /// How often a broker checks its FIFO during a burst and its grace period.
    const TICK: Duration = Duration::from_millis(3);
    const IDLE_TICK: Duration = Duration::from_millis(10);
    /// How many uncontended idle ticks to keep extra tokens warm in the FIFO
    /// across short serial gaps between parallel backend phases (~60 ms).
    const IDLE_GRACE: u8 = 20;

    /// Serves the jobserver of one rustc.
    #[derive(Debug)]
    pub struct Broker {
        pub fifo: PathBuf,
        /// The private directory of `fifo` in a shared temporary directory,
        /// removed after it.
        _tmp: Option<crate::private_tmp::PrivateDir>,
        /// Whose files rustc shares: it uses the slots its threads run on.
        pub scheduler: Arc<Scheduler>,
        over: Arc<(Mutex<bool>, Condvar)>,
        thread: Option<JoinHandle<()>>,
    }

    fn make_fifo(path: &Path) -> io::Result<File> {
        let name = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).map_err(io::Error::other)?;
        // SAFETY: a C string.
        if unsafe { libc::mkfifo(name.as_ptr(), 0o600 as libc::mode_t) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // Not blocking: this open file description is not rustc's.
        File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(path)
    }

    impl Broker {
        /// `None`: rustc keeps the jobserver of cargo.
        pub fn start(scheduler: &Scheduler) -> Option<Broker> {
            let scheduler = Arc::new(scheduler.kept_open().ok()?);
            let name = format!("jobserver-{}", std::process::id());
            // The path is a word of `CARGO_MAKEFLAGS`.
            let usable = |dir: &Path| dir.to_str().is_some_and(|d| !d.contains(char::is_whitespace));
            let home = scheduler.build.as_ref().map(|b| b.dir.clone()).filter(|dir| usable(dir));
            let (fifo, tmp) = match home {
                Some(dir) => (dir.join(name), None),
                // Not at a predictable path of a shared `/tmp`, where another
                // user could have put a symlink or a FIFO of their own.
                None => {
                    let tmp = crate::private_tmp::PrivateDir::new("jobserver").ok().filter(|tmp| usable(tmp.path()))?;
                    (tmp.path().join(name), Some(tmp))
                }
            };
            let _ = fs::remove_file(&fifo);
            let file = make_fifo(&fifo).ok()?;
            let over = Arc::new((Mutex::new(false), Condvar::new()));
            let mut broker = Broker { fifo, _tmp: tmp, scheduler: scheduler.clone(), over: over.clone(), thread: None };
            let max = scheduler.build.as_ref().map_or(scheduler.machine.n, |b| b.n.min(scheduler.machine.n)) - 1;
            if max > 0 {
                broker.thread = Some(std::thread::Builder::new().spawn(move || serve(&scheduler, file, max, &over)).ok()?);
            }
            Some(broker)
        }
    }

    impl Drop for Broker {
        fn drop(&mut self) {
            *self.over.0.lock().unwrap() = true;
            self.over.1.notify_all();
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
            let _ = fs::remove_file(&self.fifo);
        }
    }

    fn serve(scheduler: &Scheduler, mut fifo: File, max: usize, over: &(Mutex<bool>, Condvar)) {
        // One per token rustc has, in the FIFO or in use.
        let mut granted: Vec<Permit> = Vec::new();
        let mut idle_ticks: u8 = 0;
        loop {
            let mut tokens = [b'+'; 256];
            let idle = fifo.read(&mut tokens).unwrap_or(0);
            let contended = scheduler.contended();
            let in_grace = idle_ticks < IDLE_GRACE;
            let mut give = if contended {
                idle_ticks = 0;
                0
            } else if idle > 0 && in_grace {
                // Keep tokens warm across short serial gaps between parallel
                // phases. The waiting lock signals demand for machine slots
                // without probing the whole pool on every tick.
                idle_ticks += 1;
                idle
            } else {
                // One spare token: rustc's next thread does not wait for a tick.
                idle.min(1)
            };
            granted.truncate(granted.len() - (idle - give).min(granted.len()));
            if idle == 0 {
                idle_ticks = 0;
                if !contended {
                    // Start with one spare token; once rustc consumes it,
                    // grant all available uncontended slots up to `max` so
                    // parallel optimizer/codegen phases hit full width in one tick.
                    let want = if granted.is_empty() { 1 } else { max - granted.len() };
                    for _ in 0..want {
                        let Ok(Some(permit)) = scheduler.try_acquire() else { break };
                        granted.push(permit);
                        give += 1;
                    }
                }
            }
            if give > 0 {
                const PLUS: [u8; 64] = [b'+'; 64];
                let mut rem = give;
                while rem > 0 {
                    let n = rem.min(PLUS.len());
                    if fifo.write_all(&PLUS[..n]).is_err() {
                        break;
                    }
                    rem -= n;
                }
            }
            // Keep polling quickly while any tokens are in use. Once the
            // grace period ends, an idle broker holds at most one spare.
            let delay = if granted.is_empty() || (idle == 1 && granted.len() == 1 && !in_grace) {
                IDLE_TICK
            } else {
                TICK
            };
            let guard = over.0.lock().unwrap();
            if *guard || *over.1.wait_timeout(guard, delay).unwrap().0 {
                return;
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn until(what: &str, mut done: impl FnMut() -> bool) {
            let t = Instant::now();
            while !done() {
                assert!(t.elapsed() < Duration::from_secs(10), "{what}");
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        #[test]
        fn a_rustc_gets_the_slots_nobody_uses_and_gives_them_back() {
            let dir = crate::store::test_dir("scheduler-broker");
            let build = Build::start(&dir, 4, 3).unwrap();
            let scheduler = build.scheduler();
            let first = scheduler.acquire().unwrap();
            let broker = Broker::start(&scheduler).unwrap();
            let mut client = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&broker.fifo).unwrap();
            let mut token = [0];
            // `-j 3`: two threads besides the first, though the machine has three.
            let mut held = 0;
            until("two tokens", || {
                held += client.read(&mut token).unwrap_or(0);
                held == 2
            });
            std::thread::sleep(TICK * 4);
            assert_eq!(client.read(&mut token).unwrap_or(0), 0);
            assert!(scheduler.try_acquire().unwrap().is_none());
            // Another build's rustc takes the last slot of the machine, and
            // a second one waits until rustc gives a token back.
            let other = Scheduler::new(&dir, 4, None);
            let taken = other.acquire().unwrap();
            std::thread::scope(|s| {
                let waiter = s.spawn(|| other.acquire().unwrap());
                std::thread::sleep(TICK * 4);
                assert!(!waiter.is_finished());
                client.write_all(b"+").unwrap();
                drop(waiter.join().unwrap());
            });
            drop((taken, broker, first));
            // The end of the rustc gives everything back, the token it did
            // not return too.
            let all: Vec<_> = (0..4).map(|_| other.try_acquire().unwrap().unwrap()).collect();
            assert!(other.try_acquire().unwrap().is_none());
            drop((all, build));
            assert_eq!(fs::read_dir(dir.join("builds")).unwrap().count(), 0);
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn broker_ramps_to_full_width_and_yields_on_contention() {
            let dir = crate::store::test_dir("scheduler-broker-ramp");
            let build = Build::start(&dir, 8, 8).unwrap();
            let scheduler = build.scheduler();
            let first = scheduler.acquire().unwrap();
            let broker = Broker::start(&scheduler).unwrap();
            let mut client = File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&broker.fifo).unwrap();
            let mut buf = [b'+'; 7];
            // Consuming the spare lets the broker ramp up to full width.
            until("first token", || client.read(&mut buf[..1]).unwrap_or(0) == 1);
            let mut held = 1;
            until("all extra tokens", || {
                held += client.read(&mut buf[..7 - held]).unwrap_or(0);
                held == 7
            });
            let other = Scheduler::new(&dir, 8, None);
            assert!(other.try_acquire().unwrap().is_none());

            // Register a waiter before returning tokens so the broker sees
            // contention even if it reads the returned tokens immediately.
            let waiting = Handle::new(open(&dir.join("waiting")).unwrap()).lock_shared().unwrap();
            client.write_all(&buf).unwrap();
            let mut got = Vec::new();
            until("all returned slots released under contention", || {
                got.extend(other.try_acquire().unwrap());
                got.len() == held
            });
            drop(waiting);
            drop((got, broker, first, build));
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn without_a_build_the_fifo_is_in_a_private_directory_removed_after_it() {
            use std::os::unix::fs::{FileTypeExt, PermissionsExt};
            let dir = crate::store::test_dir("scheduler-broker-tmp");
            fs::create_dir_all(dir.join("slots")).unwrap();
            let scheduler = Scheduler::new(&dir, 2, None);
            let broker = Broker::start(&scheduler).unwrap();
            let private = broker.fifo.parent().unwrap().to_path_buf();
            assert_ne!(private, std::env::temp_dir());
            assert!(private.starts_with(std::env::temp_dir()));
            let meta = fs::symlink_metadata(&private).unwrap();
            assert!(meta.is_dir());
            assert_eq!(meta.permissions().mode() & 0o777, 0o700);
            assert!(fs::symlink_metadata(&broker.fifo).unwrap().file_type().is_fifo());
            drop(broker);
            assert!(!private.exists());
            fs::remove_dir_all(dir).unwrap();
        }
    }
}

/// The front-end's side: one build.
pub struct Build {
    root: PathBuf,
    dir: PathBuf,
    slots: usize,
    jobs: usize,
    /// Locked for as long as the build runs.
    owner: Option<Slot>,
    /// Cargo is given a jobserver from outside.
    jobserver: bool,
}

impl Build {
    /// `root`: the scheduler's directory.
    pub fn start(root: &Path, slots: usize, jobs: usize) -> io::Result<Build> {
        let builds = root.join("builds");
        fs::create_dir_all(root.join("slots"))?;
        fs::create_dir_all(&builds)?;
        // A directory whose owner nobody has locked is a dead build's: not
        // one that is just being made, under this lock.
        let making = open(&root.join("builds.lock"))?;
        making.lock()?;
        for entry in fs::read_dir(&builds)?.flatten() {
            let owner = File::options().write(true).open(entry.path().join("owner"));
            let dead = match &owner {
                Ok(f) => try_lock(f).unwrap_or(false),
                Err(e) => e.kind() == io::ErrorKind::NotFound,
            };
            if dead {
                // (Still locked: see `keep`.)
                let _ = fs::remove_dir_all(entry.path());
            }
        }
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let dir = builds.join(format!("{}-{nanos}", std::process::id()));
        fs::create_dir(&dir)?;
        let owner = Handle::new(open(&dir.join("owner"))?).lock_shared()?;
        Ok(Build { root: root.into(), dir, slots, jobs, owner: Some(owner), jobserver: false })
    }

    /// Cargo uses a jobserver from outside, which its rustcs keep.
    pub fn with_jobserver(mut self, jobserver: bool) -> Build {
        self.jobserver = jobserver;
        self
    }

    /// Cargo and what it runs keep the build's directory, if this process
    /// is killed before they end.
    pub fn configure(&self, cmd: &mut Command) {
        cmd.env(DIR, &self.root).env(SLOTS, self.slots.to_string()).env(BUILD, &self.dir).env(JOBS, self.jobs.to_string());
        if self.jobserver {
            cmd.env(JOBSERVER, "1");
        } else {
            cmd.env_remove(JOBSERVER);
        }
        if let Some(owner) = &self.owner {
            share_with_children(&owner.0.file);
        }
    }

    /// Starts cargo. `build`: `cmd` is configured for it. Where cargo cannot
    /// hold the lock on the build's directory, it ends with this process.
    pub fn spawn(build: Option<&Build>, cmd: &mut Command) -> io::Result<Cargo> {
        let _ = build;
        Ok(Cargo {
            child: cmd.spawn()?,
            #[cfg(windows)]
            _job: None,
        })
    }

    #[cfg(test)]
    fn scheduler(&self) -> Scheduler {
        Scheduler::new(&self.root, self.slots, Some((&self.dir, self.jobs)))
    }
}

impl Drop for Build {
    fn drop(&mut self) {
        let Some(owner) = self.owner.take().map(|owner| owner.0.clone()) else { return };
        // Not while a wrapper that cargo left behind uses it.
        if let Ok(Some(_lock)) = owner.try_lock() {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

/// No scheduling for what `cmd` runs, whatever this process inherited.
pub fn disable(cmd: &mut Command) {
    cmd.env_remove(DIR).env_remove(SLOTS).env_remove(BUILD).env_remove(JOBS).env_remove(JOBSERVER);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn concurrent_builds_share_the_slots() {
        let dir = crate::store::test_dir("scheduler-share");
        let builds: Vec<Build> = (0..4).map(|_| Build::start(&dir, 3, 8).unwrap()).collect();
        let (active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for build in &builds {
                for _ in 0..4 {
                    s.spawn(|| {
                        for _ in 0..4 {
                            let permit = build.scheduler().acquire().unwrap();
                            peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(3));
                            active.fetch_sub(1, Ordering::SeqCst);
                            drop(permit);
                        }
                    });
                }
            }
        });
        assert_eq!(peak.into_inner(), 3);
        drop(builds);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_build_stays_within_its_own_jobs() {
        let dir = crate::store::test_dir("scheduler-jobs");
        let (one, two) = (Build::start(&dir, 4, 1).unwrap(), Build::start(&dir, 4, 8).unwrap());
        let first = one.scheduler().try_acquire().unwrap().unwrap();
        assert!(one.scheduler().try_acquire().unwrap().is_none());
        let rest: Vec<_> = (0..3).map(|_| two.scheduler().try_acquire().unwrap().unwrap()).collect();
        assert!(two.scheduler().try_acquire().unwrap().is_none());
        drop(rest);
        assert!(one.scheduler().try_acquire().unwrap().is_none());
        drop(first);
        // A build with fewer slots for the machine uses the first ones, and
        // the others leave them free while they can.
        let eco = Scheduler::new(&dir, 2, None);
        let max: Vec<_> = (0..2).map(|_| two.scheduler().try_acquire().unwrap().unwrap()).collect();
        let small: Vec<_> = (0..2).map(|_| eco.try_acquire().unwrap().unwrap()).collect();
        assert!(eco.try_acquire().unwrap().is_none());
        drop((max, small, one, two));
        fs::remove_dir_all(dir).unwrap();
    }

    const HOLDER: &str = "WHIZZLER_TEST_SCHEDULER_HOLDER";
    const ORPHAN: &str = "WHIZZLER_TEST_SCHEDULER_ORPHAN";

    fn this_test_binary(test: &str) -> Command {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", &format!("scheduler::tests::{test}")]).stdout(std::process::Stdio::null());
        cmd
    }

    /// Not a test of its own: the compiler of the next one. It ends when it
    /// is told to.
    #[test]
    fn helper_compiles_until_told() {
        let Some(dir) = std::env::var_os(ORPHAN) else { return };
        // It has a second thread, where it can be given a token for one.
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        {
            use std::io::Read;
            let flags = std::env::var("CARGO_MAKEFLAGS").unwrap();
            let mut fifo = File::options().read(true).write(true).open(flags.split("fifo:").nth(1).unwrap()).unwrap();
            fifo.read_exact(&mut [0]).unwrap();
            fs::write(Path::new(&dir).join("token"), b"").unwrap();
        }
        let t = Instant::now();
        while !Path::new(&dir).join("end").exists() && t.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Not a test of its own: the process the next one kills.
    #[test]
    fn helper_holds_a_slot_until_killed() {
        let Some(dir) = std::env::var_os(HOLDER) else { return };
        let dir = Path::new(&dir);
        let build = Build::start(dir, 2, 2).unwrap();
        let mut lease = Lease::from_scheduler(&build.scheduler(), pin_build_dir(&build.dir), false);
        let mut compiler = lease.spawn(this_test_binary("helper_compiles_until_told").env(ORPHAN, dir)).unwrap();
        while cfg!(any(target_vendor = "apple", target_os = "linux", target_os = "android")) && !dir.join("token").exists() {
            std::thread::sleep(Duration::from_millis(5));
        }
        fs::write(dir.join("held.tmp"), compiler.id().to_string()).unwrap();
        fs::rename(dir.join("held.tmp"), dir.join("held")).unwrap();
        compiler.wait().unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    #[test]
    fn a_killed_wrapper_s_slots_and_directory_are_its_compiler_s_until_it_ends() {
        let dir = crate::store::test_dir("scheduler-killed");
        let mut child = this_test_binary("helper_holds_a_slot_until_killed").env(HOLDER, &dir).spawn().unwrap();
        let t = Instant::now();
        while !dir.join("held").exists() {
            assert!(t.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(5));
        }
        // (Elsewhere, the compiler has one slot and the other is free.)
        let extra = cfg!(any(target_vendor = "apple", target_os = "linux", target_os = "android"));
        let scheduler = Scheduler::new(&dir, 2, None);
        let _other = if extra { None } else { scheduler.try_acquire().unwrap() };
        assert!(scheduler.try_acquire().unwrap().is_none());
        // (On Windows, a locked file cannot be read.)
        #[cfg(unix)]
        {
            let compiler: u32 = fs::read_to_string(dir.join("held")).unwrap().parse().unwrap();
            let holders = scheduler.machine.holders();
            assert!(holders.contains(&child.id()) && holders.contains(&compiler), "{holders:?}");
            assert!(!stopped(&holders));
        }
        let builds = || fs::read_dir(dir.join("builds")).unwrap().count();
        // A build that starts meanwhile leaves it alone.
        drop(Build::start(&dir, 2, 2).unwrap());
        assert_eq!(builds(), 1);
        // Concurrent callers wait for it...
        let got = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    let permit = scheduler.acquire().unwrap();
                    got.fetch_add(1, Ordering::SeqCst);
                    drop(permit);
                });
            }
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(got.load(Ordering::SeqCst), 0);
            assert!(scheduler.contended());
            // ...also once it is dead (SIGKILL on Unix), while its compiler
            // runs. (On Windows, that one is dead too.)
            child.kill().unwrap();
            child.wait().unwrap();
            if cfg!(unix) {
                std::thread::sleep(Duration::from_millis(100));
                assert_eq!(got.load(Ordering::SeqCst), 0);
                drop(Build::start(&dir, 2, 2).unwrap());
                assert_eq!(builds(), 1);
                fs::write(dir.join("end"), b"").unwrap();
            }
        });
        assert_eq!(got.into_inner(), 3);
        assert!(!scheduler.contended());
        // The dead processes' ids were in the file; the new holder's is now.
        let _permit = scheduler.try_acquire().unwrap().unwrap();
        #[cfg(unix)]
        assert_eq!(scheduler.machine.holders(), [std::process::id()]);
        let build = Build::start(&dir, 2, 2).unwrap();
        assert_eq!(builds(), 1);
        drop((build, _permit, _other));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_wrapper_keeps_the_directory_of_its_build() {
        let dir = crate::store::test_dir("scheduler-alive");
        let build = Build::start(&dir, 2, 2).unwrap();
        let path = build.dir.clone();
        let wrapper = pin_build_dir(&path).unwrap();
        // Cargo ended before its wrapper, and so did the front-end.
        drop(build);
        assert!(path.join("owner").exists());
        drop(Build::start(&dir, 2, 2).unwrap());
        assert!(path.join("owner").exists());
        drop(wrapper);
        drop(Build::start(&dir, 2, 2).unwrap());
        assert!(!path.exists());
        assert!(pin_build_dir(&path).is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_slot_is_held_once_by_the_files_kept_open() {
        let dir = crate::store::test_dir("scheduler-open");
        let build = Build::start(&dir, 3, 2).unwrap();
        let scheduler = build.scheduler().kept_open().unwrap();
        // Locking a file again through the same descriptor would succeed.
        let held = [scheduler.try_acquire().unwrap().unwrap(), scheduler.try_acquire().unwrap().unwrap()];
        assert!(scheduler.try_acquire().unwrap().is_none());
        drop(held);
        drop(build.scheduler().try_acquire().unwrap().unwrap());
        // A shorter id over a longer text.
        let slot = scheduler.machine.try_acquire().unwrap().unwrap();
        slot.note(1);
        drop(slot);
        let _slot = scheduler.machine.try_acquire().unwrap().unwrap();
        #[cfg(unix)]
        assert_eq!(scheduler.machine.holders(), [std::process::id()]);
        drop((_slot, build));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn proc_stat_names_the_state_after_the_command() {
        assert!(proc_stat_stopped("1234 (sleep) T 1 1234 1234 0 -1"));
        assert!(proc_stat_stopped("1234 (a) b) t 1 1234"));
        assert!(!proc_stat_stopped("1234 (rustc) S 1 1234 1234 0 -1"));
        assert!(!proc_stat_stopped("1234 (T) R 1"));
        assert!(!proc_stat_stopped("garbage"));
    }

    #[cfg(unix)]
    #[test]
    fn a_stopped_process_is_noticed() {
        let mut child = Command::new("sleep").arg("60").spawn().unwrap();
        // The shell's `kill`: a slim Linux image has no `/bin/kill`.
        let signal = |name: &str| assert!(Command::new("sh").args(["-c", &format!("kill {name} {}", child.id())]).status().unwrap().success());
        assert!(!stopped(&[child.id()]));
        signal("-STOP");
        let t = Instant::now();
        while !stopped(&[std::process::id(), child.id()]) {
            assert!(t.elapsed() < Duration::from_secs(10));
        }
        signal("-CONT");
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(!stopped(&[]));
    }
}
