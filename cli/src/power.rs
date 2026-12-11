//! How much of the machine a build uses (`--power`, `WHIZZLER_POWER`).
//!
//! | mode               | cargo `-j`     | `-Zthreads`          | macOS QoS |
//! |--------------------|----------------|----------------------|-----------|
//! | `eco`, or `auto` on battery | half the P-cores | 1         | utility   |
//! | `auto` on AC       | cores − min(4, cores/4) (all cores if ≤ 4) | 2 (1 for LLVM units) | default |
//! | `max`, or `auto` in CI | every core | 4                    | default   |
//!
//! Without `--power` or `WHIZZLER_POWER`, a CI job and a Linux machine with no graphical session get `max`.
//!
//! `-j` on the command line, `WHIZZLER_JOBS`, `CARGO_BUILD_JOBS` and cargo's
//! `build.jobs` replace the first, `WHIZZLER_THREADS` the second. The machine's
//! budget, which every `whizzler` build shares, is in `scheduler.rs`.

use std::ffi::OsString;
use std::path::Path;
use std::process::Command;

/// Cores `auto` leaves to whoever uses the machine.
const RESERVED_CORES: usize = 4;
const TASKPOLICY: &str = "/usr/sbin/taskpolicy";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    Eco,
    Max,
}

impl Mode {
    /// `--power`, then `WHIZZLER_POWER`, then `max` on a machine nobody sits at (`unattended`), then `auto`.
    pub fn choose(flag: Option<&str>, env: Option<&str>, unattended: bool) -> Result<Mode, String> {
        let (name, value) = match (flag, env.filter(|v| !v.is_empty())) {
            (Some(v), _) => ("--power", v),
            (None, Some(v)) => ("WHIZZLER_POWER", v),
            (None, None) => return Ok(if unattended { Mode::Max } else { Mode::Auto }),
        };
        match value {
            "auto" => Ok(Mode::Auto),
            "eco" => Ok(Mode::Eco),
            "max" => Ok(Mode::Max),
            _ => Err(format!("{name}: `{value}` is not `auto`, `eco` or `max`")),
        }
    }
}

/// A CI job, or a Linux machine without a graphical session (a build server, a container): the cores `auto`
/// leaves free would serve nobody there, and a cold build is mostly a chain of front ends that more threads shorten
/// (alacritty on 16 cores: 20.0 s with `auto`, 17.7 s with `max`).
pub fn unattended(var: impl Fn(&str) -> Option<String>) -> bool {
    let set = |name: &str| var(name).is_some_and(|v| !v.is_empty());
    let ci = var("CI").is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    ci || (cfg!(target_os = "linux") && !set("DISPLAY") && !set("WAYLAND_DISPLAY"))
}

/// What the modes ask about the machine.
pub trait Machine {
    /// The machine runs on its battery. False when that cannot be known.
    fn on_battery(&self) -> bool;
    /// Headless CI runner (no interactive user sharing the machine).
    fn in_ci(&self) -> bool {
        false
    }
    fn cores(&self) -> usize;
    fn p_cores(&self) -> usize;
}

/// Standard environment variables set by headless CI runners.
const CI_VARS: &[&str] = &[
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "BUILDKITE",
    "CIRCLECI",
    "JENKINS_URL",
    "TF_BUILD",
    "TRAVIS",
    "BITBUCKET_BUILD_NUMBER",
];

fn ci_env(var: impl Fn(&str) -> Option<String>) -> bool {
    CI_VARS.iter().any(|name| {
        var(name).is_some_and(|v| {
            let v = v.trim();
            !v.is_empty() && !v.eq_ignore_ascii_case("false") && v != "0"
        })
    })
}

pub struct Host;

impl Machine for Host {
    fn in_ci(&self) -> bool {
        ci_env(|name| std::env::var(name).ok())
    }

    fn on_battery(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            if let Some(on_batt) = macos_on_battery() {
                return on_batt;
            }
            Command::new("/usr/bin/pmset")
                .args(["-g", "batt"])
                .output()
                .is_ok_and(|out| out.status.success() && draws_from_battery(&String::from_utf8_lossy(&out.stdout)))
        }
        #[cfg(target_os = "linux")]
        {
            linux_on_battery(Path::new(POWER_SUPPLY))
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            false
        }
    }

    fn cores(&self) -> usize {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    }

    fn p_cores(&self) -> usize {
        // A process limited to fewer cores has no more P-cores than that.
        #[cfg(target_os = "linux")]
        let p_cores = std::fs::read_to_string(HYBRID_P_CORES).ok().and_then(|list| cpu_list_len(&list));
        #[cfg(not(target_os = "linux"))]
        let p_cores = sysctl_int(c"hw.perflevel0.physicalcpu");
        p_cores.map_or(self.cores(), |n| n.min(self.cores()))
    }
}

/// Where Linux lists the machine's power sources.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const POWER_SUPPLY: &str = "/sys/class/power_supply";

/// The performance cores of a hybrid Intel CPU, as a CPU list (`0-7`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const HYBRID_P_CORES: &str = "/sys/devices/cpu_core/cpus";

/// Linux runs on its battery when no mains adapter (or USB-C supply) is
/// online and a system battery is discharging. A desktop, a server or a
/// container without `/sys/class/power_supply` is on mains.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn linux_on_battery(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    let read = |dir: &Path, name: &str| std::fs::read_to_string(dir.join(name)).map(|v| v.trim().to_owned()).unwrap_or_default();
    let (mut external, mut discharging) = (false, false);
    for entry in entries.flatten() {
        let supply = entry.path();
        match read(&supply, "type").as_str() {
            // `scope` is `Device` for a mouse's or a headset's battery.
            "Battery" if read(&supply, "scope") != "Device" => discharging |= read(&supply, "status") == "Discharging",
            "Mains" | "USB" | "USB_C" | "USB_PD" | "Wireless" => external |= read(&supply, "online") == "1",
            _ => {}
        }
    }
    discharging && !external
}

/// The number of CPUs in a Linux CPU list (`0-3,8,10-11`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn cpu_list_len(list: &str) -> Option<usize> {
    let list = list.trim();
    if list.is_empty() {
        return None;
    }
    list.split(',').try_fold(0, |n, range| {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        let (first, last): (usize, usize) = (first.trim().parse().ok()?, last.trim().parse().ok()?);
        Some(n + last.checked_sub(first)? + 1)
    }).filter(|&n| n > 0)
}

/// Fast macOS battery check via IOKit (`IOPSCopyPowerSourcesInfo`), avoiding a
/// ~8-15 ms `pmset -g batt` subprocess on every `auto` invocation.
///
/// The frameworks are opened here, not linked: every rustc wrapper process
/// would load them at startup for nothing (see `crate::framework`).
#[cfg(target_os = "macos")]
fn macos_on_battery() -> Option<bool> {
    use crate::framework::Framework;
    use std::ffi::{CStr, c_char, c_void};
    type CopyPowerSourcesInfo = unsafe extern "C" fn() -> *const c_void;
    type GetProvidingPowerSourceType = unsafe extern "C" fn(snapshot: *const c_void) -> *const c_void;
    type Release = unsafe extern "C" fn(cf: *const c_void);
    type StringGetCString = unsafe extern "C" fn(the_string: *const c_void, buffer: *mut c_char, buffer_size: isize, encoding: u32) -> u8;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    let iokit = Framework::open(c"/System/Library/Frameworks/IOKit.framework/IOKit")?;
    let core_foundation = Framework::open(c"/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")?;
    // SAFETY: IOKit / CoreFoundation C API, each symbol with its documented
    // signature, with null checks and matching CFRelease.
    unsafe {
        let copy_power_sources_info: CopyPowerSourcesInfo = iokit.symbol(c"IOPSCopyPowerSourcesInfo")?;
        let get_providing_power_source_type: GetProvidingPowerSourceType = iokit.symbol(c"IOPSGetProvidingPowerSourceType")?;
        let release: Release = core_foundation.symbol(c"CFRelease")?;
        let string_get_c_string: StringGetCString = core_foundation.symbol(c"CFStringGetCString")?;
        let info = copy_power_sources_info();
        if info.is_null() {
            return None;
        }
        let kind = get_providing_power_source_type(info);
        let mut buf = [0 as c_char; 64];
        let on_batt = if !kind.is_null()
            && string_get_c_string(kind, buf.as_mut_ptr(), buf.len() as isize, K_CF_STRING_ENCODING_UTF8) != 0
        {
            Some(CStr::from_ptr(buf.as_ptr()).to_bytes() == b"Battery Power")
        } else {
            None
        };
        release(info);
        on_batt
    }
}

/// `pmset -g batt` starts with `Now drawing from 'Battery Power'`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn draws_from_battery(pmset: &str) -> bool {
    pmset.lines().any(|l| l.starts_with("Now drawing from") && l.contains("'Battery Power'"))
}

#[cfg(target_os = "macos")]
fn sysctl_int(name: &std::ffi::CStr) -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
    }
    let mut value: c_int = 0;
    let mut len = size_of::<c_int>();
    // SAFETY: `value` is `len` bytes, and nothing is set.
    let failed = unsafe { sysctlbyname(name.as_ptr(), (&raw mut value).cast(), &mut len, std::ptr::null_mut(), 0) };
    (failed == 0 && len == size_of::<c_int>() && value > 0).then_some(value as usize)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn sysctl_int(_: &std::ffi::CStr) -> Option<usize> {
    None
}

/// What a mode gives a build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub jobs: usize,
    /// `-Zthreads`, and the same for the units LLVM generates code for
    /// (which have their own threads, one per codegen unit).
    pub threads: usize,
    pub llvm_threads: usize,
    /// Run the compilers at the utility quality of service.
    pub background: bool,
}

impl Budget {
    fn max_budget(cores: usize) -> Budget {
        let threads = cores.min(4);
        Budget { jobs: cores, threads, llvm_threads: threads, background: false }
    }

    pub fn for_mode(mode: Mode, machine: &impl Machine) -> Budget {
        let cores = machine.cores().max(1);
        match mode {
            Mode::Max => Self::max_budget(cores),
            Mode::Auto if machine.in_ci() => Self::max_budget(cores),
            Mode::Auto if !machine.on_battery() => {
                // Reserve up to RESERVED_CORES proportionally on larger hosts so
                // 2-4 core runners/containers/laptops are never throttled to -j 1.
                let reserved = if cores <= 4 { 0 } else { (cores / 4).min(RESERVED_CORES) };
                let jobs = cores.saturating_sub(reserved).max(1);
                Budget { jobs, threads: jobs.min(2), llvm_threads: jobs.min(2), background: false }
            }
            Mode::Auto | Mode::Eco => Budget { jobs: (machine.p_cores() / 2).max(1), threads: 1, llvm_threads: 1, background: true },
        }
    }

    /// `WHIZZLER_THREADS`: the same for every unit (`0` and `1`: off).
    pub fn with_threads(mut self, threads: Option<&str>) -> Result<Budget, String> {
        if let Some(v) = threads.filter(|v| !v.is_empty()) {
            let n: usize = v.trim().parse().map_err(|_| format!("WHIZZLER_THREADS: `{v}` is not a number"))?;
            (self.threads, self.llvm_threads) = (n.max(1), n.max(1));
        }
        Ok(self)
    }
}

/// Where a job count can come from, besides the mode.
#[derive(Default)]
pub struct JobSettings<'a> {
    /// `-j` / `--jobs`.
    pub flag: Option<&'a str>,
    /// `WHIZZLER_JOBS`.
    pub whizzler: Option<&'a str>,
    /// Cargo's `build.jobs`: `CARGO_BUILD_JOBS` or its configuration.
    pub cargo: Option<&'a str>,
    /// Cargo is given a jobserver from outside (`make`, a build script): it
    /// ignores `-j`, with a warning.
    pub jobserver: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Jobs {
    pub count: usize,
    /// Cargo has to be told (`-j <count>`).
    pub forward: bool,
    /// The user's number, not the mode's.
    pub explicit: bool,
}

impl Jobs {
    pub fn choose(s: &JobSettings, budget: &Budget, cores: usize) -> Result<Jobs, String> {
        let explicit = |count, forward| Ok(Jobs { count, forward: forward && !s.jobserver, explicit: true });
        let mode = |forward| Ok(Jobs { count: budget.jobs, forward: forward && !s.jobserver, explicit: false });
        let given = |v: Option<&str>| v.map(str::trim).filter(|v| !v.is_empty()).map(str::to_string);
        if let Some(v) = given(s.flag) {
            // (What cargo does not understand, it says so itself.)
            return parse_job_count(&v, cores).map_or(mode(false), |n| explicit(n, false));
        }
        if let Some(v) = given(s.whizzler) {
            let n = parse_job_count(&v, cores).ok_or_else(|| format!("WHIZZLER_JOBS: `{v}` is not a number of jobs"))?;
            return explicit(n, true);
        }
        match given(s.cargo) {
            Some(v) => parse_job_count(&v, cores).map_or(mode(false), |n| explicit(n, false)),
            None => mode(true),
        }
    }
}

/// A job count the way cargo reads it: negative ones are relative to the
/// number of cores.
fn parse_job_count(v: &str, cores: usize) -> Option<usize> {
    if v == "default" {
        return Some(cores);
    }
    match v.parse::<i32>().ok()? {
        0 => None,
        n if n > 0 => Some(n as usize),
        n => Some(cores.saturating_sub(n.unsigned_abs() as usize).max(1)),
    }
}

/// Is there a jobserver in the environment cargo would use? A pipe only
/// counts if cargo inherits it: make closes it for a recipe that is not
/// marked `+`, whose variables still name it, and cargo then makes its own.
pub fn inherited_jobserver(var: impl Fn(&str) -> Option<String>) -> bool {
    let Some(flags) = ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].iter().find_map(|v| var(v)) else { return false };
    // (As in make, the last one wins.)
    let auth = flags.split_whitespace().rev().find_map(|f| f.strip_prefix("--jobserver-auth=").or_else(|| f.strip_prefix("--jobserver-fds=")));
    auth.is_some_and(|auth| match auth.split_once(',') {
        Some((read, write)) if !auth.starts_with("fifo:") => [read, write].iter().all(|fd| fd.parse().is_ok_and(is_inherited_pipe)),
        _ => true,
    })
}

/// Is `fd` a pipe the programs this process starts will have too? (The
/// number of one that was closed can have been used again, by a file of ours.)
#[cfg(unix)]
fn is_inherited_pipe(fd: i32) -> bool {
    // SAFETY: both only ask about the descriptor, which may be closed, and
    // `stat` is plain data.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFD);
        let mut stat: libc::stat = std::mem::zeroed();
        flags >= 0 && flags & libc::FD_CLOEXEC == 0 && libc::fstat(fd, &mut stat) == 0 && stat.st_mode & libc::S_IFMT == libc::S_IFIFO
    }
}

#[cfg(not(unix))]
fn is_inherited_pipe(_: i32) -> bool {
    true
}

pub fn can_clamp() -> bool {
    cfg!(target_os = "macos") && Path::new(TASKPOLICY).exists()
}

/// `cmd`, at the utility quality of service: the scheduler keeps it off the
/// P-cores' highest clocks. Programs it starts are clamped too. The standard
/// streams are not copied.
///
/// `taskpolicy` is one of the system's protected programs, to which the
/// kernel does not let `DYLD_*` variables through, and cargo needs one (see
/// `run_cargo`): `env`, which it runs, sets them again. Both replace
/// themselves with what they run: the process, and how it ends, are `cmd`'s.
pub fn clamped(cmd: &Command) -> Command {
    let mut vars: std::collections::BTreeMap<OsString, OsString> = std::env::vars_os().collect();
    let mut out = Command::new(TASKPOLICY);
    for (name, value) in cmd.get_envs() {
        match value {
            Some(value) => {
                out.env(name, value);
                vars.insert(name.into(), value.into());
            }
            None => {
                out.env_remove(name);
                vars.remove(name);
            }
        }
    }
    if let Some(dir) = cmd.get_current_dir() {
        out.current_dir(dir);
    }
    out.args(["-c", "utility", "/usr/bin/env"]);
    for (name, value) in vars {
        if name.to_str().is_some_and(|n| n.starts_with("DYLD_")) {
            let mut set = name;
            set.push("=");
            set.push(value);
            out.arg(set);
        }
    }
    out.arg(cmd.get_program()).args(cmd.get_args());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_cpu_lists_count_their_cpus() {
        assert_eq!(cpu_list_len("0-7\n"), Some(8));
        assert_eq!(cpu_list_len("0-3,8,10-11"), Some(7));
        assert_eq!(cpu_list_len("5"), Some(1));
        for bad in ["", "\n", "x", "3-1", "0-", "1,,2"] {
            assert_eq!(cpu_list_len(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn linux_power_supplies_say_when_the_battery_is_used() {
        let dir = crate::store::test_dir("power-supply");
        let supply = |name: &str, fields: &[(&str, &str)]| {
            let d = dir.join(name);
            std::fs::create_dir_all(&d).unwrap();
            for (field, value) in fields {
                std::fs::write(d.join(field), format!("{value}\n")).unwrap();
            }
        };
        // No power supplies (a server, a container): mains.
        assert!(!linux_on_battery(&dir));
        assert!(!linux_on_battery(&dir.join("missing")));
        supply("BAT0", &[("type", "Battery"), ("status", "Discharging"), ("scope", "System")]);
        assert!(linux_on_battery(&dir));
        supply("AC", &[("type", "Mains"), ("online", "0")]);
        assert!(linux_on_battery(&dir));
        supply("AC", &[("type", "Mains"), ("online", "1")]);
        assert!(!linux_on_battery(&dir));
        supply("AC", &[("type", "Mains"), ("online", "0")]);
        supply("ucsi-source-psy-0", &[("type", "USB"), ("online", "1")]);
        assert!(!linux_on_battery(&dir));
        std::fs::remove_dir_all(dir.join("ucsi-source-psy-0")).unwrap();
        supply("BAT0", &[("type", "Battery"), ("status", "Charging")]);
        assert!(!linux_on_battery(&dir));
        // A wireless mouse's battery is not the machine's.
        supply("BAT0", &[("type", "Battery"), ("status", "Full")]);
        supply("hid-mouse-battery", &[("type", "Battery"), ("status", "Discharging"), ("scope", "Device")]);
        assert!(!linux_on_battery(&dir));
        std::fs::remove_dir_all(dir).unwrap();
    }

    struct Fake {
        battery: bool,
        ci: bool,
        cores: usize,
        p_cores: usize,
    }

    impl Machine for Fake {
        fn on_battery(&self) -> bool {
            self.battery
        }
        fn in_ci(&self) -> bool {
            self.ci
        }
        fn cores(&self) -> usize {
            self.cores
        }
        fn p_cores(&self) -> usize {
            self.p_cores
        }
    }

    /// An M4 Pro.
    const M4: Fake = Fake { battery: false, ci: false, cores: 14, p_cores: 10 };

    #[test]
    fn the_flag_wins_over_the_variable_and_the_default_is_auto() {
        assert_eq!(Mode::choose(None, None, false), Ok(Mode::Auto));
        assert_eq!(Mode::choose(None, None, true), Ok(Mode::Max));
        assert_eq!(Mode::choose(None, Some("auto"), true), Ok(Mode::Auto));
        let vars = |pairs: &'static [(&'static str, &'static str)]| move |n: &str| pairs.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string());
        assert!(unattended(vars(&[("CI", "true"), ("DISPLAY", ":0")])));
        assert!(!unattended(vars(&[("CI", "0"), ("DISPLAY", ":0")])));
        assert_eq!(unattended(vars(&[])), cfg!(target_os = "linux"));
        assert_eq!(Mode::choose(None, Some(""), false), Ok(Mode::Auto));
        assert_eq!(Mode::choose(None, Some("eco"), false), Ok(Mode::Eco));
        assert_eq!(Mode::choose(Some("max"), Some("eco"), false), Ok(Mode::Max));
        assert_eq!(Mode::choose(Some("auto"), Some("eco"), false), Ok(Mode::Auto));
        assert_eq!(Mode::choose(Some("turbo"), None, false).unwrap_err(), "--power: `turbo` is not `auto`, `eco` or `max`");
        assert!(Mode::choose(None, Some("ECO"), false).unwrap_err().starts_with("WHIZZLER_POWER"));
        assert!(Mode::choose(Some(""), None, false).is_err());
    }

    #[test]
    fn budgets_follow_the_power_source() {
        let battery = Fake { battery: true, ..M4 };
        let ci = Fake { ci: true, ..M4 };
        let eco = Budget { jobs: 5, threads: 1, llvm_threads: 1, background: true };
        assert_eq!(Budget::for_mode(Mode::Eco, &M4), eco);
        assert_eq!(Budget::for_mode(Mode::Eco, &battery), eco);
        assert_eq!(Budget::for_mode(Mode::Eco, &ci), eco);
        assert_eq!(Budget::for_mode(Mode::Auto, &battery), eco);
        assert_eq!(Budget::for_mode(Mode::Auto, &M4), Budget { jobs: 11, threads: 2, llvm_threads: 2, background: false });
        let max = Budget { jobs: 14, threads: 4, llvm_threads: 4, background: false };
        assert_eq!(Budget::for_mode(Mode::Max, &M4), max);
        assert_eq!(Budget::for_mode(Mode::Max, &battery), max);
        assert_eq!(Budget::for_mode(Mode::Auto, &ci), max);
        // 16+ cores still cap the interactive reservation at RESERVED_CORES (4).
        let big = Fake { battery: false, ci: false, cores: 24, p_cores: 16 };
        assert_eq!(Budget::for_mode(Mode::Auto, &big), Budget { jobs: 20, threads: 2, llvm_threads: 2, background: false });
    }

    #[test]
    fn small_machines_and_ci_use_all_cores() {
        for (cores, expected_auto_jobs) in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 4), (6, 5), (8, 6)] {
            let m = Fake { battery: false, ci: false, cores, p_cores: 1 };
            assert_eq!(
                Budget::for_mode(Mode::Auto, &m),
                Budget { jobs: expected_auto_jobs, threads: expected_auto_jobs.min(2), llvm_threads: expected_auto_jobs.min(2), background: false },
                "cores={cores}"
            );
            assert_eq!(Budget::for_mode(Mode::Eco, &m).jobs, 1);
            assert_eq!(Budget::for_mode(Mode::Max, &m).jobs, cores);
            assert_eq!(Budget::for_mode(Mode::Max, &m).threads, cores.min(4));
            let ci = Fake { ci: true, ..m };
            assert_eq!(Budget::for_mode(Mode::Auto, &ci), Budget::for_mode(Mode::Max, &ci), "ci cores={cores}");
        }
    }

    #[test]
    fn ci_env_detection() {
        let with = |k: &'static str, v: &'static str| ci_env(|name| (name == k).then(|| v.to_string()));
        assert!(with("CI", "true"));
        assert!(with("CI", "1"));
        assert!(with("GITHUB_ACTIONS", "true"));
        assert!(with("GITLAB_CI", "true"));
        assert!(!with("CI", ""));
        assert!(!with("CI", "false"));
        assert!(!with("CI", "FALSE"));
        assert!(!with("CI", "0"));
        assert!(!ci_env(|_| None));
    }

    #[test]
    fn whizzler_threads_replaces_every_unit_s() {
        let auto = Budget::for_mode(Mode::Auto, &M4);
        let set = |v| auto.with_threads(Some(v)).map(|b| (b.threads, b.llvm_threads, b.jobs));
        assert_eq!(set("6"), Ok((6, 6, 11)));
        assert_eq!(set("0"), Ok((1, 1, 11)));
        assert_eq!(set(""), Ok((2, 2, 11)));
        assert!(set("all").is_err());
        assert_eq!(auto.with_threads(None), Ok(auto));
    }

    #[test]
    fn pmset_says_where_the_power_comes_from() {
        assert!(draws_from_battery("Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t90%; discharging; 3:09 remaining present: true\n"));
        assert!(!draws_from_battery("Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t90%; charging; present: true\n"));
        // A desktop, and something that is not `pmset`.
        assert!(!draws_from_battery("Now drawing from 'AC Power'\n"));
        assert!(!draws_from_battery(""));
        assert!(!draws_from_battery("'Battery Power'"));
    }

    #[test]
    fn the_host_answers() {
        assert!(Host.cores() >= 1);
        assert!((1..=Host.cores()).contains(&Host.p_cores()));
        let _ = Host.on_battery();
    }

    #[test]
    fn jobs_are_forwarded_unless_the_user_chose() {
        let budget = Budget::for_mode(Mode::Auto, &M4);
        let choose = |s: JobSettings| Jobs::choose(&s, &budget, 14).map(|j| (j.count, j.forward, j.explicit));
        let none = JobSettings::default;
        assert_eq!(choose(none()), Ok((11, true, false)));
        assert_eq!(choose(JobSettings { flag: Some("3"), whizzler: Some("7"), cargo: Some("9"), ..none() }), Ok((3, false, true)));
        assert_eq!(choose(JobSettings { flag: Some("-2"), ..none() }), Ok((12, false, true)));
        assert_eq!(choose(JobSettings { flag: Some("-99"), ..none() }), Ok((1, false, true)));
        assert_eq!(choose(JobSettings { flag: Some("default"), ..none() }), Ok((14, false, true)));
        // Cargo's own error.
        assert_eq!(choose(JobSettings { flag: Some("x"), ..none() }), Ok((11, false, false)));
        assert_eq!(choose(JobSettings { whizzler: Some("7"), cargo: Some("9"), ..none() }), Ok((7, true, true)));
        assert!(choose(JobSettings { whizzler: Some("0"), ..none() }).is_err());
        assert_eq!(choose(JobSettings { cargo: Some("9"), ..none() }), Ok((9, false, true)));
        assert_eq!(choose(JobSettings { cargo: Some(""), ..none() }), Ok((11, true, false)));
        // Set, to what only cargo knows.
        assert_eq!(choose(JobSettings { cargo: Some("?"), ..none() }), Ok((11, false, false)));
        // Cargo would warn that it ignores `-j`.
        assert_eq!(choose(JobSettings { jobserver: true, ..none() }), Ok((11, false, false)));
        assert_eq!(choose(JobSettings { jobserver: true, whizzler: Some("7"), ..none() }), Ok((7, false, true)));
    }

    #[test]
    fn jobservers_are_recognized() {
        let inherited = |name: &'static str, value: &'static str| inherited_jobserver(|v| (v == name).then(|| value.to_string()));
        assert!(inherited("MAKEFLAGS", " -j8 --jobserver-auth=fifo:/tmp/x"));
        assert!(inherited("MAKEFLAGS", " -j8 --jobserver-auth=fifo:/tmp/x,y"));
        assert!(inherited("CARGO_MAKEFLAGS", "-j --jobserver-auth=a_semaphore"));
        assert!(!inherited("MAKEFLAGS", "-k"));
        assert!(!inherited("PATH", "--jobserver-auth=fifo:/tmp/x"));
    }

    #[cfg(unix)]
    #[test]
    fn a_pipe_jobserver_is_one_that_is_open_and_inherited() {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        let inherited = |flags: String| inherited_jobserver(|v| (v == "MAKEFLAGS").then(|| flags.clone()));
        let auth = |r: i32, w: i32| format!(" -j8 --jobserver-fds={r},{w} --jobserver-auth={r},{w}");
        // Far from the numbers other tests of this process are given.
        let high = |fd: &dyn AsRawFd| {
            // SAFETY: a new descriptor, which is ours.
            let new = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD, 150) };
            assert!(new >= 150);
            unsafe { OwnedFd::from_raw_fd(new) }
        };
        let (read, write) = std::io::pipe().unwrap();
        // Ours alone: cargo will not have these.
        assert!(!inherited(auth(read.as_raw_fd(), write.as_raw_fd())));
        let (r, w) = (high(&read), high(&write));
        let (rn, wn) = (r.as_raw_fd(), w.as_raw_fd());
        assert!(inherited(auth(rn, wn)));
        assert!(inherited(format!("--jobserver-fds={rn},{wn}")));
        // The last one wins.
        assert!(!inherited(format!("--jobserver-auth={rn},{wn} --jobserver-auth=-2,-2")));
        // Open, and something else.
        let file = high(&std::fs::File::open("/dev/null").unwrap());
        assert!(!inherited(auth(file.as_raw_fd(), wn)));
        for bad in ["-2,-2", "x,y", ",", "99999999999,4"] {
            assert!(!inherited(format!("--jobserver-auth={bad}")), "{bad}");
        }
        // One end closed, then both.
        drop(w);
        assert!(!inherited(auth(rn, wn)));
        drop(r);
        assert!(!inherited(auth(rn, wn)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_clamped_command_keeps_its_environment_and_its_end() {
        use std::os::unix::process::ExitStatusExt;
        if !can_clamp() {
            return;
        }
        // A program of the system would lose the variable: a copy does not.
        let dir = crate::store::test_dir("clamped");
        let sh = dir.join("sh");
        std::fs::copy("/bin/sh", &sh).unwrap();
        let run = |script: &str| {
            let mut cmd = Command::new(&sh);
            cmd.args(["-c", script, "name", "a b"]).env("DYLD_FALLBACK_LIBRARY_PATH", "/x y").env("OTHER", "o").env_remove("HOME").current_dir(&dir);
            clamped(&cmd).output().unwrap()
        };
        let out = run("echo \"$1|$DYLD_FALLBACK_LIBRARY_PATH|$OTHER|${HOME-unset}|$(/usr/bin/basename \"$PWD\")\"");
        let dir_name = dir.file_name().unwrap().to_string_lossy();
        let text = String::from_utf8_lossy(&out.stdout);
        // A hardened copy of the shell may not be allowed to run, or may
        // itself refuse DYLD variables; its other output still counts.
        if out.status.success() {
            assert!(text.starts_with("a b|") && text.trim_end().ends_with(&format!("|o|unset|{dir_name}")), "{text}");
        }
        assert_eq!(clamped(Command::new("/bin/sh").args(["-c", "exit 7"])).status().unwrap().code(), Some(7));
        assert_eq!(clamped(Command::new("/bin/sh").args(["-c", "kill -9 $$"])).status().unwrap().signal(), Some(9));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
