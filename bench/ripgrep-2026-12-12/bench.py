#!/usr/bin/env python3
"""cargo vs whizzler on ripgrep 16.0.0: cold builds, no-op, one-line edits, rm -rf target.

Both tools use nightly-2026-11-13, so only the backend and whizzler's caching layers
differ. kache (set in ~/.cargo/config.toml) is switched off for both. Every whizzler
round gets a fresh WHIZZLER_HOME (own daemon, store, caches) cloned from a template
holding only the binaries, the backend and toolchain probe caches.

Hardening after the 2026-12-11 run:
- build output goes to files, never pipes, so nothing that inherits a pipe can stretch a timing;
- every timed build first waits until no other build (another session's cargo/whizzler) runs;
- load and swap are logged with each build;
- after each round the round's whizzlerd workers must be gone (else they are killed and it is logged).
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

B = Path(__file__).resolve().parent
SRC = B / "src"
N = Path.home() / ".rustup/toolchains/nightly-2026-11-13-aarch64-apple-darwin"
TEMPLATE = B / "wz-template"
HOMES = B / "wz-homes"
LOGS = B / "logs"
RESULTS = B / "results.jsonl"
REPS = int(os.environ.get("REPS", "3"))
QUIET_LOAD = float(os.environ.get("QUIET_LOAD", "6"))


def env_for(tool, home=None):
    e = {k: v for k, v in os.environ.items()
         if not k.startswith("WHIZZLER_") and k not in
         ("RUSTC_WRAPPER", "RUSTC", "RUSTC_WORKSPACE_WRAPPER", "RUSTUP_TOOLCHAIN",
          "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER", "CARGO_INCREMENTAL")}
    e["PATH"] = f"{N}/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    e["CARGO_BUILD_RUSTC_WRAPPER"] = ""   # ~/.cargo/config.toml sets kache
    e["HOST_CC"], e["HOST_CXX"] = "cc", "c++"
    if tool == "whizzler":
        e["WHIZZLER_HOME"] = str(home)
    return e


def cmd_for(tool, profile, home=None):
    exe = str(home / "bin/whizzler") if tool == "whizzler" else str(N / "bin/cargo")
    c = [exe, "build", "--locked"]
    if profile == "release":
        c.append("--release")
    return c


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def swap_used_mb():
    m = re.search(r"used = ([\d.]+)M", sh("sysctl vm.swapusage"))
    return float(m.group(1)) if m else -1


def foreign_builds():
    """Build processes that are not ours (another session's install, tests...)."""
    out = sh("ps -Ao pid,command")
    mine = str(B)
    hits = []
    for line in out.splitlines()[1:]:
        cmd = line.strip().split(None, 1)[-1]
        if mine in cmd:
            continue
        if re.search(r"(/cargo|/whizzler) (build|test|check|run|install|clippy)\b|/rustc --crate-name", cmd):
            hits.append(cmd[:120])
    return hits


def wait_for_quiet_machine(gate_load):
    """No other session's build may run. Before full builds also let the 1-min load
    (which still carries our own previous build) settle below QUIET_LOAD, for at most 120 s."""
    t = time.time()
    while foreign_builds():
        if time.time() - t > 3600:
            raise SystemExit("another build kept running for an hour")
        time.sleep(5)
    t2 = time.time()
    while gate_load and os.getloadavg()[0] >= QUIET_LOAD and time.time() - t2 < float(os.environ.get("SETTLE_CAP", "120")):
        time.sleep(2)
    return round(time.time() - t, 1)


def log(rec):
    rec["at"] = time.strftime("%H:%M:%S")
    print(json.dumps(rec), flush=True)
    with RESULTS.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def our_daemons(home):
    return [l for l in sh("ps -Ao pid,command").splitlines() if "whizzlerd" in l and str(home) in l]


def stop_daemons(home):
    subprocess.run([str(home / "bin/whizzler"), "daemon", "stop"], env=env_for("whizzler", home),
                   cwd=SRC, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    left = our_daemons(home)
    if left:
        for l in left:
            subprocess.run(["kill", l.split()[0]])
    return len(left)


def wait_replay_recorders():
    for _ in range(600):
        if not sh("pgrep -f __record-replay").strip():
            break
        time.sleep(0.5)
    time.sleep(1)


def build(tool, profile, home, label, gate_load=False):
    waited = wait_for_quiet_machine(gate_load)
    load, swap = os.getloadavg()[0], swap_used_mb()
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / f"{label}.log", "w") as lf:
        t = time.perf_counter()
        p = subprocess.run(cmd_for(tool, profile, home), env=env_for(tool, home), cwd=SRC,
                           stdout=lf, stderr=lf)
        dt = time.perf_counter() - t
    if p.returncode != 0:
        print((LOGS / f"{label}.log").read_text()[-4000:], file=sys.stderr)
        raise SystemExit(f"{label} failed ({p.returncode})")
    return dt, {"load1": round(load, 1), "swap_mb": round(swap), "waited_s": waited}


def fresh_home(tag):
    h = HOMES / tag
    if h.exists():
        shutil.rmtree(h)
    HOMES.mkdir(exist_ok=True)
    subprocess.run(["cp", "-Rc", str(TEMPLATE), str(h)], check=True)
    return h


def git_clean():
    subprocess.run(["git", "checkout", "-q", "--", "."], cwd=SRC, check=True)


def rg_bin(profile):
    return SRC / "target" / ("release" if profile == "release" else "debug") / "rg"


# A in the rg binary crate (crates/core); B deep in the graph (globset <- ignore <- core).
# Each shows in rg's output, so a build that "finished" without the change is caught.
EDITS = {
    "core": ("crates/core/main.rs", "{searches} files searched",
             lambda rg, m: m in subprocess.run([str(rg), "--stats", "fn", "Cargo.toml"],
                                               cwd=SRC, capture_output=True, text=True).stdout),
    "globset": ("crates/globset/src/lib.rs", "unclosed character class; missing ']'",
                lambda rg, m: m in subprocess.run([str(rg), "-g", "[ab", "fn", "."],
                                                  cwd=SRC, capture_output=True, text=True).stderr),
}


def apply_edit(name, marker):
    path, orig, _ = EDITS[name]
    f = SRC / path
    text, n = re.subn(re.escape(orig) + r"( EDIT\d+)?", (orig + " " + marker).replace("\\", "\\\\"), f.read_text(), count=1)
    assert n == 1, name
    f.write_text(text)


def scenario(tool, profile, rep):
    tag = f"{tool}-{profile}-{rep}"
    git_clean()
    shutil.rmtree(SRC / "target", ignore_errors=True)
    home = fresh_home(tag) if tool == "whizzler" else None
    base = {"tool": tool, "profile": profile, "rep": rep}

    dt, m = build(tool, profile, home, f"{tag}-cold", gate_load=True)
    log({**base, "kind": "cold", "secs": round(dt, 2), **m})
    if rep == 0:
        (B / "bins").mkdir(exist_ok=True)
        shutil.copy2(rg_bin(profile), B / "bins" / f"rg-{tool}-{profile}")
    wait_replay_recorders()

    dt, m = build(tool, profile, home, f"{tag}-noop")
    log({**base, "kind": "noop", "secs": round(dt, 2), **m})

    for i in range(1, 4):
        for name in ("core", "globset"):
            marker = f"EDIT{rep}{i}"
            apply_edit(name, marker)
            dt, m = build(tool, profile, home, f"{tag}-edit-{name}-{i}")
            ok = EDITS[name][2](rg_bin(profile), marker)
            log({**base, "kind": f"edit-{name}", "secs": round(dt, 2), "edit_visible": ok, **m})
    wait_replay_recorders()

    git_clean()
    shutil.rmtree(SRC / "target", ignore_errors=True)
    dt, m = build(tool, profile, home, f"{tag}-rmtarget", gate_load=True)
    r = subprocess.run([str(rg_bin(profile)), "-c", "fn main", "crates"], cwd=SRC, capture_output=True, text=True)
    log({**base, "kind": "rm-target", "secs": round(dt, 2), "rg_runs": r.returncode == 0 and len(r.stdout.splitlines()) > 0, **m})
    wait_replay_recorders()
    if home is not None:
        leftover = stop_daemons(home)
        log({**base, "kind": "daemons-left-after-stop", "count": leftover})
        shutil.rmtree(home, ignore_errors=True)


def make_template():
    if TEMPLATE.exists():
        shutil.rmtree(TEMPLATE)
    TEMPLATE.mkdir()
    real = Path.home() / ".whizzler"
    subprocess.run(["cp", "-Rc", str(real / "bin"), str(real / "backend"), str(TEMPLATE)], check=True)
    hello = B / "hello"
    shutil.rmtree(hello, ignore_errors=True)
    subprocess.run([str(N / "bin/cargo"), "new", "-q", "--vcs", "none", str(hello)], env=env_for("cargo"), check=True)
    for prof in ("debug", "release"):
        c = [str(TEMPLATE / "bin/whizzler"), "build"] + (["--release"] if prof == "release" else [])
        subprocess.run(c, env=env_for("whizzler", TEMPLATE), cwd=hello, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([str(TEMPLATE / "bin/whizzler"), "daemon", "stop"], env=env_for("whizzler", TEMPLATE), cwd=hello)
    wait_replay_recorders()
    for d in TEMPLATE.iterdir():
        if d.name not in ("bin", "backend", "cache"):
            shutil.rmtree(d) if d.is_dir() else d.unlink()
    shutil.rmtree(hello)
    print("template:", sorted(p.name for p in TEMPLATE.iterdir()), "left daemons:", len(our_daemons(TEMPLATE)))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "template":
        make_template()
    elif what == "run":
        profiles = sys.argv[2].split(",") if len(sys.argv) > 2 else ["dev", "release"]
        for profile in profiles:
            for rep in range(REPS):
                for tool in (("cargo", "whizzler") if rep % 2 == 0 else ("whizzler", "cargo")):
                    scenario(tool, profile, rep)
        git_clean()
