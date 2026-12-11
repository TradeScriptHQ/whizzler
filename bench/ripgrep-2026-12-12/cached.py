#!/usr/bin/env python3
"""Warm-cache builds: plain cargo (no kache) against whizzler using its own caches.

Plain cargo has no cache outside target/, so every row's cargo build starts from an
empty target/. whizzler gets a store that is already warm. Rows:

  rm-target, store only   rm -rf target, WHIZZLER_REPLAY=0: crates come from the store
  rm-target, replay       rm -rf target, replay on (the default): whole tree restored
  second checkout         a fresh `git clone` of the same commit at another path
  real ~/.whizzler        the same two rm-target rows with the user's own home
                          (store on the external disk: copies, not clones)
  ripgrep 15.1.0          another project whose store was warmed only by 16.0.0
                          (shared dependencies hit, the rest compiles)

Run in the work folder after bench.py (it reuses the template and helpers).
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("SETTLE_CAP", "5")
from bench import (B, SRC, N, LOGS, env_for, fresh_home, git_clean, rg_bin,
                   wait_for_quiet_machine, wait_replay_recorders, stop_daemons, swap_used_mb)

OUT = B / "cached.jsonl"
REPS = int(os.environ.get("REPS", "3"))
REAL = Path.home() / ".whizzler"
R15 = B / "src-15.1.0"
COS = B / "checkouts"


def wz(home, replay=True):
    e = env_for("cargo")                       # toolchain first on PATH, kache off
    if home is not None:
        e["WHIZZLER_HOME"] = str(home)
    if not replay:
        e["WHIZZLER_REPLAY"] = "0"
    exe = str((home or REAL) / "bin/whizzler")
    return exe, e


def run(label, exe, env, cwd, profile):
    waited = wait_for_quiet_machine(True)
    load, swap = os.getloadavg()[0], swap_used_mb()
    c = [exe, "build", "--locked"] + (["--release"] if profile == "release" else [])
    LOGS.mkdir(exist_ok=True)
    log_path = LOGS / f"cached-{label}.log"
    with open(log_path, "w") as lf:
        t = time.perf_counter()
        p = subprocess.run(c, env=env, cwd=cwd, stdout=lf, stderr=lf)
        dt = time.perf_counter() - t
    text = log_path.read_text()
    if p.returncode != 0:
        print(text[-3000:], file=sys.stderr)
        raise SystemExit(f"{label} failed")
    m = re.search(r"whizzler: (\d+) units from the store(?: \([^)]*\))?, (\d+) compiled", text)
    how = ("replay" if "replayed a build of this tree" in text else
           f"{m.group(1)} from store, {m.group(2)} compiled" if m else "")
    rg = cwd / "target" / ("release" if profile == "release" else "debug") / "rg"
    ok = subprocess.run([str(rg), "-c", "fn main", "crates"], cwd=cwd, capture_output=True, text=True)
    return dt, {"how": how, "rg_runs": ok.returncode == 0 and bool(ok.stdout.strip()),
                "load1": round(load, 1), "swap_mb": round(swap), "waited_s": waited}


def log(rec):
    rec["at"] = time.strftime("%H:%M:%S")
    print(json.dumps(rec), flush=True)
    with OUT.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def clean_target(cwd):
    shutil.rmtree(cwd / "target", ignore_errors=True)


def clone_to(dst, src=SRC):
    shutil.rmtree(dst, ignore_errors=True)
    subprocess.run(["git", "clone", "-q", "--local", str(src), str(dst)], check=True)


def main(profiles):
    if not R15.exists():
        subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "-q", "--depth", "1", "--branch", "15.1.0",
                        "https://github.com/BurntSushi/ripgrep.git", str(R15)], check=True)
        subprocess.run([str(N / "bin/cargo"), "fetch", "--locked", "-q"], cwd=R15, env=env_for("cargo"), check=True)
    for profile in profiles:
        # Warm-up, untimed: an isolated home and the real home each build 16.0.0 once on a clean tree.
        git_clean(); clean_target(SRC)
        warm = fresh_home(f"warm-{profile}")
        exe, e = wz(warm)
        run(f"{profile}-warmup-isolated", exe, e, SRC, profile)
        wait_replay_recorders()
        snap = B / "wz-homes" / f"warm-{profile}-snapshot"     # store warmed by 16.0.0 only
        shutil.rmtree(snap, ignore_errors=True)
        subprocess.run(["cp", "-Rc", str(warm), str(snap)], check=True)
        clean_target(SRC)
        exe, e = wz(None)
        dt, m = run(f"{profile}-warmup-real", exe, e, SRC, profile)
        log({"profile": profile, "kind": "warm-up, real ~/.whizzler (untimed)", "secs": round(dt, 2), **m})
        wait_replay_recorders()

        for rep in range(REPS):
            rows = [
                ("cargo, rm -rf target", lambda: (clean_target(SRC), (str(N / "bin/cargo"), env_for("cargo")), SRC)),
                ("whizzler, rm -rf target, store only", lambda: (clean_target(SRC), wz(warm, replay=False), SRC)),
                ("whizzler, rm -rf target, replay", lambda: (clean_target(SRC), wz(warm), SRC)),
                ("real ~/.whizzler, rm -rf target, store only", lambda: (clean_target(SRC), wz(None, replay=False), SRC)),
                ("real ~/.whizzler, rm -rf target, replay", lambda: (clean_target(SRC), wz(None), SRC)),
                ("cargo, second checkout", lambda: (clone_to(COS / f"{profile}-{rep}-cargo"),
                                                    (str(N / "bin/cargo"), env_for("cargo")), COS / f"{profile}-{rep}-cargo")),
                ("whizzler, second checkout", lambda: (clone_to(COS / f"{profile}-{rep}-wz"), wz(warm), COS / f"{profile}-{rep}-wz")),
                ("cargo, ripgrep 15.1.0", lambda: (clean_target(R15), (str(N / "bin/cargo"), env_for("cargo")), R15)),
                ("whizzler, ripgrep 15.1.0, store warmed by 16.0.0", lambda: (
                    clean_target(R15), shutil.rmtree(B / "wz-homes" / "r15", ignore_errors=True),
                    subprocess.run(["cp", "-Rc", str(snap), str(B / "wz-homes" / "r15")], check=True),
                    wz(B / "wz-homes" / "r15", replay=False), R15)),
            ]
            if rep % 2:
                rows = rows[::-1]
            for name, prep in rows:
                git_clean()
                *_, (exe, e), cwd = prep()
                dt, m = run(f"{profile}-{rep}-{re.sub(r'[^a-z0-9]+', '-', name.lower())}", exe, e, cwd, profile)
                log({"profile": profile, "rep": rep, "kind": name, "secs": round(dt, 2), **m})
                wait_replay_recorders()
            shutil.rmtree(COS, ignore_errors=True)
        for h in (warm, B / "wz-homes" / "r15"):
            if h.exists():
                stop_daemons(h)
        for h in (warm, snap, B / "wz-homes" / "r15"):
            shutil.rmtree(h, ignore_errors=True)
    git_clean()


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["dev", "release"])
