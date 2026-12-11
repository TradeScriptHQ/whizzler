# ripgrep 16.0.0: cargo vs whizzler, 12 December 2026

**Machine:** Apple M4 Pro, 14 cores, 24 GiB RAM, macOS 27.2.1, on AC power.
**whizzler:** v0.1.3 at f77adb3, which includes the `spawn_worker` FD close-on-exec fix.
**Toolchain:** both tools use the same `nightly-2026-11-13` (cargo 1.102.0-nightly), so the only difference is whizzler's backend and caching layers.

## Results

### Debug (median; range; number of builds)

| | cargo | whizzler | cargo ÷ whizzler |
|---|---:|---:|---:|
| Cold build (empty target, empty store) | 4.57 s (4.47–4.67; 3) | 4.54 s (4.54–4.88; 3) | **1.0×** |
| No-change rebuild | 0.11 s | 0.05 s | 2.2× |
| 1-line edit in `rg` (crates/core) | 0.52 s (9) | 0.45 s (9) | 1.16× |
| 1-line edit in `globset` (deep dependency) | 0.82 s (9) | 0.92 s (9) | 0.89× |
| `rm -rf target`, then rebuild | 4.60 s | **0.01 s** (whole-tree replay) | — |

### Release (median; range; number of builds)

| | cargo | whizzler | cargo ÷ whizzler |
|---|---:|---:|---:|
| Cold build (empty target, empty store) | 8.93 s (8.64–9.55; 3) | 5.49 s (5.46–5.51; 3) | **1.63×** |
| No-change rebuild | 0.11 s | 0.04 s | 2.75× |
| 1-line edit in `rg` (crates/core) | 3.30 s (9) | 1.24 s (9) | **2.66×** |
| 1-line edit in `globset` (deep dependency) | 4.59 s (9) | 1.68 s (9) | **2.73×** |
| `rm -rf target`, then rebuild | 9.25 s | **0.01 s** (whole-tree replay) | — |

### Checks (all passed)

- All 72 edit builds showed their change in `rg`'s output.
- After every `rm -rf target` rebuild, the restored `rg` ran and found matches.
- All 6 whizzler cold builds logged `0 units from the store, 51 compiled`.
- All 6 `rm -rf target` rebuilds logged `replayed a build of this tree`, debug builds included.
- After each round's `whizzler daemon stop`, 0 whizzlerd workers were left. No build hung; the longest took 9.55 s.

### Search speed of the release binaries (median of 10 runs, ms)

| Search | cargo `rg` | whizzler `rg` | whizzler vs cargo |
|---|---:|---:|---:|
| Literal, one 565 MB file | 57.4 | 60.7 | +6% |
| Literal `-i` | 98.6 | 107.3 | +9% |
| No match (pure scan) | 57.9 | 60.8 | +5% |
| Alternation `unsafe\|unwrap\|expect\|panic!` | 122.7 | 135.1 | +10% |
| `\w+_mut\(` | 72.6 | 75.1 | +3% |
| `[A-Z][a-z]+Error\b` | 68.0 | 70.7 | +4% |
| Print lines `-n` | 112.1 | 122.5 | +9% |
| Literal over the std source tree (3,811 files) | 90.8 | 86.5 | −5% |
| Regex `-n` over the tree | 90.9 | 86.3 | −5% |
| `--files` over the tree | 22.3 | 22.0 | −1% |

Output was identical on every search. Searches over one big file run 3–10% slower in the whizzler build. Searches over the tree are even (±5% is within noise: they are limited by parallel file walking and I/O). Binary sizes:

| Profile | cargo `rg` | whizzler `rg` |
|---|---:|---:|
| Release | 6.7 MB | 4.4 MB |
| Debug | 16.1 MB | 12.0 MB |

**Load during the run:** 1-minute load of 5–12 and 3.4–3.6 GB of swap in use. EXO was using about one core and the window server about half a core. Cargo and whizzler alternate inside every round, so both saw the same background. On an idle machine all absolute times will be lower.

## Warm caches (`cached.sh`)

Plain cargo, without kache, has no cache outside `target/`, so each of its rows rebuilds from nothing. Whizzler starts with a store that is already warm. Every row is the median of 3 builds, and the restored `rg` ran after every one of them.

| Build | Debug | Release | What whizzler did |
|---|---:|---:|---|
| cargo, `rm -rf target` | 4.72 s | 9.35 s | — |
| whizzler, `rm -rf target`, replay off (`WHIZZLER_REPLAY=0`) | **0.38 s** | **0.37 s** | 50 crates from the store, 0 compiled |
| whizzler, `rm -rf target`, replay on (default) | **0.01 s** | **0.02 s** | Restored the whole tree |
| Real `~/.whizzler`, store on the USB disk, replay off | 0.40 s | 0.47 s | 50 crates from the store, copied (no clones across disks) |
| Real `~/.whizzler`, replay on | 0.02 s | 0.02 s | Restored the whole tree |
| cargo, second checkout (fresh `git clone` at another path) | 4.77 s | 10.36 s | — |
| whizzler, second checkout | **0.03 s** | **0.03 s** | Restored the whole tree from another checkout |
| cargo, ripgrep 15.1.0 | 4.51 s | 9.87 s | — |
| whizzler, ripgrep 15.1.0, store warmed only by 16.0.0 | 3.50 s | 5.08 s | 2 crates from the store, 40 compiled |

- **The same commit rebuilds in well under half a second,** whether `target/` was deleted or it's a new checkout. That takes about 0.4 s when whizzler assembles the crates from the store, and 0.01–0.03 s when it replays the whole tree.
- **Keeping the store on the USB disk costs little here:** 0.40–0.47 s instead of 0.37–0.38 s, even though every file is copied rather than cloned.
- **Another project gets little from the store.** ripgrep 15.1.0 shares only 2 identical crate builds with 16.0.0, so its speed-up is mostly whizzler's normal cold-build advantage.
- **Load was higher during this run:** 1-minute load of 5.8–19.6, with 3.4–6.7 GB of swap in use. That shows in the cargo ranges, for example 9.88–11.43 s for the release second checkout.

Whizzler also has a cross-crate generics cache, kept in the real `~/.whizzler` store. In this run's untimed warm-up builds, the real home's builds took 3.76 s for debug and 4.82 s for release, with 0 crates taken from the store. That's faster than the isolated cold builds above (4.54 s and 5.49 s). A long-used home probably benefits from that cache, or from its warm daemon, even for a project it has never built.

## What the harness does

`bench.py run dev,release` runs 3 rounds per profile. The order alternates by round: cargo then whizzler in rounds 0 and 2, whizzler then cargo in round 1. One scenario, for one tool and one profile, goes:

1. **Cold:** `git checkout .`, `rm -rf target`, then `build --locked` (plus `--release` for release). Whizzler gets a fresh `WHIZZLER_HOME`. Round 0 keeps the `rg` binary in `bins/`.
2. **No-op:** build again with nothing changed.
3. **Edits:** three times, edit one line in `crates/core/main.rs` (the `--stats` text, appending `EDIT<n>`) and rebuild, then one line in `crates/globset/src/lib.rs` (the unclosed-class error text) and rebuild. After each build the harness checks `rg`'s output (`rg --stats` or `rg -g '[ab'`) for the marker. A build that returns without the change is caught.
4. **rm-target:** `git checkout .`, `rm -rf target`, build again. Cargo starts from nothing. Whizzler can use the store and replay; the harness runs the restored `rg` to prove it works.
5. **Clean-up:** `whizzler daemon stop` for that home. The harness counts and logs any whizzlerd left with the home's path, kills it, then deletes the home.

`rt.py` times the two release binaries on 10 searches. It does 2 warm-up runs and checks that both binaries print the same output, then does 10 timed runs, alternating the order of the binaries.

## Fairness rules (keep these when you rerun)

- **Same toolchain for both.** Both use `~/.rustup/toolchains/nightly-2026-11-13-*/bin` first on `PATH`. Cargo is run from that toolchain directly, because Homebrew's rustup has no `cargo +toolchain` proxies here.
- **kache off for both.** `~/.cargo/config.toml` sets `rustc-wrapper = "kache"`, so a plain `cargo build` here is partly cached. The harness sets `CARGO_BUILD_RUSTC_WRAPPER=""`, unsets `RUSTC_WRAPPER`, `RUSTC` and `CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER`, and sets `HOST_CC=cc HOST_CXX=c++`. You can check with `cargo build -v`: no `kache` in any `Running` line.
- **A truly cold whizzler.** Every round uses a new `WHIZZLER_HOME`, cloned from `wz-template/`. That template holds only `bin/`, `backend/` and a 28 KB `cache/` of toolchain probes and plugin metadata, made by building a hello-world once, with no compiled code. So the store, generics cache, replay records, daemon memory and patch caches all start empty. All `WHIZZLER_*` variables are stripped, so `~/.whizzler` and its store are never read.
- **Crates downloaded beforehand.** `setup.sh` runs `cargo fetch`, so no timing includes downloads. The macOS file cache is warm for both tools; it isn't purged.
- **Output goes to files, never to pipes.** A detached process that keeps a pipe open could otherwise stretch a timing; that was suspected in the 11 December hang.
- **No other builds running.** Before every timed build the harness waits while any other session's `cargo` or `whizzler` build, or any `rustc`, is running. Before full builds it also waits up to `SETTLE_CAP` seconds (default 10) for the 1-minute load to fall below `QUIET_LOAD` (default 6). Each result records `load1`, `swap_mb` and `waited_s`.
- **Default power for whizzler:** `auto` on AC, which runs cargo with `-j 11` here against cargo's default `-j 14`.

## How to run it

Requires `nightly-2026-11-13` with `rust-src`, whizzler installed in `~/.whizzler`, git and python3. The work folder, about 1 GB, lives outside the repo.

```sh
cd ~/whizzler/bench/ripgrep-2026-12-12
./setup.sh                      # clone ripgrep 16.0.0, cargo fetch, build the corpus (once)
./run.sh                        # template + 3 rounds × {debug, release} + search test + summary.md (~10 min)
./cached.sh                     # warm-cache rows: store, replay, second checkout, real ~/.whizzler, ripgrep 15.1.0 (~10 min)
```

`cached.sh` builds once with your real `~/.whizzler`, which adds about 50 ripgrep entries to its store. It never stops that home's daemon, because other sessions use it.

Before running, quit heavy apps (EXO, other builds). Optional settings:

| Variable | Default | What it does |
|---|---|---|
| `RGBENCH_DIR` | `$TMPDIR/rgbench` | Work folder |
| `REPS` | 3 | Rounds per profile |
| `SETTLE_CAP` | 10 | Seconds to wait for low load before a full build |
| `QUIET_LOAD` | 6 | 1-minute load that counts as quiet |

The summary goes to `$RGBENCH_DIR/summary.md`. Raw data is in `results.jsonl` (one line per build) and `runtime.json`, and every build's output is in `logs/`.

## Files

| File | What it is |
|---|---|
| `setup.sh` | Prepares the work folder: ripgrep 16.0.0 clone, crates, corpus. The corpus is the std source and `big.txt`, all its `.rs` files ×10 (564,576,590 bytes). |
| `run.sh` | The whole run, end to end. |
| `bench.py` | Build benchmark: `template` to make the warmed-up empty whizzler home, `run dev,release` for the rounds. |
| `rt.py` | Search-speed comparison of two `rg` binaries. |
| `cached.sh`, `cached.py` | Warm-cache rows, written to `cached.jsonl`. |
| `summarize.py` | Turns `results.jsonl`, `runtime.json`, `cached.jsonl` and the logs into the tables above. |
| `results/` | This run's raw data, `summary.md` and every build log. |

## How this compares with earlier numbers

| Run | Load | Debug cold: cargo / whizzler | Release cold: cargo / whizzler |
|---|---|---:|---:|
| 11 Dec, my first run, before f77adb3 | 11–21 | 8.21 / 13.69 s | 9.55 / 13.94 s |
| 11 Dec, the other session's re-check | not logged | 4.80 / 3.37 s | 10.21 / 4.06 s |
| **12 Dec, this run**, f77adb3 | 5–12 | 4.57 / 4.54 s | 8.93 / 5.49 s |

- **My first run** had a 315.6 s outlier among the extra cold builds I timed to check the slow results. The machine was overloaded: a macOS update was installing, Spotlight was indexing, and 5.8 GB of swap was in use. That run didn't log load or leftover daemons, so its numbers shouldn't be used.
- **The other session's re-check** used 1 run per configuration.
- **This run** got 6 cold builds per profile, 3 per tool. That run's whizzler cold times are 1.1 s (debug) and 1.4 s (release) faster than mine, while the cargo times roughly agree. Rerunning `run.sh` on the same quiet machine would show whether that gap is load or setup. For example, check whether the isolated home borrowed anything from `~/.whizzler` through symlinks.
