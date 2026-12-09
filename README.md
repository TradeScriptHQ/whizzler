# whizzler

Faster Rust builds without LLVM. `whizzler` runs your normal cargo commands, compiles your code with an LLVM-free
backend, and keeps every compiled crate in a content-addressed store that every checkout on the machine shares.
Your `Cargo.toml`, `Cargo.lock` and workspace stay exactly as they are.

```sh
whizzler build --release
whizzler test
whizzler check
```

## Measured

Measured on 9 December 2026 on an Apple M4 Pro (14 cores, 24 GB, macOS 26.6), on Whizzle's own repository. Every
cold build started from a new clone, an empty target directory and an empty whizzler store, and no compiler cache
wrapped either tool. cargo is the repository's own toolchain (1.99.0); whizzler builds with its pinned nightly. An
"edit" adds a statement inside an existing function body, and edit times are the median of the warm runs.

**Whizzle Desktop** (Tauri and CEF, 595 crates), `build -p whizzle-desktop` (debug)

| | cold build | edit | second checkout |
|---|---|---|---|
| cargo | 245.7 s | 57.0 s | 245.7 s |
| whizzler | 599.6 s | **33.1 s** | 197 to 242 s |

whizzler's debug edit is 1.7x faster than cargo's (31.6 to 34.4 s over six runs, against 51.7 to 58.7 s). Two edits
were slower: the first edit after the cold build (89.6 s), and one that rebuilt 187 dependency crates for no visible
reason (99.6 s). The cold build is 2.4x slower than cargo's: about 80 s of it comes after cargo has finished, where
whizzler records the build for replay, and the rest has not been broken down yet. No crate fell back to LLVM.

**Whizzle Sheets** (a library, 99 crates), `build --release -p whizzle-sheets`

| | cold build | edit | second checkout | tests |
|---|---|---|---|---|
| cargo, the repo's own profile | 40.0 s | 2.78 s | 40.0 s | 73/73 |
| whizzler | 41.4 s | **2.10 s** | **9.9 s** | build scripts fail |

A library links no binary, so the profile's thin LTO never runs here. whizzler's edit is 1.3x faster, and a second
checkout takes every unit from the store. `whizzler test -p whizzle-sheets` fails before any test runs: build scripts
reject an argument they are given (`Unrecognized option: 'whizzler-build-script'`).

**Second checkout of a built commit** (a new git worktree, an agent's copy, or a build after `rm -rf target`). When
this machine has already built the commit with the same arguments, toolchain and environment, `whizzler build` puts the
finished artifacts back instead of compiling them, and the binaries are byte for byte the first checkout's. Only
artifacts that do not hold the checkout's own path can move to another checkout, so debug builds (whose debug info
names the path) and libraries (which leave no artifact to put back) are not replayed: the second checkouts above come
from the store instead.

uv (`--release --bin uv`) on a 16 vCPU Linux machine went from 452.8 s with cargo to 0.36 s for the first build in a
new worktree and 17 ms after that (most of the 0.36 s was git re-reading the fresh worktree, a check whizzler now does
itself on every core). Replay applies only to `whizzler build` on a clean git tree. A dirty tree, another command or
other flags build normally, an edit never replays, and `WHIZZLER_REPLAY=0` turns it off.

**uv** (`--release --bin uv`) builds and links with whizzler on Linux x86_64, and the binary runs (checked in December
2026; earlier versions missed the symbols of aws-lc's static C library at the final link).

## What whizzler changes

- **Incremental compilation is kept on cold builds**, so the first edit after a cold build is incremental.
- **Crates that link a static native library go to the standard backend** (work in progress, see uv above).
- **A second checkout of a commit this machine already built replays the build** instead of compiling it (see
  above, and [Replay](docs/cli.md#replay)).
- One `whizzler` command for build, check, test and run, with the shared crate store underneath.

## Build from source

`rust-toolchain.toml` pins the nightly whizzler needs; rustup installs it on first use.

```sh
git clone https://github.com/TradeScriptHQ/whizzler.git && cd whizzler
cargo build --release -p rustc_codegen_whizzler -p whizzler-tool
target/release/whizzler setup
whizzler doctor
```

## License

MIT; see `LICENSE`. Originally derived from [Ataraxy-Labs/flint](https://github.com/Ataraxy-Labs/flint) (Copyright (c) 2026 Ataraxy Labs).
