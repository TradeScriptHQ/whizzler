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

All numbers below were measured on a 16 vCPU Google Cloud c4 machine (Debian 12), on real repositories, with a fresh
tree and empty caches for every mode. An "edit" adds a statement inside an existing function body.

**land** (a 30-crate Rust workspace), `--release --bin land`

| | cold build | edit | second checkout | tests |
|---|---|---|---|---|
| cargo, the repo's own profile (thin LTO) | 59.4 s | 12.5 s | 59 s | 133/133 |
| cargo, LTO off | 55.9 s | 2.7 s | | |
| whizzler | **27.8 s** | **1.45 s** | **21.2 s** | 133/133 |

whizzler's cold build is 2.1x faster than cargo's, an edit 8.6x faster with the repo's profile and 1.9x faster than
cargo with LTO turned off, and a second checkout of the same tree reuses the store (21.2 s, before whole-build replay).

**Second checkout of a built commit** (a new git worktree, an agent's copy, or a build after `rm -rf target`). When
this machine has already built the commit with the same arguments, toolchain and environment, `whizzler build` puts the
finished artifacts back instead of compiling them, and the binaries are byte for byte the first checkout's.

| land, `--release --bin land` | cargo, cold | whizzler, first build in a brand-new worktree |
|---|---|---|
| Apple M4 MacBook Pro | 32.7 s | 13.5 ms, the median of 10 worktrees (10.0 to 20.3 ms) |
| 16 vCPU Linux c4 | 28.2 s | 21 ms |

uv (`--release --bin uv`) on the Linux machine went from 452.8 s with cargo to 0.36 s for the first build in a new
worktree and 17 ms after that (most of the 0.36 s was git re-reading the fresh worktree, a check whizzler now does
itself on every core). Replay applies only to `whizzler build` on a clean git tree. A dirty tree, another command or
other flags build normally, an edit never replays, and `WHIZZLER_REPLAY=0` turns it off.

**Debug edit loop** (land, `--bin land`): cargo 0.99 s, whizzler 2.06 s with mold. For the debug edit loop, cargo is
still faster today.

**uv** (`--release --bin uv`) builds and links with whizzler on Linux x86_64, and the binary runs (checked in December
2026; earlier versions missed the symbols of aws-lc's static C library at the final link).

## What whizzler changes

- **Incremental compilation is kept on cold builds**, so the first edit after a cold build is incremental
  (land: first edit 2.37 s to 1.46 s, cold build 33 s to 28 s).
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
