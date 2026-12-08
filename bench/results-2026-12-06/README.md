# Build measurements, 6 December 2026

Machines: Google Cloud c4-standard-16 (16 vCPU, Debian 12), one build at a time per machine, empty target
directory and empty whizzler store for every cold build. Toolchain nightly-2026-11-13. C and C++ compiled with clang.

## 102 popular Rust repositories, cold `--release` build

`repos-102-cold-release.txt`, one line per repository:
`name cargo <exit> <seconds> <peak MB> whizzler <exit> <seconds> <peak MB> fallbacks <crates sent to LLVM> units <crates compiled>`.
Peak MB is the largest sum of resident memory of the whole build's processes, sampled 5 times a second.
Built with the whizzler of the morning (before most of the day's fixes).

| | |
|---|---|
| built by both | 90 of 102 |
| whizzler faster (more than 5%) | 82 |
| whizzler slower (more than 5%) | 3 |
| total build time | cargo 8906 s, whizzler 3804 s (2.34x faster) |
| mean peak memory | cargo 4195 MB, whizzler 2927 MB (30% less) |

Largest speedups: biome 835 s to 149 s, just 62 s to 12 s, ruff 375 s to 74 s, uv 453 s to 97 s, zellij 517 s to 116 s.

## The 40 repositories that had a fallback, a failure or a loss, again with a newer whizzler

`repos-40-rerun-newer-whizzler.txt`, same format. Built by both: 37; whizzler faster 35, slower 2;
total cargo 3398 s, whizzler 1570 s (2.16x).

## crates.io, the 6,000 most downloaded crates

`crates-io-top6000.txt`, one line per crate built as the only dependency of an empty binary:
`name version rc=<whizzler exit> secs=<seconds> fallbacks=<crates sent to LLVM> [cargo_rc=<plain cargo exit> err=<first error>]`.
A crate that failed with whizzler was built again with plain cargo, to tell a whizzler bug from a crate that does not build
on its own. Crates that earlier runs had already compiled (as dependencies of other crates) were not built again,
which is why there are fewer than 6,000 lines.

| | |
|---|---|
| crates built | 3971 |
| built by whizzler | 3833 |
| fail with whizzler but build with cargo | 0 |
| fail with plain cargo too | 138 (Apple, Android or Windows only, or need a feature flag) |
| needed an LLVM fallback for some dependency | 22 |
