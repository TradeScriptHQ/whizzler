#!/bin/sh
# Prepares the work folder: ripgrep 16.0.0 + its crates, and the search corpus.
# The work folder holds ~1 GB (two target dirs, a 565 MB corpus file) and is kept
# OUT of this repo. Default: $TMPDIR/rgbench. Override with RGBENCH_DIR.
set -eu
KIT=$(cd "$(dirname "$0")" && pwd)
W=${RGBENCH_DIR:-${TMPDIR:-/tmp}/rgbench}
N=$HOME/.rustup/toolchains/nightly-2026-11-13-aarch64-apple-darwin
[ -x "$N/bin/cargo" ] || { echo "needs toolchain nightly-2026-11-13 (rustup toolchain install nightly-2026-11-13 -c rust-src)"; exit 1; }
[ -d "$N/lib/rustlib/src/rust" ] || { echo "needs rust-src for nightly-2026-11-13 (the corpus is the std source)"; exit 1; }
[ -x "$HOME/.whizzler/bin/whizzler" ] || { echo "needs whizzler installed in ~/.whizzler (whizzler setup)"; exit 1; }
mkdir -p "$W"
cp "$KIT/bench.py" "$KIT/rt.py" "$KIT/summarize.py" "$KIT/cached.py" "$W/"
[ -d "$W/src" ] || git -c advice.detachedHead=false clone -q --depth 1 --branch 16.0.0 https://github.com/BurntSushi/ripgrep.git "$W/src"
# Download crates now so no timing includes downloads. kache off, same as the runs.
(cd "$W/src" && env -u RUSTC_WRAPPER -u RUSTC PATH="$N/bin:/usr/bin:/bin" CARGO_BUILD_RUSTC_WRAPPER= cargo fetch --locked -q)
if [ ! -f "$W/corpus/big.txt" ]; then
  mkdir -p "$W/corpus"; rm -rf "$W/corpus/rustsrc"
  cp -Rc "$N/lib/rustlib/src/rust" "$W/corpus/rustsrc"
  # big.txt = every .rs file of the std source, concatenated, 10 times (564,576,590 bytes)
  (cd "$W/corpus" && find rustsrc -name '*.rs' | sort > files.txt && xargs cat < files.txt > one.rs \
     && for i in 1 2 3 4 5 6 7 8 9 10; do cat one.rs; done > big.txt && rm one.rs)
fi
echo "ready: $W ($(wc -c < "$W/corpus/big.txt") byte corpus file, ripgrep $(git -C "$W/src" describe --tags 2>/dev/null || echo 16.0.0))"
