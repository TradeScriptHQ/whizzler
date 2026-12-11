#!/bin/sh
# Warm-cache rows (after run.sh): plain cargo vs whizzler's store, replay, second checkout,
# the real ~/.whizzler, and ripgrep 15.1.0 on a store warmed by 16.0.0. ~10 minutes.
set -eu
KIT=$(cd "$(dirname "$0")" && pwd)
W=${RGBENCH_DIR:-${TMPDIR:-/tmp}/rgbench}
cp "$KIT/cached.py" "$KIT/summarize.py" "$W/"
cd "$W"
[ -d wz-template ] || python3 -I bench.py template
rm -f cached.jsonl
python3 -I cached.py dev,release
python3 -I summarize.py | tee summary.md
