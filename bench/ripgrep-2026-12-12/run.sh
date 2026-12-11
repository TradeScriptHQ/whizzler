#!/bin/sh
# Runs everything: whizzler template, 3 alternating rounds x {debug, release}, search test, summary.
# ~10 minutes on an M4 Pro. Leave the machine alone while it runs (no other builds; quit EXO etc.).
set -eu
W=${RGBENCH_DIR:-${TMPDIR:-/tmp}/rgbench}
cd "$W"
rm -rf results.jsonl runtime.json logs bins wz-homes
python3 -I bench.py template
SETTLE_CAP=${SETTLE_CAP:-10} python3 -I bench.py run dev,release
python3 -I rt.py bins/rg-cargo-release,bins/rg-whizzler-release 10
python3 -I summarize.py | tee summary.md
echo "whizzlerd still alive from this run: $(ps -Ao command | grep whizzlerd | grep -c "$W/wz-homes" || true) (expected 0)"
