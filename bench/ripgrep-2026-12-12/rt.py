#!/usr/bin/env python3
"""Search speed of the rg binaries built by cargo and by whizzler (same source)."""
import hashlib, json, os, statistics, subprocess, sys, time
from pathlib import Path

B = Path(__file__).resolve().parent
C = B / "corpus"
BINS = sys.argv[1].split(",")
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
BIG, TREE = str(C / "big.txt"), str(C / "rustsrc")

WORK = [
    ("literal, 1 file",            ["-c", "PhantomData", BIG]),
    ("literal -i, 1 file",         ["-c", "-i", "phantomdata", BIG]),
    ("no match, 1 file",           ["-c", "zqxjvnotfoundzz", BIG]),
    ("alternation, 1 file",        ["-c", "unsafe|unwrap|expect|panic!", BIG]),
    ("unicode \\w regex, 1 file",  ["-c", r"\w+_mut\(", BIG]),
    ("class regex, 1 file",        ["-c", r"[A-Z][a-z]+Error\b", BIG]),
    ("print lines -n, 1 file",     ["-n", r"fn \w+<T", BIG]),
    ("literal, tree",              ["-c", "fn main", TREE]),
    ("regex -n, tree",             ["-n", r"impl<T> \w+ for", TREE]),
    ("--files, tree",              ["--files", TREE]),
]


def run(binp, args):
    t = time.perf_counter()
    p = subprocess.run([str(B / binp)] + args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return time.perf_counter() - t, p.stdout


out = {"load1_start": round(os.getloadavg()[0], 1)}
for name, args in WORK:
    times = {b: [] for b in BINS}
    digests = {}
    for b in BINS:
        for _ in range(2):
            _, so = run(b, args)
        lines = sorted(so.splitlines()) if "tree" in name else so.splitlines()
        digests[b] = hashlib.sha256(b"\n".join(lines)).hexdigest()[:12]
    for i in range(RUNS):
        for b in (BINS if i % 2 == 0 else BINS[::-1]):
            dt, _ = run(b, args)
            times[b].append(dt)
    row = {"work": name, "same_output": len(set(digests.values())) == 1}
    for b in BINS:
        row[Path(b).name] = {"median_ms": round(statistics.median(times[b]) * 1000, 1),
                             "min_ms": round(min(times[b]) * 1000, 1)}
    print(json.dumps(row), flush=True)
    out[name] = row
out["load1_end"] = round(os.getloadavg()[0], 1)
(B / "runtime.json").write_text(json.dumps(out, indent=1))
