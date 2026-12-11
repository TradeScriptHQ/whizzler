#!/usr/bin/env python3
"""Tables from results.jsonl, runtime.json and the build logs (run in the work folder)."""
import collections, json, re, statistics as st
from pathlib import Path

W = Path(__file__).resolve().parent
rows = [json.loads(l) for l in open(W / "results.jsonl")]
g = collections.defaultdict(list)
for r in rows:
    if "secs" in r:
        g[(r["profile"], r["kind"], r["tool"])].append(r)

def med(rs): return st.median(r["secs"] for r in rs)
def rng(rs): return f"{min(r['secs'] for r in rs):.2f}–{max(r['secs'] for r in rs):.2f}"

KINDS = [("cold", "Cold build (empty target, empty store)"), ("noop", "No-change rebuild"),
         ("edit-core", "1-line edit in `rg` (crates/core)"), ("edit-globset", "1-line edit in `globset` (deep dep)"),
         ("rm-target", "`rm -rf target`, rebuild")]
for prof in ("dev", "release"):
    print(f"\n### {'Debug' if prof == 'dev' else 'Release'} (medians; range; n)\n")
    print("| | cargo | whizzler | cargo ÷ whizzler |\n|---|---:|---:|---:|")
    for k, label in KINDS:
        c, w = g[(prof, k, "cargo")], g[(prof, k, "whizzler")]
        if not c or not w: continue
        print(f"| {label} | {med(c):.2f} s ({rng(c)}; {len(c)}) | {med(w):.2f} s ({rng(w)}; {len(w)}) | {med(c)/med(w):.2f}× |")
    loads = [r["load1"] for k, _ in KINDS for t in ("cargo", "whizzler") for r in g[(prof, k, t)] if k == "cold"]
    if loads: print(f"\n1-min load at cold-build start: {min(loads)}–{max(loads)}")

checks = {
    "edits visible in rg output": all(r.get("edit_visible", True) for r in rows),
    "rg runs after rm-target rebuild": all(r.get("rg_runs", True) for r in rows),
    "whizzlerd left after each round's stop": sum(r.get("count", 0) for r in rows if r["kind"] == "daemons-left-after-stop"),
}
print("\n### Checks\n")
for k, v in checks.items(): print(f"- {k}: {v}")
store = collections.Counter()
for f in sorted((W / "logs").glob("whizzler-*")):
    m = re.search(r"whizzler: (\d+) units from the store(?: \([^)]*\))?, (\d+) compiled", f.read_text())
    if "-cold" in f.name and m: store[f"cold: {m.group(1)} from store, {m.group(2)} compiled"] += 1
    if "-rmtarget" in f.name and "replayed a build of this tree" in f.read_text(): store["rm-target: whole-tree replay"] += 1
for k, v in store.items(): print(f"- whizzler logs, {k}: {v} build(s)")

rt = W / "runtime.json"
if rt.exists():
    d = json.loads(rt.read_text())
    print(f"\n### Search speed, release binaries (median of 10, ms; load {d.get('load1_start')}→{d.get('load1_end')})\n")
    print("| Search | cargo rg | whizzler rg | whizzler vs cargo | same output |\n|---|---:|---:|---:|---|")
    for name, r in d.items():
        if not isinstance(r, dict): continue
        c, w = r["rg-cargo-release"]["median_ms"], r["rg-whizzler-release"]["median_ms"]
        print(f"| {name} | {c} | {w} | {100*(w-c)/c:+.0f}% | {r['same_output']} |")
bins = W / "bins"
if bins.exists():
    print("\nBinary sizes: " + ", ".join(f"{p.name} {p.stat().st_size/1e6:.1f} MB" for p in sorted(bins.iterdir())))

cj = W / "cached.jsonl"
if cj.exists():
    rows = [json.loads(l) for l in open(cj) if '"rep"' in l]
    order = list(dict.fromkeys(r["kind"] for r in rows))
    for prof in ("dev", "release"):
        rs = [r for r in rows if r["profile"] == prof]
        if not rs: continue
        print(f"\n### Warm caches, {'debug' if prof == 'dev' else 'release'} (plain cargo has no cache outside target/; median; range; n)\n")
        print("| Build | time | what whizzler did | rg runs |\n|---|---:|---|---|")
        for k in order:
            x = [r for r in rs if r["kind"] == k]
            if not x: continue
            hows = sorted(set(r["how"] for r in x if r["how"]))
            print(f"| {k} | {st.median(r['secs'] for r in x):.2f} s ({min(r['secs'] for r in x):.2f}–{max(r['secs'] for r in x):.2f}; {len(x)}) | {'; '.join(hows)} | {all(r['rg_runs'] for r in x)} |")
