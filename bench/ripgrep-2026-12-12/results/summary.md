
### Debug (medians; range; n)

| | cargo | whizzler | cargo ÷ whizzler |
|---|---:|---:|---:|
| Cold build (empty target, empty store) | 4.57 s (4.47–4.67; 3) | 4.54 s (4.54–4.88; 3) | 1.01× |
| No-change rebuild | 0.11 s (0.11–0.11; 3) | 0.05 s (0.05–0.05; 3) | 2.20× |
| 1-line edit in `rg` (crates/core) | 0.52 s (0.49–0.53; 9) | 0.45 s (0.42–0.83; 9) | 1.16× |
| 1-line edit in `globset` (deep dep) | 0.82 s (0.79–0.87; 9) | 0.92 s (0.87–1.05; 9) | 0.89× |
| `rm -rf target`, rebuild | 4.60 s (4.39–4.61; 3) | 0.01 s (0.01–0.01; 3) | 460.00× |

1-min load at cold-build start: 5.3–8.0

### Release (medians; range; n)

| | cargo | whizzler | cargo ÷ whizzler |
|---|---:|---:|---:|
| Cold build (empty target, empty store) | 8.93 s (8.64–9.55; 3) | 5.49 s (5.46–5.51; 3) | 1.63× |
| No-change rebuild | 0.11 s (0.10–0.11; 3) | 0.04 s (0.04–0.04; 3) | 2.75× |
| 1-line edit in `rg` (crates/core) | 3.30 s (3.21–3.45; 9) | 1.24 s (0.99–1.48; 9) | 2.66× |
| 1-line edit in `globset` (deep dep) | 4.59 s (4.33–4.67; 9) | 1.68 s (1.61–1.74; 9) | 2.73× |
| `rm -rf target`, rebuild | 9.25 s (9.14–9.48; 3) | 0.01 s (0.01–0.02; 3) | 925.00× |

1-min load at cold-build start: 6.9–10.3

### Checks

- edits visible in rg output: True
- rg runs after rm-target rebuild: True
- whizzlerd left after each round's stop: 0
- whizzler logs, cold: 0 from store, 51 compiled: 6 build(s)
- whizzler logs, rm-target: whole-tree replay: 6 build(s)

### Search speed, release binaries (median of 10, ms; load 9.2→10.9)

| Search | cargo rg | whizzler rg | whizzler vs cargo | same output |
|---|---:|---:|---:|---|
| literal, 1 file | 57.4 | 60.7 | +6% | True |
| literal -i, 1 file | 98.6 | 107.3 | +9% | True |
| no match, 1 file | 57.9 | 60.8 | +5% | True |
| alternation, 1 file | 122.7 | 135.1 | +10% | True |
| unicode \w regex, 1 file | 72.6 | 75.1 | +3% | True |
| class regex, 1 file | 68.0 | 70.7 | +4% | True |
| print lines -n, 1 file | 112.1 | 122.5 | +9% | True |
| literal, tree | 90.8 | 86.5 | -5% | True |
| regex -n, tree | 90.9 | 86.3 | -5% | True |
| --files, tree | 22.3 | 22.0 | -1% | True |

Binary sizes: rg-cargo-dev 16.1 MB, rg-cargo-release 6.7 MB, rg-whizzler-dev 12.0 MB, rg-whizzler-release 4.4 MB

### Warm caches, debug (plain cargo has no cache outside target/; median; range; n)

| Build | time | what whizzler did | rg runs |
|---|---:|---|---|
| cargo, rm -rf target | 4.72 s (4.57–5.12; 3) |  | True |
| whizzler, rm -rf target, store only | 0.38 s (0.33–0.39; 3) | 50 from store, 0 compiled | True |
| whizzler, rm -rf target, replay | 0.01 s (0.01–0.02; 3) | replay | True |
| real ~/.whizzler, rm -rf target, store only | 0.40 s (0.39–0.57; 3) | 50 from store, 0 compiled (copied) | True |
| real ~/.whizzler, rm -rf target, replay | 0.02 s (0.02–0.04; 3) | replay | True |
| cargo, second checkout | 4.77 s (4.64–6.89; 3) |  | True |
| whizzler, second checkout | 0.03 s (0.02–0.06; 3) | replay | True |
| cargo, ripgrep 15.1.0 | 4.51 s (4.41–5.18; 3) |  | True |
| whizzler, ripgrep 15.1.0, store warmed by 16.0.0 | 3.50 s (3.48–4.35; 3) | 2 from store, 40 compiled | True |

### Warm caches, release (plain cargo has no cache outside target/; median; range; n)

| Build | time | what whizzler did | rg runs |
|---|---:|---|---|
| cargo, rm -rf target | 9.35 s (9.07–9.78; 3) |  | True |
| whizzler, rm -rf target, store only | 0.37 s (0.34–0.49; 3) | 50 from store, 0 compiled | True |
| whizzler, rm -rf target, replay | 0.02 s (0.02–0.02; 3) | replay | True |
| real ~/.whizzler, rm -rf target, store only | 0.47 s (0.37–1.13; 3) | 50 from store, 0 compiled (copied) | True |
| real ~/.whizzler, rm -rf target, replay | 0.02 s (0.02–0.04; 3) | replay | True |
| cargo, second checkout | 10.36 s (9.88–11.43; 3) |  | True |
| whizzler, second checkout | 0.03 s (0.03–0.03; 3) | replay | True |
| cargo, ripgrep 15.1.0 | 9.87 s (8.48–11.36; 3) |  | True |
| whizzler, ripgrep 15.1.0, store warmed by 16.0.0 | 5.08 s (4.56–5.22; 3) | 2 from store, 40 compiled | True |
