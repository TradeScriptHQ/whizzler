# Security

whizzler shares compiled code between projects and loads a plugin into rustc. This page covers what protects those two paths, which exploit mitigations the backend implements, and how `whizzler audit` checks your dependencies.

## Store integrity

Every file in the store is named by the SHA-256 of its bytes (`blobs/<sha256>`). Every unit manifest records the digest and size of each output it restores.

- **Verified on every hit.** A store hit checks everything it restores before anything reaches `target/`. A damaged or tampered entry counts as a miss, and the unit is compiled again. A missing or truncated file is also a miss, never an error.
- **`whizzler store verify`** rehashes the whole store and the C/C++ object cache, and checks every manifest against the files it names. Anything that fails, or does not belong in the layout (a symlink, a stray file), moves to `<store>/v1/quarantine`. The command exits 1 when it finds something. `--dry-run` only reports.
- **`WHIZZLER_STORE_VERIFY=1`** does the same during builds: an entry that fails verification is quarantined and reported.
- Builds never read from the quarantine. `whizzler store gc` empties it by age.

### Permissions and paths

- Store directories are created private to their owner (`0700`).
- Manifests and logs are written `0600`, through fresh temporary files that are renamed into place.
- Store files are opened without following symbolic links (`O_NOFOLLOW`). On macOS, clones are made with `CLONE_NOFOLLOW`.
- Only lowercase hex SHA-256 keys and blob names are accepted, so no entry can name a path outside the store.

### Store configuration

Persistent store paths (`[store] path` and `[store.projects]`) live exclusively in `$WHIZZLER_HOME/config.toml`, never in repository-local or ancestor `.whizzler/config.toml` files:

- **Why repo-local `.whizzler/config.toml` is unsupported.** Store manifests are not cryptographically signed; trust relies on the store residing in a user-private directory. Auto-discovering `.whizzler/config.toml` from a cloned git repository or shared parent directory (such as `/tmp`) would let an untrusted checkout or another local user redirect `store.path` to an attacker-controlled store (serving trojanized compiled outputs without invoking `rustc`) or point GC and store layout creation at an arbitrary user directory.
- **File verification and atomic writes.** `config.toml` is ignored if `WHIZZLER_HOME` is a relative path (preventing `WHIZZLER_HOME=.whizzler` from reading a repo-local `./.whizzler/config.toml`). On Unix, `$WHIZZLER_HOME` itself must be owned by the current user (`geteuid()`) and not group- or world-writable (`mode & 0o022 == 0`), and `$WHIZZLER_HOME/config.toml` is opened with `O_NOFOLLOW` and accepted only if it is a regular file with `nlink() == 1` (not hardlinked), owned by `geteuid()`, and neither group- nor world-writable (`mode & 0o022 == 0`). A file that fails these checks is ignored with a warning on stderr and whizzler falls back to `$WHIZZLER_HOME/store`. `whizzler store config set`/`unset` writes `$WHIZZLER_HOME/config.toml` atomically through a `0600` temporary file in `$WHIZZLER_HOME` (`0700`) and renames it into place.

### What the key covers

A unit's key is a SHA-256 over everything that determines rustc's output: rustc's version and path, the plugin's content hash, every argument and `RUSTFLAGS`, the environment Cargo sets for the crate, the hash of every source file rustc read and every `env!` variable it looked up, the build script's output, and the identity of every `--extern`. Each dependency carries an id derived from its own key and content, so a key covers the whole dependency graph below it. A dependency that was not built through `whizzler`, or was modified since, has no valid id. Nothing that links against it is stored.

Known limits (same as Cargo's fingerprints): the key cannot see files, network calls or the clock that a build script or proc-macro reads without declaring them. The system linker, SDK and system libraries are identified by path, not content.

## Backend trust

`whizzler` loads its plugin into rustc only if no other user could have replaced it. The plugin file and every directory above it must belong to you or to root, and must not be writable by others.

- If the check fails, the build falls back to LLVM and `whizzler doctor` reports `FAIL`.
- `whizzler setup` refuses to install such a plugin.
- `WHIZZLER_ALLOW_UNTRUSTED_BACKEND=1` overrides both checks, with a warning.

## Exploit mitigations

| Mitigation | Status |
|---|---|
| Non-executable stack | ELF objects always carry an empty `.note.GNU-stack` |
| PIE, RELRO, `/NXCOMPAT`, `/DYNAMICBASE` | rustc's own link step applies them, as with LLVM |
| Overflow checks, debug assertions | Applied (they are MIR, which whizzler compiles) |
| `-Z stack-protector=strong` / `all` | Implemented (see below) |
| `-C control-flow-guard`, `-Z cf-protection`, `-Z branch-protection`, `-Z sanitizer` | **Not implemented.** The backend prints a warning for each. Use `whizzler build --llvm` |

### Stack protector

```sh
RUSTFLAGS="-Zstack-protector=strong" whizzler build --release
```

After optimization, the backend decides from each function's final body:

| Mode | Protected functions |
|---|---|
| `strong` | Every function that keeps a stack slot: arrays, aggregates, address-taken locals, including those inlined from other functions |
| `all` | Every function that returns |
| `basic` | Byte buffers of 8 bytes or more. Only available in hand-written whizzler IR, because this rustc has no `basic` mode |

The prologue stores the guard in a canary slot placed above every other slot. Each `return` compares it first, and on mismatch branches to a cold call of the failure handler. A protected function makes no tail calls.

| Platform | Guard | Failure handler |
|---|---|---|
| Darwin (both architectures), Linux AArch64 | `__stack_chk_guard` (through the GOT) | `__stack_chk_fail` |
| Linux x86-64 | `%fs:0x28` | `__stack_chk_fail` |

The implementation is in `crates/whizzler-codegen/src/stack_protect.rs`.

## Debug info

With `-Cdebuginfo` (Cargo's dev profile, or `debug = "line-tables-only"`), whizzler writes **DWARF 4 line tables**: `.debug_line`, plus one compile unit per codegen unit in `.debug_info` with one subprogram per function. Mach-O objects carry them in `__DWARF` (`dsymutil` works as usual), and ELF objects in `.debug_*` sections.

- Panic backtraces show `file:line:column` for whizzler-compiled frames, and `b file.rs:N` resolves in lldb.
- Whole-program builds keep line tables (`debug = "line-tables-only"` or `debug = true` in the release profile).
- There are no variable, type or inlined-function records yet.
- Without `-Cdebuginfo`, release binaries are byte-identical to a build without debug support.
