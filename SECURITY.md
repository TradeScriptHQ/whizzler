# Security Policy

## Reporting a Vulnerability

Do not open a public GitHub issue for security vulnerabilities.

Report issues privately using GitHub's [private vulnerability reporting](https://github.com/TradeScriptHQ/whizzler/security/advisories/new) ("Report a vulnerability" under the repository's **Security** tab). Please include:

- The affected component (`whizzler-tool` CLI, `whizzlerd` daemon, `rustc_codegen_whizzler` plugin, or a backend/object crate).
- The `whizzler` version or commit hash and host/target triple.
- Reproduction steps or a minimal test case, along with expected impact.

Reports are acknowledged within 7 days. Fixes land on `main` and are credited in the advisory unless you request anonymity.

## Supported Versions

Only the latest `main` branch receives security fixes.

## Scope

**In scope:**
- Miscompilations that violate the memory safety of safe Rust.
- Handling of untrusted repository inputs (`Cargo.toml`, crate sources, registry/git data, archives) in `whizzler-tool` and `whizzlerd`.
- Integrity and isolation of `~/.whizzler`, the shared build store, upstream mirror ingestion, and temporary files.
- Backend plugin verification and loading.

**Out of scope:**
- Code you explicitly ask `whizzler` to execute (build scripts, proc-macros, tests).
- Attacks that require an already compromised user account.
