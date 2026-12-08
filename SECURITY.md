# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately through GitHub's
[private vulnerability reporting](https://github.com/TradeScriptHQ/whizzler/security/advisories/new)
("Report a vulnerability" on the repository's **Security** tab). Include:

- the affected component (`whizzler` CLI, `rustc_codegen_whizzler` plugin, a backend crate),
- the whizzler commit or version and the host / target triple,
- steps or a minimal input that reproduces it, and the impact you expect.

You should get an acknowledgement within 7 days. Fixes are released on
`main` and credited in the advisory unless you prefer to stay anonymous.

## Supported versions

whizzler has no stable release line yet: only the latest `main` receives
security fixes.

## Scope

In scope: miscompilations that break memory safety of safe Rust, the
`whizzler` tool's handling of untrusted inputs (crate sources, `Cargo.toml`,
registry and git data, archives), its local cache
(`~/.whizzler`, the build store) and temporary files, and the loading of the
codegen plugin.

Out of scope: code you explicitly ask whizzler to run (build scripts,
proc-macros, tests), and anything requiring an already compromised user
account.
