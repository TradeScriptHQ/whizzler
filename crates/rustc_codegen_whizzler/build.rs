fn rustc_minor_version() -> Option<(u32, u32)> {
    let rustc = std::env::var_os("RUSTC")?;
    let out = std::process::Command::new(rustc).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let version = text.split_whitespace().nth(1)?;
    let mut parts = version.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()?;
    Some((major, minor))
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(whizzler_sectioned_std)");
    println!("cargo::rustc-check-cfg=cfg(whizzler_rustc_1_102)");
    println!("cargo::rerun-if-changed=build.rs");
    if rustc_minor_version().is_some_and(|v| v >= (1, 102)) {
        println!("cargo::rustc-cfg=whizzler_rustc_1_102");
    }
}
