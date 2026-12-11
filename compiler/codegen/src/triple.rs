//! Target triples (`aarch64-apple-darwin`, `arm64-apple-macosx11.0.0`, ...).

use std::fmt;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Arch {
    Aarch64,
    X86_64,
    Wasm32,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum OperatingSystem {
    /// macOS / iOS / any Darwin flavour.
    Darwin,
    Linux,
    Windows,
    Wasi,
    Unknown,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum ApplePlatform {
    MacOS,
    IOS,
    IOSSimulator,
    MacCatalyst,
    TvOS,
    TvOSSimulator,
    VisionOS,
    VisionOSSimulator,
    WatchOS,
    WatchOSSimulator,
}

impl ApplePlatform {
    fn parse(os: &str, environment: &[&str], arch: Arch) -> Option<Self> {
        let simulator = match environment {
            [] => arch == Arch::X86_64 && matches!(os, "ios" | "tvos" | "watchos"),
            ["macabi"] if os == "ios" && arch == Arch::Aarch64 => return Some(Self::MacCatalyst),
            ["sim" | "simulator"] => true,
            _ => return None,
        };
        Some(match os {
            "macos" | "macosx" | "darwin" if !simulator => Self::MacOS,
            "ios" => if simulator { Self::IOSSimulator } else { Self::IOS },
            "tvos" => if simulator { Self::TvOSSimulator } else { Self::TvOS },
            "watchos" => if simulator { Self::WatchOSSimulator } else { Self::WatchOS },
            "visionos" | "xros" => if simulator { Self::VisionOSSimulator } else { Self::VisionOS },
            _ => return None,
        })
    }

    /// The Rust target's deployment floor when raw whizzler IR has no version.
    pub fn default_version(self, arch: Arch) -> (u16, u8, u8) {
        match self {
            Self::MacOS if arch == Arch::X86_64 => (10, 12, 0),
            Self::MacOS => (11, 0, 0),
            Self::IOS | Self::TvOS => (10, 0, 0),
            Self::IOSSimulator | Self::TvOSSimulator if arch == Arch::X86_64 => (10, 0, 0),
            Self::IOSSimulator | Self::TvOSSimulator | Self::MacCatalyst => (14, 0, 0),
            Self::WatchOS => (26, 0, 0),
            Self::WatchOSSimulator if arch == Arch::X86_64 => (5, 0, 0),
            Self::WatchOSSimulator => (7, 0, 0),
            Self::VisionOS | Self::VisionOSSimulator => (1, 0, 0),
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum BinaryFormat {
    MachO,
    Elf,
    Coff,
    Wasm,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Triple {
    pub arch: Arch,
    pub os: OperatingSystem,
    pub format: BinaryFormat,
    pub apple_platform: Option<ApplePlatform>,
    /// Minimum OS version from the triple (e.g. `macosx11.0.0` -> (11, 0, 0)).
    pub os_version: Option<(u16, u8, u8)>,
    /// The string this triple was parsed from.
    pub text: String,
}

impl Triple {
    pub fn parse(s: &str) -> Result<Triple, String> {
        let mut parts = s.split('-');
        let arch_s = parts.next().unwrap_or("");
        let arch = match arch_s {
            "aarch64" | "arm64" => Arch::Aarch64,
            "x86_64" | "amd64" => Arch::X86_64,
            "wasm32" => Arch::Wasm32,
            _ => return Err(format!("unsupported architecture `{arch_s}` in triple `{s}`")),
        };
        let rest: Vec<&str> = parts.collect();
        let mut os = OperatingSystem::Unknown;
        let mut os_version = None;
        let mut apple_platform = None;
        for (i, p) in rest.iter().enumerate() {
            let end = p.find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(p.len());
            let (name, ver) = p.split_at(end);
            match name {
                "darwin" | "macosx" | "macos" | "ios" | "tvos" | "watchos" | "visionos" | "xros" => {
                    apple_platform = Some(ApplePlatform::parse(name, &rest[i + 1..], arch)
                        .ok_or_else(|| format!("unsupported Apple platform or environment in triple `{s}`"))?);
                    if !ver.is_empty() && name != "darwin" {
                        let invalid = || format!("invalid deployment version `{ver}` in triple `{s}`");
                        let mut v = ver.split('.');
                        let major = v.next().unwrap().parse().map_err(|_| invalid())?;
                        let minor = v.next().unwrap_or("0").parse().map_err(|_| invalid())?;
                        let patch = v.next().unwrap_or("0").parse().map_err(|_| invalid())?;
                        if v.next().is_some() {
                            return Err(invalid());
                        }
                        os_version = Some((major, minor, patch));
                    }
                    os = OperatingSystem::Darwin;
                    break;
                }
                "linux" => os = OperatingSystem::Linux,
                "windows" => os = OperatingSystem::Windows,
                "wasi" | "wasip" => os = OperatingSystem::Wasi,
                _ => continue,
            }
            if !ver.is_empty() {
                let mut v = ver.split('.').map(|part| part.parse::<u32>().unwrap_or(0));
                os_version = Some((v.next().unwrap_or(0) as u16, v.next().unwrap_or(0) as u8, v.next().unwrap_or(0) as u8));
            }
        }
        if os == OperatingSystem::Unknown && rest.contains(&"apple") {
            return Err(format!("unsupported Apple platform in triple `{s}`"));
        }
        let format = if arch == Arch::Wasm32 {
            BinaryFormat::Wasm
        } else {
            match os {
                OperatingSystem::Darwin => BinaryFormat::MachO,
                OperatingSystem::Windows => BinaryFormat::Coff,
                _ => BinaryFormat::Elf,
            }
        };
        Ok(Triple { arch, os, format, apple_platform, os_version, text: s.to_string() })
    }

    /// The triple of the machine running the compiler (used by tests/tools).
    pub fn host() -> Triple {
        let s = if cfg!(all(target_arch = "aarch64", target_vendor = "apple")) {
            "aarch64-apple-darwin"
        } else if cfg!(all(target_arch = "aarch64", target_os = "linux")) {
            "aarch64-unknown-linux-gnu"
        } else if cfg!(all(target_arch = "x86_64", target_vendor = "apple")) {
            "x86_64-apple-darwin"
        } else if cfg!(all(target_arch = "x86_64", windows, target_env = "gnu")) {
            "x86_64-pc-windows-gnu"
        } else if cfg!(all(target_arch = "x86_64", windows, target_env = "msvc")) {
            "x86_64-pc-windows-msvc"
        } else {
            "x86_64-unknown-linux-gnu"
        };
        Triple::parse(s).unwrap()
    }

    pub fn is_darwin(&self) -> bool {
        self.os == OperatingSystem::Darwin
    }

    pub fn is_msvc(&self) -> bool {
        self.os == OperatingSystem::Windows && self.text.split('-').any(|p| p == "msvc")
    }
}

impl fmt::Display for Triple {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}
