//! ELF thread-local access models, chosen per symbol as LLVM's `TargetMachine::getTLSModel` does for rustc.

use whizzler_ir::Linkage;

/// How a thread-local is addressed, most general first (LLVM's `TLSModel` order).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub enum TlsModel {
    /// `__tls_get_addr` with the variable's own `tls_index` (any object).
    #[default]
    GeneralDynamic,
    /// `__tls_get_addr` of the module's block plus an offset (defined in the same shared object).
    LocalDynamic,
    /// Thread pointer plus a GOT-held offset (static TLS block: executable or start-up library).
    InitialExec,
    /// Thread pointer plus a link-time constant (defined in the executable).
    LocalExec,
}

/// What the output lets thread-local accesses assume: the inputs of LLVM's `getTLSModel`.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct TlsOptions {
    /// The code may end up in a shared object (rustc: PIC and not only `bin` crate types).
    pub shared: bool,
    /// Default-visibility definitions bind locally (rustc's `dso_local`: only `bin`, or PIE).
    pub local_definitions: bool,
    /// Requested model (`-Z tls-model`): used when more specific than the computed one.
    pub model: TlsModel,
}

impl Default for TlsOptions {
    /// Valid in any output: general dynamic everywhere.
    fn default() -> Self {
        TlsOptions { shared: true, local_definitions: false, model: TlsModel::GeneralDynamic }
    }
}

impl TlsOptions {
    /// Code only for an executable: local exec for its own variables, initial exec otherwise.
    pub fn executable() -> Self {
        TlsOptions { shared: false, local_definitions: true, model: TlsModel::GeneralDynamic }
    }

    /// The model of a thread-local variable with this linkage.
    pub fn model_for(&self, linkage: Linkage) -> TlsModel {
        let local = match linkage {
            Linkage::Local | Linkage::Hidden => true,
            Linkage::Export | Linkage::Weak => self.local_definitions,
            Linkage::Import | Linkage::WeakImport => false,
        };
        let computed = match (self.shared, local) {
            (true, true) => TlsModel::LocalDynamic,
            (true, false) => TlsModel::GeneralDynamic,
            (false, true) => TlsModel::LocalExec,
            (false, false) => TlsModel::InitialExec,
        };
        computed.max(self.model)
    }

    /// A compact key for code caches; 0 for the default options.
    pub fn cache_bits(&self) -> u64 {
        u64::from(!self.shared) | u64::from(self.local_definitions) << 1 | (self.model as u64) << 2
    }
}
