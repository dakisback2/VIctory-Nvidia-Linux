//! The table of everything we implement.

use std::collections::HashMap;
use std::sync::LazyLock;

use crate::modules;

/// One function we implement, under the name the title imports (`#n` for an
/// ordinal).
#[derive(Debug, Clone, Copy)]
pub struct HleExport {
    pub name: &'static str,
    pub address: usize,
}

/// A group of implementations and the DLL names they answer for.
#[derive(Debug)]
pub struct HleModule {
    /// Human-readable name, e.g. "kernel".
    pub name: &'static str,
    /// Lower-case DLL names served. A trailing `*` matches a prefix, which
    /// covers versioned API sets (`api-ms-win-core-libraryloader-l1-2-0.dll`).
    pub dlls: &'static [&'static str],
    pub exports: Vec<HleExport>,
}

impl HleModule {
    pub fn serves(&self, dll: &str) -> bool {
        self.dlls.iter().any(|pattern| match pattern.strip_suffix('*') {
            Some(prefix) => {
                dll.len() >= prefix.len()
                    && dll.is_char_boundary(prefix.len())
                    && dll[..prefix.len()].eq_ignore_ascii_case(prefix)
            }
            None => dll.eq_ignore_ascii_case(pattern),
        })
    }
}

/// Declares an export whose Rust name equals the imported name.
#[macro_export]
macro_rules! hle_export {
    ($f:ident) => {
        $crate::HleExport {
            name: stringify!($f),
            address: $f as *const () as usize,
        }
    };
}

static REGISTRY: LazyLock<Vec<HleModule>> = LazyLock::new(modules::all);

/// Export name -> `(module_index, address)` in registry precedence order.
static BY_NAME: LazyLock<HashMap<&'static str, Vec<(usize, usize)>>> = LazyLock::new(|| {
    let mut map: HashMap<&'static str, Vec<(usize, usize)>> = HashMap::new();
    for (module_idx, module) in REGISTRY.iter().enumerate() {
        for export in &module.exports {
            map.entry(export.name)
                .or_default()
                .push((module_idx, export.address));
        }
    }
    map
});

/// All modules we implement.
pub fn registry() -> &'static [HleModule] {
    &REGISTRY
}

/// Lock-free check for whether any HLE module overrides `name`.
pub(crate) fn has_export(name: &str) -> bool {
    BY_NAME.contains_key(name)
}

pub(crate) fn lookup(dll: &str, name: &str) -> Option<usize> {
    let candidates = BY_NAME.get(name)?;
    let modules = registry();
    candidates
        .iter()
        .find(|&&(module_idx, _)| modules[module_idx].serves(dll))
        .map(|&(_, address)| address)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_names_are_unique_per_dll_pattern() {
        for module in registry() {
            let mut names: Vec<_> = module.exports.iter().map(|e| e.name).collect();
            names.sort_unstable();
            let before = names.len();
            names.dedup();
            assert_eq!(
                before,
                names.len(),
                "duplicate export in module {}",
                module.name
            );
        }
    }

    #[test]
    fn api_set_prefix_matching() {
        let m = HleModule {
            name: "t",
            dlls: &["api-ms-win-core-libraryloader-*"],
            exports: vec![],
        };
        assert!(m.serves("API-MS-WIN-CORE-LIBRARYLOADER-L1-2-0.dll"));
        assert!(!m.serves("api-ms-win-core-file-l1-1-0.dll"));
    }

    #[test]
    fn indexed_lookup_matches_linear_scan() {
        for module in registry() {
            let sample_dll = module
                .dlls
                .first()
                .map(|d| d.replace('*', "l1-1-0.dll"))
                .unwrap_or_default();
            let upper_dll = sample_dll.to_ascii_uppercase();
            for export in &module.exports {
                let linear = registry()
                    .iter()
                    .filter(|m| m.serves(&upper_dll))
                    .flat_map(|m| m.exports.iter())
                    .find(|e| e.name == export.name)
                    .map(|e| e.address);
                assert_eq!(lookup(&upper_dll, export.name), linear);
            }
        }
        assert_eq!(lookup("kernel32.dll", "DefinitelyNotImplemented"), None);
    }
}
