//! Lists every `VICTORY_*` switch the shader translator reads so
//! `victory-gpu`'s shader cache keys on them at run time without maintaining a
//! hand-written duplicate list. Emits recursive `cargo:rerun-if-changed`
//! directives for every directory and `.rs` file under `src/`.

use std::path::{Path, PathBuf};

fn walk(dir: &Path, dirs: &mut Vec<PathBuf>, files: &mut Vec<PathBuf>) {
    dirs.push(dir.to_path_buf());
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, dirs, files);
        } else if p.extension().is_some_and(|x| x == "rs") {
            files.push(p);
        }
    }
}

fn is_test_only_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == "tests.rs" || n.ends_with("_tests.rs"))
}

fn main() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = manifest.join("src");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");

    let mut dirs = Vec::new();
    let mut files = Vec::new();
    walk(&src, &mut dirs, &mut files);
    dirs.sort();
    files.sort();

    for d in &dirs {
        println!("cargo:rerun-if-changed={}", d.display());
    }

    let mut switches = std::collections::BTreeSet::new();
    for p in &files {
        println!("cargo:rerun-if-changed={}", p.display());
        if is_test_only_file(p) {
            continue;
        }
        let text = std::fs::read(p).unwrap_or_default();
        let s = String::from_utf8_lossy(&text);
        let mut rest = &s[..];
        while let Some(at) = rest.find("\"VICTORY_") {
            let tail = &rest[at + 1..];
            let end = tail
                .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                .unwrap_or(tail.len());
            if tail[end..].starts_with('"') {
                let name = &tail[..end];
                if !matches!(
                    name,
                    "VICTORY_SHADER_SWITCHES"
                        | "VICTORY_KNOWN_SHADERS"
                        | "VICTORY_SHADER_FILTER"
                        | "VICTORY_PC_DXC"
                        | "VICTORY_DXIL"
                        | "VICTORY_REF_PS"
                        | "VICTORY_REF_VS"
                        | "VICTORY_WARP"
                        | "VICTORY_D3D12_DEBUG"
                        | "VICTORY_SHADER_CENSUS"
                ) {
                    switches.insert(name.to_string());
                }
            }
            rest = &tail[end..];
        }
    }

    let joined: Vec<_> = switches.into_iter().collect();
    println!("cargo:rustc-env=VICTORY_SHADER_SWITCHES={}", joined.join(","));
}
