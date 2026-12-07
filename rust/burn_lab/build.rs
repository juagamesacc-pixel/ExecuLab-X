use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=onnx_models");
    let onnx_dir = Path::new("onnx_models");
    let mut compiled_stems: Vec<String> = Vec::new();

    if onnx_dir.exists() {
        if let Ok(entries) = fs::read_dir(onnx_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("onnx") {
                    if let (Some(path_str), Some(stem)) = (
                        path.to_str(),
                        path.file_stem().and_then(|s| s.to_str()),
                    ) {
                        println!("cargo:rerun-if-changed={}", path_str);
                        burn_onnx::ModelGen::new()
                            .input(path_str)
                            .out_dir("onnx_gen/")
                            .run_from_script();
                        compiled_stems.push(stem.to_string());
                    }
                }
            }
        }
    }

    compiled_stems.sort();
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let items: Vec<String> = compiled_stems
        .iter()
        .map(|s| format!("{:?}", s))
        .collect();
    let registry_src = format!(
        "pub const COMPILED_ONNX_MODELS: &[&str] = &[{}];\n",
        items.join(", ")
    );
    fs::write(out_dir.join("onnx_registry.rs"), registry_src)
        .expect("Failed writing onnx_registry.rs");
}
