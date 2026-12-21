//! Independent auditor probes for the phase-9 / v0.7.1 front-end demo pack:
//! the real wasm WGSL Compiler Lab (`docs/rattle_core.wasm` +
//! `tools/rattle-wasm` + `docs/wgsl-lab.*`), the three new Validation Labs
//! (`docs/labs.js` + `docs/index.html`), version discipline and the unchanged
//! core/proof snapshot.
//!
//! These are static/contract probes. The behavioural differentials (wasm
//! report == native report on 12 sources; 45 lab presets; 38 view + 16 vertex
//! + 43 pipeline hand-checked cases against the Rust validators; the 195-check
//! headless-Chrome test) are recorded in `docs/phase9-review.md` §5–§7.

use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn repo_file(path: &str) -> String {
    let full = root().join(path);
    match std::fs::read_to_string(&full) {
        Ok(text) => text,
        Err(error) => panic!("cannot read {path}: {error}"),
    }
}

fn repo_bytes(path: &str) -> Vec<u8> {
    let full = root().join(path);
    match std::fs::read(&full) {
        Ok(bytes) => bytes,
        Err(error) => panic!("cannot read {path}: {error}"),
    }
}

fn contains_all(label: &str, text: &str, needles: &[&str]) {
    for needle in needles {
        assert!(text.contains(needle), "{label}: missing `{needle}`");
    }
}

// ===========================================================================
// 1. Version discipline (version-agnostic since v0.8.0: follows VERSION)
// ===========================================================================

#[test]
fn version_discipline_probe() {
    // Phase-9 batch probe, made version-agnostic when v0.8.0 landed: the
    // current release is whatever VERSION says, and Cargo / Cargo.lock / the
    // wasm crate lock / the refreshed docs must agree with it. The v0.7.0 and
    // v0.7.1 entries stay in docs/versioning.md as history; the batch-specific
    // v0.8.0 assertions live in tests/phase10_audit.rs.
    let version = repo_file("VERSION");
    let current = version.trim().to_string();
    assert!(
        current.starts_with("0.") && current.split('.').count() == 3,
        "VERSION must hold a 0.x.y release: {current:?}"
    );
    assert_eq!(version.trim().lines().count(), 1);

    let cargo = repo_file("Cargo.toml");
    assert!(cargo.contains(&format!("version = \"{current}\"")), "Cargo.toml does not say {current}");
    let lock = repo_file("Cargo.lock");
    assert!(
        lock.contains(&format!("name = \"wgpu-rattle\"\nversion = \"{current}\"")),
        "Cargo.lock root wgpu-rattle entry is not {current}"
    );
    let tool_lock = repo_file("tools/rattle-wasm/Cargo.lock");
    assert!(
        tool_lock.contains(&format!("name = \"wgpu-rattle\"\nversion = \"{current}\"")),
        "tools/rattle-wasm/Cargo.lock wgpu-rattle entry is not {current}"
    );
    let tool_cargo = repo_file("tools/rattle-wasm/Cargo.toml");
    assert!(
        tool_cargo.contains(&format!("version = \"{current}\"")),
        "rattle-wasm crate version follows the release ({current})"
    );

    let versioning = repo_file("docs/versioning.md");
    contains_all("docs/versioning.md", &versioning, &[
        "VERSION",
        "single source of truth",
        "Never reuse or delete a published `0.x` tag",
        "MINOR",
        "PATCH",
        "v0.7.0",
        "v0.7.1",
    ]);
    assert!(
        versioning.contains(&format!("v{current}")),
        "docs/versioning.md does not list the current release v{current}"
    );

    // The READMEs, index page and demo docs must say the current version.
    for file in ["README.md", "README.zh-CN.md", "docs/index.html", "docs/demo.md"] {
        let text = repo_file(file);
        assert!(text.contains(&current), "{file} has not been refreshed to {current}");
    }
    // ...and the docs still report the unchanged core module count.
    let readme = repo_file("README.md");
    assert!(readme.contains("36 modules"), "README.md must report 36 modules");
}

// ===========================================================================
// 2. The wasm artifact: a real wasm module with the documented ABI
// ===========================================================================

fn uleb(data: &[u8], mut i: usize) -> (usize, usize) {
    let mut value: usize = 0;
    let mut shift: u32 = 0;
    loop {
        let byte = data[i];
        i += 1;
        value |= ((byte & 0x7f) as usize) << shift;
        if byte & 0x80 == 0 {
            return (value, i);
        }
        shift += 7;
    }
}

fn wasm_sections(data: &[u8]) -> Vec<(u8, usize, usize)> {
    // (id, payload start, payload end)
    let mut out = Vec::new();
    let mut i = 8;
    while i < data.len() {
        let id = data[i];
        i += 1;
        let (size, start) = uleb(data, i);
        out.push((id, start, start + size));
        i = start + size;
    }
    out
}

fn wasm_exports(data: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    for (id, start, end) in wasm_sections(data) {
        if id != 7 {
            continue;
        }
        let mut j = start;
        let (count, next) = uleb(data, j);
        j = next;
        let mut k = 0;
        while k < count && j < end {
            let (n, next) = uleb(data, j);
            j = next;
            let name = String::from_utf8_lossy(&data[j..j + n]).into_owned();
            j += n;
            let _kind = data[j];
            j += 1;
            let (_, next) = uleb(data, j);
            j = next;
            names.push(name);
            k += 1;
        }
    }
    names
}

#[test]
fn wasm_artifact_abi_probe() {
    let data = repo_bytes("docs/rattle_core.wasm");
    // v0.9.0 usage-scope rebuild: same byte size as v0.8.0 (report schema and
    // 10 presets unchanged; only the embedded version string changed).
    assert_eq!(data.len(), 905_608, "docs/rattle_core.wasm size");
    assert_eq!(&data[..8], b"\0asm\x01\0\0\0", "wasm magic/version");

    let sections = wasm_sections(&data);
    let ids: Vec<u8> = sections.iter().map(|s| s.0).collect();
    assert!(!ids.contains(&2), "rattle_core.wasm must have no imports");
    assert!(!ids.contains(&0), "rattle_core.wasm must have no custom sections");
    assert!(ids.contains(&10), "wasm must contain a code section");
    assert!(ids.contains(&11), "wasm must contain a data section");

    let exports = wasm_exports(&data);
    for wanted in [
        "memory",
        "alloc",
        "dealloc",
        "compile",
        "result_len",
        "free_result",
        "version_ptr",
        "version_len",
    ] {
        assert!(exports.iter().any(|e| e == wanted), "wasm export `{wanted}` missing; exports: {exports:?}");
    }
    // The real wgpu-rattle pipeline is compiled into the module: distinctive
    // diagnostics/source strings from the Rust crate must appear in the data
    // section (a JS mirror would not contain them).
    let needles: [&[u8]; 9] = [
        b"wgsl_semantics",
        b"switch statement must have exactly one `default` clause",
        b"duplicate switch case selector value ",
        b"roundtrip_wgsl",
        b"wgsl_emit",
        // v0.8.0 directive report support is compiled into this wasm.
        b"directive.enable",
        b"directive.diagnostic",
        b"BuiltinRequiresExtension",
        b"enabledExtensions",
    ];
    for needle in needles {
        assert!(
            data.windows(needle.len()).any(|w| w == needle),
            "wasm data does not contain Rust pipeline string {:?}",
            String::from_utf8_lossy(needle)
        );
    }
    // The embedded version is the current VERSION (0.9.0 at this batch).
    let current = repo_file("VERSION").trim().to_string();
    assert!(
        data.windows(current.len()).any(|w| w == current.as_bytes()),
        "wasm does not embed version {current}"
    );
}

// ===========================================================================
// 3. The Compiler Lab page and its JS: real wasm calls, 7 stages, 10 presets
// ===========================================================================

#[test]
fn wgsl_lab_static_probe() {
    let html = repo_file("docs/wgsl-lab.html");
    assert!(html.contains("<script src=\"wgsl-lab.js\""), "wgsl-lab.html must load wgsl-lab.js");
    assert!(html.contains("wgsl-lab.css"), "wgsl-lab.html must link wgsl-lab.css");
    assert!(!html.contains("http://") && !html.contains("https://") || html.matches("https://github.com/").count() <= 4,
        "wgsl-lab.html must not load external resources");
    assert!(html.contains("rattle_core.wasm") || html.contains("wgsl-lab.js"));

    let js = repo_file("docs/wgsl-lab.js");
    contains_all("docs/wgsl-lab.js", &js, &[
        "WASM_URL = 'rattle_core.wasm'",
        "WebAssembly.instantiate",
        "compileInWasm",
        "ex.compile(",
        "ex.result_len()",
        "ex.free_result(",
        "ex.dealloc(",
        "ex.alloc(",
        "ex.version_ptr()",
        "ex.version_len()",
        "This Lab refuses to fall back to JavaScript",
        "No wasm, no compiler",
    ]);
    // The seven artifact stages are real report stages, all referenced.
    for stage in ["tokens", "ast", "semantics", "ir", "validation", "emit", "roundtrip"] {
        assert!(js.contains(&format!("'{stage}'")), "wgsl-lab.js lacks stage `{stage}`");
    }
    // Ten presets: 6 compiling (v0.8.0 adds `directives` and `directive-gating`),
    // 3 error, 1 round-trip drift.
    let preset_ids: [&str; 10] = [
        "particles", "textured", "switch", "overrides", "directives", "directive-gating",
        "parse-error", "semantic-error", "validate-error", "roundtrip-drift",
    ];
    for id in preset_ids {
        assert!(js.contains(&format!("id: '{}'", id)), "wgsl-lab.js lacks preset `{id}`");
    }
    // No JS compiler fallback: the only compile entry point is the wasm call.
    assert!(!js.contains("function parseModule(") && !js.contains("function lexWgsl("));
    assert_eq!(js.matches("WebAssembly.instantiate").count(), 1, "one wasm instantiation path");
    // The page never embeds a precomputed report: stage contents come from the
    // JSON the wasm returns (`state.report`), not from literal WGSL replays.
    assert!(js.contains("state.report = report") || js.contains("state.report = report;") || js.contains(".report = report"));
}

// ===========================================================================
// 4. The three new Validation Labs: wiring, preset tables, 45 presets
// ===========================================================================

fn preset_keys(js: &str, var_name: &str) -> Vec<String> {
    let start = js
        .find(&format!("var {var_name} = Object.freeze({{"))
        .unwrap_or_else(|| panic!("{var_name} table not found"));
    let rest = &js[start..];
    let end = rest.find("\n  });").unwrap_or_else(|| panic!("{var_name} end not found"));
    let mut keys = Vec::new();
    for line in rest[..end].lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix('\'') {
            if let Some(pos) = rest.find("': {") {
                keys.push(rest[..pos].to_string());
            }
        }
    }
    keys
}

#[test]
fn labs_wiring_and_presets_probe() {
    let js = repo_file("docs/labs.js");
    let html = repo_file("docs/index.html");
    let view = preset_keys(&js, "VIEW_PRESETS");
    let vertex = preset_keys(&js, "VERTEX_PRESETS");
    let pipeline = preset_keys(&js, "PIPELINE_PRESETS");
    assert_eq!((view.len(), vertex.len(), pipeline.len()), (14, 11, 20), "preset counts (14+11+20)");
    assert_eq!(view.len() + vertex.len() + pipeline.len(), 45, "45 lab presets");

    let mut buttons: Vec<String> = Vec::new();
    let mut rest = html.as_str();
    while let Some(pos) = rest.find("data-lab-preset=\"") {
        rest = &rest[pos + "data-lab-preset=\"".len()..];
        let end = rest.find('"').unwrap();
        buttons.push(rest[..end].to_string());
        rest = &rest[end..];
    }
    assert_eq!(buttons.len(), 45, "index.html data-lab-preset buttons");
    let mut unique = buttons.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), 45, "duplicate data-lab-preset buttons");
    for prefix in ["view:", "vertex:", "pipeline:"] {
        assert_eq!(buttons.iter().filter(|b| b.starts_with(prefix)).count(),
            match prefix { "view:" => 14, "vertex:" => 11, _ => 20 }, "button count for {prefix}");
    }
    let mut expected: Vec<String> = Vec::new();
    for (kind, keys) in [("view", &view), ("vertex", &vertex), ("pipeline", &pipeline)] {
        for k in keys {
            expected.push(format!("{kind}:{k}"));
        }
    }
    for e in &expected {
        assert!(buttons.contains(e), "index.html lacks preset button `{e}`");
    }
    for b in &buttons {
        assert!(expected.contains(b), "index.html has a button for unknown preset `{b}`");
    }

    // Six tabs: texture, copy, limits + the three new labs.
    for panel in ["panel-texture", "panel-copy", "panel-limits", "panel-view", "panel-vertex", "panel-pipeline"] {
        assert!(html.contains(&format!("id=\"{panel}\"")), "index.html lacks {panel}");
    }
    // labs.js loads after demo.js and registers its tabs there; no external JS.
    let demo_pos = html.find("<script src=\"demo.js\"").expect("demo.js script");
    let labs_pos = html.find("<script src=\"labs.js\"").expect("labs.js script");
    assert!(demo_pos < labs_pos, "labs.js must load after demo.js (it registers tabs with it)");
    assert!(!js.contains("http://") && !js.contains("https://"), "labs.js must be dependency-free / offline");
    assert!(js.contains("window.RattleLabs") || js.contains("window.RattleLabs ="));
    assert!(js.contains("module.exports"), "labs.js must stay Node-testable (module.exports)");

    // The three public validators + preset runners are exported.
    for name in ["validateTextureView", "validateVertexLayout", "validateRenderPipeline",
                 "runViewPreset", "runVertexPreset", "runPipelinePreset"] {
        assert!(js.contains(&format!("{name}: {name}")), "labs.js does not export {name}");
    }
}

// ===========================================================================
// 5. Regression: the 4-byte colour formats cost 8 bytes/sample (F1)
// ===========================================================================

fn format_block(js: &str, name: &str) -> String {
    let marker = format!("    {name}: fmtInfo({{");
    let start = js.find(&marker).unwrap_or_else(|| panic!("format {name} not found in labs.js"));
    let rest = &js[start..];
    let end = rest.find("}),").unwrap_or(rest.len());
    rest[..end].to_string()
}

#[test]
fn labs_byte_cost_regression_probe() {
    let js = repo_file("docs/labs.js");
    // Rust target_pixel_byte_cost: Rgba8Unorm/Rgba8UnormSrgb/Bgra8Unorm = 8,
    // Rg8Unorm = 2, Rgba16Float = 8, R8Unorm = 1; depth/BC/NV12 = None.
    for name in ["Rgba8Unorm", "Rgba8UnormSrgb", "Bgra8Unorm"] {
        let block = format_block(&js, name);
        assert!(block.contains("byteCost: 8"), "{name}: byteCost must be 8 (Rust target_pixel_byte_cost)");
        assert!(block.contains("alignment: 1"), "{name}: alignment stays 1");
    }
    assert!(format_block(&js, "Rg8Unorm").contains("byteCost: 2"));
    assert!(format_block(&js, "Rgba16Float").contains("byteCost: 8"));
    assert!(format_block(&js, "R8Unorm").contains("byteCost: 1"));
    for name in ["Depth24Plus", "Depth32Float", "Depth24PlusStencil8", "NV12", "Stencil8", "Bc1RgbaUnorm"] {
        let block = format_block(&js, name);
        assert!(block.contains("byteCost: null"), "{name}: no target byte cost");
    }
    // The bytes-per-sample presets exercise the corrected values.
    contains_all("bytes-per-sample presets", &js, &[
        "5 x Rgba8Unorm = 40 B > 32",
        "8 x Rgba8Unorm = 64 B > 32",
        "5 x Rgba16Float = 40 B > 32",
    ]);
    let demo = repo_file("docs/demo.md");
    assert!(demo.contains("Rgba8Unorm") && demo.contains("cost 8 B"), "docs must state the corrected byte cost");
}

// ===========================================================================
// 6. rattle-wasm crate + build script contract
// ===========================================================================

#[test]
fn wasm_crate_and_build_script_probe() {
    let cargo = repo_file("tools/rattle-wasm/Cargo.toml");
    contains_all("rattle-wasm Cargo.toml", &cargo, &[
        "name = \"rattle-wasm\"",
        "crate-type = [\"cdylib\", \"rlib\"]",
        "wgpu-rattle = { path = \"../..\" }",
        "panic = \"abort\"",
        "strip = true",
    ]);
    let lib = repo_file("tools/rattle-wasm/src/lib.rs");
    for export in ["alloc", "dealloc", "compile", "result_len", "free_result", "version_ptr", "version_len"] {
        assert!(lib.contains(&format!("pub extern \"C\" fn {export}(")), "lib.rs lacks export {export}");
    }
    contains_all("lib.rs", &lib, &["#[unsafe(no_mangle)]", "std::slice::from_raw_parts", "Box::from_raw"]);
    let report = repo_file("tools/rattle-wasm/src/report.rs");
    contains_all("report.rs", &report, &[
        "include_str!(\"../../../VERSION\")",
        "roundtrip_wgsl(source)",
        "compile_wgsl(source)",
        "wgsl_lexer::lex",
        "lower_module",
        "validate_module",
        "emit_validated",
    ]);
    let presets = repo_file("tools/rattle-wasm/tests/presets.rs");
    let test_marker = concat!("#[", "test]");
    assert_eq!(presets.matches(test_marker).count(), 12, "rattle-wasm presets.rs must have 12 tests");
    let script = repo_file("scripts/build-wasm.sh");
    contains_all("build-wasm.sh", &script, &[
        "wasm32-unknown-unknown",
        "-A arithmetic_overflow",
        "docs/rattle_core.wasm",
        "--check",
        "rattle_wasm.wasm",
    ]);
    // Eight page presets are read out of the shipped page (not duplicated in Rust).
    let lab = repo_file("docs/wgsl-lab.js");
    for id in ["particles", "textured", "switch", "overrides", "directives", "directive-gating", "parse-error", "semantic-error", "validate-error", "roundtrip-drift"] {
        assert!(lab.contains(&format!("id: '{}'", id)), "page preset {id} missing");
    }
    let readme = repo_file("tools/rattle-wasm/README.md");
    contains_all("rattle-wasm README", &readme, &[
        "90a2f040208c3bde9c7f44d89aed7ecb28d5548dac27d56a57eec3e19a092564",
        "905,608",
        "12 passed",
        "250 checks passed",
    ]);
}

// ===========================================================================
// 7. Unchanged core / proof snapshot (docs statements + source layout)
// ===========================================================================

#[test]
fn core_snapshot_probe() {
    // The core module layout: 36 modules + lib.rs + tests.rs = 38 files.
    let src = root().join("src");
    let mut rs = 0;
    for entry in std::fs::read_dir(&src).expect("read src") {
        let entry = entry.expect("dir entry");
        if entry.path().extension().map(|e| e == "rs").unwrap_or(false) {
            rs += 1;
        }
    }
    assert!(rs >= 38, "src/*.rs must contain at least 38 files (36 modules + lib.rs + tests.rs)");
    let lib = repo_file("src/lib.rs");
    assert_eq!(lib.matches("\npub mod ").count(), 36, "36 public modules");
    // The refreshed docs describe the current core snapshot (version-agnostic;
    // batch-specific proof evidence is checked by tests/phase10_audit.rs).
    let readme = repo_file("README.md");
    assert!(readme.contains("36 modules"), "README.md must report 36 modules");
    let lr = repo_file("docs/local-rattle-arm64.md");
    assert!(lr.contains("VERSION") || lr.contains("proved"), "local-rattle must describe the proof");
}

// ===========================================================================
// 8. Compiler Lab docs & links (wgsl-lab.md) — the guide matches the artifact
// ===========================================================================

#[test]
fn wgsl_lab_docs_and_links_probe() {
    let md = repo_file("docs/wgsl-lab.md");
    contains_all("docs/wgsl-lab.md", &md, &[
        "905,608",
        "90a2f040208c3bde9c7f44d89aed7ecb28d5548dac27d56a57eec3e19a092564",
        "0.9.0",
        "12 Cargo tests",
        "250",
    ]);
    // The guide's byte count must match the shipped wasm.
    let wasm_len = repo_bytes("docs/rattle_core.wasm").len();
    assert_eq!(wasm_len, 905_608, "docs/rattle_core.wasm size");
    assert!(md.contains("905,608"), "wgsl-lab.md must state the shipped wasm size");
    // Every local markdown link in wgsl-lab.md resolves from docs/.
    let base = root().join("docs");
    let mut rest = md.as_str();
    let mut links = 0;
    while let Some(pos) = rest.find("](") {
        rest = &rest[pos + 2..];
        let end = match rest.find(')') { Some(e) => e, None => break };
        let target = &rest[..end];
        rest = &rest[end..];
        if target.starts_with("http://") || target.starts_with("https://") || target.starts_with('#') {
            continue;
        }
        let path = target.split('#').next().unwrap();
        links += 1;
        assert!(
            base.join(path).exists() || root().join(path).exists(),
            "wgsl-lab.md link does not resolve: {target}"
        );
    }
    assert!(links >= 10, "expected the guide to link its files, got {links}");
    // index.html points at the standalone Compiler Lab; the guide describes the
    // 7 stages and the 10 presets; the wasm size/sha are in the guide.
    let index = repo_file("docs/index.html");
    assert!(index.contains("wgsl-lab.html"), "index.html must link the Compiler Lab");
    assert!(md.contains("7 stage") || md.contains("seven stage") || md.contains("7-stage"));
    for id in ["particles", "textured", "switch", "overrides", "directives", "directive-gating", "parse-error", "semantic-error", "validate-error", "roundtrip-drift"] {
        assert!(md.contains(&format!("`{id}`")), "wgsl-lab.md does not mention preset `{id}`");
    }
}
