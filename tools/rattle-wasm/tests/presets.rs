//! Regression tests for the WGSL Compiler Lab report builder and raw ABI.
//!
//! The preset sources are read straight out of `docs/wgsl-lab.js` so these
//! tests assert the exact shaders the page ships. `run_report` is the same
//! function behind the wasm `compile` export, so a passing test here plus the
//! headless-Chrome check in `tests/browser_check.py` covers both the native
//! and wasm builds of the report path.
//!
//! Run with:
//!   cargo test --manifest-path tools/rattle-wasm/Cargo.toml

use rattle_wasm::report::{run_report, run_summary};

const PRESET_IDS: [&str; 10] = [
    "particles",
    "textured",
    "switch",
    "overrides",
    "directives",
    "directive-gating",
    "parse-error",
    "semantic-error",
    "validate-error",
    "roundtrip-drift",
];

fn presets_js() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/wgsl-lab.js");
    std::fs::read_to_string(path).expect("read docs/wgsl-lab.js")
}

/// Pull one preset's WGSL source out of the JS preset array. The array entries
/// are written as `id: '<id>' ... source: `<wgsl>`, }` — no backticks appear
/// inside WGSL, so this is unambiguous.
fn preset_source(js: &str, id: &str) -> String {
    let marker = format!("id: '{}'", id);
    let pos = js
        .find(&marker)
        .unwrap_or_else(|| panic!("preset `{id}` not found in docs/wgsl-lab.js"));
    let rest = &js[pos..];
    let start_marker = "source: `";
    let start = rest
        .find(start_marker)
        .unwrap_or_else(|| panic!("preset `{id}` has no source"))
        + start_marker.len();
    let body = &rest[start..];
    let end = body
        .find("`,\n    },")
        .unwrap_or_else(|| panic!("preset `{id}` source has no closing marker"));
    body[..end].to_string()
}

fn report_for(id: &str, js: &str) -> String {
    run_report(&preset_source(js, id))
}

fn assert_has(haystack: &str, needle: &str, context: &str) {
    assert!(
        haystack.contains(needle),
        "{context}: expected to find `{needle}` in:\n{}",
        &haystack[..haystack.len().min(1200)]
    );
}

// ===========================================================================
// Preset extraction + report shape
// ===========================================================================

#[test]
fn all_ten_presets_are_extractable_from_the_page() {
    let js = presets_js();
    let mut total_bytes = 0;
    for id in PRESET_IDS {
        let source = preset_source(&js, id);
        assert!(source.len() > 120, "preset `{id}` is suspiciously short");
        assert!(
            !source.contains('`'),
            "preset `{id}` must not contain backticks (JS template literal)"
        );
        total_bytes += source.len();
    }
    assert!(total_bytes > 3000, "expected substantial preset sources");
}

#[test]
fn compiled_presets_report_all_seven_ok_stages_and_stable_roundtrip() {
    let js = presets_js();
    for id in ["particles", "textured", "switch", "overrides", "directives"] {
        let report = report_for(id, &js);
        let summary = run_summary(&preset_source(&js, id));
        assert_has(&report, "\"ok\":true", id);
        assert_has(&report, "\"roundtripStable\":true", id);
        assert_has(&report, "\"stable\":true", id);
        assert!(!report.contains("\"status\":\"error\""), "{id}: unexpected error stage");
        assert!(!report.contains("\"status\":\"skipped\""), "{id}: unexpected skipped stage");
        for stage in [
            "tokens", "ast", "semantics", "ir", "validation", "emit", "roundtrip",
        ] {
            let needle = format!("\"id\":\"{}\"", stage);
            assert_eq!(
                report.matches(&needle).count(),
                1,
                "{id}: stage `{stage}` should appear exactly once"
            );
        }
        assert_has(&report, "\"version\":\"0.9.0\"", id);
        assert_has(&report, "\"tokens\":[", id);
        assert_has(&report, "\"ast\":{", id);
        assert_has(&report, "\"semantics\":{", id);
        assert_has(&report, "\"ir\":{", id);
        assert_has(&report, "\"validation\":{", id);
        assert_has(&report, "\"emitted\":\"", id);
        assert_has(&report, "\"roundtrip\":{", id);
        assert!(summary.contains("status: COMPILED"), "{id}:\n{summary}");
        assert!(summary.contains("roundtrip: stable"), "{id}:\n{summary}");
    }
}

#[test]
fn presets_exercise_the_advertised_features() {
    let js = presets_js();
    let particles = report_for("particles", &js);
    assert_has(&particles, "@workgroup_size(8, 8, 1)", "particles emitted");
    assert_has(&particles, "arrayLength", "particles source/ast");
    assert_has(&particles, "\"entryPoints\":[", "particles semantics");
    assert_has(&particles, "\"structs\":[{", "particles semantics");

    let textured = report_for("textured", &js);
    assert_has(&textured, "\"stage\":\"vertex\"", "textured");
    assert_has(&textured, "\"stage\":\"fragment\"", "textured");
    assert_has(&textured, "textureSample", "textured");
    assert_has(&textured, "\"inputLocations\":[0,1]", "textured interface");

    let switch_report = report_for("switch", &js);
    assert_has(&switch_report, "\"tag\":\"Switch\"", "switch AST");
    assert_has(&switch_report, "\"tag\":\"Case\"", "switch AST");
    assert_has(&switch_report, "\"label\":\"default\"", "switch default case label");
    assert_has(&switch_report, "\"tag\":\"Block\"", "switch case bodies");

    let overrides = report_for("overrides", &js);
    assert_has(&overrides, "\"overrides\":[{", "overrides semantics");
    assert_has(&overrides, "\"id\":7", "overrides @id");
    assert_has(&overrides, "\"hasWorkgroupOverrides\":true", "overrides workgroup size");
    assert_has(&overrides, "@workgroup_size(WORKGROUP, 2, 1)", "overrides emitted");
}

// ===========================================================================
// Module directives (v0.8.0)
// ===========================================================================

#[test]
fn directives_are_serialized_and_round_trip_in_order() {
    let js = presets_js();
    let source = preset_source(&js, "directives");
    let report = report_for("directives", &js);
    let summary = run_summary(&source);

    assert_has(&report, "\"ok\":true", "directives");
    assert_has(&report, "\"roundtripStable\":true", "directives");
    assert_has(&report, "\"stable\":true", "directives");

    // AST: both directives appear before the function declaration.
    assert_has(&report, "\"kind\":\"directive.enable\"", "directives AST enable kind");
    assert_has(&report, "\"tag\":\"Enable\"", "directives AST enable tag");
    assert_has(&report, "\"kind\":\"directive.diagnostic\"", "directives AST diagnostic kind");
    assert_has(&report, "\"tag\":\"Diagnostic\"", "directives AST diagnostic tag");
    assert_has(&report, "enable primitive_index;", "directives AST detail");
    assert_has(
        &report,
        "severity off · diagnostic(off, derivative_uniformity);",
        "directives AST diagnostic detail",
    );
    assert_has(&report, "\"directives\":2", "directives summary count");
    assert_has(&report, "\"astNodes\":28,\"directives\":2", "directives AST count");

    // Semantics: directives + canonical enabled extensions.
    assert_has(
        &report,
        "\"directives\":[{\"kind\":\"enable\",\"name\":\"primitive_index\",\"severity\":null,\"rule\":null},{\"kind\":\"diagnostic\",\"name\":\"derivative_uniformity\",\"severity\":\"off\",\"rule\":\"derivative_uniformity\"}]",
        "directives semantics list",
    );
    assert_has(
        &report,
        "\"enabledExtensions\":[\"primitive_index\"]",
        "directives enabled extensions",
    );

    // IR: directives are carried through lowering (without spans).
    assert_has(
        &report,
        "\"directives\":[{\"kind\":\"enable\",\"name\":\"primitive_index\",\"severity\":null},{\"kind\":\"diagnostic\",\"name\":\"derivative_uniformity\",\"severity\":\"off\"}]",
        "directives IR list",
    );
    assert_has(
        &report,
        "\"enabledExtensions\":[\"primitive_index\"],\"requiredExtensions\":[]",
        "directives IR extension lists",
    );

    // Validation: the directive count and extension lists reach ModuleInfo.
    assert_has(
        &report,
        "\"directives\":2,\"enabledExtensions\":1,\"requiredExtensions\":0",
        "directives validation counts",
    );

    // Emission: directives precede declarations, in source order.
    assert_has(
        &report,
        "\"emitted\":\"enable primitive_index;\\ndiagnostic(off, derivative_uniformity);\\n@fragment fn fs(@builtin(primitive_index)",
        "directives emission order",
    );

    // The stage summaries surface the directive count.
    assert_has(
        &report,
        "\"summary\":\"2 directives · 1 item · 28 nodes\"",
        "directives AST summary",
    );
    assert_has(
        &report,
        "\"summary\":\"2 directives · 0 structs · 0 globals · 1 fn · 1 entry point\"",
        "directives semantics summary",
    );
    assert_has(
        &report,
        "\"summary\":\"2 directives · 2 types · 0 globals · 0 fns · 1 entry point\"",
        "directives IR summary",
    );
    assert_has(&report, "\"tag\":\"Param\"", "directives fragment parameter");
    assert_has(&report, "@builtin(primitive_index)", "directives primitive_index binding");

    assert!(summary.contains("status: COMPILED"), "{summary}");
    assert!(summary.contains("roundtrip: stable"), "{summary}");
}

#[test]
fn directive_gating_is_a_semantics_error_on_the_builtin_span() {
    let js = presets_js();
    let source = preset_source(&js, "directive-gating");
    let report = report_for("directive-gating", &js);
    let summary = run_summary(&source);

    assert_has(&report, "\"ok\":false", "directive-gating");
    assert_has(&report, "\"stage\":\"semantics\"", "directive-gating stage");
    assert_has(&report, "\"kind\":\"BuiltinRequiresExtension\"", "directive-gating kind");
    assert_has(&report, "\"line\":4,\"column\":7", "directive-gating span start");
    assert_has(&report, "\"endLine\":4,\"endColumn\":32", "directive-gating span end");
    assert_has(
        &report,
        "requires the `primitive_index` language extension",
        "directive-gating message",
    );
    assert_has(
        &report,
        "add `enable primitive_index;` to the module",
        "directive-gating fix hint",
    );
    assert_has(&report, "\"summary\":\"1 semantic error\"", "directive-gating stage summary");
    // The AST survives: the function is there, but no directive node exists.
    assert_has(&report, "\"ast\":{\"kind\":\"module\"", "directive-gating AST");
    assert_has(&report, "\"tag\":\"FunctionDecl\"", "directive-gating AST function");
    assert_has(&report, "@builtin(primitive_index)", "directive-gating AST param detail");
    assert!(
        !report.contains("\"tag\":\"Enable\""),
        "gating preset must not contain an Enable directive node"
    );
    assert!(
        !report.contains("\"kind\":\"directive.enable\""),
        "gating preset must not contain a directive node"
    );
    assert_has(&report, "\"semantics\":null", "directive-gating semantics null");
    assert_has(&report, "\"ir\":null", "directive-gating IR null");
    assert_has(&report, "\"validation\":null", "directive-gating validation null");
    assert_has(&report, "\"emitted\":null", "directive-gating emitted null");
    assert_has(
        &report,
        "\"id\":\"ir\",\"label\":\"IR\",\"tag\":\"LOWER\",\"method\":\"wgsl_lower::lower_module\",\"status\":\"skipped\"",
        "directive-gating IR skipped",
    );
    assert!(summary.contains("stage: semantics"), "{summary}");
    assert!(summary.contains("location: line 4, column 7"), "{summary}");
    assert!(summary.contains("BuiltinRequiresExtension"), "{summary}");
    assert!(summary.contains("semantic_errors: 1"), "{summary}");
}

// ===========================================================================
// Error paths: stage + message + line/column
// ===========================================================================

#[test]
fn parse_error_stops_at_the_ast_stage_with_line_13_column_5() {
    let js = presets_js();
    let report = report_for("parse-error", &js);
    let summary = run_summary(&preset_source(&js, "parse-error"));
    assert_has(&report, "\"ok\":false", "parse-error");
    assert_has(&report, "\"stage\":\"parse\"", "parse-error");
    assert_has(&report, "\"line\":13,\"column\":5", "parse-error");
    assert_has(&report, "\"kind\":\"UnexpectedToken\"", "parse-error");
    assert_has(&report, "expected `;`, found identifier `p`", "parse-error");
    assert_has(&report, "\"id\":\"tokens\",\"label\":\"Tokens\"", "parse-error stage list");
    // Tokens still succeeded; AST is the first failed stage; later stages are skipped.
    assert_has(
        &report,
        "\"id\":\"tokens\",\"label\":\"Tokens\",\"tag\":\"LEX\",\"method\":\"wgsl_lexer::lex\",\"status\":\"ok\"",
        "parse-error token stage",
    );
    assert_has(
        &report,
        "\"id\":\"ast\",\"label\":\"AST\",\"tag\":\"PARSE\",\"method\":\"wgsl_parser::parse_module\",\"status\":\"error\"",
        "parse-error ast stage",
    );
    assert_has(
        &report,
        "\"id\":\"semantics\",\"label\":\"Semantics\",\"tag\":\"CHECK\",\"method\":\"wgsl_semantics::SemanticProgram::check\",\"status\":\"skipped\"",
        "parse-error semantics stage",
    );
    assert_has(&report, "\"ast\":null", "parse-error has no AST");
    assert_has(&report, "\"semantics\":null", "parse-error has no semantic program");
    assert_has(&report, "\"roundtrip\":null", "parse-error has no roundtrip");
    assert!(summary.contains("stage: parse"), "{summary}");
    assert!(summary.contains("location: line 13, column 5"), "{summary}");
}

#[test]
fn semantic_error_reports_every_diagnostic_with_its_span() {
    let js = presets_js();
    let report = report_for("semantic-error", &js);
    let summary = run_summary(&preset_source(&js, "semantic-error"));
    assert_has(&report, "\"ok\":false", "semantic-error");
    assert_has(&report, "\"stage\":\"semantics\"", "semantic-error");
    assert_has(&report, "\"line\":13,\"column\":23", "semantic-error first span");
    assert_has(&report, "\"line\":14,\"column\":21", "semantic-error second span");
    assert_has(&report, "assignment: type mismatch: expected f32, found vec3<f32>", "semantic-error");
    assert_has(&report, "let initializer: type mismatch: expected i32, found abstract-float", "semantic-error");
    assert_has(&report, "\"kind\":\"TypeMismatch\"", "semantic-error");
    assert_has(&report, "\"status\":\"error\",\"summary\":\"2 semantic errors\"", "semantic-error stage summary");
    assert_has(
        &report,
        "\"id\":\"ast\",\"label\":\"AST\",\"tag\":\"PARSE\",\"method\":\"wgsl_parser::parse_module\",\"status\":\"ok\"",
        "semantic-error AST still ok",
    );
    assert_has(
        &report,
        "\"id\":\"ir\",\"label\":\"IR\",\"tag\":\"LOWER\",\"method\":\"wgsl_lower::lower_module\",\"status\":\"skipped\"",
        "semantic-error IR skipped",
    );
    // The AST survives a semantic failure and is still serialized.
    assert_has(&report, "\"ast\":{\"kind\":\"module\"", "semantic-error AST artifact");
    assert_has(&report, "\"semantics\":null", "semantic-error has no semantic program");
    assert!(summary.contains("stage: semantics"), "{summary}");
    assert!(summary.contains("semantic_errors: 2"), "{summary}");
    assert!(summary.contains("location: line 13, column 23"), "{summary}");
}

#[test]
fn validate_error_has_no_source_span_but_keeps_ir_and_context() {
    let js = presets_js();
    let report = report_for("validate-error", &js);
    let summary = run_summary(&preset_source(&js, "validate-error"));
    assert_has(&report, "\"ok\":false", "validate-error");
    assert_has(&report, "\"stage\":\"validate\"", "validate-error");
    assert_has(&report, "an exact sample level has the wrong scalar kind", "validate-error");
    assert_has(&report, "\"kind\":\"InvalidImageOperation\"", "validate-error");
    assert_has(&report, "\"hasSpan\":false", "validate-error has no span");
    assert_has(&report, "\"line\":null,\"column\":null", "validate-error line/column are null");
    assert_has(&report, "entry point `fs`", "validate-error context");
    assert_has(&report, "\"context\":\"entry point `fs` · expression #4 · operand #3\"", "validate-error context JSON");
    assert_has(
        &report,
        "\"id\":\"validation\",\"label\":\"Validate\",\"tag\":\"VALIDATE\",\"method\":\"naga_validate::validate_module\",\"status\":\"error\"",
        "validate-error stage status",
    );
    assert_has(
        &report,
        "\"id\":\"emit\",\"label\":\"Emit\",\"tag\":\"EMIT\",\"method\":\"wgsl_emit::emit_validated\",\"status\":\"skipped\"",
        "validate-error emit skipped",
    );
    // The IR and semantic program still made it into the report.
    assert_has(&report, "\"semantics\":{", "validate-error semantics");
    assert_has(&report, "\"ir\":{\"counts\"", "validate-error IR");
    assert_has(&report, "\"validation\":null", "validate-error validation info absent");
    assert_has(&report, "\"emitted\":null", "validate-error emitted null");
    assert!(summary.contains("stage: validate"), "{summary}");
    assert!(summary.contains("location: no source span (IR-level)"), "{summary}");
}

#[test]
fn roundtrip_drift_is_valid_but_not_textually_stable() {
    let js = presets_js();
    let report = report_for("roundtrip-drift", &js);
    let summary = run_summary(&preset_source(&js, "roundtrip-drift"));
    assert_has(&report, "\"ok\":true", "roundtrip-drift");
    assert_has(&report, "\"roundtripStable\":false", "roundtrip-drift summary");
    assert_has(&report, "\"stable\":false", "roundtrip-drift roundtrip");
    assert_has(
        &report,
        "\"id\":\"roundtrip\",\"label\":\"Round-trip\",\"tag\":\"VERIFY\",\"method\":\"wgsl_pipeline::roundtrip_wgsl\",\"status\":\"warn\"",
        "roundtrip-drift status",
    );
    // Both emissions are present and differ; both passes passed validation.
    assert_has(&report, "\"firstHash\":\"", "roundtrip-drift first hash");
    assert_has(&report, "\"secondHash\":\"", "roundtrip-drift second hash");
    assert_has(&report, "\"second\":\"var<private> x: i32 = 5i;", "roundtrip-drift pass 2");
    assert!(!report.contains("\"status\":\"error\""), "drift must not count as an error");
    assert!(summary.contains("status: COMPILED"), "{summary}");
    assert!(
        summary.contains("roundtrip: unstable (text differs; both passes valid)"),
        "{summary}"
    );
}

// ===========================================================================
// Raw wasm ABI (same export bodies the browser calls)
// ===========================================================================

#[test]
fn raw_alloc_compile_result_len_free_result_roundtrip() {
    let source = b"@compute @workgroup_size(1) fn main() {}";

    let input = rattle_wasm::alloc(source.len());
    assert!(!input.is_null(), "alloc returned null");
    unsafe {
        std::ptr::copy_nonoverlapping(source.as_ptr(), input, source.len());
    }
    let output = rattle_wasm::compile(input, source.len());
    rattle_wasm::dealloc(input, source.len());
    assert!(!output.is_null(), "compile returned null");

    let length = rattle_wasm::result_len();
    assert!(length > 1000, "report is too small: {length}");
    let bytes = unsafe { std::slice::from_raw_parts(output, length) };
    let text = std::str::from_utf8(bytes).expect("report is UTF-8");
    assert!(text.contains("\"ok\":true"));
    assert!(text.contains("\"version\":\"0.9.0\""));
    assert!(text.contains("\"emitted\":\"@compute @workgroup_size(1, 1, 1)"));
    assert!(text.contains("\"roundtripStable\":true"));
    rattle_wasm::free_result(output, length);

    // A second call replaces result_len(); the empty source is a valid module.
    let input = rattle_wasm::alloc(0);
    assert!(!input.is_null(), "alloc(0) should still return a valid pointer");
    let output = rattle_wasm::compile(input, 0);
    rattle_wasm::dealloc(input, 0);
    assert!(!output.is_null());
    let length = rattle_wasm::result_len();
    let bytes = unsafe { std::slice::from_raw_parts(output, length) };
    let text = std::str::from_utf8(bytes).expect("report is UTF-8");
    assert!(text.contains("\"ok\":true"));
    assert!(text.contains("\"tokens\":[]"));
    assert!(text.contains("\"emitted\":\"\""));
    rattle_wasm::free_result(output, length);
}

#[test]
fn raw_error_report_is_data_not_a_trap() {
    let source = b"@compute @workgroup_size(1) fn main() { let x: i32 = true; }";
    let input = rattle_wasm::alloc(source.len());
    unsafe {
        std::ptr::copy_nonoverlapping(source.as_ptr(), input, source.len());
    }
    let output = rattle_wasm::compile(input, source.len());
    rattle_wasm::dealloc(input, source.len());
    let length = rattle_wasm::result_len();
    let bytes = unsafe { std::slice::from_raw_parts(output, length) };
    let text = std::str::from_utf8(bytes).expect("report is UTF-8");
    assert!(text.contains("\"ok\":false"));
    assert!(text.contains("\"stage\":\"semantics\""));
    assert!(text.contains("\"line\":1,\"column\":54"));
    assert!(text.contains("\"kind\":\"TypeMismatch\""));
    rattle_wasm::free_result(output, length);
}

#[test]
fn version_is_exported_as_utf8_without_a_nul() {
    let length = rattle_wasm::version_len();
    let ptr = rattle_wasm::version_ptr();
    assert!(!ptr.is_null());
    let bytes = unsafe { std::slice::from_raw_parts(ptr, length) };
    assert_eq!(std::str::from_utf8(bytes).unwrap(), "0.9.0");
}
