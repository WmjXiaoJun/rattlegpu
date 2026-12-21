//! Independent auditor probes for phase-10 / v0.8.0: WGSL module directives
//! (`enable`, `requires`, `diagnostic`), extension-gated built-ins
//! (`primitive_index`, `clip_distances`, `linear_indexing`, `subgroups`), the
//! IR `Module::directives` + validator, and the v0.8.0 version discipline.
//!
//! Expectations come from the WGSL spec, the module headers and the
//! repository's versioning policy. Independent of the owner suites.

use wgpu_rattle::naga_ir::{
    DiagnosticSeverity as IrSev, Module as IrModule, ModuleDirective as IrDir,
    ModuleDirectiveKind as IrKind,
};
use wgpu_rattle::naga_validate::{validate_module, Capabilities, ValidationOptions};
use wgpu_rattle::wgsl_emit::{emit_module, EmitErrorKind};
use wgpu_rattle::wgsl_interface::{
    validate_shader_interface, InterfaceErrorKind, InterfaceValidationContext,
};
use wgpu_rattle::wgsl_lower::lower_module;
use wgpu_rattle::wgsl_parser::{
    parse_module, DiagnosticSeverity, Module as AstModule, ModuleDirectiveKind, ParseErrorKind,
};
use wgpu_rattle::wgsl_pipeline::{compile_wgsl, roundtrip_wgsl, PipelineStage};
use wgpu_rattle::wgsl_semantics::{check_module, SemanticError, SemanticErrorKind};

// ===========================================================================
// helpers
// ===========================================================================

fn parse_ok(source: &str) -> AstModule {
    match parse_module(source) {
        Ok(value) => value,
        Err(error) => panic!(
            "parse failed: {:?} {} (span {:?})\n{source}",
            error.kind, error.message, error.span
        ),
    }
}

fn parse_err(source: &str) -> (ParseErrorKind, String, usize, usize) {
    match parse_module(source) {
        Err(error) => (error.kind, error.message, error.span.start, error.span.end),
        Ok(_) => panic!("parse unexpectedly OK: {source}"),
    }
}

fn sem_errors(source: &str) -> Vec<SemanticError> {
    let ast = match parse_module(source) {
        Ok(ast) => ast,
        Err(e) => panic!("parse failed: {:?} {}\n{source}", e.kind, e.message),
    };
    match check_module(&ast) {
        Ok(_) => Vec::new(),
        Err(errors) => errors,
    }
}

fn sem_kinds(source: &str) -> Vec<SemanticErrorKind> {
    sem_errors(source).iter().map(|e| e.kind).collect()
}

fn sem_ok(source: &str) -> bool {
    sem_errors(source).is_empty()
}

fn iface_kind(source: &str) -> Option<&'static str> {
    let ast = parse_ok(source);
    match validate_shader_interface(&ast, &InterfaceValidationContext::default()) {
        Ok(_) => None,
        Err(e) => Some(match e.kind {
            InterfaceErrorKind::BuiltinRequiresExtension { .. } => "BuiltinRequiresExtension",
            InterfaceErrorKind::InvalidClipDistancesType => "InvalidClipDistancesType",
            InterfaceErrorKind::BuiltinNotAvailable { .. } => "BuiltinNotAvailable",
            InterfaceErrorKind::InvalidBuiltinType { .. } => "InvalidBuiltinType",
            InterfaceErrorKind::MissingVertexPosition => "MissingVertexPosition",
            _ => "Other",
        }),
    }
}

fn ir_for(source: &str) -> IrModule {
    let ast = parse_ok(source);
    let sem = check_module(&ast).expect("semantics");
    lower_module(&ast, &sem).expect("lower")
}

fn dir_summary(module: &IrModule) -> String {
    let mut s = String::new();
    let mut i = 0;
    while i < module.directives.len() {
        let d = &module.directives[i];
        s.push_str(&format!("{:?}:{}:{:?};", d.kind, d.name, d.severity));
        i += 1;
    }
    s
}

fn compile_ok(source: &str) -> wgpu_rattle::wgsl_pipeline::Compilation {
    match compile_wgsl(source) {
        Ok(c) => c,
        Err(e) => panic!("compile_wgsl failed at {:?}: {}\n{source}", e.stage, e.message),
    }
}

fn assert_stable(label: &str, source: &str) {
    let rt = match roundtrip_wgsl(source) {
        Ok(rt) => rt,
        Err(e) => panic!("{label}: roundtrip failed at {:?}: {}", e.stage, e.message),
    };
    assert!(
        rt.wgsl_stable(),
        "{label}: emission unstable\nFIRST:\n{}\nSECOND:\n{}",
        rt.first.wgsl, rt.second.wgsl
    );
    assert_eq!(
        dir_summary(&rt.first.module),
        dir_summary(&rt.second.module),
        "{label}: IR directives changed across the round trip"
    );
    let third = compile_ok(rt.second.wgsl.as_str());
    assert_eq!(rt.second.wgsl, third.wgsl, "{label}: second emission is not a fixed point");
}

// ===========================================================================
// 1. Parser: directive grammar, AST fields and spans
// ===========================================================================

#[test]
fn directive_parser_forms_probe() {
    // enable / requires: one entry per name, list order, whole-directive span
    // and per-name span.
    let src = "enable f16, clip_distances; fn f() {}";
    let m = parse_ok(src);
    assert_eq!(m.directives.len(), 2);
    for d in &m.directives {
        assert_eq!(d.kind, ModuleDirectiveKind::Enable);
        assert_eq!(d.severity, None);
        assert_eq!(d.rule, None);
        assert_eq!(src.get(d.span.start..d.span.end), Some("enable f16, clip_distances;"));
    }
    assert_eq!(src.get(m.directives[0].name_span.start..m.directives[0].name_span.end), Some("f16"));
    assert_eq!(
        src.get(m.directives[1].name_span.start..m.directives[1].name_span.end),
        Some("clip_distances")
    );

    // trailing comma; optional trailing comma in a diagnostic directive
    let m = parse_ok("enable f16,; fn f() {}");
    assert_eq!(m.directives.len(), 1);
    let m = parse_ok("diagnostic(off, derivative_uniformity,); fn f() {}");
    assert_eq!(m.directives.len(), 1);

    // diagnostic: severity, rule, rule name span, severity span, rule field.
    let src = "diagnostic(warning, myns.rule); fn f() {}";
    let m = parse_ok(src);
    let d = &m.directives[0];
    assert_eq!(d.kind, ModuleDirectiveKind::Diagnostic);
    assert_eq!(d.severity, Some(DiagnosticSeverity::Warning));
    assert_eq!(d.name, "myns.rule");
    assert_eq!(d.rule.as_deref(), Some("myns.rule"));
    assert_eq!(src.get(d.span.start..d.span.end), Some("diagnostic(warning, myns.rule);"));
    assert_eq!(src.get(d.name_span.start..d.name_span.end), Some("myns.rule"));
    let ss = d.severity_span.expect("severity span");
    assert_eq!(src.get(ss.start..ss.end), Some("warning"));
    assert_eq!(d.diagnostic_rule(), Some("myns.rule"));
    assert_eq!(d.diagnostic_severity(), Some(DiagnosticSeverity::Warning));

    // All four severities parse to the matching enum value.
    for (name, expected) in [
        ("error", DiagnosticSeverity::Error),
        ("warning", DiagnosticSeverity::Warning),
        ("info", DiagnosticSeverity::Info),
        ("off", DiagnosticSeverity::Off),
    ] {
        let m = parse_ok(&format!("diagnostic({name}, derivative_uniformity); fn f() {{}}"));
        assert_eq!(m.directives[0].severity, Some(expected), "severity {name}");
        assert_eq!(expected.as_str(), name);
    }
    // standard rules and a namespaced rule all parse
    for rule in ["derivative_uniformity", "subgroup_uniformity", "myns.rule"] {
        let m = parse_ok(&format!("diagnostic(off, {rule}); fn f() {{}}"));
        assert_eq!(m.directives[0].name, rule);
    }

    // requires + language extension list
    let m = parse_ok(
        "requires packed_4x8_integer_dot_product, unrestricted_pointer_parameters, pointer_composite_access, readonly_and_readwrite_storage_textures; fn f() {}",
    );
    assert_eq!(m.directives.len(), 4);
    for d in &m.directives {
        assert_eq!(d.kind, ModuleDirectiveKind::Requires);
    }
    assert_eq!(m.directives[0].name, "packed_4x8_integer_dot_product");

    // Source order is preserved across directive kinds.
    let m = parse_ok(
        "diagnostic(off, derivative_uniformity); requires packed_4x8_integer_dot_product; enable f16; diagnostic(warning, myns.rule); fn f() {}",
    );
    let kinds: Vec<ModuleDirectiveKind> = m.directives.iter().map(|d| d.kind).collect();
    assert_eq!(kinds, [
        ModuleDirectiveKind::Diagnostic,
        ModuleDirectiveKind::Requires,
        ModuleDirectiveKind::Enable,
        ModuleDirectiveKind::Diagnostic,
    ]);
    assert_eq!(m.directives[1].name, "packed_4x8_integer_dot_product");

    // Lenient aliases: hyphenated feature-style spellings are joined into one
    // name; the source spelling is kept in the AST.
    let m = parse_ok("enable primitive-index, shader-f16; fn f() {}");
    assert_eq!(m.directives[0].name, "primitive-index");
    assert_eq!(m.directives[1].name, "shader-f16");
    let m = parse_ok("requires unrestricted-pointer-parameters; fn f() {}");
    assert_eq!(m.directives[0].name, "unrestricted-pointer-parameters");

    // Context-dependent names may be spelled like keywords / reserved words.
    let m = parse_ok("enable alias; fn f() {}");
    assert_eq!(m.directives[0].name, "alias");

    // Directives may be separated by comments and empty `;` statements; a
    // directive may precede a const_assert.
    let m = parse_ok("enable f16; // hi\n/* x */ requires packed_4x8_integer_dot_product;\n; fn f() {}");
    assert_eq!(m.directives.len(), 2);
    let m = parse_ok("diagnostic(off, derivative_uniformity); const_assert true; fn f() {}");
    assert_eq!(m.directives.len(), 1);
    let m = parse_ok("; enable f16; fn f() {}");
    assert_eq!(m.directives.len(), 1);

    // No directives: empty module and a module with ordinary declarations.
    assert_eq!(parse_ok("").directives.len(), 0);
    assert_eq!(parse_ok("fn f() {}").directives.len(), 0);
    // An `@diagnostic(...)` *attribute* is a generic attribute, not a module
    // directive (documented: stored with no effect).
    let m = parse_ok("@diagnostic(off, derivative_uniformity) fn f() {}");
    assert_eq!(m.directives.len(), 0);
    assert_eq!(m.find_function("f").unwrap().attributes.len(), 1);

    // A directive list with a trailing comma before `;` still has one entry
    // per name.
    let m = parse_ok("enable f16, clip_distances,; fn f() {}");
    assert_eq!(m.directives.len(), 2);
}

#[test]
fn directive_parser_errors_probe() {
    // (label, source, expected kind, text at the error span)
    let cases: [(&str, &str, ParseErrorKind, &str); 16] = [
        ("enable_empty", "enable; fn f() {}", ParseErrorKind::ExpectedIdentifier, ";"),
        ("enable_comma_first", "enable , f16; fn f() {}", ParseErrorKind::ExpectedIdentifier, ","),
        ("enable_no_semi", "enable f16 fn f() {}", ParseErrorKind::UnexpectedToken, "fn"),
        ("enable_number", "enable 1; fn f() {}", ParseErrorKind::ExpectedIdentifier, "1"),
        ("requires_empty", "requires; fn f() {}", ParseErrorKind::ExpectedIdentifier, ";"),
        ("after_fn", "fn f() {} enable f16;", ParseErrorKind::MisplacedDirective, "enable"),
        ("after_const_assert", "const_assert true; enable f16;", ParseErrorKind::MisplacedDirective, "enable"),
        ("after_struct", "struct S { a: i32 } enable f16;", ParseErrorKind::MisplacedDirective, "enable"),
        ("after_attr", "@id(0) enable f16;", ParseErrorKind::MisplacedDirective, "enable"),
        ("after_attr_fn", "@id(0) fn f() {} enable f16;", ParseErrorKind::MisplacedDirective, "enable"),
        ("bad_severity", "diagnostic(fatal, derivative_uniformity); fn f() {}", ParseErrorKind::InvalidModuleDirective, "fatal"),
        ("missing_comma_severity", "diagnostic(derivative_uniformity); fn f() {}", ParseErrorKind::InvalidModuleDirective, "derivative_uniformity"),
        ("three_segment_rule", "diagnostic(off, a.b.c); fn f() {}", ParseErrorKind::UnexpectedToken, "."),
        ("leading_dot", "diagnostic(off, .b); fn f() {}", ParseErrorKind::ExpectedIdentifier, "."),
        ("missing_paren", "diagnostic(off, derivative_uniformity; fn f() {}", ParseErrorKind::UnexpectedToken, ";"),
        ("empty_rule_list", "diagnostic(off); fn f() {}", ParseErrorKind::UnexpectedToken, ")"),
    ];
    for (label, src, kind, text) in cases {
        let (got_kind, message, start, end) = parse_err(src);
        assert_eq!(got_kind, kind, "{label}: error kind ({message})");
        assert_eq!(src.get(start..end), Some(text), "{label}: error span text");
        assert!(!message.is_empty(), "{label}: empty message");
    }

    // Trailing comma is fine; extra junk after it is not.
    assert!(parse_module("diagnostic(off, derivative_uniformity,); fn f() {}").is_ok());
    let (kind, _, start, end) = parse_err("diagnostic(off, derivative_uniformity, extra); fn f() {}");
    assert_eq!(kind, ParseErrorKind::UnexpectedToken);
    assert_eq!("diagnostic(off, derivative_uniformity, extra); fn f() {}".get(start..end), Some("extra"));

    // `@diagnostic` on a statement is not supported (parser: attributes on
    // statements are a documented omission) — it is a parse error, not a
    // directive.
    let src = "fu fn f() { @diagnostic(off, derivative_uniformity) { } }";
    assert!(parse_module(src).is_err());
    let src = "fn f() { @diagnostic(off, derivative_uniformity) { } }";
    assert!(parse_module(src).is_err());

    // Duplicate directives are syntactically fine (semantics rejects them).
    assert!(parse_module("enable f16; enable f16; fn f() {}").is_ok());
    assert!(parse_module("enable primitive_index, primitive-index; fn f() {}").is_ok());

    // Missing `enable` / `requires` name at end of input.
    let (kind, _, start, _end) = parse_err("enable f16, ");
    assert!(matches!(kind, ParseErrorKind::UnexpectedEndOfInput | ParseErrorKind::ExpectedIdentifier));
    assert_eq!(start, 12);

    // An identifier that merely starts with an extension name is a different
    // (unknown) extension, not a prefix match.
    let m = parse_ok("enable f16x; fn f() {}");
    assert_eq!(m.directives[0].name, "f16x");
}

// ===========================================================================
// 2. Semantics: names, duplicates, conflicts, diagnostics, gated built-ins
// ===========================================================================

#[test]
fn directive_semantics_rules_probe() {
    // Valid: all five enable-extensions + the extra registry names; canonical
    // sets and the query helpers.
    let src = "enable primitive_index, clip_distances, linear_indexing, subgroups, f16, f64, dual_source_blending; requires packed_4x8_integer_dot_product; diagnostic(off, derivative_uniformity); fn f() {}";
    let ast = parse_ok(src);
    let program = check_module(&ast).expect("valid directive module");
    assert_eq!(program.enabled_extensions, [
        "primitive_index", "clip_distances", "linear_indexing", "subgroups", "f16", "f64",
        "dual_source_blending",
    ]);
    assert_eq!(program.required_extensions, ["packed_4x8_integer_dot_product"]);
    assert!(program.is_extension_enabled("primitive_index"));
    assert!(!program.is_extension_enabled("subgroups_and_more"));
    assert!(program.is_extension_required("packed_4x8_integer_dot_product"));
    assert_eq!(program.directives.len(), 9);
    assert_eq!(program.directives[0].kind, ModuleDirectiveKind::Enable);

    // Aliases are canonicalized in the exposed sets and the query helpers.
    let src = "enable primitive-index, shader-f16; requires packed_4x8_integer_dot_product; diagnostic(info, myns.rule); fn f() {}";
    let program = check_module(&parse_ok(src)).expect("alias module");
    assert_eq!(program.enabled_extensions, ["primitive_index", "f16"]);
    assert!(program.is_extension_enabled("primitive_index"));
    assert!(program.is_extension_enabled("f16"));
    assert_eq!(program.required_extensions, ["packed_4x8_integer_dot_product"]);
    // Source spelling is preserved in the directives themselves.
    assert_eq!(program.directives[0].name, "primitive-index");

    // All four language extensions in `requires`.
    assert!(sem_ok("requires packed_4x8_integer_dot_product, unrestricted_pointer_parameters, pointer_composite_access, readonly_and_readwrite_storage_textures; fn f() {}"));

    // Diagnostic directives: standard rules, namespaced rules, repeated rules.
    assert!(sem_ok("diagnostic(off, derivative_uniformity); diagnostic(error, derivative_uniformity); diagnostic(warning, subgroup_uniformity); diagnostic(info, myns.rule); fn f() {}"));
    // Duplicate diagnostic directives are allowed (documented: they have no
    // effect in this subset).
    assert!(sem_errors("diagnostic(off, derivative_uniformity); diagnostic(warning, derivative_uniformity);").is_empty());

    // A module may consist of directives only, and an empty module is valid.
    assert!(sem_ok("enable f16;"));
    assert!(sem_ok("diagnostic(off, derivative_uniformity);"));
    assert!(sem_ok(""));

    // Documented deviations: either directive accepts any known extension name,
    // and extension scalar types are not gated on `enable`.
    assert!(sem_ok("enable packed_4x8_integer_dot_product; fn f() {}"));
    assert!(sem_ok("requires f16; fn f() {}"));
    assert!(sem_ok("fn f() { var x: f16; }"));
    assert!(sem_ok("fn f() { var x: f64; }"));
    assert!(sem_ok("fn f() { var x: i64; }"));
    assert!(sem_ok("fn f() { var x: u64; }"));

    // Errors and their spans (the name token of the offending directive).
    let e = sem_errors("enable nope; fn f() {}");
    assert_eq!(e[0].kind, SemanticErrorKind::UnknownExtension);
    let src = "enable nope; fn f() {}";
    assert_eq!(src.get(e[0].span.start..e[0].span.end), Some("nope"));
    assert_eq!(sem_kinds("requires nope; fn f() {}"), [SemanticErrorKind::UnknownExtension]);
    assert_eq!(sem_kinds("enable F16; fn f() {}"), [SemanticErrorKind::UnknownExtension]);

    let src = "enable f16; enable f16; fn f() {}";
    let e = sem_errors(src);
    assert_eq!(e[0].kind, SemanticErrorKind::DuplicateExtensionDirective);
    assert_eq!(src.get(e[0].span.start..e[0].span.end), Some("f16"));
    // Alias duplicate: `enable f16; enable shader-f16;`.
    let src = "enable f16; enable shader-f16; fn f() {}";
    let e = sem_errors(src);
    assert_eq!(e[0].kind, SemanticErrorKind::DuplicateExtensionDirective);
    assert_eq!(src.get(e[0].span.start..e[0].span.end), Some("shader-f16"));
    // Duplicate inside one comma list.
    let e = sem_errors("enable f16, f16; fn f() {}");
    assert_eq!(e[0].kind, SemanticErrorKind::DuplicateExtensionDirective);
    assert_eq!(e[0].span.start, 12);
    // Duplicate `requires`.
    let e = sem_errors("requires f16; requires f16; fn f() {}");
    assert_eq!(e[0].kind, SemanticErrorKind::DuplicateExtensionDirective);
    // Conflicting enable/requires, both orders; span is the second name.
    for src in ["enable f16; requires f16; fn f() {}", "requires f16; enable f16; fn f() {}"] {
        let e = sem_errors(src);
        assert_eq!(e[0].kind, SemanticErrorKind::ConflictingExtensionDirectives, "{src}");
        assert_eq!(src.get(e[0].span.start..e[0].span.end), Some("f16"));
    }
    // Alias vs canonical is a conflict too.
    assert_eq!(
        sem_kinds("enable primitive_index; requires primitive-index; fn f() {}"),
        [SemanticErrorKind::ConflictingExtensionDirectives]
    );
    // Invalid diagnostic rule (and case-sensitive rule names).
    let src = "diagnostic(off, not_a_rule); fn f() {}";
    let e = sem_errors(src);
    assert_eq!(e[0].kind, SemanticErrorKind::InvalidDiagnosticDirective);
    assert_eq!(src.get(e[0].span.start..e[0].span.end), Some("not_a_rule"));
    assert_eq!(sem_kinds("diagnostic(off, Derivative_Uniformity); fn f() {}"), [SemanticErrorKind::InvalidDiagnosticDirective]);

    // Multiple independent errors are all collected and sorted by span.
    let kinds = sem_kinds("enable nope; enable f16; enable f16; fn f() {}");
    assert_eq!(kinds, [SemanticErrorKind::UnknownExtension, SemanticErrorKind::DuplicateExtensionDirective]);
    let kinds = sem_kinds("diagnostic(off, bad_rule); enable nope; fn f() {}");
    assert_eq!(kinds.len(), 2);
    assert_eq!(kinds[0], SemanticErrorKind::InvalidDiagnosticDirective);
    assert_eq!(kinds[1], SemanticErrorKind::UnknownExtension);

    // The module-level `diagnostic` directive has no filtering effect (there is
    // no uniformity analysis); e.g. an off directive changes nothing else.
    assert!(sem_ok("diagnostic(off, derivative_uniformity); fn f() { var x: i32 = 1; }"));
}

#[test]
fn builtin_gating_semantics_probe() {
    // Without the matching `enable`, extension-only builtins are rejected with
    // BuiltinRequiresExtension at the @builtin(...) attribute span.
    let pi = "@fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    let e = sem_errors(pi);
    assert_eq!(e[0].kind, SemanticErrorKind::BuiltinRequiresExtension);
    assert_eq!(pi.get(e[0].span.start..e[0].span.end), Some("@builtin(primitive_index)"));
    assert!(e[0].message.contains("primitive_index"));
    assert!(sem_ok(&format!("enable primitive_index; {pi}")));
    // Alias spelling enables it too.
    assert!(sem_ok(&format!("enable primitive-index; {pi}")));
    // A different extension does not, and `requires` never enables functionality.
    assert_eq!(sem_kinds(&format!("enable clip_distances; {pi}")), [SemanticErrorKind::BuiltinRequiresExtension]);
    assert_eq!(sem_kinds(&format!("enable f16; {pi}")), [SemanticErrorKind::BuiltinRequiresExtension]);
    assert_eq!(sem_kinds(&format!("requires primitive_index; {pi}")), [SemanticErrorKind::BuiltinRequiresExtension]);

    // primitive_index through a struct member is gated too (the semantic layer
    // inspects every @builtin attribute, including unused struct members).
    let pin = "struct In { @builtin(primitive_index) p: u32 } @fragment fn fs(i: In) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    assert_eq!(sem_kinds(pin), [SemanticErrorKind::BuiltinRequiresExtension]);
    assert!(sem_ok(&format!("enable primitive_index; {pin}")));
    assert_eq!(
        sem_kinds("struct S { @builtin(clip_distances) d: array<f32, 2> } fn f() {}"),
        [SemanticErrorKind::BuiltinRequiresExtension]
    );

    // linear_indexing builtins.
    for b in ["global_invocation_index", "workgroup_index"] {
        let src = format!("@compute @workgroup_size(1) fn cs(@builtin({b}) i: u32) {{}}");
        assert_eq!(sem_kinds(&src), [SemanticErrorKind::BuiltinRequiresExtension], "{b} ungated");
        assert!(sem_ok(&format!("enable linear_indexing; {src}")), "{b} gated");
    }
    // subgroups builtins.
    let sg = "enable subgroups; @compute @workgroup_size(1) fn cs(@builtin(subgroup_size) s: u32, @builtin(subgroup_invocation_id) i: u32, @builtin(subgroup_id) g: u32, @builtin(num_subgroups) n: u32) {}";
    assert!(sem_ok(sg));
    for b in ["subgroup_size", "subgroup_invocation_id", "subgroup_id", "num_subgroups"] {
        let src = format!("@compute @workgroup_size(1) fn cs(@builtin({b}) i: u32) {{}}");
        assert_eq!(sem_kinds(&src), [SemanticErrorKind::BuiltinRequiresExtension], "{b} ungated");
        assert!(sem_ok(&format!("enable subgroups; {src}")), "{b} gated");
    }
    // clip_distances.
    let clip = "struct Out { @builtin(position) pos: vec4<f32>, @builtin(clip_distances) cd: array<f32, 2> } @vertex fn vs() -> Out { var o: Out; return o; }";
    assert_eq!(sem_kinds(clip), [SemanticErrorKind::BuiltinRequiresExtension]);
    assert!(sem_ok(&format!("enable clip_distances; {clip}")));

    // Core built-ins still work without any directive.
    assert!(sem_ok("@fragment fn fs(@builtin(front_facing) f: bool) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"));
    assert!(sem_ok("@compute @workgroup_size(1) fn cs(@builtin(local_invocation_index) i: u32) {}"));
    // `enable primitive_index` does not enable the other extensions.
    assert_eq!(
        sem_kinds("enable primitive_index; @compute @workgroup_size(1) fn cs(@builtin(global_invocation_index) i: u32) {}"),
        [SemanticErrorKind::BuiltinRequiresExtension]
    );
}

// ===========================================================================
// 3. Interface: gated builtins, stage/direction/type rules
// ===========================================================================

#[test]
fn builtin_gating_interface_probe() {
    let pi = "@fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    // Phase-5 F3 fix: primitive_index is now gated (not a core builtin).
    assert_eq!(iface_kind(pi), Some("BuiltinRequiresExtension"));
    assert!(iface_kind(&format!("enable primitive_index; {pi}")).is_none());
    assert!(iface_kind(&format!("enable primitive-index; {pi}")).is_none());
    assert_eq!(iface_kind(&format!("enable clip_distances; {pi}")), Some("BuiltinRequiresExtension"));
    assert_eq!(iface_kind(&format!("requires primitive_index; {pi}")), Some("BuiltinRequiresExtension"));
    // Stage / direction / type rules still apply after enabling.
    assert_eq!(
        iface_kind("enable primitive_index; @vertex fn vs(@builtin(primitive_index) p: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }"),
        Some("BuiltinNotAvailable")
    );
    assert_eq!(
        iface_kind("enable primitive_index; @fragment fn fs(@builtin(primitive_index) p: vec2<u32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"),
        Some("InvalidBuiltinType")
    );
    // Through a struct argument.
    let pin = "struct In { @builtin(primitive_index) p: u32 } @fragment fn fs(i: In) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    assert_eq!(iface_kind(pin), Some("BuiltinRequiresExtension"));
    assert!(iface_kind(&format!("enable primitive_index; {pin}")).is_none());

    // linear_indexing builtins: gated, compute input, u32.
    for b in ["global_invocation_index", "workgroup_index"] {
        let src = format!("@compute @workgroup_size(1) fn cs(@builtin({b}) i: u32) {{}}");
        assert_eq!(iface_kind(&src), Some("BuiltinRequiresExtension"), "{b}");
        assert!(iface_kind(&format!("enable linear_indexing; {src}")).is_none());
        assert_eq!(
            iface_kind(&format!("enable linear_indexing; @fragment fn fs(@builtin({b}) i: u32) -> @location(0) vec4<f32> {{ return vec4<f32>(0.0); }}")),
            Some("BuiltinNotAvailable"),
            "{b} stage"
        );
    }

    // subgroups builtins: gated; stage rules (subgroup_size / invocation_id also
    // in fragment; subgroup_id / num_subgroups compute only).
    for b in ["subgroup_size", "subgroup_invocation_id", "subgroup_id", "num_subgroups"] {
        let src = format!("@compute @workgroup_size(1) fn cs(@builtin({b}) i: u32) {{}}");
        assert_eq!(iface_kind(&src), Some("BuiltinRequiresExtension"), "{b}");
        assert!(iface_kind(&format!("enable subgroups; {src}")).is_none());
    }
    assert_eq!(
        iface_kind("enable subgroups; @fragment fn fs(@builtin(subgroup_invocation_id) i: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"),
        None
    );
    assert_eq!(
        iface_kind("enable subgroups; @fragment fn fs(@builtin(subgroup_id) i: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"),
        Some("BuiltinNotAvailable")
    );

    // clip_distances: gated; must be a fixed-size `array<f32, N>` with N > 0 as
    // a vertex output.
    let out = |ty: &str| format!(
        "enable clip_distances; struct Out {{ @builtin(position) pos: vec4<f32>, @builtin(clip_distances) cd: {ty} }} @vertex fn vs() -> Out {{ var o: Out; return o; }}"
    );
    let no_enable = "struct Out { @builtin(position) pos: vec4<f32>, @builtin(clip_distances) cd: array<f32, 2> } @vertex fn vs() -> Out { var o: Out; return o; }";
    assert_eq!(iface_kind(no_enable), Some("BuiltinRequiresExtension"));
    for good in ["array<f32, 1>", "array<f32, 2>", "array<f32, 3>"] {
        assert!(iface_kind(&out(good)).is_none());
    }
    for bad in ["array<f32>", "array<i32, 2>", "array<f32, 0>", "vec4<f32>", "f32"] {
        assert_eq!(iface_kind(&out(bad)), Some("InvalidClipDistancesType"), "clip type {bad}");
    }
    assert_eq!(
        iface_kind("enable clip_distances; @fragment fn fs(@builtin(clip_distances) cd: array<f32, 2>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"),
        Some("BuiltinNotAvailable")
    );
    assert_eq!(
        iface_kind("enable clip_distances; @vertex fn vs() -> @builtin(clip_distances) array<f32, 2> { return array<f32, 2>(0.0, 0.0); }"),
        Some("MissingVertexPosition")
    );

    // Scalar extension types remain ungated in interface IO (documented).
    assert_eq!(
        iface_kind("@fragment fn fs(@location(0) x: f16) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"),
        None
    );
}

#[test]
fn documented_omissions_probe() {
    // `@blend_src` is NOT gated on `enable dual_source_blending` in this slice
    // (documented interface omission).
    let bs = "struct Out { @location(0) @blend_src(0) a: vec4<f32>, @location(0) @blend_src(1) b: vec4<f32> } @fragment fn fs() -> Out { var o: Out; return o; }";
    assert!(iface_kind(bs).is_none());
    assert!(iface_kind(&format!("enable dual_source_blending; {bs}")).is_none());

    // `@diagnostic(...)` as a function attribute is stored as a generic
    // attribute with no semantic effect; the module-level directive is the
    // supported form. (The attribute is not re-emitted; see the report.)
    let src = "@diagnostic(off, derivative_uniformity) @compute @workgroup_size(1) fn cs() {}";
    let ast = parse_ok(src);
    assert_eq!(ast.directives.len(), 0);
    let rt = roundtrip_wgsl(src).expect("attribute module compiles");
    assert!(rt.wgsl_stable());
    assert!(!rt.first.wgsl.contains("diagnostic"), "attribute is dropped by emission (documented INFO)");
    assert!(rt.first.wgsl.contains("@compute"));
    assert!(rt.first.module.directives.is_empty());

    // A module with a duplicate `enable` is rejected (documented stricter than
    // WGSL, which permits redundant enable directives).
    assert_eq!(sem_kinds("enable f16; enable f16; fn f() {}"), [SemanticErrorKind::DuplicateExtensionDirective]);
    // Any known extension is accepted in either directive (documented broader
    // than WGSL's disjoint enable-/language-extension sets).
    assert!(sem_ok("enable packed_4x8_integer_dot_product; fn f() {}"));
    assert!(sem_ok("requires f16; fn f() {}"));
}

// ===========================================================================
// 4. Lowering, IR directives, validator
// ===========================================================================

#[test]
fn directive_lowering_ir_probe() {
    // AST directives are copied to the IR in order; aliases keep their source
    // spelling; a comma list becomes one directive per name.
    let m = ir_for("enable f16, clip_distances; requires packed_4x8_integer_dot_product; diagnostic(warning, myns.rule); fn f() {}");
    assert_eq!(dir_summary(&m), "Enable:f16:None;Enable:clip_distances:None;Requires:packed_4x8_integer_dot_product:None;Diagnostic:myns.rule:Some(Warning);");
    assert_eq!(m.enabled_extensions(), ["f16", "clip_distances"]);
    assert_eq!(m.required_extensions(), ["packed_4x8_integer_dot_product"]);
    assert!(m.is_extension_enabled("clip_distances"));

    let m = ir_for("enable primitive-index, shader-f16; fn f() {}");
    assert_eq!(m.directives[0].name, "primitive-index"); // source spelling kept
    assert_eq!(m.directives[1].name, "shader-f16");
    assert_eq!(m.enabled_extensions(), ["primitive_index", "f16"]); // canonical set
    assert!(m.is_extension_enabled("primitive_index"));
    assert!(m.is_extension_enabled("f16"));

    // Severity mapping for all four values.
    for (name, expected) in [
        ("error", IrSev::Error),
        ("warning", IrSev::Warning),
        ("info", IrSev::Info),
        ("off", IrSev::Off),
    ] {
        let m = ir_for(&format!("diagnostic({name}, derivative_uniformity); fn f() {{}}"));
        assert_eq!(m.directives[0].severity, Some(expected));
        assert_eq!(m.directives[0].kind, IrKind::Diagnostic);
    }

    // Validator: ModuleInfo carries the canonical enabled/required sets.
    let m = ir_for("enable primitive-index, f16; requires packed_4x8_integer_dot_product; fn f() {}");
    let info = validate_module(&m, &ValidationOptions::default()).expect("valid directives");
    assert_eq!(info.enabled_extensions, ["primitive_index", "f16"]);
    assert_eq!(info.required_extensions, ["packed_4x8_integer_dot_product"]);

    // Extension-gated builtins lower to the matching IR BuiltIn variants.
    use wgpu_rattle::naga_ir::Binding;
    let m = ir_for("enable primitive_index; @fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }");
    assert!(matches!(m.entry_points[0].function.arguments[0].binding, Some(Binding::BuiltIn(_))));
    assert_eq!(
        format!("{:?}", m.entry_points[0].function.arguments[0].binding),
        "Some(BuiltIn(PrimitiveIndex))"
    );
    let m = ir_for("enable linear_indexing; @compute @workgroup_size(1) fn cs(@builtin(global_invocation_index) i: u32, @builtin(workgroup_index) w: u32) {}");
    assert_eq!(format!("{:?}", m.entry_points[0].function.arguments[0].binding), "Some(BuiltIn(GlobalInvocationIndex))");
    assert_eq!(format!("{:?}", m.entry_points[0].function.arguments[1].binding), "Some(BuiltIn(WorkgroupIndex))");
    let m = ir_for("enable subgroups; @compute @workgroup_size(1) fn cs(@builtin(subgroup_size) s: u32, @builtin(subgroup_invocation_id) i: u32, @builtin(subgroup_id) g: u32, @builtin(num_subgroups) n: u32) {}");
    for (i, name) in ["SubgroupSize", "SubgroupInvocationId", "SubgroupId", "NumSubgroups"].iter().enumerate() {
        assert_eq!(
            format!("{:?}", m.entry_points[0].function.arguments[i].binding),
            format!("Some(BuiltIn({name}))")
        );
    }
}

#[test]
fn validator_directives_probe() {
    let base = ir_for("enable f16; @compute @workgroup_size(1) fn cs() {}");
    let kind = |m: &IrModule| match validate_module(m, &ValidationOptions::default()) {
        Ok(_) => None,
        Err(e) => Some(e.kind),
    };
    use wgpu_rattle::naga_validate::ValidationErrorKind as VK;

    // Unknown extension / duplicate / conflict (aliases compare canonical).
    let mut m = base.clone();
    m.directives = vec![IrDir::enable("nope")];
    assert_eq!(kind(&m), Some(VK::UnknownExtension));
    let mut m = base.clone();
    m.directives = vec![IrDir::enable("f16"), IrDir::enable("shader-f16")];
    assert_eq!(kind(&m), Some(VK::DuplicateExtension));
    let mut m = base.clone();
    m.directives = vec![IrDir::enable("f16"), IrDir::requires("f16")];
    assert_eq!(kind(&m), Some(VK::ConflictingExtension));
    let mut m = base.clone();
    m.directives = vec![IrDir::requires("packed_4x8_integer_dot_product"), IrDir::requires("packed_4x8_integer_dot_product")];
    assert_eq!(kind(&m), Some(VK::DuplicateExtension));

    // Diagnostic shape: severity required, rule must be known/namespaced.
    let mut m = base.clone();
    m.directives = vec![IrDir { kind: IrKind::Diagnostic, name: "derivative_uniformity".into(), severity: None }];
    assert_eq!(kind(&m), Some(VK::InvalidDirective));
    let mut m = base.clone();
    m.directives = vec![IrDir { kind: IrKind::Diagnostic, name: "nope".into(), severity: Some(IrSev::Off) }];
    assert_eq!(kind(&m), Some(VK::InvalidDirective));
    let mut m = base.clone();
    m.directives = vec![IrDir { kind: IrKind::Diagnostic, name: "".into(), severity: Some(IrSev::Off) }];
    assert_eq!(kind(&m), Some(VK::InvalidDirective));
    let mut m = base.clone();
    m.directives = vec![IrDir { kind: IrKind::Diagnostic, name: "myns.rule".into(), severity: Some(IrSev::Warning) }];
    assert_eq!(kind(&m), None);

    // severity on enable/requires and empty names are invalid directive shapes.
    for kind_ in [IrKind::Enable, IrKind::Requires] {
        let mut m = base.clone();
        m.directives = vec![IrDir { kind: kind_, name: "f16".into(), severity: Some(IrSev::Off) }];
        assert_eq!(kind(&m), Some(VK::InvalidDirective), "{kind_:?} with severity");
    }
    let mut m = base.clone();
    m.directives = vec![IrDir { kind: IrKind::Enable, name: "".into(), severity: None }];
    assert_eq!(kind(&m), Some(VK::UnknownExtension));

    // Aliases and the namespaced diagnostic are accepted.
    let mut m = base.clone();
    m.directives = vec![IrDir::enable("primitive-index"), IrDir::enable("shader-f16"), IrDir::diagnostic(IrSev::Info, "myns.rule")];
    assert_eq!(kind(&m), None);

    // Errors carry the directive index in their context.
    let mut m = base.clone();
    m.directives = vec![IrDir::enable("f16"), IrDir::enable("nope")];
    let e = validate_module(&m, &ValidationOptions::default()).unwrap_err();
    assert_eq!(e.kind, VK::UnknownExtension);
    assert_eq!(e.context.directive_index, Some(1));

    // Directive errors are reported before other errors (precedence list step 1
    // of the validator): an unknown directive plus a broken entry point still
    // reports the directive first.
    let m = ir_for("enable f16; @compute @workgroup_size(1) fn cs() {}");
    let mut broken = m.clone();
    broken.directives.push(IrDir::enable("nope"));
    // Break something later in the arena: push a scalar type with an invalid
    // width (the first type-arena error).
    broken.types.append(wgpu_rattle::naga_ir::Type {
        name: None,
        inner: wgpu_rattle::naga_ir::TypeInner::Scalar(wgpu_rattle::naga_ir::Scalar {
            kind: wgpu_rattle::naga_ir::ScalarKind::Float,
            width: 3,
        }),
    });
    let e = validate_module(&broken, &ValidationOptions::default()).unwrap_err();
    assert_eq!(e.kind, VK::UnknownExtension, "directive error must precede type errors");
}

#[test]
fn validator_capability_gates_probe() {
    // Capability mask gates PRIMITIVE_INDEX / CLIP_DISTANCES / LINEAR_INDEXING
    // (and now SUBGROUP) builtins; the enable directives are NOT consulted by
    // the IR validator.
    let pi = ir_for("enable primitive_index; @fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }");
    let li = ir_for("enable linear_indexing; @compute @workgroup_size(1) fn cs(@builtin(global_invocation_index) i: u32) {}");
    let cd = ir_for("enable clip_distances; struct Out { @builtin(position) pos: vec4<f32>, @builtin(clip_distances) cd: array<f32, 2> } @vertex fn vs() -> Out { var o: Out; return o; }");
    let sg = ir_for("enable subgroups; @compute @workgroup_size(1) fn cs(@builtin(subgroup_size) s: u32) {}");
    let core = ValidationOptions::wgsl_core();
    let with = |c: Capabilities| ValidationOptions::default().with_capabilities(c);

    let none = |m: &IrModule| validate_module(m, &core).err().map(|e| e.kind);
    use wgpu_rattle::naga_validate::ValidationErrorKind as VK;
    assert_eq!(none(&pi), Some(VK::MissingCapability));
    assert_eq!(none(&li), Some(VK::MissingCapability));
    assert_eq!(none(&cd), Some(VK::MissingCapability));
    assert_eq!(none(&sg), Some(VK::MissingCapability), "subgroup builtins must be capability-gated");

    assert!(validate_module(&pi, &with(Capabilities::PRIMITIVE_INDEX)).is_ok());
    assert!(validate_module(&li, &with(Capabilities::LINEAR_INDEXING)).is_ok());
    assert!(validate_module(&cd, &with(Capabilities::CLIP_DISTANCES)).is_ok());
    assert!(validate_module(&sg, &with(Capabilities::SUBGROUP)).is_ok());
    assert!(validate_module(&pi, &ValidationOptions::default()).is_ok());
    assert!(validate_module(&sg, &ValidationOptions::default()).is_ok());
    assert!(Capabilities::ALL.contains(Capabilities::SUBGROUP));
    assert!(Capabilities::default().contains(Capabilities::SUBGROUP));

    // The validator does not require the WGSL `enable` directive: clearing the
    // directives still validates under the default (all-capabilities) options.
    let mut m = pi.clone();
    m.directives.clear();
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());
    assert_eq!(validate_module(&m, &core).err().map(|e| e.kind), Some(VK::MissingCapability));
}

// ===========================================================================
// 5. RT: round-trip stability, emitted text, pipeline stages
// ===========================================================================

#[test]
fn directive_roundtrip_probe() {
    let cases: [(&str, &str); 18] = [
        ("basic", "enable f16; @compute @workgroup_size(1) fn cs() {}"),
        ("alias", "enable primitive-index; @fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(f32(p)); }"),
        ("list", "enable f16, clip_distances; @compute @workgroup_size(1) fn cs() {}"),
        ("trailing_commas", "enable f16,; diagnostic(off, derivative_uniformity,); @compute @workgroup_size(1) fn cs() {}"),
        ("mixed_order", "diagnostic(off, derivative_uniformity); requires packed_4x8_integer_dot_product; enable f16; diagnostic(warning, myns.rule); @compute @workgroup_size(1) fn cs() {}"),
        ("diag_only", "diagnostic(info, myns.rule);"),
        ("requires_only", "requires packed_4x8_integer_dot_product; @compute @workgroup_size(1) fn cs() {}"),
        ("directive_only_enable", "enable f16;"),
        ("empty", ""),
        ("linear", "enable linear_indexing; @compute @workgroup_size(1) fn cs(@builtin(global_invocation_index) i: u32, @builtin(workgroup_index) w: u32) {}"),
        ("subgroups", "enable subgroups; @compute @workgroup_size(1) fn cs(@builtin(subgroup_size) s: u32, @builtin(subgroup_invocation_id) i: u32, @builtin(subgroup_id) g: u32, @builtin(num_subgroups) n: u32) {}"),
        ("clip", "enable clip_distances; struct Out { @builtin(position) pos: vec4<f32>, @builtin(clip_distances) cd: array<f32, 2> } @vertex fn vs() -> Out { var o: Out; return o; }"),
        ("switch_with_dir", "enable f16; @compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 0: { x = 1; } default: { x = 2; } } }"),
        ("all_enable", "enable f16, f64, dual_source_blending, primitive_index, clip_distances, linear_indexing, subgroups; @compute @workgroup_size(1) fn cs() {}"),
        ("comments", "enable f16; // hi\n/* x */ requires packed_4x8_integer_dot_product;\n@compute @workgroup_size(1) fn cs() {}"),
        ("duplicate_diag", "diagnostic(off, derivative_uniformity); diagnostic(warning, derivative_uniformity); @compute @workgroup_size(1) fn cs() {}"),
        ("alias_list", "enable primitive-index, shader-f16; @compute @workgroup_size(1) fn cs() {}"),
        ("all_language", "requires packed_4x8_integer_dot_product, unrestricted_pointer_parameters, pointer_composite_access, readonly_and_readwrite_storage_textures; @compute @workgroup_size(1) fn cs() {}"),
    ];
    for (label, src) in cases {
        assert_stable(label, src);
    }

    // The emitted text: directives come first, one per line, before any
    // declaration; a comma list is split into one directive per line and the
    // alias spelling is preserved; second pass is a fixed point.
    let c = compile_ok("enable primitive-index, shader-f16; requires packed_4x8_integer_dot_product; diagnostic(warning, myns.rule); @compute @workgroup_size(1) fn cs() {}");
    let w = c.wgsl.as_str();
    assert!(w.starts_with("enable primitive-index;\nenable shader-f16;\n"), "emitted:\n{w}");
    assert!(w.contains("requires packed_4x8_integer_dot_product;\n"));
    assert!(w.contains("diagnostic(warning, myns.rule);\n"));
    let pos = |needle: &str| w.find(needle).unwrap_or_else(|| panic!("missing {needle}\n{w}"));
    assert!(pos("enable primitive-index;") < pos("enable shader-f16;"));
    assert!(pos("enable shader-f16;") < pos("requires packed_4x8_integer_dot_product;"));
    assert!(pos("requires packed_4x8_integer_dot_product;") < pos("diagnostic(warning, myns.rule);"));
    assert!(pos("diagnostic(warning, myns.rule);") < pos("@compute"));
    assert!(!w.contains("enable primitive-index, shader-f16"), "comma list must be split");

    // The emitted IR has the same directives as the source IR (second compile).
    let rt = roundtrip_wgsl("enable f16, clip_distances; @compute @workgroup_size(1) fn cs() {}").unwrap();
    assert_eq!(dir_summary(&rt.first.module), "Enable:f16:None;Enable:clip_distances:None;");
    assert_eq!(dir_summary(&rt.first.module), dir_summary(&rt.second.module));

    // An i32 `<` in emitted directives? n/a. A diagnostic directive literal is
    // formatted `diagnostic(<severity>, <rule>);` with a space after the comma.
    let c = compile_ok("diagnostic(off, derivative_uniformity); @compute @workgroup_size(1) fn cs() {}");
    assert!(c.wgsl.starts_with("diagnostic(off, derivative_uniformity);\n"));
}

#[test]
fn directive_pipeline_and_emit_errors_probe() {
    // Unknown extensions / bad diagnostic rules / duplicates / conflicts are
    // semantic errors with source spans; misplaced directives are parse errors.
    let cases: [(&str, &str, PipelineStage); 8] = [
        ("unknown_ext", "enable nope; @compute @workgroup_size(1) fn cs() {}", PipelineStage::Semantics),
        ("unknown_req", "requires nope; @compute @workgroup_size(1) fn cs() {}", PipelineStage::Semantics),
        ("bad_rule", "diagnostic(off, nope); @compute @workgroup_size(1) fn cs() {}", PipelineStage::Semantics),
        ("duplicate", "enable f16; enable f16; @compute @workgroup_size(1) fn cs() {}", PipelineStage::Semantics),
        ("conflict", "enable f16; requires f16; @compute @workgroup_size(1) fn cs() {}", PipelineStage::Semantics),
        ("misplaced", "@compute @workgroup_size(1) fn cs() {} enable f16;", PipelineStage::Parse),
        ("bad_severity", "diagnostic(fatal, derivative_uniformity); @compute @workgroup_size(1) fn cs() {}", PipelineStage::Parse),
        ("nogate_pi", "@fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }", PipelineStage::Semantics),
    ];
    for (label, src, stage) in cases {
        let e = match compile_wgsl(src) {
            Ok(_) => panic!("{label}: unexpectedly compiled"),
            Err(e) => e,
        };
        assert_eq!(e.stage, stage, "{label}: stage ({})", e.message);
        assert!(e.span.is_some(), "{label}: no source span");
    }

    // Wrong builtin types / stage uses are rejected at Validate (the IR
    // validator), not at semantics: the semantic layer only gates on enable.
    let e = match compile_wgsl("enable primitive_index; @fragment fn fs(@builtin(primitive_index) p: vec2<u32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }") {
        Ok(_) => panic!("expected failure"),
        Err(e) => e,
    };
    assert_eq!(e.stage, PipelineStage::Validate);
    let e = match compile_wgsl("enable clip_distances; struct Out { @builtin(position) pos: vec4<f32>, @builtin(clip_distances) cd: vec4<f32> } @vertex fn vs() -> Out { var o: Out; return o; }") {
        Ok(_) => panic!("expected failure"),
        Err(e) => e,
    };
    assert_eq!(e.stage, PipelineStage::Validate);

    // The compilation carries the directives through every stage.
    let c = compile_ok("enable f16, clip_distances; requires packed_4x8_integer_dot_product; diagnostic(off, derivative_uniformity); @compute @workgroup_size(1) fn cs() {}");
    assert_eq!(c.ast.directives.len(), 4);
    assert_eq!(c.semantics.directives.len(), 4);
    assert_eq!(c.module.directives.len(), 4);
    assert_eq!(c.module.directives[0].name, "f16");
    assert_eq!(c.module.directives[1].name, "clip_distances");
    assert_eq!(c.module.directives[2].name, "packed_4x8_integer_dot_product");
    assert_eq!(c.module.directives[3].name, "derivative_uniformity");
    assert_eq!(c.semantics.enabled_extensions, ["f16", "clip_distances"]);
    assert_eq!(c.semantics.required_extensions, ["packed_4x8_integer_dot_product"]);
    assert_eq!(c.info.enabled_extensions, ["f16", "clip_distances"]);
    assert_eq!(c.info.required_extensions, ["packed_4x8_integer_dot_product"]);
    assert!(c.wgsl.starts_with("enable f16;\nenable clip_distances;\nrequires packed_4x8_integer_dot_product;\ndiagnostic(off, derivative_uniformity);\n"));

    // Emitting invalid IR directives: InvalidIr (empty name / missing
    // severity), and emit_module validates first so validator errors surface as
    // InvalidIr too.
    let base = ir_for("enable f16; @compute @workgroup_size(1) fn cs() {}");
    let mut m = base.clone();
    m.directives = vec![IrDir { kind: IrKind::Enable, name: String::new(), severity: None }];
    assert_eq!(emit_module(&m).unwrap_err().kind, EmitErrorKind::InvalidIr);
    let mut m = base.clone();
    m.directives = vec![IrDir { kind: IrKind::Diagnostic, name: "derivative_uniformity".into(), severity: None }];
    assert_eq!(emit_module(&m).unwrap_err().kind, EmitErrorKind::InvalidIr);
    let mut m = base.clone();
    m.directives = vec![IrDir::enable("nope")];
    assert_eq!(emit_module(&m).unwrap_err().kind, EmitErrorKind::InvalidIr);
}

// ===========================================================================
// 6. Version discipline (version-agnostic since v0.9.0: follows VERSION)
// ===========================================================================

fn repo_file(path: &str) -> String {
    let full = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path);
    match std::fs::read_to_string(&full) {
        Ok(text) => text,
        Err(error) => panic!("cannot read {path}: {error}"),
    }
}

#[test]
fn version_discipline_080_probe() {
    // Phase-10 batch probe, made version-agnostic when v0.9.0 landed: the
    // current release is whatever VERSION says; the v0.8.0 entry (module
    // directives) and older ones stay in docs/versioning.md as history. The
    // batch-specific v0.9.0 assertions live in tests/phase11_audit.rs.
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
    assert!(lock.contains(&format!("name = \"wgpu-rattle\"\nversion = \"{current}\"")), "Cargo.lock root wgpu-rattle entry is not {current}");
    let tool_lock = repo_file("tools/rattle-wasm/Cargo.lock");
    assert!(
        tool_lock.contains(&format!("name = \"wgpu-rattle\"\nversion = \"{current}\"")),
        "tools/rattle-wasm/Cargo.lock wgpu-rattle entry is not {current}"
    );

    let versioning = repo_file("docs/versioning.md");
    for needle in [
        "VERSION",
        "single source of truth",
        "Never reuse or delete a published `0.x` tag",
        "MINOR",
        "PATCH",
        "v0.8.0",
        "v0.7.1",
        "WGSL module directives",
    ] {
        assert!(versioning.contains(needle), "docs/versioning.md lacks `{needle}`");
    }
    assert!(
        versioning.contains(&format!("v{current}")),
        "docs/versioning.md does not list the current release v{current}"
    );
    for file in ["README.md", "README.zh-CN.md", "docs/index.html", "docs/demo.md"] {
        let text = repo_file(file);
        assert!(text.contains(&current), "{file} has not been refreshed to {current}");
    }
}
