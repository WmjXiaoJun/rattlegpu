//! Independent auditor probes for the phase-8 / v0.7.0 batch: WGSL
//! `switch` / `case` / `default` end-to-end (parser, semantics, lowering,
//! emission, round-trip), plus the v0.7.0 version discipline and docs.
//!
//! Expectations are derived from the WGSL spec, the module headers and the
//! repository's own versioning policy. Independent of the owner suites.

use wgpu_rattle::naga_ir::{Module as IrModule, Statement, SwitchValue};
use wgpu_rattle::wgsl_parser::{
    parse_module, Module as AstModule, ParseError, StatementKind, SwitchSelector,
};
use wgpu_rattle::wgsl_pipeline::{
    compile_wgsl, roundtrip_wgsl, Compilation, PipelineStage, Roundtrip,
};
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

fn parse_err(source: &str) -> ParseError {
    match parse_module(source) {
        Err(error) => error,
        Ok(_) => panic!("parse unexpectedly OK:\n{source}"),
    }
}

fn sem_errors(source: &str) -> Vec<SemanticError> {
    let ast = match parse_module(source) {
        Ok(ast) => ast,
        Err(error) => panic!("parse failed for semantics probe: {:?}\n{source}", error.kind),
    };
    match check_module(&ast) {
        Ok(_) => Vec::new(),
        Err(errors) => errors,
    }
}

fn lower_ok(source: &str) -> IrModule {
    let ast = parse_ok(source);
    let sem = check_module(&ast).unwrap_or_else(|e| panic!("semantics failed: {:?}\n{source}", e[0].kind));
    match wgpu_rattle::wgsl_lower::lower_module(&ast, &sem) {
        Ok(module) => module,
        Err(error) => panic!("lower failed: {:?} {} (span {:?})\n{source}", error.kind, error.message, error.span),
    }
}

fn compile_ok(source: &str) -> Compilation {
    match compile_wgsl(source) {
        Ok(value) => value,
        Err(error) => panic!("compile_wgsl failed at {:?}: {} (span {:?})\n{source}", error.stage, error.message, error.span),
    }
}

fn roundtrip_ok(source: &str) -> Roundtrip {
    match roundtrip_wgsl(source) {
        Ok(value) => value,
        Err(error) => panic!("roundtrip_wgsl failed at {:?}: {} (span {:?})\n{source}", error.stage, error.message, error.span),
    }
}

/// A compact textual summary of every `Switch` statement in a module:
/// clause count, each case value, fall-through flag and body length, plus
/// nested switches (including inside if/loop/block).
fn switch_summary(module: &IrModule) -> String {
    let mut out = String::new();
    let mut fi = 0;
    while fi < module.functions.len() + module.entry_points.len() {
        let f = if fi < module.functions.len() {
            module.functions.get(fi).unwrap()
        } else {
            &module.entry_points.get(fi - module.functions.len()).unwrap().function
        };
        walk_switches(&f.body.body, &mut out);
        fi += 1;
    }
    out
}

fn walk_switches(stmts: &[Statement], out: &mut String) {
    let mut i = 0;
    while i < stmts.len() {
        match &stmts[i] {
            Statement::Switch { cases, .. } => {
                out.push_str(&format!("SWITCH n={}: ", cases.len()));
                let mut c = 0;
                while c < cases.len() {
                    match cases[c].value {
                        SwitchValue::I32(v) => out.push_str(&format!("i32({v}) ")),
                        SwitchValue::U32(v) => out.push_str(&format!("u32({v}) ")),
                        SwitchValue::Default => out.push_str("default "),
                    }
                    out.push_str(&format!("[ft={} len={}] ", cases[c].fall_through, cases[c].body.body.len()));
                    c += 1;
                }
                out.push_str("; ");
                c = 0;
                while c < cases.len() {
                    walk_switches(&cases[c].body.body, out);
                    c += 1;
                }
            }
            Statement::If { accept, reject, .. } => {
                walk_switches(&accept.body, out);
                walk_switches(&reject.body, out);
            }
            Statement::Loop { body, continuing, .. } => {
                walk_switches(&body.body, out);
                walk_switches(&continuing.body, out);
            }
            Statement::Block(b) => walk_switches(&b.body, out),
            _ => {}
        }
        i += 1;
    }
}

/// Entry-point shape that emission promises to preserve.
fn entry_shape(c: &Compilation) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < c.module.entry_points.len() {
        let e = &c.module.entry_points[i];
        out.push_str(&format!(
            "{}/{}/{:?}/{}/{};",
            e.name,
            e.stage as u8,
            e.workgroup_size,
            e.function.arguments.len(),
            e.function.result.is_some()
        ));
        i += 1;
    }
    out
}

fn assert_stable(label: &str, source: &str) -> Compilation {
    let rt = roundtrip_ok(source);
    assert!(
        rt.wgsl_stable(),
        "{label}: emission not textually stable\nFIRST:\n{}\nSECOND:\n{}",
        rt.first.wgsl, rt.second.wgsl
    );
    assert_eq!(entry_shape(&rt.first), entry_shape(&rt.second), "{label}: entry shape changed");
    assert_eq!(
        switch_summary(&rt.first.module),
        switch_summary(&rt.second.module),
        "{label}: switch IR shape changed across round trip"
    );
    // Second → third is a fixed point.
    let third = compile_ok(rt.second.wgsl.as_str());
    assert_eq!(rt.second.wgsl, third.wgsl, "{label}: second emission is not a fixed point");
    rt.first
}

// ===========================================================================
// 1. Parser: forms, selectors, spans, syntax errors
// ===========================================================================

fn switch_counts(stmts: &[wgpu_rattle::wgsl_parser::Statement]) -> Option<(usize, usize, usize)> {
    let mut i = 0;
    while i < stmts.len() {
        if let StatementKind::Switch { cases, .. } = &stmts[i].kind {
            let mut sels = 0;
            let mut defs = 0;
            let mut c = 0;
            while c < cases.len() {
                sels += cases[c].selectors.len();
                let mut s = 0;
                while s < cases[c].selectors.len() {
                    if matches!(cases[c].selectors[s], SwitchSelector::Default(_)) {
                        defs += 1;
                    }
                    s += 1;
                }
                c += 1;
            }
            return Some((cases.len(), sels, defs));
        }
        i += 1;
    }
    None
}

fn first_switch(module: &AstModule) -> (usize, usize, usize) {
    if let Some(f) = module.find_function("f") {
        if let Some(counts) = switch_counts(&f.body.statements) {
            return counts;
        }
    }
    let eps = module.entry_points();
    let mut i = 0;
    while i < eps.len() {
        if let Some(wgpu_rattle::wgsl_parser::ModuleItem::Function(f)) =
            module.items.get(eps[i].function_index)
        {
            if let Some(counts) = switch_counts(&f.body.statements) {
                return counts;
            }
        }
        i += 1;
    }
    (0, 0, 0)
}

#[test]
fn switch_parser_forms_probe() {
    // (source, clause count, selector count, default count)
    let cases: [(&str, &str, usize, usize, usize); 10] = [
        ("basic", "fn f(x: i32) { switch x { case 1: { break; } default: { break; } } }", 2, 2, 1),
        ("colon_optional", "fn f(x: i32) { switch x { case 1 { break; } default { break; } } }", 2, 2, 1),
        ("trailing_comma", "fn f(x: i32) { switch x { case 1, 2, { break; } default: { break; } } }", 2, 3, 1),
        ("default_in_list", "fn f(x: i32) { switch x { case 1, default: { break; } } }", 1, 2, 1),
        ("default_first", "fn f(x: i32) { switch x { default: { break; } case 1: { break; } } }", 2, 2, 1),
        ("default_middle", "fn f(x: i32) { switch x { case 1: { } default: { } case 2: { } } }", 3, 3, 1),
        ("nested", "fn f(x: i32) { switch x { case 1: { switch x { case 2: { break; } default: { break; } } } default: { break; } } }", 2, 2, 1),
        ("paren_selector", "fn f(x: i32) { switch (x + 1) { case 1: { break; } default: { break; } } }", 2, 2, 1),
        ("const_expr_selectors", "const C: i32 = 2; fn f(x: i32) { switch x { case C: { break; } case 1 + 1: { break; } case 0x10: { break; } default: { break; } } }", 4, 4, 1),
        ("case_default_two_defaults_parsed", "fn f(x: i32) { switch x { case 1, default, default: { break; } } }", 1, 3, 2),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (label, src, nc, ns, nd) = cases[i];
        let m = parse_ok(src);
        let got = first_switch(&m);
        assert_eq!(got, (nc, ns, nd), "{label}: clause/selector counts");
        i += 1;
    }

    // AST detail: selector kinds, body blocks, spans cover the source text.
    let src = "fn f(x: i32) { let y = 1; switch x { case 1, 2: { y; } default: { } } }";
    let m = parse_ok(src);
    let f = m.find_function("f").expect("f");
    let st = &f.body.statements[1];
    assert_eq!(src.get(st.span.start..st.span.end), Some("switch x { case 1, 2: { y; } default: { } }"));
    match &st.kind {
        StatementKind::Switch { selector, cases } => {
            assert!(matches!(selector.kind, wgpu_rattle::wgsl_parser::ExprKind::Ident { .. }));
            assert_eq!(cases.len(), 2);
            match &cases[0].selectors[0] {
                SwitchSelector::Expr(e) => {
                    assert_eq!(src.get(e.span.start..e.span.end), Some("1"));
                }
                other => panic!("selector 0: {other:?}"),
            }
            assert!(matches!(cases[0].selectors[1], SwitchSelector::Expr(_)));
            assert!(matches!(cases[1].selectors[0], SwitchSelector::Default(_)));
            assert_eq!(cases[0].body.statements.len(), 1);
            assert!(cases[1].body.statements.is_empty());
            assert_eq!(src.get(cases[0].span.start..cases[0].span.end), Some("case 1, 2: { y; }"));
            assert_eq!(src.get(cases[1].span.start..cases[1].span.end), Some("default: { }"));
        }
        other => panic!("expected switch: {other:?}"),
    }

    // `default` alone as a selector list (`case default:`) parses.
    let m = parse_ok("fn f(x: i32) { switch x { case default: { } } }");
    assert_eq!(first_switch(&m), (1, 1, 1));

    // Switch as the last statement of a function / inside loops etc. parses.
    let m = parse_ok("fn f(x: i32) { loop { switch x { default: { break; } } break; } }");
    assert!(m.find_function("f").is_some());
}

#[test]
fn switch_parser_errors_probe() {
    // (source, substring of the message, text at the reported span)
    let cases: [(&str, &str, &str); 8] = [
        ("empty_switch", "fn f(x: i32) { switch x { } }", "at least one"),
        ("no_braces", "fn f(x: i32) { switch x case 1: { break; } }", "`{`"),
        ("case_no_body", "fn f(x: i32) { switch x { case 1: } }", "`{`"),
        ("case_empty_sel", "fn f(x: i32) { switch x { case : { break; } default: { break; } } }", ":"),
        ("missing_selector", "fn f(x: i32) { switch { case 1: { break; } default: { break; } } }", "{"),
        ("missing_comma", "fn f(x: i32) { switch x { case 1 2: { break; } default: { break; } } }", "2"),
        ("no_close_brace", "fn f(x: i32) { switch x { default: { } ", "`}`"),
        ("switch_is_statement_not_expr", "fn f(x: i32) { let y = switch x { default: { } }; }", "switch"),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (label, src, needle) = cases[i];
        let error = parse_err(src);
        let text = src.get(error.span.start..error.span.end).unwrap_or("");
        assert!(
            error.message.contains(needle),
            "{label}: message {:?} lacks {needle:?}",
            error.message
        );
        assert!(error.span.start <= src.len() && error.span.end <= src.len(), "{label}: span out of range");
        if label != "no_close_brace" {
            assert!(!text.is_empty(), "{label}: empty error span");
        }
        i += 1;
    }
    // Error spans are positioned on the offending token.
    let e = parse_err("fn f(x: i32) { switch x { case 1: } }");
    assert_eq!(e.span.start, 34, "span at the `}}` of the missing body");
    let e = parse_err("fn f(x: i32) { switch x { case 1 2: { break; } default: { break; } } }");
    assert_eq!(e.span.start, 33, "span at the missing comma's next token");
}

// ===========================================================================
// 2. Semantics: valid forms, errors, control flow, return analysis
// ===========================================================================

const VALID_SWITCHES: [(&str, &str); 26] = [
    ("basic_i32", "fn f(x: i32) { switch x { case 1: { } default: { } } }"),
    ("u32", "fn f(x: u32) { switch x { case 1u: { } default: { } } }"),
    ("all_abstract", "fn f() { switch 1 { case 1: { } default: { } } }"),
    ("abstract_sel_u32_cases", "fn f() { switch 1 { case 1u: { } case 2u: { } default: { } } }"),
    ("u32_sel_abstract_cases", "fn f(x: u32) { switch x { case 1: { } default: { } } }"),
    ("default_first", "fn f(x: i32) { switch x { default: { } case 1: { } } }"),
    ("default_middle", "fn f(x: i32) { switch x { case 1: { } default: { } case 2: { } } }"),
    ("default_in_list_first", "fn f(x: i32) { switch x { case default, 1: { } } }"),
    ("default_in_list_mix", "fn f(x: i32) { switch x { case 0, default, 1: { } } }"),
    ("only_default", "fn f(x: i32) { switch x { default: { } } }"),
    ("many_selectors", "fn f(x: i32) { switch x { case 1, 2, 3, 4, 5, 6, 7, 8: { } default: { } } }"),
    ("i32_min_case", "fn f(x: i32) { switch x { case -2147483648: { } default: { } } }"),
    ("u32_max_case", "fn f(x: u32) { switch x { case 4294967295u: { } default: { } } }"),
    ("const_expr_selectors", "const C: i32 = 2; fn f(x: i32) { switch x { case C: { } case 1 + 1 * 2: { } case 1 << 3: { } default: { } } }"),
    ("local_const_selector", "fn f(x: i32) { const K: i32 = 2; switch x { case K: { } default: { } } }"),
    ("nested_switch", "fn f(x: i32) { switch x { case 1: { switch x { case 2: { } default: { } } } default: { } } }"),
    ("break_in_switch", "fn f(x: i32) { switch x { case 1: { break; } default: { break; } } }"),
    ("trailing_break", "fn f(x: i32) { switch x { case 1: { break; } default: { } } }"),
    ("continue_switch_in_loop", "fn f(x: i32) { loop { switch x { case 1: { continue; } default: { break; } } break; } }"),
    ("break_switch_in_loop", "fn f(x: i32) { loop { switch x { case 1: { break; } default: { break; } } break; } }"),
    ("switch_in_continuing", "fn f(x: i32) { loop { continuing { switch x { case 1: { break; } default: { break; } } } } }"),
    ("loop_break_in_switch_in_continuing", "fn f(x: i32) { loop { continuing { switch x { case 1: { loop { break; } } default: { break; } } } } }"),
    ("all_return", "fn f(x: i32) -> i32 { switch x { case 0: { return 1; } default: { return 2; } } }"),
    ("all_return_default_first", "fn f(x: i32) -> i32 { switch x { default: { return 1; } case 0: { return 2; } } }"),
    ("default_in_list_return", "fn f(x: i32) -> i32 { switch x { case 1, default: { return 1; } } }"),
    ("ifelse_return_in_case", "fn f(x: i32, c: bool) -> i32 { switch x { default: { if c { return 1; } else { return 2; } } case 0: { return 3; } } }"),
];

#[test]
fn switch_semantics_valid_forms_probe() {
    let mut i = 0;
    while i < VALID_SWITCHES.len() {
        let (label, src) = VALID_SWITCHES[i];
        let errors = sem_errors(src);
        assert!(
            errors.is_empty(),
            "{label}: unexpectedly rejected: {:?} {}",
            errors.first().map(|e| e.kind),
            errors.first().map(|e| e.message.as_str()).unwrap_or("")
        );
        i += 1;
    }
    // A few of these also round-trip (the rest are covered in §5).
    for label in ["basic_i32", "u32", "default_in_list_mix", "only_default", "nested_switch"] {
        let mut found = false;
        let mut i = 0;
        while i < VALID_SWITCHES.len() {
            if VALID_SWITCHES[i].0 == label {
                let src = VALID_SWITCHES[i].1;
                let rt = roundtrip_ok(src);
                assert!(rt.wgsl_stable(), "{label}: unstable");
                found = true;
            }
            i += 1;
        }
        assert!(found, "missing case {label}");
    }
}

#[test]
fn switch_semantics_error_rules_probe() {
    // (label, source, expected first error kind)
    let cases: [(&str, &str, SemanticErrorKind); 23] = [
        ("float_selector", "fn f(x: f32) { switch x { case 1: { } default: { } } }", SemanticErrorKind::InvalidSwitchSelector),
        ("bool_selector", "fn f(x: bool) { switch x { case true: { } default: { } } }", SemanticErrorKind::InvalidSwitchSelector),
        ("vec_selector", "fn f(x: vec2<i32>) { switch x { case 1: { } default: { } } }", SemanticErrorKind::InvalidSwitchSelector),
        ("f16_selector", "fn f(x: f16) { switch x { case 1: { } default: { } } }", SemanticErrorKind::InvalidSwitchSelector),
        ("i64_selector", "fn f(x: i64) { switch x { case 1: { } default: { } } }", SemanticErrorKind::InvalidSwitchSelector),
        ("i32_u32_case_mismatch", "fn f(x: i32) { switch x { case 1u: { } default: { } } }", SemanticErrorKind::InvalidSwitchCase),
        ("abstract_i32_case_in_u32", "fn f(x: u32) { switch x { case -1: { } default: { } } }", SemanticErrorKind::LiteralOutOfRange),
        ("i32_case_too_big", "fn f(x: i32) { switch x { case 2147483648: { } default: { } } }", SemanticErrorKind::LiteralOutOfRange),
        ("abstract_selector_too_big", "fn f() { switch 2147483648 { case 1: { } default: { } } }", SemanticErrorKind::LiteralOutOfRange),
        ("bool_case", "fn f(x: i32) { switch x { case true: { } default: { } } }", SemanticErrorKind::InvalidSwitchCase),
        ("float_case", "fn f(x: i32) { switch x { case 1.0: { } default: { } } }", SemanticErrorKind::InvalidSwitchCase),
        ("vec_case", "fn f(x: i32) { switch x { case vec2<i32>(1, 2): { } default: { } } }", SemanticErrorKind::InvalidSwitchCase),
        ("nonconst_case", "fn f(x: i32, y: i32) { switch x { case y: { } default: { } } }", SemanticErrorKind::NonConstExpression),
        ("dup_same_list", "fn f(x: i32) { switch x { case 1, 1: { } default: { } } }", SemanticErrorKind::DuplicateSwitchCase),
        ("dup_across", "fn f(x: i32) { switch x { case 1: { } case 1, 2: { } default: { } } }", SemanticErrorKind::DuplicateSwitchCase),
        ("dup_abstract_concrete", "fn f(x: u32) { switch x { case 1u: { } case 1: { } default: { } } }", SemanticErrorKind::DuplicateSwitchCase),
        ("missing_default", "fn f(x: i32) { switch x { case 1: { } } }", SemanticErrorKind::MissingSwitchDefault),
        ("two_defaults", "fn f(x: i32) { switch x { case 1: { } default: { } default: { } } }", SemanticErrorKind::DuplicateSwitchDefault),
        ("two_defaults_one_list", "fn f(x: i32) { switch x { case 1, default, default: { } } }", SemanticErrorKind::DuplicateSwitchDefault),
        ("div_zero_case", "fn f(x: i32) { switch x { case 1 / 0: { } default: { } } }", SemanticErrorKind::InvalidConstantExpression),
        ("neg_shift_case", "fn f(x: i32) { switch x { case 1 << -1: { } default: { } } }", SemanticErrorKind::InvalidConstantExpression),
        ("continue_switch_no_loop", "fn f(x: i32) { switch x { case 1: { continue; } default: { } } }", SemanticErrorKind::ContinueOutsideLoop),
        ("must_use_in_clause", "fn f(x: i32) { switch x { case 0: { sin(1.0); } default: { } } }", SemanticErrorKind::MustUseResult),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (label, src, kind) = cases[i];
        let errors = sem_errors(src);
        assert!(!errors.is_empty(), "{label}: unexpectedly accepted");
        assert_eq!(errors[0].kind, kind, "{label}: first error kind");
        i += 1;
    }

    // More control-flow errors.
    let cf: [(&str, &str, SemanticErrorKind); 6] = [
        ("continue_from_continuing_via_switch", "fn f(x: i32) { loop { continuing { switch x { case 0: { continue; } default: { break; } } } } }", SemanticErrorKind::InvalidContinue),
        ("return_from_continuing_via_switch", "fn f(x: i32) { loop { continuing { switch x { case 0: { return; } default: { break; } } } } }", SemanticErrorKind::ReturnInContinuing),
        ("break_directly_in_continuing", "fn f(x: i32) { loop { continuing { break; } } }", SemanticErrorKind::InvalidBreak),
        ("one_clause_returns", "fn f(x: i32) -> i32 { switch x { case 0: { return 1; } default: { } } }", SemanticErrorKind::MissingReturn),
        ("default_break_rest_return", "fn f(x: i32) -> i32 { switch x { case 0: { break; } default: { return 2; } } }", SemanticErrorKind::MissingReturn),
        ("nested_switch_break_only", "fn f(x: i32) -> i32 { switch x { default: { switch x { default: { break; } } } } }", SemanticErrorKind::MissingReturn),
    ];
    let mut j = 0;
    while j < cf.len() {
        let (label, src, kind) = cf[j];
        let errors = sem_errors(src);
        assert_eq!(errors.first().map(|e| e.kind), Some(kind), "{label}");
        j += 1;
    }

    // Spans point at the offending construct.
    let e = sem_errors("fn f(x: i32) { switch x { case 1: { } case 1, 2: { } default: { } } }");
    let span = e[0].span;
    assert_eq!("fn f(x: i32) { switch x { case 1: { } case 1, 2: { } default: { } } }".get(span.start..span.end), Some("1"));
    let e = sem_errors("fn f(x: i32) { switch x { case 1: { } } }");
    assert!(e[0].message.contains("exactly one `default`"));
    let src = "fn f(x: i32) { switch x { case 1: { } } }";
    assert_eq!(src.get(e[0].span.start..e[0].span.end), Some("switch x { case 1: { } }"));
}

// ===========================================================================
// 3. Lowering: IR Switch shape, multi-selector expansion, default order
// ===========================================================================

#[test]
fn switch_lowering_ir_probe() {
    // Basic: one IR Switch with the semantic cases, no fall-through.
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 1: { x = 5; } default: { x = 6; } } }");
    let s = switch_summary(&m);
    assert!(s.contains("SWITCH n=2: i32(1) [ft=false len=1] default [ft=false len=1]"), "summary: {s}");
    assert!(wgpu_rattle::naga_validate::validate_module(&m, &wgpu_rattle::naga_validate::ValidationOptions::default()).is_ok());

    // Multi-selector clause expands to one case per selector, each with a
    // cloned body (3 cases with the same body length).
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 1, 2: { x = 5; } default: { x = 6; } } }");
    let s = switch_summary(&m);
    assert!(s.contains("SWITCH n=3: i32(1) [ft=false len=1] i32(2) [ft=false len=1] default [ft=false len=1]"), "summary: {s}");

    // `default` mixed into a selector list is expanded in selector order.
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 1, default: { x = 5; } } }");
    assert!(switch_summary(&m).contains("SWITCH n=2: i32(1) [ft=false len=1] default [ft=false len=1]"));
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case default, 1: { x = 5; } } }");
    assert!(switch_summary(&m).contains("SWITCH n=2: default [ft=false len=1] i32(1) [ft=false len=1]"));

    // Source order of default is preserved (it does not have to be last).
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { default: { x = 1; } case 7: { x = 2; } } }");
    assert!(switch_summary(&m).contains("SWITCH n=2: default [ft=false len=1] i32(7) [ft=false len=1]"));

    // Types: u32 selector → U32 values; abstract case concretizes; all
    // abstract → i32; abstract selector with u32 cases → u32.
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: u32 = 0; switch x { case 0u: { x = 1u; } case 2u: { x = 2u; } default: { x = 3u; } } }");
    assert!(switch_summary(&m).contains("SWITCH n=3: u32(0) [ft=false len=1] u32(2) [ft=false len=1] default [ft=false len=1]"));
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: u32 = 0; switch x { case 0: { x = 1u; } default: { x = 2u; } } }");
    assert!(switch_summary(&m).contains("u32(0) "));
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch 1 { case 1: { x = 2; } default: { x = 3; } } }");
    assert!(switch_summary(&m).contains("i32(1) "));
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { switch 1 { case 2u: { } default: { } } }");
    assert!(switch_summary(&m).contains("u32(2) "));

    // Negative and extreme values survive the constant pipeline.
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case -1: { x = 1; } case -2147483648: { x = 2; } default: { x = 3; } } }");
    assert!(switch_summary(&m).contains("i32(-1) [ft=false len=1] i32(-2147483648) [ft=false len=1] default"));
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: u32 = 0; switch x { case 4294967295u: { x = 1u; } default: { x = 3u; } } }");
    assert!(switch_summary(&m).contains("u32(4294967295) "));

    // Case selectors from consts, expressions, override defaults and local
    // consts are evaluated to literals.
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 6 / 2: { x = 1; } case 1 << 2: { x = 2; } case -7 + 2: { x = 3; } default: { x = 4; } } }");
    let s = switch_summary(&m);
    assert!(s.contains("i32(3) [ft=false len=1] i32(4) [ft=false len=1] i32(-5) [ft=false len=1] default"), "summary: {s}");
    let m = lower_ok("override O: i32 = 2; @compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case O: { x = 1; } default: { x = 2; } } }");
    assert!(switch_summary(&m).contains("i32(2) [ft=false len=1] default"));
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { const K: i32 = 2; var x: i32 = 0; switch x { case K: { x = 1; } default: { x = 2; } } }");
    assert!(switch_summary(&m).contains("i32(2) [ft=false len=1] default"));

    // Switch inside loops/continuing keeps its structure; break/continue stay
    // statements of the case body.
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; loop { switch x { case 0: { x = 1; } default: { continue; } } break; } }");
    assert!(switch_summary(&m).contains("SWITCH n=2: i32(0) [ft=false len=1] default [ft=false len=1]"));
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { loop { continuing { switch 0 { case 0: { break; } default: { break; } } break if true; } } }");
    assert!(switch_summary(&m).contains("SWITCH n=2: i32(0) [ft=false len=1] default [ft=false len=1]"));
}

// ===========================================================================
// 4. Emit: text, round-trip stability, fixed point
// ===========================================================================

#[test]
fn switch_roundtrip_stability_probe() {
    let cases: [(&str, &str); 24] = [
        ("basic", "fn f(x: i32) { switch x { case 1: { } default: { } } } @compute @workgroup_size(1) fn cs() { f(1); }"),
        ("u32_multi", "@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) { var x: u32 = gid.x; switch x { case 0u: { x = 1u; } case 1u, 2u: { x = 2u; } default: { x = 3u; } } }"),
        ("default_first", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { default: { x = 1; } case 0: { x = 2; } } }"),
        ("default_middle", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 0: { x = 1; } default: { x = 2; } case 3: { x = 3; } } }"),
        ("default_in_list", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 0, default: { x = 1; } case 1: { x = 2; } } }"),
        ("trailing_break", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 0: { x = 1; break; } default: { break; } } }"),
        ("nested", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 0: { switch x { case 1: { x = 2; } default: { x = 3; } } } default: { x = 4; } } }"),
        ("in_loop", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; loop { switch x { case 0: { x = 1; } default: { continue; } } break; } }"),
        ("in_continuing", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; loop { switch x { case 0: { break; } default: { break; } } continuing { switch x { case 0: { break; } default: { break; } } break if x > 0; } } }"),
        ("selector_call", "fn g() -> i32 { return 1; } @compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch (g() + 1) { case 0: { x = 1; } default: { x = 2; } } }"),
        ("clause_temps", "fn g() -> i32 { return 7; } @compute @workgroup_size(1) fn cs() { var y: i32 = 0; var x: i32 = 0; switch x { case 0: { let a = g(); y = a + 3; } case 1, 2: { let b = g(); y = b * 2; } default: { let c = g(); y = c; } } }"),
        ("shared_value", "fn g() -> i32 { return 7; } @compute @workgroup_size(1) fn cs() { var y: i32 = 0; var x: i32 = 0; let k = g(); switch x { case 0: { y = k; } default: { y = k + 1; } } }"),
        ("clause_calls", "fn g() -> i32 { return 7; } @compute @workgroup_size(1) fn cs() { var y: i32 = 0; var x: i32 = 0; switch x { case 0: { y = g(); } case 1: { y = g(); } default: { y = g(); } } }"),
        ("nonvoid", "fn f(x: i32) -> i32 { switch x { case 0: { return 1; } default: { return 2; } } } @compute @workgroup_size(1) fn cs() { let y = f(1); }"),
        ("discard", "@fragment fn fs(@location(0) c: vec4<f32>) -> @location(0) vec4<f32> { switch i32(c.x) { case 0: { discard; } default: { } } return c; }"),
        ("shadow", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; let t = 1; switch x { case 0: { let t = 2; x = t; } default: { x = t; } } }"),
        ("abstract", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch 1 { case 1: { x = 2; } default: { x = 3; } } }"),
        ("u32_abstract_case", "@compute @workgroup_size(1) fn cs() { var x: u32 = 0; switch x { case 0: { x = 1u; } case 2: { x = 2u; } default: { x = 3u; } } }"),
        ("abstract_sel_u32_case", "@compute @workgroup_size(1) fn cs() { switch 1 { case 2u: { } default: { } } }"),
        ("min_case", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case -2147483648: { x = 1; } default: { x = 2; } } }"),
        ("big_u32", "@compute @workgroup_size(1) fn cs() { var x: u32 = 0; switch x { case 4294967295u: { x = 1u; } case 0x80000000u: { x = 2u; } default: { x = 3u; } } }"),
        ("only_default", "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { default: { x = 1; } } }"),
        ("local_const", "@compute @workgroup_size(1) fn cs() { const K: i32 = 2; var x: i32 = 0; switch x { case K: { x = 1; } default: { x = 2; } } }"),
        ("override_case", "override O: i32 = 2; @compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case O: { x = 1; } default: { x = 2; } } }"),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (label, src) = cases[i];
        assert_stable(label, src);
        i += 1;
    }
}

#[test]
fn switch_emit_text_probe() {
    // Basic shape: `switch (sel) { case ..: { .. } default: { .. } }`.
    let c = compile_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 1: { x = 5; } default: { x = 6; } } }");
    let w = c.wgsl.as_str();
    assert!(w.contains("switch (_emit_t"), "emitted:\n{w}");
    assert!(w.contains("case 1i:"), "emitted:\n{w}");
    assert!(w.contains("default:"), "emitted:\n{w}");
    assert!(w.contains("{\n"), "clause bodies are brace blocks:\n{w}");

    // u32 cases are spelled with `u`, i32 with `i`; i32::MIN uses the safe
    // parenthesised spelling; default can be emitted first/middle.
    let c = compile_ok("@compute @workgroup_size(1) fn cs() { var x: u32 = 0; switch x { case 0u: { x = 1u; } default: { x = 2u; } } }");
    assert!(c.wgsl.contains("case 0u:"), "emitted:\n{}", c.wgsl);
    let c = compile_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case -2147483648: { x = 1; } default: { x = 2; } } }");
    assert!(c.wgsl.contains("case -2147483648:"), "emitted:\n{}", c.wgsl);
    let c = compile_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { default: { x = 1; } case 7: { x = 2; } } }");
    let def_pos = c.wgsl.find("default:").unwrap();
    let case7_pos = c.wgsl.find("case 7i:").unwrap();
    assert!(def_pos < case7_pos, "default order preserved:\n{}", c.wgsl);

    // Multi-selector clause: the emitted text expands it into single-selector
    // clauses; no fall-through marker exists in WGSL and none is invented.
    let c = compile_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 1, 2: { x = 5; } default: { x = 6; } } }");
    assert!(c.wgsl.contains("case 1i:") && c.wgsl.contains("case 2i:"), "emitted:\n{}", c.wgsl);
    assert!(!c.wgsl.contains("fallthrough"));
    // Case selectors are concrete literals (the abstract source becomes i32).
    assert!(!c.wgsl.contains("case 1i, 2i:"), "multi-selectors are split:\n{}", c.wgsl);

    // Const/override/local-const selectors are folded to literals; the emitted
    // module is otherwise independent of the source's const names.
    let c = compile_ok("override O: i32 = 2; @compute @workgroup_size(1) fn cs() { const K: i32 = 4; var x: i32 = 0; switch x { case O: { x = 1; } case K: { x = 2; } default: { x = 3; } } }");
    assert!(c.wgsl.contains("case 2i:") && c.wgsl.contains("case 4i:"), "emitted:\n{}", c.wgsl);

    // Trailing break: allowed in source, emitted as `break;` inside the clause.
    let c = compile_ok("@compute @workgroup_size(1) fn cs() { var x: i32 = 0; switch x { case 0: { x = 1; break; } default: { break; } } }");
    assert!(c.wgsl.contains("break;"), "emitted:\n{}", c.wgsl);
}

// ===========================================================================
// 5. Emit: clause-local temporaries, shared values, capture ordering
// ===========================================================================

#[test]
fn switch_flush_and_capture_probe() {
    // A multi-selector clause body with calls is duplicated per case: the
    // calls live inside each clause, not hoisted before the switch.
    let src = "fn g() -> i32 { return 1; } @compute @workgroup_size(1) fn cs(@builtin(local_invocation_index) idx: u32) { var y: i32 = 0; switch idx { case 0u, 1u: { y = g() + g(); } default: { y = 4; } } }";
    let c = compile_ok(src);
    let w = c.wgsl.as_str();
    let switch_pos = w.find("switch (").unwrap();
    let case0 = w.find("case 0u:").unwrap();
    let case1 = w.find("case 1u:").unwrap();
    let default = w.find("default:").unwrap();
    assert_eq!(w.matches("g();").count(), 4, "two calls per duplicated clause:\n{w}");
    assert!(w[case0..case1].matches("g();").count() == 2, "case 0 body:\n{w}");
    assert!(w[case1..default].matches("g();").count() == 2, "case 1 body:\n{w}");
    assert_eq!(w[default..].matches("g();").count(), 0, "default has no call:\n{w}");
    assert!(w[switch_pos..case0].matches("g();").count() == 0, "nothing hoisted:\n{w}");
    assert_stable("multi_call", src);

    // A `let k = bump();` (a call statement) before the switch stays before it
    // and runs unconditionally, even when only one clause uses k.
    let src = "var<private> g: i32 = 0; fn bump() -> i32 { g = g + 1; return g; } @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) { let k = bump(); var y: i32 = 0; switch gid.x { case 0u: { y = k; } default: { y = 2; } } }";
    let c = compile_ok(src);
    let w = c.wgsl.as_str();
    let call_pos = w.find("let _emit_t0 = bump();\n").expect("bump call");
    let switch_pos = w.find("switch (").unwrap();
    assert!(call_pos < switch_pos, "bump() must stay before the switch:\n{w}");
    assert_stable("pre_switch_call", src);

    // A `let k = y;` capturing a mutable local before the switch still reads
    // the old value when the clause writes y: the load must come before the
    // mutation in the emitted text (also when it is emitted inside the case).
    let src = "@compute @workgroup_size(1) fn cs(@builtin(local_invocation_index) idx: u32) { var y: i32 = 5; let s = idx; let k = y; switch s { case 0u: { y = 9; let z = k; } default: { } } }";
    let c = compile_ok(src);
    let w = c.wgsl.as_str();
    let load = w.find("= _emit_v0;").expect("captured load");
    let store = w.find("_emit_v0 = 9i;").expect("mutation");
    assert!(load < store, "captured load must precede the mutation:\n{w}");
    assert_stable("capture_load_arg_alias", src);

    // An expression used in more than one clause must be emitted before the
    // switch (both clauses can see it).
    let src = "@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) { var y: u32 = 0u; let s = gid.x; switch s + 1u { case 1u: { y = s; } default: { y = s * 2u; } } }";
    let c = compile_ok(src);
    let w = c.wgsl.as_str();
    let switch_pos = w.find("switch (").unwrap();
    assert!(w[..switch_pos].contains("_emit_a0.x"), "shared selector/let hoisted before switch:\n{w}");
    assert_stable("shared_selector_let", src);

    // Selector-only and after-switch uses are hoisted as well.
    let src = "@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) { var y: u32 = 0u; let s = gid.x; switch s + 1u { case 1u: { y = 1u; } default: { y = 2u; } } y = s; }";
    let c = compile_ok(src);
    let w = c.wgsl.as_str();
    let switch_pos = w.find("switch (").unwrap();
    assert!(w[..switch_pos].matches("_emit_a0.x").count() >= 1, "selector let hoisted:\n{w}");
    assert!(w[switch_pos..].contains("_emit_v0 = _emit_t"), "after-switch use:\n{w}");
    assert_stable("selector_after", src);

    // A per-clause `let` that is not shared stays inside its clause.
    let src = "fn g() -> i32 { return 3; } @compute @workgroup_size(1) fn cs(@builtin(local_invocation_index) idx: u32) { var y: i32 = 0; switch idx { case 0u: { let a = g(); y = a; } default: { let b = g(); y = b + 1; } } }";
    let c = compile_ok(src);
    let w = c.wgsl.as_str();
    let case0 = w.find("case 0u:").unwrap();
    let default = w.find("default:").unwrap();
    assert!(w[case0..default].contains("g();"), "case-local call inside case 0:\n{w}");
    assert!(w[default..].contains("g();"), "case-local call inside default:\n{w}");
    let switch_pos = w.find("switch (").unwrap();
    assert_eq!(w[switch_pos..case0].matches("g();").count(), 0, "no call hoisted:\n{w}");
    assert_stable("clause_local_call", src);

    // Nested-switch + shared selector value.
    let src = "@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) { var y: u32 = 0u; let s = gid.x; switch s { case 0u: { switch s + 1u { case 1u: { y = s; } default: { y = 2u; } } } default: { y = s; } } }";
    let c = compile_ok(src);
    assert_stable("nested_shared", src);
    let _ = c;

    // Multi-selector shared call (two selectors, duplicated body with calls).
    let src = "fn g() -> i32 { return 1; } @compute @workgroup_size(1) fn cs(@builtin(local_invocation_index) idx: u32) { var y: i32 = 0; switch idx { case 0u, 1u: { let a = g(); y = a + g(); } default: { y = 4; } } }";
    assert_stable("multi_select_temps", src);
}

// ===========================================================================
// 6. Pipeline: switch compiles, roundtrips, errors at the right stage
// ===========================================================================

#[test]
fn switch_pipeline_probe() {
    let src = "@compute @workgroup_size(8) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) { var x: u32 = gid.x; switch x { case 0u: { x = 1u; } case 1u, 2u: { x = 2u; } default: { x = 3u; } } }";
    let c = compile_ok(src);
    assert_eq!(c.module.entry_points.len(), 1);
    assert_eq!(c.info.entry_points.len(), 1);
    assert!(c.wgsl.contains("switch ("), "emitted:\n{}", c.wgsl);
    assert_eq!(switch_summary(&c.module), "SWITCH n=4: u32(0) [ft=false len=1] u32(1) [ft=false len=1] u32(2) [ft=false len=1] default [ft=false len=1] ; ");
    let rt = roundtrip_ok(src);
    assert!(rt.wgsl_stable());
    assert_eq!(c.wgsl, rt.first.wgsl);

    // Syntax error inside a switch → Parse stage with a span.
    let bad = "fn f(x: i32) { switch x { case 1: { } default: { } } } @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) { switch gid.x { case 1 2: { } default: { } } }";
    let e = compile_wgsl(bad).expect_err("parse error");
    assert_eq!(e.stage, PipelineStage::Parse);
    assert!(e.span.is_some());
    assert!(e.message.contains("expected"), "message: {}", e.message);

    // Semantic switch error → Semantics stage with a span.
    let bad = "fn f(x: i32) { switch x { case 1: { } case 1: { } default: { } } } @compute @workgroup_size(1) fn cs() { f(1); }";
    let e = compile_wgsl(bad).expect_err("semantic error");
    assert_eq!(e.stage, PipelineStage::Semantics);
    assert!(e.span.is_some());
    assert!(e.message.contains("duplicate"), "message: {}", e.message);

    // The old "switch is unsupported" parse error is gone: a valid switch no
    // longer produces ParseErrorKind::UnsupportedConstruct.
    let m = parse_ok("fn f(x: i32) { switch x { default: { } } }");
    assert!(m.find_function("f").is_some());
}

// ===========================================================================
// 7. Version discipline (v0.7.0)
// ===========================================================================

fn repo_file(path: &str) -> String {
    let root = env!("CARGO_MANIFEST_DIR");
    let mut full = String::new();
    full.push_str(root);
    full.push('/');
    full.push_str(path);
    match std::fs::read_to_string(full.as_str()) {
        Ok(value) => value,
        Err(error) => panic!("cannot read {path}: {error}"),
    }
}

#[test]
fn version_discipline_070_probe() {
    // Version-agnostic since v0.7.1: follows VERSION (single source of truth);
    // the v0.7.0/v0.6.1 entries stay in the release history.
    let version = repo_file("VERSION");
    let current = version.trim().to_string();
    assert!(
        current.starts_with("0.") && current.split('.').count() == 3,
        "VERSION must hold a 0.x.y release: {current:?}"
    );
    assert_eq!(version.trim().lines().count(), 1);

    let cargo = repo_file("Cargo.toml");
    assert!(
        cargo.contains(&format!("version = \"{current}\"")),
        "Cargo.toml does not say {current}"
    );
    let lock = repo_file("Cargo.lock");
    assert!(
        lock.contains(&format!("name = \"wgpu-rattle\"\nversion = \"{current}\"")),
        "Cargo.lock root wgpu-rattle entry is not {current}"
    );

    let versioning = repo_file("docs/versioning.md");
    for needle in [
        "VERSION",
        "single source of truth",
        "Never reuse or delete a published `0.x` tag",
        "MINOR",
        "PATCH",
        "v0.7.0",
        "v0.6.1",
    ] {
        assert!(versioning.contains(needle), "docs/versioning.md: missing `{needle}`");
    }
    assert!(
        versioning.contains(&format!("v{current}")),
        "docs/versioning.md does not list the current release v{current}"
    );

    // The refreshed docs must agree with VERSION (READMEs' + index headline).
    for file in ["README.md", "README.zh-CN.md", "docs/index.html"] {
        let text = repo_file(file);
        assert!(
            text.contains(&current),
            "{file} has not been refreshed to {current}"
        );
    }
}

#[test]
fn switch_misc_constructs_probe() {
    // Atomics, barriers, workgroupUniformLoad, texture sampling/stores,
    // global stores and derivatives inside switch clauses all round-trip.
    let cases: [(&str, &str); 7] = [
        ("atomic_in_case", "var<workgroup> w: atomic<u32>; @compute @workgroup_size(1) fn cs() { switch 0 { case 0: { atomicAdd(&w, 1u); } default: { } } }"),
        ("barrier_in_case", "var<workgroup> w: atomic<u32>; @compute @workgroup_size(1) fn cs() { switch 0 { case 0: { atomicAdd(&w, 1u); workgroupBarrier(); } default: { } } }"),
        ("uniform_load_in_case", "var<workgroup> wa: array<u32, 2>; @compute @workgroup_size(1) fn cs() { var y: u32 = 0u; switch 0 { case 0: { y = workgroupUniformLoad(&wa[0]); } default: { } } }"),
        ("texture_in_case", "@group(0) @binding(0) var t: texture_2d<f32>; @group(0) @binding(1) var s: sampler; @fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var c = vec4<f32>(0.0); switch 0 { case 0: { c = textureSample(t, s, uv); } default: { } } return c; }"),
        ("image_store_in_case", "@group(0) @binding(0) var t: texture_storage_2d<rgba8unorm, write>; @compute @workgroup_size(1) fn cs() { switch 0 { case 0: { textureStore(t, vec2<i32>(0, 0), vec4<f32>(1.0)); } default: { } } }"),
        ("store_global_in_case", "var<private> g: i32 = 0; @compute @workgroup_size(1) fn cs() { switch 0 { case 0: { g = 1; } default: { g = 2; } } }"),
        ("derivative_in_case", "@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var d = vec2<f32>(0.0); switch 0 { case 0: { d = dpdx(uv); } default: { } } return vec4<f32>(d, 0.0, 1.0); }"),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (label, src) = cases[i];
        let rt = roundtrip_ok(src);
        assert!(rt.wgsl_stable(), "{label}: unstable switch-clause construct");
        assert_eq!(switch_summary(&rt.first.module), switch_summary(&rt.second.module), "{label}: switch shape changed");
        i += 1;
    }
}

#[test]
fn switch_numeric_edges_probe() {
    // Valid numeric extremes round-trip.
    let valid: [(&str, &str); 6] = [
        ("u32_abstract_max", "fn f(x: u32) { switch x { case 4294967295: { } default: { } } } @compute @workgroup_size(1) fn cs() { f(1u); }"),
        ("u32_hex_max", "fn f(x: u32) { switch x { case 0xffffffff: { } default: { } } } @compute @workgroup_size(1) fn cs() { f(1u); }"),
        ("i32_min_paren", "fn f(x: i32) { switch x { case (-2147483648): { } default: { } } } @compute @workgroup_size(1) fn cs() { f(1); }"),
        ("i32_min_expr", "fn f(x: i32) { switch x { case -2147483648 + 0: { } default: { } } } @compute @workgroup_size(1) fn cs() { f(1); }"),
        ("u32_shift_msb", "fn f(x: u32) { switch x { case 1u << 31u: { } default: { } } } @compute @workgroup_size(1) fn cs() { f(1u); }"),
        ("i32_min_div", "fn f(x: i32) { switch x { case -2147483648 / 2: { } default: { } } } @compute @workgroup_size(1) fn cs() { f(1); }"),
    ];
    let mut i = 0;
    while i < valid.len() {
        let (label, src) = valid[i];
        let rt = roundtrip_ok(src);
        assert!(rt.wgsl_stable(), "{label}: unstable");
        i += 1;
    }
    // Duplicate values are detected even when spelled differently.
    let dups: [(&str, &str); 2] = [
        ("u32_zero_dup", "fn f(x: u32) { switch x { case 0u: { } case 0: { } default: { } } }"),
        ("i32_min_dup", "fn f(x: i32) { switch x { case -2147483648: { } case -2147483647 - 1: { } default: { } } }"),
    ];
    let mut j = 0;
    while j < dups.len() {
        let (label, src) = dups[j];
        let errors = sem_errors(src);
        assert_eq!(errors.first().map(|e| e.kind), Some(SemanticErrorKind::DuplicateSwitchCase), "{label}");
        j += 1;
    }
}
