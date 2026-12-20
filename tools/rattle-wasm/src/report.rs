//! The Lab report: run the real WGSL pipeline and serialize every stage to
//! JSON for the browser.
//!
//! Success path: `roundtrip_wgsl(source)` (which internally calls
//! `compile_wgsl` twice: once for the source and once for the emitted WGSL) is
//! the single source of truth. Its `first: Compilation` supplies the AST,
//! semantic program, Naga-style IR, validator `ModuleInfo` and emitted WGSL;
//! its `second` compilation supplies the round-trip comparison.
//!
//! Failure path: `compile_wgsl`'s `PipelineError` is the source of truth for
//! the stage, message, kind and span. To keep the earlier tabs useful, the
//! stages up to the failing one are re-run one-by-one (the same functions
//! `compile_wgsl` calls) so the partial AST / semantics / IR / validation can
//! still be inspected. Nothing is reconstructed in JavaScript.

use wgpu_rattle::naga_ir::{
    AddressSpace as IrAddressSpace, ArraySize, Binding, ImageClass, ImageDimension, Module,
    Scalar, ScalarKind, StorageAccess, TypeHandle, TypeInner,
};
use wgpu_rattle::naga_validate::{
    validate_module, ModuleInfo, StageMask, ValidationContext, ValidationOptions,
};
use wgpu_rattle::wgsl_emit::{emit_validated, EmitOptions};
use wgpu_rattle::wgsl_lexer::{self, Span, Token, TokenKind};
use wgpu_rattle::wgsl_lower::lower_module;
use wgpu_rattle::wgsl_parser::{parse_module, Module as AstModule};
use wgpu_rattle::wgsl_pipeline::{
    compile_wgsl, roundtrip_wgsl, Compilation, PipelineError, PipelineErrorDetail, PipelineStage,
    Roundtrip,
};
use wgpu_rattle::wgsl_semantics::{ConstValue, SemanticProgram};

use crate::ast::module_node;
use crate::json::{obj, str_arr, u32_arr, ObjBuilder, J};

/// The version string of the `wgpu-rattle` crate this wasm was built from.
pub fn rattle_version() -> &'static str {
    const RAW: &str = include_str!("../../../VERSION");
    RAW.trim()
}

// ===========================================================================
// Pipeline orchestration
// ===========================================================================

struct Artifacts {
    ast: Option<AstModule>,
    semantics: Option<SemanticProgram>,
    module: Option<Module>,
    info: Option<ModuleInfo>,
    emitted: Option<String>,
}

impl Artifacts {
    fn empty() -> Artifacts {
        Artifacts {
            ast: None,
            semantics: None,
            module: None,
            info: None,
            emitted: None,
        }
    }
}

struct Analysis {
    /// Whether the first compilation succeeded.
    ok: bool,
    artifacts: Artifacts,
    /// The first compilation's error (or the round-trip's error when the first
    /// compilation succeeded but the second one failed).
    error: Option<PipelineError>,
    roundtrip_stable: Option<bool>,
    second_wgsl: Option<String>,
    roundtrip_error: Option<PipelineError>,
}

fn analyze(source: &str) -> Analysis {
    match roundtrip_wgsl(source) {
        Ok(roundtrip) => {
            let stable = roundtrip.wgsl_stable();
            let Roundtrip { first, second } = roundtrip;
            let Compilation {
                ast,
                semantics,
                module,
                info,
                wgsl: emitted,
            } = first;
            let second_wgsl = second.wgsl;
            Analysis {
                ok: true,
                artifacts: Artifacts {
                    ast: Some(ast),
                    semantics: Some(semantics),
                    module: Some(module),
                    info: Some(info),
                    emitted: Some(emitted),
                },
                error: None,
                roundtrip_stable: Some(stable),
                second_wgsl: Some(second_wgsl),
                roundtrip_error: None,
            }
        }
        Err(roundtrip_error) => match compile_wgsl(source) {
            Ok(first) => {
                // The source itself compiled, but re-compiling its emission
                // failed. Report the compiled artifacts + the round-trip error.
                let Compilation {
                    ast,
                    semantics,
                    module,
                    info,
                    wgsl: emitted,
                } = first;
                Analysis {
                    ok: true,
                    artifacts: Artifacts {
                        ast: Some(ast),
                        semantics: Some(semantics),
                        module: Some(module),
                        info: Some(info),
                        emitted: Some(emitted),
                    },
                    error: None,
                    roundtrip_stable: Some(false),
                    second_wgsl: None,
                    roundtrip_error: Some(roundtrip_error),
                }
            }
            Err(error) => Analysis {
                ok: false,
                artifacts: collect_partial(source),
                error: Some(error),
                roundtrip_stable: None,
                second_wgsl: None,
                roundtrip_error: None,
            },
        },
    }
}

/// Re-run the pipeline stages one-by-one so a failing run can still show the
/// artifacts of the stages that passed. Runs the exact functions
/// `compile_wgsl` calls, in the same order, and stops at the first failure.
fn collect_partial(source: &str) -> Artifacts {
    let mut out = Artifacts::empty();
    let ast = match parse_module(source) {
        Ok(value) => value,
        Err(_) => return out,
    };
    let semantics = match SemanticProgram::check(&ast) {
        Ok(value) => value,
        Err(_) => {
            out.ast = Some(ast);
            return out;
        }
    };
    let module = match lower_module(&ast, &semantics) {
        Ok(value) => value,
        Err(_) => {
            out.ast = Some(ast);
            out.semantics = Some(semantics);
            return out;
        }
    };
    let info = match validate_module(&module, &ValidationOptions::default()) {
        Ok(value) => value,
        Err(_) => {
            out.ast = Some(ast);
            out.semantics = Some(semantics);
            out.module = Some(module);
            return out;
        }
    };
    let emitted = match emit_validated(&module, &info, &EmitOptions::default()) {
        Ok(value) => value,
        Err(_) => {
            out.ast = Some(ast);
            out.semantics = Some(semantics);
            out.module = Some(module);
            out.info = Some(info);
            return out;
        }
    };
    out.ast = Some(ast);
    out.semantics = Some(semantics);
    out.module = Some(module);
    out.info = Some(info);
    out.emitted = Some(emitted);
    out
}

// ===========================================================================
// Report entry point
// ===========================================================================

/// Run the WGSL pipeline over `source` and return the Lab's JSON report.
///
/// This is the single function behind the wasm `compile` export and the
/// native `rattle-report` binary: both serialize exactly the same report.
pub fn run_report(source: &str) -> String {
    let lex_result = wgsl_lexer::lex(source);
    let tokens_ok = lex_result.is_ok();
    let tokens: Vec<Token> = match lex_result {
        Ok(found) => found,
        Err(_) => Vec::new(),
    };
    let analysis = analyze(source);
    let a = &analysis.artifacts;
    let source_bytes = source.len();
    let source_lines = line_count(source);

    let tokens_json = tokens_json(&tokens, source);
    let token_kinds = token_kinds_json(&tokens);
    let token_count = tokens.len();

    let ast_tree = a.ast.as_ref().map(|module| module_node(module, source));
    let ast_nodes = ast_tree.as_ref().map(|tree| tree.node_count());
    let ast_items = a.ast.as_ref().map(|module| module.items.len());
    let ast_json = match &ast_tree {
        Some(tree) => tree.to_json(),
        None => J::Null,
    };

    let semantics_json = match &a.semantics {
        Some(program) => semantics_json(program),
        None => J::Null,
    };
    let ir_json = match &a.module {
        Some(module) => ir_json(module, a.info.as_ref()),
        None => J::Null,
    };
    let validation_json = match (&a.info, &a.module) {
        (Some(info), Some(module)) => validation_json(info, module),
        _ => J::Null,
    };
    let emitted_json = J::opt_s(a.emitted.as_deref());
    let roundtrip_json = roundtrip_json(&analysis, source);
    let error_json = match &analysis.error {
        Some(error) => pipeline_error_json(error, source),
        None => J::Null,
    };

    // --- stage statuses ---------------------------------------------------
    let tokens_status = if tokens_ok { "ok" } else { "error" };
    let ast_status = if a.ast.is_some() {
        "ok"
    } else if tokens_ok {
        "error"
    } else {
        "skipped"
    };
    let semantics_status = if a.semantics.is_some() {
        "ok"
    } else if a.ast.is_some() {
        "error"
    } else {
        "skipped"
    };
    let ir_status = if a.module.is_some() {
        "ok"
    } else if a.semantics.is_some() {
        "error"
    } else {
        "skipped"
    };
    let validation_status = if a.info.is_some() {
        "ok"
    } else if a.module.is_some() {
        "error"
    } else {
        "skipped"
    };
    let emit_status = if a.emitted.is_some() {
        "ok"
    } else if a.info.is_some() {
        "error"
    } else {
        "skipped"
    };
    let roundtrip_status = match (&analysis.roundtrip_error, analysis.roundtrip_stable) {
        (Some(_), _) => "error",
        (None, Some(true)) => "ok",
        (None, Some(false)) => "warn",
        (None, None) => "skipped",
    };

    // --- stage summaries --------------------------------------------------
    let token_summary = format!("{} tokens", token_count);
    let ast_summary = match (&a.ast, ast_nodes) {
        (Some(module), Some(nodes)) => {
            let mut parts: Vec<String> = Vec::new();
            if !module.directives.is_empty() {
                parts.push(plural(
                    module.directives.len(),
                    "directive",
                    "directives",
                ));
            }
            parts.push(plural(module.items.len(), "item", "items"));
            parts.push(format!("{} nodes", nodes));
            parts.join(" · ")
        }
        _ => String::new(),
    };
    let semantics_summary = match &a.semantics {
        Some(program) => {
            let mut parts: Vec<String> = Vec::new();
            if !program.directives.is_empty() {
                parts.push(plural(
                    program.directives.len(),
                    "directive",
                    "directives",
                ));
            }
            parts.push(plural(program.structs.len(), "struct", "structs"));
            parts.push(plural(program.globals.len(), "global", "globals"));
            parts.push(plural(program.functions.len(), "fn", "fns"));
            parts.push(plural(
                program.entry_points.len(),
                "entry point",
                "entry points",
            ));
            parts.join(" · ")
        }
        None => String::new(),
    };
    let ir_summary = match &a.module {
        Some(module) => {
            let mut parts: Vec<String> = Vec::new();
            if !module.directives.is_empty() {
                parts.push(plural(
                    module.directives.len(),
                    "directive",
                    "directives",
                ));
            }
            parts.push(plural(module.types.len(), "type", "types"));
            parts.push(plural(module.global_variables.len(), "global", "globals"));
            parts.push(plural(module.functions.len(), "fn", "fns"));
            parts.push(plural(
                module.entry_points.len(),
                "entry point",
                "entry points",
            ));
            parts.join(" · ")
        }
        None => String::new(),
    };
    let validation_summary = match &a.info {
        Some(info) => format!(
            "{} · {} · {}",
            plural(info.type_flags.len(), "type", "types"),
            plural(validation_expression_count(info), "expr", "exprs"),
            plural(info.entry_points.len(), "entry point", "entry points"),
        ),
        None => String::new(),
    };
    let emit_summary = match &a.emitted {
        Some(wgsl) => format!("{} · {} lines", bytes_text(wgsl.len()), line_count(wgsl)),
        None => String::new(),
    };
    let roundtrip_summary = match (&analysis.roundtrip_error, analysis.roundtrip_stable) {
        (Some(_), _) => "pass 2 failed".to_string(),
        (None, Some(true)) => "stable · byte-identical".to_string(),
        (None, Some(false)) => "unstable · pass 2 differs".to_string(),
        (None, None) => String::new(),
    };

    let semantic_error_count = analysis
        .error
        .as_ref()
        .and_then(|error| error.semantic_errors())
        .map(|errors| errors.len());
    let semantics_error_summary = match semantic_error_count {
        Some(1) => "1 semantic error".to_string(),
        Some(count) => format!("{} semantic errors", count),
        None => "semantic error".to_string(),
    };
    let stage_summary = |status: &str, ok_summary: &str, error_summary: &str| -> String {
        match status {
            "ok" | "warn" => ok_summary.to_string(),
            "error" => error_summary.to_string(),
            _ => "not reached".to_string(),
        }
    };

    let stages = J::Arr(vec![
        stage_item(
            "tokens",
            "Tokens",
            "LEX",
            "wgsl_lexer::lex",
            tokens_status,
            &stage_summary(tokens_status, &token_summary, "lex error"),
        ),
        stage_item(
            "ast",
            "AST",
            "PARSE",
            "wgsl_parser::parse_module",
            ast_status,
            &stage_summary(ast_status, &ast_summary, "parse error"),
        ),
        stage_item(
            "semantics",
            "Semantics",
            "CHECK",
            "wgsl_semantics::SemanticProgram::check",
            semantics_status,
            &stage_summary(
                semantics_status,
                &semantics_summary,
                &semantics_error_summary,
            ),
        ),
        stage_item(
            "ir",
            "IR",
            "LOWER",
            "wgsl_lower::lower_module",
            ir_status,
            &stage_summary(ir_status, &ir_summary, "lowering error"),
        ),
        stage_item(
            "validation",
            "Validate",
            "VALIDATE",
            "naga_validate::validate_module",
            validation_status,
            &stage_summary(validation_status, &validation_summary, "validation error"),
        ),
        stage_item(
            "emit",
            "Emit",
            "EMIT",
            "wgsl_emit::emit_validated",
            emit_status,
            &stage_summary(emit_status, &emit_summary, "emit error"),
        ),
        stage_item(
            "roundtrip",
            "Round-trip",
            "VERIFY",
            "wgsl_pipeline::roundtrip_wgsl",
            roundtrip_status,
            &stage_summary(roundtrip_status, &roundtrip_summary, "pass 2 failed"),
        ),
    ]);

    // --- summary ----------------------------------------------------------
    let summary = ObjBuilder::new()
        .put_count("tokens", token_count)
        .put_opt_count("astItems", ast_items)
        .put_opt_count("astNodes", ast_nodes)
        .put_opt_count(
            "directives",
            a.ast.as_ref().map(|module| module.directives.len()),
        )
        .put_opt_count(
            "enabledExtensions",
            a.semantics
                .as_ref()
                .map(|program| program.enabled_extensions.len()),
        )
        .put_opt_count("structs", a.semantics.as_ref().map(|p| p.structs.len()))
        .put_opt_count("globals", a.semantics.as_ref().map(|p| p.globals.len()))
        .put_opt_count("constants", a.semantics.as_ref().map(|p| p.constants.len()))
        .put_opt_count("overrides", a.semantics.as_ref().map(|p| p.overrides.len()))
        .put_opt_count("functions", a.semantics.as_ref().map(|p| p.functions.len()))
        .put_opt_count(
            "entryPoints",
            a.semantics.as_ref().map(|p| p.entry_points.len()),
        )
        .put_opt_count("irTypes", a.module.as_ref().map(|m| m.types.len()))
        .put_opt_count(
            "irGlobals",
            a.module.as_ref().map(|m| m.global_variables.len()),
        )
        .put_opt_count(
            "irFunctions",
            a.module.as_ref().map(|m| m.functions.len()),
        )
        .put_opt_count(
            "irEntryPoints",
            a.module.as_ref().map(|m| m.entry_points.len()),
        )
        .put_opt_count("emittedBytes", a.emitted.as_ref().map(|s| s.len()))
        .put_opt_count("emittedLines", a.emitted.as_ref().map(|s| line_count(s)))
        .put("roundtripStable", opt_bool(analysis.roundtrip_stable))
        .finish();

    let stage = match (&analysis.error, &analysis.roundtrip_error) {
        (Some(error), _) => error.stage.as_str(),
        (None, Some(_)) => "roundtrip",
        _ => "",
    };

    let report = ObjBuilder::new()
        .put_s("version", rattle_version())
        .put("ok", J::Bool(analysis.ok))
        .put_opt_s("stage", if stage.is_empty() { None } else { Some(stage) })
        .put(
            "source",
            obj(vec![
                ("bytes", J::count(source_bytes)),
                ("lines", J::count(source_lines)),
            ]),
        )
        .put("summary", summary)
        .put("stages", stages)
        .put("error", error_json)
        .put("tokenKinds", token_kinds)
        .put("tokens", tokens_json)
        .put("ast", ast_json)
        .put("semantics", semantics_json)
        .put("ir", ir_json)
        .put("validation", validation_json)
        .put("emitted", emitted_json)
        .put("roundtrip", roundtrip_json)
        .finish();

    report.to_json()
}

/// A compact plain-text summary of the same analysis, for the native CLI and
/// quick terminal checks. `run_report` is the authoritative artifact.
pub fn run_summary(source: &str) -> String {
    let lex_ok = wgsl_lexer::lex(source).is_ok();
    let analysis = analyze(source);
    let a = &analysis.artifacts;
    let mut out = String::new();
    out.push_str(&format!("version: {}\n", rattle_version()));
    out.push_str(&format!(
        "status: {}\n",
        if analysis.ok { "COMPILED" } else { "FAILED" }
    ));
    if let Some(error) = &analysis.error {
        out.push_str(&format!("stage: {}\n", error.stage.as_str()));
        out.push_str(&format!("error: {}\n", error.message));
        if let Some(position) = error.position(source) {
            out.push_str(&format!(
                "location: line {}, column {} (offset {}, length {})\n",
                position.line,
                position.column,
                position.offset,
                error.span.map(|span| span.len()).unwrap_or(0),
            ));
        } else {
            out.push_str("location: no source span (IR-level)\n");
        }
        if let Some(errors) = error.semantic_errors() {
            out.push_str(&format!("semantic_errors: {}\n", errors.len()));
            let mut i = 0;
            while i < errors.len() {
                let position = errors[i].position(source);
                out.push_str(&format!(
                    "  - {}:{} [{}] {}\n",
                    position.line,
                    position.column,
                    format!("{:?}", errors[i].kind),
                    errors[i].message,
                ));
                i += 1;
            }
        }
    } else if let Some(error) = &analysis.roundtrip_error {
        out.push_str(&format!("roundtrip_error: {}\n", error.message));
    }
    out.push_str(&format!(
        "tokens: {}\n",
        match wgsl_lexer::lex(source) {
            Ok(tokens) => tokens.len(),
            Err(_) => 0,
        }
    ));
    if let Some(module) = &a.ast {
        out.push_str(&format!("ast: {} items\n", module.items.len()));
    }
    if let Some(program) = &a.semantics {
        out.push_str(&format!(
            "semantics: {} structs, {} globals, {} functions, {} entry points\n",
            program.structs.len(),
            program.globals.len(),
            program.functions.len(),
            program.entry_points.len(),
        ));
    }
    if let Some(module) = &a.module {
        out.push_str(&format!(
            "ir: {} types, {} globals, {} functions, {} entry points\n",
            module.types.len(),
            module.global_variables.len(),
            module.functions.len(),
            module.entry_points.len(),
        ));
    }
    if let Some(wgsl) = &a.emitted {
        out.push_str(&format!(
            "emitted: {} bytes, {} lines\n",
            wgsl.len(),
            line_count(wgsl)
        ));
    }
    if let Some(stable) = analysis.roundtrip_stable {
        out.push_str(&format!(
            "roundtrip: {}\n",
            if stable { "stable" } else { "unstable (text differs; both passes valid)" }
        ));
    }
    if !lex_ok {
        out.push_str("lex: error\n");
    }
    out
}

fn stage_item(id: &str, label: &str, tag: &str, method: &str, status: &str, summary: &str) -> J {
    ObjBuilder::new()
        .put_s("id", id)
        .put_s("label", label)
        .put_s("tag", tag)
        .put_s("method", method)
        .put_s("status", status)
        .put_s("summary", summary)
        .finish()
}

fn opt_bool(value: Option<bool>) -> J {
    match value {
        Some(true) => J::Bool(true),
        Some(false) => J::Bool(false),
        None => J::Null,
    }
}

fn plural(count: usize, singular: &str, plural: &str) -> String {
    if count == 1 {
        format!("{} {}", count, singular)
    } else {
        format!("{} {}", count, plural)
    }
}

fn line_count(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.lines().count()
    }
}

fn bytes_text(bytes: usize) -> String {
    if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

fn validation_expression_count(info: &ModuleInfo) -> usize {
    let mut total = info.global_expression_types.len();
    let mut i = 0;
    while i < info.functions.len() {
        total += info.functions[i].expression_types.len();
        i += 1;
    }
    let mut k = 0;
    while k < info.entry_points.len() {
        total += info.entry_points[k].function.expression_types.len();
        k += 1;
    }
    total
}

// ===========================================================================
// Tokens
// ===========================================================================

fn token_category(kind: &TokenKind) -> &'static str {
    match kind {
        TokenKind::Identifier(_) => "ident",
        TokenKind::Keyword(_) => "keyword",
        TokenKind::ReservedWord(_) => "reserved",
        TokenKind::Number(_) => "number",
        TokenKind::StringLiteral(_) => "string",
        TokenKind::Punct(_) => "punct",
        TokenKind::DocComment(_) | TokenKind::ModuleDocComment(_) => "doc",
        TokenKind::Whitespace | TokenKind::Comment => "trivia",
    }
}

fn token_category_label(kind: &str) -> &'static str {
    match kind {
        "ident" => "identifier",
        "keyword" => "keyword",
        "reserved" => "reserved word",
        "number" => "number",
        "string" => "string",
        "punct" => "punctuation",
        "doc" => "doc comment",
        _ => "other",
    }
}

const TOKEN_KIND_ORDER: [&str; 7] = ["ident", "keyword", "number", "punct", "reserved", "string", "doc"];

fn token_kinds_json(tokens: &[Token]) -> J {
    let mut counts: Vec<usize> = vec![0; TOKEN_KIND_ORDER.len()];
    let mut i = 0;
    while i < tokens.len() {
        let kind = token_category(&tokens[i].kind);
        let mut k = 0;
        while k < TOKEN_KIND_ORDER.len() {
            if TOKEN_KIND_ORDER[k] == kind {
                counts[k] += 1;
                break;
            }
            k += 1;
        }
        i += 1;
    }
    let mut out: Vec<J> = Vec::new();
    let mut k = 0;
    while k < TOKEN_KIND_ORDER.len() {
        if counts[k] > 0 {
            out.push(
                ObjBuilder::new()
                    .put_s("kind", TOKEN_KIND_ORDER[k])
                    .put_s("label", token_category_label(TOKEN_KIND_ORDER[k]))
                    .put_count("count", counts[k])
                    .finish(),
            );
        }
        k += 1;
    }
    J::Arr(out)
}

fn tokens_json(tokens: &[Token], source: &str) -> J {
    let mut out: Vec<J> = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        let token = &tokens[i];
        let start = token.span.start_position(source);
        let end = token.span.end_position(source);
        out.push(
            ObjBuilder::new()
                .put_s("kind", token_category(&token.kind))
                .put_s("text", token.span.text(source))
                .put_count("line", start.line as usize)
                .put_count("column", start.column as usize)
                .put_count("endLine", end.line as usize)
                .put_count("endColumn", end.column as usize)
                .put_count("offset", token.span.start)
                .put_count("length", token.span.len())
                .finish(),
        );
        i += 1;
    }
    J::Arr(out)
}

// ===========================================================================
// Errors
// ===========================================================================

fn stage_label(stage: PipelineStage) -> &'static str {
    match stage {
        PipelineStage::Parse => "Parse",
        PipelineStage::Semantics => "Semantics",
        PipelineStage::Lower => "Lower",
        PipelineStage::Validate => "Validate",
        PipelineStage::Emit => "Emit",
    }
}

fn validation_context_text(ctx: &ValidationContext) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(name) = &ctx.entry_point_name {
        parts.push(format!("entry point `{}`", name));
    } else if let Some(index) = ctx.entry_point {
        parts.push(format!("entry point #{}", index));
    }
    if let Some(handle) = ctx.function_handle {
        parts.push(format!("function #{}", handle));
    }
    if let Some(handle) = ctx.expression_handle {
        parts.push(format!("expression #{}", handle));
    }
    if let Some(handle) = ctx.operand_handle {
        parts.push(format!("operand #{}", handle));
    }
    if let Some(handle) = ctx.type_handle {
        parts.push(format!("type #{}", handle));
    }
    if let Some(handle) = ctx.constant_handle {
        parts.push(format!("constant #{}", handle));
    }
    if let Some(handle) = ctx.override_handle {
        parts.push(format!("override #{}", handle));
    }
    if let Some(handle) = ctx.global_variable_handle {
        parts.push(format!("global variable #{}", handle));
    }
    if let Some(handle) = ctx.local_variable_handle {
        parts.push(format!("local variable #{}", handle));
    }
    if let Some(index) = ctx.argument_index {
        parts.push(format!("argument {}", index));
    }
    if let Some(index) = ctx.member_index {
        parts.push(format!("member {}", index));
    }
    if !ctx.statement_path.is_empty() {
        let mut path = String::from("statement path [");
        let mut i = 0;
        while i < ctx.statement_path.len() {
            if i > 0 {
                path.push_str(", ");
            }
            path.push_str(&ctx.statement_path[i].to_string());
            i += 1;
        }
        path.push(']');
        parts.push(path);
    }
    let mut out = String::new();
    let mut i = 0;
    while i < parts.len() {
        if i > 0 {
            out.push_str(" · ");
        }
        out.push_str(parts[i].as_str());
        i += 1;
    }
    out
}

fn span_error_json(
    message: &str,
    kind: &str,
    span: Option<Span>,
    source: &str,
    context: Option<&str>,
) -> J {
    let mut b = ObjBuilder::new()
        .put_s("message", message)
        .put_s("kind", kind);
    match span {
        Some(span) => {
            let start = span.start_position(source);
            let end = span.end_position(source);
            b = b
                .put("hasSpan", J::Bool(true))
                .put_count("line", start.line as usize)
                .put_count("column", start.column as usize)
                .put_count("endLine", end.line as usize)
                .put_count("endColumn", end.column as usize)
                .put_count("offset", span.start)
                .put_count("length", span.len());
        }
        None => {
            b = b
                .put("hasSpan", J::Bool(false))
                .put("line", J::Null)
                .put("column", J::Null)
                .put("endLine", J::Null)
                .put("endColumn", J::Null)
                .put("offset", J::Null)
                .put("length", J::Null);
        }
    }
    if let Some(ctx) = context {
        b = b.put_s("context", ctx);
    }
    b.finish()
}

/// Serialize a `PipelineError` (stage, message, kind, span → line/column) and
/// its stage-specific diagnostics.
fn pipeline_error_json(error: &PipelineError, source: &str) -> J {
    let mut entries: Vec<J> = Vec::new();
    let mut kind = String::new();
    let mut context: Option<String> = None;
    match &error.error {
        PipelineErrorDetail::Parse(parse) => {
            kind = format!("{:?}", parse.kind);
            entries.push(span_error_json(
                parse.message.as_str(),
                kind.as_str(),
                Some(parse.span),
                source,
                None,
            ));
        }
        PipelineErrorDetail::Semantics(errors) => {
            let mut i = 0;
            while i < errors.len() {
                let semantic = &errors[i];
                let this_kind = format!("{:?}", semantic.kind);
                if i == 0 {
                    kind = this_kind.clone();
                }
                entries.push(span_error_json(
                    semantic.message.as_str(),
                    this_kind.as_str(),
                    Some(semantic.span),
                    source,
                    None,
                ));
                i += 1;
            }
        }
        PipelineErrorDetail::Lower(lower) => {
            kind = format!("{:?}", lower.kind);
            entries.push(span_error_json(
                lower.message.as_str(),
                kind.as_str(),
                Some(lower.span),
                source,
                None,
            ));
        }
        PipelineErrorDetail::Validate(validation) => {
            kind = format!("{:?}", validation.kind);
            let text = validation_context_text(&validation.context);
            context = Some(text);
            entries.push(span_error_json(
                validation.message.as_str(),
                kind.as_str(),
                None,
                source,
                context.as_deref(),
            ));
        }
        PipelineErrorDetail::Emit(emit) => {
            kind = format!("{:?}", emit.kind);
            entries.push(span_error_json(
                emit.message.as_str(),
                kind.as_str(),
                None,
                source,
                None,
            ));
        }
    }

    let mut b = ObjBuilder::new()
        .put_s("stage", error.stage.as_str())
        .put_s("label", stage_label(error.stage))
        .put_s("message", error.message.as_str())
        .put_s("kind", kind.as_str());
    match error.span {
        Some(span) => {
            let start = span.start_position(source);
            let end = span.end_position(source);
            b = b
                .put("hasSpan", J::Bool(true))
                .put_count("line", start.line as usize)
                .put_count("column", start.column as usize)
                .put_count("endLine", end.line as usize)
                .put_count("endColumn", end.column as usize)
                .put_count("offset", span.start)
                .put_count("length", span.len());
        }
        None => {
            b = b
                .put("hasSpan", J::Bool(false))
                .put("line", J::Null)
                .put("column", J::Null)
                .put("endLine", J::Null)
                .put("endColumn", J::Null)
                .put("offset", J::Null)
                .put("length", J::Null);
        }
    }
    b.put_opt_s("context", context.as_deref())
        .put("errors", J::Arr(entries))
        .finish()
}

// ===========================================================================
// Round-trip
// ===========================================================================

fn fnv1a64(text: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x100000001b3);
        i += 1;
    }
    format!("{:016x}", hash)
}

fn roundtrip_json(analysis: &Analysis, source: &str) -> J {
    if let Some(error) = &analysis.roundtrip_error {
        return ObjBuilder::new()
            .put("stable", J::Bool(false))
            .put_count("passes", 2)
            .put_opt_count(
                "firstLength",
                analysis.artifacts.emitted.as_ref().map(|s| s.len()),
            )
            .put("secondLength", J::Null)
            .put("firstHash", J::Null)
            .put("secondHash", J::Null)
            .put("second", J::Null)
            .put("error", pipeline_error_json(error, source))
            .finish();
    }
    match analysis.roundtrip_stable {
        Some(stable) => {
            let first = analysis.artifacts.emitted.as_deref().unwrap_or("");
            let second = analysis.second_wgsl.as_deref().unwrap_or("");
            ObjBuilder::new()
                .put("stable", J::Bool(stable))
                .put_count("passes", 2)
                .put_count("firstLength", first.len())
                .put_count("secondLength", second.len())
                .put_count("firstLines", line_count(first))
                .put_count("secondLines", line_count(second))
                .put_s("firstHash", fnv1a64(first).as_str())
                .put_s("secondHash", fnv1a64(second).as_str())
                .put_s("second", second)
                .put("error", J::Null)
                .finish()
        }
        None => J::Null,
    }
}

// ===========================================================================
// Semantics stage
// ===========================================================================

fn const_value_text(value: &ConstValue) -> String {
    match value {
        ConstValue::Bool(v) => {
            if *v {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        ConstValue::AbstractInt(v) => format!("{} (abstract)", v),
        ConstValue::AbstractFloat(v) => format!("{} (abstract)", float_text(*v)),
        ConstValue::I32(v) => v.to_string(),
        ConstValue::U32(v) => format!("{}u", v),
        ConstValue::F16(v) => format!("0x{:04x}h", v),
        ConstValue::F32(v) => f32_text(*v),
        ConstValue::F64(v) => float_text(*v),
        ConstValue::I64(v) => format!("{}li", v),
        ConstValue::U64(v) => format!("{}lu", v),
        ConstValue::Vector(items) => {
            let mut out = String::from("vec");
            out.push_str(&items.len().to_string());
            out.push('(');
            let mut i = 0;
            while i < items.len() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&const_value_text(&items[i]));
                i += 1;
            }
            out.push(')');
            out
        }
    }
}

fn float_text(value: f64) -> String {
    let mut text = format!("{}", value);
    if !text.contains('.') && !text.contains('e') && !text.contains("NaN") && !text.contains("inf") {
        text.push_str(".0");
    }
    text
}

fn f32_text(value: f32) -> String {
    let mut text = format!("{}", value);
    if !text.contains('.') && !text.contains('e') && !text.contains("NaN") && !text.contains("inf") {
        text.push_str(".0");
    }
    text
}

fn opt_layout(size: Option<u32>, align: u32, stride: Option<u32>) -> J {
    ObjBuilder::new()
        .put_opt_u32("size", size)
        .put_count("align", align as usize)
        .put_opt_u32("stride", stride)
        .finish()
}

fn semantics_json(program: &SemanticProgram) -> J {
    let mut structs: Vec<J> = Vec::new();
    let mut i = 0;
    while i < program.structs.len() {
        let s = &program.structs[i];
        let mut members: Vec<J> = Vec::new();
        let mut k = 0;
        while k < s.members.len() {
            let member = &s.members[k];
            members.push(
                ObjBuilder::new()
                    .put_s("name", member.name.as_str())
                    .put_s("type", program.type_name(&member.ty).as_str())
                    .put_opt_u32("offset", member.offset)
                    .put_opt_u32("size", member.size)
                    .put_opt_u32("align", member.align)
                    .finish(),
            );
            k += 1;
        }
        let layout = match &s.layout {
            Some(layout) => opt_layout(layout.size, layout.align, layout.stride),
            None => J::Null,
        };
        structs.push(
            ObjBuilder::new()
                .put_s("name", s.name.as_str())
                .put_count("memberCount", members.len())
                .put("layout", layout)
                .put("members", J::Arr(members))
                .finish(),
        );
        i += 1;
    }

    let mut aliases: Vec<J> = Vec::new();
    let mut i = 0;
    while i < program.aliases.len() {
        let a = &program.aliases[i];
        aliases.push(
            ObjBuilder::new()
                .put_s("name", a.name.as_str())
                .put_s("type", program.type_name(&a.ty).as_str())
                .finish(),
        );
        i += 1;
    }

    let mut globals: Vec<J> = Vec::new();
    let mut i = 0;
    while i < program.globals.len() {
        let g = &program.globals[i];
        globals.push(
            ObjBuilder::new()
                .put_s("name", g.name.as_str())
                .put_s("type", program.type_name(&g.ty).as_str())
                .put_s("addressSpace", g.address_space.name())
                .put_s("accessMode", g.access_mode.name())
                .put("hasInitializer", J::Bool(g.has_initializer))
                .finish(),
        );
        i += 1;
    }

    let mut constants: Vec<J> = Vec::new();
    let mut i = 0;
    while i < program.constants.len() {
        let c = &program.constants[i];
        constants.push(
            ObjBuilder::new()
                .put_s("name", c.name.as_str())
                .put_s("type", program.type_name(&c.ty).as_str())
                .put_opt_s(
                    "value",
                    c.value.as_ref().map(|v| const_value_text(v)).as_deref(),
                )
                .finish(),
        );
        i += 1;
    }

    let mut overrides: Vec<J> = Vec::new();
    let mut i = 0;
    while i < program.overrides.len() {
        let o = &program.overrides[i];
        overrides.push(
            ObjBuilder::new()
                .put_s("name", o.name.as_str())
                .put_s("type", program.type_name(&o.ty).as_str())
                .put_opt_s(
                    "defaultValue",
                    o.default_value
                        .as_ref()
                        .map(|v| const_value_text(v))
                        .as_deref(),
                )
                .put("hasInitializer", J::Bool(o.has_initializer))
                .finish(),
        );
        i += 1;
    }

    let mut functions: Vec<J> = Vec::new();
    let mut i = 0;
    while i < program.functions.len() {
        let f = &program.functions[i];
        let mut params: Vec<J> = Vec::new();
        let mut k = 0;
        while k < f.params.len() {
            params.push(
                ObjBuilder::new()
                    .put_s("name", f.params[k].name.as_str())
                    .put_s("type", program.type_name(&f.params[k].ty).as_str())
                    .finish(),
            );
            k += 1;
        }
        let workgroup_size = match f.workgroup_size {
            Some(size) => u32_arr(&size),
            None => J::Null,
        };
        functions.push(
            ObjBuilder::new()
                .put_s("name", f.name.as_str())
                .put_opt_s("stage", f.stage.map(|stage| stage.as_str()))
                .put("params", J::Arr(params))
                .put_opt_s(
                    "result",
                    f.result
                        .as_ref()
                        .map(|ty| program.type_name(ty))
                        .as_deref(),
                )
                .put("workgroupSize", workgroup_size)
                .put("hasWorkgroupSizeAttr", J::Bool(f.has_workgroup_size_attr))
                .put("mustUse", J::Bool(f.must_use))
                .finish(),
        );
        i += 1;
    }

    let mut entry_points: Vec<J> = Vec::new();
    let mut i = 0;
    while i < program.entry_points.len() {
        let ep = &program.entry_points[i];
        let function_name = match program.functions.get(ep.function_index) {
            Some(function) => function.name.as_str(),
            None => "",
        };
        let workgroup_size = match ep.workgroup_size {
            Some(size) => u32_arr(&size),
            None => J::Null,
        };
        entry_points.push(
            ObjBuilder::new()
                .put_s("name", ep.name.as_str())
                .put_s("stage", ep.stage.as_str())
                .put_count("functionIndex", ep.function_index)
                .put_s("function", function_name)
                .put("workgroupSize", workgroup_size)
                .finish(),
        );
        i += 1;
    }

    // `enable` / `requires` / `diagnostic` directives, in source order. The
    // parser flattens a comma-separated extension list into one entry per name.
    let mut directives: Vec<J> = Vec::new();
    let mut i = 0;
    while i < program.directives.len() {
        let directive = &program.directives[i];
        directives.push(
            ObjBuilder::new()
                .put_s("kind", directive.kind.as_str())
                .put_s("name", directive.name.as_str())
                .put_opt_s("severity", directive.severity.map(|value| value.as_str()))
                .put_opt_s("rule", directive.rule.as_deref())
                .finish(),
        );
        i += 1;
    }

    let counts = obj(vec![
        ("directives", J::count(program.directives.len())),
        ("structs", J::count(program.structs.len())),
        ("aliases", J::count(program.aliases.len())),
        ("globals", J::count(program.globals.len())),
        ("constants", J::count(program.constants.len())),
        ("overrides", J::count(program.overrides.len())),
        ("functions", J::count(program.functions.len())),
        ("entryPoints", J::count(program.entry_points.len())),
    ]);

    obj(vec![
        ("counts", counts),
        ("directives", J::Arr(directives)),
        (
            "enabledExtensions",
            str_arr(&program.enabled_extensions),
        ),
        (
            "requiredExtensions",
            str_arr(&program.required_extensions),
        ),
        ("structs", J::Arr(structs)),
        ("aliases", J::Arr(aliases)),
        ("globals", J::Arr(globals)),
        ("constants", J::Arr(constants)),
        ("overrides", J::Arr(overrides)),
        ("functions", J::Arr(functions)),
        ("entryPoints", J::Arr(entry_points)),
    ])
}

// ===========================================================================
// IR stage
// ===========================================================================

fn ir_scalar_name(scalar: Scalar) -> String {
    match (scalar.kind, scalar.width) {
        (ScalarKind::Sint, 4) => "i32".to_string(),
        (ScalarKind::Sint, 8) => "i64".to_string(),
        (ScalarKind::Sint, 2) => "i16".to_string(),
        (ScalarKind::Uint, 4) => "u32".to_string(),
        (ScalarKind::Uint, 8) => "u64".to_string(),
        (ScalarKind::Uint, 2) => "u16".to_string(),
        (ScalarKind::Float, 4) => "f32".to_string(),
        (ScalarKind::Float, 8) => "f64".to_string(),
        (ScalarKind::Float, 2) => "f16".to_string(),
        (ScalarKind::Bool, _) => "bool".to_string(),
        (ScalarKind::AbstractInt, _) => "abstract-int".to_string(),
        (ScalarKind::AbstractFloat, _) => "abstract-float".to_string(),
        _ => format!("scalar({:?}, {})", scalar.kind, scalar.width),
    }
}

fn ir_space_text(space: IrAddressSpace) -> String {
    match space {
        IrAddressSpace::Storage { access } => {
            format!("storage, {}", storage_access_text(access))
        }
        other => other.wgsl_name().to_string(),
    }
}

fn storage_access_text(access: StorageAccess) -> &'static str {
    let load = access.contains(StorageAccess::LOAD);
    let store = access.contains(StorageAccess::STORE);
    let atomic = access.contains(StorageAccess::ATOMIC);
    match (load, store, atomic) {
        // Writable storage advertises the ATOMIC permission as a superset in
        // the IR; show it as an annotation so it is not mistaken for the WGSL
        // access-mode spelling (`read_write`).
        (true, true, true) => "read_write (+atomic)",
        (true, true, false) => "read_write",
        (true, false, true) => "read (+atomic)",
        (true, false, false) => "read",
        (false, true, true) => "write (+atomic)",
        (false, true, false) => "write",
        _ => "none",
    }
}

fn ir_array_size_text(size: ArraySize) -> String {
    match size {
        ArraySize::Constant(n) => format!("{}", n),
        ArraySize::Pending(handle) => format!("override#{}", handle.raw()),
        ArraySize::Dynamic => "runtime".to_string(),
    }
}

fn image_dim_text(dim: ImageDimension) -> &'static str {
    match dim {
        ImageDimension::D1 => "1d",
        ImageDimension::D2 => "2d",
        ImageDimension::D3 => "3d",
        ImageDimension::Cube => "cube",
    }
}

fn ir_type_display(module: &Module, handle: TypeHandle) -> String {
    ir_type_display_depth(module, handle, 0)
}

fn ir_type_display_depth(module: &Module, handle: TypeHandle, depth: usize) -> String {
    if depth > 12 {
        return "…".to_string();
    }
    let ty = match module.get_type(handle) {
        Some(found) => found,
        None => return format!("<invalid type #{}>", handle.raw()),
    };
    if let Some(name) = &ty.name {
        return name.clone();
    }
    match &ty.inner {
        TypeInner::Scalar(scalar) => ir_scalar_name(*scalar),
        TypeInner::Vector { size, scalar } => {
            format!("vec{}<{}>", size.count(), ir_scalar_name(*scalar))
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => format!(
            "mat{}x{}<{}>",
            columns.count(),
            rows.count(),
            ir_scalar_name(*scalar)
        ),
        TypeInner::Atomic(scalar) => format!("atomic<{}>", ir_scalar_name(*scalar)),
        TypeInner::Pointer { base, space } => format!(
            "ptr<{}, {}>",
            ir_space_text(*space),
            ir_type_display_depth(module, *base, depth + 1)
        ),
        TypeInner::Array { base, size, .. } => {
            let element = ir_type_display_depth(module, *base, depth + 1);
            match size {
                ArraySize::Dynamic => format!("array<{}>", element),
                ArraySize::Constant(n) => format!("array<{}, {}>", element, n),
                ArraySize::Pending(handle) => format!("array<{}, override#{}>", element, handle.raw()),
            }
        }
        TypeInner::Struct { members, .. } => {
            let mut out = String::from("struct { ");
            let mut i = 0;
            while i < members.len() {
                if i > 0 {
                    out.push_str(", ");
                }
                match &members[i].name {
                    Some(name) => out.push_str(name.as_str()),
                    None => out.push('_'),
                }
                out.push_str(": ");
                out.push_str(&ir_type_display_depth(module, members[i].ty, depth + 1));
                out.push_str(" @");
                out.push_str(&members[i].offset.to_string());
                i += 1;
            }
            out.push_str(" }");
            out
        }
        TypeInner::Image {
            dim,
            arrayed,
            class,
        } => {
            let dim_name = image_dim_text(*dim);
            let suffix = if *arrayed { "_array" } else { "" };
            match class {
                ImageClass::Sampled { kind, multi } => {
                    let scalar = match kind {
                        ScalarKind::Float => "f32",
                        ScalarKind::Sint => "i32",
                        ScalarKind::Uint => "u32",
                        _ => "?",
                    };
                    if *multi {
                        format!("texture_multisampled_{}<{}>", dim_name, scalar)
                    } else {
                        format!("texture_{}{}<{}>", dim_name, suffix, scalar)
                    }
                }
                ImageClass::Depth { multi } => {
                    if *multi {
                        format!("texture_depth_multisampled_{}", dim_name)
                    } else {
                        format!("texture_depth_{}{}", dim_name, suffix)
                    }
                }
                ImageClass::External => "texture_external".to_string(),
                ImageClass::Storage { format, access } => format!(
                    "texture_storage_{}{}<{}, {}>",
                    dim_name,
                    suffix,
                    format.wgsl_name(),
                    storage_access_text(*access)
                ),
            }
        }
        TypeInner::Sampler { comparison } => {
            if *comparison {
                "sampler_comparison".to_string()
            } else {
                "sampler".to_string()
            }
        }
        TypeInner::AccelerationStructure { .. } => "acceleration_structure".to_string(),
        TypeInner::RayQuery { .. } => "ray_query".to_string(),
        TypeInner::BindingArray { base, size } => format!(
            "binding_array<{}, {}>",
            ir_type_display_depth(module, *base, depth + 1),
            ir_array_size_text(*size)
        ),
    }
}

fn ir_type_kind(inner: &TypeInner) -> &'static str {
    match inner {
        TypeInner::Scalar(_) => "scalar",
        TypeInner::Vector { .. } => "vector",
        TypeInner::Matrix { .. } => "matrix",
        TypeInner::Atomic(_) => "atomic",
        TypeInner::Pointer { .. } => "pointer",
        TypeInner::Array { .. } => "array",
        TypeInner::Struct { .. } => "struct",
        TypeInner::Image { .. } => "image",
        TypeInner::Sampler { .. } => "sampler",
        TypeInner::AccelerationStructure { .. } => "acceleration_structure",
        TypeInner::RayQuery { .. } => "ray_query",
        TypeInner::BindingArray { .. } => "binding_array",
    }
}

fn ir_type_detail(inner: &TypeInner) -> String {
    match inner {
        TypeInner::Scalar(scalar) => format!("{} B", scalar.width),
        TypeInner::Vector { size, .. } => format!("{} lanes", size.count()),
        TypeInner::Matrix { columns, rows, .. } => {
            format!("{}×{} columns×rows", columns.count(), rows.count())
        }
        TypeInner::Atomic(_) => "atomic".to_string(),
        TypeInner::Pointer { space, .. } => ir_space_text(*space),
        TypeInner::Array { size, stride, .. } => {
            format!("stride {} B · size {}", stride, ir_array_size_text(*size))
        }
        TypeInner::Struct { members, size } => {
            format!("{} members · {} B", members.len(), size)
        }
        TypeInner::Image {
            dim,
            arrayed,
            class,
        } => format!(
            "image {} {}{}",
            image_dim_text(*dim),
            if *arrayed { "array " } else { "" },
            match class {
                ImageClass::Sampled { .. } => "sampled",
                ImageClass::Depth { .. } => "depth",
                ImageClass::External => "external",
                ImageClass::Storage { .. } => "storage",
            }
        ),
        TypeInner::Sampler { comparison } => {
            if *comparison {
                "comparison".to_string()
            } else {
                "regular".to_string()
            }
        }
        TypeInner::AccelerationStructure { .. } => "acceleration structure".to_string(),
        TypeInner::RayQuery { .. } => "ray query".to_string(),
        TypeInner::BindingArray { size, .. } => {
            format!("size {}", ir_array_size_text(*size))
        }
    }
}

fn binding_text(binding: &Binding) -> String {
    match binding {
        Binding::BuiltIn(builtin) => format!("@builtin({})", builtin.wgsl_name()),
        Binding::Location {
            location,
            interpolation,
            sampling,
            blend_src,
        } => {
            let mut out = format!("@location({})", location);
            if interpolation.is_some() || sampling.is_some() {
                out.push_str(" @interpolate(");
                if let Some(interp) = interpolation {
                    out.push_str(interp.wgsl_name());
                }
                if let Some(sample) = sampling {
                    if interpolation.is_some() {
                        out.push_str(", ");
                    }
                    out.push_str(sample.wgsl_name());
                }
                out.push(')');
            }
            if let Some(blend) = blend_src {
                out.push_str(&format!(" @blend_src({})", blend));
            }
            out
        }
    }
}

fn entry_arg_json(argument: &wgpu_rattle::naga_ir::FunctionArgument, module: &Module) -> J {
    ObjBuilder::new()
        .put_opt_s("name", argument.name.as_deref())
        .put_s("type", ir_type_display(module, argument.ty).as_str())
        .put_opt_s(
            "binding",
            argument.binding.as_ref().map(binding_text).as_deref(),
        )
        .finish()
}

fn global_name(module: &Module, index: usize) -> String {
    match module.global_variables.get(index) {
        Some(variable) => match &variable.name {
            Some(name) => name.clone(),
            None => format!("#{}", index),
        },
        None => format!("#{}", index),
    }
}

fn function_name(module: &Module, index: usize) -> String {
    match module.functions.get(index) {
        Some(function) => match &function.name {
            Some(name) => name.clone(),
            None => format!("#{}", index),
        },
        None => format!("#{}", index),
    }
}

fn stage_mask_names(mask: StageMask) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if mask.contains(StageMask::VERTEX) {
        out.push("vertex".to_string());
    }
    if mask.contains(StageMask::FRAGMENT) {
        out.push("fragment".to_string());
    }
    if mask.contains(StageMask::COMPUTE) {
        out.push("compute".to_string());
    }
    out
}

fn function_summary_json(
    module: &Module,
    function: &wgpu_rattle::naga_ir::Function,
    info: Option<&wgpu_rattle::naga_validate::FunctionInfo>,
) -> J {
    let mut named: Vec<String> = Vec::new();
    let mut i = 0;
    while i < function.named_expressions.len() {
        named.push(function.named_expressions[i].name.clone());
        i += 1;
    }
    let mut used_globals: Vec<String> = Vec::new();
    let mut called: Vec<String> = Vec::new();
    let mut stage_mask: Vec<String> = Vec::new();
    if let Some(info) = info {
        let mut k = 0;
        while k < info.used_globals.len() {
            used_globals.push(global_name(module, info.used_globals[k].index()));
            k += 1;
        }
        let mut k = 0;
        while k < info.called_functions.len() {
            called.push(function_name(module, info.called_functions[k].index()));
            k += 1;
        }
        stage_mask = stage_mask_names(info.stage_requirement);
    }
    let mut args: Vec<J> = Vec::new();
    let mut i = 0;
    while i < function.arguments.len() {
        args.push(entry_arg_json(&function.arguments[i], module));
        i += 1;
    }
    let result = match &function.result {
        Some(result) => ir_type_display(module, result.ty),
        None => String::new(),
    };
    let result_binding = match &function.result {
        Some(result) => match &result.binding {
            Some(binding) => binding_text(binding),
            None => String::new(),
        },
        None => String::new(),
    };
    ObjBuilder::new()
        .put("arguments", J::Arr(args))
        .put_opt_s("result", if result.is_empty() { None } else { Some(result.as_str()) })
        .put_opt_s(
            "resultBinding",
            if result_binding.is_empty() {
                None
            } else {
                Some(result_binding.as_str())
            },
        )
        .put("namedExpressions", str_arr(&named))
        .put("usedGlobals", str_arr(&used_globals))
        .put("calledFunctions", str_arr(&called))
        .put("stageMask", str_arr(&stage_mask))
        .put_count("localCount", function.local_variables.len())
        .put_count("expressionCount", function.expressions.len())
        .put_count("statementCount", function.body.len())
        .finish()
}

fn ir_json(module: &Module, info: Option<&ModuleInfo>) -> J {
    let mut types: Vec<J> = Vec::new();
    let mut i = 0;
    while i < module.types.len() {
        let ty = match module.types.get(i) {
            Some(found) => found,
            None => continue,
        };
        let display = match &ty.name {
            Some(name) => name.clone(),
            None => ir_type_display(module, TypeHandle::new(i as u32)),
        };
        let mut b = ObjBuilder::new()
            .put_count("handle", i)
            .put_opt_s("name", ty.name.as_deref())
            .put_s("kind", ir_type_kind(&ty.inner))
            .put_s("display", display.as_str())
            .put_s("detail", ir_type_detail(&ty.inner).as_str());
        if let TypeInner::Struct { members, .. } = &ty.inner {
            let mut rows: Vec<J> = Vec::new();
            let mut k = 0;
            while k < members.len() {
                rows.push(
                    ObjBuilder::new()
                        .put_opt_s("name", members[k].name.as_deref())
                        .put_s(
                            "type",
                            ir_type_display(module, members[k].ty).as_str(),
                        )
                        .put_count("offset", members[k].offset as usize)
                        .put_count("size", members[k].size as usize)
                        .put_count("align", members[k].align as usize)
                        .put_opt_s(
                            "binding",
                            members[k].binding.as_ref().map(binding_text).as_deref(),
                        )
                        .finish(),
                );
                k += 1;
            }
            b = b.put("members", J::Arr(rows));
        }
        types.push(b.finish());
        i += 1;
    }

    let mut constants: Vec<J> = Vec::new();
    let mut i = 0;
    while i < module.constants.len() {
        if let Some(c) = module.constants.get(i) {
            constants.push(
                ObjBuilder::new()
                    .put_opt_s("name", c.name.as_deref())
                    .put_s("type", ir_type_display(module, c.ty).as_str())
                    .put_s("init", format!("#{}", c.init.raw()).as_str())
                    .finish(),
            );
        }
        i += 1;
    }

    let mut overrides: Vec<J> = Vec::new();
    let mut i = 0;
    while i < module.overrides.len() {
        if let Some(o) = module.overrides.get(i) {
            overrides.push(
                ObjBuilder::new()
                    .put_opt_s("name", o.name.as_deref())
                    .put_opt_u32("id", o.id.map(|v| v as u32))
                    .put_s("type", ir_type_display(module, o.ty).as_str())
                    .put_opt_s(
                        "init",
                        o.init.map(|h| format!("#{}", h.raw())).as_deref(),
                    )
                    .finish(),
            );
        }
        i += 1;
    }

    let mut globals: Vec<J> = Vec::new();
    let mut i = 0;
    while i < module.global_variables.len() {
        if let Some(g) = module.global_variables.get(i) {
            let mut b = ObjBuilder::new()
                .put_opt_s("name", g.name.as_deref())
                .put_s("space", g.space.wgsl_name())
                .put_s("spaceDisplay", ir_space_text(g.space).as_str())
                .put_s("type", ir_type_display(module, g.ty).as_str())
                .put("hasInit", J::Bool(g.init.is_some()))
                .put_opt_s(
                    "binding",
                    g.binding
                        .map(|binding| format!("@group({}) @binding({})", binding.group, binding.binding))
                        .as_deref(),
                );
            let mut decorations: Vec<String> = Vec::new();
            if g.memory_decorations.contains(wgpu_rattle::naga_ir::MemoryDecorations::COHERENT) {
                decorations.push("coherent".to_string());
            }
            if g.memory_decorations.contains(wgpu_rattle::naga_ir::MemoryDecorations::VOLATILE) {
                decorations.push("volatile".to_string());
            }
            b = b.put("decorations", str_arr(&decorations));
            globals.push(b.finish());
        }
        i += 1;
    }

    let mut functions: Vec<J> = Vec::new();
    let mut i = 0;
    while i < module.functions.len() {
        if let Some(f) = module.functions.get(i) {
            let name = f
                .name
                .clone()
                .unwrap_or_else(|| format!("#{}", i));
            let info_i = info.and_then(|info| info.functions.get(i));
            let summary = function_summary_json(module, f, info_i);
            functions.push(
                ObjBuilder::new()
                    .put_s("name", name.as_str())
                    .put("summary", summary)
                    .finish(),
            );
        }
        i += 1;
    }

    let mut entry_points: Vec<J> = Vec::new();
    let mut i = 0;
    while i < module.entry_points.len() {
        let ep = &module.entry_points[i];
        let ep_info = info.and_then(|info| info.entry_points.get(i));
        let summary = function_summary_json(module, &ep.function, ep_info.map(|e| &e.function));
        let mut b = ObjBuilder::new()
            .put_s("name", ep.name.as_str())
            .put_s("stage", ep.stage.as_str())
            .put("workgroupSize", u32_arr(&ep.workgroup_size))
            .put(
                "hasWorkgroupOverrides",
                J::Bool(ep.workgroup_size_overrides.is_some()),
            )
            .put("summary", summary);
        if let Some(ep_info) = ep_info {
            b = b
                .put("inputLocations", u32_arr(&ep_info.input_locations))
                .put("outputLocations", u32_arr(&ep_info.output_locations))
                .put(
                    "inputBuiltins",
                    str_arr(&builtin_names(&ep_info.input_builtins)),
                )
                .put(
                    "outputBuiltins",
                    str_arr(&builtin_names(&ep_info.output_builtins)),
                );
        }
        entry_points.push(b.finish());
        i += 1;
    }

    // Module directives carried through lowering. Unlike the parser AST they
    // have no spans; the spelling is preserved so emission can round-trip it.
    let mut directives: Vec<J> = Vec::new();
    let mut i = 0;
    while i < module.directives.len() {
        let directive = &module.directives[i];
        directives.push(
            ObjBuilder::new()
                .put_s("kind", directive.kind.as_str())
                .put_s("name", directive.name.as_str())
                .put_opt_s("severity", directive.severity.map(|value| value.as_str()))
                .finish(),
        );
        i += 1;
    }

    let counts = obj(vec![
        ("directives", J::count(module.directives.len())),
        ("types", J::count(module.types.len())),
        ("constants", J::count(module.constants.len())),
        ("overrides", J::count(module.overrides.len())),
        ("globals", J::count(module.global_variables.len())),
        (
            "globalExpressions",
            J::count(module.global_expressions.len()),
        ),
        ("functions", J::count(module.functions.len())),
        ("entryPoints", J::count(module.entry_points.len())),
    ]);

    obj(vec![
        ("counts", counts),
        ("directives", J::Arr(directives)),
        ("enabledExtensions", str_arr(&module.enabled_extensions())),
        ("requiredExtensions", str_arr(&module.required_extensions())),
        ("types", J::Arr(types)),
        ("constants", J::Arr(constants)),
        ("overrides", J::Arr(overrides)),
        ("globals", J::Arr(globals)),
        ("functions", J::Arr(functions)),
        ("entryPoints", J::Arr(entry_points)),
    ])
}

fn builtin_names(builtins: &[wgpu_rattle::naga_ir::BuiltIn]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < builtins.len() {
        out.push(builtins[i].wgsl_name().to_string());
        i += 1;
    }
    out
}

// ===========================================================================
// Validation stage
// ===========================================================================

fn validation_json(info: &ModuleInfo, module: &Module) -> J {
    let mut functions: Vec<J> = Vec::new();
    let mut i = 0;
    while i < info.functions.len() {
        let f = &info.functions[i];
        let mut used: Vec<String> = Vec::new();
        let mut k = 0;
        while k < f.used_globals.len() {
            used.push(global_name(module, f.used_globals[k].index()));
            k += 1;
        }
        let mut called: Vec<String> = Vec::new();
        let mut k = 0;
        while k < f.called_functions.len() {
            called.push(function_name(module, f.called_functions[k].index()));
            k += 1;
        }
        functions.push(
            ObjBuilder::new()
                .put_s("name", function_name(module, i).as_str())
                .put("stageMask", str_arr(&stage_mask_names(f.stage_requirement)))
                .put("usedGlobals", str_arr(&used))
                .put("calledFunctions", str_arr(&called))
                .put_count("expressionCount", f.expression_types.len())
                .finish(),
        );
        i += 1;
    }

    let mut entry_points: Vec<J> = Vec::new();
    let mut i = 0;
    while i < info.entry_points.len() {
        let ep = &info.entry_points[i];
        let f = &ep.function;
        let mut used: Vec<String> = Vec::new();
        let mut k = 0;
        while k < f.used_globals.len() {
            used.push(global_name(module, f.used_globals[k].index()));
            k += 1;
        }
        let mut called: Vec<String> = Vec::new();
        let mut k = 0;
        while k < f.called_functions.len() {
            called.push(function_name(module, f.called_functions[k].index()));
            k += 1;
        }
        let mut arg_bindings: Vec<J> = Vec::new();
        let mut k = 0;
        while k < ep.argument_bindings.len() {
            arg_bindings.push(J::opt_s(
                ep.argument_bindings[k].as_ref().map(binding_text).as_deref(),
            ));
            k += 1;
        }
        entry_points.push(
            ObjBuilder::new()
                .put_s("name", ep.name.as_str())
                .put_s("stage", ep.stage.as_str())
                .put("workgroupSize", u32_arr(&ep.workgroup_size))
                .put(
                    "hasWorkgroupOverrides",
                    J::Bool(ep.workgroup_size_overrides.is_some()),
                )
                .put("inputLocations", u32_arr(&ep.input_locations))
                .put("outputLocations", u32_arr(&ep.output_locations))
                .put("inputBuiltins", str_arr(&builtin_names(&ep.input_builtins)))
                .put(
                    "outputBuiltins",
                    str_arr(&builtin_names(&ep.output_builtins)),
                )
                .put("argumentBindings", J::Arr(arg_bindings))
                .put_opt_s(
                    "resultBinding",
                    ep.result_binding.as_ref().map(binding_text).as_deref(),
                )
                .put("stageMask", str_arr(&stage_mask_names(f.stage_requirement)))
                .put("usedGlobals", str_arr(&used))
                .put("calledFunctions", str_arr(&called))
                .put_count("expressionCount", f.expression_types.len())
                .put_count("namedExpressionCount", f.named_expressions.len())
                .finish(),
        );
        i += 1;
    }

    let counts = obj(vec![
        ("directives", J::count(module.directives.len())),
        (
            "enabledExtensions",
            J::count(info.enabled_extensions.len()),
        ),
        (
            "requiredExtensions",
            J::count(info.required_extensions.len()),
        ),
        ("types", J::count(info.type_flags.len())),
        ("typeLayouts", J::count(info.type_layouts.len())),
        (
            "globalExpressions",
            J::count(info.global_expression_types.len()),
        ),
        ("constants", J::count(info.constant_types.len())),
        ("overrides", J::count(info.override_types.len())),
        (
            "globalVariables",
            J::count(info.global_variable_types.len()),
        ),
        ("functions", J::count(info.functions.len())),
        ("entryPoints", J::count(info.entry_points.len())),
        (
            "expressionTypesResolved",
            J::count(validation_expression_count(info)),
        ),
    ]);

    obj(vec![
        ("counts", counts),
        (
            "enabledExtensions",
            str_arr(&info.enabled_extensions),
        ),
        (
            "requiredExtensions",
            str_arr(&info.required_extensions),
        ),
        ("functions", J::Arr(functions)),
        ("entryPoints", J::Arr(entry_points)),
    ])
}
