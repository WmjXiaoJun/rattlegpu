//! The WGSL round-trip pipeline: parse → semantics → lower → validate → emit.
//!
//! This module wires the WGSL front end and the IR back end together:
//!
//! ```text
//! WGSL source
//!   -> wgsl_parser::parse_module          (AST, byte spans)
//!   -> wgsl_semantics::SemanticProgram    (type checking, names, layout)
//!   -> wgsl_lower::lower_module           (Naga-style IR)
//!   -> naga_validate::validate_module     (IR validation + ModuleInfo)
//!   -> wgsl_emit::emit_validated          (WGSL source)
//! ```
//!
//! # Entry points
//!
//! * [`compile_wgsl`] runs all five stages with the default
//!   [`ValidationOptions`] and returns a [`Compilation`] holding every
//!   intermediate artifact.
//! * [`compile_wgsl_with_options`] is the same with explicit validator
//!   options.
//! * [`compile_ir`] / [`compile_ir_with_options`] validate and emit an
//!   already-lowered [`Module`] (no WGSL parser/AST/semantic stage).
//! * [`roundtrip_wgsl`] compiles a source, compiles the emitted WGSL again
//!   and returns both [`Compilation`]s ([`Roundtrip::wgsl_stable`] reports
//!   whether re-emission was textually identical).
//! * [`parse_and_check`] runs only the parse and semantics stages (useful for
//!   callers that want to inspect the [`SemanticProgram`]).
//! * Module directives (`enable`, `requires`, `diagnostic`) are carried
//!   through every stage: the semantic program exposes `enabled_extensions`
//!   and `required_extensions`, the lowered IR keeps `Module::directives`,
//!   and emission re-emits them before all declarations. Directive shaders
//!   (including extension-gated built-ins such as `enable primitive_index;`)
//!   therefore compile and round-trip through [`roundtrip_wgsl`].
//!
//! # Errors
//!
//! Every stage failure is a [`PipelineError`] carrying:
//!
//! * `stage`: the [`PipelineStage`] that failed (`Parse`, `Semantics`, `Lower`,
//!   `Validate` or `Emit`);
//! * `message`: a human-readable summary of the first error;
//! * `span`: the source byte span for the parse/semantics/lower stages (`None`
//!   for IR-level validation and emission failures, whose diagnostics refer to
//!   IR entities instead);
//! * `error`: the stage-specific [`PipelineErrorDetail`] holding the original
//!   error value (all semantic errors are kept for the `Semantics` stage).
//!
//! Like the rest of the crate the error does not implement `Display` or
//! `std::error::Error` (Rattle-friendly); use [`PipelineError::message`],
//! [`PipelineError::span`] and [`PipelineError::position`].
//!
//! # Rattle
//!
//! Owned data, index loops and plain helpers only: no closures, no iterator
//! adapters, no `unsafe`, no `format!`, no `unwrap`/`expect`/`panic!`.
//!
//! # Example
//!
//! ```
//! use wgpu_rattle::wgsl_pipeline::{compile_wgsl, PipelineStage};
//!
//! let compiled = compile_wgsl("@compute @workgroup_size(1) fn main() {}").unwrap();
//! assert_eq!(compiled.module.entry_points.len(), 1);
//! assert!(compiled.wgsl.contains("@compute"));
//! assert!(compiled.wgsl.contains("@workgroup_size(1, 1, 1)"));
//!
//! let error = compile_wgsl("@compute fn main( {").unwrap_err();
//! assert_eq!(error.stage, PipelineStage::Parse);
//! assert!(error.span.is_some());
//!
//! // Missing @workgroup_size is a semantic error with a source span.
//! let error = compile_wgsl("@compute fn main() {}").unwrap_err();
//! assert_eq!(error.stage, PipelineStage::Semantics);
//! assert!(error.span.is_some());
//! ```

use crate::naga_ir::Module;
use crate::naga_validate::{validate_module, ModuleInfo, ValidationError, ValidationOptions};
use crate::wgsl_emit::{
    emit_validated, EmitError, EmitOptions,
};
use crate::wgsl_lexer::{SourcePosition, Span};
use crate::wgsl_lower::{lower_module, LowerError};
use crate::wgsl_parser::{parse_module, Module as AstModule, ParseError};
use crate::wgsl_semantics::{SemanticError, SemanticProgram};

// ===========================================================================
// Stages and errors
// ===========================================================================

/// The pipeline stage that produced a [`PipelineError`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipelineStage {
    /// `wgsl_parser::parse_module`.
    Parse,
    /// `wgsl_semantics::SemanticProgram::check`.
    Semantics,
    /// `wgsl_lower::lower_module`.
    Lower,
    /// `naga_validate::validate_module`.
    Validate,
    /// `wgsl_emit::emit_validated`.
    Emit,
}

impl PipelineStage {
    /// The stage name: `"parse"`, `"semantics"`, `"lower"`, `"validate"` or
    /// `"emit"`.
    pub fn as_str(self) -> &'static str {
        match self {
            PipelineStage::Parse => "parse",
            PipelineStage::Semantics => "semantics",
            PipelineStage::Lower => "lower",
            PipelineStage::Validate => "validate",
            PipelineStage::Emit => "emit",
        }
    }
}

/// The original stage-specific error value held by a [`PipelineError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineErrorDetail {
    /// The parser rejected the source text.
    Parse(ParseError),
    /// The semantic checker rejected the source text (all errors, sorted by
    /// span).
    Semantics(Vec<SemanticError>),
    /// The lowerer rejected a semantically valid module.
    Lower(LowerError),
    /// The IR validator rejected the lowered module.
    Validate(ValidationError),
    /// The emitter rejected a validated module.
    Emit(EmitError),
}

/// A stage-aware failure from [`compile_wgsl`] or one of its helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineError {
    /// Which pipeline stage failed.
    pub stage: PipelineStage,
    /// A human-readable summary of the first error of that stage.
    pub message: String,
    /// The byte span in the original WGSL source, when the failing stage has
    /// source positions (parse, semantics, lower).
    pub span: Option<Span>,
    /// The original stage-specific error value.
    pub error: PipelineErrorDetail,
}

impl PipelineError {
    /// The human-readable message of the first error.
    pub fn message(&self) -> &str {
        self.message.as_str()
    }

    /// The source byte span, when available.
    pub fn span(&self) -> Option<Span> {
        self.span
    }

    /// The 1-based line/column position of [`PipelineError::span`] inside
    /// `source`, when a span is available.
    pub fn position(&self, source: &str) -> Option<SourcePosition> {
        match self.span {
            Some(span) => Some(span.start_position(source)),
            None => None,
        }
    }

    /// The stage that failed.
    pub fn stage(&self) -> PipelineStage {
        self.stage
    }

    /// The semantic errors, for a failure in the semantics stage.
    pub fn semantic_errors(&self) -> Option<&[SemanticError]> {
        match &self.error {
            PipelineErrorDetail::Semantics(errors) => Some(errors.as_slice()),
            _ => None,
        }
    }

    fn from_parse(error: ParseError) -> PipelineError {
        PipelineError {
            stage: PipelineStage::Parse,
            message: copy_text(error.message.as_str()),
            span: Some(error.span),
            error: PipelineErrorDetail::Parse(error),
        }
    }

    fn from_semantics(errors: Vec<SemanticError>) -> PipelineError {
        let mut message = String::new();
        let mut span: Option<Span> = None;
        match errors.first() {
            Some(first) => {
                message.push_str(first.message.as_str());
                span = Some(first.span);
            }
            None => {
                message.push_str("semantic analysis failed without a diagnostic");
            }
        }
        PipelineError {
            stage: PipelineStage::Semantics,
            message,
            span,
            error: PipelineErrorDetail::Semantics(errors),
        }
    }

    fn from_lower(error: LowerError) -> PipelineError {
        PipelineError {
            stage: PipelineStage::Lower,
            message: copy_text(error.message.as_str()),
            span: Some(error.span),
            error: PipelineErrorDetail::Lower(error),
        }
    }

    fn from_validate(error: ValidationError) -> PipelineError {
        PipelineError {
            stage: PipelineStage::Validate,
            message: copy_text(error.message.as_str()),
            span: None,
            error: PipelineErrorDetail::Validate(error),
        }
    }

    fn from_emit(error: EmitError) -> PipelineError {
        PipelineError {
            stage: PipelineStage::Emit,
            message: copy_text(error.message.as_str()),
            span: None,
            error: PipelineErrorDetail::Emit(error),
        }
    }
}

fn copy_text(text: &str) -> String {
    let mut owned = String::new();
    owned.push_str(text);
    owned
}

// ===========================================================================
// Results
// ===========================================================================

/// The successful result of the full WGSL → IR → WGSL pipeline, holding the
/// artifact of every stage.
#[derive(Clone, Debug, PartialEq)]
pub struct Compilation {
    /// The parsed AST (parse stage).
    pub ast: AstModule,
    /// The checked semantic program (semantics stage).
    pub semantics: SemanticProgram,
    /// The lowered Naga-style IR module (lower stage).
    pub module: Module,
    /// The validator's [`ModuleInfo`] for the lowered module (validate stage).
    pub info: ModuleInfo,
    /// The emitted WGSL text (emit stage).
    pub wgsl: String,
}

impl Compilation {
    /// The number of entry points in the emitted module.
    pub fn entry_point_count(&self) -> usize {
        self.module.entry_points.len()
    }

    /// The externally visible names of the entry points, in declaration order.
    pub fn entry_point_names(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        let mut i = 0;
        while i < self.module.entry_points.len() {
            names.push(copy_text(self.module.entry_points[i].name.as_str()));
            i += 1;
        }
        names
    }
}

/// The result of validating and emitting an already-lowered IR module.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledIr {
    /// The validated IR module.
    pub module: Module,
    /// The validator's [`ModuleInfo`].
    pub info: ModuleInfo,
    /// The emitted WGSL text.
    pub wgsl: String,
}

/// The result of [`roundtrip_wgsl`]: the first compilation and the
/// compilation of its emitted WGSL.
#[derive(Clone, Debug, PartialEq)]
pub struct Roundtrip {
    /// Compilation of the original source.
    pub first: Compilation,
    /// Compilation of `first.wgsl`.
    pub second: Compilation,
}

impl Roundtrip {
    /// Whether the second emission is textually identical to the first.
    pub fn wgsl_stable(&self) -> bool {
        self.first.wgsl.as_str() == self.second.wgsl.as_str()
    }

    /// Whether the emitted text survived the round trip without changes.
    pub fn is_stable(&self) -> bool {
        self.wgsl_stable()
    }
}

// ===========================================================================
// Pipeline
// ===========================================================================

/// Parse and semantically check WGSL source without lowering it.
pub fn parse_and_check(source: &str) -> Result<(AstModule, SemanticProgram), PipelineError> {
    let ast = match parse_module(source) {
        Ok(value) => value,
        Err(error) => return Err(PipelineError::from_parse(error)),
    };
    let semantics = match SemanticProgram::check(&ast) {
        Ok(value) => value,
        Err(errors) => return Err(PipelineError::from_semantics(errors)),
    };
    Ok((ast, semantics))
}

/// Compile WGSL source through all five stages with the default validator
/// options.
pub fn compile_wgsl(source: &str) -> Result<Compilation, PipelineError> {
    let options = ValidationOptions::default();
    compile_wgsl_with_options(source, &options)
}

/// Compile WGSL source through all five stages with explicit validator
/// options.
pub fn compile_wgsl_with_options(
    source: &str,
    validation_options: &ValidationOptions,
) -> Result<Compilation, PipelineError> {
    let ast = match parse_module(source) {
        Ok(value) => value,
        Err(error) => return Err(PipelineError::from_parse(error)),
    };
    let semantics = match SemanticProgram::check(&ast) {
        Ok(value) => value,
        Err(errors) => return Err(PipelineError::from_semantics(errors)),
    };
    let module = match lower_module(&ast, &semantics) {
        Ok(value) => value,
        Err(error) => return Err(PipelineError::from_lower(error)),
    };
    let info = match validate_module(&module, validation_options) {
        Ok(value) => value,
        Err(error) => return Err(PipelineError::from_validate(error)),
    };
    let emit_options = EmitOptions::default();
    let wgsl = match emit_validated(&module, &info, &emit_options) {
        Ok(value) => value,
        Err(error) => return Err(PipelineError::from_emit(error)),
    };
    Ok(Compilation {
        ast,
        semantics,
        module,
        info,
        wgsl,
    })
}

/// Validate and emit an already-lowered IR module with the default validation
/// and emission options.
pub fn compile_ir(
    module: Module,
    validation_options: &ValidationOptions,
) -> Result<CompiledIr, PipelineError> {
    let emit_options = EmitOptions::default();
    compile_ir_with_options(module, validation_options, &emit_options)
}

/// Validate and emit an already-lowered IR module with explicit validation
/// and emission options.
pub fn compile_ir_with_options(
    module: Module,
    validation_options: &ValidationOptions,
    emit_options: &EmitOptions,
) -> Result<CompiledIr, PipelineError> {
    let info = match validate_module(&module, validation_options) {
        Ok(value) => value,
        Err(error) => return Err(PipelineError::from_validate(error)),
    };
    let wgsl = match emit_validated(&module, &info, emit_options) {
        Ok(value) => value,
        Err(error) => return Err(PipelineError::from_emit(error)),
    };
    Ok(CompiledIr { module, info, wgsl })
}

/// Compile `source`, compile the emitted WGSL again, and return both
/// compilations. [`Roundtrip::wgsl_stable`] reports whether re-emission was
/// textually identical.
pub fn roundtrip_wgsl(source: &str) -> Result<Roundtrip, PipelineError> {
    let first = compile_wgsl(source)?;
    let second = compile_wgsl(first.wgsl.as_str())?;
    Ok(Roundtrip { first, second })
}
