//! Lowering from the WGSL AST + semantic program to the Naga-style IR.
//!
//! This module is the bridge between the WGSL front end
//! ([`crate::wgsl_parser`], [`crate::wgsl_semantics`]) and the data model in
//! [`crate::naga_ir`]. It consumes a parsed module that has already passed
//! [`crate::wgsl_semantics::SemanticProgram::check`] and produces a
//! [`naga_ir::Module`] whose invariants follow the list in [`crate::naga_ir`].
//!
//! The entry point is
//!
//! ```
//! use wgpu_rattle::wgsl_lower::lower_module;
//! use wgpu_rattle::wgsl_parser::parse_module;
//! use wgpu_rattle::wgsl_semantics::SemanticProgram;
//!
//! let source = "@compute @workgroup_size(1) fn main() {}";
//! let ast = parse_module(source).unwrap();
//! let semantics = SemanticProgram::check(&ast).unwrap();
//! let module = lower_module(&ast, &semantics).unwrap();
//! assert_eq!(module.entry_points.len(), 1);
//! assert_eq!(module.entry_points[0].workgroup_size, [1, 1, 1]);
//! ```
//!
//! # Supported subset
//!
//! The lowering covers the WGSL subset that [`crate::wgsl_semantics`]
//! accepts, with the following concrete pieces implemented:
//!
//! * **Types**: scalars (`bool`, `i32`, `u32`, `f16`, `f32`, `f64`, `i64`,
//!   `u64`), vectors, matrices, arrays (constant, override-sized
//!   [`naga_ir::ArraySize::Pending`], runtime-sized [`naga_ir::ArraySize::Dynamic`])
//!   with the element stride computed by the semantic layout, structures with
//!   member `offset`/`align`/`size` and struct `size` from the semantic
//!   layout, pointers (all six address spaces; storage access bits),
//!   `atomic<T>`, textures (sampled, multisampled, depth, storage, external,
//!   arrayed), samplers, comparison samplers and `binding_array<T, N>`.
//!   Named structs are lowered once and reused by handle.
//! * **Module scope**: `const` and `override` declarations (including
//!   composite constant initializers), global `var<...>` declarations with
//!   `@group`/`@binding` resource bindings and initializers, `@id` on
//!   overrides, memory decorations (`@coherent` / `@volatile` when present in
//!   the AST), and the module directives (`enable`, `requires`, `diagnostic`)
//!   copied in source order to [`naga_ir::Module::directives`]. All
//!   initializers live in [`naga_ir::Module::global_expressions`];
//!   constants/overrides are emitted lazily in dependency order so operands
//!   always precede their users.
//! * **Functions**: helper function signatures first (so forward calls work),
//!   then bodies; entry points own their [`naga_ir::Function`], with
//!   `@location`/`@builtin`/`@interpolate`/`@blend_src`/`@invariant` bindings
//!   on arguments, results and struct IO members; compute
//!   `@workgroup_size` (defaults, `const` expressions and override-dependent
//!   dimensions via [`naga_ir::EntryPoint::workgroup_size_overrides`]).
//! * **Statements**: `let` (named expressions), local `var` (explicit
//!   `Statement::Store`, `LocalVariable::init` is always `None`), local
//!   `const`, blocks and lexical scopes, `return`, `if`/`else`, `for`,
//!   `while`, `loop`/`continuing`/`break if`, `switch` (multi-selector
//!   clauses and `default` among the selectors are expanded to naga
//!   [`naga_ir::SwitchCase`] entries with cloned clause bodies; selectors are
//!   evaluated as constants and lowered to [`naga_ir::SwitchValue`],
//!   `break` inside a clause exits the switch), `break`, `continue`,
//!   `discard`, `_ = expr`, simple and compound assignment, `++`/`--`, expression
//!   statements, helper calls, atomics, barriers, `workgroupUniformLoad` and
//!   `textureStore`.
//! * **Expressions**: literals (with abstract-numeric concretization and
//!   implicit conversions), module/local identifiers, unary/binary operators,
//!   `select`, `bitcast`, scalar/vector/matrix/array/struct constructors
//!   (including splats, flattening and conversion constructors), indexing,
//!   struct member access and vector swizzles, pointer `&`/`*`, array length,
//!   texture sampling/load/query, derivatives, relational functions and the
//!   math/data-packing builtins. User function calls are lowered to
//!   `Statement::Call` + `Expression::CallResult`; atomics and uniform
//!   workgroup loads become their dedicated statements.
//!
//! # Deliberate deviations / unsupported surface
//!
//! * Expressions are in one flat function arena (the IR has no `Emit`
//!   statement); the lowerer only keeps the invariant that every operand has
//!   a smaller arena index than its user. Side-effecting expressions
//!   (calls, atomics) are hoisted as statements at the current evaluation
//!   point. Consequently `&&` / `||` do not short-circuit calls on the right
//!   operand.
//! * Local initializers are always emitted as an explicit `Statement::Store`
//!   at the declaration point (`LocalVariable::init` stays `None`), so that
//!   declarations inside loops re-initialize every iteration. `var x: T;`
//!   stores `Expression::ZeroValue(T)` explicitly.
//! * `Function::named_expressions` is a flat list in the IR, while WGSL
//!   `let` scopes may shadow a name. Shadowed `let` bindings therefore get
//!   unique diagnostic names (`x`, `x_2`, `x_3`, ...), and a `let` that
//!   aliases an already-named numeric scalar/vector/matrix expression gets a
//!   fresh identity `As` conversion so both names can be recorded. Aliases of
//!   other shapes (structs, arrays, pointers) stay unnamed: IR names are
//!   debug-only, and the IR requires names and named handles to be unique.
//! * `@interpolate` defaults: float locations without an explicit qualifier
//!   get `Interpolation::Perspective`, non-float locations get
//!   `Interpolation::Flat` (required by naga for integer locations).
//! * `atomicCompareExchangeWeak`, `modf` and `frexp` are not lowered (their
//!   result is a synthesized struct that the semantic type model does not
//!   name); they produce a clear [`LowerErrorKind::UnsupportedBuiltin`].
//!   Complex override-sized array lengths other than a single override
//!   identifier (e.g. `array<f32, N * 2>`) are rejected; expressions using
//!   overrides with defaults are constant-folded to `ArraySize::Constant`.
//! * `switch`: a WGSL clause with several selectors (`case 1, 2: { ... }`)
//!   or `default` combined with case selectors is lowered to one
//!   [`naga_ir::SwitchCase`] per selector, each with its own copy of the
//!   clause body. Re-emission therefore expands such a clause into several
//!   single-selector clauses, and the body's expression/`let` handles are
//!   duplicated accordingly. The switch selector type is settled the same
//!   way as the semantic checker (the common concrete integer scalar type of
//!   the selector and all case selectors, i32 when all are abstract), and
//!   abstract selectors are converted to it. Case selector values are
//!   evaluated with [`crate::wgsl_const_eval`] against the module constants
//!   (and local `const`s declared before the switch), so a selector value
//!   the semantic mini evaluator could not compute does not reach lowering.
//! * Handles (texture/sampler/binding array) are only supported at module
//!   scope, as in WGSL.
//! * Local `var`/`let`/`const` types are re-resolved from the AST (the
//!   semantic layer does not publish per-local types); module-level types are
//!   taken from the semantic program.
//!
//! # Rattle
//!
//! This file is written for the Rattle Rust dialect: owned `Vec`/`String`/
//! `Option` data, plain `while` loops, explicit index loops, `match`, no
//! closures, no iterator adapters, no `unsafe`, no `format!`, no `unwrap` /
//! `expect` / `panic!`. Errors are returned as [`LowerError`].

use crate::naga_ir as ir;
use crate::wgsl_const_eval as ceval;
use crate::wgsl_lexer::{Number, Span};
use crate::wgsl_parser as ast;
use crate::wgsl_parser::{
    Attribute, BinaryOp as AstBinaryOp, Block as AstBlock, ConstDecl, Expr, ExprKind,
    FunctionDecl, Literal as AstLiteral, Module as AstModule, ModuleItem, OverrideDecl,
    ShaderStage as AstStage, Statement as AstStatement, StatementKind, StructDecl,
    SwitchCase as AstSwitchCase, SwitchSelector, TemplateArg, Type as AstType, TypeKind,
    UnaryOp as AstUnaryOp, VarDecl,
};
use crate::wgsl_semantics as sem;
use crate::wgsl_semantics::{
    AccessMode, AddressSpace as SemAddressSpace, ArraySize as SemArraySize, ConstValue,
    EntryPointInfo, FunctionInfo, ScalarType, SemanticProgram, StructInfo, Type as SemType,
};

// ===========================================================================
// Errors
// ===========================================================================

/// Why lowering failed.
///
/// Lowering is only expected to fail on constructs outside the supported
/// subset (or on a module that was not semantic-checked); the semantic checker
/// remains the primary source of user-facing diagnostics. Every error carries
/// a source [`Span`] and a human-readable message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LowerErrorKind {
    /// A statement or expression form has no lowering yet.
    UnsupportedConstruct,
    /// A builtin function is not in the supported subset.
    UnsupportedBuiltin,
    /// A type form has no lowering yet.
    UnsupportedType,
    /// An expression form has no lowering yet.
    UnsupportedExpression,
    /// The AST and semantic program disagree, or the semantic program is
    /// missing a declaration the AST has (defensive; usually a bug).
    InvalidModule,
    /// A value type does not match the expected type during lowering.
    TypeMismatch,
    /// A name could not be resolved while lowering.
    UnresolvedName,
    /// An internal invariant of the lowerer was violated (defensive).
    Internal,
}

/// A lowering diagnostic: a [`LowerErrorKind`], a message and a source span.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LowerError {
    /// The category of the failure.
    pub kind: LowerErrorKind,
    /// A human-readable description.
    pub message: String,
    /// Byte span of the offending source text.
    pub span: Span,
}

impl LowerError {
    /// Construct an error from a kind, message and span.
    pub fn new(kind: LowerErrorKind, message: &str, span: Span) -> LowerError {
        LowerError {
            kind,
            message: copy_text(message),
            span,
        }
    }

    /// The human-readable message.
    pub fn message(&self) -> &str {
        self.message.as_str()
    }

    /// The source span of the offending construct.
    pub fn span(&self) -> Span {
        self.span
    }
}

fn error(kind: LowerErrorKind, message: &str, span: Span) -> LowerError {
    LowerError::new(kind, message, span)
}

fn error_text(kind: LowerErrorKind, message: String, span: Span) -> LowerError {
    LowerError { kind, message, span }
}

// ===========================================================================
// Small string helpers (no format!, Rattle-friendly)
// ===========================================================================

fn copy_text(text: &str) -> String {
    let mut owned = String::new();
    owned.push_str(text);
    owned
}

fn append_str(out: &mut String, text: &str) {
    out.push_str(text);
}

fn append_u32(out: &mut String, value: u32) {
    append_i64(out, value as i64);
}

fn append_i64(out: &mut String, value: i64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let negative = value < 0;
    let mut magnitude: u64 = if negative {
        (value as i128 * -1) as u64
    } else {
        value as u64
    };
    let mut digits: [u8; 20] = [0; 20];
    let mut count: usize = 0;
    while magnitude > 0 {
        digits[count] = b'0' + (magnitude % 10) as u8;
        count += 1;
        magnitude /= 10;
    }
    if negative {
        out.push('-');
    }
    let mut i = count;
    while i > 0 {
        i -= 1;
        out.push(digits[i] as char);
    }
}

fn append_quoted(out: &mut String, name: &str) {
    out.push('`');
    out.push_str(name);
    out.push('`');
}

fn message_with_name(prefix: &str, name: &str, suffix: &str) -> String {
    let mut out = String::new();
    append_str(&mut out, prefix);
    append_str(&mut out, name);
    append_str(&mut out, suffix);
    out
}

// ===========================================================================
// Standalone AST lookup helpers
// ===========================================================================

fn find_struct_decl<'a>(module: &'a AstModule, name: &str) -> Option<&'a StructDecl> {
    let mut i: usize = 0;
    while i < module.items.len() {
        if let ModuleItem::Struct(decl) = &module.items[i] {
            if decl.name.as_str() == name {
                return Some(decl);
            }
        }
        i += 1;
    }
    None
}

fn find_alias_decl<'a>(module: &'a AstModule, name: &str) -> Option<&'a ast::AliasDecl> {
    let mut i: usize = 0;
    while i < module.items.len() {
        if let ModuleItem::Alias(decl) = &module.items[i] {
            if decl.name.as_str() == name {
                return Some(decl);
            }
        }
        i += 1;
    }
    None
}

fn find_const_decl<'a>(module: &'a AstModule, name: &str) -> Option<&'a ConstDecl> {
    let mut i: usize = 0;
    while i < module.items.len() {
        if let ModuleItem::Const(decl) = &module.items[i] {
            if decl.name.as_str() == name {
                return Some(decl);
            }
        }
        i += 1;
    }
    None
}

fn find_override_decl<'a>(module: &'a AstModule, name: &str) -> Option<&'a OverrideDecl> {
    let mut i: usize = 0;
    while i < module.items.len() {
        if let ModuleItem::Override(decl) = &module.items[i] {
            if decl.name.as_str() == name {
                return Some(decl);
            }
        }
        i += 1;
    }
    None
}

fn find_function_decl<'a>(module: &'a AstModule, name: &str) -> Option<&'a FunctionDecl> {
    let mut i: usize = 0;
    while i < module.items.len() {
        if let ModuleItem::Function(decl) = &module.items[i] {
            if decl.name.as_str() == name {
                return Some(decl);
            }
        }
        i += 1;
    }
    None
}

fn find_var_decl<'a>(module: &'a AstModule, name: &str) -> Option<&'a VarDecl> {
    let mut i: usize = 0;
    while i < module.items.len() {
        if let ModuleItem::GlobalVar(decl) = &module.items[i] {
            if decl.name.as_str() == name {
                return Some(decl);
            }
        }
        i += 1;
    }
    None
}

/// Follow alias names in an AST type down to an `array<T, N>` type, returning
/// its element type and (optional) count expression.
fn array_ast_parts<'a>(
    module: &'a AstModule,
    ty: &'a AstType,
) -> (Option<&'a AstType>, Option<&'a Expr>) {
    let mut current: &'a AstType = ty;
    let mut guard: usize = 0;
    while guard < 32 {
        match &current.kind {
            TypeKind::Array { element, count } => {
                let count_ref: Option<&'a Expr> = match count {
                    Some(c) => Some(c.as_ref()),
                    None => None,
                };
                return (Some(element.as_ref()), count_ref);
            }
            TypeKind::Named { name, .. } => match find_alias_decl(module, name.as_str()) {
                Some(alias) => {
                    current = &alias.ty;
                }
                None => return (None, None),
            },
            _ => return (None, None),
        }
        guard += 1;
    }
    (None, None)
}

fn unwrap_parens<'a>(expr: &'a Expr) -> &'a Expr {
    let mut current = expr;
    let mut guard: usize = 0;
    while guard < 64 {
        match &current.kind {
            ExprKind::Paren { inner } => current = inner.as_ref(),
            _ => return current,
        }
        guard += 1;
    }
    current
}

/// The identifier name of an expression if it is a plain `ident` (after
/// removing parentheses).
fn plain_ident(expr: &Expr) -> Option<&str> {
    let core = unwrap_parens(expr);
    match &core.kind {
        ExprKind::Ident {
            name,
            template_args,
            ..
        } => {
            if template_args.len() == 0 {
                Some(name.as_str())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// The identifier at the root of an lvalue chain (`&a.b[i]` -> `a`).
fn root_ident(expr: &Expr) -> Option<&str> {
    let core = unwrap_parens(expr);
    match &core.kind {
        ExprKind::Ident { name, .. } => Some(name.as_str()),
        ExprKind::Unary { operand, .. } => root_ident(operand),
        ExprKind::Index { base, .. } => root_ident(base),
        ExprKind::Member { base, .. } => root_ident(base),
        _ => None,
    }
}

// ===========================================================================
// Semantic type helpers
// ===========================================================================

/// Replace WGSL abstract scalar kinds by their default concrete type.
fn concretize_scalar(scalar: ScalarType) -> ScalarType {
    match scalar {
        ScalarType::AbstractInt => ScalarType::I32,
        ScalarType::AbstractFloat => ScalarType::F32,
        other => other,
    }
}

/// Replace every abstract scalar in a semantic type by its default concrete
/// type (recursively through composites and pointers).
fn concretize_type(ty: &SemType) -> SemType {
    match ty {
        SemType::Scalar(s) => SemType::Scalar(concretize_scalar(*s)),
        SemType::Vector { size, element } => SemType::Vector {
            size: *size,
            element: concretize_scalar(*element),
        },
        SemType::Matrix {
            columns,
            rows,
            element,
        } => SemType::Matrix {
            columns: *columns,
            rows: *rows,
            element: concretize_scalar(*element),
        },
        SemType::Array { element, size } => SemType::Array {
            element: Box::new(concretize_type(element)),
            size: *size,
        },
        SemType::BindingArray { element, size } => SemType::BindingArray {
            element: Box::new(concretize_type(element)),
            size: *size,
        },
        SemType::Pointer {
            address_space,
            target,
            access,
        } => SemType::Pointer {
            address_space: *address_space,
            target: Box::new(concretize_type(target)),
            access: *access,
        },
        SemType::Atomic(s) => SemType::Atomic(concretize_scalar(*s)),
        other => other.clone(),
    }
}

/// Whether a semantic type contains an `atomic<T>` (directly, in an array or
/// in a by-value structure member).
fn sem_type_contains_atomic(ty: &SemType, structs: &[StructInfo]) -> bool {
    let mut visited: Vec<usize> = Vec::new();
    sem_type_contains_atomic_inner(ty, structs, &mut visited)
}

fn sem_type_contains_atomic_inner(
    ty: &SemType,
    structs: &[StructInfo],
    visited: &mut Vec<usize>,
) -> bool {
    match ty {
        SemType::Atomic(_) => true,
        SemType::Array { element, .. } => sem_type_contains_atomic_inner(element, structs, visited),
        SemType::Pointer { target, .. } => {
            sem_type_contains_atomic_inner(target, structs, visited)
        }
        SemType::Struct(id) => {
            let mut i: usize = 0;
            while i < visited.len() {
                if visited[i] == *id {
                    return false;
                }
                i += 1;
            }
            if *id >= structs.len() {
                return false;
            }
            visited.push(*id);
            let info = &structs[*id];
            let mut found = false;
            let mut j: usize = 0;
            while j < info.members.len() {
                if sem_type_contains_atomic_inner(&info.members[j].ty, structs, visited) {
                    found = true;
                    break;
                }
                j += 1;
            }
            visited.pop();
            found
        }
        _ => false,
    }
}

fn naga_scalar(scalar: ScalarType) -> ir::Scalar {
    match scalar {
        ScalarType::Bool => ir::Scalar::BOOL,
        ScalarType::I32 => ir::Scalar::I32,
        ScalarType::U32 => ir::Scalar::U32,
        ScalarType::F16 => ir::Scalar::F16,
        ScalarType::F32 => ir::Scalar::F32,
        ScalarType::F64 => ir::Scalar::F64,
        ScalarType::I64 => ir::Scalar::I64,
        ScalarType::U64 => ir::Scalar::U64,
        ScalarType::AbstractInt => ir::Scalar::I32,
        ScalarType::AbstractFloat => ir::Scalar::F32,
    }
}

fn vector_size(n: u8) -> Option<ir::VectorSize> {
    ir::VectorSize::from_count(n as u32)
}

/// Map a semantic address space + access mode to the IR address space.
///
/// Storage access bits: `read` -> `LOAD`; `write` -> `STORE | ATOMIC`;
/// `read_write` -> `LOAD | STORE | ATOMIC`. Atomic operations are only
/// permitted on writable storage, so every writable storage pointer/global
/// advertises `ATOMIC` (a permission superset accepted by naga-style
/// validation).
fn naga_address_space(
    space: SemAddressSpace,
    access: AccessMode,
    atomic: bool,
) -> ir::AddressSpace {
    match space {
        SemAddressSpace::Function => ir::AddressSpace::Function,
        SemAddressSpace::Private => ir::AddressSpace::Private,
        SemAddressSpace::Workgroup => ir::AddressSpace::WorkGroup,
        SemAddressSpace::Uniform => ir::AddressSpace::Uniform,
        SemAddressSpace::Storage => ir::AddressSpace::Storage {
            access: naga_storage_access(access, atomic),
        },
        SemAddressSpace::Handle => ir::AddressSpace::Handle,
    }
}

fn naga_storage_access(access: AccessMode, atomic: bool) -> ir::StorageAccess {
    match access {
        AccessMode::Read => ir::StorageAccess::LOAD,
        AccessMode::Write => {
            let mut a = ir::StorageAccess::STORE;
            if atomic {
                a = a.union(ir::StorageAccess::ATOMIC);
            }
            a
        }
        AccessMode::ReadWrite => {
            let mut a = ir::StorageAccess::READ_WRITE;
            if atomic {
                a = a.union(ir::StorageAccess::ATOMIC);
            }
            a
        }
    }
}

fn naga_stage(stage: AstStage) -> ir::ShaderStage {
    match stage {
        AstStage::Vertex => ir::ShaderStage::Vertex,
        AstStage::Fragment => ir::ShaderStage::Fragment,
        AstStage::Compute => ir::ShaderStage::Compute,
    }
}

fn scalar_to_ir_literal_from_number(number: Number, target: ScalarType) -> Option<ir::Literal> {
    match target {
        ScalarType::Bool => match number {
            Number::AbstractInt(v) => {
                if v == 0 {
                    Some(ir::Literal::Bool(false))
                } else if v == 1 {
                    Some(ir::Literal::Bool(true))
                } else {
                    None
                }
            }
            Number::I32(v) => {
                if v == 0 {
                    Some(ir::Literal::Bool(false))
                } else if v == 1 {
                    Some(ir::Literal::Bool(true))
                } else {
                    None
                }
            }
            Number::U32(v) => {
                if v == 0 {
                    Some(ir::Literal::Bool(false))
                } else if v == 1 {
                    Some(ir::Literal::Bool(true))
                } else {
                    None
                }
            }
            _ => None,
        },
        ScalarType::I32 => match number {
            Number::AbstractInt(v) => {
                if v >= i32::MIN as i64 && v <= i32::MAX as i64 {
                    Some(ir::Literal::I32(v as i32))
                } else {
                    None
                }
            }
            Number::I32(v) => Some(ir::Literal::I32(v)),
            Number::U32(v) => {
                if v <= i32::MAX as u32 {
                    Some(ir::Literal::I32(v as i32))
                } else {
                    None
                }
            }
            Number::I64(v) => {
                if v >= i32::MIN as i64 && v <= i32::MAX as i64 {
                    Some(ir::Literal::I32(v as i32))
                } else {
                    None
                }
            }
            Number::U64(v) => {
                if v <= i32::MAX as u64 {
                    Some(ir::Literal::I32(v as i32))
                } else {
                    None
                }
            }
            _ => None,
        },
        ScalarType::U32 => match number {
            Number::AbstractInt(v) => {
                if v >= 0 && v <= u32::MAX as i64 {
                    Some(ir::Literal::U32(v as u32))
                } else {
                    None
                }
            }
            Number::U32(v) => Some(ir::Literal::U32(v)),
            Number::I32(v) => {
                if v >= 0 {
                    Some(ir::Literal::U32(v as u32))
                } else {
                    None
                }
            }
            Number::I64(v) => {
                if v >= 0 && v <= u32::MAX as i64 {
                    Some(ir::Literal::U32(v as u32))
                } else {
                    None
                }
            }
            Number::U64(v) => {
                if v <= u32::MAX as u64 {
                    Some(ir::Literal::U32(v as u32))
                } else {
                    None
                }
            }
            _ => None,
        },
        ScalarType::I64 => match number {
            Number::AbstractInt(v) => Some(ir::Literal::I64(v)),
            Number::I64(v) => Some(ir::Literal::I64(v)),
            Number::I32(v) => Some(ir::Literal::I64(v as i64)),
            Number::U32(v) => Some(ir::Literal::I64(v as i64)),
            Number::U64(v) => {
                if v <= i64::MAX as u64 {
                    Some(ir::Literal::I64(v as i64))
                } else {
                    None
                }
            }
            _ => None,
        },
        ScalarType::U64 => match number {
            Number::AbstractInt(v) => {
                if v >= 0 {
                    Some(ir::Literal::U64(v as u64))
                } else {
                    None
                }
            }
            Number::U64(v) => Some(ir::Literal::U64(v)),
            Number::U32(v) => Some(ir::Literal::U64(v as u64)),
            Number::I32(v) => {
                if v >= 0 {
                    Some(ir::Literal::U64(v as u64))
                } else {
                    None
                }
            }
            Number::I64(v) => {
                if v >= 0 {
                    Some(ir::Literal::U64(v as u64))
                } else {
                    None
                }
            }
            _ => None,
        },
        ScalarType::F32 => match number {
            Number::AbstractFloat(v) => Some(ir::Literal::F32(v as f32)),
            Number::AbstractInt(v) => Some(ir::Literal::F32(v as f32)),
            Number::F32(v) => Some(ir::Literal::F32(v)),
            Number::F16(v) => Some(ir::Literal::F32(v.to_f32())),
            Number::F64(v) => Some(ir::Literal::F32(v as f32)),
            Number::I32(v) => Some(ir::Literal::F32(v as f32)),
            Number::U32(v) => Some(ir::Literal::F32(v as f32)),
            Number::I64(v) => Some(ir::Literal::F32(v as f32)),
            Number::U64(v) => Some(ir::Literal::F32(v as f32)),
        },
        ScalarType::F64 => match number {
            Number::AbstractFloat(v) => Some(ir::Literal::F64(v)),
            Number::AbstractInt(v) => Some(ir::Literal::F64(v as f64)),
            Number::F64(v) => Some(ir::Literal::F64(v)),
            Number::F32(v) => Some(ir::Literal::F64(v as f64)),
            Number::F16(v) => Some(ir::Literal::F64(v.to_f64())),
            Number::I32(v) => Some(ir::Literal::F64(v as f64)),
            Number::U32(v) => Some(ir::Literal::F64(v as f64)),
            Number::I64(v) => Some(ir::Literal::F64(v as f64)),
            Number::U64(v) => Some(ir::Literal::F64(v as f64)),
        },
        ScalarType::F16 => match number {
            Number::F16(v) => Some(ir::Literal::F16(v)),
            Number::AbstractFloat(v) => Some(ir::Literal::F16(crate::wgsl_lexer::F16::from_f64(v))),
            Number::AbstractInt(v) => {
                Some(ir::Literal::F16(crate::wgsl_lexer::F16::from_f64(v as f64)))
            }
            Number::F32(v) => Some(ir::Literal::F16(crate::wgsl_lexer::F16::from_f32(v))),
            Number::F64(v) => Some(ir::Literal::F16(crate::wgsl_lexer::F16::from_f64(v))),
            _ => None,
        },
        ScalarType::AbstractInt | ScalarType::AbstractFloat => None,
    }
}

/// Lower a numeric literal to the default concrete type without a context.
fn scalar_to_ir_literal_default(number: Number) -> (ir::Literal, ScalarType) {
    match number {
        Number::AbstractInt(v) => (ir::Literal::I32(v as i32), ScalarType::I32),
        Number::AbstractFloat(v) => (ir::Literal::F32(v as f32), ScalarType::F32),
        Number::I32(v) => (ir::Literal::I32(v), ScalarType::I32),
        Number::U32(v) => (ir::Literal::U32(v), ScalarType::U32),
        Number::I64(v) => (ir::Literal::I64(v), ScalarType::I64),
        Number::U64(v) => (ir::Literal::U64(v), ScalarType::U64),
        Number::F16(v) => (ir::Literal::F16(v), ScalarType::F16),
        Number::F32(v) => (ir::Literal::F32(v), ScalarType::F32),
        Number::F64(v) => (ir::Literal::F64(v), ScalarType::F64),
    }
}

fn sem_scalar_from_ir(scalar: ir::Scalar) -> ScalarType {
    match scalar.kind {
        ir::ScalarKind::Bool => ScalarType::Bool,
        ir::ScalarKind::Sint => {
            if scalar.width == 8 {
                ScalarType::I64
            } else if scalar.width == 2 {
                ScalarType::I32
            } else {
                ScalarType::I32
            }
        }
        ir::ScalarKind::Uint => {
            if scalar.width == 8 {
                ScalarType::U64
            } else {
                ScalarType::U32
            }
        }
        ir::ScalarKind::Float => {
            if scalar.width == 8 {
                ScalarType::F64
            } else if scalar.width == 2 {
                ScalarType::F16
            } else {
                ScalarType::F32
            }
        }
        ir::ScalarKind::AbstractInt => ScalarType::I32,
        ir::ScalarKind::AbstractFloat => ScalarType::F32,
    }
}

fn sem_type_scalar(ty: &SemType) -> Option<ScalarType> {
    match ty {
        SemType::Scalar(s) => Some(*s),
        SemType::Vector { element, .. } => Some(*element),
        SemType::Matrix { element, .. } => Some(*element),
        _ => None,
    }
}

fn sem_type_is_numeric_shape(ty: &SemType) -> bool {
    match sem_type_scalar(ty) {
        Some(s) => s.is_numeric(),
        None => false,
    }
}

fn sem_type_float_shape(ty: &SemType) -> bool {
    match sem_type_scalar(ty) {
        Some(s) => s.is_float(),
        None => false,
    }
}

fn sem_type_bool_shape(ty: &SemType) -> bool {
    match sem_type_scalar(ty) {
        Some(s) => s == ScalarType::Bool,
        None => false,
    }
}

fn sem_type_same_shape(a: &SemType, b: &SemType) -> bool {
    match (a, b) {
        (SemType::Scalar(_), SemType::Scalar(_)) => true,
        (
            SemType::Vector {
                size: s1,
                element: e1,
            },
            SemType::Vector {
                size: s2,
                element: e2,
            },
        ) => s1 == s2 && e1 == e2,
        (
            SemType::Matrix {
                columns: c1,
                rows: r1,
                element: e1,
            },
            SemType::Matrix {
                columns: c2,
                rows: r2,
                element: e2,
            },
        ) => c1 == c2 && r1 == r2 && e1 == e2,
        (SemType::Array { element: e1, size: a1 }, SemType::Array { element: e2, size: a2 }) => {
            a1 == a2 && sem_types_equal(e1, e2)
        }
        (SemType::Struct(a), SemType::Struct(b)) => a == b,
        (
            SemType::Pointer {
                address_space: s1,
                target: t1,
                access: a1,
            },
            SemType::Pointer {
                address_space: s2,
                target: t2,
                access: a2,
            },
        ) => s1 == s2 && a1 == a2 && sem_types_equal(t1, t2),
        (SemType::Texture(t1), SemType::Texture(t2)) => t1 == t2,
        (SemType::Sampler(s1), SemType::Sampler(s2)) => s1 == s2,
        (SemType::Atomic(a), SemType::Atomic(b)) => a == b,
        _ => false,
    }
}

fn sem_types_equal(a: &SemType, b: &SemType) -> bool {
    a == b
}

fn sem_type_bool_scalar() -> SemType {
    SemType::Scalar(ScalarType::Bool)
}

fn sem_type_u32_scalar() -> SemType {
    SemType::Scalar(ScalarType::U32)
}

fn sem_type_i32_scalar() -> SemType {
    SemType::Scalar(ScalarType::I32)
}

fn sem_type_f32_scalar() -> SemType {
    SemType::Scalar(ScalarType::F32)
}

fn sem_type_vec(size: u8, element: ScalarType) -> SemType {
    SemType::Vector { size, element }
}

fn sem_type_mat(columns: u8, rows: u8, element: ScalarType) -> SemType {
    SemType::Matrix {
        columns,
        rows,
        element,
    }
}

fn sem_type_array(element: SemType, size: SemArraySize) -> SemType {
    SemType::Array {
        element: Box::new(element),
        size,
    }
}

fn sem_type_pointer(space: SemAddressSpace, target: SemType, access: AccessMode) -> SemType {
    SemType::Pointer {
        address_space: space,
        target: Box::new(target),
        access,
    }
}

fn sem_type_scalar_shape(ty: &SemType) -> Option<(u8, ScalarType)> {
    ty.scalar_shape()
}

fn sem_type_component_count(ty: &SemType) -> u32 {
    match ty {
        SemType::Scalar(_) => 1,
        SemType::Vector { size, .. } => *size as u32,
        SemType::Matrix { columns, rows, .. } => *columns as u32 * *rows as u32,
        SemType::Array { size: SemArraySize::Fixed(n), .. } => *n,
        _ => 0,
    }
}

fn sem_type_vector_size(ty: &SemType) -> Option<u8> {
    match ty {
        SemType::Vector { size, .. } => Some(*size),
        _ => None,
    }
}

// ===========================================================================
// ConstEnv conversion helpers (semantic ConstValue -> wgsl_const_eval)
// ===========================================================================

fn ceval_from_sem_scalar(value: &ConstValue) -> Option<ceval::ScalarValue> {
    match value {
        ConstValue::Bool(v) => Some(ceval::ScalarValue::Bool(*v)),
        ConstValue::AbstractInt(v) => Some(ceval::ScalarValue::AbstractInt(*v)),
        ConstValue::AbstractFloat(v) => Some(ceval::ScalarValue::AbstractFloat(*v)),
        ConstValue::I32(v) => Some(ceval::ScalarValue::I32(*v)),
        ConstValue::U32(v) => Some(ceval::ScalarValue::U32(*v)),
        ConstValue::F16(v) => Some(ceval::ScalarValue::F16(crate::wgsl_lexer::F16::from_bits(*v))),
        ConstValue::F32(v) => Some(ceval::ScalarValue::F32(*v)),
        ConstValue::F64(v) => Some(ceval::ScalarValue::F64(*v)),
        ConstValue::I64(v) => Some(ceval::ScalarValue::I64(*v)),
        ConstValue::U64(v) => Some(ceval::ScalarValue::U64(*v)),
        ConstValue::Vector(_) => None,
    }
}

fn ceval_from_sem(value: &ConstValue) -> Option<ceval::ConstValue> {
    match value {
        ConstValue::Vector(items) => {
            let mut out: Vec<ceval::ScalarValue> = Vec::new();
            let mut i: usize = 0;
            while i < items.len() {
                match ceval_from_sem_scalar(&items[i]) {
                    Some(scalar) => out.push(scalar),
                    None => return None,
                }
                i += 1;
            }
            Some(ceval::ConstValue::Vector(out))
        }
        other => match ceval_from_sem_scalar(other) {
            Some(scalar) => Some(ceval::ConstValue::Scalar(scalar)),
            None => None,
        },
    }
}

fn ceval_scalar_as_i64(scalar: ceval::ScalarValue) -> Option<i64> {
    match scalar {
        ceval::ScalarValue::AbstractInt(v) => Some(v),
        ceval::ScalarValue::I32(v) => Some(v as i64),
        ceval::ScalarValue::U32(v) => Some(v as i64),
        ceval::ScalarValue::I64(v) => Some(v),
        ceval::ScalarValue::U64(v) => {
            if v <= i64::MAX as u64 {
                Some(v as i64)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn ceval_value_as_u32(value: &ceval::ConstValue) -> Option<u32> {
    match value {
        ceval::ConstValue::Scalar(scalar) => match ceval_scalar_as_i64(*scalar) {
            Some(v) => {
                if v >= 0 && v <= u32::MAX as i64 {
                    Some(v as u32)
                } else {
                    None
                }
            }
            None => None,
        },
        ceval::ConstValue::Vector(_) => None,
    }
}

fn build_base_env(semantics: &SemanticProgram) -> ceval::ConstEnv {
    let mut env = ceval::ConstEnv::new();
    let mut i: usize = 0;
    while i < semantics.constants.len() {
        let info = &semantics.constants[i];
        if let Some(value) = &info.value {
            if let Some(converted) = ceval_from_sem(value) {
                env.insert(info.name.as_str(), converted);
            }
        }
        i += 1;
    }
    i = 0;
    while i < semantics.overrides.len() {
        let info = &semantics.overrides[i];
        if let Some(value) = &info.default_value {
            if let Some(converted) = ceval_from_sem(value) {
                env.insert(info.name.as_str(), converted);
            }
        }
        i += 1;
    }
    i = 0;
    while i < semantics.aliases.len() {
        let info = &semantics.aliases[i];
        match &info.ty {
            SemType::Scalar(s) => {
                if let Some(ct) = sem_scalar_to_const_type(*s) {
                    env.insert_alias(info.name.as_str(), ceval::ConstType::Scalar(ct));
                }
            }
            SemType::Vector { size, element } => {
                if let Some(ct) = sem_scalar_to_const_type(*element) {
                    env.insert_alias(info.name.as_str(), ceval::ConstType::vector(*size, ct));
                }
            }
            _ => {}
        }
        i += 1;
    }
    env
}

fn sem_scalar_to_const_type(scalar: ScalarType) -> Option<ceval::ConstScalar> {
    match scalar {
        ScalarType::Bool => Some(ceval::ConstScalar::Bool),
        ScalarType::I32 => Some(ceval::ConstScalar::I32),
        ScalarType::U32 => Some(ceval::ConstScalar::U32),
        ScalarType::F16 => Some(ceval::ConstScalar::F16),
        ScalarType::F32 => Some(ceval::ConstScalar::F32),
        ScalarType::F64 => Some(ceval::ConstScalar::F64),
        ScalarType::I64 => Some(ceval::ConstScalar::I64),
        ScalarType::U64 => Some(ceval::ConstScalar::U64),
        ScalarType::AbstractInt => Some(ceval::ConstScalar::AbstractInt),
        ScalarType::AbstractFloat => Some(ceval::ConstScalar::AbstractFloat),
    }
}

// ===========================================================================
// Bindings and builtins
// ===========================================================================

fn builtin_from_name(name: &str, invariant: bool) -> Option<ir::BuiltIn> {
    match name {
        "primitive_index" => Some(ir::BuiltIn::PrimitiveIndex),
        "position" => Some(ir::BuiltIn::Position { invariant }),
        "vertex_index" => Some(ir::BuiltIn::VertexIndex),
        "instance_index" => Some(ir::BuiltIn::InstanceIndex),
        "front_facing" => Some(ir::BuiltIn::FrontFacing),
        "frag_depth" => Some(ir::BuiltIn::FragDepth),
        "point_coord" => Some(ir::BuiltIn::PointCoord),
        "sample_index" => Some(ir::BuiltIn::SampleIndex),
        "sample_mask" => Some(ir::BuiltIn::SampleMask),
        "clip_distances" => Some(ir::BuiltIn::ClipDistances),
        "cull_distance" => Some(ir::BuiltIn::CullDistance),
        "global_invocation_id" => Some(ir::BuiltIn::GlobalInvocationId),
        "local_invocation_id" => Some(ir::BuiltIn::LocalInvocationId),
        "local_invocation_index" => Some(ir::BuiltIn::LocalInvocationIndex),
        "workgroup_id" => Some(ir::BuiltIn::WorkGroupId),
        "num_workgroups" => Some(ir::BuiltIn::NumWorkGroups),
        "global_invocation_index" => Some(ir::BuiltIn::GlobalInvocationIndex),
        "workgroup_index" => Some(ir::BuiltIn::WorkgroupIndex),
        "subgroup_size" => Some(ir::BuiltIn::SubgroupSize),
        "subgroup_invocation_id" => Some(ir::BuiltIn::SubgroupInvocationId),
        "subgroup_id" => Some(ir::BuiltIn::SubgroupId),
        "num_subgroups" => Some(ir::BuiltIn::NumSubgroups),
        _ => None,
    }
}

fn interpolation_from_name(name: &str) -> Option<ir::Interpolation> {
    match name {
        "perspective" => Some(ir::Interpolation::Perspective),
        "linear" => Some(ir::Interpolation::Linear),
        "flat" => Some(ir::Interpolation::Flat),
        "per_vertex" => Some(ir::Interpolation::PerVertex),
        _ => None,
    }
}

fn sampling_from_name(name: &str) -> Option<ir::Sampling> {
    match name {
        "center" => Some(ir::Sampling::Center),
        "centroid" => Some(ir::Sampling::Centroid),
        "sample" => Some(ir::Sampling::Sample),
        "first" => Some(ir::Sampling::First),
        "either" => Some(ir::Sampling::Either),
        _ => None,
    }
}

fn memory_decorations_from_attributes(attributes: &[Attribute]) -> ir::MemoryDecorations {
    let mut decorations = ir::MemoryDecorations::NONE;
    if ast::find_attribute(attributes, "coherent").is_some() {
        decorations = decorations.union(ir::MemoryDecorations::COHERENT);
    }
    if ast::find_attribute(attributes, "volatile").is_some() {
        decorations = decorations.union(ir::MemoryDecorations::VOLATILE);
    }
    decorations
}

fn is_statement_only_builtin(name: &str) -> bool {
    match name {
        "workgroupBarrier" | "storageBarrier" | "textureBarrier" | "textureStore"
        | "atomicStore" => true,
        _ => false,
    }
}

fn is_atomic_builtin(name: &str) -> bool {
    match name {
        "atomicLoad" | "atomicStore" | "atomicAdd" | "atomicSub" | "atomicMax" | "atomicMin"
        | "atomicAnd" | "atomicOr" | "atomicXor" | "atomicExchange"
        | "atomicCompareExchangeWeak" => true,
        _ => false,
    }
}

fn is_derivative_builtin(name: &str) -> bool {
    match name {
        "dpdx" | "dpdy" | "fwidth" | "dpdxCoarse" | "dpdxFine" | "dpdyCoarse" | "dpdyFine"
        | "fwidthCoarse" | "fwidthFine" => true,
        _ => false,
    }
}

fn derivative_info(name: &str) -> Option<(ir::DerivativeAxis, ir::DerivativeControl)> {
    match name {
        "dpdx" => Some((ir::DerivativeAxis::X, ir::DerivativeControl::None)),
        "dpdy" => Some((ir::DerivativeAxis::Y, ir::DerivativeControl::None)),
        "fwidth" => Some((ir::DerivativeAxis::Width, ir::DerivativeControl::None)),
        "dpdxCoarse" => Some((ir::DerivativeAxis::X, ir::DerivativeControl::Coarse)),
        "dpdxFine" => Some((ir::DerivativeAxis::X, ir::DerivativeControl::Fine)),
        "dpdyCoarse" => Some((ir::DerivativeAxis::Y, ir::DerivativeControl::Coarse)),
        "dpdyFine" => Some((ir::DerivativeAxis::Y, ir::DerivativeControl::Fine)),
        "fwidthCoarse" => Some((ir::DerivativeAxis::Width, ir::DerivativeControl::Coarse)),
        "fwidthFine" => Some((ir::DerivativeAxis::Width, ir::DerivativeControl::Fine)),
        _ => None,
    }
}

fn relational_info(name: &str) -> Option<ir::RelationalFunction> {
    match name {
        "all" => Some(ir::RelationalFunction::All),
        "any" => Some(ir::RelationalFunction::Any),
        "isNan" => Some(ir::RelationalFunction::IsNan),
        "isInf" => Some(ir::RelationalFunction::IsInf),
        _ => None,
    }
}

fn is_texture_builtin(name: &str) -> bool {
    match name {
        "textureSample" | "textureSampleLevel" | "textureSampleBias" | "textureSampleGrad"
        | "textureSampleCompare" | "textureSampleCompareLevel" | "textureSampleBaseClampToEdge"
        | "textureGather" | "textureGatherCompare" | "textureLoad" | "textureStore"
        | "textureDimensions" | "textureNumLevels" | "textureNumLayers"
        | "textureNumSamples" => true,
        _ => false,
    }
}

/// Map a WGSL math/data-packing builtin name to its [`ir::MathFunction`] and
/// argument count. Returns `None` for non-math builtins and for the
/// unsupported `modf`/`frexp`.
fn math_builtin(name: &str) -> Option<(ir::MathFunction, u8)> {
    match name {
        "abs" => Some((ir::MathFunction::Abs, 1)),
        "min" => Some((ir::MathFunction::Min, 2)),
        "max" => Some((ir::MathFunction::Max, 2)),
        "clamp" => Some((ir::MathFunction::Clamp, 3)),
        "saturate" => Some((ir::MathFunction::Saturate, 1)),
        "cos" => Some((ir::MathFunction::Cos, 1)),
        "cosh" => Some((ir::MathFunction::Cosh, 1)),
        "sin" => Some((ir::MathFunction::Sin, 1)),
        "sinh" => Some((ir::MathFunction::Sinh, 1)),
        "tan" => Some((ir::MathFunction::Tan, 1)),
        "tanh" => Some((ir::MathFunction::Tanh, 1)),
        "acos" => Some((ir::MathFunction::Acos, 1)),
        "asin" => Some((ir::MathFunction::Asin, 1)),
        "atan" => Some((ir::MathFunction::Atan, 1)),
        "atan2" => Some((ir::MathFunction::Atan2, 2)),
        "asinh" => Some((ir::MathFunction::Asinh, 1)),
        "acosh" => Some((ir::MathFunction::Acosh, 1)),
        "atanh" => Some((ir::MathFunction::Atanh, 1)),
        "radians" => Some((ir::MathFunction::Radians, 1)),
        "degrees" => Some((ir::MathFunction::Degrees, 1)),
        "ceil" => Some((ir::MathFunction::Ceil, 1)),
        "floor" => Some((ir::MathFunction::Floor, 1)),
        "round" => Some((ir::MathFunction::Round, 1)),
        "fract" => Some((ir::MathFunction::Fract, 1)),
        "trunc" => Some((ir::MathFunction::Trunc, 1)),
        "ldexp" => Some((ir::MathFunction::Ldexp, 2)),
        "exp" => Some((ir::MathFunction::Exp, 1)),
        "exp2" => Some((ir::MathFunction::Exp2, 1)),
        "log" => Some((ir::MathFunction::Log, 1)),
        "log2" => Some((ir::MathFunction::Log2, 1)),
        "pow" => Some((ir::MathFunction::Pow, 2)),
        "dot" => Some((ir::MathFunction::Dot, 2)),
        "dot4I8Packed" => Some((ir::MathFunction::Dot4I8Packed, 2)),
        "dot4U8Packed" => Some((ir::MathFunction::Dot4U8Packed, 2)),
        "outer" => Some((ir::MathFunction::Outer, 2)),
        "cross" => Some((ir::MathFunction::Cross, 2)),
        "distance" => Some((ir::MathFunction::Distance, 2)),
        "length" => Some((ir::MathFunction::Length, 1)),
        "normalize" => Some((ir::MathFunction::Normalize, 1)),
        "faceForward" => Some((ir::MathFunction::FaceForward, 3)),
        "reflect" => Some((ir::MathFunction::Reflect, 2)),
        "refract" => Some((ir::MathFunction::Refract, 3)),
        "sign" => Some((ir::MathFunction::Sign, 1)),
        "fma" => Some((ir::MathFunction::Fma, 3)),
        "mix" => Some((ir::MathFunction::Mix, 3)),
        "step" => Some((ir::MathFunction::Step, 2)),
        "smoothstep" => Some((ir::MathFunction::SmoothStep, 3)),
        "sqrt" => Some((ir::MathFunction::Sqrt, 1)),
        "inverseSqrt" => Some((ir::MathFunction::InverseSqrt, 1)),
        "inverse" => Some((ir::MathFunction::Inverse, 1)),
        "transpose" => Some((ir::MathFunction::Transpose, 1)),
        "determinant" => Some((ir::MathFunction::Determinant, 1)),
        "quantizeToF16" => Some((ir::MathFunction::QuantizeToF16, 1)),
        "countTrailingZeros" => Some((ir::MathFunction::CountTrailingZeros, 1)),
        "countLeadingZeros" => Some((ir::MathFunction::CountLeadingZeros, 1)),
        "countOneBits" => Some((ir::MathFunction::CountOneBits, 1)),
        "reverseBits" => Some((ir::MathFunction::ReverseBits, 1)),
        "extractBits" => Some((ir::MathFunction::ExtractBits, 3)),
        "insertBits" => Some((ir::MathFunction::InsertBits, 4)),
        "firstTrailingBit" => Some((ir::MathFunction::FirstTrailingBit, 1)),
        "firstLeadingBit" => Some((ir::MathFunction::FirstLeadingBit, 1)),
        "pack4x8snorm" => Some((ir::MathFunction::Pack4x8snorm, 1)),
        "pack4x8unorm" => Some((ir::MathFunction::Pack4x8unorm, 1)),
        "pack2x16snorm" => Some((ir::MathFunction::Pack2x16snorm, 1)),
        "pack2x16unorm" => Some((ir::MathFunction::Pack2x16unorm, 1)),
        "pack2x16float" => Some((ir::MathFunction::Pack2x16float, 1)),
        "pack4xI8" => Some((ir::MathFunction::Pack4xI8, 1)),
        "pack4xU8" => Some((ir::MathFunction::Pack4xU8, 1)),
        "pack4xI8Clamp" => Some((ir::MathFunction::Pack4xI8Clamp, 1)),
        "pack4xU8Clamp" => Some((ir::MathFunction::Pack4xU8Clamp, 1)),
        "unpack4x8snorm" => Some((ir::MathFunction::Unpack4x8snorm, 1)),
        "unpack4x8unorm" => Some((ir::MathFunction::Unpack4x8unorm, 1)),
        "unpack2x16snorm" => Some((ir::MathFunction::Unpack2x16snorm, 1)),
        "unpack2x16unorm" => Some((ir::MathFunction::Unpack2x16unorm, 1)),
        "unpack2x16float" => Some((ir::MathFunction::Unpack2x16float, 1)),
        "unpack4xI8" => Some((ir::MathFunction::Unpack4xI8, 1)),
        "unpack4xU8" => Some((ir::MathFunction::Unpack4xU8, 1)),
        _ => None,
    }
}

fn storage_format_texel_scalar(format: ir::StorageFormat) -> ScalarType {
    let name = format.wgsl_name();
    let bytes = name.as_bytes();
    let n = bytes.len();
    if n >= 4 {
        let suffix = &name[n - 4..];
        if suffix == "uint" {
            return ScalarType::U32;
        }
        if suffix == "sint" {
            return ScalarType::I32;
        }
    }
    ScalarType::F32
}

fn storage_format_texel_type(format: ir::StorageFormat) -> SemType {
    SemType::Vector {
        size: 4,
        element: storage_format_texel_scalar(format),
    }
}

fn image_dim_from_name(name: &str) -> Option<ir::ImageDimension> {
    let cube = str_contains(name, "cube");
    if cube {
        return Some(ir::ImageDimension::Cube);
    }
    if str_contains(name, "1d") {
        return Some(ir::ImageDimension::D1);
    }
    if str_contains(name, "3d") {
        return Some(ir::ImageDimension::D3);
    }
    if str_contains(name, "2d") {
        return Some(ir::ImageDimension::D2);
    }
    None
}

fn str_contains(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.len() == 0 {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    let mut i: usize = 0;
    while i + n.len() <= h.len() {
        let mut ok = true;
        let mut j: usize = 0;
        while j < n.len() {
            if h[i + j] != n[j] {
                ok = false;
                break;
            }
            j += 1;
        }
        if ok {
            return true;
        }
        i += 1;
    }
    false
}

fn suffix_matches(text: &str, suffix: &str) -> bool {
    let t = text.as_bytes();
    let s = suffix.as_bytes();
    if s.len() > t.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < s.len() {
        if t[t.len() - s.len() + i] != s[i] {
            return false;
        }
        i += 1;
    }
    true
}

// ===========================================================================
// Lowerer state
// ===========================================================================

/// The lowering driver: owns the caches/maps and appends to the output module.
struct Lowerer<'a> {
    ast_module: &'a AstModule,
    sem: &'a SemanticProgram,

    /// Struct type handle by semantic struct index (pre-allocated).
    struct_handles: Vec<ir::TypeHandle>,
    struct_state: Vec<u8>,
    /// Structural type cache: `(concrete semantic type, IR type handle)`.
    type_cache: Vec<(SemType, ir::TypeHandle)>,

    override_handles: Vec<ir::OverrideHandle>,
    override_state: Vec<u8>,
    override_value_exprs: Vec<Option<ir::ExpressionHandle>>,

    global_handles: Vec<ir::GlobalVariableHandle>,
    const_handles: Vec<ir::ConstantHandle>,
    /// Concrete IR type of each constant (indexed like `sem.constants`).
    const_types: Vec<SemType>,
    const_state: Vec<u8>,

    /// Helper function handles by semantic function index (`None` for entry
    /// points).
    function_handles: Vec<Option<ir::FunctionHandle>>,

    /// `(name, semantic index)` maps for linear lookup.
    struct_indexes: Vec<(String, usize)>,
    const_indexes: Vec<(String, usize)>,
    override_indexes: Vec<(String, usize)>,
    global_indexes: Vec<(String, usize)>,
    function_indexes: Vec<(String, usize)>,

    /// Constant environment built from the semantic constant/override values.
    base_env: ceval::ConstEnv,
}

impl<'a> Lowerer<'a> {
    fn new(ast_module: &'a AstModule, semantics: &'a SemanticProgram) -> Lowerer<'a> {
        let mut struct_handles: Vec<ir::TypeHandle> = Vec::new();
        let mut struct_state: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < semantics.structs.len() {
            struct_handles.push(ir::TypeHandle::new(0));
            struct_state.push(0);
            i += 1;
        }
        let mut override_state: Vec<u8> = Vec::new();
        let mut override_value_exprs: Vec<Option<ir::ExpressionHandle>> = Vec::new();
        i = 0;
        while i < semantics.overrides.len() {
            override_state.push(0);
            override_value_exprs.push(None);
            i += 1;
        }
        let mut const_state: Vec<u8> = Vec::new();
        let mut const_types: Vec<SemType> = Vec::new();
        i = 0;
        while i < semantics.constants.len() {
            const_state.push(0);
            const_types.push(sem::Type::Void);
            i += 1;
        }
        let mut function_handles: Vec<Option<ir::FunctionHandle>> = Vec::new();
        i = 0;
        while i < semantics.functions.len() {
            function_handles.push(None);
            i += 1;
        }
        let mut struct_indexes: Vec<(String, usize)> = Vec::new();
        i = 0;
        while i < semantics.structs.len() {
            struct_indexes.push((semantics.structs[i].name.clone(), i));
            i += 1;
        }
        let mut const_indexes: Vec<(String, usize)> = Vec::new();
        i = 0;
        while i < semantics.constants.len() {
            const_indexes.push((semantics.constants[i].name.clone(), i));
            i += 1;
        }
        let mut override_indexes: Vec<(String, usize)> = Vec::new();
        i = 0;
        while i < semantics.overrides.len() {
            override_indexes.push((semantics.overrides[i].name.clone(), i));
            i += 1;
        }
        let mut global_indexes: Vec<(String, usize)> = Vec::new();
        i = 0;
        while i < semantics.globals.len() {
            global_indexes.push((semantics.globals[i].name.clone(), i));
            i += 1;
        }
        let mut function_indexes: Vec<(String, usize)> = Vec::new();
        i = 0;
        while i < semantics.functions.len() {
            function_indexes.push((semantics.functions[i].name.clone(), i));
            i += 1;
        }
        let base_env = build_base_env(semantics);
        Lowerer {
            ast_module,
            sem: semantics,
            struct_handles,
            struct_state,
            type_cache: Vec::new(),
            override_handles: Vec::new(),
            override_state,
            override_value_exprs,
            global_handles: Vec::new(),
            const_handles: Vec::new(),
            const_types,
            const_state,
            function_handles,
            struct_indexes,
            const_indexes,
            override_indexes,
            global_indexes,
            function_indexes,
            base_env,
        }
    }

    // ------------------------------------------------------------------
    // Name index lookups
    // ------------------------------------------------------------------

    fn lookup_struct_index(&self, name: &str) -> Option<usize> {
        let mut i: usize = 0;
        while i < self.struct_indexes.len() {
            if self.struct_indexes[i].0.as_str() == name {
                return Some(self.struct_indexes[i].1);
            }
            i += 1;
        }
        None
    }

    fn lookup_const_index(&self, name: &str) -> Option<usize> {
        let mut i: usize = 0;
        while i < self.const_indexes.len() {
            if self.const_indexes[i].0.as_str() == name {
                return Some(self.const_indexes[i].1);
            }
            i += 1;
        }
        None
    }

    fn lookup_override_index(&self, name: &str) -> Option<usize> {
        let mut i: usize = 0;
        while i < self.override_indexes.len() {
            if self.override_indexes[i].0.as_str() == name {
                return Some(self.override_indexes[i].1);
            }
            i += 1;
        }
        None
    }

    fn lookup_global_index(&self, name: &str) -> Option<usize> {
        let mut i: usize = 0;
        while i < self.global_indexes.len() {
            if self.global_indexes[i].0.as_str() == name {
                return Some(self.global_indexes[i].1);
            }
            i += 1;
        }
        None
    }

    fn lookup_function_index(&self, name: &str) -> Option<usize> {
        let mut i: usize = 0;
        while i < self.function_indexes.len() {
            if self.function_indexes[i].0.as_str() == name {
                return Some(self.function_indexes[i].1);
            }
            i += 1;
        }
        None
    }

    // ------------------------------------------------------------------
    // Type lowering
    // ------------------------------------------------------------------

    fn lookup_type_cache(&self, ty: &SemType) -> Option<ir::TypeHandle> {
        let mut i: usize = 0;
        while i < self.type_cache.len() {
            if self.type_cache[i].0 == *ty {
                return Some(self.type_cache[i].1);
            }
            i += 1;
        }
        None
    }

    fn insert_type_cache(&mut self, ty: SemType, handle: ir::TypeHandle) {
        self.type_cache.push((ty, handle));
    }

    fn add_type_cached(
        &mut self,
        module: &mut ir::Module,
        ty: SemType,
        inner: ir::TypeInner,
    ) -> ir::TypeHandle {
        match self.lookup_type_cache(&ty) {
            Some(handle) => handle,
            None => {
                let handle = module.add_type(ir::Type::new(inner));
                self.insert_type_cache(ty, handle);
                handle
            }
        }
    }

    /// The stride (in bytes) of an array type, from the semantic layout.
    fn array_stride(&self, ty: &SemType, span: Span) -> Result<u32, LowerError> {
        match self.sem.layout_of(ty) {
            Some(layout) => match layout.stride {
                Some(stride) => {
                    if stride > 0 {
                        Ok(stride)
                    } else {
                        Err(error(
                            LowerErrorKind::UnsupportedType,
                            "array type has a zero stride and cannot be lowered",
                            span,
                        ))
                    }
                }
                None => Err(error(
                    LowerErrorKind::UnsupportedType,
                    "array type has no computable element stride",
                    span,
                )),
            },
            None => Err(error(
                LowerErrorKind::UnsupportedType,
                "array type has no semantic memory layout",
                span,
            )),
        }
    }

    fn unique_unresolved_override(&self, span: Span) -> Result<usize, LowerError> {
        let mut found: Option<usize> = None;
        let mut count: usize = 0;
        let mut i: usize = 0;
        while i < self.sem.overrides.len() {
            if self.sem.overrides[i].default_value.is_none() {
                count += 1;
                if found.is_none() {
                    found = Some(i);
                }
            }
            i += 1;
        }
        if count == 1 {
            match found {
                Some(index) => Ok(index),
                None => Err(error(
                    LowerErrorKind::UnsupportedType,
                    "override-sized array has no resolvable override",
                    span,
                )),
            }
        } else {
            Err(error(
                LowerErrorKind::UnsupportedType,
                "override-sized array needs its declaration (AST array length) to identify the override",
                span,
            ))
        }
    }

    fn override_index_for_expr(&self, expr: &Expr, span: Span) -> Result<usize, LowerError> {
        let core = unwrap_parens(expr);
        let name = match &core.kind {
            ExprKind::Ident {
                name,
                template_args,
                ..
            } => {
                if template_args.len() == 0 {
                    Some(name.as_str())
                } else {
                    None
                }
            }
            _ => None,
        };
        match name {
            Some(text) => match self.lookup_override_index(text) {
                Some(index) => Ok(index),
                None => Err(error(
                    LowerErrorKind::UnsupportedExpression,
                    "override-sized array length does not name an override",
                    span,
                )),
            },
            None => Err(error(
                LowerErrorKind::UnsupportedExpression,
                "override-sized array length must be a single override identifier (complex override expressions are not supported)",
                span,
            )),
        }
    }

    /// Lower a semantic type to an IR type handle (cached, structs reused).
    fn lower_sem_type(
        &mut self,
        module: &mut ir::Module,
        ty: &SemType,
    ) -> Result<ir::TypeHandle, LowerError> {
        let concrete = concretize_type(ty);
        if let Some(handle) = self.lookup_type_cache(&concrete) {
            return Ok(handle);
        }
        match &concrete {
            SemType::Scalar(scalar) => {
                let inner = ir::TypeInner::Scalar(naga_scalar(*scalar));
                Ok(self.add_type_cached(module, concrete, inner))
            }
            SemType::Vector { size, element } => {
                let vector_size = match vector_size(*size) {
                    Some(v) => v,
                    None => {
                        return Err(error(
                            LowerErrorKind::UnsupportedType,
                            "vector size must be 2, 3 or 4",
                            Span::default(),
                        ))
                    }
                };
                let inner = ir::TypeInner::Vector {
                    size: vector_size,
                    scalar: naga_scalar(*element),
                };
                Ok(self.add_type_cached(module, concrete, inner))
            }
            SemType::Matrix {
                columns,
                rows,
                element,
            } => {
                let columns_size = match vector_size(*columns) {
                    Some(v) => v,
                    None => {
                        return Err(error(
                            LowerErrorKind::UnsupportedType,
                            "matrix column count must be 2, 3 or 4",
                            Span::default(),
                        ))
                    }
                };
                let rows_size = match vector_size(*rows) {
                    Some(v) => v,
                    None => {
                        return Err(error(
                            LowerErrorKind::UnsupportedType,
                            "matrix row count must be 2, 3 or 4",
                            Span::default(),
                        ))
                    }
                };
                let inner = ir::TypeInner::Matrix {
                    columns: columns_size,
                    rows: rows_size,
                    scalar: naga_scalar(*element),
                };
                Ok(self.add_type_cached(module, concrete, inner))
            }
            SemType::Atomic(scalar) => {
                let inner = ir::TypeInner::Atomic(naga_scalar(*scalar));
                Ok(self.add_type_cached(module, concrete, inner))
            }
            SemType::Pointer {
                address_space,
                target,
                access,
            } => {
                let base = self.lower_sem_type(module, target)?;
                // Every writable storage pointer advertises ATOMIC: atomic
                // operations are permitted on read_write storage, and
                // naga-style validation requires the permission bit when an
                // atomic statement targets the pointer. Storage images use
                // their own access bits (see `image_type_inner`) and never
                // set ATOMIC here.
                let writable_storage = *address_space == SemAddressSpace::Storage
                    && *access == AccessMode::ReadWrite;
                let atomic =
                    sem_type_contains_atomic(target, &self.sem.structs) || writable_storage;
                let space = naga_address_space(*address_space, *access, atomic);
                let inner = ir::TypeInner::Pointer { base, space };
                Ok(self.add_type_cached(module, concrete, inner))
            }
            SemType::Array { .. } => self.lower_type_with_ast(module, None, &concrete),
            SemType::Struct(index) => self.lower_struct(module, *index),
            SemType::Texture(texture) => {
                let image = self.image_type_inner(texture)?;
                Ok(self.add_type_cached(module, concrete, image))
            }
            SemType::Sampler(sampler) => {
                let inner = ir::TypeInner::Sampler {
                    comparison: *sampler == sem::SamplerType::Comparison,
                };
                Ok(self.add_type_cached(module, concrete, inner))
            }
            SemType::BindingArray { element, size } => {
                let base = self.lower_sem_type(module, element)?;
                let array_size = match size {
                    SemArraySize::Fixed(n) => ir::ArraySize::Constant(*n),
                    SemArraySize::Runtime => {
                        return Err(error(
                            LowerErrorKind::UnsupportedType,
                            "runtime-sized binding arrays are not supported",
                            Span::default(),
                        ))
                    }
                    SemArraySize::Override => {
                        let index = self.unique_unresolved_override(Span::default())?;
                        ir::ArraySize::Pending(self.override_handles[index])
                    }
                };
                let inner = ir::TypeInner::BindingArray {
                    base,
                    size: array_size,
                };
                Ok(self.add_type_cached(module, concrete, inner))
            }
            SemType::Void => Err(error(
                LowerErrorKind::UnsupportedType,
                "the void type cannot be lowered to an IR type",
                Span::default(),
            )),
            SemType::Error => Err(error(
                LowerErrorKind::UnsupportedType,
                "cannot lower an error-recovery type",
                Span::default(),
            )),
        }
    }

    fn image_type_inner(
        &mut self,
        texture: &sem::TextureType,
    ) -> Result<ir::TypeInner, LowerError> {
        let dim = if texture.kind == sem::TextureKind::External {
            ir::ImageDimension::D2
        } else {
            match image_dim_from_name(texture.name.as_str()) {
                Some(d) => d,
                None => {
                    return Err(error(
                        LowerErrorKind::UnsupportedType,
                        "unsupported texture type name",
                        Span::default(),
                    ))
                }
            }
        };
        let arrayed = texture.is_array();
        let class = match texture.kind {
            sem::TextureKind::Sampled => {
                let kind = match texture.texel {
                    Some(s) => scalar_kind_for_image(s),
                    None => ir::ScalarKind::Float,
                };
                ir::ImageClass::Sampled { kind, multi: false }
            }
            sem::TextureKind::Multisampled => {
                let kind = match texture.texel {
                    Some(s) => scalar_kind_for_image(s),
                    None => ir::ScalarKind::Float,
                };
                ir::ImageClass::Sampled { kind, multi: true }
            }
            sem::TextureKind::Depth => ir::ImageClass::Depth { multi: false },
            sem::TextureKind::DepthMultisampled => ir::ImageClass::Depth { multi: true },
            sem::TextureKind::External => ir::ImageClass::External,
            sem::TextureKind::Storage => {
                let format_name = match &texture.format {
                    Some(f) => f.as_str(),
                    None => {
                        return Err(error(
                            LowerErrorKind::UnsupportedType,
                            "storage texture has no format",
                            Span::default(),
                        ))
                    }
                };
                let format = match ir::StorageFormat::from_wgsl_name(format_name) {
                    Some(f) => f,
                    None => {
                        return Err(error(
                            LowerErrorKind::UnsupportedType,
                            "unknown storage texture format",
                            Span::default(),
                        ))
                    }
                };
                let access_mode = texture.access.unwrap_or(AccessMode::Read);
                let access = naga_storage_access(access_mode, false);
                ir::ImageClass::Storage { format, access }
            }
        };
        Ok(ir::TypeInner::Image {
            dim,
            arrayed,
            class,
        })
    }

    /// Lower `ast_ty` with the resolved semantic type `ty`. The AST type is
    /// needed for override-sized array lengths (which have no semantic handle
    /// of their own); structs and other types ignore it.
    fn lower_type_with_ast(
        &mut self,
        module: &mut ir::Module,
        ast_ty: Option<&AstType>,
        ty: &SemType,
    ) -> Result<ir::TypeHandle, LowerError> {
        let concrete = concretize_type(ty);
        if let Some(handle) = self.lookup_type_cache(&concrete) {
            return Ok(handle);
        }
        match &concrete {
            SemType::Struct(index) => self.lower_struct(module, *index),
            SemType::Array { element, size } => {
                let mut elem_ast: Option<&AstType> = None;
                let mut count_expr: Option<&Expr> = None;
                if let Some(ast_type) = ast_ty {
                    let parts = array_ast_parts(self.ast_module, ast_type);
                    elem_ast = parts.0;
                    count_expr = parts.1;
                }
                let base = self.lower_type_with_ast(module, elem_ast, element)?;
                let array_size = match size {
                    SemArraySize::Fixed(n) => ir::ArraySize::Constant(*n),
                    SemArraySize::Runtime => ir::ArraySize::Dynamic,
                    SemArraySize::Override => {
                        let index = match count_expr {
                            Some(expr) => self.override_index_for_expr(expr, expr.span)?,
                            None => self.unique_unresolved_override(Span::default())?,
                        };
                        ir::ArraySize::Pending(self.override_handles[index])
                    }
                };
                let stride = self.array_stride(&concrete, Span::default())?;
                let inner = ir::TypeInner::Array {
                    base,
                    size: array_size,
                    stride,
                };
                Ok(self.add_type_cached(module, concrete, inner))
            }
            _ => self.lower_sem_type(module, &concrete),
        }
    }

    /// Lower (and fill) the named structure type for semantic struct `index`.
    fn lower_struct(
        &mut self,
        module: &mut ir::Module,
        index: usize,
    ) -> Result<ir::TypeHandle, LowerError> {
        if index >= self.sem.structs.len() {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "semantic struct index out of range",
                Span::default(),
            ));
        }
        let handle = self.struct_handles[index];
        if self.struct_state[index] == 2 {
            return Ok(handle);
        }
        if self.struct_state[index] == 1 {
            // A by-value cycle; semantics rejects these, so just return the
            // placeholder handle to avoid infinite recursion.
            return Ok(handle);
        }
        self.struct_state[index] = 1;
        let ast_module = self.ast_module;
        let sem = self.sem;
        let info = &sem.structs[index];
        let decl = match find_struct_decl(ast_module, info.name.as_str()) {
            Some(d) => d,
            None => {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "semantic struct has no matching AST declaration",
                    info.span,
                ))
            }
        };
        if decl.members.len() != info.members.len() {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "struct declaration and semantic struct disagree on member count",
                info.span,
            ));
        }
        let mut members: Vec<ir::StructMember> = Vec::new();
        let mut i: usize = 0;
        while i < info.members.len() {
            let member_info = &info.members[i];
            let member_decl = &decl.members[i];
            let member_ty = self.lower_type_with_ast(module, Some(&member_decl.ty), &member_info.ty)?;
            let offset = match member_info.offset {
                Some(v) => v,
                None => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "struct member has no computed offset",
                        member_info.span,
                    ))
                }
            };
            let align = match member_info.align {
                Some(v) => v,
                None => match self.sem.layout_of(&member_info.ty) {
                    Some(layout) => layout.align,
                    None => 1,
                },
            };
            let size = match member_info.size {
                Some(v) => v,
                // A runtime-sized array as the last member has no static
                // size; its representation is unsized (naga's `size` is 0).
                None => 0,
            };
            let binding =
                self.binding_from_attributes(&member_decl.attributes, &member_info.ty, member_decl.span)?;
            members.push(ir::StructMember {
                name: Some(copy_text(member_info.name.as_str())),
                ty: member_ty,
                binding,
                offset,
                align,
                size,
            });
            i += 1;
        }
        let struct_size = match &info.layout {
            Some(layout) => match layout.size {
                Some(size) => size,
                None => {
                    // Structure ending in a runtime-sized array: the total
                    // size is the offset of that (unsized) last member.
                    match members.last() {
                        Some(last) => last.offset,
                        None => 0,
                    }
                }
            },
            None => {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "struct has no computed semantic layout",
                    info.span,
                ))
            }
        };
        let named = ir::Type::named(
            info.name.as_str(),
            ir::TypeInner::Struct {
                members,
                size: struct_size,
            },
        );
        module.types.set(handle.index(), named);
        self.struct_state[index] = 2;
        self.insert_type_cache(SemType::Struct(index), handle);
        Ok(handle)
    }

    // ------------------------------------------------------------------
    // Bindings from AST attributes
    // ------------------------------------------------------------------

    fn eval_const_u32(&self, expr: &Expr) -> Result<u32, LowerError> {
        match ceval::evaluate_expr(expr, &self.base_env) {
            Ok(value) => match ceval_value_as_u32(&value) {
                Some(v) => Ok(v),
                None => Err(error(
                    LowerErrorKind::InvalidModule,
                    "attribute argument is not a non-negative integer constant",
                    expr.span,
                )),
            },
            Err(_) => {
                // Fall back to a bare integer literal (covers attribute
                // arguments the constant evaluator does not handle).
                let core = unwrap_parens(expr);
                match &core.kind {
                    ExprKind::Literal(AstLiteral::Number(number)) => {
                        match scalar_to_ir_literal_from_number(*number, ScalarType::U32) {
                            Some(ir::Literal::U32(v)) => Ok(v),
                            _ => Err(error(
                                LowerErrorKind::InvalidModule,
                                "attribute argument is not a non-negative integer constant",
                                expr.span,
                            )),
                        }
                    }
                    _ => Err(error(
                        LowerErrorKind::InvalidModule,
                        "cannot evaluate attribute argument as a constant integer",
                        expr.span,
                    )),
                }
            }
        }
    }

    fn binding_from_attributes(
        &self,
        attributes: &[Attribute],
        ty: &SemType,
        span: Span,
    ) -> Result<Option<ir::Binding>, LowerError> {
        if let Some(attr) = ast::find_attribute(attributes, "builtin") {
            let arg = match attr.arg(0) {
                Some(expr) => expr,
                None => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "@builtin requires an argument",
                        attr.span,
                    ))
                }
            };
            let name = match plain_ident(arg) {
                Some(name) => name,
                None => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "@builtin argument must be a builtin name",
                        attr.span,
                    ))
                }
            };
            let invariant = ast::find_attribute(attributes, "invariant").is_some();
            let builtin = match builtin_from_name(name, invariant) {
                Some(b) => b,
                None => {
                    return Err(error_text(
                        LowerErrorKind::UnsupportedConstruct,
                        message_with_name("unsupported builtin `", name, "`"),
                        attr.span,
                    ))
                }
            };
            return Ok(Some(ir::Binding::BuiltIn(builtin)));
        }
        if let Some(attr) = ast::find_attribute(attributes, "location") {
            let arg = match attr.arg(0) {
                Some(expr) => expr,
                None => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "@location requires an argument",
                        attr.span,
                    ))
                }
            };
            let location = self.eval_const_u32(arg)?;
            let mut interpolation: Option<ir::Interpolation> = None;
            let mut sampling: Option<ir::Sampling> = None;
            if let Some(interp_attr) = ast::find_attribute(attributes, "interpolate") {
                if interp_attr.args.len() > 2 {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "@interpolate accepts at most two arguments",
                        interp_attr.span,
                    ));
                }
                if interp_attr.args.len() >= 1 {
                    let name = match plain_ident(&interp_attr.args[0]) {
                        Some(name) => name,
                        None => {
                            return Err(error(
                                LowerErrorKind::InvalidModule,
                                "@interpolate's first argument must be an interpolation name",
                                interp_attr.span,
                            ))
                        }
                    };
                    interpolation = match interpolation_from_name(name) {
                        Some(v) => Some(v),
                        None => {
                            return Err(error_text(
                                LowerErrorKind::UnsupportedConstruct,
                                message_with_name("unsupported interpolation `", name, "`"),
                                interp_attr.span,
                            ))
                        }
                    };
                }
                if interp_attr.args.len() >= 2 {
                    let name = match plain_ident(&interp_attr.args[1]) {
                        Some(name) => name,
                        None => {
                            return Err(error(
                                LowerErrorKind::InvalidModule,
                                "@interpolate's second argument must be a sampling name",
                                interp_attr.span,
                            ))
                        }
                    };
                    sampling = match sampling_from_name(name) {
                        Some(v) => Some(v),
                        None => {
                            return Err(error_text(
                                LowerErrorKind::UnsupportedConstruct,
                                message_with_name("unsupported sampling `", name, "`"),
                                interp_attr.span,
                            ))
                        }
                    };
                }
            }
            if interpolation.is_none() {
                match sem_type_scalar(ty) {
                    Some(scalar) => {
                        if scalar.is_float() {
                            interpolation = Some(ir::Interpolation::Perspective);
                        } else {
                            interpolation = Some(ir::Interpolation::Flat);
                        }
                    }
                    None => {}
                }
            }
            let mut blend_src: Option<u32> = None;
            if let Some(blend_attr) = ast::find_attribute(attributes, "blend_src") {
                match blend_attr.arg(0) {
                    Some(expr) => blend_src = Some(self.eval_const_u32(expr)?),
                    None => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "@blend_src requires an argument",
                            blend_attr.span,
                        ))
                    }
                }
            }
            let _ = span;
            return Ok(Some(ir::Binding::Location {
                location,
                interpolation,
                sampling,
                blend_src,
            }));
        }
        Ok(None)
    }
}

// ===========================================================================
// Constant / override dependency ordering and declaration pre-allocation
// ===========================================================================

impl<'a> Lowerer<'a> {
    fn prepare_structs(&mut self, module: &mut ir::Module) -> Result<(), LowerError> {
        let mut i: usize = 0;
        while i < self.sem.structs.len() {
            let handle = module.add_type(ir::Type::named(
                self.sem.structs[i].name.as_str(),
                ir::TypeInner::Struct {
                    members: Vec::new(),
                    size: 0,
                },
            ));
            self.struct_handles[i] = handle;
            i += 1;
        }
        i = 0;
        while i < self.sem.structs.len() {
            self.lower_struct(module, i)?;
            i += 1;
        }
        Ok(())
    }

    fn prepare_overrides(&mut self, module: &mut ir::Module) -> Result<(), LowerError> {
        let mut i: usize = 0;
        while i < self.sem.overrides.len() {
            let ty_handle = {
                let info = &self.sem.overrides[i];
                self.lower_sem_type(module, &info.ty)?
            };
            let name = self.sem.overrides[i].name.clone();
            let mut over = ir::Override::new(Some(name.as_str()), ty_handle, None);
            if let Some(decl) = find_override_decl(self.ast_module, name.as_str()) {
                if let Some(attr) = ast::find_attribute(&decl.attributes, "id") {
                    let arg = match attr.arg(0) {
                        Some(expr) => expr,
                        None => {
                            return Err(error(
                                LowerErrorKind::InvalidModule,
                                "@id requires an argument",
                                attr.span,
                            ))
                        }
                    };
                    let id_value = self.eval_const_u32(arg)?;
                    if id_value > u16::MAX as u32 {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "@id value does not fit in u16",
                            attr.span,
                        ));
                    }
                    over = over.with_id(id_value as u16);
                }
            }
            let handle = module.add_override(over);
            self.override_handles.push(handle);
            self.override_value_exprs[i] = None;
            i += 1;
        }
        Ok(())
    }

    fn global_space(&self, index: usize) -> ir::AddressSpace {
        let info = &self.sem.globals[index];
        let atomic = sem_type_contains_atomic(&info.ty, &self.sem.structs)
            || info.address_space == SemAddressSpace::Storage;
        naga_address_space(info.address_space, info.access_mode, atomic)
    }

    fn prepare_globals(&mut self, module: &mut ir::Module) -> Result<(), LowerError> {
        let mut i: usize = 0;
        while i < self.sem.globals.len() {
            let info = &self.sem.globals[i];
            let name = info.name.clone();
            let decl = match find_var_decl(self.ast_module, name.as_str()) {
                Some(d) => d,
                None => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "semantic global has no matching AST declaration",
                        info.span,
                    ))
                }
            };
            let ty_handle = self.lower_type_with_ast(module, decl.ty.as_ref(), &info.ty)?;
            let space = self.global_space(i);
            let mut variable = ir::GlobalVariable::new(Some(name.as_str()), space, ty_handle);
            let mut group: Option<u32> = None;
            let mut binding: Option<u32> = None;
            if let Some(attr) = ast::find_attribute(&decl.attributes, "group") {
                match attr.arg(0) {
                    Some(expr) => group = Some(self.eval_const_u32(expr)?),
                    None => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "@group requires an argument",
                            attr.span,
                        ))
                    }
                }
            }
            if let Some(attr) = ast::find_attribute(&decl.attributes, "binding") {
                match attr.arg(0) {
                    Some(expr) => binding = Some(self.eval_const_u32(expr)?),
                    None => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "@binding requires an argument",
                            attr.span,
                        ))
                    }
                }
            }
            let mut has_binding = false;
            match (group, binding) {
                (Some(g), Some(b)) => {
                    variable = variable.with_binding(g, b);
                    has_binding = true;
                }
                (None, None) => {}
                _ => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "resource variable needs both @group and @binding",
                        decl.span,
                    ))
                }
            }
            let needs_binding = info.address_space == SemAddressSpace::Uniform
                || info.address_space == SemAddressSpace::Storage
                || info.address_space == SemAddressSpace::Handle;
            if needs_binding && !has_binding {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "resource variable is missing @group/@binding",
                    decl.span,
                ));
            }
            variable.memory_decorations = memory_decorations_from_attributes(&decl.attributes);
            let handle = module.add_global_variable(variable);
            self.global_handles.push(handle);
            i += 1;
        }
        Ok(())
    }

    fn prepare_constants(&mut self, module: &mut ir::Module) -> Result<(), LowerError> {
        let mut i: usize = 0;
        while i < self.sem.constants.len() {
            let name = self.sem.constants[i].name.clone();
            let concrete = concretize_type(&self.sem.constants[i].ty);
            let ty_handle = self.lower_sem_type(module, &concrete)?;
            let constant = ir::Constant::new(Some(name.as_str()), ty_handle, ir::ExpressionHandle(0));
            let handle = module.add_constant(constant);
            self.const_handles.push(handle);
            self.const_types[i] = concrete;
            i += 1;
        }
        Ok(())
    }
}

// ===========================================================================
// Function-local evaluation context
// ===========================================================================

#[derive(Clone)]
struct Scope {
    bindings: Vec<LocalBinding>,
}

/// One function-local name binding.
#[derive(Clone)]
struct LocalBinding {
    name: String,
    ty: SemType,
    kind: LocalKind,
    /// Whether the bound expression still has an abstract numeric type
    /// origin (only possible for local `const`).
    abstract_origin: bool,
}

#[derive(Clone)]
enum LocalKind {
    Var {
        local: ir::LocalVariableHandle,
        space: SemAddressSpace,
        access: AccessMode,
    },
    Let {
        handle: ir::ExpressionHandle,
    },
    Param {
        index: u32,
    },
    Const {
        handle: ir::ExpressionHandle,
    },
}

/// Per-function state threaded through statement/expression lowering.
struct FnState {
    scopes: Vec<Scope>,
    result_ty: Option<SemType>,
    /// Statements generated by side-effecting expressions at the current
    /// evaluation point, flushed before the enclosing statement.
    pending: Vec<ir::Statement>,
    /// Constant environment for local array lengths (module constants plus
    /// local consts seen so far).
    const_env: ceval::ConstEnv,
    /// IR diagnostic names already used by `NamedExpression`s in this
    /// function. The flat IR named-expression list must have unique names
    /// and unique handles even though source scopes may shadow one another.
    named_names: Vec<String>,
}

impl FnState {
    fn lookup(&self, name: &str) -> Option<LocalBinding> {
        let mut si = self.scopes.len();
        while si > 0 {
            si -= 1;
            let scope = &self.scopes[si];
            let mut i = scope.bindings.len();
            while i > 0 {
                i -= 1;
                if scope.bindings[i].name.as_str() == name {
                    return Some(scope.bindings[i].clone());
                }
            }
        }
        None
    }

    fn contains_named_name(&self, name: &str) -> bool {
        let mut i: usize = 0;
        while i < self.named_names.len() {
            if self.named_names[i].as_str() == name {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Pick a unique diagnostic name for a `let` binding: the first occurrence
    /// keeps the source spelling, later shadowing declarations get `_2`, `_3`,
    /// ... appended until the name is unused in this function.
    fn unique_named_name(&mut self, name: &str) -> String {
        if !self.contains_named_name(name) {
            let mut owned = String::new();
            owned.push_str(name);
            self.named_names.push(owned.clone());
            return owned;
        }
        let mut suffix: u32 = 2;
        loop {
            let mut candidate = String::new();
            candidate.push_str(name);
            candidate.push('_');
            append_u32(&mut candidate, suffix);
            if !self.contains_named_name(candidate.as_str()) {
                self.named_names.push(candidate.clone());
                return candidate;
            }
            suffix += 1;
        }
    }
}

/// The destination of expression/type construction: a module (global
/// expressions) or a module + function under construction.
struct ExprCtx<'m> {
    module: &'m mut ir::Module,
    function: Option<&'m mut ir::Function>,
    state: Option<&'m mut FnState>,
}

impl<'m> ExprCtx<'m> {
    fn global(module: &'m mut ir::Module) -> ExprCtx<'m> {
        ExprCtx {
            module,
            function: None,
            state: None,
        }
    }

    fn function(
        module: &'m mut ir::Module,
        function: &'m mut ir::Function,
        state: &'m mut FnState,
    ) -> ExprCtx<'m> {
        ExprCtx {
            module,
            function: Some(function),
            state: Some(state),
        }
    }

    fn is_global(&self) -> bool {
        match self.function {
            Some(_) => false,
            None => true,
        }
    }

    fn add_expr(&mut self, expr: ir::Expression) -> ir::ExpressionHandle {
        match &mut self.function {
            Some(function) => function.add_expression(expr),
            None => self.module.add_global_expression(expr),
        }
    }

    fn function_mut(&mut self) -> Result<&mut ir::Function, LowerError> {
        match &mut self.function {
            Some(function) => Ok(&mut **function),
            None => Err(error(
                LowerErrorKind::UnsupportedExpression,
                "function-only construct inside a constant expression",
                Span::default(),
            )),
        }
    }

    fn push_scope(&mut self) -> Result<(), LowerError> {
        match &mut self.state {
            Some(state) => {
                state.scopes.push(Scope {
                    bindings: Vec::new(),
                });
                Ok(())
            }
            None => Ok(()),
        }
    }

    fn pop_scope(&mut self) -> Result<(), LowerError> {
        match &mut self.state {
            Some(state) => {
                if state.scopes.len() > 0 {
                    let _ = state.scopes.pop();
                }
                Ok(())
            }
            None => Ok(()),
        }
    }

    fn bind(&mut self, binding: LocalBinding) -> Result<(), LowerError> {
        match &mut self.state {
            Some(state) => {
                let n = state.scopes.len();
                if n == 0 {
                    return Err(error(
                        LowerErrorKind::Internal,
                        "no active scope for local binding",
                        Span::default(),
                    ));
                }
                state.scopes[n - 1].bindings.push(binding);
                Ok(())
            }
            None => Ok(()),
        }
    }

    fn lookup(&self, name: &str) -> Option<LocalBinding> {
        match &self.state {
            Some(state) => state.lookup(name),
            None => None,
        }
    }

    fn add_named(
        &mut self,
        handle: ir::ExpressionHandle,
        name: &str,
    ) -> Result<(), LowerError> {
        // A named expression may be named at most once; a source `let` that
        // merely aliases an already-named expression (after the identity
        // copy in `lower_local_let`, only non-numeric composites/pointers
        // can get here) stays unnamed: `NamedExpression`s are debug-only.
        let already_named = match &self.function {
            Some(function) => function.expression_name(handle).is_some(),
            None => false,
        };
        if already_named {
            return Ok(());
        }
        // Scope-aware diagnostics: shadowed `let` declarations get unique
        // names (`x`, `x_2`, ...) because the IR named-expression list is
        // flat and validation requires unique names.
        let unique_name = match &mut self.state {
            Some(state) => state.unique_named_name(name),
            None => copy_text(name),
        };
        match &mut self.function {
            Some(function) => {
                function.add_named_expression(handle, unique_name.as_str());
                Ok(())
            }
            None => Err(error(
                LowerErrorKind::UnsupportedExpression,
                "let/var binding inside a constant expression",
                Span::default(),
            )),
        }
    }

    fn expression_is_named(&self, handle: ir::ExpressionHandle) -> bool {
        match &self.function {
            Some(function) => function.expression_name(handle).is_some(),
            None => false,
        }
    }

    fn push_pending(
        &mut self,
        statement: ir::Statement,
        span: Span,
    ) -> Result<(), LowerError> {
        match &mut self.state {
            Some(state) => {
                state.pending.push(statement);
                Ok(())
            }
            None => Err(error(
                LowerErrorKind::UnsupportedExpression,
                "side-effecting expression is not allowed in a constant expression",
                span,
            )),
        }
    }

    fn flush_pending(&mut self, out: &mut Vec<ir::Statement>) {
        match &mut self.state {
            Some(state) => {
                let mut i: usize = 0;
                while i < state.pending.len() {
                    out.push(state.pending[i].clone());
                    i += 1;
                }
                state.pending.clear();
            }
            None => {}
        }
    }

    fn take_pending(&mut self) -> Vec<ir::Statement> {
        let mut out: Vec<ir::Statement> = Vec::new();
        match &mut self.state {
            Some(state) => {
                let mut i: usize = 0;
                while i < state.pending.len() {
                    out.push(state.pending[i].clone());
                    i += 1;
                }
                state.pending.clear();
            }
            None => {}
        }
        out
    }

    fn set_pending(&mut self, pending: Vec<ir::Statement>) {
        match &mut self.state {
            Some(state) => {
                state.pending = pending;
            }
            None => {}
        }
    }

    fn const_env_clone(&self, fallback: &ceval::ConstEnv) -> ceval::ConstEnv {
        match &self.state {
            Some(state) => state.const_env.clone(),
            None => fallback.clone(),
        }
    }

    fn result_ty(&self) -> Option<SemType> {
        match &self.state {
            Some(state) => state.result_ty.clone(),
            None => None,
        }
    }
}

/// A lowered expression value.
#[derive(Clone)]
struct ExprVal {
    handle: ir::ExpressionHandle,
    ty: SemType,
    /// If present, `handle` is a *pointer* to a place of type `ty` in this
    /// space/access; a value use must emit `Load`.
    place: Option<Place>,
    /// Whether the concrete IR type came from an abstract numeric origin
    /// (so implicit conversion to a concrete expected type is allowed).
    abstract_origin: bool,
}

#[derive(Clone, Copy)]
struct Place {
    space: SemAddressSpace,
    access: AccessMode,
}

impl ExprVal {
    fn value(handle: ir::ExpressionHandle, ty: SemType) -> ExprVal {
        ExprVal {
            handle,
            ty,
            place: None,
            abstract_origin: false,
        }
    }

    fn abstract_value(handle: ir::ExpressionHandle, ty: SemType) -> ExprVal {
        ExprVal {
            handle,
            ty,
            place: None,
            abstract_origin: true,
        }
    }

    fn place_value(handle: ir::ExpressionHandle, ty: SemType, place: Place) -> ExprVal {
        ExprVal {
            handle,
            ty,
            place: Some(place),
            abstract_origin: false,
        }
    }
}

// ===========================================================================
// Lowerer: global-expression dependencies, functions, entry points
// ===========================================================================

impl<'a> Lowerer<'a> {
    fn run(&mut self, module: &mut ir::Module) -> Result<(), LowerError> {
        self.copy_module_directives(module);
        self.prepare_structs(module)?;
        self.prepare_overrides(module)?;
        self.prepare_globals(module)?;
        self.prepare_constants(module)?;
        self.lower_global_initializers(module)?;
        self.prepare_functions(module)?;
        self.lower_function_bodies(module)?;
        self.lower_entry_points(module)?;
        Ok(())
    }

    /// Copy the AST module directives into the IR module, preserving source
    /// order and the extension/rule spelling.
    fn copy_module_directives(&self, module: &mut ir::Module) {
        module.directives.clear();
        let count = self.ast_module.directives.len();
        let mut i: usize = 0;
        while i < count {
            let directive = &self.ast_module.directives[i];
            let kind = match directive.kind {
                ast::ModuleDirectiveKind::Enable => ir::ModuleDirectiveKind::Enable,
                ast::ModuleDirectiveKind::Requires => ir::ModuleDirectiveKind::Requires,
                ast::ModuleDirectiveKind::Diagnostic => ir::ModuleDirectiveKind::Diagnostic,
            };
            let severity = match directive.severity {
                Some(value) => Some(match value {
                    ast::DiagnosticSeverity::Error => ir::DiagnosticSeverity::Error,
                    ast::DiagnosticSeverity::Warning => ir::DiagnosticSeverity::Warning,
                    ast::DiagnosticSeverity::Info => ir::DiagnosticSeverity::Info,
                    ast::DiagnosticSeverity::Off => ir::DiagnosticSeverity::Off,
                }),
                None => None,
            };
            let mut name = String::new();
            name.push_str(directive.name.as_str());
            module.directives.push(ir::ModuleDirective {
                kind,
                name,
                severity,
            });
            i += 1;
        }
    }

    fn lower_global_value(
        &mut self,
        module: &mut ir::Module,
        expr: &Expr,
        expected: Option<&SemType>,
    ) -> Result<ExprVal, LowerError> {
        let mut ctx = ExprCtx::global(module);
        self.lower_value(&mut ctx, expr, expected)
    }

    fn ensure_assignable_global(
        &mut self,
        module: &mut ir::Module,
        val: ExprVal,
        expected: &SemType,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let mut ctx = ExprCtx::global(module);
        self.ensure_assignable(&mut ctx, val, expected, span)
    }

    fn ensure_override_init(
        &mut self,
        module: &mut ir::Module,
        index: usize,
    ) -> Result<(), LowerError> {
        if index >= self.sem.overrides.len() {
            return Err(error(
                LowerErrorKind::Internal,
                "override index out of range",
                Span::default(),
            ));
        }
        if self.override_state[index] == 2 {
            return Ok(());
        }
        if self.override_state[index] == 1 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "cyclic override initializer",
                self.sem.overrides[index].span,
            ));
        }
        self.override_state[index] = 1;
        let name = self.sem.overrides[index].name.clone();
        let decl = match find_override_decl(self.ast_module, name.as_str()) {
            Some(d) => d,
            None => {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "semantic override has no matching AST declaration",
                    self.sem.overrides[index].span,
                ))
            }
        };
        let expected = concretize_type(&self.sem.overrides[index].ty);
        if let Some(init) = &decl.init {
            let value = self.lower_global_value(module, init, Some(&expected))?;
            let value = self.ensure_assignable_global(module, value, &expected, init.span)?;
            let handle = self.override_handles[index];
            if let Some(over) = module.overrides.get_mut(handle.index()) {
                over.init = Some(value.handle);
            }
        }
        self.override_state[index] = 2;
        Ok(())
    }

    fn ensure_const_init(
        &mut self,
        module: &mut ir::Module,
        index: usize,
    ) -> Result<(), LowerError> {
        if index >= self.sem.constants.len() {
            return Err(error(
                LowerErrorKind::Internal,
                "constant index out of range",
                Span::default(),
            ));
        }
        if self.const_state[index] == 2 {
            return Ok(());
        }
        if self.const_state[index] == 1 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "cyclic constant initializer",
                self.sem.constants[index].span,
            ));
        }
        self.const_state[index] = 1;
        let name = self.sem.constants[index].name.clone();
        let decl = match find_const_decl(self.ast_module, name.as_str()) {
            Some(d) => d,
            None => {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "semantic constant has no matching AST declaration",
                    self.sem.constants[index].span,
                ))
            }
        };
        let expected = self.const_types[index].clone();
        let value = self.lower_global_value(module, &decl.init, Some(&expected))?;
        let value = self.ensure_assignable_global(module, value, &expected, decl.init.span)?;
        let handle = self.const_handles[index];
        if let Some(constant) = module.constants.get_mut(handle.index()) {
            constant.init = value.handle;
        }
        self.const_state[index] = 2;
        Ok(())
    }

    fn override_value_expr(
        &mut self,
        module: &mut ir::Module,
        index: usize,
    ) -> Result<ir::ExpressionHandle, LowerError> {
        self.ensure_override_init(module, index)?;
        match self.override_value_exprs[index] {
            Some(handle) => Ok(handle),
            None => {
                let override_handle = self.override_handles[index];
                let handle =
                    module.add_global_expression(ir::Expression::Override(override_handle));
                self.override_value_exprs[index] = Some(handle);
                Ok(handle)
            }
        }
    }

    fn const_value_expr(
        &mut self,
        module: &mut ir::Module,
        index: usize,
    ) -> Result<ir::ExpressionHandle, LowerError> {
        self.ensure_const_init(module, index)?;
        let constant_handle = self.const_handles[index];
        Ok(module.add_global_expression(ir::Expression::Constant(constant_handle)))
    }

    fn lower_global_initializers(&mut self, module: &mut ir::Module) -> Result<(), LowerError> {
        let mut i: usize = 0;
        while i < self.sem.overrides.len() {
            if self.sem.overrides[i].has_initializer {
                self.ensure_override_init(module, i)?;
            }
            i += 1;
        }
        i = 0;
        while i < self.sem.constants.len() {
            self.ensure_const_init(module, i)?;
            i += 1;
        }
        i = 0;
        while i < self.sem.globals.len() {
            if self.sem.globals[i].has_initializer {
                let name = self.sem.globals[i].name.clone();
                let decl = match find_var_decl(self.ast_module, name.as_str()) {
                    Some(d) => d,
                    None => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "semantic global has no matching AST declaration",
                            self.sem.globals[i].span,
                        ))
                    }
                };
                let init = match &decl.init {
                    Some(e) => e,
                    None => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "global initializer flag disagrees with the AST",
                            self.sem.globals[i].span,
                        ))
                    }
                };
                let expected = concretize_type(&self.sem.globals[i].ty);
                let value = self.lower_global_value(module, init, Some(&expected))?;
                let value = self.ensure_assignable_global(module, value, &expected, init.span)?;
                let handle = self.global_handles[i];
                if let Some(variable) = module.global_variables.get_mut(handle.index()) {
                    variable.init = Some(value.handle);
                }
            }
            i += 1;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Function signatures and entry points
    // ------------------------------------------------------------------

    fn function_signature(
        &mut self,
        module: &mut ir::Module,
        decl: &FunctionDecl,
        info: &FunctionInfo,
        is_entry: bool,
    ) -> Result<ir::Function, LowerError> {
        let mut function = ir::Function::new(Some(info.name.as_str()));
        if decl.params.len() != info.params.len() {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "function declaration and semantic function disagree on parameter count",
                info.span,
            ));
        }
        let mut i: usize = 0;
        while i < info.params.len() {
            let param_info = &info.params[i];
            let param_decl = &decl.params[i];
            let ty_handle =
                self.lower_type_with_ast(module, Some(&param_decl.ty), &param_info.ty)?;
            let mut argument = ir::FunctionArgument::new(Some(param_info.name.as_str()), ty_handle);
            if is_entry {
                match self.binding_from_attributes(
                    &param_decl.attributes,
                    &param_info.ty,
                    param_decl.span,
                )? {
                    Some(binding) => {
                        argument = argument.with_binding(binding);
                    }
                    None => {}
                }
            }
            function.add_argument(argument);
            i += 1;
        }
        match &info.result {
            Some(result_ty) => {
                let result_decl = match &decl.result {
                    Some(r) => r,
                    None => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "semantic function has a result but the AST does not",
                            info.span,
                        ))
                    }
                };
                let ty_handle =
                    self.lower_type_with_ast(module, Some(&result_decl.ty), result_ty)?;
                let mut result = ir::FunctionResult::new(ty_handle);
                if is_entry {
                    let is_struct = match result_ty {
                        SemType::Struct(_) => true,
                        _ => false,
                    };
                    if !is_struct {
                        match self.binding_from_attributes(
                            &result_decl.attributes,
                            result_ty,
                            result_decl.span,
                        )? {
                            Some(binding) => {
                                result = result.with_binding(binding);
                            }
                            None => {}
                        }
                    }
                }
                function.set_result(result);
            }
            None => {}
        }
        Ok(function)
    }

    fn prepare_functions(&mut self, module: &mut ir::Module) -> Result<(), LowerError> {
        let mut i: usize = 0;
        while i < self.sem.functions.len() {
            if self.sem.functions[i].stage.is_some() {
                i += 1;
                continue;
            }
            let name = self.sem.functions[i].name.clone();
            let decl = match find_function_decl(self.ast_module, name.as_str()) {
                Some(d) => d,
                None => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "semantic function has no matching AST declaration",
                        self.sem.functions[i].span,
                    ))
                }
            };
            let info = self.sem.functions[i].clone();
            let signature = self.function_signature(module, decl, &info, false)?;
            let handle = module.add_function(signature);
            self.function_handles[i] = Some(handle);
            i += 1;
        }
        Ok(())
    }

    fn lower_function_body(
        &mut self,
        module: &mut ir::Module,
        mut function: ir::Function,
        decl: &FunctionDecl,
        info: &FunctionInfo,
        _sem_index: usize,
        has_result: bool,
    ) -> Result<ir::Function, LowerError> {
        let result_ty = match &info.result {
            Some(ty) => Some(concretize_type(ty)),
            None => None,
        };
        let _ = has_result;
        let mut bindings: Vec<LocalBinding> = Vec::new();
        let mut i: usize = 0;
        while i < info.params.len() {
            bindings.push(LocalBinding {
                name: info.params[i].name.clone(),
                ty: info.params[i].ty.clone(),
                kind: LocalKind::Param { index: i as u32 },
                abstract_origin: false,
            });
            i += 1;
        }
        let mut initial_scopes: Vec<Scope> = Vec::new();
        initial_scopes.push(Scope { bindings });
        let mut state = FnState {
            scopes: initial_scopes,
            result_ty,
            pending: Vec::new(),
            const_env: self.base_env.clone(),
            named_names: Vec::new(),
        };
        let mut body_statements: Vec<ir::Statement> = Vec::new();
        {
            let mut ctx = ExprCtx::function(module, &mut function, &mut state);
            self.lower_block_into(&mut ctx, &decl.body, &mut body_statements)?;
            ctx.flush_pending(&mut body_statements);
        }
        function.body = ir::Block::from_vec(body_statements);
        Ok(function)
    }

    fn lower_function_bodies(&mut self, module: &mut ir::Module) -> Result<(), LowerError> {
        let mut i: usize = 0;
        while i < self.sem.functions.len() {
            if self.sem.functions[i].stage.is_some() {
                i += 1;
                continue;
            }
            let handle = match self.function_handles[i] {
                Some(h) => h,
                None => {
                    i += 1;
                    continue;
                }
            };
            let signature = match module.functions.get(handle.index()) {
                Some(f) => f.clone(),
                None => {
                    return Err(error(
                        LowerErrorKind::Internal,
                        "helper function handle is out of range",
                        self.sem.functions[i].span,
                    ))
                }
            };
            let name = self.sem.functions[i].name.clone();
            let decl = match find_function_decl(self.ast_module, name.as_str()) {
                Some(d) => d,
                None => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "semantic function has no matching AST declaration",
                        self.sem.functions[i].span,
                    ))
                }
            };
            let info = self.sem.functions[i].clone();
            let has_result = info.result.is_some();
            let lowered = self.lower_function_body(
                module,
                signature,
                decl,
                &info,
                i,
                has_result,
            )?;
            module.functions.set(handle.index(), lowered);
            i += 1;
        }
        Ok(())
    }

    fn compute_workgroup_size(
        &mut self,
        module: &mut ir::Module,
        decl: &FunctionDecl,
        info: &FunctionInfo,
    ) -> Result<([u32; 3], Option<[Option<ir::ExpressionHandle>; 3]>), LowerError> {
        if let Some(size) = info.workgroup_size {
            return Ok((size, None));
        }
        let attr = match ast::find_attribute(&decl.attributes, "workgroup_size") {
            Some(a) => a,
            None => {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "compute entry point has no @workgroup_size and no resolved size",
                    info.span,
                ))
            }
        };
        let mut dims: [u32; 3] = [1, 1, 1];
        let mut overrides: [Option<ir::ExpressionHandle>; 3] = [None, None, None];
        let mut any_override = false;
        let u32_type = sem_type_u32_scalar();
        let mut i: usize = 0;
        while i < 3 {
            if i < attr.args.len() {
                let expr = &attr.args[i];
                match self.eval_const_u32(expr) {
                    Ok(value) => {
                        dims[i] = value;
                    }
                    Err(_) => {
                        let value = self.lower_global_value(module, expr, Some(&u32_type))?;
                        let value =
                            self.ensure_assignable_global(module, value, &u32_type, expr.span)?;
                        overrides[i] = Some(value.handle);
                        any_override = true;
                        dims[i] = 1;
                    }
                }
            }
            i += 1;
        }
        if any_override {
            Ok((dims, Some(overrides)))
        } else {
            Ok((dims, None))
        }
    }

    fn lower_entry_points(&mut self, module: &mut ir::Module) -> Result<(), LowerError> {
        let mut ep_index: usize = 0;
        while ep_index < self.sem.entry_points.len() {
            let ep_info: EntryPointInfo = self.sem.entry_points[ep_index].clone();
            let fn_index = ep_info.function_index;
            if fn_index >= self.sem.functions.len() {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "entry point function index is out of range",
                    ep_info.span,
                ));
            }
            let info = self.sem.functions[fn_index].clone();
            let name = info.name.clone();
            let decl = match find_function_decl(self.ast_module, name.as_str()) {
                Some(d) => d,
                None => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "entry point has no matching AST declaration",
                        info.span,
                    ))
                }
            };
            let signature = self.function_signature(module, decl, &info, true)?;
            let has_result = info.result.is_some();
            let lowered =
                self.lower_function_body(module, signature, decl, &info, fn_index, has_result)?;
            let stage = naga_stage(ep_info.stage);
            let mut entry = ir::EntryPoint::new(ep_info.name.as_str(), stage, [0, 0, 0], lowered);
            if stage == ir::ShaderStage::Compute {
                let computed = self.compute_workgroup_size(module, decl, &info)?;
                entry.workgroup_size = computed.0;
                match computed.1 {
                    Some(overrides) => {
                        entry = entry.with_workgroup_size_overrides(overrides);
                    }
                    None => {}
                }
            }
            module.add_entry_point(entry);
            ep_index += 1;
        }
        Ok(())
    }
}

/// Lower a semantically valid WGSL module to the Naga-style IR.
///
/// The AST is used for source-level facts the semantic program does not
/// retain (bindings, attributes, local declaration types and array-length
/// expressions); resolved module types, layouts and names come from
/// `semantics`. See the module documentation for the supported subset and
/// deviations.
pub fn lower_module(
    module: &AstModule,
    semantics: &SemanticProgram,
) -> Result<ir::Module, LowerError> {
    let mut lowerer = Lowerer::new(module, semantics);
    let mut out = ir::Module::new();
    lowerer.run(&mut out)?;
    Ok(out)
}

// ===========================================================================
// Switch case selector constants
// ===========================================================================

/// A switch case selector constant before conversion to the switch's common
/// concrete integer type.
enum SwitchCaseConstant {
    Default,
    AbstractInt(i64),
    I32(i32),
    U32(u32),
}

fn eval_switch_case_constant(
    env: &ceval::ConstEnv,
    expr: &Expr,
) -> Result<SwitchCaseConstant, LowerError> {
    match ceval::evaluate_expr(expr, env) {
        Ok(ceval::ConstValue::Scalar(scalar)) => match scalar {
            ceval::ScalarValue::AbstractInt(value) => {
                Ok(SwitchCaseConstant::AbstractInt(value))
            }
            ceval::ScalarValue::I32(value) => Ok(SwitchCaseConstant::I32(value)),
            ceval::ScalarValue::U32(value) => Ok(SwitchCaseConstant::U32(value)),
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "switch case selector must evaluate to an integer scalar",
                expr.span,
            )),
        },
        Ok(_) => Err(error(
            LowerErrorKind::TypeMismatch,
            "switch case selector must evaluate to an integer scalar",
            expr.span,
        )),
        Err(_) => Err(error(
            LowerErrorKind::InvalidModule,
            "switch case selector could not be evaluated as a constant integer",
            expr.span,
        )),
    }
}

fn switch_value_from_constant(
    constant: &SwitchCaseConstant,
    target: ScalarType,
    span: Span,
) -> Result<ir::SwitchValue, LowerError> {
    match constant {
        SwitchCaseConstant::Default => Ok(ir::SwitchValue::Default),
        SwitchCaseConstant::AbstractInt(value) => match target {
            ScalarType::I32 => {
                if *value < i32::MIN as i64 || *value > i32::MAX as i64 {
                    Err(error(
                        LowerErrorKind::InvalidModule,
                        "switch case selector value is out of range for i32",
                        span,
                    ))
                } else {
                    Ok(ir::SwitchValue::I32(*value as i32))
                }
            }
            ScalarType::U32 => {
                if *value < 0 || *value > u32::MAX as i64 {
                    Err(error(
                        LowerErrorKind::InvalidModule,
                        "switch case selector value is out of range for u32",
                        span,
                    ))
                } else {
                    Ok(ir::SwitchValue::U32(*value as u32))
                }
            }
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "switch selector must have an i32 or u32 type",
                span,
            )),
        },
        SwitchCaseConstant::I32(value) => match target {
            ScalarType::I32 => Ok(ir::SwitchValue::I32(*value)),
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "an i32 switch case does not match a u32 selector",
                span,
            )),
        },
        SwitchCaseConstant::U32(value) => match target {
            ScalarType::U32 => Ok(ir::SwitchValue::U32(*value)),
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "a u32 switch case does not match an i32 selector",
                span,
            )),
        },
    }
}

// ===========================================================================
// Statement lowering
// ===========================================================================

impl<'a> Lowerer<'a> {
    fn lower_block_into(
        &mut self,
        ctx: &mut ExprCtx,
        block: &AstBlock,
        out: &mut Vec<ir::Statement>,
    ) -> Result<(), LowerError> {
        ctx.push_scope()?;
        let mut i: usize = 0;
        while i < block.statements.len() {
            self.lower_stmt(ctx, &block.statements[i], out)?;
            i += 1;
        }
        ctx.pop_scope()?;
        Ok(())
    }

    fn lower_stmt(
        &mut self,
        ctx: &mut ExprCtx,
        stmt: &AstStatement,
        out: &mut Vec<ir::Statement>,
    ) -> Result<(), LowerError> {
        let span = stmt.span;
        match &stmt.kind {
            StatementKind::Empty => {}
            StatementKind::Block(block) => {
                let mut inner: Vec<ir::Statement> = Vec::new();
                self.lower_block_into(ctx, block, &mut inner)?;
                ctx.flush_pending(&mut inner);
                ctx.flush_pending(out);
                out.push(ir::Statement::Block(ir::Block::from_vec(inner)));
            }
            StatementKind::Var(decl) => {
                self.lower_local_var(ctx, decl, out)?;
            }
            StatementKind::Let(decl) => {
                self.lower_local_let(ctx, decl)?;
            }
            StatementKind::Const(decl) => {
                self.lower_local_const(ctx, decl)?;
            }
            StatementKind::Return(value) => {
                match value {
                    Some(expr) => {
                        let expected = ctx.result_ty();
                        let value = self.lower_value(ctx, expr, expected.as_ref())?;
                        let value = match &expected {
                            Some(ty) => {
                                self.ensure_assignable(ctx, value, ty, expr.span)?
                            }
                            None => value,
                        };
                        ctx.flush_pending(out);
                        out.push(ir::Statement::Return {
                            value: Some(value.handle),
                        });
                    }
                    None => {
                        ctx.flush_pending(out);
                        out.push(ir::Statement::Return { value: None });
                    }
                }
            }
            StatementKind::If {
                condition,
                then_block,
                else_block,
            } => {
                let bool_ty = sem_type_bool_scalar();
                let cond_span = condition.span;
                let condition = self.lower_value(ctx, condition, Some(&bool_ty))?;
                let condition =
                    self.ensure_assignable(ctx, condition, &bool_ty, cond_span)?;
                ctx.flush_pending(out);
                let mut accept: Vec<ir::Statement> = Vec::new();
                self.lower_block_into(ctx, then_block, &mut accept)?;
                ctx.flush_pending(&mut accept);
                let mut reject: Vec<ir::Statement> = Vec::new();
                if let Some(block) = else_block {
                    self.lower_block_into(ctx, block, &mut reject)?;
                    ctx.flush_pending(&mut reject);
                }
                out.push(ir::Statement::If {
                    condition: condition.handle,
                    accept: ir::Block::from_vec(accept),
                    reject: ir::Block::from_vec(reject),
                });
            }
            StatementKind::While { condition, body } => {
                self.lower_while_stmt(ctx, condition, body, out, span)?;
            }
            StatementKind::For {
                init,
                condition,
                update,
                body,
            } => {
                self.lower_for_stmt(
                    ctx,
                    init.as_deref(),
                    condition.as_ref(),
                    update.as_deref(),
                    body,
                    out,
                    span,
                )?;
            }
            StatementKind::Loop { body, continuing } => {
                self.lower_loop_stmt(ctx, body, continuing.as_ref(), out, span)?;
            }
            StatementKind::Switch {
                selector,
                cases,
            } => {
                self.lower_switch_stmt(ctx, selector, cases, out, span)?;
            }
            StatementKind::Break => {
                ctx.flush_pending(out);
                out.push(ir::Statement::Break);
            }
            StatementKind::Continue => {
                ctx.flush_pending(out);
                out.push(ir::Statement::Continue);
            }
            StatementKind::Discard => {
                ctx.flush_pending(out);
                out.push(ir::Statement::Kill);
            }
            StatementKind::ConstAssert(_) => {}
            StatementKind::Phony(expr) => {
                let _ = self.lower_value(ctx, expr, None)?;
                ctx.flush_pending(out);
            }
            StatementKind::Assign { target, op, value } => {
                self.lower_assign(ctx, target, *op, value, out, span)?;
            }
            StatementKind::Increment(target) => {
                self.lower_inc_dec(ctx, target, true, out, span)?;
            }
            StatementKind::Decrement(target) => {
                self.lower_inc_dec(ctx, target, false, out, span)?;
            }
            StatementKind::Expr(expr) => {
                self.lower_expr_stmt(ctx, expr, out)?;
            }
        }
        ctx.flush_pending(out);
        Ok(())
    }

    fn lower_switch_stmt(
        &mut self,
        ctx: &mut ExprCtx,
        selector: &Expr,
        cases: &[AstSwitchCase],
        out: &mut Vec<ir::Statement>,
        _span: Span,
    ) -> Result<(), LowerError> {
        let env = ctx.const_env_clone(&self.base_env);

        // Evaluate every case selector as a constant and look for a concrete
        // integer scalar type among them. The common type of the selector and
        // all case selectors is settled together (abstract-int expressions
        // are concretized to it; all-abstract switches become i32), matching
        // the semantic checker.
        let mut constants: Vec<Vec<SwitchCaseConstant>> = Vec::new();
        let mut concrete: Option<ScalarType> = None;
        let mut i: usize = 0;
        while i < cases.len() {
            let mut row: Vec<SwitchCaseConstant> = Vec::new();
            let mut j: usize = 0;
            while j < cases[i].selectors.len() {
                match &cases[i].selectors[j] {
                    SwitchSelector::Default(_) => {
                        row.push(SwitchCaseConstant::Default);
                    }
                    SwitchSelector::Expr(expr) => {
                        let constant = eval_switch_case_constant(&env, expr)?;
                        match &constant {
                            SwitchCaseConstant::I32(_) => match concrete {
                                Some(existing) => {
                                    if existing != ScalarType::I32 {
                                        return Err(error(
                                            LowerErrorKind::TypeMismatch,
                                            "switch case selector types conflict between i32 and u32",
                                            expr.span,
                                        ));
                                    }
                                }
                                None => concrete = Some(ScalarType::I32),
                            },
                            SwitchCaseConstant::U32(_) => match concrete {
                                Some(existing) => {
                                    if existing != ScalarType::U32 {
                                        return Err(error(
                                            LowerErrorKind::TypeMismatch,
                                            "switch case selector types conflict between i32 and u32",
                                            expr.span,
                                        ));
                                    }
                                }
                                None => concrete = Some(ScalarType::U32),
                            },
                            _ => {}
                        }
                        row.push(constant);
                    }
                }
                j += 1;
            }
            constants.push(row);
            i += 1;
        }

        // When the case selectors already pin a concrete type, pass it as
        // the expected type so an abstract selector expression is lowered
        // directly at that type.
        let expected: Option<SemType> = match concrete {
            Some(scalar) => Some(SemType::Scalar(scalar)),
            None => None,
        };
        let mut value = self.lower_value(ctx, selector, expected.as_ref())?;
        let selector_scalar = match &value.ty {
            SemType::Scalar(ScalarType::I32) => ScalarType::I32,
            SemType::Scalar(ScalarType::U32) => ScalarType::U32,
            SemType::Scalar(ScalarType::AbstractInt) => {
                let scalar = match concrete {
                    Some(existing) => existing,
                    None => ScalarType::I32,
                };
                let target_ty = SemType::Scalar(scalar);
                value = self.ensure_assignable(ctx, value, &target_ty, selector.span)?;
                scalar
            }
            _ => {
                let mut message = String::new();
                append_str(&mut message, "switch selector must be an integer scalar, found ");
                append_str(&mut message, self.sem.type_name(&value.ty).as_str());
                return Err(error_text(
                    LowerErrorKind::TypeMismatch,
                    message,
                    selector.span,
                ));
            }
        };
        let target = match concrete {
            Some(scalar) => {
                if scalar != selector_scalar {
                    return Err(error(
                        LowerErrorKind::TypeMismatch,
                        "switch selector type does not match its case selector types",
                        selector.span,
                    ));
                }
                scalar
            }
            None => selector_scalar,
        };
        ctx.flush_pending(out);

        // A WGSL clause may carry several selectors (and `default` among
        // them); naga's `SwitchCase` has one value per case, so each selector
        // gets a case entry with its own lowered copy of the clause body.
        let mut lowered_cases: Vec<ir::SwitchCase> = Vec::new();
        i = 0;
        while i < cases.len() {
            let case = &cases[i];
            let mut j: usize = 0;
            while j < case.selectors.len() {
                let switch_value =
                    switch_value_from_constant(&constants[i][j], target, case.span)?;
                let mut body: Vec<ir::Statement> = Vec::new();
                self.lower_block_into(ctx, &case.body, &mut body)?;
                ctx.flush_pending(&mut body);
                lowered_cases.push(ir::SwitchCase::new(
                    switch_value,
                    ir::Block::from_vec(body),
                ));
                j += 1;
            }
            i += 1;
        }
        out.push(ir::Statement::Switch {
            selector: value.handle,
            cases: lowered_cases,
        });
        Ok(())
    }

    fn lower_while_stmt(
        &mut self,
        ctx: &mut ExprCtx,
        condition: &Expr,
        body: &AstBlock,
        out: &mut Vec<ir::Statement>,
        _span: Span,
    ) -> Result<(), LowerError> {
        let saved = ctx.take_pending();
        let bool_ty = sem_type_bool_scalar();
        let cond = self.lower_value(ctx, condition, Some(&bool_ty))?;
        let cond = self.ensure_assignable(ctx, cond, &bool_ty, condition.span)?;
        let cond_pending = ctx.take_pending();
        ctx.set_pending(saved);
        ctx.flush_pending(out);
        let mut loop_body: Vec<ir::Statement> = cond_pending;
        let negated = ctx.add_expr(ir::Expression::Unary {
            op: ir::UnaryOperator::LogicalNot,
            expr: cond.handle,
        });
        loop_body.push(ir::Statement::If {
            condition: negated,
            accept: break_block(),
            reject: ir::Block::new(),
        });
        let mut inner: Vec<ir::Statement> = Vec::new();
        self.lower_block_into(ctx, body, &mut inner)?;
        ctx.flush_pending(&mut inner);
        let mut i: usize = 0;
        while i < inner.len() {
            loop_body.push(inner[i].clone());
            i += 1;
        }
        out.push(ir::Statement::Loop {
            body: ir::Block::from_vec(loop_body),
            continuing: ir::Block::new(),
            break_if: None,
        });
        Ok(())
    }

    fn lower_for_stmt(
        &mut self,
        ctx: &mut ExprCtx,
        init: Option<&AstStatement>,
        condition: Option<&Expr>,
        update: Option<&AstStatement>,
        body: &AstBlock,
        out: &mut Vec<ir::Statement>,
        _span: Span,
    ) -> Result<(), LowerError> {
        ctx.push_scope()?;
        match init {
            Some(init_stmt) => {
                self.lower_stmt(ctx, init_stmt, out)?;
                ctx.flush_pending(out);
            }
            None => {}
        }
        let saved = ctx.take_pending();
        let bool_ty = sem_type_bool_scalar();
        let mut cond_handle: Option<ir::ExpressionHandle> = None;
        let mut cond_pending: Vec<ir::Statement> = Vec::new();
        match condition {
            Some(cond_expr) => {
                let cond = self.lower_value(ctx, cond_expr, Some(&bool_ty))?;
                let cond = self.ensure_assignable(ctx, cond, &bool_ty, cond_expr.span)?;
                cond_handle = Some(cond.handle);
                cond_pending = ctx.take_pending();
            }
            None => {}
        }
        ctx.set_pending(saved);
        ctx.flush_pending(out);
        let mut loop_body: Vec<ir::Statement> = cond_pending;
        match cond_handle {
            Some(handle) => {
                let negated = ctx.add_expr(ir::Expression::Unary {
                    op: ir::UnaryOperator::LogicalNot,
                    expr: handle,
                });
                loop_body.push(ir::Statement::If {
                    condition: negated,
                    accept: break_block(),
                    reject: ir::Block::new(),
                });
            }
            None => {}
        }
        let mut inner: Vec<ir::Statement> = Vec::new();
        self.lower_block_into(ctx, body, &mut inner)?;
        ctx.flush_pending(&mut inner);
        let mut i: usize = 0;
        while i < inner.len() {
            loop_body.push(inner[i].clone());
            i += 1;
        }
        let mut continuing: Vec<ir::Statement> = Vec::new();
        match update {
            Some(update_stmt) => {
                self.lower_stmt(ctx, update_stmt, &mut continuing)?;
                ctx.flush_pending(&mut continuing);
            }
            None => {}
        }
        out.push(ir::Statement::Loop {
            body: ir::Block::from_vec(loop_body),
            continuing: ir::Block::from_vec(continuing),
            break_if: None,
        });
        ctx.pop_scope()?;
        Ok(())
    }

    fn lower_loop_stmt(
        &mut self,
        ctx: &mut ExprCtx,
        body: &AstBlock,
        continuing: Option<&ast::Continuing>,
        out: &mut Vec<ir::Statement>,
        _span: Span,
    ) -> Result<(), LowerError> {
        let mut body_stmts: Vec<ir::Statement> = Vec::new();
        self.lower_block_into(ctx, body, &mut body_stmts)?;
        ctx.flush_pending(&mut body_stmts);
        let mut cont_stmts: Vec<ir::Statement> = Vec::new();
        let mut break_if: Option<ir::ExpressionHandle> = None;
        match continuing {
            Some(cont) => {
                ctx.push_scope()?;
                let mut i: usize = 0;
                while i < cont.block.statements.len() {
                    self.lower_stmt(ctx, &cont.block.statements[i], &mut cont_stmts)?;
                    i += 1;
                }
                ctx.flush_pending(&mut cont_stmts);
                match &cont.break_if {
                    Some(expr) => {
                        let bool_ty = sem_type_bool_scalar();
                        let value = self.lower_value(ctx, expr, Some(&bool_ty))?;
                        let value = self.ensure_assignable(ctx, value, &bool_ty, expr.span)?;
                        ctx.flush_pending(&mut cont_stmts);
                        break_if = Some(value.handle);
                    }
                    None => {}
                }
                ctx.pop_scope()?;
            }
            None => {}
        }
        out.push(ir::Statement::Loop {
            body: ir::Block::from_vec(body_stmts),
            continuing: ir::Block::from_vec(cont_stmts),
            break_if,
        });
        Ok(())
    }

    fn lower_local_var(
        &mut self,
        ctx: &mut ExprCtx,
        decl: &VarDecl,
        out: &mut Vec<ir::Statement>,
    ) -> Result<(), LowerError> {
        let env = ctx.const_env_clone(&self.base_env);
        let declared_ty: Option<SemType> = match &decl.ty {
            Some(ast_ty) => Some(self.resolve_ast_type(&env, ast_ty)?),
            None => None,
        };
        let mut init_value: Option<ExprVal> = None;
        match &decl.init {
            Some(init) => {
                let value = self.lower_value(ctx, init, declared_ty.as_ref())?;
                let value = match &declared_ty {
                    Some(ty) => self.ensure_assignable(ctx, value, ty, init.span)?,
                    None => value,
                };
                init_value = Some(value);
            }
            None => {}
        }
        let ty: SemType = match &declared_ty {
            Some(ty) => ty.clone(),
            None => match &init_value {
                Some(value) => value.ty.clone(),
                None => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "local var has neither a declared type nor an initializer",
                        decl.span,
                    ))
                }
            },
        };
        let ty_for_handle = concretize_type(&ty);
        let ty_handle = match &decl.ty {
            Some(ast_ty) => self.lower_type_with_ast(ctx.module, Some(ast_ty), &ty_for_handle)?,
            None => self.lower_sem_type(ctx.module, &ty_for_handle)?,
        };
        let local_handle = ctx
            .function_mut()?
            .add_local_variable(ir::LocalVariable::new(Some(decl.name.as_str()), ty_handle));
        ctx.bind(LocalBinding {
            name: decl.name.clone(),
            ty: ty_for_handle.clone(),
            kind: LocalKind::Var {
                local: local_handle,
                space: SemAddressSpace::Function,
                access: AccessMode::ReadWrite,
            },
            abstract_origin: false,
        })?;
        let pointer = ctx.add_expr(ir::Expression::LocalVariable(local_handle));
        let stored = match init_value {
            Some(value) => value.handle,
            None => ctx.add_expr(ir::Expression::ZeroValue(ty_handle)),
        };
        ctx.flush_pending(out);
        out.push(ir::Statement::Store {
            pointer,
            value: stored,
        });
        Ok(())
    }

    fn lower_local_let(
        &mut self,
        ctx: &mut ExprCtx,
        decl: &ast::LetDecl,
    ) -> Result<(), LowerError> {
        let env = ctx.const_env_clone(&self.base_env);
        let declared_ty: Option<SemType> = match &decl.ty {
            Some(ast_ty) => Some(self.resolve_ast_type(&env, ast_ty)?),
            None => None,
        };
        let mut value = self.lower_value(ctx, &decl.init, declared_ty.as_ref())?;
        match &declared_ty {
            Some(ty) => {
                value = self.ensure_assignable(ctx, value, ty, decl.init.span)?;
                value.abstract_origin = false;
            }
            None => {
                // `let` concretizes abstract numeric types to their default.
                value.abstract_origin = false;
            }
        }
        // A `let` that merely aliases an already-named expression (`let y =
        // x;`) gets an identity conversion expression of its own for numeric
        // scalar/vector/matrix values, so both source bindings can be kept as
        // named expressions (which must name distinct expression handles).
        // Aliases of other shapes stay unnamed; IR names are debug-only.
        if ctx.expression_is_named(value.handle) {
            let identity_ok = match &value.ty {
                SemType::Scalar(scalar) => scalar.is_numeric(),
                SemType::Vector { element, .. } => element.is_numeric(),
                SemType::Matrix { .. } => true,
                _ => false,
            };
            if identity_ok {
                let target = match sem_type_scalar(&value.ty) {
                    Some(scalar) => scalar,
                    None => ScalarType::F32,
                };
                let copy = self.emit_as(ctx, value.clone(), target)?;
                value.handle = copy.handle;
            }
        }
        ctx.add_named(value.handle, decl.name.as_str())?;
        ctx.bind(LocalBinding {
            name: decl.name.clone(),
            ty: value.ty.clone(),
            kind: LocalKind::Let {
                handle: value.handle,
            },
            abstract_origin: false,
        })?;
        Ok(())
    }

    fn lower_local_const(
        &mut self,
        ctx: &mut ExprCtx,
        decl: &ConstDecl,
    ) -> Result<(), LowerError> {
        let env = ctx.const_env_clone(&self.base_env);
        let declared_ty: Option<SemType> = match &decl.ty {
            Some(ast_ty) => Some(self.resolve_ast_type(&env, ast_ty)?),
            None => None,
        };
        let mut value = self.lower_value(ctx, &decl.init, declared_ty.as_ref())?;
        let mut abstract_origin = value.abstract_origin;
        match &declared_ty {
            Some(ty) => {
                value = self.ensure_assignable(ctx, value, ty, decl.init.span)?;
                value.abstract_origin = false;
                abstract_origin = false;
            }
            None => {}
        }
        ctx.bind(LocalBinding {
            name: decl.name.clone(),
            ty: value.ty.clone(),
            kind: LocalKind::Const {
                handle: value.handle,
            },
            abstract_origin,
        })?;
        // Make the local constant available to later array-length / attribute
        // evaluations in this function.
        match &mut ctx.state {
            Some(state) => match ceval::evaluate_expr(&decl.init, &state.const_env) {
                Ok(const_value) => {
                    state.const_env.insert(decl.name.as_str(), const_value);
                }
                Err(_) => {}
            },
            None => {}
        }
        Ok(())
    }

    fn lower_assign(
        &mut self,
        ctx: &mut ExprCtx,
        target: &Expr,
        op: Option<AstBinaryOp>,
        value: &Expr,
        out: &mut Vec<ir::Statement>,
        span: Span,
    ) -> Result<(), LowerError> {
        let place = self.lower_ref(ctx, target)?;
        let pointee_ty = place.ty.clone();
        let stored = match op {
            None => {
                let rhs = self.lower_value(ctx, value, Some(&pointee_ty))?;
                self.ensure_assignable(ctx, rhs, &pointee_ty, value.span)?
            }
            Some(binop) => {
                let loaded = self.load_place(ctx, &place, span)?;
                let rhs = self.lower_value(ctx, value, Some(&pointee_ty))?;
                self.lower_binary_values(ctx, binop, loaded, rhs, span)?
            }
        };
        ctx.flush_pending(out);
        out.push(ir::Statement::Store {
            pointer: place.handle,
            value: stored.handle,
        });
        Ok(())
    }

    fn lower_inc_dec(
        &mut self,
        ctx: &mut ExprCtx,
        target: &Expr,
        increment: bool,
        out: &mut Vec<ir::Statement>,
        span: Span,
    ) -> Result<(), LowerError> {
        let place = self.lower_ref(ctx, target)?;
        let pointee_ty = place.ty.clone();
        let loaded = self.load_place(ctx, &place, span)?;
        let scalar = match sem_type_scalar(&pointee_ty) {
            Some(s) => s,
            None => {
                return Err(error(
                    LowerErrorKind::TypeMismatch,
                    "increment/decrement target must be an integer scalar",
                    span,
                ))
            }
        };
        let one = make_one_literal(scalar, span)?;
        let one_handle = ctx.add_expr(ir::Expression::Literal(one));
        let one_val = ExprVal::value(one_handle, SemType::Scalar(scalar));
        let binop = if increment {
            AstBinaryOp::Add
        } else {
            AstBinaryOp::Subtract
        };
        let result = self.lower_binary_values(ctx, binop, loaded, one_val, span)?;
        ctx.flush_pending(out);
        out.push(ir::Statement::Store {
            pointer: place.handle,
            value: result.handle,
        });
        Ok(())
    }

    fn lower_expr_stmt(
        &mut self,
        ctx: &mut ExprCtx,
        expr: &Expr,
        out: &mut Vec<ir::Statement>,
    ) -> Result<(), LowerError> {
        let core = unwrap_parens(expr);
        match &core.kind {
            ExprKind::Call { callee, args } => {
                let callee_core = unwrap_parens(callee);
                let mut name_text: Option<String> = None;
                match &callee_core.kind {
                    ExprKind::Ident {
                        name,
                        template_args,
                        ..
                    } => {
                        if template_args.len() == 0 && name.as_str() != "bitcast" {
                            name_text = Some(name.clone());
                        }
                    }
                    _ => {}
                }
                match name_text {
                    Some(name) => {
                        let name_str = name.as_str();
                        if let Some(fn_index) = self.lookup_function_index(name_str) {
                            let info = self.sem.functions[fn_index].clone();
                            if info.stage.is_none() {
                                let _ = self.lower_user_call(ctx, fn_index, &info, args, core.span)?;
                                ctx.flush_pending(out);
                                return Ok(());
                            }
                        }
                        if is_statement_only_builtin(name_str) {
                            self.lower_stmt_builtin(ctx, name_str, args, core.span)?;
                            ctx.flush_pending(out);
                            return Ok(());
                        }
                    }
                    None => {}
                }
            }
            _ => {}
        }
        let _ = self.lower_value(ctx, expr, None)?;
        ctx.flush_pending(out);
        Ok(())
    }

    fn lower_stmt_builtin(
        &mut self,
        ctx: &mut ExprCtx,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<(), LowerError> {
        match name {
            "workgroupBarrier" => {
                if args.len() != 0 {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "workgroupBarrier takes no arguments",
                        span,
                    ));
                }
                ctx.push_pending(
                    ir::Statement::ControlBarrier(ir::Barrier::WORK_GROUP),
                    span,
                )?;
                Ok(())
            }
            "storageBarrier" => {
                if args.len() != 0 {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "storageBarrier takes no arguments",
                        span,
                    ));
                }
                ctx.push_pending(ir::Statement::ControlBarrier(ir::Barrier::STORAGE), span)?;
                Ok(())
            }
            "textureBarrier" => {
                if args.len() != 0 {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "textureBarrier takes no arguments",
                        span,
                    ));
                }
                ctx.push_pending(ir::Statement::ControlBarrier(ir::Barrier::TEXTURE), span)?;
                Ok(())
            }
            "atomicStore" => {
                if args.len() != 2 {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "atomicStore expects two arguments",
                        span,
                    ));
                }
                let pointer = self.lower_value(ctx, &args[0], None)?;
                let atomic_scalar = match &pointer.ty {
                    SemType::Pointer { target, .. } => match target.as_ref() {
                        SemType::Atomic(s) => *s,
                        _ => {
                            return Err(error(
                                LowerErrorKind::TypeMismatch,
                                "atomicStore's first argument must point to an atomic value",
                                args[0].span,
                            ))
                        }
                    },
                    _ => {
                        return Err(error(
                            LowerErrorKind::TypeMismatch,
                            "atomicStore's first argument must be a pointer",
                            args[0].span,
                        ))
                    }
                };
                let value_ty = SemType::Scalar(atomic_scalar);
                let value = self.lower_value(ctx, &args[1], Some(&value_ty))?;
                let value = self.ensure_assignable(ctx, value, &value_ty, args[1].span)?;
                ctx.push_pending(
                    ir::Statement::Store {
                        pointer: pointer.handle,
                        value: value.handle,
                    },
                    span,
                )?;
                Ok(())
            }
            "textureStore" => self.lower_texture_store(ctx, args, span),
            _ => Err(error_text(
                LowerErrorKind::UnsupportedBuiltin,
                message_with_name("unsupported statement builtin `", name, "`"),
                span,
            )),
        }
    }
}

fn break_block() -> ir::Block {
    let mut body: Vec<ir::Statement> = Vec::new();
    body.push(ir::Statement::Break);
    ir::Block::from_vec(body)
}

fn make_one_literal(scalar: ScalarType, span: Span) -> Result<ir::Literal, LowerError> {
    match scalar {
        ScalarType::I32 => Ok(ir::Literal::I32(1)),
        ScalarType::U32 => Ok(ir::Literal::U32(1)),
        ScalarType::I64 => Ok(ir::Literal::I64(1)),
        ScalarType::U64 => Ok(ir::Literal::U64(1)),
        _ => Err(error(
            LowerErrorKind::TypeMismatch,
            "increment/decrement target must be an integer scalar",
            span,
        )),
    }
}

// ===========================================================================
// Value adaptation, binary and unary operators
// ===========================================================================

impl<'a> Lowerer<'a> {
    fn lower_value(
        &mut self,
        ctx: &mut ExprCtx,
        expr: &Expr,
        expected: Option<&SemType>,
    ) -> Result<ExprVal, LowerError> {
        let value = self.lower_expr_core(ctx, expr, expected)?;
        self.materialize(ctx, value, expr.span)
    }

    fn lower_ref(&mut self, ctx: &mut ExprCtx, expr: &Expr) -> Result<ExprVal, LowerError> {
        let value = self.lower_expr_core(ctx, expr, None)?;
        match value.place {
            Some(_) => Ok(value),
            None => Err(error(
                LowerErrorKind::UnsupportedExpression,
                "assignment target is not a reference",
                expr.span,
            )),
        }
    }

    fn materialize(
        &mut self,
        ctx: &mut ExprCtx,
        value: ExprVal,
        _span: Span,
    ) -> Result<ExprVal, LowerError> {
        match value.place {
            Some(_) => {
                let loaded_ty = match &value.ty {
                    SemType::Atomic(scalar) => SemType::Scalar(*scalar),
                    other => other.clone(),
                };
                let handle = ctx.add_expr(ir::Expression::Load {
                    pointer: value.handle,
                });
                Ok(ExprVal::value(handle, loaded_ty))
            }
            None => Ok(value),
        }
    }

    fn load_place(
        &mut self,
        ctx: &mut ExprCtx,
        place: &ExprVal,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        match place.place {
            Some(_) => {
                let loaded_ty = match &place.ty {
                    SemType::Atomic(scalar) => SemType::Scalar(*scalar),
                    other => other.clone(),
                };
                let handle = ctx.add_expr(ir::Expression::Load {
                    pointer: place.handle,
                });
                Ok(ExprVal::value(handle, loaded_ty))
            }
            None => Err(error(
                LowerErrorKind::Internal,
                "load_place called on a non-reference value",
                span,
            )),
        }
    }

    fn emit_as(
        &mut self,
        ctx: &mut ExprCtx,
        value: ExprVal,
        target: ScalarType,
    ) -> Result<ExprVal, LowerError> {
        let new_ty = match &value.ty {
            SemType::Scalar(_) => SemType::Scalar(target),
            SemType::Vector { size, .. } => SemType::Vector {
                size: *size,
                element: target,
            },
            SemType::Matrix { columns, rows, .. } => SemType::Matrix {
                columns: *columns,
                rows: *rows,
                element: target,
            },
            _ => {
                return Err(error(
                    LowerErrorKind::TypeMismatch,
                    "cannot apply a scalar conversion to this value shape",
                    Span::default(),
                ))
            }
        };
        let handle = ctx.add_expr(ir::Expression::As {
            expr: value.handle,
            target: naga_scalar(target),
        });
        Ok(ExprVal {
            handle,
            ty: new_ty,
            place: None,
            abstract_origin: false,
        })
    }

    /// Implicitly convert an abstract numeric value to the expected concrete
    /// numeric type when the shapes match. Other type differences are left
    /// for [`Lowerer::ensure_assignable`] to reject.
    fn adapt_value(
        &mut self,
        ctx: &mut ExprCtx,
        value: ExprVal,
        expected: &SemType,
    ) -> Result<ExprVal, LowerError> {
        if value.place.is_some() {
            return Ok(value);
        }
        let expected_c = concretize_type(expected);
        match (&value.ty, &expected_c) {
            (SemType::Scalar(a), SemType::Scalar(b)) => {
                if a != b && value.abstract_origin && a.is_numeric() && b.is_numeric() {
                    return self.emit_as(ctx, value, *b);
                }
            }
            (
                SemType::Vector {
                    size: s1,
                    element: e1,
                },
                SemType::Vector {
                    size: s2,
                    element: e2,
                },
            ) => {
                if s1 == s2
                    && e1 != e2
                    && value.abstract_origin
                    && e1.is_numeric()
                    && e2.is_numeric()
                {
                    return self.emit_as(ctx, value, *e2);
                }
            }
            (
                SemType::Matrix {
                    columns: c1,
                    rows: r1,
                    element: e1,
                },
                SemType::Matrix {
                    columns: c2,
                    rows: r2,
                    element: e2,
                },
            ) => {
                if c1 == c2
                    && r1 == r2
                    && e1 != e2
                    && value.abstract_origin
                    && e1.is_numeric()
                    && e2.is_numeric()
                {
                    return self.emit_as(ctx, value, *e2);
                }
            }
            _ => {}
        }
        Ok(value)
    }

    fn ensure_assignable(
        &mut self,
        ctx: &mut ExprCtx,
        value: ExprVal,
        expected: &SemType,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let value = self.materialize(ctx, value, span)?;
        let expected_c = concretize_type(expected);
        let value = self.adapt_value(ctx, value, &expected_c)?;
        if sem_types_equal(&value.ty, &expected_c) {
            return Ok(value);
        }
        let mut message = String::new();
        append_str(&mut message, "value of type ");
        append_str(&mut message, self.sem.type_name(&value.ty).as_str());
        append_str(&mut message, " is not assignable to expected type ");
        append_str(&mut message, self.sem.type_name(&expected_c).as_str());
        Err(error(LowerErrorKind::TypeMismatch, message.as_str(), span))
    }

    fn cast_to_scalar(
        &mut self,
        ctx: &mut ExprCtx,
        value: ExprVal,
        target: ScalarType,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        match sem_type_scalar(&value.ty) {
            Some(existing) => {
                if existing == target {
                    Ok(value)
                } else if value.abstract_origin && existing.is_numeric() && target.is_numeric() {
                    self.emit_as(ctx, value, target)
                } else {
                    Err(error(
                        LowerErrorKind::TypeMismatch,
                        "binary operands have incompatible scalar types",
                        span,
                    ))
                }
            }
            None => Err(error(
                LowerErrorKind::TypeMismatch,
                "binary operand is not a numeric scalar, vector or matrix",
                span,
            )),
        }
    }

    /// Bring two same-shaped values to one common type (implicit abstract
    /// conversions only).
    fn unify_same_shape(
        &mut self,
        ctx: &mut ExprCtx,
        left: ExprVal,
        right: ExprVal,
        span: Span,
    ) -> Result<(ExprVal, ExprVal, SemType), LowerError> {
        if sem_types_equal(&left.ty, &right.ty) {
            let ty = left.ty.clone();
            return Ok((left, right, ty));
        }
        let same_shape = match (&left.ty, &right.ty) {
            (SemType::Scalar(_), SemType::Scalar(_)) => true,
            (
                SemType::Vector { size: a, .. },
                SemType::Vector { size: b, .. },
            ) => a == b,
            (
                SemType::Matrix {
                    columns: c1,
                    rows: r1,
                    ..
                },
                SemType::Matrix {
                    columns: c2,
                    rows: r2,
                    ..
                },
            ) => c1 == c2 && r1 == r2,
            _ => false,
        };
        if !same_shape {
            return Err(error(
                LowerErrorKind::TypeMismatch,
                "binary operands have incompatible shapes",
                span,
            ));
        }
        let ls = match sem_type_scalar(&left.ty) {
            Some(s) => s,
            None => {
                return Err(error(
                    LowerErrorKind::TypeMismatch,
                    "binary operands have incompatible types",
                    span,
                ))
            }
        };
        let rs = match sem_type_scalar(&right.ty) {
            Some(s) => s,
            None => {
                return Err(error(
                    LowerErrorKind::TypeMismatch,
                    "binary operands have incompatible types",
                    span,
                ))
            }
        };
        let mut l = left;
        let mut r = right;
        if l.abstract_origin && !r.abstract_origin {
            l = self.emit_as(ctx, l, rs)?;
        } else if r.abstract_origin && !l.abstract_origin {
            r = self.emit_as(ctx, r, ls)?;
        } else if l.abstract_origin && r.abstract_origin && ls != rs {
            let target = if ls.is_float() {
                ls
            } else if rs.is_float() {
                rs
            } else {
                ls
            };
            if ls != target {
                l = self.emit_as(ctx, l, target)?;
            }
            if rs != target {
                r = self.emit_as(ctx, r, target)?;
            }
        }
        if sem_types_equal(&l.ty, &r.ty) {
            let ty = l.ty.clone();
            return Ok((l, r, ty));
        }
        let mut message = String::new();
        append_str(&mut message, "binary operands have incompatible types ");
        append_str(&mut message, self.sem.type_name(&l.ty).as_str());
        append_str(&mut message, " and ");
        append_str(&mut message, self.sem.type_name(&r.ty).as_str());
        Err(error(LowerErrorKind::TypeMismatch, message.as_str(), span))
    }

    fn binary_result_type(
        &self,
        op: AstBinaryOp,
        left: &SemType,
        right: &SemType,
        span: Span,
    ) -> Result<SemType, LowerError> {
        match op {
            AstBinaryOp::Add
            | AstBinaryOp::Subtract
            | AstBinaryOp::Divide
            | AstBinaryOp::Remainder => Ok(left.clone()),
            AstBinaryOp::Multiply => match (left, right) {
                (
                    SemType::Matrix {
                        columns: _,
                        rows,
                        element,
                    },
                    SemType::Vector { .. },
                ) => Ok(SemType::Vector {
                    size: *rows,
                    element: *element,
                }),
                (
                    SemType::Vector { .. },
                    SemType::Matrix {
                        columns,
                        rows: _,
                        element,
                    },
                ) => Ok(SemType::Vector {
                    size: *columns,
                    element: *element,
                }),
                (
                    SemType::Matrix {
                        columns: c1,
                        rows: r1,
                        element,
                    },
                    SemType::Matrix {
                        columns: c2,
                        rows: r2,
                        ..
                    },
                ) => {
                    let _ = (c1, r2);
                    Ok(SemType::Matrix {
                        columns: *c2,
                        rows: *r1,
                        element: *element,
                    })
                }
                (SemType::Scalar(_), other) => Ok(other.clone()),
                (other, SemType::Scalar(_)) => Ok(other.clone()),
                _ => Ok(left.clone()),
            },
            AstBinaryOp::Equal
            | AstBinaryOp::NotEqual
            | AstBinaryOp::LessThan
            | AstBinaryOp::GreaterThan
            | AstBinaryOp::LessThanEqual
            | AstBinaryOp::GreaterThanEqual => match left {
                SemType::Scalar(_) => Ok(sem_type_bool_scalar()),
                SemType::Vector { size, .. } => Ok(SemType::Vector {
                    size: *size,
                    element: ScalarType::Bool,
                }),
                _ => Err(error(
                    LowerErrorKind::TypeMismatch,
                    "comparison operands must be scalars or vectors",
                    span,
                )),
            },
            AstBinaryOp::And
            | AstBinaryOp::Or
            | AstBinaryOp::BitAnd
            | AstBinaryOp::BitXor
            | AstBinaryOp::BitOr
            | AstBinaryOp::ShiftLeft
            | AstBinaryOp::ShiftRight => Ok(left.clone()),
        }
    }

    fn lower_binary_expr(
        &mut self,
        ctx: &mut ExprCtx,
        op: AstBinaryOp,
        left_expr: &Expr,
        right_expr: &Expr,
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let is_shift = match op {
            AstBinaryOp::ShiftLeft | AstBinaryOp::ShiftRight => true,
            _ => false,
        };
        let left = self.lower_value(ctx, left_expr, expected)?;
        let hint: Option<SemType> = if is_shift {
            match &left.ty {
                SemType::Vector { size, .. } => Some(SemType::Vector {
                    size: *size,
                    element: ScalarType::U32,
                }),
                _ => Some(sem_type_u32_scalar()),
            }
        } else {
            Some(left.ty.clone())
        };
        let right = self.lower_value(ctx, right_expr, hint.as_ref())?;
        self.lower_binary_values(ctx, op, left, right, span)
    }

    fn lower_binary_values(
        &mut self,
        ctx: &mut ExprCtx,
        op: AstBinaryOp,
        left: ExprVal,
        right: ExprVal,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let naga_op = naga_binary_op(op);
        match op {
            AstBinaryOp::ShiftLeft | AstBinaryOp::ShiftRight => {
                let mut rhs = right;
                if rhs.abstract_origin {
                    let target = match sem_type_scalar(&rhs.ty) {
                        Some(ScalarType::U32) => ScalarType::U32,
                        _ => ScalarType::U32,
                    };
                    if sem_type_scalar(&rhs.ty) != Some(target) {
                        rhs = self.emit_as(ctx, rhs, target)?;
                    }
                }
                let ty = left.ty.clone();
                let handle = ctx.add_expr(ir::Expression::Binary {
                    op: naga_op,
                    left: left.handle,
                    right: rhs.handle,
                });
                Ok(ExprVal::value(handle, ty))
            }
            AstBinaryOp::And | AstBinaryOp::Or => {
                let (l, r, ty) = self.unify_same_shape(ctx, left, right, span)?;
                let abstract_origin = l.abstract_origin && r.abstract_origin;
                let handle = ctx.add_expr(ir::Expression::Binary {
                    op: naga_op,
                    left: l.handle,
                    right: r.handle,
                });
                let mut value = ExprVal::value(handle, ty);
                value.abstract_origin = abstract_origin;
                Ok(value)
            }
            AstBinaryOp::LessThan
            | AstBinaryOp::GreaterThan
            | AstBinaryOp::LessThanEqual
            | AstBinaryOp::GreaterThanEqual
            | AstBinaryOp::Equal
            | AstBinaryOp::NotEqual => {
                let (l, r, operand_ty) = self.unify_same_shape(ctx, left, right, span)?;
                let result_ty = self.binary_result_type(op, &operand_ty, &operand_ty, span)?;
                let handle = ctx.add_expr(ir::Expression::Binary {
                    op: naga_op,
                    left: l.handle,
                    right: r.handle,
                });
                Ok(ExprVal::value(handle, result_ty))
            }
            AstBinaryOp::BitAnd | AstBinaryOp::BitXor | AstBinaryOp::BitOr => {
                let (l, r, ty) = self.unify_same_shape(ctx, left, right, span)?;
                let abstract_origin = l.abstract_origin && r.abstract_origin;
                let handle = ctx.add_expr(ir::Expression::Binary {
                    op: naga_op,
                    left: l.handle,
                    right: r.handle,
                });
                let mut value = ExprVal::value(handle, ty);
                value.abstract_origin = abstract_origin;
                Ok(value)
            }
            AstBinaryOp::Multiply => {
                let mut l = left;
                let mut r = right;
                match (&l.ty, &r.ty) {
                    (SemType::Scalar(_), SemType::Vector { element, .. })
                    | (SemType::Scalar(_), SemType::Matrix { element, .. }) => {
                        l = self.cast_to_scalar(ctx, l, *element, span)?;
                    }
                    (SemType::Vector { element, .. }, SemType::Scalar(_))
                    | (SemType::Matrix { element, .. }, SemType::Scalar(_)) => {
                        r = self.cast_to_scalar(ctx, r, *element, span)?;
                    }
                    (
                        SemType::Matrix { .. },
                        SemType::Vector { .. },
                    )
                    | (SemType::Vector { .. }, SemType::Matrix { .. })
                    | (SemType::Matrix { .. }, SemType::Matrix { .. }) => {
                        let target = match sem_type_scalar(&l.ty) {
                            Some(s) => s,
                            None => {
                                return Err(error(
                                    LowerErrorKind::TypeMismatch,
                                    "matrix multiplication operands are not numeric",
                                    span,
                                ))
                            }
                        };
                        l = self.cast_to_scalar(ctx, l, target, span)?;
                        r = self.cast_to_scalar(ctx, r, target, span)?;
                    }
                    _ => {
                        let unified = self.unify_same_shape(ctx, l, r, span)?;
                        l = unified.0;
                        r = unified.1;
                    }
                }
                let ty = self.binary_result_type(op, &l.ty, &r.ty, span)?;
                let abstract_origin = l.abstract_origin && r.abstract_origin;
                let handle = ctx.add_expr(ir::Expression::Binary {
                    op: naga_op,
                    left: l.handle,
                    right: r.handle,
                });
                let mut value = ExprVal::value(handle, ty);
                value.abstract_origin = abstract_origin;
                Ok(value)
            }
            AstBinaryOp::Add
            | AstBinaryOp::Subtract
            | AstBinaryOp::Divide
            | AstBinaryOp::Remainder => {
                let mut l = left;
                let mut r = right;
                match (&l.ty, &r.ty) {
                    (SemType::Scalar(_), SemType::Vector { size, element }) => {
                        let target = *element;
                        l = self.cast_to_scalar(ctx, l, target, span)?;
                        let vs = match vector_size(*size) {
                            Some(v) => v,
                            None => {
                                return Err(error(
                                    LowerErrorKind::TypeMismatch,
                                    "invalid vector size",
                                    span,
                                ))
                            }
                        };
                        let splat = ctx.add_expr(ir::Expression::Splat {
                            size: vs,
                            value: l.handle,
                        });
                        l = ExprVal::value(
                            splat,
                            SemType::Vector {
                                size: *size,
                                element: target,
                            },
                        );
                    }
                    (SemType::Vector { size, element }, SemType::Scalar(_)) => {
                        let target = *element;
                        r = self.cast_to_scalar(ctx, r, target, span)?;
                        let vs = match vector_size(*size) {
                            Some(v) => v,
                            None => {
                                return Err(error(
                                    LowerErrorKind::TypeMismatch,
                                    "invalid vector size",
                                    span,
                                ))
                            }
                        };
                        let splat = ctx.add_expr(ir::Expression::Splat {
                            size: vs,
                            value: r.handle,
                        });
                        r = ExprVal::value(
                            splat,
                            SemType::Vector {
                                size: *size,
                                element: target,
                            },
                        );
                    }
                    _ => {
                        let unified = self.unify_same_shape(ctx, l, r, span)?;
                        l = unified.0;
                        r = unified.1;
                    }
                }
                let ty = self.binary_result_type(op, &l.ty, &r.ty, span)?;
                let abstract_origin = l.abstract_origin && r.abstract_origin;
                let handle = ctx.add_expr(ir::Expression::Binary {
                    op: naga_op,
                    left: l.handle,
                    right: r.handle,
                });
                let mut value = ExprVal::value(handle, ty);
                value.abstract_origin = abstract_origin;
                Ok(value)
            }
        }
    }

    fn lower_unary_expr(
        &mut self,
        ctx: &mut ExprCtx,
        op: AstUnaryOp,
        operand: &Expr,
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        match op {
            AstUnaryOp::Negate => {
                let value = self.lower_value(ctx, operand, expected)?;
                let ty = value.ty.clone();
                let h = ctx.add_expr(ir::Expression::Unary {
                    op: ir::UnaryOperator::Negate,
                    expr: value.handle,
                });
                let mut out = ExprVal::value(h, ty);
                out.abstract_origin = value.abstract_origin;
                Ok(out)
            }
            AstUnaryOp::Not => {
                let bool_ty = sem_type_bool_scalar();
                let value = self.lower_value(ctx, operand, Some(&bool_ty))?;
                let ty = value.ty.clone();
                let h = ctx.add_expr(ir::Expression::Unary {
                    op: ir::UnaryOperator::LogicalNot,
                    expr: value.handle,
                });
                Ok(ExprVal::value(h, ty))
            }
            AstUnaryOp::BitNot => {
                let value = self.lower_value(ctx, operand, expected)?;
                let ty = value.ty.clone();
                let h = ctx.add_expr(ir::Expression::Unary {
                    op: ir::UnaryOperator::BitwiseNot,
                    expr: value.handle,
                });
                let mut out = ExprVal::value(h, ty);
                out.abstract_origin = value.abstract_origin;
                Ok(out)
            }
            AstUnaryOp::Deref => {
                let value = self.lower_value(ctx, operand, None)?;
                match &value.ty {
                    SemType::Pointer {
                        address_space,
                        target,
                        access,
                    } => Ok(ExprVal::place_value(
                        value.handle,
                        (**target).clone(),
                        Place {
                            space: *address_space,
                            access: *access,
                        },
                    )),
                    _ => Err(error(
                        LowerErrorKind::TypeMismatch,
                        "dereference of a non-pointer expression",
                        span,
                    )),
                }
            }
            AstUnaryOp::AddrOf => {
                let reference = self.lower_ref(ctx, operand)?;
                let place = match reference.place {
                    Some(p) => p,
                    None => {
                        return Err(error(
                            LowerErrorKind::UnsupportedExpression,
                            "address-of operand is not a reference",
                            span,
                        ))
                    }
                };
                let pointer_ty = sem_type_pointer(place.space, reference.ty.clone(), place.access);
                Ok(ExprVal::value(reference.handle, pointer_ty))
            }
        }
    }
}

fn naga_binary_op(op: AstBinaryOp) -> ir::BinaryOperator {
    match op {
        AstBinaryOp::Add => ir::BinaryOperator::Add,
        AstBinaryOp::Subtract => ir::BinaryOperator::Subtract,
        AstBinaryOp::Multiply => ir::BinaryOperator::Multiply,
        AstBinaryOp::Divide => ir::BinaryOperator::Divide,
        AstBinaryOp::Remainder => ir::BinaryOperator::Modulo,
        AstBinaryOp::ShiftLeft => ir::BinaryOperator::ShiftLeft,
        AstBinaryOp::ShiftRight => ir::BinaryOperator::ShiftRight,
        AstBinaryOp::LessThan => ir::BinaryOperator::Less,
        AstBinaryOp::GreaterThan => ir::BinaryOperator::Greater,
        AstBinaryOp::LessThanEqual => ir::BinaryOperator::LessEqual,
        AstBinaryOp::GreaterThanEqual => ir::BinaryOperator::GreaterEqual,
        AstBinaryOp::Equal => ir::BinaryOperator::Equal,
        AstBinaryOp::NotEqual => ir::BinaryOperator::NotEqual,
        AstBinaryOp::BitAnd => ir::BinaryOperator::And,
        AstBinaryOp::BitXor => ir::BinaryOperator::ExclusiveOr,
        AstBinaryOp::BitOr => ir::BinaryOperator::InclusiveOr,
        AstBinaryOp::And => ir::BinaryOperator::LogicalAnd,
        AstBinaryOp::Or => ir::BinaryOperator::LogicalOr,
    }
}

// ===========================================================================
// Expression lowering: core dispatch, literals, identifiers, access
// ===========================================================================

impl<'a> Lowerer<'a> {
    fn lower_expr_core(
        &mut self,
        ctx: &mut ExprCtx,
        expr: &Expr,
        expected: Option<&SemType>,
    ) -> Result<ExprVal, LowerError> {
        match &expr.kind {
            ExprKind::Literal(literal) => self.lower_literal(ctx, literal, expected, expr.span),
            ExprKind::Ident {
                name,
                template_args,
                ..
            } => {
                if template_args.len() != 0 {
                    return Err(error(
                        LowerErrorKind::UnsupportedExpression,
                        "type constructor used as a value (only valid as a call target)",
                        expr.span,
                    ));
                }
                self.lower_ident(ctx, name.as_str(), expected, expr.span)
            }
            ExprKind::Paren { inner } => self.lower_expr_core(ctx, inner, expected),
            ExprKind::Unary { op, operand } => {
                self.lower_unary_expr(ctx, *op, operand, expected, expr.span)
            }
            ExprKind::Binary { op, left, right } => {
                self.lower_binary_expr(ctx, *op, left, right, expected, expr.span)
            }
            ExprKind::Call { callee, args } => {
                self.lower_call(ctx, callee, args, expected, expr.span)
            }
            ExprKind::Index { base, index } => {
                self.lower_index_expr(ctx, base, index, expr.span)
            }
            ExprKind::Member { base, field, .. } => {
                self.lower_member_expr(ctx, base, field.as_str(), expr.span)
            }
        }
    }

    fn lower_literal(
        &mut self,
        ctx: &mut ExprCtx,
        literal: &AstLiteral,
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        match literal {
            AstLiteral::Bool(value) => {
                let handle = ctx.add_expr(ir::Expression::Literal(ir::Literal::Bool(*value)));
                Ok(ExprVal::value(handle, sem_type_bool_scalar()))
            }
            AstLiteral::String(_) => Err(error(
                LowerErrorKind::UnsupportedExpression,
                "string literals (debug-printf) are not lowered",
                span,
            )),
            AstLiteral::Number(number) => {
                let hint: Option<ScalarType> = match expected {
                    Some(ty) => match ty {
                        SemType::Scalar(s) => Some(*s),
                        SemType::Vector { element, .. } => Some(*element),
                        SemType::Matrix { element, .. } => Some(*element),
                        _ => None,
                    },
                    None => None,
                };
                let mut abstract_origin = false;
                let mut result_scalar = ScalarType::I32;
                let mut ir_literal = ir::Literal::I32(0);
                let mut converted = false;
                if number.is_abstract() {
                    match hint {
                        Some(target) => {
                            if target.is_numeric() {
                                match scalar_to_ir_literal_from_number(*number, target) {
                                    Some(lit) => {
                                        ir_literal = lit;
                                        result_scalar = target;
                                        converted = true;
                                    }
                                    None => {}
                                }
                            }
                        }
                        None => {}
                    }
                }
                if !converted {
                    let pair = scalar_to_ir_literal_default(*number);
                    ir_literal = pair.0;
                    result_scalar = pair.1;
                    abstract_origin = number.is_abstract();
                }
                let handle = ctx.add_expr(ir::Expression::Literal(ir_literal));
                Ok(ExprVal {
                    handle,
                    ty: SemType::Scalar(result_scalar),
                    place: None,
                    abstract_origin,
                })
            }
        }
    }

    fn apply_expected(
        &mut self,
        ctx: &mut ExprCtx,
        value: ExprVal,
        expected: Option<&SemType>,
    ) -> Result<ExprVal, LowerError> {
        match expected {
            Some(ty) => self.adapt_value(ctx, value, ty),
            None => Ok(value),
        }
    }

    fn lower_ident(
        &mut self,
        ctx: &mut ExprCtx,
        name: &str,
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let local = ctx.lookup(name);
        match local {
            Some(binding) => match binding.kind {
                LocalKind::Param { index } => {
                    let handle = ctx.add_expr(ir::Expression::FunctionArgument(index));
                    return self.apply_expected(ctx, ExprVal::value(handle, binding.ty), expected);
                }
                LocalKind::Let { handle } => {
                    return self.apply_expected(ctx, ExprVal::value(handle, binding.ty), expected);
                }
                LocalKind::Const { handle } => {
                    let value = ExprVal {
                        handle,
                        ty: binding.ty,
                        place: None,
                        abstract_origin: binding.abstract_origin,
                    };
                    return self.apply_expected(ctx, value, expected);
                }
                LocalKind::Var {
                    local,
                    space,
                    access,
                } => {
                    let handle = ctx.add_expr(ir::Expression::LocalVariable(local));
                    return Ok(ExprVal::place_value(
                        handle,
                        binding.ty,
                        Place { space, access },
                    ));
                }
            },
            None => {}
        }
        if let Some(index) = self.lookup_override_index(name) {
            self.ensure_override_init(ctx.module, index)?;
            let override_handle = self.override_handles[index];
            let handle = ctx.add_expr(ir::Expression::Override(override_handle));
            let ty = concretize_type(&self.sem.overrides[index].ty);
            return self.apply_expected(ctx, ExprVal::value(handle, ty), expected);
        }
        if let Some(index) = self.lookup_const_index(name) {
            self.ensure_const_init(ctx.module, index)?;
            let constant_handle = self.const_handles[index];
            let handle = ctx.add_expr(ir::Expression::Constant(constant_handle));
            let ty = self.const_types[index].clone();
            let abstract_origin = self.sem.constants[index].ty.is_abstract();
            let value = ExprVal {
                handle,
                ty,
                place: None,
                abstract_origin,
            };
            return self.apply_expected(ctx, value, expected);
        }
        if let Some(index) = self.lookup_global_index(name) {
            let global_handle = self.global_handles[index];
            let handle = ctx.add_expr(ir::Expression::GlobalVariable(global_handle));
            let info = &self.sem.globals[index];
            if info.address_space == SemAddressSpace::Handle {
                let ty = concretize_type(&info.ty);
                return Ok(ExprVal::value(handle, ty));
            }
            let ty = concretize_type(&info.ty);
            return Ok(ExprVal::place_value(
                handle,
                ty,
                Place {
                    space: info.address_space,
                    access: info.access_mode,
                },
            ));
        }
        Err(error_text(
            LowerErrorKind::UnresolvedName,
            message_with_name("unknown identifier `", name, "` during lowering"),
            span,
        ))
    }

    fn lower_index_expr(
        &mut self,
        ctx: &mut ExprCtx,
        base_expr: &Expr,
        index_expr: &Expr,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let base = self.lower_expr_core(ctx, base_expr, None)?;
        let base_ty: SemType;
        let base_place: Option<Place>;
        match base.place {
            Some(place) => {
                base_ty = base.ty.clone();
                base_place = Some(place);
            }
            None => match &base.ty {
                SemType::Pointer {
                    address_space,
                    target,
                    access,
                } => {
                    base_ty = (**target).clone();
                    base_place = Some(Place {
                        space: *address_space,
                        access: *access,
                    });
                }
                other => {
                    base_ty = other.clone();
                    base_place = None;
                }
            },
        }
        let index = self.lower_value(ctx, index_expr, None)?;
        let element_ty = match &base_ty {
            SemType::Vector { element, .. } => SemType::Scalar(*element),
            SemType::Matrix { rows, element, .. } => SemType::Vector {
                size: *rows,
                element: *element,
            },
            SemType::Array { element, .. } => (**element).clone(),
            _ => {
                return Err(error(
                    LowerErrorKind::TypeMismatch,
                    "indexing a value that is not a vector, matrix or array",
                    span,
                ))
            }
        };
        let handle = ctx.add_expr(ir::Expression::Access {
            base: base.handle,
            index: index.handle,
        });
        match base_place {
            Some(place) => Ok(ExprVal::place_value(handle, element_ty, place)),
            None => Ok(ExprVal::value(handle, element_ty)),
        }
    }

    fn lower_member_expr(
        &mut self,
        ctx: &mut ExprCtx,
        base_expr: &Expr,
        field: &str,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let base = self.lower_expr_core(ctx, base_expr, None)?;
        let base_ty: SemType;
        let base_place: Option<Place>;
        match base.place {
            Some(place) => {
                base_ty = base.ty.clone();
                base_place = Some(place);
            }
            None => match &base.ty {
                SemType::Pointer {
                    address_space,
                    target,
                    access,
                } => {
                    base_ty = (**target).clone();
                    base_place = Some(Place {
                        space: *address_space,
                        access: *access,
                    });
                }
                other => {
                    base_ty = other.clone();
                    base_place = None;
                }
            },
        }
        match &base_ty {
            SemType::Struct(index) => {
                let member_index = match self.struct_member_index(*index, field) {
                    Some(i) => i,
                    None => {
                        return Err(error_text(
                            LowerErrorKind::UnresolvedName,
                            message_with_name("struct has no member named `", field, "`"),
                            span,
                        ))
                    }
                };
                let member_ty = self.sem.structs[*index].members[member_index].ty.clone();
                let handle = ctx.add_expr(ir::Expression::AccessIndex {
                    base: base.handle,
                    index: member_index as u32,
                });
                match base_place {
                    Some(place) => Ok(ExprVal::place_value(handle, member_ty, place)),
                    None => Ok(ExprVal::value(handle, member_ty)),
                }
            }
            SemType::Vector { size, element } => {
                // A vector member access is a component access or swizzle.
                // A single component of a reference is itself a reference
                // (`particle.velocity.x = ...`); multi-component swizzles
                // need a loaded vector value.
                let bytes = field.as_bytes();
                if bytes.len() == 0 || bytes.len() > 4 {
                    return Err(error(
                        LowerErrorKind::UnsupportedExpression,
                        "invalid vector swizzle length",
                        span,
                    ));
                }
                let mut pattern: [ir::SwizzleComponent; 4] = [
                    ir::SwizzleComponent::X,
                    ir::SwizzleComponent::X,
                    ir::SwizzleComponent::X,
                    ir::SwizzleComponent::X,
                ];
                let mut i: usize = 0;
                while i < bytes.len() {
                    let component = match swizzle_component_from_byte(bytes[i]) {
                        Some(c) => c,
                        None => {
                            return Err(error(
                                LowerErrorKind::UnsupportedExpression,
                                "invalid vector swizzle component",
                                span,
                            ))
                        }
                    };
                    if component.index() >= *size as usize {
                        return Err(error(
                            LowerErrorKind::TypeMismatch,
                            "vector swizzle component is out of range",
                            span,
                        ));
                    }
                    pattern[i] = component;
                    i += 1;
                }
                if bytes.len() == 1 {
                    let handle = ctx.add_expr(ir::Expression::AccessIndex {
                        base: base.handle,
                        index: pattern[0].index() as u32,
                    });
                    match base_place {
                        Some(place) => Ok(ExprVal::place_value(
                            handle,
                            SemType::Scalar(*element),
                            place,
                        )),
                        None => Ok(ExprVal::value(handle, SemType::Scalar(*element))),
                    }
                } else {
                    let vector_handle = match base_place {
                        Some(place) => {
                            let temp = ExprVal::place_value(base.handle, base_ty.clone(), place);
                            self.load_place(ctx, &temp, span)?.handle
                        }
                        None => base.handle,
                    };
                    let count = bytes.len() as u8;
                    let vs = match vector_size(count) {
                        Some(v) => v,
                        None => {
                            return Err(error(
                                LowerErrorKind::UnsupportedExpression,
                                "invalid vector swizzle length",
                                span,
                            ))
                        }
                    };
                    let handle = ctx.add_expr(ir::Expression::Swizzle {
                        size: vs,
                        vector: vector_handle,
                        pattern,
                    });
                    Ok(ExprVal::value(
                        handle,
                        SemType::Vector {
                            size: count,
                            element: *element,
                        },
                    ))
                }
            }
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "member access on a value that is not a struct or vector",
                span,
            )),
        }
    }

    fn struct_member_index(&self, struct_index: usize, name: &str) -> Option<usize> {
        if struct_index >= self.sem.structs.len() {
            return None;
        }
        let info = &self.sem.structs[struct_index];
        let mut i: usize = 0;
        while i < info.members.len() {
            if info.members[i].name.as_str() == name {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

fn swizzle_component_from_byte(byte: u8) -> Option<ir::SwizzleComponent> {
    match byte {
        b'x' | b'r' => Some(ir::SwizzleComponent::X),
        b'y' | b'g' => Some(ir::SwizzleComponent::Y),
        b'z' | b'b' => Some(ir::SwizzleComponent::Z),
        b'w' | b'a' => Some(ir::SwizzleComponent::W),
        _ => None,
    }
}

// ===========================================================================
// Call lowering: user functions, builtins, constructors
// ===========================================================================

impl<'a> Lowerer<'a> {
    fn lower_call_arguments(
        &mut self,
        ctx: &mut ExprCtx,
        info: &FunctionInfo,
        args: &[Expr],
        span: Span,
    ) -> Result<Vec<ir::ExpressionHandle>, LowerError> {
        if args.len() != info.params.len() {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "call argument count does not match the function signature",
                span,
            ));
        }
        let mut handles: Vec<ir::ExpressionHandle> = Vec::new();
        let mut i: usize = 0;
        while i < args.len() {
            let value = self.lower_value(ctx, &args[i], Some(&info.params[i].ty))?;
            let value = self.ensure_assignable(ctx, value, &info.params[i].ty, args[i].span)?;
            handles.push(value.handle);
            i += 1;
        }
        Ok(handles)
    }

    fn lower_user_call(
        &mut self,
        ctx: &mut ExprCtx,
        fn_index: usize,
        info: &FunctionInfo,
        args: &[Expr],
        span: Span,
    ) -> Result<Option<ExprVal>, LowerError> {
        let function_handle = match self.function_handles[fn_index] {
            Some(h) => h,
            None => {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "callee is not a helper function in the IR function arena",
                    span,
                ))
            }
        };
        let argument_handles = self.lower_call_arguments(ctx, info, args, span)?;
        match &info.result {
            Some(result_ty) => {
                let concrete = concretize_type(result_ty);
                let _ = self.lower_sem_type(ctx.module, &concrete)?;
                let result_handle = ctx.add_expr(ir::Expression::CallResult(function_handle));
                ctx.push_pending(
                    ir::Statement::Call {
                        function: function_handle,
                        arguments: argument_handles,
                        result: Some(result_handle),
                    },
                    span,
                )?;
                Ok(Some(ExprVal::value(result_handle, concrete)))
            }
            None => {
                ctx.push_pending(
                    ir::Statement::Call {
                        function: function_handle,
                        arguments: argument_handles,
                        result: None,
                    },
                    span,
                )?;
                Ok(None)
            }
        }
    }

    fn lower_call(
        &mut self,
        ctx: &mut ExprCtx,
        callee: &Expr,
        args: &[Expr],
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let callee_core = unwrap_parens(callee);
        let name: &str;
        let template_args: &[TemplateArg];
        match &callee_core.kind {
            ExprKind::Ident {
                name: ident_name,
                template_args: args_template,
                ..
            } => {
                name = ident_name.as_str();
                template_args = args_template.as_slice();
            }
            _ => {
                return Err(error(
                    LowerErrorKind::UnsupportedExpression,
                    "unsupported call callee expression",
                    callee.span,
                ))
            }
        }
        if let Some(fn_index) = self.lookup_function_index(name) {
            let info = self.sem.functions[fn_index].clone();
            if info.stage.is_none() {
                match self.lower_user_call(ctx, fn_index, &info, args, span)? {
                    Some(value) => return Ok(value),
                    None => {
                        return Err(error(
                            LowerErrorKind::UnsupportedExpression,
                            "void function call used as a value",
                            span,
                        ))
                    }
                }
            }
        }
        if name == "select" {
            return self.lower_select_call(ctx, args, expected, span);
        }
        if name == "bitcast" {
            return self.lower_bitcast_call(ctx, template_args, args, span);
        }
        if name == "arrayLength" {
            return self.lower_array_length_call(ctx, args, span);
        }
        if name == "workgroupUniformLoad" {
            return self.lower_workgroup_uniform_load(ctx, args, span);
        }
        if is_atomic_builtin(name) {
            return self.lower_atomic_expr(ctx, name, args, span);
        }
        if is_texture_builtin(name) {
            if name == "textureStore" {
                return Err(error(
                    LowerErrorKind::UnsupportedExpression,
                    "textureStore is a statement and cannot be used as a value",
                    span,
                ));
            }
            return self.lower_texture_expr(ctx, name, args, span);
        }
        if is_derivative_builtin(name) {
            return self.lower_derivative_call(ctx, name, args, expected, span);
        }
        if let Some(fun) = relational_info(name) {
            return self.lower_relational_call(ctx, fun, args, span);
        }
        if let Some(pair) = math_builtin(name) {
            return self.lower_math_call(ctx, pair.0, pair.1, args, span);
        }
        if is_statement_only_builtin(name) {
            return Err(error(
                LowerErrorKind::UnsupportedExpression,
                "statement-only builtin used as a value",
                span,
            ));
        }
        self.lower_constructor_call(ctx, name, template_args, args, expected, span)
    }

    fn lower_select_call(
        &mut self,
        ctx: &mut ExprCtx,
        args: &[Expr],
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if args.len() != 3 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "select expects three arguments",
                span,
            ));
        }
        // WGSL `select(f, t, cond)` yields `t` when `cond` is true, so the
        // IR's `accept` operand is the second argument and `reject` is the
        // first.
        let reject = self.lower_value(ctx, &args[0], expected)?;
        let accept = self.lower_value(ctx, &args[1], Some(&reject.ty))?;
        let (accept, reject, ty) = self.unify_same_shape(ctx, accept, reject, span)?;
        let condition = self.lower_value(ctx, &args[2], None)?;
        if !sem_type_bool_shape(&condition.ty) {
            return Err(error(
                LowerErrorKind::TypeMismatch,
                "select condition must be a bool scalar or vector",
                args[2].span,
            ));
        }
        let abstract_origin = accept.abstract_origin && reject.abstract_origin;
        let handle = ctx.add_expr(ir::Expression::Select {
            condition: condition.handle,
            accept: accept.handle,
            reject: reject.handle,
        });
        let mut value = ExprVal::value(handle, ty);
        value.abstract_origin = abstract_origin;
        Ok(value)
    }

    fn lower_bitcast_call(
        &mut self,
        ctx: &mut ExprCtx,
        template_args: &[TemplateArg],
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if template_args.len() != 1 || args.len() != 1 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "bitcast expects one template type and one argument",
                span,
            ));
        }
        let target_ast = match &template_args[0] {
            TemplateArg::Type(ty) => ty,
            _ => {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "bitcast's template argument must be a type",
                    span,
                ))
            }
        };
        let env = ctx.const_env_clone(&self.base_env);
        let target = concretize_type(&self.resolve_ast_type(&env, target_ast)?);
        let value = self.lower_value(ctx, &args[0], None)?;
        let ty_handle = self.lower_sem_type(ctx.module, &target)?;
        let handle = ctx.add_expr(ir::Expression::Bitcast {
            expr: value.handle,
            ty: ty_handle,
        });
        Ok(ExprVal::value(handle, target))
    }

    fn lower_array_length_call(
        &mut self,
        ctx: &mut ExprCtx,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if args.len() != 1 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "arrayLength expects one argument",
                span,
            ));
        }
        let pointer = self.lower_value(ctx, &args[0], None)?;
        let target = match &pointer.ty {
            SemType::Pointer { target, .. } => (**target).clone(),
            _ => {
                return Err(error(
                    LowerErrorKind::TypeMismatch,
                    "arrayLength expects a pointer to a runtime-sized array",
                    args[0].span,
                ))
            }
        };
        match &target {
            SemType::Array {
                size: SemArraySize::Runtime,
                ..
            } => {}
            _ => {
                return Err(error(
                    LowerErrorKind::TypeMismatch,
                    "arrayLength expects a pointer to a runtime-sized array",
                    args[0].span,
                ))
            }
        }
        let handle = ctx.add_expr(ir::Expression::ArrayLength(pointer.handle));
        Ok(ExprVal::value(handle, sem_type_u32_scalar()))
    }

    fn lower_workgroup_uniform_load(
        &mut self,
        ctx: &mut ExprCtx,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if args.len() != 1 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "workgroupUniformLoad expects one argument",
                span,
            ));
        }
        let pointer = self.lower_value(ctx, &args[0], None)?;
        let target = match &pointer.ty {
            SemType::Pointer { target, .. } => (**target).clone(),
            _ => {
                return Err(error(
                    LowerErrorKind::TypeMismatch,
                    "workgroupUniformLoad expects a pointer",
                    args[0].span,
                ))
            }
        };
        let ty_handle = self.lower_sem_type(ctx.module, &target)?;
        let result = ctx.add_expr(ir::Expression::WorkGroupUniformLoadResult {
            ty: ty_handle,
        });
        ctx.push_pending(
            ir::Statement::WorkGroupUniformLoad {
                pointer: pointer.handle,
                result,
            },
            span,
        )?;
        Ok(ExprVal::value(result, target))
    }

    fn atomic_scalar_from_pointer(ty: &SemType, span: Span) -> Result<ScalarType, LowerError> {
        match ty {
            SemType::Pointer { target, .. } => match target.as_ref() {
                SemType::Atomic(scalar) => Ok(*scalar),
                _ => Err(error(
                    LowerErrorKind::TypeMismatch,
                    "atomic builtin expects a pointer to an atomic value",
                    span,
                )),
            },
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "atomic builtin expects a pointer argument",
                span,
            )),
        }
    }

    fn lower_atomic_expr(
        &mut self,
        ctx: &mut ExprCtx,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if name == "atomicLoad" {
            if args.len() != 1 {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "atomicLoad expects one argument",
                    span,
                ));
            }
            let pointer = self.lower_value(ctx, &args[0], None)?;
            let scalar = Self::atomic_scalar_from_pointer(&pointer.ty, args[0].span)?;
            let handle = ctx.add_expr(ir::Expression::Load {
                pointer: pointer.handle,
            });
            return Ok(ExprVal::value(handle, SemType::Scalar(scalar)));
        }
        if name == "atomicStore" {
            return Err(error(
                LowerErrorKind::UnsupportedExpression,
                "atomicStore is a statement and cannot be used as a value",
                span,
            ));
        }
        if name == "atomicCompareExchangeWeak" {
            return Err(error(
                LowerErrorKind::UnsupportedBuiltin,
                "atomicCompareExchangeWeak is not supported (its result is a synthesized struct)",
                span,
            ));
        }
        let fun = match name {
            "atomicAdd" => ir::AtomicFunction::Add,
            "atomicSub" => ir::AtomicFunction::Subtract,
            "atomicMax" => ir::AtomicFunction::Max,
            "atomicMin" => ir::AtomicFunction::Min,
            "atomicAnd" => ir::AtomicFunction::And,
            "atomicOr" => ir::AtomicFunction::InclusiveOr,
            "atomicXor" => ir::AtomicFunction::ExclusiveOr,
            "atomicExchange" => ir::AtomicFunction::Exchange { compare: None },
            _ => {
                return Err(error_text(
                    LowerErrorKind::UnsupportedBuiltin,
                    message_with_name("unsupported atomic builtin `", name, "`"),
                    span,
                ))
            }
        };
        if args.len() != 2 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "atomic read-modify-write expects two arguments",
                span,
            ));
        }
        let pointer = self.lower_value(ctx, &args[0], None)?;
        let scalar = Self::atomic_scalar_from_pointer(&pointer.ty, args[0].span)?;
        let value_ty = SemType::Scalar(scalar);
        let value = self.lower_value(ctx, &args[1], Some(&value_ty))?;
        let value = self.ensure_assignable(ctx, value, &value_ty, args[1].span)?;
        let result_ty_handle = self.lower_sem_type(ctx.module, &value_ty)?;
        let result = ctx.add_expr(ir::Expression::AtomicResult {
            ty: result_ty_handle,
            comparison: false,
        });
        ctx.push_pending(
            ir::Statement::Atomic {
                pointer: pointer.handle,
                fun,
                value: value.handle,
                result: Some(result),
            },
            span,
        )?;
        Ok(ExprVal::value(result, value_ty))
    }

    fn lower_derivative_call(
        &mut self,
        ctx: &mut ExprCtx,
        name: &str,
        args: &[Expr],
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if args.len() != 1 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "derivative builtin expects one argument",
                span,
            ));
        }
        let pair = match derivative_info(name) {
            Some(p) => p,
            None => {
                return Err(error_text(
                    LowerErrorKind::UnsupportedBuiltin,
                    message_with_name("unsupported derivative builtin `", name, "`"),
                    span,
                ))
            }
        };
        let value = self.lower_value(ctx, &args[0], expected)?;
        let ty = value.ty.clone();
        let handle = ctx.add_expr(ir::Expression::Derivative {
            axis: pair.0,
            ctrl: pair.1,
            expr: value.handle,
        });
        Ok(ExprVal::value(handle, ty))
    }

    fn lower_relational_call(
        &mut self,
        ctx: &mut ExprCtx,
        fun: ir::RelationalFunction,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if args.len() != 1 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "relational builtin expects one argument",
                span,
            ));
        }
        let value = self.lower_value(ctx, &args[0], None)?;
        let result_ty = match fun {
            ir::RelationalFunction::All | ir::RelationalFunction::Any => sem_type_bool_scalar(),
            ir::RelationalFunction::IsNan | ir::RelationalFunction::IsInf => match &value.ty {
                SemType::Scalar(_) => sem_type_bool_scalar(),
                SemType::Vector { size, .. } => SemType::Vector {
                    size: *size,
                    element: ScalarType::Bool,
                },
                _ => {
                    return Err(error(
                        LowerErrorKind::TypeMismatch,
                        "isNan/isInf expect a scalar or vector argument",
                        args[0].span,
                    ))
                }
            },
        };
        let handle = ctx.add_expr(ir::Expression::Relational {
            fun,
            argument: value.handle,
        });
        Ok(ExprVal::value(handle, result_ty))
    }

    fn lower_math_call(
        &mut self,
        ctx: &mut ExprCtx,
        fun: ir::MathFunction,
        arity: u8,
        args: &[Expr],
        _span: Span,
    ) -> Result<ExprVal, LowerError> {
        let span = _span;
        if args.len() != arity as usize {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "math builtin called with the wrong number of arguments",
                span,
            ));
        }
        let mut values: Vec<ExprVal> = Vec::new();
        let mut i: usize = 0;
        while i < args.len() {
            let hint: Option<SemType> = if i == 0 {
                None
            } else {
                match fun {
                    ir::MathFunction::Ldexp if i == 1 => {
                        let first_ty = &values[0].ty;
                        match first_ty {
                            SemType::Vector { size, .. } => Some(SemType::Vector {
                                size: *size,
                                element: ScalarType::I32,
                            }),
                            _ => Some(sem_type_i32_scalar()),
                        }
                    }
                    ir::MathFunction::ExtractBits if i >= 1 => {
                        let first_ty = &values[0].ty;
                        match first_ty {
                            SemType::Vector { size, .. } => Some(SemType::Vector {
                                size: *size,
                                element: ScalarType::U32,
                            }),
                            _ => Some(sem_type_u32_scalar()),
                        }
                    }
                    ir::MathFunction::InsertBits if i == 1 => Some(values[0].ty.clone()),
                    ir::MathFunction::InsertBits if i >= 2 => {
                        let first_ty = &values[0].ty;
                        match first_ty {
                            SemType::Vector { size, .. } => Some(SemType::Vector {
                                size: *size,
                                element: ScalarType::U32,
                            }),
                            _ => Some(sem_type_u32_scalar()),
                        }
                    }
                    ir::MathFunction::Refract if i == 2 => match sem_type_scalar(&values[0].ty) {
                        Some(s) => Some(SemType::Scalar(s)),
                        None => None,
                    },
                    _ => Some(values[0].ty.clone()),
                }
            };
            let value = self.lower_value(ctx, &args[i], hint.as_ref())?;
            values.push(value);
            i += 1;
        }
        let result_ty = self.math_result_type(fun, &values, span)?;
        let mut arg1: Option<ir::ExpressionHandle> = None;
        let mut arg2: Option<ir::ExpressionHandle> = None;
        let mut arg3: Option<ir::ExpressionHandle> = None;
        if values.len() >= 2 {
            arg1 = Some(values[1].handle);
        }
        if values.len() >= 3 {
            arg2 = Some(values[2].handle);
        }
        if values.len() >= 4 {
            arg3 = Some(values[3].handle);
        }
        let abstract_origin = values[0].abstract_origin && values[0].ty == result_ty;
        let handle = ctx.add_expr(ir::Expression::Math {
            fun,
            arg: values[0].handle,
            arg1,
            arg2,
            arg3,
        });
        let mut value = ExprVal::value(handle, result_ty);
        value.abstract_origin = abstract_origin;
        Ok(value)
    }

    fn math_result_type(
        &self,
        fun: ir::MathFunction,
        values: &[ExprVal],
        span: Span,
    ) -> Result<SemType, LowerError> {
        if values.len() == 0 {
            return Err(error(
                LowerErrorKind::Internal,
                "math builtin has no arguments",
                span,
            ));
        }
        match fun {
            ir::MathFunction::Dot
            | ir::MathFunction::Length
            | ir::MathFunction::Distance
            | ir::MathFunction::Determinant => match sem_type_scalar(&values[0].ty) {
                Some(s) => Ok(SemType::Scalar(s)),
                None => Err(error(
                    LowerErrorKind::TypeMismatch,
                    "math builtin argument has no scalar element",
                    span,
                )),
            },
            ir::MathFunction::Dot4I8Packed => Ok(sem_type_i32_scalar()),
            ir::MathFunction::Dot4U8Packed => Ok(sem_type_u32_scalar()),
            ir::MathFunction::Outer => {
                let first = match &values[0].ty {
                    SemType::Vector { size, element } => (*size, *element),
                    _ => {
                        return Err(error(
                            LowerErrorKind::TypeMismatch,
                            "outer expects vector arguments",
                            span,
                        ))
                    }
                };
                let second = if values.len() >= 2 {
                    match &values[1].ty {
                        SemType::Vector { size, .. } => *size,
                        _ => {
                            return Err(error(
                                LowerErrorKind::TypeMismatch,
                                "outer expects vector arguments",
                                span,
                            ))
                        }
                    }
                } else {
                    first.0
                };
                Ok(SemType::Matrix {
                    columns: second,
                    rows: first.0,
                    element: first.1,
                })
            }
            ir::MathFunction::Transpose => match &values[0].ty {
                SemType::Matrix {
                    columns,
                    rows,
                    element,
                } => Ok(SemType::Matrix {
                    columns: *rows,
                    rows: *columns,
                    element: *element,
                }),
                _ => Err(error(
                    LowerErrorKind::TypeMismatch,
                    "transpose expects a matrix argument",
                    span,
                )),
            },
            ir::MathFunction::Inverse => Ok(values[0].ty.clone()),
            ir::MathFunction::Pack4x8snorm
            | ir::MathFunction::Pack4x8unorm
            | ir::MathFunction::Pack2x16snorm
            | ir::MathFunction::Pack2x16unorm
            | ir::MathFunction::Pack2x16float
            | ir::MathFunction::Pack4xI8
            | ir::MathFunction::Pack4xU8
            | ir::MathFunction::Pack4xI8Clamp
            | ir::MathFunction::Pack4xU8Clamp => Ok(sem_type_u32_scalar()),
            ir::MathFunction::Unpack4x8snorm
            | ir::MathFunction::Unpack4x8unorm
            | ir::MathFunction::Unpack2x16snorm
            | ir::MathFunction::Unpack2x16unorm
            | ir::MathFunction::Unpack2x16float => {
                let size: u8 = match fun {
                    ir::MathFunction::Unpack4x8snorm
                    | ir::MathFunction::Unpack4x8unorm => 4,
                    _ => 2,
                };
                Ok(SemType::Vector {
                    size,
                    element: ScalarType::F32,
                })
            }
            ir::MathFunction::Unpack4xI8 => Ok(SemType::Vector {
                size: 4,
                element: ScalarType::I32,
            }),
            ir::MathFunction::Unpack4xU8 => Ok(SemType::Vector {
                size: 4,
                element: ScalarType::U32,
            }),
            ir::MathFunction::Step => {
                if values.len() >= 2 {
                    Ok(values[1].ty.clone())
                } else {
                    Ok(values[0].ty.clone())
                }
            }
            ir::MathFunction::SmoothStep => {
                if values.len() >= 3 {
                    Ok(values[2].ty.clone())
                } else {
                    Ok(values[0].ty.clone())
                }
            }
            _ => Ok(values[0].ty.clone()),
        }
    }
}

fn scalar_type_from_ctor_name(name: &str) -> Option<ScalarType> {
    match name {
        "bool" => Some(ScalarType::Bool),
        "i32" => Some(ScalarType::I32),
        "u32" => Some(ScalarType::U32),
        "f16" => Some(ScalarType::F16),
        "f32" => Some(ScalarType::F32),
        "f64" => Some(ScalarType::F64),
        "i64" => Some(ScalarType::I64),
        "u64" => Some(ScalarType::U64),
        _ => None,
    }
}

fn vector_ctor_size(name: &str) -> Option<u8> {
    match name {
        "vec2" => Some(2),
        "vec3" => Some(3),
        "vec4" => Some(4),
        _ => None,
    }
}

fn matrix_ctor_dims(name: &str) -> Option<(u8, u8)> {
    let bytes = name.as_bytes();
    if bytes.len() != 6 {
        return None;
    }
    if bytes[0] != b'm' || bytes[1] != b'a' || bytes[2] != b't' || bytes[4] != b'x' {
        return None;
    }
    let columns = bytes[3];
    let rows = bytes[5];
    if columns < b'2' || columns > b'4' || rows < b'2' || rows > b'4' {
        return None;
    }
    Some((columns - b'0', rows - b'0'))
}

// ===========================================================================
// Texture builtins
// ===========================================================================

fn scalar_kind_for_image(scalar: ScalarType) -> ir::ScalarKind {
    match scalar {
        ScalarType::I32 | ScalarType::I64 => ir::ScalarKind::Sint,
        ScalarType::U32 | ScalarType::U64 => ir::ScalarKind::Uint,
        _ => ir::ScalarKind::Float,
    }
}

fn scalar_type_for_image_kind(kind: ir::ScalarKind) -> ScalarType {
    match kind {
        ir::ScalarKind::Sint => ScalarType::I32,
        ir::ScalarKind::Uint => ScalarType::U32,
        _ => ScalarType::F32,
    }
}

fn texture_dimension(texture: &sem::TextureType) -> Option<ir::ImageDimension> {
    image_dim_from_name(texture.name.as_str())
}

fn texture_sample_coord_type(texture: &sem::TextureType) -> SemType {
    match texture_dimension(texture) {
        Some(ir::ImageDimension::D1) => sem_type_f32_scalar(),
        Some(ir::ImageDimension::D3) => sem_type_vec(3, ScalarType::F32),
        Some(ir::ImageDimension::Cube) => sem_type_vec(3, ScalarType::F32),
        _ => sem_type_vec(2, ScalarType::F32),
    }
}

fn texture_offset_type(texture: &sem::TextureType) -> Option<SemType> {
    match texture_dimension(texture) {
        Some(ir::ImageDimension::D2) => Some(sem_type_vec(2, ScalarType::I32)),
        Some(ir::ImageDimension::D3) => Some(sem_type_vec(3, ScalarType::I32)),
        _ => None,
    }
}

fn texture_texel_scalar_type(texture: &sem::TextureType) -> ScalarType {
    match &texture.kind {
        sem::TextureKind::Sampled | sem::TextureKind::Multisampled => match texture.texel {
            Some(s) => s,
            None => ScalarType::F32,
        },
        sem::TextureKind::Storage => match &texture.format {
            Some(name) => match ir::StorageFormat::from_wgsl_name(name.as_str()) {
                Some(format) => storage_format_texel_scalar(format),
                None => ScalarType::F32,
            },
            None => ScalarType::F32,
        },
        _ => ScalarType::F32,
    }
}

impl<'a> Lowerer<'a> {
    fn texture_type_of(&self, value: &ExprVal, span: Span) -> Result<sem::TextureType, LowerError> {
        match &value.ty {
            SemType::Texture(texture) => Ok(texture.clone()),
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "texture builtin expects a texture argument",
                span,
            )),
        }
    }

    fn texture_result_value_type(
        &self,
        texture: &sem::TextureType,
        gather: bool,
        _span: Span,
    ) -> Result<SemType, LowerError> {
        match &texture.kind {
            sem::TextureKind::Sampled | sem::TextureKind::Multisampled => {
                Ok(SemType::Vector {
                    size: 4,
                    element: scalar_type_for_image_kind(scalar_kind_for_image(
                        texture_texel_scalar_type(texture),
                    )),
                })
            }
            sem::TextureKind::Depth | sem::TextureKind::DepthMultisampled => {
                if gather {
                    Ok(SemType::Vector {
                        size: 4,
                        element: ScalarType::F32,
                    })
                } else {
                    Ok(sem_type_f32_scalar())
                }
            }
            sem::TextureKind::External => Ok(SemType::Vector {
                size: 4,
                element: ScalarType::F32,
            }),
            sem::TextureKind::Storage => Ok(SemType::Vector {
                size: 4,
                element: texture_texel_scalar_type(texture),
            }),
        }
    }

    fn lower_texture_expr(
        &mut self,
        ctx: &mut ExprCtx,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        match name {
            "textureDimensions" => self.lower_texture_dimensions(ctx, args, span),
            "textureNumLevels" => self.lower_texture_query(ctx, args, ir::ImageQuery::NumLevels, span),
            "textureNumLayers" => self.lower_texture_query(ctx, args, ir::ImageQuery::NumLayers, span),
            "textureNumSamples" => {
                self.lower_texture_query(ctx, args, ir::ImageQuery::NumSamples, span)
            }
            "textureLoad" => self.lower_texture_load(ctx, args, span),
            _ => self.lower_texture_sample(ctx, name, args, span),
        }
    }

    fn lower_texture_dimensions(
        &mut self,
        ctx: &mut ExprCtx,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if args.len() < 1 || args.len() > 2 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "textureDimensions expects one or two arguments",
                span,
            ));
        }
        let image = self.lower_value(ctx, &args[0], None)?;
        let texture = self.texture_type_of(&image, args[0].span)?;
        let mut level: Option<ir::ExpressionHandle> = None;
        if args.len() == 2 {
            let value = self.lower_value(ctx, &args[1], None)?;
            level = Some(value.handle);
        }
        let handle = ctx.add_expr(ir::Expression::ImageQuery {
            image: image.handle,
            query: ir::ImageQuery::Size { level },
        });
        let ty = match texture_dimension(&texture) {
            Some(ir::ImageDimension::D1) => sem_type_u32_scalar(),
            Some(ir::ImageDimension::D3) => sem_type_vec(3, ScalarType::U32),
            _ => sem_type_vec(2, ScalarType::U32),
        };
        Ok(ExprVal::value(handle, ty))
    }

    fn lower_texture_query(
        &mut self,
        ctx: &mut ExprCtx,
        args: &[Expr],
        query: ir::ImageQuery,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if args.len() != 1 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "texture query expects one argument",
                span,
            ));
        }
        let image = self.lower_value(ctx, &args[0], None)?;
        let texture = self.texture_type_of(&image, args[0].span)?;
        match &query {
            ir::ImageQuery::NumLayers => {
                if !texture.is_array() {
                    return Err(error(
                        LowerErrorKind::TypeMismatch,
                        "textureNumLayers requires an arrayed texture",
                        span,
                    ));
                }
            }
            _ => {}
        }
        let handle = ctx.add_expr(ir::Expression::ImageQuery {
            image: image.handle,
            query,
        });
        Ok(ExprVal::value(handle, sem_type_u32_scalar()))
    }

    fn lower_texture_load(
        &mut self,
        ctx: &mut ExprCtx,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if args.len() < 2 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "textureLoad expects at least an image and a coordinate",
                span,
            ));
        }
        let image = self.lower_value(ctx, &args[0], None)?;
        let texture = self.texture_type_of(&image, args[0].span)?;
        let coordinate = self.lower_value(ctx, &args[1], None)?;
        let arrayed = texture.is_array();
        let multisampled = texture.is_multisampled();
        let storage = texture.kind == sem::TextureKind::Storage;
        let external = texture.kind == sem::TextureKind::External;
        let mut pos: usize = 2;
        let mut array_index: Option<ir::ExpressionHandle> = None;
        let mut sample: Option<ir::ExpressionHandle> = None;
        let mut level: Option<ir::ExpressionHandle> = None;
        if arrayed {
            if pos >= args.len() {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "arrayed textureLoad is missing the array index",
                    span,
                ));
            }
            let value = self.lower_value(ctx, &args[pos], None)?;
            array_index = Some(value.handle);
            pos += 1;
        }
        if multisampled {
            if pos >= args.len() {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "multisampled textureLoad is missing the sample index",
                    span,
                ));
            }
            let value = self.lower_value(ctx, &args[pos], None)?;
            sample = Some(value.handle);
            pos += 1;
        } else if !storage && !external {
            if pos >= args.len() {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "textureLoad is missing the mip level",
                    span,
                ));
            }
            let value = self.lower_value(ctx, &args[pos], None)?;
            level = Some(value.handle);
            pos += 1;
        }
        if pos != args.len() {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "textureLoad received an unexpected number of arguments",
                span,
            ));
        }
        let handle = ctx.add_expr(ir::Expression::ImageLoad {
            image: image.handle,
            coordinate: coordinate.handle,
            array_index,
            sample,
            level,
        });
        let ty = self.texture_result_value_type(&texture, false, span)?;
        Ok(ExprVal::value(handle, ty))
    }

    fn lower_texture_sample(
        &mut self,
        ctx: &mut ExprCtx,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let mode: usize = match name {
            "textureSample" => 0,
            "textureSampleLevel" => 1,
            "textureSampleBias" => 2,
            "textureSampleGrad" => 3,
            "textureSampleCompare" => 4,
            "textureSampleCompareLevel" => 5,
            "textureSampleBaseClampToEdge" => 6,
            "textureGather" => 7,
            "textureGatherCompare" => 8,
            _ => {
                return Err(error_text(
                    LowerErrorKind::UnsupportedBuiltin,
                    message_with_name("unsupported texture builtin `", name, "`"),
                    span,
                ))
            }
        };
        let base_args: usize = match mode {
            0 | 6 => 3,
            3 => 5,
            _ => 4,
        };
        if args.len() < base_args {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "texture sampling builtin received too few arguments",
                span,
            ));
        }
        let image_pos: usize = if mode == 7 { 1 } else { 0 };
        let sampler_pos: usize = if mode == 7 { 2 } else { 1 };
        let coords_pos: usize = if mode == 7 { 3 } else { 2 };
        let image = self.lower_value(ctx, &args[image_pos], None)?;
        let texture = self.texture_type_of(&image, args[image_pos].span)?;
        let sampler = self.lower_value(ctx, &args[sampler_pos], None)?;
        let coord_ty = texture_sample_coord_type(&texture);
        let coordinate = self.lower_value(ctx, &args[coords_pos], Some(&coord_ty))?;
        let f32_ty = sem_type_f32_scalar();
        let mut level = ir::SampleLevel::Auto;
        let mut depth_ref: Option<ir::ExpressionHandle> = None;
        let mut gather: Option<ir::SwizzleComponent> = None;
        match mode {
            0 => {}
            1 => {
                let value = self.lower_value(ctx, &args[3], Some(&f32_ty))?;
                level = ir::SampleLevel::Exact(value.handle);
            }
            2 => {
                let value = self.lower_value(ctx, &args[3], Some(&f32_ty))?;
                level = ir::SampleLevel::Bias(value.handle);
            }
            3 => {
                let x = self.lower_value(ctx, &args[3], Some(&coord_ty))?;
                let y = self.lower_value(ctx, &args[4], Some(&coord_ty))?;
                level = ir::SampleLevel::Gradient {
                    x: x.handle,
                    y: y.handle,
                };
            }
            4 => {
                let value = self.lower_value(ctx, &args[3], Some(&f32_ty))?;
                depth_ref = Some(value.handle);
            }
            5 => {
                let value = self.lower_value(ctx, &args[3], Some(&f32_ty))?;
                depth_ref = Some(value.handle);
                level = ir::SampleLevel::Zero;
            }
            6 => {
                // `textureSampleBaseClampToEdge` is a level-zero sample with
                // edge clamping (naga requires `SampleLevel::Zero` here).
                level = ir::SampleLevel::Zero;
            }
            7 => {
                let component = self.eval_const_u32(&args[0])?;
                if component > 3 {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "textureGather component must be 0, 1, 2 or 3",
                        args[0].span,
                    ));
                }
                gather = ir::SwizzleComponent::from_index(component as usize);
                level = ir::SampleLevel::Zero;
            }
            8 => {
                let value = self.lower_value(ctx, &args[3], Some(&f32_ty))?;
                depth_ref = Some(value.handle);
                gather = Some(ir::SwizzleComponent::X);
                level = ir::SampleLevel::Zero;
            }
            _ => {}
        }
        let mut pos = base_args;
        let mut array_index: Option<ir::ExpressionHandle> = None;
        let mut offset: Option<ir::ExpressionHandle> = None;
        if texture.is_array() && pos < args.len() {
            let value = self.lower_value(ctx, &args[pos], None)?;
            array_index = Some(value.handle);
            pos += 1;
        }
        if pos < args.len() {
            let offset_ty = texture_offset_type(&texture);
            let value = self.lower_value(ctx, &args[pos], offset_ty.as_ref())?;
            offset = Some(value.handle);
            pos += 1;
        }
        if pos != args.len() {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "texture sampling builtin received an unexpected number of arguments",
                span,
            ));
        }
        let clamp_to_edge = mode == 6;
        let handle = ctx.add_expr(ir::Expression::ImageSample {
            image: image.handle,
            sampler: sampler.handle,
            gather,
            coordinate: coordinate.handle,
            array_index,
            offset,
            level,
            depth_ref,
            clamp_to_edge,
        });
        let ty = self.texture_result_value_type(&texture, gather.is_some(), span)?;
        Ok(ExprVal::value(handle, ty))
    }

    fn lower_texture_store(
        &mut self,
        ctx: &mut ExprCtx,
        args: &[Expr],
        span: Span,
    ) -> Result<(), LowerError> {
        if args.len() < 3 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "textureStore expects an image, a coordinate and a value",
                span,
            ));
        }
        let image = self.lower_value(ctx, &args[0], None)?;
        let texture = self.texture_type_of(&image, args[0].span)?;
        let coordinate = self.lower_value(ctx, &args[1], None)?;
        let target_ty = self.texture_result_value_type(&texture, false, span)?;
        let mut pos: usize = 2;
        let mut array_index: Option<ir::ExpressionHandle> = None;
        if texture.is_array() {
            if pos >= args.len() {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "arrayed textureStore is missing the array index",
                    span,
                ));
            }
            let value = self.lower_value(ctx, &args[pos], None)?;
            array_index = Some(value.handle);
            pos += 1;
        }
        if pos + 1 != args.len() {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "textureStore received an unexpected number of arguments",
                span,
            ));
        }
        let value = self.lower_value(ctx, &args[pos], Some(&target_ty))?;
        let value = self.ensure_assignable(ctx, value, &target_ty, args[pos].span)?;
        ctx.push_pending(
            ir::Statement::ImageStore {
                image: image.handle,
                coordinate: coordinate.handle,
                array_index,
                value: value.handle,
            },
            span,
        )?;
        Ok(())
    }
}

// ===========================================================================
// Local AST type resolution
// ===========================================================================

impl<'a> Lowerer<'a> {
    fn resolve_ast_type(
        &self,
        env: &ceval::ConstEnv,
        ty: &AstType,
    ) -> Result<SemType, LowerError> {
        match &ty.kind {
            TypeKind::Scalar(scalar) => Ok(SemType::Scalar(ScalarType::from_scalar(*scalar))),
            TypeKind::Vector { size, element } => {
                let element_ty = self.resolve_ast_type(env, element)?;
                match element_ty {
                    SemType::Scalar(s) if !s.is_abstract() => {
                        if *size < 2 || *size > 4 {
                            return Err(error(
                                LowerErrorKind::UnsupportedType,
                                "vector size must be 2, 3 or 4",
                                ty.span,
                            ));
                        }
                        Ok(SemType::Vector {
                            size: *size,
                            element: s,
                        })
                    }
                    _ => Err(error(
                        LowerErrorKind::UnsupportedType,
                        "vector element type must be a concrete scalar",
                        ty.span,
                    )),
                }
            }
            TypeKind::Matrix {
                columns,
                rows,
                element,
            } => {
                let element_ty = self.resolve_ast_type(env, element)?;
                match element_ty {
                    SemType::Scalar(s) if !s.is_abstract() => {
                        if *columns < 2
                            || *columns > 4
                            || *rows < 2
                            || *rows > 4
                        {
                            return Err(error(
                                LowerErrorKind::UnsupportedType,
                                "matrix dimensions must be in 2..=4",
                                ty.span,
                            ));
                        }
                        Ok(SemType::Matrix {
                            columns: *columns,
                            rows: *rows,
                            element: s,
                        })
                    }
                    _ => Err(error(
                        LowerErrorKind::UnsupportedType,
                        "matrix element type must be a concrete scalar",
                        ty.span,
                    )),
                }
            }
            TypeKind::Array { element, count } => {
                let element_ty = self.resolve_ast_type(env, element)?;
                let size = match count {
                    None => SemArraySize::Runtime,
                    Some(expr) => match ceval::eval_array_length_expr(expr, env) {
                        Ok(n) => SemArraySize::Fixed(n),
                        Err(_) => {
                            let _ = self.override_index_for_expr(expr, expr.span)?;
                            SemArraySize::Override
                        }
                    },
                };
                Ok(SemType::Array {
                    element: Box::new(element_ty),
                    size,
                })
            }
            TypeKind::Atomic { element } => {
                let element_ty = self.resolve_ast_type(env, element)?;
                match element_ty {
                    SemType::Scalar(s) if s.is_integer() => Ok(SemType::Atomic(s)),
                    _ => Err(error(
                        LowerErrorKind::UnsupportedType,
                        "atomic element type must be an integer scalar",
                        ty.span,
                    )),
                }
            }
            TypeKind::Pointer {
                address_space,
                target,
                access_mode,
                ..
            } => {
                let space = match SemAddressSpace::from_name(address_space.as_str()) {
                    Some(s) => s,
                    None => {
                        return Err(error(
                            LowerErrorKind::UnsupportedType,
                            "unknown address space in local pointer type",
                            ty.span,
                        ))
                    }
                };
                let target_ty = self.resolve_ast_type(env, target)?;
                let access = match access_mode {
                    Some(mode) => match AccessMode::from_name(mode.as_str()) {
                        Some(a) => a,
                        None => {
                            return Err(error(
                                LowerErrorKind::UnsupportedType,
                                "unknown access mode in local pointer type",
                                ty.span,
                            ))
                        }
                    },
                    None => space.default_access_mode(),
                };
                Ok(SemType::Pointer {
                    address_space: space,
                    target: Box::new(target_ty),
                    access,
                })
            }
            TypeKind::Named { name, .. } => {
                if let Some(alias) = self.sem.alias_by_name(name.as_str()) {
                    return Ok(concretize_type(&alias.ty));
                }
                if let Some(index) = self.lookup_struct_index(name.as_str()) {
                    return Ok(SemType::Struct(index));
                }
                match name.as_str() {
                    "sampler" => Ok(SemType::Sampler(sem::SamplerType::Sampler)),
                    "sampler_comparison" => {
                        Ok(SemType::Sampler(sem::SamplerType::Comparison))
                    }
                    _ => Err(error_text(
                        LowerErrorKind::UnsupportedType,
                        message_with_name(
                            "unsupported local type name `",
                            name.as_str(),
                            "` (handle types are only supported at module scope)",
                        ),
                        ty.span,
                    )),
                }
            }
            TypeKind::Generic { name, .. } => Err(error_text(
                LowerErrorKind::UnsupportedType,
                message_with_name(
                    "unsupported local generic type `",
                    name.as_str(),
                    "`",
                ),
                ty.span,
            )),
        }
    }
}

// ===========================================================================
// Constructors
// ===========================================================================

impl<'a> Lowerer<'a> {
    /// The common concrete scalar type of a list of scalar/vector values and
    /// whether that common type was inferred from abstract origins.
    fn common_scalar_of_vals(
        &self,
        vals: &[ExprVal],
        span: Span,
    ) -> Result<(ScalarType, bool), LowerError> {
        let mut common: Option<ScalarType> = None;
        let mut common_abstract = true;
        let mut i: usize = 0;
        while i < vals.len() {
            let scalar = match sem_type_scalar(&vals[i].ty) {
                Some(s) => s,
                None => {
                    return Err(error(
                        LowerErrorKind::TypeMismatch,
                        "constructor argument is not a numeric scalar or vector",
                        span,
                    ))
                }
            };
            let is_abstract = vals[i].abstract_origin;
            match common {
                None => {
                    common = Some(scalar);
                    common_abstract = is_abstract;
                }
                Some(current) => {
                    if current == scalar {
                        common_abstract = common_abstract && is_abstract;
                    } else if common_abstract && is_abstract {
                        if scalar.is_float() && !current.is_float() {
                            common = Some(scalar);
                        }
                    } else if common_abstract && !is_abstract {
                        common = Some(scalar);
                        common_abstract = false;
                    }
                }
            }
            i += 1;
        }
        match common {
            Some(s) => Ok((s, common_abstract)),
            None => Err(error(
                LowerErrorKind::TypeMismatch,
                "cannot infer a common scalar type for constructor arguments",
                span,
            )),
        }
    }

    fn adapt_element(
        &mut self,
        ctx: &mut ExprCtx,
        value: ExprVal,
        element: ScalarType,
        allow_concrete_conversion: bool,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        match sem_type_scalar(&value.ty) {
            Some(s) => {
                if s == element {
                    Ok(value)
                } else if (value.abstract_origin || allow_concrete_conversion)
                    && s.is_numeric()
                    && element.is_numeric()
                {
                    self.emit_as(ctx, value, element)
                } else {
                    Err(error(
                        LowerErrorKind::TypeMismatch,
                        "constructor component has an incompatible scalar type",
                        span,
                    ))
                }
            }
            None => Err(error(
                LowerErrorKind::TypeMismatch,
                "constructor component is not a numeric scalar or vector",
                span,
            )),
        }
    }

    fn flatten_value_components(
        &mut self,
        ctx: &mut ExprCtx,
        value: &ExprVal,
        span: Span,
    ) -> Result<Vec<ExprVal>, LowerError> {
        match &value.ty {
            SemType::Scalar(_) => {
                let mut single: Vec<ExprVal> = Vec::new();
                single.push(value.clone());
                Ok(single)
            }
            SemType::Vector { size, element } => {
                let count = *size;
                let mut out: Vec<ExprVal> = Vec::new();
                let mut j: u32 = 0;
                while j < count as u32 {
                    let handle = ctx.add_expr(ir::Expression::AccessIndex {
                        base: value.handle,
                        index: j,
                    });
                    out.push(ExprVal::value(handle, SemType::Scalar(*element)));
                    j += 1;
                }
                Ok(out)
            }
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "constructor argument cannot be flattened into scalar components",
                span,
            )),
        }
    }

    fn lower_scalar_constructor(
        &mut self,
        ctx: &mut ExprCtx,
        target: ScalarType,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if args.len() != 1 {
            return Err(error(
                LowerErrorKind::InvalidModule,
                "scalar constructor expects exactly one argument",
                span,
            ));
        }
        let value = self.lower_value(ctx, &args[0], None)?;
        match &value.ty {
            SemType::Scalar(existing) => {
                if *existing == target {
                    let mut out = value;
                    out.abstract_origin = false;
                    Ok(out)
                } else {
                    self.emit_as(ctx, value, target)
                }
            }
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "scalar constructor expects a scalar argument",
                args[0].span,
            )),
        }
    }

    fn lower_vector_constructor(
        &mut self,
        ctx: &mut ExprCtx,
        size: u8,
        explicit_element: Option<ScalarType>,
        args: &[Expr],
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let target_size = match vector_size(size) {
            Some(v) => v,
            None => {
                return Err(error(
                    LowerErrorKind::UnsupportedType,
                    "vector size must be 2, 3 or 4",
                    span,
                ))
            }
        };
        let mut element_hint = explicit_element;
        if element_hint.is_none() {
            if let Some(exp) = expected {
                match exp {
                    SemType::Vector {
                        size: exp_size,
                        element,
                    } if *exp_size == size => {
                        element_hint = Some(*element);
                    }
                    SemType::Scalar(s) if s.is_numeric() => {
                        element_hint = Some(*s);
                    }
                    _ => {}
                }
            }
        }
        let hint: Option<SemType> = match element_hint {
            Some(s) => Some(SemType::Scalar(s)),
            None => None,
        };
        let mut vals: Vec<ExprVal> = Vec::new();
        let mut i: usize = 0;
        while i < args.len() {
            let value = self.lower_value(ctx, &args[i], hint.as_ref())?;
            vals.push(value);
            i += 1;
        }
        if vals.len() == 0 {
            let element = element_hint.unwrap_or(ScalarType::F32);
            let target = SemType::Vector { size, element };
            let ty_handle = self.lower_sem_type(ctx.module, &target)?;
            let handle = ctx.add_expr(ir::Expression::ZeroValue(ty_handle));
            return Ok(ExprVal::value(handle, target));
        }
        let allow_concrete_conversion = element_hint.is_some();
        let element: ScalarType;
        let mut was_abstract = false;
        match element_hint {
            Some(s) => {
                element = s;
            }
            None => {
                let pair = self.common_scalar_of_vals(&vals, span)?;
                element = pair.0;
                was_abstract = pair.1;
            }
        }
        i = 0;
        while i < vals.len() {
            let value = vals[i].clone();
            vals[i] =
                self.adapt_element(ctx, value, element, allow_concrete_conversion, span)?;
            i += 1;
        }
        if vals.len() == 1 {
            let value = vals[0].clone();
            match &value.ty {
                SemType::Vector {
                    size: vs,
                    element: ve,
                } if *vs == size && *ve == element => {
                    let mut out = value;
                    out.ty = SemType::Vector { size, element };
                    out.place = None;
                    out.abstract_origin = was_abstract;
                    return Ok(out);
                }
                SemType::Scalar(s) if *s == element => {
                    let target = SemType::Vector { size, element };
                    let handle = ctx.add_expr(ir::Expression::Splat {
                        size: target_size,
                        value: value.handle,
                    });
                    let mut out = ExprVal::value(handle, target);
                    out.abstract_origin = was_abstract;
                    return Ok(out);
                }
                _ => {
                    return Err(error(
                        LowerErrorKind::TypeMismatch,
                        "vector constructor argument shape does not match the vector type",
                        span,
                    ))
                }
            }
        }
        let mut components: Vec<ir::ExpressionHandle> = Vec::new();
        i = 0;
        while i < vals.len() {
            let value = vals[i].clone();
            match &value.ty {
                SemType::Scalar(s) if *s == element => {
                    components.push(value.handle);
                }
                SemType::Vector {
                    size: _,
                    element: ve,
                } if *ve == element => {
                    let count = match sem_type_vector_size(&value.ty) {
                        Some(n) => n,
                        None => 0,
                    };
                    let mut j: u32 = 0;
                    while j < count as u32 {
                        let handle = ctx.add_expr(ir::Expression::AccessIndex {
                            base: value.handle,
                            index: j,
                        });
                        components.push(handle);
                        j += 1;
                    }
                }
                _ => {
                    return Err(error(
                        LowerErrorKind::TypeMismatch,
                        "vector constructor component has an incompatible type",
                        span,
                    ))
                }
            }
            i += 1;
        }
        if components.len() != size as usize {
            return Err(error(
                LowerErrorKind::TypeMismatch,
                "vector constructor component count does not match the vector type",
                span,
            ));
        }
        let target = SemType::Vector { size, element };
        let ty_handle = self.lower_sem_type(ctx.module, &target)?;
        let handle = ctx.add_expr(ir::Expression::Compose {
            ty: ty_handle,
            components,
        });
        let mut out = ExprVal::value(handle, target);
        out.abstract_origin = was_abstract;
        Ok(out)
    }

    fn lower_matrix_constructor(
        &mut self,
        ctx: &mut ExprCtx,
        columns: u8,
        rows: u8,
        explicit_element: Option<ScalarType>,
        args: &[Expr],
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let _ = vector_size(columns);
        let _ = vector_size(rows);
        let mut element_hint = explicit_element;
        if element_hint.is_none() {
            if let Some(exp) = expected {
                match exp {
                    SemType::Matrix {
                        columns: ec,
                        rows: er,
                        element,
                    } if *ec == columns && *er == rows => {
                        element_hint = Some(*element);
                    }
                    SemType::Scalar(s) if s.is_numeric() => {
                        element_hint = Some(*s);
                    }
                    _ => {}
                }
            }
        }
        let hint: Option<SemType> = match element_hint {
            Some(s) => Some(SemType::Scalar(s)),
            None => None,
        };
        let mut vals: Vec<ExprVal> = Vec::new();
        let mut i: usize = 0;
        while i < args.len() {
            let value = self.lower_value(ctx, &args[i], hint.as_ref())?;
            vals.push(value);
            i += 1;
        }
        if vals.len() == 0 {
            let element = element_hint.unwrap_or(ScalarType::F32);
            let target = SemType::Matrix {
                columns,
                rows,
                element,
            };
            let ty_handle = self.lower_sem_type(ctx.module, &target)?;
            let handle = ctx.add_expr(ir::Expression::ZeroValue(ty_handle));
            return Ok(ExprVal::value(handle, target));
        }
        if vals.len() == 1 {
            if let SemType::Matrix {
                columns: mc,
                rows: mr,
                element: me,
            } = &vals[0].ty
            {
                if *mc == columns && *mr == rows && *me == element_hint.unwrap_or(*me) {
                    let target = SemType::Matrix {
                        columns,
                        rows,
                        element: element_hint.unwrap_or(*me),
                    };
                    let value = vals[0].clone();
                    if let Some(target_element) = element_hint {
                        if *me == target_element {
                            let mut out = value;
                            out.ty = target;
                            out.abstract_origin = false;
                            return Ok(out);
                        }
                        return self.emit_as(ctx, value, target_element);
                    } else {
                        let mut out = value;
                        out.ty = target;
                        return Ok(out);
                    }
                }
            }
        }
        let allow_concrete_conversion = element_hint.is_some();
        let element: ScalarType;
        let mut was_abstract = false;
        match element_hint {
            Some(s) => {
                element = s;
            }
            None => {
                let pair = self.common_scalar_of_vals(&vals, span)?;
                element = pair.0;
                was_abstract = pair.1;
            }
        }
        i = 0;
        while i < vals.len() {
            let value = vals[i].clone();
            vals[i] =
                self.adapt_element(ctx, value, element, allow_concrete_conversion, span)?;
            i += 1;
        }
        let mut scalars: Vec<ir::ExpressionHandle> = Vec::new();
        i = 0;
        while i < vals.len() {
            let value = vals[i].clone();
            match &value.ty {
                SemType::Scalar(s) if *s == element => scalars.push(value.handle),
                SemType::Vector {
                    size: _,
                    element: ve,
                } if *ve == element => {
                    let count = match sem_type_vector_size(&value.ty) {
                        Some(n) => n,
                        None => 0,
                    };
                    let mut j: u32 = 0;
                    while j < count as u32 {
                        let handle = ctx.add_expr(ir::Expression::AccessIndex {
                            base: value.handle,
                            index: j,
                        });
                        scalars.push(handle);
                        j += 1;
                    }
                }
                _ => {
                    return Err(error(
                        LowerErrorKind::TypeMismatch,
                        "matrix constructor argument has an incompatible type",
                        span,
                    ))
                }
            }
            i += 1;
        }
        let expected_count = columns as usize * rows as usize;
        if scalars.len() != expected_count {
            return Err(error(
                LowerErrorKind::TypeMismatch,
                "matrix constructor component count does not match the matrix type",
                span,
            ));
        }
        let column_ty = SemType::Vector {
            size: rows,
            element,
        };
        let column_ty_handle = self.lower_sem_type(ctx.module, &column_ty)?;
        let mut column_handles: Vec<ir::ExpressionHandle> = Vec::new();
        let mut c: usize = 0;
        while c < columns as usize {
            let mut column_components: Vec<ir::ExpressionHandle> = Vec::new();
            let mut r: usize = 0;
            while r < rows as usize {
                column_components.push(scalars[c * rows as usize + r]);
                r += 1;
            }
            let col = ctx.add_expr(ir::Expression::Compose {
                ty: column_ty_handle,
                components: column_components,
            });
            column_handles.push(col);
            c += 1;
        }
        let target = SemType::Matrix {
            columns,
            rows,
            element,
        };
        let ty_handle = self.lower_sem_type(ctx.module, &target)?;
        let handle = ctx.add_expr(ir::Expression::Compose {
            ty: ty_handle,
            components: column_handles,
        });
        let mut out = ExprVal::value(handle, target);
        out.abstract_origin = was_abstract;
        Ok(out)
    }

    fn infer_array_element(
        &self,
        vals: &[ExprVal],
        span: Span,
    ) -> Result<SemType, LowerError> {
        if vals.len() == 0 {
            return Err(error(
                LowerErrorKind::TypeMismatch,
                "cannot infer an array element type without arguments",
                span,
            ));
        }
        let first = &vals[0].ty;
        let mut all_same = true;
        let mut i: usize = 1;
        while i < vals.len() {
            if !sem_types_equal(&vals[i].ty, first) {
                all_same = false;
                break;
            }
            i += 1;
        }
        if all_same {
            return Ok(first.clone());
        }
        let pair = self.common_scalar_of_vals(vals, span)?;
        match first {
            SemType::Scalar(_) => Ok(SemType::Scalar(pair.0)),
            SemType::Vector { size, .. } => Ok(SemType::Vector {
                size: *size,
                element: pair.0,
            }),
            SemType::Matrix { columns, rows, .. } => Ok(SemType::Matrix {
                columns: *columns,
                rows: *rows,
                element: pair.0,
            }),
            _ => Err(error(
                LowerErrorKind::TypeMismatch,
                "array constructor arguments do not share a common element type",
                span,
            )),
        }
    }

    fn lower_array_constructor(
        &mut self,
        ctx: &mut ExprCtx,
        template_args: &[TemplateArg],
        args: &[Expr],
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let env = ctx.const_env_clone(&self.base_env);
        let mut template_element: Option<SemType> = None;
        let mut template_count: Option<u32> = None;
        match template_args.len() {
            0 => {}
            1 => match &template_args[0] {
                TemplateArg::Type(ty) => {
                    template_element = Some(self.resolve_ast_type(&env, ty)?);
                }
                _ => {
                    return Err(error(
                        LowerErrorKind::InvalidModule,
                        "array's first template argument must be a type",
                        span,
                    ))
                }
            },
            2 => {
                match &template_args[0] {
                    TemplateArg::Type(ty) => {
                        template_element = Some(self.resolve_ast_type(&env, ty)?);
                    }
                    _ => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "array's first template argument must be a type",
                            span,
                        ))
                    }
                }
                match &template_args[1] {
                    TemplateArg::Expr(expr) => {
                        template_count = Some(self.eval_const_u32_in(&env, expr)?);
                    }
                    _ => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "array's second template argument must be a constant expression",
                            span,
                        ))
                    }
                }
            }
            _ => {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "array takes at most two template arguments",
                    span,
                ))
            }
        }
        let mut element_hint = template_element;
        let mut count_hint = template_count;
        if element_hint.is_none() {
            if let Some(SemType::Array { element, size }) = expected {
                if let SemArraySize::Fixed(n) = size {
                    if *n as usize == args.len() {
                        element_hint = Some((**element).clone());
                        if count_hint.is_none() {
                            count_hint = Some(*n);
                        }
                    }
                }
            }
        }
        let mut vals: Vec<ExprVal> = Vec::new();
        let mut i: usize = 0;
        while i < args.len() {
            let hint = element_hint.clone();
            let value = self.lower_value(ctx, &args[i], hint.as_ref())?;
            vals.push(value);
            i += 1;
        }
        if vals.len() == 0 {
            let element = match element_hint {
                Some(e) => concretize_type(&e),
                None => {
                    return Err(error(
                        LowerErrorKind::TypeMismatch,
                        "array constructor with no arguments needs an explicit element type and count",
                        span,
                    ))
                }
            };
            let count = match count_hint {
                Some(n) => n,
                None => {
                    return Err(error(
                        LowerErrorKind::TypeMismatch,
                        "array constructor with no arguments needs an explicit count",
                        span,
                    ))
                }
            };
            let target = SemType::Array {
                element: Box::new(element),
                size: SemArraySize::Fixed(count),
            };
            let ty_handle = self.lower_sem_type(ctx.module, &target)?;
            let handle = ctx.add_expr(ir::Expression::ZeroValue(ty_handle));
            return Ok(ExprVal::value(handle, target));
        }
        let element: SemType;
        match element_hint {
            Some(e) => {
                element = concretize_type(&e);
                i = 0;
                while i < vals.len() {
                    let value = vals[i].clone();
                    vals[i] = self.ensure_assignable(ctx, value, &element, args[i].span)?;
                    i += 1;
                }
            }
            None => {
                element = self.infer_array_element(&vals, span)?;
                i = 0;
                while i < vals.len() {
                    let value = vals[i].clone();
                    vals[i] = self.ensure_assignable(ctx, value, &element, args[i].span)?;
                    i += 1;
                }
            }
        }
        let count = match count_hint {
            Some(n) => n,
            None => vals.len() as u32,
        };
        if count as usize != vals.len() {
            return Err(error(
                LowerErrorKind::TypeMismatch,
                "array constructor element count does not match the array type",
                span,
            ));
        }
        let target = SemType::Array {
            element: Box::new(element),
            size: SemArraySize::Fixed(count),
        };
        let ty_handle = self.lower_sem_type(ctx.module, &target)?;
        let mut components: Vec<ir::ExpressionHandle> = Vec::new();
        i = 0;
        while i < vals.len() {
            components.push(vals[i].handle);
            i += 1;
        }
        let handle = ctx.add_expr(ir::Expression::Compose {
            ty: ty_handle,
            components,
        });
        Ok(ExprVal::value(handle, target))
    }

    fn lower_struct_constructor(
        &mut self,
        ctx: &mut ExprCtx,
        index: usize,
        args: &[Expr],
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        let sem = self.sem;
        let member_count = sem.structs[index].members.len();
        let struct_handle = self.struct_handles[index];
        let struct_ty = SemType::Struct(index);
        if args.len() == 0 {
            let handle = ctx.add_expr(ir::Expression::ZeroValue(struct_handle));
            return Ok(ExprVal::value(handle, struct_ty));
        }
        if args.len() != member_count {
            return Err(error(
                LowerErrorKind::TypeMismatch,
                "struct constructor argument count does not match the struct member count",
                span,
            ));
        }
        let mut components: Vec<ir::ExpressionHandle> = Vec::new();
        let mut i: usize = 0;
        while i < member_count {
            let member_ty = sem.structs[index].members[i].ty.clone();
            let value = self.lower_value(ctx, &args[i], Some(&member_ty))?;
            let value = self.ensure_assignable(ctx, value, &member_ty, args[i].span)?;
            components.push(value.handle);
            i += 1;
        }
        let handle = ctx.add_expr(ir::Expression::Compose {
            ty: struct_handle,
            components,
        });
        Ok(ExprVal::value(handle, struct_ty))
    }

    fn lower_constructor_call(
        &mut self,
        ctx: &mut ExprCtx,
        name: &str,
        template_args: &[TemplateArg],
        args: &[Expr],
        expected: Option<&SemType>,
        span: Span,
    ) -> Result<ExprVal, LowerError> {
        if let Some(target) = scalar_type_from_ctor_name(name) {
            if template_args.len() != 0 {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "scalar constructors take no template arguments",
                    span,
                ));
            }
            return self.lower_scalar_constructor(ctx, target, args, span);
        }
        if let Some(size) = vector_ctor_size(name) {
            let mut element: Option<ScalarType> = None;
            if template_args.len() == 1 {
                match &template_args[0] {
                    TemplateArg::Type(ty) => {
                        let env = ctx.const_env_clone(&self.base_env);
                        let resolved = self.resolve_ast_type(&env, ty)?;
                        match resolved {
                            SemType::Scalar(s) if !s.is_abstract() => element = Some(s),
                            _ => {
                                return Err(error(
                                    LowerErrorKind::InvalidModule,
                                    "vector element type must be a concrete scalar",
                                    span,
                                ))
                            }
                        }
                    }
                    _ => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "vector's template argument must be a type",
                            span,
                        ))
                    }
                }
            } else if template_args.len() > 1 {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "vector takes at most one template argument",
                    span,
                ));
            }
            return self.lower_vector_constructor(ctx, size, element, args, expected, span);
        }
        if let Some(dims) = matrix_ctor_dims(name) {
            let mut element: Option<ScalarType> = None;
            if template_args.len() == 1 {
                match &template_args[0] {
                    TemplateArg::Type(ty) => {
                        let env = ctx.const_env_clone(&self.base_env);
                        let resolved = self.resolve_ast_type(&env, ty)?;
                        match resolved {
                            SemType::Scalar(s) if !s.is_abstract() => element = Some(s),
                            _ => {
                                return Err(error(
                                    LowerErrorKind::InvalidModule,
                                    "matrix element type must be a concrete scalar",
                                    span,
                                ))
                            }
                        }
                    }
                    _ => {
                        return Err(error(
                            LowerErrorKind::InvalidModule,
                            "matrix's template argument must be a type",
                            span,
                        ))
                    }
                }
            } else if template_args.len() > 1 {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "matrix takes at most one template argument",
                    span,
                ));
            }
            return self.lower_matrix_constructor(
                ctx,
                dims.0,
                dims.1,
                element,
                args,
                expected,
                span,
            );
        }
        if name == "array" {
            return self.lower_array_constructor(ctx, template_args, args, expected, span);
        }
        if let Some(index) = self.lookup_struct_index(name) {
            if template_args.len() != 0 {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "struct constructors take no template arguments",
                    span,
                ));
            }
            return self.lower_struct_constructor(ctx, index, args, span);
        }
        if let Some(alias) = self.sem.alias_by_name(name) {
            if template_args.len() != 0 {
                return Err(error(
                    LowerErrorKind::InvalidModule,
                    "alias constructors take no template arguments",
                    span,
                ));
            }
            let target = concretize_type(&alias.ty);
            match &target {
                SemType::Scalar(s) => {
                    return self.lower_scalar_constructor(ctx, *s, args, span)
                }
                SemType::Vector { size, element } => {
                    return self.lower_vector_constructor(
                        ctx,
                        *size,
                        Some(*element),
                        args,
                        Some(&target),
                        span,
                    )
                }
                SemType::Matrix {
                    columns,
                    rows,
                    element,
                } => {
                    return self.lower_matrix_constructor(
                        ctx,
                        *columns,
                        *rows,
                        Some(*element),
                        args,
                        Some(&target),
                        span,
                    )
                }
                SemType::Struct(index) => {
                    return self.lower_struct_constructor(ctx, *index, args, span)
                }
                SemType::Array { .. } => {
                    return self.lower_array_constructor(ctx, &[], args, Some(&target), span)
                }
                _ => {
                    return Err(error(
                        LowerErrorKind::UnsupportedType,
                        "alias target type cannot be constructed",
                        span,
                    ))
                }
            }
        }
        Err(error_text(
            LowerErrorKind::UnsupportedBuiltin,
            message_with_name("unsupported builtin or constructor `", name, "`"),
            span,
        ))
    }

    fn eval_const_u32_in(
        &self,
        env: &ceval::ConstEnv,
        expr: &Expr,
    ) -> Result<u32, LowerError> {
        match ceval::evaluate_expr(expr, env) {
            Ok(value) => match ceval_value_as_u32(&value) {
                Some(v) => Ok(v),
                None => Err(error(
                    LowerErrorKind::InvalidModule,
                    "constant expression is not a non-negative integer",
                    expr.span,
                )),
            },
            Err(_) => {
                let core = unwrap_parens(expr);
                match &core.kind {
                    ExprKind::Literal(AstLiteral::Number(number)) => {
                        match scalar_to_ir_literal_from_number(*number, ScalarType::U32) {
                            Some(ir::Literal::U32(v)) => Ok(v),
                            _ => Err(error(
                                LowerErrorKind::InvalidModule,
                                "cannot evaluate constant expression as a non-negative integer",
                                expr.span,
                            )),
                        }
                    }
                    _ => Err(error(
                        LowerErrorKind::InvalidModule,
                        "cannot evaluate constant expression as a non-negative integer",
                        expr.span,
                    )),
                }
            }
        }
    }
}
