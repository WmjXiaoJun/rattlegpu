//! IR → WGSL emission: the reverse of [`crate::wgsl_lower`].
//!
//! This module consumes a validated Naga-style [`crate::naga_ir::Module`] and
//! produces WGSL source text that can be fed back into the front end
//! ([`crate::wgsl_parser::parse_module`] → [`crate::wgsl_semantics`] →
//! [`crate::wgsl_lower`] → [`crate::naga_validate`]).
//!
//! # Entry points
//!
//! * [`emit_module`] validates the module with
//!   [`crate::naga_validate::validate_module`] (all rules, all capabilities)
//!   and emits WGSL using the default [`EmitOptions`].
//! * [`emit_module_with_options`] is the same with explicit formatting
//!   options.
//!
//! Emitting an invalid module returns [`EmitErrorKind::InvalidIr`] carrying
//! the validator's message; the emitter never indexes an arena without a
//! bounds check and never panics on malformed IR.
//!
//! # What is emitted
//!
//! * **Types**: scalars (`bool`, `i32`, `u32`, `f16`, `f32`, `f64`, `i64`,
//!   `u64`), vectors, matrices, arrays (constant, override-sized and
//!   runtime-sized), atomics, pointers (all spaces and storage access modes),
//!   named structs, textures (sampled, multisampled, depth, storage, external),
//!   samplers, comparison samplers and binding arrays. Named structs are
//!   emitted once; unnamed structs get a generated `_emit_struct_N` name.
//!   Struct member layout is preserved: `@align(n)` / `@size(n)` attributes
//!   are emitted whenever a member's stored alignment/size differs from the
//!   natural layout, and an unrepresentable layout is a clear
//!   [`EmitErrorKind::UnsupportedLayout`] error.
//! * **Module scope**: module directives (`enable ext;`, `requires ext;`,
//!   `diagnostic(severity, rule);`) in `Module::directives` order, emitted on
//!   their own lines before every declaration; `const`, `override` (with
//!   `@id(n)` when present), global `var<...>` declarations with
//!   `@group`/`@binding`, initializers and (for `private` variables)
//!   initializer expressions. Memory decorations (`@coherent` / `@volatile`)
//!   have no parseable WGSL spelling in this crate's parser subset and are
//!   reported as [`EmitErrorKind::UnsupportedMemoryDecoration`].
//! * **Functions and entry points**: helper functions, `@vertex` /
//!   `@fragment` / `@compute` entry points, `@workgroup_size` (constants and
//!   override expressions from `workgroup_size_overrides`), argument/result
//!   IO bindings (`@location`, `@builtin`, `@interpolate`, `@blend_src`,
//!   `@invariant`) either directly or on struct members, and struct member
//!   bindings.
//! * **Statements**: blocks, `if`/`else`, `switch`, `loop` with `continuing`
//!   and `break if`, `break`, `continue`, `return`, `discard`, `*p = v`,
//!   `atomicStore`, `textureStore`, `atomic*`, `workgroupUniformLoad`,
//!   barriers and helper calls.
//! * **Expressions**: literals, constants, overrides, zero values, composite
//!   constructors, `base[i]` / `base.field`, splats, swizzles, loads,
//!   unary/binary operators, `select`, derivatives, relational builtins, math
//!   builtins, `as` conversions, `bitcast`, image sample/load/query builtins
//!   and `arrayLength`.
//!
//! # Expression ordering and temporaries
//!
//! The IR has a flat expression arena and no `Emit` statement
//! (see [`crate::naga_ir`]): an expression may be used by any later
//! expression or statement of the same function, and operands always have
//! smaller handles. The emitter therefore reconstructs a three-address
//! program:
//!
//! * Non-leaf expressions are emitted as `let _emit_tN = <expr>;` declarations
//!   immediately before the first statement that needs them (in ascending
//!   handle order, which is the order in which the lowering created them).
//!   The resulting WGSL is semantically equivalent to evaluating each
//!   expression at that point. Straight-line code, `if`/`else`, and loops
//!   whose condition is computed inside the loop are textually idempotent
//!   under re-emission (`emit ⊙ lower ⊙ parse ⊙ emit == emit`).
//! * Leaves that need no temporary are inlined at every use: literals,
//!   constants, overrides, zero values, local/global variable addresses,
//!   function arguments and opaque handle values. Opaque handles (textures,
//!   samplers, binding arrays) *must* be inlined: WGSL `let` declarations
//!   cannot bind a handle type.
//! * Negative numeric literals are materialized in a temporary so that
//!   re-lowering reproduces the same expression shape; floats are written as
//!   exact hexadecimal floating-point literals (`0x1.8p+1f`) so that every
//!   finite `f16`/`f32`/`f64` bit pattern survives the round trip, including
//!   negative zero and subnormals. In module-scope initializers `i32::MIN` is
//!   written as the unsuffixed abstract literal `-2147483648` and `i64::MIN`
//!   as `-9223372036854775807li - 1li`, both of which the semantic constant
//!   evaluator folds back to the minimum value (and re-emit identically);
//!   function-body temporaries use a `bitcast` of the unsigned value instead,
//!   which keeps the temporary shape stable under re-lowering.
//! * A `let`/`var` binding is not part of the IR statement stream: named
//!   expressions are simply expression handles. The emitter does not preserve
//!   source binding names; generated names (`_emit_aN` arguments, `_emit_vN`
//!   local variables, `_emit_tN` temporaries) are derived from a pool that
//!   contains every identifier in the module, so they can never collide with
//!   a user name, a keyword or a reserved word.
//! * Local `var` declarations are reconstructed at their first direct `Store`
//!   (`var x: T;` for a zero-value store, `var x: T = expr;` otherwise). This
//!   keeps the declaration in the block where the lowering put its store, so
//!   a loop-local `var` is still re-initialized on every iteration.
//! * `CallResult`, `AtomicResult` and `WorkGroupUniformLoadResult` expressions
//!   are bound by their defining statement (`let _emit_tN = f(...);`); a use
//!   before that statement is reported as
//!   [`EmitErrorKind::ResultUsedBeforeDefinition`].
//! * Named `let` bindings that load mutable state are emitted at the point
//!   the lowering created them: before a control-flow statement, the emitter
//!   flushes every expression whose handle is smaller than the first
//!   non-binding expression of the statement, so `let t = x; while (t > 0) { x
//!   = x - 1; ... }` keeps `t` outside the loop instead of re-evaluating it
//!   on every iteration.
//!
//! # Re-emission stability
//!
//! `emit → parse → check → lower → validate → emit` always succeeds for the
//! lowering subset and preserves entry points, signatures, bindings, struct
//! layouts and the statement tree. Re-emission is textually identical for
//! straight-line code, `if`/`else`, and loops whose condition is computed
//! inside the loop (all tested shaders except the canonicalizing cases
//! below). The following constructs are canonicalized rather than preserved
//! verbatim, because the flat expression arena has no
//! `Emit`/declaration marker or because the IR splits one WGSL clause into
//! several cases:
//!
//! * **Matrix constructors.** A matrix `Compose` is emitted as
//!   `matCxR<T>(<column>, ...)`; [`crate::wgsl_lower`] flattens vector columns
//!   into scalar `AccessIndex` expressions when it re-lowers the constructor,
//!   so a second emission may contain additional column temporaries. The
//!   statement tree, types and values are unchanged.
//! * **Module directives.** Directives are preserved in source order and
//!   re-emitted verbatim (the extension/rule spelling is kept). A
//!   comma-separated `enable a, b;` list is emitted as one directive per
//!   name; re-emitting the result is textually stable.
//! * **A `let` immediately before a loop whose condition captures it.** For
//!   example `let t = x; while (t > 0) { x = x - 1; }`: the first emission
//!   correctly loads `t` before the loop (the source-level value is
//!   captured), but the re-lowered IR no longer records that the binding was
//!   declared outside the loop, so re-emission moves the load into the loop
//!   condition. This is a consequence of the IR's documented lack of `Emit`
//!   statements; `let` bindings that are turned into local `var`s by the
//!   front end are not affected.
//! * **Multi-selector `switch` clauses.** WGSL `case 1, 2: { ... }` (and
//!   `default` used among case selectors, e.g. `case 3, default: { ... }`)
//!   is lowered to one IR case per selector, each owning a copy of the
//!   clause body, so the first emission already expands it into separate
//!   `case` / `default` clauses. Re-emission of the expanded form is
//!   textually identical. Each expanded copy of the body is lowered and
//!   emitted independently, so its temporaries get their own `_emit_tN`
//!   names.
//!   Clause-local temporaries are likewise not hoisted: before a `switch`,
//!   the emitter only flushes selector operands, values used outside the
//!   switch and values shared by more than one clause; a temporary used
//!   only inside one clause is emitted at its use inside that clause.
//!
//! Operator precedence is handled explicitly for the inline (module-scope)
//! expression emitter: `(a + b) * c` keeps its parentheses on the left operand
//! of `*`, while `a + b * c` does not gain any. The six relational/equality
//! operators are treated as one non-associative class, and shifts as another:
//! an operand of a comparison that is itself a comparison is parenthesized
//! (both sides), and an operand of a shift that is itself a shift is
//! parenthesized (both sides), because the WGSL parser rejects chained
//! `a < b == c`, `a == b == c` and `a << b << c` without parentheses. Function
//! bodies only ever combine temporaries and atomic leaves, so they need no
//! precedence parentheses.
//!
//! # Deliberate deviations / unsupported surface
//!
//! * `Expression::Relational(IsNan | IsInf)` is emitted as `isNan(x)` /
//!   `isInf(x)` (the names [`crate::wgsl_lower`] maps), but this crate's
//!   semantic checker does not list those two builtins, so such hand-built
//!   modules do not round-trip through `SemanticProgram::check`. Lowering
//!   cannot produce them from source.
//! * `Statement::Switch` is emitted as a WGSL `switch (selector) { ... }`
//!   statement with one `case <value>:` (i32 values as `1i`, u32 values as
//!   `1u`) or `default:` clause per IR case, each wrapping its body in a
//!   block. The emitted text parses and round-trips through this crate's
//!   front end (lowering produces `Statement::Switch` from WGSL source).
//!   `fall_through = true` is rejected with
//!   [`EmitErrorKind::UnsupportedStatement`] because WGSL has no
//!   fall-through.
//! * `AtomicFunction::Exchange { compare: Some(_) }` (compare-exchange) has
//!   no WGSL result spelling in this crate's subset and is rejected with
//!   [`EmitErrorKind::UnsupportedAtomic`].
//! * `MemoryBarrier` with `WORK_GROUP` is emitted as `workgroupBarrier()`
//!   (WGSL has no memory-only workgroup barrier); `SUB_GROUP` barriers and
//!   unknown barrier bits are rejected with
//!   [`EmitErrorKind::UnsupportedBarrier`].
//! * Image sampling argument order follows the positional convention of
//!   [`crate::wgsl_lower`] (for arrayed textures the level/bias/gradient or
//!   depth reference comes *before* the array index, e.g.
//!   `textureSampleLevel(t, s, uv, level, array_index)`), because that is
//!   what the front end accepts and re-lowers; standard WGSL would put the
//!   array index first. Arrayed `textureStore` is emitted as
//!   `textureStore(image, coords, array_index, value)`; this crate's
//!   semantic checker currently only accepts the 3-argument form, so arrayed
//!   stores cannot arise from a semantically valid source.
//! * Types with no WGSL spelling in this subset produce clear errors:
//!   acceleration structures, ray queries, 16-bit integers, pointers to the
//!   handle address space and abstract scalars (`UnsupportedType`), and
//!   non-finite floats / abstract literals (`UnsupportedLiteral`).
//! * `@coherent` / `@volatile` memory decorations cannot be parsed by this
//!   crate's parser (both words are WGSL reserved words), so a module that
//!   sets [`crate::naga_ir::MemoryDecorations`] is rejected with
//!   `UnsupportedMemoryDecoration`.
//! * Structure layouts that cannot be reproduced by WGSL member attributes
//!   (for example a hand-built struct with hand-picked offsets that are not
//!   the natural layout) are rejected with `UnsupportedLayout`.
//!
//! # Rattle
//!
//! The file uses owned `Vec`/`String` data, index loops, `match` and plain
//! helper functions: no closures, no iterator adapters, no `unsafe`, no
//! `format!`, no `unwrap`/`expect`/`panic!` and no exterior mutability.

use crate::naga_ir::{
    AddressSpace, ArraySize, AtomicFunction, Barrier, BinaryOperator, Binding, BuiltIn,
    ConstantHandle, EntryPoint, Expression, ExpressionHandle, Function, FunctionHandle,
    GlobalVariableHandle, ImageClass, ImageDimension, ImageQuery, Literal, LocalVariableHandle,
    MathFunction, MemoryDecorations, Module, ModuleDirectiveKind, OverrideHandle,
    RelationalFunction, SampleLevel, Scalar, ScalarKind, ShaderStage, Statement, StorageAccess,
    SwizzleComponent, TypeHandle, TypeInner, UnaryOperator, VectorSize,
};
use crate::naga_validate::{
    validate_module, FunctionInfo, ModuleInfo, ResolvedBase, ResolvedType, ValidationOptions,
};
use crate::wgsl_lexer::is_valid_identifier;

// ===========================================================================
// Errors and options
// ===========================================================================

/// Why WGSL emission failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EmitErrorKind {
    /// The module did not pass IR validation, so it cannot be emitted.
    InvalidIr,
    /// A type has no WGSL spelling in this crate's WGSL subset.
    UnsupportedType,
    /// An expression form cannot be emitted (or cannot be inlined).
    UnsupportedExpression,
    /// A statement form cannot be emitted (switch fall-through, ...).
    UnsupportedStatement,
    /// A barrier flag combination has no WGSL spelling in this subset.
    UnsupportedBarrier,
    /// A literal cannot be written in WGSL (abstract, non-finite, 16-bit int).
    UnsupportedLiteral,
    /// An atomic operation has no WGSL spelling in this subset.
    UnsupportedAtomic,
    /// A memory decoration (`@coherent` / `@volatile`) cannot be parsed here.
    UnsupportedMemoryDecoration,
    /// An image operation cannot be expressed with the available builtins.
    UnsupportedImageOperation,
    /// A structure layout cannot be reproduced by WGSL layout attributes.
    UnsupportedLayout,
    /// A declaration that must be referenced by name has no name.
    UnnamedEntity,
    /// Two module declarations would receive the same WGSL name.
    DuplicateName,
    /// A declaration or member name is not a valid WGSL identifier.
    InvalidName,
    /// A result expression (`CallResult`, ...) was used before the statement
    /// that defines it.
    ResultUsedBeforeDefinition,
    /// An internal emitter invariant was violated (defensive).
    Internal,
}

/// A WGSL emission diagnostic.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EmitError {
    /// The category of the failure.
    pub kind: EmitErrorKind,
    /// A human-readable description.
    pub message: String,
}

impl EmitError {
    /// Build an error from a kind and message.
    pub fn new(kind: EmitErrorKind, message: &str) -> EmitError {
        EmitError {
            kind,
            message: copy_text(message),
        }
    }

    /// Build an error from a kind and an owned message.
    pub fn from_string(kind: EmitErrorKind, message: String) -> EmitError {
        EmitError { kind, message }
    }

    /// The human-readable message.
    pub fn message(&self) -> &str {
        self.message.as_str()
    }
}

/// Formatting options for [`emit_module_with_options`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EmitOptions {
    /// Number of spaces per indentation level (default `2`).
    pub indent_width: usize,
}

impl Default for EmitOptions {
    fn default() -> EmitOptions {
        EmitOptions { indent_width: 2 }
    }
}

impl EmitOptions {
    /// Default options: two spaces per indentation level.
    pub fn new() -> EmitOptions {
        EmitOptions::default()
    }

    /// Set the indentation width.
    pub fn with_indent_width(mut self, indent_width: usize) -> EmitOptions {
        self.indent_width = indent_width;
        self
    }
}

fn error(kind: EmitErrorKind, message: &str) -> EmitError {
    EmitError::new(kind, message)
}

fn error_text(kind: EmitErrorKind, message: String) -> EmitError {
    EmitError::from_string(kind, message)
}

fn append_str(out: &mut String, text: &str) {
    out.push_str(text);
}

// ===========================================================================
// String helpers (Rattle-friendly: no format!, no String::from)
// ===========================================================================

fn copy_text(text: &str) -> String {
    let mut owned = String::new();
    owned.push_str(text);
    owned
}

fn append_u32(out: &mut String, value: u32) {
    append_u64(out, value as u64);
}

fn append_u64(out: &mut String, value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut digits: [u8; 20] = [0; 20];
    let mut count: usize = 0;
    let mut magnitude = value;
    while magnitude > 0 {
        digits[count] = b'0' + (magnitude % 10) as u8;
        count += 1;
        magnitude /= 10;
    }
    let mut i = count;
    while i > 0 {
        i -= 1;
        out.push(digits[i] as char);
    }
}

fn append_i64_abs(out: &mut String, value: i64) {
    if value < 0 {
        // |i64::MIN| does not fit in i64; go through u64 without overflow.
        let magnitude = (value as i128 * -1) as u64;
        append_u64(out, magnitude);
    } else {
        append_u64(out, value as u64);
    }
}

fn append_quoted(out: &mut String, text: &str) {
    out.push('`');
    out.push_str(text);
    out.push('`');
}

fn message_with_name(prefix: &str, name: &str, suffix: &str) -> String {
    let mut out = String::new();
    out.push_str(prefix);
    out.push_str(name);
    out.push_str(suffix);
    out
}

// ===========================================================================
// Name pools
// ===========================================================================

#[derive(Clone, Default)]
struct NameSet {
    names: Vec<String>,
}

impl NameSet {
    fn new() -> NameSet {
        NameSet { names: Vec::new() }
    }

    fn contains(&self, name: &str) -> bool {
        let mut i = 0;
        while i < self.names.len() {
            if self.names[i].as_str() == name {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Insert `name`; returns `false` when it was already present.
    fn insert(&mut self, name: &str) -> bool {
        if self.contains(name) {
            return false;
        }
        self.names.push(copy_text(name));
        true
    }

    /// Reserve a generated name: returns a fresh valid identifier starting
    /// with `prefix` followed by the smallest unused decimal number.
    fn fresh(&mut self, prefix: &str, counter: &mut u32) -> String {
        loop {
            let mut candidate = String::new();
            candidate.push_str(prefix);
            append_u32(&mut candidate, *counter);
            *counter = counter.wrapping_add(1);
            if !self.contains(candidate.as_str())
                && is_valid_identifier(candidate.as_str())
            {
                self.names.push(candidate.clone());
                return candidate;
            }
        }
    }
}

// ===========================================================================
// Literal formatting
// ===========================================================================

fn literal_is_negative(literal: Literal) -> bool {
    match literal {
        Literal::I32(value) => value < 0,
        Literal::I64(value) => value < 0,
        Literal::F32(value) => value.is_sign_negative(),
        Literal::F64(value) => value.is_sign_negative(),
        Literal::F16(value) => (value.to_bits() & 0x8000) != 0,
        _ => false,
    }
}

fn literal_is_min_int(literal: Literal) -> bool {
    match literal {
        Literal::I32(value) => value == i32::MIN,
        Literal::I64(value) => value == i64::MIN,
        _ => false,
    }
}

fn push_hex_digit(out: &mut String, digit: u32) {
    let value = digit & 0xF;
    if value < 10 {
        out.push((b'0' + value as u8) as char);
    } else {
        out.push((b'a' + (value - 10) as u8) as char);
    }
}

/// Append the decimal exponent part of a hexadecimal float: `p+12`, `p-3`.
fn append_hex_exponent(out: &mut String, exponent: i32) {
    out.push('p');
    if exponent < 0 {
        out.push('-');
        let magnitude = (exponent as i64) * -1;
        append_u64(out, magnitude as u64);
    } else {
        out.push('+');
        append_u32(out, exponent as u32);
    }
}

/// Append a normalized hexadecimal float significand (`0x1.<frac>`) for a
/// mantissa whose highest set bit is at `mantissa_bits - 1`, together with
/// the binary exponent.
fn append_hex_significand(
    out: &mut String,
    mantissa: u64,
    mantissa_bits: u32,
    exponent: i32,
) {
    out.push_str("0x1");
    if mantissa != 0 {
        out.push('.');
        // We have `mantissa_bits` fraction bits; emit them as hex nibbles,
        // padding on the right with zero bits.
        let frac_bits = mantissa_bits;
        let nibble_count = (frac_bits + 3) / 4;
        let mut nibbles: [u32; 16] = [0; 16];
        let mut last_nibble: i64 = -1;
        let mut n: u32 = 0;
        while n < nibble_count && n < 16 {
            let mut nibble: u32 = 0;
            let mut b: u32 = 0;
            while b < 4 {
                let bit_index = n * 4 + b;
                let mut value: u64 = 0;
                if bit_index < frac_bits {
                    let shift = frac_bits - 1 - bit_index;
                    value = (mantissa >> shift) & 1;
                }
                nibble = (nibble << 1) | (value as u32);
                b += 1;
            }
            nibbles[n as usize] = nibble;
            if nibble != 0 {
                last_nibble = n as i64;
            }
            n += 1;
        }
        let mut k: i64 = 0;
        while k <= last_nibble {
            push_hex_digit(out, nibbles[k as usize]);
            k += 1;
        }
    }
    append_hex_exponent(out, exponent);
}

fn append_f32_hex(out: &mut String, value: f32) {
    let bits = value.to_bits();
    let mantissa = (bits & 0x007F_FFFF) as u64;
    let raw_exp = ((bits >> 23) & 0xFF) as i32;
    if raw_exp == 0 && mantissa == 0 {
        out.push_str("0x0");
        append_hex_exponent(out, 0);
        out.push('f');
        return;
    }
    if raw_exp == 0 {
        // Subnormal: value = mantissa * 2^-149. Find the highest set bit.
        let mut highest: i32 = 22;
        while highest >= 0 && ((mantissa >> (highest as u32)) & 1) == 0 {
            highest -= 1;
        }
        let exponent = highest - 149;
        // Implicit leading bit sits at position `highest`; normalize the
        // fraction so that it starts with that bit.
        let fraction = (mantissa << (23 - highest)) & 0x007F_FFFF;
        append_hex_significand(out, fraction, 23, exponent);
        out.push('f');
        return;
    }
    let exponent = raw_exp - 127;
    append_hex_significand(out, mantissa, 23, exponent);
    out.push('f');
}

fn append_f64_hex(out: &mut String, value: f64) {
    let bits = value.to_bits();
    let mantissa = bits & 0x000F_FFFF_FFFF_FFFF;
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    if raw_exp == 0 && mantissa == 0 {
        out.push_str("0x0");
        append_hex_exponent(out, 0);
        out.push_str("lf");
        return;
    }
    if raw_exp == 0 {
        let mut highest: i32 = 51;
        while highest >= 0 && ((mantissa >> (highest as u32)) & 1) == 0 {
            highest -= 1;
        }
        let exponent = highest - 1074;
        let fraction = (mantissa << (52 - highest)) & 0x000F_FFFF_FFFF_FFFF;
        append_hex_significand(out, fraction, 52, exponent);
        out.push_str("lf");
        return;
    }
    let exponent = raw_exp - 1023;
    append_hex_significand(out, mantissa, 52, exponent);
    out.push_str("lf");
}

fn append_f16_hex(out: &mut String, value: crate::naga_ir::F16) {
    let bits = value.to_bits() as u32;
    let mantissa = (bits & 0x03FF) as u64;
    let raw_exp = ((bits >> 10) & 0x1F) as i32;
    if raw_exp == 0 && mantissa == 0 {
        out.push_str("0x0");
        append_hex_exponent(out, 0);
        out.push('h');
        return;
    }
    if raw_exp == 0 {
        let mut highest: i32 = 9;
        while highest >= 0 && ((mantissa >> (highest as u32)) & 1) == 0 {
            highest -= 1;
        }
        let exponent = highest - 24;
        let fraction = (mantissa << (10 - highest)) & 0x03FF;
        append_hex_significand(out, fraction, 10, exponent);
        out.push('h');
        return;
    }
    let exponent = raw_exp - 15;
    append_hex_significand(out, mantissa, 10, exponent);
    out.push('h');
}

/// Append the module-scope spelling of `i32::MIN` / `i64::MIN`; returns
/// `false` for every other literal.
///
/// * `i32::MIN` is written as the unsuffixed abstract literal `-2147483648`.
///   The lexer accepts `2147483648` as an abstract integer, the unary minus
///   makes it `-2147483648`, and concretization to `i32` yields `i32::MIN`.
///   The front end's constant evaluator therefore folds it to
///   `ConstValue::I32(i32::MIN)`, which a `bitcast` spelling would not (the
///   semantic const evaluator does not fold `bitcast`), and re-lowering emits
///   the same text again.
/// * `i64::MIN` cannot be spelled as a literal (the abstract integer range is
///   `i64`, so `9223372036854775808` is not representable); it is written as
///   the equivalent subtraction `-9223372036854775807li - 1li`.
fn append_min_int_inline(literal: Literal, out: &mut String) -> bool {
    match literal {
        Literal::I32(value) if value == i32::MIN => {
            out.push_str("-2147483648");
            true
        }
        Literal::I64(value) if value == i64::MIN => {
            out.push_str("-9223372036854775807li - 1li");
            true
        }
        _ => false,
    }
}

/// Append a literal in its "inline" spelling: negative values are written as
/// a unary minus applied to the magnitude. `i32::MIN` / `i64::MIN` use the
/// value-faithful spellings from [`append_min_int_inline`].
fn append_literal_inline(literal: Literal, out: &mut String) -> Result<(), EmitError> {
    if append_min_int_inline(literal, out) {
        return Ok(());
    }
    match literal {
        Literal::Bool(value) => {
            if value {
                out.push_str("true");
            } else {
                out.push_str("false");
            }
        }
        Literal::I32(value) => {
            if value < 0 {
                out.push('-');
                append_i64_abs(out, value as i64);
                out.push('i');
            } else {
                append_u32(out, value as u32);
                out.push('i');
            }
        }
        Literal::U32(value) => {
            append_u32(out, value);
            out.push('u');
        }
        Literal::I64(value) => {
            if value < 0 {
                out.push('-');
                append_i64_abs(out, value);
                out.push_str("li");
            } else {
                append_u64(out, value as u64);
                out.push_str("li");
            }
        }
        Literal::U64(value) => {
            append_u64(out, value);
            out.push_str("lu");
        }
        Literal::F32(value) => {
            if !value.is_finite() {
                return Err(error(
                    EmitErrorKind::UnsupportedLiteral,
                    "non-finite f32 literals cannot be written in WGSL",
                ));
            }
            if value.is_sign_negative() {
                out.push('-');
                let magnitude = f32::from_bits(value.to_bits() & 0x7FFF_FFFF);
                append_f32_hex(out, magnitude);
            } else {
                append_f32_hex(out, value);
            }
        }
        Literal::F64(value) => {
            if !value.is_finite() {
                return Err(error(
                    EmitErrorKind::UnsupportedLiteral,
                    "non-finite f64 literals cannot be written in WGSL",
                ));
            }
            if value.is_sign_negative() {
                out.push('-');
                let magnitude = f64::from_bits(value.to_bits() & 0x7FFF_FFFF_FFFF_FFFF);
                append_f64_hex(out, magnitude);
            } else {
                append_f64_hex(out, value);
            }
        }
        Literal::F16(value) => {
            if !value.is_finite() {
                return Err(error(
                    EmitErrorKind::UnsupportedLiteral,
                    "non-finite f16 literals cannot be written in WGSL",
                ));
            }
            if (value.to_bits() & 0x8000) != 0 {
                out.push('-');
                let magnitude = crate::naga_ir::F16::from_bits(value.to_bits() & 0x7FFF);
                append_f16_hex(out, magnitude);
            } else {
                append_f16_hex(out, value);
            }
        }
        Literal::U16(_) | Literal::I16(_) => {
            return Err(error(
                EmitErrorKind::UnsupportedLiteral,
                "16-bit integer literals have no WGSL spelling in this subset",
            ));
        }
        Literal::AbstractInt(_) | Literal::AbstractFloat(_) => {
            return Err(error(
                EmitErrorKind::UnsupportedLiteral,
                "abstract numeric literals are not valid in a validated module",
            ));
        }
    }
    Ok(())
}

/// Append a literal as the right-hand side of a temporary `let`.
///
/// Function-body temporaries use a `bitcast` of the unsigned magnitude for
/// `i32::MIN` / `i64::MIN`: it is a single call expression, so re-lowering
/// reproduces the same temporary shape and text (the module-scope
/// [`append_min_int_inline`] spelling would turn into a separate subtraction
/// temporary on re-lowering).
fn append_literal_temp(literal: Literal, out: &mut String) -> Result<(), EmitError> {
    match literal {
        Literal::I32(value) if value == i32::MIN => {
            out.push_str("bitcast<i32>(2147483648u)");
            Ok(())
        }
        Literal::I64(value) if value == i64::MIN => {
            out.push_str("bitcast<i64>(9223372036854775808lu)");
            Ok(())
        }
        _ => append_literal_inline(literal, out),
    }
}

// ===========================================================================
// Scalar and type spelling helpers
// ===========================================================================

fn scalar_name(scalar: Scalar) -> Option<&'static str> {
    match scalar.kind {
        ScalarKind::Bool => {
            if scalar.width == 1 {
                Some("bool")
            } else {
                None
            }
        }
        ScalarKind::Sint => match scalar.width {
            4 => Some("i32"),
            8 => Some("i64"),
            _ => None,
        },
        ScalarKind::Uint => match scalar.width {
            4 => Some("u32"),
            8 => Some("u64"),
            _ => None,
        },
        ScalarKind::Float => match scalar.width {
            2 => Some("f16"),
            4 => Some("f32"),
            8 => Some("f64"),
            _ => None,
        },
        ScalarKind::AbstractInt | ScalarKind::AbstractFloat => None,
    }
}

fn append_scalar_name(scalar: Scalar, out: &mut String) -> Result<(), EmitError> {
    match scalar_name(scalar) {
        Some(name) => {
            out.push_str(name);
            Ok(())
        }
        None => {
            let mut message = String::new();
            message.push_str("scalar type with kind ");
            message.push_str(scalar_kind_name(scalar.kind));
            message.push_str(" and width ");
            append_u32(&mut message, scalar.width as u32);
            message.push_str(" has no WGSL spelling in this subset");
            Err(error_text(EmitErrorKind::UnsupportedType, message))
        }
    }
}

fn scalar_kind_name(kind: ScalarKind) -> &'static str {
    match kind {
        ScalarKind::Sint => "sint",
        ScalarKind::Uint => "uint",
        ScalarKind::Float => "float",
        ScalarKind::Bool => "bool",
        ScalarKind::AbstractInt => "abstract-int",
        ScalarKind::AbstractFloat => "abstract-float",
    }
}

fn vector_prefix(size: VectorSize) -> &'static str {
    match size {
        VectorSize::Bi => "vec2",
        VectorSize::Tri => "vec3",
        VectorSize::Quad => "vec4",
    }
}

fn matrix_prefix(columns: VectorSize, rows: VectorSize) -> &'static str {
    match (columns, rows) {
        (VectorSize::Bi, VectorSize::Bi) => "mat2x2",
        (VectorSize::Bi, VectorSize::Tri) => "mat2x3",
        (VectorSize::Bi, VectorSize::Quad) => "mat2x4",
        (VectorSize::Tri, VectorSize::Bi) => "mat3x2",
        (VectorSize::Tri, VectorSize::Tri) => "mat3x3",
        (VectorSize::Tri, VectorSize::Quad) => "mat3x4",
        (VectorSize::Quad, VectorSize::Bi) => "mat4x2",
        (VectorSize::Quad, VectorSize::Tri) => "mat4x3",
        (VectorSize::Quad, VectorSize::Quad) => "mat4x4",
    }
}

fn swizzle_char(index: u32) -> Option<char> {
    match index {
        0 => Some('x'),
        1 => Some('y'),
        2 => Some('z'),
        3 => Some('w'),
        _ => None,
    }
}

fn image_dim_suffix(dim: ImageDimension) -> &'static str {
    match dim {
        ImageDimension::D1 => "1d",
        ImageDimension::D2 => "2d",
        ImageDimension::D3 => "3d",
        ImageDimension::Cube => "cube",
    }
}

fn texel_scalar_name(kind: ScalarKind) -> Result<&'static str, EmitError> {
    match kind {
        ScalarKind::Float => Ok("f32"),
        ScalarKind::Sint => Ok("i32"),
        ScalarKind::Uint => Ok("u32"),
        _ => Err(error(
            EmitErrorKind::UnsupportedType,
            "sampled texture texel kind must be float, sint or uint",
        )),
    }
}

// ===========================================================================
// Natural memory layout (used to reconstruct @align / @size attributes)
// ===========================================================================

#[derive(Clone, Copy)]
struct NaturalLayout {
    align: u32,
    size: Option<u32>,
}

fn round_up_u32(value: u32, align: u32) -> Option<u32> {
    if align == 0 || (align & (align - 1)) != 0 {
        return None;
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

fn scalar_natural_size(scalar: Scalar) -> Option<u32> {
    match scalar.kind {
        ScalarKind::Bool => Some(4),
        ScalarKind::Sint | ScalarKind::Uint => match scalar.width {
            4 => Some(4),
            8 => Some(8),
            _ => None,
        },
        ScalarKind::Float => match scalar.width {
            2 => Some(2),
            4 => Some(4),
            8 => Some(8),
            _ => None,
        },
        ScalarKind::AbstractInt | ScalarKind::AbstractFloat => None,
    }
}

fn natural_layout(
    module: &Module,
    ty: TypeHandle,
    depth: u32,
) -> Result<NaturalLayout, EmitError> {
    if depth > 64 {
        return Err(error(
            EmitErrorKind::UnsupportedType,
            "type nesting is too deep to compute its layout",
        ));
    }
    let type_ref = match module.get_type(ty) {
        Some(value) => value,
        None => return Err(error(EmitErrorKind::InvalidIr, "type handle out of range")),
    };
    match &type_ref.inner {
        TypeInner::Scalar(scalar) => match scalar_natural_size(*scalar) {
            Some(size) => Ok(NaturalLayout {
                align: size,
                size: Some(size),
            }),
            None => Err(error(
                EmitErrorKind::UnsupportedType,
                "scalar type has no natural WGSL memory layout in this subset",
            )),
        },
        TypeInner::Vector { size, scalar } => match scalar_natural_size(*scalar) {
            Some(scalar_size) => {
                let count = size.count();
                let align = if count == 2 {
                    scalar_size * 2
                } else {
                    scalar_size * 4
                };
                Ok(NaturalLayout {
                    align,
                    size: Some(scalar_size * count),
                })
            }
            None => Err(error(
                EmitErrorKind::UnsupportedType,
                "vector element type has no natural WGSL memory layout",
            )),
        },
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            // Matrices use a per-column stride rounded up to the column
            // alignment, so `mat2x3<f32>` has size 32.
            let scalar_size = match scalar_natural_size(*scalar) {
                Some(value) => value,
                None => {
                    return Err(error(
                        EmitErrorKind::UnsupportedType,
                        "matrix element type has no natural WGSL memory layout",
                    ))
                }
            };
            let row_count = rows.count();
            let col_align = if row_count == 2 {
                scalar_size * 2
            } else {
                scalar_size * 4
            };
            let col_size = scalar_size * row_count;
            let stride = match round_up_u32(col_size, col_align) {
                Some(value) => value,
                None => {
                    return Err(error(
                        EmitErrorKind::UnsupportedLayout,
                        "matrix column stride overflows",
                    ))
                }
            };
            match stride.checked_mul(columns.count()) {
                Some(total) => Ok(NaturalLayout {
                    align: col_align,
                    size: Some(total),
                }),
                None => Err(error(
                    EmitErrorKind::UnsupportedLayout,
                    "matrix size overflows",
                )),
            }
        }
        TypeInner::Atomic(scalar) => match scalar_natural_size(*scalar) {
            Some(size) => Ok(NaturalLayout {
                align: size,
                size: Some(size),
            }),
            None => Err(error(
                EmitErrorKind::UnsupportedType,
                "atomic element type has no natural WGSL memory layout",
            )),
        },
        TypeInner::Array { base, size, .. } => {
            let element = natural_layout(module, *base, depth + 1)?;
            let element_size = match element.size {
                Some(value) => value,
                None => {
                    return Err(error(
                        EmitErrorKind::UnsupportedLayout,
                        "array element type has no static size",
                    ))
                }
            };
            let stride = match round_up_u32(element_size, element.align) {
                Some(value) => value,
                None => {
                    return Err(error(
                        EmitErrorKind::UnsupportedLayout,
                        "array element stride overflows",
                    ))
                }
            };
            let total = match size {
                ArraySize::Constant(count) => match stride.checked_mul(*count) {
                    Some(value) => Some(value),
                    None => {
                        return Err(error(
                            EmitErrorKind::UnsupportedLayout,
                            "array size overflows",
                        ))
                    }
                },
                ArraySize::Pending(_) | ArraySize::Dynamic => None,
            };
            Ok(NaturalLayout {
                align: element.align,
                size: total,
            })
        }
        TypeInner::Struct { members, size } => {
            let mut align: u32 = 1;
            let mut i = 0;
            while i < members.len() {
                let member = &members[i];
                let member_align = member.align;
                if member_align == 0 || (member_align & (member_align - 1)) != 0 {
                    return Err(error(
                        EmitErrorKind::UnsupportedLayout,
                        "struct member alignment is not a power of two",
                    ));
                }
                if member_align > align {
                    align = member_align;
                }
                i += 1;
            }
            Ok(NaturalLayout {
                align,
                size: Some(*size),
            })
        }
        _ => Err(error(
            EmitErrorKind::UnsupportedType,
            "type has no WGSL memory layout (not a data type)",
        )),
    }
}

// ===========================================================================
// Resolved type helpers
// ===========================================================================

fn type_is_handle_type(module: &Module, th: TypeHandle) -> bool {
    match module.type_inner(th) {
        Some(TypeInner::Image { .. })
        | Some(TypeInner::Sampler { .. })
        | Some(TypeInner::BindingArray { .. })
        | Some(TypeInner::AccelerationStructure { .. })
        | Some(TypeInner::RayQuery { .. }) => true,
        _ => false,
    }
}

fn resolved_is_handle(module: &Module, ty: ResolvedType) -> bool {
    match ty.base {
        ResolvedBase::Type(th) => type_is_handle_type(module, th),
        _ => false,
    }
}

fn resolved_scalar_of_value(module: &Module, ty: ResolvedType) -> Option<Scalar> {
    if ty.space.is_some() {
        return None;
    }
    match ty.base {
        ResolvedBase::Scalar(scalar) => Some(scalar),
        ResolvedBase::Type(th) => match module.type_inner(th) {
            Some(TypeInner::Scalar(scalar)) => Some(*scalar),
            _ => None,
        },
        _ => None,
    }
}

fn resolved_is_atomic_pointer(module: &Module, ty: ResolvedType) -> bool {
    if ty.space.is_none() {
        return false;
    }
    match ty.base {
        ResolvedBase::Type(th) => match module.type_inner(th) {
            Some(TypeInner::Atomic(_)) => true,
            _ => false,
        },
        _ => false,
    }
}

/// Append the `.field`, `.x` or `[index]` suffix selecting `index` from a
/// composite with resolved base `base`.
fn append_access_index_suffix(
    module: &Module,
    base: ResolvedBase,
    index: u32,
    out: &mut String,
) -> Result<(), EmitError> {
    match base {
        ResolvedBase::Type(th) => match module.type_inner(th) {
            Some(TypeInner::Struct { members, .. }) => {
                let member = match members.get(index as usize) {
                    Some(value) => value,
                    None => {
                        return Err(error(
                            EmitErrorKind::InvalidIr,
                            "struct member index out of range",
                        ))
                    }
                };
                let name = match &member.name {
                    Some(value) => value.as_str(),
                    None => {
                        return Err(error(
                            EmitErrorKind::UnnamedEntity,
                            "anonymous struct members cannot be selected by name in WGSL",
                        ))
                    }
                };
                out.push('.');
                out.push_str(name);
                Ok(())
            }
            Some(TypeInner::Vector { .. }) => {
                let c = match swizzle_char(index) {
                    Some(value) => value,
                    None => {
                        return Err(error(
                            EmitErrorKind::UnsupportedExpression,
                            "vector component index out of range",
                        ))
                    }
                };
                out.push('.');
                out.push(c);
                Ok(())
            }
            Some(TypeInner::Array { .. }) | Some(TypeInner::Matrix { .. }) => {
                out.push('[');
                append_u32(out, index);
                out.push(']');
                Ok(())
            }
            _ => Err(error(
                EmitErrorKind::UnsupportedExpression,
                "index access on a value that is not a struct, array, vector or matrix",
            )),
        },
        ResolvedBase::Vector { .. } => {
            let c = match swizzle_char(index) {
                Some(value) => value,
                None => {
                    return Err(error(
                        EmitErrorKind::UnsupportedExpression,
                        "vector component index out of range",
                    ))
                }
            };
            out.push('.');
            out.push(c);
            Ok(())
        }
        ResolvedBase::Matrix { .. } => {
            out.push('[');
            append_u32(out, index);
            out.push(']');
            Ok(())
        }
        ResolvedBase::Scalar(_) => Err(error(
            EmitErrorKind::UnsupportedExpression,
            "index access on a scalar value",
        )),
    }
}

fn access_operator(op: BinaryOperator) -> &'static str {
    match op {
        BinaryOperator::Add => "+",
        BinaryOperator::Subtract => "-",
        BinaryOperator::Multiply => "*",
        BinaryOperator::Divide => "/",
        BinaryOperator::Modulo => "%",
        BinaryOperator::Equal => "==",
        BinaryOperator::NotEqual => "!=",
        BinaryOperator::Less => "<",
        BinaryOperator::LessEqual => "<=",
        BinaryOperator::Greater => ">",
        BinaryOperator::GreaterEqual => ">=",
        BinaryOperator::And => "&",
        BinaryOperator::ExclusiveOr => "^",
        BinaryOperator::InclusiveOr => "|",
        BinaryOperator::LogicalAnd => "&&",
        BinaryOperator::LogicalOr => "||",
        BinaryOperator::ShiftLeft => "<<",
        BinaryOperator::ShiftRight => ">>",
    }
}

/// Operator precedence used for parenthesizing inline (module-scope)
/// expressions. The six relational/equality operators share one precedence
/// level, matching the WGSL parser: they are one non-associative class, so
/// `(a < b) == c` and `a == (b < c)` need explicit parentheses even though
/// `==` and `<` are on the same row of the table.
fn binary_precedence(op: BinaryOperator) -> u8 {
    match op {
        BinaryOperator::Multiply | BinaryOperator::Divide | BinaryOperator::Modulo => 80,
        BinaryOperator::Add | BinaryOperator::Subtract => 70,
        BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight => 60,
        BinaryOperator::Less
        | BinaryOperator::LessEqual
        | BinaryOperator::Greater
        | BinaryOperator::GreaterEqual
        | BinaryOperator::Equal
        | BinaryOperator::NotEqual => 50,
        BinaryOperator::And => 40,
        BinaryOperator::ExclusiveOr => 35,
        BinaryOperator::InclusiveOr => 30,
        BinaryOperator::LogicalAnd => 20,
        BinaryOperator::LogicalOr => 10,
    }
}

/// Whether `op` is a shift operator (`<<` / `>>`): WGSL forbids chaining two
/// shifts without parentheses.
fn binary_is_shift(op: BinaryOperator) -> bool {
    match op {
        BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight => true,
        _ => false,
    }
}

/// Whether `op` is a relational or equality operator: WGSL forbids chaining
/// two of these without parentheses, even though they are not all written at
/// the same row of some precedence tables.
fn binary_is_comparison(op: BinaryOperator) -> bool {
    match op {
        BinaryOperator::Less
        | BinaryOperator::LessEqual
        | BinaryOperator::Greater
        | BinaryOperator::GreaterEqual
        | BinaryOperator::Equal
        | BinaryOperator::NotEqual => true,
        _ => false,
    }
}

fn unary_operator(op: UnaryOperator) -> &'static str {
    match op {
        UnaryOperator::Negate => "-",
        UnaryOperator::LogicalNot => "!",
        UnaryOperator::BitwiseNot => "~",
    }
}

fn derivative_name(axis: crate::naga_ir::DerivativeAxis, ctrl: crate::naga_ir::DerivativeControl) -> &'static str {
    use crate::naga_ir::{DerivativeAxis, DerivativeControl};
    match (axis, ctrl) {
        (DerivativeAxis::X, DerivativeControl::None) => "dpdx",
        (DerivativeAxis::Y, DerivativeControl::None) => "dpdy",
        (DerivativeAxis::Width, DerivativeControl::None) => "fwidth",
        (DerivativeAxis::X, DerivativeControl::Coarse) => "dpdxCoarse",
        (DerivativeAxis::Y, DerivativeControl::Coarse) => "dpdyCoarse",
        (DerivativeAxis::Width, DerivativeControl::Coarse) => "fwidthCoarse",
        (DerivativeAxis::X, DerivativeControl::Fine) => "dpdxFine",
        (DerivativeAxis::Y, DerivativeControl::Fine) => "dpdyFine",
        (DerivativeAxis::Width, DerivativeControl::Fine) => "fwidthFine",
    }
}

fn relational_name(fun: RelationalFunction) -> &'static str {
    match fun {
        RelationalFunction::All => "all",
        RelationalFunction::Any => "any",
        RelationalFunction::IsNan => "isNan",
        RelationalFunction::IsInf => "isInf",
    }
}

fn math_name(fun: MathFunction) -> &'static str {
    use crate::naga_ir::MathFunction as M;
    match fun {
        M::Abs => "abs",
        M::Min => "min",
        M::Max => "max",
        M::Clamp => "clamp",
        M::Saturate => "saturate",
        M::Cos => "cos",
        M::Cosh => "cosh",
        M::Sin => "sin",
        M::Sinh => "sinh",
        M::Tan => "tan",
        M::Tanh => "tanh",
        M::Acos => "acos",
        M::Asin => "asin",
        M::Atan => "atan",
        M::Atan2 => "atan2",
        M::Asinh => "asinh",
        M::Acosh => "acosh",
        M::Atanh => "atanh",
        M::Radians => "radians",
        M::Degrees => "degrees",
        M::Ceil => "ceil",
        M::Floor => "floor",
        M::Round => "round",
        M::Fract => "fract",
        M::Trunc => "trunc",
        M::Modf => "modf",
        M::Frexp => "frexp",
        M::Ldexp => "ldexp",
        M::Exp => "exp",
        M::Exp2 => "exp2",
        M::Log => "log",
        M::Log2 => "log2",
        M::Pow => "pow",
        M::Dot => "dot",
        M::Dot4I8Packed => "dot4I8Packed",
        M::Dot4U8Packed => "dot4U8Packed",
        M::Outer => "outer",
        M::Cross => "cross",
        M::Distance => "distance",
        M::Length => "length",
        M::Normalize => "normalize",
        M::FaceForward => "faceForward",
        M::Reflect => "reflect",
        M::Refract => "refract",
        M::Sign => "sign",
        M::Fma => "fma",
        M::Mix => "mix",
        M::Step => "step",
        M::SmoothStep => "smoothstep",
        M::Sqrt => "sqrt",
        M::InverseSqrt => "inverseSqrt",
        M::Inverse => "inverse",
        M::Transpose => "transpose",
        M::Determinant => "determinant",
        M::QuantizeToF16 => "quantizeToF16",
        M::CountTrailingZeros => "countTrailingZeros",
        M::CountLeadingZeros => "countLeadingZeros",
        M::CountOneBits => "countOneBits",
        M::ReverseBits => "reverseBits",
        M::ExtractBits => "extractBits",
        M::InsertBits => "insertBits",
        M::FirstTrailingBit => "firstTrailingBit",
        M::FirstLeadingBit => "firstLeadingBit",
        M::Pack4x8snorm => "pack4x8snorm",
        M::Pack4x8unorm => "pack4x8unorm",
        M::Pack2x16snorm => "pack2x16snorm",
        M::Pack2x16unorm => "pack2x16unorm",
        M::Pack2x16float => "pack2x16float",
        M::Pack4xI8 => "pack4xI8",
        M::Pack4xU8 => "pack4xU8",
        M::Pack4xI8Clamp => "pack4xI8Clamp",
        M::Pack4xU8Clamp => "pack4xU8Clamp",
        M::Unpack4x8snorm => "unpack4x8snorm",
        M::Unpack4x8unorm => "unpack4x8unorm",
        M::Unpack2x16snorm => "unpack2x16snorm",
        M::Unpack2x16unorm => "unpack2x16unorm",
        M::Unpack2x16float => "unpack2x16float",
        M::Unpack4xI8 => "unpack4xI8",
        M::Unpack4xU8 => "unpack4xU8",
    }
}

fn atomic_builtin_name(fun: AtomicFunction) -> Option<&'static str> {
    match fun {
        AtomicFunction::Add => Some("atomicAdd"),
        AtomicFunction::Subtract => Some("atomicSub"),
        AtomicFunction::And => Some("atomicAnd"),
        AtomicFunction::ExclusiveOr => Some("atomicXor"),
        AtomicFunction::InclusiveOr => Some("atomicOr"),
        AtomicFunction::Min => Some("atomicMin"),
        AtomicFunction::Max => Some("atomicMax"),
        AtomicFunction::Exchange { compare: None } => Some("atomicExchange"),
        AtomicFunction::Exchange { compare: Some(_) } => None,
    }
}

// ===========================================================================
// Module-level names: struct declarations, function names, collision checks
// ===========================================================================

struct ModuleNames {
    /// Emitted name for every type handle that is a struct, else `None`.
    struct_names: Vec<Option<String>>,
    /// Type arena indices of the struct declarations to emit, in order.
    struct_decls: Vec<usize>,
    /// Emitted name for every helper function handle.
    function_names: Vec<String>,
    /// Every identifier that appears in the module (used to avoid collisions
    /// when generating temporary names).
    used: NameSet,
}

fn reserve_user_name(used: &mut NameSet, name: &str) {
    used.insert(name);
}

fn prepare_names(module: &Module) -> Result<ModuleNames, EmitError> {
    let mut used = NameSet::new();
    // Reserve every user-visible identifier so generated temporaries can
    // never collide with a user name. All module-level names are checked for
    // validity below; local names are not emitted (locals are renamed), but
    // are still reserved.
    let mut i = 0;
    while i < module.types.len() {
        if let Some(ty) = module.types.get(i) {
            if let Some(name) = &ty.name {
                reserve_user_name(&mut used, name.as_str());
            }
            if let TypeInner::Struct { members, .. } = &ty.inner {
                let mut m = 0;
                while m < members.len() {
                    if let Some(name) = &members[m].name {
                        reserve_user_name(&mut used, name.as_str());
                    }
                    m += 1;
                }
            }
        }
        i += 1;
    }
    i = 0;
    while i < module.constants.len() {
        if let Some(item) = module.constants.get(i) {
            if let Some(name) = &item.name {
                reserve_user_name(&mut used, name.as_str());
            }
        }
        i += 1;
    }
    i = 0;
    while i < module.overrides.len() {
        if let Some(item) = module.overrides.get(i) {
            if let Some(name) = &item.name {
                reserve_user_name(&mut used, name.as_str());
            }
        }
        i += 1;
    }
    i = 0;
    while i < module.global_variables.len() {
        if let Some(item) = module.global_variables.get(i) {
            if let Some(name) = &item.name {
                reserve_user_name(&mut used, name.as_str());
            }
        }
        i += 1;
    }
    i = 0;
    while i < module.entry_points.len() {
        let entry = &module.entry_points[i];
        reserve_user_name(&mut used, entry.name.as_str());
        i += 1;
    }

    let mut declared = NameSet::new();
    let mut struct_names: Vec<Option<String>> = Vec::new();
    i = 0;
    while i < module.types.len() {
        struct_names.push(None);
        i += 1;
    }
    let mut struct_decls: Vec<usize> = Vec::new();
    let mut named_structs: Vec<(String, usize)> = Vec::new();
    let mut struct_counter: u32 = 0;
    i = 0;
    while i < module.types.len() {
        let ty = match module.types.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let is_struct = match &ty.inner {
            TypeInner::Struct { .. } => true,
            _ => false,
        };
        if !is_struct {
            i += 1;
            continue;
        }
        match &ty.name {
            Some(name) => {
                if !is_valid_identifier(name.as_str()) {
                    return Err(error_text(
                        EmitErrorKind::InvalidName,
                        message_with_name(
                            "struct name `",
                            name.as_str(),
                            "` is not a valid WGSL identifier",
                        ),
                    ));
                }
                let mut previous: Option<usize> = None;
                let mut k = 0;
                while k < named_structs.len() {
                    if named_structs[k].0.as_str() == name.as_str() {
                        previous = Some(named_structs[k].1);
                        break;
                    }
                    k += 1;
                }
                match previous {
                    Some(prev) => {
                        let same = match module.types.get(prev) {
                            Some(other) => other.inner == ty.inner,
                            None => false,
                        };
                        if same {
                            struct_names[i] = Some(name.clone());
                            i += 1;
                            continue;
                        }
                        return Err(error_text(
                            EmitErrorKind::DuplicateName,
                            message_with_name(
                                "two different struct types share the name `",
                                name.as_str(),
                                "`",
                            ),
                        ));
                    }
                    None => {
                        if !declared.insert(name.as_str()) {
                            return Err(error_text(
                                EmitErrorKind::DuplicateName,
                                message_with_name(
                                    "the module declares more than one item named `",
                                    name.as_str(),
                                    "`",
                                ),
                            ));
                        }
                        named_structs.push((name.clone(), i));
                    }
                }
                struct_names[i] = Some(name.clone());
                struct_decls.push(i);
            }
            None => {
                let generated = used.fresh("_emit_struct_", &mut struct_counter);
                declared.insert(generated.as_str());
                struct_names[i] = Some(generated);
                struct_decls.push(i);
            }
        }
        i += 1;
    }

    // Constants must have names.
    i = 0;
    while i < module.constants.len() {
        let item = match module.constants.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        match &item.name {
            Some(name) => {
                check_decl_name(&mut declared, name.as_str(), "constant")?;
            }
            None => {
                return Err(error(
                    EmitErrorKind::UnnamedEntity,
                    "a module constant has no name and cannot be declared in WGSL",
                ))
            }
        }
        i += 1;
    }
    // Overrides must have names.
    i = 0;
    while i < module.overrides.len() {
        let item = match module.overrides.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        match &item.name {
            Some(name) => {
                check_decl_name(&mut declared, name.as_str(), "override")?;
            }
            None => {
                return Err(error(
                    EmitErrorKind::UnnamedEntity,
                    "a pipeline override has no name and cannot be declared in WGSL",
                ))
            }
        }
        i += 1;
    }
    // Global variables must have names.
    i = 0;
    while i < module.global_variables.len() {
        let item = match module.global_variables.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        match &item.name {
            Some(name) => {
                check_decl_name(&mut declared, name.as_str(), "global variable")?;
            }
            None => {
                return Err(error(
                    EmitErrorKind::UnnamedEntity,
                    "a global variable has no name and cannot be declared in WGSL",
                ))
            }
        }
        i += 1;
    }
    // Helper functions: missing names are generated.
    let mut function_names: Vec<String> = Vec::new();
    let mut function_counter: u32 = 0;
    i = 0;
    while i < module.functions.len() {
        let function = match module.functions.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        match &function.name {
            Some(name) => {
                check_decl_name(&mut declared, name.as_str(), "function")?;
                function_names.push(name.clone());
            }
            None => {
                let generated = used.fresh("_emit_fn_", &mut function_counter);
                declared.insert(generated.as_str());
                function_names.push(generated);
            }
        }
        i += 1;
    }
    // Entry point names.
    i = 0;
    while i < module.entry_points.len() {
        let entry = &module.entry_points[i];
        check_decl_name(&mut declared, entry.name.as_str(), "entry point")?;
        i += 1;
    }

    Ok(ModuleNames {
        struct_names,
        struct_decls,
        function_names,
        used,
    })
}

fn check_decl_name(
    declared: &mut NameSet,
    name: &str,
    what: &str,
) -> Result<(), EmitError> {
    if !is_valid_identifier(name) {
        let mut message = String::new();
        message.push_str(what);
        message.push_str(" name ");
        append_quoted(&mut message, name);
        message.push_str(" is not a valid WGSL identifier");
        return Err(error_text(EmitErrorKind::InvalidName, message));
    }
    if !declared.insert(name) {
        let mut message = String::new();
        message.push_str("the module declares more than one item named ");
        append_quoted(&mut message, name);
        message.push_str(" (");
        message.push_str(what);
        message.push(')');
        return Err(error_text(EmitErrorKind::DuplicateName, message));
    }
    Ok(())
}

// ===========================================================================
// Emitter
// ===========================================================================

struct Emitter<'a> {
    module: &'a Module,
    info: &'a ModuleInfo,
    options: &'a EmitOptions,
    names: ModuleNames,
}

/// Emit WGSL for `module`, validating it first with the default
/// [`ValidationOptions`].
pub fn emit_module(module: &Module) -> Result<String, EmitError> {
    emit_module_with_options(module, &EmitOptions::default())
}

/// Emit WGSL for `module` with explicit formatting options. The module is
/// validated first; an invalid module yields [`EmitErrorKind::InvalidIr`].
pub fn emit_module_with_options(
    module: &Module,
    options: &EmitOptions,
) -> Result<String, EmitError> {
    let validation_options = ValidationOptions::default();
    let info = match validate_module(module, &validation_options) {
        Ok(value) => value,
        Err(validation_error) => {
            let mut message = String::new();
            message.push_str("module failed validation before emission: ");
            message.push_str(validation_error.message.as_str());
            return Err(error_text(EmitErrorKind::InvalidIr, message));
        }
    };
    emit_validated(module, &info, options)
}

/// Emit WGSL for a module that has already been validated, reusing its
/// [`ModuleInfo`].
pub fn emit_validated(
    module: &Module,
    info: &ModuleInfo,
    options: &EmitOptions,
) -> Result<String, EmitError> {
    let names = prepare_names(module)?;
    let emitter = Emitter {
        module,
        info,
        options,
        names,
    };
    emitter.emit_module()
}

impl<'a> Emitter<'a> {
    fn emit_module(&self) -> Result<String, EmitError> {
        let mut out = String::new();
        let mut first = true;

        // Module directives come before every declaration, in the order they
        // are stored in the IR.
        self.emit_directives(&mut out, &mut first)?;

        let mut i = 0;
        while i < self.names.struct_decls.len() {
            let type_index = self.names.struct_decls[i];
            self.emit_struct_decl(type_index, &mut out, &mut first)?;
            i += 1;
        }
        i = 0;
        while i < self.module.constants.len() {
            self.emit_constant_decl(i, &mut out, &mut first)?;
            i += 1;
        }
        i = 0;
        while i < self.module.overrides.len() {
            self.emit_override_decl(i, &mut out, &mut first)?;
            i += 1;
        }
        i = 0;
        while i < self.module.global_variables.len() {
            self.emit_global_decl(i, &mut out, &mut first)?;
            i += 1;
        }
        i = 0;
        while i < self.module.functions.len() {
            let function = match self.module.functions.get(i) {
                Some(value) => value,
                None => {
                    i += 1;
                    continue;
                }
            };
            let info = match self.info.functions.get(i) {
                Some(value) => value,
                None => {
                    return Err(error(
                        EmitErrorKind::Internal,
                        "validator did not report a helper function",
                    ))
                }
            };
            let name = match self.names.function_names.get(i) {
                Some(value) => value.clone(),
                None => {
                    return Err(error(
                        EmitErrorKind::Internal,
                        "missing helper function name",
                    ))
                }
            };
            let mut function_emitter = FnEmitter::new(self, function, info, &mut out)?;
            function_emitter.emit(&name, None, &mut first)?;
            i += 1;
        }
        i = 0;
        while i < self.module.entry_points.len() {
            let entry = &self.module.entry_points[i];
            let info = match self.info.entry_points.get(i) {
                Some(value) => &value.function,
                None => {
                    return Err(error(
                        EmitErrorKind::Internal,
                        "validator did not report an entry point",
                    ))
                }
            };
            let mut function_emitter =
                FnEmitter::new(self, &entry.function, info, &mut out)?;
            function_emitter.emit(&entry.name, Some(entry), &mut first)?;
            i += 1;
        }
        Ok(out)
    }

    /// Emit the module directives (`enable`, `requires`, `diagnostic`).
    ///
    /// Each directive is written on its own line in source order, before all
    /// declarations. A flattened comma-separated source list (`enable a, b;`)
    /// therefore re-emits as two directives; re-parsing and re-emitting that
    /// form is textually stable.
    fn emit_directives(&self, out: &mut String, first: &mut bool) -> Result<(), EmitError> {
        let mut i = 0;
        while i < self.module.directives.len() {
            let directive = &self.module.directives[i];
            self.separator(out, first);
            match directive.kind {
                ModuleDirectiveKind::Enable => {
                    if directive.name.is_empty() {
                        return Err(error(
                            EmitErrorKind::InvalidIr,
                            "an `enable` directive has no extension name",
                        ));
                    }
                    out.push_str("enable ");
                    out.push_str(directive.name.as_str());
                    out.push(';');
                }
                ModuleDirectiveKind::Requires => {
                    if directive.name.is_empty() {
                        return Err(error(
                            EmitErrorKind::InvalidIr,
                            "a `requires` directive has no extension name",
                        ));
                    }
                    out.push_str("requires ");
                    out.push_str(directive.name.as_str());
                    out.push(';');
                }
                ModuleDirectiveKind::Diagnostic => {
                    let severity = match directive.severity {
                        Some(value) => value,
                        None => {
                            return Err(error(
                                EmitErrorKind::InvalidIr,
                                "a `diagnostic` directive has no severity",
                            ))
                        }
                    };
                    if directive.name.is_empty() {
                        return Err(error(
                            EmitErrorKind::InvalidIr,
                            "a `diagnostic` directive has no rule name",
                        ));
                    }
                    out.push_str("diagnostic(");
                    out.push_str(severity.as_str());
                    out.push_str(", ");
                    out.push_str(directive.name.as_str());
                    out.push_str(");");
                }
            }
            i += 1;
        }
        Ok(())
    }

    fn separator(&self, out: &mut String, first: &mut bool) {
        if *first {
            *first = false;
        } else {
            out.push('\n');
        }
    }

    fn constant_name(&self, handle: ConstantHandle) -> Result<&str, EmitError> {
        match self.module.get_constant(handle) {
            Some(item) => match &item.name {
                Some(name) => Ok(name.as_str()),
                None => Err(error(
                    EmitErrorKind::UnnamedEntity,
                    "a referenced module constant has no name",
                )),
            },
            None => Err(error(
                EmitErrorKind::InvalidIr,
                "constant handle out of range",
            )),
        }
    }

    fn override_name(&self, handle: OverrideHandle) -> Result<&str, EmitError> {
        match self.module.get_override(handle) {
            Some(item) => match &item.name {
                Some(name) => Ok(name.as_str()),
                None => Err(error(
                    EmitErrorKind::UnnamedEntity,
                    "a referenced pipeline override has no name",
                )),
            },
            None => Err(error(
                EmitErrorKind::InvalidIr,
                "override handle out of range",
            )),
        }
    }

    fn global_name(&self, handle: GlobalVariableHandle) -> Result<&str, EmitError> {
        match self.module.get_global_variable(handle) {
            Some(item) => match &item.name {
                Some(name) => Ok(name.as_str()),
                None => Err(error(
                    EmitErrorKind::UnnamedEntity,
                    "a referenced global variable has no name",
                )),
            },
            None => Err(error(
                EmitErrorKind::InvalidIr,
                "global variable handle out of range",
            )),
        }
    }

    fn function_name(&self, handle: FunctionHandle) -> Result<&str, EmitError> {
        match self.names.function_names.get(handle.index()) {
            Some(name) => Ok(name.as_str()),
            None => Err(error(
                EmitErrorKind::InvalidIr,
                "function handle out of range",
            )),
        }
    }

    // -----------------------------------------------------------------------
    // Type spelling
    // -----------------------------------------------------------------------

    fn type_name(&self, ty: TypeHandle, out: &mut String) -> Result<(), EmitError> {
        self.type_name_depth(ty, out, 0)
    }

    fn type_name_depth(
        &self,
        ty: TypeHandle,
        out: &mut String,
        depth: u32,
    ) -> Result<(), EmitError> {
        if depth > 64 {
            return Err(error(
                EmitErrorKind::UnsupportedType,
                "type nesting is too deep to emit",
            ));
        }
        let type_ref = match self.module.get_type(ty) {
            Some(value) => value,
            None => {
                return Err(error(
                    EmitErrorKind::InvalidIr,
                    "type handle out of range while emitting a type",
                ))
            }
        };
        match &type_ref.inner {
            TypeInner::Scalar(scalar) => append_scalar_name(*scalar, out),
            TypeInner::Vector { size, scalar } => {
                out.push_str(vector_prefix(*size));
                out.push('<');
                append_scalar_name(*scalar, out)?;
                out.push('>');
                Ok(())
            }
            TypeInner::Matrix {
                columns,
                rows,
                scalar,
            } => {
                out.push_str(matrix_prefix(*columns, *rows));
                out.push('<');
                append_scalar_name(*scalar, out)?;
                out.push('>');
                Ok(())
            }
            TypeInner::Atomic(scalar) => {
                out.push_str("atomic<");
                append_scalar_name(*scalar, out)?;
                out.push('>');
                Ok(())
            }
            TypeInner::Pointer { base, space } => {
                out.push_str("ptr<");
                match space {
                    AddressSpace::Function => {
                        out.push_str("function, ");
                        self.type_name_depth(*base, out, depth + 1)?;
                        out.push('>');
                        Ok(())
                    }
                    AddressSpace::Private => {
                        out.push_str("private, ");
                        self.type_name_depth(*base, out, depth + 1)?;
                        out.push('>');
                        Ok(())
                    }
                    AddressSpace::WorkGroup => {
                        out.push_str("workgroup, ");
                        self.type_name_depth(*base, out, depth + 1)?;
                        out.push('>');
                        Ok(())
                    }
                    AddressSpace::Uniform => {
                        out.push_str("uniform, ");
                        self.type_name_depth(*base, out, depth + 1)?;
                        out.push('>');
                        Ok(())
                    }
                    AddressSpace::Storage { access } => {
                        out.push_str("storage, ");
                        self.type_name_depth(*base, out, depth + 1)?;
                        out.push_str(", ");
                        if access.contains(StorageAccess::STORE)
                            || access.contains(StorageAccess::ATOMIC)
                        {
                            out.push_str("read_write");
                        } else {
                            out.push_str("read");
                        }
                        out.push('>');
                        Ok(())
                    }
                    AddressSpace::Handle => Err(error(
                        EmitErrorKind::UnsupportedType,
                        "a pointer into the handle address space has no WGSL spelling",
                    )),
                }
            }
            TypeInner::Array { base, size, .. } => {
                out.push_str("array<");
                self.type_name_depth(*base, out, depth + 1)?;
                match size {
                    ArraySize::Dynamic => {}
                    ArraySize::Constant(count) => {
                        out.push_str(", ");
                        append_u32(out, *count);
                    }
                    ArraySize::Pending(handle) => {
                        out.push_str(", ");
                        out.push_str(self.override_name(*handle)?);
                    }
                }
                out.push('>');
                Ok(())
            }
            TypeInner::Struct { .. } => match self.names.struct_names.get(ty.index()) {
                Some(Some(name)) => {
                    out.push_str(name.as_str());
                    Ok(())
                }
                _ => Err(error(
                    EmitErrorKind::UnsupportedType,
                    "struct type has no emitted name",
                )),
            },
            TypeInner::Image {
                dim,
                arrayed,
                class,
            } => self.image_type_name(*dim, *arrayed, *class, out),
            TypeInner::Sampler { comparison } => {
                if *comparison {
                    out.push_str("sampler_comparison");
                } else {
                    out.push_str("sampler");
                }
                Ok(())
            }
            TypeInner::BindingArray { base, size } => {
                out.push_str("binding_array<");
                self.type_name_depth(*base, out, depth + 1)?;
                out.push_str(", ");
                match size {
                    ArraySize::Constant(count) => append_u32(out, *count),
                    ArraySize::Pending(handle) => {
                        out.push_str(self.override_name(*handle)?);
                    }
                    ArraySize::Dynamic => {
                        return Err(error(
                            EmitErrorKind::UnsupportedType,
                            "runtime-sized binding arrays have no WGSL spelling",
                        ))
                    }
                }
                out.push('>');
                Ok(())
            }
            TypeInner::AccelerationStructure { .. } => Err(error(
                EmitErrorKind::UnsupportedType,
                "acceleration structure types have no WGSL spelling in this subset",
            )),
            TypeInner::RayQuery { .. } => Err(error(
                EmitErrorKind::UnsupportedType,
                "ray query types have no WGSL spelling in this subset",
            )),
        }
    }

    fn image_type_name(
        &self,
        dim: ImageDimension,
        arrayed: bool,
        class: ImageClass,
        out: &mut String,
    ) -> Result<(), EmitError> {
        match class {
            ImageClass::Sampled { kind, multi } => {
                let texel = texel_scalar_name(kind)?;
                if multi {
                    if dim != ImageDimension::D2 || arrayed {
                        return Err(error(
                            EmitErrorKind::UnsupportedType,
                            "multisampled textures must be non-arrayed 2D textures",
                        ));
                    }
                    out.push_str("texture_multisampled_2d<");
                    out.push_str(texel);
                    out.push('>');
                    return Ok(());
                }
                out.push_str("texture_");
                out.push_str(image_dim_suffix(dim));
                if arrayed {
                    out.push_str("_array");
                }
                out.push('<');
                out.push_str(texel);
                out.push('>');
                Ok(())
            }
            ImageClass::Depth { multi } => {
                if multi {
                    if dim != ImageDimension::D2 || arrayed {
                        return Err(error(
                            EmitErrorKind::UnsupportedType,
                            "multisampled depth textures must be non-arrayed 2D textures",
                        ));
                    }
                    out.push_str("texture_depth_multisampled_2d");
                    return Ok(());
                }
                match dim {
                    ImageDimension::D2 | ImageDimension::Cube => {
                        out.push_str("texture_depth_");
                        out.push_str(image_dim_suffix(dim));
                        if arrayed {
                            out.push_str("_array");
                        }
                        Ok(())
                    }
                    _ => Err(error(
                        EmitErrorKind::UnsupportedType,
                        "depth textures exist only for 2D and cube dimensions in WGSL",
                    )),
                }
            }
            ImageClass::External => {
                if dim != ImageDimension::D2 || arrayed {
                    return Err(error(
                        EmitErrorKind::UnsupportedType,
                        "texture_external is a non-arrayed 2D image type",
                    ));
                }
                out.push_str("texture_external");
                Ok(())
            }
            ImageClass::Storage { format, access } => {
                if dim == ImageDimension::Cube || (arrayed && dim != ImageDimension::D2) {
                    return Err(error(
                        EmitErrorKind::UnsupportedType,
                        "storage textures support 1D, 2D, 2D-array and 3D dimensions",
                    ));
                }
                out.push_str("texture_storage_");
                out.push_str(image_dim_suffix(dim));
                if arrayed {
                    out.push_str("_array");
                }
                out.push('<');
                out.push_str(format.wgsl_name());
                out.push_str(", ");
                if access.contains(StorageAccess::LOAD) && access.contains(StorageAccess::STORE) {
                    out.push_str("read_write");
                } else if access.contains(StorageAccess::STORE) {
                    out.push_str("write");
                } else {
                    out.push_str("read");
                }
                out.push('>');
                Ok(())
            }
        }
    }

    // -----------------------------------------------------------------------
    // Struct declarations
    // -----------------------------------------------------------------------

    fn emit_struct_decl(
        &self,
        type_index: usize,
        out: &mut String,
        first: &mut bool,
    ) -> Result<(), EmitError> {
        let type_ref = match self.module.types.get(type_index) {
            Some(value) => value,
            None => return Ok(()),
        };
        let members = match &type_ref.inner {
            TypeInner::Struct { members, size } => (*size, members.clone()),
            _ => return Ok(()),
        };
        let struct_size = members.0;
        let members = members.1;
        let name = match self.names.struct_names.get(type_index) {
            Some(Some(value)) => value.clone(),
            _ => {
                return Err(error(
                    EmitErrorKind::Internal,
                    "struct declaration has no emitted name",
                ))
            }
        };
        // Check that the effective layout can be reproduced by @align/@size.
        let mut offset: u32 = 0;
        let mut max_align: u32 = 1;
        let mut last_is_runtime = false;
        let mut i = 0;
        while i < members.len() {
            let member = &members[i];
            let natural = natural_layout(self.module, member.ty, 0)?;
            if member.align == 0 || (member.align & (member.align - 1)) != 0 {
                return Err(error(
                    EmitErrorKind::UnsupportedLayout,
                    "struct member alignment is not a power of two",
                ));
            }
            let aligned = match round_up_u32(offset, member.align) {
                Some(value) => value,
                None => {
                    return Err(error(
                        EmitErrorKind::UnsupportedLayout,
                        "struct member offset overflows",
                    ))
                }
            };
            if aligned != member.offset {
                let mut message = String::new();
                message.push_str("struct ");
                append_quoted(&mut message, name.as_str());
                message.push_str(" member ");
                append_u32(&mut message, i as u32);
                message.push_str(" has offset ");
                append_u32(&mut message, member.offset);
                message.push_str(" which the natural WGSL layout (offset ");
                append_u32(&mut message, aligned);
                message.push_str(") cannot reproduce");
                return Err(error_text(EmitErrorKind::UnsupportedLayout, message));
            }
            if member.align > max_align {
                max_align = member.align;
            }
            match natural.size {
                Some(natural_size) => {
                    if member.size < natural_size {
                        return Err(error(
                            EmitErrorKind::UnsupportedLayout,
                            "struct member size is smaller than its natural size",
                        ));
                    }
                    match member.offset.checked_add(member.size) {
                        Some(end) => offset = end,
                        None => {
                            return Err(error(
                                EmitErrorKind::UnsupportedLayout,
                                "struct size overflows",
                            ))
                        }
                    }
                }
                None => {
                    last_is_runtime = true;
                    offset = member.offset;
                }
            }
            i += 1;
        }
        let expected_size = if last_is_runtime {
            offset
        } else {
            match round_up_u32(offset, max_align) {
                Some(value) => value,
                None => {
                    return Err(error(
                        EmitErrorKind::UnsupportedLayout,
                        "struct size overflows",
                    ))
                }
            }
        };
        if expected_size != struct_size {
            let mut message = String::new();
            message.push_str("struct ");
            append_quoted(&mut message, name.as_str());
            message.push_str(" has size ");
            append_u32(&mut message, struct_size);
            message.push_str(" but its member layout computes ");
            append_u32(&mut message, expected_size);
            return Err(error_text(EmitErrorKind::UnsupportedLayout, message));
        }

        self.separator(out, first);
        out.push_str("struct ");
        out.push_str(name.as_str());
        out.push_str(" {\n");
        i = 0;
        while i < members.len() {
            let member = &members[i];
            let member_name = match &member.name {
                Some(value) => value.as_str(),
                None => {
                    return Err(error(
                        EmitErrorKind::UnnamedEntity,
                        "anonymous struct members cannot be declared in WGSL",
                    ))
                }
            };
            if !is_valid_identifier(member_name) {
                return Err(error_text(
                    EmitErrorKind::InvalidName,
                    message_with_name(
                        "struct member name `",
                        member_name,
                        "` is not a valid WGSL identifier",
                    ),
                ));
            }
            self.write_indent(out, 1);
            if let Some(binding) = &member.binding {
                self.append_binding_attrs(binding, out)?;
            }
            let natural = natural_layout(self.module, member.ty, 0)?;
            if member.align != natural.align {
                out.push_str("@align(");
                append_u32(out, member.align);
                out.push_str(") ");
            }
            if let Some(natural_size) = natural.size {
                if member.size != natural_size {
                    out.push_str("@size(");
                    append_u32(out, member.size);
                    out.push_str(") ");
                }
            }
            out.push_str(member_name);
            out.push_str(": ");
            self.type_name(member.ty, out)?;
            if i + 1 < members.len() {
                out.push(',');
            }
            out.push('\n');
            i += 1;
        }
        out.push_str("}\n");
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Binding attributes
    // -----------------------------------------------------------------------

    fn append_binding_attrs(&self, binding: &Binding, out: &mut String) -> Result<(), EmitError> {
        match binding {
            Binding::BuiltIn(builtin) => {
                out.push_str("@builtin(");
                out.push_str(builtin.wgsl_name());
                out.push(')');
                if let BuiltIn::Position { invariant: true } = builtin {
                    out.push_str(" @invariant");
                }
                out.push(' ');
                Ok(())
            }
            Binding::Location {
                location,
                interpolation,
                sampling,
                blend_src,
            } => {
                out.push_str("@location(");
                append_u32(out, *location);
                out.push(')');
                let mut interp = *interpolation;
                if interp.is_none() && sampling.is_some() {
                    interp = Some(crate::naga_ir::Interpolation::Perspective);
                }
                if let Some(interp_value) = interp {
                    out.push_str(" @interpolate(");
                    out.push_str(interp_value.wgsl_name());
                    if let Some(sampling_value) = sampling {
                        out.push_str(", ");
                        out.push_str(sampling_value.wgsl_name());
                    }
                    out.push(')');
                }
                if let Some(blend) = blend_src {
                    out.push_str(" @blend_src(");
                    append_u32(out, *blend);
                    out.push(')');
                }
                out.push(' ');
                Ok(())
            }
        }
    }

    // -----------------------------------------------------------------------
    // Constants, overrides, global variables
    // -----------------------------------------------------------------------

    fn emit_constant_decl(
        &self,
        index: usize,
        out: &mut String,
        first: &mut bool,
    ) -> Result<(), EmitError> {
        let item = match self.module.constants.get(index) {
            Some(value) => value,
            None => return Ok(()),
        };
        let name = match &item.name {
            Some(value) => value.clone(),
            None => {
                return Err(error(
                    EmitErrorKind::UnnamedEntity,
                    "a module constant has no name",
                ))
            }
        };
        self.separator(out, first);
        out.push_str("const ");
        out.push_str(name.as_str());
        out.push_str(": ");
        self.type_name(item.ty, out)?;
        out.push_str(" = ");
        self.append_global_expr(item.init, out, 0)?;
        out.push_str(";\n");
        Ok(())
    }

    fn emit_override_decl(
        &self,
        index: usize,
        out: &mut String,
        first: &mut bool,
    ) -> Result<(), EmitError> {
        let item = match self.module.overrides.get(index) {
            Some(value) => value,
            None => return Ok(()),
        };
        let name = match &item.name {
            Some(value) => value.clone(),
            None => {
                return Err(error(
                    EmitErrorKind::UnnamedEntity,
                    "a pipeline override has no name",
                ))
            }
        };
        self.separator(out, first);
        if let Some(id) = item.id {
            out.push_str("@id(");
            append_u32(out, id as u32);
            out.push_str(")\n");
        }
        out.push_str("override ");
        out.push_str(name.as_str());
        out.push_str(": ");
        self.type_name(item.ty, out)?;
        if let Some(init) = item.init {
            out.push_str(" = ");
            self.append_global_expr(init, out, 0)?;
        }
        out.push_str(";\n");
        Ok(())
    }

    fn emit_global_decl(
        &self,
        index: usize,
        out: &mut String,
        first: &mut bool,
    ) -> Result<(), EmitError> {
        let item = match self.module.global_variables.get(index) {
            Some(value) => value,
            None => return Ok(()),
        };
        let name = match &item.name {
            Some(value) => value.clone(),
            None => {
                return Err(error(
                    EmitErrorKind::UnnamedEntity,
                    "a global variable has no name",
                ))
            }
        };
        if item.memory_decorations != MemoryDecorations::NONE {
            return Err(error(
                EmitErrorKind::UnsupportedMemoryDecoration,
                "memory decorations (@coherent/@volatile) cannot be parsed by this crate's WGSL parser",
            ));
        }
        self.separator(out, first);
        if let Some(binding) = &item.binding {
            out.push_str("@group(");
            append_u32(out, binding.group);
            out.push_str(") @binding(");
            append_u32(out, binding.binding);
            out.push_str(")\n");
        }
        match &item.space {
            AddressSpace::Handle => {
                out.push_str("var ");
                out.push_str(name.as_str());
                out.push_str(": ");
                self.type_name(item.ty, out)?;
                out.push_str(";\n");
            }
            AddressSpace::Function => {
                return Err(error(
                    EmitErrorKind::UnsupportedType,
                    "a module-scope variable cannot live in the function address space",
                ))
            }
            AddressSpace::Private => {
                out.push_str("var<private> ");
                out.push_str(name.as_str());
                out.push_str(": ");
                self.type_name(item.ty, out)?;
                if let Some(init) = item.init {
                    out.push_str(" = ");
                    self.append_global_expr(init, out, 0)?;
                }
                out.push_str(";\n");
            }
            AddressSpace::WorkGroup => {
                out.push_str("var<workgroup> ");
                out.push_str(name.as_str());
                out.push_str(": ");
                self.type_name(item.ty, out)?;
                out.push_str(";\n");
            }
            AddressSpace::Uniform => {
                out.push_str("var<uniform> ");
                out.push_str(name.as_str());
                out.push_str(": ");
                self.type_name(item.ty, out)?;
                out.push_str(";\n");
            }
            AddressSpace::Storage { access } => {
                out.push_str("var<storage, ");
                if access.contains(StorageAccess::STORE)
                    || access.contains(StorageAccess::ATOMIC)
                {
                    out.push_str("read_write");
                } else {
                    out.push_str("read");
                }
                out.push_str("> ");
                out.push_str(name.as_str());
                out.push_str(": ");
                self.type_name(item.ty, out)?;
                out.push_str(";\n");
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Inline (module-scope) expressions
    // -----------------------------------------------------------------------

    fn global_expr(&self, handle: ExpressionHandle) -> Result<&Expression, EmitError> {
        match self.module.get_global_expression(handle) {
            Some(value) => Ok(value),
            None => Err(error(
                EmitErrorKind::InvalidIr,
                "global expression handle out of range",
            )),
        }
    }

    fn global_expr_type(&self, handle: ExpressionHandle) -> Result<ResolvedType, EmitError> {
        match self.info.global_expression_types.get(handle.index()) {
            Some(value) => Ok(*value),
            None => Err(error(
                EmitErrorKind::Internal,
                "validator did not report a global expression type",
            )),
        }
    }

    /// The precedence of an `i32::MIN` / `i64::MIN` literal, or of
    /// `-<min literal>` (which wraps back to the same minimum value and is
    /// emitted like the bare literal): `i32::MIN` is the unary-minus-looking
    /// `-2147483648` (precedence 90), `i64::MIN` is the subtraction
    /// `-9223372036854775807li - 1li` (precedence 70).
    fn global_expr_min_int_prec(&self, handle: ExpressionHandle) -> Option<u8> {
        let literal = match self.module.get_global_expression(handle) {
            Some(Expression::Literal(literal)) => *literal,
            Some(Expression::Unary {
                op: UnaryOperator::Negate,
                expr,
            }) => match self.module.get_global_expression(*expr) {
                Some(Expression::Literal(literal)) => *literal,
                _ => return None,
            },
            _ => return None,
        };
        match literal {
            Literal::I32(value) if value == i32::MIN => Some(90),
            Literal::I64(value) if value == i64::MIN => Some(70),
            _ => None,
        }
    }

    fn global_expr_prec(&self, handle: ExpressionHandle) -> u8 {
        if let Some(prec) = self.global_expr_min_int_prec(handle) {
            return prec;
        }
        match self.module.get_global_expression(handle) {
            Some(Expression::Literal(literal)) => {
                if literal_is_negative(*literal) {
                    90
                } else {
                    100
                }
            }
            Some(Expression::Unary { .. }) => 90,
            Some(Expression::Binary { op, .. }) => binary_precedence(*op),
            _ => 100,
        }
    }

    fn global_expr_is_shift(&self, handle: ExpressionHandle) -> bool {
        match self.module.get_global_expression(handle) {
            Some(Expression::Binary { op, .. }) => binary_is_shift(*op),
            _ => false,
        }
    }

    fn global_expr_is_comparison(&self, handle: ExpressionHandle) -> bool {
        match self.module.get_global_expression(handle) {
            Some(Expression::Binary { op, .. }) => binary_is_comparison(*op),
            _ => false,
        }
    }

    /// Append the inline spelling of a global expression (an initializer, an
    /// override default or a workgroup-size expression).
    fn append_global_expr(
        &self,
        handle: ExpressionHandle,
        out: &mut String,
        depth: u32,
    ) -> Result<(), EmitError> {
        if depth > 256 {
            return Err(error(
                EmitErrorKind::UnsupportedExpression,
                "expression nesting is too deep to emit",
            ));
        }
        let expression = self.global_expr(handle)?.clone();
        match &expression {
            Expression::Literal(literal) => append_literal_inline(*literal, out),
            Expression::Constant(handle) => {
                out.push_str(self.constant_name(*handle)?);
                Ok(())
            }
            Expression::Override(handle) => {
                out.push_str(self.override_name(*handle)?);
                Ok(())
            }
            Expression::ZeroValue(ty) => self.append_zero_value(*ty, out),
            Expression::Compose { ty, components } => {
                self.type_name(*ty, out)?;
                out.push('(');
                let mut i = 0;
                while i < components.len() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.append_global_expr(components[i], out, depth + 1)?;
                    i += 1;
                }
                out.push(')');
                Ok(())
            }
            Expression::Access { base, index } => {
                self.append_global_postfix_base(*base, out, depth + 1)?;
                out.push('[');
                self.append_global_expr(*index, out, depth + 1)?;
                out.push(']');
                Ok(())
            }
            Expression::AccessIndex { base, index } => {
                let base_type = self.global_expr_type(*base)?;
                self.append_global_postfix_base(*base, out, depth + 1)?;
                append_access_index_suffix(self.module, base_type.base, *index, out)
            }
            Expression::Splat { size, value } => {
                let operand_type = self.global_expr_type(*value)?;
                let scalar = match resolved_scalar_of_value(self.module, operand_type) {
                    Some(value) => value,
                    None => {
                        return Err(error(
                            EmitErrorKind::UnsupportedExpression,
                            "splat operand is not a scalar",
                        ))
                    }
                };
                out.push_str(vector_prefix(*size));
                out.push('<');
                append_scalar_name(scalar, out)?;
                out.push_str(">(");
                self.append_global_expr(*value, out, depth + 1)?;
                out.push(')');
                Ok(())
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                self.append_global_postfix_base(*vector, out, depth + 1)?;
                out.push('.');
                let mut i = 0;
                let count = size.count() as usize;
                while i < count {
                    out.push(pattern[i].as_char());
                    i += 1;
                }
                Ok(())
            }
            Expression::Unary { op, expr } => {
                // `-i32::MIN` wraps back to `i32::MIN` / `-i64::MIN` wraps
                // back to `i64::MIN`; emit the minimum value itself rather
                // than a double negation (and avoid `--` tokenization).
                if let UnaryOperator::Negate = op {
                    if let Some(Expression::Literal(literal)) =
                        self.module.get_global_expression(*expr)
                    {
                        if literal_is_min_int(*literal) {
                            let mut text = String::new();
                            append_min_int_inline(*literal, &mut text);
                            out.push_str(text.as_str());
                            return Ok(());
                        }
                    }
                }
                out.push_str(unary_operator(*op));
                let prec = self.global_expr_prec(*expr);
                if prec <= 90 {
                    out.push('(');
                    self.append_global_expr(*expr, out, depth + 1)?;
                    out.push(')');
                } else {
                    self.append_global_expr(*expr, out, depth + 1)?;
                }
                Ok(())
            }
            Expression::Binary { op, left, right } => {
                let prec = binary_precedence(*op);
                let mut left_parens = self.global_expr_prec(*left) < prec;
                let mut right_parens = self.global_expr_prec(*right) <= prec;
                if binary_is_shift(*op) {
                    // WGSL requires parentheses when chaining shifts:
                    // `(a << b) << c` and `a << (b << c)`, never `a << b << c`.
                    if self.global_expr_is_shift(*left) {
                        left_parens = true;
                    }
                    if self.global_expr_is_shift(*right) {
                        right_parens = true;
                    }
                }
                if binary_is_comparison(*op) {
                    // All six relational/equality operators form one
                    // non-associative class: both operands that are themselves
                    // comparisons must be parenthesized.
                    if self.global_expr_is_comparison(*left) {
                        left_parens = true;
                    }
                    if self.global_expr_is_comparison(*right) {
                        right_parens = true;
                    }
                }
                if left_parens {
                    out.push('(');
                    self.append_global_expr(*left, out, depth + 1)?;
                    out.push(')');
                } else {
                    self.append_global_expr(*left, out, depth + 1)?;
                }
                out.push(' ');
                out.push_str(access_operator(*op));
                out.push(' ');
                if right_parens {
                    out.push('(');
                    self.append_global_expr(*right, out, depth + 1)?;
                    out.push(')');
                } else {
                    self.append_global_expr(*right, out, depth + 1)?;
                }
                Ok(())
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                out.push_str("select(");
                self.append_global_expr(*reject, out, depth + 1)?;
                out.push_str(", ");
                self.append_global_expr(*accept, out, depth + 1)?;
                out.push_str(", ");
                self.append_global_expr(*condition, out, depth + 1)?;
                out.push(')');
                Ok(())
            }
            Expression::Relational { fun, argument } => {
                out.push_str(relational_name(*fun));
                out.push('(');
                self.append_global_expr(*argument, out, depth + 1)?;
                out.push(')');
                Ok(())
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                out.push_str(math_name(*fun));
                out.push('(');
                self.append_global_expr(*arg, out, depth + 1)?;
                if let Some(value) = arg1 {
                    out.push_str(", ");
                    self.append_global_expr(*value, out, depth + 1)?;
                }
                if let Some(value) = arg2 {
                    out.push_str(", ");
                    self.append_global_expr(*value, out, depth + 1)?;
                }
                if let Some(value) = arg3 {
                    out.push_str(", ");
                    self.append_global_expr(*value, out, depth + 1)?;
                }
                out.push(')');
                Ok(())
            }
            Expression::As { expr, target } => {
                let operand_type = self.global_expr_type(*expr)?;
                self.append_conversion(*expr, operand_type, *target, out, depth + 1, true)
            }
            Expression::Bitcast { expr, ty } => {
                out.push_str("bitcast<");
                self.type_name(*ty, out)?;
                out.push_str(">(");
                self.append_global_expr(*expr, out, depth + 1)?;
                out.push(')');
                Ok(())
            }
            _ => Err(error(
                EmitErrorKind::UnsupportedExpression,
                "expression form is not allowed in a global initializer",
            )),
        }
    }

    fn append_global_postfix_base(
        &self,
        handle: ExpressionHandle,
        out: &mut String,
        depth: u32,
    ) -> Result<(), EmitError> {
        if self.global_expr_prec(handle) < 100 {
            out.push('(');
            self.append_global_expr(handle, out, depth)?;
            out.push(')');
            Ok(())
        } else {
            self.append_global_expr(handle, out, depth)
        }
    }

    fn append_zero_value(&self, ty: TypeHandle, out: &mut String) -> Result<(), EmitError> {
        let inner = match self.module.type_inner(ty) {
            Some(value) => value,
            None => {
                return Err(error(
                    EmitErrorKind::InvalidIr,
                    "zero-value type handle out of range",
                ))
            }
        };
        match inner {
            TypeInner::Scalar(scalar) => {
                let literal = match scalar.kind {
                    ScalarKind::Bool => Literal::Bool(false),
                    ScalarKind::Sint => {
                        if scalar.width == 8 {
                            Literal::I64(0)
                        } else {
                            Literal::I32(0)
                        }
                    }
                    ScalarKind::Uint => {
                        if scalar.width == 8 {
                            Literal::U64(0)
                        } else {
                            Literal::U32(0)
                        }
                    }
                    ScalarKind::Float => {
                        if scalar.width == 2 {
                            Literal::F16(crate::naga_ir::F16::from_bits(0))
                        } else if scalar.width == 8 {
                            Literal::F64(0.0)
                        } else {
                            Literal::F32(0.0)
                        }
                    }
                    ScalarKind::AbstractInt | ScalarKind::AbstractFloat => {
                        return Err(error(
                            EmitErrorKind::UnsupportedType,
                            "abstract scalar zero value cannot be emitted",
                        ))
                    }
                };
                append_literal_inline(literal, out)
            }
            _ => {
                self.type_name(ty, out)?;
                out.push_str("()");
                Ok(())
            }
        }
    }

    /// Append a scalar conversion `As`: `<target>(x)` for scalars,
    /// `vecN<target>(x)` for vectors and `matCxR<target>(x)` for matrices.
    fn append_conversion(
        &self,
        expr: ExpressionHandle,
        operand_type: ResolvedType,
        target: Scalar,
        out: &mut String,
        depth: u32,
        global: bool,
    ) -> Result<(), EmitError> {
        enum Shape {
            Scalar,
            Vector(VectorSize),
            Matrix(VectorSize, VectorSize),
        }
        let shape = match operand_type.base {
            ResolvedBase::Scalar(_) => Shape::Scalar,
            ResolvedBase::Vector { size, .. } => Shape::Vector(size),
            ResolvedBase::Matrix { columns, rows, .. } => Shape::Matrix(columns, rows),
            ResolvedBase::Type(th) => match self.module.type_inner(th) {
                Some(TypeInner::Scalar(_)) => Shape::Scalar,
                Some(TypeInner::Vector { size, .. }) => Shape::Vector(*size),
                Some(TypeInner::Matrix { columns, rows, .. }) => {
                    Shape::Matrix(*columns, *rows)
                }
                _ => {
                    return Err(error(
                        EmitErrorKind::UnsupportedExpression,
                        "scalar conversion applied to a value whose shape is not scalar, vector or matrix",
                    ))
                }
            },
        };
        match shape {
            Shape::Scalar => {
                append_scalar_name(target, out)?;
                out.push('(');
            }
            Shape::Vector(size) => {
                out.push_str(vector_prefix(size));
                out.push('<');
                append_scalar_name(target, out)?;
                out.push_str(">(");
            }
            Shape::Matrix(columns, rows) => {
                out.push_str(matrix_prefix(columns, rows));
                out.push('<');
                append_scalar_name(target, out)?;
                out.push_str(">(");
            }
        }
        if global {
            self.append_global_expr(expr, out, depth)?;
        } else {
            return Err(error(
                EmitErrorKind::Internal,
                "append_conversion called without a global expression arena",
            ));
        }
        out.push(')');
        Ok(())
    }

    fn write_indent(&self, out: &mut String, level: usize) {
        let mut total = level * self.options.indent_width;
        if total > 512 {
            total = 512;
        }
        let mut i = 0;
        while i < total {
            out.push(' ');
            i += 1;
        }
    }
}

// FnEmitter is defined below.
// ===========================================================================
// Expression-graph helpers
// ===========================================================================

use crate::naga_ir::{Block, SwitchCase, SwitchValue};

/// Append every expression handle directly referenced by `expression`.
fn expression_operand_handles(expression: &Expression, out: &mut Vec<ExpressionHandle>) {
    match expression {
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. } => {}
        Expression::Compose { components, .. } => {
            let mut i = 0;
            while i < components.len() {
                out.push(components[i]);
                i += 1;
            }
        }
        Expression::Access { base, index } => {
            out.push(*base);
            out.push(*index);
        }
        Expression::AccessIndex { base, .. } => out.push(*base),
        Expression::Splat { value, .. } => out.push(*value),
        Expression::Swizzle { vector, .. } => out.push(*vector),
        Expression::Load { pointer } => out.push(*pointer),
        Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            out.push(*image);
            out.push(*sampler);
            out.push(*coordinate);
            if let Some(handle) = array_index {
                out.push(*handle);
            }
            if let Some(handle) = offset {
                out.push(*handle);
            }
            match level {
                SampleLevel::Auto | SampleLevel::Zero => {}
                SampleLevel::Exact(handle) | SampleLevel::Bias(handle) => out.push(*handle),
                SampleLevel::Gradient { x, y } => {
                    out.push(*x);
                    out.push(*y);
                }
            }
            if let Some(handle) = depth_ref {
                out.push(*handle);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            out.push(*image);
            out.push(*coordinate);
            if let Some(handle) = array_index {
                out.push(*handle);
            }
            if let Some(handle) = sample {
                out.push(*handle);
            }
            if let Some(handle) = level {
                out.push(*handle);
            }
        }
        Expression::ImageQuery { image, query } => {
            out.push(*image);
            match query {
                ImageQuery::Size { level } => {
                    if let Some(handle) = level {
                        out.push(*handle);
                    }
                }
                ImageQuery::NumLevels
                | ImageQuery::NumLayers
                | ImageQuery::NumSamples => {}
            }
        }
        Expression::Unary { expr, .. } => out.push(*expr),
        Expression::Binary { left, right, .. } => {
            out.push(*left);
            out.push(*right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            out.push(*condition);
            out.push(*accept);
            out.push(*reject);
        }
        Expression::Derivative { expr, .. } => out.push(*expr),
        Expression::Relational { argument, .. } => out.push(*argument),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            out.push(*arg);
            if let Some(handle) = arg1 {
                out.push(*handle);
            }
            if let Some(handle) = arg2 {
                out.push(*handle);
            }
            if let Some(handle) = arg3 {
                out.push(*handle);
            }
        }
        Expression::As { expr, .. } => out.push(*expr),
        Expression::Bitcast { expr, .. } => out.push(*expr),
        Expression::ArrayLength(pointer) => out.push(*pointer),
    }
}

/// Append every expression handle directly referenced by `statement` (not
/// descending into nested blocks).
fn statement_direct_handles(statement: &Statement, out: &mut Vec<ExpressionHandle>) {
    match statement {
        Statement::Block(_)
        | Statement::Break
        | Statement::Continue
        | Statement::Kill
        | Statement::ControlBarrier(_)
        | Statement::MemoryBarrier(_) => {}
        Statement::If { condition, .. } => out.push(*condition),
        Statement::Switch { selector, .. } => out.push(*selector),
        Statement::Loop { break_if, .. } => {
            if let Some(handle) = break_if {
                out.push(*handle);
            }
        }
        Statement::Return { value } => {
            if let Some(handle) = value {
                out.push(*handle);
            }
        }
        Statement::Store { pointer, value } => {
            out.push(*pointer);
            out.push(*value);
        }
        Statement::ImageStore {
            image,
            coordinate,
            array_index,
            value,
        } => {
            out.push(*image);
            out.push(*coordinate);
            if let Some(handle) = array_index {
                out.push(*handle);
            }
            out.push(*value);
        }
        Statement::Atomic {
            pointer,
            fun,
            value,
            result,
        } => {
            out.push(*pointer);
            out.push(*value);
            match fun {
                AtomicFunction::Exchange { compare: Some(handle) } => out.push(*handle),
                _ => {}
            }
            if let Some(handle) = result {
                out.push(*handle);
            }
        }
        Statement::WorkGroupUniformLoad { pointer, result } => {
            out.push(*pointer);
            out.push(*result);
        }
        Statement::Call {
            arguments, result, ..
        } => {
            let mut i = 0;
            while i < arguments.len() {
                out.push(arguments[i]);
                i += 1;
            }
            if let Some(handle) = result {
                out.push(*handle);
            }
        }
    }
}

/// Append every expression handle referenced anywhere in the subtree of
/// `statement`, including nested blocks.
fn statement_subtree_handles(statement: &Statement, out: &mut Vec<ExpressionHandle>) {
    statement_direct_handles(statement, out);
    match statement {
        Statement::Block(block) => walk_block_handles(block, out),
        Statement::If { accept, reject, .. } => {
            walk_block_handles(accept, out);
            walk_block_handles(reject, out);
        }
        Statement::Switch { cases, .. } => {
            let mut i = 0;
            while i < cases.len() {
                walk_block_handles(&cases[i].body, out);
                i += 1;
            }
        }
        Statement::Loop {
            body, continuing, ..
        } => {
            walk_block_handles(body, out);
            walk_block_handles(continuing, out);
        }
        _ => {}
    }
}

fn walk_block_handles(block: &Block, out: &mut Vec<ExpressionHandle>) {
    let mut i = 0;
    while i < block.body.len() {
        statement_subtree_handles(&block.body[i], out);
        i += 1;
    }
}

/// Mark every expression in the transitive operand closure of `initial`.
fn mark_closure(function: &Function, initial: &[ExpressionHandle]) -> Vec<bool> {
    let count = function.expressions.len();
    let mut marks: Vec<bool> = Vec::new();
    let mut i = 0;
    while i < count {
        marks.push(false);
        i += 1;
    }
    let mut stack: Vec<ExpressionHandle> = Vec::new();
    i = 0;
    while i < initial.len() {
        let handle = initial[i];
        if handle.index() < count && !marks[handle.index()] {
            marks[handle.index()] = true;
            stack.push(handle);
        }
        i += 1;
    }
    loop {
        match stack.pop() {
            Some(handle) => {
                if let Some(expression) = function.get_expression(handle) {
                    let mut operands: Vec<ExpressionHandle> = Vec::new();
                    expression_operand_handles(expression, &mut operands);
                    let mut j = 0;
                    while j < operands.len() {
                        let operand = operands[j];
                        if operand.index() < count && !marks[operand.index()] {
                            marks[operand.index()] = true;
                            stack.push(operand);
                        }
                        j += 1;
                    }
                }
            }
            None => break,
        }
    }
    marks
}

/// Find the first direct `Store` to each local variable, in traversal order,
/// recording the pointer expression's handle.
fn scan_first_local_stores(
    function: &Function,
    block: &Block,
    first_pointer: &mut Vec<Option<u32>>,
) {
    let mut i = 0;
    while i < block.body.len() {
        let statement = &block.body[i];
        match statement {
            Statement::Store { pointer, .. } => {
                match function.get_expression(*pointer) {
                    Some(Expression::LocalVariable(local)) => {
                        if local.index() < first_pointer.len()
                            && first_pointer[local.index()].is_none()
                        {
                            first_pointer[local.index()] = Some(pointer.raw());
                        }
                    }
                    _ => {}
                }
            }
            Statement::Block(inner) => scan_first_local_stores(function, inner, first_pointer),
            Statement::If { accept, reject, .. } => {
                scan_first_local_stores(function, accept, first_pointer);
                scan_first_local_stores(function, reject, first_pointer);
            }
            Statement::Switch { cases, .. } => {
                let mut c = 0;
                while c < cases.len() {
                    scan_first_local_stores(function, &cases[c].body, first_pointer);
                    c += 1;
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                scan_first_local_stores(function, body, first_pointer);
                scan_first_local_stores(function, continuing, first_pointer);
            }
            _ => {}
        }
        i += 1;
    }
}

// ===========================================================================
// Function / entry-point emitter
// ===========================================================================

struct FnEmitter<'a, 'b> {
    emitter: &'b Emitter<'a>,
    function: &'b Function,
    info: &'b FunctionInfo,
    output: &'b mut String,
    indent: usize,
    args: Vec<String>,
    locals: Vec<String>,
    /// Emitted temporary (or result) name per expression handle.
    names: Vec<Option<String>>,
    emitted: Vec<bool>,
    /// True for `CallResult`, `AtomicResult` and `WorkGroupUniformLoadResult`.
    is_result: Vec<bool>,
    /// True when the expression can be inlined at every use without a `let`.
    is_inline: Vec<bool>,
    /// Handles that belong to the operand closure of a named expression.
    named_owned: Vec<bool>,
    /// True once the local variable's `var` declaration has been emitted.
    declared: Vec<bool>,
    /// True when the local variable is declared at the top of the body.
    predeclare: Vec<bool>,
    pool: NameSet,
    temp_counter: u32,
}

impl<'a, 'b> FnEmitter<'a, 'b> {
    fn new(
        emitter: &'b Emitter<'a>,
        function: &'b Function,
        info: &'b FunctionInfo,
        output: &'b mut String,
    ) -> Result<FnEmitter<'a, 'b>, EmitError> {
        let mut pool = emitter.names.used.clone();
        let mut arg_counter: u32 = 0;
        let mut args: Vec<String> = Vec::new();
        let mut i = 0;
        while i < function.arguments.len() {
            args.push(pool.fresh("_emit_a", &mut arg_counter));
            i += 1;
        }
        let mut local_counter: u32 = 0;
        let mut locals: Vec<String> = Vec::new();
        i = 0;
        while i < function.local_variables.len() {
            locals.push(pool.fresh("_emit_v", &mut local_counter));
            i += 1;
        }

        let count = function.expressions.len();
        let mut names: Vec<Option<String>> = Vec::new();
        let mut emitted: Vec<bool> = Vec::new();
        let mut is_result: Vec<bool> = Vec::new();
        let mut is_inline: Vec<bool> = Vec::new();
        i = 0;
        while i < count {
            names.push(None);
            emitted.push(false);
            let result = match function.expressions.get(i) {
                Some(Expression::CallResult(_))
                | Some(Expression::AtomicResult { .. })
                | Some(Expression::WorkGroupUniformLoadResult { .. }) => true,
                _ => false,
            };
            is_result.push(result);
            is_inline.push(false);
            i += 1;
        }

        // Decide which expressions are inlined instead of getting a temporary.
        i = 0;
        while i < count {
            if is_result[i] {
                i += 1;
                continue;
            }
            let expression = match function.expressions.get(i) {
                Some(value) => value,
                None => {
                    i += 1;
                    continue;
                }
            };
            let resolved = match info.expression_types.get(i) {
                Some(value) => *value,
                None => {
                    return Err(error(
                        EmitErrorKind::Internal,
                        "validator did not report an expression type",
                    ))
                }
            };
            let inline = if resolved_is_handle(emitter.module, resolved) {
                true
            } else {
                match expression {
                    Expression::Literal(literal) => !literal_is_negative(*literal),
                    Expression::Constant(_)
                    | Expression::Override(_)
                    | Expression::LocalVariable(_)
                    | Expression::GlobalVariable(_)
                    | Expression::FunctionArgument(_)
                    | Expression::ZeroValue(_) => true,
                    _ => false,
                }
            };
            is_inline[i] = inline;
            i += 1;
        }

        // Named expressions own their whole operand closure: those handles
        // were created at (or before) the source-level `let` declaration.
        let mut named_handles: Vec<ExpressionHandle> = Vec::new();
        i = 0;
        while i < function.named_expressions.len() {
            named_handles.push(function.named_expressions[i].handle);
            i += 1;
        }
        let named_owned = mark_closure(function, &named_handles);

        // Local variable declaration strategy: a local's first direct Store
        // is its declaration unless the local has an explicit initializer, or
        // some expression refers to it at a smaller handle than that store
        // (a hand-built module using the local before its declaration).
        let local_count = function.local_variables.len();
        let mut first_pointer: Vec<Option<u32>> = Vec::new();
        let mut min_ref: Vec<Option<u32>> = Vec::new();
        i = 0;
        while i < local_count {
            first_pointer.push(None);
            min_ref.push(None);
            i += 1;
        }
        scan_first_local_stores(function, &function.body, &mut first_pointer);
        let mut e = 0;
        while e < count {
            if let Some(Expression::LocalVariable(local)) = function.expressions.get(e) {
                let index = local.index();
                if index < local_count {
                    let missing = match min_ref[index] {
                        Some(previous) => (e as u32) < previous,
                        None => true,
                    };
                    if missing {
                        min_ref[index] = Some(e as u32);
                    }
                }
            }
            e += 1;
        }
        let mut predeclare: Vec<bool> = Vec::new();
        i = 0;
        while i < local_count {
            let mut pre = false;
            if let Some(local) = function.local_variables.get(i) {
                if local.init.is_some() {
                    pre = true;
                }
            }
            if !pre {
                match (first_pointer[i], min_ref[i]) {
                    (Some(pointer), Some(minimum)) => {
                        if minimum < pointer {
                            pre = true;
                        }
                    }
                    (None, _) => pre = true,
                    (Some(_), None) => {}
                }
            }
            predeclare.push(pre);
            i += 1;
        }
        let mut declared: Vec<bool> = Vec::new();
        i = 0;
        while i < local_count {
            declared.push(false);
            i += 1;
        }

        Ok(FnEmitter {
            emitter,
            function,
            info,
            output,
            indent: 0,
            args,
            locals,
            names,
            emitted,
            is_result,
            is_inline,
            named_owned,
            declared,
            predeclare,
            pool,
            temp_counter: 0,
        })
    }

    // -----------------------------------------------------------------------
    // Small accessors
    // -----------------------------------------------------------------------

    fn expr(&self, handle: ExpressionHandle) -> Result<&'b Expression, EmitError> {
        let function: &'b Function = self.function;
        match function.get_expression(handle) {
            Some(value) => Ok(value),
            None => Err(error(
                EmitErrorKind::InvalidIr,
                "expression handle out of range",
            )),
        }
    }

    fn expr_type(&self, handle: ExpressionHandle) -> Result<ResolvedType, EmitError> {
        match self.info.expression_types.get(handle.index()) {
            Some(value) => Ok(*value),
            None => Err(error(
                EmitErrorKind::Internal,
                "validator did not report a function expression type",
            )),
        }
    }

    fn local_name(&self, handle: LocalVariableHandle) -> Result<&str, EmitError> {
        match self.locals.get(handle.index()) {
            Some(name) => Ok(name.as_str()),
            None => Err(error(
                EmitErrorKind::InvalidIr,
                "local variable handle out of range",
            )),
        }
    }

    fn arg_name(&self, index: u32) -> Result<&str, EmitError> {
        match self.args.get(index as usize) {
            Some(name) => Ok(name.as_str()),
            None => Err(error(
                EmitErrorKind::InvalidIr,
                "function argument index out of range",
            )),
        }
    }

    fn write_indent(&mut self) {
        let emitter = self.emitter;
        let level = self.indent;
        emitter.write_indent(&mut *self.output, level);
    }

    fn new_temp_name(&mut self) -> String {
        self.pool.fresh("_emit_t", &mut self.temp_counter)
    }

    // -----------------------------------------------------------------------
    // Signature and body
    // -----------------------------------------------------------------------

    fn emit(
        &mut self,
        name: &str,
        entry: Option<&EntryPoint>,
        first: &mut bool,
    ) -> Result<(), EmitError> {
        let emitter = self.emitter;
        emitter.separator(&mut *self.output, first);

        let mut head = String::new();
        if let Some(entry_point) = entry {
            match entry_point.stage {
                ShaderStage::Vertex => head.push_str("@vertex "),
                ShaderStage::Fragment => head.push_str("@fragment "),
                ShaderStage::Compute => {
                    head.push_str("@compute ");
                    self.append_workgroup_size(entry_point, &mut head)?;
                    head.push(' ');
                }
            }
        }
        head.push_str("fn ");
        head.push_str(name);
        head.push('(');
        let mut i = 0;
        while i < self.function.arguments.len() {
            if i > 0 {
                head.push_str(", ");
            }
            let argument = &self.function.arguments[i];
            if entry.is_some() {
                if let Some(binding) = &argument.binding {
                    self.emitter.append_binding_attrs(binding, &mut head)?;
                }
            }
            head.push_str(self.args[i].as_str());
            head.push_str(": ");
            self.emitter.type_name(argument.ty, &mut head)?;
            i += 1;
        }
        head.push(')');
        if let Some(result) = &self.function.result {
            head.push_str(" -> ");
            if entry.is_some() {
                if let Some(binding) = &result.binding {
                    self.emitter.append_binding_attrs(binding, &mut head)?;
                }
            }
            self.emitter.type_name(result.ty, &mut head)?;
        }
        head.push_str(" {\n");
        self.output.push_str(head.as_str());

        self.indent = 1;
        self.emit_top_local_declarations()?;
        let function: &'b Function = self.function;
        let body: &'b Block = &function.body;
        self.emit_block_contents(body)?;
        self.indent = 0;
        self.output.push_str("}\n");
        Ok(())
    }

    fn append_workgroup_size(
        &self,
        entry: &EntryPoint,
        out: &mut String,
    ) -> Result<(), EmitError> {
        out.push_str("@workgroup_size(");
        let mut dim = 0;
        while dim < 3 {
            if dim > 0 {
                out.push_str(", ");
            }
            let mut wrote_override = false;
            if let Some(overrides) = &entry.workgroup_size_overrides {
                if let Some(handle) = overrides[dim] {
                    self.emitter.append_global_expr(handle, out, 0)?;
                    wrote_override = true;
                }
            }
            if !wrote_override {
                append_u32(out, entry.workgroup_size[dim]);
            }
            dim += 1;
        }
        out.push(')');
        Ok(())
    }

    fn emit_top_local_declarations(&mut self) -> Result<(), EmitError> {
        let function: &'b Function = self.function;
        let count = function.local_variables.len();
        let mut i = 0;
        while i < count {
            if !self.predeclare[i] {
                i += 1;
                continue;
            }
            let local = match function.local_variables.get(i) {
                Some(value) => value,
                None => {
                    i += 1;
                    continue;
                }
            };
            let local_name = match self.locals.get(i) {
                Some(value) => value.clone(),
                None => {
                    return Err(error(
                        EmitErrorKind::Internal,
                        "missing local variable name",
                    ))
                }
            };
            let mut type_text = String::new();
            self.emitter.type_name(local.ty, &mut type_text)?;
            let mut value_text: Option<String> = None;
            if let Some(init) = local.init {
                let zero = match self.expr(init)? {
                    Expression::ZeroValue(ty) => *ty == local.ty,
                    _ => false,
                };
                if !zero {
                    self.flush_upto(init.raw() as i64)?;
                    let mut text = String::new();
                    self.operand_text(init, &mut text)?;
                    value_text = Some(text);
                }
            }
            self.write_indent();
            self.output.push_str("var ");
            self.output.push_str(local_name.as_str());
            self.output.push_str(": ");
            self.output.push_str(type_text.as_str());
            if let Some(text) = &value_text {
                self.output.push_str(" = ");
                self.output.push_str(text.as_str());
            }
            self.output.push_str(";\n");
            self.declared[i] = true;
            i += 1;
        }
        Ok(())
    }

    fn emit_block_contents(&mut self, block: &'b Block) -> Result<(), EmitError> {
        let mut i = 0;
        while i < block.body.len() {
            let statement: &'b Statement = &block.body[i];
            self.emit_statement(statement)?;
            i += 1;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Expression emission
    // -----------------------------------------------------------------------

    fn operand_text(
        &self,
        handle: ExpressionHandle,
        out: &mut String,
    ) -> Result<(), EmitError> {
        let index = handle.index();
        if index >= self.names.len() {
            return Err(error(
                EmitErrorKind::InvalidIr,
                "expression handle out of range",
            ));
        }
        match &self.names[index] {
            Some(name) => {
                out.push_str(name.as_str());
                Ok(())
            }
            None => {
                if self.is_inline[index] {
                    return self.inline_leaf_text(handle, out);
                }
                if self.is_result[index] {
                    let mut message = String::new();
                    message.push_str("a call/atomic/workgroupUniformLoad result (expression ");
                    append_u32(&mut message, handle.raw());
                    message.push_str(") is used before its defining statement");
                    return Err(error_text(
                        EmitErrorKind::ResultUsedBeforeDefinition,
                        message,
                    ));
                }
                Err(error(
                    EmitErrorKind::Internal,
                    "expression has no emitted temporary",
                ))
            }
        }
    }

    fn inline_leaf_text(
        &self,
        handle: ExpressionHandle,
        out: &mut String,
    ) -> Result<(), EmitError> {
        let expression = self.expr(handle)?.clone();
        match &expression {
            Expression::Literal(literal) => append_literal_inline(*literal, out),
            Expression::Constant(constant) => {
                out.push_str(self.emitter.constant_name(*constant)?);
                Ok(())
            }
            Expression::Override(over) => {
                out.push_str(self.emitter.override_name(*over)?);
                Ok(())
            }
            Expression::LocalVariable(local) => {
                out.push('&');
                out.push_str(self.local_name(*local)?);
                Ok(())
            }
            Expression::GlobalVariable(global) => {
                if let Some(variable) = self.emitter.module.get_global_variable(*global) {
                    if variable.space != AddressSpace::Handle {
                        out.push('&');
                    }
                }
                out.push_str(self.emitter.global_name(*global)?);
                Ok(())
            }
            Expression::FunctionArgument(index) => {
                out.push_str(self.arg_name(*index)?);
                Ok(())
            }
            Expression::ZeroValue(ty) => self.emitter.append_zero_value(*ty, out),
            Expression::Access { base, index } => {
                self.operand_text(*base, out)?;
                out.push('[');
                self.operand_text(*index, out)?;
                out.push(']');
                Ok(())
            }
            Expression::AccessIndex { base, index } => {
                self.operand_text(*base, out)?;
                out.push('[');
                append_u32(out, *index);
                out.push(']');
                Ok(())
            }
            _ => Err(error(
                EmitErrorKind::UnsupportedExpression,
                "a handle-typed expression cannot be inlined at its use",
            )),
        }
    }

    fn flush_upto(&mut self, limit: i64) -> Result<(), EmitError> {
        if limit < 0 {
            return Ok(());
        }
        let count = self.function.expressions.len();
        let end = if (limit as usize) >= count {
            count
        } else {
            (limit as usize) + 1
        };
        let mut i = 0;
        while i < end {
            if self.emitted[i] || self.is_result[i] || self.is_inline[i] {
                i += 1;
                continue;
            }
            let handle = ExpressionHandle::new(i as u32);
            let mut rhs = String::new();
            self.rhs_of(handle, &mut rhs)?;
            let name = self.new_temp_name();
            self.write_indent();
            self.output.push_str("let ");
            self.output.push_str(name.as_str());
            self.output.push_str(" = ");
            self.output.push_str(rhs.as_str());
            self.output.push_str(";\n");
            self.names[i] = Some(name);
            self.emitted[i] = true;
            i += 1;
        }
        Ok(())
    }

    fn rhs_of(&self, handle: ExpressionHandle, out: &mut String) -> Result<(), EmitError> {
        let expression = self.expr(handle)?.clone();
        match &expression {
            Expression::Literal(literal) => append_literal_temp(*literal, out),
            Expression::Constant(constant) => {
                out.push_str(self.emitter.constant_name(*constant)?);
                Ok(())
            }
            Expression::Override(over) => {
                out.push_str(self.emitter.override_name(*over)?);
                Ok(())
            }
            Expression::ZeroValue(ty) => self.emitter.append_zero_value(*ty, out),
            Expression::Compose { ty, components } => {
                self.emitter.type_name(*ty, out)?;
                out.push('(');
                let mut i = 0;
                while i < components.len() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.operand_text(components[i], out)?;
                    i += 1;
                }
                out.push(')');
                Ok(())
            }
            Expression::Access { base, index } => {
                let base_type = self.expr_type(*base)?;
                if base_type.space.is_some() {
                    out.push_str("&(*");
                    self.operand_text(*base, out)?;
                    out.push(')');
                } else {
                    self.operand_text(*base, out)?;
                }
                out.push('[');
                self.operand_text(*index, out)?;
                out.push(']');
                Ok(())
            }
            Expression::AccessIndex { base, index } => {
                let base_type = self.expr_type(*base)?;
                if base_type.space.is_some() {
                    out.push_str("&(*");
                    self.operand_text(*base, out)?;
                    out.push(')');
                } else {
                    self.operand_text(*base, out)?;
                }
                append_access_index_suffix(self.emitter.module, base_type.base, *index, out)
            }
            Expression::Splat { size, value } => {
                let operand_type = self.expr_type(*value)?;
                let scalar = match resolved_scalar_of_value(self.emitter.module, operand_type) {
                    Some(value) => value,
                    None => {
                        return Err(error(
                            EmitErrorKind::UnsupportedExpression,
                            "splat operand is not a scalar",
                        ))
                    }
                };
                out.push_str(vector_prefix(*size));
                out.push('<');
                append_scalar_name(scalar, out)?;
                out.push_str(">(");
                self.operand_text(*value, out)?;
                out.push(')');
                Ok(())
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                self.operand_text(*vector, out)?;
                out.push('.');
                let mut i = 0;
                let count = size.count() as usize;
                while i < count {
                    out.push(pattern[i].as_char());
                    i += 1;
                }
                Ok(())
            }
            Expression::Load { pointer } => {
                let pointer_type = self.expr_type(*pointer)?;
                if resolved_is_atomic_pointer(self.emitter.module, pointer_type) {
                    out.push_str("atomicLoad(");
                    self.operand_text(*pointer, out)?;
                    out.push(')');
                    return Ok(());
                }
                let place = self.expr(*pointer)?.clone();
                match &place {
                    Expression::LocalVariable(local) => {
                        out.push_str(self.local_name(*local)?);
                        Ok(())
                    }
                    Expression::GlobalVariable(global) => {
                        let is_handle = match self.emitter.module.get_global_variable(*global) {
                            Some(variable) => variable.space == AddressSpace::Handle,
                            None => false,
                        };
                        if is_handle {
                            return Err(error(
                                EmitErrorKind::Internal,
                                "a handle-space global cannot be loaded through a pointer",
                            ));
                        }
                        out.push_str(self.emitter.global_name(*global)?);
                        Ok(())
                    }
                    _ => {
                        out.push('*');
                        self.operand_text(*pointer, out)
                    }
                }
            }
            Expression::ImageSample {
                image,
                sampler,
                gather,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                clamp_to_edge,
            } => self.append_image_sample(
                *image,
                *sampler,
                *gather,
                *coordinate,
                *array_index,
                *offset,
                *level,
                *depth_ref,
                *clamp_to_edge,
                out,
            ),
            Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                out.push_str("textureLoad(");
                self.operand_text(*image, out)?;
                out.push_str(", ");
                self.operand_text(*coordinate, out)?;
                if let Some(value) = array_index {
                    out.push_str(", ");
                    self.operand_text(*value, out)?;
                }
                if let Some(value) = sample {
                    out.push_str(", ");
                    self.operand_text(*value, out)?;
                }
                if let Some(value) = level {
                    out.push_str(", ");
                    self.operand_text(*value, out)?;
                }
                out.push(')');
                Ok(())
            }
            Expression::ImageQuery { image, query } => {
                match query {
                    ImageQuery::Size { level } => {
                        out.push_str("textureDimensions(");
                        self.operand_text(*image, out)?;
                        if let Some(value) = level {
                            out.push_str(", ");
                            self.operand_text(*value, out)?;
                        }
                        out.push(')');
                    }
                    ImageQuery::NumLevels => {
                        out.push_str("textureNumLevels(");
                        self.operand_text(*image, out)?;
                        out.push(')');
                    }
                    ImageQuery::NumLayers => {
                        out.push_str("textureNumLayers(");
                        self.operand_text(*image, out)?;
                        out.push(')');
                    }
                    ImageQuery::NumSamples => {
                        out.push_str("textureNumSamples(");
                        self.operand_text(*image, out)?;
                        out.push(')');
                    }
                }
                Ok(())
            }
            Expression::Unary { op, expr } => {
                out.push_str(unary_operator(*op));
                self.operand_text(*expr, out)
            }
            Expression::Binary { op, left, right } => {
                self.operand_text(*left, out)?;
                out.push(' ');
                out.push_str(access_operator(*op));
                out.push(' ');
                self.operand_text(*right, out)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                out.push_str("select(");
                self.operand_text(*reject, out)?;
                out.push_str(", ");
                self.operand_text(*accept, out)?;
                out.push_str(", ");
                self.operand_text(*condition, out)?;
                out.push(')');
                Ok(())
            }
            Expression::Derivative { axis, ctrl, expr } => {
                out.push_str(derivative_name(*axis, *ctrl));
                out.push('(');
                self.operand_text(*expr, out)?;
                out.push(')');
                Ok(())
            }
            Expression::Relational { fun, argument } => {
                out.push_str(relational_name(*fun));
                out.push('(');
                self.operand_text(*argument, out)?;
                out.push(')');
                Ok(())
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                out.push_str(math_name(*fun));
                out.push('(');
                self.operand_text(*arg, out)?;
                if let Some(value) = arg1 {
                    out.push_str(", ");
                    self.operand_text(*value, out)?;
                }
                if let Some(value) = arg2 {
                    out.push_str(", ");
                    self.operand_text(*value, out)?;
                }
                if let Some(value) = arg3 {
                    out.push_str(", ");
                    self.operand_text(*value, out)?;
                }
                out.push(')');
                Ok(())
            }
            Expression::As { expr, target } => {
                let operand_type = self.expr_type(*expr)?;
                self.append_as(*expr, operand_type, *target, out)
            }
            Expression::Bitcast { expr, ty } => {
                out.push_str("bitcast<");
                self.emitter.type_name(*ty, out)?;
                out.push_str(">(");
                self.operand_text(*expr, out)?;
                out.push(')');
                Ok(())
            }
            Expression::ArrayLength(pointer) => {
                out.push_str("arrayLength(");
                self.operand_text(*pointer, out)?;
                out.push(')');
                Ok(())
            }
            _ => Err(error(
                EmitErrorKind::UnsupportedExpression,
                "this expression form cannot be emitted inside a function body",
            )),
        }
    }

    fn append_as(
        &self,
        expr: ExpressionHandle,
        operand_type: ResolvedType,
        target: Scalar,
        out: &mut String,
    ) -> Result<(), EmitError> {
        // (kind, vector size, matrix columns, matrix rows); kind is 0 for a
        // scalar, 1 for a vector and 2 for a matrix.
        let shape: (u32, VectorSize, VectorSize, VectorSize) = match operand_type.base {
            ResolvedBase::Scalar(_) => (0, VectorSize::Bi, VectorSize::Bi, VectorSize::Bi),
            ResolvedBase::Vector { size, .. } => (1, size, VectorSize::Bi, VectorSize::Bi),
            ResolvedBase::Matrix { columns, rows, .. } => (2, VectorSize::Bi, columns, rows),
            ResolvedBase::Type(th) => match self.emitter.module.type_inner(th) {
                Some(TypeInner::Scalar(_)) => {
                    (0, VectorSize::Bi, VectorSize::Bi, VectorSize::Bi)
                }
                Some(TypeInner::Vector { size, .. }) => {
                    (1, *size, VectorSize::Bi, VectorSize::Bi)
                }
                Some(TypeInner::Matrix {
                    columns, rows, ..
                }) => (2, VectorSize::Bi, *columns, *rows),
                _ => {
                    return Err(error(
                        EmitErrorKind::UnsupportedExpression,
                        "scalar conversion applied to a value whose shape is not scalar, vector or matrix",
                    ))
                }
            },
        };
        let kind = shape.0;
        let size = shape.1;
        let columns = shape.2;
        let rows = shape.3;
        if kind == 0 {
            append_scalar_name(target, out)?;
            out.push('(');
        } else if kind == 1 {
            out.push_str(vector_prefix(size));
            out.push('<');
            append_scalar_name(target, out)?;
            out.push_str(">(");
        } else {
            out.push_str(matrix_prefix(columns, rows));
            out.push('<');
            append_scalar_name(target, out)?;
            out.push_str(">(");
        }
        self.operand_text(expr, out)?;
        out.push(')');
        Ok(())
    }

    fn image_facts(
        &self,
        image: ExpressionHandle,
    ) -> Result<(ImageDimension, bool, ImageClass), EmitError> {
        let image_type = self.expr_type(image)?;
        if image_type.space.is_some() {
            return Err(error(
                EmitErrorKind::UnsupportedImageOperation,
                "the image operand must be a handle value, not a pointer",
            ));
        }
        match image_type.base {
            ResolvedBase::Type(th) => match self.emitter.module.type_inner(th) {
                Some(TypeInner::Image {
                    dim,
                    arrayed,
                    class,
                }) => Ok((*dim, *arrayed, *class)),
                _ => Err(error(
                    EmitErrorKind::UnsupportedImageOperation,
                    "the image operand is not of an image type",
                )),
            },
            _ => Err(error(
                EmitErrorKind::UnsupportedImageOperation,
                "the image operand is not of an image type",
            )),
        }
    }

    fn append_sample_optional(
        &self,
        array_index: Option<ExpressionHandle>,
        offset: Option<ExpressionHandle>,
        out: &mut String,
    ) -> Result<(), EmitError> {
        if let Some(value) = array_index {
            out.push_str(", ");
            self.operand_text(value, out)?;
        }
        if let Some(value) = offset {
            out.push_str(", ");
            self.operand_text(value, out)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn append_image_sample(
        &self,
        image: ExpressionHandle,
        sampler: ExpressionHandle,
        gather: Option<SwizzleComponent>,
        coordinate: ExpressionHandle,
        array_index: Option<ExpressionHandle>,
        offset: Option<ExpressionHandle>,
        level: SampleLevel,
        depth_ref: Option<ExpressionHandle>,
        clamp_to_edge: bool,
        out: &mut String,
    ) -> Result<(), EmitError> {
        let facts = self.image_facts(image)?;
        let is_depth = match facts.2 {
            ImageClass::Depth { .. } => true,
            _ => false,
        };
        if clamp_to_edge {
            if array_index.is_some() || offset.is_some() {
                return Err(error(
                    EmitErrorKind::UnsupportedImageOperation,
                    "textureSampleBaseClampToEdge takes no array index or offset",
                ));
            }
            out.push_str("textureSampleBaseClampToEdge(");
            self.operand_text(image, out)?;
            out.push_str(", ");
            self.operand_text(sampler, out)?;
            out.push_str(", ");
            self.operand_text(coordinate, out)?;
            out.push(')');
            return Ok(());
        }
        if let Some(component) = gather {
            if let Some(depth) = depth_ref {
                out.push_str("textureGatherCompare(");
                self.operand_text(image, out)?;
                out.push_str(", ");
                self.operand_text(sampler, out)?;
                out.push_str(", ");
                self.operand_text(coordinate, out)?;
                out.push_str(", ");
                self.operand_text(depth, out)?;
                self.append_sample_optional(array_index, offset, out)?;
                out.push(')');
                return Ok(());
            }
            out.push_str("textureGather(");
            append_u32(out, component.index() as u32);
            out.push('i');
            out.push_str(", ");
            self.operand_text(image, out)?;
            out.push_str(", ");
            self.operand_text(sampler, out)?;
            out.push_str(", ");
            self.operand_text(coordinate, out)?;
            self.append_sample_optional(array_index, offset, out)?;
            out.push(')');
            return Ok(());
        }
        if let Some(depth) = depth_ref {
            match level {
                SampleLevel::Auto => out.push_str("textureSampleCompare("),
                SampleLevel::Zero | SampleLevel::Exact(_) => {
                    out.push_str("textureSampleCompareLevel(")
                }
                SampleLevel::Bias(_) | SampleLevel::Gradient { .. } => {
                    return Err(error(
                        EmitErrorKind::UnsupportedImageOperation,
                        "a depth comparison sample supports only Auto, Zero and Exact levels",
                    ))
                }
            }
            self.operand_text(image, out)?;
            out.push_str(", ");
            self.operand_text(sampler, out)?;
            out.push_str(", ");
            self.operand_text(coordinate, out)?;
            out.push_str(", ");
            self.operand_text(depth, out)?;
            self.append_sample_optional(array_index, offset, out)?;
            out.push(')');
            return Ok(());
        }
        match level {
            SampleLevel::Auto => {
                out.push_str("textureSample(");
                self.operand_text(image, out)?;
                out.push_str(", ");
                self.operand_text(sampler, out)?;
                out.push_str(", ");
                self.operand_text(coordinate, out)?;
                self.append_sample_optional(array_index, offset, out)?;
            }
            SampleLevel::Zero => {
                out.push_str("textureSampleLevel(");
                self.operand_text(image, out)?;
                out.push_str(", ");
                self.operand_text(sampler, out)?;
                out.push_str(", ");
                self.operand_text(coordinate, out)?;
                out.push_str(", ");
                if is_depth {
                    out.push_str("0i");
                } else {
                    out.push_str("0x0p+0f");
                }
                self.append_sample_optional(array_index, offset, out)?;
            }
            SampleLevel::Exact(value) => {
                out.push_str("textureSampleLevel(");
                self.operand_text(image, out)?;
                out.push_str(", ");
                self.operand_text(sampler, out)?;
                out.push_str(", ");
                self.operand_text(coordinate, out)?;
                out.push_str(", ");
                self.operand_text(value, out)?;
                self.append_sample_optional(array_index, offset, out)?;
            }
            SampleLevel::Bias(value) => {
                out.push_str("textureSampleBias(");
                self.operand_text(image, out)?;
                out.push_str(", ");
                self.operand_text(sampler, out)?;
                out.push_str(", ");
                self.operand_text(coordinate, out)?;
                out.push_str(", ");
                self.operand_text(value, out)?;
                self.append_sample_optional(array_index, offset, out)?;
            }
            SampleLevel::Gradient { x, y } => {
                out.push_str("textureSampleGrad(");
                self.operand_text(image, out)?;
                out.push_str(", ");
                self.operand_text(sampler, out)?;
                out.push_str(", ");
                self.operand_text(coordinate, out)?;
                out.push_str(", ");
                self.operand_text(x, out)?;
                out.push_str(", ");
                self.operand_text(y, out)?;
                self.append_sample_optional(array_index, offset, out)?;
            }
        }
        out.push(')');
        Ok(())
    }
}

fn statement_direct_hi(statement: &Statement) -> i64 {
    let mut handles: Vec<ExpressionHandle> = Vec::new();
    statement_direct_handles(statement, &mut handles);
    let mut hi: i64 = -1;
    let mut i = 0;
    while i < handles.len() {
        let raw = handles[i].raw() as i64;
        if raw > hi {
            hi = raw;
        }
        i += 1;
    }
    hi
}

// The statement emitter lives in its own impl block to keep the file
// readable; it is defined below the first block.

impl<'a, 'b> FnEmitter<'a, 'b> {
    /// Compute the handle up to which expressions must be flushed before a
    /// control-flow statement.
    ///
    /// `mode` is 0 for a nested `Block`, 1 for `If` and 2 for `Loop`
    /// (`Switch` uses [`Self::flush_before_switch`] instead, because its
    /// clause-local named temporaries must not be hoisted). Named expressions
    /// that were created before the statement are candidates for "already
    /// declared" (they are flushed before it); the smallest handle that is
    /// definitely created inside the statement is the boundary.
    fn subtree_min_new(&self, statement: &Statement, mode: u32) -> Option<u32> {
        let mut handles: Vec<ExpressionHandle> = Vec::new();
        statement_subtree_handles(statement, &mut handles);
        let marks = mark_closure(self.function, &handles);
        let mut minimum: Option<u32> = None;
        let mut i = 0;
        while i < marks.len() {
            if !marks[i] {
                i += 1;
                continue;
            }
            let mut candidate = false;
            if mode == 1 || mode == 2 {
                if self.is_result[i] && !self.emitted[i] {
                    candidate = true;
                }
            }
            if !candidate && !self.named_owned[i] && !self.is_inline[i] {
                candidate = true;
            }
            if candidate {
                match minimum {
                    Some(previous) => {
                        if (i as u32) < previous {
                            minimum = Some(i as u32);
                        }
                    }
                    None => minimum = Some(i as u32),
                }
            }
            i += 1;
        }
        if minimum.is_some() || mode != 2 {
            return minimum;
        }
        // Loop fallback: after a re-lowering every temporary is a named
        // expression, so the boundary is the smallest expression in the
        // loop's closure.
        i = 0;
        while i < marks.len() {
            if marks[i] {
                match minimum {
                    Some(previous) => {
                        if (i as u32) < previous {
                            minimum = Some(i as u32);
                        }
                    }
                    None => minimum = Some(i as u32),
                }
            }
            i += 1;
        }
        minimum
    }

    fn flush_before_control_flow(
        &mut self,
        statement: &Statement,
        mode: u32,
    ) -> Result<(), EmitError> {
        if let Some(minimum) = self.subtree_min_new(statement, mode) {
            if minimum > 0 {
                self.flush_upto(minimum as i64 - 1)?;
            }
        }
        Ok(())
    }

    /// Flush the temporaries that must be evaluated before a `switch`
    /// statement.
    ///
    /// The generic [`Self::flush_before_control_flow`] boundary is derived
    /// from handles that are definitely created inside the statement. That
    /// breaks down for `switch` after a re-lowering, where every emitted
    /// temporary is a named expression: a `let` inside one clause can have a
    /// smaller handle than a `CallResult` in the same clause, and would then
    /// be hoisted before the whole `switch` (or into a different clause on a
    /// later round-trip). Instead, this pass flushes exactly the handle
    /// closure that is needed before the switch:
    ///
    /// * the selector's operand closure,
    /// * handles reachable from expressions outside the switch closure
    ///   (used after the switch, or earlier), and
    /// * handles used in more than one clause.
    ///
    /// Handles used only inside a single clause stay un-emitted here and are
    /// emitted at their use inside that clause. Handles are emitted in arena
    /// order, so operands always precede their users.
    fn flush_before_switch(
        &mut self,
        statement: &Statement,
        selector: ExpressionHandle,
        cases: &[SwitchCase],
    ) -> Result<(), EmitError> {
        let count = self.function.expressions.len();
        let mut subtree_handles: Vec<ExpressionHandle> = Vec::new();
        statement_subtree_handles(statement, &mut subtree_handles);
        let subtree_closure = mark_closure(self.function, &subtree_handles);

        let mut needed: Vec<bool> = Vec::new();
        let mut i: usize = 0;
        while i < count {
            needed.push(false);
            i += 1;
        }

        // The selector's operand closure must be available before the switch.
        let mut header_roots: Vec<ExpressionHandle> = Vec::new();
        header_roots.push(selector);
        let header_closure = mark_closure(self.function, &header_roots);
        i = 0;
        while i < count {
            if header_closure[i] {
                needed[i] = true;
            }
            i += 1;
        }

        // Expressions outside the switch's closure that share a handle with
        // it mean that handle is also used outside (before or after the
        // switch), so it must be evaluated before the switch.
        let mut outside_roots: Vec<ExpressionHandle> = Vec::new();
        i = 0;
        while i < count {
            if !subtree_closure[i] {
                outside_roots.push(ExpressionHandle::new(i as u32));
            }
            i += 1;
        }
        let outside_closure = mark_closure(self.function, &outside_roots);
        i = 0;
        while i < count {
            if outside_closure[i] && subtree_closure[i] {
                needed[i] = true;
            }
            i += 1;
        }

        // A handle referenced by more than one clause must not be emitted
        // inside one clause (the other clauses could not see the binding).
        let mut branch_counts: Vec<u32> = Vec::new();
        i = 0;
        while i < count {
            branch_counts.push(0);
            i += 1;
        }
        let mut ci: usize = 0;
        while ci < cases.len() {
            let mut handles: Vec<ExpressionHandle> = Vec::new();
            walk_block_handles(&cases[ci].body, &mut handles);
            let marks = mark_closure(self.function, &handles);
            i = 0;
            while i < count {
                if marks[i] {
                    branch_counts[i] += 1;
                }
                i += 1;
            }
            ci += 1;
        }
        i = 0;
        while i < count {
            if branch_counts[i] >= 2 {
                needed[i] = true;
            }
            i += 1;
        }

        i = 0;
        while i < count {
            if !needed[i] || self.emitted[i] || self.is_inline[i] || self.is_result[i] {
                i += 1;
                continue;
            }
            let handle = ExpressionHandle::new(i as u32);
            let mut rhs = String::new();
            self.rhs_of(handle, &mut rhs)?;
            let name = self.new_temp_name();
            self.write_indent();
            self.output.push_str("let ");
            self.output.push_str(name.as_str());
            self.output.push_str(" = ");
            self.output.push_str(rhs.as_str());
            self.output.push_str(";\n");
            self.names[i] = Some(name);
            self.emitted[i] = true;
            i += 1;
        }
        Ok(())
    }

    fn store_target_text(&self, pointer: ExpressionHandle) -> Result<String, EmitError> {
        let mut out = String::new();
        match self.expr(pointer)? {
            Expression::LocalVariable(local) => out.push_str(self.local_name(*local)?),
            Expression::GlobalVariable(global) => {
                let is_handle = match self.emitter.module.get_global_variable(*global) {
                    Some(variable) => variable.space == AddressSpace::Handle,
                    None => false,
                };
                if is_handle {
                    out.push('*');
                    self.operand_text(pointer, &mut out)?;
                } else {
                    out.push_str(self.emitter.global_name(*global)?);
                }
            }
            _ => {
                out.push('*');
                self.operand_text(pointer, &mut out)?;
            }
        }
        Ok(out)
    }

    fn emit_declaration_store(
        &mut self,
        local_index: usize,
        pointer: ExpressionHandle,
        value: ExpressionHandle,
    ) -> Result<(), EmitError> {
        let function: &'b Function = self.function;
        let local = match function.local_variables.get(local_index) {
            Some(value) => value,
            None => {
                return Err(error(
                    EmitErrorKind::Internal,
                    "local variable handle out of range",
                ))
            }
        };
        let local_ty = local.ty;
        let local_name = match self.locals.get(local_index) {
            Some(value) => value.clone(),
            None => {
                return Err(error(
                    EmitErrorKind::Internal,
                    "missing local variable name",
                ))
            }
        };
        let is_zero = match self.expr(value)? {
            Expression::ZeroValue(ty) => *ty == local_ty,
            _ => false,
        };
        let hi = if pointer.raw() > value.raw() {
            pointer.raw() as i64
        } else {
            value.raw() as i64
        };
        self.flush_upto(hi)?;
        let mut type_text = String::new();
        self.emitter.type_name(local_ty, &mut type_text)?;
        let mut value_text: Option<String> = None;
        if !is_zero {
            let mut text = String::new();
            self.operand_text(value, &mut text)?;
            value_text = Some(text);
        }
        self.write_indent();
        self.output.push_str("var ");
        self.output.push_str(local_name.as_str());
        self.output.push_str(": ");
        self.output.push_str(type_text.as_str());
        if let Some(text) = &value_text {
            self.output.push_str(" = ");
            self.output.push_str(text.as_str());
        }
        self.output.push_str(";\n");
        self.declared[local_index] = true;
        if pointer.index() < self.emitted.len() {
            self.emitted[pointer.index()] = true;
        }
        if value.index() < self.emitted.len() {
            self.emitted[value.index()] = true;
        }
        Ok(())
    }

    fn emit_barrier_statement(&mut self, barrier: Barrier) -> Result<(), EmitError> {
        let allowed = Barrier::STORAGE
            .union(Barrier::WORK_GROUP)
            .union(Barrier::TEXTURE)
            .0;
        if (barrier.0 & !allowed) != 0 {
            return Err(error(
                EmitErrorKind::UnsupportedBarrier,
                "subgroup and unknown barrier flags have no WGSL spelling in this subset",
            ));
        }
        if barrier.is_empty() {
            return Err(error(
                EmitErrorKind::UnsupportedBarrier,
                "an empty barrier has no WGSL spelling",
            ));
        }
        if barrier.contains(Barrier::WORK_GROUP) {
            self.write_indent();
            self.output.push_str("workgroupBarrier();\n");
        }
        if barrier.contains(Barrier::STORAGE) {
            self.write_indent();
            self.output.push_str("storageBarrier();\n");
        }
        if barrier.contains(Barrier::TEXTURE) {
            self.write_indent();
            self.output.push_str("textureBarrier();\n");
        }
        Ok(())
    }

    fn emit_statement(&mut self, statement: &'b Statement) -> Result<(), EmitError> {
        match statement {
            Statement::Block(inner) => {
                self.flush_before_control_flow(statement, 0)?;
                self.write_indent();
                self.output.push_str("{\n");
                self.indent += 1;
                self.emit_block_contents(inner)?;
                self.indent -= 1;
                self.write_indent();
                self.output.push_str("}\n");
                Ok(())
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                self.flush_before_control_flow(statement, 1)?;
                self.flush_upto(condition.raw() as i64)?;
                let mut condition_text = String::new();
                self.operand_text(*condition, &mut condition_text)?;
                self.write_indent();
                self.output.push_str("if (");
                self.output.push_str(condition_text.as_str());
                self.output.push_str(") {\n");
                self.indent += 1;
                self.emit_block_contents(accept)?;
                self.indent -= 1;
                if !reject.is_empty() {
                    self.write_indent();
                    self.output.push_str("} else {\n");
                    self.indent += 1;
                    self.emit_block_contents(reject)?;
                    self.indent -= 1;
                }
                self.write_indent();
                self.output.push_str("}\n");
                Ok(())
            }
            Statement::Switch { selector, cases } => {
                let mut i = 0;
                while i < cases.len() {
                    if cases[i].fall_through {
                        return Err(error(
                            EmitErrorKind::UnsupportedStatement,
                            "switch fall-through cannot be represented in WGSL",
                        ));
                    }
                    i += 1;
                }
                self.flush_upto(selector.raw() as i64)?;
                self.flush_before_switch(statement, *selector, cases)?;
                let mut selector_text = String::new();
                self.operand_text(*selector, &mut selector_text)?;
                self.write_indent();
                self.output.push_str("switch (");
                self.output.push_str(selector_text.as_str());
                self.output.push_str(") {\n");
                self.indent += 1;
                i = 0;
                while i < cases.len() {
                    let case = &cases[i];
                    self.write_indent();
                    match case.value {
                        SwitchValue::I32(value) => {
                            self.output.push_str("case ");
                            let mut literal = String::new();
                            append_literal_inline(Literal::I32(value), &mut literal)?;
                            self.output.push_str(literal.as_str());
                            self.output.push_str(":\n");
                        }
                        SwitchValue::U32(value) => {
                            self.output.push_str("case ");
                            append_u32(&mut self.output, value);
                            self.output.push_str("u:\n");
                        }
                        SwitchValue::Default => {
                            self.output.push_str("default:\n");
                        }
                    }
                    self.write_indent();
                    self.output.push_str("{\n");
                    self.indent += 1;
                    self.emit_block_contents(&case.body)?;
                    self.indent -= 1;
                    self.write_indent();
                    self.output.push_str("}\n");
                    i += 1;
                }
                self.indent -= 1;
                self.write_indent();
                self.output.push_str("}\n");
                Ok(())
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                self.flush_before_control_flow(statement, 2)?;
                self.write_indent();
                self.output.push_str("loop {\n");
                self.indent += 1;
                self.emit_block_contents(body)?;
                if break_if.is_some() || !continuing.is_empty() {
                    self.write_indent();
                    self.output.push_str("continuing {\n");
                    self.indent += 1;
                    self.emit_block_contents(continuing)?;
                    if let Some(condition) = break_if {
                        self.flush_upto(condition.raw() as i64)?;
                        let mut text = String::new();
                        self.operand_text(*condition, &mut text)?;
                        self.write_indent();
                        self.output.push_str("break if ");
                        self.output.push_str(text.as_str());
                        self.output.push_str(";\n");
                    }
                    self.indent -= 1;
                    self.write_indent();
                    self.output.push_str("}\n");
                }
                self.indent -= 1;
                self.write_indent();
                self.output.push_str("}\n");
                Ok(())
            }
            Statement::Break => {
                self.write_indent();
                self.output.push_str("break;\n");
                Ok(())
            }
            Statement::Continue => {
                self.write_indent();
                self.output.push_str("continue;\n");
                Ok(())
            }
            Statement::Return { value } => {
                match value {
                    Some(handle) => {
                        self.flush_upto(handle.raw() as i64)?;
                        let mut text = String::new();
                        self.operand_text(*handle, &mut text)?;
                        self.write_indent();
                        self.output.push_str("return ");
                        self.output.push_str(text.as_str());
                        self.output.push_str(";\n");
                    }
                    None => {
                        self.write_indent();
                        self.output.push_str("return;\n");
                    }
                }
                Ok(())
            }
            Statement::Kill => {
                self.write_indent();
                self.output.push_str("discard;\n");
                Ok(())
            }
            Statement::ControlBarrier(barrier) | Statement::MemoryBarrier(barrier) => {
                self.emit_barrier_statement(*barrier)
            }
            Statement::Store { pointer, value } => {
                let local = match self.expr(*pointer)? {
                    Expression::LocalVariable(local) => Some(*local),
                    _ => None,
                };
                if let Some(local) = local {
                    let index = local.index();
                    if index < self.declared.len() && !self.declared[index] {
                        return self.emit_declaration_store(index, *pointer, *value);
                    }
                }
                self.flush_upto(statement_direct_hi(statement))?;
                let pointer_type = self.expr_type(*pointer)?;
                if resolved_is_atomic_pointer(self.emitter.module, pointer_type) {
                    let mut pointer_text = String::new();
                    self.operand_text(*pointer, &mut pointer_text)?;
                    let mut value_text = String::new();
                    self.operand_text(*value, &mut value_text)?;
                    self.write_indent();
                    self.output.push_str("atomicStore(");
                    self.output.push_str(pointer_text.as_str());
                    self.output.push_str(", ");
                    self.output.push_str(value_text.as_str());
                    self.output.push_str(");\n");
                    return Ok(());
                }
                let target = self.store_target_text(*pointer)?;
                let mut value_text = String::new();
                self.operand_text(*value, &mut value_text)?;
                self.write_indent();
                self.output.push_str(target.as_str());
                self.output.push_str(" = ");
                self.output.push_str(value_text.as_str());
                self.output.push_str(";\n");
                Ok(())
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                self.flush_upto(statement_direct_hi(statement))?;
                let mut image_text = String::new();
                self.operand_text(*image, &mut image_text)?;
                let mut coordinate_text = String::new();
                self.operand_text(*coordinate, &mut coordinate_text)?;
                let mut array_text: Option<String> = None;
                if let Some(handle) = array_index {
                    let mut text = String::new();
                    self.operand_text(*handle, &mut text)?;
                    array_text = Some(text);
                }
                let mut value_text = String::new();
                self.operand_text(*value, &mut value_text)?;
                self.write_indent();
                self.output.push_str("textureStore(");
                self.output.push_str(image_text.as_str());
                self.output.push_str(", ");
                self.output.push_str(coordinate_text.as_str());
                if let Some(text) = &array_text {
                    self.output.push_str(", ");
                    self.output.push_str(text.as_str());
                }
                self.output.push_str(", ");
                self.output.push_str(value_text.as_str());
                self.output.push_str(");\n");
                Ok(())
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                let builtin = match atomic_builtin_name(*fun) {
                    Some(name) => name,
                    None => {
                        return Err(error(
                            EmitErrorKind::UnsupportedAtomic,
                            "atomicCompareExchangeWeak has no WGSL result spelling in this subset",
                        ))
                    }
                };
                self.flush_upto(statement_direct_hi(statement))?;
                let mut result_name: Option<String> = None;
                if let Some(handle) = result {
                    let name = self.new_temp_name();
                    if handle.index() < self.names.len() {
                        self.names[handle.index()] = Some(name.clone());
                        self.emitted[handle.index()] = true;
                    }
                    result_name = Some(name);
                }
                let mut pointer_text = String::new();
                self.operand_text(*pointer, &mut pointer_text)?;
                let mut value_text = String::new();
                self.operand_text(*value, &mut value_text)?;
                self.write_indent();
                if let Some(name) = &result_name {
                    self.output.push_str("let ");
                    self.output.push_str(name.as_str());
                    self.output.push_str(" = ");
                }
                self.output.push_str(builtin);
                self.output.push('(');
                self.output.push_str(pointer_text.as_str());
                self.output.push_str(", ");
                self.output.push_str(value_text.as_str());
                self.output.push_str(");\n");
                Ok(())
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                self.flush_upto(statement_direct_hi(statement))?;
                let name = self.new_temp_name();
                if result.index() < self.names.len() {
                    self.names[result.index()] = Some(name.clone());
                    self.emitted[result.index()] = true;
                }
                let mut pointer_text = String::new();
                self.operand_text(*pointer, &mut pointer_text)?;
                self.write_indent();
                self.output.push_str("let ");
                self.output.push_str(name.as_str());
                self.output.push_str(" = workgroupUniformLoad(");
                self.output.push_str(pointer_text.as_str());
                self.output.push_str(");\n");
                Ok(())
            }
            Statement::Call {
                function,
                arguments,
                result,
            } => {
                let callee = self.emitter.function_name(*function)?.to_string();
                self.flush_upto(statement_direct_hi(statement))?;
                let mut result_name: Option<String> = None;
                if let Some(handle) = result {
                    let name = self.new_temp_name();
                    if handle.index() < self.names.len() {
                        self.names[handle.index()] = Some(name.clone());
                        self.emitted[handle.index()] = true;
                    }
                    result_name = Some(name);
                }
                let mut args_text = String::new();
                let mut i = 0;
                while i < arguments.len() {
                    if i > 0 {
                        args_text.push_str(", ");
                    }
                    self.operand_text(arguments[i], &mut args_text)?;
                    i += 1;
                }
                self.write_indent();
                if let Some(name) = &result_name {
                    self.output.push_str("let ");
                    self.output.push_str(name.as_str());
                    self.output.push_str(" = ");
                }
                self.output.push_str(callee.as_str());
                self.output.push('(');
                self.output.push_str(args_text.as_str());
                self.output.push_str(");\n");
                Ok(())
            }
        }
    }
}
