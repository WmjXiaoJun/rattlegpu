//! WGSL constant evaluation for `const` expressions, array lengths and
//! workgroup sizes (phase-2 front end, on top of [`crate::wgsl_parser`] and
//! [`crate::wgsl_lexer`]).
//!
//! This module is a pure, host-independent evaluator over the span-carrying
//! AST from [`crate::wgsl_parser`]. It reads no device, shader module, naga IR
//! or GPU state: everything it needs is the expression/module being evaluated
//! plus a caller-built [`ConstEnv`]. Values are a small WGSL-ish model
//! ([`ConstValue`]): concrete and abstract numeric scalars (`i32`, `u32`,
//! `i64`, `u64`, `f16`, `f32`, `f64`, `abstract-int`, `abstract-float`),
//! `bool`, and vectors of those scalars.
//!
//! It is *not* the full WGSL const-evaluation specification, and it is not a
//! port of naga's constant evaluator. The supported subset and the deliberate
//! deviations are listed below and in the "Deviations and omissions" section.
//!
//! # Entry points
//!
//! * [`evaluate_expr`] evaluates one parsed expression against a [`ConstEnv`].
//! * [`evaluate_module_constants`] resolves every module-scope `const` and
//!   `override` (using override initializers as defaults), returns a
//!   [`ModuleConstants`] environment, and checks module-scope `const_assert`
//!   declarations. [`evaluate_module_constants_with_overrides`] additionally
//!   supplies caller override values, which take precedence over the
//!   declaration initializer.
//! * [`eval_array_length`] evaluates the element count of a parsed
//!   `array<T, N>` type; [`eval_array_length_expr`] evaluates a count
//!   expression directly.
//! * [`eval_workgroup_size`] evaluates a `@workgroup_size(...)` attribute;
//!   [`eval_function_workgroup_size`] finds that attribute on a function;
//!   [`eval_workgroup_size_exprs`] evaluates the three arguments directly.
//! * [`ConstValue`], [`ConstType`], [`ConstScalar`], [`ScalarValue`],
//!   [`ConstEnv`] and [`ConstEvalError`] are the value, type, environment and
//!   diagnostic model.
//!
//! ```
//! use wgpu_rattle::wgsl_const_eval::{
//!     eval_array_length, evaluate_expr, evaluate_module_constants, ConstEnv,
//!     ConstValue,
//! };
//! use wgpu_rattle::wgsl_parser::{parse_expression, parse_module, parse_type};
//!
//! let env = ConstEnv::new().with("N", ConstValue::u32(4));
//! let expr = parse_expression("N * 2u + 1u").unwrap();
//! assert_eq!(evaluate_expr(&expr, &env).unwrap(), ConstValue::u32(9));
//!
//! let array_type = parse_type("array<f32, N>").unwrap();
//! assert_eq!(eval_array_length(&array_type, &env).unwrap(), 4);
//!
//! let module = parse_module("const BASE = 2; const N = BASE * 8;").unwrap();
//! let constants = evaluate_module_constants(&module).unwrap();
//! assert_eq!(constants.get("N"), Some(&ConstValue::abstract_int(16)));
//! ```
//!
//! # Value model
//!
//! [`ConstScalar`] is the scalar *type* tag. [`ScalarValue`] pairs one tag with
//! a payload, and [`ConstValue`] is either one scalar or one vector of scalars.
//! A vector is always uniform (all components have the same [`ConstScalar`])
//! and has 2, 3 or 4 components; the constructors in this module uphold that
//! invariant. A [`ConstType`] is the matching type description, so
//! `value.ty()` can be compared against constructor targets and declared types.
//!
//! | tag | payload | note |
//! |---|---|---|
//! | `AbstractInt` | `i64` | unsuffixed integer literal / arithmetic on it |
//! | `AbstractFloat` | `f64` | literal with `.`/exponent but no suffix |
//! | `Bool` | `bool` | `true` / `false` |
//! | `I32`, `U32`, `I64`, `U64` | signed / unsigned | `i`, `u`, `li`, `lu` suffixes |
//! | `F16`, `F32`, `F64` | binary16 / binary32 / binary64 | `h`, `f`, `lf` suffixes |
//!
//! # Supported expressions
//!
//! [`evaluate_expr`] supports the following [`ExprKind`] shapes:
//!
//! * [`Literal`](crate::wgsl_parser::Literal): boolean and numeric literals
//!   (via [`Number`]); string literals are rejected as `Unsupported` (they are
//!   debug-printf-only in the parser's subset).
//! * `Ident`: a constant lookup in the [`ConstEnv`]. Template-elaborated
//!   identifiers (`vec3<f32>`) are only meaningful as a call target.
//! * `Paren`: transparent.
//! * unary `-`, `!`, `~`; `*` (dereference) and `&` (address-of) are
//!   non-constant (`NonConstExpression`).
//! * binary `+ - * / %`, `<< >>`, `< > <= >= == !=`, `& ^ |`, and
//!   short-circuiting scalar `&& ||`.
//! * calls: scalar conversion constructors (`i32(x)`, `f32(x)`, `bool(x)`, ...),
//!   vector constructors (`vec2/3/4`, with or without an explicit element type,
//!   splat, flattening of scalar/vector arguments, and zero-argument zero
//!   values), `bitcast<T>(x)`, scalar/vector type aliases declared in a module,
//!   and the pure builtins listed in the next section.
//! * vector indexing `v[i]` (constant integer index, in range) and vector
//!   swizzles `v.x`, `v.xy`, `v.rgba`, ... (one alphabet `xyzw` or `rgba` per
//!   swizzle, up to four components, duplicates allowed).
//!
//! Anything else (matrix/array/struct constructors or values, struct member
//! access, pointer operations, atomics, texture/sampler operations, user
//! function calls) is rejected; see "Deviations and omissions".
//!
//! # Operators
//!
//! Operands of a comparison, bitwise or shift operator must have the same
//! shape: both scalar, or both vectors of the same size. Arithmetic operators
//! `+ - * / %` follow WGSL's mixed scalar/vector rules: a numeric scalar on
//! either side of a vector is broadcast component-wise to the vector's size
//! (`vec2 * 2.0`, `2.0 * vec2`, `vec2 + 1.0`, `1.0 + vec2`, ...), while two
//! vectors must have the same size. (The builtins `mix`, `step` and
//! `smoothstep` also have their WGSL scalar broadcast overloads; the other
//! builtins require matching shapes.)
//!
//! Numeric operands are unified with WGSL's *implicit* conversion rules:
//!
//! * identical types;
//! * `abstract-int` converts to any concrete numeric type (range-checked, or
//!   rounded for a float target);
//! * `abstract-float` converts to any concrete floating-point type (rounded);
//! * `abstract-int` converts to `abstract-float`.
//!
//! Anything else (for example `i32 + u32`, `i32 + f32`, `u32 + f32`) is a
//! type error. The common type is computed component-wise for vectors.
//! Comparisons produce `bool` (or a `bool` vector) and use IEEE semantics for
//! floats (a NaN compares unequal to everything; no NaN is normally producible
//! here). `==` / `!=` also accept `bool`; relational operators do not.
//!
//! Integer arithmetic is **checked**: overflow (including `u32` subtraction
//! underflow, `i32::MIN / -1`, `i32::MIN % -1` and negating the minimum signed
//! value) is an `Overflow` error. Integer division or remainder by zero is
//! `DivisionByZero`. Signed division truncates toward zero and integer
//! remainder takes the sign of the dividend (Rust semantics). Floating-point
//! remainder follows WGSL: `e1 - e2 * trunc(e1 / e2)` for f16/f32/f64 and
//! abstract-float (division by zero is `DivisionByZero`). Shifts produce the
//! type of the left operand; the shift amount must be `u32` or `abstract-int`
//! (a scalar, or a vector of those with the same size as the left operand).
//! A negative abstract shift amount is `InvalidShift`, an abstract amount
//! above `u32::MAX` is `NotRepresentable`, a shift amount at least the bit
//! width gives `0` (`<<` and non-negative `>>`) or `-1` (negative signed `>>`),
//! and left shift is a bit-pattern operation (bits shifted out are discarded,
//! not an overflow).
//!
//! `!` is defined on `bool` scalar/vector; `~` on integer scalar/vector.
//! `&` and `|` are bitwise on integer scalar/vector and logical on `bool`
//! scalar/vector; `^` is bitwise on integer scalar/vector only (WGSL does not
//! define `^` on bool). `&&` and `||` require scalar `bool` operands and
//! short-circuit: the right operand is not evaluated when the left decides the
//! result (so `false && (1 / 0 == 0)` is `false`, not a division-by-zero
//! error). A vector operand to `&&` / `||` is a type error.
//!
//! Reflection is intentionally not attempted: `-` on an unsigned integer,
//! `~` on bool, arithmetic on bool and `^` on bool are all type errors.
//!
//! # Conversions and constructors
//!
//! There are two different conversion senses:
//!
//! * **Implicit conversion** (operator operands, initializers of typed `const`
//!   and `override` declarations, override values supplied by the caller, and
//!   inferred vector constructor arguments): only identity, abstract ->
//!   concrete, and `abstract-int` -> `abstract-float` are allowed, with the
//!   representability checks below.
//! * **Explicit conversion** (scalar and vector constructors, `bitcast`):
//!   constructor calls spell the target type, so all numeric conversions are
//!   allowed. Integer -> integer conversions reinterpret/truncate the value
//!   modulo the destination width (two's complement, so `u32(-1i)` is
//!   `u32::MAX` and `i32(0xffffffffu)` is `-1`); float -> integer truncates
//!   toward zero and is `NotRepresentable` when the truncated value is outside
//!   the destination range; integer -> float converts numerically (rounding);
//!   float -> float rounds to the destination format. A finite source whose
//!   rounded destination is infinite is `NotRepresentable`. Converting between
//!   numeric and `bool`, or to `bool` from a numeric value, is a type error.
//!
//! A scalar constructor takes zero (zero value) or one scalar argument.
//! `vecN<T>(...)` converts each scalar/vector argument component-wise to `T`
//! and flattens them; a single scalar argument splats to `N` components.
//! `vecN(...)` without a template argument infers the element type by unifying
//! the argument component types with the implicit rules above, then splats or
//! flattens the same way. The total component count must equal `N` (or be a
//! single scalar, which splats). `vecN<T>()` is the zero vector; `vecN()` is an
//! arity error because its element type cannot be inferred.
//!
//! `bitcast<T>(x)` accepts one concrete numeric scalar or vector `x` and a
//! concrete numeric scalar or vector target with **the same shape** (scalar vs
//! scalar, or vectors of equal size) and equal component bit width (`f16`: 16,
//! `i32`/`u32`/`f32`: 32, `i64`/`u64`/`f64`: 64). Abstract values and `bool`
//! cannot be bitcast. WGSL's cross-shape bitcasts (for example
//! `bitcast<vec2<f32>>(vec4<f16>)`) are not supported.
//!
//! # Pure builtins
//!
//! Implemented builtins (all overloaded over scalar and matching vector
//! shapes, with the implicit numeric unification described above unless
//! stated otherwise):
//!
//! * selection and ordering: `select(f, t, cond)` (returns `t` when `cond` is
//!   true; `cond` is a scalar `bool` or a `bool` vector matching `f`/`t`;
//!   a scalar `cond` selects whole vectors), `min`, `max`, `clamp(e, low,
//!   high)`.
//! * float rounding: `floor`, `ceil`, `round` (ties to even), `trunc`,
//!   `fract` (`e - floor(e)`), `saturate`, `degrees`, `radians`.
//! * float basic math: `abs` and `sign` (also for signed integers), `sqrt`,
//!   `inverseSqrt`, `mix(x, y, a)`, `step(edge, x)`,
//!   `smoothstep(low, high, x)`.
//! * geometry: `dot` (numeric vectors; returns the element type, so integer
//!   vectors produce an integer result with checked accumulation), `length`,
//!   `distance`, `normalize`, `cross` (float vectors; `length` and `distance`
//!   also accept float scalars, `cross` requires `vec3`).
//! * boolean reductions: `all`, `any` (`bool` scalar or vector -> `bool`).
//! * bit operations on integer scalar/vector (same result type as the
//!   argument): `countOneBits`, `reverseBits`.
//!
//! Builtin call expressions are evaluated eagerly (argument order left to
//! right); `select` is a function, not a lazy conditional. A floating-point
//! *arithmetic* or builtin result that is not finite is rejected: overflow to
//! infinity is `Overflow`, a NaN result (for example `sqrt` of a negative
//! number) is `NotRepresentable`; float division by zero (including
//! `inverseSqrt(0)` / `normalize` of a zero vector) is `DivisionByZero`.
//! `bitcast` is the exception: it only reinterprets bits, so it may produce a
//! non-finite bit pattern (and bitcast it back) without error.
//! Other WGSL builtins (`sin`, `cos`, `exp`, `pow`, `extractBits`,
//! `textureSample`, atomics, barriers, ...) are `Unsupported`, while calls to
//! unknown names are `NonConstExpression`.
//!
//! # Constants, overrides and module evaluation
//!
//! [`evaluate_module_constants`] walks a [`Module`]:
//!
//! * `const` declarations are evaluated lazily, so a constant may refer to a
//!   declaration that appears later in the module. Dependency cycles are
//!   reported as `DependencyCycle` at the identifier occurrence that closes
//!   the cycle (the message names the cycle path, e.g. `A -> B -> A`).
//! * `override` declarations use their initializer as the default value.
//!   [`evaluate_module_constants_with_overrides`] accepts a [`ConstEnv`] whose
//!   entries supply override values by name; a supplied value wins over the
//!   initializer (the initializer is then not evaluated) and is converted to
//!   the declared type (implicitly, so a concrete mismatch is a type error).
//!   Supplied entries only apply to `override` declarations, never to a
//!   `const` of the same name. An override with neither an
//!   initializer nor a supplied value is left unresolved: it is listed in
//!   [`ModuleConstants::unresolved_overrides`] and referencing it from an
//!   evaluated expression is `MissingOverrideValue`. An override declaration
//!   without a type annotation is materialized to a concrete type (`i32` for
//!   `abstract-int`, `f32` for `abstract-float`), because WGSL override types
//!   must be concrete. Other override metadata (`@id`, ...) is ignored.
//! * `alias` declarations whose target is a scalar or vector type are
//!   resolved (including alias-to-alias chains) and inserted into the returned
//!   environment's type-alias table so constructors and `const`/`override`
//!   annotations can use them. Aliases to arrays, structs, matrices or
//!   anything else are ignored (not an error on their own).
//! * duplicate `const`/`override` names (including a `const` and an `override`
//!   sharing a name) are `DuplicateDeclaration`; duplicate alias names are
//!   also `DuplicateDeclaration`.
//! * identifiers that name module-scope `var`s, functions or structs are
//!   rejected with `NonConstExpression` when they appear in a constant
//!   expression. Unknown identifiers are `UnknownIdentifier`.
//! * module-scope `const_assert` expressions are evaluated after all constants
//!   are resolved. The expression must be a scalar `bool`; `false` is
//!   `ConstAssertFailed`, any other type is a type error. The returned
//!   [`ModuleConstants::asserts_checked`] counts how many were checked.
//!   `const_assert` statements inside function bodies are not visited.
//! * a typed `const`/`override` initializer is converted to its declared type
//!   with the implicit conversion rules; an untyped `const` keeps its
//!   inferred type (an unsuffixed literal stays abstract, so `const N = 4;`
//!   can later be used as a `u32` or as an `f32`).
//! * evaluation stops at the first error; diagnostics carry byte spans.
//!
//! # Array lengths and workgroup sizes
//!
//! [`eval_array_length`] accepts a parsed [`Type`] that is an
//! `array<T, N>` (`TypeKind::Array` with a count). The count must be an
//! integer constant expression in the range `1..=u32::MAX`; zero, negative and
//! runtime-sized arrays are `InvalidArrayLength`; an integer wider than
//! `u32::MAX` is `NotRepresentable`; a non-integer count is a type error. The
//! element type is not inspected, and aliases to array types are not resolved
//! by this helper (pass the expanded `TypeKind::Array`).
//!
//! [`eval_workgroup_size`] evaluates the arguments of an [`Attribute`] named
//! `workgroup_size` (one to three arguments, the missing `y`/`z` default to
//! `1`). Every argument must be an integer constant expression strictly
//! greater than zero and at most `u32::MAX`; zero or negative is
//! `InvalidWorkgroupSize`, too large is `NotRepresentable`, a non-integer is a
//! type error. The result is a [`WorkgroupSizeValue`]. Device-limit checks
//! (`max_compute_workgroup_size_x`, `max_compute_invocations_per_workgroup`,
//! ...) are deliberately left to the caller: this helper only evaluates the
//! numbers. [`WorkgroupSizeValue::total`] is the product of the three
//! dimensions, saturating at `u64::MAX` rather than panicking on extreme
//! values.
//!
//! # Errors
//!
//! [`ConstEvalError`] carries a [`ConstEvalErrorKind`], a human-readable
//! `message` and the byte [`Span`] of the offending token/expression (the same
//! diagnostic style as [`crate::wgsl_parser::ParseError`]; no `Display` or
//! `std::error::Error` impl). [`ConstEvalError::position`] maps the span to a
//! 1-based line/column. Errors are total: there is no panicking `unwrap`/
//! `expect` on input values, checked arithmetic is used wherever a value may
//! overflow, and indexing is bounds-checked. Only the first error is reported;
//! there is no recovery or multi-error reporting.
//!
//! # Deviations and omissions
//!
//! This is a deliberately simplified, WGSL-*ish* const evaluator. It follows
//! the WGSL value/operator rules where practical, but it is not a full
//! implementation of the WGSL const-expression rules and has not been
//! differentially tested against naga. The main deviations are:
//!
//! 1. **Value domain.** Only scalar and vector values exist. Matrices, arrays,
//!    structs, pointers, atomics, textures and samplers are not values here.
//!    `array<...>(...)`, `mat...(...)`, `struct` constructors and struct member
//!    access are `Unsupported`; arrays cannot be indexed or built at compile
//!    time. `array<f32, N>` *types* are supported through [`eval_array_length`].
//! 2. **Abstract numerics.** `abstract-int` is an `i64` and `abstract-float` is
//!    an `f64` (the WGSL spec only requires "at least" 64-bit precision).
//!    Arithmetic on abstract values is checked in those widths, so an
//!    abstract-int overflow is reported where an unbounded model would
//!    continue.
//! 3. **Const-eval overflow / division by zero.** WGSL's runtime integer
//!    operators wrap modulo `2^N`, but a const-expression result must be
//!    representable; this evaluator takes the strict reading and reports
//!    `Overflow` for non-representable `+ - * / %` and unary `-` results,
//!    including `u32` underflow and `MIN / -1` / `MIN % -1`. Division and
//!    remainder by zero are `DivisionByZero` for integers and for
//!    floating-point division/remainder as well (stricter than IEEE runtime
//!    semantics, where `1.0 / 0.0` is infinity). Floating-point overflow to
//!    infinity is `Overflow`; NaN results are `NotRepresentable`. WGSL/Naga may
//!    accept some non-finite or wrapping constant results.
//! 4. **Single-precision steps.** Basic float binary operations and builtins
//!    (including floating-point `%`, whose WGSL definition is
//!    `e1 - e2 * trunc(e1 / e2)`) are computed in `f64` and rounded once to the
//!    destination format (correctly rounded for a single operation, but
//!    intermediate `f32` rounding of a fused expression sequence is not
//!    modelled beyond each AST node).
//! 5. **Shifts.** The right operand must be `u32` or `abstract-int` (WGSL's
//!    rule: `i32`/`i64`/`u64` shift amounts are type errors); a negative
//!    abstract amount is `InvalidShift` and an abstract amount above
//!    `u32::MAX` is `NotRepresentable` rather than wrapping. Shifts at or
//!    beyond the width give `0`/`-1` as described above. `abstract-int` is
//!    treated as 64-bit for shift widths.
//! 6. **Builtins.** Only the list above is implemented; other WGSL builtins
//!    are `Unsupported`. `round` is ties-to-even per WGSL; `fract` is
//!    `e - floor(e)` (non-negative fractional part); `sign(-0.0)` is `0.0`.
//!    `min`/`max` ignore a NaN operand (return the other), matching IEEE
//!    minNum/maxNum-style helper semantics. `dot` accepts integer vectors and
//!    returns the integer element type (checked accumulation); the float-only
//!    builtins (`length`, `distance`, `normalize`, `cross`, rounding, `sqrt`,
//!    `mix`, `step`, `smoothstep`) require floating-point operands, with
//!    `abstract-int` converting to `abstract-float`.
//! 7. **Conversions.** Explicit numeric conversions in constructors follow the
//!    documented wrap/truncate rules (a simplification of the WGSL/Naga
//!    conversion rules, especially for 64-bit and subnormal edge cases).
//!    Implicit conversions are limited to abstract -> concrete and
//!    abstract-int -> abstract-float. Concrete-to-concrete conversions require
//!    a constructor.
//! 8. **`bitcast`** requires the same component shape and element bit width;
//!    WGSL's cross-shape bitcasts and `f16`/multi-component bitcasts are not
//!    modelled. No subnormal flushing is performed.
//! 9. **Overrides.** Override initializers are treated as defaults and
//!    overrides without a value are simply unresolved (`MissingOverrideValue`
//!    only if referenced); override registration, `@id` ranges, pipeline
//!    override maps, and per-pipeline specialization are not modelled.
//!    Overrides in `const` expressions are evaluated at their default/supplied
//!    value.
//! 10. **Module scope only.** `const` and `const_assert` declarations inside
//!     function bodies are not evaluated. No user-defined functions, loops or
//!     control flow; every user function reference is `NonConstExpression`.
//!     Module directives (`enable`/`requires`) are not handled (the parser
//!     does not accept them), and extensions are not tracked: `f16`, `f64`,
//!     `i64` and `u64` values are evaluated whether or not an extension would
//!     be enabled.
//! 11. **No limit validation.** [`eval_workgroup_size`] checks only
//!     positivity/`u32` representability; limits, the total invocation count
//!     and stage rules belong to the interface/semantics layers. Likewise
//!     [`eval_array_length`] does not check a maximum array element count.
//! 12. **Diagnostics.** First error only, span-based, no `Display`; the exact
//!     error taxonomy is this module's own and does not mirror naga's
//!     `ConstantEvaluatorError` variants or error ordering.

use crate::wgsl_lexer::{F16, Number, SourcePosition, Span};
use crate::wgsl_parser::{
    find_attribute, Attribute, BinaryOp, Expr, ExprKind, FunctionDecl, Literal, Module, ModuleItem,
    Scalar, TemplateArg, Type, TypeKind, UnaryOp,
};

// ===========================================================================
// Scalar types and value types
// ===========================================================================

/// The scalar type tag of a [`ScalarValue`] or a [`ConstType`] component.
///
/// The first two variants are WGSL's abstract numeric types; the rest are the
/// concrete scalar types supported by the parser. `Bool` is a valid vector
/// element type too (WGSL `vecN<bool>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstScalar {
    /// Unsuffixed integer literal / arithmetic on such values (`i64` model).
    AbstractInt,
    /// Unsuffixed floating-point literal / arithmetic on such values (`f64`).
    AbstractFloat,
    /// `bool`.
    Bool,
    /// `i32`.
    I32,
    /// `u32`.
    U32,
    /// `i64` (extension scalar type).
    I64,
    /// `u64` (extension scalar type).
    U64,
    /// `f16` (extension scalar type; stored as [`F16`]).
    F16,
    /// `f32`.
    F32,
    /// `f64` (extension scalar type).
    F64,
}

impl ConstScalar {
    /// The source spelling of the scalar type (`"abstract-int"` /
    /// `"abstract-float"` for the abstract types).
    pub fn name(self) -> &'static str {
        match self {
            ConstScalar::AbstractInt => "abstract-int",
            ConstScalar::AbstractFloat => "abstract-float",
            ConstScalar::Bool => "bool",
            ConstScalar::I32 => "i32",
            ConstScalar::U32 => "u32",
            ConstScalar::I64 => "i64",
            ConstScalar::U64 => "u64",
            ConstScalar::F16 => "f16",
            ConstScalar::F32 => "f32",
            ConstScalar::F64 => "f64",
        }
    }

    /// Map a parser [`Scalar`] to its [`ConstScalar`] tag.
    pub fn from_scalar(scalar: Scalar) -> ConstScalar {
        match scalar {
            Scalar::Bool => ConstScalar::Bool,
            Scalar::I32 => ConstScalar::I32,
            Scalar::U32 => ConstScalar::U32,
            Scalar::F16 => ConstScalar::F16,
            Scalar::F32 => ConstScalar::F32,
            Scalar::F64 => ConstScalar::F64,
            Scalar::I64 => ConstScalar::I64,
            Scalar::U64 => ConstScalar::U64,
        }
    }

    /// The parser [`Scalar`] for a concrete type, or `None` for the abstract
    /// types.
    pub fn to_scalar(self) -> Option<Scalar> {
        match self {
            ConstScalar::AbstractInt | ConstScalar::AbstractFloat => None,
            ConstScalar::Bool => Some(Scalar::Bool),
            ConstScalar::I32 => Some(Scalar::I32),
            ConstScalar::U32 => Some(Scalar::U32),
            ConstScalar::I64 => Some(Scalar::I64),
            ConstScalar::U64 => Some(Scalar::U64),
            ConstScalar::F16 => Some(Scalar::F16),
            ConstScalar::F32 => Some(Scalar::F32),
            ConstScalar::F64 => Some(Scalar::F64),
        }
    }

    /// Whether this is one of the two abstract numeric types.
    pub fn is_abstract(self) -> bool {
        match self {
            ConstScalar::AbstractInt | ConstScalar::AbstractFloat => true,
            _ => false,
        }
    }

    /// Whether this is `bool`.
    pub fn is_bool(self) -> bool {
        match self {
            ConstScalar::Bool => true,
            _ => false,
        }
    }

    /// Whether this is an integer type (including `abstract-int`).
    pub fn is_integer(self) -> bool {
        match self {
            ConstScalar::AbstractInt
            | ConstScalar::I32
            | ConstScalar::U32
            | ConstScalar::I64
            | ConstScalar::U64 => true,
            _ => false,
        }
    }

    /// Whether this is a signed integer type (including `abstract-int`).
    pub fn is_signed_integer(self) -> bool {
        match self {
            ConstScalar::AbstractInt | ConstScalar::I32 | ConstScalar::I64 => true,
            _ => false,
        }
    }

    /// Whether this is an unsigned integer type (`u32` or `u64`).
    pub fn is_unsigned_integer(self) -> bool {
        match self {
            ConstScalar::U32 | ConstScalar::U64 => true,
            _ => false,
        }
    }

    /// Whether this is a floating-point type (including `abstract-float`).
    pub fn is_float(self) -> bool {
        match self {
            ConstScalar::AbstractFloat | ConstScalar::F16 | ConstScalar::F32 | ConstScalar::F64 => {
                true
            }
            _ => false,
        }
    }

    /// Whether this is a numeric type (integer or float, abstract or
    /// concrete). `bool` is not numeric.
    pub fn is_numeric(self) -> bool {
        self.is_integer() || self.is_float()
    }

    /// The bit width used for bit operations and `bitcast` compatibility:
    /// `f16` is 16, `i32`/`u32`/`f32` are 32, and `i64`/`u64`/`f64` as well as
    /// the abstract numeric types are 64. `bool` has no bit width (`None`).
    pub fn bit_width(self) -> Option<u32> {
        match self {
            ConstScalar::Bool => None,
            ConstScalar::F16 => Some(16),
            ConstScalar::I32 | ConstScalar::U32 | ConstScalar::F32 => Some(32),
            ConstScalar::AbstractInt
            | ConstScalar::AbstractFloat
            | ConstScalar::I64
            | ConstScalar::U64
            | ConstScalar::F64 => Some(64),
        }
    }
}

/// The type of a [`ConstValue`]: one scalar type or a vector of 2..=4 copies
/// of one scalar type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstType {
    /// A scalar of the given type.
    Scalar(ConstScalar),
    /// A vector of `size` (2, 3 or 4) components of `element`.
    Vector {
        /// Number of components.
        size: u8,
        /// Component scalar type.
        element: ConstScalar,
    },
}

impl ConstType {
    /// Construct a scalar type.
    pub fn scalar(element: ConstScalar) -> ConstType {
        ConstType::Scalar(element)
    }

    /// Construct a vector type. The size is not validated by this constructor;
    /// the evaluator only ever builds vectors of size 2, 3 or 4.
    pub fn vector(size: u8, element: ConstScalar) -> ConstType {
        ConstType::Vector { size, element }
    }

    /// The component scalar type (also the scalar itself for a scalar type).
    pub fn element_type(self) -> ConstScalar {
        match self {
            ConstType::Scalar(element) => element,
            ConstType::Vector { element, .. } => element,
        }
    }

    /// The number of scalar components: 1 for a scalar, 2..=4 for a vector.
    pub fn component_count(self) -> u8 {
        match self {
            ConstType::Scalar(_) => 1,
            ConstType::Vector { size, .. } => size,
        }
    }

    /// Whether this is a scalar type.
    pub fn is_scalar(self) -> bool {
        match self {
            ConstType::Scalar(_) => true,
            _ => false,
        }
    }

    /// Whether this is a vector type.
    pub fn is_vector(self) -> bool {
        match self {
            ConstType::Vector { .. } => true,
            _ => false,
        }
    }

    /// The WGSL-ish spelling used in diagnostics, for example `"f32"` or
    /// `"vec3<f32>"`.
    pub fn name(self) -> String {
        match self {
            ConstType::Scalar(element) => copy_str(element.name()),
            ConstType::Vector { size, element } => {
                let mut out = String::new();
                out.push_str("vec");
                push_u8(&mut out, size);
                out.push('<');
                out.push_str(element.name());
                out.push('>');
                out
            }
        }
    }
}

/// One scalar constant value, tagged with its (concrete or abstract) type.
///
/// This type derives `PartialEq` (not `Eq`/`Hash`) because it holds floating
/// point values; comparisons use Rust/IEEE float equality (`NaN != NaN`, `-0.0
/// == 0.0`). Tests that need bit-exact checks should compare `to_bits`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarValue {
    /// Abstract integer value (`i64` model).
    AbstractInt(i64),
    /// Abstract floating-point value (`f64` model).
    AbstractFloat(f64),
    /// Boolean value.
    Bool(bool),
    /// `i32` value.
    I32(i32),
    /// `u32` value.
    U32(u32),
    /// `i64` value.
    I64(i64),
    /// `u64` value.
    U64(u64),
    /// `f16` value (binary16 bits).
    F16(F16),
    /// `f32` value.
    F32(f32),
    /// `f64` value.
    F64(f64),
}

impl ScalarValue {
    /// The [`ConstScalar`] tag of this value.
    pub fn scalar(self) -> ConstScalar {
        match self {
            ScalarValue::AbstractInt(_) => ConstScalar::AbstractInt,
            ScalarValue::AbstractFloat(_) => ConstScalar::AbstractFloat,
            ScalarValue::Bool(_) => ConstScalar::Bool,
            ScalarValue::I32(_) => ConstScalar::I32,
            ScalarValue::U32(_) => ConstScalar::U32,
            ScalarValue::I64(_) => ConstScalar::I64,
            ScalarValue::U64(_) => ConstScalar::U64,
            ScalarValue::F16(_) => ConstScalar::F16,
            ScalarValue::F32(_) => ConstScalar::F32,
            ScalarValue::F64(_) => ConstScalar::F64,
        }
    }

    /// The scalar type spelling, for example `"abstract-int"` or `"f32"`.
    pub fn type_name(self) -> &'static str {
        self.scalar().name()
    }

    /// Whether this value has an abstract numeric type.
    pub fn is_abstract(self) -> bool {
        self.scalar().is_abstract()
    }

    /// Whether this is a numeric value (integer or float).
    pub fn is_numeric(self) -> bool {
        self.scalar().is_numeric()
    }

    /// The `bool` payload if this is a `Bool` value.
    pub fn as_bool(self) -> Option<bool> {
        match self {
            ScalarValue::Bool(value) => Some(value),
            _ => None,
        }
    }

    /// The payload of an `AbstractInt` value.
    pub fn as_abstract_int(self) -> Option<i64> {
        match self {
            ScalarValue::AbstractInt(value) => Some(value),
            _ => None,
        }
    }

    /// The payload of an `AbstractFloat` value.
    pub fn as_abstract_float(self) -> Option<f64> {
        match self {
            ScalarValue::AbstractFloat(value) => Some(value),
            _ => None,
        }
    }

    /// The payload of an `I32` value.
    pub fn as_i32(self) -> Option<i32> {
        match self {
            ScalarValue::I32(value) => Some(value),
            _ => None,
        }
    }

    /// The payload of a `U32` value.
    pub fn as_u32(self) -> Option<u32> {
        match self {
            ScalarValue::U32(value) => Some(value),
            _ => None,
        }
    }

    /// The payload of an `I64` value.
    pub fn as_i64(self) -> Option<i64> {
        match self {
            ScalarValue::I64(value) => Some(value),
            _ => None,
        }
    }

    /// The payload of a `U64` value.
    pub fn as_u64(self) -> Option<u64> {
        match self {
            ScalarValue::U64(value) => Some(value),
            _ => None,
        }
    }

    /// The payload of an `F16` value.
    pub fn as_f16(self) -> Option<F16> {
        match self {
            ScalarValue::F16(value) => Some(value),
            _ => None,
        }
    }

    /// The payload of an `F32` value.
    pub fn as_f32(self) -> Option<f32> {
        match self {
            ScalarValue::F32(value) => Some(value),
            _ => None,
        }
    }

    /// The payload of an `F64` value.
    pub fn as_f64(self) -> Option<f64> {
        match self {
            ScalarValue::F64(value) => Some(value),
            _ => None,
        }
    }
}

/// A constant value: one scalar or one uniform vector of 2..=4 scalars.
///
/// Values are constructed by the evaluator or by callers building a
/// [`ConstEnv`]; the convenience constructors below keep the vector invariant
/// (uniform component type, 2..=4 components) easy to uphold. A caller that
/// builds a malformed vector directly is responsible for its shape; the
/// evaluator reports a type error when such a value is used in an operation
/// that inspects it.
#[derive(Clone, Debug, PartialEq)]
pub enum ConstValue {
    /// A single scalar value.
    Scalar(ScalarValue),
    /// A vector value with 2..=4 components (ordered x, y, z, w).
    Vector(Vec<ScalarValue>),
}

impl ConstValue {
    /// Convert a lexer [`Number`] literal into a value with the literal's
    /// abstract or concrete type.
    pub fn from_number(number: Number) -> ConstValue {
        ConstValue::Scalar(scalar_from_number(number))
    }

    /// An `abstract-int` scalar.
    pub fn abstract_int(value: i64) -> ConstValue {
        ConstValue::Scalar(ScalarValue::AbstractInt(value))
    }

    /// An `abstract-float` scalar.
    pub fn abstract_float(value: f64) -> ConstValue {
        ConstValue::Scalar(ScalarValue::AbstractFloat(value))
    }

    /// A `bool` scalar.
    pub fn bool(value: bool) -> ConstValue {
        ConstValue::Scalar(ScalarValue::Bool(value))
    }

    /// An `i32` scalar.
    pub fn i32(value: i32) -> ConstValue {
        ConstValue::Scalar(ScalarValue::I32(value))
    }

    /// A `u32` scalar.
    pub fn u32(value: u32) -> ConstValue {
        ConstValue::Scalar(ScalarValue::U32(value))
    }

    /// An `i64` scalar.
    pub fn i64(value: i64) -> ConstValue {
        ConstValue::Scalar(ScalarValue::I64(value))
    }

    /// A `u64` scalar.
    pub fn u64(value: u64) -> ConstValue {
        ConstValue::Scalar(ScalarValue::U64(value))
    }

    /// An `f16` scalar.
    pub fn f16(value: F16) -> ConstValue {
        ConstValue::Scalar(ScalarValue::F16(value))
    }

    /// An `f32` scalar.
    pub fn f32(value: f32) -> ConstValue {
        ConstValue::Scalar(ScalarValue::F32(value))
    }

    /// An `f64` scalar.
    pub fn f64(value: f64) -> ConstValue {
        ConstValue::Scalar(ScalarValue::F64(value))
    }

    /// A vector from its component values.
    pub fn vector(values: Vec<ScalarValue>) -> ConstValue {
        ConstValue::Vector(values)
    }

    /// A two-component vector.
    pub fn vector2(x: ScalarValue, y: ScalarValue) -> ConstValue {
        let mut values = Vec::new();
        values.push(x);
        values.push(y);
        ConstValue::Vector(values)
    }

    /// A three-component vector.
    pub fn vector3(x: ScalarValue, y: ScalarValue, z: ScalarValue) -> ConstValue {
        let mut values = Vec::new();
        values.push(x);
        values.push(y);
        values.push(z);
        ConstValue::Vector(values)
    }

    /// A four-component vector.
    pub fn vector4(
        x: ScalarValue,
        y: ScalarValue,
        z: ScalarValue,
        w: ScalarValue,
    ) -> ConstValue {
        let mut values = Vec::new();
        values.push(x);
        values.push(y);
        values.push(z);
        values.push(w);
        ConstValue::Vector(values)
    }

    /// The [`ConstType`] of this value. An empty or over-long vector (which the
    /// evaluator never constructs) reports an element count of 0 for its size;
    /// check `component_count` if the value came from outside.
    pub fn ty(&self) -> ConstType {
        match self {
            ConstValue::Scalar(value) => ConstType::Scalar(value.scalar()),
            ConstValue::Vector(values) => {
                if values.len() == 0 {
                    return ConstType::Vector {
                        size: 0,
                        element: ConstScalar::AbstractInt,
                    };
                }
                let element = values[0].scalar();
                ConstType::Vector {
                    size: values.len() as u8,
                    element,
                }
            }
        }
    }

    /// Whether this is a scalar value.
    pub fn is_scalar(&self) -> bool {
        match self {
            ConstValue::Scalar(_) => true,
            _ => false,
        }
    }

    /// Whether this is a vector value.
    pub fn is_vector(&self) -> bool {
        match self {
            ConstValue::Vector(_) => true,
            _ => false,
        }
    }

    /// The number of scalar components: 1 for a scalar, the length for a
    /// vector.
    pub fn component_count(&self) -> u8 {
        match self {
            ConstValue::Scalar(_) => 1,
            ConstValue::Vector(values) => {
                if values.len() > 255 {
                    255
                } else {
                    values.len() as u8
                }
            }
        }
    }

    /// The scalar value, if this is a scalar.
    pub fn as_scalar(&self) -> Option<ScalarValue> {
        match self {
            ConstValue::Scalar(value) => Some(*value),
            _ => None,
        }
    }

    /// The component slice, if this is a vector.
    pub fn as_vector(&self) -> Option<&[ScalarValue]> {
        match self {
            ConstValue::Vector(values) => Some(values.as_slice()),
            _ => None,
        }
    }

    /// The `bool` payload if this is a scalar `Bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            ConstValue::Scalar(value) => value.as_bool(),
            _ => None,
        }
    }

    /// The `abstract-int` payload if this is a scalar of that type.
    pub fn as_abstract_int(&self) -> Option<i64> {
        match self {
            ConstValue::Scalar(value) => value.as_abstract_int(),
            _ => None,
        }
    }

    /// The `abstract-float` payload if this is a scalar of that type.
    pub fn as_abstract_float(&self) -> Option<f64> {
        match self {
            ConstValue::Scalar(value) => value.as_abstract_float(),
            _ => None,
        }
    }

    /// The `i32` payload if this is a scalar `I32`.
    pub fn as_i32(&self) -> Option<i32> {
        match self {
            ConstValue::Scalar(value) => value.as_i32(),
            _ => None,
        }
    }

    /// The `u32` payload if this is a scalar `U32`.
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            ConstValue::Scalar(value) => value.as_u32(),
            _ => None,
        }
    }

    /// The `i64` payload if this is a scalar `I64`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            ConstValue::Scalar(value) => value.as_i64(),
            _ => None,
        }
    }

    /// The `u64` payload if this is a scalar `U64`.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            ConstValue::Scalar(value) => value.as_u64(),
            _ => None,
        }
    }

    /// The `f16` payload if this is a scalar `F16`.
    pub fn as_f16(&self) -> Option<F16> {
        match self {
            ConstValue::Scalar(value) => value.as_f16(),
            _ => None,
        }
    }

    /// The `f32` payload if this is a scalar `F32`.
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            ConstValue::Scalar(value) => value.as_f32(),
            _ => None,
        }
    }

    /// The `f64` payload if this is a scalar `F64`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ConstValue::Scalar(value) => value.as_f64(),
            _ => None,
        }
    }

    /// The type spelling, for example `"u32"` or `"vec3<f32>"`.
    pub fn type_name(&self) -> String {
        self.ty().name()
    }
}

fn scalar_from_number(number: Number) -> ScalarValue {
    match number {
        Number::AbstractInt(value) => ScalarValue::AbstractInt(value),
        Number::AbstractFloat(value) => ScalarValue::AbstractFloat(value),
        Number::I32(value) => ScalarValue::I32(value),
        Number::U32(value) => ScalarValue::U32(value),
        Number::I64(value) => ScalarValue::I64(value),
        Number::U64(value) => ScalarValue::U64(value),
        Number::F16(value) => ScalarValue::F16(value),
        Number::F32(value) => ScalarValue::F32(value),
        Number::F64(value) => ScalarValue::F64(value),
    }
}

// ===========================================================================
// Constant environment
// ===========================================================================

/// A mapping from WGSL constant names to [`ConstValue`]s, plus an optional
/// table of scalar/vector type aliases used by constructors and `const`
/// annotations.
///
/// [`evaluate_expr`] only reads this environment. [`evaluate_module_constants`]
/// returns one containing all resolved module `const`s and `override`s (and
/// the module's scalar/vector aliases). Callers can build one with [`new`],
/// [`with`] and [`with_alias`], or fill it with [`insert`] / [`insert_alias`].
///
/// [`new`]: ConstEnv::new
/// [`with`]: ConstEnv::with
/// [`with_alias`]: ConstEnv::with_alias
/// [`insert`]: ConstEnv::insert
/// [`insert_alias`]: ConstEnv::insert_alias
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConstEnv {
    entries: Vec<(String, ConstValue)>,
    aliases: Vec<(String, ConstType)>,
}

impl ConstEnv {
    /// An empty environment.
    pub fn new() -> ConstEnv {
        ConstEnv {
            entries: Vec::new(),
            aliases: Vec::new(),
        }
    }

    /// Builder-style insertion of a constant. Replaces any existing entry of
    /// the same name.
    pub fn with(mut self, name: &str, value: ConstValue) -> ConstEnv {
        self.insert(name, value);
        self
    }

    /// Builder-style insertion of a type alias. Replaces any existing alias of
    /// the same name.
    pub fn with_alias(mut self, name: &str, ty: ConstType) -> ConstEnv {
        self.insert_alias(name, ty);
        self
    }

    /// Insert or replace a constant, returning the previous value if any.
    pub fn insert(&mut self, name: &str, value: ConstValue) -> Option<ConstValue> {
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].0.as_str() == name {
                let previous = self.entries[i].1.clone();
                self.entries[i].1 = value;
                return Some(previous);
            }
            i += 1;
        }
        self.entries.push((copy_str(name), value));
        None
    }

    /// Insert or replace a type alias, returning the previous type if any.
    pub fn insert_alias(&mut self, name: &str, ty: ConstType) -> Option<ConstType> {
        let mut i = 0;
        while i < self.aliases.len() {
            if self.aliases[i].0.as_str() == name {
                let previous = self.aliases[i].1;
                self.aliases[i].1 = ty;
                return Some(previous);
            }
            i += 1;
        }
        self.aliases.push((copy_str(name), ty));
        None
    }

    /// Look up a constant by name.
    pub fn get(&self, name: &str) -> Option<&ConstValue> {
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].0.as_str() == name {
                return Some(&self.entries[i].1);
            }
            i += 1;
        }
        None
    }

    /// Look up a scalar/vector type alias by name.
    pub fn get_alias(&self, name: &str) -> Option<ConstType> {
        let mut i = 0;
        while i < self.aliases.len() {
            if self.aliases[i].0.as_str() == name {
                return Some(self.aliases[i].1);
            }
            i += 1;
        }
        None
    }

    /// Whether a constant with this name exists.
    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Number of constants in the environment (aliases are not counted).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the environment has no constants (aliases may still exist).
    pub fn is_empty(&self) -> bool {
        self.entries.len() == 0
    }

    /// The constant names, in insertion order.
    pub fn names(&self) -> Vec<&str> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.entries.len() {
            out.push(self.entries[i].0.as_str());
            i += 1;
        }
        out
    }

    /// The type-alias names, in insertion order.
    pub fn alias_names(&self) -> Vec<&str> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.aliases.len() {
            out.push(self.aliases[i].0.as_str());
            i += 1;
        }
        out
    }
}

// ===========================================================================
// Errors
// ===========================================================================

/// The category of a [`ConstEvalError`].
///
/// The taxonomy is this module's own; it does not mirror naga's
/// `ConstantEvaluatorError` variants or ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstEvalErrorKind {
    /// An identifier is not a known constant or override value.
    UnknownIdentifier,
    /// A type/constructor name is not known (for example a template argument
    /// that is not a scalar type or scalar alias).
    UnknownType,
    /// A vector member is not a valid swizzle for the vector's size.
    UnknownMember,
    /// Two module-scope `const`/`override` declarations share a name (or two
    /// aliases share a name).
    DuplicateDeclaration,
    /// Constant dependencies form a cycle.
    DependencyCycle,
    /// A named `override` has neither an initializer nor a supplied value and
    /// is referenced by an evaluated expression.
    MissingOverrideValue,
    /// Operand, argument, initializer or annotation types are incompatible, or
    /// an operator is not defined for the given type.
    TypeMismatch,
    /// A constructor, builtin or attribute was called with the wrong number of
    /// arguments.
    ArityMismatch,
    /// Integer or floating-point division (or integer remainder) by zero.
    DivisionByZero,
    /// Checked integer arithmetic overflow/underflow, or a floating-point
    /// result that overflowed to infinity.
    Overflow,
    /// A value cannot be represented in the target type (conversion out of
    /// range, an array/workgroup size outside `u32`, a non-finite conversion
    /// result, or a NaN floating-point result).
    NotRepresentable,
    /// A shift amount is negative.
    InvalidShift,
    /// A vector index is negative or out of bounds.
    InvalidIndex,
    /// An expression is valid WGSL syntax but not a constant expression here:
    /// a module-scope `var`/function/struct reference, a user function call, a
    /// pointer operation, or a call to an unknown function.
    NonConstExpression,
    /// A construct or WGSL builtin outside the supported constant-evaluation
    /// subset (matrices, arrays, structs, textures, atomics, other builtins,
    /// ...).
    Unsupported,
    /// A module-scope `const_assert` evaluated to `false`.
    ConstAssertFailed,
    /// An array length is zero, negative, runtime-sized, or absent.
    InvalidArrayLength,
    /// A workgroup size argument is zero or negative.
    InvalidWorkgroupSize,
}

impl ConstEvalErrorKind {
    /// A short lowercase description of the category, used in messages.
    pub fn name(self) -> &'static str {
        match self {
            ConstEvalErrorKind::UnknownIdentifier => "unknown identifier",
            ConstEvalErrorKind::UnknownType => "unknown type",
            ConstEvalErrorKind::UnknownMember => "unknown member",
            ConstEvalErrorKind::DuplicateDeclaration => "duplicate declaration",
            ConstEvalErrorKind::DependencyCycle => "dependency cycle",
            ConstEvalErrorKind::MissingOverrideValue => "missing override value",
            ConstEvalErrorKind::TypeMismatch => "type mismatch",
            ConstEvalErrorKind::ArityMismatch => "arity mismatch",
            ConstEvalErrorKind::DivisionByZero => "division by zero",
            ConstEvalErrorKind::Overflow => "overflow",
            ConstEvalErrorKind::NotRepresentable => "not representable",
            ConstEvalErrorKind::InvalidShift => "invalid shift",
            ConstEvalErrorKind::InvalidIndex => "invalid index",
            ConstEvalErrorKind::NonConstExpression => "non-constant expression",
            ConstEvalErrorKind::Unsupported => "unsupported",
            ConstEvalErrorKind::ConstAssertFailed => "const_assert failed",
            ConstEvalErrorKind::InvalidArrayLength => "invalid array length",
            ConstEvalErrorKind::InvalidWorkgroupSize => "invalid workgroup size",
        }
    }
}

/// A constant-evaluation error with a byte span into the WGSL source.
///
/// Like [`crate::wgsl_parser::ParseError`] this type does not implement
/// `Display` or `std::error::Error`; use [`message`](ConstEvalError::message)
/// for the human-readable description and [`position`](ConstEvalError::position)
/// to map the span to a 1-based line/column.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConstEvalError {
    /// The error category.
    pub kind: ConstEvalErrorKind,
    /// A human-readable description of the failure.
    pub message: String,
    /// Byte span of the offending token or expression.
    pub span: Span,
}

impl ConstEvalError {
    /// Construct an error from a kind, message and span.
    pub fn new(kind: ConstEvalErrorKind, message: &str, span: Span) -> ConstEvalError {
        ConstEvalError {
            kind,
            message: copy_str(message),
            span,
        }
    }

    /// The human-readable message (same as the `message` field).
    pub fn message(&self) -> &str {
        self.message.as_str()
    }

    /// The 1-based line and column of the start of the offending span.
    pub fn position(&self, source: &str) -> SourcePosition {
        self.span.start_position(source)
    }
}

fn eval_error(kind: ConstEvalErrorKind, message: &str, span: Span) -> ConstEvalError {
    ConstEvalError::new(kind, message, span)
}

fn eval_error_owned(kind: ConstEvalErrorKind, message: String, span: Span) -> ConstEvalError {
    ConstEvalError { kind, message, span }
}

// ===========================================================================
// Module-level results and workgroup size values
// ===========================================================================

/// One resolved module-scope `const` or `override` declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstBinding {
    /// The declared name.
    pub name: String,
    /// The resolved value (after conversion to the declared type, if any;
    /// override values are materialized to a concrete type).
    pub value: ConstValue,
    /// The declared type if the declaration had a type annotation, otherwise
    /// the inferred type of `value`.
    pub ty: ConstType,
    /// `true` for an `override` declaration, `false` for a `const`.
    pub is_override: bool,
    /// Span of the declaration (from the first attribute or keyword through
    /// the initializer / type).
    pub span: Span,
}

/// The result of [`evaluate_module_constants`] /
/// [`evaluate_module_constants_with_overrides`].
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleConstants {
    /// Environment containing all resolved `const` and `override` values, plus
    /// the module's scalar/vector type aliases.
    pub env: ConstEnv,
    /// Resolved `const` declarations, in module source order.
    pub consts: Vec<ConstBinding>,
    /// Resolved `override` declarations, in module source order.
    pub overrides: Vec<ConstBinding>,
    /// Names of `override` declarations that had neither an initializer nor a
    /// supplied value; they are absent from `env`.
    pub unresolved_overrides: Vec<String>,
    /// Number of module-scope `const_assert` declarations that were evaluated.
    pub asserts_checked: usize,
}

impl ModuleConstants {
    /// Look up a resolved constant or override value by name.
    pub fn get(&self, name: &str) -> Option<&ConstValue> {
        self.env.get(name)
    }

    /// Look up a resolved declaration (constant or override) by name.
    pub fn binding(&self, name: &str) -> Option<&ConstBinding> {
        let mut i = 0;
        while i < self.consts.len() {
            if self.consts[i].name.as_str() == name {
                return Some(&self.consts[i]);
            }
            i += 1;
        }
        i = 0;
        while i < self.overrides.len() {
            if self.overrides[i].name.as_str() == name {
                return Some(&self.overrides[i]);
            }
            i += 1;
        }
        None
    }
}

/// The evaluated `(x, y, z)` dimensions of a `@workgroup_size(...)` attribute.
///
/// Missing trailing arguments are already filled in with `1`. Device limits
/// are not checked by the evaluator; see [`eval_workgroup_size`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WorkgroupSizeValue {
    /// x dimension (first argument).
    pub x: u32,
    /// y dimension (second argument, or `1` when omitted).
    pub y: u32,
    /// z dimension (third argument, or `1` when omitted).
    pub z: u32,
}

impl WorkgroupSizeValue {
    /// Construct a workgroup size value.
    pub fn new(x: u32, y: u32, z: u32) -> WorkgroupSizeValue {
        WorkgroupSizeValue { x, y, z }
    }

    /// The dimensions as `[x, y, z]`.
    pub fn as_array(self) -> [u32; 3] {
        [self.x, self.y, self.z]
    }

    /// The product `x * y * z`, saturating at `u64::MAX` for extreme values
    /// instead of panicking. The product fits in `u64` for every realistic
    /// workgroup size.
    pub fn total(self) -> u64 {
        let xy = self.x as u64 * self.y as u64;
        match xy.checked_mul(self.z as u64) {
            Some(total) => total,
            None => u64::MAX,
        }
    }
}

// ===========================================================================
// Small string / integer helpers
// ===========================================================================

fn copy_str(text: &str) -> String {
    let mut owned = String::new();
    owned.push_str(text);
    owned
}

/// Append a decimal `u8` to `out` without using `format!` (Rattle-friendly).
fn push_u8(out: &mut String, value: u8) {
    if value >= 100 {
        out.push(byte_to_digit(value / 100));
        out.push(byte_to_digit((value / 10) % 10));
        out.push(byte_to_digit(value % 10));
    } else if value >= 10 {
        out.push(byte_to_digit(value / 10));
        out.push(byte_to_digit(value % 10));
    } else {
        out.push(byte_to_digit(value));
    }
}

fn byte_to_digit(value: u8) -> char {
    match value {
        0 => '0',
        1 => '1',
        2 => '2',
        3 => '3',
        4 => '4',
        5 => '5',
        6 => '6',
        7 => '7',
        8 => '8',
        _ => '9',
    }
}

/// Build a message of the form `prefix` + `name` + `suffix` without using
/// `format!`. Callers include any quoting backticks in `prefix`/`suffix`.
fn quoted_name(prefix: &str, name: &str, suffix: &str) -> String {
    let mut out = String::new();
    out.push_str(prefix);
    out.push_str(name);
    out.push_str(suffix);
    out
}

// ===========================================================================
// Scalar conversion helpers
// ===========================================================================

fn not_representable(target: ConstScalar, span: Span) -> ConstEvalError {
    let mut message = String::new();
    message.push_str("value is not representable as `");
    message.push_str(target.name());
    message.push('`');
    eval_error_owned(ConstEvalErrorKind::NotRepresentable, message, span)
}

fn overflow_error(span: Span) -> ConstEvalError {
    eval_error(
        ConstEvalErrorKind::Overflow,
        "integer overflow in constant expression",
        span,
    )
}

fn implicit_conversion_error(source: ConstScalar, target: ConstScalar, span: Span) -> ConstEvalError {
    let mut message = String::new();
    message.push_str("cannot implicitly convert `");
    message.push_str(source.name());
    message.push_str("` to `");
    message.push_str(target.name());
    message.push('`');
    eval_error_owned(ConstEvalErrorKind::TypeMismatch, message, span)
}

fn scalar_is_nan(value: ScalarValue) -> bool {
    match value {
        ScalarValue::AbstractFloat(inner) => inner.is_nan(),
        ScalarValue::F16(inner) => inner.is_nan(),
        ScalarValue::F32(inner) => inner.is_nan(),
        ScalarValue::F64(inner) => inner.is_nan(),
        _ => false,
    }
}

fn scalar_is_infinite(value: ScalarValue) -> bool {
    match value {
        ScalarValue::AbstractFloat(inner) => inner.is_infinite(),
        ScalarValue::F16(inner) => inner.is_infinite(),
        ScalarValue::F32(inner) => inner.is_infinite(),
        ScalarValue::F64(inner) => inner.is_infinite(),
        _ => false,
    }
}

/// The numeric value of any floating-point scalar as `f64`.
fn float_to_f64(value: ScalarValue) -> Option<f64> {
    match value {
        ScalarValue::AbstractFloat(inner) => Some(inner),
        ScalarValue::F16(inner) => Some(inner.to_f64()),
        ScalarValue::F32(inner) => Some(inner as f64),
        ScalarValue::F64(inner) => Some(inner),
        _ => None,
    }
}

/// Round an `f64` result to the target floating-point scalar type. Non-finite
/// values are preserved here; callers decide whether they are errors.
fn round_float_to_scalar(
    target: ConstScalar,
    value: f64,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    match target {
        ConstScalar::AbstractFloat => Ok(ScalarValue::AbstractFloat(value)),
        ConstScalar::F64 => Ok(ScalarValue::F64(value)),
        ConstScalar::F32 => Ok(ScalarValue::F32(value as f32)),
        ConstScalar::F16 => Ok(ScalarValue::F16(F16::from_f64(value))),
        _ => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "internal: floating-point result target is not a float type",
            span,
        )),
    }
}

/// Finish a floating-point *arithmetic* operation: round to `target`, then
/// reject non-finite results (`Overflow` for infinity, `NotRepresentable` for
/// NaN).
fn finish_float_arithmetic(
    target: ConstScalar,
    raw: f64,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    let rounded = round_float_to_scalar(target, raw, span)?;
    if scalar_is_nan(rounded) {
        return Err(eval_error(
            ConstEvalErrorKind::NotRepresentable,
            "floating-point result is NaN",
            span,
        ));
    }
    if scalar_is_infinite(rounded) {
        return Err(eval_error(
            ConstEvalErrorKind::Overflow,
            "floating-point result is infinite (overflow)",
            span,
        ));
    }
    Ok(rounded)
}

/// Finish a floating-point *conversion*: round to `target`, then reject
/// non-finite results with `NotRepresentable`.
fn finish_float_conversion(
    target: ConstScalar,
    raw: f64,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    let rounded = round_float_to_scalar(target, raw, span)?;
    if scalar_is_nan(rounded) || scalar_is_infinite(rounded) {
        return Err(not_representable(target, span));
    }
    Ok(rounded)
}

fn float_to_integer(value: f64, target: ConstScalar, span: Span) -> Result<ScalarValue, ConstEvalError> {
    if value.is_nan() || value.is_infinite() {
        return Err(not_representable(target, span));
    }
    let truncated = value.trunc();
    match target {
        ConstScalar::I32 => {
            if truncated < -2147483648.0 || truncated > 2147483647.0 {
                return Err(not_representable(target, span));
            }
            Ok(ScalarValue::I32(truncated as i32))
        }
        ConstScalar::U32 => {
            if truncated < 0.0 || truncated > 4294967295.0 {
                return Err(not_representable(target, span));
            }
            Ok(ScalarValue::U32(truncated as u32))
        }
        ConstScalar::I64 => {
            // 2^63 is exactly representable as f64; the upper bound is exclusive.
            if truncated < -9223372036854775808.0 || truncated >= 9223372036854775808.0 {
                return Err(not_representable(target, span));
            }
            Ok(ScalarValue::I64(truncated as i64))
        }
        ConstScalar::U64 => {
            // 2^64 is exactly representable as f64; the upper bound is exclusive.
            if truncated < 0.0 || truncated >= 18446744073709551616.0 {
                return Err(not_representable(target, span));
            }
            Ok(ScalarValue::U64(truncated as u64))
        }
        _ => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "internal: integer conversion target is not an integer type",
            span,
        )),
    }
}

/// Convert a scalar to an integer target with explicit-constructor semantics.
///
/// Integer sources are truncated/sign-converted modulo the destination width;
/// float sources truncate toward zero; abstract integers must be in range.
fn integer_convert(
    value: ScalarValue,
    target: ConstScalar,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    match value {
        ScalarValue::AbstractInt(inner) => match target {
            ConstScalar::I32 => {
                if inner < -2147483648i64 || inner > 2147483647i64 {
                    return Err(not_representable(target, span));
                }
                Ok(ScalarValue::I32(inner as i32))
            }
            ConstScalar::U32 => {
                if inner < 0 || inner > 4294967295i64 {
                    return Err(not_representable(target, span));
                }
                Ok(ScalarValue::U32(inner as u32))
            }
            ConstScalar::I64 => Ok(ScalarValue::I64(inner)),
            ConstScalar::U64 => {
                if inner < 0 {
                    return Err(not_representable(target, span));
                }
                Ok(ScalarValue::U64(inner as u64))
            }
            _ => Err(not_representable(target, span)),
        },
        ScalarValue::I32(inner) => match target {
            ConstScalar::I32 => Ok(ScalarValue::I32(inner)),
            ConstScalar::U32 => Ok(ScalarValue::U32(inner as u32)),
            ConstScalar::I64 => Ok(ScalarValue::I64(inner as i64)),
            ConstScalar::U64 => Ok(ScalarValue::U64(inner as i64 as u64)),
            _ => Err(not_representable(target, span)),
        },
        ScalarValue::U32(inner) => match target {
            ConstScalar::I32 => Ok(ScalarValue::I32(inner as i32)),
            ConstScalar::U32 => Ok(ScalarValue::U32(inner)),
            ConstScalar::I64 => Ok(ScalarValue::I64(inner as i64)),
            ConstScalar::U64 => Ok(ScalarValue::U64(inner as u64)),
            _ => Err(not_representable(target, span)),
        },
        ScalarValue::I64(inner) => match target {
            ConstScalar::I32 => Ok(ScalarValue::I32(inner as i32)),
            ConstScalar::U32 => Ok(ScalarValue::U32(inner as u32)),
            ConstScalar::I64 => Ok(ScalarValue::I64(inner)),
            ConstScalar::U64 => Ok(ScalarValue::U64(inner as u64)),
            _ => Err(not_representable(target, span)),
        },
        ScalarValue::U64(inner) => match target {
            ConstScalar::I32 => Ok(ScalarValue::I32(inner as i32)),
            ConstScalar::U32 => Ok(ScalarValue::U32(inner as u32)),
            ConstScalar::I64 => Ok(ScalarValue::I64(inner as i64)),
            ConstScalar::U64 => Ok(ScalarValue::U64(inner)),
            _ => Err(not_representable(target, span)),
        },
        ScalarValue::AbstractFloat(inner) => float_to_integer(inner, target, span),
        ScalarValue::F16(inner) => float_to_integer(inner.to_f64(), target, span),
        ScalarValue::F32(inner) => float_to_integer(inner as f64, target, span),
        ScalarValue::F64(inner) => float_to_integer(inner, target, span),
        ScalarValue::Bool(_) => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "cannot convert `bool` to an integer type",
            span,
        )),
    }
}

/// Explicit constructor conversion of one scalar to `target`.
///
/// Every numeric-to-numeric conversion is allowed (integer conversions
/// truncate/reinterpret modulo the target width, float-to-integer truncates
/// toward zero, integer/float-to-float rounds and must stay finite). `bool`
/// only converts to itself.
fn convert_scalar(
    value: ScalarValue,
    target: ConstScalar,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    let source = value.scalar();
    if source == target {
        return Ok(value);
    }
    if source == ConstScalar::Bool || target == ConstScalar::Bool {
        let mut message = String::new();
        message.push_str("cannot convert `");
        message.push_str(source.name());
        message.push_str("` to `");
        message.push_str(target.name());
        message.push('`');
        return Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            message,
            span,
        ));
    }
    if target.is_integer() {
        return integer_convert(value, target, span);
    }
    if target.is_float() {
        let raw = match value {
            ScalarValue::AbstractInt(inner) => inner as f64,
            ScalarValue::I32(inner) => inner as f64,
            ScalarValue::U32(inner) => inner as f64,
            ScalarValue::I64(inner) => inner as f64,
            ScalarValue::U64(inner) => inner as f64,
            ScalarValue::AbstractFloat(inner) => inner,
            ScalarValue::F16(inner) => inner.to_f64(),
            ScalarValue::F32(inner) => inner as f64,
            ScalarValue::F64(inner) => inner,
            ScalarValue::Bool(_) => {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "cannot convert `bool` to a floating-point type",
                    span,
                ));
            }
        };
        return finish_float_conversion(target, raw, span);
    }
    Err(eval_error(
        ConstEvalErrorKind::TypeMismatch,
        "unsupported scalar conversion target",
        span,
    ))
}

/// Implicit conversion of one scalar to `target`: identity, abstract ->
/// concrete, and `abstract-int` -> `abstract-float` only.
fn coerce_scalar(
    value: ScalarValue,
    target: ConstScalar,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    let source = value.scalar();
    if source == target {
        return Ok(value);
    }
    if source == ConstScalar::AbstractInt && target.is_numeric() {
        return convert_scalar(value, target, span);
    }
    if source == ConstScalar::AbstractFloat && target.is_float() {
        return convert_scalar(value, target, span);
    }
    Err(implicit_conversion_error(source, target, span))
}

/// Implicit conversion of a whole value (scalar or vector) to `target`.
fn coerce_value(
    value: ConstValue,
    target: ConstType,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    match (value, target) {
        (ConstValue::Scalar(inner), ConstType::Scalar(element)) => {
            Ok(ConstValue::Scalar(coerce_scalar(inner, element, span)?))
        }
        (ConstValue::Vector(values), ConstType::Vector { size, element }) => {
            if values.len() != size as usize {
                let mut message = String::new();
                message.push_str("expected a vector with ");
                push_u8(&mut message, size);
                message.push_str(" components, found ");
                push_u8(&mut message, values.len() as u8);
                return Err(eval_error_owned(
                    ConstEvalErrorKind::TypeMismatch,
                    message,
                    span,
                ));
            }
            let mut converted: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < values.len() {
                converted.push(coerce_scalar(values[i], element, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(converted))
        }
        (value, target) => {
            let mut message = String::new();
            message.push_str("expected a value of type `");
            message.push_str(&target.name());
            message.push_str("`, found `");
            message.push_str(&value.type_name());
            message.push('`');
            Err(eval_error_owned(
                ConstEvalErrorKind::TypeMismatch,
                message,
                span,
            ))
        }
    }
}

/// Materialize an `abstract-int`/`abstract-float` value to `i32`/`f32`
/// (component-wise for vectors), as required for override values. Concrete
/// values are returned unchanged.
fn materialize_value(value: ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
    match value {
        ConstValue::Scalar(ScalarValue::AbstractInt(inner)) => {
            Ok(ConstValue::Scalar(coerce_scalar(
                ScalarValue::AbstractInt(inner),
                ConstScalar::I32,
                span,
            )?))
        }
        ConstValue::Scalar(ScalarValue::AbstractFloat(inner)) => {
            Ok(ConstValue::Scalar(coerce_scalar(
                ScalarValue::AbstractFloat(inner),
                ConstScalar::F32,
                span,
            )?))
        }
        ConstValue::Scalar(inner) => Ok(ConstValue::Scalar(inner)),
        ConstValue::Vector(values) => {
            if values.len() == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "malformed zero-component vector constant",
                    span,
                ));
            }
            let first = values[0].scalar();
            let target = match first {
                ConstScalar::AbstractInt => ConstScalar::I32,
                ConstScalar::AbstractFloat => ConstScalar::F32,
                other => other,
            };
            let mut converted: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < values.len() {
                converted.push(coerce_scalar(values[i], target, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(converted))
        }
    }
}

// ===========================================================================
// Operator operand typing
// ===========================================================================

/// The common numeric type of two operands under the implicit conversion
/// rules, or a type error.
fn unify_scalar(
    left: ConstScalar,
    right: ConstScalar,
    span: Span,
) -> Result<ConstScalar, ConstEvalError> {
    if left == right {
        return Ok(left);
    }
    if left.is_abstract() && !right.is_abstract() {
        if left == ConstScalar::AbstractInt && right.is_numeric() {
            return Ok(right);
        }
        if left == ConstScalar::AbstractFloat && right.is_float() {
            return Ok(right);
        }
    }
    if right.is_abstract() && !left.is_abstract() {
        if right == ConstScalar::AbstractInt && left.is_numeric() {
            return Ok(left);
        }
        if right == ConstScalar::AbstractFloat && left.is_float() {
            return Ok(left);
        }
    }
    if (left == ConstScalar::AbstractInt && right == ConstScalar::AbstractFloat)
        || (left == ConstScalar::AbstractFloat && right == ConstScalar::AbstractInt)
    {
        return Ok(ConstScalar::AbstractFloat);
    }
    let mut message = String::new();
    message.push_str("no common type for operands of types `");
    message.push_str(left.name());
    message.push_str("` and `");
    message.push_str(right.name());
    message.push('`');
    Err(eval_error_owned(
        ConstEvalErrorKind::TypeMismatch,
        message,
        span,
    ))
}

fn uniform_vector_scalar(values: &[ScalarValue]) -> Option<ConstScalar> {
    if values.len() == 0 {
        return None;
    }
    let first = values[0].scalar();
    let mut i = 1;
    while i < values.len() {
        if values[i].scalar() != first {
            return None;
        }
        i += 1;
    }
    Some(first)
}

/// Coerce both operands of a binary operator to a common type and shape.
///
/// Returns `(left, right, element_scalar)` where both values have the same
/// shape (both scalar or both vectors of equal size) and the same component
/// scalar type `element_scalar`.
fn unify_values(
    left: &ConstValue,
    right: &ConstValue,
    left_span: Span,
    right_span: Span,
    span: Span,
) -> Result<(ConstValue, ConstValue, ConstScalar), ConstEvalError> {
    match (left, right) {
        (ConstValue::Scalar(left_value), ConstValue::Scalar(right_value)) => {
            let target = unify_scalar(left_value.scalar(), right_value.scalar(), span)?;
            let left_coerced = coerce_scalar(*left_value, target, left_span)?;
            let right_coerced = coerce_scalar(*right_value, target, right_span)?;
            Ok((
                ConstValue::Scalar(left_coerced),
                ConstValue::Scalar(right_coerced),
                target,
            ))
        }
        (ConstValue::Vector(left_values), ConstValue::Vector(right_values)) => {
            if left_values.len() != right_values.len() {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "binary operator requires vectors of the same size",
                    span,
                ));
            }
            let left_element = match uniform_vector_scalar(left_values) {
                Some(element) => element,
                None => {
                    return Err(eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "malformed vector constant: components must have a uniform scalar type",
                        span,
                    ))
                }
            };
            let right_element = match uniform_vector_scalar(right_values) {
                Some(element) => element,
                None => {
                    return Err(eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "malformed vector constant: components must have a uniform scalar type",
                        span,
                    ))
                }
            };
            let target = unify_scalar(left_element, right_element, span)?;
            let mut left_coerced: Vec<ScalarValue> = Vec::new();
            let mut right_coerced: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < left_values.len() {
                left_coerced.push(coerce_scalar(left_values[i], target, left_span)?);
                right_coerced.push(coerce_scalar(right_values[i], target, right_span)?);
                i += 1;
            }
            Ok((
                ConstValue::Vector(left_coerced),
                ConstValue::Vector(right_coerced),
                target,
            ))
        }
        _ => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "binary operator requires both operands to be scalars or vectors of the same size",
            span,
        )),
    }
}

fn repeat_scalar(value: ScalarValue, count: usize) -> Vec<ScalarValue> {
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut i = 0;
    while i < count {
        out.push(value);
        i += 1;
    }
    out
}

fn arithmetic_operand_element(
    value: &ConstValue,
    span: Span,
) -> Result<ConstScalar, ConstEvalError> {
    match value {
        ConstValue::Scalar(inner) => Ok(inner.scalar()),
        ConstValue::Vector(components) => match uniform_vector_scalar(components) {
            Some(element) => Ok(element),
            None => Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "malformed vector constant: components must have a uniform scalar type",
                span,
            )),
        },
    }
}

/// Coerce the operands of an arithmetic operator (`+ - * / %`) to a common
/// numeric component type, broadcasting a scalar operand component-wise when
/// the other operand is a vector.
///
/// WGSL's mixed scalar/vector arithmetic table allows a numeric scalar on
/// either side of `+ - * / %` with a vector: the scalar is replicated to every
/// component of the result. Both returned values therefore have the same
/// shape (both scalars, or vectors of the same size), after which the normal
/// component-wise loops apply. Comparisons, bitwise operators and shifts do
/// not broadcast and keep using [`unify_values`] / shape checks.
fn unify_arithmetic_values(
    left: &ConstValue,
    right: &ConstValue,
    left_span: Span,
    right_span: Span,
    span: Span,
) -> Result<(ConstValue, ConstValue, ConstScalar), ConstEvalError> {
    let left_element = arithmetic_operand_element(left, left_span)?;
    let right_element = arithmetic_operand_element(right, right_span)?;
    let target = unify_scalar(left_element, right_element, span)?;
    if !target.is_numeric() {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "arithmetic operators require numeric operands",
            span,
        ));
    }
    match (left, right) {
        (ConstValue::Scalar(a), ConstValue::Scalar(b)) => {
            let left_coerced = coerce_scalar(*a, target, left_span)?;
            let right_coerced = coerce_scalar(*b, target, right_span)?;
            Ok((
                ConstValue::Scalar(left_coerced),
                ConstValue::Scalar(right_coerced),
                target,
            ))
        }
        (ConstValue::Vector(a), ConstValue::Vector(b)) => {
            if a.len() != b.len() {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "arithmetic operator requires vectors of the same size, or one numeric scalar operand",
                    span,
                ));
            }
            let mut left_coerced: Vec<ScalarValue> = Vec::new();
            let mut right_coerced: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < a.len() {
                left_coerced.push(coerce_scalar(a[i], target, left_span)?);
                right_coerced.push(coerce_scalar(b[i], target, right_span)?);
                i += 1;
            }
            Ok((
                ConstValue::Vector(left_coerced),
                ConstValue::Vector(right_coerced),
                target,
            ))
        }
        (ConstValue::Vector(a), ConstValue::Scalar(b)) => {
            let scalar = coerce_scalar(*b, target, right_span)?;
            let mut left_coerced: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < a.len() {
                left_coerced.push(coerce_scalar(a[i], target, left_span)?);
                i += 1;
            }
            Ok((
                ConstValue::Vector(left_coerced),
                ConstValue::Vector(repeat_scalar(scalar, a.len())),
                target,
            ))
        }
        (ConstValue::Scalar(a), ConstValue::Vector(b)) => {
            let scalar = coerce_scalar(*a, target, left_span)?;
            let mut right_coerced: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < b.len() {
                right_coerced.push(coerce_scalar(b[i], target, right_span)?);
                i += 1;
            }
            Ok((
                ConstValue::Vector(repeat_scalar(scalar, b.len())),
                ConstValue::Vector(right_coerced),
                target,
            ))
        }
    }
}

// ===========================================================================
// Scalar arithmetic, comparison, bitwise and shift operations
// ===========================================================================

fn checked_i64(op: BinaryOp, a: i64, b: i64, span: Span) -> Result<i64, ConstEvalError> {
    let result = match op {
        BinaryOp::Add => a.checked_add(b),
        BinaryOp::Subtract => a.checked_sub(b),
        BinaryOp::Multiply => a.checked_mul(b),
        BinaryOp::Divide => {
            if b == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "integer division by zero",
                    span,
                ));
            }
            a.checked_div(b)
        }
        BinaryOp::Remainder => {
            if b == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "integer remainder by zero",
                    span,
                ));
            }
            a.checked_rem(b)
        }
        _ => {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "operator is not an integer arithmetic operator",
                span,
            ))
        }
    };
    match result {
        Some(value) => Ok(value),
        None => Err(overflow_error(span)),
    }
}

fn checked_i32(op: BinaryOp, a: i32, b: i32, span: Span) -> Result<i32, ConstEvalError> {
    let result = match op {
        BinaryOp::Add => a.checked_add(b),
        BinaryOp::Subtract => a.checked_sub(b),
        BinaryOp::Multiply => a.checked_mul(b),
        BinaryOp::Divide => {
            if b == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "integer division by zero",
                    span,
                ));
            }
            a.checked_div(b)
        }
        BinaryOp::Remainder => {
            if b == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "integer remainder by zero",
                    span,
                ));
            }
            a.checked_rem(b)
        }
        _ => {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "operator is not an integer arithmetic operator",
                span,
            ))
        }
    };
    match result {
        Some(value) => Ok(value),
        None => Err(overflow_error(span)),
    }
}

fn checked_u32(op: BinaryOp, a: u32, b: u32, span: Span) -> Result<u32, ConstEvalError> {
    let result = match op {
        BinaryOp::Add => a.checked_add(b),
        BinaryOp::Subtract => a.checked_sub(b),
        BinaryOp::Multiply => a.checked_mul(b),
        BinaryOp::Divide => {
            if b == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "integer division by zero",
                    span,
                ));
            }
            a.checked_div(b)
        }
        BinaryOp::Remainder => {
            if b == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "integer remainder by zero",
                    span,
                ));
            }
            a.checked_rem(b)
        }
        _ => {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "operator is not an integer arithmetic operator",
                span,
            ))
        }
    };
    match result {
        Some(value) => Ok(value),
        None => Err(overflow_error(span)),
    }
}

fn checked_u64(op: BinaryOp, a: u64, b: u64, span: Span) -> Result<u64, ConstEvalError> {
    let result = match op {
        BinaryOp::Add => a.checked_add(b),
        BinaryOp::Subtract => a.checked_sub(b),
        BinaryOp::Multiply => a.checked_mul(b),
        BinaryOp::Divide => {
            if b == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "integer division by zero",
                    span,
                ));
            }
            a.checked_div(b)
        }
        BinaryOp::Remainder => {
            if b == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "integer remainder by zero",
                    span,
                ));
            }
            a.checked_rem(b)
        }
        _ => {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "operator is not an integer arithmetic operator",
                span,
            ))
        }
    };
    match result {
        Some(value) => Ok(value),
        None => Err(overflow_error(span)),
    }
}

fn float_arithmetic(
    op: BinaryOp,
    left: f64,
    right: f64,
    target: ConstScalar,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    let raw = match op {
        BinaryOp::Add => left + right,
        BinaryOp::Subtract => left - right,
        BinaryOp::Multiply => left * right,
        BinaryOp::Divide => {
            if right == 0.0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "floating-point division by zero",
                    span,
                ));
            }
            left / right
        }
        BinaryOp::Remainder => {
            if right == 0.0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "floating-point remainder by zero",
                    span,
                ));
            }
            // WGSL: for floating-point T, e1 % e2 is e1 - e2 * trunc(e1 / e2).
            let quotient = left / right;
            let truncated = quotient.trunc();
            left - right * truncated
        }
        _ => {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "operator is not a floating-point arithmetic operator",
                span,
            ))
        }
    };
    finish_float_arithmetic(target, raw, span)
}

/// Apply an arithmetic operator (`+ - * / %`) to two already-unified scalar
/// operands of the same scalar type.
fn arithmetic_scalar(
    op: BinaryOp,
    left: ScalarValue,
    right: ScalarValue,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    match (left, right) {
        (ScalarValue::AbstractInt(a), ScalarValue::AbstractInt(b)) => {
            Ok(ScalarValue::AbstractInt(checked_i64(op, a, b, span)?))
        }
        (ScalarValue::I32(a), ScalarValue::I32(b)) => {
            Ok(ScalarValue::I32(checked_i32(op, a, b, span)?))
        }
        (ScalarValue::U32(a), ScalarValue::U32(b)) => {
            Ok(ScalarValue::U32(checked_u32(op, a, b, span)?))
        }
        (ScalarValue::I64(a), ScalarValue::I64(b)) => {
            Ok(ScalarValue::I64(checked_i64(op, a, b, span)?))
        }
        (ScalarValue::U64(a), ScalarValue::U64(b)) => {
            Ok(ScalarValue::U64(checked_u64(op, a, b, span)?))
        }
        (ScalarValue::AbstractFloat(a), ScalarValue::AbstractFloat(b)) => {
            float_arithmetic(op, a, b, ConstScalar::AbstractFloat, span)
        }
        (ScalarValue::F16(a), ScalarValue::F16(b)) => {
            float_arithmetic(op, a.to_f64(), b.to_f64(), ConstScalar::F16, span)
        }
        (ScalarValue::F32(a), ScalarValue::F32(b)) => {
            float_arithmetic(op, a as f64, b as f64, ConstScalar::F32, span)
        }
        (ScalarValue::F64(a), ScalarValue::F64(b)) => {
            float_arithmetic(op, a, b, ConstScalar::F64, span)
        }
        (left, right) => {
            let mut message = String::new();
            message.push_str("arithmetic is not defined for `");
            message.push_str(left.type_name());
            message.push_str("` and `");
            message.push_str(right.type_name());
            message.push('`');
            Err(eval_error_owned(
                ConstEvalErrorKind::TypeMismatch,
                message,
                span,
            ))
        }
    }
}

fn compare_signed(op: BinaryOp, a: i64, b: i64) -> bool {
    match op {
        BinaryOp::LessThan => a < b,
        BinaryOp::GreaterThan => a > b,
        BinaryOp::LessThanEqual => a <= b,
        BinaryOp::GreaterThanEqual => a >= b,
        BinaryOp::Equal => a == b,
        BinaryOp::NotEqual => a != b,
        _ => false,
    }
}

fn compare_unsigned(op: BinaryOp, a: u64, b: u64) -> bool {
    match op {
        BinaryOp::LessThan => a < b,
        BinaryOp::GreaterThan => a > b,
        BinaryOp::LessThanEqual => a <= b,
        BinaryOp::GreaterThanEqual => a >= b,
        BinaryOp::Equal => a == b,
        BinaryOp::NotEqual => a != b,
        _ => false,
    }
}

fn compare_float(op: BinaryOp, a: f64, b: f64) -> bool {
    match op {
        BinaryOp::LessThan => a < b,
        BinaryOp::GreaterThan => a > b,
        BinaryOp::LessThanEqual => a <= b,
        BinaryOp::GreaterThanEqual => a >= b,
        BinaryOp::Equal => a == b,
        BinaryOp::NotEqual => a != b,
        _ => false,
    }
}

enum NumericKey {
    Signed(i64),
    Unsigned(u64),
    Float(f64),
    Bool(bool),
}

fn numeric_key(value: ScalarValue) -> Result<NumericKey, ConstEvalError> {
    match value {
        ScalarValue::AbstractInt(inner) => Ok(NumericKey::Signed(inner)),
        ScalarValue::I32(inner) => Ok(NumericKey::Signed(inner as i64)),
        ScalarValue::I64(inner) => Ok(NumericKey::Signed(inner)),
        ScalarValue::U32(inner) => Ok(NumericKey::Unsigned(inner as u64)),
        ScalarValue::U64(inner) => Ok(NumericKey::Unsigned(inner)),
        ScalarValue::AbstractFloat(inner) => Ok(NumericKey::Float(inner)),
        ScalarValue::F16(inner) => Ok(NumericKey::Float(inner.to_f64())),
        ScalarValue::F32(inner) => Ok(NumericKey::Float(inner as f64)),
        ScalarValue::F64(inner) => Ok(NumericKey::Float(inner)),
        ScalarValue::Bool(inner) => Ok(NumericKey::Bool(inner)),
    }
}

/// Apply a comparison operator to two already-unified scalar operands.
fn compare_scalars(
    op: BinaryOp,
    left: ScalarValue,
    right: ScalarValue,
    target: ConstScalar,
    span: Span,
) -> Result<bool, ConstEvalError> {
    if target == ConstScalar::Bool {
        if op != BinaryOp::Equal && op != BinaryOp::NotEqual {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "relational operators are not defined for `bool`",
                span,
            ));
        }
    }
    let left_key = numeric_key(left)?;
    let right_key = numeric_key(right)?;
    match (left_key, right_key) {
        (NumericKey::Signed(a), NumericKey::Signed(b)) => Ok(compare_signed(op, a, b)),
        (NumericKey::Unsigned(a), NumericKey::Unsigned(b)) => Ok(compare_unsigned(op, a, b)),
        (NumericKey::Float(a), NumericKey::Float(b)) => Ok(compare_float(op, a, b)),
        (NumericKey::Bool(a), NumericKey::Bool(b)) => match op {
            BinaryOp::Equal => Ok(a == b),
            BinaryOp::NotEqual => Ok(a != b),
            _ => Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "relational operators are not defined for `bool`",
                span,
            )),
        },
        _ => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "comparison operands do not have a common type",
            span,
        )),
    }
}

fn bitwise_scalar(
    op: BinaryOp,
    left: ScalarValue,
    right: ScalarValue,
    target: ConstScalar,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    if target == ConstScalar::Bool {
        match (left, right) {
            (ScalarValue::Bool(a), ScalarValue::Bool(b)) => match op {
                BinaryOp::BitAnd => Ok(ScalarValue::Bool(a && b)),
                BinaryOp::BitOr => Ok(ScalarValue::Bool(a || b)),
                _ => Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "operator is not defined for `bool` operands (`&` and `|` accept bool; `^` does not)",
                    span,
                )),
            },
            _ => Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "boolean bitwise operator requires `bool` operands",
                span,
            )),
        }
    } else {
        match (left, right) {
            (ScalarValue::AbstractInt(a), ScalarValue::AbstractInt(b)) => match op {
                BinaryOp::BitAnd => Ok(ScalarValue::AbstractInt(a & b)),
                BinaryOp::BitOr => Ok(ScalarValue::AbstractInt(a | b)),
                BinaryOp::BitXor => Ok(ScalarValue::AbstractInt(a ^ b)),
                _ => Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "operator is not an integer bitwise operator",
                    span,
                )),
            },
            (ScalarValue::I32(a), ScalarValue::I32(b)) => match op {
                BinaryOp::BitAnd => Ok(ScalarValue::I32(a & b)),
                BinaryOp::BitOr => Ok(ScalarValue::I32(a | b)),
                BinaryOp::BitXor => Ok(ScalarValue::I32(a ^ b)),
                _ => Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "operator is not an integer bitwise operator",
                    span,
                )),
            },
            (ScalarValue::U32(a), ScalarValue::U32(b)) => match op {
                BinaryOp::BitAnd => Ok(ScalarValue::U32(a & b)),
                BinaryOp::BitOr => Ok(ScalarValue::U32(a | b)),
                BinaryOp::BitXor => Ok(ScalarValue::U32(a ^ b)),
                _ => Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "operator is not an integer bitwise operator",
                    span,
                )),
            },
            (ScalarValue::I64(a), ScalarValue::I64(b)) => match op {
                BinaryOp::BitAnd => Ok(ScalarValue::I64(a & b)),
                BinaryOp::BitOr => Ok(ScalarValue::I64(a | b)),
                BinaryOp::BitXor => Ok(ScalarValue::I64(a ^ b)),
                _ => Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "operator is not an integer bitwise operator",
                    span,
                )),
            },
            (ScalarValue::U64(a), ScalarValue::U64(b)) => match op {
                BinaryOp::BitAnd => Ok(ScalarValue::U64(a & b)),
                BinaryOp::BitOr => Ok(ScalarValue::U64(a | b)),
                BinaryOp::BitXor => Ok(ScalarValue::U64(a ^ b)),
                _ => Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "operator is not an integer bitwise operator",
                    span,
                )),
            },
            (left, right) => {
                let mut message = String::new();
                message.push_str("bitwise operator is not defined for `");
                message.push_str(left.type_name());
                message.push_str("` and `");
                message.push_str(right.type_name());
                message.push('`');
                Err(eval_error_owned(
                    ConstEvalErrorKind::TypeMismatch,
                    message,
                    span,
                ))
            }
        }
    }
}

fn shift_width(scalar: ConstScalar) -> u32 {
    match scalar {
        ConstScalar::I32 | ConstScalar::U32 => 32,
        ConstScalar::I64 | ConstScalar::U64 | ConstScalar::AbstractInt => 64,
        _ => 0,
    }
}

/// The non-negative shift amount as a `u64`; negative signed amounts are
/// `InvalidShift` and non-integer amounts are type errors.
fn shift_amount(value: ScalarValue, span: Span) -> Result<u64, ConstEvalError> {
    match value {
        ScalarValue::AbstractInt(inner) => {
            if inner < 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::InvalidShift,
                    "shift amount must not be negative",
                    span,
                ));
            }
            if inner > 4294967295i64 {
                let mut message = String::new();
                message.push_str("shift amount ");
                push_i64(&mut message, inner);
                message.push_str(" does not fit in u32");
                return Err(eval_error_owned(
                    ConstEvalErrorKind::NotRepresentable,
                    message,
                    span,
                ));
            }
            Ok(inner as u64)
        }
        ScalarValue::U32(inner) => Ok(inner as u64),
        other => {
            let mut message = String::new();
            message.push_str("shift amount must be `u32` or `abstract-int`, found `");
            message.push_str(other.type_name());
            message.push('`');
            Err(eval_error_owned(
                ConstEvalErrorKind::TypeMismatch,
                message,
                span,
            ))
        }
    }
}

/// Shift one scalar left/right by a non-negative `shift` amount. The result
/// has the left operand's type. Out-of-range shift counts follow the WGSL
/// rules: `<<` and non-negative signed `>>` give `0`, negative signed `>>`
/// gives `-1`.
fn shift_scalar(
    op: BinaryOp,
    left: ScalarValue,
    right: ScalarValue,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    let shift = shift_amount(right, span)?;
    let left_scalar = left.scalar();
    let width = shift_width(left_scalar);
    if width == 0 {
        let mut message = String::new();
        message.push_str("shift operator requires an integer left operand, found `");
        message.push_str(left_scalar.name());
        message.push('`');
        return Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            message,
            span,
        ));
    }
    match left {
        ScalarValue::AbstractInt(a) => {
            if shift >= 64 {
                return Ok(ScalarValue::AbstractInt(if op == BinaryOp::ShiftRight && a < 0 {
                    -1
                } else {
                    0
                }));
            }
            let s = shift as u32;
            if op == BinaryOp::ShiftLeft {
                Ok(ScalarValue::AbstractInt(a << s))
            } else {
                Ok(ScalarValue::AbstractInt(a >> s))
            }
        }
        ScalarValue::I32(a) => {
            if shift >= 32 {
                return Ok(ScalarValue::I32(if op == BinaryOp::ShiftRight && a < 0 {
                    -1
                } else {
                    0
                }));
            }
            let s = shift as u32;
            if op == BinaryOp::ShiftLeft {
                Ok(ScalarValue::I32(a << s))
            } else {
                Ok(ScalarValue::I32(a >> s))
            }
        }
        ScalarValue::U32(a) => {
            if shift >= 32 {
                return Ok(ScalarValue::U32(0));
            }
            let s = shift as u32;
            if op == BinaryOp::ShiftLeft {
                Ok(ScalarValue::U32(a << s))
            } else {
                Ok(ScalarValue::U32(a >> s))
            }
        }
        ScalarValue::I64(a) => {
            if shift >= 64 {
                return Ok(ScalarValue::I64(if op == BinaryOp::ShiftRight && a < 0 {
                    -1
                } else {
                    0
                }));
            }
            let s = shift as u32;
            if op == BinaryOp::ShiftLeft {
                Ok(ScalarValue::I64(a << s))
            } else {
                Ok(ScalarValue::I64(a >> s))
            }
        }
        ScalarValue::U64(a) => {
            if shift >= 64 {
                return Ok(ScalarValue::U64(0));
            }
            let s = shift as u32;
            if op == BinaryOp::ShiftLeft {
                Ok(ScalarValue::U64(a << s))
            } else {
                Ok(ScalarValue::U64(a >> s))
            }
        }
        other => Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            quoted_name(
                "shift operator requires an integer left operand, found `",
                other.type_name(),
                "`",
            ),
            span,
        )),
    }
}

// ===========================================================================
// Expression evaluation
// ===========================================================================

/// Evaluate one parsed WGSL expression against `env`.
///
/// See the module documentation for the supported expression subset, the
/// conversion and operator rules and the error taxonomy. `env` is only read;
/// identifiers are looked up in it and scalar/vector aliases in it are used as
/// constructor names.
pub fn evaluate_expr(expr: &Expr, env: &ConstEnv) -> Result<ConstValue, ConstEvalError> {
    eval_expr(expr, env)
}

fn eval_expr(expr: &Expr, env: &ConstEnv) -> Result<ConstValue, ConstEvalError> {
    match &expr.kind {
        ExprKind::Literal(literal) => eval_literal(literal, expr.span),
        ExprKind::Ident {
            name,
            name_span,
            template_args,
            ..
        } => {
            if template_args.len() > 0 {
                return Err(eval_error_owned(
                    ConstEvalErrorKind::Unsupported,
                    quoted_name(
                        "type expression `",
                        name,
                        "` is not a constant value (it is only valid as a call target)",
                    ),
                    expr.span,
                ));
            }
            match env.get(name) {
                Some(value) => Ok(value.clone()),
                None => Err(eval_error_owned(
                    ConstEvalErrorKind::UnknownIdentifier,
                    quoted_name("unknown constant `", name, "`"),
                    *name_span,
                )),
            }
        }
        ExprKind::Unary { op, operand } => {
            let value = eval_expr(operand, env)?;
            eval_unary(*op, &value, expr.span)
        }
        ExprKind::Binary { op, left, right } => eval_binary(*op, left, right, env, expr.span),
        ExprKind::Call { callee, args } => eval_call(callee, args, expr.span, env),
        ExprKind::Index { base, index } => {
            let base_value = eval_expr(base, env)?;
            let index_value = eval_expr(index, env)?;
            eval_index(&base_value, &index_value, expr.span)
        }
        ExprKind::Member {
            base,
            field,
            field_span,
        } => {
            let base_value = eval_expr(base, env)?;
            eval_member(&base_value, field, *field_span)
        }
        ExprKind::Paren { inner } => eval_expr(inner, env),
    }
}

fn eval_literal(literal: &Literal, span: Span) -> Result<ConstValue, ConstEvalError> {
    match literal {
        Literal::Bool(value) => Ok(ConstValue::bool(*value)),
        Literal::Number(number) => Ok(ConstValue::from_number(*number)),
        Literal::String(_) => Err(eval_error(
            ConstEvalErrorKind::Unsupported,
            "string literals are not constant numeric values",
            span,
        )),
    }
}

fn negate_scalar(value: ScalarValue, span: Span) -> Result<ScalarValue, ConstEvalError> {
    match value {
        ScalarValue::AbstractInt(inner) => match inner.checked_neg() {
            Some(result) => Ok(ScalarValue::AbstractInt(result)),
            None => Err(overflow_error(span)),
        },
        ScalarValue::I32(inner) => match inner.checked_neg() {
            Some(result) => Ok(ScalarValue::I32(result)),
            None => Err(overflow_error(span)),
        },
        ScalarValue::I64(inner) => match inner.checked_neg() {
            Some(result) => Ok(ScalarValue::I64(result)),
            None => Err(overflow_error(span)),
        },
        ScalarValue::AbstractFloat(inner) => Ok(ScalarValue::AbstractFloat(-inner)),
        ScalarValue::F16(inner) => Ok(ScalarValue::F16(F16::from_bits(inner.to_bits() ^ 0x8000))),
        ScalarValue::F32(inner) => Ok(ScalarValue::F32(-inner)),
        ScalarValue::F64(inner) => Ok(ScalarValue::F64(-inner)),
        other => {
            let mut message = String::new();
            message.push_str("unary `-` is not defined for `");
            message.push_str(other.type_name());
            message.push('`');
            Err(eval_error_owned(
                ConstEvalErrorKind::TypeMismatch,
                message,
                span,
            ))
        }
    }
}

fn negate_value(value: &ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
    match value {
        ConstValue::Scalar(inner) => Ok(ConstValue::Scalar(negate_scalar(*inner, span)?)),
        ConstValue::Vector(values) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < values.len() {
                out.push(negate_scalar(values[i], span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
    }
}

fn bool_not_value(value: &ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
    match value {
        ConstValue::Scalar(ScalarValue::Bool(inner)) => Ok(ConstValue::bool(!*inner)),
        ConstValue::Vector(values) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < values.len() {
                match values[i] {
                    ScalarValue::Bool(inner) => out.push(ScalarValue::Bool(!inner)),
                    other => {
                        let mut message = String::new();
                        message.push_str("unary `!` requires `bool`, found `");
                        message.push_str(other.type_name());
                        message.push('`');
                        return Err(eval_error_owned(
                            ConstEvalErrorKind::TypeMismatch,
                            message,
                            span,
                        ));
                    }
                }
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        ConstValue::Scalar(other) => {
            let mut message = String::new();
            message.push_str("unary `!` requires `bool`, found `");
            message.push_str(other.type_name());
            message.push('`');
            Err(eval_error_owned(
                ConstEvalErrorKind::TypeMismatch,
                message,
                span,
            ))
        }
    }
}

fn bitnot_scalar(value: ScalarValue, span: Span) -> Result<ScalarValue, ConstEvalError> {
    match value {
        ScalarValue::AbstractInt(inner) => Ok(ScalarValue::AbstractInt(!inner)),
        ScalarValue::I32(inner) => Ok(ScalarValue::I32(!inner)),
        ScalarValue::U32(inner) => Ok(ScalarValue::U32(!inner)),
        ScalarValue::I64(inner) => Ok(ScalarValue::I64(!inner)),
        ScalarValue::U64(inner) => Ok(ScalarValue::U64(!inner)),
        other => {
            let mut message = String::new();
            message.push_str("unary `~` requires an integer, found `");
            message.push_str(other.type_name());
            message.push('`');
            Err(eval_error_owned(
                ConstEvalErrorKind::TypeMismatch,
                message,
                span,
            ))
        }
    }
}

fn bitnot_value(value: &ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
    match value {
        ConstValue::Scalar(inner) => Ok(ConstValue::Scalar(bitnot_scalar(*inner, span)?)),
        ConstValue::Vector(values) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < values.len() {
                out.push(bitnot_scalar(values[i], span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
    }
}

fn eval_unary(op: UnaryOp, value: &ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
    match op {
        UnaryOp::Negate => negate_value(value, span),
        UnaryOp::Not => bool_not_value(value, span),
        UnaryOp::BitNot => bitnot_value(value, span),
        UnaryOp::Deref => Err(eval_error(
            ConstEvalErrorKind::NonConstExpression,
            "pointer dereference is not a constant expression",
            span,
        )),
        UnaryOp::AddrOf => Err(eval_error(
            ConstEvalErrorKind::NonConstExpression,
            "address-of is not a constant expression",
            span,
        )),
    }
}

fn eval_binary(
    op: BinaryOp,
    left: &Expr,
    right: &Expr,
    env: &ConstEnv,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    if op == BinaryOp::And || op == BinaryOp::Or {
        let left_value = eval_expr(left, env)?;
        let left_bool = match left_value {
            ConstValue::Scalar(ScalarValue::Bool(inner)) => inner,
            other => {
                let mut message = String::new();
                message.push_str("logical operator requires scalar `bool` operands, found `");
                message.push_str(&other.type_name());
                message.push('`');
                return Err(eval_error_owned(
                    ConstEvalErrorKind::TypeMismatch,
                    message,
                    left.span,
                ));
            }
        };
        if (op == BinaryOp::And && !left_bool) || (op == BinaryOp::Or && left_bool) {
            return Ok(ConstValue::bool(left_bool));
        }
        let right_value = eval_expr(right, env)?;
        match right_value {
            ConstValue::Scalar(ScalarValue::Bool(inner)) => Ok(ConstValue::bool(inner)),
            other => {
                let mut message = String::new();
                message.push_str("logical operator requires scalar `bool` operands, found `");
                message.push_str(&other.type_name());
                message.push('`');
                Err(eval_error_owned(
                    ConstEvalErrorKind::TypeMismatch,
                    message,
                    right.span,
                ))
            }
        }
    } else {
        let left_value = eval_expr(left, env)?;
        let right_value = eval_expr(right, env)?;
        eval_binary_values(
            op,
            &left_value,
            &right_value,
            left.span,
            right.span,
            span,
        )
    }
}

fn eval_binary_values(
    op: BinaryOp,
    left: &ConstValue,
    right: &ConstValue,
    left_span: Span,
    right_span: Span,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    match op {
        BinaryOp::Add
        | BinaryOp::Subtract
        | BinaryOp::Multiply
        | BinaryOp::Divide
        | BinaryOp::Remainder => {
            // `+ - * / %` accept a numeric scalar on either side of a vector
            // and broadcast it component-wise (WGSL's mixed scalar/vector
            // arithmetic rules). The helper returns two same-shaped values.
            let (left_value, right_value, _target) =
                unify_arithmetic_values(left, right, left_span, right_span, span)?;
            match (&left_value, &right_value) {
                (ConstValue::Scalar(a), ConstValue::Scalar(b)) => {
                    Ok(ConstValue::Scalar(arithmetic_scalar(op, *a, *b, span)?))
                }
                (ConstValue::Vector(a), ConstValue::Vector(b)) => {
                    let mut out: Vec<ScalarValue> = Vec::new();
                    let mut i = 0;
                    while i < a.len() {
                        out.push(arithmetic_scalar(op, a[i], b[i], span)?);
                        i += 1;
                    }
                    Ok(ConstValue::Vector(out))
                }
                _ => Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "arithmetic operator requires operands of the same shape",
                    span,
                )),
            }
        }
        BinaryOp::LessThan
        | BinaryOp::GreaterThan
        | BinaryOp::LessThanEqual
        | BinaryOp::GreaterThanEqual
        | BinaryOp::Equal
        | BinaryOp::NotEqual => {
            let (left_value, right_value, target) =
                unify_values(left, right, left_span, right_span, span)?;
            match (&left_value, &right_value) {
                (ConstValue::Scalar(a), ConstValue::Scalar(b)) => {
                    let result = compare_scalars(op, *a, *b, target, span)?;
                    Ok(ConstValue::bool(result))
                }
                (ConstValue::Vector(a), ConstValue::Vector(b)) => {
                    let mut out: Vec<ScalarValue> = Vec::new();
                    let mut i = 0;
                    while i < a.len() {
                        let result = compare_scalars(op, a[i], b[i], target, span)?;
                        out.push(ScalarValue::Bool(result));
                        i += 1;
                    }
                    Ok(ConstValue::Vector(out))
                }
                _ => Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "comparison requires operands of the same shape",
                    span,
                )),
            }
        }
        BinaryOp::ShiftLeft | BinaryOp::ShiftRight => {
            eval_shift_values(op, left, right, span)
        }
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
            let (left_value, right_value, target) =
                unify_values(left, right, left_span, right_span, span)?;
            match (&left_value, &right_value) {
                (ConstValue::Scalar(a), ConstValue::Scalar(b)) => Ok(ConstValue::Scalar(
                    bitwise_scalar(op, *a, *b, target, span)?,
                )),
                (ConstValue::Vector(a), ConstValue::Vector(b)) => {
                    let mut out: Vec<ScalarValue> = Vec::new();
                    let mut i = 0;
                    while i < a.len() {
                        out.push(bitwise_scalar(op, a[i], b[i], target, span)?);
                        i += 1;
                    }
                    Ok(ConstValue::Vector(out))
                }
                _ => Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "bitwise operator requires operands of the same shape",
                    span,
                )),
            }
        }
        BinaryOp::And | BinaryOp::Or => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "logical operators are handled separately",
            span,
        )),
    }
}

fn eval_shift_values(
    op: BinaryOp,
    left: &ConstValue,
    right: &ConstValue,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    match (left, right) {
        (ConstValue::Scalar(a), ConstValue::Scalar(b)) => {
            Ok(ConstValue::Scalar(shift_scalar(op, *a, *b, span)?))
        }
        (ConstValue::Vector(a), ConstValue::Vector(b)) => {
            if a.len() != b.len() {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "shift requires operands of the same shape",
                    span,
                ));
            }
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < a.len() {
                out.push(shift_scalar(op, a[i], b[i], span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        _ => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "shift requires operands of the same shape",
            span,
        )),
    }
}

/// Extract a vector index as a signed `i64`. Only integer scalars are valid.
fn index_as_i64(value: &ConstValue, span: Span) -> Result<i64, ConstEvalError> {
    match value {
        ConstValue::Scalar(inner) => match inner {
            ScalarValue::AbstractInt(v) => Ok(*v),
            ScalarValue::I32(v) => Ok(*v as i64),
            ScalarValue::I64(v) => Ok(*v),
            ScalarValue::U32(v) => Ok(*v as i64),
            ScalarValue::U64(v) => {
                if *v > 9223372036854775807u64 {
                    Ok(i64::MAX)
                } else {
                    Ok(*v as i64)
                }
            }
            other => {
                let mut message = String::new();
                message.push_str("vector index must be an integer scalar, found `");
                message.push_str(other.type_name());
                message.push('`');
                Err(eval_error_owned(
                    ConstEvalErrorKind::TypeMismatch,
                    message,
                    span,
                ))
            }
        },
        ConstValue::Vector(_) => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "vector index must be an integer scalar, found a vector",
            span,
        )),
    }
}

fn eval_index(base: &ConstValue, index: &ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
    match base {
        ConstValue::Vector(values) => {
            let raw = index_as_i64(index, span)?;
            if raw < 0 || raw as u64 >= values.len() as u64 {
                let mut message = String::new();
                message.push_str("vector index is out of bounds (vector has ");
                push_u8(&mut message, values.len() as u8);
                message.push_str(" components)");
                return Err(eval_error_owned(
                    ConstEvalErrorKind::InvalidIndex,
                    message,
                    span,
                ));
            }
            Ok(ConstValue::Scalar(values[raw as usize]))
        }
        ConstValue::Scalar(_) => Err(eval_error(
            ConstEvalErrorKind::Unsupported,
            "only vector indexing is supported in constant evaluation",
            span,
        )),
    }
}

/// Map one swizzle character to a component index for the vector length
/// `length`; `None` when the character is not in the vector's `xyzw` or
/// `rgba` alphabet or is out of range.
fn swizzle_component(character: u8, length: usize) -> Option<usize> {
    let index = match character {
        b'x' | b'r' => 0,
        b'y' | b'g' => 1,
        b'z' | b'b' => 2,
        b'w' | b'a' => 3,
        _ => return None,
    };
    if index < length {
        Some(index)
    } else {
        None
    }
}

fn eval_member(
    base: &ConstValue,
    field: &str,
    field_span: Span,
) -> Result<ConstValue, ConstEvalError> {
    match base {
        ConstValue::Vector(values) => {
            let bytes = field.as_bytes();
            if bytes.len() == 0 || bytes.len() > 4 {
                return Err(eval_error_owned(
                    ConstEvalErrorKind::UnknownMember,
                    quoted_name("invalid vector swizzle `", field, "`"),
                    field_span,
                ));
            }
            let first = bytes[0];
            let xyzw = first == b'x' || first == b'y' || first == b'z' || first == b'w';
            let rgba = first == b'r' || first == b'g' || first == b'b' || first == b'a';
            if !xyzw && !rgba {
                return Err(eval_error_owned(
                    ConstEvalErrorKind::UnknownMember,
                    quoted_name("invalid vector swizzle `", field, "`"),
                    field_span,
                ));
            }
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < bytes.len() {
                let character = bytes[i];
                let in_alphabet = if xyzw {
                    character == b'x' || character == b'y' || character == b'z' || character == b'w'
                } else {
                    character == b'r' || character == b'g' || character == b'b' || character == b'a'
                };
                if !in_alphabet {
                    return Err(eval_error_owned(
                        ConstEvalErrorKind::UnknownMember,
                        quoted_name(
                            "invalid vector swizzle `",
                            field,
                            "` (components of one swizzle must use one alphabet)",
                        ),
                        field_span,
                    ));
                }
                match swizzle_component(character, values.len()) {
                    Some(component) => out.push(values[component]),
                    None => {
                        return Err(eval_error_owned(
                            ConstEvalErrorKind::UnknownMember,
                            quoted_name(
                                "vector swizzle `",
                                field,
                                "` selects a component outside the vector",
                            ),
                            field_span,
                        ))
                    }
                }
                i += 1;
            }
            if out.len() == 1 {
                Ok(ConstValue::Scalar(out[0]))
            } else {
                Ok(ConstValue::Vector(out))
            }
        }
        ConstValue::Scalar(_) => Err(eval_error(
            ConstEvalErrorKind::Unsupported,
            "member access is only supported as a vector swizzle in constant evaluation",
            field_span,
        )),
    }
}

// ===========================================================================
// Types, constructors and bitcast
// ===========================================================================

/// Resolve a scalar type specifier: a predeclared scalar, or a scalar alias
/// from `env`.
fn scalar_from_type(ty: &Type, env: &ConstEnv) -> Result<ConstScalar, ConstEvalError> {
    match &ty.kind {
        TypeKind::Scalar(scalar) => Ok(ConstScalar::from_scalar(*scalar)),
        TypeKind::Named { name, name_span } => match env.get_alias(name) {
            Some(ConstType::Scalar(element)) => Ok(element),
            Some(other) => {
                let mut message = String::new();
                message.push_str("expected a scalar type, found `");
                message.push_str(&other.name());
                message.push('`');
                Err(eval_error_owned(
                    ConstEvalErrorKind::TypeMismatch,
                    message,
                    ty.span,
                ))
            }
            None => Err(eval_error_owned(
                ConstEvalErrorKind::UnknownType,
                quoted_name("unknown scalar type `", name, "`"),
                *name_span,
            )),
        },
        _ => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "expected a scalar type specifier",
            ty.span,
        )),
    }
}

/// Resolve a parsed [`Type`] to a scalar/vector [`ConstType`] using `env`'s
/// alias table.
///
/// Predeclared scalars, `vec2/3/4<T>` and scalar/vector aliases are supported.
/// Array, matrix, atomic, pointer and struct types (and generic textures,
/// ...) are `Unsupported` because they are not constant *values* in this
/// evaluator; an unknown named type is `UnknownType`.
pub fn eval_const_type(ty: &Type, env: &ConstEnv) -> Result<ConstType, ConstEvalError> {
    match &ty.kind {
        TypeKind::Scalar(scalar) => Ok(ConstType::Scalar(ConstScalar::from_scalar(*scalar))),
        TypeKind::Vector { size, element } => {
            if *size < 2 || *size > 4 {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "vector type must have 2, 3 or 4 components",
                    ty.span,
                ));
            }
            let element_scalar = scalar_from_type(element, env)?;
            Ok(ConstType::Vector {
                size: *size,
                element: element_scalar,
            })
        }
        TypeKind::Named { name, name_span } => match env.get_alias(name) {
            Some(resolved) => Ok(resolved),
            None => Err(eval_error_owned(
                ConstEvalErrorKind::UnknownType,
                quoted_name("unknown type `", name, "` in constant expression"),
                *name_span,
            )),
        },
        _ => Err(eval_error(
            ConstEvalErrorKind::Unsupported,
            "only scalar and vector types are supported in constant expressions",
            ty.span,
        )),
    }
}

fn zero_scalar(target: ConstScalar) -> ScalarValue {
    match target {
        ConstScalar::AbstractInt => ScalarValue::AbstractInt(0),
        ConstScalar::AbstractFloat => ScalarValue::AbstractFloat(0.0),
        ConstScalar::Bool => ScalarValue::Bool(false),
        ConstScalar::I32 => ScalarValue::I32(0),
        ConstScalar::U32 => ScalarValue::U32(0),
        ConstScalar::I64 => ScalarValue::I64(0),
        ConstScalar::U64 => ScalarValue::U64(0),
        ConstScalar::F16 => ScalarValue::F16(F16(0)),
        ConstScalar::F32 => ScalarValue::F32(0.0),
        ConstScalar::F64 => ScalarValue::F64(0.0),
    }
}

fn zero_value(target: ConstType) -> ConstValue {
    match target {
        ConstType::Scalar(element) => ConstValue::Scalar(zero_scalar(element)),
        ConstType::Vector { size, element } => {
            let mut values: Vec<ScalarValue> = Vec::new();
            let mut i: u8 = 0;
            while i < size {
                values.push(zero_scalar(element));
                i += 1;
            }
            ConstValue::Vector(values)
        }
    }
}

fn vector_component_count_error(size: u8, found: usize, span: Span) -> ConstEvalError {
    let mut message = String::new();
    message.push_str("vector constructor requires ");
    push_u8(&mut message, size);
    message.push_str(" components, found ");
    if found > 255 {
        message.push_str("more than 255");
    } else {
        push_u8(&mut message, found as u8);
    }
    eval_error_owned(ConstEvalErrorKind::TypeMismatch, message, span)
}

fn eval_call(
    callee: &Expr,
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    match &callee.kind {
        ExprKind::Ident {
            name,
            template_args,
            ..
        } => eval_named_call(name, template_args, args, span, env),
        ExprKind::Paren { inner } => eval_call(inner, args, span, env),
        _ => Err(eval_error(
            ConstEvalErrorKind::NonConstExpression,
            "only named constructors and builtins can be called in a constant expression",
            span,
        )),
    }
}

fn eval_named_call(
    name: &str,
    template_args: &[TemplateArg],
    args: &[Expr],
    call_span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    match name {
        "vec2" => return eval_vector_constructor(2, template_args, args, call_span, env),
        "vec3" => return eval_vector_constructor(3, template_args, args, call_span, env),
        "vec4" => return eval_vector_constructor(4, template_args, args, call_span, env),
        "bool" => {
            return eval_named_scalar_constructor(
                ConstScalar::Bool,
                template_args,
                args,
                call_span,
                env,
            )
        }
        "i32" => {
            return eval_named_scalar_constructor(
                ConstScalar::I32,
                template_args,
                args,
                call_span,
                env,
            )
        }
        "u32" => {
            return eval_named_scalar_constructor(
                ConstScalar::U32,
                template_args,
                args,
                call_span,
                env,
            )
        }
        "i64" => {
            return eval_named_scalar_constructor(
                ConstScalar::I64,
                template_args,
                args,
                call_span,
                env,
            )
        }
        "u64" => {
            return eval_named_scalar_constructor(
                ConstScalar::U64,
                template_args,
                args,
                call_span,
                env,
            )
        }
        "f16" => {
            return eval_named_scalar_constructor(
                ConstScalar::F16,
                template_args,
                args,
                call_span,
                env,
            )
        }
        "f32" => {
            return eval_named_scalar_constructor(
                ConstScalar::F32,
                template_args,
                args,
                call_span,
                env,
            )
        }
        "f64" => {
            return eval_named_scalar_constructor(
                ConstScalar::F64,
                template_args,
                args,
                call_span,
                env,
            )
        }
        "bitcast" => return eval_bitcast(template_args, args, call_span, env),
        "array" => {
            return Err(eval_error(
                ConstEvalErrorKind::Unsupported,
                "array constructors are not supported in constant evaluation",
                call_span,
            ))
        }
        _ => {}
    }
    // User aliases take precedence over the shape-based generic fallbacks below
    // (an alias is allowed to start with "mat", for example).
    if let Some(alias) = env.get_alias(name) {
        if template_args.len() > 0 {
            return Err(eval_error(
                ConstEvalErrorKind::Unsupported,
                "type alias constructors do not accept template arguments",
                call_span,
            ));
        }
        return match alias {
            ConstType::Scalar(element) => eval_scalar_constructor(element, args, call_span, env),
            ConstType::Vector { size, element } => {
                eval_vector_constructor_explicit(size, element, args, call_span, env)
            }
        };
    }
    let bytes = name.as_bytes();
    if bytes.len() >= 3 && bytes[0] == b'm' && bytes[1] == b'a' && bytes[2] == b't' {
        return Err(eval_error(
            ConstEvalErrorKind::Unsupported,
            "matrix constructors are not supported in constant evaluation",
            call_span,
        ));
    }
    if template_args.len() > 0 {
        return Err(eval_error_owned(
            ConstEvalErrorKind::Unsupported,
            quoted_name(
                "unsupported generic call `",
                name,
                "` in constant expression",
            ),
            call_span,
        ));
    }
    eval_builtin_call(name, args, call_span, env)
}

fn eval_named_scalar_constructor(
    target: ConstScalar,
    template_args: &[TemplateArg],
    args: &[Expr],
    call_span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    if template_args.len() > 0 {
        return Err(eval_error(
            ConstEvalErrorKind::Unsupported,
            "scalar constructors do not take template arguments",
            call_span,
        ));
    }
    eval_scalar_constructor(target, args, call_span, env)
}

fn eval_scalar_constructor(
    target: ConstScalar,
    args: &[Expr],
    call_span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    if args.len() == 0 {
        return Ok(ConstValue::Scalar(zero_scalar(target)));
    }
    if args.len() > 1 {
        let mut message = String::new();
        message.push_str("scalar constructor expects 0 or 1 arguments, found ");
        push_u8(&mut message, args.len() as u8);
        return Err(eval_error_owned(
            ConstEvalErrorKind::ArityMismatch,
            message,
            call_span,
        ));
    }
    let value = eval_expr(&args[0], env)?;
    match value {
        ConstValue::Scalar(inner) => {
            Ok(ConstValue::Scalar(convert_scalar(inner, target, args[0].span)?))
        }
        ConstValue::Vector(_) => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "scalar constructor requires a scalar argument, found a vector",
            args[0].span,
        )),
    }
}

fn eval_vector_constructor(
    size: u8,
    template_args: &[TemplateArg],
    args: &[Expr],
    call_span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    if template_args.len() == 0 {
        return eval_vector_constructor_inferred(size, args, call_span, env);
    }
    if template_args.len() > 1 {
        return Err(eval_error(
            ConstEvalErrorKind::ArityMismatch,
            "a vector type takes exactly one template argument",
            call_span,
        ));
    }
    let element = match &template_args[0] {
        TemplateArg::Type(ty) => scalar_from_type(ty, env)?,
        TemplateArg::Expr(_) => {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "a vector element type must be a type, not a value expression",
                call_span,
            ))
        }
    };
    eval_vector_constructor_explicit(size, element, args, call_span, env)
}

fn eval_vector_constructor_explicit(
    size: u8,
    element: ConstScalar,
    args: &[Expr],
    call_span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    if args.len() == 0 {
        return Ok(zero_value(ConstType::Vector { size, element }));
    }
    let mut values: Vec<ConstValue> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        values.push(eval_expr(&args[i], env)?);
        i += 1;
    }
    // A single scalar argument splats to every component.
    if values.len() == 1 {
        if let ConstValue::Scalar(inner) = values[0] {
            let converted = convert_scalar(inner, element, args[0].span)?;
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut k: u8 = 0;
            while k < size {
                out.push(converted);
                k += 1;
            }
            return Ok(ConstValue::Vector(out));
        }
    }
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut i = 0;
    while i < values.len() {
        match &values[i] {
            ConstValue::Scalar(inner) => {
                out.push(convert_scalar(*inner, element, args[i].span)?);
            }
            ConstValue::Vector(components) => {
                let mut j = 0;
                while j < components.len() {
                    out.push(convert_scalar(components[j], element, args[i].span)?);
                    j += 1;
                }
            }
        }
        i += 1;
    }
    if out.len() != size as usize {
        return Err(vector_component_count_error(size, out.len(), call_span));
    }
    Ok(ConstValue::Vector(out))
}

fn eval_vector_constructor_inferred(
    size: u8,
    args: &[Expr],
    call_span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    if args.len() == 0 {
        return Err(eval_error(
            ConstEvalErrorKind::ArityMismatch,
            "cannot infer the element type of a zero-argument vector constructor; write the element type explicitly",
            call_span,
        ));
    }
    let mut values: Vec<ConstValue> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        values.push(eval_expr(&args[i], env)?);
        i += 1;
    }
    // A single scalar argument splats with its own scalar type.
    if values.len() == 1 {
        if let ConstValue::Scalar(inner) = values[0] {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut k: u8 = 0;
            while k < size {
                out.push(inner);
                k += 1;
            }
            return Ok(ConstValue::Vector(out));
        }
    }
    let mut components: Vec<ScalarValue> = Vec::new();
    let mut component_spans: Vec<Span> = Vec::new();
    let mut i = 0;
    while i < values.len() {
        match &values[i] {
            ConstValue::Scalar(inner) => {
                components.push(*inner);
                component_spans.push(args[i].span);
            }
            ConstValue::Vector(parts) => {
                let mut j = 0;
                while j < parts.len() {
                    components.push(parts[j]);
                    component_spans.push(args[i].span);
                    j += 1;
                }
            }
        }
        i += 1;
    }
    if components.len() == 0 {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "malformed vector argument with no components",
            call_span,
        ));
    }
    let mut target = components[0].scalar();
    let mut k = 1;
    while k < components.len() {
        target = unify_scalar(target, components[k].scalar(), call_span)?;
        k += 1;
    }
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut k = 0;
    while k < components.len() {
        out.push(coerce_scalar(components[k], target, component_spans[k])?);
        k += 1;
    }
    if out.len() != size as usize {
        return Err(vector_component_count_error(size, out.len(), call_span));
    }
    Ok(ConstValue::Vector(out))
}

fn is_concrete_numeric(scalar: ConstScalar) -> bool {
    !scalar.is_abstract() && scalar.is_numeric()
}

fn eval_bitcast(
    template_args: &[TemplateArg],
    args: &[Expr],
    call_span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    if template_args.len() != 1 {
        return Err(eval_error(
            ConstEvalErrorKind::ArityMismatch,
            "`bitcast` expects exactly one template type argument",
            call_span,
        ));
    }
    let target = match &template_args[0] {
        TemplateArg::Type(ty) => eval_const_type(ty, env)?,
        TemplateArg::Expr(_) => {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "`bitcast` template argument must be a type",
                call_span,
            ))
        }
    };
    if args.len() != 1 {
        return Err(eval_error(
            ConstEvalErrorKind::ArityMismatch,
            "`bitcast` expects exactly one argument",
            call_span,
        ));
    }
    let value = eval_expr(&args[0], env)?;
    let source = value.ty();
    if !is_concrete_numeric(source.element_type()) || !is_concrete_numeric(target.element_type()) {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`bitcast` requires concrete numeric types (abstract literal values must be given a concrete type first)",
            args[0].span,
        ));
    }
    if source.is_vector() != target.is_vector()
        || source.component_count() != target.component_count()
    {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`bitcast` requires the source and target to have the same shape (both scalars, or vectors of the same size)",
            call_span,
        ));
    }
    let source_bits = source.element_type().bit_width();
    let target_bits = target.element_type().bit_width();
    match (source_bits, target_bits) {
        (Some(left), Some(right)) => {
            if left != right {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "`bitcast` requires equal component bit widths",
                    call_span,
                ));
            }
        }
        _ => {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "`bitcast` requires numeric types with a bit width",
                call_span,
            ))
        }
    }
    match (&value, target) {
        (ConstValue::Scalar(inner), ConstType::Scalar(element)) => {
            Ok(ConstValue::Scalar(bitcast_scalar(*inner, element, call_span)?))
        }
        (ConstValue::Vector(components), ConstType::Vector { element, .. }) => {
            if uniform_vector_scalar(components) != Some(source.element_type()) {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "malformed vector constant: components must have a uniform scalar type",
                    args[0].span,
                ));
            }
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < components.len() {
                out.push(bitcast_scalar(components[i], element, call_span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        _ => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`bitcast` requires the source and target to have the same shape",
            call_span,
        )),
    }
}

fn bitcast_scalar(
    value: ScalarValue,
    target: ConstScalar,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    match (value, target) {
        (ScalarValue::I32(inner), ConstScalar::I32) => Ok(ScalarValue::I32(inner)),
        (ScalarValue::I32(inner), ConstScalar::U32) => Ok(ScalarValue::U32(inner as u32)),
        (ScalarValue::I32(inner), ConstScalar::F32) => {
            Ok(ScalarValue::F32(f32::from_bits(inner as u32)))
        }
        (ScalarValue::U32(inner), ConstScalar::I32) => Ok(ScalarValue::I32(inner as i32)),
        (ScalarValue::U32(inner), ConstScalar::U32) => Ok(ScalarValue::U32(inner)),
        (ScalarValue::U32(inner), ConstScalar::F32) => {
            Ok(ScalarValue::F32(f32::from_bits(inner)))
        }
        (ScalarValue::F32(inner), ConstScalar::I32) => {
            Ok(ScalarValue::I32(inner.to_bits() as i32))
        }
        (ScalarValue::F32(inner), ConstScalar::U32) => Ok(ScalarValue::U32(inner.to_bits())),
        (ScalarValue::F32(inner), ConstScalar::F32) => Ok(ScalarValue::F32(inner)),
        (ScalarValue::I64(inner), ConstScalar::I64) => Ok(ScalarValue::I64(inner)),
        (ScalarValue::I64(inner), ConstScalar::U64) => Ok(ScalarValue::U64(inner as u64)),
        (ScalarValue::I64(inner), ConstScalar::F64) => {
            Ok(ScalarValue::F64(f64::from_bits(inner as u64)))
        }
        (ScalarValue::U64(inner), ConstScalar::I64) => Ok(ScalarValue::I64(inner as i64)),
        (ScalarValue::U64(inner), ConstScalar::U64) => Ok(ScalarValue::U64(inner)),
        (ScalarValue::U64(inner), ConstScalar::F64) => {
            Ok(ScalarValue::F64(f64::from_bits(inner)))
        }
        (ScalarValue::F64(inner), ConstScalar::I64) => {
            Ok(ScalarValue::I64(inner.to_bits() as i64))
        }
        (ScalarValue::F64(inner), ConstScalar::U64) => Ok(ScalarValue::U64(inner.to_bits())),
        (ScalarValue::F64(inner), ConstScalar::F64) => Ok(ScalarValue::F64(inner)),
        (ScalarValue::F16(inner), ConstScalar::F16) => Ok(ScalarValue::F16(inner)),
        (other, target) => {
            let mut message = String::new();
            message.push_str("cannot bitcast `");
            message.push_str(other.type_name());
            message.push_str("` to `");
            message.push_str(target.name());
            message.push('`');
            Err(eval_error_owned(
                ConstEvalErrorKind::TypeMismatch,
                message,
                span,
            ))
        }
    }
}

// ===========================================================================
// Builtins
// ===========================================================================

fn push_usize(out: &mut String, value: usize) {
    if value <= 255 {
        push_u8(out, value as u8);
    } else {
        out.push_str("many");
    }
}

fn arity_error(name: &str, expected: usize, found: usize, span: Span) -> ConstEvalError {
    let mut message = String::new();
    message.push('`');
    message.push_str(name);
    message.push_str("` expects ");
    push_usize(&mut message, expected);
    message.push_str(" argument");
    if expected != 1 {
        message.push('s');
    }
    message.push_str(", found ");
    push_usize(&mut message, found);
    eval_error_owned(ConstEvalErrorKind::ArityMismatch, message, span)
}

fn require_arity(
    name: &str,
    args: &[Expr],
    expected: usize,
    span: Span,
) -> Result<(), ConstEvalError> {
    if args.len() != expected {
        return Err(arity_error(name, expected, args.len(), span));
    }
    Ok(())
}

fn eval_args(args: &[Expr], env: &ConstEnv) -> Result<Vec<ConstValue>, ConstEvalError> {
    let mut values: Vec<ConstValue> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        values.push(eval_expr(&args[i], env)?);
        i += 1;
    }
    Ok(values)
}

fn collect_spans(args: &[Expr]) -> Vec<Span> {
    let mut spans: Vec<Span> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        spans.push(args[i].span);
        i += 1;
    }
    spans
}

fn value_element_scalar(value: &ConstValue, span: Span) -> Result<ConstScalar, ConstEvalError> {
    match value {
        ConstValue::Scalar(inner) => Ok(inner.scalar()),
        ConstValue::Vector(components) => match uniform_vector_scalar(components) {
            Some(element) => Ok(element),
            None => Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "malformed vector constant: components must have a uniform scalar type",
                span,
            )),
        },
    }
}

fn shape_type(value: &ConstValue, element: ConstScalar) -> ConstType {
    match value {
        ConstValue::Scalar(_) => ConstType::Scalar(element),
        ConstValue::Vector(components) => ConstType::Vector {
            size: components.len() as u8,
            element,
        },
    }
}

fn float_component(value: ScalarValue, span: Span) -> Result<f64, ConstEvalError> {
    match float_to_f64(value) {
        Some(inner) => Ok(inner),
        None => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "internal: expected a floating-point operand",
            span,
        )),
    }
}

fn require_float_target(
    name: &str,
    target: ConstScalar,
    span: Span,
) -> Result<ConstScalar, ConstEvalError> {
    if target.is_float() {
        return Ok(target);
    }
    if target == ConstScalar::AbstractInt {
        return Ok(ConstScalar::AbstractFloat);
    }
    let mut message = String::new();
    message.push('`');
    message.push_str(name);
    message.push_str("` requires floating-point arguments, found `");
    message.push_str(target.name());
    message.push('`');
    Err(eval_error_owned(
        ConstEvalErrorKind::TypeMismatch,
        message,
        span,
    ))
}

fn builtin_shape_error(name: &str, span: Span) -> ConstEvalError {
    let mut message = String::new();
    message.push('`');
    message.push_str(name);
    message.push_str("` requires arguments of the same shape (all scalars, or vectors of the same size)");
    eval_error_owned(ConstEvalErrorKind::TypeMismatch, message, span)
}

/// Unify a list of builtin arguments to a common numeric scalar type and shape,
/// coerce them to that type, and (when `force_float` is set) require the
/// result to be a floating-point type (`abstract-int` becomes
/// `abstract-float`; concrete integer arguments are rejected).
fn unify_numeric_arguments(
    name: &str,
    values: &[ConstValue],
    spans: &[Span],
    force_float: bool,
    span: Span,
) -> Result<(Vec<ConstValue>, ConstScalar, bool), ConstEvalError> {
    if values.len() == 0 {
        return Err(eval_error(
            ConstEvalErrorKind::ArityMismatch,
            "builtin requires at least one argument",
            span,
        ));
    }
    let mut is_vector = false;
    let mut vector_len: usize = 0;
    match &values[0] {
        ConstValue::Scalar(_) => {}
        ConstValue::Vector(components) => {
            is_vector = true;
            vector_len = components.len();
        }
    }
    if is_vector && (vector_len < 2 || vector_len > 4) {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "malformed vector constant: a vector has 2, 3 or 4 components",
            span,
        ));
    }
    let mut target = value_element_scalar(&values[0], spans[0])?;
    let mut i = 1;
    while i < values.len() {
        match &values[i] {
            ConstValue::Scalar(inner) => {
                if is_vector {
                    return Err(builtin_shape_error(name, span));
                }
                target = unify_scalar(target, inner.scalar(), span)?;
            }
            ConstValue::Vector(components) => {
                if !is_vector || components.len() != vector_len {
                    return Err(builtin_shape_error(name, span));
                }
                let element = value_element_scalar(&values[i], spans[i])?;
                target = unify_scalar(target, element, span)?;
            }
        }
        i += 1;
    }
    if !target.is_numeric() {
        let mut message = String::new();
        message.push('`');
        message.push_str(name);
        message.push_str("` requires numeric arguments, found `");
        message.push_str(target.name());
        message.push('`');
        return Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            message,
            span,
        ));
    }
    if force_float {
        target = require_float_target(name, target, span)?;
    }
    let target_type = if is_vector {
        ConstType::Vector {
            size: vector_len as u8,
            element: target,
        }
    } else {
        ConstType::Scalar(target)
    };
    let mut coerced: Vec<ConstValue> = Vec::new();
    let mut i = 0;
    while i < values.len() {
        coerced.push(coerce_value(values[i].clone(), target_type, spans[i])?);
        i += 1;
    }
    Ok((coerced, target, is_vector))
}

fn eval_builtin_call(
    name: &str,
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    match name {
        "select" => eval_builtin_select(args, span, env),
        "min" => eval_builtin_minmax("min", args, span, env, true),
        "max" => eval_builtin_minmax("max", args, span, env, false),
        "clamp" => eval_builtin_clamp(args, span, env),
        "abs" => eval_builtin_abs(args, span, env),
        "sign" => eval_builtin_sign(args, span, env),
        "floor" | "ceil" | "round" | "trunc" | "fract" | "saturate" | "sqrt" | "inverseSqrt"
        | "degrees" | "radians" => eval_builtin_float_unary(name, args, span, env),
        "mix" => eval_builtin_mix(args, span, env),
        "step" => eval_builtin_step(args, span, env),
        "smoothstep" => eval_builtin_smoothstep(args, span, env),
        "dot" => eval_builtin_dot(args, span, env),
        "length" => eval_builtin_length(args, span, env),
        "distance" => eval_builtin_distance(args, span, env),
        "normalize" => eval_builtin_normalize(args, span, env),
        "cross" => eval_builtin_cross(args, span, env),
        "all" => eval_builtin_all_any("all", args, span, env, true),
        "any" => eval_builtin_all_any("any", args, span, env, false),
        "countOneBits" => eval_builtin_bit_unary("countOneBits", args, span, env, true),
        "reverseBits" => eval_builtin_bit_unary("reverseBits", args, span, env, false),
        _ => {
            if is_known_unsupported_builtin(name) {
                Err(eval_error_owned(
                    ConstEvalErrorKind::Unsupported,
                    quoted_name(
                        "WGSL builtin `",
                        name,
                        "` is not supported in constant evaluation",
                    ),
                    span,
                ))
            } else {
                Err(eval_error_owned(
                    ConstEvalErrorKind::NonConstExpression,
                    quoted_name(
                        "call to `",
                        name,
                        "` is not a constant expression (not a constructor or supported builtin)",
                    ),
                    span,
                ))
            }
        }
    }
}

fn is_known_unsupported_builtin(name: &str) -> bool {
    match name {
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2" | "sinh" | "cosh" | "tanh"
        | "asinh" | "acosh" | "atanh" | "exp" | "exp2" | "log" | "log2" | "pow" | "fma"
        | "reflect" | "refract" | "countLeadingZeros" | "countTrailingZeros"
        | "firstLeadingBit" | "firstTrailingBit" | "extractBits" | "insertBits" | "ldexp"
        | "frexp" | "modf" | "arrayLength" | "transpose" | "determinant" | "pack4x8snorm"
        | "pack4x8unorm" | "pack2x16snorm" | "pack2x16unorm" | "pack2x16float"
        | "unpack4x8snorm" | "unpack4x8unorm" | "unpack2x16snorm" | "unpack2x16unorm"
        | "unpack2x16float" | "dpdx" | "dpdxCoarse" | "dpdxFine" | "dpdy" | "dpdyCoarse"
        | "dpdyFine" | "fwidth" | "fwidthCoarse" | "fwidthFine" | "workgroupBarrier"
        | "storageBarrier" | "textureBarrier" | "workgroupUniformLoad" | "atomicLoad"
        | "atomicStore" | "atomicAdd" | "atomicSub" | "atomicMax" | "atomicMin" | "atomicAnd"
        | "atomicOr" | "atomicXor" | "atomicExchange" | "atomicCompareExchangeWeak"
        | "textureDimensions" | "textureNumLayers" | "textureNumLevels"
        | "textureNumSamples" | "textureLoad" | "textureStore" | "textureSample"
        | "textureSampleBias" | "textureSampleLevel" | "textureSampleGrad"
        | "textureSampleCompare" | "textureSampleCompareLevel" | "textureGather"
        | "textureGatherCompare" | "textureSampleBaseClampToEdge" | "subgroupAdd"
        | "subgroupMul" | "subgroupMin" | "subgroupMax" | "subgroupAnd" | "subgroupOr"
        | "subgroupXor" | "subgroupAll" | "subgroupAny" | "subgroupBroadcast"
        | "subgroupBroadcastFirst" | "subgroupBallot" | "subgroupElect" | "subgroupShuffle"
        | "subgroupShuffleDown" | "subgroupShuffleUp" | "subgroupShuffleXor"
        | "subgroupBarrier" | "quadBroadcast" | "quadSwapDiagonal" | "quadSwapX"
        | "quadSwapY" => true,
        _ => false,
    }
}

fn eval_builtin_select(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("select", args, 3, span)?;
    let values = eval_args(args, env)?;
    let false_value = &values[0];
    let true_value = &values[1];
    let condition = &values[2];
    let (false_coerced, true_coerced, _target) = unify_values(
        false_value,
        true_value,
        args[0].span,
        args[1].span,
        span,
    )?;
    match (&false_coerced, &true_coerced) {
        (ConstValue::Scalar(fv), ConstValue::Scalar(tv)) => match condition {
            ConstValue::Scalar(ScalarValue::Bool(flag)) => {
                Ok(ConstValue::Scalar(if *flag { *tv } else { *fv }))
            }
            ConstValue::Scalar(other) => {
                let mut message = String::new();
                message.push_str("`select` condition must be `bool`, found `");
                message.push_str(other.type_name());
                message.push('`');
                Err(eval_error_owned(
                    ConstEvalErrorKind::TypeMismatch,
                    message,
                    args[2].span,
                ))
            }
            ConstValue::Vector(_) => Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "`select` with scalar operands requires a scalar `bool` condition",
                args[2].span,
            )),
        },
        (ConstValue::Vector(fv), ConstValue::Vector(tv)) => match condition {
            ConstValue::Scalar(ScalarValue::Bool(flag)) => {
                let mut out: Vec<ScalarValue> = Vec::new();
                let mut i = 0;
                while i < fv.len() {
                    out.push(if *flag { tv[i] } else { fv[i] });
                    i += 1;
                }
                Ok(ConstValue::Vector(out))
            }
            ConstValue::Vector(flags) => {
                if flags.len() != fv.len() {
                    return Err(eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "`select` condition vector must have the same size as the operand vectors",
                        args[2].span,
                    ));
                }
                let mut out: Vec<ScalarValue> = Vec::new();
                let mut i = 0;
                while i < fv.len() {
                    match flags[i] {
                        ScalarValue::Bool(flag) => {
                            out.push(if flag { tv[i] } else { fv[i] });
                        }
                        other => {
                            let mut message = String::new();
                            message.push_str("`select` condition must be `bool`, found `");
                            message.push_str(other.type_name());
                            message.push('`');
                            return Err(eval_error_owned(
                                ConstEvalErrorKind::TypeMismatch,
                                message,
                                args[2].span,
                            ));
                        }
                    }
                    i += 1;
                }
                Ok(ConstValue::Vector(out))
            }
            ConstValue::Scalar(other) => {
                let mut message = String::new();
                message.push_str("`select` condition must be `bool`, found `");
                message.push_str(other.type_name());
                message.push('`');
                Err(eval_error_owned(
                    ConstEvalErrorKind::TypeMismatch,
                    message,
                    args[2].span,
                ))
            }
        },
        _ => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`select` operands must have the same shape",
            span,
        )),
    }
}

/// `min`/`max` on two already-coerced numeric scalars of the same type.
/// NaN operands are ignored (the other operand is returned).
fn minmax_scalar(
    target: ConstScalar,
    left: ScalarValue,
    right: ScalarValue,
    is_min: bool,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    if scalar_is_nan(left) {
        if scalar_is_nan(right) {
            return Err(eval_error(
                ConstEvalErrorKind::NotRepresentable,
                "`min`/`max` of two NaN values produces a NaN result",
                span,
            ));
        }
        return Ok(right);
    }
    if scalar_is_nan(right) {
        return Ok(left);
    }
    let take_left = if is_min {
        compare_scalars(BinaryOp::LessThanEqual, left, right, target, span)?
    } else {
        compare_scalars(BinaryOp::GreaterThanEqual, left, right, target, span)?
    };
    Ok(if take_left { left } else { right })
}

fn eval_builtin_minmax(
    name: &str,
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
    is_min: bool,
) -> Result<ConstValue, ConstEvalError> {
    require_arity(name, args, 2, span)?;
    let values = eval_args(args, env)?;
    let spans = collect_spans(args);
    let (coerced, target, is_vector) = unify_numeric_arguments(name, &values, &spans, false, span)?;
    match (&coerced[0], &coerced[1]) {
        (ConstValue::Scalar(a), ConstValue::Scalar(b)) => Ok(ConstValue::Scalar(
            minmax_scalar(target, *a, *b, is_min, span)?,
        )),
        (ConstValue::Vector(a), ConstValue::Vector(b)) => {
            if !is_vector {
                return Err(builtin_shape_error(name, span));
            }
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < a.len() {
                out.push(minmax_scalar(target, a[i], b[i], is_min, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        _ => Err(builtin_shape_error(name, span)),
    }
}

fn eval_builtin_clamp(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("clamp", args, 3, span)?;
    let values = eval_args(args, env)?;
    let spans = collect_spans(args);
    let (coerced, target, _is_vector) =
        unify_numeric_arguments("clamp", &values, &spans, false, span)?;
    match (&coerced[0], &coerced[1], &coerced[2]) {
        (ConstValue::Scalar(e), ConstValue::Scalar(low), ConstValue::Scalar(high)) => {
            let lowered = minmax_scalar(target, *e, *low, false, span)?;
            let clamped = minmax_scalar(target, lowered, *high, true, span)?;
            Ok(ConstValue::Scalar(clamped))
        }
        (ConstValue::Vector(es), ConstValue::Vector(lows), ConstValue::Vector(highs)) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < es.len() {
                let lowered = minmax_scalar(target, es[i], lows[i], false, span)?;
                let clamped = minmax_scalar(target, lowered, highs[i], true, span)?;
                out.push(clamped);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        _ => Err(builtin_shape_error("clamp", span)),
    }
}

fn abs_int_scalar(value: ScalarValue, span: Span) -> Result<ScalarValue, ConstEvalError> {
    match value {
        ScalarValue::AbstractInt(inner) => {
            if inner < 0 {
                match inner.checked_neg() {
                    Some(result) => Ok(ScalarValue::AbstractInt(result)),
                    None => Err(overflow_error(span)),
                }
            } else {
                Ok(ScalarValue::AbstractInt(inner))
            }
        }
        ScalarValue::I32(inner) => {
            if inner < 0 {
                match inner.checked_neg() {
                    Some(result) => Ok(ScalarValue::I32(result)),
                    None => Err(overflow_error(span)),
                }
            } else {
                Ok(ScalarValue::I32(inner))
            }
        }
        ScalarValue::I64(inner) => {
            if inner < 0 {
                match inner.checked_neg() {
                    Some(result) => Ok(ScalarValue::I64(result)),
                    None => Err(overflow_error(span)),
                }
            } else {
                Ok(ScalarValue::I64(inner))
            }
        }
        other => Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            quoted_name("`abs` is not defined for `", other.type_name(), "`"),
            span,
        )),
    }
}

fn sign_int_scalar(value: ScalarValue, span: Span) -> Result<ScalarValue, ConstEvalError> {
    match value {
        ScalarValue::AbstractInt(inner) => {
            if inner < 0 {
                Ok(ScalarValue::AbstractInt(-1))
            } else if inner > 0 {
                Ok(ScalarValue::AbstractInt(1))
            } else {
                Ok(ScalarValue::AbstractInt(0))
            }
        }
        ScalarValue::I32(inner) => {
            if inner < 0 {
                Ok(ScalarValue::I32(-1))
            } else if inner > 0 {
                Ok(ScalarValue::I32(1))
            } else {
                Ok(ScalarValue::I32(0))
            }
        }
        ScalarValue::I64(inner) => {
            if inner < 0 {
                Ok(ScalarValue::I64(-1))
            } else if inner > 0 {
                Ok(ScalarValue::I64(1))
            } else {
                Ok(ScalarValue::I64(0))
            }
        }
        other => Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            quoted_name("`sign` is not defined for `", other.type_name(), "`"),
            span,
        )),
    }
}

fn eval_builtin_abs(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("abs", args, 1, span)?;
    let value = eval_expr(&args[0], env)?;
    let element = value_element_scalar(&value, args[0].span)?;
    if element.is_float() {
        return eval_float_unary_value("abs", value, args[0].span, span);
    }
    if !element.is_signed_integer() {
        let mut message = String::new();
        message.push_str("`abs` requires a signed integer or floating-point argument, found `");
        message.push_str(element.name());
        message.push('`');
        return Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            message,
            args[0].span,
        ));
    }
    match value {
        ConstValue::Scalar(inner) => Ok(ConstValue::Scalar(abs_int_scalar(inner, span)?)),
        ConstValue::Vector(components) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < components.len() {
                out.push(abs_int_scalar(components[i], span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
    }
}

fn eval_builtin_sign(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("sign", args, 1, span)?;
    let value = eval_expr(&args[0], env)?;
    let element = value_element_scalar(&value, args[0].span)?;
    if element.is_float() {
        return eval_float_unary_value("sign", value, args[0].span, span);
    }
    if !element.is_signed_integer() {
        let mut message = String::new();
        message.push_str("`sign` requires a signed integer or floating-point argument, found `");
        message.push_str(element.name());
        message.push('`');
        return Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            message,
            args[0].span,
        ));
    }
    match value {
        ConstValue::Scalar(inner) => Ok(ConstValue::Scalar(sign_int_scalar(inner, span)?)),
        ConstValue::Vector(components) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < components.len() {
                out.push(sign_int_scalar(components[i], span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
    }
}

fn eval_builtin_float_unary(
    name: &str,
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity(name, args, 1, span)?;
    let value = eval_expr(&args[0], env)?;
    eval_float_unary_value(name, value, args[0].span, span)
}

fn float_unary_raw(name: &str, value: f64, span: Span) -> Result<f64, ConstEvalError> {
    match name {
        "abs" => Ok(value.abs()),
        "sign" => {
            if value > 0.0 {
                Ok(1.0)
            } else if value < 0.0 {
                Ok(-1.0)
            } else {
                Ok(0.0)
            }
        }
        "floor" => Ok(value.floor()),
        "ceil" => Ok(value.ceil()),
        "round" => Ok(value.round_ties_even()),
        "trunc" => Ok(value.trunc()),
        "fract" => Ok(value - value.floor()),
        "saturate" => {
            if value < 0.0 {
                Ok(0.0)
            } else if value > 1.0 {
                Ok(1.0)
            } else {
                Ok(value)
            }
        }
        "sqrt" => {
            if value < 0.0 || value.is_nan() {
                return Err(eval_error(
                    ConstEvalErrorKind::NotRepresentable,
                    "square root of a negative number is not a finite constant",
                    span,
                ));
            }
            Ok(value.sqrt())
        }
        "inverseSqrt" => {
            if value < 0.0 || value.is_nan() {
                return Err(eval_error(
                    ConstEvalErrorKind::NotRepresentable,
                    "inverse square root of a negative number is not a finite constant",
                    span,
                ));
            }
            if value == 0.0 {
                return Err(eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "inverse square root of zero",
                    span,
                ));
            }
            Ok(1.0 / value.sqrt())
        }
        "degrees" => Ok(value.to_degrees()),
        "radians" => Ok(value.to_radians()),
        _ => Err(eval_error(
            ConstEvalErrorKind::Unsupported,
            "internal: unknown floating-point unary builtin",
            span,
        )),
    }
}

fn eval_float_unary_value(
    name: &str,
    value: ConstValue,
    value_span: Span,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    let element = value_element_scalar(&value, value_span)?;
    let target = require_float_target(name, element, value_span)?;
    let target_type = shape_type(&value, target);
    let coerced = coerce_value(value, target_type, value_span)?;
    match coerced {
        ConstValue::Scalar(inner) => {
            let raw = float_component(inner, span)?;
            let result = float_unary_raw(name, raw, span)?;
            Ok(ConstValue::Scalar(finish_float_arithmetic(
                target, result, span,
            )?))
        }
        ConstValue::Vector(components) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < components.len() {
                let raw = float_component(components[i], span)?;
                let result = float_unary_raw(name, raw, span)?;
                out.push(finish_float_arithmetic(target, result, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
    }
}

fn eval_builtin_mix(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("mix", args, 3, span)?;
    let values = eval_args(args, env)?;
    let x = &values[0];
    let y = &values[1];
    let a = &values[2];
    if x.is_vector() != y.is_vector()
        || (x.is_vector() && x.component_count() != y.component_count())
    {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`mix` requires its first two arguments to have the same shape",
            span,
        ));
    }
    if a.is_vector() && (!x.is_vector() || a.component_count() != x.component_count()) {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`mix` interpolation argument must be a scalar or match the operand vector size",
            args[2].span,
        ));
    }
    let mut target = value_element_scalar(x, args[0].span)?;
    target = unify_scalar(target, value_element_scalar(y, args[1].span)?, span)?;
    target = unify_scalar(target, value_element_scalar(a, args[2].span)?, span)?;
    if !target.is_numeric() {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`mix` requires numeric arguments",
            span,
        ));
    }
    target = require_float_target("mix", target, span)?;
    let x_type = shape_type(x, target);
    let a_type = if a.is_vector() {
        x_type
    } else {
        ConstType::Scalar(target)
    };
    let xv = coerce_value(x.clone(), x_type, args[0].span)?;
    let yv = coerce_value(y.clone(), x_type, args[1].span)?;
    let av = coerce_value(a.clone(), a_type, args[2].span)?;
    match (&xv, &yv, &av) {
        (ConstValue::Scalar(xs), ConstValue::Scalar(ys), ConstValue::Scalar(as_)) => {
            let xf = float_component(*xs, span)?;
            let yf = float_component(*ys, span)?;
            let af = float_component(*as_, span)?;
            let raw = xf * (1.0 - af) + yf * af;
            Ok(ConstValue::Scalar(finish_float_arithmetic(
                target, raw, span,
            )?))
        }
        (ConstValue::Vector(xs), ConstValue::Vector(ys), ConstValue::Scalar(as_)) => {
            let af = float_component(*as_, span)?;
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < xs.len() {
                let xf = float_component(xs[i], span)?;
                let yf = float_component(ys[i], span)?;
                let raw = xf * (1.0 - af) + yf * af;
                out.push(finish_float_arithmetic(target, raw, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        (ConstValue::Vector(xs), ConstValue::Vector(ys), ConstValue::Vector(as_)) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < xs.len() {
                let xf = float_component(xs[i], span)?;
                let yf = float_component(ys[i], span)?;
                let af = float_component(as_[i], span)?;
                let raw = xf * (1.0 - af) + yf * af;
                out.push(finish_float_arithmetic(target, raw, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        _ => Err(builtin_shape_error("mix", span)),
    }
}

fn eval_builtin_step(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("step", args, 2, span)?;
    let values = eval_args(args, env)?;
    let edge = &values[0];
    let x = &values[1];
    if edge.is_vector() && (!x.is_vector() || edge.component_count() != x.component_count()) {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`step` edge must be a scalar or match the result vector size",
            args[0].span,
        ));
    }
    let mut target = unify_scalar(
        value_element_scalar(edge, args[0].span)?,
        value_element_scalar(x, args[1].span)?,
        span,
    )?;
    target = require_float_target("step", target, span)?;
    let x_type = shape_type(x, target);
    let edge_type = if edge.is_vector() {
        x_type
    } else {
        ConstType::Scalar(target)
    };
    let ev = coerce_value(edge.clone(), edge_type, args[0].span)?;
    let xv = coerce_value(x.clone(), x_type, args[1].span)?;
    match (&ev, &xv) {
        (ConstValue::Scalar(es), ConstValue::Scalar(xs)) => {
            let ef = float_component(*es, span)?;
            let xf = float_component(*xs, span)?;
            let raw = if xf < ef { 0.0 } else { 1.0 };
            Ok(ConstValue::Scalar(finish_float_arithmetic(
                target, raw, span,
            )?))
        }
        (ConstValue::Scalar(es), ConstValue::Vector(xs)) => {
            let ef = float_component(*es, span)?;
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < xs.len() {
                let xf = float_component(xs[i], span)?;
                let raw = if xf < ef { 0.0 } else { 1.0 };
                out.push(finish_float_arithmetic(target, raw, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        (ConstValue::Vector(es), ConstValue::Vector(xs)) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < xs.len() {
                let ef = float_component(es[i], span)?;
                let xf = float_component(xs[i], span)?;
                let raw = if xf < ef { 0.0 } else { 1.0 };
                out.push(finish_float_arithmetic(target, raw, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        _ => Err(builtin_shape_error("step", span)),
    }
}

fn smoothstep_raw(low: f64, high: f64, x: f64, span: Span) -> Result<f64, ConstEvalError> {
    let denominator = high - low;
    if denominator == 0.0 {
        return Err(eval_error(
            ConstEvalErrorKind::DivisionByZero,
            "smoothstep is undefined when low == high (division by zero)",
            span,
        ));
    }
    let mut t = (x - low) / denominator;
    if t < 0.0 {
        t = 0.0;
    } else if t > 1.0 {
        t = 1.0;
    }
    Ok(t * t * (3.0 - 2.0 * t))
}

fn eval_builtin_smoothstep(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("smoothstep", args, 3, span)?;
    let values = eval_args(args, env)?;
    let low = &values[0];
    let high = &values[1];
    let x = &values[2];
    if low.is_vector() != high.is_vector()
        || (low.is_vector() && low.component_count() != high.component_count())
    {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`smoothstep` low and high must have the same shape",
            span,
        ));
    }
    if low.is_vector() && (!x.is_vector() || low.component_count() != x.component_count()) {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`smoothstep` low/high vectors must match the result shape",
            args[0].span,
        ));
    }
    let mut target = unify_scalar(
        value_element_scalar(low, args[0].span)?,
        value_element_scalar(high, args[1].span)?,
        span,
    )?;
    target = unify_scalar(target, value_element_scalar(x, args[2].span)?, span)?;
    if !target.is_numeric() {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`smoothstep` requires numeric arguments",
            span,
        ));
    }
    target = require_float_target("smoothstep", target, span)?;
    let x_type = shape_type(x, target);
    let edge_type = if low.is_vector() {
        x_type
    } else {
        ConstType::Scalar(target)
    };
    let lv = coerce_value(low.clone(), edge_type, args[0].span)?;
    let hv = coerce_value(high.clone(), edge_type, args[1].span)?;
    let xv = coerce_value(x.clone(), x_type, args[2].span)?;
    match (&lv, &hv, &xv) {
        (
            ConstValue::Scalar(lows),
            ConstValue::Scalar(highs),
            ConstValue::Scalar(xs),
        ) => {
            let lf = float_component(*lows, span)?;
            let hf = float_component(*highs, span)?;
            let xf = float_component(*xs, span)?;
            let raw = smoothstep_raw(lf, hf, xf, span)?;
            Ok(ConstValue::Scalar(finish_float_arithmetic(
                target, raw, span,
            )?))
        }
        (
            ConstValue::Scalar(lows),
            ConstValue::Scalar(highs),
            ConstValue::Vector(xs),
        ) => {
            let lf = float_component(*lows, span)?;
            let hf = float_component(*highs, span)?;
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < xs.len() {
                let xf = float_component(xs[i], span)?;
                let raw = smoothstep_raw(lf, hf, xf, span)?;
                out.push(finish_float_arithmetic(target, raw, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        (
            ConstValue::Vector(lows),
            ConstValue::Vector(highs),
            ConstValue::Vector(xs),
        ) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < xs.len() {
                let lf = float_component(lows[i], span)?;
                let hf = float_component(highs[i], span)?;
                let xf = float_component(xs[i], span)?;
                let raw = smoothstep_raw(lf, hf, xf, span)?;
                out.push(finish_float_arithmetic(target, raw, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
        _ => Err(builtin_shape_error("smoothstep", span)),
    }
}

fn checked_sqrt(value: f64, span: Span) -> Result<f64, ConstEvalError> {
    if value < 0.0 || value.is_nan() {
        return Err(eval_error(
            ConstEvalErrorKind::NotRepresentable,
            "square root of a negative number is not a finite constant",
            span,
        ));
    }
    Ok(value.sqrt())
}

fn eval_builtin_dot(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("dot", args, 2, span)?;
    let values = eval_args(args, env)?;
    let spans = collect_spans(args);
    // `dot` preserves the element type: integer vectors produce an integer
    // result (WGSL `dot(e1: vecN<T>, e2: vecN<T>) -> T`, T numeric).
    let (coerced, target, is_vector) = unify_numeric_arguments("dot", &values, &spans, false, span)?;
    if !is_vector {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`dot` requires vector arguments",
            span,
        ));
    }
    match (&coerced[0], &coerced[1]) {
        (ConstValue::Vector(xs), ConstValue::Vector(ys)) => {
            if target.is_float() {
                let mut sum: f64 = 0.0;
                let mut i = 0;
                while i < xs.len() {
                    let x = float_component(xs[i], span)?;
                    let y = float_component(ys[i], span)?;
                    sum = sum + x * y;
                    i += 1;
                }
                Ok(ConstValue::Scalar(finish_float_arithmetic(
                    target, sum, span,
                )?))
            } else {
                // Integer dot product: accumulate with the same checked
                // arithmetic as the `*` and `+` operators.
                let mut accumulator = zero_scalar(target);
                let mut i = 0;
                while i < xs.len() {
                    let product =
                        arithmetic_scalar(BinaryOp::Multiply, xs[i], ys[i], span)?;
                    accumulator =
                        arithmetic_scalar(BinaryOp::Add, accumulator, product, span)?;
                    i += 1;
                }
                Ok(ConstValue::Scalar(accumulator))
            }
        }
        _ => Err(builtin_shape_error("dot", span)),
    }
}

fn eval_builtin_length(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("length", args, 1, span)?;
    let value = eval_expr(&args[0], env)?;
    let spans = collect_spans(args);
    let (coerced, target, _is_vector) =
        unify_numeric_arguments("length", &[value], &spans, true, span)?;
    let raw = match &coerced[0] {
        ConstValue::Scalar(inner) => float_component(*inner, span)?.abs(),
        ConstValue::Vector(xs) => {
            let mut sum: f64 = 0.0;
            let mut i = 0;
            while i < xs.len() {
                let x = float_component(xs[i], span)?;
                sum = sum + x * x;
                i += 1;
            }
            checked_sqrt(sum, span)?
        }
    };
    Ok(ConstValue::Scalar(finish_float_arithmetic(
        target, raw, span,
    )?))
}

fn eval_builtin_distance(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("distance", args, 2, span)?;
    let values = eval_args(args, env)?;
    let spans = collect_spans(args);
    let (coerced, target, _is_vector) =
        unify_numeric_arguments("distance", &values, &spans, true, span)?;
    let raw = match (&coerced[0], &coerced[1]) {
        (ConstValue::Scalar(a), ConstValue::Scalar(b)) => {
            let af = float_component(*a, span)?;
            let bf = float_component(*b, span)?;
            (af - bf).abs()
        }
        (ConstValue::Vector(xs), ConstValue::Vector(ys)) => {
            let mut sum: f64 = 0.0;
            let mut i = 0;
            while i < xs.len() {
                let x = float_component(xs[i], span)?;
                let y = float_component(ys[i], span)?;
                let difference = x - y;
                sum = sum + difference * difference;
                i += 1;
            }
            checked_sqrt(sum, span)?
        }
        _ => return Err(builtin_shape_error("distance", span)),
    };
    Ok(ConstValue::Scalar(finish_float_arithmetic(
        target, raw, span,
    )?))
}

fn eval_builtin_normalize(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("normalize", args, 1, span)?;
    let value = eval_expr(&args[0], env)?;
    let spans = collect_spans(args);
    let (coerced, target, _is_vector) =
        unify_numeric_arguments("normalize", &[value], &spans, true, span)?;
    let xs = match &coerced[0] {
        ConstValue::Vector(components) => components,
        ConstValue::Scalar(_) => {
            return Err(eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "`normalize` requires a vector argument",
                args[0].span,
            ))
        }
    };
    let mut sum: f64 = 0.0;
    let mut i = 0;
    while i < xs.len() {
        let x = float_component(xs[i], span)?;
        sum = sum + x * x;
        i += 1;
    }
    if sum.is_infinite() {
        return Err(eval_error(
            ConstEvalErrorKind::Overflow,
            "length of vector overflows while normalizing",
            span,
        ));
    }
    if sum == 0.0 {
        return Err(eval_error(
            ConstEvalErrorKind::DivisionByZero,
            "`normalize` of a zero-length vector divides by zero",
            span,
        ));
    }
    let length = checked_sqrt(sum, span)?;
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut i = 0;
    while i < xs.len() {
        let x = float_component(xs[i], span)?;
        let raw = x / length;
        out.push(finish_float_arithmetic(target, raw, span)?);
        i += 1;
    }
    Ok(ConstValue::Vector(out))
}

fn eval_builtin_cross(
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
) -> Result<ConstValue, ConstEvalError> {
    require_arity("cross", args, 2, span)?;
    let values = eval_args(args, env)?;
    let spans = collect_spans(args);
    let (coerced, target, is_vector) =
        unify_numeric_arguments("cross", &values, &spans, true, span)?;
    if !is_vector {
        return Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "`cross` requires vec3 arguments",
            span,
        ));
    }
    match (&coerced[0], &coerced[1]) {
        (ConstValue::Vector(a), ConstValue::Vector(b)) => {
            if a.len() != 3 {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "`cross` requires vec3 arguments",
                    span,
                ));
            }
            let ax = float_component(a[0], span)?;
            let ay = float_component(a[1], span)?;
            let az = float_component(a[2], span)?;
            let bx = float_component(b[0], span)?;
            let by = float_component(b[1], span)?;
            let bz = float_component(b[2], span)?;
            let rx = ay * bz - az * by;
            let ry = az * bx - ax * bz;
            let rz = ax * by - ay * bx;
            let mut out: Vec<ScalarValue> = Vec::new();
            out.push(finish_float_arithmetic(target, rx, span)?);
            out.push(finish_float_arithmetic(target, ry, span)?);
            out.push(finish_float_arithmetic(target, rz, span)?);
            Ok(ConstValue::Vector(out))
        }
        _ => Err(builtin_shape_error("cross", span)),
    }
}

fn eval_builtin_all_any(
    name: &str,
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
    is_all: bool,
) -> Result<ConstValue, ConstEvalError> {
    require_arity(name, args, 1, span)?;
    let value = eval_expr(&args[0], env)?;
    match value {
        ConstValue::Scalar(ScalarValue::Bool(inner)) => Ok(ConstValue::bool(inner)),
        ConstValue::Vector(components) => {
            if components.len() == 0 {
                return Err(eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "malformed empty vector constant",
                    args[0].span,
                ));
            }
            let mut accumulator = is_all;
            let mut i = 0;
            while i < components.len() {
                match components[i] {
                    ScalarValue::Bool(inner) => {
                        if is_all {
                            accumulator = accumulator && inner;
                        } else {
                            accumulator = accumulator || inner;
                        }
                    }
                    other => {
                        let mut message = String::new();
                        message.push('`');
                        message.push_str(name);
                        message.push_str("` requires `bool` operands, found `");
                        message.push_str(other.type_name());
                        message.push('`');
                        return Err(eval_error_owned(
                            ConstEvalErrorKind::TypeMismatch,
                            message,
                            args[0].span,
                        ));
                    }
                }
                i += 1;
            }
            Ok(ConstValue::bool(accumulator))
        }
        ConstValue::Scalar(other) => {
            let mut message = String::new();
            message.push('`');
            message.push_str(name);
            message.push_str("` requires a `bool` argument, found `");
            message.push_str(other.type_name());
            message.push('`');
            Err(eval_error_owned(
                ConstEvalErrorKind::TypeMismatch,
                message,
                args[0].span,
            ))
        }
    }
}

fn count_ones_u64(mut value: u64) -> u64 {
    let mut count: u64 = 0;
    let mut i = 0;
    while i < 64 {
        count = count + (value & 1);
        value = value >> 1;
        i += 1;
    }
    count
}

fn reverse_bits_u64(mut value: u64) -> u64 {
    let mut out: u64 = 0;
    let mut i = 0;
    while i < 64 {
        out = (out << 1) | (value & 1);
        value = value >> 1;
        i += 1;
    }
    out
}

fn reverse_bits_u32(value: u32) -> u32 {
    (reverse_bits_u64(value as u64) >> 32) as u32
}

fn bit_unary_scalar(
    value: ScalarValue,
    count: bool,
    span: Span,
) -> Result<ScalarValue, ConstEvalError> {
    match value {
        ScalarValue::AbstractInt(inner) => {
            if count {
                Ok(ScalarValue::AbstractInt(count_ones_u64(inner as u64) as i64))
            } else {
                Ok(ScalarValue::AbstractInt(reverse_bits_u64(inner as u64) as i64))
            }
        }
        ScalarValue::I32(inner) => {
            if count {
                Ok(ScalarValue::I32(count_ones_u64(inner as u32 as u64) as i32))
            } else {
                Ok(ScalarValue::I32(reverse_bits_u32(inner as u32) as i32))
            }
        }
        ScalarValue::U32(inner) => {
            if count {
                Ok(ScalarValue::U32(count_ones_u64(inner as u64) as u32))
            } else {
                Ok(ScalarValue::U32(reverse_bits_u32(inner)))
            }
        }
        ScalarValue::I64(inner) => {
            if count {
                Ok(ScalarValue::I64(count_ones_u64(inner as u64) as i64))
            } else {
                Ok(ScalarValue::I64(reverse_bits_u64(inner as u64) as i64))
            }
        }
        ScalarValue::U64(inner) => {
            if count {
                Ok(ScalarValue::U64(count_ones_u64(inner)))
            } else {
                Ok(ScalarValue::U64(reverse_bits_u64(inner)))
            }
        }
        other => Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            quoted_name("bit builtin requires an integer, found `", other.type_name(), "`"),
            span,
        )),
    }
}

fn eval_builtin_bit_unary(
    name: &str,
    args: &[Expr],
    span: Span,
    env: &ConstEnv,
    count: bool,
) -> Result<ConstValue, ConstEvalError> {
    require_arity(name, args, 1, span)?;
    let value = eval_expr(&args[0], env)?;
    let element = value_element_scalar(&value, args[0].span)?;
    if !element.is_integer() {
        let mut message = String::new();
        message.push('`');
        message.push_str(name);
        message.push_str("` requires an integer argument, found `");
        message.push_str(element.name());
        message.push('`');
        return Err(eval_error_owned(
            ConstEvalErrorKind::TypeMismatch,
            message,
            args[0].span,
        ));
    }
    match value {
        ConstValue::Scalar(inner) => Ok(ConstValue::Scalar(bit_unary_scalar(inner, count, span)?)),
        ConstValue::Vector(components) => {
            let mut out: Vec<ScalarValue> = Vec::new();
            let mut i = 0;
            while i < components.len() {
                out.push(bit_unary_scalar(components[i], count, span)?);
                i += 1;
            }
            Ok(ConstValue::Vector(out))
        }
    }
}

// ===========================================================================
// Module-level constant resolution
// ===========================================================================

const DECL_PENDING: u8 = 0;
const DECL_BUSY: u8 = 1;
const DECL_DONE: u8 = 2;
const DECL_UNRESOLVED: u8 = 3;

struct ModuleDecl {
    name: String,
    name_span: Span,
    ty: Option<Type>,
    init: Option<Expr>,
    span: Span,
    is_override: bool,
}

struct AliasItem {
    name: String,
    ty: Type,
    name_span: Span,
}

struct ModuleResolver {
    decls: Vec<ModuleDecl>,
    states: Vec<u8>,
    values: Vec<Option<ConstValue>>,
    env: ConstEnv,
    supplied: ConstEnv,
    non_const: Vec<(String, &'static str)>,
    stack: Vec<usize>,
}

fn push_u64(out: &mut String, value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut digits: Vec<u8> = Vec::new();
    let mut remaining = value;
    while remaining > 0 {
        digits.push((remaining % 10) as u8);
        remaining = remaining / 10;
    }
    let mut i = digits.len();
    while i > 0 {
        i -= 1;
        out.push(byte_to_digit(digits[i]));
    }
}

fn push_i64(out: &mut String, value: i64) {
    if value < 0 {
        out.push('-');
        if value == -9223372036854775808i64 {
            out.push_str("9223372036854775808");
        } else {
            push_u64(out, (-value) as u64);
        }
    } else {
        push_u64(out, value as u64);
    }
}

fn find_alias_index(aliases: &[AliasItem], name: &str) -> Option<usize> {
    let mut i = 0;
    while i < aliases.len() {
        if aliases[i].name.as_str() == name {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn alias_cycle_error(
    aliases: &[AliasItem],
    stack: &[usize],
    closing_index: usize,
    closing_name: &str,
    span: Span,
) -> ConstEvalError {
    let mut start = 0;
    let mut i = 0;
    while i < stack.len() {
        if stack[i] == closing_index {
            start = i;
            break;
        }
        i += 1;
    }
    let mut message = String::new();
    message.push_str("alias dependency cycle: ");
    let mut i = start;
    while i < stack.len() {
        message.push_str(&aliases[stack[i]].name);
        message.push_str(" -> ");
        i += 1;
    }
    message.push_str(closing_name);
    eval_error_owned(ConstEvalErrorKind::DependencyCycle, message, span)
}

fn resolve_alias_scalar(
    ty: &Type,
    aliases: &[AliasItem],
    states: &mut Vec<u8>,
    resolved: &mut Vec<Option<ConstType>>,
    stack: &mut Vec<usize>,
) -> Result<Option<ConstScalar>, ConstEvalError> {
    match &ty.kind {
        TypeKind::Scalar(scalar) => Ok(Some(ConstScalar::from_scalar(*scalar))),
        TypeKind::Named { name, name_span } => match find_alias_index(aliases, name) {
            None => Ok(None),
            Some(target) => {
                if states[target] == DECL_BUSY {
                    return Err(alias_cycle_error(aliases, stack, target, name, *name_span));
                }
                match resolve_alias_at(target, aliases, states, resolved, stack)? {
                    Some(ConstType::Scalar(element)) => Ok(Some(element)),
                    _ => Ok(None),
                }
            }
        },
        _ => Ok(None),
    }
}

fn resolve_alias_at(
    index: usize,
    aliases: &[AliasItem],
    states: &mut Vec<u8>,
    resolved: &mut Vec<Option<ConstType>>,
    stack: &mut Vec<usize>,
) -> Result<Option<ConstType>, ConstEvalError> {
    if states[index] == DECL_DONE {
        return Ok(resolved[index]);
    }
    if states[index] == DECL_BUSY {
        let name = aliases[index].name.clone();
        let span = aliases[index].name_span;
        return Err(alias_cycle_error(aliases, stack, index, &name, span));
    }
    states[index] = DECL_BUSY;
    stack.push(index);
    let ty = aliases[index].ty.clone();
    let outcome = match &ty.kind {
        TypeKind::Scalar(scalar) => {
            Ok(Some(ConstType::Scalar(ConstScalar::from_scalar(*scalar))))
        }
        TypeKind::Vector { size, element } => {
            if *size < 2 || *size > 4 {
                Ok(None)
            } else {
                match resolve_alias_scalar(element, aliases, states, resolved, stack) {
                    Ok(Some(scalar)) => Ok(Some(ConstType::Vector {
                        size: *size,
                        element: scalar,
                    })),
                    Ok(None) => Ok(None),
                    Err(err) => Err(err),
                }
            }
        }
        TypeKind::Named { name, name_span } => match find_alias_index(aliases, name) {
            None => Ok(None),
            Some(target) => {
                if states[target] == DECL_BUSY {
                    Err(alias_cycle_error(aliases, stack, target, name, *name_span))
                } else {
                    resolve_alias_at(target, aliases, states, resolved, stack)
                }
            }
        },
        _ => Ok(None),
    };
    stack.pop();
    states[index] = DECL_DONE;
    match outcome {
        Ok(value) => {
            resolved[index] = value;
            Ok(value)
        }
        Err(err) => Err(err),
    }
}

/// Resolve the module's scalar/vector `alias` declarations into the
/// environment's alias table.
fn install_module_aliases(module: &Module, env: &mut ConstEnv) -> Result<(), ConstEvalError> {
    let mut aliases: Vec<AliasItem> = Vec::new();
    let mut i = 0;
    while i < module.items.len() {
        if let ModuleItem::Alias(decl) = &module.items[i] {
            let mut duplicate = false;
            let mut j = 0;
            while j < aliases.len() {
                if aliases[j].name.as_str() == decl.name.as_str() {
                    duplicate = true;
                }
                j += 1;
            }
            if duplicate {
                return Err(eval_error_owned(
                    ConstEvalErrorKind::DuplicateDeclaration,
                    quoted_name("duplicate alias declaration `", &decl.name, "`"),
                    decl.name_span,
                ));
            }
            aliases.push(AliasItem {
                name: decl.name.clone(),
                ty: decl.ty.clone(),
                name_span: decl.name_span,
            });
        }
        i += 1;
    }
    let count = aliases.len();
    let mut states: Vec<u8> = Vec::new();
    let mut resolved: Vec<Option<ConstType>> = Vec::new();
    let mut k = 0;
    while k < count {
        states.push(DECL_PENDING);
        resolved.push(None);
        k += 1;
    }
    let mut stack: Vec<usize> = Vec::new();
    let mut idx = 0;
    while idx < count {
        let outcome = resolve_alias_at(idx, &aliases, &mut states, &mut resolved, &mut stack)?;
        if let Some(ty) = outcome {
            env.insert_alias(&aliases[idx].name, ty);
        }
        idx += 1;
    }
    Ok(())
}

fn collect_identifiers_type(ty: &Type, out: &mut Vec<(String, Span)>) {
    match &ty.kind {
        TypeKind::Array { element, count } => {
            collect_identifiers_type(element, out);
            if let Some(expr) = count {
                collect_identifiers(expr, out);
            }
        }
        TypeKind::Vector { element, .. } => collect_identifiers_type(element, out),
        TypeKind::Matrix { element, .. } => collect_identifiers_type(element, out),
        TypeKind::Atomic { element } => collect_identifiers_type(element, out),
        TypeKind::Pointer { target, .. } => collect_identifiers_type(target, out),
        TypeKind::Generic { args, .. } => collect_identifiers_template_args(args, out),
        _ => {}
    }
}

fn collect_identifiers_template_args(args: &[TemplateArg], out: &mut Vec<(String, Span)>) {
    let mut i = 0;
    while i < args.len() {
        match &args[i] {
            TemplateArg::Type(ty) => collect_identifiers_type(ty, out),
            TemplateArg::Expr(expr) => collect_identifiers(expr, out),
        }
        i += 1;
    }
}

/// Collect every identifier expression in `expr` (including callee names and
/// template argument expressions) in source order. Used only to discover
/// constant dependencies and non-constant references before evaluation.
fn collect_identifiers(expr: &Expr, out: &mut Vec<(String, Span)>) {
    match &expr.kind {
        ExprKind::Literal(_) => {}
        ExprKind::Ident {
            name,
            name_span,
            template_args,
            ..
        } => {
            out.push((copy_str(name), *name_span));
            collect_identifiers_template_args(template_args, out);
        }
        ExprKind::Unary { operand, .. } => collect_identifiers(operand, out),
        ExprKind::Binary { left, right, .. } => {
            collect_identifiers(left, out);
            collect_identifiers(right, out);
        }
        ExprKind::Call { callee, args } => {
            collect_identifiers(callee, out);
            let mut i = 0;
            while i < args.len() {
                collect_identifiers(&args[i], out);
                i += 1;
            }
        }
        ExprKind::Index { base, index } => {
            collect_identifiers(base, out);
            collect_identifiers(index, out);
        }
        ExprKind::Member { base, .. } => collect_identifiers(base, out),
        ExprKind::Paren { inner } => collect_identifiers(inner, out),
    }
}

impl ModuleResolver {
    fn new(decls: Vec<ModuleDecl>, env: ConstEnv, supplied: ConstEnv, non_const: Vec<(String, &'static str)>) -> ModuleResolver {
        let count = decls.len();
        let mut states: Vec<u8> = Vec::new();
        let mut values: Vec<Option<ConstValue>> = Vec::new();
        let mut i = 0;
        while i < count {
            states.push(DECL_PENDING);
            values.push(None);
            i += 1;
        }
        ModuleResolver {
            decls,
            states,
            values,
            env,
            supplied,
            non_const,
            stack: Vec::new(),
        }
    }

    fn find_decl(&self, name: &str) -> Option<usize> {
        let mut i = 0;
        while i < self.decls.len() {
            if self.decls[i].name.as_str() == name {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_non_const(&self, name: &str) -> Option<&'static str> {
        let mut i = 0;
        while i < self.non_const.len() {
            if self.non_const[i].0.as_str() == name {
                return Some(self.non_const[i].1);
            }
            i += 1;
        }
        None
    }

    fn cycle_error(&self, closing_index: usize, closing_name: &str, span: Span) -> ConstEvalError {
        let mut start = 0;
        let mut i = 0;
        while i < self.stack.len() {
            if self.stack[i] == closing_index {
                start = i;
                break;
            }
            i += 1;
        }
        let mut message = String::new();
        message.push_str("constant dependency cycle: ");
        let mut i = start;
        while i < self.stack.len() {
            message.push_str(&self.decls[self.stack[i]].name);
            message.push_str(" -> ");
            i += 1;
        }
        message.push_str(closing_name);
        eval_error_owned(
            ConstEvalErrorKind::DependencyCycle,
            message,
            span,
        )
    }

    fn missing_override_error(&self, name: &str, span: Span) -> ConstEvalError {
        let mut message = String::new();
        message.push_str("override `");
        message.push_str(name);
        message.push_str("` has no value: add an initializer or supply a value in the override environment");
        eval_error_owned(
            ConstEvalErrorKind::MissingOverrideValue,
            message,
            span,
        )
    }

    fn non_const_error(&self, name: &str, description: &'static str, span: Span) -> ConstEvalError {
        let mut message = String::new();
        message.push('`');
        message.push_str(name);
        message.push_str("` is a ");
        message.push_str(description);
        message.push_str(" and cannot be referenced from a constant expression");
        eval_error_owned(
            ConstEvalErrorKind::NonConstExpression,
            message,
            span,
        )
    }

    /// Resolve all constant dependencies referenced by `expr` and reject
    /// references to non-constant module declarations or valueless overrides.
    fn ensure_refs_resolved(&mut self, expr: &Expr) -> Result<(), ConstEvalError> {
        let mut refs: Vec<(String, Span)> = Vec::new();
        collect_identifiers(expr, &mut refs);
        let mut i = 0;
        while i < refs.len() {
            let ref_name = refs[i].0.clone();
            let ref_span = refs[i].1;
            match self.find_decl(&ref_name) {
                Some(target) => match self.states[target] {
                    DECL_DONE => {}
                    DECL_BUSY => {
                        return Err(self.cycle_error(target, &ref_name, ref_span));
                    }
                    DECL_UNRESOLVED => {
                        return Err(self.missing_override_error(&ref_name, ref_span));
                    }
                    _ => {
                        self.resolve_decl(target)?;
                        if self.states[target] == DECL_UNRESOLVED {
                            return Err(self.missing_override_error(&ref_name, ref_span));
                        }
                        if self.states[target] != DECL_DONE {
                            return Err(self.cycle_error(target, &ref_name, ref_span));
                        }
                    }
                },
                None => {
                    if let Some(description) = self.find_non_const(&ref_name) {
                        return Err(self.non_const_error(&ref_name, description, ref_span));
                    }
                }
            }
            i += 1;
        }
        Ok(())
    }

    fn resolve_decl(&mut self, index: usize) -> Result<(), ConstEvalError> {
        match self.states[index] {
            DECL_DONE | DECL_UNRESOLVED => return Ok(()),
            DECL_BUSY => {
                let name = self.decls[index].name.clone();
                let span = self.decls[index].name_span;
                return Err(self.cycle_error(index, &name, span));
            }
            _ => {}
        }
        self.states[index] = DECL_BUSY;
        self.stack.push(index);
        let name = self.decls[index].name.clone();
        let name_span = self.decls[index].name_span;
        let decl_span = self.decls[index].span;
        let ty = self.decls[index].ty.clone();
        let init = self.decls[index].init.clone();
        let is_override = self.decls[index].is_override;

        let mut value: Option<ConstValue> = None;
        if is_override {
            match self.supplied.get(&name) {
                Some(supplied_value) => {
                    let mut candidate = supplied_value.clone();
                    match &ty {
                        Some(type_ast) => {
                            let declared = eval_const_type(type_ast, &self.env)?;
                            candidate = coerce_value(candidate, declared, name_span)?;
                        }
                        None => {
                            candidate = materialize_value(candidate, name_span)?;
                        }
                    }
                    value = Some(candidate);
                }
                None => {}
            }
        }
        if value.is_none() {
            match &init {
                Some(init_expr) => {
                    self.ensure_refs_resolved(init_expr)?;
                    let mut evaluated = evaluate_expr(init_expr, &self.env)?;
                    match &ty {
                        Some(type_ast) => {
                            let declared = eval_const_type(type_ast, &self.env)?;
                            evaluated = coerce_value(evaluated, declared, init_expr.span)?;
                        }
                        None => {
                            if is_override {
                                evaluated = materialize_value(evaluated, init_expr.span)?;
                            }
                        }
                    }
                    value = Some(evaluated);
                }
                None => {
                    if is_override {
                        self.states[index] = DECL_UNRESOLVED;
                        self.stack.pop();
                        return Ok(());
                    }
                    self.stack.pop();
                    self.states[index] = DECL_PENDING;
                    return Err(eval_error(
                        ConstEvalErrorKind::Unsupported,
                        "`const` declaration has no initializer",
                        decl_span,
                    ));
                }
            }
        }
        let final_value = match value {
            Some(inner) => inner,
            None => {
                self.stack.pop();
                self.states[index] = DECL_UNRESOLVED;
                return Err(eval_error(
                    ConstEvalErrorKind::Unsupported,
                    "declaration did not produce a constant value",
                    decl_span,
                ));
            }
        };
        self.env.insert(&name, final_value.clone());
        self.values[index] = Some(final_value);
        self.states[index] = DECL_DONE;
        self.stack.pop();
        Ok(())
    }

    fn resolve_all(&mut self) -> Result<(), ConstEvalError> {
        let mut i = 0;
        while i < self.decls.len() {
            if self.states[i] == DECL_PENDING {
                self.resolve_decl(i)?;
            }
            i += 1;
        }
        Ok(())
    }
}

/// Evaluate all module-scope `const` and `override` declarations of `module`,
/// using override initializers as defaults, and check module-scope
/// `const_assert` declarations.
///
/// Equivalent to [`evaluate_module_constants_with_overrides`] with an empty
/// override environment. See the module documentation for dependency, cycle,
/// alias and override rules, and for what is deliberately not evaluated.
pub fn evaluate_module_constants(module: &Module) -> Result<ModuleConstants, ConstEvalError> {
    evaluate_module_constants_with_overrides(module, &ConstEnv::new())
}

/// Like [`evaluate_module_constants`], but `overrides` supplies values for
/// module-scope `override` declarations by name.
///
/// A supplied value takes precedence over the declaration's initializer and is
/// converted to the declared type with the implicit conversion rules (or, for
/// an untyped override, materialized to a concrete type). Entries in
/// `overrides` that do not name an `override` declaration are ignored.
pub fn evaluate_module_constants_with_overrides(
    module: &Module,
    overrides: &ConstEnv,
) -> Result<ModuleConstants, ConstEvalError> {
    let mut env = ConstEnv::new();
    install_module_aliases(module, &mut env)?;

    let mut decls: Vec<ModuleDecl> = Vec::new();
    let mut non_const: Vec<(String, &'static str)> = Vec::new();
    let mut i = 0;
    while i < module.items.len() {
        match &module.items[i] {
            ModuleItem::Const(decl) => {
                let mut duplicate = false;
                let mut j = 0;
                while j < decls.len() {
                    if decls[j].name.as_str() == decl.name.as_str() {
                        duplicate = true;
                    }
                    j += 1;
                }
                if duplicate {
                    return Err(eval_error_owned(
                        ConstEvalErrorKind::DuplicateDeclaration,
                        quoted_name("duplicate constant declaration `", &decl.name, "`"),
                        decl.name_span,
                    ));
                }
                decls.push(ModuleDecl {
                    name: decl.name.clone(),
                    name_span: decl.name_span,
                    ty: decl.ty.clone(),
                    init: Some(decl.init.clone()),
                    span: decl.span,
                    is_override: false,
                });
            }
            ModuleItem::Override(decl) => {
                let mut duplicate = false;
                let mut j = 0;
                while j < decls.len() {
                    if decls[j].name.as_str() == decl.name.as_str() {
                        duplicate = true;
                    }
                    j += 1;
                }
                if duplicate {
                    return Err(eval_error_owned(
                        ConstEvalErrorKind::DuplicateDeclaration,
                        quoted_name("duplicate constant declaration `", &decl.name, "`"),
                        decl.name_span,
                    ));
                }
                decls.push(ModuleDecl {
                    name: decl.name.clone(),
                    name_span: decl.name_span,
                    ty: decl.ty.clone(),
                    init: decl.init.clone(),
                    span: decl.span,
                    is_override: true,
                });
            }
            ModuleItem::GlobalVar(decl) => {
                non_const.push((decl.name.clone(), "module-scope var"));
            }
            ModuleItem::Function(decl) => {
                non_const.push((decl.name.clone(), "function"));
            }
            ModuleItem::Struct(decl) => {
                non_const.push((decl.name.clone(), "struct"));
            }
            ModuleItem::Alias(_) => {}
            ModuleItem::ConstAssert(_) => {}
        }
        i += 1;
    }

    let mut resolver = ModuleResolver::new(decls, env, overrides.clone(), non_const);
    resolver.resolve_all()?;

    let mut asserts_checked: usize = 0;
    let mut i = 0;
    while i < module.items.len() {
        if let ModuleItem::ConstAssert(item) = &module.items[i] {
            resolver.ensure_refs_resolved(&item.expr)?;
            let value = evaluate_expr(&item.expr, &resolver.env)?;
            match value {
                ConstValue::Scalar(ScalarValue::Bool(true)) => {
                    asserts_checked += 1;
                }
                ConstValue::Scalar(ScalarValue::Bool(false)) => {
                    return Err(eval_error(
                        ConstEvalErrorKind::ConstAssertFailed,
                        "`const_assert` evaluated to false",
                        item.span,
                    ));
                }
                other => {
                    let mut message = String::new();
                    message.push_str("`const_assert` requires a scalar `bool` expression, found `");
                    message.push_str(&other.type_name());
                    message.push('`');
                    return Err(eval_error_owned(
                        ConstEvalErrorKind::TypeMismatch,
                        message,
                        item.expr.span,
                    ));
                }
            }
        }
        i += 1;
    }

    let mut consts: Vec<ConstBinding> = Vec::new();
    let mut override_bindings: Vec<ConstBinding> = Vec::new();
    let mut unresolved_overrides: Vec<String> = Vec::new();
    let mut i = 0;
    while i < resolver.decls.len() {
        match resolver.states[i] {
            DECL_DONE => {
                let value = match &resolver.values[i] {
                    Some(inner) => inner.clone(),
                    None => continue,
                };
                let binding = ConstBinding {
                    name: resolver.decls[i].name.clone(),
                    ty: value.ty(),
                    value,
                    is_override: resolver.decls[i].is_override,
                    span: resolver.decls[i].span,
                };
                if binding.is_override {
                    override_bindings.push(binding);
                } else {
                    consts.push(binding);
                }
            }
            DECL_UNRESOLVED => {
                unresolved_overrides.push(resolver.decls[i].name.clone());
            }
            _ => {}
        }
        i += 1;
    }

    Ok(ModuleConstants {
        env: resolver.env,
        consts,
        overrides: override_bindings,
        unresolved_overrides,
        asserts_checked,
    })
}

// ===========================================================================
// Array lengths and workgroup sizes
// ===========================================================================

fn array_length_from_i64(value: i64, span: Span) -> Result<u32, ConstEvalError> {
    if value <= 0 {
        let mut message = String::new();
        message.push_str("array length must be greater than 0, found ");
        push_i64(&mut message, value);
        return Err(eval_error_owned(
            ConstEvalErrorKind::InvalidArrayLength,
            message,
            span,
        ));
    }
    if value > 4294967295i64 {
        let mut message = String::new();
        message.push_str("array length ");
        push_i64(&mut message, value);
        message.push_str(" does not fit in u32");
        return Err(eval_error_owned(
            ConstEvalErrorKind::NotRepresentable,
            message,
            span,
        ));
    }
    Ok(value as u32)
}

fn array_length_from_u64(value: u64, span: Span) -> Result<u32, ConstEvalError> {
    if value == 0 {
        return Err(eval_error(
            ConstEvalErrorKind::InvalidArrayLength,
            "array length must be greater than 0, found 0",
            span,
        ));
    }
    if value > 4294967295u64 {
        let mut message = String::new();
        message.push_str("array length ");
        push_u64(&mut message, value);
        message.push_str(" does not fit in u32");
        return Err(eval_error_owned(
            ConstEvalErrorKind::NotRepresentable,
            message,
            span,
        ));
    }
    Ok(value as u32)
}

fn eval_array_length_scalar(value: ScalarValue, span: Span) -> Result<u32, ConstEvalError> {
    match value {
        ScalarValue::AbstractInt(inner) => array_length_from_i64(inner, span),
        ScalarValue::I32(inner) => array_length_from_i64(inner as i64, span),
        ScalarValue::I64(inner) => array_length_from_i64(inner, span),
        ScalarValue::U32(inner) => array_length_from_u64(inner as u64, span),
        ScalarValue::U64(inner) => array_length_from_u64(inner, span),
        other => {
            let mut message = String::new();
            message.push_str("array length must be an integer, found `");
            message.push_str(other.type_name());
            message.push('`');
            Err(eval_error_owned(
                ConstEvalErrorKind::TypeMismatch,
                message,
                span,
            ))
        }
    }
}

/// Evaluate an array length expression to a positive `u32`.
///
/// The expression must evaluate to an integer scalar (abstract, signed or
/// unsigned). Zero and negative values are `InvalidArrayLength`; values wider
/// than `u32::MAX` are `NotRepresentable`; non-integers are type errors.
pub fn eval_array_length_expr(expr: &Expr, env: &ConstEnv) -> Result<u32, ConstEvalError> {
    let value = eval_expr(expr, env)?;
    match value {
        ConstValue::Scalar(inner) => eval_array_length_scalar(inner, expr.span),
        ConstValue::Vector(_) => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "array length must be an integer scalar expression, found a vector",
            expr.span,
        )),
    }
}

/// Evaluate the element count of a parsed `array<T, N>` type.
///
/// `ty` must be a [`TypeKind::Array`] with a count expression; `array<T>` (a
/// runtime-sized array) is `InvalidArrayLength`. The element type is not
/// inspected and aliases are not resolved here (pass the expanded array
/// type). The count follows the rules of [`eval_array_length_expr`].
pub fn eval_array_length(ty: &Type, env: &ConstEnv) -> Result<u32, ConstEvalError> {
    match &ty.kind {
        TypeKind::Array {
            count: Some(count),
            ..
        } => eval_array_length_expr(count, env),
        TypeKind::Array { count: None, .. } => Err(eval_error(
            ConstEvalErrorKind::InvalidArrayLength,
            "runtime-sized array has no constant length",
            ty.span,
        )),
        _ => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "expected an array type (`array<T, N>`)",
            ty.span,
        )),
    }
}

fn workgroup_size_from_i64(value: i64, span: Span) -> Result<u32, ConstEvalError> {
    if value <= 0 {
        let mut message = String::new();
        message.push_str("workgroup size argument must be greater than 0, found ");
        push_i64(&mut message, value);
        return Err(eval_error_owned(
            ConstEvalErrorKind::InvalidWorkgroupSize,
            message,
            span,
        ));
    }
    if value > 4294967295i64 {
        let mut message = String::new();
        message.push_str("workgroup size argument ");
        push_i64(&mut message, value);
        message.push_str(" does not fit in u32");
        return Err(eval_error_owned(
            ConstEvalErrorKind::NotRepresentable,
            message,
            span,
        ));
    }
    Ok(value as u32)
}

fn workgroup_size_from_u64(value: u64, span: Span) -> Result<u32, ConstEvalError> {
    if value == 0 {
        return Err(eval_error(
            ConstEvalErrorKind::InvalidWorkgroupSize,
            "workgroup size argument must be greater than 0, found 0",
            span,
        ));
    }
    if value > 4294967295u64 {
        let mut message = String::new();
        message.push_str("workgroup size argument ");
        push_u64(&mut message, value);
        message.push_str(" does not fit in u32");
        return Err(eval_error_owned(
            ConstEvalErrorKind::NotRepresentable,
            message,
            span,
        ));
    }
    Ok(value as u32)
}

fn eval_workgroup_size_arg(expr: &Expr, env: &ConstEnv) -> Result<u32, ConstEvalError> {
    let value = eval_expr(expr, env)?;
    match value {
        ConstValue::Scalar(inner) => match inner {
            ScalarValue::AbstractInt(number) => workgroup_size_from_i64(number, expr.span),
            ScalarValue::I32(number) => workgroup_size_from_i64(number as i64, expr.span),
            ScalarValue::I64(number) => workgroup_size_from_i64(number, expr.span),
            ScalarValue::U32(number) => workgroup_size_from_u64(number as u64, expr.span),
            ScalarValue::U64(number) => workgroup_size_from_u64(number, expr.span),
            other => {
                let mut message = String::new();
                message.push_str("workgroup size argument must be an integer, found `");
                message.push_str(other.type_name());
                message.push('`');
                Err(eval_error_owned(
                    ConstEvalErrorKind::TypeMismatch,
                    message,
                    expr.span,
                ))
            }
        },
        ConstValue::Vector(_) => Err(eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "workgroup size argument must be an integer scalar, found a vector",
            expr.span,
        )),
    }
}

/// Evaluate the arguments of a `@workgroup_size(...)` attribute.
///
/// The attribute must be named `workgroup_size` and have one to three
/// arguments; missing `y`/`z` default to `1`. Every argument must be an
/// integer constant expression greater than zero and at most `u32::MAX` (zero
/// or negative: `InvalidWorkgroupSize`; too large: `NotRepresentable`;
/// non-integer: type error). Device limits (`max_compute_workgroup_size_*`,
/// total invocations) are not checked here; see [`WorkgroupSizeValue::total`].
pub fn eval_workgroup_size(
    attr: &Attribute,
    env: &ConstEnv,
) -> Result<WorkgroupSizeValue, ConstEvalError> {
    if !attr.is("workgroup_size") {
        return Err(eval_error(
            ConstEvalErrorKind::InvalidWorkgroupSize,
            "attribute is not `@workgroup_size`",
            attr.span,
        ));
    }
    if attr.args.len() < 1 || attr.args.len() > 3 {
        return Err(eval_error(
            ConstEvalErrorKind::ArityMismatch,
            "`@workgroup_size` expects 1 to 3 arguments",
            attr.span,
        ));
    }
    let x = eval_workgroup_size_arg(&attr.args[0], env)?;
    let y = if attr.args.len() >= 2 {
        eval_workgroup_size_arg(&attr.args[1], env)?
    } else {
        1
    };
    let z = if attr.args.len() >= 3 {
        eval_workgroup_size_arg(&attr.args[2], env)?
    } else {
        1
    };
    Ok(WorkgroupSizeValue { x, y, z })
}

/// Find and evaluate the `@workgroup_size(...)` attribute of `function`.
///
/// Returns `Ok(None)` when the function has no such attribute (for example a
/// vertex/fragment entry point or a non-entry helper). Other errors are the
/// same as [`eval_workgroup_size`].
pub fn eval_function_workgroup_size(
    function: &FunctionDecl,
    env: &ConstEnv,
) -> Result<Option<WorkgroupSizeValue>, ConstEvalError> {
    match find_attribute(&function.attributes, "workgroup_size") {
        Some(attr) => match eval_workgroup_size(attr, env) {
            Ok(size) => Ok(Some(size)),
            Err(err) => Err(err),
        },
        None => Ok(None),
    }
}

/// Evaluate the three already-parsed `x`, `y`, `z` expressions of a
/// workgroup size (for example `EntryPoint::workgroup_size`), applying the
/// same rules as [`eval_workgroup_size`].
pub fn eval_workgroup_size_exprs(
    x: &Expr,
    y: Option<&Expr>,
    z: Option<&Expr>,
    env: &ConstEnv,
) -> Result<WorkgroupSizeValue, ConstEvalError> {
    let xv = eval_workgroup_size_arg(x, env)?;
    let yv = match y {
        Some(expr) => eval_workgroup_size_arg(expr, env)?,
        None => 1,
    };
    let zv = match z {
        Some(expr) => eval_workgroup_size_arg(expr, env)?,
        None => 1,
    };
    Ok(WorkgroupSizeValue {
        x: xv,
        y: yv,
        z: zv,
    })
}
