//! WGSL semantic analysis: type system, name resolution and type checking
//! (phase-2 front end, on top of [`crate::wgsl_parser`] and
//! [`crate::wgsl_lexer`]).
//!
//! This module is a real semantic checker for a useful WGSL subset. It
//! consumes the span-carrying AST produced by
//! [`crate::wgsl_parser::parse_module`] and produces a
//! [`SemanticProgram`] (resolved struct layouts, globals, constants,
//! overrides, function signatures and entry points) or a list of
//! [`SemanticError`]s, each with a [`SemanticErrorKind`], a human-readable
//! message and a byte [`Span`] into the source.
//!
//! # Entry points
//!
//! * [`check_module`] and [`SemanticProgram::check`] are the main entry
//!   points: they type-check a parsed [`crate::wgsl_parser::Module`].
//! * [`SemanticProgram`] exposes the resolved declarations and a few
//!   queries (`function_by_name`, `struct_by_name`, `global_by_name`,
//!   `const_by_name`, `override_by_name`, `alias_by_name`,
//!   `entry_point_by_name`, `type_name`, `layout_of`, `is_constructible`,
//!   `is_host_shareable`, `is_creation_fixed`, `is_fixed_footprint`,
//!   `is_extension_enabled`, `is_extension_required`), the module directives
//!   and the resolved `enabled_extensions` / `required_extensions` name sets.
//! * [`SemanticError`] follows the parser error style: public `kind`,
//!   `message` and `span` fields, plus [`SemanticError::position`] for a
//!   1-based line/column. Like `ParseError`, it deliberately does not
//!   implement `Display` or `std::error::Error` (Rattle-friendly).
//!
//! ```
//! use wgpu_rattle::wgsl_parser::parse_module;
//! use wgpu_rattle::wgsl_semantics::{check_module, ScalarType, Type};
//!
//! let module = parse_module(
//!     "@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {}",
//! )
//! .unwrap();
//! let program = check_module(&module).unwrap();
//! assert_eq!(program.functions[0].name, "main");
//! assert_eq!(program.entry_points[0].stage.as_str(), "compute");
//! let t = Type::Vector { size: 3, element: ScalarType::U32 };
//! assert!(program.is_constructible(&t));
//! assert_eq!(program.type_name(&t), "vec3<u32>");
//! ```
//!
//! # What is checked
//!
//! ## Module directives
//!
//! `enable`, `requires` and `diagnostic` directives are parsed (see
//! [`crate::wgsl_parser::ModuleDirective`]) and recorded in
//! [`SemanticProgram::directives`]. Directive syntax and ordering are enforced
//! by the parser; the semantic layer validates names and consistency:
//!
//! * `enable` / `requires` must name a known extension from the extension
//!   registry ([`crate::wgsl_parser::ENABLE_EXTENSIONS`],
//!   [`crate::wgsl_parser::LANGUAGE_EXTENSIONS`]); aliases such as
//!   `dual-source-blending` are accepted and normalized. An unknown name is
//!   [`SemanticErrorKind::UnknownExtension`].
//! * The same extension may not be enabled twice or required twice
//!   ([`SemanticErrorKind::DuplicateExtensionDirective`]).
//! * An extension may not be both enabled and required
//!   ([`SemanticErrorKind::ConflictingExtensionDirectives`]).
//! * A `diagnostic` directive must carry a severity and a valid rule name: one
//!   of the standard rules (`derivative_uniformity`, `subgroup_uniformity`) or
//!   a namespaced `namespace.rule` pair. Invalid ones are
//!   [`SemanticErrorKind::InvalidDiagnosticDirective`]. Diagnostic
//!   directives otherwise have **no effect** on checking (there is no
//!   uniformity analysis).
//!
//! The canonical enabled / required extension names are exposed as
//! [`SemanticProgram::enabled_extensions`] and
//! [`SemanticProgram::required_extensions`]; [`SemanticProgram::is_extension_enabled`]
//! is the query used by [`crate::wgsl_interface`] to gate extension-only
//! built-ins. This layer also rejects extension-only `@builtin(...)` value
//! names (`primitive_index`, `clip_distances`, `global_invocation_index`,
//! `workgroup_index`, the `subgroups` built-ins) with
//! [`SemanticErrorKind::BuiltinRequiresExtension`]
//! when the matching `enable` directive is missing, so the lowering pipeline
//! rejects them even without the separate interface validator. This layer
//! deliberately does **not** gate scalar types (`f16`, `f64`, `i64`, `u64`) on
//! `enable` directives, nor does it enforce extension requirements for other
//! syntax.
//!
//! ## Type model and type resolution
//!
//! [`Type`] models `bool`, `i32`, `u32`, `f16`, `f32`, `f64`, `i64`, `u64`
//! (concrete scalars), `AbstractInt` / `AbstractFloat` (transient expression
//! types), vectors, matrices, fixed-size / runtime-sized / override-sized
//! arrays ([`ArraySize`]), structures ([`Type::Struct`] indexes
//! [`SemanticProgram::structs`]), atomics, pointers with address space and
//! access mode, sampled/depth/multisampled/storage/external textures
//! ([`TextureType`]), samplers, binding arrays, `Void` and an `Error`
//! recovery sentinel.
//!
//! Type specifiers are resolved recursively: aliases (with cycle
//! detection), struct names, array lengths (evaluated as constant integer
//! expressions), vector/matrix element checks, atomic element checks,
//! pointer address-space/access-mode checks, texture and binding-array
//! template arguments. Unresolved or ill-formed types become
//! [`Type::Error`] and produce exactly one diagnostic where possible.
//!
//! Layout: [`SemanticProgram::layout_of`] and [`StructInfo::layout`] compute
//! WGSL `AlignOf` / `SizeOf` for scalars, vectors, matrices, arrays,
//! atomics and structures, including member `@align(n)` / `@size(n)`
//! attributes (power-of-two alignment, size >= natural size). Structural
//! well-formedness is checked: non-empty structs, unique member names,
//! plain host-shareable member types, runtime-sized arrays only as the last
//! member of a struct, no arrays of runtime-sized arrays, no by-value
//! struct cycles, and array elements with creation-fixed footprint.
//!
//! ## Names, scopes and declarations
//!
//! Module scope is a single namespace: structures, aliases, constants,
//! overrides, module-scope variables and functions share it and duplicates
//! are reported. Predeclared names may be shadowed by user declarations.
//! Local scopes follow the WGSL end-of-scope rule: declarations in the same
//! scope (including function parameters and the function body's top-level
//! declarations) must have distinct names, while nested blocks, `for`
//! headers and loop bodies may shadow outer declarations.
//!
//! Module-level `const` / `override` declarations are type-checked and
//! resolved lazily (forward references are allowed; cycles are reported).
//! Module-scope variables are checked for address space, access mode,
//! initializer and store-type rules:
//!
//! * `private`: concrete constructible; optional const/override-expression
//!   initializer.
//! * `workgroup`: concrete plain type with a fixed footprint (outermost
//!   array may be override-sized); no initializer; atomics allowed.
//! * `storage` (`read` default / `read_write`): concrete host-shareable;
//!   no initializer; runtime-sized arrays and atomics allowed (atomics only
//!   with `read_write`).
//! * `uniform`: concrete constructible host-shareable; no initializer.
//! * handle variables (texture / sampler / binding array): implicit handle
//!   address space; no initializer; explicit address space is rejected.
//! * module-scope `var` without an address space must be a handle variable.
//!
//! Function-scope `var` is always in the `function` address space and its
//! type must be concrete and constructible. `let` requires a concrete
//! constructible type or a pointer type. Local `const` may hold an abstract
//! type and must be initialized by a const-expression.
//!
//! ## Expressions and statements
//!
//! * Literals: typed numeric literals, bool literals; unsuffixed integer
//!   literals are `AbstractInt` and unsuffixed floats `AbstractFloat`.
//!   Abstract values are concretized (`i32` / `f32`) where a concrete type
//!   is required; implicit conversions follow WGSL's abstract numeric
//!   conversion rules (`AbstractInt` to integers or floats, `AbstractFloat`
//!   to floats only). Representability of constant abstract values is
//!   checked with a small constant evaluator at binding/argument/return/
//!   assignment sites (`LiteralOutOfRange`).
//! * Unary `-`, `!`, `~`, `*` (pointer dereference) and `&` (address-of a
//!   reference), including reference tracking (address space + access mode)
//!   so that writes through `let` bindings, read-only storage, uniform
//!   memory or handles are rejected.
//! * All binary operators: arithmetic (scalar/vector, mixed vector-scalar
//!   and matrix combinations per the WGSL type rules), comparison/equality
//!   (scalar -> bool, vector -> `vecN<bool>`), logical, bitwise and shift
//!   operators, with abstract-number promotion.
//! * Constructors: scalar conversions, vector constructors (splat, vector
//!   conversion, inferred component type, mixed components), matrix
//!   constructors (matrix copy, column vectors, scalar components, inferred
//!   element type), array constructors (explicit/inferred element type and
//!   count, zero-value form), structure constructors, zero-value
//!   constructors and type-alias constructors.
//! * Calls: user-defined functions (argument count/types, return types,
//!   entry points may not be called, call-graph recursion detection,
//!   `@must_use`), and a substantial builtin subset: scalar/vector
//!   constructors, `bitcast`, `select`, `all`, `any`, `arrayLength`, common
//!   numeric builtins (`abs`, `min`, `max`, `clamp`, `mix`, `step`,
//!   `smoothstep`, `pow`, `sqrt`, trig, `length`, `distance`, `dot`,
//!   `cross`, `normalize`, `reflect`, `refract`, `determinant`, `transpose`,
//!   integer bit operations, packing helpers), atomics, barriers,
//!   `workgroupUniformLoad`, and texture builtins (`textureSample*`,
//!   `textureLoad`, `textureStore`, `textureDimensions`, `textureNum*`,
//!   `textureGather*`).
//! * Built-in `@must_use`: WGSL declares side-effect-free value-returning
//!   builtin functions (and all value constructors) `@must_use`. Calling
//!   one as the entirety of a call statement (`sin(1.0);`,
//!   `vec3<f32>(0.0);`, `textureSample(...);`, ...) is rejected with
//!   [`SemanticErrorKind::MustUseResult`]; using the value (`let x = ...;`,
//!   `_ = ...;`, passing it as an argument, returning it) is accepted.
//!   Builtins that have side effects or no result (the atomic operations,
//!   barriers and `textureStore`) are not must-use, and neither are
//!   user-defined functions without `@must_use`. In particular, following
//!   the WGSL overload annotations, the texture *reading* builtins
//!   (`textureSample*`, `textureLoad`, `textureDimensions`, `textureNum*`,
//!   `textureGather*`), derivatives, `arrayLength` and
//!   `workgroupUniformLoad` are must-use; only the mutating/void texture,
//!   atomic and barrier calls are not.
//! * Member access: struct members, vector swizzles (single-letter
//!   swizzles of references are assignable; multi-letter swizzles are
//!   values). Indexing: vectors, matrices, fixed/runtime arrays with
//!   integer index checks and constant out-of-bounds detection.
//! * Statements: `let`, `var`, `const`, `return`, `if`/`else`, `for`,
//!   `while`, `loop`/`continuing`/`break if`, `break`, `continue`,
//!   `switch`/`case`/`default`, `discard`, `const_assert`, assignments
//!   (simple and compound), `x++` / `x--`, phony `_ = expr`, expression
//!   statements (calls only). Control-flow checks: `break` only in loops
//!   and switches (not directly in `continuing`), `continue` only in loop
//!   bodies (never in `continuing`, and a `switch` does not change the
//!   target), no `return` inside `continuing`, boolean conditions,
//!   non-void functions must return on all paths (conservative analysis),
//!   `discard` only in fragment-reachable functions, and discarded
//!   `@must_use` results (user functions, constructors and built-in
//!   functions) are rejected as call statements.
//!
//! A `switch` statement follows the WGSL rules: the selector and every case
//! selector must be an integer scalar (i32, u32, or an abstract-int
//! expression, which is concretized to the common concrete type; if every
//! selector is abstract the type is i32). Case selector expressions must be
//! const-expressions and are evaluated; their values must be unique across
//! the whole switch, and there must be exactly one `default` selector (a
//! `default`-alone clause or `default` inside a `case` selector list),
//! appearing at most once in each selector list. Each clause body is a
//! separate compound-statement scope and is type-checked in place; WGSL
//! clauses do not fall through, so reaching the end of a clause exits the
//! switch (no trailing `break` is required). Nested switches are supported.
//!
//! ## Entry points
//!
//! `@vertex` / `@fragment` / `@compute` are inspected for: multiple stage
//! attributes, `@workgroup_size` placement/arity/value checks (required on
//! compute, positive constant or override-expression dimensions, total
//! fits in `u32`), compute entry points having no return value, compute
//! parameters being builtins, vertex entry points returning the
//! `@builtin(position) vec4<f32>` output (directly or in a result struct),
//! and fragment return types being `vec4<f32>`, an attributed return type
//! or a struct. Full stage-IO, `@location`/`@builtin`/`@interpolate`
//! compatibility, binding uniqueness and inter-stage matching belong to
//! [`crate::wgsl_interface`]; this module only performs the structural
//! function-level checks listed above.
//!
//! ## Constant evaluation (small internal subset)
//!
//! A compact scalar/vector constant evaluator is used for array lengths,
//! `@workgroup_size` arguments, `const_assert`, `const`/`override`
//! initializer values and abstract-value representability. It supports
//! literals, module/local `const` and module `override` identifiers
//! (resolved lazily, with cycle detection), unary and binary operators on
//! scalars and vectors, scalar/vector constructors, and the builtins
//! `min`, `max`, `clamp`, `abs`, `select`. Full WGSL constant evaluation
//! (matrices, structures, arrays, `bitcast`, all const-functions, exact
//! abstract-float precision, overflow rules) is intentionally delegated to
//! [`crate::wgsl_const_eval`]; this module never calls it (the two modules
//! are independent). Array lengths or workgroup sizes that use a constant
//! function outside this mini evaluator are reported as invalid even
//! though WGSL might accept them; `const` initializers that evaluate to an
//! unsupported value keep `value: None` but are still type-checked.
//!
//! # Assumptions and deliberate omissions
//!
//! * **Module directives**: duplicate `enable` / `requires` entries and an
//!   extension that is both enabled and required are rejected even though the
//!   WGSL spec permits a redundant `enable` directive. Any known extension
//!   name is accepted in either directive even though WGSL's enable-extension
//!   and language-extension name sets are disjoint. Unknown extension names
//!   are rejected (rather than treated as an unsupported implementation
//!   extension). Diagnostic directives are validated but do not filter any
//!   diagnostics. Extension scalar types (`f16`, `f64`, `i64`, `u64`) are not
//!   gated on `enable` directives.
//! * **Override declarations** are approximated by their default
//!   initializer where one exists: an `override` with a default is treated
//!   as its default value for constant evaluation, and override-expression-
//!   ness is not tracked. An `override` without a default evaluates to
//!   `ArraySize::Override` for array lengths and an unknown
//!   `@workgroup_size` dimension (accepted), but cannot be used where a
//!   concrete value is required (constructors, `const_assert`, ...).
//! * **Abstract numeric semantics** follow the WGSL conversion rules but
//!   not every overflow/precision rule: abstract arithmetic uses checked
//!   64-bit integers / f64 in the mini evaluator; concrete integer
//!   arithmetic wraps; representability is checked for constant values the
//!   evaluator can compute. Runtime overflow is irrelevant (WGSL defines
//!   wrapping for concrete integers).
//! * **Const-expression validation is partial**: references to
//!   module-scope variables, `let`/`var` locals, parameters and calls to
//!   user-defined functions are rejected, and texture/derivative/atomic/
//!   barrier/`arrayLength` builtins are rejected in const context. Other
//!   builtin calls are accepted type-wise; if the mini evaluator cannot
//!   fold one, the value is simply unknown. Full const-expression checking
//!   and evaluation is delegated to `wgsl_const_eval`.
//! * **Layout**: sizes/alignments, strides, struct offsets and
//!   `@align`/`@size` are computed. The additional uniform address-space
//!   alignment constraints (16-byte array strides, `uniform_buffer_standard_layout`)
//!   are *not* enforced.
//! * **Return-path analysis** is conservative: `if` with `else` and blocks
//!   are exact; `loop` is treated as always-returning only when it has no
//!   `break`/`break if` and its body always returns; `while` and `for`
//!   never count as always-returning. This may reject a few valid programs
//!   with provably infinite loops but never accepts a falling-off function.
//! * **Swizzle assignment / `pointer_composite_access` extensions** are not
//!   supported: multi-letter swizzles are rvalues and are not assignable;
//!   auto-dereference of pointers for member access is not implemented.
//! * **Entry-point interface rules** are structural only (see above);
//!   stage-use rules such as "workgroup variables only in compute",
//!   "storage read_write not in vertex", interpolation, location/builtin
//!   value/type tables, inter-stage matching and binding attributes belong
//!   to `wgsl_interface`.
//! * **Attribute validation** is limited to attributes with semantic effect
//!   here (`@workgroup_size`, `@must_use`, `@vertex`/`@fragment`/`@compute`,
//!   member `@base` layout attributes `@align`/`@size`, and the
//!   `@builtin(position)`/`@location` tests used by entry-point checks).
//!   `@id` uniqueness, attribute placement on other declarations, and
//!   attribute argument types are not validated.
//! * **Not implemented builtins**: `frexp`, `modf`, `atomicCompareExchangeWeak`,
//!   `atomicStoreMin`/`atomicStoreMax`, subgroup and quad operations,
//!   `bufferView`/`bufferArrayView`; these are reported as `UnknownBuiltin`.
//!   Texture builtin overload checking is approximate: the texture/sampler
//!   kinds and argument counts are checked, coordinate dimensions/offsets
//!   are only loosely validated.
//! * **No uniformity/behavior analysis**, no pipeline-creation rules, no PHI/
//!   pointer alias analysis, no full naga validation. `diagnostic` directives
//!   are validated syntactically but do not change diagnostics; extension
//!   scalar types (`f16`, `f64`, `i64`, `u64`) are accepted whether or not
//!   the matching extension is enabled.
//! * **`switch` case selectors** are evaluated with the small internal
//!   constant evaluator (the same one used for `const_assert` and array
//!   lengths), so a case selector whose value the mini evaluator cannot
//!   compute (for example a `bitcast` in a const-expression) is rejected
//!   with [`SemanticErrorKind::InvalidSwitchCase`] even though WGSL might
//!   accept it. As elsewhere in this module, an `override` with a default
//!   value is approximated as that default value, so it is accepted as a
//!   case selector just like a `const`; an `override` without a default is
//!   rejected.
//! * **Diagnostics**: all recoverable errors are collected (up to
//!   [`MAX_ERRORS`]) and sorted by span start; errors share the same start
//!   offset keep their discovery order. Checking continues after errors to
//!   find more issues, using [`Type::Error`] to suppress cascades.
//!
//! # Rattle
//!
//! This file is written for the Rattle Rust dialect: no closures, no
//! iterator adapters, no `format!`, no `unsafe`, no `unwrap`/`expect`/
//! `panic!`. `Vec`, `String`, `Box`, recursion (bounded by the parser's
//! nesting limit and explicit cycle guards) and plain `while`/`loop` loops
//! with indexing are used.

use crate::wgsl_lexer::{Number, SourcePosition, Span};
use crate::wgsl_parser::{
    canonical_extension_name, find_attribute, is_valid_diagnostic_rule, normalize_extension_name,
    AliasDecl, Attribute, BinaryOp, Block, ConstDecl, Expr, ExprKind, FunctionDecl, Literal, Module,
    ModuleDirective, ModuleDirectiveKind, ModuleItem, OverrideDecl, Scalar, ShaderStage, Statement,
    StatementKind, StructDecl, SwitchCase, SwitchSelector, TemplateArg, Type as AstType, TypeKind,
    UnaryOp, VarDecl,
};

/// Upper bound on the number of diagnostics collected for one module.
///
/// Checking continues after this many errors have been reported, but
/// further errors are dropped. The final error list is never longer than
/// this value.
pub const MAX_ERRORS: usize = 200;

// ===========================================================================
// Type model
// ===========================================================================

/// A scalar type in the semantic type model.
///
/// This mirrors [`crate::wgsl_parser::Scalar`] and adds the two transient
/// abstract numeric types used by WGSL expression typing. Abstract types
/// cannot be written in a type position; they only arise from unsuffixed
/// numeric literals and `const` declarations without a declared type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    Bool,
    I32,
    U32,
    F16,
    F32,
    F64,
    I64,
    U64,
    /// WGSL `AbstractInt` (transient expression type).
    AbstractInt,
    /// WGSL `AbstractFloat` (transient expression type).
    AbstractFloat,
}

impl ScalarType {
    /// Map a parser scalar to its semantic scalar.
    pub fn from_scalar(scalar: Scalar) -> ScalarType {
        match scalar {
            Scalar::Bool => ScalarType::Bool,
            Scalar::I32 => ScalarType::I32,
            Scalar::U32 => ScalarType::U32,
            Scalar::F16 => ScalarType::F16,
            Scalar::F32 => ScalarType::F32,
            Scalar::F64 => ScalarType::F64,
            Scalar::I64 => ScalarType::I64,
            Scalar::U64 => ScalarType::U64,
        }
    }

    /// The WGSL source spelling of a concrete scalar (abstract scalars have
    /// no source spelling and return `"abstract-int"` / `"abstract-float"`).
    pub fn name(self) -> &'static str {
        match self {
            ScalarType::Bool => "bool",
            ScalarType::I32 => "i32",
            ScalarType::U32 => "u32",
            ScalarType::F16 => "f16",
            ScalarType::F32 => "f32",
            ScalarType::F64 => "f64",
            ScalarType::I64 => "i64",
            ScalarType::U64 => "u64",
            ScalarType::AbstractInt => "abstract-int",
            ScalarType::AbstractFloat => "abstract-float",
        }
    }

    /// Whether this is one of the two abstract numeric types.
    pub fn is_abstract(self) -> bool {
        match self {
            ScalarType::AbstractInt | ScalarType::AbstractFloat => true,
            _ => false,
        }
    }

    /// Whether this is a concrete scalar (the complement of
    /// [`ScalarType::is_abstract`]).
    pub fn is_concrete(self) -> bool {
        !self.is_abstract()
    }

    /// Whether this is `AbstractInt`, `i32`, `u32`, `i64` or `u64`.
    pub fn is_integer(self) -> bool {
        match self {
            ScalarType::I32
            | ScalarType::U32
            | ScalarType::I64
            | ScalarType::U64
            | ScalarType::AbstractInt => true,
            _ => false,
        }
    }

    /// Whether this is `AbstractFloat`, `f16`, `f32` or `f64`.
    pub fn is_float(self) -> bool {
        match self {
            ScalarType::F16
            | ScalarType::F32
            | ScalarType::F64
            | ScalarType::AbstractFloat => true,
            _ => false,
        }
    }

    /// Whether this is a numeric scalar (integer or floating point, concrete
    /// or abstract). `bool` is not numeric.
    pub fn is_numeric(self) -> bool {
        self.is_integer() || self.is_float()
    }

    /// Whether this is a signed integer type.
    pub fn is_signed_integer(self) -> bool {
        match self {
            ScalarType::I32 | ScalarType::I64 | ScalarType::AbstractInt => true,
            _ => false,
        }
    }

    /// Whether the unary minus operator is defined for this scalar type:
    /// WGSL supports it for signed integers and floating point types, but
    /// not for `u32`/`u64`/`bool`.
    pub fn is_negatable(self) -> bool {
        self.is_signed_integer() || self.is_float()
    }

    /// Default concretization of an abstract numeric scalar: `AbstractInt`
    /// becomes `i32`, `AbstractFloat` becomes `f32`. Concrete scalars are
    /// returned unchanged.
    pub fn concretize(self) -> ScalarType {
        match self {
            ScalarType::AbstractInt => ScalarType::I32,
            ScalarType::AbstractFloat => ScalarType::F32,
            other => other,
        }
    }

    /// Bit width of a concrete numeric scalar (16, 32 or 64), or `None` for
    /// `bool` and the abstract types.
    pub fn bit_width(self) -> Option<u32> {
        match self {
            ScalarType::F16 => Some(16),
            ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => Some(32),
            ScalarType::F64 | ScalarType::I64 | ScalarType::U64 => Some(64),
            _ => None,
        }
    }

    /// WGSL memory size/alignment of a scalar:
    /// `bool`, `i32`, `u32`, `f32` are 4 bytes; `f16` is 2; `f64`, `i64`,
    /// `u64` are 8. Abstract types have no layout.
    pub fn memory_size(self) -> Option<u32> {
        match self {
            ScalarType::Bool
            | ScalarType::I32
            | ScalarType::U32
            | ScalarType::F32 => Some(4),
            ScalarType::F16 => Some(2),
            ScalarType::F64 | ScalarType::I64 | ScalarType::U64 => Some(8),
            _ => None,
        }
    }
}

/// A WGSL address space.
///
/// The `handle` address space is never written in source; it is inferred for
/// texture, sampler and binding-array variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressSpace {
    Function,
    Private,
    Workgroup,
    Uniform,
    Storage,
    Handle,
}

impl AddressSpace {
    /// Parse an address-space enumerant spelling.
    pub fn from_name(name: &str) -> Option<AddressSpace> {
        match name {
            "function" => Some(AddressSpace::Function),
            "private" => Some(AddressSpace::Private),
            "workgroup" => Some(AddressSpace::Workgroup),
            "uniform" => Some(AddressSpace::Uniform),
            "storage" => Some(AddressSpace::Storage),
            "handle" => Some(AddressSpace::Handle),
            _ => None,
        }
    }

    /// The source spelling of the address space.
    pub fn name(self) -> &'static str {
        match self {
            AddressSpace::Function => "function",
            AddressSpace::Private => "private",
            AddressSpace::Workgroup => "workgroup",
            AddressSpace::Uniform => "uniform",
            AddressSpace::Storage => "storage",
            AddressSpace::Handle => "handle",
        }
    }

    /// The default access mode for this address space (WGSL table): `read`
    /// for `uniform`, `storage` and `handle`; `read_write` for `function`,
    /// `private` and `workgroup`.
    pub fn default_access_mode(self) -> AccessMode {
        match self {
            AddressSpace::Function
            | AddressSpace::Private
            | AddressSpace::Workgroup => AccessMode::ReadWrite,
            AddressSpace::Uniform | AddressSpace::Storage | AddressSpace::Handle => {
                AccessMode::Read
            }
        }
    }
}

/// A WGSL access mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessMode {
    Read,
    Write,
    ReadWrite,
}

impl AccessMode {
    /// Parse an access-mode enumerant spelling.
    pub fn from_name(name: &str) -> Option<AccessMode> {
        match name {
            "read" => Some(AccessMode::Read),
            "write" => Some(AccessMode::Write),
            "read_write" => Some(AccessMode::ReadWrite),
            _ => None,
        }
    }

    /// The source spelling of the access mode.
    pub fn name(self) -> &'static str {
        match self {
            AccessMode::Read => "read",
            AccessMode::Write => "write",
            AccessMode::ReadWrite => "read_write",
        }
    }

    /// Whether this access mode permits reads.
    pub fn allows_read(self) -> bool {
        match self {
            AccessMode::Read | AccessMode::ReadWrite => true,
            AccessMode::Write => false,
        }
    }

    /// Whether this access mode permits writes.
    pub fn allows_write(self) -> bool {
        match self {
            AccessMode::Write | AccessMode::ReadWrite => true,
            AccessMode::Read => false,
        }
    }
}

/// The size specification of an array type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArraySize {
    /// A fixed-size array whose element count was evaluated to `n > 0`.
    Fixed(u32),
    /// A fixed-size array whose element count is an override-expression (or
    /// a constant expression this checker's mini evaluator could not fold)
    /// with no known static value. Such an array has a fixed footprint but
    /// not a creation-fixed footprint; WGSL only allows it as (part of) a
    /// workgroup variable's store type.
    Override,
    /// A runtime-sized array (`array<T>`), only valid in the storage address
    /// space (directly or as the last member of a storage struct).
    Runtime,
}

/// The kind of a texture type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureKind {
    /// Sampled texture (`texture_2d<f32>`, `texture_cube<f32>`, ...).
    Sampled,
    /// Depth texture (`texture_depth_2d`, ...).
    Depth,
    /// Multisampled sampled texture (`texture_multisampled_2d<f32>`).
    Multisampled,
    /// Multisampled depth texture (`texture_depth_multisampled_2d`).
    DepthMultisampled,
    /// Storage texture (`texture_storage_2d<rgba8unorm, write>`).
    Storage,
    /// External texture (`texture_external`).
    External,
}

/// A resolved texture type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextureType {
    /// The texture type-generator spelling, e.g. `texture_2d`.
    pub name: String,
    /// Which family of texture this is.
    pub kind: TextureKind,
    /// For sampled/multisampled textures: the sampled texel scalar type
    /// (`f32`, `i32`, `u32`; extension `f16` is accepted too). `None` for
    /// depth, storage and external textures.
    pub texel: Option<ScalarType>,
    /// For storage textures: the texel format spelling (`rgba8unorm`, ...).
    pub format: Option<String>,
    /// For storage textures: the access mode (`read`, `write`,
    /// `read_write`).
    pub access: Option<AccessMode>,
}

impl TextureType {
    /// Whether this is a storage texture.
    pub fn is_storage(&self) -> bool {
        self.kind == TextureKind::Storage
    }

    /// Whether this is a depth texture (including multisampled depth).
    pub fn is_depth(&self) -> bool {
        self.kind == TextureKind::Depth || self.kind == TextureKind::DepthMultisampled
    }

    /// Whether this is a multisampled texture.
    pub fn is_multisampled(&self) -> bool {
        self.kind == TextureKind::Multisampled || self.kind == TextureKind::DepthMultisampled
    }

    /// Whether this texture is arrayed (`texture_2d_array`, `cube_array`,
    /// `texture_depth_2d_array`, ...).
    pub fn is_array(&self) -> bool {
        str_contains(self.name.as_str(), "array")
    }
}

/// A sampler type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerType {
    /// `sampler`.
    Sampler,
    /// `sampler_comparison`.
    Comparison,
}

impl SamplerType {
    /// The source spelling.
    pub fn name(self) -> &'static str {
        match self {
            SamplerType::Sampler => "sampler",
            SamplerType::Comparison => "sampler_comparison",
        }
    }
}

/// A resolved WGSL type.
///
/// `Type::Struct(usize)` indexes [`SemanticProgram::structs`]. `Error` is a
/// recovery sentinel that is never produced for a valid program; type
/// checking suppresses follow-up diagnostics involving it. `Void` is the
/// result type of functions without a return type (and never appears in a
/// declaration's store type).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    Scalar(ScalarType),
    Vector {
        size: u8,
        element: ScalarType,
    },
    Matrix {
        columns: u8,
        rows: u8,
        element: ScalarType,
    },
    Array {
        element: Box<Type>,
        size: ArraySize,
    },
    /// A structure type; the index refers to [`SemanticProgram::structs`].
    Struct(usize),
    Atomic(ScalarType),
    Pointer {
        address_space: AddressSpace,
        target: Box<Type>,
        access: AccessMode,
    },
    Texture(TextureType),
    Sampler(SamplerType),
    BindingArray {
        element: Box<Type>,
        size: ArraySize,
    },
    /// The result type of a function without a return type.
    Void,
    /// Error-recovery sentinel.
    Error,
}

impl Type {
    /// A convenience constructor for a scalar type.
    pub fn scalar(scalar: ScalarType) -> Type {
        Type::Scalar(scalar)
    }

    /// The `bool` type.
    pub fn bool_type() -> Type {
        Type::Scalar(ScalarType::Bool)
    }

    /// Whether this is the error-recovery sentinel.
    pub fn is_error(&self) -> bool {
        match self {
            Type::Error => true,
            _ => false,
        }
    }

    /// Whether this is `Void`.
    pub fn is_void(&self) -> bool {
        match self {
            Type::Void => true,
            _ => false,
        }
    }

    /// Whether this type is or contains an abstract numeric type.
    pub fn is_abstract(&self) -> bool {
        match self {
            Type::Scalar(s) => s.is_abstract(),
            Type::Vector { element, .. } => element.is_abstract(),
            Type::Matrix { element, .. } => element.is_abstract(),
            Type::Array { element, .. } => element.is_abstract(),
            Type::BindingArray { element, .. } => element.is_abstract(),
            _ => false,
        }
    }

    /// Whether this type is concrete (does not contain abstract numerics).
    pub fn is_concrete(&self) -> bool {
        !self.is_abstract()
    }

    /// Whether this is a handle type (texture, sampler or binding array).
    /// Handle variables live in the implicit `handle` address space.
    pub fn is_handle(&self) -> bool {
        match self {
            Type::Texture(_) | Type::Sampler(_) | Type::BindingArray { .. } => true,
            _ => false,
        }
    }

    /// Whether this is a plain numeric scalar (`bool` excluded).
    pub fn is_numeric_scalar(&self) -> bool {
        match self {
            Type::Scalar(s) => s.is_numeric(),
            _ => false,
        }
    }

    /// For a scalar or vector, return `(component_count, scalar_kind)` where
    /// a scalar has component count 1.
    pub fn scalar_shape(&self) -> Option<(u8, ScalarType)> {
        match self {
            Type::Scalar(s) => Some((1, *s)),
            Type::Vector { size, element } => Some((*size, *element)),
            _ => None,
        }
    }

    /// The scalar element type of a scalar, vector or matrix.
    pub fn element_scalar(&self) -> Option<ScalarType> {
        match self {
            Type::Scalar(s) => Some(*s),
            Type::Vector { element, .. } => Some(*element),
            Type::Matrix { element, .. } => Some(*element),
            Type::Atomic(s) => Some(*s),
            _ => None,
        }
    }
}

// ===========================================================================
// Errors
// ===========================================================================

/// The category of a [`SemanticError`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SemanticErrorKind {
    /// Two declarations with the same name in the same scope (module scope,
    /// structure members, parameters, a block's locals).
    DuplicateDeclaration,
    /// An expression identifier that does not resolve to any visible
    /// declaration.
    UnknownIdentifier,
    /// A type name that does not resolve to a predeclared, struct or alias
    /// type.
    UnknownType,
    /// A call to an unknown function or constructor.
    UnknownFunction,
    /// A known WGSL builtin that this checker does not implement.
    UnknownBuiltin,
    /// A structure member or vector swizzle that does not exist.
    UnknownMember,
    /// Calling an expression that is not a function or type constructor.
    NotCallable,
    /// Indexing a type that is not a vector, matrix or array.
    NotIndexable,
    /// Applying unary `*` to a non-pointer value.
    NotDereferenceable,
    /// Applying unary `&` to a value that is not a reference.
    AddressOfNonReference,
    /// The left-hand side of a simple or compound assignment is not a
    /// writable reference, or its type is not constructible.
    InvalidAssignmentTarget,
    /// The target of `++` / `--` is not a writable integer scalar reference.
    InvalidIncrementTarget,
    /// Writing through a read-only reference (uniform, read-only storage,
    /// handle, or a non-writable place).
    ImmutableAssignment,
    /// An operator applied to operand types it is not defined for.
    InvalidOperand,
    /// A value of one type was used where an incompatible type was expected.
    TypeMismatch,
    /// A constant abstract value cannot be represented in the target type
    /// (e.g. `let x: u32 = -1;` or `let y: i32 = 2147483648;`).
    LiteralOutOfRange,
    /// Invalid constructor conversion or component list.
    InvalidConversion,
    /// Wrong number of arguments in a call or constructor.
    InvalidArgumentCount,
    /// Malformed or unexpected template arguments.
    InvalidTemplateArguments,
    /// An otherwise invalid type specifier or type usage.
    InvalidType,
    /// A name or construct used as a value where it has no value.
    InvalidExpression,
    /// An expression statement that is not a function call.
    InvalidExpressionStatement,
    /// Invalid right-hand side of a phony assignment `_ = expr;`.
    InvalidPhonyAssignment,
    /// An array length that is missing, non-constant, non-integer or not
    /// greater than zero, or cannot be evaluated.
    InvalidArrayLength,
    /// An unknown address space, or one that is not allowed in this scope.
    InvalidAddressSpace,
    /// An unknown access mode, or one that is not allowed for this address
    /// space.
    InvalidAccessMode,
    /// A type or initializer that is not allowed in the chosen address space
    /// (e.g. an initializer on a storage variable, an atomic in read-only
    /// storage, an override-sized array outside workgroup memory).
    InvalidAddressSpaceUse,
    /// A malformed or misplaced attribute (`@workgroup_size`, `@must_use`),
    /// or an invalid `@align`/`@size` layout attribute.
    InvalidAttribute,
    /// A structure member type that is not allowed.
    InvalidStructMember,
    /// A wrong entry-point return type.
    InvalidEntryPointResult,
    /// A wrong entry-point parameter type or missing IO attribute.
    InvalidEntryPointParameter,
    /// A vertex entry point does not return the position builtin.
    MissingVertexPosition,
    /// A compute entry point has no `@workgroup_size` attribute.
    MissingWorkgroupSize,
    /// A `@workgroup_size` argument is invalid or not evaluable.
    InvalidWorkgroupSize,
    /// More than one `@vertex`/`@fragment`/`@compute` attribute on one
    /// function.
    MultipleStageAttributes,
    /// A non-void function has a control-flow path that does not return.
    MissingReturn,
    /// `return;` in a function that has a return type.
    MissingReturnValue,
    /// `return expr;` in a function that has no return type.
    UnexpectedReturnValue,
    /// The return expression type does not match the function result type.
    ReturnTypeMismatch,
    /// A `return` statement appears inside a `continuing` block (or for-loop
    /// update clause, which behaves like one).
    ReturnInContinuing,
    /// `break` outside any loop or `switch`.
    BreakOutsideLoop,
    /// `continue` outside any loop.
    ContinueOutsideLoop,
    /// A `break` that would exit a loop's `continuing` block (use `break if`
    /// instead). A `break` inside a `switch` nested in the `continuing` block
    /// only exits that `switch` and is allowed.
    InvalidBreak,
    /// `continue` targeting the enclosing loop from inside its `continuing`
    /// block.
    InvalidContinue,
    /// A `switch` selector expression is not an integer scalar (`i32`, `u32`
    /// or an abstract-integer expression).
    InvalidSwitchSelector,
    /// A `switch` case selector is not a constant integer expression of the
    /// selector's concrete type, cannot be evaluated, or is structurally
    /// malformed.
    InvalidSwitchCase,
    /// Two `switch` case selector expressions evaluate to the same value.
    DuplicateSwitchCase,
    /// A `switch` statement has no `default` selector (`default`-alone clause
    /// or `default` in a `case` selector list).
    MissingSwitchDefault,
    /// A `switch` has more than one `default` selector (whether in one
    /// selector list or across clauses).
    DuplicateSwitchDefault,
    /// A condition (if/while/for/break if) or `const_assert` expression is
    /// not `bool`.
    NonBoolCondition,
    /// A cycle in the user-function call graph.
    RecursiveFunction,
    /// An entry point is called by a function.
    CallEntryPoint,
    /// A cycle in aliases or by-value structure containment.
    CyclicType,
    /// A cycle in `const`/`override` initializers.
    CyclicConstant,
    /// A non-const expression used in a const context.
    NonConstExpression,
    /// A constant expression that overflows, divides by zero, or is
    /// otherwise not evaluable.
    InvalidConstantExpression,
    /// A declaration that requires a type or an initializer has neither
    /// (`var`, `override`).
    MissingInitializer,
    /// `const_assert expr;` evaluated to `false`.
    ConstAssertFailed,
    /// An index expression does not have an integer scalar type.
    InvalidIndexType,
    /// A vector swizzle is malformed or out of range.
    InvalidSwizzle,
    /// A constant index is out of range for the indexed vector/matrix/array.
    IndexOutOfBounds,
    /// A type that must be concrete and constructible is not.
    NotConstructible,
    /// A type that must be host-shareable (storage/uniform buffer) is not.
    NotHostShareable,
    /// The result of a `@must_use` function, constructor or builtin call
    /// was discarded as the entirety of a call statement.
    MustUseResult,
    /// `discard` appears in a function reachable from a non-fragment entry
    /// point.
    DiscardOutsideFragment,
    /// An `enable` / `requires` module directive names an extension that is
    /// not in the known extension table.
    UnknownExtension,
    /// The same extension is enabled (or required) by more than one
    /// directive.
    DuplicateExtensionDirective,
    /// The same extension appears in both an `enable` and a `requires`
    /// directive.
    ConflictingExtensionDirectives,
    /// A `diagnostic` directive has an invalid shape (for example a missing
    /// severity) or names an unknown diagnostic rule.
    InvalidDiagnosticDirective,
    /// An `@builtin(...)` value name requires a language extension that no
    /// `enable` directive in the module enables (for example
    /// `@builtin(primitive_index)` without `enable primitive_index;`).
    BuiltinRequiresExtension,
}

/// A semantic error with a source span.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SemanticError {
    /// The category of the error.
    pub kind: SemanticErrorKind,
    /// A human-readable description.
    pub message: String,
    /// Byte span of the offending source text.
    pub span: Span,
}

impl SemanticError {
    /// Construct an error from a kind, message and span.
    pub fn new(kind: SemanticErrorKind, message: &str, span: Span) -> SemanticError {
        SemanticError {
            kind,
            message: copy_text(message),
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

    /// The source text covered by the error span.
    pub fn text<'a>(&self, source: &'a str) -> &'a str {
        self.span.text(source)
    }
}

// ===========================================================================
// Resolved program information
// ===========================================================================

/// WGSL memory layout of a type: size, alignment and (for arrays) element
/// stride. `size` is `None` for runtime-sized or override-sized arrays and
/// for structures ending in a runtime-sized array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TypeLayout {
    /// `SizeOf(T)`, when statically known.
    pub size: Option<u32>,
    /// `AlignOf(T)`.
    pub align: u32,
    /// For array types, `StrideOf(array)`: the element stride. `None` for
    /// non-array types and for arrays whose element size is unknown.
    pub stride: Option<u32>,
}

/// A resolved structure member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructMemberInfo {
    /// Member name.
    pub name: String,
    /// Span of the member name.
    pub span: Span,
    /// Resolved member type.
    pub ty: Type,
    /// Byte offset from the start of the structure, when layout was
    /// computed.
    pub offset: Option<u32>,
    /// Effective member size (`@size(n)` or `SizeOf(ty)`), when known.
    pub size: Option<u32>,
    /// Effective member alignment (`@align(n)` or `AlignOf(ty)`), when
    /// known.
    pub align: Option<u32>,
}

/// A resolved structure type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructInfo {
    /// Structure name.
    pub name: String,
    /// Span of the whole declaration.
    pub span: Span,
    /// Members in declaration order.
    pub members: Vec<StructMemberInfo>,
    /// Structure layout, when all member types are layoutable and no
    /// layout/type error was found. `layout.size` is `None` for a structure
    /// whose last member is a runtime-sized array.
    pub layout: Option<TypeLayout>,
}

/// A resolved type alias.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasInfo {
    /// Alias name.
    pub name: String,
    /// Span of the whole declaration.
    pub span: Span,
    /// The resolved target type.
    pub ty: Type,
}

/// A resolved module-scope `var` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalInfo {
    /// Variable name.
    pub name: String,
    /// Span of the whole declaration.
    pub span: Span,
    /// Resolved store type.
    pub ty: Type,
    /// Resolved address space (`private`, `workgroup`, `uniform`, `storage`
    /// or implicit `handle`).
    pub address_space: AddressSpace,
    /// Resolved access mode (the address space default unless explicitly
    /// specified for storage).
    pub access_mode: AccessMode,
    /// Whether the declaration had an initializer expression.
    pub has_initializer: bool,
}

/// The value of a scalar/vector constant, as computed by this module's mini
/// constant evaluator. Used for [`ConstInfo::value`],
/// [`OverrideInfo::default_value`] and abstract-value representability
/// checks. Full constant evaluation is provided by
/// [`crate::wgsl_const_eval`].
#[derive(Clone, Debug, PartialEq)]
pub enum ConstValue {
    Bool(bool),
    AbstractInt(i64),
    AbstractFloat(f64),
    I32(i32),
    U32(u32),
    F16(u16),
    F32(f32),
    F64(f64),
    I64(i64),
    U64(u64),
    /// A vector constant, element-wise (scalars or nested vectors do not
    /// occur in valid programs).
    Vector(Vec<ConstValue>),
}

impl ConstValue {
    /// The value as an integer, if it is an integer scalar that fits in
    /// `i64` (abstract and concrete integer values are both accepted).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            ConstValue::AbstractInt(v) => Some(*v),
            ConstValue::I32(v) => Some(*v as i64),
            ConstValue::U32(v) => Some(*v as i64),
            ConstValue::I64(v) => Some(*v),
            ConstValue::U64(v) => {
                if *v <= i64::MAX as u64 {
                    Some(*v as i64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// The value as an `f64`, if it is a numeric scalar.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ConstValue::AbstractInt(v) => Some(*v as f64),
            ConstValue::AbstractFloat(v) => Some(*v),
            ConstValue::I32(v) => Some(*v as f64),
            ConstValue::U32(v) => Some(*v as f64),
            ConstValue::I64(v) => Some(*v as f64),
            ConstValue::U64(v) => Some(*v as f64),
            ConstValue::F16(v) => Some(crate::wgsl_lexer::F16::from_bits(*v).to_f64()),
            ConstValue::F32(v) => Some(*v as f64),
            ConstValue::F64(v) => Some(*v),
            _ => None,
        }
    }

    /// Whether this is a boolean value.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            ConstValue::Bool(v) => Some(*v),
            _ => None,
        }
    }
}

/// A resolved module-scope `const` declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstInfo {
    /// Constant name.
    pub name: String,
    /// Span of the whole declaration.
    pub span: Span,
    /// Effective type. May be abstract (`AbstractInt`/`AbstractFloat`, or a
    /// vector/matrix/array containing them) when no explicit type was
    /// written.
    pub ty: Type,
    /// Evaluated value, when the mini evaluator could fold the initializer.
    pub value: Option<ConstValue>,
}

/// A resolved module-scope `override` declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct OverrideInfo {
    /// Override name.
    pub name: String,
    /// Span of the whole declaration.
    pub span: Span,
    /// Resolved concrete scalar type.
    pub ty: Type,
    /// The evaluated default value, when an initializer was present and
    /// could be folded to a concrete scalar.
    pub default_value: Option<ConstValue>,
    /// Whether an initializer expression was present.
    pub has_initializer: bool,
}

/// A resolved function parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamInfo {
    /// Parameter name.
    pub name: String,
    /// Span of the parameter name.
    pub span: Span,
    /// Resolved parameter type.
    pub ty: Type,
}

/// A resolved user-defined function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionInfo {
    /// Function name.
    pub name: String,
    /// Span of the whole declaration.
    pub span: Span,
    /// Shader stage for entry points; `None` for helper functions.
    pub stage: Option<ShaderStage>,
    /// Parameters in declaration order.
    pub params: Vec<ParamInfo>,
    /// Return type; `None` for a function without `-> T`.
    pub result: Option<Type>,
    /// Evaluated `@workgroup_size(x, y, z)`, when the function is a compute
    /// entry point and all dimensions were statically known.
    pub workgroup_size: Option<[u32; 3]>,
    /// Whether a `@workgroup_size` attribute was present (its value may
    /// still be unknown when it depends on an override without a default).
    pub has_workgroup_size_attr: bool,
    /// Whether the function carries `@must_use`.
    pub must_use: bool,
}

/// A resolved entry point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryPointInfo {
    /// Entry point function name.
    pub name: String,
    /// Index into [`SemanticProgram::functions`].
    pub function_index: usize,
    /// Shader stage.
    pub stage: ShaderStage,
    /// Evaluated workgroup size for compute entry points, when known.
    pub workgroup_size: Option<[u32; 3]>,
    /// Span of the whole function declaration.
    pub span: Span,
}

/// The result of successfully checking a WGSL module.
///
/// All vectors are in declaration order. `functions` includes helper
/// functions and entry points; `entry_points` lists the entry points in
/// function order.
#[derive(Clone, Debug, PartialEq)]
pub struct SemanticProgram {
    /// Module directives (`enable`, `requires`, `diagnostic`) in source order.
    pub directives: Vec<ModuleDirective>,
    /// Canonical names of the extensions enabled by `enable` directives, in
    /// directive order (aliases normalized, duplicates already rejected).
    pub enabled_extensions: Vec<String>,
    /// Canonical names of the extensions named by `requires` directives, in
    /// directive order (aliases normalized).
    pub required_extensions: Vec<String>,
    pub structs: Vec<StructInfo>,
    pub aliases: Vec<AliasInfo>,
    pub globals: Vec<GlobalInfo>,
    pub constants: Vec<ConstInfo>,
    pub overrides: Vec<OverrideInfo>,
    pub functions: Vec<FunctionInfo>,
    pub entry_points: Vec<EntryPointInfo>,
}

impl SemanticProgram {
    /// Type-check a parsed module.
    ///
    /// On success returns the resolved [`SemanticProgram`]. On failure
    /// returns all collected [`SemanticError`]s sorted by span start.
    pub fn check(module: &Module) -> Result<SemanticProgram, Vec<SemanticError>> {
        let mut checker = Checker::new(module);
        checker.run();
        if checker.errors.len() == 0 {
            return Ok(checker.into_program());
        }
        Err(checker.errors)
    }

    /// Whether an `enable` directive in this module enables `name`.
    ///
    /// Aliases are accepted on both sides (`enable dual-source-blending;`
    /// enables queries for `dual_source_blending`).
    pub fn is_extension_enabled(&self, name: &str) -> bool {
        let wanted = normalize_extension_name(name);
        let mut i = 0;
        while i < self.enabled_extensions.len() {
            if normalize_extension_name(self.enabled_extensions[i].as_str()) == wanted {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Whether a `requires` directive in this module names `name`.
    pub fn is_extension_required(&self, name: &str) -> bool {
        let wanted = normalize_extension_name(name);
        let mut i = 0;
        while i < self.required_extensions.len() {
            if normalize_extension_name(self.required_extensions[i].as_str()) == wanted {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Find a structure by name.
    pub fn struct_by_name(&self, name: &str) -> Option<&StructInfo> {
        let mut i: usize = 0;
        while i < self.structs.len() {
            if self.structs[i].name.as_str() == name {
                return Some(&self.structs[i]);
            }
            i += 1;
        }
        None
    }

    /// Find an alias by name.
    pub fn alias_by_name(&self, name: &str) -> Option<&AliasInfo> {
        let mut i: usize = 0;
        while i < self.aliases.len() {
            if self.aliases[i].name.as_str() == name {
                return Some(&self.aliases[i]);
            }
            i += 1;
        }
        None
    }

    /// Find a module-scope variable by name.
    pub fn global_by_name(&self, name: &str) -> Option<&GlobalInfo> {
        let mut i: usize = 0;
        while i < self.globals.len() {
            if self.globals[i].name.as_str() == name {
                return Some(&self.globals[i]);
            }
            i += 1;
        }
        None
    }

    /// Find a module-scope constant by name.
    pub fn const_by_name(&self, name: &str) -> Option<&ConstInfo> {
        let mut i: usize = 0;
        while i < self.constants.len() {
            if self.constants[i].name.as_str() == name {
                return Some(&self.constants[i]);
            }
            i += 1;
        }
        None
    }

    /// Find a module-scope override by name.
    pub fn override_by_name(&self, name: &str) -> Option<&OverrideInfo> {
        let mut i: usize = 0;
        while i < self.overrides.len() {
            if self.overrides[i].name.as_str() == name {
                return Some(&self.overrides[i]);
            }
            i += 1;
        }
        None
    }

    /// Find a function by name.
    pub fn function_by_name(&self, name: &str) -> Option<&FunctionInfo> {
        let mut i: usize = 0;
        while i < self.functions.len() {
            if self.functions[i].name.as_str() == name {
                return Some(&self.functions[i]);
            }
            i += 1;
        }
        None
    }

    /// Find an entry point by name.
    pub fn entry_point_by_name(&self, name: &str) -> Option<&EntryPointInfo> {
        let mut i: usize = 0;
        while i < self.entry_points.len() {
            if self.entry_points[i].name.as_str() == name {
                return Some(&self.entry_points[i]);
            }
            i += 1;
        }
        None
    }

    /// Render a resolved type using WGSL-like spelling. Structure names are
    /// taken from `self.structs`.
    pub fn type_name(&self, ty: &Type) -> String {
        let mut out = String::new();
        append_type_name(&mut out, ty, &self.structs);
        out
    }

    /// The WGSL memory layout of `ty`, or `None` if the type has no
    /// computable layout (handle, pointer, void, unresolved type, cycle, or
    /// a structure whose layout failed).
    pub fn layout_of(&self, ty: &Type) -> Option<TypeLayout> {
        type_layout(ty, &self.structs)
    }

    /// Whether `ty` is a constructible type in the WGSL sense (concrete or
    /// abstract): scalars, vectors, matrices, fixed-size arrays with
    /// creation-fixed footprint and constructible elements, and structures
    /// whose members are constructible. Atomics, runtime/override-sized
    /// arrays, pointers, handles, `Void` and `Error` are not (the error
    /// sentinel is treated as constructible to suppress cascades).
    pub fn is_constructible(&self, ty: &Type) -> bool {
        type_is_constructible(ty, &self.structs)
    }

    /// Whether `ty` is a host-shareable type: numeric scalars/vectors,
    /// matrices, atomics, arrays with host-shareable elements (fixed with
    /// creation-fixed footprint, or runtime-sized) and structures whose
    /// members are host-shareable. `bool` is not host-shareable.
    pub fn is_host_shareable(&self, ty: &Type) -> bool {
        type_is_host_shareable(ty, &self.structs)
    }

    /// Whether `ty` has a creation-fixed footprint: no runtime-sized or
    /// override-sized arrays anywhere in the type.
    pub fn is_creation_fixed(&self, ty: &Type) -> bool {
        type_is_creation_fixed(ty, &self.structs)
    }

    /// Whether `ty` has a fixed footprint: all sizes are known at pipeline
    /// creation time (fixed and override-sized arrays are allowed;
    /// runtime-sized arrays are not).
    pub fn is_fixed_footprint(&self, ty: &Type) -> bool {
        type_is_fixed_footprint(ty, &self.structs)
    }
}

/// Type-check a parsed WGSL module. Free-function form of
/// [`SemanticProgram::check`].
pub fn check_module(module: &Module) -> Result<SemanticProgram, Vec<SemanticError>> {
    SemanticProgram::check(module)
}

// ===========================================================================
// Small text / number helpers (Rattle has no `format!`)
// ===========================================================================

fn copy_text(text: &str) -> String {
    let mut owned = String::new();
    owned.push_str(text);
    owned
}

fn append_u32(out: &mut String, value: u32) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut digits: [u8; 10] = [0; 10];
    let mut count: usize = 0;
    let mut v = value;
    while v > 0 {
        digits[count] = b'0' + (v % 10) as u8;
        count += 1;
        v /= 10;
    }
    let mut i = count;
    while i > 0 {
        i -= 1;
        out.push(digits[i] as char);
    }
}

fn append_usize(out: &mut String, value: usize) {
    if value > u32::MAX as usize {
        let hi = (value >> 32) as u32;
        let lo = (value & 0xFFFF_FFFF) as u32;
        append_u32(out, hi);
        // zero-pad the low word, but do not emit leading zeros for small
        // values (handled below).
        let mut low = String::new();
        append_u32(&mut low, lo);
        let mut pad = low.len();
        while pad < 10 {
            out.push('0');
            pad += 1;
        }
        out.push_str(low.as_str());
    } else {
        append_u32(out, value as u32);
    }
}

fn append_i64(out: &mut String, value: i64) {
    if value < 0 {
        out.push('-');
        if value == i64::MIN {
            out.push_str("9223372036854775808");
            return;
        }
        append_u32(out, (-value) as u32);
    } else {
        append_u32(out, value as u32);
    }
}

/// Build a message from a prefix, a name and a suffix.
fn named(prefix: &str, name: &str, suffix: &str) -> String {
    let mut out = String::new();
    out.push_str(prefix);
    out.push_str(name);
    out.push_str(suffix);
    out
}

/// Quote a name with backticks.
fn quoted(name: &str) -> String {
    let mut out = String::new();
    out.push('`');
    out.push_str(name);
    out.push('`');
    out
}

fn str_starts_with(text: &str, prefix: &str) -> bool {
    let bytes = text.as_bytes();
    let p = prefix.as_bytes();
    if p.len() > bytes.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < p.len() {
        if bytes[i] != p[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn str_ends_with(text: &str, suffix: &str) -> bool {
    let bytes = text.as_bytes();
    let s = suffix.as_bytes();
    if s.len() > bytes.len() {
        return false;
    }
    let start = bytes.len() - s.len();
    let mut i: usize = 0;
    while i < s.len() {
        if bytes[start + i] != s[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn str_contains(text: &str, part: &str) -> bool {
    let bytes = text.as_bytes();
    let p = part.as_bytes();
    if p.len() == 0 {
        return true;
    }
    if p.len() > bytes.len() {
        return false;
    }
    let limit = bytes.len() - p.len();
    let mut start: usize = 0;
    while start <= limit {
        let mut i: usize = 0;
        let mut ok = true;
        while i < p.len() {
            if bytes[start + i] != p[i] {
                ok = false;
                break;
            }
            i += 1;
        }
        if ok {
            return true;
        }
        start += 1;
    }
    false
}

// ===========================================================================
// Type-name rendering
// ===========================================================================

fn append_type_name(out: &mut String, ty: &Type, structs: &[StructInfo]) {
    match ty {
        Type::Scalar(s) => out.push_str(s.name()),
        Type::Vector { size, element } => {
            out.push_str("vec");
            append_u32(out, *size as u32);
            out.push('<');
            out.push_str(element.name());
            out.push('>');
        }
        Type::Matrix {
            columns,
            rows,
            element,
        } => {
            out.push_str("mat");
            append_u32(out, *columns as u32);
            out.push('x');
            append_u32(out, *rows as u32);
            out.push('<');
            out.push_str(element.name());
            out.push('>');
        }
        Type::Array { element, size } => {
            out.push_str("array<");
            append_type_name(out, element, structs);
            match size {
                ArraySize::Fixed(n) => {
                    out.push_str(", ");
                    append_u32(out, *n);
                }
                ArraySize::Runtime | ArraySize::Override => {}
            }
            out.push('>');
        }
        Type::Struct(id) => {
            if *id < structs.len() {
                out.push_str(structs[*id].name.as_str());
            } else {
                out.push_str("<unresolved struct>");
            }
        }
        Type::Atomic(s) => {
            out.push_str("atomic<");
            out.push_str(s.name());
            out.push('>');
        }
        Type::Pointer {
            address_space,
            target,
            access,
        } => {
            out.push_str("ptr<");
            out.push_str(address_space.name());
            out.push_str(", ");
            append_type_name(out, target, structs);
            out.push_str(", ");
            out.push_str(access.name());
            out.push('>');
        }
        Type::Texture(t) => {
            out.push_str(t.name.as_str());
            if t.kind == TextureKind::Sampled || t.kind == TextureKind::Multisampled {
                if let Some(texel) = t.texel {
                    out.push('<');
                    out.push_str(texel.name());
                    out.push('>');
                }
            } else if t.kind == TextureKind::Storage {
                out.push('<');
                if let Some(format) = &t.format {
                    out.push_str(format.as_str());
                } else {
                    out.push_str("?");
                }
                out.push_str(", ");
                if let Some(access) = t.access {
                    out.push_str(access.name());
                } else {
                    out.push_str("?");
                }
                out.push('>');
            }
        }
        Type::Sampler(s) => out.push_str(s.name()),
        Type::BindingArray { element, size } => {
            out.push_str("binding_array<");
            append_type_name(out, element, structs);
            match size {
                ArraySize::Fixed(n) => {
                    out.push_str(", ");
                    append_u32(out, *n);
                }
                ArraySize::Runtime | ArraySize::Override => {}
            }
            out.push('>');
        }
        Type::Void => out.push_str("void"),
        Type::Error => out.push_str("<error>"),
    }
}

// ===========================================================================
// Type predicates and layout
// ===========================================================================

fn is_power_of_two_u32(value: u32) -> bool {
    value != 0 && (value & (value - 1)) == 0
}

fn round_up_u32(value: u32, align: u32) -> Option<u32> {
    if align == 0 {
        return None;
    }
    let v = value as u64;
    let a = align as u64;
    let r = ((v + a - 1) / a) * a;
    if r <= u32::MAX as u64 {
        Some(r as u32)
    } else {
        None
    }
}

fn append_vec_layout(out: &mut String, name: &str, align: u32, size: u32) {
    out.push_str(name);
    out.push_str(" align=");
    append_u32(out, align);
    out.push_str(" size=");
    append_u32(out, size);
}

/// WGSL `AlignOf` and `SizeOf` for a resolved type. Returns `None` when the
/// type has no computable layout. The layout of a runtime-sized array or an
/// override-sized array has `size: None` but a known `align`/`stride`.
fn type_layout(ty: &Type, structs: &[StructInfo]) -> Option<TypeLayout> {
    match ty {
        Type::Scalar(s) => {
            let size = s.memory_size()?;
            Some(TypeLayout {
                size: Some(size),
                align: size,
                stride: None,
            })
        }
        Type::Vector { size, element } => {
            let scalar_size = element.memory_size()?;
            let n = *size as u32;
            if n < 2 || n > 4 {
                return None;
            }
            let align = if n == 2 {
                scalar_size * 2
            } else {
                scalar_size * 4
            };
            let total = scalar_size * n;
            Some(TypeLayout {
                size: Some(total),
                align,
                stride: None,
            })
        }
        Type::Matrix {
            columns,
            rows,
            element,
        } => {
            let col = type_layout(
                &Type::Vector {
                    size: *rows,
                    element: *element,
                },
                structs,
            )?;
            let col_size = col.size?;
            let stride = round_up_u32(col_size, col.align)?;
            let total = stride.checked_mul(*columns as u32)?;
            Some(TypeLayout {
                size: Some(total),
                align: col.align,
                stride: None,
            })
        }
        Type::Array { element, size } => {
            let elem = type_layout(element, structs)?;
            let elem_size = elem.size?;
            let stride = round_up_u32(elem_size, elem.align)?;
            let total: Option<u32> = match size {
                ArraySize::Fixed(n) => match stride.checked_mul(*n) {
                    Some(v) => Some(v),
                    None => return None,
                },
                ArraySize::Override | ArraySize::Runtime => None,
            };
            Some(TypeLayout {
                size: total,
                align: elem.align,
                stride: Some(stride),
            })
        }
        Type::Struct(id) => {
            if *id < structs.len() {
                structs[*id].layout
            } else {
                None
            }
        }
        Type::Atomic(s) => {
            let size = s.memory_size()?;
            Some(TypeLayout {
                size: Some(size),
                align: size,
                stride: None,
            })
        }
        _ => None,
    }
}

fn type_is_creation_fixed_inner(ty: &Type, structs: &[StructInfo], visited: &mut Vec<usize>) -> bool {
    match ty {
        Type::Scalar(_) | Type::Vector { .. } | Type::Matrix { .. } | Type::Atomic(_) => true,
        Type::Array { element, size } => match size {
            ArraySize::Fixed(_) => {
                type_is_creation_fixed_inner(element, structs, visited)
            }
            _ => false,
        },
        Type::Struct(id) => {
            if *id >= structs.len() {
                return false;
            }
            let mut i: usize = 0;
            while i < visited.len() {
                if visited[i] == *id {
                    return false;
                }
                i += 1;
            }
            if structs[*id].members.len() == 0 {
                return false;
            }
            visited.push(*id);
            let mut ok = true;
            let mut j: usize = 0;
            while j < structs[*id].members.len() {
                if !type_is_creation_fixed_inner(&structs[*id].members[j].ty, structs, visited) {
                    ok = false;
                    break;
                }
                j += 1;
            }
            visited.pop();
            ok
        }
        Type::Error => true,
        _ => false,
    }
}

fn type_is_creation_fixed(ty: &Type, structs: &[StructInfo]) -> bool {
    let mut visited: Vec<usize> = Vec::new();
    type_is_creation_fixed_inner(ty, structs, &mut visited)
}

fn type_is_constructible_inner(ty: &Type, structs: &[StructInfo], visited: &mut Vec<usize>) -> bool {
    match ty {
        Type::Scalar(_) | Type::Vector { .. } | Type::Matrix { .. } => true,
        Type::Array { element, size } => match size {
            ArraySize::Fixed(_) => {
                type_is_creation_fixed_inner(element, structs, visited)
                    && type_is_constructible_inner(element, structs, visited)
            }
            _ => false,
        },
        Type::Struct(id) => {
            if *id >= structs.len() {
                return false;
            }
            let mut i: usize = 0;
            while i < visited.len() {
                if visited[i] == *id {
                    return false;
                }
                i += 1;
            }
            if structs[*id].members.len() == 0 {
                return false;
            }
            visited.push(*id);
            let mut ok = true;
            let mut j: usize = 0;
            while j < structs[*id].members.len() {
                if !type_is_constructible_inner(&structs[*id].members[j].ty, structs, visited) {
                    ok = false;
                    break;
                }
                j += 1;
            }
            visited.pop();
            ok
        }
        Type::Error => true,
        _ => false,
    }
}

fn type_is_constructible(ty: &Type, structs: &[StructInfo]) -> bool {
    let mut visited: Vec<usize> = Vec::new();
    type_is_constructible_inner(ty, structs, &mut visited)
}

fn type_is_host_shareable_inner(ty: &Type, structs: &[StructInfo], visited: &mut Vec<usize>) -> bool {
    match ty {
        Type::Scalar(s) => s.is_numeric() && s.is_concrete(),
        Type::Vector { element, .. } => element.is_numeric() && element.is_concrete(),
        Type::Matrix { element, .. } => element.is_float() && element.is_concrete(),
        Type::Atomic(_) => true,
        Type::Array { element, size } => match size {
            ArraySize::Fixed(_) | ArraySize::Runtime => {
                type_is_host_shareable_inner(element, structs, visited)
            }
            ArraySize::Override => false,
        },
        Type::Struct(id) => {
            if *id >= structs.len() {
                return false;
            }
            let mut i: usize = 0;
            while i < visited.len() {
                if visited[i] == *id {
                    return false;
                }
                i += 1;
            }
            if structs[*id].members.len() == 0 {
                return false;
            }
            visited.push(*id);
            let mut ok = true;
            let mut j: usize = 0;
            while j < structs[*id].members.len() {
                if !type_is_host_shareable_inner(&structs[*id].members[j].ty, structs, visited) {
                    ok = false;
                    break;
                }
                j += 1;
            }
            visited.pop();
            ok
        }
        Type::Error => true,
        _ => false,
    }
}

fn type_is_host_shareable(ty: &Type, structs: &[StructInfo]) -> bool {
    let mut visited: Vec<usize> = Vec::new();
    type_is_host_shareable_inner(ty, structs, &mut visited)
}

fn type_is_fixed_footprint_inner(ty: &Type, structs: &[StructInfo], visited: &mut Vec<usize>) -> bool {
    match ty {
        Type::Scalar(_)
        | Type::Vector { .. }
        | Type::Matrix { .. }
        | Type::Atomic(_) => true,
        Type::Array { element, size } => match size {
            ArraySize::Fixed(_) | ArraySize::Override => {
                type_is_fixed_footprint_inner(element, structs, visited)
            }
            ArraySize::Runtime => false,
        },
        Type::Struct(id) => {
            if *id >= structs.len() {
                return false;
            }
            let mut i: usize = 0;
            while i < visited.len() {
                if visited[i] == *id {
                    return false;
                }
                i += 1;
            }
            if structs[*id].members.len() == 0 {
                return false;
            }
            visited.push(*id);
            let mut ok = true;
            let mut j: usize = 0;
            while j < structs[*id].members.len() {
                if !type_is_fixed_footprint_inner(&structs[*id].members[j].ty, structs, visited) {
                    ok = false;
                    break;
                }
                j += 1;
            }
            visited.pop();
            ok
        }
        Type::Error => true,
        _ => false,
    }
}

fn type_is_fixed_footprint(ty: &Type, structs: &[StructInfo]) -> bool {
    let mut visited: Vec<usize> = Vec::new();
    type_is_fixed_footprint_inner(ty, structs, &mut visited)
}

fn type_contains_atomic_inner(ty: &Type, structs: &[StructInfo], visited: &mut Vec<usize>) -> bool {
    match ty {
        Type::Atomic(_) => true,
        Type::Array { element, .. } => type_contains_atomic_inner(element, structs, visited),
        Type::Struct(id) => {
            if *id >= structs.len() {
                return false;
            }
            let mut i: usize = 0;
            while i < visited.len() {
                if visited[i] == *id {
                    return false;
                }
                i += 1;
            }
            visited.push(*id);
            let mut found = false;
            let mut j: usize = 0;
            while j < structs[*id].members.len() {
                if type_contains_atomic_inner(&structs[*id].members[j].ty, structs, visited) {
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

fn type_contains_atomic(ty: &Type, structs: &[StructInfo]) -> bool {
    let mut visited: Vec<usize> = Vec::new();
    type_contains_atomic_inner(ty, structs, &mut visited)
}

// ===========================================================================
// Checker state
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    address_space: AddressSpace,
    access: AccessMode,
}

impl Place {
    fn is_writable(&self) -> bool {
        self.access.allows_write()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Symbol {
    Struct(usize),
    Alias(usize),
    Function(usize),
    Global(usize),
    Const(usize),
    Override(usize),
}

#[derive(Clone)]
enum LocalKind {
    Var { place: Place },
    Let,
    Const { value: Option<ConstValue> },
    Param,
}

#[derive(Clone)]
struct LocalSymbol {
    name: String,
    span: Span,
    ty: Type,
    kind: LocalKind,
}

struct Scope {
    symbols: Vec<LocalSymbol>,
}

struct LoopFrame {
    in_continuing: bool,
}

/// The construct a `break` statement would exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BreakTarget {
    /// A `loop` / `for` / `while` body (`break` exits the loop).
    Loop,
    /// A `switch` clause body (`break` exits the switch, even when the
    /// switch is nested inside a `continuing` block).
    Switch,
}

struct CallEdge {
    caller: usize,
    callee: usize,
    span: Span,
}

struct DiscardSite {
    function: usize,
    span: Span,
}

#[derive(Clone, Debug)]
struct ExprType {
    ty: Type,
    place: Option<Place>,
}

impl ExprType {
    fn value(ty: Type) -> ExprType {
        ExprType { ty, place: None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstEvalErrorKind {
    UnknownIdentifier,
    NotConstExpression,
    TypeMismatch,
    Unsupported,
    OverrideWithoutDefault,
    DivisionByZero,
    Overflow,
    OutOfRange,
    InvalidOperation,
}

#[derive(Clone, Debug)]
struct ConstEvalError {
    kind: ConstEvalErrorKind,
    message: String,
    span: Span,
}

fn const_eval_error(kind: ConstEvalErrorKind, message: &str, span: Span) -> ConstEvalError {
    ConstEvalError {
        kind,
        message: copy_text(message),
        span,
    }
}

fn const_eval_error_owned(kind: ConstEvalErrorKind, message: String, span: Span) -> ConstEvalError {
    ConstEvalError {
        kind,
        message,
        span,
    }
}

/// The semantic checker state for one module.
struct Checker<'a> {
    module: &'a Module,
    errors: Vec<SemanticError>,

    // Declaration tables (indexed by declaration id) with references back
    // into the module AST.
    struct_ast: Vec<&'a StructDecl>,
    alias_ast: Vec<&'a AliasDecl>,
    function_ast: Vec<&'a FunctionDecl>,
    global_ast: Vec<&'a VarDecl>,
    const_ast: Vec<&'a ConstDecl>,
    override_ast: Vec<&'a OverrideDecl>,

    // First declaration of each module-scope name (module namespace), with
    // the declaration's name span for duplicate diagnostics.
    symbols: Vec<(String, Symbol, Span)>,

    // Lazy resolution state.
    alias_state: Vec<u8>,
    alias_types: Vec<Type>,
    struct_members_state: Vec<u8>,
    struct_layout_state: Vec<u8>,
    const_state: Vec<u8>,
    const_types: Vec<Type>,
    const_values: Vec<Option<ConstValue>>,
    override_state: Vec<u8>,
    override_types: Vec<Type>,
    override_values: Vec<Option<ConstValue>>,
    override_has_init: Vec<bool>,

    // Public program information, filled in progressively.
    structs: Vec<StructInfo>,
    aliases: Vec<AliasInfo>,
    globals: Vec<GlobalInfo>,
    constants: Vec<ConstInfo>,
    overrides: Vec<OverrideInfo>,
    functions: Vec<FunctionInfo>,
    entry_points: Vec<EntryPointInfo>,

    // Function-body checking state.
    scopes: Vec<Scope>,
    current_function: Option<usize>,
    current_return: Option<Type>,
    loop_stack: Vec<LoopFrame>,
    break_stack: Vec<BreakTarget>,
    continuing_depth: usize,
    const_context_depth: usize,
    discard_sites: Vec<DiscardSite>,
    call_edges: Vec<CallEdge>,
}

impl<'a> Checker<'a> {
    fn type_name(&self, ty: &Type) -> String {
        let mut out = String::new();
        append_type_name(&mut out, ty, &self.structs);
        out
    }

    fn new(module: &'a Module) -> Checker<'a> {
        let mut checker = Checker {
            module,
            errors: Vec::new(),
            struct_ast: Vec::new(),
            alias_ast: Vec::new(),
            function_ast: Vec::new(),
            global_ast: Vec::new(),
            const_ast: Vec::new(),
            override_ast: Vec::new(),
            symbols: Vec::new(),
            alias_state: Vec::new(),
            alias_types: Vec::new(),
            struct_members_state: Vec::new(),
            struct_layout_state: Vec::new(),
            const_state: Vec::new(),
            const_types: Vec::new(),
            const_values: Vec::new(),
            override_state: Vec::new(),
            override_types: Vec::new(),
            override_values: Vec::new(),
            override_has_init: Vec::new(),
            structs: Vec::new(),
            aliases: Vec::new(),
            globals: Vec::new(),
            constants: Vec::new(),
            overrides: Vec::new(),
            functions: Vec::new(),
            entry_points: Vec::new(),
            scopes: Vec::new(),
            current_function: None,
            current_return: None,
            loop_stack: Vec::new(),
            break_stack: Vec::new(),
            continuing_depth: 0,
            const_context_depth: 0,
            discard_sites: Vec::new(),
            call_edges: Vec::new(),
        };
        checker.collect();
        checker
    }

    // ------------------------------------------------------------------
    // Diagnostics
    // ------------------------------------------------------------------

    fn err(&mut self, kind: SemanticErrorKind, span: Span, message: &str) {
        if self.errors.len() < MAX_ERRORS {
            self.errors.push(SemanticError::new(kind, message, span));
        }
    }

    fn err_owned(&mut self, kind: SemanticErrorKind, span: Span, message: String) {
        if self.errors.len() < MAX_ERRORS {
            self.errors.push(SemanticError { kind, message, span });
        }
    }

    fn has_error_at(&self, kind: SemanticErrorKind, span: Span) -> bool {
        let mut i: usize = 0;
        while i < self.errors.len() {
            if self.errors[i].kind == kind && self.errors[i].span == span {
                return true;
            }
            i += 1;
        }
        false
    }

    fn sort_errors(&mut self) {
        // Stable insertion sort by span start (no closures, Rattle-friendly).
        let mut i: usize = 1;
        while i < self.errors.len() {
            let key = self.errors[i].clone();
            let mut j = i;
            while j > 0 && self.errors[j - 1].span.start > key.span.start {
                self.errors[j] = self.errors[j - 1].clone();
                j -= 1;
            }
            self.errors[j] = key;
            i += 1;
        }
    }

    // ------------------------------------------------------------------
    // Module collection / symbol table
    // ------------------------------------------------------------------

    fn collect(&mut self) {
        let count = self.module.items.len();
        let mut i: usize = 0;
        while i < count {
            match &self.module.items[i] {
                ModuleItem::Struct(decl) => {
                    let id = self.struct_ast.len();
                    self.struct_ast.push(decl);
                    self.struct_members_state.push(0);
                    self.struct_layout_state.push(0);
                    self.structs.push(StructInfo {
                        name: decl.name.clone(),
                        span: decl.span,
                        members: Vec::new(),
                        layout: None,
                    });
                    self.add_module_symbol(decl.name.as_str(), Symbol::Struct(id), decl.name_span);
                }
                ModuleItem::Alias(decl) => {
                    let id = self.alias_ast.len();
                    self.alias_ast.push(decl);
                    self.alias_state.push(0);
                    self.alias_types.push(Type::Error);
                    self.add_module_symbol(decl.name.as_str(), Symbol::Alias(id), decl.name_span);
                }
                ModuleItem::GlobalVar(decl) => {
                    let id = self.global_ast.len();
                    self.global_ast.push(decl);
                    self.add_module_symbol(decl.name.as_str(), Symbol::Global(id), decl.name_span);
                }
                ModuleItem::Const(decl) => {
                    let id = self.const_ast.len();
                    self.const_ast.push(decl);
                    self.const_state.push(0);
                    self.const_types.push(Type::Error);
                    self.const_values.push(None);
                    self.add_module_symbol(decl.name.as_str(), Symbol::Const(id), decl.name_span);
                }
                ModuleItem::Override(decl) => {
                    let id = self.override_ast.len();
                    self.override_ast.push(decl);
                    self.override_state.push(0);
                    self.override_types.push(Type::Error);
                    self.override_values.push(None);
                    self.override_has_init.push(decl.init.is_some());
                    self.add_module_symbol(
                        decl.name.as_str(),
                        Symbol::Override(id),
                        decl.name_span,
                    );
                }
                ModuleItem::Function(decl) => {
                    let id = self.function_ast.len();
                    self.function_ast.push(decl);
                    self.functions.push(FunctionInfo {
                        name: decl.name.clone(),
                        span: decl.span,
                        stage: None,
                        params: Vec::new(),
                        result: None,
                        workgroup_size: None,
                        has_workgroup_size_attr: false,
                        must_use: false,
                    });
                    self.add_module_symbol(decl.name.as_str(), Symbol::Function(id), decl.name_span);
                }
                ModuleItem::ConstAssert(decl) => {
                    // Module-level const_assert is checked before functions
                    // (in the constant pass); store the span only through
                    // the AST.
                    let _ = decl;
                }
            }
            i += 1;
        }
    }

    fn add_module_symbol(&mut self, name: &str, symbol: Symbol, span: Span) {
        let mut i: usize = 0;
        while i < self.symbols.len() {
            if self.symbols[i].0.as_str() == name {
                let mut message = String::new();
                message.push_str("duplicate declaration of ");
                message.push_str(quoted(name).as_str());
                message.push_str("; first declared at byte ");
                append_usize(&mut message, self.symbols[i].2.start);
                self.err_owned(SemanticErrorKind::DuplicateDeclaration, span, message);
                return;
            }
            i += 1;
        }
        self.symbols.push((copy_text(name), symbol, span));
    }

    fn find_symbol(&self, name: &str) -> Option<Symbol> {
        let mut i: usize = 0;
        while i < self.symbols.len() {
            if self.symbols[i].0.as_str() == name {
                return Some(self.symbols[i].1);
            }
            i += 1;
        }
        None
    }

    // ------------------------------------------------------------------
    // Top-level driver
    // ------------------------------------------------------------------

    /// Validate the module's `enable` / `requires` / `diagnostic` directives.
    ///
    /// The parser has already checked directive syntax and ordering. Here we
    /// check the names and cross-directive consistency:
    ///
    /// * `enable` / `requires` must name a known extension (aliases accepted);
    /// * the same extension may not be enabled (or required) twice;
    /// * an extension may not be both enabled and required;
    /// * a `diagnostic` directive must carry a severity and a valid rule name
    ///   (a standard rule or a namespaced `namespace.rule` name).
    ///
    /// Duplicate `diagnostic` directives for the same rule are allowed: they
    /// have no effect in this subset (there is no uniformity analysis to
    /// filter), and the WGSL spec does not forbid them.
    fn check_module_directives(&mut self) {
        let mut enabled: Vec<String> = Vec::new();
        let mut required: Vec<String> = Vec::new();
        let mut i: usize = 0;
        while i < self.module.directives.len() {
            let directive = &self.module.directives[i];
            match directive.kind {
                ModuleDirectiveKind::Enable | ModuleDirectiveKind::Requires => {
                    let kind = directive.kind;
                    let canonical = match canonical_extension_name(directive.name.as_str()) {
                        Some(value) => value,
                        None => {
                            let mut message = String::new();
                            message.push_str("unknown extension name `");
                            message.push_str(directive.name.as_str());
                            message.push_str("` in `");
                            message.push_str(kind.as_str());
                            message.push_str("` directive; known extensions: ");
                            let mut k = 0;
                            while k < crate::wgsl_parser::ENABLE_EXTENSIONS.len() {
                                if k > 0 {
                                    message.push_str(", ");
                                }
                                message.push_str(crate::wgsl_parser::ENABLE_EXTENSIONS[k]);
                                k += 1;
                            }
                            k = 0;
                            while k < crate::wgsl_parser::LANGUAGE_EXTENSIONS.len() {
                                message.push_str(", ");
                                message.push_str(crate::wgsl_parser::LANGUAGE_EXTENSIONS[k]);
                                k += 1;
                            }
                            self.err(
                                SemanticErrorKind::UnknownExtension,
                                directive.name_span,
                                message.as_str(),
                            );
                            i += 1;
                            continue;
                        }
                    };
                    let mut owned = String::new();
                    owned.push_str(canonical);
                    if kind == ModuleDirectiveKind::Enable {
                        if enabled.contains(&owned) {
                            let mut message = String::new();
                            message.push_str("extension `");
                            message.push_str(canonical);
                            message.push_str("` is enabled by more than one `enable` directive");
                            self.err(
                                SemanticErrorKind::DuplicateExtensionDirective,
                                directive.name_span,
                                message.as_str(),
                            );
                        } else if required.contains(&owned) {
                            let mut message = String::new();
                            message.push_str("extension `");
                            message.push_str(canonical);
                            message.push_str("` is both enabled and required");
                            self.err(
                                SemanticErrorKind::ConflictingExtensionDirectives,
                                directive.name_span,
                                message.as_str(),
                            );
                        } else {
                            enabled.push(owned);
                        }
                    } else if required.contains(&owned) {
                        let mut message = String::new();
                        message.push_str("extension `");
                        message.push_str(canonical);
                        message.push_str("` is required by more than one `requires` directive");
                        self.err(
                            SemanticErrorKind::DuplicateExtensionDirective,
                            directive.name_span,
                            message.as_str(),
                        );
                    } else if enabled.contains(&owned) {
                        let mut message = String::new();
                        message.push_str("extension `");
                        message.push_str(canonical);
                        message.push_str("` is both enabled and required");
                        self.err(
                            SemanticErrorKind::ConflictingExtensionDirectives,
                            directive.name_span,
                            message.as_str(),
                        );
                    } else {
                        required.push(owned);
                    }
                }
                ModuleDirectiveKind::Diagnostic => {
                    if directive.severity.is_none() {
                        self.err(
                            SemanticErrorKind::InvalidDiagnosticDirective,
                            directive.span,
                            "a `diagnostic` directive requires a severity (`error`, `warning`, `info` or `off`)",
                        );
                    }
                    let rule = match &directive.rule {
                        Some(value) => value.as_str(),
                        None => directive.name.as_str(),
                    };
                    if !is_valid_diagnostic_rule(rule) {
                        let mut message = String::new();
                        message.push_str("unknown diagnostic rule `");
                        message.push_str(rule);
                        message.push_str("`; expected `derivative_uniformity`, `subgroup_uniformity` or a namespaced `namespace.rule` name");
                        self.err(
                            SemanticErrorKind::InvalidDiagnosticDirective,
                            directive.name_span,
                            message.as_str(),
                        );
                    }
                }
            }
            i += 1;
        }
    }

    /// Gate extension-only `@builtin(...)` value names on `enable` directives.
    ///
    /// This mirrors [`crate::wgsl_interface`]'s built-in table at the semantic
    /// layer so that modules going straight to lowering (without the separate
    /// interface validator) still reject a built-in whose extension is not
    /// enabled. Every `@builtin` attribute in the module is inspected: entry
    /// point parameters/results and structure members (including structures
    /// that are not used as entry-point IO).
    fn check_builtin_extensions(&mut self) {
        let mut i: usize = 0;
        while i < self.struct_ast.len() {
            let decl = self.struct_ast[i];
            let mut m = 0;
            while m < decl.members.len() {
                self.check_builtin_attributes(&decl.members[m].attributes);
                m += 1;
            }
            i += 1;
        }
        i = 0;
        while i < self.function_ast.len() {
            let decl = self.function_ast[i];
            let mut p = 0;
            while p < decl.params.len() {
                self.check_builtin_attributes(&decl.params[p].attributes);
                p += 1;
            }
            if let Some(result) = &decl.result {
                self.check_builtin_attributes(&result.attributes);
            }
            i += 1;
        }
    }

    fn check_builtin_attributes(&mut self, attributes: &[Attribute]) {
        let attr = match find_attribute(attributes, "builtin") {
            Some(value) => value,
            None => return,
        };
        if attr.args.len() == 0 {
            return;
        }
        let name = match expr_ident_name(&attr.args[0]) {
            Some(value) => copy_text(value),
            None => return,
        };
        let extension = match crate::wgsl_parser::builtin_required_extension(name.as_str()) {
            Some(value) => value,
            None => return,
        };
        if self.module.is_extension_enabled(extension) {
            return;
        }
        let mut message = String::new();
        message.push_str("@builtin(");
        message.push_str(name.as_str());
        message.push_str(") requires the `");
        message.push_str(extension);
        message.push_str("` language extension; add `enable ");
        message.push_str(extension);
        message.push_str(";` to the module");
        self.err_owned(
            SemanticErrorKind::BuiltinRequiresExtension,
            attr.span,
            message,
        );
    }

    fn run(&mut self) {
        self.check_module_directives();
        self.check_builtin_extensions();
        self.resolve_all_aliases();
        self.resolve_all_constants_and_overrides();
        self.resolve_all_structs();
        self.check_module_const_asserts();
        self.check_all_globals();
        self.check_all_function_signatures();
        self.check_all_function_bodies();
        self.check_call_graph();
        self.sort_errors();
    }

    fn into_program(self) -> SemanticProgram {
        SemanticProgram {
            directives: self.module.directives.clone(),
            enabled_extensions: self.module.enabled_extensions(),
            required_extensions: self.module.required_extensions(),
            structs: self.structs,
            aliases: self.aliases,
            globals: self.globals,
            constants: self.constants,
            overrides: self.overrides,
            functions: self.functions,
            entry_points: self.entry_points,
        }
    }

    fn resolve_all_aliases(&mut self) {
        let count = self.alias_ast.len();
        let mut i: usize = 0;
        while i < count {
            self.resolve_alias_type(i);
            i += 1;
        }
        i = 0;
        while i < count {
            let decl = self.alias_ast[i];
            let ty = self.alias_types[i].clone();
            self.aliases.push(AliasInfo {
                name: decl.name.clone(),
                span: decl.span,
                ty,
            });
            i += 1;
        }
    }

    fn resolve_all_constants_and_overrides(&mut self) {
        let const_count = self.const_ast.len();
        let mut i: usize = 0;
        while i < const_count {
            self.resolve_module_const(i);
            i += 1;
        }
        i = 0;
        while i < const_count {
            let decl = self.const_ast[i];
            let ty = self.const_types[i].clone();
            let value = self.const_values[i].clone();
            self.constants.push(ConstInfo {
                name: decl.name.clone(),
                span: decl.span,
                ty,
                value,
            });
            i += 1;
        }
        let override_count = self.override_ast.len();
        i = 0;
        while i < override_count {
            self.resolve_module_override(i);
            i += 1;
        }
        i = 0;
        while i < override_count {
            let decl = self.override_ast[i];
            let ty = self.override_types[i].clone();
            let value = self.override_values[i].clone();
            self.overrides.push(OverrideInfo {
                name: decl.name.clone(),
                span: decl.span,
                ty,
                default_value: value,
                has_initializer: self.override_has_init[i],
            });
            i += 1;
        }
    }

    fn resolve_all_structs(&mut self) {
        let count = self.struct_ast.len();
        let mut i: usize = 0;
        while i < count {
            self.ensure_struct_ready(i);
            i += 1;
        }
    }

    fn resolve_alias_type(&mut self, id: usize) -> Type {
        if id >= self.alias_ast.len() {
            return Type::Error;
        }
        if self.alias_state[id] == 2 {
            return self.alias_types[id].clone();
        }
        if self.alias_state[id] == 1 {
            let decl = self.alias_ast[id];
            let mut message = String::new();
            message.push_str("cyclic type alias involving ");
            message.push_str(quoted(decl.name.as_str()).as_str());
            self.err_owned(SemanticErrorKind::CyclicType, decl.name_span, message);
            return Type::Error;
        }
        self.alias_state[id] = 1;
        let decl = self.alias_ast[id];
        let ty = self.resolve_type(&decl.ty);
        self.alias_state[id] = 2;
        self.alias_types[id] = ty.clone();
        ty
    }

    // ------------------------------------------------------------------
    // Structure member resolution and layout
    // ------------------------------------------------------------------

    fn resolve_struct_members(&mut self, id: usize) {
        if id >= self.struct_ast.len() {
            return;
        }
        if self.struct_members_state[id] != 0 {
            return;
        }
        self.struct_members_state[id] = 1;
        let decl = self.struct_ast[id];
        let mut infos: Vec<StructMemberInfo> = Vec::new();
        let mut i: usize = 0;
        while i < decl.members.len() {
            let member = &decl.members[i];
            let ty = self.resolve_type(&member.ty);
            let mut j: usize = 0;
            let mut duplicate = false;
            while j < infos.len() {
                if infos[j].name.as_str() == member.name.as_str() {
                    duplicate = true;
                    break;
                }
                j += 1;
            }
            if duplicate {
                let mut message = String::new();
                message.push_str("duplicate structure member ");
                message.push_str(quoted(member.name.as_str()).as_str());
                self.err_owned(
                    SemanticErrorKind::DuplicateDeclaration,
                    member.name_span,
                    message,
                );
            }
            infos.push(StructMemberInfo {
                name: member.name.clone(),
                span: member.name_span,
                ty,
                offset: None,
                size: None,
                align: None,
            });
            i += 1;
        }
        self.structs[id].members = infos;
        self.struct_members_state[id] = 2;
    }

    fn type_contains_visiting_struct(&self, ty: &Type) -> bool {
        match ty {
            Type::Struct(other) => {
                *other < self.struct_layout_state.len()
                    && self.struct_layout_state[*other] == 1
            }
            Type::Array { element, .. } => self.type_contains_visiting_struct(element),
            _ => false,
        }
    }

    fn ensure_struct_ready(&mut self, id: usize) {
        if id >= self.struct_ast.len() {
            return;
        }
        if self.struct_layout_state[id] != 0 {
            return;
        }
        self.struct_layout_state[id] = 1;
        self.resolve_struct_members(id);
        if self.struct_members_state[id] != 2 {
            // Re-entered through a constant/type cycle while members were
            // being resolved; an error has already been recorded.
            self.struct_layout_state[id] = 2;
            return;
        }
        let decl = self.struct_ast[id];
        let mut members: Vec<StructMemberInfo> = self.structs[id].members.clone();
        let count = members.len();
        if count == 0 {
            self.err(
                SemanticErrorKind::InvalidType,
                decl.name_span,
                "structure type must have at least one member",
            );
            self.struct_layout_state[id] = 2;
            return;
        }
        let mut ok = true;
        let mut offset: u32 = 0;
        let mut max_align: u32 = 1;
        let mut last_is_runtime = false;
        let mut i: usize = 0;
        while i < count {
            let member_ty = members[i].ty.clone();
            let member_span = members[i].span;
            if member_ty.is_error() {
                ok = false;
                i += 1;
                continue;
            }
            if self.type_contains_visiting_struct(&member_ty) {
                let mut message = String::new();
                message.push_str("structure ");
                message.push_str(quoted(decl.name.as_str()).as_str());
                message.push_str(" contains itself by value");
                self.err_owned(SemanticErrorKind::CyclicType, member_span, message);
                ok = false;
                i += 1;
                continue;
            }
            self.ensure_structs_in_type(&member_ty);
            // Validate that the member type is a plain, allowed member type.
            let mut member_ok = true;
            match &member_ty {
                Type::Scalar(_) | Type::Vector { .. } | Type::Matrix { .. } | Type::Atomic(_) => {}
                Type::Struct(other) => {
                    if self.struct_layout_state[*other] != 2
                        || self.structs[*other].layout.is_none()
                    {
                        member_ok = false;
                    } else if !type_is_creation_fixed(&member_ty, &self.structs) {
                        let mut message = String::new();
                        message.push_str("structure member ");
                        message.push_str(quoted(members[i].name.as_str()).as_str());
                        message.push_str(" must have a creation-fixed footprint");
                        self.err_owned(
                            SemanticErrorKind::InvalidStructMember,
                            member_span,
                            message,
                        );
                        member_ok = false;
                    }
                }
                Type::Array { element, size } => {
                    let elem_ok = type_is_creation_fixed(element, &self.structs);
                    if !elem_ok {
                        let mut message = String::new();
                        message.push_str("array member ");
                        message.push_str(quoted(members[i].name.as_str()).as_str());
                        message.push_str(" must have a creation-fixed element type");
                        self.err_owned(
                            SemanticErrorKind::InvalidStructMember,
                            member_span,
                            message,
                        );
                        member_ok = false;
                    }
                    match size {
                        ArraySize::Runtime => {
                            if i + 1 != count {
                                let mut message = String::new();
                                message.push_str("runtime-sized array member ");
                                message.push_str(quoted(members[i].name.as_str()).as_str());
                                message.push_str(" must be the last member of the structure");
                                self.err_owned(
                                    SemanticErrorKind::InvalidStructMember,
                                    member_span,
                                    message,
                                );
                                member_ok = false;
                            }
                        }
                        ArraySize::Override => {
                            let mut message = String::new();
                            message.push_str("structure member ");
                            message.push_str(quoted(members[i].name.as_str()).as_str());
                            message
                                .push_str(" must have a creation-fixed footprint");
                            self.err_owned(
                                SemanticErrorKind::InvalidStructMember,
                                member_span,
                                message,
                            );
                            member_ok = false;
                        }
                        ArraySize::Fixed(_) => {}
                    }
                }
                _ => {
                    let mut message = String::new();
                    message.push_str("structure member ");
                    message.push_str(quoted(members[i].name.as_str()).as_str());
                    message.push_str(" has a type that is not allowed in a structure");
                    self.err_owned(
                        SemanticErrorKind::InvalidStructMember,
                        member_span,
                        message,
                    );
                    member_ok = false;
                }
            }
            let natural = match type_layout(&member_ty, &self.structs) {
                Some(layout) => layout,
                None => {
                    if member_ok {
                        let mut message = String::new();
                        message.push_str("structure member ");
                        message.push_str(quoted(members[i].name.as_str()).as_str());
                        message.push_str(" has no computable memory layout");
                        self.err_owned(
                            SemanticErrorKind::InvalidStructMember,
                            member_span,
                            message,
                        );
                    }
                    ok = false;
                    i += 1;
                    continue;
                }
            };
            if !member_ok {
                ok = false;
                i += 1;
                continue;
            }
            let member_ast = &decl.members[i];
            let mut eff_align = natural.align;
            let mut eff_size = natural.size;
            let mut attrs_ok = true;
            if let Some(attr) = find_attribute(&member_ast.attributes, "align") {
                if attr.args.len() != 1 {
                    self.err(
                        SemanticErrorKind::InvalidAttribute,
                        attr.span,
                        "align attribute requires exactly one argument",
                    );
                    attrs_ok = false;
                } else {
                    let arg = &attr.args[0];
                    match self.eval_const_i64(arg) {
                        Ok(value) => {
                            if value <= 0 || value > u32::MAX as i64 {
                                self.err(
                                    SemanticErrorKind::InvalidAttribute,
                                    arg.span,
                                    "align attribute must be a positive power-of-two integer",
                                );
                                attrs_ok = false;
                            } else {
                                let a = value as u32;
                                if !is_power_of_two_u32(a) {
                                    self.err(
                                        SemanticErrorKind::InvalidAttribute,
                                        arg.span,
                                        "align attribute must be a power of two",
                                    );
                                    attrs_ok = false;
                                } else {
                                    eff_align = a;
                                }
                            }
                        }
                        Err(_) => {
                            self.err(
                                SemanticErrorKind::InvalidAttribute,
                                arg.span,
                                "align attribute must be a positive constant integer expression",
                            );
                            attrs_ok = false;
                        }
                    }
                }
            }
            if let Some(attr) = find_attribute(&member_ast.attributes, "size") {
                if attr.args.len() != 1 {
                    self.err(
                        SemanticErrorKind::InvalidAttribute,
                        attr.span,
                        "size attribute requires exactly one argument",
                    );
                    attrs_ok = false;
                } else {
                    let arg = &attr.args[0];
                    match self.eval_const_i64(arg) {
                        Ok(value) => {
                            if value <= 0 || value > u32::MAX as i64 {
                                self.err(
                                    SemanticErrorKind::InvalidAttribute,
                                    arg.span,
                                    "size attribute must be a positive integer",
                                );
                                attrs_ok = false;
                            } else if natural.size.is_none() {
                                self.err(
                                    SemanticErrorKind::InvalidAttribute,
                                    arg.span,
                                    "size attribute cannot be applied to a runtime-sized array member",
                                );
                                attrs_ok = false;
                            } else if value < natural.size.unwrap_or(0) as i64 {
                                self.err(
                                    SemanticErrorKind::InvalidAttribute,
                                    arg.span,
                                    "size attribute must be at least the natural size of the member type",
                                );
                                attrs_ok = false;
                            } else {
                                eff_size = Some(value as u32);
                            }
                        }
                        Err(_) => {
                            self.err(
                                SemanticErrorKind::InvalidAttribute,
                                arg.span,
                                "size attribute must be a positive constant integer expression",
                            );
                            attrs_ok = false;
                        }
                    }
                }
            }
            if !attrs_ok {
                ok = false;
                i += 1;
                continue;
            }
            let aligned_offset = match round_up_u32(offset, eff_align) {
                Some(v) => v,
                None => {
                    self.err(
                        SemanticErrorKind::InvalidType,
                        member_span,
                        "structure layout size overflow",
                    );
                    ok = false;
                    i += 1;
                    continue;
                }
            };
            members[i].offset = Some(aligned_offset);
            members[i].align = Some(eff_align);
            if eff_align > max_align {
                max_align = eff_align;
            }
            if natural.size.is_none() {
                // Runtime-sized last member (validated above).
                members[i].size = None;
                last_is_runtime = true;
                offset = aligned_offset;
            } else {
                let size = eff_size.unwrap_or(0);
                members[i].size = Some(size);
                match aligned_offset.checked_add(size) {
                    Some(end) => offset = end,
                    None => {
                        self.err(
                            SemanticErrorKind::InvalidType,
                            member_span,
                            "structure layout size overflow",
                        );
                        ok = false;
                    }
                }
                if i + 1 < count && last_is_runtime {
                    ok = false;
                }
            }
            i += 1;
        }
        if ok {
            if last_is_runtime {
                self.structs[id].members = members;
                self.structs[id].layout = Some(TypeLayout {
                    size: None,
                    align: max_align,
                    stride: None,
                });
            } else {
                match round_up_u32(offset, max_align) {
                    Some(total) => {
                        self.structs[id].members = members;
                        self.structs[id].layout = Some(TypeLayout {
                            size: Some(total),
                            align: max_align,
                            stride: None,
                        });
                    }
                    None => {
                        self.err(
                            SemanticErrorKind::InvalidType,
                            decl.name_span,
                            "structure layout size overflow",
                        );
                    }
                }
            }
        }
        self.struct_layout_state[id] = 2;
    }

    fn ensure_structs_in_type(&mut self, ty: &Type) {
        match ty {
            Type::Struct(id) => self.ensure_struct_ready(*id),
            Type::Array { element, .. } => self.ensure_structs_in_type(element),
            Type::Pointer { target, .. } => self.ensure_structs_in_type(target),
            _ => {}
        }
    }

    // ------------------------------------------------------------------
    // Type resolution
    // ------------------------------------------------------------------

    fn resolve_type(&mut self, ty: &AstType) -> Type {
        match &ty.kind {
            TypeKind::Scalar(scalar) => Type::Scalar(ScalarType::from_scalar(*scalar)),
            TypeKind::Vector { size, element } => {
                if *size < 2 || *size > 4 {
                    self.err(
                        SemanticErrorKind::InvalidType,
                        ty.span,
                        "vector size must be 2, 3 or 4",
                    );
                    return Type::Error;
                }
                let elem = self.resolve_type(element);
                match elem {
                    Type::Scalar(s) => {
                        if s.is_abstract() {
                            self.err(
                                SemanticErrorKind::InvalidType,
                                element.span,
                                "vector element type must be a concrete scalar type",
                            );
                            Type::Error
                        } else {
                            Type::Vector {
                                size: *size,
                                element: s,
                            }
                        }
                    }
                    Type::Error => Type::Error,
                    _ => {
                        self.err(
                            SemanticErrorKind::InvalidType,
                            element.span,
                            "vector element type must be a scalar type",
                        );
                        Type::Error
                    }
                }
            }
            TypeKind::Matrix {
                columns,
                rows,
                element,
            } => {
                if *columns < 2 || *columns > 4 || *rows < 2 || *rows > 4 {
                    self.err(
                        SemanticErrorKind::InvalidType,
                        ty.span,
                        "matrix dimensions must each be between 2 and 4",
                    );
                    return Type::Error;
                }
                let elem = self.resolve_type(element);
                match elem {
                    Type::Scalar(s) => {
                        if s.is_float() && s.is_concrete() {
                            Type::Matrix {
                                columns: *columns,
                                rows: *rows,
                                element: s,
                            }
                        } else {
                            self.err(
                                SemanticErrorKind::InvalidType,
                                element.span,
                                "matrix element type must be a floating-point scalar type",
                            );
                            Type::Error
                        }
                    }
                    Type::Error => Type::Error,
                    _ => {
                        self.err(
                            SemanticErrorKind::InvalidType,
                            element.span,
                            "matrix element type must be a scalar type",
                        );
                        Type::Error
                    }
                }
            }
            TypeKind::Array { element, count } => {
                let elem = self.resolve_type(element);
                if elem.is_error() {
                    return Type::Error;
                }
                self.ensure_structs_in_type(&elem);
                let size = match count {
                    None => ArraySize::Runtime,
                    Some(expr) => match self.resolve_array_size(expr) {
                        Some(size) => size,
                        None => return Type::Error,
                    },
                };
                match &elem {
                    Type::Scalar(_)
                    | Type::Vector { .. }
                    | Type::Matrix { .. }
                    | Type::Atomic(_)
                    | Type::Struct(_)
                    | Type::Array { .. } => {
                        if !type_is_creation_fixed(&elem, &self.structs) {
                            self.err(
                                SemanticErrorKind::InvalidType,
                                element.span,
                                "array element type must have a creation-fixed footprint",
                            );
                            return Type::Error;
                        }
                        Type::Array {
                            element: Box::new(elem),
                            size,
                        }
                    }
                    _ => {
                        self.err(
                            SemanticErrorKind::InvalidType,
                            element.span,
                            "array element type must be a plain type",
                        );
                        Type::Error
                    }
                }
            }
            TypeKind::Atomic { element } => {
                let elem = self.resolve_type(element);
                match elem {
                    Type::Scalar(s) => {
                        if s == ScalarType::I32 || s == ScalarType::U32 {
                            Type::Atomic(s)
                        } else {
                            self.err(
                                SemanticErrorKind::InvalidType,
                                element.span,
                                "atomic element type must be i32 or u32",
                            );
                            Type::Error
                        }
                    }
                    Type::Error => Type::Error,
                    _ => {
                        self.err(
                            SemanticErrorKind::InvalidType,
                            element.span,
                            "atomic element type must be i32 or u32",
                        );
                        Type::Error
                    }
                }
            }
            TypeKind::Pointer {
                address_space,
                address_space_span,
                target,
                access_mode,
                access_mode_span,
            } => {
                let space = match AddressSpace::from_name(address_space.as_str()) {
                    Some(AddressSpace::Handle) => {
                        self.err(
                            SemanticErrorKind::InvalidAddressSpace,
                            *address_space_span,
                            "the handle address space cannot be written in a pointer type",
                        );
                        return Type::Error;
                    }
                    Some(space) => space,
                    None => {
                        let mut message = String::new();
                        message.push_str("unknown address space ");
                        message.push_str(quoted(address_space.as_str()).as_str());
                        self.err_owned(
                            SemanticErrorKind::InvalidAddressSpace,
                            *address_space_span,
                            message,
                        );
                        return Type::Error;
                    }
                };
                let target_ty = self.resolve_type(target);
                if target_ty.is_error() {
                    return Type::Error;
                }
                match &target_ty {
                    Type::Void | Type::Pointer { .. } => {
                        self.err(
                            SemanticErrorKind::InvalidType,
                            target.span,
                            "pointer target type must be a storable type",
                        );
                        return Type::Error;
                    }
                    _ => {}
                }
                let access = match access_mode {
                    Some(mode) => {
                        let mode_span = access_mode_span.unwrap_or(*address_space_span);
                        let parsed = AccessMode::from_name(mode.as_str());
                        match parsed {
                            None => {
                                self.err(
                                    SemanticErrorKind::InvalidAccessMode,
                                    mode_span,
                                    "unknown access mode in pointer type",
                                );
                                return Type::Error;
                            }
                            Some(access) => {
                                if space != AddressSpace::Storage {
                                    self.err(
                                        SemanticErrorKind::InvalidAccessMode,
                                        mode_span,
                                        "an access mode may only be written for the storage address space",
                                    );
                                } else if access == AccessMode::Write {
                                    self.err(
                                        SemanticErrorKind::InvalidAccessMode,
                                        mode_span,
                                        "storage pointers may have read or read_write access, not write",
                                    );
                                }
                                access
                            }
                        }
                    }
                    None => space.default_access_mode(),
                };
                Type::Pointer {
                    address_space: space,
                    target: Box::new(target_ty),
                    access,
                }
            }
            TypeKind::Named { name, name_span } => self.resolve_named_type(name, *name_span, ty.span),
            TypeKind::Generic {
                name,
                name_span,
                args,
            } => self.resolve_generic_type(name, *name_span, args, ty.span),
        }
    }

    fn resolve_named_type(&mut self, name: &str, name_span: Span, span: Span) -> Type {
        match self.find_symbol(name) {
            Some(Symbol::Struct(id)) => return Type::Struct(id),
            Some(Symbol::Alias(id)) => return self.resolve_alias_type(id),
            Some(Symbol::Function(_))
            | Some(Symbol::Global(_))
            | Some(Symbol::Const(_))
            | Some(Symbol::Override(_)) => {
                let mut message = String::new();
                message.push_str(quoted(name).as_str());
                message.push_str(" is not a type");
                self.err_owned(SemanticErrorKind::InvalidType, name_span, message);
                return Type::Error;
            }
            None => {}
        }
        if name == "sampler" {
            return Type::Sampler(SamplerType::Sampler);
        }
        if name == "sampler_comparison" {
            return Type::Sampler(SamplerType::Comparison);
        }
        if str_starts_with(name, "texture_") {
            return self.resolve_texture_type(name, &[], name_span, span);
        }
        let mut message = String::new();
        message.push_str("unknown type ");
        message.push_str(quoted(name).as_str());
        self.err_owned(SemanticErrorKind::UnknownType, name_span, message);
        Type::Error
    }

    fn resolve_generic_type(
        &mut self,
        name: &str,
        name_span: Span,
        args: &[TemplateArg],
        span: Span,
    ) -> Type {
        if name == "binding_array" {
            if args.len() < 1 || args.len() > 2 {
                self.err(
                    SemanticErrorKind::InvalidTemplateArguments,
                    span,
                    "binding_array expects a handle element type and an optional element count",
                );
                return Type::Error;
            }
            let element = match &args[0] {
                TemplateArg::Type(element_ty) => self.resolve_type(element_ty),
                TemplateArg::Expr(_) => {
                    self.err(
                        SemanticErrorKind::InvalidTemplateArguments,
                        span,
                        "the first binding_array template argument must be a type",
                    );
                    return Type::Error;
                }
            };
            if element.is_error() {
                return Type::Error;
            }
            if !element.is_handle() {
                self.err(
                    SemanticErrorKind::InvalidType,
                    span,
                    "binding_array element type must be a texture or sampler type",
                );
                return Type::Error;
            }
            let size = if args.len() == 2 {
                match &args[1] {
                    TemplateArg::Expr(expr) => match self.resolve_array_size(expr) {
                        Some(ArraySize::Fixed(n)) => ArraySize::Fixed(n),
                        Some(_) => {
                            self.err(
                                SemanticErrorKind::InvalidArrayLength,
                                expr.span,
                                "binding_array element count must be a positive constant integer expression",
                            );
                            return Type::Error;
                        }
                        None => return Type::Error,
                    },
                    TemplateArg::Type(_) => {
                        self.err(
                            SemanticErrorKind::InvalidTemplateArguments,
                            span,
                            "the second binding_array template argument must be an element count expression",
                        );
                        return Type::Error;
                    }
                }
            } else {
                ArraySize::Runtime
            };
            return Type::BindingArray {
                element: Box::new(element),
                size,
            };
        }
        if str_starts_with(name, "texture_") {
            return self.resolve_texture_type(name, args, name_span, span);
        }
        let mut message = String::new();
        message.push_str("unknown generic type ");
        message.push_str(quoted(name).as_str());
        self.err_owned(SemanticErrorKind::UnknownType, name_span, message);
        Type::Error
    }

    fn template_expr_ident(arg: &TemplateArg) -> Option<String> {
        match arg {
            TemplateArg::Expr(expr) => match &expr.kind {
                ExprKind::Ident { name, .. } => Some(name.clone()),
                _ => None,
            },
            TemplateArg::Type(_) => None,
        }
    }

    fn is_storage_texel_format(name: &str) -> bool {
        match name {
            "rgba8unorm"
            | "rgba8snorm"
            | "rgba8uint"
            | "rgba8sint"
            | "rgba16unorm"
            | "rgba16snorm"
            | "rgba16uint"
            | "rgba16sint"
            | "rgba16float"
            | "rg8unorm"
            | "rg8snorm"
            | "rg8uint"
            | "rg8sint"
            | "rg16unorm"
            | "rg16snorm"
            | "rg16uint"
            | "rg16sint"
            | "rg16float"
            | "r32uint"
            | "r32sint"
            | "r32float"
            | "rg32uint"
            | "rg32sint"
            | "rg32float"
            | "rgba32uint"
            | "rgba32sint"
            | "rgba32float"
            | "bgra8unorm"
            | "r8unorm"
            | "r8snorm"
            | "r8uint"
            | "r8sint"
            | "r16unorm"
            | "r16snorm"
            | "r16uint"
            | "r16sint"
            | "r16float"
            | "rgb10a2unorm"
            | "rgb10a2uint"
            | "rg11b10ufloat" => true,
            _ => false,
        }
    }

    fn sampled_texel_from_args(
        &mut self,
        args: &[TemplateArg],
        span: Span,
        what: &str,
    ) -> Option<ScalarType> {
        if args.len() != 1 {
            let mut message = String::new();
            message.push_str(what);
            message.push_str(" requires exactly one sampled texel type argument");
            self.err_owned(SemanticErrorKind::InvalidTemplateArguments, span, message);
            return None;
        }
        match &args[0] {
            TemplateArg::Type(texel_ty) => {
                let resolved = self.resolve_type(texel_ty);
                match resolved {
                    Type::Scalar(s) => {
                        if s == ScalarType::F32
                            || s == ScalarType::I32
                            || s == ScalarType::U32
                            || s == ScalarType::F16
                        {
                            Some(s)
                        } else {
                            self.err(
                                SemanticErrorKind::InvalidType,
                                texel_ty.span,
                                "sampled texture texel type must be f32, i32, u32 or f16",
                            );
                            None
                        }
                    }
                    Type::Error => None,
                    _ => {
                        self.err(
                            SemanticErrorKind::InvalidType,
                            texel_ty.span,
                            "sampled texture texel type must be a scalar type",
                        );
                        None
                    }
                }
            }
            TemplateArg::Expr(_) => {
                self.err(
                    SemanticErrorKind::InvalidTemplateArguments,
                    span,
                    "sampled texture texel argument must be a type",
                );
                None
            }
        }
    }

    fn resolve_texture_type(
        &mut self,
        name: &str,
        args: &[TemplateArg],
        name_span: Span,
        span: Span,
    ) -> Type {
        let sampled = match name {
            "texture_1d"
            | "texture_2d"
            | "texture_2d_array"
            | "texture_3d"
            | "texture_cube"
            | "texture_cube_array" => true,
            _ => false,
        };
        if sampled {
            let texel = match self.sampled_texel_from_args(args, span, name) {
                Some(s) => s,
                None => return Type::Error,
            };
            return Type::Texture(TextureType {
                name: copy_text(name),
                kind: TextureKind::Sampled,
                texel: Some(texel),
                format: None,
                access: None,
            });
        }
        if name == "texture_multisampled_2d" {
            let texel = match self.sampled_texel_from_args(args, span, name) {
                Some(s) => s,
                None => return Type::Error,
            };
            return Type::Texture(TextureType {
                name: copy_text(name),
                kind: TextureKind::Multisampled,
                texel: Some(texel),
                format: None,
                access: None,
            });
        }
        let depth = match name {
            "texture_depth_2d"
            | "texture_depth_2d_array"
            | "texture_depth_cube"
            | "texture_depth_cube_array" => true,
            _ => false,
        };
        if depth {
            if args.len() != 0 {
                self.err(
                    SemanticErrorKind::InvalidTemplateArguments,
                    span,
                    "depth textures do not take template arguments",
                );
                return Type::Error;
            }
            return Type::Texture(TextureType {
                name: copy_text(name),
                kind: TextureKind::Depth,
                texel: None,
                format: None,
                access: None,
            });
        }
        if name == "texture_depth_multisampled_2d" {
            if args.len() != 0 {
                self.err(
                    SemanticErrorKind::InvalidTemplateArguments,
                    span,
                    "depth textures do not take template arguments",
                );
                return Type::Error;
            }
            return Type::Texture(TextureType {
                name: copy_text(name),
                kind: TextureKind::DepthMultisampled,
                texel: None,
                format: None,
                access: None,
            });
        }
        if name == "texture_external" {
            if args.len() != 0 {
                self.err(
                    SemanticErrorKind::InvalidTemplateArguments,
                    span,
                    "texture_external does not take template arguments",
                );
                return Type::Error;
            }
            return Type::Texture(TextureType {
                name: copy_text(name),
                kind: TextureKind::External,
                texel: None,
                format: None,
                access: None,
            });
        }
        let storage = match name {
            "texture_storage_1d"
            | "texture_storage_2d"
            | "texture_storage_2d_array"
            | "texture_storage_3d" => true,
            _ => false,
        };
        if storage {
            if args.len() != 2 {
                self.err(
                    SemanticErrorKind::InvalidTemplateArguments,
                    span,
                    "storage textures require a texel format and an access mode",
                );
                return Type::Error;
            }
            let format = match Self::template_expr_ident(&args[0]) {
                Some(f) => f,
                None => {
                    self.err(
                        SemanticErrorKind::InvalidTemplateArguments,
                        span,
                        "storage texture texel format must be an identifier",
                    );
                    return Type::Error;
                }
            };
            if !Self::is_storage_texel_format(format.as_str()) {
                let mut message = String::new();
                message.push_str("unknown storage texture texel format ");
                message.push_str(quoted(format.as_str()).as_str());
                self.err_owned(SemanticErrorKind::InvalidType, span, message);
                return Type::Error;
            }
            let access_name = match Self::template_expr_ident(&args[1]) {
                Some(a) => a,
                None => {
                    self.err(
                        SemanticErrorKind::InvalidTemplateArguments,
                        span,
                        "storage texture access mode must be an identifier",
                    );
                    return Type::Error;
                }
            };
            let access = match AccessMode::from_name(access_name.as_str()) {
                Some(a) => a,
                None => {
                    let mut message = String::new();
                    message.push_str("unknown storage texture access mode ");
                    message.push_str(quoted(access_name.as_str()).as_str());
                    self.err_owned(SemanticErrorKind::InvalidAccessMode, span, message);
                    return Type::Error;
                }
            };
            return Type::Texture(TextureType {
                name: copy_text(name),
                kind: TextureKind::Storage,
                texel: None,
                format: Some(format),
                access: Some(access),
            });
        }
        let mut message = String::new();
        message.push_str("unknown texture type ");
        message.push_str(quoted(name).as_str());
        self.err_owned(SemanticErrorKind::UnknownType, name_span, message);
        Type::Error
    }
}

// ===========================================================================
// Constant evaluation (small internal evaluator)
// ===========================================================================

fn const_value_to_i128(value: &ConstValue) -> Option<i128> {
    match value {
        ConstValue::AbstractInt(v) => Some(*v as i128),
        ConstValue::I32(v) => Some(*v as i128),
        ConstValue::U32(v) => Some(*v as i128),
        ConstValue::I64(v) => Some(*v as i128),
        ConstValue::U64(v) => Some(*v as i128),
        _ => None,
    }
}

fn const_value_to_f64(value: &ConstValue) -> Option<f64> {
    match value {
        ConstValue::AbstractInt(v) => Some(*v as f64),
        ConstValue::AbstractFloat(v) => Some(*v),
        ConstValue::I32(v) => Some(*v as f64),
        ConstValue::U32(v) => Some(*v as f64),
        ConstValue::I64(v) => Some(*v as f64),
        ConstValue::U64(v) => Some(*v as f64),
        ConstValue::F16(v) => Some(crate::wgsl_lexer::F16::from_bits(*v).to_f64()),
        ConstValue::F32(v) => Some(*v as f64),
        ConstValue::F64(v) => Some(*v),
        _ => None,
    }
}

fn const_scalar_type(value: &ConstValue) -> Option<ScalarType> {
    match value {
        ConstValue::Bool(_) => Some(ScalarType::Bool),
        ConstValue::AbstractInt(_) => Some(ScalarType::AbstractInt),
        ConstValue::AbstractFloat(_) => Some(ScalarType::AbstractFloat),
        ConstValue::I32(_) => Some(ScalarType::I32),
        ConstValue::U32(_) => Some(ScalarType::U32),
        ConstValue::F16(_) => Some(ScalarType::F16),
        ConstValue::F32(_) => Some(ScalarType::F32),
        ConstValue::F64(_) => Some(ScalarType::F64),
        ConstValue::I64(_) => Some(ScalarType::I64),
        ConstValue::U64(_) => Some(ScalarType::U64),
        ConstValue::Vector(_) => None,
    }
}

fn const_value_is_float(value: &ConstValue) -> bool {
    match value {
        ConstValue::AbstractFloat(_)
        | ConstValue::F16(_)
        | ConstValue::F32(_)
        | ConstValue::F64(_) => true,
        _ => false,
    }
}

fn const_value_as_bool(value: &ConstValue) -> Option<bool> {
    match value {
        ConstValue::Bool(b) => Some(*b),
        ConstValue::AbstractInt(v) => Some(*v != 0),
        ConstValue::AbstractFloat(v) => Some(*v != 0.0),
        ConstValue::I32(v) => Some(*v != 0),
        ConstValue::U32(v) => Some(*v != 0),
        ConstValue::I64(v) => Some(*v != 0),
        ConstValue::U64(v) => Some(*v != 0),
        ConstValue::F16(v) => Some(*v & 0x7FFF != 0),
        ConstValue::F32(v) => Some(*v != 0.0),
        ConstValue::F64(v) => Some(*v != 0.0),
        ConstValue::Vector(_) => None,
    }
}

fn int_fits_i32(v: i128) -> bool {
    v >= -2147483648 && v <= 2147483647
}

fn int_fits_u32(v: i128) -> bool {
    v >= 0 && v <= 4294967295
}

fn int_fits_i64(v: i128) -> bool {
    v >= i64::MIN as i128 && v <= i64::MAX as i128
}

fn int_fits_u64(v: i128) -> bool {
    v >= 0 && v <= u64::MAX as i128
}

/// Convert a constant scalar value to `target` (WGSL scalar constructor
/// conversion rules: bool<->numeric coercion, float truncation, integer
/// range checks).
fn convert_const_scalar(
    value: &ConstValue,
    target: ScalarType,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    if value_is_vector(value) {
        return Err(const_eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "scalar conversion requires a scalar argument",
            span,
        ));
    }
    match target {
        ScalarType::Bool => match const_value_as_bool(value) {
            Some(b) => Ok(ConstValue::Bool(b)),
            None => Err(const_eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "cannot convert value to bool",
                span,
            )),
        },
        ScalarType::AbstractInt => {
            if let Some(v) = const_value_to_i128(value) {
                if int_fits_i64(v) {
                    return Ok(ConstValue::AbstractInt(v as i64));
                }
                return Err(const_eval_error(
                    ConstEvalErrorKind::OutOfRange,
                    "integer value is out of range for abstract-int",
                    span,
                ));
            }
            match value {
                ConstValue::Bool(b) => Ok(ConstValue::AbstractInt(if *b { 1 } else { 0 })),
                _ => Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "cannot convert a floating-point value to an abstract integer",
                    span,
                )),
            }
        }
        ScalarType::AbstractFloat => {
            if let Some(f) = const_value_to_f64(value) {
                if f.is_finite() {
                    return Ok(ConstValue::AbstractFloat(f));
                }
                return Err(const_eval_error(
                    ConstEvalErrorKind::OutOfRange,
                    "floating-point value is out of range for abstract-float",
                    span,
                ));
            }
            match value {
                ConstValue::Bool(b) => Ok(ConstValue::AbstractFloat(if *b { 1.0 } else { 0.0 })),
                _ => Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "cannot convert value to an abstract float",
                    span,
                )),
            }
        }
        ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64 => {
            let integer_value: Option<i128> = match value {
                ConstValue::Bool(b) => Some(if *b { 1 } else { 0 }),
                _ => {
                    if let Some(v) = const_value_to_i128(value) {
                        Some(v)
                    } else if const_value_is_float(value) {
                        let f = const_value_to_f64(value).unwrap_or(0.0);
                        if !f.is_finite() {
                            return Err(const_eval_error(
                                ConstEvalErrorKind::OutOfRange,
                                "non-finite floating-point value cannot be converted to an integer",
                                span,
                            ));
                        }
                        let t = f.trunc();
                        let lo = if target == ScalarType::U32 || target == ScalarType::U64 {
                            0.0
                        } else if target == ScalarType::I32 {
                            -2147483648.0
                        } else {
                            -9223372036854775808.0
                        };
                        let hi = if target == ScalarType::U32 {
                            4294967295.0
                        } else if target == ScalarType::I32 {
                            2147483647.0
                        } else if target == ScalarType::U64 {
                            18446744073709551616.0
                        } else {
                            9223372036854775808.0
                        };
                        if t < lo || (target == ScalarType::U64 && t >= hi) || t >= hi {
                            return Err(const_eval_error(
                                ConstEvalErrorKind::OutOfRange,
                                "floating-point value is out of range for the integer target type",
                                span,
                            ));
                        }
                        Some(t as i128)
                    } else {
                        None
                    }
                }
            };
            let v = match integer_value {
                Some(v) => v,
                None => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "cannot convert value to an integer",
                        span,
                    ));
                }
            };
            match target {
                ScalarType::I32 => {
                    if int_fits_i32(v) {
                        Ok(ConstValue::I32(v as i32))
                    } else {
                        Err(const_eval_error(
                            ConstEvalErrorKind::OutOfRange,
                            "integer value is out of range for i32",
                            span,
                        ))
                    }
                }
                ScalarType::U32 => {
                    if int_fits_u32(v) {
                        Ok(ConstValue::U32(v as u32))
                    } else {
                        Err(const_eval_error(
                            ConstEvalErrorKind::OutOfRange,
                            "integer value is out of range for u32",
                            span,
                        ))
                    }
                }
                ScalarType::I64 => {
                    if int_fits_i64(v) {
                        Ok(ConstValue::I64(v as i64))
                    } else {
                        Err(const_eval_error(
                            ConstEvalErrorKind::OutOfRange,
                            "integer value is out of range for i64",
                            span,
                        ))
                    }
                }
                _ => {
                    if int_fits_u64(v) {
                        Ok(ConstValue::U64(v as u64))
                    } else {
                        Err(const_eval_error(
                            ConstEvalErrorKind::OutOfRange,
                            "integer value is out of range for u64",
                            span,
                        ))
                    }
                }
            }
        }
        ScalarType::F16 | ScalarType::F32 | ScalarType::F64 => {
            let f = match value {
                ConstValue::Bool(b) => {
                    if *b {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => match const_value_to_f64(value) {
                    Some(f) => f,
                    None => {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::TypeMismatch,
                            "cannot convert value to a floating-point type",
                            span,
                        ));
                    }
                },
            };
            if !f.is_finite() {
                return Err(const_eval_error(
                    ConstEvalErrorKind::OutOfRange,
                    "floating-point value is not finite",
                    span,
                ));
            }
            if target == ScalarType::F16 {
                if f.abs() > 65504.0 {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::OutOfRange,
                        "floating-point value is out of range for f16",
                        span,
                    ));
                }
                Ok(ConstValue::F16(
                    crate::wgsl_lexer::F16::from_f64(f).to_bits(),
                ))
            } else if target == ScalarType::F32 {
                if f.abs() > f32::MAX as f64 {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::OutOfRange,
                        "floating-point value is out of range for f32",
                        span,
                    ));
                }
                Ok(ConstValue::F32(f as f32))
            } else {
                Ok(ConstValue::F64(f))
            }
        }
    }
}

fn value_is_vector(value: &ConstValue) -> bool {
    match value {
        ConstValue::Vector(_) => true,
        _ => false,
    }
}

/// Promote two scalar constants to a common kind following the WGSL
/// abstract-numeric conversion rules.
fn promote_const_pair(
    left: &ConstValue,
    right: &ConstValue,
    span: Span,
) -> Result<(ConstValue, ConstValue), ConstEvalError> {
    let lt = const_scalar_type(left);
    let rt = const_scalar_type(right);
    if lt.is_none() || rt.is_none() {
        return Err(const_eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "operator operands must be scalar values of compatible types",
            span,
        ));
    }
    let a = lt.unwrap_or(ScalarType::I32);
    let b = rt.unwrap_or(ScalarType::I32);
    if a == b {
        return Ok((left.clone(), right.clone()));
    }
    if a == ScalarType::AbstractInt && b == ScalarType::AbstractFloat {
        return Ok((
            ConstValue::AbstractFloat(const_value_to_f64(left).unwrap_or(0.0)),
            right.clone(),
        ));
    }
    if b == ScalarType::AbstractInt && a == ScalarType::AbstractFloat {
        return Ok((
            left.clone(),
            ConstValue::AbstractFloat(const_value_to_f64(right).unwrap_or(0.0)),
        ));
    }
    if a == ScalarType::AbstractInt {
        return Ok((
            convert_const_scalar(left, b, span)?,
            right.clone(),
        ));
    }
    if b == ScalarType::AbstractInt {
        return Ok((
            left.clone(),
            convert_const_scalar(right, a, span)?,
        ));
    }
    if a == ScalarType::AbstractFloat {
        return Ok((
            convert_const_scalar(left, b, span)?,
            right.clone(),
        ));
    }
    if b == ScalarType::AbstractFloat {
        return Ok((
            left.clone(),
            convert_const_scalar(right, a, span)?,
        ));
    }
    Err(const_eval_error(
        ConstEvalErrorKind::TypeMismatch,
        "operator operands have incompatible types",
        span,
    ))
}

fn const_float_arith(
    op: BinaryOp,
    x: f64,
    y: f64,
    span: Span,
) -> Result<f64, ConstEvalError> {
    let value = match op {
        BinaryOp::Add => x + y,
        BinaryOp::Subtract => x - y,
        BinaryOp::Multiply => x * y,
        BinaryOp::Divide => {
            if y == 0.0 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "division by zero in a constant expression",
                    span,
                ));
            }
            x / y
        }
        BinaryOp::Remainder => {
            if y == 0.0 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::DivisionByZero,
                    "remainder by zero in a constant expression",
                    span,
                ));
            }
            x - y * (x / y).trunc()
        }
        _ => {
            return Err(const_eval_error(
                ConstEvalErrorKind::InvalidOperation,
                "operator is not an arithmetic operator",
                span,
            ));
        }
    };
    if !value.is_finite() {
        return Err(const_eval_error(
            ConstEvalErrorKind::Overflow,
            "arithmetic overflow in a constant expression",
            span,
        ));
    }
    Ok(value)
}

/// Apply an arithmetic operator to two already-promoted scalar constants of
/// the same type.
fn const_arith_same(
    op: BinaryOp,
    left: &ConstValue,
    right: &ConstValue,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    match (left, right) {
        (ConstValue::I32(x), ConstValue::I32(y)) => {
            let x = *x;
            let y = *y;
            let value = match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Subtract => x.wrapping_sub(y),
                BinaryOp::Multiply => x.wrapping_mul(y),
                BinaryOp::Divide => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer division by zero in a constant expression",
                            span,
                        ));
                    }
                    if x == i32::MIN && y == -1 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::Overflow,
                            "integer division overflow in a constant expression",
                            span,
                        ));
                    }
                    x / y
                }
                BinaryOp::Remainder => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer remainder by zero in a constant expression",
                            span,
                        ));
                    }
                    if x == i32::MIN && y == -1 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::Overflow,
                            "integer remainder overflow in a constant expression",
                            span,
                        ));
                    }
                    x % y
                }
                _ => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::InvalidOperation,
                        "unsupported integer arithmetic operator",
                        span,
                    ));
                }
            };
            Ok(ConstValue::I32(value))
        }
        (ConstValue::U32(x), ConstValue::U32(y)) => {
            let x = *x;
            let y = *y;
            let value = match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Subtract => x.wrapping_sub(y),
                BinaryOp::Multiply => x.wrapping_mul(y),
                BinaryOp::Divide => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer division by zero in a constant expression",
                            span,
                        ));
                    }
                    x / y
                }
                BinaryOp::Remainder => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer remainder by zero in a constant expression",
                            span,
                        ));
                    }
                    x % y
                }
                _ => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::InvalidOperation,
                        "unsupported integer arithmetic operator",
                        span,
                    ));
                }
            };
            Ok(ConstValue::U32(value))
        }
        (ConstValue::I64(x), ConstValue::I64(y)) => {
            let x = *x;
            let y = *y;
            let value = match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Subtract => x.wrapping_sub(y),
                BinaryOp::Multiply => x.wrapping_mul(y),
                BinaryOp::Divide => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer division by zero in a constant expression",
                            span,
                        ));
                    }
                    if x == i64::MIN && y == -1 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::Overflow,
                            "integer division overflow in a constant expression",
                            span,
                        ));
                    }
                    x / y
                }
                BinaryOp::Remainder => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer remainder by zero in a constant expression",
                            span,
                        ));
                    }
                    if x == i64::MIN && y == -1 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::Overflow,
                            "integer remainder overflow in a constant expression",
                            span,
                        ));
                    }
                    x % y
                }
                _ => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::InvalidOperation,
                        "unsupported integer arithmetic operator",
                        span,
                    ));
                }
            };
            Ok(ConstValue::I64(value))
        }
        (ConstValue::U64(x), ConstValue::U64(y)) => {
            let x = *x;
            let y = *y;
            let value = match op {
                BinaryOp::Add => x.wrapping_add(y),
                BinaryOp::Subtract => x.wrapping_sub(y),
                BinaryOp::Multiply => x.wrapping_mul(y),
                BinaryOp::Divide => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer division by zero in a constant expression",
                            span,
                        ));
                    }
                    x / y
                }
                BinaryOp::Remainder => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer remainder by zero in a constant expression",
                            span,
                        ));
                    }
                    x % y
                }
                _ => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::InvalidOperation,
                        "unsupported integer arithmetic operator",
                        span,
                    ));
                }
            };
            Ok(ConstValue::U64(value))
        }
        (ConstValue::AbstractInt(x), ConstValue::AbstractInt(y)) => {
            let x = *x;
            let y = *y;
            let value = match op {
                BinaryOp::Add => x.checked_add(y),
                BinaryOp::Subtract => x.checked_sub(y),
                BinaryOp::Multiply => x.checked_mul(y),
                BinaryOp::Divide => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer division by zero in a constant expression",
                            span,
                        ));
                    }
                    if x == i64::MIN && y == -1 {
                        None
                    } else {
                        Some(x / y)
                    }
                }
                BinaryOp::Remainder => {
                    if y == 0 {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::DivisionByZero,
                            "integer remainder by zero in a constant expression",
                            span,
                        ));
                    }
                    if x == i64::MIN && y == -1 {
                        None
                    } else {
                        Some(x % y)
                    }
                }
                _ => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::InvalidOperation,
                        "unsupported integer arithmetic operator",
                        span,
                    ));
                }
            };
            match value {
                Some(v) => Ok(ConstValue::AbstractInt(v)),
                None => Err(const_eval_error(
                    ConstEvalErrorKind::Overflow,
                    "abstract-integer overflow in a constant expression",
                    span,
                )),
            }
        }
        (ConstValue::F32(x), ConstValue::F32(y)) => {
            let value = const_float_arith(op, *x as f64, *y as f64, span)?;
            if value.abs() > f32::MAX as f64 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::Overflow,
                    "f32 overflow in a constant expression",
                    span,
                ));
            }
            Ok(ConstValue::F32(value as f32))
        }
        (ConstValue::F64(x), ConstValue::F64(y)) => {
            let value = const_float_arith(op, *x, *y, span)?;
            Ok(ConstValue::F64(value))
        }
        (ConstValue::AbstractFloat(x), ConstValue::AbstractFloat(y)) => {
            let value = const_float_arith(op, *x, *y, span)?;
            Ok(ConstValue::AbstractFloat(value))
        }
        (ConstValue::F16(x), ConstValue::F16(y)) => {
            let fx = crate::wgsl_lexer::F16::from_bits(*x).to_f64();
            let fy = crate::wgsl_lexer::F16::from_bits(*y).to_f64();
            let value = const_float_arith(op, fx, fy, span)?;
            if value.abs() > 65504.0 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::Overflow,
                    "f16 overflow in a constant expression",
                    span,
                ));
            }
            Ok(ConstValue::F16(
                crate::wgsl_lexer::F16::from_f64(value).to_bits(),
            ))
        }
        _ => Err(const_eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "operator operands have incompatible types",
            span,
        )),
    }
}

fn const_compare_same(op: BinaryOp, left: &ConstValue, right: &ConstValue) -> Option<bool> {
    let ordering: i32 = match (left, right) {
        (ConstValue::Bool(a), ConstValue::Bool(b)) => {
            if op == BinaryOp::Equal {
                return Some(a == b);
            }
            if op == BinaryOp::NotEqual {
                return Some(a != b);
            }
            return None;
        }
        (ConstValue::I32(a), ConstValue::I32(b)) => {
            if a < b {
                -1
            } else if a > b {
                1
            } else {
                0
            }
        }
        (ConstValue::U32(a), ConstValue::U32(b)) => {
            if a < b {
                -1
            } else if a > b {
                1
            } else {
                0
            }
        }
        (ConstValue::I64(a), ConstValue::I64(b)) => {
            if a < b {
                -1
            } else if a > b {
                1
            } else {
                0
            }
        }
        (ConstValue::U64(a), ConstValue::U64(b)) => {
            if a < b {
                -1
            } else if a > b {
                1
            } else {
                0
            }
        }
        (ConstValue::AbstractInt(a), ConstValue::AbstractInt(b)) => {
            if a < b {
                -1
            } else if a > b {
                1
            } else {
                0
            }
        }
        (ConstValue::F32(a), ConstValue::F32(b)) => {
            if a < b {
                -1
            } else if a > b {
                1
            } else {
                0
            }
        }
        (ConstValue::F64(a), ConstValue::F64(b)) => {
            if a < b {
                -1
            } else if a > b {
                1
            } else {
                0
            }
        }
        (ConstValue::AbstractFloat(a), ConstValue::AbstractFloat(b)) => {
            if a < b {
                -1
            } else if a > b {
                1
            } else {
                0
            }
        }
        (ConstValue::F16(a), ConstValue::F16(b)) => {
            let fa = crate::wgsl_lexer::F16::from_bits(*a).to_f64();
            let fb = crate::wgsl_lexer::F16::from_bits(*b).to_f64();
            if fa < fb {
                -1
            } else if fa > fb {
                1
            } else {
                0
            }
        }
        _ => return None,
    };
    match op {
        BinaryOp::Equal => Some(ordering == 0),
        BinaryOp::NotEqual => Some(ordering != 0),
        BinaryOp::LessThan => Some(ordering < 0),
        BinaryOp::LessThanEqual => Some(ordering <= 0),
        BinaryOp::GreaterThan => Some(ordering > 0),
        BinaryOp::GreaterThanEqual => Some(ordering >= 0),
        _ => None,
    }
}

fn const_shift(
    op: BinaryOp,
    left: &ConstValue,
    right: &ConstValue,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    let shift_value = match right {
        ConstValue::U32(v) => Some(*v as i128),
        ConstValue::AbstractInt(v) => Some(*v as i128),
        _ => None,
    };
    let shift = match shift_value {
        Some(v) => v,
        None => {
            return Err(const_eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "shift count must be u32 or an abstract integer",
                span,
            ));
        }
    };
    let width: i128 = match left {
        ConstValue::U32(_) | ConstValue::I32(_) => 32,
        ConstValue::U64(_) | ConstValue::I64(_) | ConstValue::AbstractInt(_) => 64,
        _ => {
            return Err(const_eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "shifted value must be an integer",
                span,
            ));
        }
    };
    if shift < 0 || shift >= width {
        return Err(const_eval_error(
            ConstEvalErrorKind::OutOfRange,
            "shift count is out of range in a constant expression",
            span,
        ));
    }
    let n = shift as u32;
    let result = match left {
        ConstValue::I32(v) => {
            if op == BinaryOp::ShiftLeft {
                ConstValue::I32(v.wrapping_shl(n))
            } else {
                ConstValue::I32(v.wrapping_shr(n))
            }
        }
        ConstValue::U32(v) => {
            if op == BinaryOp::ShiftLeft {
                ConstValue::U32(v.wrapping_shl(n))
            } else {
                ConstValue::U32(v.wrapping_shr(n))
            }
        }
        ConstValue::I64(v) => {
            if op == BinaryOp::ShiftLeft {
                ConstValue::I64(v.wrapping_shl(n))
            } else {
                ConstValue::I64(v.wrapping_shr(n))
            }
        }
        ConstValue::U64(v) => {
            if op == BinaryOp::ShiftLeft {
                ConstValue::U64(v.wrapping_shl(n))
            } else {
                ConstValue::U64(v.wrapping_shr(n))
            }
        }
        _ => {
            let v = match left {
                ConstValue::AbstractInt(v) => *v,
                _ => 0,
            };
            if op == BinaryOp::ShiftLeft {
                ConstValue::AbstractInt(v.wrapping_shl(n))
            } else {
                ConstValue::AbstractInt(v.wrapping_shr(n))
            }
        }
    };
    Ok(result)
}

fn const_scalar_binary(
    op: BinaryOp,
    left: &ConstValue,
    right: &ConstValue,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    if op == BinaryOp::ShiftLeft || op == BinaryOp::ShiftRight {
        return const_shift(op, left, right, span);
    }
    if op == BinaryOp::And || op == BinaryOp::Or {
        match (left, right) {
            (ConstValue::Bool(a), ConstValue::Bool(b)) => {
                if op == BinaryOp::And {
                    return Ok(ConstValue::Bool(*a && *b));
                }
                return Ok(ConstValue::Bool(*a || *b));
            }
            _ => {
                return Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "logical operators require bool operands",
                    span,
                ));
            }
        }
    }
    let both_bool = match (left, right) {
        (ConstValue::Bool(_), ConstValue::Bool(_)) => true,
        _ => false,
    };
    if both_bool {
        if op == BinaryOp::BitAnd {
            return Ok(ConstValue::Bool(
                const_value_as_bool(left).unwrap_or(false) && const_value_as_bool(right).unwrap_or(false),
            ));
        }
        if op == BinaryOp::BitOr {
            return Ok(ConstValue::Bool(
                const_value_as_bool(left).unwrap_or(false) || const_value_as_bool(right).unwrap_or(false),
            ));
        }
        if op == BinaryOp::Equal || op == BinaryOp::NotEqual {
            match const_compare_same(op, left, right) {
                Some(b) => return Ok(ConstValue::Bool(b)),
                None => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::InvalidOperation,
                        "unsupported boolean comparison",
                        span,
                    ));
                }
            }
        }
        return Err(const_eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "operator is not defined for bool operands",
            span,
        ));
    }
    let (a, b) = promote_const_pair(left, right, span)?;
    match op {
        BinaryOp::Add
        | BinaryOp::Subtract
        | BinaryOp::Multiply
        | BinaryOp::Divide
        | BinaryOp::Remainder => const_arith_same(op, &a, &b, span),
        BinaryOp::Equal
        | BinaryOp::NotEqual
        | BinaryOp::LessThan
        | BinaryOp::LessThanEqual
        | BinaryOp::GreaterThan
        | BinaryOp::GreaterThanEqual => match const_compare_same(op, &a, &b) {
            Some(b) => Ok(ConstValue::Bool(b)),
            None => Err(const_eval_error(
                ConstEvalErrorKind::InvalidOperation,
                "unsupported comparison in a constant expression",
                span,
            )),
        },
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
            let result = match (&a, &b) {
                (ConstValue::I32(x), ConstValue::I32(y)) => ConstValue::I32(match op {
                    BinaryOp::BitAnd => x & y,
                    BinaryOp::BitOr => x | y,
                    _ => x ^ y,
                }),
                (ConstValue::U32(x), ConstValue::U32(y)) => ConstValue::U32(match op {
                    BinaryOp::BitAnd => x & y,
                    BinaryOp::BitOr => x | y,
                    _ => x ^ y,
                }),
                (ConstValue::I64(x), ConstValue::I64(y)) => ConstValue::I64(match op {
                    BinaryOp::BitAnd => x & y,
                    BinaryOp::BitOr => x | y,
                    _ => x ^ y,
                }),
                (ConstValue::U64(x), ConstValue::U64(y)) => ConstValue::U64(match op {
                    BinaryOp::BitAnd => x & y,
                    BinaryOp::BitOr => x | y,
                    _ => x ^ y,
                }),
                (ConstValue::AbstractInt(x), ConstValue::AbstractInt(y)) => {
                    ConstValue::AbstractInt(match op {
                        BinaryOp::BitAnd => x & y,
                        BinaryOp::BitOr => x | y,
                        _ => x ^ y,
                    })
                }
                _ => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "bitwise operators require integer operands",
                        span,
                    ));
                }
            };
            Ok(result)
        }
        _ => Err(const_eval_error(
            ConstEvalErrorKind::InvalidOperation,
            "unsupported binary operator in a constant expression",
            span,
        )),
    }
}

fn const_negate(value: &ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
    match value {
        ConstValue::I32(v) => Ok(ConstValue::I32(v.wrapping_neg())),
        ConstValue::I64(v) => Ok(ConstValue::I64(v.wrapping_neg())),
        ConstValue::F32(v) => Ok(ConstValue::F32(-v)),
        ConstValue::F64(v) => Ok(ConstValue::F64(-v)),
        ConstValue::F16(v) => {
            let f = crate::wgsl_lexer::F16::from_bits(*v).to_f64();
            Ok(ConstValue::F16(
                crate::wgsl_lexer::F16::from_f64(-f).to_bits(),
            ))
        }
        ConstValue::AbstractInt(v) => match v.checked_neg() {
            Some(r) => Ok(ConstValue::AbstractInt(r)),
            None => Err(const_eval_error(
                ConstEvalErrorKind::Overflow,
                "integer negation overflow in a constant expression",
                span,
            )),
        },
        ConstValue::AbstractFloat(v) => Ok(ConstValue::AbstractFloat(-v)),
        _ => Err(const_eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "unary minus is not defined for this value",
            span,
        )),
    }
}

fn const_bitnot(value: &ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
    match value {
        ConstValue::I32(v) => Ok(ConstValue::I32(!v)),
        ConstValue::U32(v) => Ok(ConstValue::U32(!v)),
        ConstValue::I64(v) => Ok(ConstValue::I64(!v)),
        ConstValue::U64(v) => Ok(ConstValue::U64(!v)),
        ConstValue::AbstractInt(v) => Ok(ConstValue::AbstractInt(!v)),
        _ => Err(const_eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "bitwise complement requires an integer value",
            span,
        )),
    }
}

fn const_abs(value: &ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
    match value {
        ConstValue::I32(v) => Ok(ConstValue::I32(v.wrapping_abs())),
        ConstValue::I64(v) => Ok(ConstValue::I64(v.wrapping_abs())),
        ConstValue::U32(_) | ConstValue::U64(_) => Ok(value.clone()),
        ConstValue::F32(v) => Ok(ConstValue::F32(v.abs())),
        ConstValue::F64(v) => Ok(ConstValue::F64(v.abs())),
        ConstValue::F16(v) => Ok(ConstValue::F16(*v & 0x7FFF)),
        ConstValue::AbstractInt(v) => match v.checked_abs() {
            Some(r) => Ok(ConstValue::AbstractInt(r)),
            None => Err(const_eval_error(
                ConstEvalErrorKind::Overflow,
                "absolute value overflow in a constant expression",
                span,
            )),
        },
        ConstValue::AbstractFloat(v) => Ok(ConstValue::AbstractFloat(v.abs())),
        _ => Err(const_eval_error(
            ConstEvalErrorKind::TypeMismatch,
            "abs requires a numeric value",
            span,
        )),
    }
}

fn const_minmax(
    left: &ConstValue,
    right: &ConstValue,
    want_max: bool,
    span: Span,
) -> Result<ConstValue, ConstEvalError> {
    let (a, b) = promote_const_pair(left, right, span)?;
    let take_left = match const_compare_same(BinaryOp::GreaterThanEqual, &a, &b) {
        Some(ge) => {
            if want_max {
                ge
            } else {
                !ge
            }
        }
        None => {
            return Err(const_eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "min/max require numeric arguments",
                span,
            ));
        }
    };
    if take_left {
        Ok(a)
    } else {
        Ok(b)
    }
}

fn parse_swizzle(field: &str, size: u8) -> Option<Vec<u8>> {
    let bytes = field.as_bytes();
    if bytes.len() == 0 || bytes.len() > 4 {
        return None;
    }
    let first = bytes[0];
    let xyzw = first == b'x' || first == b'y' || first == b'z' || first == b'w';
    let rgba = first == b'r' || first == b'g' || first == b'b' || first == b'a';
    if !xyzw && !rgba {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        let index: u8 = if xyzw {
            if ch == b'x' {
                0
            } else if ch == b'y' {
                1
            } else if ch == b'z' {
                2
            } else if ch == b'w' {
                3
            } else {
                return None;
            }
        } else if ch == b'r' {
            0
        } else if ch == b'g' {
            1
        } else if ch == b'b' {
            2
        } else if ch == b'a' {
            3
        } else {
            return None;
        };
        if index >= size {
            return None;
        }
        out.push(index);
        i += 1;
    }
    Some(out)
}

impl<'a> Checker<'a> {
    fn concretize_type(&self, ty: &Type) -> Type {
        match ty {
            Type::Scalar(s) => Type::Scalar(s.concretize()),
            Type::Vector { size, element } => Type::Vector {
                size: *size,
                element: element.concretize(),
            },
            Type::Matrix {
                columns,
                rows,
                element,
            } => Type::Matrix {
                columns: *columns,
                rows: *rows,
                element: element.concretize(),
            },
            Type::Array { element, size } => Type::Array {
                element: Box::new(self.concretize_type(element)),
                size: *size,
            },
            other => other.clone(),
        }
    }

    fn coerce_const_value(
        &mut self,
        value: ConstValue,
        ty: &Type,
        span: Span,
    ) -> Result<ConstValue, ConstEvalError> {
        match ty {
            Type::Scalar(target) => convert_const_scalar(&value, *target, span),
            Type::Vector { size, element } => match value {
                ConstValue::Vector(elements) => {
                    if elements.len() != *size as usize {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::TypeMismatch,
                            "vector constant has the wrong number of components",
                            span,
                        ));
                    }
                    let mut out: Vec<ConstValue> = Vec::new();
                    let mut i: usize = 0;
                    while i < elements.len() {
                        out.push(convert_const_scalar(&elements[i], *element, span)?);
                        i += 1;
                    }
                    Ok(ConstValue::Vector(out))
                }
                _ => Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "expected a vector constant",
                    span,
                )),
            },
            _ => Err(const_eval_error(
                ConstEvalErrorKind::Unsupported,
                "constant evaluation of this type is not supported by the mini evaluator",
                span,
            )),
        }
    }

    fn eval_const_literal(&mut self, literal: &Literal, span: Span) -> Result<ConstValue, ConstEvalError> {
        match literal {
            Literal::Bool(b) => Ok(ConstValue::Bool(*b)),
            Literal::Number(number) => match number {
                Number::AbstractInt(v) => Ok(ConstValue::AbstractInt(*v)),
                Number::AbstractFloat(v) => Ok(ConstValue::AbstractFloat(*v)),
                Number::I32(v) => Ok(ConstValue::I32(*v)),
                Number::U32(v) => Ok(ConstValue::U32(*v)),
                Number::I64(v) => Ok(ConstValue::I64(*v)),
                Number::U64(v) => Ok(ConstValue::U64(*v)),
                Number::F16(v) => Ok(ConstValue::F16(v.to_bits())),
                Number::F32(v) => Ok(ConstValue::F32(*v)),
                Number::F64(v) => Ok(ConstValue::F64(*v)),
            },
            Literal::String(_) => Err(const_eval_error(
                ConstEvalErrorKind::Unsupported,
                "string literals are not constant numeric values",
                span,
            )),
        }
    }

    fn eval_const_ident(&mut self, name: &str, span: Span) -> Result<ConstValue, ConstEvalError> {
        if self.current_function.is_some() {
            if let Some(local) = self.find_local(name) {
                return match local.kind {
                    LocalKind::Const { value } => match value {
                        Some(v) => Ok(v),
                        None => Err(const_eval_error(
                            ConstEvalErrorKind::Unsupported,
                            "local constant could not be evaluated",
                            span,
                        )),
                    },
                    _ => Err(const_eval_error(
                        ConstEvalErrorKind::NotConstExpression,
                        "only const declarations may be referenced in a constant expression",
                        span,
                    )),
                };
            }
        }
        match self.find_symbol(name) {
            Some(Symbol::Const(id)) => {
                if self.const_state[id] == 1 {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::NotConstExpression,
                        "cyclic constant reference",
                        span,
                    ));
                }
                self.resolve_module_const(id);
                match &self.const_values[id] {
                    Some(v) => Ok(v.clone()),
                    None => Err(const_eval_error(
                        ConstEvalErrorKind::Unsupported,
                        "constant value could not be evaluated",
                        span,
                    )),
                }
            }
            Some(Symbol::Override(id)) => {
                if self.override_state[id] == 1 {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::NotConstExpression,
                        "cyclic override reference",
                        span,
                    ));
                }
                self.resolve_module_override(id);
                match &self.override_values[id] {
                    Some(v) => Ok(v.clone()),
                    None => {
                        if self.override_has_init[id] {
                            Err(const_eval_error(
                                ConstEvalErrorKind::Unsupported,
                                "override default value could not be evaluated",
                                span,
                            ))
                        } else {
                            Err(const_eval_error(
                                ConstEvalErrorKind::OverrideWithoutDefault,
                                "override has no default value",
                                span,
                            ))
                        }
                    }
                }
            }
            Some(Symbol::Global(_)) | Some(Symbol::Function(_)) => Err(const_eval_error(
                ConstEvalErrorKind::NotConstExpression,
                "only constants and overrides may be referenced in a constant expression",
                span,
            )),
            Some(Symbol::Struct(_)) | Some(Symbol::Alias(_)) => Err(const_eval_error(
                ConstEvalErrorKind::InvalidOperation,
                "a type name is not a constant value",
                span,
            )),
            None => Err(const_eval_error_owned(
                ConstEvalErrorKind::UnknownIdentifier,
                named("unknown identifier ", quoted(name).as_str(), " in a constant expression"),
                span,
            )),
        }
    }

    fn eval_const_unary(&mut self, op: UnaryOp, value: ConstValue, span: Span) -> Result<ConstValue, ConstEvalError> {
        match op {
            UnaryOp::Negate => match &value {
                ConstValue::Vector(elements) => {
                    let mut out: Vec<ConstValue> = Vec::new();
                    let mut i: usize = 0;
                    while i < elements.len() {
                        out.push(const_negate(&elements[i], span)?);
                        i += 1;
                    }
                    Ok(ConstValue::Vector(out))
                }
                _ => const_negate(&value, span),
            },
            UnaryOp::BitNot => match &value {
                ConstValue::Vector(elements) => {
                    let mut out: Vec<ConstValue> = Vec::new();
                    let mut i: usize = 0;
                    while i < elements.len() {
                        out.push(const_bitnot(&elements[i], span)?);
                        i += 1;
                    }
                    Ok(ConstValue::Vector(out))
                }
                _ => const_bitnot(&value, span),
            },
            UnaryOp::Not => match &value {
                ConstValue::Bool(b) => Ok(ConstValue::Bool(!*b)),
                ConstValue::Vector(elements) => {
                    let mut out: Vec<ConstValue> = Vec::new();
                    let mut i: usize = 0;
                    while i < elements.len() {
                        match &elements[i] {
                            ConstValue::Bool(b) => out.push(ConstValue::Bool(!*b)),
                            _ => {
                                return Err(const_eval_error(
                                    ConstEvalErrorKind::TypeMismatch,
                                    "logical not requires a bool value",
                                    span,
                                ));
                            }
                        }
                        i += 1;
                    }
                    Ok(ConstValue::Vector(out))
                }
                _ => Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "logical not requires a bool value",
                    span,
                )),
            },
            UnaryOp::Deref | UnaryOp::AddrOf => Err(const_eval_error(
                ConstEvalErrorKind::NotConstExpression,
                "pointer operations are not allowed in a constant expression",
                span,
            )),
        }
    }

    fn eval_const_binary(
        &mut self,
        op: BinaryOp,
        left: ConstValue,
        right: ConstValue,
        span: Span,
    ) -> Result<ConstValue, ConstEvalError> {
        match (&left, &right) {
            (ConstValue::Vector(a), ConstValue::Vector(b)) => {
                if a.len() != b.len() {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "vector operands have different sizes",
                        span,
                    ));
                }
                let mut out: Vec<ConstValue> = Vec::new();
                let mut i: usize = 0;
                while i < a.len() {
                    out.push(const_scalar_binary(op, &a[i], &b[i], span)?);
                    i += 1;
                }
                Ok(ConstValue::Vector(out))
            }
            (ConstValue::Vector(a), scalar) => {
                let allowed = match op {
                    BinaryOp::Add
                    | BinaryOp::Subtract
                    | BinaryOp::Multiply
                    | BinaryOp::Divide
                    | BinaryOp::Remainder
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::BitXor => true,
                    _ => false,
                };
                if !allowed {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "operator is not defined between a vector and a scalar",
                        span,
                    ));
                }
                let mut out: Vec<ConstValue> = Vec::new();
                let mut i: usize = 0;
                while i < a.len() {
                    out.push(const_scalar_binary(op, &a[i], scalar, span)?);
                    i += 1;
                }
                Ok(ConstValue::Vector(out))
            }
            (scalar, ConstValue::Vector(b)) => {
                let allowed = match op {
                    BinaryOp::Add
                    | BinaryOp::Subtract
                    | BinaryOp::Multiply
                    | BinaryOp::Divide
                    | BinaryOp::Remainder => true,
                    _ => false,
                };
                if !allowed {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "operator is not defined between a scalar and a vector",
                        span,
                    ));
                }
                let mut out: Vec<ConstValue> = Vec::new();
                let mut i: usize = 0;
                while i < b.len() {
                    out.push(const_scalar_binary(op, scalar, &b[i], span)?);
                    i += 1;
                }
                Ok(ConstValue::Vector(out))
            }
            _ => const_scalar_binary(op, &left, &right, span),
        }
    }

    fn eval_const_call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
        span: Span,
    ) -> Result<ConstValue, ConstEvalError> {
        let name: String;
        let template_args: Vec<TemplateArg>;
        match &callee.kind {
            ExprKind::Ident {
                name: callee_name,
                template_args: ta,
                ..
            } => {
                name = callee_name.clone();
                template_args = ta.clone();
            }
            _ => {
                return Err(const_eval_error(
                    ConstEvalErrorKind::Unsupported,
                    "constant function calls must use a named function",
                    span,
                ));
            }
        }
        let mut values: Vec<ConstValue> = Vec::new();
        let mut i: usize = 0;
        while i < args.len() {
            values.push(self.eval_const_expr(&args[i])?);
            i += 1;
        }
        // Scalar constructors.
        let mut scalar_target: Option<ScalarType> = None;
        match name.as_str() {
            "bool" => scalar_target = Some(ScalarType::Bool),
            "i32" => scalar_target = Some(ScalarType::I32),
            "u32" => scalar_target = Some(ScalarType::U32),
            "f16" => scalar_target = Some(ScalarType::F16),
            "f32" => scalar_target = Some(ScalarType::F32),
            "f64" => scalar_target = Some(ScalarType::F64),
            "i64" => scalar_target = Some(ScalarType::I64),
            "u64" => scalar_target = Some(ScalarType::U64),
            _ => {}
        }
        if scalar_target.is_some() {
            if template_args.len() != 0 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::InvalidOperation,
                    "scalar constructors do not take template arguments",
                    span,
                ));
            }
            if values.len() != 1 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "scalar constructors take exactly one argument",
                    span,
                ));
            }
            return convert_const_scalar(&values[0], scalar_target.unwrap_or(ScalarType::I32), span);
        }
        // Vector constructors.
        let mut vec_size: u8 = 0;
        if name == "vec2" {
            vec_size = 2;
        } else if name == "vec3" {
            vec_size = 3;
        } else if name == "vec4" {
            vec_size = 4;
        }
        if vec_size > 0 {
            let mut target_elem: Option<ScalarType> = None;
            if template_args.len() == 1 {
                match &template_args[0] {
                    TemplateArg::Type(t) => {
                        let resolved = self.resolve_type(t);
                        match resolved {
                            Type::Scalar(s) if s.is_concrete() => target_elem = Some(s),
                            _ => {
                                return Err(const_eval_error(
                                    ConstEvalErrorKind::InvalidOperation,
                                    "vector constructor element type must be a concrete scalar",
                                    span,
                                ));
                            }
                        }
                    }
                    _ => {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::InvalidOperation,
                            "vector constructor template argument must be a type",
                            span,
                        ));
                    }
                }
            } else if template_args.len() > 1 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::InvalidOperation,
                    "vector constructors take at most one template argument",
                    span,
                ));
            }
            let mut flat: Vec<ConstValue> = Vec::new();
            let mut k: usize = 0;
            while k < values.len() {
                match &values[k] {
                    ConstValue::Vector(elements) => {
                        let mut j: usize = 0;
                        while j < elements.len() {
                            flat.push(elements[j].clone());
                            j += 1;
                        }
                    }
                    scalar => flat.push(scalar.clone()),
                }
                k += 1;
            }
            if values.len() == 0 {
                let elem = target_elem.unwrap_or(ScalarType::AbstractInt);
                let mut zero: Vec<ConstValue> = Vec::new();
                let mut j: usize = 0;
                while j < vec_size as usize {
                    zero.push(convert_const_scalar(
                        &ConstValue::AbstractInt(0),
                        elem,
                        span,
                    )?);
                    j += 1;
                }
                return Ok(ConstValue::Vector(zero));
            }
            if flat.len() != vec_size as usize {
                return Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "vector constructor has the wrong number of components",
                    span,
                ));
            }
            let elem: ScalarType;
            if target_elem.is_some() {
                elem = target_elem.unwrap_or(ScalarType::F32);
            } else {
                let mut unified: Option<ScalarType> = None;
                let mut j: usize = 0;
                while j < flat.len() {
                    let t = match const_scalar_type(&flat[j]) {
                        Some(t) => t,
                        None => {
                            return Err(const_eval_error(
                                ConstEvalErrorKind::TypeMismatch,
                                "vector components must be scalars",
                                span,
                            ));
                        }
                    };
                    unified = match unified {
                        None => Some(t),
                        Some(prev) => match common_scalar_type(prev, t) {
                            Some(c) => Some(c),
                            None => {
                                return Err(const_eval_error(
                                    ConstEvalErrorKind::TypeMismatch,
                                    "vector components must have a common scalar type",
                                    span,
                                ));
                            }
                        },
                    };
                    j += 1;
                }
                elem = unified.unwrap_or(ScalarType::AbstractInt);
            }
            let mut out: Vec<ConstValue> = Vec::new();
            let mut j: usize = 0;
            while j < flat.len() {
                out.push(convert_const_scalar(&flat[j], elem, span)?);
                j += 1;
            }
            return Ok(ConstValue::Vector(out));
        }
        if name == "min" || name == "max" {
            if values.len() != 2 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "min/max take two arguments",
                    span,
                ));
            }
            let want_max = name == "max";
            match (&values[0], &values[1]) {
                (ConstValue::Vector(a), ConstValue::Vector(b)) => {
                    if a.len() != b.len() {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::TypeMismatch,
                            "min/max vector arguments must have the same size",
                            span,
                        ));
                    }
                    let mut out: Vec<ConstValue> = Vec::new();
                    let mut j: usize = 0;
                    while j < a.len() {
                        out.push(const_minmax(&a[j], &b[j], want_max, span)?);
                        j += 1;
                    }
                    return Ok(ConstValue::Vector(out));
                }
                (ConstValue::Vector(_), _) | (_, ConstValue::Vector(_)) => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "min/max arguments must have matching vector/scalar shapes",
                        span,
                    ));
                }
                _ => return const_minmax(&values[0], &values[1], want_max, span),
            }
        }
        if name == "clamp" {
            if values.len() != 3 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "clamp takes three arguments",
                    span,
                ));
            }
            match (&values[0], &values[1], &values[2]) {
                (ConstValue::Vector(a), ConstValue::Vector(b), ConstValue::Vector(c)) => {
                    if a.len() != b.len() || a.len() != c.len() {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::TypeMismatch,
                            "clamp vector arguments must have the same size",
                            span,
                        ));
                    }
                    let mut out: Vec<ConstValue> = Vec::new();
                    let mut j: usize = 0;
                    while j < a.len() {
                        let low = const_minmax(&a[j], &b[j], true, span)?;
                        out.push(const_minmax(&low, &c[j], false, span)?);
                        j += 1;
                    }
                    return Ok(ConstValue::Vector(out));
                }
                (ConstValue::Vector(_), _, _)
                | (_, ConstValue::Vector(_), _)
                | (_, _, ConstValue::Vector(_)) => {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::TypeMismatch,
                        "clamp arguments must have matching vector/scalar shapes",
                        span,
                    ));
                }
                _ => {
                    let low = const_minmax(&values[0], &values[1], true, span)?;
                    return const_minmax(&low, &values[2], false, span);
                }
            }
        }
        if name == "abs" {
            if values.len() != 1 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "abs takes one argument",
                    span,
                ));
            }
            match &values[0] {
                ConstValue::Vector(elements) => {
                    let mut out: Vec<ConstValue> = Vec::new();
                    let mut j: usize = 0;
                    while j < elements.len() {
                        out.push(const_abs(&elements[j], span)?);
                        j += 1;
                    }
                    return Ok(ConstValue::Vector(out));
                }
                scalar => return const_abs(scalar, span),
            }
        }
        if name == "select" {
            if values.len() != 3 {
                return Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "select takes three arguments",
                    span,
                ));
            }
            return match (&values[0], &values[1], &values[2]) {
                (ConstValue::Bool(t_val), ConstValue::Bool(f_val), ConstValue::Bool(c)) => {
                    if *c {
                        Ok(ConstValue::Bool(*t_val))
                    } else {
                        Ok(ConstValue::Bool(*f_val))
                    }
                }
                (ConstValue::Vector(a), ConstValue::Vector(b), ConstValue::Vector(c)) => {
                    if a.len() != b.len() || a.len() != c.len() {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::TypeMismatch,
                            "select vector arguments must have the same size",
                            span,
                        ));
                    }
                    let mut out: Vec<ConstValue> = Vec::new();
                    let mut j: usize = 0;
                    while j < a.len() {
                        let cond = match &c[j] {
                            ConstValue::Bool(v) => *v,
                            _ => {
                                return Err(const_eval_error(
                                    ConstEvalErrorKind::TypeMismatch,
                                    "select condition vector must contain bools",
                                    span,
                                ));
                            }
                        };
                        if cond {
                            out.push(b[j].clone());
                        } else {
                            out.push(a[j].clone());
                        }
                        j += 1;
                    }
                    Ok(ConstValue::Vector(out))
                }
                (_, _, ConstValue::Bool(c)) => {
                    if *c {
                        Ok(values[1].clone())
                    } else {
                        Ok(values[0].clone())
                    }
                }
                _ => Err(const_eval_error(
                    ConstEvalErrorKind::TypeMismatch,
                    "select arguments have incompatible types",
                    span,
                )),
            };
        }
        // User-defined functions and unrecognised calls are not const.
        match self.find_symbol(name.as_str()) {
            Some(Symbol::Function(_)) => Err(const_eval_error(
                ConstEvalErrorKind::NotConstExpression,
                "user-defined function calls are not allowed in a constant expression",
                span,
            )),
            Some(_) => Err(const_eval_error(
                ConstEvalErrorKind::NotConstExpression,
                "this call is not allowed in a constant expression",
                span,
            )),
            None => Err(const_eval_error(
                ConstEvalErrorKind::Unsupported,
                "constant function call could not be evaluated by the mini evaluator",
                span,
            )),
        }
    }

    fn eval_const_expr(&mut self, expr: &Expr) -> Result<ConstValue, ConstEvalError> {
        match &expr.kind {
            ExprKind::Literal(literal) => self.eval_const_literal(literal, expr.span),
            ExprKind::Paren { inner } => self.eval_const_expr(inner),
            ExprKind::Ident {
                name,
                name_span,
                template_args,
                ..
            } => {
                if template_args.len() > 0 {
                    return Err(const_eval_error(
                        ConstEvalErrorKind::InvalidOperation,
                        "template arguments are not allowed on a constant identifier",
                        expr.span,
                    ));
                }
                self.eval_const_ident(name.as_str(), *name_span)
            }
            ExprKind::Unary { op, operand } => {
                let value = self.eval_const_expr(operand)?;
                self.eval_const_unary(*op, value, expr.span)
            }
            ExprKind::Binary { op, left, right } => {
                if *op == BinaryOp::And || *op == BinaryOp::Or {
                    let l = self.eval_const_expr(left)?;
                    match l {
                        ConstValue::Bool(b) => {
                            if *op == BinaryOp::And && !b {
                                return Ok(ConstValue::Bool(false));
                            }
                            if *op == BinaryOp::Or && b {
                                return Ok(ConstValue::Bool(true));
                            }
                            let r = self.eval_const_expr(right)?;
                            match r {
                                ConstValue::Bool(rb) => Ok(ConstValue::Bool(rb)),
                                _ => Err(const_eval_error(
                                    ConstEvalErrorKind::TypeMismatch,
                                    "logical operators require bool operands",
                                    expr.span,
                                )),
                            }
                        }
                        _ => Err(const_eval_error(
                            ConstEvalErrorKind::TypeMismatch,
                            "logical operators require bool operands",
                            expr.span,
                        )),
                    }
                } else {
                    let l = self.eval_const_expr(left)?;
                    let r = self.eval_const_expr(right)?;
                    self.eval_const_binary(*op, l, r, expr.span)
                }
            }
            ExprKind::Call { callee, args } => self.eval_const_call(callee, args, expr.span),
            ExprKind::Member {
                base,
                field,
                field_span,
            } => {
                let base_value = self.eval_const_expr(base)?;
                match base_value {
                    ConstValue::Vector(elements) => match parse_swizzle(field.as_str(), elements.len() as u8) {
                        Some(indices) => {
                            if indices.len() == 1 {
                                Ok(elements[indices[0] as usize].clone())
                            } else {
                                let mut out: Vec<ConstValue> = Vec::new();
                                let mut i: usize = 0;
                                while i < indices.len() {
                                    out.push(elements[indices[i] as usize].clone());
                                    i += 1;
                                }
                                Ok(ConstValue::Vector(out))
                            }
                        }
                        None => Err(const_eval_error(
                            ConstEvalErrorKind::InvalidOperation,
                            "invalid vector swizzle",
                            *field_span,
                        )),
                    },
                    _ => Err(const_eval_error(
                        ConstEvalErrorKind::Unsupported,
                        "member access on this constant is not supported by the mini evaluator",
                        expr.span,
                    )),
                }
            }
            ExprKind::Index { base, index } => {
                let base_value = self.eval_const_expr(base)?;
                let index_value = self.eval_const_expr(index)?;
                let idx = match const_value_to_i128(&index_value) {
                    Some(v) => v,
                    None => {
                        return Err(const_eval_error(
                            ConstEvalErrorKind::TypeMismatch,
                            "vector index must be an integer",
                            index.span,
                        ));
                    }
                };
                match base_value {
                    ConstValue::Vector(elements) => {
                        if idx < 0 || idx >= elements.len() as i128 {
                            return Err(const_eval_error(
                                ConstEvalErrorKind::OutOfRange,
                                "constant vector index is out of range",
                                index.span,
                            ));
                        }
                        Ok(elements[idx as usize].clone())
                    }
                    _ => Err(const_eval_error(
                        ConstEvalErrorKind::Unsupported,
                        "indexing this constant is not supported by the mini evaluator",
                        expr.span,
                    )),
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Const / override declarations
    // ------------------------------------------------------------------

    fn handle_const_init_eval_error(&mut self, err: ConstEvalError) {
        match err.kind {
            ConstEvalErrorKind::DivisionByZero
            | ConstEvalErrorKind::Overflow
            | ConstEvalErrorKind::OutOfRange
            | ConstEvalErrorKind::InvalidOperation => {
                self.err_owned(SemanticErrorKind::InvalidConstantExpression, err.span, err.message);
            }
            _ => {}
        }
    }

    fn resolve_module_const(&mut self, id: usize) {
        if id >= self.const_ast.len() {
            return;
        }
        if self.const_state[id] == 2 {
            return;
        }
        let decl = self.const_ast[id];
        if self.const_state[id] == 1 {
            if !self.has_error_at(SemanticErrorKind::CyclicConstant, decl.name_span) {
                let mut message = String::new();
                message.push_str("cyclic constant declaration involving ");
                message.push_str(quoted(decl.name.as_str()).as_str());
                self.err_owned(SemanticErrorKind::CyclicConstant, decl.name_span, message);
            }
            return;
        }
        self.const_state[id] = 1;
        self.const_context_depth += 1;
        let init_ty = self.check_expr(&decl.init).ty;
        self.const_context_depth -= 1;
        let mut final_ty = init_ty.clone();
        if let Some(ast_ty) = &decl.ty {
            let declared = self.resolve_type(ast_ty);
            self.ensure_structs_in_type(&declared);
            if !declared.is_error() {
                if !type_is_constructible(&declared, &self.structs) {
                    self.err(
                        SemanticErrorKind::NotConstructible,
                        ast_ty.span,
                        "const declaration type must be constructible",
                    );
                }
                if !init_ty.is_error() {
                    self.check_assignable_expr(
                        &decl.init,
                        &init_ty,
                        &declared,
                        "const initializer",
                        SemanticErrorKind::TypeMismatch,
                    );
                }
            }
            final_ty = declared;
        } else if !init_ty.is_error() {
            if !type_is_constructible(&init_ty, &self.structs) {
                self.err(
                    SemanticErrorKind::NotConstructible,
                    decl.init.span,
                    "const initializer must have a constructible type",
                );
                final_ty = Type::Error;
            }
        }
        let mut value: Option<ConstValue> = None;
        if !final_ty.is_error() && !final_ty.is_void() {
            match self.eval_const_expr(&decl.init) {
                Ok(raw) => match self.coerce_const_value(raw, &final_ty, decl.init.span) {
                    Ok(coerced) => value = Some(coerced),
                    Err(_) => {
                        // Representability/type errors are reported by
                        // check_assignable_expr; unsupported coercions just
                        // leave the value unknown.
                    }
                },
                Err(err) => self.handle_const_init_eval_error(err),
            }
        }
        self.const_types[id] = final_ty;
        self.const_values[id] = value;
        self.const_state[id] = 2;
    }

    fn resolve_module_override(&mut self, id: usize) {
        if id >= self.override_ast.len() {
            return;
        }
        if self.override_state[id] == 2 {
            return;
        }
        let decl = self.override_ast[id];
        if self.override_state[id] == 1 {
            if !self.has_error_at(SemanticErrorKind::CyclicConstant, decl.name_span) {
                let mut message = String::new();
                message.push_str("cyclic override declaration involving ");
                message.push_str(quoted(decl.name.as_str()).as_str());
                self.err_owned(SemanticErrorKind::CyclicConstant, decl.name_span, message);
            }
            return;
        }
        self.override_state[id] = 1;
        let mut explicit_ty: Option<Type> = None;
        let mut explicit_ty_span: Option<Span> = None;
        if let Some(ast_ty) = &decl.ty {
            let mut ty = self.resolve_type(ast_ty);
            self.ensure_structs_in_type(&ty);
            if !ty.is_error() {
                let scalar_ok = match &ty {
                    Type::Scalar(s) => s.is_concrete(),
                    _ => false,
                };
                if !scalar_ok {
                    self.err(
                        SemanticErrorKind::InvalidType,
                        ast_ty.span,
                        "override type must be a concrete scalar type",
                    );
                    ty = Type::Error;
                }
            }
            explicit_ty = Some(ty);
            explicit_ty_span = Some(ast_ty.span);
        }
        let mut init_ty: Option<Type> = None;
        if let Some(init) = &decl.init {
            self.const_context_depth += 1;
            let t = self.check_expr(init).ty;
            self.const_context_depth -= 1;
            init_ty = Some(t);
        }
        let final_ty: Type;
        match &explicit_ty {
            Some(ty) => {
                if !ty.is_error() {
                    if let (Some(it), Some(init)) = (&init_ty, &decl.init) {
                        if !it.is_error() {
                            self.check_assignable_expr(
                                init,
                                it,
                                ty,
                                "override initializer",
                                SemanticErrorKind::TypeMismatch,
                            );
                        }
                    }
                }
                final_ty = ty.clone();
            }
            None => match (&init_ty, &decl.init) {
                (Some(it), Some(init)) => {
                    if it.is_error() {
                        final_ty = Type::Error;
                    } else {
                        let inferred = self.concretize_type(it);
                        let scalar_ok = match &inferred {
                            Type::Scalar(s) => s.is_concrete(),
                            _ => false,
                        };
                        if !scalar_ok {
                            self.err(
                                SemanticErrorKind::InvalidType,
                                init.span,
                                "override type must be a concrete scalar type",
                            );
                            final_ty = Type::Error;
                        } else {
                            final_ty = inferred;
                        }
                    }
                }
                _ => {
                    self.err(
                        SemanticErrorKind::MissingInitializer,
                        decl.name_span,
                        "override declaration requires an explicit type or an initializer",
                    );
                    final_ty = Type::Error;
                }
            },
        }
        let mut value: Option<ConstValue> = None;
        if let Some(init) = &decl.init {
            if !final_ty.is_error() {
                match self.eval_const_expr(init) {
                    Ok(raw) => match self.coerce_const_value(raw, &final_ty, init.span) {
                        Ok(coerced) => value = Some(coerced),
                        Err(_) => {}
                    },
                    Err(err) => {
                        if err.kind != ConstEvalErrorKind::OverrideWithoutDefault {
                            self.handle_const_init_eval_error(err);
                        }
                    }
                }
            }
        }
        let _ = explicit_ty_span;
        self.override_types[id] = final_ty;
        self.override_values[id] = value;
        self.override_state[id] = 2;
    }

    // ------------------------------------------------------------------
    // Array lengths, workgroup sizes, const_assert
    // ------------------------------------------------------------------

    fn resolve_array_size(&mut self, expr: &Expr) -> Option<ArraySize> {
        match self.eval_const_expr(expr) {
            Ok(value) => match const_value_to_i128(&value) {
                Some(v) => {
                    if v > 0 && v <= u32::MAX as i128 {
                        Some(ArraySize::Fixed(v as u32))
                    } else {
                        self.err(
                            SemanticErrorKind::InvalidArrayLength,
                            expr.span,
                            "array length must be greater than zero and fit in u32",
                        );
                        None
                    }
                }
                None => {
                    self.err(
                        SemanticErrorKind::InvalidArrayLength,
                        expr.span,
                        "array length must evaluate to a positive integer scalar",
                    );
                    None
                }
            },
            Err(err) => {
                if err.kind == ConstEvalErrorKind::OverrideWithoutDefault {
                    return Some(ArraySize::Override);
                }
                let mut message = String::new();
                message.push_str("invalid array length: ");
                message.push_str(err.message.as_str());
                self.err_owned(SemanticErrorKind::InvalidArrayLength, expr.span, message);
                None
            }
        }
    }

    fn eval_const_i64(&mut self, expr: &Expr) -> Result<i64, ConstEvalError> {
        let value = self.eval_const_expr(expr)?;
        match const_value_to_i128(&value) {
            Some(v) if v >= i64::MIN as i128 && v <= i64::MAX as i128 => Ok(v as i64),
            Some(_) => Err(const_eval_error(
                ConstEvalErrorKind::Overflow,
                "constant integer value is out of range",
                expr.span,
            )),
            None => Err(const_eval_error(
                ConstEvalErrorKind::TypeMismatch,
                "constant expression must be an integer scalar",
                expr.span,
            )),
        }
    }

    fn check_workgroup_size(&mut self, attr: &Attribute) -> Option<[u32; 3]> {
        let count = attr.args.len();
        if count < 1 || count > 3 {
            self.err(
                SemanticErrorKind::InvalidWorkgroupSize,
                attr.span,
                "@workgroup_size expects one, two or three arguments",
            );
            return None;
        }
        let mut dims: [u32; 3] = [1, 1, 1];
        let mut known = true;
        let mut ok = true;
        let mut i: usize = 0;
        while i < count {
            let arg = &attr.args[i];
            match self.eval_const_i64(arg) {
                Ok(value) => {
                    if value < 1 || value > u32::MAX as i64 {
                        self.err(
                            SemanticErrorKind::InvalidWorkgroupSize,
                            arg.span,
                            "workgroup size arguments must be positive integers",
                        );
                        ok = false;
                    } else {
                        dims[i] = value as u32;
                    }
                }
                Err(err) => {
                    if err.kind == ConstEvalErrorKind::OverrideWithoutDefault {
                        known = false;
                    } else {
                        let mut message = String::new();
                        message.push_str("invalid @workgroup_size argument: ");
                        message.push_str(err.message.as_str());
                        self.err_owned(
                            SemanticErrorKind::InvalidWorkgroupSize,
                            arg.span,
                            message,
                        );
                        ok = false;
                    }
                }
            }
            i += 1;
        }
        if !ok {
            return None;
        }
        let product: u64 = dims[0] as u64 * dims[1] as u64 * dims[2] as u64;
        if product > u32::MAX as u64 {
            self.err(
                SemanticErrorKind::InvalidWorkgroupSize,
                attr.span,
                "workgroup size product overflows u32",
            );
            return None;
        }
        if known {
            Some(dims)
        } else {
            None
        }
    }

    fn check_const_assert(&mut self, expr: &Expr, span: Span) {
        self.const_context_depth += 1;
        let ty = self.check_expr(expr).ty;
        self.const_context_depth -= 1;
        if !ty.is_error() && !(ty == Type::Scalar(ScalarType::Bool)) {
            self.err(
                SemanticErrorKind::NonBoolCondition,
                expr.span,
                "const_assert expression must have type bool",
            );
            return;
        }
        if ty.is_error() {
            return;
        }
        match self.eval_const_expr(expr) {
            Ok(ConstValue::Bool(true)) => {}
            Ok(ConstValue::Bool(false)) => {
                self.err(
                    SemanticErrorKind::ConstAssertFailed,
                    span,
                    "const_assert expression evaluated to false",
                );
            }
            Ok(_) => {}
            Err(err) => match err.kind {
                ConstEvalErrorKind::DivisionByZero
                | ConstEvalErrorKind::Overflow
                | ConstEvalErrorKind::OutOfRange
                | ConstEvalErrorKind::InvalidOperation => {
                    self.err_owned(SemanticErrorKind::InvalidConstantExpression, err.span, err.message);
                }
                _ => {}
            },
        }
    }

    fn check_module_const_asserts(&mut self) {
        let module = self.module;
        let count = module.items.len();
        let mut i: usize = 0;
        while i < count {
            if let ModuleItem::ConstAssert(decl) = &module.items[i] {
                let span = decl.span;
                let expr = &decl.expr;
                self.check_const_assert(expr, span);
            }
            i += 1;
        }
    }
}

// ===========================================================================
// Type compatibility, promotion and operator typing helpers
// ===========================================================================

fn common_scalar_type(a: ScalarType, b: ScalarType) -> Option<ScalarType> {
    if a == b {
        return Some(a);
    }
    if a == ScalarType::AbstractInt && b == ScalarType::AbstractFloat {
        return Some(ScalarType::AbstractFloat);
    }
    if b == ScalarType::AbstractInt && a == ScalarType::AbstractFloat {
        return Some(ScalarType::AbstractFloat);
    }
    if a == ScalarType::AbstractInt && b.is_concrete() && b.is_numeric() {
        return Some(b);
    }
    if b == ScalarType::AbstractInt && a.is_concrete() && a.is_numeric() {
        return Some(a);
    }
    if a == ScalarType::AbstractFloat && b.is_float() && b.is_concrete() {
        return Some(b);
    }
    if b == ScalarType::AbstractFloat && a.is_float() && a.is_concrete() {
        return Some(a);
    }
    None
}

/// Whether `from` can be implicitly converted to `to` by the abstract
/// numeric conversion rules (no concrete-to-concrete conversions).
fn scalar_abstract_convertible(from: ScalarType, to: ScalarType) -> bool {
    if from == to {
        return true;
    }
    match from {
        ScalarType::AbstractInt => to.is_concrete() && to.is_numeric(),
        ScalarType::AbstractFloat => to.is_concrete() && to.is_float(),
        _ => false,
    }
}

fn array_sizes_equal(a: ArraySize, b: ArraySize) -> bool {
    match (a, b) {
        (ArraySize::Fixed(x), ArraySize::Fixed(y)) => x == y,
        (ArraySize::Override, ArraySize::Override) => true,
        (ArraySize::Runtime, ArraySize::Runtime) => true,
        _ => false,
    }
}

/// Whether a value of type `from` is implicitly assignable to `to`.
fn can_assign(from: &Type, to: &Type) -> bool {
    if from.is_error() || to.is_error() {
        return true;
    }
    if from == to {
        return true;
    }
    match (from, to) {
        (Type::Scalar(a), Type::Scalar(b)) => scalar_abstract_convertible(*a, *b),
        (
            Type::Vector {
                size: s1,
                element: e1,
            },
            Type::Vector {
                size: s2,
                element: e2,
            },
        ) => s1 == s2 && scalar_abstract_convertible(*e1, *e2),
        (
            Type::Matrix {
                columns: c1,
                rows: r1,
                element: e1,
            },
            Type::Matrix {
                columns: c2,
                rows: r2,
                element: e2,
            },
        ) => c1 == c2 && r1 == r2 && scalar_abstract_convertible(*e1, *e2),
        (
            Type::Array {
                element: e1,
                size: s1,
            },
            Type::Array {
                element: e2,
                size: s2,
            },
        ) => array_sizes_equal(*s1, *s2) && can_assign(e1, e2),
        _ => false,
    }
}

/// The common type of two expression types for constructor/`select`
/// unification, applying abstract numeric conversions.
fn common_type(left: &Type, right: &Type) -> Option<Type> {
    if left.is_error() || right.is_error() {
        return Some(Type::Error);
    }
    if left == right {
        return Some(left.clone());
    }
    match (left, right) {
        (Type::Scalar(a), Type::Scalar(b)) => match common_scalar_type(*a, *b) {
            Some(c) => Some(Type::Scalar(c)),
            None => None,
        },
        (
            Type::Vector {
                size: s1,
                element: e1,
            },
            Type::Vector {
                size: s2,
                element: e2,
            },
        ) => {
            if s1 != s2 {
                return None;
            }
            match common_scalar_type(*e1, *e2) {
                Some(e) => Some(Type::Vector {
                    size: *s1,
                    element: e,
                }),
                None => None,
            }
        }
        (
            Type::Matrix {
                columns: c1,
                rows: r1,
                element: e1,
            },
            Type::Matrix {
                columns: c2,
                rows: r2,
                element: e2,
            },
        ) => {
            if c1 != c2 || r1 != r2 {
                return None;
            }
            match common_scalar_type(*e1, *e2) {
                Some(e) => Some(Type::Matrix {
                    columns: *c1,
                    rows: *r1,
                    element: e,
                }),
                None => None,
            }
        }
        (
            Type::Array {
                element: e1,
                size: s1,
            },
            Type::Array {
                element: e2,
                size: s2,
            },
        ) => {
            if !array_sizes_equal(*s1, *s2) {
                return None;
            }
            match common_type(e1, e2) {
                Some(e) => Some(Type::Array {
                    element: Box::new(e),
                    size: *s1,
                }),
                None => None,
            }
        }
        _ => None,
    }
}

fn arithmetic_binary_type(op: BinaryOp, left: &Type, right: &Type) -> Option<Type> {
    let is_add_sub = op == BinaryOp::Add || op == BinaryOp::Subtract;
    let is_mul = op == BinaryOp::Multiply;
    match (left, right) {
        (
            Type::Matrix {
                columns: c1,
                rows: r1,
                element: e1,
            },
            Type::Matrix {
                columns: c2,
                rows: r2,
                element: e2,
            },
        ) => {
            if is_add_sub {
                if c1 != c2 || r1 != r2 {
                    return None;
                }
                let c = common_scalar_type(*e1, *e2)?;
                return Some(Type::Matrix {
                    columns: *c1,
                    rows: *r1,
                    element: c,
                });
            }
            if is_mul {
                if c1 != r2 {
                    return None;
                }
                let c = common_scalar_type(*e1, *e2)?;
                return Some(Type::Matrix {
                    columns: *c2,
                    rows: *r1,
                    element: c,
                });
            }
            None
        }
        (
            Type::Matrix {
                columns,
                rows,
                element,
            },
            Type::Vector {
                size,
                element: ve,
            },
        ) => {
            if is_mul && columns == size {
                let c = common_scalar_type(*element, *ve)?;
                Some(Type::Vector {
                    size: *rows,
                    element: c,
                })
            } else {
                None
            }
        }
        (
            Type::Vector {
                size,
                element: ve,
            },
            Type::Matrix {
                columns,
                rows,
                element,
            },
        ) => {
            if is_mul && size == rows {
                let c = common_scalar_type(*ve, *element)?;
                Some(Type::Vector {
                    size: *columns,
                    element: c,
                })
            } else {
                None
            }
        }
        (
            Type::Matrix {
                columns,
                rows,
                element,
            },
            Type::Scalar(es),
        )
        | (
            Type::Scalar(es),
            Type::Matrix {
                columns,
                rows,
                element,
            },
        ) => {
            if is_mul {
                let c = common_scalar_type(*element, *es)?;
                if !c.is_float() {
                    return None;
                }
                Some(Type::Matrix {
                    columns: *columns,
                    rows: *rows,
                    element: c,
                })
            } else {
                None
            }
        }
        (Type::Scalar(a), Type::Scalar(b)) => {
            let c = common_scalar_type(*a, *b)?;
            if !c.is_numeric() {
                return None;
            }
            Some(Type::Scalar(c))
        }
        (
            Type::Vector {
                size: s1,
                element: a,
            },
            Type::Vector {
                size: s2,
                element: b,
            },
        ) => {
            if s1 != s2 {
                return None;
            }
            let c = common_scalar_type(*a, *b)?;
            if !c.is_numeric() {
                return None;
            }
            Some(Type::Vector {
                size: *s1,
                element: c,
            })
        }
        (Type::Vector { size, element: a }, Type::Scalar(b))
        | (Type::Scalar(b), Type::Vector { size, element: a }) => {
            let c = common_scalar_type(*a, *b)?;
            if !c.is_numeric() {
                return None;
            }
            Some(Type::Vector {
                size: *size,
                element: c,
            })
        }
        _ => None,
    }
}

fn bitwise_binary_type(op: BinaryOp, left: &Type, right: &Type) -> Option<Type> {
    let allow_bool = op == BinaryOp::BitAnd || op == BinaryOp::BitOr;
    match (left, right) {
        (Type::Scalar(ScalarType::Bool), Type::Scalar(ScalarType::Bool)) => {
            if allow_bool {
                Some(Type::Scalar(ScalarType::Bool))
            } else {
                None
            }
        }
        (
            Type::Vector {
                size: s1,
                element: ScalarType::Bool,
            },
            Type::Vector {
                size: s2,
                element: ScalarType::Bool,
            },
        ) => {
            if allow_bool && s1 == s2 {
                Some(Type::Vector {
                    size: *s1,
                    element: ScalarType::Bool,
                })
            } else {
                None
            }
        }
        (Type::Scalar(a), Type::Scalar(b)) => {
            if !a.is_integer() || !b.is_integer() {
                return None;
            }
            match common_scalar_type(*a, *b) {
                Some(c) => Some(Type::Scalar(c)),
                None => None,
            }
        }
        (
            Type::Vector {
                size: s1,
                element: a,
            },
            Type::Vector {
                size: s2,
                element: b,
            },
        ) => {
            if s1 != s2 || !a.is_integer() || !b.is_integer() {
                return None;
            }
            match common_scalar_type(*a, *b) {
                Some(e) => Some(Type::Vector {
                    size: *s1,
                    element: e,
                }),
                None => None,
            }
        }
        _ => None,
    }
}

fn shift_binary_type(left: &Type, right: &Type) -> Option<Type> {
    match left {
        Type::Scalar(a) if a.is_integer() => match right {
            Type::Scalar(b) if *b == ScalarType::U32 || *b == ScalarType::AbstractInt => {
                Some(left.clone())
            }
            _ => None,
        },
        Type::Vector { size, element: a } if a.is_integer() => match right {
            Type::Vector {
                size: s2,
                element: b,
            } if s2 == size && (*b == ScalarType::U32 || *b == ScalarType::AbstractInt) => {
                Some(left.clone())
            }
            _ => None,
        },
        _ => None,
    }
}

fn comparison_binary_type(op: BinaryOp, left: &Type, right: &Type) -> Option<Type> {
    let equality = op == BinaryOp::Equal || op == BinaryOp::NotEqual;
    match (left, right) {
        (Type::Scalar(a), Type::Scalar(b)) => {
            if *a == ScalarType::Bool || *b == ScalarType::Bool {
                if equality && *a == ScalarType::Bool && *b == ScalarType::Bool {
                    return Some(Type::Scalar(ScalarType::Bool));
                }
                return None;
            }
            let c = common_scalar_type(*a, *b)?;
            if c.is_numeric() {
                Some(Type::Scalar(ScalarType::Bool))
            } else {
                None
            }
        }
        (
            Type::Vector {
                size: s1,
                element: a,
            },
            Type::Vector {
                size: s2,
                element: b,
            },
        ) => {
            if s1 != s2 {
                return None;
            }
            if *a == ScalarType::Bool || *b == ScalarType::Bool {
                if equality && *a == ScalarType::Bool && *b == ScalarType::Bool {
                    return Some(Type::Vector {
                        size: *s1,
                        element: ScalarType::Bool,
                    });
                }
                return None;
            }
            let c = common_scalar_type(*a, *b)?;
            if c.is_numeric() {
                Some(Type::Vector {
                    size: *s1,
                    element: ScalarType::Bool,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn binary_type(op: BinaryOp, left: &Type, right: &Type) -> Option<Type> {
    match op {
        BinaryOp::And | BinaryOp::Or => {
            if *left == Type::Scalar(ScalarType::Bool) && *right == Type::Scalar(ScalarType::Bool) {
                Some(Type::Scalar(ScalarType::Bool))
            } else {
                None
            }
        }
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
            bitwise_binary_type(op, left, right)
        }
        BinaryOp::ShiftLeft | BinaryOp::ShiftRight => shift_binary_type(left, right),
        BinaryOp::Equal
        | BinaryOp::NotEqual
        | BinaryOp::LessThan
        | BinaryOp::LessThanEqual
        | BinaryOp::GreaterThan
        | BinaryOp::GreaterThanEqual => comparison_binary_type(op, left, right),
        _ => arithmetic_binary_type(op, left, right),
    }
}

fn unary_result_type(op: UnaryOp, operand: &Type) -> Option<Type> {
    match op {
        UnaryOp::Negate => match operand {
            Type::Scalar(s) if s.is_negatable() => Some(operand.clone()),
            Type::Vector { element, .. } if element.is_negatable() => Some(operand.clone()),
            _ => None,
        },
        UnaryOp::Not => match operand {
            Type::Scalar(ScalarType::Bool) => Some(operand.clone()),
            Type::Vector {
                element: ScalarType::Bool,
                ..
            } => Some(operand.clone()),
            _ => None,
        },
        UnaryOp::BitNot => match operand {
            Type::Scalar(s) if s.is_integer() => Some(operand.clone()),
            Type::Vector { element, .. } if element.is_integer() => Some(operand.clone()),
            _ => None,
        },
        UnaryOp::Deref | UnaryOp::AddrOf => None,
    }
}

fn any_type_error(types: &[Type]) -> bool {
    let mut i: usize = 0;
    while i < types.len() {
        if types[i].is_error() {
            return true;
        }
        i += 1;
    }
    false
}

fn float_shape(ty: &Type) -> Option<(u8, ScalarType)> {
    match ty {
        Type::Scalar(s) => {
            let e = float_shape_element(*s)?;
            Some((1, e))
        }
        Type::Vector { size, element } => {
            let e = float_shape_element(*element)?;
            Some((*size, e))
        }
        _ => None,
    }
}

fn float_shape_element(s: ScalarType) -> Option<ScalarType> {
    if s.is_float() {
        return Some(s);
    }
    if s == ScalarType::AbstractInt {
        return Some(ScalarType::AbstractFloat);
    }
    None
}

fn numeric_shape(ty: &Type) -> Option<(u8, ScalarType)> {
    match ty {
        Type::Scalar(s) if s.is_numeric() => Some((1, *s)),
        Type::Vector { size, element } if element.is_numeric() => Some((*size, *element)),
        _ => None,
    }
}

fn shape_type(components: u8, element: ScalarType) -> Type {
    if components == 1 {
        Type::Scalar(element)
    } else {
        Type::Vector {
            size: components,
            element,
        }
    }
}

fn float_pair_shape(left: &Type, right: &Type) -> Option<(u8, ScalarType)> {
    let a = float_shape(left)?;
    let b = float_shape(right)?;
    if a.0 != b.0 {
        return None;
    }
    let c = common_scalar_type(a.1, b.1)?;
    if c == ScalarType::AbstractInt {
        Some((a.0, ScalarType::AbstractFloat))
    } else if c.is_float() {
        Some((a.0, c))
    } else {
        None
    }
}

fn numeric_pair_shape(left: &Type, right: &Type) -> Option<(u8, ScalarType)> {
    let a = numeric_shape(left)?;
    let b = numeric_shape(right)?;
    if a.0 != b.0 {
        return None;
    }
    match common_scalar_type(a.1, b.1) {
        Some(c) => Some((a.0, c)),
        None => None,
    }
}

fn concrete_scalar_from_name(name: &str) -> Option<ScalarType> {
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

fn vector_name_size(name: &str) -> Option<u8> {
    match name {
        "vec2" => Some(2),
        "vec3" => Some(3),
        "vec4" => Some(4),
        _ => None,
    }
}

fn matrix_name_shape(name: &str) -> Option<(u8, u8)> {
    match name {
        "mat2x2" => Some((2, 2)),
        "mat2x3" => Some((2, 3)),
        "mat2x4" => Some((2, 4)),
        "mat3x2" => Some((3, 2)),
        "mat3x3" => Some((3, 3)),
        "mat3x4" => Some((3, 4)),
        "mat4x2" => Some((4, 2)),
        "mat4x3" => Some((4, 3)),
        "mat4x4" => Some((4, 4)),
        _ => None,
    }
}

fn is_predeclared_enumerant(name: &str) -> bool {
    match name {
        "read" | "write" | "read_write" | "function" | "private" | "workgroup" | "uniform"
        | "storage" => true,
        _ => Checker::<'static>::is_storage_texel_format(name),
    }
}

fn is_predeclared_type_name(name: &str) -> bool {
    if concrete_scalar_from_name(name).is_some() {
        return true;
    }
    if vector_name_size(name).is_some() || matrix_name_shape(name).is_some() {
        return true;
    }
    match name {
        "array" | "atomic" | "ptr" | "binding_array" | "sampler" | "sampler_comparison" => true,
        _ => str_starts_with(name, "texture_"),
    }
}

fn is_non_const_builtin(name: &str) -> bool {
    if str_starts_with(name, "texture") {
        return true;
    }
    if str_starts_with(name, "atomic") || str_starts_with(name, "subgroup") || str_starts_with(name, "quad")
    {
        return true;
    }
    match name {
        "dpdx" | "dpdxCoarse" | "dpdxFine" | "dpdy" | "dpdyCoarse" | "dpdyFine" | "fwidth"
        | "fwidthCoarse" | "fwidthFine" | "arrayLength" | "workgroupUniformLoad" | "storageBarrier"
        | "textureBarrier" | "workgroupBarrier" => true,
        _ => false,
    }
}

impl<'a> Checker<'a> {
    /// Check that `expr` (already typed as `from`) can be used where `to` is
    /// expected. Reports a diagnostic and returns `false` on mismatch.
    fn check_assignable_expr(
        &mut self,
        expr: &Expr,
        from: &Type,
        to: &Type,
        what: &str,
        mismatch_kind: SemanticErrorKind,
    ) -> bool {
        if from.is_error() || to.is_error() {
            return true;
        }
        if !can_assign(from, to) {
            let expected = self.type_name(to);
            let actual = self.type_name(from);
            let mut message = String::new();
            message.push_str(what);
            message.push_str(": type mismatch: expected ");
            message.push_str(expected.as_str());
            message.push_str(", found ");
            message.push_str(actual.as_str());
            self.err_owned(mismatch_kind, expr.span, message);
            return false;
        }
        if from.is_abstract() {
            match self.eval_const_expr(expr) {
                Ok(value) => match self.coerce_const_value(value, to, expr.span) {
                    Ok(_) => {}
                    Err(err) => {
                        if err.kind == ConstEvalErrorKind::OutOfRange
                            || err.kind == ConstEvalErrorKind::TypeMismatch
                        {
                            let target = self.type_name(to);
                            let mut message = String::new();
                            message.push_str(what);
                            message.push_str(": value is not representable in type ");
                            message.push_str(target.as_str());
                            self.err_owned(
                                SemanticErrorKind::LiteralOutOfRange,
                                expr.span,
                                message,
                            );
                            return false;
                        }
                    }
                },
                Err(_) => {}
            }
        }
        true
    }

    // ------------------------------------------------------------------
    // Expression type checking
    // ------------------------------------------------------------------

    fn check_expr(&mut self, expr: &Expr) -> ExprType {
        match &expr.kind {
            ExprKind::Literal(literal) => self.check_literal(literal, expr.span),
            ExprKind::Ident {
                name,
                name_span,
                template_args,
                template_span,
            } => self.check_ident(name, *name_span, template_args, *template_span, expr.span),
            ExprKind::Paren { inner } => self.check_expr(inner),
            ExprKind::Unary { op, operand } => self.check_unary(*op, operand, expr.span),
            ExprKind::Binary { op, left, right } => self.check_binary(*op, left, right, expr.span),
            ExprKind::Call { callee, args } => self.check_call(callee, args, expr.span),
            ExprKind::Index { base, index } => self.check_index(base, index, expr.span),
            ExprKind::Member {
                base,
                field,
                field_span,
            } => self.check_member(base, field, *field_span, expr.span),
        }
    }

    fn check_literal(&mut self, literal: &Literal, span: Span) -> ExprType {
        match literal {
            Literal::Bool(_) => ExprType::value(Type::Scalar(ScalarType::Bool)),
            Literal::Number(number) => {
                let scalar = match number {
                    Number::AbstractInt(_) => ScalarType::AbstractInt,
                    Number::AbstractFloat(_) => ScalarType::AbstractFloat,
                    Number::I32(_) => ScalarType::I32,
                    Number::U32(_) => ScalarType::U32,
                    Number::I64(_) => ScalarType::I64,
                    Number::U64(_) => ScalarType::U64,
                    Number::F16(_) => ScalarType::F16,
                    Number::F32(_) => ScalarType::F32,
                    Number::F64(_) => ScalarType::F64,
                };
                ExprType::value(Type::Scalar(scalar))
            }
            Literal::String(_) => {
                self.err(
                    SemanticErrorKind::InvalidExpression,
                    span,
                    "string literals are only supported by the debug printf extension",
                );
                ExprType::value(Type::Error)
            }
        }
    }

    fn check_ident(
        &mut self,
        name: &str,
        name_span: Span,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        expr_span: Span,
    ) -> ExprType {
        if template_args.len() > 0 {
            self.err(
                SemanticErrorKind::InvalidTemplateArguments,
                template_span.unwrap_or(name_span),
                "template arguments are only allowed on a function or constructor call",
            );
        }
        if let Some(local) = self.find_local(name) {
            if self.const_context_depth > 0 {
                let allowed = match local.kind {
                    LocalKind::Const { .. } => true,
                    _ => false,
                };
                if !allowed {
                    self.err(
                        SemanticErrorKind::NonConstExpression,
                        name_span,
                        "only const declarations may be referenced in a constant expression",
                    );
                }
            }
            let place = match local.kind {
                LocalKind::Var { place } => Some(place),
                _ => None,
            };
            return ExprType {
                ty: local.ty,
                place,
            };
        }
        match self.find_symbol(name) {
            Some(Symbol::Global(id)) => {
                if self.const_context_depth > 0 {
                    self.err(
                        SemanticErrorKind::NonConstExpression,
                        name_span,
                        "a module-scope variable cannot be referenced in a constant expression",
                    );
                    return ExprType::value(Type::Error);
                }
                if id < self.globals.len() {
                    let ty = self.globals[id].ty.clone();
                    let place = Place {
                        address_space: self.globals[id].address_space,
                        access: self.globals[id].access_mode,
                    };
                    ExprType {
                        ty,
                        place: Some(place),
                    }
                } else {
                    ExprType::value(Type::Error)
                }
            }
            Some(Symbol::Const(id)) => {
                if self.const_state[id] == 1 {
                    let decl = self.const_ast[id];
                    let mut message = String::new();
                    message.push_str("cyclic constant declaration involving ");
                    message.push_str(quoted(decl.name.as_str()).as_str());
                    self.err_owned(SemanticErrorKind::CyclicConstant, name_span, message);
                    return ExprType::value(Type::Error);
                }
                self.resolve_module_const(id);
                ExprType::value(self.const_types[id].clone())
            }
            Some(Symbol::Override(id)) => {
                if self.override_state[id] == 1 {
                    let decl = self.override_ast[id];
                    let mut message = String::new();
                    message.push_str("cyclic override declaration involving ");
                    message.push_str(quoted(decl.name.as_str()).as_str());
                    self.err_owned(SemanticErrorKind::CyclicConstant, name_span, message);
                    return ExprType::value(Type::Error);
                }
                self.resolve_module_override(id);
                ExprType::value(self.override_types[id].clone())
            }
            Some(Symbol::Struct(_)) | Some(Symbol::Alias(_)) => {
                let mut message = String::new();
                message.push_str(quoted(name).as_str());
                message.push_str(" is a type name and cannot be used as a value");
                self.err_owned(SemanticErrorKind::InvalidExpression, name_span, message);
                ExprType::value(Type::Error)
            }
            Some(Symbol::Function(_)) => {
                let mut message = String::new();
                message.push_str("function ");
                message.push_str(quoted(name).as_str());
                message.push_str(" can only be used as the callee of a call");
                self.err_owned(SemanticErrorKind::InvalidExpression, name_span, message);
                ExprType::value(Type::Error)
            }
            None => {
                if is_predeclared_type_name(name) || is_predeclared_enumerant(name) {
                    let mut message = String::new();
                    message.push_str(quoted(name).as_str());
                    message.push_str(" is a predeclared name and cannot be used as a value");
                    self.err_owned(SemanticErrorKind::InvalidExpression, name_span, message);
                } else if is_builtin_function_name(name) {
                    let mut message = String::new();
                    message.push_str("builtin function ");
                    message.push_str(quoted(name).as_str());
                    message.push_str(" can only be used as the callee of a call");
                    self.err_owned(SemanticErrorKind::InvalidExpression, name_span, message);
                } else {
                    let mut message = String::new();
                    message.push_str("unknown identifier ");
                    message.push_str(quoted(name).as_str());
                    self.err_owned(SemanticErrorKind::UnknownIdentifier, name_span, message);
                }
                let _ = expr_span;
                ExprType::value(Type::Error)
            }
        }
    }

    fn check_unary(&mut self, op: UnaryOp, operand_expr: &Expr, span: Span) -> ExprType {
        let operand = self.check_expr(operand_expr);
        let ty = operand.ty;
        if ty.is_error() {
            return ExprType::value(Type::Error);
        }
        match op {
            UnaryOp::Deref => match &ty {
                Type::Pointer {
                    address_space,
                    target,
                    access,
                } => ExprType {
                    ty: (**target).clone(),
                    place: Some(Place {
                        address_space: *address_space,
                        access: *access,
                    }),
                },
                _ => {
                    let mut message = String::new();
                    message.push_str("cannot dereference a value of type ");
                    message.push_str(self.type_name(&ty).as_str());
                    self.err_owned(SemanticErrorKind::NotDereferenceable, span, message);
                    ExprType::value(Type::Error)
                }
            },
            UnaryOp::AddrOf => match operand.place {
                Some(place) => {
                    if place.address_space == AddressSpace::Handle {
                        self.err(
                            SemanticErrorKind::InvalidOperand,
                            span,
                            "cannot take the address of a texture or sampler handle",
                        );
                        return ExprType::value(Type::Error);
                    }
                    ExprType::value(Type::Pointer {
                        address_space: place.address_space,
                        target: Box::new(ty),
                        access: place.access,
                    })
                }
                None => {
                    self.err(
                        SemanticErrorKind::AddressOfNonReference,
                        span,
                        "the address-of operator requires a variable reference",
                    );
                    ExprType::value(Type::Error)
                }
            },
            _ => match unary_result_type(op, &ty) {
                Some(result) => ExprType::value(result),
                None => {
                    let mut message = String::new();
                    message.push_str("unary operator `");
                    message.push_str(op.as_str());
                    message.push_str("` is not defined for type ");
                    message.push_str(self.type_name(&ty).as_str());
                    self.err_owned(SemanticErrorKind::InvalidOperand, span, message);
                    ExprType::value(Type::Error)
                }
            },
        }
    }

    fn check_binary(&mut self, op: BinaryOp, left: &Expr, right: &Expr, span: Span) -> ExprType {
        let left_ty = self.check_expr(left).ty;
        let right_ty = self.check_expr(right).ty;
        if left_ty.is_error() || right_ty.is_error() {
            return ExprType::value(Type::Error);
        }
        match binary_type(op, &left_ty, &right_ty) {
            Some(result) => ExprType::value(result),
            None => {
                let left_name = self.type_name(&left_ty);
                let right_name = self.type_name(&right_ty);
                let mut message = String::new();
                message.push_str("operator `");
                message.push_str(op.as_str());
                message.push_str("` is not defined for ");
                message.push_str(left_name.as_str());
                message.push_str(" and ");
                message.push_str(right_name.as_str());
                self.err_owned(SemanticErrorKind::InvalidOperand, span, message);
                ExprType::value(Type::Error)
            }
        }
    }

    fn check_member(
        &mut self,
        base_expr: &Expr,
        field: &str,
        field_span: Span,
        _span: Span,
    ) -> ExprType {
        let base = self.check_expr(base_expr);
        let base_ty = base.ty;
        if base_ty.is_error() {
            return ExprType::value(Type::Error);
        }
        match &base_ty {
            Type::Struct(id) => {
                let id = *id;
                self.ensure_struct_ready(id);
                let mut found: Option<Type> = None;
                if id < self.structs.len() {
                    let mut i: usize = 0;
                    while i < self.structs[id].members.len() {
                        if self.structs[id].members[i].name.as_str() == field {
                            found = Some(self.structs[id].members[i].ty.clone());
                            break;
                        }
                        i += 1;
                    }
                }
                match found {
                    Some(ty) => ExprType { ty, place: base.place },
                    None => {
                        let owner = self.type_name(&base_ty);
                        let mut message = String::new();
                        message.push_str("no member named ");
                        message.push_str(quoted(field).as_str());
                        message.push_str(" on type ");
                        message.push_str(owner.as_str());
                        self.err_owned(SemanticErrorKind::UnknownMember, field_span, message);
                        ExprType::value(Type::Error)
                    }
                }
            }
            Type::Vector { size, element } => match parse_swizzle(field, *size) {
                Some(indices) => {
                    if indices.len() == 1 {
                        ExprType {
                            ty: Type::Scalar(*element),
                            place: base.place,
                        }
                    } else {
                        ExprType::value(Type::Vector {
                            size: indices.len() as u8,
                            element: *element,
                        })
                    }
                }
                None => {
                    let mut message = String::new();
                    message.push_str("invalid swizzle ");
                    message.push_str(quoted(field).as_str());
                    message.push_str(" for a ");
                    append_u32(&mut message, *size as u32);
                    message.push_str("-component vector");
                    self.err_owned(SemanticErrorKind::InvalidSwizzle, field_span, message);
                    ExprType::value(Type::Error)
                }
            },
            _ => {
                let owner = self.type_name(&base_ty);
                let mut message = String::new();
                message.push_str("cannot access member ");
                message.push_str(quoted(field).as_str());
                message.push_str(" on type ");
                message.push_str(owner.as_str());
                self.err_owned(SemanticErrorKind::UnknownMember, field_span, message);
                ExprType::value(Type::Error)
            }
        }
    }

    fn check_index(&mut self, base_expr: &Expr, index_expr: &Expr, span: Span) -> ExprType {
        let base = self.check_expr(base_expr);
        let index = self.check_expr(index_expr);
        let base_ty = base.ty;
        let index_ty = index.ty;
        if base_ty.is_error() {
            return ExprType::value(Type::Error);
        }
        if !index_ty.is_error() {
            let index_ok = match &index_ty {
                Type::Scalar(s) => {
                    *s == ScalarType::I32
                        || *s == ScalarType::U32
                        || *s == ScalarType::AbstractInt
                }
                _ => false,
            };
            if !index_ok {
                let mut message = String::new();
                message.push_str("index expression must have an integer scalar type, found ");
                message.push_str(self.type_name(&index_ty).as_str());
                self.err_owned(SemanticErrorKind::InvalidIndexType, index_expr.span, message);
            }
        }
        let mut element_ty: Option<Type> = None;
        let mut length: Option<u32> = None;
        match &base_ty {
            Type::Vector { size, element } => {
                element_ty = Some(Type::Scalar(*element));
                length = Some(*size as u32);
            }
            Type::Matrix {
                columns,
                rows,
                element,
            } => {
                element_ty = Some(Type::Vector {
                    size: *rows,
                    element: *element,
                });
                length = Some(*columns as u32);
            }
            Type::Array { element, size } => {
                element_ty = Some((**element).clone());
                match size {
                    ArraySize::Fixed(n) => length = Some(*n),
                    _ => {}
                }
            }
            _ => {
                let mut message = String::new();
                message.push_str("cannot index a value of type ");
                message.push_str(self.type_name(&base_ty).as_str());
                self.err_owned(SemanticErrorKind::NotIndexable, base_expr.span, message);
            }
        }
        if let Some(element) = element_ty {
            let mut constant_index: Option<i128> = None;
            if let Some(n) = simple_const_int(index_expr) {
                constant_index = Some(n);
                if let Some(len) = length {
                    if n < 0 || n >= len as i128 {
                        let mut message = String::new();
                        message.push_str("constant index ");
                        append_i64(&mut message, if n < i64::MIN as i128 { i64::MIN } else { n as i64 });
                        message.push_str(" is out of bounds for length ");
                        append_u32(&mut message, len);
                        self.err_owned(
                            SemanticErrorKind::IndexOutOfBounds,
                            index_expr.span,
                            message,
                        );
                    }
                }
            }
            let _ = constant_index;
            let _ = span;
            return ExprType {
                ty: element,
                place: base.place,
            };
        }
        ExprType::value(Type::Error)
    }
}

/// A syntactic constant integer for simple literal/parenthesis/unary-minus
/// index expressions (used only for constant out-of-bounds diagnostics).
fn simple_const_int(expr: &Expr) -> Option<i128> {
    match &expr.kind {
        ExprKind::Literal(Literal::Number(number)) => match number {
            Number::AbstractInt(v) => Some(*v as i128),
            Number::I32(v) => Some(*v as i128),
            Number::U32(v) => Some(*v as i128),
            Number::I64(v) => Some(*v as i128),
            Number::U64(v) => Some(*v as i128),
            _ => None,
        },
        ExprKind::Paren { inner } => simple_const_int(inner),
        ExprKind::Unary {
            op: UnaryOp::Negate,
            operand,
        } => match simple_const_int(operand) {
            Some(v) => Some(-v),
            None => None,
        },
        ExprKind::Binary { op, left, right } => {
            let l = match simple_const_int(left) {
                Some(v) => v,
                None => return None,
            };
            let r = match simple_const_int(right) {
                Some(v) => v,
                None => return None,
            };
            match op {
                BinaryOp::Add => Some(l + r),
                BinaryOp::Subtract => Some(l - r),
                BinaryOp::Multiply => Some(l * r),
                BinaryOp::Divide => {
                    if r == 0 {
                        None
                    } else {
                        Some(l / r)
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

// ===========================================================================
// Calls, constructors and bitcast
// ===========================================================================

impl<'a> Checker<'a> {
    fn check_arg_types(&mut self, args: &[Expr]) -> Vec<Type> {
        let mut types: Vec<Type> = Vec::new();
        let mut i: usize = 0;
        while i < args.len() {
            types.push(self.check_expr(&args[i]).ty);
            i += 1;
        }
        types
    }

    fn check_call(&mut self, callee: &Expr, args: &[Expr], call_span: Span) -> ExprType {
        match &callee.kind {
            ExprKind::Ident {
                name,
                name_span,
                template_args,
                template_span,
            } => self.check_named_call(
                name,
                *name_span,
                template_args,
                *template_span,
                args,
                call_span,
            ),
            _ => {
                let callee_ty = self.check_expr(callee).ty;
                if !callee_ty.is_error() {
                    self.err(
                        SemanticErrorKind::NotCallable,
                        callee.span,
                        "this expression is not callable",
                    );
                }
                ExprType::value(Type::Error)
            }
        }
    }

    fn check_named_call(
        &mut self,
        name: &str,
        name_span: Span,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        args: &[Expr],
        call_span: Span,
    ) -> ExprType {
        if self.find_local(name).is_some() {
            let mut message = String::new();
            message.push_str(quoted(name).as_str());
            message.push_str(" is a local declaration and is not callable");
            self.err_owned(SemanticErrorKind::NotCallable, name_span, message);
            return ExprType::value(Type::Error);
        }
        match self.find_symbol(name) {
            Some(Symbol::Function(id)) => {
                return self.check_user_call(
                    id,
                    name_span,
                    template_args,
                    template_span,
                    args,
                    call_span,
                );
            }
            Some(Symbol::Struct(id)) => {
                let ty = self.construct_struct(
                    id,
                    template_args,
                    template_span,
                    args,
                    call_span,
                    name_span,
                );
                return ExprType::value(ty);
            }
            Some(Symbol::Alias(id)) => {
                let target = self.resolve_alias_type(id);
                if template_args.len() > 0 {
                    self.err(
                        SemanticErrorKind::InvalidTemplateArguments,
                        template_span.unwrap_or(name_span),
                        "type-alias constructors do not take template arguments",
                    );
                    return ExprType::value(Type::Error);
                }
                let ty = self.construct_from_type(&target, args, call_span, name_span);
                return ExprType::value(ty);
            }
            Some(Symbol::Global(_)) | Some(Symbol::Const(_)) | Some(Symbol::Override(_)) => {
                let mut message = String::new();
                message.push_str(quoted(name).as_str());
                message.push_str(" is not callable");
                self.err_owned(SemanticErrorKind::NotCallable, name_span, message);
                return ExprType::value(Type::Error);
            }
            None => {}
        }
        if let Some(scalar) = concrete_scalar_from_name(name) {
            let ty = self.construct_scalar(scalar, template_args, template_span, args, call_span);
            return ExprType::value(ty);
        }
        if let Some(size) = vector_name_size(name) {
            let ty =
                self.construct_vector(size, template_args, template_span, args, call_span);
            return ExprType::value(ty);
        }
        if let Some(shape) = matrix_name_shape(name) {
            let ty = self.construct_matrix(
                shape.0,
                shape.1,
                template_args,
                template_span,
                args,
                call_span,
            );
            return ExprType::value(ty);
        }
        if name == "array" {
            let ty = self.construct_array(template_args, template_span, args, call_span);
            return ExprType::value(ty);
        }
        if is_predeclared_type_name(name) || is_predeclared_enumerant(name) {
            let mut message = String::new();
            message.push_str(quoted(name).as_str());
            message.push_str(" is a type or enumerant and cannot be called");
            self.err_owned(SemanticErrorKind::NotCallable, name_span, message);
            return ExprType::value(Type::Error);
        }
        if is_known_unsupported_builtin(name) {
            let mut message = String::new();
            message.push_str("builtin function ");
            message.push_str(quoted(name).as_str());
            message.push_str(" is not supported by this semantic checker");
            self.err_owned(SemanticErrorKind::UnknownBuiltin, name_span, message);
            return ExprType::value(Type::Error);
        }
        if is_builtin_function_name(name) {
            let ty = self.check_builtin_call(
                name,
                name_span,
                template_args,
                template_span,
                args,
                call_span,
            );
            return ExprType::value(ty);
        }
        let mut message = String::new();
        message.push_str("unknown function ");
        message.push_str(quoted(name).as_str());
        self.err_owned(SemanticErrorKind::UnknownFunction, name_span, message);
        ExprType::value(Type::Error)
    }

    fn check_user_call(
        &mut self,
        id: usize,
        name_span: Span,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        args: &[Expr],
        call_span: Span,
    ) -> ExprType {
        if id >= self.functions.len() {
            return ExprType::value(Type::Error);
        }
        let info = self.functions[id].clone();
        if template_args.len() > 0 {
            self.err(
                SemanticErrorKind::InvalidTemplateArguments,
                template_span.unwrap_or(name_span),
                "user-defined function calls do not take template arguments",
            );
        }
        if self.const_context_depth > 0 {
            let mut message = String::new();
            message.push_str("user-defined function ");
            message.push_str(quoted(info.name.as_str()).as_str());
            message.push_str(" cannot be called in a constant expression");
            self.err_owned(SemanticErrorKind::NonConstExpression, call_span, message);
        }
        if info.stage.is_some() {
            let mut message = String::new();
            message.push_str("entry point ");
            message.push_str(quoted(info.name.as_str()).as_str());
            message.push_str(" cannot be called from another function");
            self.err_owned(SemanticErrorKind::CallEntryPoint, call_span, message);
        } else if let Some(caller) = self.current_function {
            self.call_edges.push(CallEdge {
                caller,
                callee: id,
                span: call_span,
            });
        }
        let expected = info.params.len();
        let actual = args.len();
        if expected != actual {
            let mut message = String::new();
            message.push_str("function ");
            message.push_str(quoted(info.name.as_str()).as_str());
            message.push_str(" expects ");
            append_usize(&mut message, expected);
            message.push_str(" argument(s), found ");
            append_usize(&mut message, actual);
            self.err_owned(SemanticErrorKind::InvalidArgumentCount, call_span, message);
        }
        let mut i: usize = 0;
        while i < actual {
            let t = self.check_expr(&args[i]).ty;
            if i < expected {
                let param_ty = info.params[i].ty.clone();
                if !t.is_error() && !param_ty.is_error() {
                    self.check_assignable_expr(
                        &args[i],
                        &t,
                        &param_ty,
                        "function argument",
                        SemanticErrorKind::TypeMismatch,
                    );
                }
            }
            i += 1;
        }
        match &info.result {
            Some(result) => ExprType::value(result.clone()),
            None => ExprType::value(Type::Void),
        }
    }

    fn check_abstract_conversion(
        &mut self,
        expr: &Expr,
        from: ScalarType,
        target: ScalarType,
    ) {
        if !from.is_abstract() {
            return;
        }
        match self.eval_const_expr(expr) {
            Ok(value) => match convert_const_scalar(&value, target, expr.span) {
                Ok(_) => {}
                Err(err) => {
                    if err.kind == ConstEvalErrorKind::OutOfRange
                        || err.kind == ConstEvalErrorKind::TypeMismatch
                    {
                        let mut message = String::new();
                        message.push_str("value is not representable in type ");
                        message.push_str(target.name());
                        self.err_owned(
                            SemanticErrorKind::LiteralOutOfRange,
                            expr.span,
                            message,
                        );
                    }
                }
            },
            Err(_) => {}
        }
    }

    fn construct_scalar(
        &mut self,
        target: ScalarType,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        if template_args.len() > 0 {
            self.err(
                SemanticErrorKind::InvalidTemplateArguments,
                template_span.unwrap_or(call_span),
                "scalar constructors do not take template arguments",
            );
        }
        self.construct_scalar_core(target, args, call_span)
    }

    fn construct_scalar_core(&mut self, target: ScalarType, args: &[Expr], call_span: Span) -> Type {
        if args.len() != 1 {
            let mut message = String::new();
            message.push_str("scalar constructor `");
            message.push_str(target.name());
            message.push_str("` expects exactly one argument, found ");
            append_usize(&mut message, args.len());
            self.err_owned(SemanticErrorKind::InvalidArgumentCount, call_span, message);
            let mut i: usize = 0;
            while i < args.len() {
                let _ = self.check_expr(&args[i]);
                i += 1;
            }
            return Type::Scalar(target);
        }
        let arg = &args[0];
        let t = self.check_expr(arg).ty;
        if t.is_error() {
            return Type::Scalar(target);
        }
        match &t {
            Type::Scalar(src) => {
                self.check_abstract_conversion(arg, *src, target);
                Type::Scalar(target)
            }
            _ => {
                let mut message = String::new();
                message.push_str("scalar constructor `");
                message.push_str(target.name());
                message.push_str("` requires a scalar argument, found ");
                message.push_str(self.type_name(&t).as_str());
                self.err_owned(SemanticErrorKind::InvalidConversion, arg.span, message);
                Type::Scalar(target)
            }
        }
    }

    fn construct_from_type(
        &mut self,
        ty: &Type,
        args: &[Expr],
        call_span: Span,
        name_span: Span,
    ) -> Type {
        match ty {
            Type::Scalar(s) => self.construct_scalar_core(*s, args, call_span),
            Type::Vector { size, element } => {
                self.construct_vector_core(*size, Some(*element), args, call_span)
            }
            Type::Matrix {
                columns,
                rows,
                element,
            } => self.construct_matrix_core(*columns, *rows, Some(*element), args, call_span),
            Type::Array { element, size } => match size {
                ArraySize::Fixed(n) => {
                    self.construct_array_core(Some((**element).clone()), Some(*n), args, call_span)
                }
                _ => {
                    self.err(
                        SemanticErrorKind::NotConstructible,
                        name_span,
                        "a runtime-sized or override-sized array type is not constructible",
                    );
                    Type::Error
                }
            },
            Type::Struct(id) => {
                self.construct_struct(*id, &[], None, args, call_span, name_span)
            }
            Type::Error => Type::Error,
            _ => {
                let mut message = String::new();
                message.push_str("type ");
                message.push_str(self.type_name(ty).as_str());
                message.push_str(" is not constructible");
                self.err_owned(SemanticErrorKind::NotConstructible, name_span, message);
                Type::Error
            }
        }
    }

    fn construct_vector(
        &mut self,
        size: u8,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        let mut target: Option<ScalarType> = None;
        if template_args.len() > 1 {
            self.err(
                SemanticErrorKind::InvalidTemplateArguments,
                template_span.unwrap_or(call_span),
                "vector constructors take at most one template argument",
            );
            return Type::Error;
        }
        if template_args.len() == 1 {
            match &template_args[0] {
                TemplateArg::Type(ty) => {
                    let resolved = self.resolve_type(ty);
                    match resolved {
                        Type::Scalar(s) if s.is_concrete() => target = Some(s),
                        Type::Error => return Type::Error,
                        _ => {
                            self.err(
                                SemanticErrorKind::InvalidType,
                                ty.span,
                                "vector constructor element type must be a concrete scalar type",
                            );
                            return Type::Error;
                        }
                    }
                }
                TemplateArg::Expr(_) => {
                    self.err(
                        SemanticErrorKind::InvalidTemplateArguments,
                        template_span.unwrap_or(call_span),
                        "vector constructor template argument must be a type",
                    );
                    return Type::Error;
                }
            }
        }
        self.construct_vector_core(size, target, args, call_span)
    }

    fn construct_vector_core(
        &mut self,
        size: u8,
        target: Option<ScalarType>,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        let arg_types = self.check_arg_types(args);
        if any_type_error(&arg_types) {
            return Type::Error;
        }
        let default_elem = target.unwrap_or(ScalarType::AbstractInt);
        if args.len() == 0 {
            return Type::Vector {
                size,
                element: default_elem,
            };
        }
        if args.len() == 1 {
            let t = &arg_types[0];
            match t {
                Type::Scalar(s) => {
                    if let Some(target_scalar) = target {
                        let ok = *s == target_scalar
                            || (*s == ScalarType::AbstractInt
                                && scalar_abstract_convertible(*s, target_scalar))
                            || (*s == ScalarType::AbstractFloat
                                && scalar_abstract_convertible(*s, target_scalar));
                        if !ok {
                            let mut message = String::new();
                            message.push_str("cannot convert scalar of type ");
                            message.push_str(s.name());
                            message.push_str(" to vector element type ");
                            message.push_str(target_scalar.name());
                            self.err_owned(
                                SemanticErrorKind::InvalidConversion,
                                args[0].span,
                                message,
                            );
                        }
                        return Type::Vector {
                            size,
                            element: target_scalar,
                        };
                    }
                    return Type::Vector {
                        size,
                        element: *s,
                    };
                }
                Type::Vector {
                    size: arg_size,
                    element: arg_element,
                } => {
                    if *arg_size != size {
                        let mut message = String::new();
                        message.push_str("vector constructor with ");
                        append_u32(&mut message, size as u32);
                        message.push_str(" components cannot copy a ");
                        append_u32(&mut message, *arg_size as u32);
                        message.push_str("-component vector");
                        self.err_owned(
                            SemanticErrorKind::InvalidConversion,
                            args[0].span,
                            message,
                        );
                        return Type::Error;
                    }
                    if let Some(target_scalar) = target {
                        // The single-vector overload `vecN<T>(e: vecN<S>)`
                        // converts each component from S to T.
                        if !arg_element.is_concrete() && !arg_element.is_abstract() {
                            self.err(
                                SemanticErrorKind::InvalidConversion,
                                args[0].span,
                                "invalid vector element type in vector constructor",
                            );
                        }
                        return Type::Vector {
                            size,
                            element: target_scalar,
                        };
                    }
                    return Type::Vector {
                        size,
                        element: *arg_element,
                    };
                }
                _ => {
                    let mut message = String::new();
                    message.push_str("invalid argument to vector constructor: ");
                    message.push_str(self.type_name(t).as_str());
                    self.err_owned(SemanticErrorKind::InvalidConversion, args[0].span, message);
                    return Type::Error;
                }
            }
        }
        // Multiple arguments: components are vectors and/or scalars whose
        // total component count must equal the vector size.
        let mut total: u32 = 0;
        let mut unified: Option<ScalarType> = None;
        let mut ok = true;
        let mut i: usize = 0;
        while i < arg_types.len() {
            let (count, element) = match &arg_types[i] {
                Type::Scalar(s) => (1u32, *s),
                Type::Vector { size: n, element } => (*n as u32, *element),
                _ => {
                    let mut message = String::new();
                    message.push_str("invalid argument to vector constructor: ");
                    message.push_str(self.type_name(&arg_types[i]).as_str());
                    self.err_owned(
                        SemanticErrorKind::InvalidConversion,
                        args[i].span,
                        message,
                    );
                    ok = false;
                    (0, ScalarType::AbstractInt)
                }
            };
            total += count;
            unified = match unified {
                None => Some(element),
                Some(prev) => match common_scalar_type(prev, element) {
                    Some(c) => Some(c),
                    None => {
                        self.err(
                            SemanticErrorKind::TypeMismatch,
                            call_span,
                            "vector constructor components must have a common scalar type",
                        );
                        ok = false;
                        Some(prev)
                    }
                },
            };
            i += 1;
        }
        if !ok {
            return Type::Error;
        }
        if total != size as u32 {
            let mut message = String::new();
            message.push_str("vector constructor with ");
            append_u32(&mut message, size as u32);
            message.push_str(" components requires ");
            append_u32(&mut message, size as u32);
            message.push_str(" total components, found ");
            append_u32(&mut message, total);
            self.err_owned(SemanticErrorKind::InvalidConversion, call_span, message);
            return Type::Error;
        }
        let unified_elem = unified.unwrap_or(ScalarType::AbstractInt);
        if let Some(target_scalar) = target {
            let ok_target = unified_elem == target_scalar
                || scalar_abstract_convertible(unified_elem, target_scalar);
            if !ok_target {
                let mut message = String::new();
                message.push_str("vector constructor components of type ");
                message.push_str(unified_elem.name());
                message.push_str(" cannot be converted to ");
                message.push_str(target_scalar.name());
                self.err_owned(SemanticErrorKind::InvalidConversion, call_span, message);
                return Type::Error;
            }
            return Type::Vector {
                size,
                element: target_scalar,
            };
        }
        Type::Vector {
            size,
            element: unified_elem,
        }
    }

    fn construct_matrix(
        &mut self,
        columns: u8,
        rows: u8,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        let mut target: Option<ScalarType> = None;
        if template_args.len() > 1 {
            self.err(
                SemanticErrorKind::InvalidTemplateArguments,
                template_span.unwrap_or(call_span),
                "matrix constructors take at most one template argument",
            );
            return Type::Error;
        }
        if template_args.len() == 1 {
            match &template_args[0] {
                TemplateArg::Type(ty) => {
                    let resolved = self.resolve_type(ty);
                    match resolved {
                        Type::Scalar(s) if s.is_float() && s.is_concrete() => target = Some(s),
                        Type::Error => return Type::Error,
                        _ => {
                            self.err(
                                SemanticErrorKind::InvalidType,
                                ty.span,
                                "matrix constructor element type must be a floating-point scalar type",
                            );
                            return Type::Error;
                        }
                    }
                }
                TemplateArg::Expr(_) => {
                    self.err(
                        SemanticErrorKind::InvalidTemplateArguments,
                        template_span.unwrap_or(call_span),
                        "matrix constructor template argument must be a type",
                    );
                    return Type::Error;
                }
            }
        }
        self.construct_matrix_core(columns, rows, target, args, call_span)
    }

    fn construct_matrix_core(
        &mut self,
        columns: u8,
        rows: u8,
        target: Option<ScalarType>,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        let arg_types = self.check_arg_types(args);
        if any_type_error(&arg_types) {
            return Type::Error;
        }
        let default_elem = target.unwrap_or(ScalarType::AbstractFloat);
        if args.len() == 0 {
            return Type::Matrix {
                columns,
                rows,
                element: default_elem,
            };
        }
        if args.len() == 1 {
            match &arg_types[0] {
                Type::Matrix {
                    columns: c,
                    rows: r,
                    element,
                } => {
                    if *c != columns || *r != rows {
                        self.err(
                            SemanticErrorKind::InvalidConversion,
                            args[0].span,
                            "matrix constructor copy requires a matrix of the same dimensions",
                        );
                        return Type::Error;
                    }
                    let element = if let Some(target_scalar) = target {
                        if !(element.is_float() || *element == ScalarType::AbstractInt) {
                            self.err(
                                SemanticErrorKind::InvalidConversion,
                                args[0].span,
                                "matrix copy requires a floating-point element type",
                            );
                            return Type::Error;
                        }
                        target_scalar
                    } else if *element == ScalarType::AbstractInt {
                        ScalarType::AbstractFloat
                    } else {
                        *element
                    };
                    return Type::Matrix {
                        columns,
                        rows,
                        element,
                    };
                }
                _ => {
                    let mut message = String::new();
                    message.push_str("invalid argument to matrix constructor: ");
                    message.push_str(self.type_name(&arg_types[0]).as_str());
                    self.err_owned(SemanticErrorKind::InvalidConversion, args[0].span, message);
                    return Type::Error;
                }
            }
        }
        let column_form = args.len() == columns as usize;
        if column_form {
            let mut all_vectors = true;
            let mut i: usize = 0;
            while i < arg_types.len() {
                match &arg_types[i] {
                    Type::Vector { size, .. } if *size == rows => {}
                    _ => {
                        all_vectors = false;
                        break;
                    }
                }
                i += 1;
            }
            if all_vectors {
                return self.construct_matrix_components(
                    columns,
                    rows,
                    target,
                    &arg_types,
                    true,
                    call_span,
                );
            }
        }
        if args.len() == (columns as usize) * (rows as usize) {
            let mut all_scalars = true;
            let mut i: usize = 0;
            while i < arg_types.len() {
                match &arg_types[i] {
                    Type::Scalar(_) => {}
                    _ => {
                        all_scalars = false;
                        break;
                    }
                }
                i += 1;
            }
            if all_scalars {
                return self.construct_matrix_components(
                    columns,
                    rows,
                    target,
                    &arg_types,
                    false,
                    call_span,
                );
            }
        }
        let mut message = String::new();
        message.push_str("matrix constructor expects ");
        append_u32(&mut message, columns as u32);
        message.push_str(" column vectors of size ");
        append_u32(&mut message, rows as u32);
        message.push_str(" or ");
        append_u32(&mut message, (columns as u32) * (rows as u32));
        message.push_str(" scalar components");
        self.err_owned(SemanticErrorKind::InvalidConversion, call_span, message);
        Type::Error
    }

    fn construct_matrix_components(
        &mut self,
        columns: u8,
        rows: u8,
        target: Option<ScalarType>,
        arg_types: &[Type],
        column_form: bool,
        call_span: Span,
    ) -> Type {
        let mut unified: Option<ScalarType> = None;
        let mut i: usize = 0;
        while i < arg_types.len() {
            let element = match (&arg_types[i], column_form) {
                (Type::Vector { element, .. }, true) => *element,
                (Type::Scalar(s), false) => *s,
                _ => {
                    self.err(
                        SemanticErrorKind::InvalidConversion,
                        call_span,
                        "matrix constructor arguments must all be scalars or all be column vectors",
                    );
                    return Type::Error;
                }
            };
            unified = match unified {
                None => Some(element),
                Some(prev) => match common_scalar_type(prev, element) {
                    Some(c) => Some(c),
                    None => {
                        self.err(
                            SemanticErrorKind::TypeMismatch,
                            call_span,
                            "matrix constructor components must have a common scalar type",
                        );
                        return Type::Error;
                    }
                },
            };
            i += 1;
        }
        let unified_elem = unified.unwrap_or(ScalarType::AbstractFloat);
        if !(unified_elem.is_float() || unified_elem == ScalarType::AbstractInt) {
            self.err(
                SemanticErrorKind::InvalidConversion,
                call_span,
                "matrix constructor components must be floating point",
            );
            return Type::Error;
        }
        let elem = if let Some(target_scalar) = target {
            let ok = unified_elem == target_scalar
                || scalar_abstract_convertible(unified_elem, target_scalar)
                || (unified_elem.is_float()
                    && target_scalar.is_float()
                    && unified_elem.is_concrete());
            // Column/element overloads of matCxR<T> require component type
            // T; only abstract conversions and the matrix-copy overload
            // convert concrete float types. Accept concrete float conversion
            // leniently for the element form.
            if !ok {
                let mut message = String::new();
                message.push_str("matrix constructor components of type ");
                message.push_str(unified_elem.name());
                message.push_str(" cannot be converted to ");
                message.push_str(target_scalar.name());
                self.err_owned(SemanticErrorKind::InvalidConversion, call_span, message);
                return Type::Error;
            }
            target_scalar
        } else if unified_elem == ScalarType::AbstractInt {
            ScalarType::AbstractFloat
        } else {
            unified_elem
        };
        Type::Matrix {
            columns,
            rows,
            element: elem,
        }
    }

    fn construct_array(
        &mut self,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        let mut element: Option<Type> = None;
        let mut count: Option<u32> = None;
        if template_args.len() > 2 {
            self.err(
                SemanticErrorKind::InvalidTemplateArguments,
                template_span.unwrap_or(call_span),
                "array constructors take at most an element type and an element count",
            );
            return Type::Error;
        }
        if template_args.len() >= 1 {
            match &template_args[0] {
                TemplateArg::Type(ty) => {
                    let resolved = self.resolve_type(ty);
                    self.ensure_structs_in_type(&resolved);
                    if !resolved.is_error() {
                        if resolved.is_abstract()
                            || !type_is_constructible(&resolved, &self.structs)
                        {
                            self.err(
                                SemanticErrorKind::NotConstructible,
                                ty.span,
                                "array constructor element type must be concrete and constructible",
                            );
                            return Type::Error;
                        }
                    } else {
                        return Type::Error;
                    }
                    element = Some(resolved);
                }
                TemplateArg::Expr(_) => {
                    self.err(
                        SemanticErrorKind::InvalidTemplateArguments,
                        template_span.unwrap_or(call_span),
                        "the first array constructor template argument must be an element type",
                    );
                    return Type::Error;
                }
            }
        }
        if template_args.len() == 2 {
            match &template_args[1] {
                TemplateArg::Expr(expr) => match self.resolve_array_size(expr) {
                    Some(ArraySize::Fixed(n)) => count = Some(n),
                    Some(_) => {
                        self.err(
                            SemanticErrorKind::InvalidArrayLength,
                            expr.span,
                            "array constructor length must evaluate to a known constant integer",
                        );
                        return Type::Error;
                    }
                    None => return Type::Error,
                },
                TemplateArg::Type(_) => {
                    self.err(
                        SemanticErrorKind::InvalidTemplateArguments,
                        template_span.unwrap_or(call_span),
                        "the second array constructor template argument must be an element count expression",
                    );
                    return Type::Error;
                }
            }
        }
        self.construct_array_core(element, count, args, call_span)
    }

    fn construct_array_core(
        &mut self,
        element: Option<Type>,
        count: Option<u32>,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        let arg_types = self.check_arg_types(args);
        if any_type_error(&arg_types) {
            return Type::Error;
        }
        if args.len() == 0 {
            let elem = match element {
                Some(e) => e,
                None => {
                    self.err(
                        SemanticErrorKind::InvalidTemplateArguments,
                        call_span,
                        "cannot infer the element type of a zero-value array constructor",
                    );
                    return Type::Error;
                }
            };
            let n = match count {
                Some(n) => n,
                None => {
                    self.err(
                        SemanticErrorKind::InvalidArrayLength,
                        call_span,
                        "cannot infer the length of a zero-value array constructor without a count",
                    );
                    return Type::Error;
                }
            };
            return Type::Array {
                element: Box::new(elem),
                size: ArraySize::Fixed(n),
            };
        }
        let mut elem_ty: Type;
        match &element {
            Some(e) => {
                elem_ty = e.clone();
                let mut i: usize = 0;
                while i < args.len() {
                    self.check_assignable_expr(
                        &args[i],
                        &arg_types[i],
                        e,
                        "array element",
                        SemanticErrorKind::TypeMismatch,
                    );
                    i += 1;
                }
            }
            None => {
                let mut unified = arg_types[0].clone();
                let mut i: usize = 1;
                let mut unified_ok = true;
                while i < arg_types.len() {
                    match common_type(&unified, &arg_types[i]) {
                        Some(t) => unified = t,
                        None => {
                            unified_ok = false;
                            break;
                        }
                    }
                    i += 1;
                }
                if !unified_ok {
                    self.err(
                        SemanticErrorKind::TypeMismatch,
                        call_span,
                        "array constructor elements must have a common type",
                    );
                    return Type::Error;
                }
                if unified.is_abstract() && !type_is_constructible(&unified, &self.structs) {
                    self.err(
                        SemanticErrorKind::NotConstructible,
                        call_span,
                        "array constructor element type must be constructible",
                    );
                    return Type::Error;
                }
                if !unified.is_abstract() && !type_is_constructible(&unified, &self.structs) {
                    self.err(
                        SemanticErrorKind::NotConstructible,
                        call_span,
                        "array constructor element type must be constructible",
                    );
                    return Type::Error;
                }
                elem_ty = unified;
            }
        }
        let n: u32;
        match count {
            Some(expected) => {
                if args.len() as u32 != expected {
                    let mut message = String::new();
                    message.push_str("array constructor declares ");
                    append_u32(&mut message, expected);
                    message.push_str(" elements but has ");
                    append_u32(&mut message, args.len() as u32);
                    message.push_str(" arguments");
                    self.err_owned(SemanticErrorKind::InvalidArgumentCount, call_span, message);
                }
                n = expected;
            }
            None => n = args.len() as u32,
        }
        if n == 0 {
            self.err(
                SemanticErrorKind::InvalidArrayLength,
                call_span,
                "array constructor length must be greater than zero",
            );
            return Type::Error;
        }
        let _ = &mut elem_ty;
        Type::Array {
            element: Box::new(elem_ty),
            size: ArraySize::Fixed(n),
        }
    }

    fn construct_struct(
        &mut self,
        id: usize,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        args: &[Expr],
        call_span: Span,
        name_span: Span,
    ) -> Type {
        if template_args.len() > 0 {
            self.err(
                SemanticErrorKind::InvalidTemplateArguments,
                template_span.unwrap_or(name_span),
                "structure constructors do not take template arguments",
            );
        }
        self.ensure_struct_ready(id);
        if id >= self.structs.len() {
            return Type::Error;
        }
        let members = self.structs[id].members.clone();
        let struct_name = self.structs[id].name.clone();
        if members.len() == 0 {
            return Type::Error;
        }
        if !type_is_constructible(&Type::Struct(id), &self.structs) {
            let mut message = String::new();
            message.push_str("structure type ");
            message.push_str(quoted(struct_name.as_str()).as_str());
            message.push_str(" is not constructible");
            self.err_owned(SemanticErrorKind::NotConstructible, name_span, message);
            return Type::Error;
        }
        if args.len() == 0 {
            return Type::Struct(id);
        }
        if args.len() != members.len() {
            let mut message = String::new();
            message.push_str("structure ");
            message.push_str(quoted(struct_name.as_str()).as_str());
            message.push_str(" has ");
            append_usize(&mut message, members.len());
            message.push_str(" member(s) but the constructor has ");
            append_usize(&mut message, args.len());
            message.push_str(" argument(s)");
            self.err_owned(SemanticErrorKind::InvalidArgumentCount, call_span, message);
        }
        let mut i: usize = 0;
        while i < args.len() {
            let t = self.check_expr(&args[i]).ty;
            if i < members.len() && !t.is_error() && !members[i].ty.is_error() {
                self.check_assignable_expr(
                    &args[i],
                    &t,
                    &members[i].ty,
                    "structure initializer",
                    SemanticErrorKind::TypeMismatch,
                );
            }
            i += 1;
        }
        Type::Struct(id)
    }

    fn check_bitcast(
        &mut self,
        name_span: Span,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        if template_args.len() != 1 {
            self.err(
                SemanticErrorKind::InvalidTemplateArguments,
                template_span.unwrap_or(name_span),
                "bitcast requires exactly one template type argument",
            );
            let _ = self.check_arg_types(args);
            return Type::Error;
        }
        let target = match &template_args[0] {
            TemplateArg::Type(ty) => {
                let resolved = self.resolve_type(ty);
                self.ensure_structs_in_type(&resolved);
                resolved
            }
            TemplateArg::Expr(_) => {
                self.err(
                    SemanticErrorKind::InvalidTemplateArguments,
                    template_span.unwrap_or(name_span),
                    "bitcast template argument must be a type",
                );
                return Type::Error;
            }
        };
        if target.is_error() {
            return Type::Error;
        }
        let target_bits = match numeric_bit_width(&target) {
            Some(bits) => bits,
            None => {
                self.err(
                    SemanticErrorKind::InvalidType,
                    template_span.unwrap_or(name_span),
                    "bitcast target type must be a concrete numeric scalar or vector",
                );
                return Type::Error;
            }
        };
        if args.len() != 1 {
            let mut message = String::new();
            message.push_str("bitcast expects exactly one argument, found ");
            append_usize(&mut message, args.len());
            self.err_owned(SemanticErrorKind::InvalidArgumentCount, call_span, message);
            let _ = self.check_arg_types(args);
            return target;
        }
        let arg = &args[0];
        let arg_ty = self.check_expr(arg).ty;
        if arg_ty.is_error() {
            return target;
        }
        // Abstract integer bitcasts: only to u32 / vecN<u32> shapes.
        let mut abstract_int_ok = false;
        match &arg_ty {
            Type::Scalar(ScalarType::AbstractInt) => {
                abstract_int_ok = target == Type::Scalar(ScalarType::U32);
            }
            Type::Vector {
                size,
                element: ScalarType::AbstractInt,
            } => match &target {
                Type::Vector {
                    size: ts,
                    element: ScalarType::U32,
                } => abstract_int_ok = ts == size,
                _ => {}
            },
            _ => {}
        }
        if abstract_int_ok {
            return target;
        }
        let arg_bits = numeric_bit_width(&arg_ty);
        match arg_bits {
            Some(bits) if bits == target_bits => target,
            _ => {
                let mut message = String::new();
                message.push_str("bitcast cannot reinterpret ");
                message.push_str(self.type_name(&arg_ty).as_str());
                message.push_str(" as ");
                message.push_str(self.type_name(&target).as_str());
                message.push_str(": the bit widths differ or a type is not numeric");
                self.err_owned(SemanticErrorKind::InvalidConversion, arg.span, message);
                target
            }
        }
    }
}

fn numeric_bit_width(ty: &Type) -> Option<u32> {
    match ty {
        Type::Scalar(s) => s.bit_width(),
        Type::Vector { size, element } => {
            let bits = element.bit_width()?;
            Some(bits * (*size as u32))
        }
        _ => None,
    }
}

// ===========================================================================
// Builtin calls
// ===========================================================================

/// Whether a builtin call's result must be used (WGSL `@must_use`).
///
/// WGSL declares the side-effect-free value-returning builtins `@must_use`.
/// The exceptions are the atomic operations (they have side effects), the
/// void builtins (`atomicStore`, barriers, `textureStore`) and the
/// not-implemented side-effecting builtins. Everything else in the builtin
/// table is a value-returning `@must_use` builtin; this includes the
/// texture reading builtins and `workgroupUniformLoad`, which the WGSL
/// overload declarations also mark `@must_use`.
fn builtin_is_must_use(name: &str) -> bool {
    match name {
        "atomicLoad" | "atomicStore" | "atomicAdd" | "atomicSub" | "atomicMax" | "atomicMin"
        | "atomicAnd" | "atomicOr" | "atomicXor" | "atomicExchange" | "atomicStoreMin"
        | "atomicStoreMax" | "atomicCompareExchangeWeak" | "storageBarrier" | "textureBarrier"
        | "workgroupBarrier" | "textureStore" => false,
        _ => is_builtin_function_name(name),
    }
}

/// Whether `name` spells one of the predeclared value constructors
/// (scalar, vector or matrix type generators, or `array`). Every WGSL
/// value constructor is a `@must_use` builtin; structure and type-alias
/// constructors are detected through the module symbol table instead.
fn constructor_name_is_must_use(name: &str) -> bool {
    if concrete_scalar_from_name(name).is_some() {
        return true;
    }
    if vector_name_size(name).is_some() {
        return true;
    }
    if matrix_name_shape(name).is_some() {
        return true;
    }
    name == "array"
}

fn is_builtin_function_name(name: &str) -> bool {
    match name {
        "all" | "any" | "select" | "arrayLength" | "bitcast" | "abs" | "acos" | "acosh"
        | "asin" | "asinh" | "atan" | "atanh" | "atan2" | "ceil" | "clamp" | "cos" | "cosh"
        | "countLeadingZeros" | "countOneBits" | "countTrailingZeros" | "cross" | "degrees"
        | "determinant" | "distance" | "dot" | "dot4U8Packed" | "dot4I8Packed" | "exp"
        | "exp2" | "extractBits" | "faceForward" | "firstLeadingBit" | "firstTrailingBit"
        | "floor" | "fma" | "fract" | "insertBits" | "inverseSqrt" | "ldexp" | "length"
        | "log" | "log2" | "max" | "min" | "mix" | "normalize" | "pow" | "quantizeToF16"
        | "radians" | "reflect" | "refract" | "reverseBits" | "round" | "saturate" | "sign"
        | "sin" | "sinh" | "smoothstep" | "sqrt" | "step" | "tan" | "tanh" | "transpose"
        | "trunc" | "dpdx" | "dpdxCoarse" | "dpdxFine" | "dpdy" | "dpdyCoarse" | "dpdyFine"
        | "fwidth" | "fwidthCoarse" | "fwidthFine" | "textureDimensions" | "textureGather"
        | "textureGatherCompare" | "textureLoad" | "textureNumLayers" | "textureNumLevels"
        | "textureNumSamples" | "textureSample" | "textureSampleBias"
        | "textureSampleCompare" | "textureSampleCompareLevel" | "textureSampleGrad"
        | "textureSampleLevel" | "textureSampleBaseClampToEdge" | "textureStore"
        | "atomicLoad" | "atomicStore" | "atomicAdd" | "atomicSub" | "atomicMax"
        | "atomicMin" | "atomicAnd" | "atomicOr" | "atomicXor" | "atomicExchange"
        | "pack4x8snorm" | "pack4x8unorm" | "pack4xI8" | "pack4xU8" | "pack4xI8Clamp"
        | "pack4xU8Clamp" | "pack2x16snorm" | "pack2x16unorm" | "pack2x16float"
        | "unpack4x8snorm" | "unpack4x8unorm" | "unpack4xI8" | "unpack4xU8"
        | "unpack2x16snorm" | "unpack2x16unorm" | "unpack2x16float" | "storageBarrier"
        | "textureBarrier" | "workgroupBarrier" | "workgroupUniformLoad" => true,
        _ => false,
    }
}

fn is_known_unsupported_builtin(name: &str) -> bool {
    match name {
        "frexp" | "modf" | "atomicCompareExchangeWeak" | "atomicStoreMin" | "atomicStoreMax"
        | "bufferView" | "bufferArrayView" => true,
        _ => str_starts_with(name, "subgroup") || str_starts_with(name, "quad"),
    }
}

fn texel_format_scalar(format: &str) -> ScalarType {
    if str_ends_with(format, "uint") {
        return ScalarType::U32;
    }
    if str_ends_with(format, "sint") {
        return ScalarType::I32;
    }
    ScalarType::F32
}

fn texture_texel_scalar(tex: &TextureType) -> ScalarType {
    if tex.is_depth() {
        return ScalarType::F32;
    }
    if tex.kind == TextureKind::External {
        return ScalarType::F32;
    }
    if tex.kind == TextureKind::Storage {
        let format = match &tex.format {
            Some(f) => f.as_str(),
            None => "rgba8unorm",
        };
        return texel_format_scalar(format);
    }
    tex.texel.unwrap_or(ScalarType::F32)
}

fn texture_texel_result(tex: &TextureType) -> Type {
    if tex.is_depth() && tex.kind == TextureKind::Depth {
        // plain sampled depth textures return f32; multisampled depth loads
        // are represented as f32 as well.
        return Type::Scalar(ScalarType::F32);
    }
    Type::Vector {
        size: 4,
        element: texture_texel_scalar(tex),
    }
}

fn is_integer_scalar_any(ty: &Type) -> bool {
    match ty {
        Type::Scalar(s) => s.is_integer(),
        _ => false,
    }
}

fn is_integer_vector_type(ty: &Type) -> bool {
    match ty {
        Type::Vector { element, .. } => element.is_integer(),
        _ => false,
    }
}

fn is_vector_type(ty: &Type) -> bool {
    match ty {
        Type::Vector { .. } => true,
        _ => false,
    }
}

fn is_integer_concrete_scalar(ty: &Type) -> bool {
    match ty {
        Type::Scalar(s) => s.is_integer() && s.is_concrete(),
        _ => false,
    }
}

fn is_integer_concrete_scalar_or_vector(ty: &Type) -> bool {
    match ty {
        Type::Scalar(s) => s.is_integer() && s.is_concrete(),
        Type::Vector { element, .. } => element.is_integer() && element.is_concrete(),
        _ => false,
    }
}

fn is_f32_scalar_or_vector(ty: &Type) -> bool {
    match ty {
        Type::Scalar(ScalarType::F32) => true,
        Type::Vector {
            element: ScalarType::F32,
            ..
        } => true,
        _ => false,
    }
}

fn is_vector_of(ty: &Type, size: u8, element: ScalarType) -> bool {
    match ty {
        Type::Vector {
            size: s,
            element: e,
        } => *s == size && *e == element,
        _ => false,
    }
}

impl<'a> Checker<'a> {
    fn builtin_arity(
        &mut self,
        name: &str,
        got: usize,
        min: usize,
        max: usize,
        span: Span,
    ) -> bool {
        if got >= min && got <= max {
            return true;
        }
        let mut message = String::new();
        message.push_str("builtin ");
        message.push_str(quoted(name).as_str());
        message.push_str(" expects ");
        append_usize(&mut message, min);
        if min != max {
            message.push_str(" to ");
            append_usize(&mut message, max);
        }
        message.push_str(" argument(s), found ");
        append_usize(&mut message, got);
        self.err_owned(SemanticErrorKind::InvalidArgumentCount, span, message);
        false
    }

    fn builtin_type_error(&mut self, name: &str, span: Span, expected: &str) {
        let mut message = String::new();
        message.push_str("invalid argument to builtin ");
        message.push_str(quoted(name).as_str());
        message.push_str(": ");
        message.push_str(expected);
        self.err_owned(SemanticErrorKind::InvalidOperand, span, message);
    }

    fn builtin_numeric_same_shape(
        &mut self,
        name: &str,
        types: &[Type],
        args: &[Expr],
        call_span: Span,
        expected: usize,
    ) -> Type {
        if !self.builtin_arity(name, types.len(), expected, expected, call_span) {
            return Type::Error;
        }
        if any_type_error(types) {
            return Type::Error;
        }
        let mut components: u8 = 0;
        let mut common: Option<ScalarType> = None;
        let mut i: usize = 0;
        while i < types.len() {
            match numeric_shape(&types[i]) {
                Some((n, e)) => {
                    if i == 0 {
                        components = n;
                    } else if n != components {
                        self.builtin_type_error(
                            name,
                            args[i].span,
                            "all arguments must be scalars or vectors of the same size",
                        );
                        return Type::Error;
                    }
                    common = match common {
                        None => Some(e),
                        Some(prev) => match common_scalar_type(prev, e) {
                            Some(c) => Some(c),
                            None => {
                                self.builtin_type_error(
                                    name,
                                    args[i].span,
                                    "arguments must have a common numeric type",
                                );
                                return Type::Error;
                            }
                        },
                    };
                }
                None => {
                    self.builtin_type_error(name, args[i].span, "expected numeric scalar or vector arguments");
                    return Type::Error;
                }
            }
            i += 1;
        }
        shape_type(components, common.unwrap_or(ScalarType::I32))
    }

    fn builtin_float_same_shape(
        &mut self,
        name: &str,
        types: &[Type],
        args: &[Expr],
        call_span: Span,
        expected: usize,
    ) -> Type {
        if !self.builtin_arity(name, types.len(), expected, expected, call_span) {
            return Type::Error;
        }
        if any_type_error(types) {
            return Type::Error;
        }
        let mut components: u8 = 0;
        let mut common: Option<ScalarType> = None;
        let mut i: usize = 0;
        while i < types.len() {
            match float_shape(&types[i]) {
                Some((n, e)) => {
                    if i == 0 {
                        components = n;
                    } else if n != components {
                        self.builtin_type_error(
                            name,
                            args[i].span,
                            "all arguments must be scalars or vectors of the same size",
                        );
                        return Type::Error;
                    }
                    common = match common {
                        None => Some(e),
                        Some(prev) => match common_scalar_type(prev, e) {
                            Some(c) => Some(c),
                            None => {
                                self.builtin_type_error(
                                    name,
                                    args[i].span,
                                    "arguments must have a common floating-point type",
                                );
                                return Type::Error;
                            }
                        },
                    };
                }
                None => {
                    self.builtin_type_error(name, args[i].span, "expected floating-point scalar or vector arguments");
                    return Type::Error;
                }
            }
            i += 1;
        }
        let elem = common.unwrap_or(ScalarType::AbstractFloat);
        shape_type(components, elem)
    }

    fn check_builtin_call(
        &mut self,
        name: &str,
        name_span: Span,
        template_args: &[TemplateArg],
        template_span: Option<Span>,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        if name == "bitcast" {
            return self.check_bitcast(name_span, template_args, template_span, args, call_span);
        }
        if template_args.len() > 0 {
            self.err(
                SemanticErrorKind::InvalidTemplateArguments,
                template_span.unwrap_or(name_span),
                "this builtin does not take template arguments",
            );
        }
        if self.const_context_depth > 0 && is_non_const_builtin(name) {
            let mut message = String::new();
            message.push_str("builtin ");
            message.push_str(quoted(name).as_str());
            message.push_str(" cannot be used in a constant expression");
            self.err_owned(SemanticErrorKind::NonConstExpression, call_span, message);
        }
        let types = self.check_arg_types(args);
        let count = args.len();

        match name {
            "all" | "any" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                let ok = match &types[0] {
                    Type::Scalar(ScalarType::Bool) => true,
                    Type::Vector {
                        element: ScalarType::Bool,
                        ..
                    } => true,
                    _ => false,
                };
                if !ok {
                    self.builtin_type_error(name, args[0].span, "expected bool or vecN<bool>");
                    return Type::Error;
                }
                Type::Scalar(ScalarType::Bool)
            }
            "select" => {
                if !self.builtin_arity(name, count, 3, 3, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match &types[2] {
                    Type::Scalar(ScalarType::Bool) => match common_type(&types[0], &types[1]) {
                        Some(t) => t,
                        None => {
                            self.builtin_type_error(
                                name,
                                call_span,
                                "select operands must have a common type",
                            );
                            Type::Error
                        }
                    },
                    Type::Vector {
                        size,
                        element: ScalarType::Bool,
                    } => {
                        let size = *size;
                        match (&types[0], &types[1]) {
                            (
                                Type::Vector {
                                    size: s1,
                                    element: e1,
                                },
                                Type::Vector {
                                    size: s2,
                                    element: e2,
                                },
                            ) if *s1 == size && *s2 == size => {
                                match common_scalar_type(*e1, *e2) {
                                    Some(c) => Type::Vector {
                                        size,
                                        element: c,
                                    },
                                    None => {
                                        self.builtin_type_error(
                                            name,
                                            call_span,
                                            "select operand elements must have a common type",
                                        );
                                        Type::Error
                                    }
                                }
                            }
                            _ => {
                                self.builtin_type_error(
                                    name,
                                    call_span,
                                    "vector select operands must be vecN<T> with the condition's size",
                                );
                                Type::Error
                            }
                        }
                    }
                    _ => {
                        self.builtin_type_error(
                            name,
                            args[2].span,
                            "select condition must be bool or vecN<bool>",
                        );
                        Type::Error
                    }
                }
            }
            "arrayLength" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                let ok = match &types[0] {
                    Type::Pointer {
                        address_space: AddressSpace::Storage
                        | AddressSpace::Uniform
                        | AddressSpace::Workgroup,
                        target,
                        ..
                    } => match &**target {
                        Type::Array {
                            size: ArraySize::Runtime,
                            ..
                        } => true,
                        _ => false,
                    },
                    _ => false,
                };
                if !ok {
                    self.builtin_type_error(
                        name,
                        args[0].span,
                        "expected a pointer to a runtime-sized array in storage, uniform or workgroup memory",
                    );
                    return Type::Error;
                }
                Type::Scalar(ScalarType::U32)
            }
            "abs" | "sign" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match numeric_shape(&types[0]) {
                    Some((n, e)) => shape_type(n, e),
                    None => {
                        self.builtin_type_error(name, args[0].span, "expected a numeric scalar or vector");
                        Type::Error
                    }
                }
            }
            "acos" | "acosh" | "asin" | "asinh" | "atan" | "atanh" | "ceil" | "cos"
            | "cosh" | "degrees" | "exp" | "exp2" | "floor" | "fract" | "inverseSqrt"
            | "log" | "log2" | "radians" | "round" | "saturate" | "sin" | "sinh" | "sqrt"
            | "tan" | "tanh" | "trunc" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match float_shape(&types[0]) {
                    Some((n, e)) => shape_type(n, e),
                    None => {
                        self.builtin_type_error(name, args[0].span, "expected a floating-point scalar or vector");
                        Type::Error
                    }
                }
            }
            "quantizeToF16" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if !is_f32_scalar_or_vector(&types[0]) {
                    self.builtin_type_error(name, args[0].span, "expected f32 or vecN<f32>");
                    return Type::Error;
                }
                types[0].clone()
            }
            "min" | "max" => self.builtin_numeric_same_shape(name, &types, args, call_span, 2),
            "clamp" => self.builtin_numeric_same_shape(name, &types, args, call_span, 3),
            "pow" | "atan2" | "step" | "fma" | "smoothstep" => {
                let expected = if name == "fma" || name == "smoothstep" { 3 } else { 2 };
                self.builtin_float_same_shape(name, &types, args, call_span, expected)
            }
            "dot" => {
                if !self.builtin_arity(name, count, 2, 2, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                let a = match &types[0] {
                    Type::Vector { size, element } if element.is_numeric() => Some((*size, *element)),
                    _ => None,
                };
                let b = match &types[1] {
                    Type::Vector { size, element } if element.is_numeric() => Some((*size, *element)),
                    _ => None,
                };
                match (a, b) {
                    (Some((s1, e1)), Some((s2, e2))) if s1 == s2 => match common_scalar_type(e1, e2) {
                        Some(c) => Type::Scalar(c),
                        None => {
                            self.builtin_type_error(name, call_span, "dot operands must have a common numeric element type");
                            Type::Error
                        }
                    },
                    _ => {
                        self.builtin_type_error(name, call_span, "dot expects two numeric vectors of the same size");
                        Type::Error
                    }
                }
            }
            "cross" => {
                if !self.builtin_arity(name, count, 2, 2, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match float_pair_shape(&types[0], &types[1]) {
                    Some((3, e)) => Type::Vector { size: 3, element: e },
                    _ => {
                        self.builtin_type_error(name, call_span, "cross expects two vec3 floating-point vectors");
                        Type::Error
                    }
                }
            }
            "length" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match float_shape(&types[0]) {
                    Some((_, e)) => Type::Scalar(e),
                    None => {
                        self.builtin_type_error(name, args[0].span, "expected a floating-point scalar or vector");
                        Type::Error
                    }
                }
            }
            "distance" => {
                if !self.builtin_arity(name, count, 2, 2, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match float_pair_shape(&types[0], &types[1]) {
                    Some((_, e)) => Type::Scalar(e),
                    None => {
                        self.builtin_type_error(name, call_span, "distance expects two floating-point values of the same shape");
                        Type::Error
                    }
                }
            }
            "normalize" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match float_shape(&types[0]) {
                    Some((n, e)) if n >= 2 => Type::Vector { size: n, element: e },
                    _ => {
                        self.builtin_type_error(name, args[0].span, "expected a floating-point vector");
                        Type::Error
                    }
                }
            }
            "reflect" | "faceForward" => {
                if !self.builtin_arity(name, count, 2, 2, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match float_pair_shape(&types[0], &types[1]) {
                    Some((n, e)) if n >= 2 => Type::Vector { size: n, element: e },
                    _ => {
                        self.builtin_type_error(name, call_span, "expected two floating-point vectors of the same size");
                        Type::Error
                    }
                }
            }
            "refract" => {
                if !self.builtin_arity(name, count, 3, 3, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                let pair = float_pair_shape(&types[0], &types[1]);
                match (pair, float_shape(&types[2])) {
                    (Some((n, e)), Some((1, eta))) if n >= 2 => {
                        match common_scalar_type(e, eta) {
                            Some(c) if c.is_float() || c == ScalarType::AbstractInt => {
                                let c = if c == ScalarType::AbstractInt { ScalarType::AbstractFloat } else { c };
                                Type::Vector { size: n, element: c }
                            }
                            _ => {
                                self.builtin_type_error(name, call_span, "refract index of refraction must be a scalar");
                                Type::Error
                            }
                        }
                    }
                    _ => {
                        self.builtin_type_error(name, call_span, "refract expects two floating-point vectors and a scalar");
                        Type::Error
                    }
                }
            }
            "mix" => {
                if !self.builtin_arity(name, count, 3, 3, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match float_pair_shape(&types[0], &types[1]) {
                    Some((n, e)) => match float_shape(&types[2]) {
                        Some((1, e2)) => match common_scalar_type(e, e2) {
                            Some(c) if c.is_float() || c == ScalarType::AbstractInt => {
                                let c = if c == ScalarType::AbstractInt {
                                    ScalarType::AbstractFloat
                                } else {
                                    c
                                };
                                shape_type(n, c)
                            }
                            _ => {
                                self.builtin_type_error(name, call_span, "mix arguments must have a common floating-point type");
                                Type::Error
                            }
                        },
                        Some((s2, e2)) if s2 == n && n > 1 => {
                            match common_scalar_type(e, e2) {
                                Some(c) if c.is_float() || c == ScalarType::AbstractInt => {
                                    let c = if c == ScalarType::AbstractInt {
                                        ScalarType::AbstractFloat
                                    } else {
                                        c
                                    };
                                    Type::Vector { size: n, element: c }
                                }
                                _ => {
                                    self.builtin_type_error(name, call_span, "mix arguments must have a common floating-point type");
                                    Type::Error
                                }
                            }
                        }
                        _ => {
                            self.builtin_type_error(name, call_span, "mix third argument must be a float scalar or a vector of the same size");
                            Type::Error
                        }
                    },
                    _ => {
                        self.builtin_type_error(name, call_span, "mix expects two floating-point values of the same shape");
                        Type::Error
                    }
                }
            }
            "determinant" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match &types[0] {
                    Type::Matrix {
                        columns,
                        rows,
                        element,
                    } if columns == rows && (element.is_float() || *element == ScalarType::AbstractInt) => {
                        let e = if *element == ScalarType::AbstractInt {
                            ScalarType::AbstractFloat
                        } else {
                            *element
                        };
                        Type::Scalar(e)
                    }
                    _ => {
                        self.builtin_type_error(name, args[0].span, "determinant expects a square floating-point matrix");
                        Type::Error
                    }
                }
            }
            "transpose" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match &types[0] {
                    Type::Matrix {
                        columns,
                        rows,
                        element,
                    } if element.is_float() || *element == ScalarType::AbstractInt => {
                        let e = if *element == ScalarType::AbstractInt {
                            ScalarType::AbstractFloat
                        } else {
                            *element
                        };
                        Type::Matrix {
                            columns: *rows,
                            rows: *columns,
                            element: e,
                        }
                    }
                    _ => {
                        self.builtin_type_error(name, args[0].span, "transpose expects a floating-point matrix");
                        Type::Error
                    }
                }
            }
            "ldexp" => {
                if !self.builtin_arity(name, count, 2, 2, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match (float_shape(&types[0]), numeric_shape(&types[1])) {
                    (Some((n1, e1)), Some((n2, e2))) if n1 == n2 && e2.is_integer() => {
                        if e1 == ScalarType::AbstractFloat && e2.is_concrete() {
                            shape_type(n1, ScalarType::F32)
                        } else {
                            shape_type(n1, e1)
                        }
                    }
                    _ => {
                        self.builtin_type_error(name, call_span, "ldexp expects a floating-point value and an integer exponent of the same shape");
                        Type::Error
                    }
                }
            }
            "countLeadingZeros" | "countOneBits" | "countTrailingZeros" | "reverseBits"
            | "firstLeadingBit" | "firstTrailingBit" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if !is_integer_concrete_scalar_or_vector(&types[0]) {
                    self.builtin_type_error(name, args[0].span, "expected a concrete integer scalar or vector");
                    return Type::Error;
                }
                types[0].clone()
            }
            "extractBits" => {
                if !self.builtin_arity(name, count, 3, 3, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if !is_integer_concrete_scalar_or_vector(&types[0]) {
                    self.builtin_type_error(name, args[0].span, "extractBits expects a concrete integer scalar or vector");
                    return Type::Error;
                }
                if !is_integer_concrete_scalar(&types[1]) || !is_integer_concrete_scalar(&types[2]) {
                    self.builtin_type_error(name, call_span, "extractBits offset and count must be integer scalars");
                    return Type::Error;
                }
                types[0].clone()
            }
            "insertBits" => {
                if !self.builtin_arity(name, count, 4, 4, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if !is_integer_concrete_scalar_or_vector(&types[0]) {
                    self.builtin_type_error(name, args[0].span, "insertBits expects a concrete integer scalar or vector");
                    return Type::Error;
                }
                if types[0] != types[1] {
                    self.builtin_type_error(name, args[1].span, "insertBits value argument must have the same type as the base");
                    return Type::Error;
                }
                if !is_integer_concrete_scalar(&types[2]) || !is_integer_concrete_scalar(&types[3]) {
                    self.builtin_type_error(name, call_span, "insertBits offset and count must be integer scalars");
                    return Type::Error;
                }
                types[0].clone()
            }
            "dot4U8Packed" => {
                if !self.builtin_arity(name, count, 2, 2, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if types[0] != Type::Scalar(ScalarType::U32) || types[1] != Type::Scalar(ScalarType::U32) {
                    self.builtin_type_error(name, call_span, "dot4U8Packed expects two u32 arguments");
                    return Type::Error;
                }
                Type::Scalar(ScalarType::U32)
            }
            "dot4I8Packed" => {
                if !self.builtin_arity(name, count, 2, 2, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if types[0] != Type::Scalar(ScalarType::U32) || types[1] != Type::Scalar(ScalarType::U32) {
                    self.builtin_type_error(name, call_span, "dot4I8Packed expects two u32 arguments");
                    return Type::Error;
                }
                Type::Scalar(ScalarType::I32)
            }
            "pack4x8snorm" | "pack4x8unorm" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if !is_vector_of(&types[0], 4, ScalarType::F32) {
                    self.builtin_type_error(name, args[0].span, "expected vec4<f32>");
                    return Type::Error;
                }
                Type::Scalar(ScalarType::U32)
            }
            "pack4xI8" | "pack4xI8Clamp" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if !is_vector_of(&types[0], 4, ScalarType::I32) {
                    self.builtin_type_error(name, args[0].span, "expected vec4<i32>");
                    return Type::Error;
                }
                Type::Scalar(ScalarType::U32)
            }
            "pack4xU8" | "pack4xU8Clamp" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if !is_vector_of(&types[0], 4, ScalarType::U32) {
                    self.builtin_type_error(name, args[0].span, "expected vec4<u32>");
                    return Type::Error;
                }
                Type::Scalar(ScalarType::U32)
            }
            "pack2x16snorm" | "pack2x16unorm" | "pack2x16float" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if !is_vector_of(&types[0], 2, ScalarType::F32) {
                    self.builtin_type_error(name, args[0].span, "expected vec2<f32>");
                    return Type::Error;
                }
                Type::Scalar(ScalarType::U32)
            }
            "unpack4x8snorm" | "unpack4x8unorm" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if types[0] != Type::Scalar(ScalarType::U32) {
                    self.builtin_type_error(name, args[0].span, "expected u32");
                    return Type::Error;
                }
                Type::Vector {
                    size: 4,
                    element: ScalarType::F32,
                }
            }
            "unpack4xI8" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if types[0] != Type::Scalar(ScalarType::U32) {
                    self.builtin_type_error(name, args[0].span, "expected u32");
                    return Type::Error;
                }
                Type::Vector {
                    size: 4,
                    element: ScalarType::I32,
                }
            }
            "unpack4xU8" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if types[0] != Type::Scalar(ScalarType::U32) {
                    self.builtin_type_error(name, args[0].span, "expected u32");
                    return Type::Error;
                }
                Type::Vector {
                    size: 4,
                    element: ScalarType::U32,
                }
            }
            "unpack2x16snorm" | "unpack2x16unorm" | "unpack2x16float" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                if types[0] != Type::Scalar(ScalarType::U32) {
                    self.builtin_type_error(name, args[0].span, "expected u32");
                    return Type::Error;
                }
                Type::Vector {
                    size: 2,
                    element: ScalarType::F32,
                }
            }
            "dpdx" | "dpdxCoarse" | "dpdxFine" | "dpdy" | "dpdyCoarse" | "dpdyFine"
            | "fwidth" | "fwidthCoarse" | "fwidthFine" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match float_shape(&types[0]) {
                    Some((n, e)) => {
                        let elem = if e == ScalarType::AbstractFloat || e == ScalarType::AbstractInt {
                            ScalarType::F32
                        } else {
                            e
                        };
                        shape_type(n, elem)
                    }
                    None => {
                        self.builtin_type_error(name, args[0].span, "expected a floating-point scalar or vector");
                        Type::Error
                    }
                }
            }
            "atomicLoad" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match atomic_target(&types[0]) {
                    Some(elem) => Type::Scalar(elem),
                    None => {
                        self.builtin_type_error(name, args[0].span, "expected a pointer to an atomic value");
                        Type::Error
                    }
                }
            }
            "atomicStore" => {
                if !self.builtin_arity(name, count, 2, 2, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match atomic_target(&types[0]) {
                    Some(elem) => {
                        self.check_assignable_expr(
                            &args[1],
                            &types[1],
                            &Type::Scalar(elem),
                            "atomicStore value",
                            SemanticErrorKind::TypeMismatch,
                        );
                    }
                    None => {
                        self.builtin_type_error(name, args[0].span, "expected a pointer to an atomic value");
                        return Type::Error;
                    }
                }
                Type::Void
            }
            "atomicAdd" | "atomicSub" | "atomicMax" | "atomicMin" | "atomicAnd" | "atomicOr"
            | "atomicXor" | "atomicExchange" => {
                if !self.builtin_arity(name, count, 2, 2, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match atomic_target(&types[0]) {
                    Some(elem) => {
                        self.check_assignable_expr(
                            &args[1],
                            &types[1],
                            &Type::Scalar(elem),
                            "atomic read-modify-write value",
                            SemanticErrorKind::TypeMismatch,
                        );
                        Type::Scalar(elem)
                    }
                    None => {
                        self.builtin_type_error(name, args[0].span, "expected a pointer to an atomic value");
                        Type::Error
                    }
                }
            }
            "storageBarrier" | "textureBarrier" | "workgroupBarrier" => {
                if !self.builtin_arity(name, count, 0, 0, call_span) {
                    return Type::Error;
                }
                Type::Void
            }
            "workgroupUniformLoad" => {
                if !self.builtin_arity(name, count, 1, 1, call_span) {
                    return Type::Error;
                }
                if any_type_error(&types) {
                    return Type::Error;
                }
                match &types[0] {
                    Type::Pointer {
                        address_space: AddressSpace::Workgroup,
                        target,
                        ..
                    } => (**target).clone(),
                    _ => {
                        self.builtin_type_error(name, args[0].span, "expected a pointer to a workgroup value");
                        Type::Error
                    }
                }
            }
            "textureDimensions" | "textureNumLayers" | "textureNumLevels"
            | "textureNumSamples" | "textureLoad" | "textureStore" | "textureSample"
            | "textureSampleLevel" | "textureSampleGrad" | "textureSampleBias"
            | "textureSampleCompare" | "textureSampleCompareLevel"
            | "textureSampleBaseClampToEdge" | "textureGather" | "textureGatherCompare" => {
                self.check_texture_builtin(name, args, &types, call_span, name_span)
            }
            _ => {
                let mut message = String::new();
                message.push_str("unknown builtin function ");
                message.push_str(quoted(name).as_str());
                self.err_owned(SemanticErrorKind::UnknownBuiltin, name_span, message);
                Type::Error
            }
        }
    }

    fn check_texture_builtin(
        &mut self,
        name: &str,
        args: &[Expr],
        types: &[Type],
        call_span: Span,
        name_span: Span,
    ) -> Type {
        let count = args.len();
        if name == "textureDimensions" {
            if !self.builtin_arity(name, count, 1, 2, call_span) {
                return Type::Error;
            }
            if any_type_error(types) {
                return Type::Error;
            }
            let tex = match as_texture(&types[0]) {
                Some(t) => t.clone(),
                None => {
                    self.builtin_type_error(name, args[0].span, "expected a texture argument");
                    return Type::Error;
                }
            };
            if count == 2 && !is_integer_scalar_any(&types[1]) {
                self.builtin_type_error(name, args[1].span, "textureDimensions level must be an integer scalar");
                return Type::Error;
            }
            if str_contains(tex.name.as_str(), "3d") {
                return Type::Vector {
                    size: 3,
                    element: ScalarType::U32,
                };
            }
            if str_contains(tex.name.as_str(), "1d") {
                return Type::Scalar(ScalarType::U32);
            }
            return Type::Vector {
                size: 2,
                element: ScalarType::U32,
            };
        }
        if name == "textureNumLayers" || name == "textureNumLevels" || name == "textureNumSamples" {
            if !self.builtin_arity(name, count, 1, 1, call_span) {
                return Type::Error;
            }
            if any_type_error(types) {
                return Type::Error;
            }
            if as_texture(&types[0]).is_none() {
                self.builtin_type_error(name, args[0].span, "expected a texture argument");
                return Type::Error;
            }
            return Type::Scalar(ScalarType::U32);
        }
        if name == "textureStore" {
            if !self.builtin_arity(name, count, 3, 3, call_span) {
                return Type::Error;
            }
            if any_type_error(types) {
                return Type::Error;
            }
            let tex = match as_texture(&types[0]) {
                Some(t) => t.clone(),
                None => {
                    self.builtin_type_error(name, args[0].span, "expected a storage texture argument");
                    return Type::Error;
                }
            };
            if tex.kind != TextureKind::Storage {
                self.builtin_type_error(name, args[0].span, "textureStore requires a storage texture");
                return Type::Error;
            }
            if tex.access != Some(AccessMode::Write) && tex.access != Some(AccessMode::ReadWrite) {
                self.builtin_type_error(name, args[0].span, "textureStore requires write or read_write access");
                return Type::Error;
            }
            if !is_integer_vector_type(&types[1]) {
                self.builtin_type_error(name, args[1].span, "textureStore coordinates must be an integer vector");
                return Type::Error;
            }
            let expected = Type::Vector {
                size: 4,
                element: texel_format_scalar(tex.format.as_deref().unwrap_or("rgba8unorm")),
            };
            self.check_assignable_expr(
                &args[2],
                &types[2],
                &expected,
                "textureStore value",
                SemanticErrorKind::TypeMismatch,
            );
            return Type::Void;
        }
        if name == "textureLoad" {
            if !self.builtin_arity(name, count, 2, 4, call_span) {
                return Type::Error;
            }
            if any_type_error(types) {
                return Type::Error;
            }
            let tex = match as_texture(&types[0]) {
                Some(t) => t.clone(),
                None => {
                    self.builtin_type_error(name, args[0].span, "expected a texture argument");
                    return Type::Error;
                }
            };
            if !is_integer_vector_type(&types[1]) {
                self.builtin_type_error(name, args[1].span, "textureLoad coordinates must be an integer vector");
                return Type::Error;
            }
            let mut i: usize = 2;
            while i < count {
                if !is_integer_scalar_any(&types[i]) {
                    self.builtin_type_error(name, args[i].span, "textureLoad level/sample arguments must be integer scalars");
                    return Type::Error;
                }
                i += 1;
            }
            if tex.is_depth() {
                return Type::Scalar(ScalarType::F32);
            }
            return Type::Vector {
                size: 4,
                element: texture_texel_scalar(&tex),
            };
        }
        if name == "textureGather" || name == "textureGatherCompare" {
            let compare = name == "textureGatherCompare";
            let mut tex_index: usize = 0;
            if !compare && count > 0 && as_texture(&types[0]).is_none() {
                tex_index = 1;
            }
            let min: usize = if compare {
                4
            } else if tex_index == 1 {
                4
            } else {
                3
            };
            let max: usize = if compare { 5 } else { min + 1 };
            if !self.builtin_arity(name, count, min, max, call_span) {
                return Type::Error;
            }
            if any_type_error(types) {
                return Type::Error;
            }
            if tex_index == 1 && !is_integer_scalar_any(&types[0]) {
                self.builtin_type_error(name, args[0].span, "textureGather component must be a concrete integer scalar");
                return Type::Error;
            }
            let tex = match as_texture(&types[tex_index]) {
                Some(t) => t.clone(),
                None => {
                    self.builtin_type_error(name, args[tex_index].span, "expected a texture argument");
                    return Type::Error;
                }
            };
            match as_sampler(&types[tex_index + 1]) {
                Some(s) => {
                    if compare && s != SamplerType::Comparison {
                        self.builtin_type_error(name, args[tex_index + 1].span, "expected a comparison sampler");
                        return Type::Error;
                    }
                    if !compare && s != SamplerType::Sampler {
                        self.builtin_type_error(name, args[tex_index + 1].span, "expected a sampler");
                        return Type::Error;
                    }
                }
                None => {
                    self.builtin_type_error(name, args[tex_index + 1].span, "expected a sampler argument");
                    return Type::Error;
                }
            }
            if !is_vector_type(&types[tex_index + 2]) {
                self.builtin_type_error(name, args[tex_index + 2].span, "textureGather coordinates must be a vector");
                return Type::Error;
            }
            if compare {
                return Type::Vector {
                    size: 4,
                    element: ScalarType::F32,
                };
            }
            return Type::Vector {
                size: 4,
                element: texture_texel_scalar(&tex),
            };
        }
        // Sampled texture functions.
        let (min, max) = match name {
            "textureSample" => (3usize, 4usize),
            "textureSampleLevel" => (4, 5),
            "textureSampleGrad" => (5, 6),
            "textureSampleBias" => (4, 5),
            "textureSampleCompare" => (4, 5),
            "textureSampleCompareLevel" => (4, 5),
            "textureSampleBaseClampToEdge" => (3, 3),
            _ => {
                let mut message = String::new();
                message.push_str("unsupported texture builtin ");
                message.push_str(quoted(name).as_str());
                self.err_owned(SemanticErrorKind::UnknownBuiltin, name_span, message);
                return Type::Error;
            }
        };
        if !self.builtin_arity(name, count, min, max, call_span) {
            return Type::Error;
        }
        if any_type_error(types) {
            return Type::Error;
        }
        let compare = name == "textureSampleCompare" || name == "textureSampleCompareLevel";
        let tex = match as_texture(&types[0]) {
            Some(t) => t.clone(),
            None => {
                self.builtin_type_error(name, args[0].span, "expected a texture argument");
                return Type::Error;
            }
        };
        if tex.kind == TextureKind::Storage || tex.kind == TextureKind::External {
            self.builtin_type_error(name, args[0].span, "this texture sample builtin requires a sampled or depth texture");
            return Type::Error;
        }
        match as_sampler(&types[1]) {
            Some(s) => {
                if compare && s != SamplerType::Comparison {
                    self.builtin_type_error(name, args[1].span, "textureSampleCompare requires a comparison sampler");
                    return Type::Error;
                }
                if !compare && s != SamplerType::Sampler {
                    self.builtin_type_error(name, args[1].span, "expected a non-comparison sampler");
                    return Type::Error;
                }
            }
            None => {
                self.builtin_type_error(name, args[1].span, "expected a sampler argument");
                return Type::Error;
            }
        }
        if !is_vector_type(&types[2]) {
            self.builtin_type_error(name, args[2].span, "texture coordinates must be a vector");
            return Type::Error;
        }
        if compare {
            return Type::Scalar(ScalarType::F32);
        }
        if tex.kind == TextureKind::Depth {
            return Type::Scalar(ScalarType::F32);
        }
        Type::Vector {
            size: 4,
            element: texture_texel_scalar(&tex),
        }
    }
}

fn as_texture(ty: &Type) -> Option<&TextureType> {
    match ty {
        Type::Texture(t) => Some(t),
        _ => None,
    }
}

fn as_sampler(ty: &Type) -> Option<SamplerType> {
    match ty {
        Type::Sampler(s) => Some(*s),
        _ => None,
    }
}

fn atomic_target(ty: &Type) -> Option<ScalarType> {
    match ty {
        Type::Pointer { target, .. } => match &**target {
            Type::Atomic(s) => Some(*s),
            _ => None,
        },
        _ => None,
    }
}

// ===========================================================================
// Local scopes, globals, function signatures, statements
// ===========================================================================

fn expr_ident_name(expr: &Expr) -> Option<&str> {
    match &expr.kind {
        ExprKind::Ident { name, .. } => Some(name.as_str()),
        _ => None,
    }
}

fn attr_builtin_name(attributes: &[Attribute]) -> Option<String> {
    match find_attribute(attributes, "builtin") {
        Some(attr) => {
            if attr.args.len() > 0 {
                match expr_ident_name(&attr.args[0]) {
                    Some(s) => Some(copy_text(s)),
                    None => None,
                }
            } else {
                None
            }
        }
        None => None,
    }
}

fn has_io_attribute(attributes: &[Attribute]) -> bool {
    find_attribute(attributes, "location").is_some() || find_attribute(attributes, "builtin").is_some()
}

fn entry_io_type_allowed(ty: &Type) -> bool {
    match ty {
        Type::Scalar(_) | Type::Vector { .. } | Type::Matrix { .. } | Type::Struct(_) => true,
        Type::Array { size, .. } => match size {
            ArraySize::Fixed(_) => true,
            _ => false,
        },
        Type::Error => true,
        _ => false,
    }
}

fn stmt_always_returns(stmt: &Statement) -> bool {
    match &stmt.kind {
        StatementKind::Return(_) => true,
        StatementKind::Block(block) => block_always_returns(block),
        StatementKind::If {
            then_block,
            else_block: Some(else_block),
            ..
        } => block_always_returns(then_block) && block_always_returns(else_block),
        StatementKind::Loop { body, continuing } => {
            if let Some(cont) = continuing {
                if cont.break_if.is_some() {
                    return false;
                }
            }
            if block_has_break_to_enclosing_loop(body) {
                return false;
            }
            block_always_returns(body)
        }
        StatementKind::Switch { cases, .. } => {
            if cases.len() == 0 {
                return false;
            }
            let mut has_default = false;
            let mut all_return = true;
            let mut i: usize = 0;
            while i < cases.len() {
                let mut j: usize = 0;
                while j < cases[i].selectors.len() {
                    match &cases[i].selectors[j] {
                        SwitchSelector::Default(_) => has_default = true,
                        SwitchSelector::Expr(_) => {}
                    }
                    j += 1;
                }
                if !block_always_returns(&cases[i].body) {
                    all_return = false;
                }
                i += 1;
            }
            has_default && all_return
        }
        _ => false,
    }
}

fn block_always_returns(block: &Block) -> bool {
    let mut i: usize = 0;
    while i < block.statements.len() {
        if stmt_always_returns(&block.statements[i]) {
            return true;
        }
        i += 1;
    }
    false
}

fn block_has_break_to_enclosing_loop(block: &Block) -> bool {
    let mut i: usize = 0;
    while i < block.statements.len() {
        if stmt_has_break_to_enclosing_loop(&block.statements[i]) {
            return true;
        }
        i += 1;
    }
    false
}

fn stmt_has_break_to_enclosing_loop(stmt: &Statement) -> bool {
    match &stmt.kind {
        StatementKind::Break => true,
        StatementKind::Block(block) => block_has_break_to_enclosing_loop(block),
        StatementKind::If {
            then_block,
            else_block,
            ..
        } => {
            if block_has_break_to_enclosing_loop(then_block) {
                return true;
            }
            match else_block {
                Some(block) => block_has_break_to_enclosing_loop(block),
                None => false,
            }
        }
        // Breaks in nested loops target the nested loop.
        StatementKind::Loop { body, continuing } => {
            // A break-if in a nested loop's continuing block targets that
            // nested loop; breaks in its body target the nested loop too.
            let _ = (body, continuing);
            false
        }
        StatementKind::For { body, .. } | StatementKind::While { body, .. } => {
            let _ = body;
            false
        }
        // Breaks in a switch target the switch, not an enclosing loop (a
        // switch nested in a loop body does not make the loop breakable).
        StatementKind::Switch { .. } => false,
        _ => false,
    }
}

impl<'a> Checker<'a> {
    fn push_scope(&mut self) {
        self.scopes.push(Scope {
            symbols: Vec::new(),
        });
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn find_local(&self, name: &str) -> Option<LocalSymbol> {
        let mut s = self.scopes.len();
        while s > 0 {
            s -= 1;
            let scope = &self.scopes[s];
            let mut i = scope.symbols.len();
            while i > 0 {
                i -= 1;
                if scope.symbols[i].name.as_str() == name {
                    return Some(scope.symbols[i].clone());
                }
            }
        }
        None
    }

    fn add_local(&mut self, name: &str, span: Span, ty: Type, kind: LocalKind) {
        if self.scopes.len() == 0 {
            return;
        }
        let mut duplicate = false;
        let last = self.scopes.len() - 1;
        let mut i: usize = 0;
        while i < self.scopes[last].symbols.len() {
            if self.scopes[last].symbols[i].name.as_str() == name {
                duplicate = true;
                break;
            }
            i += 1;
        }
        if duplicate {
            let mut message = String::new();
            message.push_str("duplicate declaration of ");
            message.push_str(quoted(name).as_str());
            message.push_str(" in the same scope");
            self.err_owned(SemanticErrorKind::DuplicateDeclaration, span, message);
            return;
        }
        self.scopes[last].symbols.push(LocalSymbol {
            name: copy_text(name),
            span,
            ty,
            kind,
        });
    }

    // ------------------------------------------------------------------
    // Module-scope variables
    // ------------------------------------------------------------------

    fn check_all_globals(&mut self) {
        let count = self.global_ast.len();
        let mut i: usize = 0;
        while i < count {
            self.check_global(i);
            i += 1;
        }
    }

    fn check_global(&mut self, id: usize) {
        if id >= self.global_ast.len() {
            return;
        }
        let decl = self.global_ast[id];
        let mut explicit_ty: Option<Type> = None;
        if let Some(ast_ty) = &decl.ty {
            let ty = self.resolve_type(ast_ty);
            self.ensure_structs_in_type(&ty);
            explicit_ty = Some(ty);
        }
        let handle_type = match &explicit_ty {
            Some(t) => t.is_handle(),
            None => false,
        };
        let mut has_init = decl.init.is_some();

        let mut requested_as: Option<AddressSpace> = None;
        if let Some(name) = &decl.address_space {
            let sp = decl.address_space_span.unwrap_or(decl.name_span);
            match AddressSpace::from_name(name.as_str()) {
                Some(AddressSpace::Handle) => {
                    self.err(
                        SemanticErrorKind::InvalidAddressSpace,
                        sp,
                        "the handle address space must not be written; it is inferred for texture and sampler variables",
                    );
                    requested_as = Some(AddressSpace::Handle);
                }
                Some(space) => requested_as = Some(space),
                None => {
                    let mut message = String::new();
                    message.push_str("unknown address space ");
                    message.push_str(quoted(name.as_str()).as_str());
                    self.err_owned(SemanticErrorKind::InvalidAddressSpace, sp, message);
                }
            }
        }
        let mut requested_access: Option<AccessMode> = None;
        if let Some(name) = &decl.access_mode {
            let sp = decl.access_mode_span.unwrap_or(decl.name_span);
            match AccessMode::from_name(name.as_str()) {
                Some(a) => requested_access = Some(a),
                None => {
                    let mut message = String::new();
                    message.push_str("unknown access mode ");
                    message.push_str(quoted(name.as_str()).as_str());
                    self.err_owned(SemanticErrorKind::InvalidAccessMode, sp, message);
                }
            }
        }

        let address_space: AddressSpace;
        let mut access_mode: AccessMode;
        let mut info_ty: Type = explicit_ty.clone().unwrap_or(Type::Error);
        let mut init_checked_ok = false;

        if handle_type {
            address_space = AddressSpace::Handle;
            access_mode = AccessMode::Read;
            if let Some(space) = requested_as {
                if space != AddressSpace::Handle {
                    self.err(
                        SemanticErrorKind::InvalidAddressSpace,
                        decl.address_space_span.unwrap_or(decl.name_span),
                        "texture, sampler and binding-array variables use the implicit handle address space",
                    );
                }
            }
            if requested_access.is_some() {
                self.err(
                    SemanticErrorKind::InvalidAccessMode,
                    decl.access_mode_span.unwrap_or(decl.name_span),
                    "handle variables do not take an access mode",
                );
            }
            if let Some(init) = &decl.init {
                self.err(
                    SemanticErrorKind::InvalidAddressSpaceUse,
                    init.span,
                    "handle variables (textures, samplers, binding arrays) cannot have an initializer",
                );
                self.const_context_depth += 1;
                let _ = self.check_expr(init);
                self.const_context_depth -= 1;
                has_init = true;
            }
        } else {
            // Address space for a non-handle module variable.
            match requested_as {
                Some(AddressSpace::Handle) => {
                    self.err(
                        SemanticErrorKind::InvalidAddressSpace,
                        decl.address_space_span.unwrap_or(decl.name_span),
                        "the handle address space requires a texture, sampler or binding-array type",
                    );
                    address_space = AddressSpace::Private;
                }
                Some(AddressSpace::Function) => {
                    self.err(
                        SemanticErrorKind::InvalidAddressSpace,
                        decl.address_space_span.unwrap_or(decl.name_span),
                        "the function address space is only allowed for function-scope variables",
                    );
                    address_space = AddressSpace::Private;
                }
                Some(space) => address_space = space,
                None => {
                    address_space = AddressSpace::Private;
                    if explicit_ty.is_some() {
                        self.err(
                            SemanticErrorKind::InvalidAddressSpace,
                            decl.name_span,
                            "module-scope variables must specify an address space (private, workgroup, uniform or storage) unless they are textures or samplers",
                        );
                    }
                }
            }
            access_mode = address_space.default_access_mode();
            if let Some(access) = requested_access {
                if address_space == AddressSpace::Storage {
                    if access == AccessMode::Write {
                        self.err(
                            SemanticErrorKind::InvalidAccessMode,
                            decl.access_mode_span.unwrap_or(decl.name_span),
                            "storage variables may have read or read_write access, not write",
                        );
                    } else {
                        access_mode = access;
                    }
                } else {
                    self.err(
                        SemanticErrorKind::InvalidAccessMode,
                        decl.access_mode_span.unwrap_or(decl.name_span),
                        "an access mode may only be written for the storage address space",
                    );
                }
            }
            let explicit_type = explicit_ty.clone();
            let target_ty_span: Span = match &decl.ty {
                Some(t) => t.span,
                None => decl.name_span,
            };
            match address_space {
                AddressSpace::Uniform => {
                    if explicit_type.is_none() {
                        self.err(
                            SemanticErrorKind::MissingInitializer,
                            decl.name_span,
                            "uniform variables require an explicit type",
                        );
                    }
                    if let Some(ty) = &explicit_type {
                        if !ty.is_error() {
                            if !type_is_host_shareable(ty, &self.structs) {
                                self.err(
                                    SemanticErrorKind::NotHostShareable,
                                    target_ty_span,
                                    "uniform variable store type must be host-shareable",
                                );
                            } else if !type_is_constructible(ty, &self.structs) {
                                self.err(
                                    SemanticErrorKind::NotConstructible,
                                    target_ty_span,
                                    "uniform variable store type must be constructible (uniform buffers cannot contain atomics or runtime-sized arrays)",
                                );
                            }
                        }
                    }
                    if let Some(init) = &decl.init {
                        self.err(
                            SemanticErrorKind::InvalidAddressSpaceUse,
                            init.span,
                            "uniform variables cannot have an initializer",
                        );
                        self.const_context_depth += 1;
                        let _ = self.check_expr(init);
                        self.const_context_depth -= 1;
                    }
                    info_ty = explicit_type.unwrap_or(Type::Error);
                }
                AddressSpace::Storage => {
                    if explicit_type.is_none() {
                        self.err(
                            SemanticErrorKind::MissingInitializer,
                            decl.name_span,
                            "storage variables require an explicit type",
                        );
                    }
                    if let Some(ty) = &explicit_type {
                        if !ty.is_error() {
                            if !type_is_host_shareable(ty, &self.structs) {
                                self.err(
                                    SemanticErrorKind::NotHostShareable,
                                    target_ty_span,
                                    "storage variable store type must be host-shareable",
                                );
                            } else if access_mode == AccessMode::Read
                                && type_contains_atomic(ty, &self.structs)
                            {
                                self.err(
                                    SemanticErrorKind::InvalidAddressSpaceUse,
                                    target_ty_span,
                                    "atomic types may only appear in mutable storage buffers or workgroup variables",
                                );
                            }
                        }
                    }
                    if let Some(init) = &decl.init {
                        self.err(
                            SemanticErrorKind::InvalidAddressSpaceUse,
                            init.span,
                            "storage variables cannot have an initializer",
                        );
                        self.const_context_depth += 1;
                        let _ = self.check_expr(init);
                        self.const_context_depth -= 1;
                    }
                    info_ty = explicit_type.unwrap_or(Type::Error);
                }
                AddressSpace::Workgroup => {
                    if explicit_type.is_none() {
                        self.err(
                            SemanticErrorKind::MissingInitializer,
                            decl.name_span,
                            "workgroup variables require an explicit type",
                        );
                    }
                    if let Some(ty) = &explicit_type {
                        if !ty.is_error() {
                            if ty.is_abstract() || !type_is_fixed_footprint(ty, &self.structs) {
                                self.err(
                                    SemanticErrorKind::InvalidAddressSpaceUse,
                                    target_ty_span,
                                    "workgroup variable store type must be a concrete plain type with a fixed footprint",
                                );
                            }
                        }
                    }
                    if let Some(init) = &decl.init {
                        self.err(
                            SemanticErrorKind::InvalidAddressSpaceUse,
                            init.span,
                            "workgroup variables cannot have an initializer",
                        );
                        self.const_context_depth += 1;
                        let _ = self.check_expr(init);
                        self.const_context_depth -= 1;
                    }
                    info_ty = explicit_type.unwrap_or(Type::Error);
                }
                AddressSpace::Private => {
                    if let Some(ty) = &explicit_type {
                        if !ty.is_error()
                            && !(ty.is_concrete() && type_is_constructible(ty, &self.structs))
                        {
                            self.err(
                                SemanticErrorKind::NotConstructible,
                                target_ty_span,
                                "private variable type must be concrete and constructible",
                            );
                        }
                        info_ty = ty.clone();
                        if let Some(init) = &decl.init {
                            self.const_context_depth += 1;
                            let init_ty = self.check_expr(init).ty;
                            self.const_context_depth -= 1;
                            if !init_ty.is_error() && !ty.is_error() {
                                self.check_assignable_expr(
                                    init,
                                    &init_ty,
                                    ty,
                                    "variable initializer",
                                    SemanticErrorKind::TypeMismatch,
                                );
                            }
                            init_checked_ok = true;
                        } else {
                            init_checked_ok = true;
                        }
                    } else if let Some(init) = &decl.init {
                        self.const_context_depth += 1;
                        let init_ty = self.check_expr(init).ty;
                        self.const_context_depth -= 1;
                        init_checked_ok = true;
                        if init_ty.is_error() {
                            info_ty = Type::Error;
                        } else {
                            let inferred = self.concretize_type(&init_ty);
                            if !(inferred.is_concrete()
                                && type_is_constructible(&inferred, &self.structs))
                            {
                                self.err(
                                    SemanticErrorKind::NotConstructible,
                                    init.span,
                                    "private variable initializer must have a concrete constructible type",
                                );
                                info_ty = Type::Error;
                            } else {
                                self.check_assignable_expr(
                                    init,
                                    &init_ty,
                                    &inferred,
                                    "variable initializer",
                                    SemanticErrorKind::TypeMismatch,
                                );
                                info_ty = inferred;
                            }
                        }
                    } else {
                        self.err(
                            SemanticErrorKind::MissingInitializer,
                            decl.name_span,
                            "variable declaration must have a type or an initializer",
                        );
                        info_ty = Type::Error;
                    }
                }
                AddressSpace::Function => {
                    // Already reported; unreachable for module scope.
                    info_ty = Type::Error;
                }
                AddressSpace::Handle => {
                    info_ty = Type::Error;
                }
            }
            let _ = init_checked_ok;
        }
        self.globals.push(GlobalInfo {
            name: decl.name.clone(),
            span: decl.span,
            ty: info_ty,
            address_space,
            access_mode,
            has_initializer: has_init,
        });
    }

    // ------------------------------------------------------------------
    // Function signatures and entry point checks
    // ------------------------------------------------------------------

    fn check_all_function_signatures(&mut self) {
        let count = self.function_ast.len();
        let mut i: usize = 0;
        while i < count {
            self.check_function_signature(i);
            i += 1;
        }
        i = 0;
        while i < count {
            if let Some(stage) = self.functions[i].stage {
                self.entry_points.push(EntryPointInfo {
                    name: self.functions[i].name.clone(),
                    function_index: i,
                    stage,
                    workgroup_size: self.functions[i].workgroup_size,
                    span: self.functions[i].span,
                });
            }
            i += 1;
        }
    }

    fn check_function_signature(&mut self, id: usize) {
        if id >= self.function_ast.len() {
            return;
        }
        let decl = self.function_ast[id];
        let mut stage: Option<ShaderStage> = None;
        let mut i: usize = 0;
        while i < decl.attributes.len() {
            let attr = &decl.attributes[i];
            let attr_stage = if attr.name.as_str() == "vertex" {
                Some(ShaderStage::Vertex)
            } else if attr.name.as_str() == "fragment" {
                Some(ShaderStage::Fragment)
            } else if attr.name.as_str() == "compute" {
                Some(ShaderStage::Compute)
            } else {
                None
            };
            if let Some(s) = attr_stage {
                if stage.is_none() {
                    stage = Some(s);
                } else {
                    self.err(
                        SemanticErrorKind::MultipleStageAttributes,
                        attr.name_span,
                        "a function may have only one shader stage attribute",
                    );
                }
            }
            i += 1;
        }
        let mut params: Vec<ParamInfo> = Vec::new();
        let mut param_types: Vec<Type> = Vec::new();
        i = 0;
        while i < decl.params.len() {
            let param = &decl.params[i];
            let ty = self.resolve_type(&param.ty);
            self.ensure_structs_in_type(&ty);
            let mut duplicate = false;
            let mut j: usize = 0;
            while j < params.len() {
                if params[j].name.as_str() == param.name.as_str() {
                    duplicate = true;
                    break;
                }
                j += 1;
            }
            if duplicate {
                let mut message = String::new();
                message.push_str("duplicate parameter name ");
                message.push_str(quoted(param.name.as_str()).as_str());
                self.err_owned(
                    SemanticErrorKind::DuplicateDeclaration,
                    param.name_span,
                    message,
                );
            }
            if !ty.is_error() {
                let allowed = match &ty {
                    Type::Pointer { .. } | Type::Texture(_) | Type::Sampler(_) => true,
                    _ => ty.is_concrete() && type_is_constructible(&ty, &self.structs),
                };
                if !allowed {
                    self.err(
                        SemanticErrorKind::InvalidType,
                        param.ty.span,
                        "function parameter type must be constructible, a pointer, a texture or a sampler",
                    );
                }
            }
            params.push(ParamInfo {
                name: param.name.clone(),
                span: param.name_span,
                ty: ty.clone(),
            });
            param_types.push(ty);
            i += 1;
        }
        let mut result_ty: Option<Type> = None;
        if let Some(result) = &decl.result {
            let ty = self.resolve_type(&result.ty);
            self.ensure_structs_in_type(&ty);
            if !ty.is_error() && !type_is_constructible(&ty, &self.structs) {
                self.err(
                    SemanticErrorKind::NotConstructible,
                    result.ty.span,
                    "function return type must be a concrete constructible type",
                );
            }
            result_ty = Some(ty);
        }
        let must_use_attr = find_attribute(&decl.attributes, "must_use");
        let must_use = must_use_attr.is_some();
        if let Some(attr) = must_use_attr {
            if result_ty.is_none() {
                self.err(
                    SemanticErrorKind::InvalidAttribute,
                    attr.span,
                    "@must_use may only be applied to a function with a return type",
                );
            }
        }
        let mut workgroup_size: Option<[u32; 3]> = None;
        let mut has_workgroup_size_attr = false;
        match find_attribute(&decl.attributes, "workgroup_size") {
            Some(attr) => {
                has_workgroup_size_attr = true;
                if stage != Some(ShaderStage::Compute) {
                    self.err(
                        SemanticErrorKind::InvalidAttribute,
                        attr.span,
                        "@workgroup_size may only be applied to a compute shader entry point",
                    );
                }
                workgroup_size = self.check_workgroup_size(attr);
            }
            None => {
                if stage == Some(ShaderStage::Compute) {
                    self.err(
                        SemanticErrorKind::MissingWorkgroupSize,
                        decl.name_span,
                        "compute entry point must have a @workgroup_size attribute",
                    );
                }
            }
        }
        self.functions[id].stage = stage;
        self.functions[id].params = params.clone();
        self.functions[id].result = result_ty.clone();
        self.functions[id].workgroup_size = workgroup_size;
        self.functions[id].has_workgroup_size_attr = has_workgroup_size_attr;
        self.functions[id].must_use = must_use;
        if let Some(st) = stage {
            self.check_entry_point(id, st, &param_types, &result_ty);
        }
    }

    fn check_entry_point(
        &mut self,
        id: usize,
        stage: ShaderStage,
        param_types: &[Type],
        result_ty: &Option<Type>,
    ) {
        let decl = self.function_ast[id];
        let mut i: usize = 0;
        while i < decl.params.len() && i < param_types.len() {
            let param = &decl.params[i];
            let ty = &param_types[i];
            if !ty.is_error() && !entry_io_type_allowed(ty) {
                self.err(
                    SemanticErrorKind::InvalidEntryPointParameter,
                    param.ty.span,
                    "entry point parameter type is not a valid shader stage input type",
                );
                i += 1;
                continue;
            }
            if stage == ShaderStage::Compute {
                if find_attribute(&param.attributes, "location").is_some() {
                    self.err(
                        SemanticErrorKind::InvalidEntryPointParameter,
                        param.name_span,
                        "compute entry point parameters cannot have @location attributes",
                    );
                } else if find_attribute(&param.attributes, "builtin").is_some() {
                    // ok
                } else {
                    match ty {
                        Type::Struct(sid) => {
                            let sid = *sid;
                            self.ensure_struct_ready(sid);
                            if sid < self.struct_ast.len() {
                                let sdecl = self.struct_ast[sid];
                                let mut j: usize = 0;
                                while j < sdecl.members.len() {
                                    if attr_builtin_name(&sdecl.members[j].attributes).is_none() {
                                        let mut message = String::new();
                                        message.push_str("compute entry point structure member ");
                                        message.push_str(quoted(sdecl.members[j].name.as_str()).as_str());
                                        message.push_str(" must be a @builtin input");
                                        self.err_owned(
                                            SemanticErrorKind::InvalidEntryPointParameter,
                                            sdecl.members[j].name_span,
                                            message,
                                        );
                                    }
                                    j += 1;
                                }
                            }
                        }
                        Type::Error => {}
                        _ => {
                            self.err(
                                SemanticErrorKind::InvalidEntryPointParameter,
                                param.name_span,
                                "compute entry point parameters must be @builtin inputs",
                            );
                        }
                    }
                }
            } else {
                if has_io_attribute(&param.attributes) {
                    // ok
                } else {
                    match ty {
                        Type::Struct(sid) => {
                            let sid = *sid;
                            self.ensure_struct_ready(sid);
                            if sid < self.struct_ast.len() {
                                let sdecl = self.struct_ast[sid];
                                let mut j: usize = 0;
                                while j < sdecl.members.len() {
                                    if !has_io_attribute(&sdecl.members[j].attributes) {
                                        let mut message = String::new();
                                        message.push_str("entry point input structure member ");
                                        message.push_str(quoted(sdecl.members[j].name.as_str()).as_str());
                                        message.push_str(" must have a @location or @builtin attribute");
                                        self.err_owned(
                                            SemanticErrorKind::InvalidEntryPointParameter,
                                            sdecl.members[j].name_span,
                                            message,
                                        );
                                    }
                                    j += 1;
                                }
                            }
                        }
                        Type::Error => {}
                        _ => {
                            self.err(
                                SemanticErrorKind::InvalidEntryPointParameter,
                                param.name_span,
                                "entry point parameter must have a @location or @builtin attribute",
                            );
                        }
                    }
                }
            }
            i += 1;
        }
        match stage {
            ShaderStage::Compute => {
                if let Some(result) = &decl.result {
                    self.err(
                        SemanticErrorKind::InvalidEntryPointResult,
                        result.span,
                        "compute entry points must not have a return type",
                    );
                }
            }
            ShaderStage::Vertex => match (result_ty, &decl.result) {
                (_, None) => {
                    self.err(
                        SemanticErrorKind::MissingVertexPosition,
                        decl.name_span,
                        "a vertex entry point must return the @builtin(position) output",
                    );
                }
                (Some(ty), Some(result)) => {
                    if ty.is_error() {
                        return;
                    }
                    if attr_builtin_name(&result.attributes).as_deref() == Some("position") {
                        if *ty != (Type::Vector { size: 4, element: ScalarType::F32 }) {
                            self.err(
                                SemanticErrorKind::InvalidEntryPointResult,
                                result.ty.span,
                                "the @builtin(position) output must have type vec4<f32>",
                            );
                        }
                    } else if let Type::Struct(sid) = ty {
                        let sid = *sid;
                        self.ensure_struct_ready(sid);
                        let mut found: Option<(Span, Type)> = None;
                        if sid < self.struct_ast.len() && sid < self.structs.len() {
                            let sdecl = self.struct_ast[sid];
                            let mut j: usize = 0;
                            while j < sdecl.members.len() {
                                if attr_builtin_name(&sdecl.members[j].attributes).as_deref()
                                    == Some("position")
                                {
                                    if j < self.structs[sid].members.len() {
                                        found = Some((
                                            sdecl.members[j].name_span,
                                            self.structs[sid].members[j].ty.clone(),
                                        ));
                                    }
                                    break;
                                }
                                j += 1;
                            }
                        }
                        match found {
                            Some((span, member_ty)) => {
                                if member_ty
                                    != (Type::Vector {
                                        size: 4,
                                        element: ScalarType::F32,
                                    })
                                {
                                    self.err(
                                        SemanticErrorKind::InvalidEntryPointResult,
                                        span,
                                        "the @builtin(position) output must have type vec4<f32>",
                                    );
                                }
                            }
                            None => {
                                self.err(
                                    SemanticErrorKind::MissingVertexPosition,
                                    decl.name_span,
                                    "a vertex entry point must return the @builtin(position) output",
                                );
                            }
                        }
                    } else {
                        self.err(
                            SemanticErrorKind::MissingVertexPosition,
                            decl.name_span,
                            "a vertex entry point must return the @builtin(position) output",
                        );
                    }
                }
                (None, Some(_)) => {
                    self.err(
                        SemanticErrorKind::MissingVertexPosition,
                        decl.name_span,
                        "a vertex entry point must return the @builtin(position) output",
                    );
                }
            },
            ShaderStage::Fragment => {
                if let Some(result) = &decl.result {
                    let ty = match result_ty {
                        Some(t) => t,
                        None => return,
                    };
                    if ty.is_error() {
                        return;
                    }
                    let is_struct = match ty {
                        Type::Struct(_) => true,
                        _ => false,
                    };
                    let is_vec4 = *ty == (Type::Vector { size: 4, element: ScalarType::F32 });
                    if find_attribute(&result.attributes, "location").is_some() {
                        let location_ok = match ty {
                            Type::Vector { size, element } => {
                                *size == 4 && element.is_numeric() && element.is_concrete()
                            }
                            _ => false,
                        };
                        if !location_ok {
                            self.err(
                                SemanticErrorKind::InvalidEntryPointResult,
                                result.ty.span,
                                "a @location fragment output must be a four-component vector",
                            );
                        }
                    } else if result.attributes.len() == 0 && !is_struct && !is_vec4 {
                        self.err(
                            SemanticErrorKind::InvalidEntryPointResult,
                            result.ty.span,
                            "a fragment entry point must return vec4<f32>, an attributed type, or a structure of outputs",
                        );
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Function bodies
    // ------------------------------------------------------------------

    fn check_all_function_bodies(&mut self) {
        let count = self.function_ast.len();
        let mut i: usize = 0;
        while i < count {
            self.check_function_body(i);
            i += 1;
        }
    }

    fn check_function_body(&mut self, id: usize) {
        if id >= self.function_ast.len() {
            return;
        }
        let decl = self.function_ast[id];
        let info = self.functions[id].clone();
        self.current_function = Some(id);
        self.current_return = info.result.clone();
        self.scopes.clear();
        self.loop_stack.clear();
        self.break_stack.clear();
        self.continuing_depth = 0;
        self.push_scope();
        let mut i: usize = 0;
        while i < info.params.len() {
            let p = info.params[i].clone();
            self.add_local(p.name.as_str(), p.span, p.ty, LocalKind::Param);
            i += 1;
        }
        i = 0;
        while i < decl.body.statements.len() {
            let stmt = &decl.body.statements[i];
            self.check_statement(stmt);
            i += 1;
        }
        self.pop_scope();
        if let Some(result) = &info.result {
            if !result.is_error() && !block_always_returns(&decl.body) {
                self.err(
                    SemanticErrorKind::MissingReturn,
                    decl.body.span,
                    "not all control paths of this function return a value",
                );
            }
        }
        self.current_function = None;
        self.current_return = None;
        self.scopes.clear();
        self.loop_stack.clear();
        self.break_stack.clear();
        self.continuing_depth = 0;
    }

    fn check_block(&mut self, block: &Block) {
        self.push_scope();
        let mut i: usize = 0;
        while i < block.statements.len() {
            let stmt = &block.statements[i];
            self.check_statement(stmt);
            i += 1;
        }
        self.pop_scope();
    }

    fn check_statement(&mut self, stmt: &Statement) {
        match &stmt.kind {
            StatementKind::Empty => {}
            StatementKind::Block(block) => self.check_block(block),
            StatementKind::Var(decl) => self.check_local_var(decl),
            StatementKind::Let(decl) => self.check_local_let(decl),
            StatementKind::Const(decl) => self.check_local_const(decl),
            StatementKind::Return(expr) => self.check_return(expr.as_ref(), stmt.span),
            StatementKind::If {
                condition,
                then_block,
                else_block,
            } => {
                let ty = self.check_expr(condition).ty;
                self.require_bool(&ty, condition.span, "if condition");
                self.check_block(then_block);
                if let Some(block) = else_block {
                    self.check_block(block);
                }
            }
            StatementKind::For {
                init,
                condition,
                update,
                body,
            } => self.check_for(init.as_deref(), condition.as_ref(), update.as_deref(), body),
            StatementKind::While { condition, body } => {
                let ty = self.check_expr(condition).ty;
                self.require_bool(&ty, condition.span, "while condition");
                self.loop_stack.push(LoopFrame {
                    in_continuing: false,
                });
                self.break_stack.push(BreakTarget::Loop);
                self.check_block(body);
                self.break_stack.pop();
                self.loop_stack.pop();
            }
            StatementKind::Loop { body, continuing } => self.check_loop(body, continuing.as_ref()),
            StatementKind::Switch { selector, cases } => {
                self.check_switch(selector, cases, stmt.span);
            }
            StatementKind::Break => {
                let mut target: Option<BreakTarget> = None;
                if self.break_stack.len() > 0 {
                    let index = self.break_stack.len() - 1;
                    target = Some(self.break_stack[index]);
                }
                match target {
                    None => {
                        self.err(
                            SemanticErrorKind::BreakOutsideLoop,
                            stmt.span,
                            "break statement must be inside a loop or switch",
                        );
                    }
                    Some(BreakTarget::Switch) => {}
                    Some(BreakTarget::Loop) => {
                        let len = self.loop_stack.len();
                        if len > 0 && self.loop_stack[len - 1].in_continuing {
                            self.err(
                                SemanticErrorKind::InvalidBreak,
                                stmt.span,
                                "break must not be used inside a continuing block (use break if)",
                            );
                        }
                    }
                }
            }
            StatementKind::Continue => {
                if self.loop_stack.len() == 0 {
                    self.err(
                        SemanticErrorKind::ContinueOutsideLoop,
                        stmt.span,
                        "continue statement must be inside a loop",
                    );
                } else {
                    let len = self.loop_stack.len();
                    if self.loop_stack[len - 1].in_continuing {
                        self.err(
                            SemanticErrorKind::InvalidContinue,
                            stmt.span,
                            "continue must not target the enclosing loop from inside its continuing block",
                        );
                    }
                }
            }
            StatementKind::Discard => {
                if let Some(function) = self.current_function {
                    self.discard_sites.push(DiscardSite {
                        function,
                        span: stmt.span,
                    });
                }
            }
            StatementKind::ConstAssert(expr) => self.check_const_assert(expr, stmt.span),
            StatementKind::Phony(expr) => self.check_phony(expr, stmt.span),
            StatementKind::Assign { target, op, value } => {
                self.check_assign(target, *op, value, stmt.span)
            }
            StatementKind::Increment(expr) | StatementKind::Decrement(expr) => {
                self.check_increment(expr, stmt.span)
            }
            StatementKind::Expr(expr) => self.check_expr_statement(expr, stmt.span),
        }
    }

    fn require_bool(&mut self, ty: &Type, span: Span, what: &str) {
        if ty.is_error() {
            return;
        }
        if *ty != Type::Scalar(ScalarType::Bool) {
            let mut message = String::new();
            message.push_str(what);
            message.push_str(" must have type bool");
            self.err_owned(SemanticErrorKind::NonBoolCondition, span, message);
        }
    }

    fn check_for(
        &mut self,
        init: Option<&Statement>,
        condition: Option<&Expr>,
        update: Option<&Statement>,
        body: &Block,
    ) {
        self.push_scope();
        self.loop_stack.push(LoopFrame {
            in_continuing: false,
        });
        self.break_stack.push(BreakTarget::Loop);
        if let Some(init_stmt) = init {
            self.check_statement(init_stmt);
        }
        if let Some(cond) = condition {
            let ty = self.check_expr(cond).ty;
            self.require_bool(&ty, cond.span, "for loop condition");
        }
        self.check_block(body);
        if let Some(update_stmt) = update {
            let len = self.loop_stack.len();
            self.loop_stack[len - 1].in_continuing = true;
            self.continuing_depth += 1;
            self.check_statement(update_stmt);
            self.continuing_depth -= 1;
            self.loop_stack[len - 1].in_continuing = false;
        }
        self.break_stack.pop();
        self.loop_stack.pop();
        self.pop_scope();
    }

    fn check_loop(&mut self, body: &Block, continuing: Option<&crate::wgsl_parser::Continuing>) {
        self.push_scope();
        self.loop_stack.push(LoopFrame {
            in_continuing: false,
        });
        self.break_stack.push(BreakTarget::Loop);
        let mut i: usize = 0;
        while i < body.statements.len() {
            let stmt = &body.statements[i];
            self.check_statement(stmt);
            i += 1;
        }
        if let Some(cont) = continuing {
            self.push_scope();
            let len = self.loop_stack.len();
            self.loop_stack[len - 1].in_continuing = true;
            self.continuing_depth += 1;
            let mut j: usize = 0;
            while j < cont.block.statements.len() {
                let stmt = &cont.block.statements[j];
                self.check_statement(stmt);
                j += 1;
            }
            if let Some(cond) = &cont.break_if {
                let ty = self.check_expr(cond).ty;
                self.require_bool(&ty, cond.span, "break if condition");
            }
            self.continuing_depth -= 1;
            self.loop_stack[len - 1].in_continuing = false;
            self.pop_scope();
        }
        self.break_stack.pop();
        self.loop_stack.pop();
        self.pop_scope();
    }

    fn report_switch_case_type(&mut self, span: Span, found: &Type, expected: ScalarType) {
        let mut message = String::new();
        if *found == Type::Error {
            return;
        }
        let is_integer_scalar = match found {
            Type::Scalar(s) => s.is_integer(),
            _ => false,
        };
        if !is_integer_scalar {
            message.push_str("switch case selector must be an integer scalar, found ");
            message.push_str(self.type_name(found).as_str());
            self.err_owned(SemanticErrorKind::InvalidSwitchCase, span, message);
        } else {
            message.push_str("switch case selector type ");
            message.push_str(self.type_name(found).as_str());
            message.push_str(" does not match switch selector type ");
            message.push_str(expected.name());
            self.err_owned(SemanticErrorKind::InvalidSwitchCase, span, message);
        }
    }

    fn report_switch_case_eval_error(&mut self, err: ConstEvalError) {
        match err.kind {
            ConstEvalErrorKind::DivisionByZero
            | ConstEvalErrorKind::Overflow
            | ConstEvalErrorKind::OutOfRange
            | ConstEvalErrorKind::InvalidOperation => {
                self.err_owned(
                    SemanticErrorKind::InvalidConstantExpression,
                    err.span,
                    err.message,
                );
            }
            ConstEvalErrorKind::OverrideWithoutDefault
            | ConstEvalErrorKind::Unsupported => {
                let mut message = String::new();
                message.push_str("switch case selector: ");
                message.push_str(err.message.as_str());
                self.err_owned(SemanticErrorKind::InvalidSwitchCase, err.span, message);
            }
            // Unknown identifiers, non-const references and type errors were
            // already reported by `check_expr` in const context.
            _ => {}
        }
    }

    fn record_switch_case_value(&mut self, seen: &mut Vec<i64>, value: i64, span: Span) {
        let mut duplicate = false;
        let mut i: usize = 0;
        while i < seen.len() {
            if seen[i] == value {
                duplicate = true;
                break;
            }
            i += 1;
        }
        if duplicate {
            let mut message = String::new();
            message.push_str("duplicate switch case selector value ");
            append_i64(&mut message, value);
            self.err_owned(SemanticErrorKind::DuplicateSwitchCase, span, message);
        } else {
            seen.push(value);
        }
    }

    fn check_switch(&mut self, selector: &Expr, cases: &[SwitchCase], stmt_span: Span) {
        let selector_ty = self.check_expr(selector).ty;
        let selector_is_abstract = match &selector_ty {
            Type::Scalar(ScalarType::AbstractInt) => true,
            _ => false,
        };
        // The concrete integer scalar type shared by the selector and all
        // case selectors. `None` means no concrete type has been seen yet;
        // if every selector is abstract, WGSL concretizes the switch to i32.
        let mut concrete: Option<ScalarType> = None;
        match &selector_ty {
            Type::Scalar(ScalarType::I32) => {
                concrete = Some(ScalarType::I32);
            }
            Type::Scalar(ScalarType::U32) => {
                concrete = Some(ScalarType::U32);
            }
            Type::Scalar(ScalarType::AbstractInt) => {}
            Type::Error => {
                // A diagnostic was already produced for the selector.
            }
            _ => {
                let mut message = String::new();
                message.push_str("switch selector must be an integer scalar (i32 or u32), found ");
                message.push_str(self.type_name(&selector_ty).as_str());
                self.err_owned(
                    SemanticErrorKind::InvalidSwitchSelector,
                    selector.span,
                    message,
                );
            }
        }

        // Pass 1: type-check every case selector in const context, record its
        // type, settle the common concrete integer scalar type and count
        // default selectors.
        let mut selector_types: Vec<(Span, Type)> = Vec::new();
        let mut default_seen = false;
        let mut i: usize = 0;
        while i < cases.len() {
            let case = &cases[i];
            if case.selectors.len() == 0 {
                self.err(
                    SemanticErrorKind::InvalidSwitchCase,
                    case.span,
                    "a switch clause must have at least one `case` or `default` selector",
                );
            }
            let mut j: usize = 0;
            while j < case.selectors.len() {
                match &case.selectors[j] {
                    SwitchSelector::Default(span) => {
                        if default_seen {
                            self.err(
                                SemanticErrorKind::DuplicateSwitchDefault,
                                *span,
                                "a switch may have only one `default` selector",
                            );
                        } else {
                            default_seen = true;
                        }
                    }
                    SwitchSelector::Expr(expr) => {
                        self.const_context_depth += 1;
                        let ty = self.check_expr(expr).ty;
                        self.const_context_depth -= 1;
                        match &ty {
                            Type::Scalar(ScalarType::I32) => match concrete {
                                Some(existing) => {
                                    if existing != ScalarType::I32 {
                                        self.report_switch_case_type(
                                            expr.span,
                                            &ty,
                                            existing,
                                        );
                                    }
                                }
                                None => {
                                    concrete = Some(ScalarType::I32);
                                }
                            },
                            Type::Scalar(ScalarType::U32) => match concrete {
                                Some(existing) => {
                                    if existing != ScalarType::U32 {
                                        self.report_switch_case_type(
                                            expr.span,
                                            &ty,
                                            existing,
                                        );
                                    }
                                }
                                None => {
                                    concrete = Some(ScalarType::U32);
                                }
                            },
                            Type::Scalar(ScalarType::AbstractInt) => {}
                            Type::Error => {}
                            _ => {
                                self.report_switch_case_type(
                                    expr.span,
                                    &ty,
                                    ScalarType::I32,
                                );
                            }
                        }
                        selector_types.push((expr.span, ty));
                    }
                }
                j += 1;
            }
            i += 1;
        }
        let target = match concrete {
            Some(scalar) => scalar,
            None => ScalarType::I32,
        };

        // Pass 2: evaluate every compatible case selector as a constant,
        // coerce it to the common concrete type and check for duplicate
        // values across the whole switch.
        let target_ty = Type::Scalar(target);
        // An abstract selector is a const-expression; concretizing it to the
        // switch's common concrete type must be representable (for example
        // `switch -1 { case 1u: {} default: {} }` is out of range for u32).
        if selector_is_abstract {
            match self.eval_const_expr(selector) {
                Ok(raw) => match self.coerce_const_value(raw, &target_ty, selector.span) {
                    Ok(_) => {}
                    Err(err) => {
                        if err.kind == ConstEvalErrorKind::OutOfRange {
                            let mut message = String::new();
                            message.push_str(
                                "switch selector value is not representable in type ",
                            );
                            message.push_str(target.name());
                            self.err_owned(
                                SemanticErrorKind::LiteralOutOfRange,
                                selector.span,
                                message,
                            );
                        } else {
                            self.report_switch_case_eval_error(err);
                        }
                    }
                },
                Err(err) => self.report_switch_case_eval_error(err),
            }
        }
        let mut seen_values: Vec<i64> = Vec::new();
        let mut type_index: usize = 0;
        i = 0;
        while i < cases.len() {
            let case = &cases[i];
            let mut j: usize = 0;
            while j < case.selectors.len() {
                match &case.selectors[j] {
                    SwitchSelector::Default(_) => {}
                    SwitchSelector::Expr(expr) => {
                        let ty = selector_types[type_index].1.clone();
                        type_index += 1;
                        let compatible = match &ty {
                            Type::Scalar(ScalarType::AbstractInt) => true,
                            Type::Scalar(ScalarType::I32) => target == ScalarType::I32,
                            Type::Scalar(ScalarType::U32) => target == ScalarType::U32,
                            _ => false,
                        };
                        if !compatible {
                            j += 1;
                            continue;
                        }
                        match self.eval_const_expr(expr) {
                            Ok(raw) => match self.coerce_const_value(raw, &target_ty, expr.span) {
                                Ok(ConstValue::I32(value)) => {
                                    self.record_switch_case_value(
                                        &mut seen_values,
                                        value as i64,
                                        expr.span,
                                    );
                                }
                                Ok(ConstValue::U32(value)) => {
                                    self.record_switch_case_value(
                                        &mut seen_values,
                                        value as i64,
                                        expr.span,
                                    );
                                }
                                Ok(_) => {
                                    self.err(
                                        SemanticErrorKind::InvalidSwitchCase,
                                        expr.span,
                                        "switch case selector must evaluate to an integer scalar",
                                    );
                                }
                                Err(err) => {
                                    if err.kind == ConstEvalErrorKind::OutOfRange {
                                        let mut message = String::new();
                                        message.push_str("switch case selector value is not representable in type ");
                                        message.push_str(target.name());
                                        self.err_owned(
                                            SemanticErrorKind::LiteralOutOfRange,
                                            expr.span,
                                            message,
                                        );
                                    } else {
                                        self.report_switch_case_eval_error(err);
                                    }
                                }
                            },
                            Err(err) => {
                                self.report_switch_case_eval_error(err);
                            }
                        }
                    }
                }
                j += 1;
            }
            i += 1;
        }

        if !default_seen {
            self.err(
                SemanticErrorKind::MissingSwitchDefault,
                stmt_span,
                "switch statement must have exactly one `default` clause",
            );
        }

        // Clause bodies are separate compound-statement scopes. Inside a
        // switch clause `break` targets the switch (also when the switch is
        // nested in a loop's continuing block); `continue` still targets the
        // nearest enclosing loop, if any.
        self.break_stack.push(BreakTarget::Switch);
        i = 0;
        while i < cases.len() {
            self.check_block(&cases[i].body);
            i += 1;
        }
        self.break_stack.pop();
    }

    fn check_local_var(&mut self, decl: &VarDecl) {
        let mut explicit_ty: Option<Type> = None;
        let mut explicit_span: Span = decl.name_span;
        if let Some(ast_ty) = &decl.ty {
            explicit_span = ast_ty.span;
            let ty = self.resolve_type(ast_ty);
            self.ensure_structs_in_type(&ty);
            explicit_ty = Some(ty);
        }
        if let Some(name) = &decl.address_space {
            let sp = decl.address_space_span.unwrap_or(decl.name_span);
            match AddressSpace::from_name(name.as_str()) {
                Some(AddressSpace::Function) => {}
                Some(_) => {
                    self.err(
                        SemanticErrorKind::InvalidAddressSpace,
                        sp,
                        "only the function address space is allowed for function-scope variables",
                    );
                }
                None => {
                    let mut message = String::new();
                    message.push_str("unknown address space ");
                    message.push_str(quoted(name.as_str()).as_str());
                    self.err_owned(SemanticErrorKind::InvalidAddressSpace, sp, message);
                }
            }
        }
        if decl.access_mode.is_some() {
            self.err(
                SemanticErrorKind::InvalidAccessMode,
                decl.access_mode_span.unwrap_or(decl.name_span),
                "an access mode may not be specified on a function-scope variable",
            );
        }
        let mut init_ty: Option<Type> = None;
        if let Some(init) = &decl.init {
            init_ty = Some(self.check_expr(init).ty);
        }
        let final_ty: Type;
        match &explicit_ty {
            Some(ty) => {
                if !ty.is_error()
                    && !(ty.is_concrete() && type_is_constructible(ty, &self.structs))
                {
                    self.err(
                        SemanticErrorKind::NotConstructible,
                        explicit_span,
                        "function-scope variable type must be concrete and constructible",
                    );
                }
                if let (Some(it), Some(init)) = (&init_ty, &decl.init) {
                    if !it.is_error() && !ty.is_error() {
                        self.check_assignable_expr(
                            init,
                            it,
                            ty,
                            "variable initializer",
                            SemanticErrorKind::TypeMismatch,
                        );
                    }
                }
                final_ty = ty.clone();
            }
            None => match (&init_ty, &decl.init) {
                (Some(it), Some(init)) => {
                    if it.is_error() {
                        final_ty = Type::Error;
                    } else {
                        let inferred = self.concretize_type(it);
                        if !(inferred.is_concrete()
                            && type_is_constructible(&inferred, &self.structs))
                        {
                            self.err(
                                SemanticErrorKind::NotConstructible,
                                init.span,
                                "variable initializer must have a concrete constructible type",
                            );
                            final_ty = Type::Error;
                        } else {
                            self.check_assignable_expr(
                                init,
                                it,
                                &inferred,
                                "variable initializer",
                                SemanticErrorKind::TypeMismatch,
                            );
                            final_ty = inferred;
                        }
                    }
                }
                _ => {
                    self.err(
                        SemanticErrorKind::MissingInitializer,
                        decl.name_span,
                        "variable declaration must have a type or an initializer",
                    );
                    final_ty = Type::Error;
                }
            },
        }
        self.add_local(
            decl.name.as_str(),
            decl.name_span,
            final_ty,
            LocalKind::Var {
                place: Place {
                    address_space: AddressSpace::Function,
                    access: AccessMode::ReadWrite,
                },
            },
        );
    }

    fn check_local_let(&mut self, decl: &crate::wgsl_parser::LetDecl) {
        let mut explicit_ty: Option<Type> = None;
        let mut explicit_span: Span = decl.name_span;
        if let Some(ast_ty) = &decl.ty {
            explicit_span = ast_ty.span;
            let ty = self.resolve_type(ast_ty);
            self.ensure_structs_in_type(&ty);
            explicit_ty = Some(ty);
        }
        let init_ty = self.check_expr(&decl.init).ty;
        let final_ty: Type;
        match &explicit_ty {
            Some(ty) => {
                self.validate_let_type(ty, explicit_span);
                if !init_ty.is_error() && !ty.is_error() {
                    self.check_assignable_expr(
                        &decl.init,
                        &init_ty,
                        ty,
                        "let initializer",
                        SemanticErrorKind::TypeMismatch,
                    );
                }
                final_ty = ty.clone();
            }
            None => {
                if init_ty.is_error() {
                    final_ty = Type::Error;
                } else {
                    let inferred = self.concretize_type(&init_ty);
                    if inferred == Type::Void {
                        self.err(
                            SemanticErrorKind::NotConstructible,
                            decl.init.span,
                            "let initializer must produce a value",
                        );
                        final_ty = Type::Error;
                    } else {
                        self.validate_let_type(&inferred, decl.init.span);
                        self.check_assignable_expr(
                            &decl.init,
                            &init_ty,
                            &inferred,
                            "let initializer",
                            SemanticErrorKind::TypeMismatch,
                        );
                        final_ty = inferred;
                    }
                }
            }
        }
        self.add_local(decl.name.as_str(), decl.name_span, final_ty, LocalKind::Let);
    }

    fn validate_let_type(&mut self, ty: &Type, span: Span) {
        if ty.is_error() {
            return;
        }
        let is_pointer = match ty {
            Type::Pointer { .. } => true,
            _ => false,
        };
        if !is_pointer && !(ty.is_concrete() && type_is_constructible(ty, &self.structs)) {
            self.err(
                SemanticErrorKind::NotConstructible,
                span,
                "let declaration type must be a concrete constructible type or a pointer type",
            );
        }
    }

    fn check_local_const(&mut self, decl: &ConstDecl) {
        let mut explicit_ty: Option<Type> = None;
        let mut explicit_span: Span = decl.name_span;
        if let Some(ast_ty) = &decl.ty {
            explicit_span = ast_ty.span;
            let ty = self.resolve_type(ast_ty);
            self.ensure_structs_in_type(&ty);
            explicit_ty = Some(ty);
        }
        self.const_context_depth += 1;
        let init_ty = self.check_expr(&decl.init).ty;
        self.const_context_depth -= 1;
        let final_ty: Type;
        match &explicit_ty {
            Some(ty) => {
                if !ty.is_error() && !type_is_constructible(ty, &self.structs) {
                    self.err(
                        SemanticErrorKind::NotConstructible,
                        explicit_span,
                        "const declaration type must be constructible",
                    );
                }
                if !init_ty.is_error() && !ty.is_error() {
                    self.check_assignable_expr(
                        &decl.init,
                        &init_ty,
                        ty,
                        "const initializer",
                        SemanticErrorKind::TypeMismatch,
                    );
                }
                final_ty = ty.clone();
            }
            None => {
                if init_ty.is_error() {
                    final_ty = Type::Error;
                } else if init_ty == Type::Void || !type_is_constructible(&init_ty, &self.structs) {
                    self.err(
                        SemanticErrorKind::NotConstructible,
                        decl.init.span,
                        "const initializer must have a constructible type",
                    );
                    final_ty = Type::Error;
                } else {
                    final_ty = init_ty.clone();
                }
            }
        }
        let mut value: Option<ConstValue> = None;
        if !final_ty.is_error() && !final_ty.is_void() {
            match self.eval_const_expr(&decl.init) {
                Ok(raw) => match self.coerce_const_value(raw, &final_ty, decl.init.span) {
                    Ok(coerced) => value = Some(coerced),
                    Err(_) => {}
                },
                Err(err) => self.handle_const_init_eval_error(err),
            }
        }
        self.add_local(
            decl.name.as_str(),
            decl.name_span,
            final_ty,
            LocalKind::Const { value },
        );
    }

    fn check_return(&mut self, expr: Option<&Expr>, stmt_span: Span) {
        if self.continuing_depth > 0 {
            self.err(
                SemanticErrorKind::ReturnInContinuing,
                stmt_span,
                "a return statement must not appear inside a continuing block",
            );
        }
        let result = self.current_return.clone();
        match (expr, result) {
            (None, None) => {}
            (None, Some(ret)) => {
                if !ret.is_error() {
                    self.err(
                        SemanticErrorKind::MissingReturnValue,
                        stmt_span,
                        "return statement must supply a value because the function has a return type",
                    );
                }
            }
            (Some(expr), None) => {
                let ty = self.check_expr(expr).ty;
                if !ty.is_error() {
                    self.err(
                        SemanticErrorKind::UnexpectedReturnValue,
                        expr.span,
                        "return statement must not supply a value in a function without a return type",
                    );
                }
            }
            (Some(expr), Some(ret)) => {
                let ty = self.check_expr(expr).ty;
                if !ty.is_error() && !ret.is_error() {
                    self.check_assignable_expr(
                        expr,
                        &ty,
                        &ret,
                        "return value",
                        SemanticErrorKind::ReturnTypeMismatch,
                    );
                }
            }
        }
    }

    fn check_assign(&mut self, target: &Expr, op: Option<BinaryOp>, value: &Expr, stmt_span: Span) {
        let target_info = self.check_expr(target);
        let value_ty = self.check_expr(value).ty;
        let target_ty = target_info.ty.clone();
        let mut target_ok = true;
        match target_info.place {
            None => {
                self.err(
                    SemanticErrorKind::InvalidAssignmentTarget,
                    target.span,
                    "the left-hand side of an assignment must be a writable reference",
                );
                target_ok = false;
            }
            Some(place) => {
                if !place.is_writable() {
                    let mut message = String::new();
                    message.push_str("cannot write to a reference in the ");
                    message.push_str(place.address_space.name());
                    message.push_str(" address space with ");
                    message.push_str(place.access.name());
                    message.push_str(" access");
                    self.err_owned(SemanticErrorKind::ImmutableAssignment, target.span, message);
                    target_ok = false;
                } else if !target_ty.is_error()
                    && !(target_ty.is_concrete()
                        && type_is_constructible(&target_ty, &self.structs))
                {
                    self.err(
                        SemanticErrorKind::InvalidAssignmentTarget,
                        target.span,
                        "the left-hand side of an assignment must have a concrete constructible type",
                    );
                    target_ok = false;
                }
            }
        }
        if target_ty.is_error() || value_ty.is_error() {
            return;
        }
        match op {
            None => {
                if target_ok {
                    self.check_assignable_expr(
                        value,
                        &value_ty,
                        &target_ty,
                        "assignment",
                        SemanticErrorKind::TypeMismatch,
                    );
                }
            }
            Some(binop) => match binary_type(binop, &target_ty, &value_ty) {
                Some(result) => {
                    if target_ok {
                        self.check_assignable_expr(
                            value,
                            &result,
                            &target_ty,
                            "compound assignment result",
                            SemanticErrorKind::TypeMismatch,
                        );
                    }
                }
                None => {
                    let target_name = self.type_name(&target_ty);
                    let value_name = self.type_name(&value_ty);
                    let mut message = String::new();
                    message.push_str("operator `");
                    message.push_str(binop.as_str());
                    message.push_str("` is not defined for ");
                    message.push_str(target_name.as_str());
                    message.push_str(" and ");
                    message.push_str(value_name.as_str());
                    self.err_owned(SemanticErrorKind::InvalidOperand, stmt_span, message);
                }
            },
        }
    }

    fn check_increment(&mut self, target: &Expr, stmt_span: Span) {
        let info = self.check_expr(target);
        let ty = info.ty.clone();
        let mut target_ok = true;
        match info.place {
            None => {
                self.err(
                    SemanticErrorKind::InvalidIncrementTarget,
                    target.span,
                    "increment/decrement target must be a writable reference",
                );
                target_ok = false;
            }
            Some(place) => {
                if !place.is_writable() {
                    self.err(
                        SemanticErrorKind::ImmutableAssignment,
                        target.span,
                        "increment/decrement target is not writable",
                    );
                    target_ok = false;
                }
            }
        }
        if !target_ok || ty.is_error() {
            return;
        }
        let ok = match &ty {
            Type::Scalar(s) => s.is_integer() && s.is_concrete(),
            _ => false,
        };
        if !ok {
            let mut message = String::new();
            message.push_str("increment/decrement requires a concrete integer scalar target, found ");
            message.push_str(self.type_name(&ty).as_str());
            self.err_owned(
                SemanticErrorKind::InvalidIncrementTarget,
                stmt_span,
                message,
            );
        }
    }

    fn check_phony(&mut self, expr: &Expr, span: Span) {
        let ty = self.check_expr(expr).ty;
        if ty.is_error() {
            return;
        }
        let allowed = match &ty {
            Type::Pointer { .. } | Type::Texture(_) | Type::Sampler(_) => true,
            _ => type_is_constructible(&ty, &self.structs),
        };
        if !allowed {
            let name = self.type_name(&ty);
            let mut message = String::new();
            message.push_str("phony assignment requires a constructible value, a pointer, a texture or a sampler, found ");
            message.push_str(name.as_str());
            self.err_owned(SemanticErrorKind::InvalidPhonyAssignment, span, message);
        }
    }

    fn check_expr_statement(&mut self, expr: &Expr, span: Span) {
        match &expr.kind {
            ExprKind::Call { .. } => {
                let result = self.check_expr(expr);
                self.check_must_use(expr, &result.ty);
            }
            _ => {
                let _ = self.check_expr(expr);
                self.err(
                    SemanticErrorKind::InvalidExpressionStatement,
                    expr.span,
                    "expression statements must be function calls",
                );
                let _ = span;
            }
        }
    }

    /// Enforce `@must_use` for a call statement.
    ///
    /// A call statement is the entire expression of an expression statement
    /// (including `for` initializers/update clauses, which are checked
    /// through the same statement path). The value of a `@must_use` call
    /// must be used instead: `let x = f();`, `_ = f();`, `return f();` or
    /// passing the result as an argument are all fine.
    ///
    /// This covers user-defined functions carrying `@must_use`, WGSL value
    /// constructors (scalar/vector/matrix/array generators, structure
    /// constructors and type-alias constructors) and the value-returning
    /// builtin functions that WGSL declares `@must_use` ([`builtin_is_must_use`]).
    /// Side-effecting or void builtins (atomics, barriers, `textureStore`)
    /// are not must-use. A call whose callee does not resolve to the
    /// must-use declaration (for example a local variable shadowing a
    /// builtin) is not reported here; the resolution error is reported by
    /// [`Checker::check_named_call`] instead. Calls whose type checking
    /// failed are skipped so that the primary diagnostic is not obscured.
    fn check_must_use(&mut self, expr: &Expr, result_ty: &Type) {
        let name: String;
        match &expr.kind {
            ExprKind::Call { callee, .. } => match &callee.kind {
                ExprKind::Ident { name: callee_name, .. } => name = callee_name.clone(),
                _ => return,
            },
            _ => return,
        }
        if self.find_local(name.as_str()).is_some() {
            return;
        }
        let mut must_use = false;
        let mut label: &str = "function";
        match self.find_symbol(name.as_str()) {
            Some(Symbol::Function(id)) => {
                must_use = id < self.functions.len() && self.functions[id].must_use;
                label = "function";
            }
            Some(Symbol::Struct(_)) => {
                // Structure value constructors are @must_use builtins.
                must_use = !result_ty.is_error() && !result_ty.is_void();
                label = "constructor";
            }
            Some(Symbol::Alias(_)) => {
                // A type-alias constructor behaves like the constructor of
                // the aliased type; only a successfully typed, non-void
                // call is a must-use constructor call.
                must_use = !result_ty.is_error() && !result_ty.is_void();
                label = "constructor";
            }
            Some(Symbol::Global(_)) | Some(Symbol::Const(_)) | Some(Symbol::Override(_)) => {
                must_use = false;
            }
            None => {
                let typed_value = !result_ty.is_error() && !result_ty.is_void();
                if builtin_is_must_use(name.as_str()) {
                    must_use = typed_value;
                    label = "builtin";
                } else if constructor_name_is_must_use(name.as_str()) {
                    must_use = typed_value;
                    label = "constructor";
                }
            }
        }
        if must_use {
            let mut message = String::new();
            message.push_str("the result of @must_use ");
            message.push_str(label);
            message.push(' ');
            message.push_str(quoted(name.as_str()).as_str());
            message.push_str(" must be used");
            self.err_owned(SemanticErrorKind::MustUseResult, expr.span, message);
        }
    }

    // ------------------------------------------------------------------
    // Call graph: recursion and discard reachability
    // ------------------------------------------------------------------

    fn check_call_graph(&mut self) {
        let count = self.function_ast.len();
        let mut colors: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < count {
            colors.push(0);
            i += 1;
        }
        i = 0;
        while i < count {
            if colors[i] == 0 {
                self.dfs_call_cycle(i, &mut colors);
            }
            i += 1;
        }
        let mut reachable: Vec<bool> = Vec::new();
        i = 0;
        while i < count {
            reachable.push(false);
            i += 1;
        }
        i = 0;
        while i < count {
            if let Some(stage) = self.functions[i].stage {
                if stage != ShaderStage::Fragment {
                    self.mark_reachable(i, &mut reachable);
                }
            }
            i += 1;
        }
        let mut k: usize = 0;
        while k < self.discard_sites.len() {
            let function = self.discard_sites[k].function;
            let span = self.discard_sites[k].span;
            k += 1;
            if function < reachable.len() && reachable[function] {
                if !self.has_error_at(SemanticErrorKind::DiscardOutsideFragment, span) {
                    self.err(
                        SemanticErrorKind::DiscardOutsideFragment,
                        span,
                        "discard may only be used in functions reachable from a fragment entry point",
                    );
                }
            }
        }
    }

    fn dfs_call_cycle(&mut self, function: usize, colors: &mut Vec<u8>) {
        if function >= colors.len() {
            return;
        }
        colors[function] = 1;
        let mut i: usize = 0;
        while i < self.call_edges.len() {
            let caller = self.call_edges[i].caller;
            let callee = self.call_edges[i].callee;
            let span = self.call_edges[i].span;
            if caller == function && callee < colors.len() {
                if colors[callee] == 1 {
                    let mut message = String::new();
                    message.push_str("recursive function call cycle involving ");
                    message.push_str(quoted(self.functions[function].name.as_str()).as_str());
                    message.push_str(" and ");
                    message.push_str(quoted(self.functions[callee].name.as_str()).as_str());
                    self.err_owned(SemanticErrorKind::RecursiveFunction, span, message);
                } else if colors[callee] == 0 {
                    self.dfs_call_cycle(callee, colors);
                }
            }
            i += 1;
        }
        colors[function] = 2;
    }

    fn mark_reachable(&mut self, function: usize, reachable: &mut Vec<bool>) {
        if function >= reachable.len() || reachable[function] {
            return;
        }
        reachable[function] = true;
        let mut i: usize = 0;
        while i < self.call_edges.len() {
            let caller = self.call_edges[i].caller;
            let callee = self.call_edges[i].callee;
            if caller == function {
                self.mark_reachable(callee, reachable);
            }
            i += 1;
        }
    }
}
