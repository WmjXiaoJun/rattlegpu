//! Validation of the Naga-style IR ([`crate::naga_ir`]).
//!
//! This module is the Rattle-friendly counterpart of naga's `valid` module
//! (`naga-valid-mod.rs`, `naga-valid-type.rs`, `naga-valid-expression.rs`,
//! `naga-valid-function.rs`, `naga-valid-interface.rs` of the pinned naga 31
//! source in `/tmp/wgpu-src`). It consumes a [`naga_ir::Module`] and either
//! rejects it with a structured [`ValidationError`] or returns a
//! [`ModuleInfo`] describing the resolved expression types, function
//! signatures/uses and entry-point interfaces.
//!
//! # Entry points
//!
//! ```text
//! let info = naga_validate::validate_module(&module, &ValidationOptions::default())?;
//! let ty = info.expression_type(function_handle, expression_handle);
//! ```
//!
//! * [`validate_module`] is the only required call. It is deterministic and
//!   never panics on malformed IR: every handle is bounds-checked before it is
//!   used, and the validator only allocates in proportion to the input arenas.
//! * [`ValidationOptions`] bundles a [`ValidationFlags`] bitmask, a
//!   [`Capabilities`] mask (extension features such as `f16`, 64-bit integers,
//!   ray queries, binding arrays, subgroups, ...), the maximum accepted type
//!   size and the workgroup-size limits. [`ValidationOptions::default()`] validates all
//!   rules and enables every capability that the IR can represent, so a module
//!   that only uses the IR's own vocabulary is not rejected for a missing
//!   capability unless the caller asks for a narrower mask.
//! * [`ValidationError`] has a machine-matchable [`ValidationErrorKind`], a
//!   human-readable `message` and a structured [`ValidationContext`] that
//!   identifies the offending type/constant/override/global/function/entry
//!   point/expression and the path of statements inside the function body.
//!
//! # Validation order (precedence)
//!
//! The validator walks the module in a fixed order; the first error wins.
//! This order is part of the API contract and is exercised by the tests.
//!
//! 1. **Module directives** in `module.directives` order: known extension
//!    names, duplicate `enable`/`requires` entries, an extension both enabled
//!    and required, and diagnostic rule names. This runs first, so a bad
//!    directive is reported before any type/expression error.
//! 2. **Types** in `module.types`, depth-first: a type is validated before its
//!    users, so a forward reference to an invalid type reports the dependency
//!    first, with `context.type_handle` pointing at the invalid type. A
//!    by-value type cycle reports [`ValidationErrorKind::CyclicType`].
//! 3. **Global expressions** in `module.global_expressions` arena order. For
//!    each expression: handles are checked first (out-of-range handle, then
//!    "operand index must be smaller than the user"), then typing, then the
//!    expression is classified as a constant or override expression.
//! 4. **Initializer cycles**: constant/override initializer dependency cycles
//!    report [`ValidationErrorKind::CyclicInitializer`].
//! 5. **Constants** in `module.constants` arena order.
//! 6. **Overrides** in `module.overrides` arena order.
//! 7. **Global variables** in `module.global_variables` arena order.
//! 8. **Module functions**: first *all* signatures are validated in arena order
//!    (arguments, result, local-variable types), then all bodies in arena
//!    order (expressions, local-variable initializers, named expressions,
//!    statements). This two-phase order lets a body call a function declared
//!    later while still guaranteeing that the callee's signature is valid.
//! 9. **Call graph**: recursion is rejected before entry points are visited;
//!    stage requirements and transitive global uses are propagated over the
//!    (acyclic) call graph.
//! 10. **Entry points** in `module.entry_points` order: unique `(name, stage)`;
//!    workgroup-size rules and override shapes; signature; IO bindings and
//!    built-ins; body; stage restrictions; resource-binding collisions.
//!
//! Within one expression the order is: (a) is this variant allowed in this
//! arena at all (global expressions may not contain function-only variants),
//! (b) expression-handle operands: range, then `operand < user`, (c) other
//! handles (type/constant/override/global/function/local) and argument
//! indices, (d) typing rules. Within a function: arguments in order, result,
//! local-variable types, expressions in arena order, local-variable
//! initializers, named expressions, then statements depth-first. Within a
//! `Switch`: case-type check, duplicate/default checks, last-case
//! fall-through check, then case bodies in order.
//!
//! # What is checked
//!
//! * **Module directives**: `enable` / `requires` names must be known
//!   extensions (aliases accepted); duplicates and an extension appearing in
//!   both directives are rejected; `diagnostic` directives must have a
//!   severity and a standard or namespaced rule name. Directive validation
//!   does not enable capabilities and does not require an `enable` directive
//!   for extension built-ins (the WGSL semantic and interface layers enforce
//!   that); a directive's diagnostic filtering has no effect on IR validation.
//! * **Type arena**: every handle in a type definition; scalar kinds and
//!   widths (bool `1`, integer/float `2`/`4`/`8`, abstract kinds rejected,
//!   extension widths gated by capabilities); matrix components must be
//!   floating point; atomics must be 32/64-bit integers (floating-point
//!   atomics are not supported, see deviations); pointer bases must be
//!   storable data types, pointers to unsized types only in `storage`, and
//!   `handle`-space pointers are rejected; arrays require a `data`+`sized`
//!   base, a positive constant size (or a valid integer override for
//!   `Pending`), and a positive stride that is a multiple of the element
//!   alignment and at least the element size; structs must be non-empty, have
//!   storable members, power-of-two alignment not below the natural
//!   alignment, non-overlapping in-order offsets, a size covering each member
//!   and the total size within `max_type_size`, with at most one trailing
//!   runtime-sized array member; images (dimension/arrayed/class rules),
//!   samplers, binding arrays and acceleration-structure/ray-query types.
//! * **Global expressions**: operand ordering (`operand < user`), the
//!   allowed constant/override expression variants, exact result typing for
//!   literals, constants, overrides, zero values, compose, access/access
//!   index, splat, swizzle, unary, binary, select, relational, math, `as`,
//!   bitcast, and the constant/override classification.
//! * **Constants, overrides and globals**: type compatibility, initializer
//!   type equality, initializer expressions (constant for `const`, constant
//!   or override for `override`/`var<private>`), `@group`/`@binding`
//!   presence, address-space type rules, storage access bits, memory
//!   decorations, duplicate override ids, and initializer cycles.
//! * **Functions**: argument/result/local-variable types and address-space
//!   rules, expression arena ordering and exact result types (including
//!   computed scalar/vector/matrix types that need not exist in the type
//!   arena, pointers produced by access expressions, loads through pointers
//!   and atomics, image sampling/loading/queries/stores, atomics, calls and
//!   call-result pairing, `workgroupUniformLoad`, `arrayLength`), statement
//!   validation (blocks, if, switch, loop, break/continue/return, kill,
//!   barriers, store, image store, atomic, call, workgroup-uniform load),
//!   `let` named expressions, and "result expressions" (`CallResult`,
//!   `AtomicResult`, `WorkGroupUniformLoadResult`) paired with exactly one
//!   statement.
//! * **Call graph**: calls only target `module.functions`; cycles report
//!   [`ValidationErrorKind::RecursiveCall`]; stage requirements and used
//!   globals are propagated through callees.
//! * **Entry points**: non-empty unique `(name, stage)` names, stage rules
//!   for `workgroup_size` and `workgroup_size_overrides`, entry-point IO
//!   bindings (direct or through struct members), built-in availability,
//!   types and uniqueness, capability gates for extension built-ins
//!   (`primitive_index` -> `PRIMITIVE_INDEX`, `clip_distances` ->
//!   `CLIP_DISTANCES`, `cull_distance` -> `CULL_DISTANCE`, `sample_index` ->
//!   `MULTISAMPLED_SHADING`, `global_invocation_index` / `workgroup_index` ->
//!   `LINEAR_INDEXING`, the four subgroup built-ins -> `SUBGROUP`), location
//!   collisions, interpolation rules and
//!   `@interpolate`/`@sampling` combinations, `@blend_src`, vertex
//!   `@builtin(position)` output, no compute result value, stage
//!   restrictions (`kill`, derivatives, implicit-LOD samples, barriers and
//!   `workgroupUniformLoad` only where allowed), and resource-binding
//!   collisions among the globals an entry point uses.
//! * **ModuleInfo**: resolved type of every global/function expression,
//!   constant/override/global types, expression kinds, per-function
//!   signatures/uses/stage requirements and per-entry-point bindings and
//!   used locations/built-ins.
//!
//! # Deliberate deviations and simplifications
//!
//! The IR itself differs from naga (no `Emit`, no interning/unique arena,
//! explicit struct layout, pointers always as `TypeInner::Pointer`, no
//! `special_types`, ...); see the [`crate::naga_ir`] module docs. On top of
//! that, this validator makes these deliberate choices:
//!
//! * **No uniformity analysis.** Naga's `CONTROL_FLOW_UNIFORMITY` checks
//!   (uniform control flow for derivatives, implicit-LOD sampling,
//!   `workgroupUniformLoad`, barriers) are not implemented. Stage availability
//!   is checked; uniformity is not.
//! * **No `Emit` dominance / scope analysis.** The IR has no `Emit` and
//!   invariant 2 explicitly allows an expression to be used by any later
//!   expression *or statement*. Accordingly this validator checks expression
//!   handle ordering (`operand < user`) and result-expression pairing, but not
//!   block dominance: a `CallResult` used by a statement that textually
//!   precedes the call (or by a sibling block) is not detected. The lowering
//!   is responsible for placing statements in evaluation order.
//! * **No constant evaluation.** Shift-amount/zero-divisor checks, array
//!   bounds for non-literal dynamic indices, constant-valued `Access` bounds,
//!   and `workgroup_size_overrides` consistency against `workgroup_size` are
//!   not checked. `Access` with a literal integer index is bounds-checked
//!   (`i32`/`u32` literals, and a literal negative index is rejected);
//!   `AccessIndex` is always bounds-checked.
//! * **No `special_types`.** `MathFunction::Modf` and `MathFunction::Frexp`
//!   return naga special struct types (`__modf_result_*`, `__frexp_result_*`)
//!   that this IR cannot represent; calling them reports
//!   [`ValidationErrorKind::InvalidMathCall`] ("unsupported in this IR").
//!   `Ldexp` is accepted with two matching floating-point operands.
//! * **No host-shareable layout re-derivation.** The IR stores the struct
//!   member alignment/size and array stride explicitly, so this validator
//!   checks internal consistency, natural-size coverage and stride alignment
//!   against the element layout, but it does **not** re-derive naga's
//!   uniform-address-space rules (16-byte array stride, struct-member
//!   padding after nested structs, `@align`/`@size` override interactions) or
//!   a separate storage layout. A module can therefore be accepted here while
//!   naga's `uniform_layout`/`storage_layout` layouter would reject it.
//! * **No address-space layout typing for buffers.** Whether the member
//!   layout of a `uniform`/`storage` variable is "uniform-compatible" is not
//!   checked beyond the host-shareable flags above.
//! * **Floating-point atomics are rejected.** Naga supports `atomic<f32>` /
//!   `atomic<i64>` behind `SHADER_FLOAT32_ATOMIC`/`SHADER_INT64_ATOMIC_*`
//!   capabilities. This validator accepts 32/64-bit integer atomics (64-bit
//!   gated by `INT64`) and rejects float atomics unconditionally; the IR
//!   comments also say "atomic int only".
//! * **`Binding` interpolation.** For vertex outputs and fragment inputs the
//!   validator requires `Some(Flat)` on integer locations (as WGSL/naga do)
//!   and accepts `None` on floating-point locations as the default
//!   perspective interpolation (naga's IR expects the front end to
//!   materialize `Some(Perspective)`; lowering in this crate does so). On
//!   other locations (vertex inputs, fragment outputs) interpolation is not
//!   required. `sampling` always requires `interpolation` (invariant 9).
//! * **Workgroup-size limits are caller-provided.** Naga hard-codes
//!   `MAX_WORKGROUP_SIZE = 0x4000`; this validator uses
//!   `ValidationOptions::max_workgroup_size` (default `0x4000`) per dimension
//!   and `max_workgroup_invocations` (default `u32::MAX`) for the product, so
//!   wgpu-style device limits can be supplied.
//! * **Override types**: naga excludes `i64`/`u64` overrides; this validator
//!   accepts any concrete scalar (bool, integer or float) as an override type
//!   and additionally requires an integer scalar for `ArraySize::Pending` and
//!   `workgroup_size_overrides`. Overrides without a default are accepted by
//!   default (like naga's `validate`, not `validate_resolved_overrides`); set
//!   `require_override_initializers` to reject them.
//! * **Entry-point IO**: nested IO structs (a bound struct member whose type
//!   is itself a struct) are rejected as not IO-shareable; `@blend_src` is
//!   checked for location 0 / index 0|1 / capability / duplicate index, but
//!   the full naga "pair of blend sources, same type, no other location
//!   members" structure is not enforced. Members carrying `@blend_src` are
//!   exempt from the `@location` collision check (both sources intentionally
//!   share location 0; the `blend_src` index distinguishes them).
//!   `Interpolation::PerVertex` requires `PER_VERTEX`, fragment input, an
//!   `array<T, 3>` type and no sampling other than `Center`.
//!   [`EntryPointInfo::input_builtins`] / [`EntryPointInfo::output_builtins`]
//!   record the original `BuiltIn` bindings (so `Position { invariant: true }`
//!   is preserved and [`EntryPointInfo::has_output_builtin`] matches it
//!   exactly); only duplicate detection canonicalizes the `invariant` flag
//!   (two `position` bindings, one invariant and one not, still collide).
//! * **Pointer parameters** follow naga: only `function`/`private` pointers
//!   can be passed as function arguments; a pointer argument in any other
//!   address space reports [`ValidationErrorKind::ArgumentPointerSpace`].
//!   (Relatedly, a storage pointer's extra `ATOMIC` bit is not a type
//!   mismatch if pointer arguments in `storage` were ever allowed; that path
//!   is currently unreachable.)
//! * **Storage atomics and atomic stores.** `Statement::Atomic` on a
//!   `storage` pointer requires the pointer's `StorageAccess` to contain
//!   `ATOMIC` (IR invariant 10); naga 31 itself only checks writability, so
//!   this is an IR-specific rule. `Statement::Store` to a pointer whose
//!   pointee is `atomic<T>` with a scalar `T` value is allowed (naga
//!   parity); `Expression::Load` from such a pointer yields scalar `T`.
//! * **Image result types.** `textureSample*`/`textureGather*` on a `Depth`
//!   image yields scalar `f32` when `gather` is `None` (comparison sampling
//!   and plain depth sampling) and `vec4<f32>` when `gather` is `Some`;
//!   `textureLoad` on a `Depth` image yields scalar `f32`, on sampled/storage
//!   images `vec4<texel>`. Non-multisampled depth images count as mipmapped,
//!   so `textureLoad` requires an explicit level for them; multisampled
//!   images require a sample index and no level.
//! * **Computed types keep the operand's representation.** An arithmetic
//!   result uses the left operand's resolved base (a `TypeHandle` when the
//!   left operand came from an arena-typed value, a computed `Scalar`/
//!   `Vector`/`Matrix` otherwise); vector/matrix element extraction, swizzles,
//!   splats, `as` casts and `transpose` produce computed shapes. Compare
//!   [`ResolvedType`] values with [`resolved_types_equal`] rather than `==`
//!   when either side may be computed.
//! * **Calls to forward functions** are allowed (the call graph is validated
//!   after all signatures and bodies), unlike a naive arena-order validator;
//!   cycles are still rejected.
//! * **Helper-function names**: an entry point's function is validated as
//!   owning its own `Function`; additionally, a helper in `module.functions`
//!   may not carry argument/result bindings and may not share a name with an
//!   entry point's function (this catches "entry point function was also
//!   placed in the functions arena" when names are present). The entry point
//!   name and its function's optional name are not required to be equal.
//! * **Flags.** `ValidationFlags` gates optional rule groups only:
//!   `STRUCT_LAYOUTS` (struct member layout), `CONSTANTS` (const/override
//!   initializer rules and cycles), `BINDINGS` (global/entry-point bindings,
//!   built-ins and interpolation), `BLOCKS` (all statement validation and
//!   result-expression pairing), `STAGE_RULES` (stage availability of kill /
//!   derivative / implicit-LOD sampling / barriers / workgroup-uniform load).
//!   Handle validity, type rules and expression typing are always validated
//!   because `ModuleInfo` is built from them. Naga instead has `EXPRESSIONS`
//!   and `CONTROL_FLOW_UNIFORMITY` flags; they have no counterpart here.
//! * **Named expressions**: names must be non-empty and unique; an expression
//!   may be named at most once. Naga's `FastIndexMap<Handle, String>` only
//!   guarantees at most one name per expression handle, so this validator is
//!   stricter on duplicate *names* (WGSL source identifiers are unique within
//!   a scope; a lowerer handling shadowed `let` bindings must disambiguate or
//!   drop the shadowed name instead of emitting two entries named the same).
//!   We do not require a named expression to be used or to be a `let` value.
//! * **No union/lifetime/`#[derive]` trickery**: like the rest of the crate,
//!   this file uses owned `Vec`/`String`/`Option`, index loops, `match` and
//!   plain helper functions: no closures, no iterator adapters, no `format!`,
//!   no `unsafe`, no `panic!`/`unwrap` in non-test code.
//!
//! # Rattle
//!
//! The file is ordinary Rust restricted to the crate's Rattle dialect (no
//! closures, iterator adapters, `format!`, `unsafe`, panics or interior
//! mutability). Indexing is only done after explicit bounds checks or with
//! `get`. Tests live in `tests/naga_validate_tests.rs`.

use crate::naga_ir::{
    AddressSpace, Arena, ArraySize, AtomicFunction, Barrier, BinaryOperator, Binding, Block,
    BuiltIn, Constant, ConstantHandle, EntryPoint, Expression, ExpressionHandle, Function,
    FunctionHandle, GlobalVariable, GlobalVariableHandle, ImageClass, ImageDimension, ImageQuery,
    Interpolation, Literal, LocalVariable, LocalVariableHandle, MathFunction, MemoryDecorations,
    Module, ModuleDirectiveKind, Override, OverrideHandle, RelationalFunction,
    ResourceBinding, SampleLevel, Sampling, Scalar, ScalarKind, ShaderStage, Statement,
    StorageAccess, StorageFormat, SwitchValue, SwizzleComponent, TypeHandle, TypeInner,
    UnaryOperator, VectorSize,
};

// ===========================================================================
// Options, flags and capabilities
// ===========================================================================

/// Default maximum size of a type in bytes (naga's `MAX_TYPE_SIZE`).
pub const DEFAULT_MAX_TYPE_SIZE: u32 = i32::MAX as u32;

/// Default maximum size of each `@workgroup_size` dimension (naga's
/// `MAX_WORKGROUP_SIZE`).
pub const DEFAULT_MAX_WORKGROUP_SIZE: u32 = 0x4000;

/// Default maximum product of the three `@workgroup_size` dimensions.
/// `u32::MAX` means "only checked against overflow"; set this to a device's
/// `maxComputeInvocationsPerWorkgroup` (for example 256) for wgpu-like limits.
pub const DEFAULT_MAX_WORKGROUP_INVOCATIONS: u32 = u32::MAX;

/// Optional rule groups that can be disabled on a [`ValidationOptions`].
///
/// Handle validity, type rules and expression typing are always validated
/// (they are needed to build [`ModuleInfo`]); the flags only skip optional
/// groups. See the module docs for the exact mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValidationFlags(pub u32);

impl ValidationFlags {
    /// No optional rule group.
    pub const NONE: ValidationFlags = ValidationFlags(0);
    /// Struct member alignment/offset/size/overlap checks.
    pub const STRUCT_LAYOUTS: ValidationFlags = ValidationFlags(1 << 0);
    /// Constant/override initializer rules (const-ness, resolved overrides)
    /// and initializer cycle detection.
    pub const CONSTANTS: ValidationFlags = ValidationFlags(1 << 1);
    /// Global-variable binding presence, entry-point IO bindings, built-ins,
    /// interpolation and resource-binding collisions.
    pub const BINDINGS: ValidationFlags = ValidationFlags(1 << 2);
    /// Statement validation, including control-flow rules and
    /// result-expression pairing.
    pub const BLOCKS: ValidationFlags = ValidationFlags(1 << 3);
    /// Stage availability of operations (kill/derivative/implicit-LOD
    /// sampling/barriers/workgroup-uniform load).
    pub const STAGE_RULES: ValidationFlags = ValidationFlags(1 << 4);
    /// Every optional rule group.
    pub const ALL: ValidationFlags = ValidationFlags(0x1f);

    /// Whether every bit of `other` is set in `self`.
    pub fn contains(self, other: ValidationFlags) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The union of two flag sets.
    pub fn union(self, other: ValidationFlags) -> ValidationFlags {
        ValidationFlags(self.0 | other.0)
    }

    /// Whether no bit is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl Default for ValidationFlags {
    fn default() -> ValidationFlags {
        ValidationFlags::ALL
    }
}

/// Capabilities for IR features that are extensions over WGSL core.
///
/// The names follow naga 31's `Capabilities` where the concept exists.
/// [`ValidationOptions::default()`] enables all of them (so default validation
/// accepts every type the IR can express); pass a narrower mask (for example
/// [`Capabilities::NONE`] and then union the features your device supports) to
/// enforce capability gates. Capability gates cover extension types/literals
/// (`FLOAT16`, `FLOAT64`, `INT16`, `INT64`), images (`CUBE_ARRAY_TEXTURES`,
/// `TEXTURE_EXTERNAL`, ...), memory decorations, interpolation
/// (`PER_VERTEX`), `@blend_src` (`DUAL_SOURCE_BLENDING`) and the
/// extension-gated built-ins: `PRIMITIVE_INDEX`, `CLIP_DISTANCES`,
/// `CULL_DISTANCE`, `MULTISAMPLED_SHADING`, `LINEAR_INDEXING` and `SUBGROUP`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Capabilities(pub u64);

impl Capabilities {
    /// No extension capability.
    pub const NONE: Capabilities = Capabilities(0);
    /// `f16` scalars, vectors, matrices and literals.
    pub const FLOAT16: Capabilities = Capabilities(1 << 0);
    /// `f64` scalars, vectors, matrices and literals.
    pub const FLOAT64: Capabilities = Capabilities(1 << 1);
    /// `i16`/`u16` integers.
    pub const INT16: Capabilities = Capabilities(1 << 2);
    /// `i64`/`u64` integers and 64-bit integer atomics.
    pub const INT64: Capabilities = Capabilities(1 << 3);
    /// `@builtin(clip_distances)`.
    pub const CLIP_DISTANCES: Capabilities = Capabilities(1 << 4);
    /// `@builtin(cull_distance)`.
    pub const CULL_DISTANCE: Capabilities = Capabilities(1 << 5);
    /// `@builtin(primitive_index)`.
    pub const PRIMITIVE_INDEX: Capabilities = Capabilities(1 << 6);
    /// `@builtin(sample_index)` and `@interpolate(..., sample)`.
    pub const MULTISAMPLED_SHADING: Capabilities = Capabilities(1 << 7);
    /// `@blend_src`.
    pub const DUAL_SOURCE_BLENDING: Capabilities = Capabilities(1 << 8);
    /// Arrayed cube images (`texture_cube_array`).
    pub const CUBE_ARRAY_TEXTURES: Capabilities = Capabilities(1 << 9);
    /// `texture_external`.
    pub const TEXTURE_EXTERNAL: Capabilities = Capabilities(1 << 10);
    /// Acceleration-structure and ray-query types.
    pub const RAY_QUERY: Capabilities = Capabilities(1 << 11);
    /// Vertex-returning ray queries / acceleration structures.
    pub const RAY_HIT_VERTEX_POSITION: Capabilities = Capabilities(1 << 12);
    /// `binding_array<T, N>` types.
    pub const BINDING_ARRAY: Capabilities = Capabilities(1 << 13);
    /// 16-bit normalized storage texture formats (naga's
    /// `STORAGE_TEXTURE_16BIT_NORM_FORMATS`).
    pub const STORAGE_TEXTURE_16BIT_NORM_FORMATS: Capabilities = Capabilities(1 << 14);
    /// `@coherent` memory decoration.
    pub const MEMORY_DECORATION_COHERENT: Capabilities = Capabilities(1 << 15);
    /// `@volatile` memory decoration.
    pub const MEMORY_DECORATION_VOLATILE: Capabilities = Capabilities(1 << 16);
    /// `@interpolate(per_vertex)`.
    pub const PER_VERTEX: Capabilities = Capabilities(1 << 17);
    /// `@builtin(global_invocation_index)` / `@builtin(workgroup_index)`
    /// (`linear_indexing`).
    pub const LINEAR_INDEXING: Capabilities = Capabilities(1 << 18);
    /// The subgroup built-ins `subgroup_size`, `subgroup_invocation_id`,
    /// `subgroup_id` and `num_subgroups` (`subgroups`).
    pub const SUBGROUP: Capabilities = Capabilities(1 << 19);

    /// Every capability bit understood by this validator.
    pub const ALL: Capabilities = Capabilities(0xf_ffff);

    /// Every capability bit understood by this validator (same as
    /// [`Capabilities::ALL`]).
    pub fn all() -> Capabilities {
        Capabilities::ALL
    }

    /// Whether every bit of `other` is set in `self`.
    pub fn contains(self, other: Capabilities) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The union of two capability sets.
    pub fn union(self, other: Capabilities) -> Capabilities {
        Capabilities(self.0 | other.0)
    }

    /// The capabilities in `other` that are missing from `self`.
    pub fn missing(self, other: Capabilities) -> Capabilities {
        Capabilities(other.0 & !self.0)
    }

    /// Whether no bit is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether at least one bit of `other` is set in `self`.
    pub fn intersects(self, other: Capabilities) -> bool {
        (self.0 & other.0) != 0
    }
}

impl Default for Capabilities {
    fn default() -> Capabilities {
        Capabilities::ALL
    }
}

/// Options controlling [`validate_module`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidationOptions {
    /// Optional rule groups to run (default: [`ValidationFlags::ALL`]).
    pub flags: ValidationFlags,
    /// Extension capabilities the module is allowed to use (default:
    /// [`Capabilities::ALL`]).
    pub capabilities: Capabilities,
    /// Maximum accepted byte size of a type (default:
    /// [`DEFAULT_MAX_TYPE_SIZE`]).
    pub max_type_size: u32,
    /// Maximum accepted size of each workgroup-size dimension (default:
    /// [`DEFAULT_MAX_WORKGROUP_SIZE`]).
    pub max_workgroup_size: u32,
    /// Maximum accepted product of the workgroup-size dimensions (default:
    /// [`DEFAULT_MAX_WORKGROUP_INVOCATIONS`]).
    pub max_workgroup_invocations: u32,
    /// When true, overrides without a default initializer are rejected with
    /// [`ValidationErrorKind::OverrideMissingInitializer`] (the analogue of
    /// naga's `validate_resolved_overrides`).
    pub require_override_initializers: bool,
}

impl Default for ValidationOptions {
    fn default() -> ValidationOptions {
        ValidationOptions {
            flags: ValidationFlags::ALL,
            capabilities: Capabilities::ALL,
            max_type_size: DEFAULT_MAX_TYPE_SIZE,
            max_workgroup_size: DEFAULT_MAX_WORKGROUP_SIZE,
            max_workgroup_invocations: DEFAULT_MAX_WORKGROUP_INVOCATIONS,
            require_override_initializers: false,
        }
    }
}

impl ValidationOptions {
    /// The default options: all flags, all capabilities.
    pub fn new() -> ValidationOptions {
        ValidationOptions::default()
    }

    /// Options for strict WGSL-core modules (no extension capabilities) with
    /// all rule groups enabled.
    pub fn wgsl_core() -> ValidationOptions {
        let mut options = ValidationOptions::default();
        options.capabilities = Capabilities::NONE;
        options
    }

    /// Replace the flags.
    pub fn with_flags(mut self, flags: ValidationFlags) -> ValidationOptions {
        self.flags = flags;
        self
    }

    /// Replace the capability mask.
    pub fn with_capabilities(mut self, capabilities: Capabilities) -> ValidationOptions {
        self.capabilities = capabilities;
        self
    }

    /// Replace the maximum type size.
    pub fn with_max_type_size(mut self, max_type_size: u32) -> ValidationOptions {
        self.max_type_size = max_type_size;
        self
    }

    /// Replace the per-dimension workgroup-size limit.
    pub fn with_max_workgroup_size(mut self, max_workgroup_size: u32) -> ValidationOptions {
        self.max_workgroup_size = max_workgroup_size;
        self
    }

    /// Replace the workgroup-invocation-product limit.
    pub fn with_max_workgroup_invocations(
        mut self,
        max_workgroup_invocations: u32,
    ) -> ValidationOptions {
        self.max_workgroup_invocations = max_workgroup_invocations;
        self
    }

    /// Require every override to have a default initializer.
    pub fn with_require_override_initializers(
        mut self,
        require_override_initializers: bool,
    ) -> ValidationOptions {
        self.require_override_initializers = require_override_initializers;
        self
    }
}

// ===========================================================================
// Type flags, layouts, resolved types and expression kinds
// ===========================================================================

/// Classification flags computed for every type in `Module::types`.
///
/// These mirror the subset of naga's `TypeFlags` this validator needs. They
/// are exposed in [`ModuleInfo::type_flags`] so callers can reuse the same
/// classification (for example to decide whether a type is constructible).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TypeFlags(pub u32);

impl TypeFlags {
    /// The type can be stored in variables, arrays, structs and buffers
    /// (scalars, vectors, matrices, atomics, arrays, structs); handles,
    /// pointers and ray queries are not "data" for this purpose.
    pub const DATA: TypeFlags = TypeFlags(1 << 0);
    /// The type has a fixed byte size (a `Pending`-sized array counts as
    /// sized; a `Dynamic` array, a struct ending in one, and handle types do
    /// not).
    pub const SIZED: TypeFlags = TypeFlags(1 << 1);
    /// The type can be constructed with `Compose`/`ZeroValue` and used for a
    /// local variable or a function result.
    pub const CONSTRUCTIBLE: TypeFlags = TypeFlags(1 << 2);
    /// The type can be the element type of a uniform/storage buffer.
    pub const HOST_SHAREABLE: TypeFlags = TypeFlags(1 << 3);
    /// The type can be directly bound to an entry point `@location` (numeric
    /// scalars and vectors).
    pub const IO_SHAREABLE: TypeFlags = TypeFlags(1 << 4);
    /// The type can be passed as a function argument.
    pub const ARGUMENT: TypeFlags = TypeFlags(1 << 5);
    /// The type (or a type it contains) depends on an override-sized array.
    pub const CONTAINS_OVERRIDE: TypeFlags = TypeFlags(1 << 6);

    /// Whether every bit of `other` is set in `self`.
    pub fn contains(self, other: TypeFlags) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The union of two flag sets.
    pub fn union(self, other: TypeFlags) -> TypeFlags {
        TypeFlags(self.0 | other.0)
    }

    /// Whether no bit is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Natural byte alignment and size of a type, as computed from its
/// definition. `size` is `None` for unsized types and for types whose byte
/// size is not known (`Pending`-sized arrays, handle types, binding arrays).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TypeLayout {
    /// Byte alignment (always a power of two, at least 1).
    pub align: u32,
    /// Byte size, when statically known.
    pub size: Option<u32>,
}

/// A resolved value type, or a pointer to one.
///
/// This is this validator's counterpart of naga's `TypeResolution`: most
/// values point at a type arena entry, but indexing a vector/matrix, a
/// swizzle, a splat, an `as` cast, a matrix `transpose` or a comparison
/// produces a type that may have no standalone `TypeHandle` in the (non
/// interned) arena. Those are represented structurally by `Scalar`, `Vector`
/// and `Matrix`.
///
/// `space == None` means a value; `space == Some(space)` means a pointer in
/// that address space. Pointer types from the arena (`TypeInner::Pointer`)
/// are normalized to this pointer form when an expression resolves them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResolvedType {
    /// The pointed-to (or value) shape.
    pub base: ResolvedBase,
    /// `Some(space)` for a pointer, `None` for a value.
    pub space: Option<AddressSpace>,
}

/// The shape part of a [`ResolvedType`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResolvedBase {
    /// A type arena entry (struct, array, image, ... or a scalar/vector/
    /// matrix handle; the latter compare structurally with the computed
    /// variants through [`resolved_equal`]).
    Type(TypeHandle),
    /// A scalar computed from an arena type (vector element, literal, ...).
    Scalar(Scalar),
    /// A vector computed from an arena type (matrix column, swizzle, splat).
    Vector {
        /// Number of components (2, 3 or 4).
        size: VectorSize,
        /// Component scalar type.
        scalar: Scalar,
    },
    /// A matrix computed from an arena type (`as` cast, `transpose`).
    Matrix {
        /// Number of columns.
        columns: VectorSize,
        /// Number of rows.
        rows: VectorSize,
        /// Component scalar type.
        scalar: Scalar,
    },
}

impl ResolvedType {
    /// A value of `base`.
    pub fn value(base: ResolvedBase) -> ResolvedType {
        ResolvedType { base, space: None }
    }

    /// A pointer in `space` to `base`.
    pub fn pointer(base: ResolvedBase, space: AddressSpace) -> ResolvedType {
        ResolvedType {
            base,
            space: Some(space),
        }
    }

    /// Whether this is a plain value (not a pointer).
    pub fn is_value(&self) -> bool {
        match self.space {
            None => true,
            Some(_) => false,
        }
    }

    /// Whether this is a pointer.
    pub fn is_pointer(&self) -> bool {
        match self.space {
            Some(_) => true,
            None => false,
        }
    }

    /// The pointed-to base of a pointer, or `None` for a value.
    pub fn pointer_base(&self) -> Option<ResolvedBase> {
        match self.space {
            Some(_) => Some(self.base),
            None => None,
        }
    }

    /// The address space of a pointer, or `None` for a value.
    pub fn pointer_space(&self) -> Option<AddressSpace> {
        self.space
    }
}

/// Whether an expression is a constant expression, an override expression or
/// a runtime (function-only) expression.
///
/// Global expressions are always [`ExpressionKind::Const`] or
/// [`ExpressionKind::Override`]; function expressions can also be
/// [`ExpressionKind::Runtime`]. Local-variable initializers must be const or
/// override expressions (naga's `is_const_or_override`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpressionKind {
    /// Fully constant: only literals, constants, zero values and pure
    /// operations on them (no override).
    Const,
    /// Depends on at least one pipeline override (and no runtime value).
    Override,
    /// Depends on a runtime value (function argument, local, load, call, ...).
    Runtime,
}

/// A set of shader stages, used for per-function operational stage
/// requirements (for example `kill` requires `FRAGMENT`, barriers require
/// `COMPUTE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StageMask(pub u8);

impl StageMask {
    /// Vertex stage.
    pub const VERTEX: StageMask = StageMask(1 << 0);
    /// Fragment stage.
    pub const FRAGMENT: StageMask = StageMask(1 << 1);
    /// Compute stage.
    pub const COMPUTE: StageMask = StageMask(1 << 2);
    /// All three stages.
    pub const ALL: StageMask = StageMask(0x7);

    /// The single-stage mask for `stage`.
    pub fn for_stage(stage: ShaderStage) -> StageMask {
        match stage {
            ShaderStage::Vertex => StageMask::VERTEX,
            ShaderStage::Fragment => StageMask::FRAGMENT,
            ShaderStage::Compute => StageMask::COMPUTE,
        }
    }

    /// Whether every bit of `other` is set in `self`.
    pub fn contains(self, other: StageMask) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The intersection of two masks.
    pub fn intersection(self, other: StageMask) -> StageMask {
        StageMask(self.0 & other.0)
    }

    /// The union of two masks.
    pub fn union(self, other: StageMask) -> StageMask {
        StageMask(self.0 | other.0)
    }

    /// Whether no stage is allowed.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

// ===========================================================================
// Errors and diagnostics
// ===========================================================================

/// The category of a [`ValidationError`].
///
/// The variants are deliberately fine-grained so callers and tests can match
/// the exact rule that failed; the `message` carries a human-readable
/// description and the [`ValidationContext`] locates the offending entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValidationErrorKind {
    // -- handles ----------------------------------------------------------
    /// A handle (or function-argument index) is out of range of its arena.
    InvalidHandle,

    // -- module directives -------------------------------------------------
    /// An `enable` / `requires` module directive names an unknown extension.
    UnknownExtension,
    /// The same extension is enabled (or required) by more than one module
    /// directive.
    DuplicateExtension,
    /// An extension is both enabled and required by module directives.
    ConflictingExtension,
    /// A module directive is malformed: a `diagnostic` directive has no
    /// severity, a diagnostic rule name is invalid, or an `enable` /
    /// `requires` directive carries a diagnostic severity.
    InvalidDirective,

    // -- types ------------------------------------------------------------
    /// An abstract numeric scalar (`AbstractInt`/`AbstractFloat`) appears in
    /// a validated module.
    AbstractScalar,
    /// A scalar has a width that does not match its kind.
    InvalidScalarWidth,
    /// The module uses a feature whose capability is not enabled.
    MissingCapability,
    /// A matrix component type is not floating point.
    MatrixElementNotFloat,
    /// An atomic component is not a supported integer scalar.
    InvalidAtomicScalar,
    /// A pointer base is not a storable data type.
    InvalidPointerBase,
    /// A pointer to an unsized type is not in the `storage` address space.
    PointerToUnsized,
    /// A pointer is in an address space that cannot have pointers (`handle`).
    InvalidPointerSpace,
    /// Storage access bits are unknown, empty, write-only, or `ATOMIC`
    /// without read/write.
    InvalidStorageAccess,
    /// An array element type is not a `data` + `sized` type.
    InvalidArrayBase,
    /// A constant or pending array size is invalid (zero, non-integer
    /// override, or missing override).
    InvalidArraySize,
    /// An array stride is zero, not a multiple of the element alignment, or
    /// smaller than the element size.
    InvalidArrayStride,
    /// A runtime-sized array is not the last member of a struct or is used
    /// where only a sized type is allowed.
    InvalidDynamicArrayPosition,
    /// A structure has no members.
    EmptyStruct,
    /// A structure member type is not a storable data type.
    InvalidStructMember,
    /// A member alignment is zero, not a power of two, or below the natural
    /// alignment of the member type.
    StructMemberAlignment,
    /// A member size does not cover the representation of the member type.
    StructMemberSize,
    /// A member offset overlaps the previous member or is not aligned to the
    /// member alignment.
    StructMemberOverlap,
    /// A member extends beyond the declared total size of the structure.
    StructMemberOutOfBounds,
    /// A type's size exceeds `ValidationOptions::max_type_size`.
    TypeTooLarge,
    /// A by-value type cycle exists (a struct/array contains itself).
    CyclicType,
    /// A dimension/arrayed/class combination of an image is not supported.
    UnsupportedImageType,
    /// An image class or texel kind is not valid in context.
    InvalidImageClass,
    /// A binding array has an invalid element type or size.
    InvalidBindingArrayBase,

    // -- expressions ------------------------------------------------------
    /// A function-only expression variant appears in the global expression
    /// arena.
    ExpressionNotAllowedInGlobal,
    /// An expression operand has an arena index greater than or equal to its
    /// user.
    ExpressionOperandOutOfOrder,
    /// A generic operand (pointer/base/index/value) has the wrong shape for
    /// the expression variant.
    InvalidExpressionOperand,
    /// The operand of a unary operator has an invalid type.
    InvalidUnaryOperand,
    /// The operands of a binary operator have invalid or mismatched types.
    InvalidBinaryOperand,
    /// `select` has mismatched value types or a non-boolean condition.
    InvalidSelectOperand,
    /// `splat` was applied to a non-scalar value.
    InvalidSplatOperand,
    /// `swizzle` was applied to a non-vector value.
    InvalidSwizzleOperand,
    /// A swizzle component is out of range of the source vector.
    InvalidSwizzleComponent,
    /// The base of an `access`/`access_index` is not indexable.
    InvalidAccessBase,
    /// The dynamic index of an `access` is not an integer scalar.
    InvalidAccessIndexType,
    /// A static index is outside the indexed composite.
    AccessOutOfBounds,
    /// A literal dynamic index is negative.
    NegativeAccessIndex,
    /// `load` was applied to a non-pointer or to an unsized/ray-query value.
    InvalidLoadOperand,
    /// `compose` targets a non-composite type or a non-constructible type.
    InvalidComposeType,
    /// `compose` has the wrong number of components.
    ComposeComponentCount,
    /// A `compose` component does not have the component type of the target.
    ComposeComponentType,
    /// `zero_value` targets a type that is not constructible.
    InvalidZeroValueType,
    /// `bitcast` source or target is not a same-byte-width numeric scalar or
    /// vector.
    InvalidBitcastType,
    /// `as` has a source or target type that cannot be converted.
    InvalidCastOperand,
    /// `function_argument` indexes past the end of `Function::arguments`.
    InvalidFunctionArgument,
    /// `array_length` was applied to something that is not a pointer to a
    /// runtime-sized array.
    InvalidArrayLengthOperand,
    /// A math builtin has the wrong argument count or operand types, or is
    /// not representable in this IR (`modf`/`frexp`).
    InvalidMathCall,
    /// A relational builtin (`all`/`any`/`isNan`/`isInf`) has a wrong
    /// operand.
    InvalidRelationalOperand,
    /// `derivative` has a non-float or too-narrow operand.
    InvalidDerivativeOperand,
    /// An image operand is missing, is not an image/sampler, or has the
    /// wrong image class.
    InvalidImageOperand,
    /// An image operation has an invalid coordinate/array-index/level/sample/
    /// texture-store value or combinations of optional operands.
    InvalidImageOperation,
    /// A call-result expression is invalid (callee missing a result, or
    /// wrong pairing).
    InvalidCallResult,
    /// An `AtomicResult`'s type does not match its `comparison` flag.
    InvalidAtomicResultType,
    /// A `WorkGroupUniformLoadResult`'s type is not constructible.
    InvalidWorkGroupUniformLoadResultType,
    /// A floating-point literal is NaN or infinite.
    LiteralNotFinite,
    /// An abstract numeric literal appears in a validated module.
    AbstractLiteral,

    // -- constants / overrides / globals -----------------------------------
    /// A constant's type is not constructible.
    InvalidConstantType,
    /// A constant initializer is not a constant expression (it depends on an
    /// override).
    ConstantInitializerNotConst,
    /// A constant initializer's type does not match `Constant::ty`.
    ConstantInitializerTypeMismatch,
    /// An override's type is not a concrete scalar.
    InvalidOverrideType,
    /// An override initializer's type does not match `Override::ty`.
    OverrideInitializerTypeMismatch,
    /// Two overrides carry the same `@id`.
    DuplicateOverrideId,
    /// An override has no default initializer while
    /// `require_override_initializers` is set.
    OverrideMissingInitializer,
    /// A constant/override initializer dependency cycle exists.
    CyclicInitializer,
    /// A global variable is in the `function` address space (or an invalid
    /// space).
    InvalidGlobalVariableSpace,
    /// A global variable's type is not valid in its address space.
    GlobalVariableInvalidType,
    /// A uniform/storage/handle global variable has no `@group`/`@binding`.
    GlobalVariableBindingMissing,
    /// A private/workgroup global variable carries a `@group`/`@binding`.
    GlobalVariableBindingUnexpected,
    /// A global variable has an initializer in an address space that does
    /// not allow one (only `private` does).
    GlobalVariableInitNotAllowed,
    /// A global initializer is not a constant/override expression.
    GlobalVariableInitNotConst,
    /// A global initializer's type does not match `GlobalVariable::ty`.
    GlobalVariableInitTypeMismatch,
    /// A memory decoration is unknown, used outside storage, or requires a
    /// missing capability.
    InvalidMemoryDecorations,

    // -- functions ---------------------------------------------------------
    /// A function argument's type cannot be passed into a function.
    InvalidArgumentType,
    /// A pointer argument is in an address space other than `function` or
    /// `private`.
    ArgumentPointerSpace,
    /// A non-entry-point function has a binding on an argument.
    UnexpectedArgumentBinding,
    /// A function result type is not constructible.
    InvalidResultType,
    /// A non-entry-point function has a binding on its result.
    UnexpectedResultBinding,
    /// A local variable's type is not constructible.
    InvalidLocalVariableType,
    /// A local variable initializer's type does not match the variable.
    LocalInitializerTypeMismatch,
    /// A local variable initializer is not a constant or override
    /// expression.
    LocalInitializerNotConst,
    /// A ray-query local variable has an initializer.
    RayQueryLocalInitializer,
    /// A named-expression handle is out of range or its name is empty.
    InvalidNamedExpression,
    /// Two named expressions share a name or an expression is named twice.
    DuplicateNamedExpression,

    // -- statements --------------------------------------------------------
    /// A statement operand handle is invalid (out of range).
    InvalidStatementOperand,
    /// An `if` condition is not a boolean scalar.
    InvalidIfCondition,
    /// A `switch` selector is not an integer scalar.
    InvalidSwitchSelector,
    /// A `switch` case value does not match the selector's signedness.
    SwitchCaseTypeMismatch,
    /// Two `switch` cases have the same value.
    DuplicateSwitchCase,
    /// A `switch` has no `default` case.
    MissingSwitchDefault,
    /// A `switch` has more than one `default` case.
    MultipleSwitchDefault,
    /// The last `switch` case sets `fall_through`.
    SwitchFallThroughOnLastCase,
    /// `loop::break_if` is not a boolean scalar.
    InvalidLoopBreakCondition,
    /// `break` appears outside a loop/switch, or directly in a continuing
    /// block.
    BreakOutsideLoopOrSwitch,
    /// `continue` appears outside a loop or in a continuing block.
    ContinueOutsideLoop,
    /// `return` appears in a continuing block.
    InvalidReturnSpot,
    /// A `return` statement's value does not match the function's result
    /// (including `return;` in a value-returning function and `return x;` in
    /// a void function).
    ReturnTypeMismatch,
    /// A `store` destination is not a writable non-atomic pointer to a sized
    /// value.
    InvalidStorePointer,
    /// A `store` writes through a read-only address space/access.
    StoreToReadOnly,
    /// A `store` writes directly to an `atomic<T>` pointer (use `atomic`).
    StoreToAtomic,
    /// A `store` value type does not match the pointer's pointee type.
    StoreTypeMismatch,
    /// An `image_store` has invalid operands (image class/access,
    /// coordinate, array index or value type).
    InvalidImageStore,
    /// An `atomic` statement has invalid operands or result expression.
    InvalidAtomicStatement,
    /// A barrier has unknown flag bits.
    InvalidBarrier,
    /// A `workgroup_uniform_load` has invalid operands/result.
    InvalidWorkGroupUniformLoad,
    /// A call has an invalid callee/argument/result combination.
    InvalidCall,
    /// A call passes the wrong number of arguments.
    CallArgumentCount,
    /// A call argument's type does not match the callee's parameter.
    CallArgumentTypeMismatch,
    /// The `result` of a call is not the matching `CallResult` expression
    /// (or a value-returning call has no result).
    CallResultMismatch,
    /// A `CallResult`/`AtomicResult`/`WorkGroupUniformLoadResult` expression
    /// is not paired with any statement.
    ResultExpressionUnused,
    /// A result expression is referenced by more than one statement.
    ResultExpressionMultipleUses,

    // -- call graph --------------------------------------------------------
    /// The module function call graph contains a cycle.
    RecursiveCall,

    // -- entry points ------------------------------------------------------
    /// An entry point name is empty.
    InvalidEntryPointName,
    /// Two entry points have the same `(name, stage)` pair.
    EntryPointConflict,
    /// An entry point's function name also appears among the helper
    /// functions in `Module::functions`.
    EntryPointFunctionInFunctions,
    /// A vertex/fragment entry point has a non-zero workgroup size or
    /// workgroup-size overrides.
    UnexpectedWorkgroupSize,
    /// A compute workgroup size is zero, too large, or its product exceeds
    /// the configured maximum.
    WorkgroupSizeOutOfRange,
    /// A `workgroup_size_overrides` entry is invalid (not an integer scalar
    /// override expression, or missing for a zero dimension).
    InvalidWorkgroupSizeOverride,
    /// An entry point argument/result has no binding and is not a struct
    /// whose members are all bound.
    MissingBinding,
    /// An IO struct member has no binding.
    StructMemberMissingBinding,
    /// An entry-point IO type cannot be used for a `@location` binding.
    NotIOShareableType,
    /// A built-in is not available in this stage and direction.
    InvalidBuiltInStage,
    /// A built-in's type does not match its required type.
    InvalidBuiltInType,
    /// A built-in appears more than once in the same direction.
    DuplicateBuiltIn,
    /// An interpolation/sampling qualifier is invalid (missing
    /// interpolation for sampling, wrong combination, integer without flat,
    /// per-vertex shape).
    InvalidInterpolation,
    /// Two IO bindings use the same `@location` in the same direction.
    BindingCollision,
    /// `@blend_src` is invalid or on a non-struct-member binding.
    InvalidBlendSrc,
    /// A location binding is used in a stage that does not allow it (compute
    /// inputs).
    InvalidBindingForStage,
    /// A vertex entry point has no `@builtin(position)` output.
    MissingVertexOutputPosition,
    /// A compute entry point returns a value.
    UnexpectedComputeShaderResult,
    /// The entry point uses an operation that is forbidden at its stage
    /// (kill/derivative/implicit LOD outside fragment; barriers or
    /// workgroup-uniform load outside compute).
    ForbiddenStageOperation,
    /// Two global variables used by one entry point share the same
    /// `@group`/`@binding`.
    EntryPointBindingCollision,
}

/// Structured location of a [`ValidationError`].
///
/// All fields are optional; the validator fills the ones that identify the
/// entity it was checking when the rule failed. `u32` handles are stored
/// (rather than the newtypes) so a context is cheap to construct, compare and
/// print. `statement_path` is the path of statement indices from the function
/// body: `[1, 0]` is the first statement of a block that is the second
/// statement of the top-level body.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValidationContext {
    /// The module directive being validated (index into
    /// [`Module::directives`]).
    pub directive_index: Option<u32>,
    /// The type being validated (or the offending type handle).
    pub type_handle: Option<u32>,
    /// The constant being validated.
    pub constant_handle: Option<u32>,
    /// The override being validated.
    pub override_handle: Option<u32>,
    /// The global variable being validated.
    pub global_variable_handle: Option<u32>,
    /// The module helper function being validated (if any).
    pub function_handle: Option<u32>,
    /// The index of the entry point being validated (if any).
    pub entry_point: Option<u32>,
    /// The name of the entry point being validated (if any).
    pub entry_point_name: Option<String>,
    /// The expression being validated (or the offending expression of a
    /// statement).
    pub expression_handle: Option<u32>,
    /// A second expression operand related to the error (the bad operand, the
    /// call result, ...).
    pub operand_handle: Option<u32>,
    /// The local variable being validated.
    pub local_variable_handle: Option<u32>,
    /// The function argument index being validated.
    pub argument_index: Option<u32>,
    /// The structure member index being validated.
    pub member_index: Option<u32>,
    /// Path of statement indices inside the function body.
    pub statement_path: Vec<u32>,
}

impl ValidationContext {
    /// An empty context.
    pub fn new() -> ValidationContext {
        ValidationContext::default()
    }

    /// Set `directive_index`.
    pub fn with_directive_index(mut self, index: u32) -> ValidationContext {
        self.directive_index = Some(index);
        self
    }

    /// Set `type_handle`.
    pub fn with_type(mut self, handle: TypeHandle) -> ValidationContext {
        self.type_handle = Some(handle.raw());
        self
    }

    /// Set `constant_handle`.
    pub fn with_constant(mut self, handle: ConstantHandle) -> ValidationContext {
        self.constant_handle = Some(handle.raw());
        self
    }

    /// Set `override_handle`.
    pub fn with_override(mut self, handle: OverrideHandle) -> ValidationContext {
        self.override_handle = Some(handle.raw());
        self
    }

    /// Set `global_variable_handle`.
    pub fn with_global_variable(mut self, handle: GlobalVariableHandle) -> ValidationContext {
        self.global_variable_handle = Some(handle.raw());
        self
    }

    /// Set `function_handle`.
    pub fn with_function(mut self, handle: FunctionHandle) -> ValidationContext {
        self.function_handle = Some(handle.raw());
        self
    }

    /// Set `entry_point` and `entry_point_name`.
    pub fn with_entry_point(mut self, index: u32, name: &str) -> ValidationContext {
        self.entry_point = Some(index);
        self.entry_point_name = Some(copy_text(name));
        self
    }

    /// Set `expression_handle`.
    pub fn with_expression(mut self, handle: ExpressionHandle) -> ValidationContext {
        self.expression_handle = Some(handle.raw());
        self
    }

    /// Set `operand_handle`.
    pub fn with_operand(mut self, handle: ExpressionHandle) -> ValidationContext {
        self.operand_handle = Some(handle.raw());
        self
    }

    /// Set `local_variable_handle`.
    pub fn with_local_variable(mut self, handle: LocalVariableHandle) -> ValidationContext {
        self.local_variable_handle = Some(handle.raw());
        self
    }

    /// Set `argument_index`.
    pub fn with_argument_index(mut self, index: u32) -> ValidationContext {
        self.argument_index = Some(index);
        self
    }

    /// Set `member_index`.
    pub fn with_member_index(mut self, index: u32) -> ValidationContext {
        self.member_index = Some(index);
        self
    }

    /// Set `statement_path`.
    pub fn with_statement_path(mut self, path: &[u32]) -> ValidationContext {
        self.statement_path.clear();
        let mut i = 0;
        while i < path.len() {
            self.statement_path.push(path[i]);
            i += 1;
        }
        self
    }

    /// Whether the context identifies `handle` as its expression.
    pub fn is_expression(&self, handle: ExpressionHandle) -> bool {
        match self.expression_handle {
            Some(value) => value == handle.raw(),
            None => false,
        }
    }
}

/// A validation failure: a machine-matchable [`ValidationErrorKind`], a
/// human-readable message and a structured [`ValidationContext`].
///
/// Like the other error types in this crate it does not implement `Display`
/// or `std::error::Error` (Rattle-friendly); use [`ValidationError::message`]
/// and the public fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationError {
    /// The category of the failed rule.
    pub kind: ValidationErrorKind,
    /// A human-readable description (never empty).
    pub message: String,
    /// Where the error occurred.
    pub context: ValidationContext,
}

impl ValidationError {
    /// Build an error from a kind, message and context.
    pub fn new(
        kind: ValidationErrorKind,
        message: &str,
        context: ValidationContext,
    ) -> ValidationError {
        ValidationError {
            kind,
            message: copy_text(message),
            context,
        }
    }

    /// The human-readable message.
    pub fn message(&self) -> &str {
        self.message.as_str()
    }

    /// The category of the failed rule.
    pub fn kind(&self) -> ValidationErrorKind {
        self.kind
    }

    /// The error location.
    pub fn context(&self) -> &ValidationContext {
        &self.context
    }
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
        append_u32(out, (value >> 32) as u32);
        append_u32(out, (value & 0xffff_ffff) as u32);
    } else {
        append_u32(out, value as u32);
    }
}

/// Build a message from a prefix and a handle number, e.g. `"type 3 ..."`.
fn message_with_u32(prefix: &str, value: u32, suffix: &str) -> String {
    let mut out = String::new();
    out.push_str(prefix);
    append_u32(&mut out, value);
    out.push_str(suffix);
    out
}

/// Build a message from a prefix and a usize, e.g. `"argument 2 ..."`.
fn message_with_usize(prefix: &str, value: usize, suffix: &str) -> String {
    let mut out = String::new();
    out.push_str(prefix);
    append_usize(&mut out, value);
    out.push_str(suffix);
    out
}

/// A validation error with an empty context; callers add the location.
fn kind_error(kind: ValidationErrorKind, message: &str, context: ValidationContext) -> ValidationError {
    ValidationError::new(kind, message, context)
}

fn is_power_of_two_u32(value: u32) -> bool {
    value != 0 && (value & (value - 1)) == 0
}

/// Smallest power of two that is at least `value` (saturating at 2^31).
fn round_up_power_of_two(value: u64) -> u64 {
    if value <= 1 {
        return 1;
    }
    let mut p: u64 = 1;
    while p < value && p < 0x8000_0000 {
        p = p << 1;
    }
    p
}

/// Round `value` up to the next multiple of `align` (`align` must be non-zero).
fn round_up_to(value: u64, align: u64) -> u64 {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

// ===========================================================================
// Internal type information
// ===========================================================================

/// Per-type classification and layout computed by the type pass.
#[derive(Clone, Copy, Debug)]
struct TypeInfo {
    flags: TypeFlags,
    layout: TypeLayout,
}

impl TypeInfo {
    fn dummy() -> TypeInfo {
        TypeInfo {
            flags: TypeFlags::NONE,
            layout: TypeLayout {
                align: 1,
                size: None,
            },
        }
    }
}

impl TypeFlags {
    /// No flag.
    pub const NONE: TypeFlags = TypeFlags(0);
}

/// A scalar error produced by [`check_scalar`].
enum ScalarProblem {
    Abstract,
    Width,
    Missing(Capabilities),
}

/// Check a scalar's kind/width and capability requirements.
fn check_scalar(scalar: Scalar, capabilities: Capabilities) -> Result<(), ScalarProblem> {
    match scalar.kind {
        ScalarKind::Bool => {
            if scalar.width == 1 {
                Ok(())
            } else {
                Err(ScalarProblem::Width)
            }
        }
        ScalarKind::Sint | ScalarKind::Uint => match scalar.width {
            4 => Ok(()),
            2 => {
                if capabilities.contains(Capabilities::INT16) {
                    Ok(())
                } else {
                    Err(ScalarProblem::Missing(Capabilities::INT16))
                }
            }
            8 => {
                if capabilities.contains(Capabilities::INT64) {
                    Ok(())
                } else {
                    Err(ScalarProblem::Missing(Capabilities::INT64))
                }
            }
            _ => Err(ScalarProblem::Width),
        },
        ScalarKind::Float => match scalar.width {
            4 => Ok(()),
            2 => {
                if capabilities.contains(Capabilities::FLOAT16) {
                    Ok(())
                } else {
                    Err(ScalarProblem::Missing(Capabilities::FLOAT16))
                }
            }
            8 => {
                if capabilities.contains(Capabilities::FLOAT64) {
                    Ok(())
                } else {
                    Err(ScalarProblem::Missing(Capabilities::FLOAT64))
                }
            }
            _ => Err(ScalarProblem::Width),
        },
        ScalarKind::AbstractInt | ScalarKind::AbstractFloat => Err(ScalarProblem::Abstract),
    }
}

/// Turn a [`ScalarProblem`] into a [`ValidationError`] at `context`.
fn scalar_problem_error(problem: ScalarProblem, context: ValidationContext) -> ValidationError {
    match problem {
        ScalarProblem::Abstract => ValidationError::new(
            ValidationErrorKind::AbstractScalar,
            "abstract numeric scalars are only allowed before concretization and are invalid in a validated module",
            context,
        ),
        ScalarProblem::Width => ValidationError::new(
            ValidationErrorKind::InvalidScalarWidth,
            "scalar width does not match its kind (bool is 1 byte; integers/floats are 2, 4 or 8 bytes)",
            context,
        ),
        ScalarProblem::Missing(cap) => {
            let message = capability_message(cap, "this scalar width");
            ValidationError::new(
                ValidationErrorKind::MissingCapability,
                message.as_str(),
                context,
            )
        }
    }
}

fn capability_message(cap: Capabilities, what: &str) -> String {
    let mut out = String::new();
    out.push_str("the module uses ");
    out.push_str(what);
    out.push_str(" but capability ");
    out.push_str(capability_name(cap));
    out.push_str(" is not enabled");
    out
}

fn capability_name(cap: Capabilities) -> &'static str {
    if cap == Capabilities::FLOAT16 {
        return "FLOAT16";
    }
    if cap == Capabilities::FLOAT64 {
        return "FLOAT64";
    }
    if cap == Capabilities::INT16 {
        return "INT16";
    }
    if cap == Capabilities::INT64 {
        return "INT64";
    }
    if cap == Capabilities::CLIP_DISTANCES {
        return "CLIP_DISTANCES";
    }
    if cap == Capabilities::CULL_DISTANCE {
        return "CULL_DISTANCE";
    }
    if cap == Capabilities::PRIMITIVE_INDEX {
        return "PRIMITIVE_INDEX";
    }
    if cap == Capabilities::MULTISAMPLED_SHADING {
        return "MULTISAMPLED_SHADING";
    }
    if cap == Capabilities::DUAL_SOURCE_BLENDING {
        return "DUAL_SOURCE_BLENDING";
    }
    if cap == Capabilities::CUBE_ARRAY_TEXTURES {
        return "CUBE_ARRAY_TEXTURES";
    }
    if cap == Capabilities::TEXTURE_EXTERNAL {
        return "TEXTURE_EXTERNAL";
    }
    if cap == Capabilities::RAY_QUERY {
        return "RAY_QUERY";
    }
    if cap == Capabilities::RAY_HIT_VERTEX_POSITION {
        return "RAY_HIT_VERTEX_POSITION";
    }
    if cap == Capabilities::BINDING_ARRAY {
        return "BINDING_ARRAY";
    }
    if cap == Capabilities::STORAGE_TEXTURE_16BIT_NORM_FORMATS {
        return "STORAGE_TEXTURE_16BIT_NORM_FORMATS";
    }
    if cap == Capabilities::MEMORY_DECORATION_COHERENT {
        return "MEMORY_DECORATION_COHERENT";
    }
    if cap == Capabilities::MEMORY_DECORATION_VOLATILE {
        return "MEMORY_DECORATION_VOLATILE";
    }
    if cap == Capabilities::PER_VERTEX {
        return "PER_VERTEX";
    }
    if cap == Capabilities::LINEAR_INDEXING {
        return "LINEAR_INDEXING";
    }
    if cap == Capabilities::SUBGROUP {
        return "SUBGROUP";
    }
    "an extension capability"
}

fn require_capability(
    options: &ValidationOptions,
    required: Capabilities,
    context: ValidationContext,
    what: &str,
) -> Result<(), ValidationError> {
    if options.capabilities.contains(required) {
        Ok(())
    } else {
        Err(ValidationError::new(
            ValidationErrorKind::MissingCapability,
            &capability_message(required, what),
            context,
        ))
    }
}

/// Natural alignment and size of a scalar (bool width 1 included).
fn scalar_layout(scalar: Scalar) -> (u32, u32) {
    let width = scalar.width as u32;
    (width, width)
}

/// Natural alignment and size of a vector. Vectors are aligned to the next
/// power of two of their byte size (so `vec3<f32>` has size 12, alignment 16).
fn vector_layout(size: VectorSize, scalar: Scalar) -> (u32, u32) {
    let total = (size.count() as u64) * (scalar.width as u64);
    let align = round_up_power_of_two(total);
    let align32 = if align > 0xffff_ffff { 0xffff_ffff } else { align as u32 };
    (align32, total as u32)
}

/// Natural alignment and size of a column-major matrix.
fn matrix_layout(columns: VectorSize, rows: VectorSize, scalar: Scalar) -> (u32, u32) {
    let column_size = (rows.count() as u64) * (scalar.width as u64);
    let column_align = round_up_power_of_two(column_size);
    let column_stride = round_up_to(column_size, column_align);
    let total = column_stride * (columns.count() as u64);
    let align32 = if column_align > 0xffff_ffff {
        0xffff_ffff
    } else {
        column_align as u32
    };
    (align32, total as u32)
}

/// The scalar kind of the texel of a storage texture format.
fn storage_format_scalar_kind(format: StorageFormat) -> ScalarKind {
    match format {
        StorageFormat::R8Uint
        | StorageFormat::Rg8Uint
        | StorageFormat::R16Uint
        | StorageFormat::Rg16Uint
        | StorageFormat::R32Uint
        | StorageFormat::Rg32Uint
        | StorageFormat::Rgba8Uint
        | StorageFormat::Rgb10a2Uint
        | StorageFormat::Rgba16Uint
        | StorageFormat::Rgba32Uint
        | StorageFormat::R64Uint => ScalarKind::Uint,
        StorageFormat::R8Sint
        | StorageFormat::Rg8Sint
        | StorageFormat::R16Sint
        | StorageFormat::Rg16Sint
        | StorageFormat::R32Sint
        | StorageFormat::Rg32Sint
        | StorageFormat::Rgba8Sint
        | StorageFormat::Rgba16Sint
        | StorageFormat::Rgba32Sint => ScalarKind::Sint,
        _ => ScalarKind::Float,
    }
}

fn is_16bit_norm_storage_format(format: StorageFormat) -> bool {
    match format {
        StorageFormat::R16Unorm
        | StorageFormat::R16Snorm
        | StorageFormat::Rg16Unorm
        | StorageFormat::Rg16Snorm
        | StorageFormat::Rgba16Unorm
        | StorageFormat::Rgba16Snorm => true,
        _ => false,
    }
}

/// Validate the bits of a `StorageAccess` value.
///
/// `is_image` allows write-only access (`texture_storage_2d<F, write>`);
/// storage buffers reject write-only access as naga does. `ATOMIC` requires
/// both `LOAD` and `STORE` in both cases.
fn validate_storage_access(
    access: StorageAccess,
    is_image: bool,
    context: &ValidationContext,
) -> Result<(), ValidationError> {
    let known: u32 = StorageAccess::LOAD.union(StorageAccess::STORE).union(StorageAccess::ATOMIC).0;
    if (access.0 & !known) != 0 {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidStorageAccess,
            "storage access contains unknown bits",
            context.clone(),
        ));
    }
    if access.is_empty() {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidStorageAccess,
            "storage access must have at least one of LOAD, STORE or ATOMIC",
            context.clone(),
        ));
    }
    if !is_image && access.contains(StorageAccess::STORE) && !access.contains(StorageAccess::LOAD) {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidStorageAccess,
            "write-only storage buffers are not supported: storage access with STORE must also include LOAD",
            context.clone(),
        ));
    }
    if access.contains(StorageAccess::ATOMIC)
        && !access.contains(StorageAccess::LOAD.union(StorageAccess::STORE))
    {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidStorageAccess,
            "ATOMIC storage access requires both LOAD and STORE",
            context.clone(),
        ));
    }
    Ok(())
}

/// Validate a type handle used by an `ArraySize::Pending` or
/// `workgroup_size_overrides` reference: it must name an override with an
/// integer scalar type.
fn validate_size_override(
    module: &Module,
    size_override: OverrideHandle,
    context: &ValidationContext,
) -> Result<(), ValidationError> {
    let ctx = context.clone().with_override(size_override);
    let info = match module.overrides.get(size_override.index()) {
        Some(value) => value,
        None => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "array size/override handle is out of range of module.overrides",
                ctx,
            ))
        }
    };
    let ty = match module.type_inner(info.ty) {
        Some(value) => value,
        None => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidArraySize,
                "array size override has a type handle that is out of range",
                ctx,
            ))
        }
    };
    match ty {
        TypeInner::Scalar(scalar) if scalar.kind == ScalarKind::Sint || scalar.kind == ScalarKind::Uint => Ok(()),
        _ => Err(ValidationError::new(
            ValidationErrorKind::InvalidArraySize,
            "array size override must have an integer scalar type",
            ctx,
        )),
    }
}

fn type_info_at(infos: &Vec<Option<TypeInfo>>, handle: TypeHandle) -> Option<TypeInfo> {
    match infos.get(handle.index()) {
        Some(Some(info)) => Some(*info),
        _ => None,
    }
}

// ===========================================================================
// Type arena validation
// ===========================================================================

/// Validate the whole type arena. Returns one [`TypeInfo`] per type in arena
/// order; types may refer to later handles, so validation is depth-first with
/// a visiting marker for cycle detection.
fn validate_type_arena(
    module: &Module,
    options: &ValidationOptions,
) -> Result<Vec<TypeInfo>, ValidationError> {
    let count = module.types.len();
    let mut infos: Vec<Option<TypeInfo>> = Vec::new();
    let mut states: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < count {
        infos.push(None);
        states.push(0);
        i += 1;
    }
    i = 0;
    while i < count {
        if states[i] == 0 {
            validate_type_at(module, options, &mut infos, &mut states, TypeHandle::new(i as u32))?;
        }
        i += 1;
    }
    let mut result: Vec<TypeInfo> = Vec::new();
    i = 0;
    while i < count {
        match infos.get(i) {
            Some(Some(info)) => result.push(*info),
            _ => result.push(TypeInfo::dummy()),
        }
        i += 1;
    }
    Ok(result)
}

fn validate_type_at(
    module: &Module,
    options: &ValidationOptions,
    infos: &mut Vec<Option<TypeInfo>>,
    states: &mut Vec<u8>,
    handle: TypeHandle,
) -> Result<(), ValidationError> {
    let index = handle.index();
    let ctx = ValidationContext::new().with_type(handle);
    if index >= states.len() {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidHandle,
            "type handle is out of range of module.types",
            ctx,
        ));
    }
    match states[index] {
        2 => return Ok(()),
        1 => {
            return Err(ValidationError::new(
                ValidationErrorKind::CyclicType,
                "by-value type cycle: this type contains itself",
                ctx,
            ))
        }
        _ => {}
    }
    states[index] = 1;

    let ty = match module.types.get(index) {
        Some(value) => value,
        None => {
            states[index] = 0;
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "type handle is out of range of module.types",
                ctx,
            ));
        }
    };

    let info = match &ty.inner {
        TypeInner::Scalar(scalar) => {
            match check_scalar(*scalar, options.capabilities) {
                Ok(()) => {}
                Err(problem) => return Err(scalar_problem_error(problem, ctx)),
            }
            let (align, size) = scalar_layout(*scalar);
            let mut flags = TypeFlags::DATA
                .union(TypeFlags::SIZED)
                .union(TypeFlags::CONSTRUCTIBLE)
                .union(TypeFlags::ARGUMENT);
            if scalar.is_numeric() {
                flags = flags.union(TypeFlags::HOST_SHAREABLE).union(TypeFlags::IO_SHAREABLE);
            }
            TypeInfo {
                flags,
                layout: TypeLayout {
                    align,
                    size: Some(size),
                },
            }
        }
        TypeInner::Vector { size, scalar } => {
            match check_scalar(*scalar, options.capabilities) {
                Ok(()) => {}
                Err(problem) => return Err(scalar_problem_error(problem, ctx)),
            }
            let (align, byte_size) = vector_layout(*size, *scalar);
            let mut flags = TypeFlags::DATA
                .union(TypeFlags::SIZED)
                .union(TypeFlags::CONSTRUCTIBLE)
                .union(TypeFlags::ARGUMENT);
            if scalar.is_numeric() {
                flags = flags.union(TypeFlags::HOST_SHAREABLE).union(TypeFlags::IO_SHAREABLE);
            }
            match size_limit(byte_size as u64, options) {
                Ok(_) => {}
                Err(message) => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::TypeTooLarge,
                        message.as_str(),
                        ctx,
                    ))
                }
            }
            TypeInfo {
                flags,
                layout: TypeLayout {
                    align,
                    size: Some(byte_size),
                },
            }
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            if scalar.kind != ScalarKind::Float {
                return Err(ValidationError::new(
                    ValidationErrorKind::MatrixElementNotFloat,
                    "matrix elements must be floating-point scalars",
                    ctx,
                ));
            }
            match check_scalar(*scalar, options.capabilities) {
                Ok(()) => {}
                Err(problem) => return Err(scalar_problem_error(problem, ctx)),
            }
            let (align, byte_size) = matrix_layout(*columns, *rows, *scalar);
            match size_limit(byte_size as u64, options) {
                Ok(_) => {}
                Err(message) => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::TypeTooLarge,
                        message.as_str(),
                        ctx,
                    ))
                }
            }
            TypeInfo {
                flags: TypeFlags::DATA
                    .union(TypeFlags::SIZED)
                    .union(TypeFlags::CONSTRUCTIBLE)
                    .union(TypeFlags::HOST_SHAREABLE)
                    .union(TypeFlags::ARGUMENT),
                layout: TypeLayout {
                    align,
                    size: Some(byte_size),
                },
            }
        }
        TypeInner::Atomic(scalar) => {
            let kind_ok = scalar.kind == ScalarKind::Sint || scalar.kind == ScalarKind::Uint;
            let width_ok = scalar.width == 4 || scalar.width == 8;
            if !kind_ok || !width_ok {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidAtomicScalar,
                    "atom(ic) component must be a 32-bit or 64-bit integer scalar (floating-point atomics are not supported)",
                    ctx,
                ));
            }
            if scalar.width == 8 {
                require_capability(options, Capabilities::INT64, ctx.clone(), "a 64-bit atomic")?;
            }
            let (align, size) = scalar_layout(*scalar);
            TypeInfo {
                flags: TypeFlags::DATA
                    .union(TypeFlags::SIZED)
                    .union(TypeFlags::HOST_SHAREABLE),
                layout: TypeLayout {
                    align,
                    size: Some(size),
                },
            }
        }
        TypeInner::Pointer { base, space } => {
            if base.index() >= module.types.len() {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidHandle,
                    "pointer base type handle is out of range of module.types",
                    ctx.clone().with_type(*base),
                ));
            }
            validate_type_at(module, options, infos, states, *base)?;
            let base_info = match type_info_at(infos, *base) {
                Some(value) => value,
                None => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidPointerBase,
                        "pointer base type is not a known data type",
                        ctx,
                    ))
                }
            };
            if !base_info.flags.contains(TypeFlags::DATA) {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidPointerBase,
                    "pointer base must be a data type (scalar, vector, matrix, atomic, array or struct)",
                    ctx,
                ));
            }
            match space {
                AddressSpace::Function | AddressSpace::Private | AddressSpace::WorkGroup
                | AddressSpace::Uniform => {}
                AddressSpace::Storage { access } => {
                    validate_storage_access(*access, false, &ctx)?;
                }
                AddressSpace::Handle => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidPointerSpace,
                        "pointers in the handle address space are not valid",
                        ctx,
                    ))
                }
            }
            if !base_info.flags.contains(TypeFlags::SIZED) {
                match space {
                    AddressSpace::Storage { .. } => {}
                    _ => {
                        return Err(ValidationError::new(
                            ValidationErrorKind::PointerToUnsized,
                            "a pointer to an unsized type (runtime-sized array or struct ending in one) must be in the storage address space",
                            ctx,
                        ))
                    }
                }
            }
            let mut flags = TypeFlags::SIZED.union(TypeFlags::ARGUMENT);
            match space {
                AddressSpace::Function | AddressSpace::Private => {}
                _ => {
                    flags = TypeFlags::SIZED;
                }
            }
            if base_info.flags.contains(TypeFlags::CONTAINS_OVERRIDE) {
                flags = flags.union(TypeFlags::CONTAINS_OVERRIDE);
            }
            TypeInfo {
                flags,
                layout: TypeLayout {
                    align: 1,
                    size: None,
                },
            }
        }
        TypeInner::Array { base, size, stride } => {
            if base.index() >= module.types.len() {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidHandle,
                    "array base type handle is out of range of module.types",
                    ctx.clone().with_type(*base),
                ));
            }
            validate_type_at(module, options, infos, states, *base)?;
            let base_info = match type_info_at(infos, *base) {
                Some(value) => value,
                None => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidArrayBase,
                        "array base type is not a known data type",
                        ctx,
                    ))
                }
            };
            if !base_info
                .flags
                .contains(TypeFlags::DATA.union(TypeFlags::SIZED))
            {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidArrayBase,
                    "array element type must be a sized data type (no pointers, handles, atomics of unsized types, or runtime-sized arrays)",
                    ctx,
                ));
            }
            if !base_info.flags.contains(TypeFlags::HOST_SHAREABLE) {
                // A non-host-shareable element (for example bool or a struct
                // containing bool) is still a valid array in function
                // address space; only the host-shareable flag is lost.
            }
            if *stride == 0 || (*stride % base_info.layout.align) != 0 {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidArrayStride,
                    "array stride must be a positive multiple of the element alignment",
                    ctx,
                ));
            }
            match base_info.layout.size {
                Some(base_size) => {
                    if *stride < base_size {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidArrayStride,
                            "array stride must be at least the element size",
                            ctx,
                        ));
                    }
                }
                None => {}
            }
            let mut flags = TypeFlags::DATA;
            let mut byte_size: Option<u32> = None;
            let mut contains_override = base_info.flags.contains(TypeFlags::CONTAINS_OVERRIDE);
            match size {
                ArraySize::Constant(count) => {
                    if *count == 0 {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidArraySize,
                            "a constant array length must be greater than zero",
                            ctx,
                        ));
                    }
                    let total = (*stride as u64) * (*count as u64);
                    match size_limit(total, options) {
                        Ok(value) => {
                            byte_size = Some(value);
                        }
                        Err(message) => {
                            return Err(ValidationError::new(
                                ValidationErrorKind::TypeTooLarge,
                                message.as_str(),
                                ctx,
                            ))
                        }
                    }
                    flags = flags.union(TypeFlags::SIZED);
                    if base_info.flags.contains(TypeFlags::CONSTRUCTIBLE) {
                        flags = flags.union(TypeFlags::CONSTRUCTIBLE);
                    }
                    if base_info.flags.contains(TypeFlags::ARGUMENT) {
                        flags = flags.union(TypeFlags::ARGUMENT);
                    }
                }
                ArraySize::Pending(override_handle) => {
                    validate_size_override(module, *override_handle, &ctx)?;
                    flags = flags.union(TypeFlags::SIZED);
                    if base_info.flags.contains(TypeFlags::ARGUMENT) {
                        flags = flags.union(TypeFlags::ARGUMENT);
                    }
                    contains_override = true;
                }
                ArraySize::Dynamic => {
                    // Not sized, not constructible, not an argument.
                }
            }
            if base_info.flags.contains(TypeFlags::HOST_SHAREABLE) {
                flags = flags.union(TypeFlags::HOST_SHAREABLE);
            }
            if contains_override {
                flags = flags.union(TypeFlags::CONTAINS_OVERRIDE);
            }
            TypeInfo {
                flags,
                layout: TypeLayout {
                    align: base_info.layout.align,
                    size: byte_size,
                },
            }
        }
        TypeInner::Struct { members, size } => {
            if members.is_empty() {
                return Err(ValidationError::new(
                    ValidationErrorKind::EmptyStruct,
                    "a structure type must have at least one member",
                    ctx,
                ));
            }
            let check_layout = options.flags.contains(ValidationFlags::STRUCT_LAYOUTS);
            let mut all_sized = true;
            let mut all_constructible = true;
            let mut all_host_shareable = true;
            let mut all_argument = true;
            let mut contains_override = false;
            let mut max_align: u32 = 1;
            let mut prev_end: u64 = 0;
            let mut previous_was_unsized = false;
            let mut i = 0;
            while i < members.len() {
                let member = &members[i];
                let mctx = ctx.clone().with_member_index(i as u32);
                if member.ty.index() >= module.types.len() {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidHandle,
                        "structure member type handle is out of range of module.types",
                        mctx.with_type(member.ty),
                    ));
                }
                validate_type_at(module, options, infos, states, member.ty)?;
                let member_info = match type_info_at(infos, member.ty) {
                    Some(value) => value,
                    None => {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidStructMember,
                            "structure member type is not a known data type",
                            mctx.with_type(member.ty),
                        ))
                    }
                };
                let member_inner = module.type_inner(member.ty);
                let storable = match member_inner {
                    Some(TypeInner::Scalar(_))
                    | Some(TypeInner::Vector { .. })
                    | Some(TypeInner::Matrix { .. })
                    | Some(TypeInner::Atomic(_))
                    | Some(TypeInner::Array { .. })
                    | Some(TypeInner::Struct { .. }) => true,
                    _ => false,
                };
                if !storable {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidStructMember,
                        "a structure member must be a scalar, vector, matrix, atomic, array or struct type",
                        mctx.with_type(member.ty),
                    ));
                }
                let is_dynamic_array = match member_inner {
                    Some(TypeInner::Array {
                        size: ArraySize::Dynamic,
                        ..
                    }) => true,
                    _ => false,
                };
                let member_unsized = !member_info.flags.contains(TypeFlags::SIZED);
                if previous_was_unsized {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidDynamicArrayPosition,
                        "a runtime-sized array member must be the last member of the structure",
                        mctx,
                    ));
                }
                if member_unsized {
                    if !is_dynamic_array {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidDynamicArrayPosition,
                            "only a runtime-sized array may be an unsized structure member",
                            mctx,
                        ));
                    }
                    if i + 1 != members.len() {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidDynamicArrayPosition,
                            "a runtime-sized array member must be the last member of the structure",
                            mctx,
                        ));
                    }
                    all_sized = false;
                    previous_was_unsized = true;
                }
                if check_layout {
                    if member.align == 0 || !is_power_of_two_u32(member.align) {
                        return Err(ValidationError::new(
                            ValidationErrorKind::StructMemberAlignment,
                            "structure member alignment must be a non-zero power of two",
                            mctx,
                        ));
                    }
                    if member.align < member_info.layout.align {
                        return Err(ValidationError::new(
                            ValidationErrorKind::StructMemberAlignment,
                            "structure member alignment is smaller than the natural alignment of its type",
                            mctx,
                        ));
                    }
                    if (member.offset % member.align) != 0 {
                        return Err(ValidationError::new(
                            ValidationErrorKind::StructMemberAlignment,
                            "structure member offset is not aligned to the member alignment",
                            mctx,
                        ));
                    }
                    if !member_unsized {
                        match member_info.layout.size {
                            Some(natural_size) => {
                                if (member.size as u64) < (natural_size as u64) {
                                    return Err(ValidationError::new(
                                        ValidationErrorKind::StructMemberSize,
                                        "structure member size does not cover the natural size of its type",
                                        mctx,
                                    ));
                                }
                            }
                            None => {}
                        }
                    }
                    if i > 0 && (member.offset as u64) < prev_end {
                        return Err(ValidationError::new(
                            ValidationErrorKind::StructMemberOverlap,
                            "structure member offset overlaps the previous member",
                            mctx,
                        ));
                    }
                    if member_unsized {
                        if (member.offset as u64) > (*size as u64) {
                            return Err(ValidationError::new(
                                ValidationErrorKind::StructMemberOutOfBounds,
                                "a runtime-sized array member starts beyond the structure size",
                                mctx,
                            ));
                        }
                        prev_end = member.offset as u64;
                    } else {
                        let end = (member.offset as u64) + (member.size as u64);
                        if end > (*size as u64) {
                            return Err(ValidationError::new(
                                ValidationErrorKind::StructMemberOutOfBounds,
                                "structure member extends beyond the declared structure size",
                                mctx,
                            ));
                        }
                        prev_end = end;
                    }
                    if member.align > max_align {
                        max_align = member.align;
                    }
                } else {
                    if member.align > max_align {
                        max_align = member.align;
                    }
                    if !member_unsized {
                        prev_end = (member.offset as u64) + (member.size as u64);
                    }
                }
                if !member_info.flags.contains(TypeFlags::CONSTRUCTIBLE) {
                    all_constructible = false;
                }
                if !member_info.flags.contains(TypeFlags::HOST_SHAREABLE) {
                    all_host_shareable = false;
                }
                if !member_info.flags.contains(TypeFlags::ARGUMENT) {
                    all_argument = false;
                }
                if member_info.flags.contains(TypeFlags::CONTAINS_OVERRIDE) {
                    contains_override = true;
                }
                i += 1;
            }
            if *size > options.max_type_size {
                let mut message = String::new();
                message.push_str("structure size ");
                append_u32(&mut message, *size);
                message.push_str(" exceeds the configured maximum type size ");
                append_u32(&mut message, options.max_type_size);
                return Err(ValidationError::new(
                    ValidationErrorKind::TypeTooLarge,
                    message.as_str(),
                    ctx,
                ));
            }
            let mut flags = TypeFlags::DATA;
            if all_sized {
                flags = flags.union(TypeFlags::SIZED);
                if all_constructible {
                    flags = flags.union(TypeFlags::CONSTRUCTIBLE);
                }
            }
            if all_host_shareable {
                flags = flags.union(TypeFlags::HOST_SHAREABLE);
            }
            if all_argument {
                flags = flags.union(TypeFlags::ARGUMENT);
            }
            if contains_override {
                flags = flags.union(TypeFlags::CONTAINS_OVERRIDE);
            }
            TypeInfo {
                flags,
                layout: TypeLayout {
                    align: max_align,
                    size: Some(*size),
                },
            }
        }
        TypeInner::Image {
            dim,
            arrayed,
            class,
        } => {
            if *arrayed && *dim == ImageDimension::D3 {
                return Err(ValidationError::new(
                    ValidationErrorKind::UnsupportedImageType,
                    "3D images cannot be arrayed",
                    ctx,
                ));
            }
            if *arrayed && *dim == ImageDimension::Cube {
                require_capability(
                    options,
                    Capabilities::CUBE_ARRAY_TEXTURES,
                    ctx.clone(),
                    "an arrayed cube image",
                )?;
            }
            match class {
                ImageClass::Sampled { kind, multi: _ } => {
                    let ok = match kind {
                        ScalarKind::Float | ScalarKind::Sint | ScalarKind::Uint => true,
                        _ => false,
                    };
                    if !ok {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidImageClass,
                            "a sampled image texel kind must be Float, Sint or Uint",
                            ctx,
                        ));
                    }
                }
                ImageClass::Depth { multi: _ } => {}
                ImageClass::External => {
                    if *dim != ImageDimension::D2 || *arrayed {
                        return Err(ValidationError::new(
                            ValidationErrorKind::UnsupportedImageType,
                            "an external image must be a non-arrayed 2D image",
                            ctx,
                        ));
                    }
                    require_capability(
                        options,
                        Capabilities::TEXTURE_EXTERNAL,
                        ctx.clone(),
                        "an external texture",
                    )?;
                }
                ImageClass::Storage { format, access } => {
                    validate_storage_access(*access, true, &ctx)?;
                    if is_16bit_norm_storage_format(*format) {
                        require_capability(
                            options,
                            Capabilities::STORAGE_TEXTURE_16BIT_NORM_FORMATS,
                            ctx.clone(),
                            "a 16-bit normalized storage texture format",
                        )?;
                    }
                }
            }
            TypeInfo {
                flags: TypeFlags::ARGUMENT,
                layout: TypeLayout {
                    align: 1,
                    size: None,
                },
            }
        }
        TypeInner::Sampler { comparison: _ } => TypeInfo {
            flags: TypeFlags::ARGUMENT,
            layout: TypeLayout {
                align: 1,
                size: None,
            },
        },
        TypeInner::AccelerationStructure { vertex_return } => {
            require_capability(
                options,
                Capabilities::RAY_QUERY,
                ctx.clone(),
                "an acceleration structure",
            )?;
            if *vertex_return {
                require_capability(
                    options,
                    Capabilities::RAY_HIT_VERTEX_POSITION,
                    ctx.clone(),
                    "a vertex-returning acceleration structure",
                )?;
            }
            TypeInfo {
                flags: TypeFlags::ARGUMENT,
                layout: TypeLayout {
                    align: 1,
                    size: None,
                },
            }
        }
        TypeInner::RayQuery { vertex_return } => {
            require_capability(options, Capabilities::RAY_QUERY, ctx.clone(), "a ray query")?;
            if *vertex_return {
                require_capability(
                    options,
                    Capabilities::RAY_HIT_VERTEX_POSITION,
                    ctx.clone(),
                    "a vertex-returning ray query",
                )?;
            }
            TypeInfo {
                flags: TypeFlags::DATA
                    .union(TypeFlags::SIZED)
                    .union(TypeFlags::CONSTRUCTIBLE),
                layout: TypeLayout {
                    align: 1,
                    size: None,
                },
            }
        }
        TypeInner::BindingArray { base, size } => {
            if base.index() >= module.types.len() {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidHandle,
                    "binding array base type handle is out of range of module.types",
                    ctx.clone().with_type(*base),
                ));
            }
            validate_type_at(module, options, infos, states, *base)?;
            let base_info = match type_info_at(infos, *base) {
                Some(value) => value,
                None => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidBindingArrayBase,
                        "binding array base type is not known",
                        ctx,
                    ))
                }
            };
            require_capability(options, Capabilities::BINDING_ARRAY, ctx.clone(), "a binding array")?;
            let base_inner = module.type_inner(*base);
            let base_ok = match base_inner {
                Some(TypeInner::Image { class, .. }) => match class {
                    ImageClass::External => false,
                    _ => true,
                },
                Some(TypeInner::Sampler { .. }) => true,
                Some(TypeInner::AccelerationStructure { .. }) => true,
                Some(TypeInner::Struct { .. }) => {
                    base_info
                        .flags
                        .contains(TypeFlags::DATA.union(TypeFlags::SIZED).union(TypeFlags::HOST_SHAREABLE))
                }
                Some(TypeInner::Array { .. }) => {
                    base_info
                        .flags
                        .contains(TypeFlags::DATA.union(TypeFlags::SIZED).union(TypeFlags::HOST_SHAREABLE))
                }
                _ => false,
            };
            if !base_ok {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidBindingArrayBase,
                    "a binding array element must be an image (not external), a sampler, an acceleration structure, or a sized host-shareable struct/array",
                    ctx,
                ));
            }
            let mut flags = TypeFlags::HOST_SHAREABLE;
            let mut contains_override = base_info.flags.contains(TypeFlags::CONTAINS_OVERRIDE);
            let mut sized = false;
            match size {
                ArraySize::Constant(count) => {
                    if *count == 0 {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidArraySize,
                            "a constant binding array length must be greater than zero",
                            ctx,
                        ));
                    }
                    sized = true;
                }
                ArraySize::Pending(override_handle) => {
                    validate_size_override(module, *override_handle, &ctx)?;
                    sized = true;
                    contains_override = true;
                }
                ArraySize::Dynamic => {}
            }
            if sized {
                flags = flags.union(TypeFlags::SIZED);
            }
            if contains_override {
                flags = flags.union(TypeFlags::CONTAINS_OVERRIDE);
            }
            TypeInfo {
                flags,
                layout: TypeLayout {
                    align: 1,
                    size: None,
                },
            }
        }
    };

    infos[index] = Some(info);
    states[index] = 2;
    Ok(())
}

/// Check a byte size against `max_type_size`; returns the u32 size or a
/// message for a [`ValidationErrorKind::TypeTooLarge`] error.
fn size_limit(total_u64: u64, options: &ValidationOptions) -> Result<u32, String> {
    if total_u64 > (options.max_type_size as u64) {
        let mut out = String::new();
        out.push_str("type size ");
        append_u64(&mut out, total_u64);
        out.push_str(" exceeds the configured maximum type size ");
        append_u32(&mut out, options.max_type_size);
        return Err(out);
    }
    Ok(total_u64 as u32)
}

fn append_u64(out: &mut String, value: u64) {
    if value > u32::MAX as u64 {
        append_u32(out, (value >> 32) as u32);
        append_u32(out, (value & 0xffff_ffff) as u32);
    } else {
        append_u32(out, value as u32);
    }
}

// ===========================================================================
// Resolved-type helpers
// ===========================================================================

/// Resolve a type handle used as a value: a `TypeInner::Pointer` handle
/// normalizes to a pointer [`ResolvedType`], everything else to a value
/// whose base is the arena type handle.
fn resolution_of_type_handle(module: &Module, handle: TypeHandle) -> ResolvedType {
    match module.type_inner(handle) {
        Some(TypeInner::Pointer { base, space }) => {
            ResolvedType::pointer(ResolvedBase::Type(*base), *space)
        }
        _ => ResolvedType::value(ResolvedBase::Type(handle)),
    }
}

/// Structural equality of two resolved base shapes.
///
/// Arena scalar/vector/matrix handles compare structurally with computed
/// `Scalar`/`Vector`/`Matrix` shapes and with each other. Arrays compare
/// element type, size and stride structurally. Structures (and handles,
/// images, samplers, ...) compare by handle identity: named structures are
/// nominal, and the front end is expected to reuse one `TypeHandle` per named
/// structure.
fn type_bases_equal(module: &Module, a: ResolvedBase, b: ResolvedBase, depth: u32) -> bool {
    if depth > 32 {
        return false;
    }
    match (a, b) {
        (ResolvedBase::Scalar(x), ResolvedBase::Scalar(y)) => x == y,
        (
            ResolvedBase::Vector {
                size: size_a,
                scalar: scalar_a,
            },
            ResolvedBase::Vector {
                size: size_b,
                scalar: scalar_b,
            },
        ) => size_a == size_b && scalar_a == scalar_b,
        (
            ResolvedBase::Matrix {
                columns: columns_a,
                rows: rows_a,
                scalar: scalar_a,
            },
            ResolvedBase::Matrix {
                columns: columns_b,
                rows: rows_b,
                scalar: scalar_b,
            },
        ) => columns_a == columns_b && rows_a == rows_b && scalar_a == scalar_b,
        (ResolvedBase::Type(handle_a), ResolvedBase::Type(handle_b)) => {
            if handle_a == handle_b {
                return true;
            }
            let inner_a = module.type_inner(handle_a);
            let inner_b = module.type_inner(handle_b);
            match (inner_a, inner_b) {
                (Some(TypeInner::Scalar(scalar_a)), Some(TypeInner::Scalar(scalar_b))) => {
                    scalar_a == scalar_b
                }
                (
                    Some(TypeInner::Vector {
                        size: size_a,
                        scalar: scalar_a,
                    }),
                    Some(TypeInner::Vector {
                        size: size_b,
                        scalar: scalar_b,
                    }),
                ) => size_a == size_b && scalar_a == scalar_b,
                (
                    Some(TypeInner::Matrix {
                        columns: columns_a,
                        rows: rows_a,
                        scalar: scalar_a,
                    }),
                    Some(TypeInner::Matrix {
                        columns: columns_b,
                        rows: rows_b,
                        scalar: scalar_b,
                    }),
                ) => columns_a == columns_b && rows_a == rows_b && scalar_a == scalar_b,
                (
                    Some(TypeInner::Array {
                        base: base_a,
                        size: size_a,
                        stride: stride_a,
                    }),
                    Some(TypeInner::Array {
                        base: base_b,
                        size: size_b,
                        stride: stride_b,
                    }),
                ) => {
                    size_a == size_b
                        && stride_a == stride_b
                        && type_bases_equal(
                            module,
                            ResolvedBase::Type(*base_a),
                            ResolvedBase::Type(*base_b),
                            depth + 1,
                        )
                }
                (
                    Some(TypeInner::Pointer {
                        base: base_a,
                        space: space_a,
                    }),
                    Some(TypeInner::Pointer {
                        base: base_b,
                        space: space_b,
                    }),
                ) => {
                    space_a == space_b
                        && type_bases_equal(
                            module,
                            ResolvedBase::Type(*base_a),
                            ResolvedBase::Type(*base_b),
                            depth + 1,
                        )
                }
                _ => false,
            }
        }
        (ResolvedBase::Type(handle), ResolvedBase::Scalar(scalar)) => {
            match module.type_inner(handle) {
                Some(TypeInner::Scalar(arena_scalar)) => *arena_scalar == scalar,
                _ => false,
            }
        }
        (ResolvedBase::Scalar(scalar), ResolvedBase::Type(handle)) => {
            match module.type_inner(handle) {
                Some(TypeInner::Scalar(arena_scalar)) => *arena_scalar == scalar,
                _ => false,
            }
        }
        (
            ResolvedBase::Type(handle),
            ResolvedBase::Vector {
                size: size_b,
                scalar: scalar_b,
            },
        ) => match module.type_inner(handle) {
            Some(TypeInner::Vector {
                size: size_a,
                scalar: scalar_a,
            }) => *size_a == size_b && *scalar_a == scalar_b,
            _ => false,
        },
        (
            ResolvedBase::Vector {
                size: size_a,
                scalar: scalar_a,
            },
            ResolvedBase::Type(handle),
        ) => match module.type_inner(handle) {
            Some(TypeInner::Vector {
                size: size_b,
                scalar: scalar_b,
            }) => *size_b == size_a && *scalar_b == scalar_a,
            _ => false,
        },
        (
            ResolvedBase::Type(handle),
            ResolvedBase::Matrix {
                columns: columns_b,
                rows: rows_b,
                scalar: scalar_b,
            },
        ) => match module.type_inner(handle) {
            Some(TypeInner::Matrix {
                columns: columns_a,
                rows: rows_a,
                scalar: scalar_a,
            }) => *columns_a == columns_b && *rows_a == rows_b && *scalar_a == scalar_b,
            _ => false,
        },
        (
            ResolvedBase::Matrix {
                columns: columns_a,
                rows: rows_a,
                scalar: scalar_a,
            },
            ResolvedBase::Type(handle),
        ) => match module.type_inner(handle) {
            Some(TypeInner::Matrix {
                columns: columns_b,
                rows: rows_b,
                scalar: scalar_b,
            }) => *columns_b == columns_a && *rows_b == rows_a && *scalar_b == scalar_a,
            _ => false,
        },
        _ => false,
    }
}

/// Exact resolved-type equality (same address space and same shape).
fn resolved_equal(module: &Module, a: ResolvedType, b: ResolvedType) -> bool {
    a.space == b.space && type_bases_equal(module, a.base, b.base, 0)
}

/// Address-space compatibility for passing a pointer to a function parameter.
///
/// The `LOAD`/`STORE` bits of a storage pointer must match the parameter's
/// read/write access. An *extra* `ATOMIC` bit on the caller's pointer is
/// allowed (the caller's storage may permit atomics on another member), while
/// a parameter that requires `ATOMIC` requires it on the argument as well.
fn space_compatible(actual: AddressSpace, required: AddressSpace) -> bool {
    match (actual, required) {
        (
            AddressSpace::Storage { access: actual_access },
            AddressSpace::Storage {
                access: required_access,
            },
        ) => {
            let mode_mask = StorageAccess::LOAD.union(StorageAccess::STORE).0;
            if (actual_access.0 & mode_mask) != (required_access.0 & mode_mask) {
                return false;
            }
            if required_access.contains(StorageAccess::ATOMIC)
                && !actual_access.contains(StorageAccess::ATOMIC)
            {
                return false;
            }
            true
        }
        _ => actual == required,
    }
}

/// Argument compatibility: like [`resolved_equal`], except that pointer
/// arguments use [`space_compatible`] for their address space.
fn resolved_argument_compatible(
    module: &Module,
    actual: ResolvedType,
    expected: ResolvedType,
) -> bool {
    match (actual.space, expected.space) {
        (Some(actual_space), Some(expected_space)) => {
            space_compatible(actual_space, expected_space)
                && type_bases_equal(module, actual.base, expected.base, 0)
        }
        (None, None) => type_bases_equal(module, actual.base, expected.base, 0),
        _ => false,
    }
}

/// The value type of a type handle (`Type(handle)`), for comparing against an
/// expression value (`space == None`).
fn value_of_type_handle(handle: TypeHandle) -> ResolvedType {
    ResolvedType::value(ResolvedBase::Type(handle))
}

/// Whether two resolved types denote the same type.
///
/// This is the equality used by the validator: scalar/vector/matrix shapes
/// compare structurally across arena handles and computed shapes, arrays
/// compare element type, size and stride structurally, and structures compare
/// by their type handle (their names are their nominal identity). Pointer
/// address spaces must be equal.
pub fn resolved_types_equal(module: &Module, a: ResolvedType, b: ResolvedType) -> bool {
    resolved_equal(module, a, b)
}

/// Whether the type handle's inner type is (a pointer to) an atomic scalar.
fn atomic_scalar_of_type(module: &Module, handle: TypeHandle) -> Option<Scalar> {
    match module.type_inner(handle) {
        Some(TypeInner::Atomic(scalar)) => Some(*scalar),
        _ => None,
    }
}

/// Resolve a value's scalar/vector component: returns `(vector size or None
/// for a scalar, scalar)` for numeric-or-bool scalar/vector types.
fn shape_of_base(module: &Module, base: ResolvedBase) -> Option<(Option<VectorSize>, Scalar)> {
    match base {
        ResolvedBase::Scalar(scalar) => Some((None, scalar)),
        ResolvedBase::Vector { size, scalar } => Some((Some(size), scalar)),
        ResolvedBase::Matrix { .. } => None,
        ResolvedBase::Type(handle) => match module.type_inner(handle) {
            Some(TypeInner::Scalar(scalar)) => Some((None, *scalar)),
            Some(TypeInner::Vector { size, scalar }) => Some((Some(*size), *scalar)),
            _ => None,
        },
    }
}

/// Resolve a matrix shape `(columns, rows, scalar)` if `base` is a matrix.
fn matrix_shape_of_base(
    module: &Module,
    base: ResolvedBase,
) -> Option<(VectorSize, VectorSize, Scalar)> {
    match base {
        ResolvedBase::Matrix {
            columns,
            rows,
            scalar,
        } => Some((columns, rows, scalar)),
        ResolvedBase::Type(handle) => match module.type_inner(handle) {
            Some(TypeInner::Matrix {
                columns,
                rows,
                scalar,
            }) => Some((*columns, *rows, *scalar)),
            _ => None,
        },
        _ => None,
    }
}

/// The scalar type of an arena TypeHandle (scalar or vector), if any.
fn scalar_of_type_handle(module: &Module, handle: TypeHandle) -> Option<Scalar> {
    match module.type_inner(handle) {
        Some(TypeInner::Scalar(scalar)) => Some(*scalar),
        _ => None,
    }
}

// ===========================================================================
// Expression validation
// ===========================================================================

/// Whether `expression` is allowed in `Module::global_expressions`.
///
/// Global expressions are constant or override expressions: pure operations
/// on literals, constants, overrides and composite values. Anything that
/// depends on a function (arguments, locals, calls, loads, image operations,
/// derivatives, array length, result placeholders) is function-only.
fn is_global_expression_allowed(expression: &Expression) -> bool {
    match expression {
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::Compose { .. }
        | Expression::Access { .. }
        | Expression::AccessIndex { .. }
        | Expression::Splat { .. }
        | Expression::Swizzle { .. }
        | Expression::Unary { .. }
        | Expression::Binary { .. }
        | Expression::Select { .. }
        | Expression::Relational { .. }
        | Expression::Math { .. }
        | Expression::As { .. }
        | Expression::Bitcast { .. } => true,
        _ => false,
    }
}

/// All expression-handle operands of `expression`, in field order.
///
/// The order is the order in which operand handle checks (range, then
/// `operand < user`) are performed, so the first bad operand is reported
/// deterministically.
fn expression_operand_handles(expression: &Expression) -> Vec<ExpressionHandle> {
    let mut out: Vec<ExpressionHandle> = Vec::new();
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
            match array_index {
                Some(handle) => out.push(*handle),
                None => {}
            }
            match offset {
                Some(handle) => out.push(*handle),
                None => {}
            }
            match level {
                SampleLevel::Auto | SampleLevel::Zero => {}
                SampleLevel::Exact(handle) | SampleLevel::Bias(handle) => out.push(*handle),
                SampleLevel::Gradient { x, y } => {
                    out.push(*x);
                    out.push(*y);
                }
            }
            match depth_ref {
                Some(handle) => out.push(*handle),
                None => {}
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
            match array_index {
                Some(handle) => out.push(*handle),
                None => {}
            }
            match sample {
                Some(handle) => out.push(*handle),
                None => {}
            }
            match level {
                Some(handle) => out.push(*handle),
                None => {}
            }
        }
        Expression::ImageQuery { image, query } => {
            out.push(*image);
            match query {
                ImageQuery::Size { level: Some(handle) } => out.push(*handle),
                _ => {}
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
            match arg1 {
                Some(handle) => out.push(*handle),
                None => {}
            }
            match arg2 {
                Some(handle) => out.push(*handle),
                None => {}
            }
            match arg3 {
                Some(handle) => out.push(*handle),
                None => {}
            }
        }
        Expression::As { expr, .. } => out.push(*expr),
        Expression::Bitcast { expr, .. } => out.push(*expr),
        Expression::ArrayLength(pointer) => out.push(*pointer),
    }
    out
}

/// Check all operand handles of the expression at `current`: they must be in
/// range of `arena_len`, and (for expression arenas) strictly smaller than
/// `current`.
fn check_expression_operands(
    operands: &Vec<ExpressionHandle>,
    current: u32,
    arena_len: usize,
    check_order: bool,
    base_context: &ValidationContext,
) -> Result<(), ValidationError> {
    let mut i = 0;
    while i < operands.len() {
        let operand = operands[i];
        if operand.index() >= arena_len {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "expression operand handle is out of range of the expression arena",
                base_context
                    .clone()
                    .with_expression(ExpressionHandle::new(current))
                    .with_operand(operand),
            ));
        }
        if check_order && operand.index() >= current as usize {
            return Err(ValidationError::new(
                ValidationErrorKind::ExpressionOperandOutOfOrder,
                "an expression operand must have a strictly smaller arena index than the expression using it",
                base_context
                    .clone()
                    .with_expression(ExpressionHandle::new(current))
                    .with_operand(operand),
            ));
        }
        i += 1;
    }
    Ok(())
}

/// Read-only environment for resolving the type of one expression.
struct ExprEnv<'a> {
    module: &'a Module,
    options: &'a ValidationOptions,
    type_infos: &'a Vec<TypeInfo>,
    function: Option<&'a Function>,
    expressions: &'a Arena<Expression>,
    resolved: &'a Vec<Option<ResolvedType>>,
    kinds: &'a Vec<Option<ExpressionKind>>,
    current: u32,
    is_global: bool,
    base_context: &'a ValidationContext,
}

impl<'a> ExprEnv<'a> {
    fn handle(&self) -> ExpressionHandle {
        ExpressionHandle::new(self.current)
    }

    fn expr_context(&self) -> ValidationContext {
        self.base_context.clone().with_expression(self.handle())
    }

    fn error(&self, kind: ValidationErrorKind, message: &str) -> ValidationError {
        ValidationError::new(kind, message, self.expr_context())
    }

    fn error_with(
        &self,
        kind: ValidationErrorKind,
        message: &str,
        context: ValidationContext,
    ) -> ValidationError {
        ValidationError::new(kind, message, context)
    }

    fn operand_type(&self, operand: ExpressionHandle) -> Result<ResolvedType, ValidationError> {
        match self.resolved.get(operand.index()) {
            Some(Some(value)) => Ok(*value),
            _ => Err(self.error_with(
                ValidationErrorKind::InvalidHandle,
                "expression operand handle is out of range or has not been typed",
                self.expr_context().with_operand(operand),
            )),
        }
    }

    fn operand_kind(&self, operand: ExpressionHandle) -> ExpressionKind {
        match self.kinds.get(operand.index()) {
            Some(Some(value)) => *value,
            _ => ExpressionKind::Runtime,
        }
    }

    fn require_type(&self, handle: TypeHandle) -> Result<TypeInfo, ValidationError> {
        if handle.index() >= self.module.types.len() {
            return Err(self.error_with(
                ValidationErrorKind::InvalidHandle,
                "type handle is out of range of module.types",
                self.expr_context().with_type(handle),
            ));
        }
        match self.type_infos.get(handle.index()) {
            Some(info) => Ok(*info),
            None => Err(self.error_with(
                ValidationErrorKind::InvalidHandle,
                "type handle has no validated type information",
                self.expr_context().with_type(handle),
            )),
        }
    }

    fn require_constant(&self, handle: ConstantHandle) -> Result<&'a Constant, ValidationError> {
        match self.module.constants.get(handle.index()) {
            Some(value) => Ok(value),
            None => Err(self.error_with(
                ValidationErrorKind::InvalidHandle,
                "constant handle is out of range of module.constants",
                self.expr_context().with_constant(handle),
            )),
        }
    }

    fn require_override(&self, handle: OverrideHandle) -> Result<&'a Override, ValidationError> {
        match self.module.overrides.get(handle.index()) {
            Some(value) => Ok(value),
            None => Err(self.error_with(
                ValidationErrorKind::InvalidHandle,
                "override handle is out of range of module.overrides",
                self.expr_context().with_override(handle),
            )),
        }
    }

    fn require_global_variable(
        &self,
        handle: GlobalVariableHandle,
    ) -> Result<&'a GlobalVariable, ValidationError> {
        match self.module.global_variables.get(handle.index()) {
            Some(value) => Ok(value),
            None => Err(self.error_with(
                ValidationErrorKind::InvalidHandle,
                "global variable handle is out of range of module.global_variables",
                self.expr_context().with_global_variable(handle),
            )),
        }
    }

    fn require_local_variable(&self, handle: LocalVariableHandle) -> Result<&'a LocalVariable, ValidationError> {
        let function = match self.function {
            Some(value) => value,
            None => {
                return Err(self.error(
                    ValidationErrorKind::ExpressionNotAllowedInGlobal,
                    "local variable references are not allowed in global expressions",
                ))
            }
        };
        match function.local_variables.get(handle.index()) {
            Some(value) => Ok(value),
            None => Err(self.error_with(
                ValidationErrorKind::InvalidHandle,
                "local variable handle is out of range of the function's local variables",
                self.expr_context().with_local_variable(handle),
            )),
        }
    }

    fn require_function(&self, handle: FunctionHandle) -> Result<&'a Function, ValidationError> {
        match self.module.functions.get(handle.index()) {
            Some(value) => Ok(value),
            None => Err(self.error_with(
                ValidationErrorKind::InvalidHandle,
                "callee function handle is out of range of module.functions",
                self.expr_context(),
            )),
        }
    }
}

/// Combine two expression kinds: runtime dominates override, override
/// dominates constant.
fn combine_kinds(a: ExpressionKind, b: ExpressionKind) -> ExpressionKind {
    match (a, b) {
        (ExpressionKind::Runtime, _) | (_, ExpressionKind::Runtime) => ExpressionKind::Runtime,
        (ExpressionKind::Override, _) | (_, ExpressionKind::Override) => ExpressionKind::Override,
        _ => ExpressionKind::Const,
    }
}

/// Classify an expression as constant / override / runtime. The classification
/// is used for initializer rules and for the `ModuleInfo`.
fn expression_kind(env: &ExprEnv, expression: &Expression) -> ExpressionKind {
    match expression {
        Expression::Literal(_) | Expression::Constant(_) => ExpressionKind::Const,
        Expression::Override(_) => ExpressionKind::Override,
        Expression::ZeroValue(ty) => match env.type_infos.get(ty.index()) {
            Some(info) => {
                if info.flags.contains(TypeFlags::CONTAINS_OVERRIDE) {
                    ExpressionKind::Override
                } else {
                    ExpressionKind::Const
                }
            }
            None => ExpressionKind::Const,
        },
        Expression::Compose { ty, components } => {
            let mut kind = ExpressionKind::Const;
            match env.type_infos.get(ty.index()) {
                Some(info) => {
                    if info.flags.contains(TypeFlags::CONTAINS_OVERRIDE) {
                        kind = ExpressionKind::Override;
                    }
                }
                None => {}
            }
            let mut i = 0;
            while i < components.len() {
                kind = combine_kinds(kind, env.operand_kind(components[i]));
                i += 1;
            }
            kind
        }
        Expression::GlobalVariable(_)
        | Expression::LocalVariable(_)
        | Expression::FunctionArgument(_)
        | Expression::Load { .. }
        | Expression::ImageSample { .. }
        | Expression::ImageLoad { .. }
        | Expression::ImageQuery { .. }
        | Expression::Derivative { .. }
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::ArrayLength(_) => ExpressionKind::Runtime,
        _ => {
            let operands = expression_operand_handles(expression);
            let mut kind = ExpressionKind::Const;
            let mut i = 0;
            while i < operands.len() {
                kind = combine_kinds(kind, env.operand_kind(operands[i]));
                i += 1;
            }
            kind
        }
    }
}

// ---------------------------------------------------------------------------
// Access / binary / unary helpers
// ---------------------------------------------------------------------------

enum AccessFailure {
    InvalidBase,
    DynamicStruct,
    OutOfBounds,
    Negative,
}

fn access_bounds_ok(
    count: u32,
    is_dynamic: bool,
    static_index: u32,
    known_dynamic: Option<i64>,
) -> Result<(), AccessFailure> {
    match known_dynamic {
        Some(value) => {
            if value < 0 {
                return Err(AccessFailure::Negative);
            }
            if (value as u64) >= (count as u64) {
                return Err(AccessFailure::OutOfBounds);
            }
        }
        None => {}
    }
    if !is_dynamic && static_index >= count {
        return Err(AccessFailure::OutOfBounds);
    }
    Ok(())
}

/// Compute the element type of indexing `base` (already unwrapped from its
/// pointer space, if any). Bounds are checked for constant counts and for
/// known literal dynamic indices.
fn access_element(
    module: &Module,
    base: ResolvedBase,
    is_dynamic: bool,
    static_index: u32,
    known_dynamic: Option<i64>,
) -> Result<ResolvedBase, AccessFailure> {
    match base {
        ResolvedBase::Scalar(_) => Err(AccessFailure::InvalidBase),
        ResolvedBase::Vector { size, scalar } => {
            access_bounds_ok(size.count(), is_dynamic, static_index, known_dynamic)?;
            Ok(ResolvedBase::Scalar(scalar))
        }
        ResolvedBase::Matrix {
            columns,
            rows,
            scalar,
        } => {
            access_bounds_ok(columns.count(), is_dynamic, static_index, known_dynamic)?;
            Ok(ResolvedBase::Vector { size: rows, scalar })
        }
        ResolvedBase::Type(handle) => match module.type_inner(handle) {
            Some(TypeInner::Vector { size, scalar }) => {
                access_bounds_ok(size.count(), is_dynamic, static_index, known_dynamic)?;
                Ok(ResolvedBase::Scalar(*scalar))
            }
            Some(TypeInner::Matrix {
                columns,
                rows,
                scalar,
            }) => {
                access_bounds_ok(columns.count(), is_dynamic, static_index, known_dynamic)?;
                Ok(ResolvedBase::Vector {
                    size: *rows,
                    scalar: *scalar,
                })
            }
            Some(TypeInner::Array {
                base: element,
                size,
                ..
            }) => {
                match size {
                    ArraySize::Constant(count) => {
                        access_bounds_ok(*count, is_dynamic, static_index, known_dynamic)?;
                    }
                    _ => {}
                }
                Ok(ResolvedBase::Type(*element))
            }
            Some(TypeInner::Struct { members, .. }) => {
                if is_dynamic {
                    return Err(AccessFailure::DynamicStruct);
                }
                if (static_index as usize) >= members.len() {
                    return Err(AccessFailure::OutOfBounds);
                }
                Ok(ResolvedBase::Type(members[static_index as usize].ty))
            }
            Some(TypeInner::BindingArray {
                base: element,
                size,
            }) => {
                match size {
                    ArraySize::Constant(count) => {
                        access_bounds_ok(*count, is_dynamic, static_index, known_dynamic)?;
                    }
                    _ => {}
                }
                Ok(ResolvedBase::Type(*element))
            }
            _ => Err(AccessFailure::InvalidBase),
        },
    }
}

fn access_failure_error(
    env: &ExprEnv,
    failure: AccessFailure,
    operand: ExpressionHandle,
) -> ValidationError {
    let context = env.expr_context().with_operand(operand);
    match failure {
        AccessFailure::InvalidBase => ValidationError::new(
            ValidationErrorKind::InvalidAccessBase,
            "the base of an access expression is not a vector, matrix, array, struct, binding array or pointer to one",
            context,
        ),
        AccessFailure::DynamicStruct => ValidationError::new(
            ValidationErrorKind::InvalidAccessBase,
            "dynamic indexing of a struct is not allowed; use access_index",
            context,
        ),
        AccessFailure::OutOfBounds => ValidationError::new(
            ValidationErrorKind::AccessOutOfBounds,
            "the index is outside the bounds of the indexed composite",
            context,
        ),
        AccessFailure::Negative => ValidationError::new(
            ValidationErrorKind::NegativeAccessIndex,
            "a dynamic index that is a negative literal is invalid",
            context,
        ),
    }
}

/// The value of a literal integer expression, if `expression` is one.
fn literal_int_value(expressions: &Arena<Expression>, handle: ExpressionHandle) -> Option<i64> {
    match expressions.get(handle.index()) {
        Some(Expression::Literal(Literal::I32(value))) => Some(*value as i64),
        Some(Expression::Literal(Literal::U32(value))) => Some(*value as i64),
        Some(Expression::Literal(Literal::I64(value))) => Some(*value),
        Some(Expression::Literal(Literal::U64(value))) => {
            if *value <= i64::MAX as u64 {
                Some(*value as i64)
            } else {
                None
            }
        }
        Some(Expression::Literal(Literal::I16(value))) => Some(*value as i64),
        Some(Expression::Literal(Literal::U16(value))) => Some(*value as i64),
        _ => None,
    }
}

fn bool_like(shape: (Option<VectorSize>, Scalar)) -> ResolvedBase {
    match shape.0 {
        Some(size) => ResolvedBase::Vector {
            size,
            scalar: Scalar::BOOL,
        },
        None => ResolvedBase::Scalar(Scalar::BOOL),
    }
}

fn numeric_scalar(scalar: Scalar) -> bool {
    scalar.kind == ScalarKind::Sint
        || scalar.kind == ScalarKind::Uint
        || scalar.kind == ScalarKind::Float
}

fn integer_scalar(scalar: Scalar) -> bool {
    scalar.kind == ScalarKind::Sint || scalar.kind == ScalarKind::Uint
}

/// naga's `TypeInner::is_sized` as used by equality comparisons: values that
/// can be compared must be sized, excluding handles and runtime-sized arrays.
fn comparable_base(module: &Module, base: ResolvedBase) -> bool {
    match base {
        ResolvedBase::Scalar(_)
        | ResolvedBase::Vector { .. }
        | ResolvedBase::Matrix { .. } => true,
        ResolvedBase::Type(handle) => match module.type_inner(handle) {
            Some(TypeInner::Scalar(_))
            | Some(TypeInner::Vector { .. })
            | Some(TypeInner::Matrix { .. })
            | Some(TypeInner::Atomic(_))
            | Some(TypeInner::Struct { .. })
            | Some(TypeInner::Pointer { .. }) => true,
            Some(TypeInner::Array {
                size: ArraySize::Constant(_),
                ..
            }) => true,
            _ => false,
        },
    }
}

/// Type-check and type a binary operator. Both operands must be values.
/// Returns the result type, or a static diagnostic message.
fn binary_result(
    module: &Module,
    op: BinaryOperator,
    left: ResolvedType,
    right: ResolvedType,
) -> Result<ResolvedType, &'static str> {
    if left.space.is_some() || right.space.is_some() {
        return Err("binary operands must be values, not pointers");
    }
    let left_shape = shape_of_base(module, left.base);
    let right_shape = shape_of_base(module, right.base);
    let left_matrix = matrix_shape_of_base(module, left.base);
    let right_matrix = matrix_shape_of_base(module, right.base);
    match op {
        BinaryOperator::Add | BinaryOperator::Subtract => {
            if let (Some(ls), Some(rs)) = (left_shape, right_shape) {
                if ls == rs && numeric_scalar(ls.1) {
                    return Ok(ResolvedType::value(left.base));
                }
            }
            if let (Some(lm), Some(rm)) = (left_matrix, right_matrix) {
                if lm == rm {
                    return Ok(ResolvedType::value(left.base));
                }
            }
            Err("operands of + or - must both be numeric of the same scalar/vector/matrix type")
        }
        BinaryOperator::Divide | BinaryOperator::Modulo => {
            match (left_shape, right_shape) {
                (Some(ls), Some(rs)) if ls == rs && numeric_scalar(ls.1) => {
                    Ok(ResolvedType::value(left.base))
                }
                _ => Err("operands of / or % must both be numeric of the same scalar/vector type"),
            }
        }
        BinaryOperator::Multiply => {
            match (left_shape, right_shape, left_matrix, right_matrix) {
                (Some(ls), Some(rs), _, _) => {
                    if !numeric_scalar(ls.1) || ls.1 != rs.1 {
                        return Err("multiplication operands must have the same numeric scalar type");
                    }
                    match (ls.0, rs.0) {
                        (None, None) => Ok(ResolvedType::value(left.base)),
                        (Some(_), Some(size_b)) => {
                            if ls.0 == Some(size_b) {
                                Ok(ResolvedType::value(left.base))
                            } else {
                                Err("vector multiplication requires vectors of the same size")
                            }
                        }
                        (Some(size), None) => Ok(ResolvedType::value(ResolvedBase::Vector {
                            size,
                            scalar: ls.1,
                        })),
                        (None, Some(size)) => Ok(ResolvedType::value(ResolvedBase::Vector {
                            size,
                            scalar: rs.1,
                        })),
                    }
                }
                (Some(ls), None, None, Some(rm)) if ls.0.is_none() => {
                    if ls.0.is_none() && ls.1.kind == ScalarKind::Float && ls.1 == rm.2 {
                        Ok(ResolvedType::value(right.base))
                    } else {
                        Err("scalar * matrix requires a floating-point scalar matching the matrix component type")
                    }
                }
                (None, Some(rs), Some(lm), None) if rs.0.is_none() => {
                    if rs.0.is_none() && rs.1.kind == ScalarKind::Float && rs.1 == lm.2 {
                        Ok(ResolvedType::value(left.base))
                    } else {
                        Err("matrix * scalar requires a floating-point scalar matching the matrix component type")
                    }
                }
                (None, None, Some(lm), Some(rm)) => {
                    if lm.2 != rm.2 {
                        return Err("matrix multiplication requires the same component scalar type");
                    }
                    if lm.0 != rm.1 {
                        return Err("matrix multiplication requires left.columns == right.rows");
                    }
                    Ok(ResolvedType::value(ResolvedBase::Matrix {
                        columns: lm.0,
                        rows: rm.1,
                        scalar: lm.2,
                    }))
                }
                (None, Some(rs), Some(lm), None) => {
                    // matrix * vector
                    if lm.2.kind != ScalarKind::Float
                        || rs.1.kind != ScalarKind::Float
                        || lm.2 != rs.1
                    {
                        return Err("matrix * vector requires matching floating-point component types");
                    }
                    match rs.0 {
                        Some(size) if size == lm.0 => Ok(ResolvedType::value(
                            ResolvedBase::Vector {
                                size: lm.1,
                                scalar: lm.2,
                            },
                        )),
                        _ => Err("matrix * vector requires a vector whose size equals the matrix column count"),
                    }
                }
                (Some(ls), None, None, Some(rm)) => {
                    // vector * matrix
                    if ls.1.kind != ScalarKind::Float
                        || rm.2.kind != ScalarKind::Float
                        || ls.1 != rm.2
                    {
                        return Err("vector * matrix requires matching floating-point component types");
                    }
                    match ls.0 {
                        Some(size) if size == rm.1 => Ok(ResolvedType::value(
                            ResolvedBase::Vector {
                                size: rm.0,
                                scalar: rm.2,
                            },
                        )),
                        _ => Err("vector * matrix requires a vector whose size equals the matrix row count"),
                    }
                }
                _ => Err("invalid operand types for multiplication"),
            }
        }
        BinaryOperator::Equal | BinaryOperator::NotEqual => {
            if !resolved_equal(module, left, right) {
                return Err("equality operands must have the same type");
            }
            if !comparable_base(module, left.base) {
                return Err("equality operands must be sized value types (not handles or runtime-sized arrays)");
            }
            match left_shape {
                Some(shape) => Ok(ResolvedType::value(bool_like(shape))),
                None => Ok(ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL))),
            }
        }
        BinaryOperator::Less
        | BinaryOperator::LessEqual
        | BinaryOperator::Greater
        | BinaryOperator::GreaterEqual => {
            match (left_shape, right_shape) {
                (Some(ls), Some(rs))
                    if ls == rs
                        && (ls.1.kind == ScalarKind::Sint
                            || ls.1.kind == ScalarKind::Uint
                            || ls.1.kind == ScalarKind::Float) =>
                {
                    Ok(ResolvedType::value(bool_like(ls)))
                }
                _ => Err("ordered comparisons require matching numeric scalar/vector operands"),
            }
        }
        BinaryOperator::LogicalAnd | BinaryOperator::LogicalOr => {
            match (left_shape, right_shape) {
                (Some(ls), Some(rs)) if ls == rs && ls.1.kind == ScalarKind::Bool => {
                    Ok(ResolvedType::value(left.base))
                }
                _ => Err("logical operands must both be bool scalars or bool vectors of the same size"),
            }
        }
        BinaryOperator::And | BinaryOperator::InclusiveOr => {
            match (left_shape, right_shape) {
                (Some(ls), Some(rs))
                    if ls == rs
                        && (ls.1.kind == ScalarKind::Bool
                            || ls.1.kind == ScalarKind::Sint
                            || ls.1.kind == ScalarKind::Uint) =>
                {
                    Ok(ResolvedType::value(left.base))
                }
                _ => Err("bitwise operands must be matching bool or integer scalars/vectors"),
            }
        }
        BinaryOperator::ExclusiveOr => {
            match (left_shape, right_shape) {
                (Some(ls), Some(rs))
                    if ls == rs
                        && (ls.1.kind == ScalarKind::Sint || ls.1.kind == ScalarKind::Uint) =>
                {
                    Ok(ResolvedType::value(left.base))
                }
                _ => Err("operator ^ requires matching integer scalar/vector operands"),
            }
        }
        BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight => {
            let left_ok = match left_shape {
                Some((_, scalar)) => integer_scalar(scalar),
                None => false,
            };
            let right_ok = match right_shape {
                Some((_, scalar)) => scalar.kind == ScalarKind::Uint,
                None => false,
            };
            if !left_ok || !right_ok {
                return Err("shift requires an integer left operand and an unsigned-integer right operand");
            }
            let left_size = match left_shape {
                Some(shape) => shape.0,
                None => None,
            };
            let right_size = match right_shape {
                Some(shape) => shape.0,
                None => None,
            };
            if left_size != right_size {
                return Err("shift operands must both be scalars or vectors of the same size");
            }
            Ok(ResolvedType::value(left.base))
        }
    }
}

/// Validate a unary operator's operand and return its result type.
fn unary_result(
    module: &Module,
    op: UnaryOperator,
    operand: ResolvedType,
) -> Result<ResolvedType, &'static str> {
    if operand.space.is_some() {
        return Err("unary operands must be values, not pointers");
    }
    let shape = match shape_of_base(module, operand.base) {
        Some(value) => value,
        None => return Err("unary operand must be a scalar or vector value"),
    };
    let ok = match op {
        UnaryOperator::Negate => shape.1.kind == ScalarKind::Float || shape.1.kind == ScalarKind::Sint,
        UnaryOperator::LogicalNot => shape.1.kind == ScalarKind::Bool,
        UnaryOperator::BitwiseNot => {
            shape.1.kind == ScalarKind::Sint || shape.1.kind == ScalarKind::Uint
        }
    };
    if !ok {
        return Err("unary operator is not defined for the operand scalar kind");
    }
    Ok(operand)
}

/// Check a `select` and return its result type.
fn select_result(
    module: &Module,
    condition: ResolvedType,
    accept: ResolvedType,
    reject: ResolvedType,
) -> Result<ResolvedType, &'static str> {
    if condition.space.is_some() || accept.space.is_some() || reject.space.is_some() {
        return Err("select operands must be values, not pointers");
    }
    if !resolved_equal(module, accept, reject) {
        return Err("select accept and reject values must have the same type");
    }
    let accept_shape = shape_of_base(module, accept.base);
    let condition_shape = shape_of_base(module, condition.base);
    match (condition_shape, accept_shape) {
        (Some((None, scalar)), Some(_)) if scalar.kind == ScalarKind::Bool => Ok(accept),
        (Some((Some(size), scalar)), Some((Some(accept_size), _)))
            if scalar.kind == ScalarKind::Bool && size == accept_size =>
        {
            Ok(accept)
        }
        _ => Err("select condition must be a bool scalar (for scalar/vector values) or a bool vector matching a vector value"),
    }
}

// ---------------------------------------------------------------------------
// Math builtins
// ---------------------------------------------------------------------------

fn math_expected_arg_count(fun: MathFunction) -> u32 {
    match fun {
        MathFunction::Min
        | MathFunction::Max
        | MathFunction::Atan2
        | MathFunction::Ldexp
        | MathFunction::Dot
        | MathFunction::Dot4I8Packed
        | MathFunction::Dot4U8Packed
        | MathFunction::Outer
        | MathFunction::Cross
        | MathFunction::Distance
        | MathFunction::Reflect
        | MathFunction::Step => 2,
        MathFunction::Clamp
        | MathFunction::FaceForward
        | MathFunction::Refract
        | MathFunction::Fma
        | MathFunction::Mix
        | MathFunction::SmoothStep
        | MathFunction::ExtractBits => 3,
        MathFunction::InsertBits => 4,
        _ => 1,
    }
}

fn math_shape(
    env: &ExprEnv,
    actuals: &Vec<ResolvedType>,
    index: usize,
) -> Result<(Option<VectorSize>, Scalar), ValidationError> {
    let actual = match actuals.get(index) {
        Some(value) => *value,
        None => return Err(env.error(ValidationErrorKind::InvalidMathCall, "missing math argument")),
    };
    if actual.space.is_some() {
        return Err(env.error(
            ValidationErrorKind::InvalidMathCall,
            "math arguments must be values, not pointers",
        ));
    }
    match shape_of_base(env.module, actual.base) {
        Some(shape) => Ok(shape),
        None => Err(env.error(
            ValidationErrorKind::InvalidMathCall,
            "math argument must be a scalar or vector value",
        )),
    }
}

fn math_float_shape(
    env: &ExprEnv,
    actuals: &Vec<ResolvedType>,
    index: usize,
) -> Result<(Option<VectorSize>, Scalar), ValidationError> {
    let shape = math_shape(env, actuals, index)?;
    if shape.1.kind != ScalarKind::Float {
        return Err(env.error(
            ValidationErrorKind::InvalidMathCall,
            "math argument must be a floating-point scalar or vector",
        ));
    }
    Ok(shape)
}

fn math_numeric_shape(
    env: &ExprEnv,
    actuals: &Vec<ResolvedType>,
    index: usize,
) -> Result<(Option<VectorSize>, Scalar), ValidationError> {
    let shape = math_shape(env, actuals, index)?;
    if !numeric_scalar(shape.1) {
        return Err(env.error(
            ValidationErrorKind::InvalidMathCall,
            "math argument must be a numeric scalar or vector",
        ));
    }
    Ok(shape)
}

fn math_int_shape(
    env: &ExprEnv,
    actuals: &Vec<ResolvedType>,
    index: usize,
) -> Result<(Option<VectorSize>, Scalar), ValidationError> {
    let shape = math_shape(env, actuals, index)?;
    if !integer_scalar(shape.1) {
        return Err(env.error(
            ValidationErrorKind::InvalidMathCall,
            "math argument must be an integer scalar or vector",
        ));
    }
    Ok(shape)
}

fn math_expect_exact_shape(
    env: &ExprEnv,
    actuals: &Vec<ResolvedType>,
    index: usize,
    vector_size: Option<VectorSize>,
    scalar: Scalar,
) -> Result<(), ValidationError> {
    let shape = math_shape(env, actuals, index)?;
    if shape.0 == vector_size && shape.1 == scalar {
        Ok(())
    } else {
        Err(env.error(
            ValidationErrorKind::InvalidMathCall,
            "math argument does not have the required vector/scalar type",
        ))
    }
}

fn math_same_shapes(a: (Option<VectorSize>, Scalar), b: (Option<VectorSize>, Scalar)) -> bool {
    a == b
}

fn math_result(
    env: &ExprEnv,
    fun: MathFunction,
    actuals: &Vec<ResolvedType>,
) -> Result<ResolvedType, ValidationError> {
    let count = actuals.len();
    let expected = math_expected_arg_count(fun) as usize;
    if count != expected {
        let mut message = String::new();
        message.push_str("math builtin expects ");
        append_u32(&mut message, expected as u32);
        message.push_str(" argument(s), got ");
        append_usize(&mut message, count);
        return Err(env.error(ValidationErrorKind::InvalidMathCall, message.as_str()));
    }
    match fun {
        MathFunction::Modf | MathFunction::Frexp => Err(env.error(
            ValidationErrorKind::InvalidMathCall,
            "modf/frexp return special struct types (__modf_result/__frexp_result) that this IR does not represent",
        )),
        MathFunction::Abs | MathFunction::Sign => {
            let _ = math_numeric_shape(env, actuals, 0)?;
            Ok(actuals[0])
        }
        MathFunction::Min | MathFunction::Max => {
            let a = math_numeric_shape(env, actuals, 0)?;
            let b = math_numeric_shape(env, actuals, 1)?;
            if !math_same_shapes(a, b) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "min/max operands must have the same numeric type",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::Clamp => {
            let a = math_numeric_shape(env, actuals, 0)?;
            let b = math_numeric_shape(env, actuals, 1)?;
            let c = math_numeric_shape(env, actuals, 2)?;
            if !math_same_shapes(a, b) || !math_same_shapes(a, c) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "clamp arguments must all have the same numeric type",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::Saturate
        | MathFunction::Cos
        | MathFunction::Cosh
        | MathFunction::Sin
        | MathFunction::Sinh
        | MathFunction::Tan
        | MathFunction::Tanh
        | MathFunction::Acos
        | MathFunction::Asin
        | MathFunction::Atan
        | MathFunction::Asinh
        | MathFunction::Acosh
        | MathFunction::Atanh
        | MathFunction::Radians
        | MathFunction::Degrees
        | MathFunction::Ceil
        | MathFunction::Floor
        | MathFunction::Round
        | MathFunction::Fract
        | MathFunction::Trunc
        | MathFunction::Exp
        | MathFunction::Exp2
        | MathFunction::Log
        | MathFunction::Log2
        | MathFunction::Normalize
        | MathFunction::Sqrt
        | MathFunction::InverseSqrt => {
            let _ = math_float_shape(env, actuals, 0)?;
            Ok(actuals[0])
        }
        MathFunction::Atan2 | MathFunction::Pow => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_float_shape(env, actuals, 1)?;
            if !math_same_shapes(a, b) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "math operands must have the same floating-point type",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::Ldexp => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_shape(env, actuals, 1)?;
            let same_float = math_same_shapes(a, b);
            let int_exponent = b.0 == a.0 && integer_scalar(b.1);
            if !same_float && !int_exponent {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "ldexp requires a floating-point value and an exponent with matching shape",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::Dot => {
            let a = math_numeric_shape(env, actuals, 0)?;
            let b = math_numeric_shape(env, actuals, 1)?;
            if a.0.is_none() || !math_same_shapes(a, b) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "dot requires two vectors of the same numeric type",
                ));
            }
            Ok(ResolvedType::value(ResolvedBase::Scalar(a.1)))
        }
        MathFunction::Dot4I8Packed | MathFunction::Dot4U8Packed => {
            math_expect_exact_shape(env, actuals, 0, None, Scalar::U32)?;
            math_expect_exact_shape(env, actuals, 1, None, Scalar::U32)?;
            let scalar = if fun == MathFunction::Dot4I8Packed {
                Scalar::I32
            } else {
                Scalar::U32
            };
            Ok(ResolvedType::value(ResolvedBase::Scalar(scalar)))
        }
        MathFunction::Outer => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_float_shape(env, actuals, 1)?;
            match (a.0, b.0) {
                (Some(left_size), Some(right_size)) => Ok(ResolvedType::value(
                    ResolvedBase::Matrix {
                        columns: left_size,
                        rows: right_size,
                        scalar: a.1,
                    },
                )),
                _ => Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "outer requires two floating-point vectors",
                )),
            }
        }
        MathFunction::Cross => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_float_shape(env, actuals, 1)?;
            if a.0 == Some(VectorSize::Tri) && math_same_shapes(a, b) {
                Ok(actuals[0])
            } else {
                Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "cross requires two vec3 floating-point vectors of the same scalar type",
                ))
            }
        }
        MathFunction::Distance => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_float_shape(env, actuals, 1)?;
            if !math_same_shapes(a, b) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "distance requires two matching floating-point values",
                ));
            }
            Ok(ResolvedType::value(ResolvedBase::Scalar(a.1)))
        }
        MathFunction::Length => {
            let a = math_float_shape(env, actuals, 0)?;
            Ok(ResolvedType::value(ResolvedBase::Scalar(a.1)))
        }
        MathFunction::Reflect => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_float_shape(env, actuals, 1)?;
            if !math_same_shapes(a, b) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "reflect requires two matching floating-point values",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::FaceForward | MathFunction::Fma | MathFunction::SmoothStep => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_float_shape(env, actuals, 1)?;
            let c = math_float_shape(env, actuals, 2)?;
            if !math_same_shapes(a, b) || !math_same_shapes(a, c) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "all arguments must have the same floating-point type",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::Refract => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_float_shape(env, actuals, 1)?;
            let c = math_float_shape(env, actuals, 2)?;
            if !math_same_shapes(a, b) || !(c.0.is_none() && c.1.kind == ScalarKind::Float) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "refract requires two matching floating-point vectors and a scalar float eta",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::Mix => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_float_shape(env, actuals, 1)?;
            let c = math_float_shape(env, actuals, 2)?;
            let scalar_t = c.0.is_none() && c.1.kind == ScalarKind::Float;
            if !math_same_shapes(a, b) || !(scalar_t || math_same_shapes(a, c)) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "mix requires two matching floating-point values and a matching or scalar float interpolant",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::Step => {
            let a = math_float_shape(env, actuals, 0)?;
            let b = math_float_shape(env, actuals, 1)?;
            if !math_same_shapes(a, b) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "step requires two matching floating-point values",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::Inverse => {
            let a = math_float_shape(env, actuals, 0)?;
            let _ = a;
            match matrix_shape_of_base(env.module, actuals[0].base) {
                Some(_) => Ok(actuals[0]),
                None => Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "inverse requires a floating-point matrix",
                )),
            }
        }
        MathFunction::Transpose => match matrix_shape_of_base(env.module, actuals[0].base) {
            Some((columns, rows, scalar)) => Ok(ResolvedType::value(ResolvedBase::Matrix {
                columns: rows,
                rows: columns,
                scalar,
            })),
            None => Err(env.error(
                ValidationErrorKind::InvalidMathCall,
                "transpose requires a floating-point matrix",
            )),
        },
        MathFunction::Determinant => match matrix_shape_of_base(env.module, actuals[0].base) {
            Some((_columns, _rows, scalar)) => {
                Ok(ResolvedType::value(ResolvedBase::Scalar(scalar)))
            }
            None => Err(env.error(
                ValidationErrorKind::InvalidMathCall,
                "determinant requires a floating-point matrix",
            )),
        },
        MathFunction::QuantizeToF16 => {
            let a = math_float_shape(env, actuals, 0)?;
            if a.1.width != 4 {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "quantizeToF16 requires a 32-bit floating-point scalar or vector",
                ));
            }
            Ok(actuals[0])
        }
        MathFunction::CountTrailingZeros
        | MathFunction::CountLeadingZeros
        | MathFunction::CountOneBits
        | MathFunction::ReverseBits
        | MathFunction::FirstTrailingBit
        | MathFunction::FirstLeadingBit => {
            let _ = math_int_shape(env, actuals, 0)?;
            Ok(actuals[0])
        }
        MathFunction::ExtractBits => {
            let a = math_int_shape(env, actuals, 0)?;
            let _ = a;
            math_expect_exact_shape(env, actuals, 1, None, Scalar::U32)?;
            math_expect_exact_shape(env, actuals, 2, None, Scalar::U32)?;
            Ok(actuals[0])
        }
        MathFunction::InsertBits => {
            let a = math_int_shape(env, actuals, 0)?;
            let b = math_int_shape(env, actuals, 1)?;
            if !math_same_shapes(a, b) {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "insertBits requires newbits to have the same type as the value",
                ));
            }
            math_expect_exact_shape(env, actuals, 2, None, Scalar::U32)?;
            math_expect_exact_shape(env, actuals, 3, None, Scalar::U32)?;
            Ok(actuals[0])
        }
        MathFunction::Pack4x8snorm | MathFunction::Pack4x8unorm => {
            math_expect_exact_shape(env, actuals, 0, Some(VectorSize::Quad), Scalar::F32)?;
            Ok(ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)))
        }
        MathFunction::Pack2x16snorm
        | MathFunction::Pack2x16unorm
        | MathFunction::Pack2x16float => {
            math_expect_exact_shape(env, actuals, 0, Some(VectorSize::Bi), Scalar::F32)?;
            Ok(ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)))
        }
        MathFunction::Pack4xI8 | MathFunction::Pack4xI8Clamp => {
            math_expect_exact_shape(env, actuals, 0, Some(VectorSize::Quad), Scalar::I32)?;
            Ok(ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)))
        }
        MathFunction::Pack4xU8 | MathFunction::Pack4xU8Clamp => {
            math_expect_exact_shape(env, actuals, 0, Some(VectorSize::Quad), Scalar::U32)?;
            Ok(ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)))
        }
        MathFunction::Unpack4x8snorm | MathFunction::Unpack4x8unorm => {
            math_expect_exact_shape(env, actuals, 0, None, Scalar::U32)?;
            Ok(ResolvedType::value(ResolvedBase::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::F32,
            }))
        }
        MathFunction::Unpack2x16snorm
        | MathFunction::Unpack2x16unorm
        | MathFunction::Unpack2x16float => {
            math_expect_exact_shape(env, actuals, 0, None, Scalar::U32)?;
            Ok(ResolvedType::value(ResolvedBase::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::F32,
            }))
        }
        MathFunction::Unpack4xI8 => {
            math_expect_exact_shape(env, actuals, 0, None, Scalar::U32)?;
            Ok(ResolvedType::value(ResolvedBase::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::I32,
            }))
        }
        MathFunction::Unpack4xU8 => {
            math_expect_exact_shape(env, actuals, 0, None, Scalar::U32)?;
            Ok(ResolvedType::value(ResolvedBase::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            }))
        }
    }
}

// ---------------------------------------------------------------------------
// Image operations
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ImageFacts {
    dim: ImageDimension,
    arrayed: bool,
    class: ImageClass,
}

fn image_facts(
    env: &ExprEnv,
    image: ResolvedType,
    operand: ExpressionHandle,
    what: &str,
) -> Result<ImageFacts, ValidationError> {
    let context = env.expr_context().with_operand(operand);
    if image.space.is_some() {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidImageOperand,
            what,
            context,
        ));
    }
    let handle = match image.base {
        ResolvedBase::Type(handle) => handle,
        _ => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidImageOperand,
                what,
                context,
            ))
        }
    };
    match env.module.type_inner(handle) {
        Some(TypeInner::Image {
            dim,
            arrayed,
            class,
        }) => Ok(ImageFacts {
            dim: *dim,
            arrayed: *arrayed,
            class: *class,
        }),
        _ => Err(ValidationError::new(
            ValidationErrorKind::InvalidImageOperand,
            what,
            context,
        )),
    }
}

fn sampler_comparison(
    env: &ExprEnv,
    sampler: ResolvedType,
    operand: ExpressionHandle,
) -> Result<bool, ValidationError> {
    if sampler.space.is_none() {
        if let ResolvedBase::Type(handle) = sampler.base {
            if let Some(TypeInner::Sampler { comparison }) = env.module.type_inner(handle) {
                return Ok(*comparison);
            }
        }
    }
    Err(ValidationError::new(
        ValidationErrorKind::InvalidImageOperand,
        "the sampler operand must be a value of a sampler type",
        env.expr_context().with_operand(operand),
    ))
}

/// Scalar type of one texel component of an image, used for the result type
/// of `textureLoad`/`textureSample` and for `textureStore` value checks.
fn image_texel_scalar(class: ImageClass) -> Scalar {
    match class {
        ImageClass::Sampled { kind, .. } => match kind {
            ScalarKind::Float => Scalar::F32,
            ScalarKind::Sint => Scalar::I32,
            ScalarKind::Uint => Scalar::U32,
            _ => Scalar::F32,
        },
        ImageClass::Depth { .. } => Scalar::F32,
        ImageClass::External => Scalar::F32,
        ImageClass::Storage { format, .. } => {
            if format == StorageFormat::R64Uint {
                Scalar::U64
            } else {
                Scalar {
                    kind: storage_format_scalar_kind(format),
                    width: 4,
                }
            }
        }
    }
}

fn image_is_multisampled(class: ImageClass) -> bool {
    match class {
        ImageClass::Sampled { multi, .. } => multi,
        ImageClass::Depth { multi } => multi,
        _ => false,
    }
}

fn image_is_mipmapped(class: ImageClass) -> bool {
    match class {
        ImageClass::Sampled { multi, .. } => !multi,
        ImageClass::Depth { multi } => !multi,
        _ => false,
    }
}

/// Number of coordinate components for sampling/storage access.
/// `None` for cube images (not addressable by storage coordinates).
fn coordinate_component_count(dim: ImageDimension) -> Option<u32> {
    match dim {
        ImageDimension::D1 => Some(1),
        ImageDimension::D2 => Some(2),
        ImageDimension::D3 => Some(3),
        ImageDimension::Cube => None,
    }
}

fn sample_coordinate_component_count(dim: ImageDimension) -> u32 {
    match dim {
        ImageDimension::D1 => 1,
        ImageDimension::D2 => 2,
        ImageDimension::D3 => 3,
        ImageDimension::Cube => 3,
    }
}

fn shape_matches_components(shape: (Option<VectorSize>, Scalar), components: u32) -> bool {
    if components == 1 {
        match shape.0 {
            None => true,
            Some(_) => false,
        }
    } else {
        match shape.0 {
            Some(size) => size.count() == components,
            None => false,
        }
    }
}

fn image_sample_result(facts: ImageFacts, gather: Option<SwizzleComponent>) -> ResolvedType {
    let scalar = match facts.class {
        ImageClass::Sampled {
            kind: ScalarKind::Float,
            ..
        } => Scalar::F32,
        ImageClass::Sampled {
            kind: ScalarKind::Sint,
            ..
        } => Scalar::I32,
        ImageClass::Sampled {
            kind: ScalarKind::Uint,
            ..
        } => Scalar::U32,
        ImageClass::Depth { .. } => Scalar::F32,
        ImageClass::External => Scalar::F32,
        ImageClass::Storage { format, .. } => image_texel_scalar(ImageClass::Storage {
            format,
            access: StorageAccess::NONE,
        }),
        _ => Scalar::F32,
    };
    // Sampling a depth image (comparison sampling, `textureSampleCompare*` or
    // plain `textureSample` on `texture_depth_*`) yields a scalar f32; a
    // depth gather (textureGatherCompare) yields vec4<f32>. Every other
    // sampled/external image yields vec4 of its texel scalar.
    if matches!(facts.class, ImageClass::Depth { .. }) && gather.is_none() {
        return ResolvedType::value(ResolvedBase::Scalar(scalar));
    }
    ResolvedType::value(ResolvedBase::Vector {
        size: VectorSize::Quad,
        scalar,
    })
}

fn validate_image_sample(
    env: &ExprEnv,
    image: ExpressionHandle,
    sampler: ExpressionHandle,
    gather: Option<SwizzleComponent>,
    coordinate: ExpressionHandle,
    array_index: Option<ExpressionHandle>,
    offset: Option<ExpressionHandle>,
    level: SampleLevel,
    depth_ref: Option<ExpressionHandle>,
    clamp_to_edge: bool,
) -> Result<ResolvedType, ValidationError> {
    let module = env.module;
    let image_ty = env.operand_type(image)?;
    let facts = image_facts(
        env,
        image_ty,
        image,
        "the image operand of an image sample must be a value of an image type",
    )?;
    let sampler_ty = env.operand_type(sampler)?;
    let sampler_is_comparison = sampler_comparison(env, sampler_ty, sampler)?;
    if facts.arrayed != array_index.is_some() {
        return Err(env.error_with(
            ValidationErrorKind::InvalidImageOperation,
            "an image array index must be present exactly when the sampled image is arrayed",
            env.expr_context().with_operand(image),
        ));
    }
    if let Some(handle) = array_index {
        let value = env.operand_type(handle)?;
        if value.space.is_some() {
            return Err(env.error_with(
                ValidationErrorKind::InvalidImageOperation,
                "an image array index must be an integer scalar value",
                env.expr_context().with_operand(handle),
            ));
        }
        match shape_of_base(module, value.base) {
            Some((None, scalar)) if integer_scalar(scalar) => {}
            _ => {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidImageOperation,
                    "an image array index must be an integer scalar value",
                    env.expr_context().with_operand(handle),
                ))
            }
        }
    }
    let mut image_depth = false;
    let mut external = false;
    match facts.class {
        ImageClass::Sampled { kind, multi } => {
            if multi {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageClass,
                    "multisampled images cannot be sampled; use textureLoad",
                ));
            }
            if kind != ScalarKind::Float && gather.is_none() {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageClass,
                    "integer sampled images can only be accessed with a gather operation",
                ));
            }
        }
        ImageClass::Depth { multi } => {
            if multi {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageClass,
                    "multisampled depth images cannot be sampled; use textureLoad",
                ));
            }
            image_depth = true;
        }
        ImageClass::External => external = true,
        ImageClass::Storage { .. } => {
            return Err(env.error(
                ValidationErrorKind::InvalidImageClass,
                "storage images cannot be sampled; use textureLoad or textureStore",
            ))
        }
    }
    if sampler_is_comparison != depth_ref.is_some() || (sampler_is_comparison && !image_depth) {
        return Err(env.error(
            ValidationErrorKind::InvalidImageOperation,
            "comparison sampling mismatch: a comparison sampler requires a depth image and a depth reference, and neither may be used with a non-depth image",
        ));
    }
    let coordinate_ty = env.operand_type(coordinate)?;
    if coordinate_ty.space.is_some() {
        return Err(env.error_with(
            ValidationErrorKind::InvalidImageOperation,
            "an image sample coordinate must be a floating-point scalar/vector value",
            env.expr_context().with_operand(coordinate),
        ));
    }
    let components = sample_coordinate_component_count(facts.dim);
    let coordinate_shape = match shape_of_base(module, coordinate_ty.base) {
        Some(value) => value,
        None => {
            return Err(env.error_with(
                ValidationErrorKind::InvalidImageOperation,
                "an image sample coordinate must be a floating-point scalar/vector value",
                env.expr_context().with_operand(coordinate),
            ))
        }
    };
    if coordinate_shape.1.kind != ScalarKind::Float
        || !shape_matches_components(coordinate_shape, components)
    {
        return Err(env.error_with(
            ValidationErrorKind::InvalidImageOperation,
            "the image sample coordinate type does not match the image dimension",
            env.expr_context().with_operand(coordinate),
        ));
    }
    if let Some(handle) = offset {
        if env.operand_kind(handle) != ExpressionKind::Const {
            return Err(env.error_with(
                ValidationErrorKind::InvalidImageOperation,
                "a sample offset must be a constant expression",
                env.expr_context().with_operand(handle),
            ));
        }
        let value = env.operand_type(handle)?;
        if value.space.is_some() {
            return Err(env.error_with(
                ValidationErrorKind::InvalidImageOperation,
                "a sample offset must be a signed integer scalar/vector constant matching the image dimension",
                env.expr_context().with_operand(handle),
            ));
        }
        match shape_of_base(module, value.base) {
            Some(shape)
                if shape.1.kind == ScalarKind::Sint
                    && shape_matches_components(shape, components) => {}
            _ => {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidImageOperation,
                    "a sample offset must be a signed integer scalar/vector constant matching the image dimension",
                    env.expr_context().with_operand(handle),
                ))
            }
        }
    }
    if let Some(handle) = depth_ref {
        let value = env.operand_type(handle)?;
        let shape_ok = value.space.is_none()
            && match shape_of_base(module, value.base) {
                Some((None, scalar)) => scalar.kind == ScalarKind::Float,
                _ => false,
            };
        if !shape_ok {
            return Err(env.error_with(
                ValidationErrorKind::InvalidImageOperation,
                "a depth reference must be a floating-point scalar value",
                env.expr_context().with_operand(handle),
            ));
        }
        match level {
            SampleLevel::Auto | SampleLevel::Zero => {}
            _ => {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageOperation,
                    "a depth reference allows only Auto or Zero sample levels",
                ))
            }
        }
    }
    if let Some(component) = gather {
        match facts.dim {
            ImageDimension::D2 | ImageDimension::Cube => {}
            _ => {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageOperation,
                    "gather requires a 2D or cube image",
                ))
            }
        }
        if image_depth && component != SwizzleComponent::X {
            return Err(env.error(
                ValidationErrorKind::InvalidImageOperation,
                "a gather from a depth image must use component X",
            ));
        }
        match level {
            SampleLevel::Zero => {}
            _ => {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageOperation,
                    "gather requires sample level Zero",
                ))
            }
        }
    }
    match level {
        SampleLevel::Auto | SampleLevel::Zero => {}
        SampleLevel::Exact(handle) => {
            let value = env.operand_type(handle)?;
            let shape = match shape_of_base(module, value.base) {
                Some(shape) if value.space.is_none() && shape.0.is_none() => shape,
                _ => {
                    return Err(env.error_with(
                        ValidationErrorKind::InvalidImageOperation,
                        "an exact sample level must be a scalar value",
                        env.expr_context().with_operand(handle),
                    ))
                }
            };
            let ok = if image_depth {
                integer_scalar(shape.1)
            } else {
                shape.1.kind == ScalarKind::Float
            };
            if !ok {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidImageOperation,
                    "an exact sample level has the wrong scalar kind for this image class",
                    env.expr_context().with_operand(handle),
                ));
            }
        }
        SampleLevel::Bias(handle) => {
            let value = env.operand_type(handle)?;
            let ok = value.space.is_none()
                && match shape_of_base(module, value.base) {
                    Some((None, scalar)) => scalar.kind == ScalarKind::Float,
                    _ => false,
                };
            if !ok {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidImageOperation,
                    "a sample bias must be a floating-point scalar value",
                    env.expr_context().with_operand(handle),
                ));
            }
            let bias_class_ok = match facts.class {
                ImageClass::Sampled {
                    kind: ScalarKind::Float,
                    multi: false,
                } => facts.dim != ImageDimension::D1,
                _ => false,
            };
            if !bias_class_ok {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageOperation,
                    "a sample bias is only valid for non-multisampled, non-arrayed 2D/3D/cube float sampled images",
                ));
            }
        }
        SampleLevel::Gradient { x, y } => {
            let pair = [x, y];
            let mut i = 0;
            while i < pair.len() {
                let handle = pair[i];
                let value = env.operand_type(handle)?;
                let ok = value.space.is_none()
                    && match shape_of_base(module, value.base) {
                        Some(shape) => {
                            shape.1.kind == ScalarKind::Float
                                && shape_matches_components(shape, components)
                        }
                        None => false,
                    };
                if !ok {
                    return Err(env.error_with(
                        ValidationErrorKind::InvalidImageOperation,
                        "sample gradients must be floating-point scalars/vectors matching the image dimension",
                        env.expr_context().with_operand(handle),
                    ));
                }
                i += 1;
            }
        }
    }
    if clamp_to_edge {
        let class_ok = match facts.class {
            ImageClass::Sampled {
                kind: ScalarKind::Float,
                multi: false,
            } => true,
            ImageClass::External => true,
            _ => false,
        };
        if !class_ok
            || facts.dim != ImageDimension::D2
            || gather.is_some()
            || array_index.is_some()
            || offset.is_some()
            || level != SampleLevel::Zero
            || depth_ref.is_some()
        {
            return Err(env.error(
                ValidationErrorKind::InvalidImageOperation,
                "clamp_to_edge is only supported for 2D non-arrayed float sampled/external images with level Zero and no gather, offset or depth comparison",
            ));
        }
    }
    if external && !clamp_to_edge {
        return Err(env.error(
            ValidationErrorKind::InvalidImageOperation,
            "external textures must be sampled with clamp_to_edge",
        ));
    }
    Ok(image_sample_result(facts, gather))
}

fn validate_image_load(
    env: &ExprEnv,
    image: ExpressionHandle,
    coordinate: ExpressionHandle,
    array_index: Option<ExpressionHandle>,
    sample: Option<ExpressionHandle>,
    level: Option<ExpressionHandle>,
) -> Result<ResolvedType, ValidationError> {
    let module = env.module;
    let image_ty = env.operand_type(image)?;
    let facts = image_facts(
        env,
        image_ty,
        image,
        "the image operand of textureLoad must be a value of an image type",
    )?;
    match facts.class {
        ImageClass::External => {
            return Err(env.error(
                ValidationErrorKind::InvalidImageClass,
                "external textures cannot be loaded; they must be sampled",
            ))
        }
        _ => {}
    }
    let components = match coordinate_component_count(facts.dim) {
        Some(value) => value,
        None => {
            return Err(env.error(
                ValidationErrorKind::InvalidImageOperation,
                "cube images cannot be loaded with textureLoad",
            ))
        }
    };
    let coordinate_ty = env.operand_type(coordinate)?;
    let coordinate_ok = coordinate_ty.space.is_none()
        && match shape_of_base(module, coordinate_ty.base) {
            Some(shape) => {
                integer_scalar(shape.1) && shape_matches_components(shape, components)
            }
            None => false,
        };
    if !coordinate_ok {
        return Err(env.error_with(
            ValidationErrorKind::InvalidImageOperation,
            "a textureLoad coordinate must be an integer scalar/vector matching the image dimension",
            env.expr_context().with_operand(coordinate),
        ));
    }
    if facts.arrayed != array_index.is_some() {
        return Err(env.error_with(
            ValidationErrorKind::InvalidImageOperation,
            "an image array index must be present exactly when the image is arrayed",
            env.expr_context().with_operand(image),
        ));
    }
    if let Some(handle) = array_index {
        if !is_i32_or_u32_scalar(env, env.operand_type(handle)?) {
            return Err(env.error_with(
                ValidationErrorKind::InvalidImageOperation,
                "an image array index must be an i32 or u32 scalar value",
                env.expr_context().with_operand(handle),
            ));
        }
    }
    let multisampled = image_is_multisampled(facts.class);
    match (sample, multisampled) {
        (None, false) => {}
        (Some(handle), true) => {
            if !is_i32_or_u32_scalar(env, env.operand_type(handle)?) {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidImageOperation,
                    "a textureLoad sample index must be an i32 or u32 scalar value",
                    env.expr_context().with_operand(handle),
                ));
            }
        }
        (Some(handle), false) => {
            return Err(env.error_with(
                ValidationErrorKind::InvalidImageOperation,
                "a sample index was supplied for a non-multisampled image",
                env.expr_context().with_operand(handle),
            ))
        }
        (None, true) => {
            return Err(env.error(
                ValidationErrorKind::InvalidImageOperation,
                "a multisampled image requires a sample index for textureLoad",
            ))
        }
    }
    let mipmapped = image_is_mipmapped(facts.class);
    match (level, mipmapped) {
        (None, false) => {}
        (Some(handle), true) => {
            let value = env.operand_type(handle)?;
            let ok = value.space.is_none()
                && match shape_of_base(module, value.base) {
                    Some((None, scalar)) => integer_scalar(scalar),
                    _ => false,
                };
            if !ok {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidImageOperation,
                    "a textureLoad mip level must be an integer scalar value",
                    env.expr_context().with_operand(handle),
                ));
            }
        }
        (Some(handle), false) => {
            return Err(env.error_with(
                ValidationErrorKind::InvalidImageOperation,
                "a mip level was supplied for an image that has no mip levels",
                env.expr_context().with_operand(handle),
            ))
        }
        (None, true) => {
            return Err(env.error(
                ValidationErrorKind::InvalidImageOperation,
                "a mipmapped image requires a mip level for textureLoad",
            ))
        }
    }
    let scalar = image_texel_scalar(facts.class);
    // Loading a texel from a depth image yields a scalar f32 in WGSL/naga;
    // sampled and storage images yield vec4 of the texel scalar.
    if matches!(facts.class, ImageClass::Depth { .. }) {
        return Ok(ResolvedType::value(ResolvedBase::Scalar(scalar)));
    }
    Ok(ResolvedType::value(ResolvedBase::Vector {
        size: VectorSize::Quad,
        scalar,
    }))
}

fn is_i32_or_u32_scalar(env: &ExprEnv, value: ResolvedType) -> bool {
    if value.space.is_some() {
        return false;
    }
    match shape_of_base(env.module, value.base) {
        Some((None, scalar)) => scalar == Scalar::I32 || scalar == Scalar::U32,
        _ => false,
    }
}

fn validate_image_query(
    env: &ExprEnv,
    image: ExpressionHandle,
    query: ImageQuery,
) -> Result<ResolvedType, ValidationError> {
    let image_ty = env.operand_type(image)?;
    let facts = image_facts(
        env,
        image_ty,
        image,
        "the image operand of an image query must be a value of an image type",
    )?;
    match query {
        ImageQuery::Size { level: None } => {}
        ImageQuery::Size { level: Some(handle) } => {
            if !is_i32_or_u32_scalar(env, env.operand_type(handle)?) {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidImageOperation,
                    "an image size level must be an i32 or u32 scalar value",
                    env.expr_context().with_operand(handle),
                ));
            }
            if !image_is_mipmapped(facts.class) {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageClass,
                    "this image class has no mip levels",
                ));
            }
        }
        ImageQuery::NumLevels => {
            if !image_is_mipmapped(facts.class) {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageClass,
                    "textureNumLevels requires a mipmapped image",
                ));
            }
        }
        ImageQuery::NumLayers => {
            if !facts.arrayed {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageClass,
                    "textureNumLayers requires an arrayed image",
                ));
            }
        }
        ImageQuery::NumSamples => {
            if !image_is_multisampled(facts.class) {
                return Err(env.error(
                    ValidationErrorKind::InvalidImageClass,
                    "textureNumSamples requires a multisampled image",
                ));
            }
        }
    }
    let base = match query {
        ImageQuery::Size { .. } => match facts.dim {
            ImageDimension::D1 => ResolvedBase::Scalar(Scalar::U32),
            ImageDimension::D2 => ResolvedBase::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::U32,
            },
            ImageDimension::D3 => ResolvedBase::Vector {
                size: VectorSize::Tri,
                scalar: Scalar::U32,
            },
            ImageDimension::Cube => ResolvedBase::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::U32,
            },
        },
        _ => ResolvedBase::Scalar(Scalar::U32),
    };
    Ok(ResolvedType::value(base))
}

fn bitcast_byte_size(module: &Module, base: ResolvedBase) -> Option<u32> {
    match base {
        ResolvedBase::Scalar(scalar) => {
            if numeric_scalar(scalar) && !scalar.is_abstract() {
                Some(scalar.width as u32)
            } else {
                None
            }
        }
        ResolvedBase::Vector { size, scalar } => {
            if numeric_scalar(scalar) && !scalar.is_abstract() {
                Some(size.count() * (scalar.width as u32))
            } else {
                None
            }
        }
        ResolvedBase::Type(handle) => match module.type_inner(handle) {
            Some(TypeInner::Scalar(scalar)) => {
                if numeric_scalar(*scalar) && !scalar.is_abstract() {
                    Some(scalar.width as u32)
                } else {
                    None
                }
            }
            Some(TypeInner::Vector { size, scalar }) => {
                if numeric_scalar(*scalar) && !scalar.is_abstract() {
                    Some(size.count() * (scalar.width as u32))
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn cast_result(
    env: &ExprEnv,
    source: ResolvedType,
    target: Scalar,
) -> Result<ResolvedType, ValidationError> {
    if source.space.is_some() {
        return Err(env.error(
            ValidationErrorKind::InvalidCastOperand,
            "as requires a scalar, vector or matrix value operand",
        ));
    }
    if let Err(problem) = check_scalar(target, env.options.capabilities) {
        return Err(scalar_problem_error(problem, env.expr_context()));
    }
    let base = match source.base {
        ResolvedBase::Scalar(_) => ResolvedBase::Scalar(target),
        ResolvedBase::Vector { size, .. } => ResolvedBase::Vector {
            size,
            scalar: target,
        },
        ResolvedBase::Matrix { columns, rows, .. } => {
            if target.kind != ScalarKind::Float {
                return Err(env.error(
                    ValidationErrorKind::InvalidCastOperand,
                    "a matrix can only be converted to a floating-point scalar kind",
                ));
            }
            ResolvedBase::Matrix {
                columns,
                rows,
                scalar: target,
            }
        }
        ResolvedBase::Type(handle) => match env.module.type_inner(handle) {
            Some(TypeInner::Scalar(_)) => ResolvedBase::Scalar(target),
            Some(TypeInner::Vector { size, .. }) => ResolvedBase::Vector {
                size: *size,
                scalar: target,
            },
            Some(TypeInner::Matrix { columns, rows, .. }) => {
                if target.kind != ScalarKind::Float {
                    return Err(env.error(
                        ValidationErrorKind::InvalidCastOperand,
                        "a matrix can only be converted to a floating-point scalar kind",
                    ));
                }
                ResolvedBase::Matrix {
                    columns: *columns,
                    rows: *rows,
                    scalar: target,
                }
            }
            _ => {
                return Err(env.error(
                    ValidationErrorKind::InvalidCastOperand,
                    "as requires a scalar, vector or matrix operand",
                ))
            }
        },
    };
    Ok(ResolvedType::value(base))
}

fn resolve_expression(
    env: &ExprEnv,
    expression: &Expression,
) -> Result<ResolvedType, ValidationError> {
    let module = env.module;
    match expression {
        Expression::Literal(literal) => {
            if literal.is_abstract() {
                return Err(env.error(
                    ValidationErrorKind::AbstractLiteral,
                    "abstract numeric literals are only allowed before concretization and are invalid in a validated module",
                ));
            }
            let finite = match literal {
                Literal::F32(value) => value.is_finite(),
                Literal::F64(value) => value.is_finite(),
                Literal::F16(value) => value.is_finite(),
                _ => true,
            };
            if !finite {
                return Err(env.error(
                    ValidationErrorKind::LiteralNotFinite,
                    "floating-point literals must be finite (not NaN or infinite)",
                ));
            }
            let scalar = literal.scalar();
            if let Err(problem) = check_scalar(scalar, env.options.capabilities) {
                return Err(scalar_problem_error(problem, env.expr_context()));
            }
            Ok(ResolvedType::value(ResolvedBase::Scalar(scalar)))
        }
        Expression::Constant(handle) => {
            let constant = env.require_constant(*handle)?;
            let info = env.require_type(constant.ty)?;
            if !info.flags.contains(TypeFlags::CONSTRUCTIBLE) {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidConstantType,
                    "a constant's type must be constructible",
                    env.expr_context().with_constant(*handle),
                ));
            }
            Ok(value_of_type_handle(constant.ty))
        }
        Expression::Override(handle) => {
            let over = env.require_override(*handle)?;
            let _ = env.require_type(over.ty)?;
            Ok(value_of_type_handle(over.ty))
        }
        Expression::ZeroValue(ty) => {
            let info = env.require_type(*ty)?;
            if !info.flags.contains(TypeFlags::CONSTRUCTIBLE) {
                return Err(env.error(
                    ValidationErrorKind::InvalidZeroValueType,
                    "zero_value requires a constructible type",
                ));
            }
            Ok(value_of_type_handle(*ty))
        }
        Expression::Compose { ty, components } => {
            let info = env.require_type(*ty)?;
            let inner = match module.type_inner(*ty) {
                Some(value) => value,
                None => {
                    return Err(env.error_with(
                        ValidationErrorKind::InvalidHandle,
                        "type handle is out of range of module.types",
                        env.expr_context().with_type(*ty),
                    ))
                }
            };
            match inner {
                TypeInner::Vector { size, scalar } => {
                    if components.len() != size.count() as usize {
                        return Err(env.error(
                            ValidationErrorKind::ComposeComponentCount,
                            "a vector constructor must have one component per vector lane",
                        ));
                    }
                    let expected = ResolvedType::value(ResolvedBase::Scalar(*scalar));
                    let mut i = 0;
                    while i < components.len() {
                        let component = env.operand_type(components[i])?;
                        if !resolved_equal(module, component, expected) {
                            return Err(env.error_with(
                                ValidationErrorKind::ComposeComponentType,
                                "vector constructor component does not match the vector scalar type",
                                env.expr_context().with_operand(components[i]),
                            ));
                        }
                        i += 1;
                    }
                }
                TypeInner::Matrix {
                    columns,
                    rows,
                    scalar,
                } => {
                    if components.len() != columns.count() as usize {
                        return Err(env.error(
                            ValidationErrorKind::ComposeComponentCount,
                            "a matrix constructor must have one column vector component per column",
                        ));
                    }
                    let expected = ResolvedType::value(ResolvedBase::Vector {
                        size: *rows,
                        scalar: *scalar,
                    });
                    let mut i = 0;
                    while i < components.len() {
                        let component = env.operand_type(components[i])?;
                        if !resolved_equal(module, component, expected) {
                            return Err(env.error_with(
                                ValidationErrorKind::ComposeComponentType,
                                "matrix constructor component must be a column vector of the matrix row size and scalar type",
                                env.expr_context().with_operand(components[i]),
                            ));
                        }
                        i += 1;
                    }
                }
                TypeInner::Array { base, size, .. } => {
                    match size {
                        ArraySize::Constant(count) => {
                            if components.len() != *count as usize {
                                return Err(env.error(
                                    ValidationErrorKind::ComposeComponentCount,
                                    "an array constructor must have exactly as many components as its constant length",
                                ));
                            }
                        }
                        ArraySize::Pending(_) => {
                            let _ = info;
                        }
                        ArraySize::Dynamic => {
                            return Err(env.error(
                                ValidationErrorKind::InvalidComposeType,
                                "a runtime-sized array cannot be constructed",
                            ))
                        }
                    }
                    let expected = value_of_type_handle(*base);
                    let mut i = 0;
                    while i < components.len() {
                        let component = env.operand_type(components[i])?;
                        if !resolved_equal(module, component, expected) {
                            return Err(env.error_with(
                                ValidationErrorKind::ComposeComponentType,
                                "array constructor component does not match the array element type",
                                env.expr_context().with_operand(components[i]),
                            ));
                        }
                        i += 1;
                    }
                }
                TypeInner::Struct { members, .. } => {
                    if components.len() != members.len() {
                        return Err(env.error(
                            ValidationErrorKind::ComposeComponentCount,
                            "a struct constructor must have exactly one component per member",
                        ));
                    }
                    let mut i = 0;
                    while i < components.len() {
                        let component = env.operand_type(components[i])?;
                        let expected = value_of_type_handle(members[i].ty);
                        if !resolved_equal(module, component, expected) {
                            return Err(env.error_with(
                                ValidationErrorKind::ComposeComponentType,
                                "struct constructor component does not match the member type",
                                env.expr_context().with_operand(components[i]),
                            ));
                        }
                        i += 1;
                    }
                }
                _ => {
                    return Err(env.error(
                        ValidationErrorKind::InvalidComposeType,
                        "compose requires a vector, matrix, array or struct target type",
                    ))
                }
            }
            Ok(value_of_type_handle(*ty))
        }
        Expression::AccessIndex { base, index } => {
            let base_ty = env.operand_type(*base)?;
            let element = match access_element(module, base_ty.base, false, *index, None) {
                Ok(value) => value,
                Err(failure) => return Err(access_failure_error(env, failure, *base)),
            };
            Ok(match base_ty.space {
                Some(space) => ResolvedType::pointer(element, space),
                None => ResolvedType::value(element),
            })
        }
        Expression::Access { base, index } => {
            let base_ty = env.operand_type(*base)?;
            // First validate that the base is indexable at all.
            if let Err(failure) = access_element(module, base_ty.base, true, 0, None) {
                return Err(access_failure_error(env, failure, *base));
            }
            let index_ty = env.operand_type(*index)?;
            let index_shape = if index_ty.space.is_none() {
                shape_of_base(module, index_ty.base)
            } else {
                None
            };
            match index_shape {
                Some((None, scalar)) if integer_scalar(scalar) => {}
                _ => {
                    return Err(env.error_with(
                        ValidationErrorKind::InvalidAccessIndexType,
                        "the index of a dynamic access must be an integer scalar value",
                        env.expr_context().with_operand(*index),
                    ))
                }
            }
            let known = literal_int_value(env.expressions, *index);
            let element = match access_element(module, base_ty.base, true, 0, known) {
                Ok(value) => value,
                Err(failure) => return Err(access_failure_error(env, failure, *base)),
            };
            Ok(match base_ty.space {
                Some(space) => ResolvedType::pointer(element, space),
                None => ResolvedType::value(element),
            })
        }
        Expression::Splat { size, value } => {
            let value_ty = env.operand_type(*value)?;
            if value_ty.space.is_some() {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidSplatOperand,
                    "splat requires a scalar value",
                    env.expr_context().with_operand(*value),
                ));
            }
            match shape_of_base(module, value_ty.base) {
                Some((None, scalar)) => Ok(ResolvedType::value(ResolvedBase::Vector {
                    size: *size,
                    scalar,
                })),
                _ => Err(env.error_with(
                    ValidationErrorKind::InvalidSplatOperand,
                    "splat requires a scalar value",
                    env.expr_context().with_operand(*value),
                )),
            }
        }
        Expression::Swizzle {
            size,
            vector,
            pattern,
        } => {
            let vector_ty = env.operand_type(*vector)?;
            let shape = if vector_ty.space.is_none() {
                shape_of_base(module, vector_ty.base)
            } else {
                None
            };
            match shape {
                Some((Some(source_size), scalar)) => {
                    let mut i = 0;
                    while i < size.index() {
                        if pattern[i].index() >= source_size.index() {
                            return Err(env.error(
                                ValidationErrorKind::InvalidSwizzleComponent,
                                "a swizzle component is outside the source vector size",
                            ));
                        }
                        i += 1;
                    }
                    Ok(ResolvedType::value(ResolvedBase::Vector {
                        size: *size,
                        scalar,
                    }))
                }
                _ => Err(env.error_with(
                    ValidationErrorKind::InvalidSwizzleOperand,
                    "swizzle requires a vector value",
                    env.expr_context().with_operand(*vector),
                )),
            }
        }
        Expression::FunctionArgument(index) => {
            let function = match env.function {
                Some(value) => value,
                None => {
                    return Err(env.error(
                        ValidationErrorKind::ExpressionNotAllowedInGlobal,
                        "function arguments are not allowed in global expressions",
                    ))
                }
            };
            if (*index as usize) >= function.arguments.len() {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidFunctionArgument,
                    "function_argument index is out of range of the function's arguments",
                    env.expr_context().with_argument_index(*index),
                ));
            }
            let argument = &function.arguments[*index as usize];
            let _ = env.require_type(argument.ty)?;
            Ok(resolution_of_type_handle(module, argument.ty))
        }
        Expression::GlobalVariable(handle) => {
            let variable = env.require_global_variable(*handle)?;
            let _ = env.require_type(variable.ty)?;
            if variable.space == AddressSpace::Handle {
                Ok(value_of_type_handle(variable.ty))
            } else {
                Ok(ResolvedType::pointer(
                    ResolvedBase::Type(variable.ty),
                    variable.space,
                ))
            }
        }
        Expression::LocalVariable(handle) => {
            let local = env.require_local_variable(*handle)?;
            let _ = env.require_type(local.ty)?;
            Ok(ResolvedType::pointer(
                ResolvedBase::Type(local.ty),
                AddressSpace::Function,
            ))
        }
        Expression::Load { pointer } => {
            let pointer_ty = env.operand_type(*pointer)?;
            let space = match pointer_ty.space {
                Some(value) => value,
                None => {
                    return Err(env.error_with(
                        ValidationErrorKind::InvalidLoadOperand,
                        "load requires a pointer operand",
                        env.expr_context().with_operand(*pointer),
                    ))
                }
            };
            let _ = space;
            match pointer_ty.base {
                ResolvedBase::Scalar(_)
                | ResolvedBase::Vector { .. }
                | ResolvedBase::Matrix { .. } => Ok(ResolvedType::value(pointer_ty.base)),
                ResolvedBase::Type(handle) => {
                    let inner = module.type_inner(handle);
                    if let Some(TypeInner::Atomic(scalar)) = inner {
                        return Ok(ResolvedType::value(ResolvedBase::Scalar(*scalar)));
                    }
                    if matches!(inner, Some(TypeInner::RayQuery { .. })) {
                        return Err(env.error_with(
                            ValidationErrorKind::InvalidLoadOperand,
                            "a ray query cannot be loaded as a value",
                            env.expr_context().with_operand(*pointer),
                        ));
                    }
                    let sized = match env.type_infos.get(handle.index()) {
                        Some(info) => info.flags.contains(TypeFlags::SIZED),
                        None => false,
                    };
                    if !sized {
                        return Err(env.error_with(
                            ValidationErrorKind::InvalidLoadOperand,
                            "cannot load an unsized value (runtime-sized array or struct ending in one) through a pointer",
                            env.expr_context().with_operand(*pointer),
                        ));
                    }
                    Ok(value_of_type_handle(handle))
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
        } => validate_image_sample(
            env,
            *image,
            *sampler,
            *gather,
            *coordinate,
            *array_index,
            *offset,
            *level,
            *depth_ref,
            *clamp_to_edge,
        ),
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => validate_image_load(env, *image, *coordinate, *array_index, *sample, *level),
        Expression::ImageQuery { image, query } => validate_image_query(env, *image, *query),
        Expression::Unary { op, expr } => {
            let operand = env.operand_type(*expr)?;
            match unary_result(module, *op, operand) {
                Ok(result) => Ok(result),
                Err(message) => Err(env.error_with(
                    ValidationErrorKind::InvalidUnaryOperand,
                    message,
                    env.expr_context().with_operand(*expr),
                )),
            }
        }
        Expression::Binary { op, left, right } => {
            let left_ty = env.operand_type(*left)?;
            let right_ty = env.operand_type(*right)?;
            match binary_result(module, *op, left_ty, right_ty) {
                Ok(result) => Ok(result),
                Err(message) => Err(env.error(ValidationErrorKind::InvalidBinaryOperand, message)),
            }
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            let condition_ty = env.operand_type(*condition)?;
            let accept_ty = env.operand_type(*accept)?;
            let reject_ty = env.operand_type(*reject)?;
            match select_result(module, condition_ty, accept_ty, reject_ty) {
                Ok(result) => Ok(result),
                Err(message) => Err(env.error(ValidationErrorKind::InvalidSelectOperand, message)),
            }
        }
        Expression::Derivative { expr, .. } => {
            let operand = env.operand_type(*expr)?;
            let shape = if operand.space.is_none() {
                shape_of_base(module, operand.base)
            } else {
                None
            };
            match shape {
                Some((_, scalar)) if scalar.kind == ScalarKind::Float && scalar.width >= 4 => {
                    Ok(operand)
                }
                _ => Err(env.error_with(
                    ValidationErrorKind::InvalidDerivativeOperand,
                    "derivatives can only be taken from scalar or vector floating-point values of at least 32 bits",
                    env.expr_context().with_operand(*expr),
                )),
            }
        }
        Expression::Relational { fun, argument } => {
            let operand = env.operand_type(*argument)?;
            let shape = if operand.space.is_none() {
                shape_of_base(module, operand.base)
            } else {
                None
            };
            match (fun, shape) {
                (
                    RelationalFunction::All | RelationalFunction::Any,
                    Some((Some(_), scalar)),
                ) if scalar.kind == ScalarKind::Bool => {
                    Ok(ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL)))
                }
                (
                    RelationalFunction::IsNan | RelationalFunction::IsInf,
                    Some((_, scalar)),
                ) if scalar.kind == ScalarKind::Float => match shape {
                    Some((Some(size), _)) => Ok(ResolvedType::value(ResolvedBase::Vector {
                        size,
                        scalar: Scalar::BOOL,
                    })),
                    _ => Ok(ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL))),
                },
                _ => Err(env.error_with(
                    ValidationErrorKind::InvalidRelationalOperand,
                    "all/any require a bool vector; isNan/isInf require a floating-point scalar or vector",
                    env.expr_context().with_operand(*argument),
                )),
            }
        }
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => {
            let mut actuals: Vec<ResolvedType> = Vec::new();
            actuals.push(env.operand_type(*arg)?);
            let mut count_ok = true;
            match arg1 {
                Some(handle) => {
                    actuals.push(env.operand_type(*handle)?);
                    match arg2 {
                        Some(handle2) => {
                            actuals.push(env.operand_type(*handle2)?);
                            match arg3 {
                                Some(handle3) => {
                                    actuals.push(env.operand_type(*handle3)?);
                                }
                                None => {}
                            }
                        }
                        None => {
                            if arg3.is_some() {
                                count_ok = false;
                            }
                        }
                    }
                }
                None => {
                    if arg2.is_some() || arg3.is_some() {
                        count_ok = false;
                    }
                }
            }
            if !count_ok {
                return Err(env.error(
                    ValidationErrorKind::InvalidMathCall,
                    "math arguments must be supplied contiguously (arg, arg1, arg2, arg3)",
                ));
            }
            math_result(env, *fun, &actuals)
        }
        Expression::As { expr, target } => {
            let source = env.operand_type(*expr)?;
            cast_result(env, source, *target)
        }
        Expression::Bitcast { expr, ty } => {
            let source = env.operand_type(*expr)?;
            let source_bytes = match bitcast_byte_size(module, source.base) {
                Some(value) => value,
                None => {
                    return Err(env.error_with(
                        ValidationErrorKind::InvalidBitcastType,
                        "bitcast source must be a numeric scalar or vector value",
                        env.expr_context().with_operand(*expr),
                    ))
                }
            };
            let _ = env.require_type(*ty)?;
            let target_bytes = match bitcast_byte_size(module, ResolvedBase::Type(*ty)) {
                Some(value) => value,
                None => {
                    return Err(env.error_with(
                        ValidationErrorKind::InvalidBitcastType,
                        "bitcast target must be a numeric scalar or vector type",
                        env.expr_context().with_type(*ty),
                    ))
                }
            };
            if source_bytes != target_bytes {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidBitcastType,
                    "bitcast source and target must have the same byte width",
                    env.expr_context().with_type(*ty),
                ));
            }
            Ok(value_of_type_handle(*ty))
        }
        Expression::CallResult(function) => {
            let callee = env.require_function(*function)?;
            let result = match &callee.result {
                Some(value) => value,
                None => {
                    return Err(env.error(
                        ValidationErrorKind::InvalidCallResult,
                        "call_result used for a function that has no result value",
                    ))
                }
            };
            let _ = env.require_type(result.ty)?;
            Ok(value_of_type_handle(result.ty))
        }
        Expression::AtomicResult { ty, comparison } => {
            let _ = env.require_type(*ty)?;
            let inner = module.type_inner(*ty);
            if *comparison {
                let ok = match inner {
                    Some(TypeInner::Struct { members, .. }) => {
                        if members.len() != 2 {
                            false
                        } else {
                            let name0_ok = match &members[0].name {
                                Some(name) => name.as_str() == "old_value",
                                None => false,
                            };
                            let name1_ok = match &members[1].name {
                                Some(name) => name.as_str() == "exchanged",
                                None => false,
                            };
                            let scalar0 = scalar_of_type_handle(module, members[0].ty);
                            let scalar1 = scalar_of_type_handle(module, members[1].ty);
                            match (scalar0, scalar1) {
                                (Some(a), Some(b)) => name0_ok && name1_ok && a == b,
                                _ => false,
                            }
                        }
                    }
                    _ => false,
                };
                if !ok {
                    return Err(env.error_with(
                        ValidationErrorKind::InvalidAtomicResultType,
                        "a comparison atomic result type must be a struct with old_value/exchanged scalar members of the same type",
                        env.expr_context().with_type(*ty),
                    ));
                }
            } else {
                let ok = match inner {
                    Some(TypeInner::Scalar(_)) => true,
                    _ => false,
                };
                if !ok {
                    return Err(env.error_with(
                        ValidationErrorKind::InvalidAtomicResultType,
                        "a non-comparison atomic result type must be a scalar type",
                        env.expr_context().with_type(*ty),
                    ));
                }
            }
            Ok(value_of_type_handle(*ty))
        }
        Expression::WorkGroupUniformLoadResult { ty } => {
            let info = env.require_type(*ty)?;
            if !info.flags.contains(TypeFlags::CONSTRUCTIBLE) {
                return Err(env.error_with(
                    ValidationErrorKind::InvalidWorkGroupUniformLoadResultType,
                    "workgroupUniformLoad result type must be constructible",
                    env.expr_context().with_type(*ty),
                ));
            }
            Ok(value_of_type_handle(*ty))
        }
        Expression::ArrayLength(pointer) => {
            let pointer_ty = env.operand_type(*pointer)?;
            if pointer_ty.space.is_some() {
                if let ResolvedBase::Type(handle) = pointer_ty.base {
                    if let Some(TypeInner::Array {
                        size: ArraySize::Dynamic,
                        ..
                    }) = module.type_inner(handle)
                    {
                        return Ok(ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)));
                    }
                }
            }
            Err(env.error_with(
                ValidationErrorKind::InvalidArrayLengthOperand,
                "arrayLength requires a pointer to a runtime-sized array",
                env.expr_context().with_operand(*pointer),
            ))
        }
    }
}

// ===========================================================================
// Validation results (ModuleInfo)
// ===========================================================================

/// One `let` binding of a function, as recorded in [`FunctionInfo`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedExpressionInfo {
    /// The named expression.
    pub handle: ExpressionHandle,
    /// The name bound to it.
    pub name: String,
}

/// Per-function validation result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionInfo {
    /// Argument type handles, in parameter order.
    pub arguments: Vec<TypeHandle>,
    /// Result type handle, if the function returns a value.
    pub result: Option<TypeHandle>,
    /// Local-variable type handles, in arena order.
    pub local_variable_types: Vec<TypeHandle>,
    /// Resolved type of every expression in the function's expression arena.
    pub expression_types: Vec<ResolvedType>,
    /// Const/override/runtime classification of every expression.
    pub expression_kinds: Vec<ExpressionKind>,
    /// Named expressions (`let` bindings), in insertion order.
    pub named_expressions: Vec<NamedExpressionInfo>,
    /// Stages in which this function may be used, considering its own
    /// operations and (transitively) every function it calls. Entry points
    /// check that their stage is contained in this mask.
    pub stage_requirement: StageMask,
    /// Global variables used by this function or (transitively) by the
    /// functions it calls, in first-use order.
    pub used_globals: Vec<GlobalVariableHandle>,
    /// Module functions called directly by this function, in first-call order.
    pub called_functions: Vec<FunctionHandle>,
}

impl FunctionInfo {
    /// The resolved type of expression `handle`, if in range.
    pub fn expression_type(&self, handle: ExpressionHandle) -> Option<&ResolvedType> {
        self.expression_types.get(handle.index())
    }

    /// The kind of expression `handle`, if in range.
    pub fn expression_kind(&self, handle: ExpressionHandle) -> Option<ExpressionKind> {
        match self.expression_kinds.get(handle.index()) {
            Some(value) => Some(*value),
            None => None,
        }
    }

    /// The resolved type of argument `index`, if in range.
    pub fn argument_type(&self, index: u32) -> Option<TypeHandle> {
        match self.arguments.get(index as usize) {
            Some(value) => Some(*value),
            None => None,
        }
    }
}

/// Per-entry-point validation result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryPointInfo {
    /// The externally visible entry point name.
    pub name: String,
    /// The shader stage.
    pub stage: ShaderStage,
    /// The workgroup size as recorded on the entry point (`[0, 0, 0]` for
    /// vertex/fragment).
    pub workgroup_size: [u32; 3],
    /// The workgroup-size override expression handles, if present.
    pub workgroup_size_overrides: Option<[Option<ExpressionHandle>; 3]>,
    /// The entry point function's validation result (including stage
    /// requirements and transitive global uses).
    pub function: FunctionInfo,
    /// The `Binding` of each argument, as written on the argument itself
    /// (`None` when the type is a struct whose members carry bindings).
    pub argument_bindings: Vec<Option<Binding>>,
    /// The `Binding` of the result, as written on the result itself (`None`
    /// when the type is a struct whose members carry bindings).
    pub result_binding: Option<Binding>,
    /// Input `@location` indices in first-use order (argument order, then
    /// struct members).
    pub input_locations: Vec<u32>,
    /// Output `@location` indices in first-use order.
    pub output_locations: Vec<u32>,
    /// Input built-ins in first-use order, as originally written on the
    /// binding (so `BuiltIn::Position { invariant: true }` is preserved).
    /// Duplicate detection ignores the `Position` `invariant` flag, but this
    /// list and [`EntryPointInfo::has_input_builtin`] match it exactly.
    pub input_builtins: Vec<BuiltIn>,
    /// Output built-ins in first-use order, as originally written on the
    /// binding (so `BuiltIn::Position { invariant: true }` is preserved).
    /// Duplicate detection ignores the `Position` `invariant` flag, but this
    /// list and [`EntryPointInfo::has_output_builtin`] match it exactly.
    pub output_builtins: Vec<BuiltIn>,
}

impl EntryPointInfo {
    /// Whether the entry point uses a built-in as an input. The comparison is
    /// exact: `BuiltIn::Position { invariant: true }` and
    /// `BuiltIn::Position { invariant: false }` are distinct here (duplicate
    /// detection is what canonicalizes them).
    pub fn has_input_builtin(&self, builtin: BuiltIn) -> bool {
        let mut i = 0;
        while i < self.input_builtins.len() {
            if self.input_builtins[i] == builtin {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Whether the entry point uses a built-in as an output. The comparison is
    /// exact: `BuiltIn::Position { invariant: true }` and
    /// `BuiltIn::Position { invariant: false }` are distinct here (duplicate
    /// detection is what canonicalizes them).
    pub fn has_output_builtin(&self, builtin: BuiltIn) -> bool {
        let mut i = 0;
        while i < self.output_builtins.len() {
            if self.output_builtins[i] == builtin {
                return true;
            }
            i += 1;
        }
        false
    }
}

/// The result of a successful [`validate_module`] call.
///
/// Every `Vec` is in the same order as the corresponding IR arena (or the
/// corresponding nested arena), so `expression_types[handle.index()]` is the
/// resolved type of that expression.
/// The exception is [`ModuleInfo::enabled_extensions`] /
/// [`ModuleInfo::required_extensions`], which follow `Module::directives`
/// order and hold canonical extension names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleInfo {
    /// Canonical names of the extensions enabled by `enable` directives, in
    /// directive order (aliases normalized, duplicates already rejected).
    pub enabled_extensions: Vec<String>,
    /// Canonical names of the extensions named by `requires` directives, in
    /// directive order (aliases normalized, duplicates already rejected).
    pub required_extensions: Vec<String>,
    /// Classification flags per type, in `Module::types` order.
    pub type_flags: Vec<TypeFlags>,
    /// Natural alignment/size per type, in `Module::types` order.
    pub type_layouts: Vec<TypeLayout>,
    /// Resolved type of every global expression.
    pub global_expression_types: Vec<ResolvedType>,
    /// Const/override classification of every global expression.
    pub global_expression_kinds: Vec<ExpressionKind>,
    /// Type handle of every constant.
    pub constant_types: Vec<TypeHandle>,
    /// Type handle of every override.
    pub override_types: Vec<TypeHandle>,
    /// Type handle of every global variable.
    pub global_variable_types: Vec<TypeHandle>,
    /// Per-function information, in `Module::functions` order.
    pub functions: Vec<FunctionInfo>,
    /// Per-entry-point information, in `Module::entry_points` order.
    pub entry_points: Vec<EntryPointInfo>,
}

impl ModuleInfo {
    /// Resolved type of global expression `handle`, if in range.
    pub fn global_expression_type(&self, handle: ExpressionHandle) -> Option<&ResolvedType> {
        self.global_expression_types.get(handle.index())
    }

    /// Const/override classification of global expression `handle`, if in
    /// range.
    pub fn global_expression_kind(&self, handle: ExpressionHandle) -> Option<ExpressionKind> {
        match self.global_expression_kinds.get(handle.index()) {
            Some(value) => Some(*value),
            None => None,
        }
    }

    /// The constant's type handle, if in range.
    pub fn constant_type(&self, handle: ConstantHandle) -> Option<TypeHandle> {
        match self.constant_types.get(handle.index()) {
            Some(value) => Some(*value),
            None => None,
        }
    }

    /// The override's type handle, if in range.
    pub fn override_type(&self, handle: OverrideHandle) -> Option<TypeHandle> {
        match self.override_types.get(handle.index()) {
            Some(value) => Some(*value),
            None => None,
        }
    }

    /// The global variable's type handle, if in range.
    pub fn global_variable_type(
        &self,
        handle: GlobalVariableHandle,
    ) -> Option<TypeHandle> {
        match self.global_variable_types.get(handle.index()) {
            Some(value) => Some(*value),
            None => None,
        }
    }

    /// Information about module function `handle`, if in range.
    pub fn function(&self, handle: FunctionHandle) -> Option<&FunctionInfo> {
        self.functions.get(handle.index())
    }

    /// Information about entry point `index`, if in range.
    pub fn entry_point(&self, index: usize) -> Option<&EntryPointInfo> {
        self.entry_points.get(index)
    }

    /// Resolved type of expression `expression` in module function
    /// `function`, if both handles are in range.
    pub fn expression_type(
        &self,
        function: FunctionHandle,
        expression: ExpressionHandle,
    ) -> Option<&ResolvedType> {
        match self.functions.get(function.index()) {
            Some(info) => info.expression_type(expression),
            None => None,
        }
    }

    /// Finds the entry point with the given `(name, stage)`.
    pub fn find_entry_point(&self, name: &str, stage: ShaderStage) -> Option<&EntryPointInfo> {
        let mut i = 0;
        while i < self.entry_points.len() {
            if self.entry_points[i].name.as_str() == name && self.entry_points[i].stage == stage {
                return Some(&self.entry_points[i]);
            }
            i += 1;
        }
        None
    }

    /// The type flags of type `handle`, if in range.
    pub fn type_flags(&self, handle: TypeHandle) -> Option<TypeFlags> {
        match self.type_flags.get(handle.index()) {
            Some(value) => Some(*value),
            None => None,
        }
    }

    /// The layout of type `handle`, if in range.
    pub fn type_layout(&self, handle: TypeHandle) -> Option<TypeLayout> {
        match self.type_layouts.get(handle.index()) {
            Some(value) => Some(*value),
            None => None,
        }
    }
}

// ===========================================================================
// Global expressions, constants, overrides and global variables
// ===========================================================================

fn push_unique_constant(out: &mut Vec<ConstantHandle>, handle: ConstantHandle) {
    if !out.contains(&handle) {
        out.push(handle);
    }
}

fn push_unique_override(out: &mut Vec<OverrideHandle>, handle: OverrideHandle) {
    if !out.contains(&handle) {
        out.push(handle);
    }
}

fn push_unique_global(out: &mut Vec<GlobalVariableHandle>, handle: GlobalVariableHandle) {
    if !out.contains(&handle) {
        out.push(handle);
    }
}

fn push_unique_function(out: &mut Vec<FunctionHandle>, handle: FunctionHandle) {
    if !out.contains(&handle) {
        out.push(handle);
    }
}

fn push_unique_builtin(out: &mut Vec<BuiltIn>, builtin: BuiltIn) {
    let mut i = 0;
    while i < out.len() {
        if out[i] == builtin {
            return;
        }
        i += 1;
    }
    out.push(builtin);
}

fn push_unique_location(out: &mut Vec<u32>, location: u32) {
    if !out.contains(&location) {
        out.push(location);
    }
}

/// Validate all global expressions in arena order and return their resolved
/// types and const/override classification.
fn validate_global_expressions(
    module: &Module,
    options: &ValidationOptions,
    type_infos: &Vec<TypeInfo>,
) -> Result<(Vec<ResolvedType>, Vec<ExpressionKind>), ValidationError> {
    let count = module.global_expressions.len();
    let mut resolved: Vec<Option<ResolvedType>> = Vec::new();
    let mut kinds: Vec<Option<ExpressionKind>> = Vec::new();
    let mut i = 0;
    while i < count {
        resolved.push(None);
        kinds.push(None);
        i += 1;
    }
    i = 0;
    while i < count {
        let expression = match module.global_expressions.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let handle = ExpressionHandle::new(i as u32);
        let base_context = ValidationContext::new();
        if !is_global_expression_allowed(expression) {
            return Err(ValidationError::new(
                ValidationErrorKind::ExpressionNotAllowedInGlobal,
                "this expression variant is function-only and cannot appear in module.global_expressions",
                base_context.with_expression(handle),
            ));
        }
        let operands = expression_operand_handles(expression);
        check_expression_operands(&operands, i as u32, count, true, &base_context)?;
        let env = ExprEnv {
            module,
            options,
            type_infos,
            function: None,
            expressions: &module.global_expressions,
            resolved: &resolved,
            kinds: &kinds,
            current: i as u32,
            is_global: true,
            base_context: &base_context,
        };
        let resolved_type = resolve_expression(&env, expression)?;
        let kind = expression_kind(&env, expression);
        if kind == ExpressionKind::Runtime {
            return Err(ValidationError::new(
                ValidationErrorKind::ExpressionNotAllowedInGlobal,
                "global expressions must be constant or override expressions",
                base_context.with_expression(handle),
            ));
        }
        resolved[i] = Some(resolved_type);
        kinds[i] = Some(kind);
        i += 1;
    }
    let mut result_types: Vec<ResolvedType> = Vec::new();
    let mut result_kinds: Vec<ExpressionKind> = Vec::new();
    i = 0;
    while i < count {
        match resolved.get(i) {
            Some(Some(value)) => result_types.push(*value),
            _ => result_types.push(ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL))),
        }
        match kinds.get(i) {
            Some(Some(value)) => result_kinds.push(*value),
            _ => result_kinds.push(ExpressionKind::Const),
        }
        i += 1;
    }
    Ok((result_types, result_kinds))
}

/// Collect every `Constant`/`Override` handle reachable from a global
/// expression (following operand expressions, which are earlier in the
/// arena).
fn collect_initializer_refs(
    expressions: &Arena<Expression>,
    expression_index: u32,
    visited: &mut Vec<bool>,
    constants: &mut Vec<ConstantHandle>,
    overrides: &mut Vec<OverrideHandle>,
) {
    let index = expression_index as usize;
    if index >= visited.len() || visited[index] {
        return;
    }
    visited[index] = true;
    let expression = match expressions.get(index) {
        Some(value) => value,
        None => return,
    };
    match expression {
        Expression::Constant(handle) => push_unique_constant(constants, *handle),
        Expression::Override(handle) => push_unique_override(overrides, *handle),
        _ => {}
    }
    let operands = expression_operand_handles(expression);
    let mut i = 0;
    while i < operands.len() {
        collect_initializer_refs(
            expressions,
            operands[i].raw(),
            visited,
            constants,
            overrides,
        );
        i += 1;
    }
}

fn initializer_refs(module: &Module, expression_index: u32) -> (Vec<ConstantHandle>, Vec<OverrideHandle>) {
    let mut visited: Vec<bool> = Vec::new();
    let mut i = 0;
    while i < module.global_expressions.len() {
        visited.push(false);
        i += 1;
    }
    let mut constants: Vec<ConstantHandle> = Vec::new();
    let mut overrides: Vec<OverrideHandle> = Vec::new();
    collect_initializer_refs(
        &module.global_expressions,
        expression_index,
        &mut visited,
        &mut constants,
        &mut overrides,
    );
    (constants, overrides)
}

fn check_constant_cycle(
    module: &Module,
    handle: ConstantHandle,
    constant_states: &mut Vec<u8>,
    override_states: &mut Vec<u8>,
) -> Result<(), ValidationError> {
    let index = handle.index();
    if index >= constant_states.len() {
        return Ok(());
    }
    match constant_states[index] {
        2 => return Ok(()),
        1 => {
            return Err(ValidationError::new(
                ValidationErrorKind::CyclicInitializer,
                "constant/override initializer dependency cycle",
                ValidationContext::new().with_constant(handle),
            ))
        }
        _ => {}
    }
    constant_states[index] = 1;
    let init = match module.constants.get(index) {
        Some(value) => value.init,
        None => {
            constant_states[index] = 2;
            return Ok(());
        }
    };
    if init.index() < module.global_expressions.len() {
        let (constants, overrides) = initializer_refs(module, init.raw());
        let mut i = 0;
        while i < constants.len() {
            check_constant_cycle(module, constants[i], constant_states, override_states)?;
            i += 1;
        }
        i = 0;
        while i < overrides.len() {
            check_override_cycle(module, overrides[i], constant_states, override_states)?;
            i += 1;
        }
    }
    constant_states[index] = 2;
    Ok(())
}

fn check_override_cycle(
    module: &Module,
    handle: OverrideHandle,
    constant_states: &mut Vec<u8>,
    override_states: &mut Vec<u8>,
) -> Result<(), ValidationError> {
    let index = handle.index();
    if index >= override_states.len() {
        return Ok(());
    }
    match override_states[index] {
        2 => return Ok(()),
        1 => {
            return Err(ValidationError::new(
                ValidationErrorKind::CyclicInitializer,
                "constant/override initializer dependency cycle",
                ValidationContext::new().with_override(handle),
            ))
        }
        _ => {}
    }
    override_states[index] = 1;
    let init = match module.overrides.get(index) {
        Some(value) => value.init,
        None => {
            override_states[index] = 2;
            return Ok(());
        }
    };
    if let Some(init_handle) = init {
        if init_handle.index() < module.global_expressions.len() {
            let (constants, overrides) = initializer_refs(module, init_handle.raw());
            let mut i = 0;
            while i < constants.len() {
                check_constant_cycle(module, constants[i], constant_states, override_states)?;
                i += 1;
            }
            i = 0;
            while i < overrides.len() {
                check_override_cycle(module, overrides[i], constant_states, override_states)?;
                i += 1;
            }
        }
    }
    override_states[index] = 2;
    Ok(())
}

/// Reject cycles in the dependency graph of constant and override
/// initializers.
fn check_initializer_cycles(module: &Module) -> Result<(), ValidationError> {
    let mut constant_states: Vec<u8> = Vec::new();
    let mut override_states: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < module.constants.len() {
        constant_states.push(0);
        i += 1;
    }
    i = 0;
    while i < module.overrides.len() {
        override_states.push(0);
        i += 1;
    }
    i = 0;
    while i < module.constants.len() {
        check_constant_cycle(
            module,
            ConstantHandle::new(i as u32),
            &mut constant_states,
            &mut override_states,
        )?;
        i += 1;
    }
    i = 0;
    while i < module.overrides.len() {
        check_override_cycle(
            module,
            OverrideHandle::new(i as u32),
            &mut constant_states,
            &mut override_states,
        )?;
        i += 1;
    }
    Ok(())
}

fn validate_constants(
    module: &Module,
    options: &ValidationOptions,
    type_infos: &Vec<TypeInfo>,
    global_types: &Vec<ResolvedType>,
    global_kinds: &Vec<ExpressionKind>,
) -> Result<Vec<TypeHandle>, ValidationError> {
    let mut result: Vec<TypeHandle> = Vec::new();
    let count = module.constants.len();
    let mut i = 0;
    while i < count {
        let handle = ConstantHandle::new(i as u32);
        let constant = match module.constants.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let ctx = ValidationContext::new().with_constant(handle);
        if constant.ty.index() >= module.types.len() {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "constant type handle is out of range of module.types",
                ctx.with_type(constant.ty),
            ));
        }
        let info = match type_infos.get(constant.ty.index()) {
            Some(value) => *value,
            None => {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidConstantType,
                    "constant type is not a validated type",
                    ctx.with_type(constant.ty),
                ))
            }
        };
        if !info.flags.contains(TypeFlags::CONSTRUCTIBLE) {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidConstantType,
                "a constant's type must be constructible",
                ctx.with_type(constant.ty),
            ));
        }
        if constant.init.index() >= global_types.len() {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "constant initializer handle is out of range of module.global_expressions",
                ctx.with_expression(constant.init),
            ));
        }
        if options.flags.contains(ValidationFlags::CONSTANTS) {
            let kind = match global_kinds.get(constant.init.index()) {
                Some(value) => *value,
                None => ExpressionKind::Const,
            };
            if kind != ExpressionKind::Const {
                return Err(ValidationError::new(
                    ValidationErrorKind::ConstantInitializerNotConst,
                    "a constant initializer must be a constant expression (it may not depend on an override)",
                    ctx.with_expression(constant.init),
                ));
            }
        }
        let expected = value_of_type_handle(constant.ty);
        let actual = match global_types.get(constant.init.index()) {
            Some(value) => *value,
            None => ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL)),
        };
        if !resolved_equal(module, expected, actual) {
            return Err(ValidationError::new(
                ValidationErrorKind::ConstantInitializerTypeMismatch,
                "constant initializer type does not match the declared constant type",
                ctx.with_expression(constant.init),
            ));
        }
        result.push(constant.ty);
        i += 1;
    }
    Ok(result)
}

fn validate_overrides(
    module: &Module,
    options: &ValidationOptions,
    type_infos: &Vec<TypeInfo>,
    global_types: &Vec<ResolvedType>,
) -> Result<Vec<TypeHandle>, ValidationError> {
    let mut result: Vec<TypeHandle> = Vec::new();
    let mut seen_ids: Vec<u16> = Vec::new();
    let count = module.overrides.len();
    let mut i = 0;
    while i < count {
        let handle = OverrideHandle::new(i as u32);
        let over = match module.overrides.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let ctx = ValidationContext::new().with_override(handle);
        if let Some(id) = over.id {
            if seen_ids.contains(&id) {
                return Err(ValidationError::new(
                    ValidationErrorKind::DuplicateOverrideId,
                    "two overrides declare the same pipeline-constant @id",
                    ctx,
                ));
            }
            seen_ids.push(id);
        }
        if over.ty.index() >= module.types.len() {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "override type handle is out of range of module.types",
                ctx.with_type(over.ty),
            ));
        }
        let info = match type_infos.get(over.ty.index()) {
            Some(value) => *value,
            None => {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidOverrideType,
                    "override type is not a validated type",
                    ctx.with_type(over.ty),
                ))
            }
        };
        if !info.flags.contains(TypeFlags::CONSTRUCTIBLE) {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidOverrideType,
                "an override's type must be constructible",
                ctx.with_type(over.ty),
            ));
        }
        match module.type_inner(over.ty) {
            Some(TypeInner::Scalar(_)) => {}
            _ => {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidOverrideType,
                    "an override's type must be a concrete scalar",
                    ctx.with_type(over.ty),
                ))
            }
        }
        match over.init {
            Some(init) => {
                if init.index() >= global_types.len() {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidHandle,
                        "override initializer handle is out of range of module.global_expressions",
                        ctx.with_expression(init),
                    ));
                }
                let expected = value_of_type_handle(over.ty);
                let actual = match global_types.get(init.index()) {
                    Some(value) => *value,
                    None => ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL)),
                };
                if !resolved_equal(module, expected, actual) {
                    return Err(ValidationError::new(
                        ValidationErrorKind::OverrideInitializerTypeMismatch,
                        "override initializer type does not match the declared override type",
                        ctx.with_expression(init),
                    ));
                }
            }
            None => {
                if options.require_override_initializers {
                    return Err(ValidationError::new(
                        ValidationErrorKind::OverrideMissingInitializer,
                        "override has no default initializer and require_override_initializers is set",
                        ctx,
                    ));
                }
            }
        }
        result.push(over.ty);
        i += 1;
    }
    Ok(result)
}

fn validate_global_variables(
    module: &Module,
    options: &ValidationOptions,
    type_infos: &Vec<TypeInfo>,
    global_types: &Vec<ResolvedType>,
    global_kinds: &Vec<ExpressionKind>,
) -> Result<Vec<TypeHandle>, ValidationError> {
    let mut result: Vec<TypeHandle> = Vec::new();
    let count = module.global_variables.len();
    let mut i = 0;
    while i < count {
        let handle = GlobalVariableHandle::new(i as u32);
        let variable = match module.global_variables.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let ctx = ValidationContext::new().with_global_variable(handle);
        if variable.ty.index() >= module.types.len() {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "global variable type handle is out of range of module.types",
                ctx.with_type(variable.ty),
            ));
        }
        let info = match type_infos.get(variable.ty.index()) {
            Some(value) => *value,
            None => {
                return Err(ValidationError::new(
                    ValidationErrorKind::GlobalVariableInvalidType,
                    "global variable type is not a validated type",
                    ctx.with_type(variable.ty),
                ))
            }
        };
        let inner = module.type_inner(variable.ty);
        let is_binding_array = match inner {
            Some(TypeInner::BindingArray { .. }) => true,
            _ => false,
        };
        match variable.space {
            AddressSpace::Function => {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidGlobalVariableSpace,
                    "a global variable cannot be in the function address space",
                    ctx,
                ))
            }
            AddressSpace::Storage { access } => {
                validate_storage_access(access, false, &ctx)?;
            }
            AddressSpace::Uniform | AddressSpace::Private | AddressSpace::WorkGroup
            | AddressSpace::Handle => {}
        }
        let mut type_ok = true;
        let mut type_message = "";
        match variable.space {
            AddressSpace::Handle => {
                if is_binding_array {
                    match inner {
                        Some(TypeInner::BindingArray { base, .. }) => {
                            type_ok = match module.type_inner(*base) {
                                Some(TypeInner::Image { class, .. }) => {
                                    !matches!(class, ImageClass::External)
                                }
                                Some(TypeInner::Sampler { .. }) => true,
                                Some(TypeInner::AccelerationStructure { .. }) => true,
                                _ => false,
                            };
                        }
                        _ => type_ok = false,
                    }
                    type_message = "a handle-space binding array must contain images, samplers or acceleration structures";
                } else {
                    type_ok = match inner {
                        Some(TypeInner::Image { .. })
                        | Some(TypeInner::Sampler { .. })
                        | Some(TypeInner::AccelerationStructure { .. }) => true,
                        _ => false,
                    };
                    type_message = "a handle-space global variable must be an image, sampler, acceleration structure or binding array of them";
                }
            }
            AddressSpace::Uniform => {
                if is_binding_array {
                    match inner {
                        Some(TypeInner::BindingArray { base, .. }) => {
                            type_ok = match type_infos.get(base.index()) {
                                Some(base_info) => base_info.flags.contains(
                                    TypeFlags::DATA
                                        .union(TypeFlags::SIZED)
                                        .union(TypeFlags::HOST_SHAREABLE),
                                ),
                                None => false,
                            };
                        }
                        _ => type_ok = false,
                    }
                    type_message = "a uniform binding array must contain a sized host-shareable buffer type";
                } else {
                    type_ok = info.flags.contains(
                        TypeFlags::DATA
                            .union(TypeFlags::SIZED)
                            .union(TypeFlags::HOST_SHAREABLE),
                    );
                    type_message = "a uniform variable must have a sized host-shareable data type";
                }
            }
            AddressSpace::Storage { .. } => {
                if is_binding_array {
                    match inner {
                        Some(TypeInner::BindingArray { base, .. }) => {
                            type_ok = match type_infos.get(base.index()) {
                                Some(base_info) => base_info.flags.contains(
                                    TypeFlags::DATA.union(TypeFlags::HOST_SHAREABLE),
                                ),
                                None => false,
                            };
                        }
                        _ => type_ok = false,
                    }
                    type_message = "a storage binding array must contain a host-shareable buffer type";
                } else {
                    type_ok = info
                        .flags
                        .contains(TypeFlags::DATA.union(TypeFlags::HOST_SHAREABLE));
                    type_message = "a storage variable must have a host-shareable data type";
                }
            }
            AddressSpace::WorkGroup => {
                let is_ray_query = matches!(inner, Some(TypeInner::RayQuery { .. }));
                type_ok = !is_binding_array
                    && !is_ray_query
                    && info.flags.contains(TypeFlags::DATA.union(TypeFlags::SIZED));
                type_message = "a workgroup variable must have a sized data type (not a handle, binding array or ray query)";
            }
            AddressSpace::Private => {
                let is_ray_query = matches!(inner, Some(TypeInner::RayQuery { .. }));
                type_ok = !is_binding_array
                    && !is_ray_query
                    && info.flags.contains(TypeFlags::CONSTRUCTIBLE);
                type_message = "a private variable must have a constructible type (not a handle, binding array, ray query or unsized array)";
            }
            AddressSpace::Function => {}
        }
        if !type_ok {
            return Err(ValidationError::new(
                ValidationErrorKind::GlobalVariableInvalidType,
                type_message,
                ctx.with_type(variable.ty),
            ));
        }
        let is_resource = match variable.space {
            AddressSpace::Uniform | AddressSpace::Storage { .. } | AddressSpace::Handle => true,
            _ => false,
        };
        if options.flags.contains(ValidationFlags::BINDINGS) {
            if is_resource && variable.binding.is_none() {
                return Err(ValidationError::new(
                    ValidationErrorKind::GlobalVariableBindingMissing,
                    "a uniform/storage/handle global variable requires a @group/@binding resource binding",
                    ctx,
                ));
            }
            if !is_resource && variable.binding.is_some() {
                return Err(ValidationError::new(
                    ValidationErrorKind::GlobalVariableBindingUnexpected,
                    "a private/workgroup global variable must not carry a @group/@binding resource binding",
                    ctx,
                ));
            }
        }
        if let Some(init) = variable.init {
            if variable.space != AddressSpace::Private {
                return Err(ValidationError::new(
                    ValidationErrorKind::GlobalVariableInitNotAllowed,
                    "only a private global variable may have an initializer",
                    ctx.with_expression(init),
                ));
            }
            if init.index() >= global_types.len() {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidHandle,
                    "global variable initializer handle is out of range of module.global_expressions",
                    ctx.with_expression(init),
                ));
            }
            if options.flags.contains(ValidationFlags::CONSTANTS) {
                let kind = match global_kinds.get(init.index()) {
                    Some(value) => *value,
                    None => ExpressionKind::Const,
                };
                if kind == ExpressionKind::Runtime {
                    return Err(ValidationError::new(
                        ValidationErrorKind::GlobalVariableInitNotConst,
                        "a global variable initializer must be a constant or override expression",
                        ctx.with_expression(init),
                    ));
                }
            }
            let expected = value_of_type_handle(variable.ty);
            let actual = match global_types.get(init.index()) {
                Some(value) => *value,
                None => ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL)),
            };
            if !resolved_equal(module, expected, actual) {
                return Err(ValidationError::new(
                    ValidationErrorKind::GlobalVariableInitTypeMismatch,
                    "global variable initializer type does not match the variable's type",
                    ctx.with_expression(init),
                ));
            }
        }
        let known_decorations = MemoryDecorations::COHERENT.union(MemoryDecorations::VOLATILE).0;
        if (variable.memory_decorations.0 & !known_decorations) != 0 {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidMemoryDecorations,
                "memory decorations contain unknown bits",
                ctx,
            ));
        }
        if variable.memory_decorations.0 != 0 {
            let storage = match variable.space {
                AddressSpace::Storage { .. } => true,
                _ => false,
            };
            if !storage {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidMemoryDecorations,
                    "memory decorations (@coherent/@volatile) are only valid on storage variables",
                    ctx,
                ));
            }
            if variable.memory_decorations.contains(MemoryDecorations::COHERENT) {
                require_capability(
                    options,
                    Capabilities::MEMORY_DECORATION_COHERENT,
                    ctx.clone(),
                    "@coherent",
                )?;
            }
            if variable.memory_decorations.contains(MemoryDecorations::VOLATILE) {
                require_capability(
                    options,
                    Capabilities::MEMORY_DECORATION_VOLATILE,
                    ctx.clone(),
                    "@volatile",
                )?;
            }
        }
        result.push(variable.ty);
        i += 1;
    }
    Ok(result)
}

// ===========================================================================
// Function signatures, bodies and statements
// ===========================================================================

/// Validated (pre-body) signature of a function.
#[derive(Clone, Debug)]
struct FunctionSignature {
    arguments: Vec<TypeHandle>,
    result: Option<TypeHandle>,
    local_types: Vec<TypeHandle>,
}

fn validate_function_signature(
    module: &Module,
    type_infos: &Vec<TypeInfo>,
    function: &Function,
    is_entry_point: bool,
    base_context: &ValidationContext,
) -> Result<FunctionSignature, ValidationError> {
    let mut arguments: Vec<TypeHandle> = Vec::new();
    let mut i = 0;
    while i < function.arguments.len() {
        let argument = &function.arguments[i];
        let ctx = base_context.clone().with_argument_index(i as u32);
        if argument.ty.index() >= module.types.len() {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "function argument type handle is out of range of module.types",
                ctx.with_type(argument.ty),
            ));
        }
        let info = match type_infos.get(argument.ty.index()) {
            Some(value) => *value,
            None => {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidArgumentType,
                    "function argument type is not a validated type",
                    ctx.with_type(argument.ty),
                ))
            }
        };
        if let Some(TypeInner::Pointer { base: _, space }) = module.type_inner(argument.ty) {
            let ok = match space {
                AddressSpace::Function | AddressSpace::Private => true,
                _ => false,
            };
            if !ok {
                return Err(ValidationError::new(
                    ValidationErrorKind::ArgumentPointerSpace,
                    "a pointer argument must be in the function or private address space",
                    ctx.with_type(argument.ty),
                ));
            }
        }
        if !info.flags.contains(TypeFlags::ARGUMENT) {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidArgumentType,
                "function argument type cannot be passed into a function",
                ctx.with_type(argument.ty),
            ));
        }
        if !is_entry_point && argument.binding.is_some() {
            return Err(ValidationError::new(
                ValidationErrorKind::UnexpectedArgumentBinding,
                "a non-entry-point function cannot have a binding on an argument",
                ctx.with_type(argument.ty),
            ));
        }
        arguments.push(argument.ty);
        i += 1;
    }
    let mut result_ty: Option<TypeHandle> = None;
    if let Some(result) = &function.result {
        if result.ty.index() >= module.types.len() {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "function result type handle is out of range of module.types",
                base_context.clone().with_type(result.ty),
            ));
        }
        let info = match type_infos.get(result.ty.index()) {
            Some(value) => *value,
            None => {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidResultType,
                    "function result type is not a validated type",
                    base_context.clone().with_type(result.ty),
                ))
            }
        };
        if !info.flags.contains(TypeFlags::CONSTRUCTIBLE) {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidResultType,
                "a function result type must be constructible",
                base_context.clone().with_type(result.ty),
            ));
        }
        if !is_entry_point && result.binding.is_some() {
            return Err(ValidationError::new(
                ValidationErrorKind::UnexpectedResultBinding,
                "a non-entry-point function cannot have a binding on its result",
                base_context.clone().with_type(result.ty),
            ));
        }
        result_ty = Some(result.ty);
    }
    let mut local_types: Vec<TypeHandle> = Vec::new();
    i = 0;
    while i < function.local_variables.len() {
        let local_handle = LocalVariableHandle::new(i as u32);
        let local = match function.local_variables.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let ctx = base_context.clone().with_local_variable(local_handle);
        if local.ty.index() >= module.types.len() {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidHandle,
                "local variable type handle is out of range of module.types",
                ctx.with_type(local.ty),
            ));
        }
        let info = match type_infos.get(local.ty.index()) {
            Some(value) => *value,
            None => {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidLocalVariableType,
                    "local variable type is not a validated type",
                    ctx.with_type(local.ty),
                ))
            }
        };
        if !info.flags.contains(TypeFlags::CONSTRUCTIBLE) {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidLocalVariableType,
                "a local variable's type must be constructible",
                ctx.with_type(local.ty),
            ));
        }
        local_types.push(local.ty);
        i += 1;
    }
    Ok(FunctionSignature {
        arguments,
        result: result_ty,
        local_types,
    })
}

/// Stage restriction of an expression, if it has one.
fn expression_stage_restriction(expression: &Expression) -> Option<StageMask> {
    match expression {
        Expression::Derivative { .. } => Some(StageMask::FRAGMENT),
        Expression::ImageSample { level, .. } => match level {
            SampleLevel::Auto | SampleLevel::Bias(_) => Some(StageMask::FRAGMENT),
            _ => None,
        },
        _ => None,
    }
}

fn is_result_expression(expression: &Expression) -> bool {
    match expression {
        Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. } => true,
        _ => false,
    }
}

/// The control-flow abilities that are valid in a block (naga's
/// `ControlFlowAbility`). A loop body enables break/continue; a continuing
/// block disables break, continue and return; a switch case enables break
/// while preserving the enclosing continue/return abilities.
#[derive(Clone, Copy)]
struct BlockAbilities {
    can_break: bool,
    can_continue: bool,
    can_return: bool,
}

/// Mutable state collected while walking one function body.
struct StatementState {
    stage_requirement: StageMask,
    used_globals: Vec<GlobalVariableHandle>,
    called_functions: Vec<FunctionHandle>,
    result_uses: Vec<u32>,
}

struct BlockContext<'a> {
    module: &'a Module,
    options: &'a ValidationOptions,
    function: &'a Function,
    type_infos: &'a Vec<TypeInfo>,
    expression_types: &'a Vec<ResolvedType>,
    signatures: &'a Vec<FunctionSignature>,
    base_context: &'a ValidationContext,
}

fn stmt_expr_type(
    expression_types: &Vec<ResolvedType>,
    handle: ExpressionHandle,
    sctx: &ValidationContext,
) -> Result<ResolvedType, ValidationError> {
    match expression_types.get(handle.index()) {
        Some(value) => Ok(*value),
        None => Err(ValidationError::new(
            ValidationErrorKind::InvalidStatementOperand,
            "statement expression operand handle is out of range of the function's expression arena",
            sctx.clone().with_expression(handle),
        )),
    }
}

fn is_bool_scalar(module: &Module, ty: ResolvedType) -> bool {
    if ty.space.is_some() {
        return false;
    }
    match shape_of_base(module, ty.base) {
        Some((None, scalar)) => scalar.kind == ScalarKind::Bool,
        _ => false,
    }
}

fn mark_result_use(
    state: &mut StatementState,
    handle: ExpressionHandle,
    sctx: &ValidationContext,
) -> Result<(), ValidationError> {
    let index = handle.index();
    if index >= state.result_uses.len() {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidStatementOperand,
            "result expression handle is out of range of the function's expression arena",
            sctx.clone().with_expression(handle),
        ));
    }
    if state.result_uses[index] >= 1 {
        return Err(ValidationError::new(
            ValidationErrorKind::ResultExpressionMultipleUses,
            "a CallResult/AtomicResult/WorkGroupUniformLoadResult expression must be produced by exactly one statement",
            sctx.clone().with_expression(handle),
        ));
    }
    state.result_uses[index] += 1;
    Ok(())
}

fn validate_image_store_stmt(
    bctx: &BlockContext,
    image: ExpressionHandle,
    coordinate: ExpressionHandle,
    array_index: Option<ExpressionHandle>,
    value: ExpressionHandle,
    sctx: &ValidationContext,
) -> Result<(), ValidationError> {
    let module = bctx.module;
    let image_ty = stmt_expr_type(bctx.expression_types, image, sctx)?;
    let mut facts: Option<(ImageDimension, bool, StorageFormat, StorageAccess)> = None;
    if image_ty.space.is_none() {
        if let ResolvedBase::Type(handle) = image_ty.base {
            if let Some(TypeInner::Image {
                dim,
                arrayed,
                class,
            }) = module.type_inner(handle)
            {
                if let ImageClass::Storage { format, access } = class {
                    facts = Some((*dim, *arrayed, *format, *access));
                }
            }
        }
    }
    let (dim, arrayed, format, access) = match facts {
        Some(value) => value,
        None => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidImageStore,
                "image_store requires an image operand of a storage image type",
                sctx.clone().with_expression(image),
            ))
        }
    };
    if !access.contains(StorageAccess::STORE) {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidImageStore,
            "the storage image's access does not include STORE",
            sctx.clone().with_expression(image),
        ));
    }
    let components = match coordinate_component_count(dim) {
        Some(value) => value,
        None => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidImageStore,
                "cube images cannot be written with textureStore",
                sctx.clone().with_expression(image),
            ))
        }
    };
    let coordinate_ty = stmt_expr_type(bctx.expression_types, coordinate, sctx)?;
    let coordinate_ok = coordinate_ty.space.is_none()
        && match shape_of_base(module, coordinate_ty.base) {
            Some(shape) => integer_scalar(shape.1) && shape_matches_components(shape, components),
            None => false,
        };
    if !coordinate_ok {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidImageStore,
            "the textureStore coordinate must be an integer scalar/vector matching the image dimension",
            sctx.clone().with_expression(coordinate),
        ));
    }
    if arrayed != array_index.is_some() {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidImageStore,
            "an image array index must be present exactly when the storage image is arrayed",
            sctx.clone().with_expression(image),
        ));
    }
    if let Some(handle) = array_index {
        let actual = stmt_expr_type(bctx.expression_types, handle, sctx)?;
        if !is_i32_or_u32_scalar_from_type(module, actual) {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidImageStore,
                "an image array index must be an i32 or u32 scalar value",
                sctx.clone().with_expression(handle),
            ));
        }
    }
    let value_ty = stmt_expr_type(bctx.expression_types, value, sctx)?;
    let expected_scalar = image_texel_scalar(ImageClass::Storage { format, access });
    let expected = ResolvedType::value(ResolvedBase::Vector {
        size: VectorSize::Quad,
        scalar: expected_scalar,
    });
    if !resolved_equal(module, expected, value_ty) {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidImageStore,
            "the textureStore value must be a vec4 of the storage format's texel scalar type",
            sctx.clone().with_expression(value),
        ));
    }
    Ok(())
}

fn is_i32_or_u32_scalar_from_type(module: &Module, value: ResolvedType) -> bool {
    if value.space.is_some() {
        return false;
    }
    match shape_of_base(module, value.base) {
        Some((None, scalar)) => scalar == Scalar::I32 || scalar == Scalar::U32,
        _ => false,
    }
}

fn validate_atomic_stmt(
    bctx: &BlockContext,
    state: &mut StatementState,
    pointer: ExpressionHandle,
    fun: AtomicFunction,
    value: ExpressionHandle,
    result: Option<ExpressionHandle>,
    sctx: &ValidationContext,
) -> Result<(), ValidationError> {
    let module = bctx.module;
    let pointer_ty = stmt_expr_type(bctx.expression_types, pointer, sctx)?;
    let space = match pointer_ty.space {
        Some(value) => value,
        None => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidAtomicStatement,
                "the atomic pointer operand must be a pointer",
                sctx.clone().with_expression(pointer),
            ))
        }
    };
    match space {
        AddressSpace::Storage { access } => {
            if !access.contains(StorageAccess::ATOMIC) {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidAtomicStatement,
                    "a storage atomic requires the ATOMIC access bit on the pointer/storage variable",
                    sctx.clone().with_expression(pointer),
                ));
            }
        }
        AddressSpace::WorkGroup => {}
        _ => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidAtomicStatement,
                "atomics are only supported in the storage and workgroup address spaces",
                sctx.clone().with_expression(pointer),
            ))
        }
    }
    let atomic_scalar = match pointer_ty.base {
        ResolvedBase::Type(handle) => match module.type_inner(handle) {
            Some(TypeInner::Atomic(scalar)) => *scalar,
            _ => {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidAtomicStatement,
                    "the atomic pointer must point to an atomic<T> value",
                    sctx.clone().with_expression(pointer),
                ))
            }
        },
        _ => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidAtomicStatement,
                "the atomic pointer must point to an atomic<T> value",
                sctx.clone().with_expression(pointer),
            ))
        }
    };
    let value_ty = stmt_expr_type(bctx.expression_types, value, sctx)?;
    let value_ok = value_ty.space.is_none()
        && match shape_of_base(module, value_ty.base) {
            Some((None, scalar)) => scalar == atomic_scalar,
            _ => false,
        };
    if !value_ok {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidAtomicStatement,
            "the atomic value operand must be a scalar of the atomic's scalar type",
            sctx.clone().with_expression(value),
        ));
    }
    let comparison = match fun {
        AtomicFunction::Exchange { compare: Some(compare) } => {
            let compare_ty = stmt_expr_type(bctx.expression_types, compare, sctx)?;
            let compare_ok = compare_ty.space.is_none()
                && match shape_of_base(module, compare_ty.base) {
                    Some((None, scalar)) => scalar == atomic_scalar,
                    _ => false,
                };
            if !compare_ok {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidAtomicStatement,
                    "the compare-exchange comparison value must be a scalar of the atomic's scalar type",
                    sctx.clone().with_expression(compare),
                ));
            }
            true
        }
        _ => false,
    };
    match result {
        Some(handle) => {
            let _ = stmt_expr_type(bctx.expression_types, handle, sctx)?;
            let expression = match bctx.function.expressions.get(handle.index()) {
                Some(value) => value,
                None => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidAtomicStatement,
                        "atomic result expression handle is out of range",
                        sctx.clone().with_expression(handle),
                    ))
                }
            };
            let (result_ty, result_comparison) = match expression {
                Expression::AtomicResult { ty, comparison } => (*ty, *comparison),
                _ => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidAtomicStatement,
                        "the result of an atomic statement must be an Expression::AtomicResult",
                        sctx.clone().with_expression(handle),
                    ))
                }
            };
            if result_comparison != comparison {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidAtomicStatement,
                    "the AtomicResult comparison flag does not match the atomic operation",
                    sctx.clone().with_expression(handle),
                ));
            }
            if comparison {
                let ok = match module.type_inner(result_ty) {
                    Some(TypeInner::Struct { members, .. }) => {
                        members.len() == 2
                            && scalar_of_type_handle(module, members[0].ty) == Some(atomic_scalar)
                            && scalar_of_type_handle(module, members[1].ty) == Some(atomic_scalar)
                    }
                    _ => false,
                };
                if !ok {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidAtomicStatement,
                        "a compare-exchange result struct's old_value/exchanged members must have the atomic's scalar type",
                        sctx.clone().with_expression(handle),
                    ));
                }
            } else {
                if scalar_of_type_handle(module, result_ty) != Some(atomic_scalar) {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidAtomicStatement,
                        "the AtomicResult type must be the atomic's scalar type",
                        sctx.clone().with_expression(handle),
                    ));
                }
            }
            mark_result_use(state, handle, sctx)?;
        }
        None => {
            if let AtomicFunction::Exchange { compare: None } = fun {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidAtomicStatement,
                    "atomicExchange must produce a result value",
                    sctx.clone(),
                ));
            }
        }
    }
    Ok(())
}

fn validate_workgroup_uniform_load_stmt(
    bctx: &BlockContext,
    state: &mut StatementState,
    pointer: ExpressionHandle,
    result: ExpressionHandle,
    sctx: &ValidationContext,
) -> Result<(), ValidationError> {
    let module = bctx.module;
    let pointer_ty = stmt_expr_type(bctx.expression_types, pointer, sctx)?;
    let space = match pointer_ty.space {
        Some(value) => value,
        None => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidWorkGroupUniformLoad,
                "workgroupUniformLoad requires a pointer operand",
                sctx.clone().with_expression(pointer),
            ))
        }
    };
    if !matches!(space, AddressSpace::WorkGroup) {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidWorkGroupUniformLoad,
            "workgroupUniformLoad requires a pointer in the workgroup address space",
            sctx.clone().with_expression(pointer),
        ));
    }
    let _ = stmt_expr_type(bctx.expression_types, result, sctx)?;
    let expression = match bctx.function.expressions.get(result.index()) {
        Some(value) => value,
        None => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidWorkGroupUniformLoad,
                "workgroupUniformLoad result expression handle is out of range",
                sctx.clone().with_expression(result),
            ))
        }
    };
    let result_ty = match expression {
        Expression::WorkGroupUniformLoadResult { ty } => *ty,
        _ => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidWorkGroupUniformLoad,
                "the result of workgroupUniformLoad must be an Expression::WorkGroupUniformLoadResult",
                sctx.clone().with_expression(result),
            ))
        }
    };
    let expected = value_of_type_handle(result_ty);
    let actual = ResolvedType::value(pointer_ty.base);
    if !resolved_equal(module, expected, actual) {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidWorkGroupUniformLoad,
            "WorkGroupUniformLoadResult type does not match the pointer's pointee type",
            sctx.clone().with_expression(result),
        ));
    }
    mark_result_use(state, result, sctx)?;
    state.stage_requirement = state.stage_requirement.intersection(StageMask::COMPUTE);
    Ok(())
}

fn validate_call_stmt(
    bctx: &BlockContext,
    state: &mut StatementState,
    callee: FunctionHandle,
    arguments: &Vec<ExpressionHandle>,
    result: Option<ExpressionHandle>,
    sctx: &ValidationContext,
) -> Result<(), ValidationError> {
    let module = bctx.module;
    if callee.index() >= module.functions.len() {
        return Err(ValidationError::new(
            ValidationErrorKind::InvalidHandle,
            "call target function handle is out of range of module.functions",
            sctx.clone(),
        ));
    }
    let signature = match bctx.signatures.get(callee.index()) {
        Some(value) => value,
        None => {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidCall,
                "call target has no validated signature",
                sctx.clone(),
            ))
        }
    };
    if arguments.len() != signature.arguments.len() {
        let mut message = String::new();
        message.push_str("call passes ");
        append_usize(&mut message, arguments.len());
        message.push_str(" argument(s), but the callee requires ");
        append_usize(&mut message, signature.arguments.len());
        return Err(ValidationError::new(
            ValidationErrorKind::CallArgumentCount,
            message.as_str(),
            sctx.clone(),
        ));
    }
    let mut i = 0;
    while i < arguments.len() {
        let argument_handle = arguments[i];
        let actual = stmt_expr_type(bctx.expression_types, argument_handle, sctx)?;
        let expected = resolution_of_type_handle(module, signature.arguments[i]);
        if !resolved_argument_compatible(module, actual, expected) {
            return Err(ValidationError::new(
                ValidationErrorKind::CallArgumentTypeMismatch,
                "call argument type does not match the callee's parameter type",
                sctx.clone().with_expression(argument_handle),
            ));
        }
        i += 1;
    }
    match (signature.result, result) {
        (None, None) => {}
        (None, Some(handle)) => {
            let _ = stmt_expr_type(bctx.expression_types, handle, sctx)?;
            return Err(ValidationError::new(
                ValidationErrorKind::CallResultMismatch,
                "a call to a function without a result cannot have a result expression",
                sctx.clone().with_expression(handle),
            ));
        }
        (Some(_), None) => {
            return Err(ValidationError::new(
                ValidationErrorKind::CallResultMismatch,
                "a call to a value-returning function must provide a CallResult expression",
                sctx.clone(),
            ));
        }
        (Some(expected_ty), Some(handle)) => {
            let actual = stmt_expr_type(bctx.expression_types, handle, sctx)?;
            let expression = match bctx.function.expressions.get(handle.index()) {
                Some(value) => value,
                None => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::CallResultMismatch,
                        "call result expression handle is out of range",
                        sctx.clone().with_expression(handle),
                    ))
                }
            };
            let matches_callee = match expression {
                Expression::CallResult(function) => *function == callee,
                _ => false,
            };
            if !matches_callee {
                return Err(ValidationError::new(
                    ValidationErrorKind::CallResultMismatch,
                    "the result of a call must be an Expression::CallResult for the callee",
                    sctx.clone().with_expression(handle),
                ));
            }
            if !resolved_equal(module, actual, value_of_type_handle(expected_ty)) {
                return Err(ValidationError::new(
                    ValidationErrorKind::CallResultMismatch,
                    "the CallResult type does not match the callee's result type",
                    sctx.clone().with_expression(handle),
                ));
            }
            mark_result_use(state, handle, sctx)?;
        }
    }
    push_unique_function(&mut state.called_functions, callee);
    Ok(())
}

fn validate_block(
    bctx: &BlockContext,
    state: &mut StatementState,
    block: &Block,
    prefix: &Vec<u32>,
    abilities: BlockAbilities,
) -> Result<(), ValidationError> {
    let module = bctx.module;
    let mut i = 0;
    while i < block.body.len() {
        let statement = match block.body.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let mut path = prefix.clone();
        path.push(i as u32);
        let sctx = bctx.base_context.clone().with_statement_path(&path);
        match statement {
            Statement::Block(inner) => {
                validate_block(bctx, state, inner, &path, abilities)?;
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let condition_ty = stmt_expr_type(bctx.expression_types, *condition, &sctx)?;
                if !is_bool_scalar(module, condition_ty) {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidIfCondition,
                        "an if condition must be a boolean scalar value",
                        sctx.clone().with_expression(*condition),
                    ));
                }
                validate_block(bctx, state, accept, &path, abilities)?;
                validate_block(bctx, state, reject, &path, abilities)?;
            }
            Statement::Switch { selector, cases } => {
                let selector_ty = stmt_expr_type(bctx.expression_types, *selector, &sctx)?;
                let mut uint = false;
                let mut selector_ok = false;
                if selector_ty.space.is_none() {
                    if let Some((None, scalar)) = shape_of_base(module, selector_ty.base) {
                        if scalar.kind == ScalarKind::Uint {
                            uint = true;
                            selector_ok = true;
                        } else if scalar.kind == ScalarKind::Sint {
                            selector_ok = true;
                        }
                    }
                }
                if !selector_ok {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidSwitchSelector,
                        "a switch selector must be an integer scalar value",
                        sctx.clone().with_expression(*selector),
                    ));
                }
                let mut seen: Vec<SwitchValue> = Vec::new();
                let mut defaults: u32 = 0;
                let mut ci = 0;
                while ci < cases.len() {
                    let case = &cases[ci];
                    match case.value {
                        SwitchValue::I32(_) => {
                            if uint {
                                return Err(ValidationError::new(
                                    ValidationErrorKind::SwitchCaseTypeMismatch,
                                    "an i32 switch case does not match a u32 selector",
                                    sctx.clone(),
                                ));
                            }
                        }
                        SwitchValue::U32(_) => {
                            if !uint {
                                return Err(ValidationError::new(
                                    ValidationErrorKind::SwitchCaseTypeMismatch,
                                    "a u32 switch case does not match an i32 selector",
                                    sctx.clone(),
                                ));
                            }
                        }
                        SwitchValue::Default => {
                            defaults += 1;
                        }
                    }
                    if seen.contains(&case.value) {
                        if case.value.is_default() {
                            return Err(ValidationError::new(
                                ValidationErrorKind::MultipleSwitchDefault,
                                "a switch may have only one default case",
                                sctx.clone(),
                            ));
                        }
                        return Err(ValidationError::new(
                            ValidationErrorKind::DuplicateSwitchCase,
                            "a switch case value is duplicated",
                            sctx.clone(),
                        ));
                    }
                    seen.push(case.value);
                    ci += 1;
                }
                if defaults == 0 {
                    return Err(ValidationError::new(
                        ValidationErrorKind::MissingSwitchDefault,
                        "a switch must have a default case",
                        sctx.clone(),
                    ));
                }
                if cases.len() > 0 {
                    let last = &cases[cases.len() - 1];
                    if last.fall_through {
                        return Err(ValidationError::new(
                            ValidationErrorKind::SwitchFallThroughOnLastCase,
                            "the last switch case must not fall through",
                            sctx.clone(),
                        ));
                    }
                }
                let case_abilities = BlockAbilities {
                    can_break: true,
                    can_continue: abilities.can_continue,
                    can_return: abilities.can_return,
                };
                ci = 0;
                while ci < cases.len() {
                    let mut cpath = path.clone();
                    cpath.push(ci as u32);
                    validate_block(bctx, state, &cases[ci].body, &cpath, case_abilities)?;
                    ci += 1;
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                let body_abilities = BlockAbilities {
                    can_break: true,
                    can_continue: true,
                    can_return: abilities.can_return,
                };
                validate_block(bctx, state, body, &path, body_abilities)?;
                let mut cpath = path.clone();
                cpath.push(u32::MAX);
                let continuing_abilities = BlockAbilities {
                    can_break: false,
                    can_continue: false,
                    can_return: false,
                };
                validate_block(bctx, state, continuing, &cpath, continuing_abilities)?;
                if let Some(condition) = break_if {
                    let condition_ty = stmt_expr_type(bctx.expression_types, *condition, &sctx)?;
                    if !is_bool_scalar(module, condition_ty) {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidLoopBreakCondition,
                            "a loop break-if condition must be a boolean scalar value",
                            sctx.clone().with_expression(*condition),
                        ));
                    }
                }
            }
            Statement::Break => {
                if !abilities.can_break {
                    return Err(ValidationError::new(
                        ValidationErrorKind::BreakOutsideLoopOrSwitch,
                        "break is only allowed inside a loop or switch (and not directly in a continuing block)",
                        sctx,
                    ));
                }
            }
            Statement::Continue => {
                if !abilities.can_continue {
                    return Err(ValidationError::new(
                        ValidationErrorKind::ContinueOutsideLoop,
                        "continue is only allowed inside a loop body (and not in a continuing block)",
                        sctx,
                    ));
                }
            }
            Statement::Return { value } => {
                if !abilities.can_return {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidReturnSpot,
                        "return is not allowed in a continuing block",
                        sctx,
                    ));
                }
                match (&bctx.function.result, value) {
                    (None, None) => {}
                    (None, Some(handle)) => {
                        let _ = stmt_expr_type(bctx.expression_types, *handle, &sctx)?;
                        return Err(ValidationError::new(
                            ValidationErrorKind::ReturnTypeMismatch,
                            "a function without a result value must use return without a value",
                            sctx.clone().with_expression(*handle),
                        ));
                    }
                    (Some(result), Some(handle)) => {
                        let actual = stmt_expr_type(bctx.expression_types, *handle, &sctx)?;
                        let expected = value_of_type_handle(result.ty);
                        if !resolved_equal(module, expected, actual) {
                            return Err(ValidationError::new(
                                ValidationErrorKind::ReturnTypeMismatch,
                                "the return value type does not match the function's result type",
                                sctx.clone().with_expression(*handle),
                            ));
                        }
                    }
                    (Some(_), None) => {
                        return Err(ValidationError::new(
                            ValidationErrorKind::ReturnTypeMismatch,
                            "a value-returning function must return a value",
                            sctx,
                        ))
                    }
                }
            }
            Statement::Kill => {
                state.stage_requirement = state.stage_requirement.intersection(StageMask::FRAGMENT);
            }
            Statement::ControlBarrier(barrier) | Statement::MemoryBarrier(barrier) => {
                let known = Barrier::STORAGE
                    .union(Barrier::WORK_GROUP)
                    .union(Barrier::SUB_GROUP)
                    .union(Barrier::TEXTURE)
                    .0;
                if (barrier.0 & !known) != 0 {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidBarrier,
                        "barrier flags contain unknown bits",
                        sctx,
                    ));
                }
                state.stage_requirement = state.stage_requirement.intersection(StageMask::COMPUTE);
            }
            Statement::Store { pointer, value } => {
                let pointer_ty = stmt_expr_type(bctx.expression_types, *pointer, &sctx)?;
                let space = match pointer_ty.space {
                    Some(value) => value,
                    None => {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidStorePointer,
                            "a store destination must be a pointer",
                            sctx.clone().with_expression(*pointer),
                        ))
                    }
                };
                match space {
                    AddressSpace::Function
                    | AddressSpace::Private
                    | AddressSpace::WorkGroup => {}
                    AddressSpace::Storage { access } => {
                        if !access.contains(StorageAccess::STORE) {
                            return Err(ValidationError::new(
                                ValidationErrorKind::StoreToReadOnly,
                                "store writes through a read-only storage pointer (access has no STORE bit)",
                                sctx.clone().with_expression(*pointer),
                            ));
                        }
                    }
                    AddressSpace::Uniform | AddressSpace::Handle => {
                        return Err(ValidationError::new(
                            ValidationErrorKind::StoreToReadOnly,
                            "store writes through a read-only address space",
                            sctx.clone().with_expression(*pointer),
                        ))
                    }
                }
                let expected = match pointer_ty.base {
                    ResolvedBase::Type(handle) => {
                        let inner = module.type_inner(handle);
                        if matches!(inner, Some(TypeInner::RayQuery { .. })) {
                            return Err(ValidationError::new(
                                ValidationErrorKind::InvalidStorePointer,
                                "a ray query cannot be stored through a pointer",
                                sctx.clone().with_expression(*pointer),
                            ));
                        }
                        let sized = match bctx.type_infos.get(handle.index()) {
                            Some(info) => info.flags.contains(TypeFlags::SIZED),
                            None => false,
                        };
                        if !sized {
                            return Err(ValidationError::new(
                                ValidationErrorKind::InvalidStorePointer,
                                "cannot store through a pointer to an unsized type",
                                sctx.clone().with_expression(*pointer),
                            ));
                        }
                        match inner {
                            Some(TypeInner::Atomic(scalar)) => {
                                ResolvedType::value(ResolvedBase::Scalar(*scalar))
                            }
                            _ => value_of_type_handle(handle),
                        }
                    }
                    other => ResolvedType::value(other),
                };
                let value_ty = stmt_expr_type(bctx.expression_types, *value, &sctx)?;
                if !resolved_equal(module, expected, value_ty) {
                    return Err(ValidationError::new(
                        ValidationErrorKind::StoreTypeMismatch,
                        "the stored value type does not match the pointer's pointee type",
                        sctx.clone().with_expression(*value),
                    ));
                }
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                validate_image_store_stmt(
                    bctx,
                    *image,
                    *coordinate,
                    *array_index,
                    *value,
                    &sctx,
                )?;
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                validate_atomic_stmt(bctx, state, *pointer, *fun, *value, *result, &sctx)?;
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                validate_workgroup_uniform_load_stmt(bctx, state, *pointer, *result, &sctx)?;
            }
            Statement::Call {
                function,
                arguments,
                result,
            } => {
                validate_call_stmt(bctx, state, *function, arguments, *result, &sctx)?;
            }
        }
        i += 1;
    }
    Ok(())
}

/// Everything collected while validating one function body.
struct FunctionBodyResult {
    expression_types: Vec<ResolvedType>,
    expression_kinds: Vec<ExpressionKind>,
    named_expressions: Vec<NamedExpressionInfo>,
    stage_requirement: StageMask,
    used_globals: Vec<GlobalVariableHandle>,
    called_functions: Vec<FunctionHandle>,
}

fn validate_function_body(
    module: &Module,
    options: &ValidationOptions,
    type_infos: &Vec<TypeInfo>,
    signatures: &Vec<FunctionSignature>,
    function: &Function,
    base_context: &ValidationContext,
) -> Result<FunctionBodyResult, ValidationError> {
    let count = function.expressions.len();
    let mut resolved_opt: Vec<Option<ResolvedType>> = Vec::new();
    let mut kinds_opt: Vec<Option<ExpressionKind>> = Vec::new();
    let mut i = 0;
    while i < count {
        resolved_opt.push(None);
        kinds_opt.push(None);
        i += 1;
    }
    let mut stage_requirement = StageMask::ALL;
    let mut used_globals: Vec<GlobalVariableHandle> = Vec::new();
    let mut called_functions: Vec<FunctionHandle> = Vec::new();
    i = 0;
    while i < count {
        let expression = match function.expressions.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let operands = expression_operand_handles(expression);
        check_expression_operands(&operands, i as u32, count, true, base_context)?;
        let env = ExprEnv {
            module,
            options,
            type_infos,
            function: Some(function),
            expressions: &function.expressions,
            resolved: &resolved_opt,
            kinds: &kinds_opt,
            current: i as u32,
            is_global: false,
            base_context,
        };
        let ty = resolve_expression(&env, expression)?;
        let kind = expression_kind(&env, expression);
        resolved_opt[i] = Some(ty);
        kinds_opt[i] = Some(kind);
        if let Some(mask) = expression_stage_restriction(expression) {
            stage_requirement = stage_requirement.intersection(mask);
        }
        if let Expression::GlobalVariable(handle) = expression {
            push_unique_global(&mut used_globals, *handle);
        }
        i += 1;
    }
    let mut expression_types: Vec<ResolvedType> = Vec::new();
    let mut expression_kinds: Vec<ExpressionKind> = Vec::new();
    i = 0;
    while i < count {
        match resolved_opt.get(i) {
            Some(Some(value)) => expression_types.push(*value),
            _ => expression_types.push(ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL))),
        }
        match kinds_opt.get(i) {
            Some(Some(value)) => expression_kinds.push(*value),
            _ => expression_kinds.push(ExpressionKind::Const),
        }
        i += 1;
    }

    // Local variable initializers: type match, const/override expression,
    // ray-query initializer restriction (naga's order).
    i = 0;
    while i < function.local_variables.len() {
        let local_handle = LocalVariableHandle::new(i as u32);
        let local = match function.local_variables.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        if let Some(init) = local.init {
            let ctx = base_context.clone().with_local_variable(local_handle);
            if init.index() >= count {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidHandle,
                    "local variable initializer handle is out of range of the function's expression arena",
                    ctx.with_expression(init),
                ));
            }
            let expected = value_of_type_handle(local.ty);
            let actual = match expression_types.get(init.index()) {
                Some(value) => *value,
                None => ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL)),
            };
            if !resolved_equal(module, expected, actual) {
                return Err(ValidationError::new(
                    ValidationErrorKind::LocalInitializerTypeMismatch,
                    "local variable initializer type does not match the variable's type",
                    ctx.with_expression(init),
                ));
            }
            if options.flags.contains(ValidationFlags::CONSTANTS) {
                let kind = match expression_kinds.get(init.index()) {
                    Some(value) => *value,
                    None => ExpressionKind::Const,
                };
                if kind == ExpressionKind::Runtime {
                    return Err(ValidationError::new(
                        ValidationErrorKind::LocalInitializerNotConst,
                        "a local variable initializer must be a constant or override expression (runtime initializers are emitted as Store statements)",
                        ctx.with_expression(init),
                    ));
                }
            }
            if matches!(module.type_inner(local.ty), Some(TypeInner::RayQuery { .. })) {
                return Err(ValidationError::new(
                    ValidationErrorKind::RayQueryLocalInitializer,
                    "a ray-query local variable cannot have an initializer",
                    ctx.with_expression(init),
                ));
            }
        }
        i += 1;
    }

    // Named expressions (`let` bindings).
    let mut named: Vec<NamedExpressionInfo> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut named_handles: Vec<ExpressionHandle> = Vec::new();
    i = 0;
    while i < function.named_expressions.len() {
        let named_expression = &function.named_expressions[i];
        let ctx = base_context.clone().with_expression(named_expression.handle);
        if named_expression.handle.index() >= count {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidNamedExpression,
                "named expression handle is out of range of the function's expression arena",
                ctx,
            ));
        }
        if named_expression.name.len() == 0 {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidNamedExpression,
                "a named expression must have a non-empty name",
                ctx,
            ));
        }
        if names.contains(&named_expression.name) || named_handles.contains(&named_expression.handle) {
            return Err(ValidationError::new(
                ValidationErrorKind::DuplicateNamedExpression,
                "named expression names must be unique and an expression may be named at most once",
                ctx,
            ));
        }
        names.push(copy_text(named_expression.name.as_str()));
        named_handles.push(named_expression.handle);
        named.push(NamedExpressionInfo {
            handle: named_expression.handle,
            name: copy_text(named_expression.name.as_str()),
        });
        i += 1;
    }

    if options.flags.contains(ValidationFlags::BLOCKS) {
        let mut result_uses: Vec<u32> = Vec::new();
        let mut j = 0;
        while j < count {
            result_uses.push(0);
            j += 1;
        }
        let mut state = StatementState {
            stage_requirement: StageMask::ALL,
            used_globals: Vec::new(),
            called_functions: Vec::new(),
            result_uses,
        };
        let bctx = BlockContext {
            module,
            options,
            function,
            type_infos,
            expression_types: &expression_types,
            signatures,
            base_context,
        };
        let abilities = BlockAbilities {
            can_break: false,
            can_continue: false,
            can_return: true,
        };
        let prefix: Vec<u32> = Vec::new();
        validate_block(&bctx, &mut state, &function.body, &prefix, abilities)?;
        j = 0;
        while j < count {
            let expression = match function.expressions.get(j) {
                Some(value) => value,
                None => {
                    j += 1;
                    continue;
                }
            };
            if is_result_expression(expression) && state.result_uses[j] == 0 {
                return Err(ValidationError::new(
                    ValidationErrorKind::ResultExpressionUnused,
                    "a CallResult/AtomicResult/WorkGroupUniformLoadResult expression must be paired with exactly one statement",
                    base_context.clone().with_expression(ExpressionHandle::new(j as u32)),
                ));
            }
            j += 1;
        }
        stage_requirement = stage_requirement.intersection(state.stage_requirement);
        j = 0;
        while j < state.used_globals.len() {
            push_unique_global(&mut used_globals, state.used_globals[j]);
            j += 1;
        }
        j = 0;
        while j < state.called_functions.len() {
            push_unique_function(&mut called_functions, state.called_functions[j]);
            j += 1;
        }
    }

    Ok(FunctionBodyResult {
        expression_types,
        expression_kinds,
        named_expressions: named,
        stage_requirement,
        used_globals,
        called_functions,
    })
}

// ===========================================================================
// Call graph
// ===========================================================================

fn call_graph_dfs(
    infos: &Vec<FunctionInfo>,
    index: usize,
    states: &mut Vec<u8>,
) -> Result<(), ValidationError> {
    let state = match states.get(index) {
        Some(value) => *value,
        None => return Ok(()),
    };
    if state == 2 {
        return Ok(());
    }
    if state == 1 {
        return Err(ValidationError::new(
            ValidationErrorKind::RecursiveCall,
            "the module function call graph contains a cycle; recursive calls are not allowed",
            ValidationContext::new().with_function(FunctionHandle::new(index as u32)),
        ));
    }
    states[index] = 1;
    let mut i = 0;
    let called = match infos.get(index) {
        Some(value) => &value.called_functions,
        None => {
            states[index] = 2;
            return Ok(());
        }
    };
    while i < called.len() {
        let callee_index = called[i].index();
        if callee_index < infos.len() {
            call_graph_dfs(infos, callee_index, states)?;
        }
        i += 1;
    }
    states[index] = 2;
    Ok(())
}

fn check_call_graph_cycles(infos: &Vec<FunctionInfo>) -> Result<(), ValidationError> {
    let mut states: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < infos.len() {
        states.push(0);
        i += 1;
    }
    i = 0;
    while i < infos.len() {
        if states[i] == 0 {
            call_graph_dfs(infos, i, &mut states)?;
        }
        i += 1;
    }
    Ok(())
}

/// Intersect each function's stage requirement with the requirements of every
/// function it calls, until a fixed point is reached. The graph is acyclic
/// (checked before this runs), so masks only shrink and the loop terminates
/// in at most a few passes.
fn propagate_stage_requirements(infos: &mut Vec<FunctionInfo>) {
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < infos.len() {
            let mut requirement = infos[i].stage_requirement;
            let mut j = 0;
            while j < infos[i].called_functions.len() {
                let callee_index = infos[i].called_functions[j].index();
                if callee_index < infos.len() {
                    let combined = requirement.intersection(infos[callee_index].stage_requirement);
                    if combined != requirement {
                        requirement = combined;
                        changed = true;
                    }
                }
                j += 1;
            }
            infos[i].stage_requirement = requirement;
            i += 1;
        }
    }
}

/// Union each function's used globals with the used globals of every function
/// it calls, until a fixed point is reached.
fn propagate_global_uses(infos: &mut Vec<FunctionInfo>) {
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < infos.len() {
            let mut additions: Vec<GlobalVariableHandle> = Vec::new();
            let mut j = 0;
            while j < infos[i].called_functions.len() {
                let callee_index = infos[i].called_functions[j].index();
                if callee_index < infos.len() {
                    let mut k = 0;
                    while k < infos[callee_index].used_globals.len() {
                        let global = infos[callee_index].used_globals[k];
                        if !infos[i].used_globals.contains(&global) && !additions.contains(&global) {
                            additions.push(global);
                        }
                        k += 1;
                    }
                }
                j += 1;
            }
            let mut k = 0;
            while k < additions.len() {
                infos[i].used_globals.push(additions[k]);
                changed = true;
                k += 1;
            }
            i += 1;
        }
    }
}

// ===========================================================================
// Entry-point IO validation
// ===========================================================================

struct VaryingState {
    stage: ShaderStage,
    input_locations: Vec<u32>,
    output_locations: Vec<u32>,
    input_builtins: Vec<BuiltIn>,
    output_builtins: Vec<BuiltIn>,
    input_blend: Vec<u32>,
    output_blend: Vec<u32>,
    has_vertex_position: bool,
}

fn builtin_allowed(stage: ShaderStage, output: bool, builtin: BuiltIn) -> bool {
    match builtin {
        BuiltIn::Position { .. } => {
            (stage == ShaderStage::Vertex && output)
                || (stage == ShaderStage::Fragment && !output)
        }
        BuiltIn::VertexIndex | BuiltIn::InstanceIndex => {
            stage == ShaderStage::Vertex && !output
        }
        BuiltIn::PrimitiveIndex => stage == ShaderStage::Fragment && !output,
        BuiltIn::FrontFacing => stage == ShaderStage::Fragment && !output,
        BuiltIn::FragDepth => stage == ShaderStage::Fragment && output,
        BuiltIn::PointCoord => stage == ShaderStage::Fragment && !output,
        BuiltIn::SampleIndex => stage == ShaderStage::Fragment && !output,
        BuiltIn::SampleMask => stage == ShaderStage::Fragment,
        BuiltIn::ClipDistances | BuiltIn::CullDistance => {
            stage == ShaderStage::Vertex && output
        }
        BuiltIn::GlobalInvocationId
        | BuiltIn::LocalInvocationId
        | BuiltIn::LocalInvocationIndex
        | BuiltIn::WorkGroupId
        | BuiltIn::NumWorkGroups => stage == ShaderStage::Compute && !output,
        BuiltIn::GlobalInvocationIndex | BuiltIn::WorkgroupIndex => {
            stage == ShaderStage::Compute && !output
        }
        BuiltIn::SubgroupSize | BuiltIn::SubgroupInvocationId => {
            (stage == ShaderStage::Compute || stage == ShaderStage::Fragment) && !output
        }
        BuiltIn::SubgroupId | BuiltIn::NumSubgroups => {
            stage == ShaderStage::Compute && !output
        }
    }
}

fn builtin_capability(builtin: BuiltIn) -> Option<Capabilities> {
    match builtin {
        BuiltIn::PrimitiveIndex => Some(Capabilities::PRIMITIVE_INDEX),
        BuiltIn::ClipDistances => Some(Capabilities::CLIP_DISTANCES),
        BuiltIn::CullDistance => Some(Capabilities::CULL_DISTANCE),
        BuiltIn::SampleIndex => Some(Capabilities::MULTISAMPLED_SHADING),
        BuiltIn::GlobalInvocationIndex | BuiltIn::WorkgroupIndex => {
            Some(Capabilities::LINEAR_INDEXING)
        }
        BuiltIn::SubgroupSize
        | BuiltIn::SubgroupInvocationId
        | BuiltIn::SubgroupId
        | BuiltIn::NumSubgroups => Some(Capabilities::SUBGROUP),
        _ => None,
    }
}

fn is_scalar_type_handle(module: &Module, ty: TypeHandle, expected: Scalar) -> bool {
    match module.type_inner(ty) {
        Some(TypeInner::Scalar(scalar)) => *scalar == expected,
        _ => false,
    }
}

fn is_vector_type_handle(
    module: &Module,
    ty: TypeHandle,
    size: VectorSize,
    expected: Scalar,
) -> bool {
    match module.type_inner(ty) {
        Some(TypeInner::Vector {
            size: actual_size,
            scalar,
        }) => *actual_size == size && *scalar == expected,
        _ => false,
    }
}

fn builtin_type_matches(module: &Module, ty: TypeHandle, builtin: BuiltIn) -> bool {
    match builtin {
        BuiltIn::Position { .. } => {
            is_vector_type_handle(module, ty, VectorSize::Quad, Scalar::F32)
        }
        BuiltIn::VertexIndex
        | BuiltIn::InstanceIndex
        | BuiltIn::PrimitiveIndex
        | BuiltIn::SampleIndex
        | BuiltIn::SampleMask
        | BuiltIn::LocalInvocationIndex
        | BuiltIn::GlobalInvocationIndex
        | BuiltIn::WorkgroupIndex
        | BuiltIn::SubgroupSize
        | BuiltIn::SubgroupInvocationId
        | BuiltIn::SubgroupId
        | BuiltIn::NumSubgroups => is_scalar_type_handle(module, ty, Scalar::U32),
        BuiltIn::FrontFacing => is_scalar_type_handle(module, ty, Scalar::BOOL),
        BuiltIn::FragDepth => is_scalar_type_handle(module, ty, Scalar::F32),
        BuiltIn::PointCoord => is_vector_type_handle(module, ty, VectorSize::Bi, Scalar::F32),
        BuiltIn::GlobalInvocationId
        | BuiltIn::LocalInvocationId
        | BuiltIn::WorkGroupId
        | BuiltIn::NumWorkGroups => {
            is_vector_type_handle(module, ty, VectorSize::Tri, Scalar::U32)
        }
        BuiltIn::ClipDistances | BuiltIn::CullDistance => match module.type_inner(ty) {
            Some(TypeInner::Array { base, size, .. }) => {
                is_scalar_type_handle(module, *base, Scalar::F32)
                    && match size {
                        ArraySize::Constant(_) | ArraySize::Pending(_) => true,
                        ArraySize::Dynamic => false,
                    }
            }
            _ => false,
        },
    }
}

/// The canonical form of a built-in used for duplicate detection: the
/// `@invariant` flag of `Position` does not make it a different built-in, so
/// `Position { invariant: true }` and `Position { invariant: false }` collide.
/// The original value (including `invariant`) is what `EntryPointInfo` stores.
fn canonical_builtin(builtin: BuiltIn) -> BuiltIn {
    match builtin {
        BuiltIn::Position { .. } => BuiltIn::Position { invariant: false },
        _ => builtin,
    }
}

fn builtin_list_contains(list: &Vec<BuiltIn>, builtin: BuiltIn) -> bool {
    let canonical = canonical_builtin(builtin);
    let mut i = 0;
    while i < list.len() {
        if canonical_builtin(list[i]) == canonical {
            return true;
        }
        i += 1;
    }
    false
}

/// Validate one `Binding` (a direct argument/result binding or an IO struct
/// member binding) against its type.
fn validate_varying(
    module: &Module,
    options: &ValidationOptions,
    type_infos: &Vec<TypeInfo>,
    state: &mut VaryingState,
    ty: TypeHandle,
    binding: &Binding,
    output: bool,
    is_struct_member: bool,
    member_index: Option<u32>,
    ep_ctx: &ValidationContext,
) -> Result<(), ValidationError> {
    let mut ctx = ep_ctx.clone();
    if let Some(index) = member_index {
        ctx = ctx.with_member_index(index);
    }
    match binding {
        Binding::BuiltIn(builtin) => {
            let duplicate = if output {
                builtin_list_contains(&state.output_builtins, *builtin)
            } else {
                builtin_list_contains(&state.input_builtins, *builtin)
            };
            if duplicate {
                return Err(ValidationError::new(
                    ValidationErrorKind::DuplicateBuiltIn,
                    "the same built-in appears more than once in this entry-point direction",
                    ctx.with_type(ty),
                ));
            }
            if !builtin_allowed(state.stage, output, *builtin) {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidBuiltInStage,
                    "this built-in is not available in this shader stage and direction",
                    ctx.with_type(ty),
                ));
            }
            if !builtin_type_matches(module, ty, *builtin) {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidBuiltInType,
                    "the type of this built-in does not match its required type",
                    ctx.with_type(ty),
                ));
            }
            if let Some(capability) = builtin_capability(*builtin) {
                require_capability(options, capability, ctx.clone().with_type(ty), "this built-in")?;
            }
            if output {
                state.output_builtins.push(*builtin);
            } else {
                state.input_builtins.push(*builtin);
            }
            if output
                && state.stage == ShaderStage::Vertex
                && matches!(builtin, BuiltIn::Position { .. })
            {
                state.has_vertex_position = true;
            }
        }
        Binding::Location {
            location,
            interpolation,
            sampling,
            blend_src,
        } => {
            if state.stage == ShaderStage::Compute {
                return Err(ValidationError::new(
                    ValidationErrorKind::InvalidBindingForStage,
                    "compute entry points cannot have @location bindings",
                    ctx.with_type(ty),
                ));
            }
            if let Some(blend) = blend_src {
                if !is_struct_member {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidBlendSrc,
                        "@blend_src is only valid on a struct member of a fragment output",
                        ctx,
                    ));
                }
                if !(output && state.stage == ShaderStage::Fragment) {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidBlendSrc,
                        "@blend_src is only valid on a fragment output",
                        ctx,
                    ));
                }
                if *blend > 1 {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidBlendSrc,
                        "@blend_src must be 0 or 1",
                        ctx,
                    ));
                }
                if *location != 0 {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidBlendSrc,
                        "@blend_src requires @location(0)",
                        ctx,
                    ));
                }
                require_capability(
                    options,
                    Capabilities::DUAL_SOURCE_BLENDING,
                    ctx.clone(),
                    "@blend_src",
                )?;
            }
            let info = match type_infos.get(ty.index()) {
                Some(value) => *value,
                None => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::NotIOShareableType,
                        "the type of a @location binding is not a validated type",
                        ctx.with_type(ty),
                    ))
                }
            };
            if !info.flags.contains(TypeFlags::IO_SHAREABLE) {
                return Err(ValidationError::new(
                    ValidationErrorKind::NotIOShareableType,
                    "a @location binding requires a numeric scalar or vector type (or an @interpolate(per_vertex) array of one)",
                    ctx.with_type(ty),
                ));
            }
            let mut scalar_kind: Option<ScalarKind> = None;
            match module.type_inner(ty) {
                Some(TypeInner::Scalar(scalar)) => scalar_kind = Some(scalar.kind),
                Some(TypeInner::Vector { scalar, .. }) => scalar_kind = Some(scalar.kind),
                _ => {}
            }
            let needs_interpolation = (state.stage == ShaderStage::Vertex && output)
                || (state.stage == ShaderStage::Fragment && !output);
            if *interpolation == Some(Interpolation::PerVertex) {
                if !(state.stage == ShaderStage::Fragment && !output) {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidInterpolation,
                        "@interpolate(per_vertex) is only valid for fragment inputs",
                        ctx,
                    ));
                }
                require_capability(
                    options,
                    Capabilities::PER_VERTEX,
                    ctx.clone(),
                    "@interpolate(per_vertex)",
                )?;
                match sampling {
                    None | Some(Sampling::Center) => {}
                    _ => {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidInterpolation,
                            "@interpolate(per_vertex) allows only Center sampling or no sampling",
                            ctx,
                        ))
                    }
                }
                let shape_ok = match module.type_inner(ty) {
                    Some(TypeInner::Array {
                        base,
                        size: ArraySize::Constant(3),
                        ..
                    }) => match type_infos.get(base.index()) {
                        Some(base_info) => base_info.flags.contains(TypeFlags::IO_SHAREABLE),
                        None => false,
                    },
                    _ => false,
                };
                if !shape_ok {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidInterpolation,
                        "@interpolate(per_vertex) requires an array<T, 3> of an IO-shareable scalar/vector type",
                        ctx.with_type(ty),
                    ));
                }
            } else {
                if sampling.is_some() && interpolation.is_none() {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidInterpolation,
                        "a sampling qualifier requires an interpolation qualifier",
                        ctx,
                    ));
                }
                let combo_ok = match interpolation {
                    None => sampling.is_none(),
                    Some(Interpolation::Perspective) | Some(Interpolation::Linear) => {
                        match sampling {
                            None
                            | Some(Sampling::Center)
                            | Some(Sampling::Centroid)
                            | Some(Sampling::Sample) => true,
                            _ => false,
                        }
                    }
                    Some(Interpolation::Flat) => match sampling {
                        None | Some(Sampling::First) | Some(Sampling::Either) => true,
                        _ => false,
                    },
                    Some(Interpolation::PerVertex) => true,
                };
                if !combo_ok {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidInterpolation,
                        "invalid combination of interpolation and sampling qualifiers",
                        ctx,
                    ));
                }
                match sampling {
                    Some(Sampling::Sample) => {
                        require_capability(
                            options,
                            Capabilities::MULTISAMPLED_SHADING,
                            ctx.clone(),
                            "@interpolate(..., sample)",
                        )?;
                    }
                    _ => {}
                }
                match scalar_kind {
                    Some(ScalarKind::Float) => {}
                    Some(ScalarKind::Sint) | Some(ScalarKind::Uint) => {
                        if needs_interpolation && *interpolation != Some(Interpolation::Flat) {
                            return Err(ValidationError::new(
                                ValidationErrorKind::InvalidInterpolation,
                                "integer @location bindings on vertex outputs and fragment inputs require @interpolate(flat)",
                                ctx.with_type(ty),
                            ));
                        }
                    }
                    _ => {}
                }
            }
            if blend_src.is_some() {
                // Both dual-source blending members intentionally share
                // @location(0); the @blend_src index distinguishes them, so
                // the location collision check does not apply.
                let already = if output {
                    state.output_locations.contains(location)
                } else {
                    state.input_locations.contains(location)
                };
                if !already {
                    if output {
                        state.output_locations.push(*location);
                    } else {
                        state.input_locations.push(*location);
                    }
                }
            } else {
                let duplicate_location = if output {
                    state.output_locations.contains(location)
                } else {
                    state.input_locations.contains(location)
                };
                if duplicate_location {
                    return Err(ValidationError::new(
                        ValidationErrorKind::BindingCollision,
                        "multiple @location bindings use the same location in this entry-point direction",
                        ctx,
                    ));
                }
                if output {
                    state.output_locations.push(*location);
                } else {
                    state.input_locations.push(*location);
                }
            }
            if let Some(blend) = blend_src {
                let duplicate_blend = if output {
                    state.output_blend.contains(blend)
                } else {
                    state.input_blend.contains(blend)
                };
                if duplicate_blend {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidBlendSrc,
                        "the same @blend_src index appears more than once",
                        ctx,
                    ));
                }
                if output {
                    state.output_blend.push(*blend);
                } else {
                    state.input_blend.push(*blend);
                }
            }
        }
    }
    Ok(())
}

struct IoInfo {
    argument_bindings: Vec<Option<Binding>>,
    result_binding: Option<Binding>,
    input_locations: Vec<u32>,
    output_locations: Vec<u32>,
    input_builtins: Vec<BuiltIn>,
    output_builtins: Vec<BuiltIn>,
}

fn validate_entry_point_io(
    module: &Module,
    options: &ValidationOptions,
    type_infos: &Vec<TypeInfo>,
    ep: &EntryPoint,
    ep_ctx: &ValidationContext,
) -> Result<IoInfo, ValidationError> {
    let mut state = VaryingState {
        stage: ep.stage,
        input_locations: Vec::new(),
        output_locations: Vec::new(),
        input_builtins: Vec::new(),
        output_builtins: Vec::new(),
        input_blend: Vec::new(),
        output_blend: Vec::new(),
        has_vertex_position: false,
    };
    let mut argument_bindings: Vec<Option<Binding>> = Vec::new();
    let mut i = 0;
    while i < ep.function.arguments.len() {
        let argument = &ep.function.arguments[i];
        argument_bindings.push(argument.binding.clone());
        let ctx = ep_ctx.clone().with_argument_index(i as u32);
        match &argument.binding {
            Some(binding) => {
                validate_varying(
                    module,
                    options,
                    type_infos,
                    &mut state,
                    argument.ty,
                    binding,
                    false,
                    false,
                    None,
                    &ctx,
                )?;
            }
            None => {
                let members = match module.type_inner(argument.ty) {
                    Some(TypeInner::Struct { members, .. }) => Some(members),
                    _ => None,
                };
                let members = match members {
                    Some(value) => value,
                    None => {
                        return Err(ValidationError::new(
                            ValidationErrorKind::MissingBinding,
                            "an entry point argument must have a binding, or be a struct whose members all have bindings",
                            ctx.with_type(argument.ty),
                        ))
                    }
                };
                let mut j = 0;
                while j < members.len() {
                    let member = &members[j];
                    match &member.binding {
                        Some(binding) => {
                            validate_varying(
                                module,
                                options,
                                type_infos,
                                &mut state,
                                member.ty,
                                binding,
                                false,
                                true,
                                Some(j as u32),
                                &ctx,
                            )?;
                        }
                        None => {
                            return Err(ValidationError::new(
                                ValidationErrorKind::StructMemberMissingBinding,
                                "every member of an entry-point IO struct must have a binding",
                                ctx.with_type(member.ty).with_member_index(j as u32),
                            ))
                        }
                    }
                    j += 1;
                }
            }
        }
        i += 1;
    }
    let result_binding = match &ep.function.result {
        Some(result) => result.binding.clone(),
        None => None,
    };
    if ep.stage == ShaderStage::Compute && ep.function.result.is_some() {
        return Err(ValidationError::new(
            ValidationErrorKind::UnexpectedComputeShaderResult,
            "a compute entry point must not return a value",
            ep_ctx.clone(),
        ));
    }
    if let Some(result) = &ep.function.result {
        match &result.binding {
            Some(binding) => {
                validate_varying(
                    module,
                    options,
                    type_infos,
                    &mut state,
                    result.ty,
                    binding,
                    true,
                    false,
                    None,
                    ep_ctx,
                )?;
            }
            None => {
                let members = match module.type_inner(result.ty) {
                    Some(TypeInner::Struct { members, .. }) => Some(members),
                    _ => None,
                };
                let members = match members {
                    Some(value) => value,
                    None => {
                        return Err(ValidationError::new(
                            ValidationErrorKind::MissingBinding,
                            "an entry point result must have a binding, or be a struct whose members all have bindings",
                            ep_ctx.clone().with_type(result.ty),
                        ))
                    }
                };
                let mut j = 0;
                while j < members.len() {
                    let member = &members[j];
                    match &member.binding {
                        Some(binding) => {
                            validate_varying(
                                module,
                                options,
                                type_infos,
                                &mut state,
                                member.ty,
                                binding,
                                true,
                                true,
                                Some(j as u32),
                                ep_ctx,
                            )?;
                        }
                        None => {
                            return Err(ValidationError::new(
                                ValidationErrorKind::StructMemberMissingBinding,
                                "every member of an entry-point IO struct must have a binding",
                                ep_ctx.clone().with_type(member.ty).with_member_index(j as u32),
                            ))
                        }
                    }
                    j += 1;
                }
            }
        }
    }
    if ep.stage == ShaderStage::Vertex && !state.has_vertex_position {
        return Err(ValidationError::new(
            ValidationErrorKind::MissingVertexOutputPosition,
            "a vertex entry point must return a @builtin(position) output (directly or as a struct member)",
            ep_ctx.clone(),
        ));
    }
    Ok(IoInfo {
        argument_bindings,
        result_binding,
        input_locations: state.input_locations,
        output_locations: state.output_locations,
        input_builtins: state.input_builtins,
        output_builtins: state.output_builtins,
    })
}

fn validate_entry_points(
    module: &Module,
    options: &ValidationOptions,
    type_infos: &Vec<TypeInfo>,
    global_types: &Vec<ResolvedType>,
    global_kinds: &Vec<ExpressionKind>,
    signatures: &Vec<FunctionSignature>,
    function_infos: &Vec<FunctionInfo>,
) -> Result<Vec<EntryPointInfo>, ValidationError> {
    let mut result: Vec<EntryPointInfo> = Vec::new();
    let mut seen_names: Vec<String> = Vec::new();
    let mut seen_stages: Vec<ShaderStage> = Vec::new();
    let mut i = 0;
    while i < module.entry_points.len() {
        let ep = &module.entry_points[i];
        let ep_ctx = ValidationContext::new().with_entry_point(i as u32, ep.name.as_str());
        if ep.name.len() == 0 {
            return Err(ValidationError::new(
                ValidationErrorKind::InvalidEntryPointName,
                "an entry point name must not be empty",
                ep_ctx,
            ));
        }
        let mut duplicate = false;
        let mut k = 0;
        while k < seen_names.len() {
            if seen_names[k].as_str() == ep.name.as_str() && seen_stages[k] == ep.stage {
                duplicate = true;
            }
            k += 1;
        }
        if duplicate {
            return Err(ValidationError::new(
                ValidationErrorKind::EntryPointConflict,
                "two entry points have the same name and stage",
                ep_ctx,
            ));
        }
        seen_names.push(copy_text(ep.name.as_str()));
        seen_stages.push(ep.stage);
        if let Some(function_name) = &ep.function.name {
            if module.find_function(function_name.as_str()).is_some() {
                return Err(ValidationError::new(
                    ValidationErrorKind::EntryPointFunctionInFunctions,
                    "an entry point's function name also appears among module.functions; entry point functions belong only to the entry point",
                    ep_ctx,
                ));
            }
        }

        // Workgroup-size rules.
        match ep.stage {
            ShaderStage::Compute => {
                let overrides = ep.workgroup_size_overrides;
                let mut product: u32 = 1;
                let mut dim = 0;
                while dim < 3 {
                    let size = ep.workgroup_size[dim];
                    let has_override = match overrides {
                        Some(array) => array[dim].is_some(),
                        None => false,
                    };
                    if size == 0 {
                        if !has_override {
                            return Err(ValidationError::new(
                                ValidationErrorKind::WorkgroupSizeOutOfRange,
                                "a compute workgroup_size dimension is zero and has no corresponding workgroup_size_overrides expression",
                                ep_ctx,
                            ));
                        }
                    } else if size > options.max_workgroup_size {
                        return Err(ValidationError::new(
                            ValidationErrorKind::WorkgroupSizeOutOfRange,
                            "a compute workgroup_size dimension exceeds the configured max_workgroup_size",
                            ep_ctx,
                        ));
                    } else {
                        match product.checked_mul(size) {
                            Some(value) => product = value,
                            None => {
                                return Err(ValidationError::new(
                                    ValidationErrorKind::WorkgroupSizeOutOfRange,
                                    "the compute workgroup_size product overflows",
                                    ep_ctx,
                                ))
                            }
                        }
                    }
                    dim += 1;
                }
                if product > options.max_workgroup_invocations {
                    return Err(ValidationError::new(
                        ValidationErrorKind::WorkgroupSizeOutOfRange,
                        "the compute workgroup_size product exceeds the configured max_workgroup_invocations",
                        ep_ctx,
                    ));
                }
            }
            ShaderStage::Vertex | ShaderStage::Fragment => {
                if ep.workgroup_size[0] != 0
                    || ep.workgroup_size[1] != 0
                    || ep.workgroup_size[2] != 0
                {
                    return Err(ValidationError::new(
                        ValidationErrorKind::UnexpectedWorkgroupSize,
                        "vertex and fragment entry points must use workgroup_size [0, 0, 0]",
                        ep_ctx,
                    ));
                }
                if ep.workgroup_size_overrides.is_some() {
                    return Err(ValidationError::new(
                        ValidationErrorKind::UnexpectedWorkgroupSize,
                        "vertex and fragment entry points must not have workgroup_size_overrides",
                        ep_ctx,
                    ));
                }
            }
        }
        if let Some(array) = ep.workgroup_size_overrides {
            let mut dim = 0;
            while dim < 3 {
                if let Some(handle) = array[dim] {
                    if handle.index() >= global_types.len() {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidHandle,
                            "workgroup_size_overrides expression handle is out of range of module.global_expressions",
                            ep_ctx.clone().with_expression(handle),
                        ));
                    }
                    if options.flags.contains(ValidationFlags::CONSTANTS) {
                        let kind = match global_kinds.get(handle.index()) {
                            Some(value) => *value,
                            None => ExpressionKind::Const,
                        };
                        if kind != ExpressionKind::Override {
                            return Err(ValidationError::new(
                                ValidationErrorKind::InvalidWorkgroupSizeOverride,
                                "a workgroup_size_overrides entry must be an override expression (dependent on a pipeline override)",
                                ep_ctx.clone().with_expression(handle),
                            ));
                        }
                    }
                    let ty = match global_types.get(handle.index()) {
                        Some(value) => *value,
                        None => ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL)),
                    };
                    let type_ok = ty.space.is_none()
                        && match shape_of_base(module, ty.base) {
                            Some((None, scalar)) => {
                                (scalar.kind == ScalarKind::Sint
                                    || scalar.kind == ScalarKind::Uint)
                                    && scalar.width == 4
                            }
                            _ => false,
                        };
                    if !type_ok {
                        return Err(ValidationError::new(
                            ValidationErrorKind::InvalidWorkgroupSizeOverride,
                            "a workgroup_size_overrides expression must have an i32 or u32 scalar type",
                            ep_ctx.clone().with_expression(handle),
                        ));
                    }
                }
                dim += 1;
            }
        }

        let signature =
            validate_function_signature(module, type_infos, &ep.function, true, &ep_ctx)?;
        let io = if options.flags.contains(ValidationFlags::BINDINGS) {
            validate_entry_point_io(module, options, type_infos, ep, &ep_ctx)?
        } else {
            IoInfo {
                argument_bindings: Vec::new(),
                result_binding: None,
                input_locations: Vec::new(),
                output_locations: Vec::new(),
                input_builtins: Vec::new(),
                output_builtins: Vec::new(),
            }
        };
        let body = validate_function_body(
            module,
            options,
            type_infos,
            signatures,
            &ep.function,
            &ep_ctx,
        )?;
        let mut final_stage = body.stage_requirement;
        let mut used_globals = body.used_globals.clone();
        let mut c = 0;
        while c < body.called_functions.len() {
            let callee_index = body.called_functions[c].index();
            if callee_index < function_infos.len() {
                final_stage = final_stage
                    .intersection(function_infos[callee_index].stage_requirement);
                let mut g = 0;
                while g < function_infos[callee_index].used_globals.len() {
                    push_unique_global(
                        &mut used_globals,
                        function_infos[callee_index].used_globals[g],
                    );
                    g += 1;
                }
            }
            c += 1;
        }
        if options.flags.contains(ValidationFlags::STAGE_RULES)
            && !final_stage.contains(StageMask::for_stage(ep.stage))
        {
            return Err(ValidationError::new(
                ValidationErrorKind::ForbiddenStageOperation,
                "the entry point uses an operation that is not allowed at its stage (kill/derivative/implicit-LOD sampling require fragment; barriers and workgroupUniformLoad require compute)",
                ep_ctx,
            ));
        }
        if options.flags.contains(ValidationFlags::BINDINGS) {
            let mut bindings: Vec<ResourceBinding> = Vec::new();
            let mut g = 0;
            while g < used_globals.len() {
                let variable = match module.global_variables.get(used_globals[g].index()) {
                    Some(value) => value,
                    None => {
                        g += 1;
                        continue;
                    }
                };
                if let Some(binding) = variable.binding {
                    if bindings.contains(&binding) {
                        return Err(ValidationError::new(
                            ValidationErrorKind::EntryPointBindingCollision,
                            "two global variables used by this entry point share the same @group/@binding",
                            ep_ctx,
                        ));
                    }
                    bindings.push(binding);
                }
                g += 1;
            }
        }
        let function_info = FunctionInfo {
            arguments: signature.arguments.clone(),
            result: signature.result,
            local_variable_types: signature.local_types.clone(),
            expression_types: body.expression_types,
            expression_kinds: body.expression_kinds,
            named_expressions: body.named_expressions,
            stage_requirement: final_stage,
            used_globals,
            called_functions: body.called_functions,
        };
        result.push(EntryPointInfo {
            name: copy_text(ep.name.as_str()),
            stage: ep.stage,
            workgroup_size: ep.workgroup_size,
            workgroup_size_overrides: ep.workgroup_size_overrides,
            function: function_info,
            argument_bindings: io.argument_bindings,
            result_binding: io.result_binding,
            input_locations: io.input_locations,
            output_locations: io.output_locations,
            input_builtins: io.input_builtins,
            output_builtins: io.output_builtins,
        });
        i += 1;
    }
    Ok(result)
}

// ===========================================================================
// Entry point: validate_module
// ===========================================================================

/// Validate the module's `enable` / `requires` / `diagnostic` directives.
///
/// Rules, in `Module::directives` order:
///
/// * `enable` / `requires` must name a known extension (aliases accepted and
///   normalized; see [`crate::wgsl_parser::canonical_extension_name`]);
/// * the same extension may not be enabled twice or required twice
///   ([`ValidationErrorKind::DuplicateExtension`]);
/// * an extension may not be both enabled and required
///   ([`ValidationErrorKind::ConflictingExtension`]);
/// * a `diagnostic` directive needs a severity and a valid rule name (a
///   standard rule or a namespaced `namespace.rule` name).
///
/// Directive validation does not require the capability for an extension to
/// be enabled: capabilities are a separate, validator-wide mask. It also does
/// not require a module using `primitive_index` / `clip_distances` /
/// `linear_indexing` / `subgroups` built-ins to carry the matching `enable`
/// directive; that WGSL front-end rule belongs to [`crate::wgsl_semantics`]
/// and [`crate::wgsl_interface`].
fn validate_module_directives(module: &Module) -> Result<(), ValidationError> {
    let mut enabled: Vec<&'static str> = Vec::new();
    let mut required: Vec<&'static str> = Vec::new();
    let mut i = 0;
    while i < module.directives.len() {
        let directive = &module.directives[i];
        let context = ValidationContext::new().with_directive_index(i as u32);
        match directive.kind {
            ModuleDirectiveKind::Enable | ModuleDirectiveKind::Requires => {
                if directive.severity.is_some() {
                    let mut message = String::new();
                    message.push_str("a `");
                    message.push_str(directive.kind.as_str());
                    message.push_str("` directive cannot carry a diagnostic severity");
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidDirective,
                        message.as_str(),
                        context,
                    ));
                }
                let canonical = match crate::wgsl_parser::canonical_extension_name(
                    directive.name.as_str(),
                ) {
                    Some(value) => value,
                    None => {
                        let mut message = String::new();
                        message.push_str("unknown extension `");
                        message.push_str(directive.name.as_str());
                        message.push_str("` in `");
                        message.push_str(directive.kind.as_str());
                        message.push_str("` directive");
                        return Err(ValidationError::new(
                            ValidationErrorKind::UnknownExtension,
                            message.as_str(),
                            context,
                        ));
                    }
                };
                if directive.kind == ModuleDirectiveKind::Enable {
                    if enabled.contains(&canonical) {
                        let mut message = String::new();
                        message.push_str("extension `");
                        message.push_str(canonical);
                        message.push_str("` is enabled by more than one directive");
                        return Err(ValidationError::new(
                            ValidationErrorKind::DuplicateExtension,
                            message.as_str(),
                            context,
                        ));
                    }
                    if required.contains(&canonical) {
                        let mut message = String::new();
                        message.push_str("extension `");
                        message.push_str(canonical);
                        message.push_str("` is both enabled and required");
                        return Err(ValidationError::new(
                            ValidationErrorKind::ConflictingExtension,
                            message.as_str(),
                            context,
                        ));
                    }
                    enabled.push(canonical);
                } else {
                    if required.contains(&canonical) {
                        let mut message = String::new();
                        message.push_str("extension `");
                        message.push_str(canonical);
                        message.push_str("` is required by more than one directive");
                        return Err(ValidationError::new(
                            ValidationErrorKind::DuplicateExtension,
                            message.as_str(),
                            context,
                        ));
                    }
                    if enabled.contains(&canonical) {
                        let mut message = String::new();
                        message.push_str("extension `");
                        message.push_str(canonical);
                        message.push_str("` is both enabled and required");
                        return Err(ValidationError::new(
                            ValidationErrorKind::ConflictingExtension,
                            message.as_str(),
                            context,
                        ));
                    }
                    required.push(canonical);
                }
            }
            ModuleDirectiveKind::Diagnostic => {
                if directive.severity.is_none() {
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidDirective,
                        "a `diagnostic` directive requires a severity",
                        context,
                    ));
                }
                if !crate::wgsl_parser::is_valid_diagnostic_rule(directive.name.as_str()) {
                    let mut message = String::new();
                    message.push_str("unknown diagnostic rule `");
                    message.push_str(directive.name.as_str());
                    message.push('`');
                    return Err(ValidationError::new(
                        ValidationErrorKind::InvalidDirective,
                        message.as_str(),
                        context,
                    ));
                }
            }
        }
        i += 1;
    }
    Ok(())
}

/// Validate `module` and return resolved information about it.
///
/// See the module-level documentation for the validation order, the rules
/// checked and the deliberate deviations from naga's validator. On success
/// every handle in the module has been bounds-checked and every expression
/// has a resolved type in the returned [`ModuleInfo`].
pub fn validate_module(
    module: &Module,
    options: &ValidationOptions,
) -> Result<ModuleInfo, ValidationError> {
    validate_module_directives(module)?;
    let type_infos = validate_type_arena(module, options)?;
    let (global_types, global_kinds) =
        validate_global_expressions(module, options, &type_infos)?;
    if options.flags.contains(ValidationFlags::CONSTANTS) {
        check_initializer_cycles(module)?;
    }
    let constant_types =
        validate_constants(module, options, &type_infos, &global_types, &global_kinds)?;
    let override_types = validate_overrides(module, options, &type_infos, &global_types)?;
    let global_variable_types = validate_global_variables(
        module,
        options,
        &type_infos,
        &global_types,
        &global_kinds,
    )?;

    // Module functions: first all signatures, then all bodies.
    let mut signatures: Vec<FunctionSignature> = Vec::new();
    let mut function_infos: Vec<FunctionInfo> = Vec::new();
    let function_count = module.functions.len();
    let mut i = 0;
    while i < function_count {
        let handle = FunctionHandle::new(i as u32);
        let ctx = ValidationContext::new().with_function(handle);
        let function = match module.functions.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let signature = validate_function_signature(module, &type_infos, function, false, &ctx)?;
        signatures.push(signature);
        i += 1;
    }
    i = 0;
    while i < function_count {
        let handle = FunctionHandle::new(i as u32);
        let ctx = ValidationContext::new().with_function(handle);
        let function = match module.functions.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        let body =
            validate_function_body(module, options, &type_infos, &signatures, function, &ctx)?;
        let signature = match signatures.get(i) {
            Some(value) => value,
            None => {
                i += 1;
                continue;
            }
        };
        function_infos.push(FunctionInfo {
            arguments: signature.arguments.clone(),
            result: signature.result,
            local_variable_types: signature.local_types.clone(),
            expression_types: body.expression_types,
            expression_kinds: body.expression_kinds,
            named_expressions: body.named_expressions,
            stage_requirement: body.stage_requirement,
            used_globals: body.used_globals,
            called_functions: body.called_functions,
        });
        i += 1;
    }
    check_call_graph_cycles(&function_infos)?;
    propagate_stage_requirements(&mut function_infos);
    propagate_global_uses(&mut function_infos);

    let entry_points = validate_entry_points(
        module,
        options,
        &type_infos,
        &global_types,
        &global_kinds,
        &signatures,
        &function_infos,
    )?;

    let mut type_flags: Vec<TypeFlags> = Vec::new();
    let mut type_layouts: Vec<TypeLayout> = Vec::new();
    i = 0;
    while i < type_infos.len() {
        type_flags.push(type_infos[i].flags);
        type_layouts.push(type_infos[i].layout);
        i += 1;
    }
    Ok(ModuleInfo {
        enabled_extensions: module.enabled_extensions(),
        required_extensions: module.required_extensions(),
        type_flags,
        type_layouts,
        global_expression_types: global_types,
        global_expression_kinds: global_kinds,
        constant_types,
        override_types,
        global_variable_types,
        functions: function_infos,
        entry_points,
    })
}
