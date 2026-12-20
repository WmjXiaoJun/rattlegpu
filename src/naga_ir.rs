//! RattleGPU's Naga-style intermediate representation: the data model.
//!
//! This module defines the **data model** of RattleGPU's shader IR. It is
//! modelled on naga's `naga::ir` (`naga/src/ir/mod.rs` and `naga/src/ir/block.rs`
//! of the pinned naga 31 source; see `/tmp/wgpu-src/naga-ir-mod.rs` and
//! `/tmp/wgpu-src/naga-ir-block.rs`). It is the intended target of a lowering
//! from the WGSL AST / semantic layer ([`crate::wgsl_parser`],
//! [`crate::wgsl_semantics`], [`crate::wgsl_const_eval`]) and the input of the
//! module validator ([`crate::naga_validate`]).
//!
//! The module is deliberately **data only**: it does not type-check, validate,
//! evaluate constants or emit code. It does contain small constructors,
//! arena/handle lookups and a few descriptive classification helpers so that a
//! front end and a validator can share one vocabulary.
//!
//! # Position in the pipeline
//!
//! ```text
//! WGSL source
//!   -> wgsl_lexer::lex
//!   -> wgsl_parser::parse_module        (span-carrying AST)
//!   -> wgsl_semantics::check_module    (types, layout, names, checks)
//!   -> [lowering, next]                -> naga_ir::Module
//!   -> [naga_validate, next]           -> ModuleInfo / diagnostics
//! ```
//!
//! An entry point owns its [`Function`] (see [`EntryPoint::function`]), exactly
//! as in naga. [`Module::functions`] holds the callable helper functions.
//! Expressions live in two arenas:
//!
//! * [`Module::global_expressions`] holds constant / override expressions and
//!   global initializers. Handles stored in [`Constant::init`],
//!   [`Override::init`], [`GlobalVariable::init`] and
//!   [`EntryPoint::workgroup_size_overrides`] refer to this arena.
//! * [`Function::expressions`] holds the expressions of one function (and of
//!   an entry point's function). Handles stored in `Expression::*` operands,
//!   [`LocalVariable::init`], [`Statement`] operands and
//!   [`NamedExpression::handle`] refer to this arena.
//!
//! # Model overview
//!
//! * Handle newtypes ([`TypeHandle`], [`ConstantHandle`],
//!   [`OverrideHandle`], [`GlobalVariableHandle`], [`ExpressionHandle`],
//!   [`LocalVariableHandle`], [`FunctionHandle`], [`EntryPointHandle`]) are
//!   plain `u32` arena indexes. They are distinct types, so a type handle
//!   cannot be passed where a function handle is expected.
//! * [`Arena`] is a `Vec`-backed arena; [`Module`] owns one arena per
//!   module-level entity plus `Vec<EntryPoint>`. There is no deduplication or
//!   interning: the front end decides which handles to reuse.
//! * [`Module::directives`] carries the WGSL module directives (`enable`,
//!   `requires`, `diagnostic`) in source order as [`ModuleDirective`] values.
//!   They are preserved for emission and validated for known names; they do
//!   not enable capabilities by themselves (see
//!   [`crate::naga_validate::Capabilities`]).
//! * [`Type`] = optional name + [`TypeInner`]: scalars (boolean, 16/32/64-bit
//!   integers and floats, abstract numerics), vectors, matrices, atomics,
//!   pointers, arrays (constant / override / dynamic size, explicit stride),
//!   structs (explicit member offset / alignment / size / binding), images,
//!   samplers, binding arrays, acceleration structures and ray queries.
//! * [`Constant`] and [`Override`] are named values whose initializer is an
//!   expression in [`Module::global_expressions`]; [`GlobalVariable`] carries
//!   its address space, optional `@group`/`@binding` pair, type, optional
//!   initializer and memory decorations.
//! * [`Function`] carries arguments, an optional result, local variables, an
//!   expression arena, named expressions and a [`Block`] body. The `Block` is
//!   a thin wrapper around `Vec<Statement>` (the naga block helpers that only
//!   exist to maintain span side-tables are not needed here).
//! * [`Expression`] / [`Statement`] are broad naga-style subsets covering real
//!   shader bodies: literals, named constants/overrides, zero values,
//!   composite construction, indexing, loads, locals, globals, arguments,
//!   calls, casts/bitcasts, math/relational/derivative builtins, swizzles,
//!   array length, image sampling/load/query, unary/binary/select; and
//!   blocks, `if`/`switch`/`loop`, break/continue/return/discard, stores,
//!   image stores, calls, atomics, barriers, `workgroupUniformLoad`.
//!
//! # Naga differences (adapted or deliberately omitted)
//!
//! The goal is a coherent, Rattle-friendly IR in the *spirit* of naga, not a
//! byte-for-byte mirror. The following is the complete list of differences
//! from the pinned naga 31 `ir/mod.rs`:
//!
//! ## Structure and handles
//!
//! * Concrete handle newtypes are used instead of naga's generic
//!   `Handle<T>`; the arena is a plain [`Arena<T>`] instead of
//!   `Arena<T>`/`UniqueArena<T>`. There is no structural type deduplication,
//!   no `Range<Expression>`, and no incremental "insert" API. Lookups by
//!   handle are [`Module::get_type`], [`Module::get_constant`], ... and
//!   [`Function::get_expression`], ...
//! * Source spans (naga's `Block` span side-table and `WithSpan`) are omitted;
//!   this crate's diagnostics use the WGSL AST spans before lowering. Module
//!   directives likewise drop their spans in the IR.
//! * Naga's `Module::enable_extensions` bitflags and diagnostic-filter arenas
//!   are replaced by the ordered, name-based [`Module::directives`] list,
//!   which mirrors the WGSL source directives (including `requires` and
//!   `diagnostic`) and round-trips through emission.
//! * `Module::special_types`, `diagnostic_filters`, `diagnostic_filter_leaf`
//!   and `doc_comments` are omitted.
//! * `Statement::Emit(Range<Expression>)` is **omitted**. Naga uses `Emit`
//!   statements to schedule pure expressions at a particular execution point.
//!   Here every expression is in the function (or global) expression arena and
//!   is evaluated at the statement that uses it. The lowering must still
//!   append an expression after all of its operands; expressions are ordered
//!   by arena index. This is the single largest control-flow simplification.
//! * `Function::named_expressions` is a `Vec<NamedExpression>` (insertion
//!   order preserved) rather than naga's `FastIndexMap`.
//! * `StructMember` stores the computed `align` and `size` (in bytes) in
//!   addition to `offset`; naga stores only `offset` and re-derives layout.
//!   [`TypeInner::Struct`] names its total byte size `size` (naga calls this
//!   field `span`, which in this crate would be confused with a source span).
//! * `Literal::F16` carries the crate's existing IEEE-754 binary16 wrapper
//!   ([`wgsl_lexer::F16`]) because the crate MSRV (Rust 1.88) has no `f16`
//!   primitive.
//!
//! ## Types
//!
//! * `TypeInner::ValuePointer` is omitted: pointers are always represented as
//!   [`TypeInner::Pointer`] (a front end may allocate the pointee type).
//! * `TypeInner::CooperativeMatrix` and `TypeInner::HitObject` are omitted.
//! * [`AddressSpace`] keeps the six spaces this crate's WGSL front end can
//!   lower and represent: `Function`, `Private`, `WorkGroup`, `Uniform`,
//!   `Storage { access }` and `Handle`. Naga's `Immediate`, `TaskPayload`,
//!   `RayPayload` and `IncomingRayPayload` are omitted.
//! * [`ImageClass`], [`ImageDimension`], [`StorageFormat`],
//!   [`StorageAccess`] and [`MemoryDecorations`] follow naga 31, including
//!   [`ImageClass::External`] and the complete 41-entry storage-format table.
//! * [`Binding::Location`] keeps `location`, `interpolation`, `sampling` and
//!   `blend_src`; naga's `per_primitive` (mesh-pipeline only) is omitted.
//!   `Binding`/`BuiltIn` name the same concepts as naga; `BuiltIn::Position`
//!   carries `invariant`, as in naga 31.
//! * [`Override`] mirrors naga 31: optional name, optional `@id`, type and an
//!   optional initializer in [`Module::global_expressions`].
//! * [`ShaderStage`] is the port-local three-stage enum (`Vertex`, `Fragment`,
//!   `Compute`) matching [`crate::wgsl_parser::ShaderStage`]; naga's mesh/task/
//!   ray-tracing stages are omitted, as are `EarlyDepthTest`, `ConservativeDepth`,
//!   `MeshStageInfo`, `SpecialTypes` and `PredeclaredType`.
//!
//! ## Expressions omitted from naga's `Expression`
//!
//! Ray-query expressions (`RayQueryVertexPositions`, `RayQueryProceedResult`,
//! `RayQueryGetIntersection`, `RayQueryGetCurrentTMax`), hit-object queries
//! (`HitObjectQuery`), subgroup results (`SubgroupBallotResult`,
//! `SubgroupOperationResult`) and cooperative-matrix expressions
//! (`CooperativeLoad`, `CooperativeMultiplyAdd`). `Expression::Constant`,
//! `Expression::Override`, `Expression::Splat` and `Expression::Bitcast`
//! (all naga 31 variants) are present.
//!
//! ## Statements omitted from naga's `Statement`
//!
//! `Emit` (see above), ray-query statements (`RayQuery`, `RayPipelineFunction`,
//! `HitObject`), subgroup statements (`SubgroupBallot`, `SubgroupGather`,
//! `SubgroupCollectiveOperation`, `SubgroupBallotFindBit`), cooperative-matrix
//! stores (`CooperativeStore`), `DebugPrintf`, and `ImageAtomic` (an image
//! extension outside this crate's WGSL core subset; atomic operations on
//! `atomic<T>` values use [`Statement::Atomic`]). Naga's separate
//! `ControlBarrier` and `MemoryBarrier` variants are both present and take the
//! same [`Barrier`] flags.
//!
//! # Invariants the data model assumes but does not enforce
//!
//! These are the contracts that the lowering must maintain and that the next
//! validation layer is expected to check:
//!
//! 1. Every handle indexes its matching arena. [`Module::get_type`] and the
//!    other `get_*` helpers return `None` for an out-of-range handle; a valid
//!    module has no such handles anywhere. Handles inside one function's
//!    expressions refer to that function's expression arena, except that
//!    [`Constant`], [`Override`] and [`GlobalVariable`] handles refer to
//!    module-level arenas.
//! 2. Every operand of an expression has a **smaller** arena index than the
//!    expression using it. Expression arenas are flat (there is no `Emit`
//!    scoping): an expression may be used by any later expression or
//!    statement of the same function.
//! 3. `Constant::init`, `Override::init`, `GlobalVariable::init` and
//!    `EntryPoint::workgroup_size_overrides` hold handles into
//!    [`Module::global_expressions`]; `LocalVariable::init`, every
//!    `Expression` operand and every `Statement` operand hold handles into the
//!    enclosing [`Function::expressions`]. A global expression must not
//!    contain function-only variants (`Load`, `FunctionArgument`,
//!    `CallResult`, `ImageSample`, ...). Global expressions may only depend
//!    on earlier global expressions and module-level constants/overrides.
//! 4. `ArraySize::Constant(n)` has `n > 0`; `ArraySize::Pending(h)` refers to
//!    an [`Override`]; an array `stride` is a positive multiple of the
//!    element alignment and at least the element size. A dynamic-sized array
//!    appears only as the last member of a struct or as the type of a
//!    storage global / pointer base.
//! 5. Struct members are non-empty, have non-decreasing aligned offsets,
//!    `align` a power of two, `size` covering the member's representation and
//!    `TypeInner::Struct::size` covering all members (the last member may be a
//!    runtime-sized array). Struct names are the identity of named struct
//!    types; the front end reuses one [`TypeHandle`] for each named struct.
//! 6. `Expression::FunctionArgument(i)` indexes `Function::arguments`;
//!    `Expression::CallResult(f)` and `Statement::Call { function: f, .. }`
//!    refer to [`Module::functions`] (not to an entry point). Calls are
//!    acyclic and refer to functions that are fully defined. Calls to an
//!    entry point are not expressible: entry point functions are not in the
//!    `functions` arena.
//! 7. `Expression::CallResult(f)` is referenced by exactly the `result` of one
//!    [`Statement::Call`]; `Expression::AtomicResult { .. }` by exactly one
//!    [`Statement::Atomic`]; `Expression::WorkGroupUniformLoadResult { .. }` by
//!    exactly one [`Statement::WorkGroupUniformLoad`]. `AtomicResult.ty`
//!    matches the atomic's scalar type (and, for `comparison: true`, a struct
//!    with `old_value` / `exchanged` members, as naga documents).
//! 8. `Statement::Return { value: Some(e) }`'s `e` has the function's result
//!    type; a function with no result only uses `Return { value: None }` (or
//!    falls off the end). Control-flow operands are boolean (or integer for
//!    `switch`). `Loop::break_if` (when present) is a boolean.
//! 9. `Binding`s occur only on entry point arguments/results and on members of
//!    IO structs. A location binding on a non-floating-point type carries
//!    `interpolation: Some(Interpolation::Flat)` as naga requires, and
//!    `sampling` is only present with `interpolation`.
//! 10. `AddressSpace::Storage { access }` records naga's `StorageAccess`
//!     bits: WGSL `read` is `LOAD`, `write` is `STORE`, `read_write` is
//!     `LOAD | STORE`; `ATOMIC` is added when atomic operations are performed
//!     on the storage. Uniform / read-only storage pointers have no `STORE`
//!     bit; writes through them are invalid.
//! 11. `GlobalVariable::binding` is `Some` for `Uniform`, `Storage` and handle
//!     (texture/sampler) resources in an entry-point-visible module, and
//!     `None` for `Private`/`WorkGroup` variables. `@group`/`@binding` live in
//!     [`ResourceBinding`], not in the type.
//! 12. `EntryPoint::workgroup_size` is `[0, 0, 0]` for `Vertex`/`Fragment`
//!     entry points (naga's convention); a `Compute` entry point has a
//!     non-zero product. `workgroup_size_overrides`, when present, has one
//!     `Option<ExpressionHandle>` per dimension, each referring to a global
//!     override expression.
//!
//! # Rattle
//!
//! The file uses only owned `Vec`/`String`/`Option` data, index loops,
//! `match` and plain helper functions: no closures, no iterator adapters, no
//! `unsafe`, no `format!`, no panics and no exterior mutability. `#[derive]`
//! uses only the built-in traits. Tests live in `tests/naga_ir_tests.rs`.
//!
//! # Example
//!
//! ```
//! use wgpu_rattle::naga_ir::{
//!     Binding, Block, BuiltIn, EntryPoint, Expression, Function, FunctionArgument,
//!     FunctionResult, Literal, Module, Scalar, ShaderStage, Statement, Type, TypeInner,
//!     VectorSize,
//! };
//!
//! let mut module = Module::new();
//! let f32_ty = module.add_type(Type::new(TypeInner::Scalar(Scalar::F32)));
//! let vec4_f32 = module.add_type(Type::new(TypeInner::Vector {
//!     size: VectorSize::Quad,
//!     scalar: Scalar::F32,
//! }));
//!
//! // @fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
//! let mut function = Function::new(Some("main"));
//! function.set_result(FunctionResult::new(vec4_f32).with_binding(Binding::location(0)));
//! let one = function.add_expression(Expression::literal(Literal::F32(1.0)));
//! let splat = function.add_expression(Expression::splat(VectorSize::Quad, one));
//! function.push_statement(Statement::Return { value: Some(splat) });
//!
//! let handle = module.add_entry_point(EntryPoint::new(
//!     "main",
//!     ShaderStage::Fragment,
//!     [0, 0, 0],
//!     function,
//! ));
//! assert_eq!(module.get_entry_point(handle).map(|ep| ep.stage), Some(ShaderStage::Fragment));
//! assert!(module.functions.is_empty());
//! ```
//!
//! [`wgsl_lexer::F16`]: crate::wgsl_lexer::F16

pub use crate::wgsl_lexer::F16;

// ===========================================================================
// Handles
// ===========================================================================

/// Handle to a [`Type`] in [`Module::types`].
///
/// A handle is a typed `u32` arena index. Use [`TypeHandle::index`] to index
/// the arena or pass it to [`Module::get_type`]; [`TypeHandle::raw`] returns
/// the raw index for serialization or diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeHandle(pub u32);

impl TypeHandle {
    /// Build a handle from a raw arena index.
    pub fn new(index: u32) -> TypeHandle {
        TypeHandle(index)
    }

    /// The raw arena index.
    pub fn raw(self) -> u32 {
        self.0
    }

    /// The index as a `usize`, suitable for [`Arena::get`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Handle to a [`Constant`] in [`Module::constants`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConstantHandle(pub u32);

impl ConstantHandle {
    /// Build a handle from a raw arena index.
    pub fn new(index: u32) -> ConstantHandle {
        ConstantHandle(index)
    }

    /// The raw arena index.
    pub fn raw(self) -> u32 {
        self.0
    }

    /// The index as a `usize`, suitable for [`Arena::get`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Handle to an [`Override`] in [`Module::overrides`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OverrideHandle(pub u32);

impl OverrideHandle {
    /// Build a handle from a raw arena index.
    pub fn new(index: u32) -> OverrideHandle {
        OverrideHandle(index)
    }

    /// The raw arena index.
    pub fn raw(self) -> u32 {
        self.0
    }

    /// The index as a `usize`, suitable for [`Arena::get`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Handle to a [`GlobalVariable`] in [`Module::global_variables`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GlobalVariableHandle(pub u32);

impl GlobalVariableHandle {
    /// Build a handle from a raw arena index.
    pub fn new(index: u32) -> GlobalVariableHandle {
        GlobalVariableHandle(index)
    }

    /// The raw arena index.
    pub fn raw(self) -> u32 {
        self.0
    }

    /// The index as a `usize`, suitable for [`Arena::get`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Handle to an [`Expression`] in a [`Function::expressions`] or
/// [`Module::global_expressions`] arena.
///
/// The same handle type is used for both arenas; which arena a handle belongs
/// to is determined by where it is stored (see the module-level invariant
/// list).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpressionHandle(pub u32);

impl ExpressionHandle {
    /// Build a handle from a raw arena index.
    pub fn new(index: u32) -> ExpressionHandle {
        ExpressionHandle(index)
    }

    /// The raw arena index.
    pub fn raw(self) -> u32 {
        self.0
    }

    /// The index as a `usize`, suitable for [`Arena::get`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Handle to a [`LocalVariable`] in a [`Function::local_variables`] arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalVariableHandle(pub u32);

impl LocalVariableHandle {
    /// Build a handle from a raw arena index.
    pub fn new(index: u32) -> LocalVariableHandle {
        LocalVariableHandle(index)
    }

    /// The raw arena index.
    pub fn raw(self) -> u32 {
        self.0
    }

    /// The index as a `usize`, suitable for [`Arena::get`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Handle to a [`Function`] in [`Module::functions`].
///
/// Entry point functions are *not* in `Module::functions`: they are owned by
/// their [`EntryPoint`] and are not callable from other functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FunctionHandle(pub u32);

impl FunctionHandle {
    /// Build a handle from a raw arena index.
    pub fn new(index: u32) -> FunctionHandle {
        FunctionHandle(index)
    }

    /// The raw arena index.
    pub fn raw(self) -> u32 {
        self.0
    }

    /// The index as a `usize`, suitable for [`Arena::get`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Handle to an [`EntryPoint`] in [`Module::entry_points`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntryPointHandle(pub u32);

impl EntryPointHandle {
    /// Build a handle from a raw arena index.
    pub fn new(index: u32) -> EntryPointHandle {
        EntryPointHandle(index)
    }

    /// The raw arena index.
    pub fn raw(self) -> u32 {
        self.0
    }

    /// The index as a `usize`, suitable for `Module::entry_points` indexing.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

// ===========================================================================
// Arena
// ===========================================================================

/// A simple dense arena: a `Vec` addressed by `u32` indexes through the
/// handle newtypes.
///
/// Unlike naga's `Arena`, there is no handle type parameter, so [`append`]
/// returns the raw `u32` index and callers wrap it in the appropriate handle
/// (the `Module::add_*` and `Function::add_*` helpers do this). Entries are
/// never removed. [`Arena::get`] and [`Arena::get_mut`] return `None` for an
/// out-of-range index.
///
/// [`append`]: Arena::append
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Arena<T> {
    items: Vec<T>,
}

impl<T> Default for Arena<T> {
    fn default() -> Arena<T> {
        Arena { items: Vec::new() }
    }
}

impl<T> Arena<T> {
    /// An empty arena.
    pub fn new() -> Arena<T> {
        Arena { items: Vec::new() }
    }

    /// An arena holding `items`, in index order.
    pub fn from_vec(items: Vec<T>) -> Arena<T> {
        Arena { items }
    }

    /// Append an item and return its index.
    ///
    /// Handles are produced by wrapping this index in the right handle
    /// newtype; prefer the `add_*` helpers on [`Module`] and [`Function`].
    pub fn append(&mut self, item: T) -> u32 {
        let index = self.items.len() as u32;
        self.items.push(item);
        index
    }

    /// Number of items in the arena.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the arena is empty.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Borrow the item at `index`, or `None` when the index is out of range.
    pub fn get(&self, index: usize) -> Option<&T> {
        if index < self.items.len() {
            Some(&self.items[index])
        } else {
            None
        }
    }

    /// Mutably borrow the item at `index`, or `None` when out of range.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        if index < self.items.len() {
            Some(&mut self.items[index])
        } else {
            None
        }
    }

    /// Replace the item at `index`; returns `false` (and changes nothing) when
    /// the index is out of range.
    pub fn set(&mut self, index: usize, item: T) -> bool {
        if index < self.items.len() {
            self.items[index] = item;
            true
        } else {
            false
        }
    }

    /// Borrow all items as a slice, in arena-index order.
    pub fn as_slice(&self) -> &[T] {
        self.items.as_slice()
    }
}

// ===========================================================================
// Scalars and vector sizes
// ===========================================================================

/// Number of bytes of a scalar, as naga's `Bytes` alias.
pub type Bytes = u8;

/// The interpretation of a scalar's bits.
///
/// Mirrors naga 31's `ScalarKind`: the two abstract WGSL numeric kinds are
/// included so a front end can represent pre-concretization expressions. A
/// validated module should not contain abstract scalars.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarKind {
    /// Signed integer (`i16`, `i32`, `i64`).
    Sint,
    /// Unsigned integer (`u16`, `u32`, `u64`).
    Uint,
    /// Floating point (`f16`, `f32`, `f64`).
    Float,
    /// Boolean.
    Bool,
    /// WGSL abstract integer; front-end only, invalid in a validated module.
    AbstractInt,
    /// WGSL abstract float; front-end only, invalid in a validated module.
    AbstractFloat,
}

/// A scalar type: interpretation plus byte width.
///
/// Use the associated constants ([`Scalar::F32`], [`Scalar::U32`],
/// [`Scalar::BOOL`], ...) for the common types. `width` is in bytes, matching
/// naga's `Scalar`; naga 31 uses width 1 for `bool` and width 8 for the
/// abstract numeric types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Scalar {
    /// How the value's bits are interpreted.
    pub kind: ScalarKind,
    /// Size of the value in bytes.
    pub width: Bytes,
}

impl Scalar {
    /// The `bool` scalar (naga width 1).
    pub const BOOL: Scalar = Scalar { kind: ScalarKind::Bool, width: 1 };
    /// The `i16` scalar (extension type).
    pub const I16: Scalar = Scalar { kind: ScalarKind::Sint, width: 2 };
    /// The `u16` scalar (extension type).
    pub const U16: Scalar = Scalar { kind: ScalarKind::Uint, width: 2 };
    /// The `i32` scalar.
    pub const I32: Scalar = Scalar { kind: ScalarKind::Sint, width: 4 };
    /// The `u32` scalar.
    pub const U32: Scalar = Scalar { kind: ScalarKind::Uint, width: 4 };
    /// The `f32` scalar.
    pub const F32: Scalar = Scalar { kind: ScalarKind::Float, width: 4 };
    /// The `i64` scalar (extension type).
    pub const I64: Scalar = Scalar { kind: ScalarKind::Sint, width: 8 };
    /// The `u64` scalar (extension type).
    pub const U64: Scalar = Scalar { kind: ScalarKind::Uint, width: 8 };
    /// The `f16` scalar (extension type).
    pub const F16: Scalar = Scalar { kind: ScalarKind::Float, width: 2 };
    /// The `f64` scalar (extension type).
    pub const F64: Scalar = Scalar { kind: ScalarKind::Float, width: 8 };
    /// WGSL abstract integer (width 8, naga convention).
    pub const ABSTRACT_INT: Scalar = Scalar { kind: ScalarKind::AbstractInt, width: 8 };
    /// WGSL abstract float (width 8, naga convention).
    pub const ABSTRACT_FLOAT: Scalar = Scalar { kind: ScalarKind::AbstractFloat, width: 8 };

    /// Build a scalar from its kind and byte width.
    pub fn new(kind: ScalarKind, width: Bytes) -> Scalar {
        Scalar { kind, width }
    }

    /// Whether this is a floating-point scalar (including abstract float).
    pub fn is_float(self) -> bool {
        match self.kind {
            ScalarKind::Float | ScalarKind::AbstractFloat => true,
            _ => false,
        }
    }

    /// Whether this is an integer scalar (signed, unsigned or abstract int).
    pub fn is_integer(self) -> bool {
        match self.kind {
            ScalarKind::Sint | ScalarKind::Uint | ScalarKind::AbstractInt => true,
            _ => false,
        }
    }

    /// Whether this is a numeric scalar (integer or floating point, abstract
    /// or concrete). `bool` is not numeric.
    pub fn is_numeric(self) -> bool {
        self.is_integer() || self.is_float()
    }

    /// Whether this is the boolean scalar.
    pub fn is_bool(self) -> bool {
        match self.kind {
            ScalarKind::Bool => true,
            _ => false,
        }
    }

    /// Whether this is a signed integer scalar (including abstract int).
    pub fn is_signed(self) -> bool {
        match self.kind {
            ScalarKind::Sint | ScalarKind::AbstractInt => true,
            _ => false,
        }
    }

    /// Whether this is one of the two abstract numeric kinds.
    pub fn is_abstract(self) -> bool {
        match self.kind {
            ScalarKind::AbstractInt | ScalarKind::AbstractFloat => true,
            _ => false,
        }
    }

    /// The byte width of the scalar.
    pub fn byte_size(self) -> u32 {
        self.width as u32
    }
}

/// Number of components in a vector.
///
/// Mirrors naga's `VectorSize` (`Bi` = 2, `Tri` = 3, `Quad` = 4). Matrices use
/// it for both `columns` and `rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VectorSize {
    /// 2-component vector.
    Bi = 2,
    /// 3-component vector.
    Tri = 3,
    /// 4-component vector.
    Quad = 4,
}

impl VectorSize {
    /// The number of components (2, 3 or 4).
    pub fn count(self) -> u32 {
        self as u32
    }

    /// The component count as a `usize` (for indexing swizzle patterns).
    pub fn index(self) -> usize {
        self as usize
    }

    /// Convert a component count to a [`VectorSize`]; `None` for anything
    /// other than 2, 3 or 4.
    pub fn from_count(count: u32) -> Option<VectorSize> {
        match count {
            2 => Some(VectorSize::Bi),
            3 => Some(VectorSize::Tri),
            4 => Some(VectorSize::Quad),
            _ => None,
        }
    }
}

// ===========================================================================
// Address spaces, access and barrier flags
// ===========================================================================

/// Naga-style storage access bits for [`AddressSpace::Storage`].
///
/// The bits match naga 31: `LOAD` (may be read), `STORE` (may be written) and
/// `ATOMIC` (atomic operations allowed). WGSL access modes map as follows
/// (`wgsl_semantics::AccessMode` -> `StorageAccess`):
///
/// * `read` -> [`StorageAccess::LOAD`] (alias [`StorageAccess::READ`]);
/// * `write` -> [`StorageAccess::STORE`] (alias [`StorageAccess::WRITE`]);
/// * `read_write` -> [`StorageAccess::READ_WRITE`] (`LOAD | STORE`);
/// * an atomic access mode / atomic operations additionally set
///   [`StorageAccess::ATOMIC`] (see [`StorageAccess::READ_WRITE_ATOMIC`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StorageAccess(pub u32);

impl StorageAccess {
    /// No access.
    pub const NONE: StorageAccess = StorageAccess(0);
    /// Storage may be used as a source for load operations.
    pub const LOAD: StorageAccess = StorageAccess(0x1);
    /// Storage may be used as a target for store operations.
    pub const STORE: StorageAccess = StorageAccess(0x2);
    /// Storage may be used as a target for atomic operations.
    pub const ATOMIC: StorageAccess = StorageAccess(0x4);
    /// WGSL `read` access: alias for [`StorageAccess::LOAD`].
    pub const READ: StorageAccess = StorageAccess(0x1);
    /// WGSL `write` access: alias for [`StorageAccess::STORE`].
    pub const WRITE: StorageAccess = StorageAccess(0x2);
    /// WGSL `read_write` access: `LOAD | STORE`.
    pub const READ_WRITE: StorageAccess = StorageAccess(0x3);
    /// WGSL `read_write` access that also permits atomics.
    pub const READ_WRITE_ATOMIC: StorageAccess = StorageAccess(0x7);

    /// No bits set (same as [`StorageAccess::NONE`]).
    pub fn empty() -> StorageAccess {
        StorageAccess(0)
    }

    /// Whether every bit in `other` is set in `self`.
    pub fn contains(self, other: StorageAccess) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The union of two access sets.
    pub fn union(self, other: StorageAccess) -> StorageAccess {
        StorageAccess(self.0 | other.0)
    }

    /// Whether no bits are set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Memory decorations for a [`GlobalVariable`].
///
/// Mirrors naga 31's `MemoryDecorations`: meaningful for storage variables
/// (WGSL `@coherent` / `@volatile`). The default is no decoration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemoryDecorations(pub u8);

impl MemoryDecorations {
    /// No decoration.
    pub const NONE: MemoryDecorations = MemoryDecorations(0);
    /// Reads and writes are automatically visible to other invocations without
    /// explicit barriers (`@coherent`).
    pub const COHERENT: MemoryDecorations = MemoryDecorations(0x1);
    /// The variable may be modified externally to the shader (`@volatile`).
    pub const VOLATILE: MemoryDecorations = MemoryDecorations(0x2);

    /// Whether every bit in `other` is set in `self`.
    pub fn contains(self, other: MemoryDecorations) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The union of two decoration sets.
    pub fn union(self, other: MemoryDecorations) -> MemoryDecorations {
        MemoryDecorations(self.0 | other.0)
    }
}

/// Addressing space of a variable, pointer or memory view.
///
/// Mirrors naga 31's `AddressSpace` for the six spaces this crate's WGSL
/// subset supports. `Storage` carries its [`StorageAccess`] bits; `Uniform`,
/// `Handle` and read-only storage are read-only. Naga's `Immediate`,
/// `TaskPayload`, `RayPayload` and `IncomingRayPayload` spaces are omitted.
///
/// Note the spelling: naga writes `WorkGroup` (capital G), whereas
/// `wgsl_semantics::AddressSpace` writes `Workgroup`; this IR follows naga.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressSpace {
    /// Function-local storage.
    Function,
    /// Per-invocation private data, mutable.
    Private,
    /// Workgroup-shared data, mutable.
    WorkGroup,
    /// Uniform buffer data (read-only).
    Uniform,
    /// Storage buffer data, read/write/atomic as recorded by `access`.
    Storage {
        /// Which operations are permitted on the storage.
        access: StorageAccess,
    },
    /// Opaque handles (textures, samplers, binding arrays).
    Handle,
}

impl AddressSpace {
    /// The WGSL/address-space name: `"function"`, `"private"`, `"workgroup"`,
    /// `"uniform"`, `"storage"` or `"handle"`.
    pub fn wgsl_name(self) -> &'static str {
        match self {
            AddressSpace::Function => "function",
            AddressSpace::Private => "private",
            AddressSpace::WorkGroup => "workgroup",
            AddressSpace::Uniform => "uniform",
            AddressSpace::Storage { .. } => "storage",
            AddressSpace::Handle => "handle",
        }
    }

    /// Whether this is a storage space whose access bits include `STORE`.
    pub fn is_writable(self) -> bool {
        match self {
            AddressSpace::Function | AddressSpace::Private | AddressSpace::WorkGroup => true,
            AddressSpace::Storage { access } => access.contains(StorageAccess::STORE),
            AddressSpace::Uniform | AddressSpace::Handle => false,
        }
    }

    /// Whether variables in this space are host-shareable buffer resources
    /// (`Uniform` or `Storage`).
    pub fn is_host_shareable(self) -> bool {
        match self {
            AddressSpace::Uniform | AddressSpace::Storage { .. } => true,
            _ => false,
        }
    }
}

/// Memory barrier flags for [`Statement::ControlBarrier`] and
/// [`Statement::MemoryBarrier`].
///
/// Mirrors naga 31's `Barrier` bitset. WGSL builtin mapping:
/// `workgroupBarrier()` -> `WORK_GROUP`, `storageBarrier()` -> `STORAGE`,
/// `textureBarrier()` -> `TEXTURE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Barrier(pub u32);

impl Barrier {
    /// No barrier flags.
    pub const NONE: Barrier = Barrier(0);
    /// Barrier affects all storage-space accesses.
    pub const STORAGE: Barrier = Barrier(1 << 0);
    /// Barrier affects all workgroup-space accesses.
    pub const WORK_GROUP: Barrier = Barrier(1 << 1);
    /// Barrier synchronizes invocations within a subgroup.
    pub const SUB_GROUP: Barrier = Barrier(1 << 2);
    /// Barrier synchronizes texture memory accesses in a workgroup.
    pub const TEXTURE: Barrier = Barrier(1 << 3);

    /// No bits set (same as [`Barrier::NONE`]).
    pub fn empty() -> Barrier {
        Barrier(0)
    }

    /// Whether every bit in `other` is set in `self`.
    pub fn contains(self, other: Barrier) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The union of two barrier flag sets.
    pub fn union(self, other: Barrier) -> Barrier {
        Barrier(self.0 | other.0)
    }

    /// Whether no bits are set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

// ===========================================================================
// Built-ins, interpolation and shader stages
// ===========================================================================

/// Built-in shader inputs and outputs.
///
/// Mirrors the WGSL-core subset of naga 31's `BuiltIn` (same names; `Position`
/// carries the `@invariant` flag; `WorkGroupId` uses naga's capitalisation).
/// The `linear_indexing` builtins `GlobalInvocationIndex` and `WorkgroupIndex`
/// are port additions for the WGSL `linear_indexing` extension (naga 31 has no
/// variants for them); `PrimitiveIndex`, `ClipDistances`, `CullDistance` and
/// the subgroup builtins are the extension entries naga does name.
/// Mesh/task/ray-tracing builtins (`ViewIndex`, `BaseInstance`, `BaseVertex`,
/// `PointSize`, `DrawIndex`, `Barycentric`, `WorkGroupSize`, `MeshTaskSize`,
/// `CullPrimitive`, `PointIndex`, `LineIndices`, `TriangleIndices`,
/// `VertexCount`, `Vertices`, `PrimitiveCount`, `Primitives`) and all ray
/// builtins are omitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltIn {
    /// `primitive_index`: fragment input, `u32` (extension).
    PrimitiveIndex,
    /// `position`: vertex output / fragment input, `vec4<f32>`; carries
    /// whether `@invariant` was applied.
    Position {
        /// Whether the `@invariant` attribute was applied.
        invariant: bool,
    },
    /// `vertex_index`: vertex input, `u32`.
    VertexIndex,
    /// `instance_index`: vertex input, `u32`.
    InstanceIndex,
    /// `front_facing`: fragment input, `bool`.
    FrontFacing,
    /// `frag_depth`: fragment output, `f32`.
    FragDepth,
    /// `point_coord`: fragment input, `vec2<f32>`.
    PointCoord,
    /// `sample_index`: fragment input, `u32`.
    SampleIndex,
    /// `sample_mask`: fragment input/output, `u32`.
    SampleMask,
    /// `clip_distances`: vertex output, `array<f32, N>` (extension).
    ClipDistances,
    /// `cull_distance`: vertex output, `array<f32, N>` (extension).
    CullDistance,
    /// `global_invocation_id`: compute input, `vec3<u32>`.
    GlobalInvocationId,
    /// `local_invocation_id`: compute input, `vec3<u32>`.
    LocalInvocationId,
    /// `local_invocation_index`: compute input, `u32`.
    LocalInvocationIndex,
    /// `workgroup_id`: compute input, `vec3<u32>`.
    WorkGroupId,
    /// `num_workgroups`: compute input, `vec3<u32>`.
    NumWorkGroups,
    /// `global_invocation_index`: compute input, `u32` (requires the
    /// `linear_indexing` extension).
    GlobalInvocationIndex,
    /// `workgroup_index`: compute input, `u32` (requires the
    /// `linear_indexing` extension).
    WorkgroupIndex,
    /// `subgroup_size`: compute/fragment input, `u32` (extension).
    SubgroupSize,
    /// `subgroup_invocation_id`: compute/fragment input, `u32` (extension).
    SubgroupInvocationId,
    /// `subgroup_id`: compute input, `u32` (extension).
    SubgroupId,
    /// `num_subgroups`: compute input, `u32` (extension).
    NumSubgroups,
}

impl BuiltIn {
    /// The WGSL builtin spelling, e.g. `"position"` or `"global_invocation_id"`.
    pub fn wgsl_name(self) -> &'static str {
        match self {
            BuiltIn::PrimitiveIndex => "primitive_index",
            BuiltIn::Position { .. } => "position",
            BuiltIn::VertexIndex => "vertex_index",
            BuiltIn::InstanceIndex => "instance_index",
            BuiltIn::FrontFacing => "front_facing",
            BuiltIn::FragDepth => "frag_depth",
            BuiltIn::PointCoord => "point_coord",
            BuiltIn::SampleIndex => "sample_index",
            BuiltIn::SampleMask => "sample_mask",
            BuiltIn::ClipDistances => "clip_distances",
            BuiltIn::CullDistance => "cull_distance",
            BuiltIn::GlobalInvocationId => "global_invocation_id",
            BuiltIn::LocalInvocationId => "local_invocation_id",
            BuiltIn::LocalInvocationIndex => "local_invocation_index",
            BuiltIn::WorkGroupId => "workgroup_id",
            BuiltIn::NumWorkGroups => "num_workgroups",
            BuiltIn::GlobalInvocationIndex => "global_invocation_index",
            BuiltIn::WorkgroupIndex => "workgroup_index",
            BuiltIn::SubgroupSize => "subgroup_size",
            BuiltIn::SubgroupInvocationId => "subgroup_invocation_id",
            BuiltIn::SubgroupId => "subgroup_id",
            BuiltIn::NumSubgroups => "num_subgroups",
        }
    }
}

/// The interpolation qualifier of a [`Binding::Location`] or struct member.
///
/// Mirrors naga 31: `Perspective` ("smooth" in GLSL), `Linear`
/// ("no_perspective"), `Flat`, and `PerVertex` (fragment input array of
/// per-vertex values, used with barycentrics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Interpolation {
    /// Perspective-correct interpolation (`perspective`).
    Perspective,
    /// Linear, non-perspective-correct interpolation (`linear`).
    Linear,
    /// No interpolation (`flat`).
    Flat,
    /// An array of per-vertex values (barycentric extension).
    PerVertex,
}

impl Interpolation {
    /// The WGSL attribute spelling: `"perspective"`, `"linear"`, `"flat"` or
    /// `"per_vertex"`.
    pub fn wgsl_name(self) -> &'static str {
        match self {
            Interpolation::Perspective => "perspective",
            Interpolation::Linear => "linear",
            Interpolation::Flat => "flat",
            Interpolation::PerVertex => "per_vertex",
        }
    }
}

/// The sampling qualifier of a [`Binding::Location`] or struct member.
///
/// Mirrors naga 31's `Sampling`: `Center` (default), `Centroid`, `Sample`,
/// `First` and `Either`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sampling {
    /// Interpolate at the pixel center.
    Center,
    /// Interpolate at a covered sample location, one value for all samples.
    Centroid,
    /// Interpolate at each sample location.
    Sample,
    /// Use the first vertex's value.
    First,
    /// Use the first or last vertex's value (implementation-dependent).
    Either,
}

impl Sampling {
    /// The WGSL attribute spelling: `"center"`, `"centroid"`, `"sample"`,
    /// `"first"` or `"either"`.
    pub fn wgsl_name(self) -> &'static str {
        match self {
            Sampling::Center => "center",
            Sampling::Centroid => "centroid",
            Sampling::Sample => "sample",
            Sampling::First => "first",
            Sampling::Either => "either",
        }
    }
}

/// The shader stage of an [`EntryPoint`].
///
/// Port-local three-stage enum matching [`crate::wgsl_parser::ShaderStage`]
/// and [`crate::wgsl_interface`]; naga's mesh/task/ray-tracing stages are not
/// modelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShaderStage {
    /// Vertex shader (`@vertex`).
    Vertex,
    /// Fragment shader (`@fragment`).
    Fragment,
    /// Compute shader (`@compute`).
    Compute,
}

impl ShaderStage {
    /// The attribute spelling: `"vertex"`, `"fragment"` or `"compute"`.
    pub fn as_str(self) -> &'static str {
        match self {
            ShaderStage::Vertex => "vertex",
            ShaderStage::Fragment => "fragment",
            ShaderStage::Compute => "compute",
        }
    }
}

// ===========================================================================
// Images, samplers, binding arrays and storage formats
// ===========================================================================

/// The number of dimensions of an image type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImageDimension {
    /// 1D image (`texture_1d`).
    D1,
    /// 2D image (`texture_2d`).
    D2,
    /// 3D image (`texture_3d`).
    D3,
    /// Cube map (`texture_cube`).
    Cube,
}

/// The storage format of a storage image.
///
/// Mirrors naga 31's `StorageFormat` (all 41 WGSL storage texel formats).
/// [`StorageFormat::wgsl_name`] and [`StorageFormat::from_wgsl_name`] convert
/// to and from the WGSL source spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StorageFormat {
    // 8-bit formats
    /// `r8unorm`
    R8Unorm,
    /// `r8snorm`
    R8Snorm,
    /// `r8uint`
    R8Uint,
    /// `r8sint`
    R8Sint,

    // 16-bit formats
    /// `r16uint`
    R16Uint,
    /// `r16sint`
    R16Sint,
    /// `r16float`
    R16Float,
    /// `rg8unorm`
    Rg8Unorm,
    /// `rg8snorm`
    Rg8Snorm,
    /// `rg8uint`
    Rg8Uint,
    /// `rg8sint`
    Rg8Sint,

    // 32-bit formats
    /// `r32uint`
    R32Uint,
    /// `r32sint`
    R32Sint,
    /// `r32float`
    R32Float,
    /// `rg16uint`
    Rg16Uint,
    /// `rg16sint`
    Rg16Sint,
    /// `rg16float`
    Rg16Float,
    /// `rgba8unorm`
    Rgba8Unorm,
    /// `rgba8snorm`
    Rgba8Snorm,
    /// `rgba8uint`
    Rgba8Uint,
    /// `rgba8sint`
    Rgba8Sint,
    /// `bgra8unorm`
    Bgra8Unorm,

    // Packed 32-bit formats
    /// `rgb10a2uint`
    Rgb10a2Uint,
    /// `rgb10a2unorm`
    Rgb10a2Unorm,
    /// `rg11b10ufloat`
    Rg11b10Ufloat,

    // 64-bit formats
    /// `r64uint`
    R64Uint,
    /// `rg32uint`
    Rg32Uint,
    /// `rg32sint`
    Rg32Sint,
    /// `rg32float`
    Rg32Float,
    /// `rgba16uint`
    Rgba16Uint,
    /// `rgba16sint`
    Rgba16Sint,
    /// `rgba16float`
    Rgba16Float,

    // 128-bit formats
    /// `rgba32uint`
    Rgba32Uint,
    /// `rgba32sint`
    Rgba32Sint,
    /// `rgba32float`
    Rgba32Float,

    // Normalized 16-bit per channel formats
    /// `r16unorm`
    R16Unorm,
    /// `r16snorm`
    R16Snorm,
    /// `rg16unorm`
    Rg16Unorm,
    /// `rg16snorm`
    Rg16Snorm,
    /// `rgba16unorm`
    Rgba16Unorm,
    /// `rgba16snorm`
    Rgba16Snorm,
}

impl StorageFormat {
    /// The WGSL spelling of the storage format, e.g. `"rgba8unorm"`.
    pub fn wgsl_name(self) -> &'static str {
        match self {
            StorageFormat::R8Unorm => "r8unorm",
            StorageFormat::R8Snorm => "r8snorm",
            StorageFormat::R8Uint => "r8uint",
            StorageFormat::R8Sint => "r8sint",
            StorageFormat::R16Uint => "r16uint",
            StorageFormat::R16Sint => "r16sint",
            StorageFormat::R16Float => "r16float",
            StorageFormat::Rg8Unorm => "rg8unorm",
            StorageFormat::Rg8Snorm => "rg8snorm",
            StorageFormat::Rg8Uint => "rg8uint",
            StorageFormat::Rg8Sint => "rg8sint",
            StorageFormat::R32Uint => "r32uint",
            StorageFormat::R32Sint => "r32sint",
            StorageFormat::R32Float => "r32float",
            StorageFormat::Rg16Uint => "rg16uint",
            StorageFormat::Rg16Sint => "rg16sint",
            StorageFormat::Rg16Float => "rg16float",
            StorageFormat::Rgba8Unorm => "rgba8unorm",
            StorageFormat::Rgba8Snorm => "rgba8snorm",
            StorageFormat::Rgba8Uint => "rgba8uint",
            StorageFormat::Rgba8Sint => "rgba8sint",
            StorageFormat::Bgra8Unorm => "bgra8unorm",
            StorageFormat::Rgb10a2Uint => "rgb10a2uint",
            StorageFormat::Rgb10a2Unorm => "rgb10a2unorm",
            StorageFormat::Rg11b10Ufloat => "rg11b10ufloat",
            StorageFormat::R64Uint => "r64uint",
            StorageFormat::Rg32Uint => "rg32uint",
            StorageFormat::Rg32Sint => "rg32sint",
            StorageFormat::Rg32Float => "rg32float",
            StorageFormat::Rgba16Uint => "rgba16uint",
            StorageFormat::Rgba16Sint => "rgba16sint",
            StorageFormat::Rgba16Float => "rgba16float",
            StorageFormat::Rgba32Uint => "rgba32uint",
            StorageFormat::Rgba32Sint => "rgba32sint",
            StorageFormat::Rgba32Float => "rgba32float",
            StorageFormat::R16Unorm => "r16unorm",
            StorageFormat::R16Snorm => "r16snorm",
            StorageFormat::Rg16Unorm => "rg16unorm",
            StorageFormat::Rg16Snorm => "rg16snorm",
            StorageFormat::Rgba16Unorm => "rgba16unorm",
            StorageFormat::Rgba16Snorm => "rgba16snorm",
        }
    }

    /// Convert a WGSL storage-format spelling to a [`StorageFormat`].
    ///
    /// The comparison is exact (lowercase). `None` is returned for unknown
    /// names and for formats that are not valid storage-texture formats.
    pub fn from_wgsl_name(name: &str) -> Option<StorageFormat> {
        match name {
            "r8unorm" => Some(StorageFormat::R8Unorm),
            "r8snorm" => Some(StorageFormat::R8Snorm),
            "r8uint" => Some(StorageFormat::R8Uint),
            "r8sint" => Some(StorageFormat::R8Sint),
            "r16uint" => Some(StorageFormat::R16Uint),
            "r16sint" => Some(StorageFormat::R16Sint),
            "r16float" => Some(StorageFormat::R16Float),
            "rg8unorm" => Some(StorageFormat::Rg8Unorm),
            "rg8snorm" => Some(StorageFormat::Rg8Snorm),
            "rg8uint" => Some(StorageFormat::Rg8Uint),
            "rg8sint" => Some(StorageFormat::Rg8Sint),
            "r32uint" => Some(StorageFormat::R32Uint),
            "r32sint" => Some(StorageFormat::R32Sint),
            "r32float" => Some(StorageFormat::R32Float),
            "rg16uint" => Some(StorageFormat::Rg16Uint),
            "rg16sint" => Some(StorageFormat::Rg16Sint),
            "rg16float" => Some(StorageFormat::Rg16Float),
            "rgba8unorm" => Some(StorageFormat::Rgba8Unorm),
            "rgba8snorm" => Some(StorageFormat::Rgba8Snorm),
            "rgba8uint" => Some(StorageFormat::Rgba8Uint),
            "rgba8sint" => Some(StorageFormat::Rgba8Sint),
            "bgra8unorm" => Some(StorageFormat::Bgra8Unorm),
            "rgb10a2uint" => Some(StorageFormat::Rgb10a2Uint),
            "rgb10a2unorm" => Some(StorageFormat::Rgb10a2Unorm),
            "rg11b10ufloat" => Some(StorageFormat::Rg11b10Ufloat),
            "r64uint" => Some(StorageFormat::R64Uint),
            "rg32uint" => Some(StorageFormat::Rg32Uint),
            "rg32sint" => Some(StorageFormat::Rg32Sint),
            "rg32float" => Some(StorageFormat::Rg32Float),
            "rgba16uint" => Some(StorageFormat::Rgba16Uint),
            "rgba16sint" => Some(StorageFormat::Rgba16Sint),
            "rgba16float" => Some(StorageFormat::Rgba16Float),
            "rgba32uint" => Some(StorageFormat::Rgba32Uint),
            "rgba32sint" => Some(StorageFormat::Rgba32Sint),
            "rgba32float" => Some(StorageFormat::Rgba32Float),
            "r16unorm" => Some(StorageFormat::R16Unorm),
            "r16snorm" => Some(StorageFormat::R16Snorm),
            "rg16unorm" => Some(StorageFormat::Rg16Unorm),
            "rg16snorm" => Some(StorageFormat::Rg16Snorm),
            "rgba16unorm" => Some(StorageFormat::Rgba16Unorm),
            "rgba16snorm" => Some(StorageFormat::Rgba16Snorm),
            _ => None,
        }
    }
}

/// Sub-class of an image type, with its texel kind / storage format / access.
///
/// Mirrors naga 31's `ImageClass`. `Sampled` and `Depth` carry the
/// multisampled flag; `Storage` carries the storage format and access bits;
/// `External` is the WGSL `texture_external` type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageClass {
    /// Regular sampled image.
    Sampled {
        /// Kind of the sampled texel values (`Float`, `Sint` or `Uint`).
        kind: ScalarKind,
        /// Whether the image is multisampled.
        multi: bool,
    },
    /// Depth comparison image.
    Depth {
        /// Whether the image is multisampled.
        multi: bool,
    },
    /// External texture (`texture_external`).
    External,
    /// Storage image.
    Storage {
        /// Texel storage format.
        format: StorageFormat,
        /// Permitted storage operations (`LOAD`, `STORE`, `ATOMIC` bits).
        access: StorageAccess,
    },
}

// ===========================================================================
// Array sizes, struct members, types
// ===========================================================================

/// The size of an array type.
///
/// Mirrors naga 31's `ArraySize`: a constant element count, a pending
/// override-expression count (e.g. `array<f32, N>` where `N` is an
/// [`Override`]), or a runtime-sized array. Unlike naga, the constant count is
/// a plain `u32`; a valid module has `Constant(n)` with `n > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArraySize {
    /// A fixed element count (`n > 0` in a valid module).
    Constant(u32),
    /// The count is an override expression; the handle refers to
    /// [`Module::overrides`].
    Pending(OverrideHandle),
    /// A runtime-sized array (`array<T>` in the storage address space).
    Dynamic,
}

impl ArraySize {
    /// Whether the array is runtime-sized.
    pub fn is_dynamic(self) -> bool {
        match self {
            ArraySize::Dynamic => true,
            _ => false,
        }
    }

    /// The constant element count, when the size is a constant.
    pub fn constant_size(self) -> Option<u32> {
        match self {
            ArraySize::Constant(n) => Some(n),
            _ => None,
        }
    }
}

/// One member of a [`TypeInner::Struct`].
///
/// Mirrors naga's `StructMember` (`name`, `ty`, `binding`, `offset`) and adds
/// the computed `align` and `size` in bytes (naga re-derives these from the
/// type; this crate's semantic layer already computes them and the validator
/// wants them for layout checks).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructMember {
    /// Member name, if any (naga allows anonymous members).
    pub name: Option<String>,
    /// Type of the member.
    pub ty: TypeHandle,
    /// For I/O structs, the member's `@location` / `@builtin` binding.
    pub binding: Option<Binding>,
    /// Byte offset from the beginning of the struct.
    pub offset: u32,
    /// Effective member alignment in bytes (`@align(n)` or the type's natural
    /// alignment).
    pub align: u32,
    /// Effective member size in bytes (`@size(n)` or the type's size).
    pub size: u32,
}

/// A data type declared in a module.
///
/// Mirrors naga's `ir::Type`: an optional name plus a [`TypeInner`]. Named
/// structs are the important case: name identity distinguishes two structs
/// that happen to have the same members. Scalar/vector/matrix/array types are
/// usually unnamed and shared by handle.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Type {
    /// The name of the type, if any.
    pub name: Option<String>,
    /// The structure that depends on the kind of type.
    pub inner: TypeInner,
}

impl Type {
    /// An unnamed type with the given inner structure.
    pub fn new(inner: TypeInner) -> Type {
        Type { name: None, inner }
    }

    /// A named type with the given inner structure.
    pub fn named(name: &str, inner: TypeInner) -> Type {
        Type { name: Some(copy_text(name)), inner }
    }

    /// Whether this is an opaque handle type (image, sampler, binding array or
    /// acceleration structure).
    pub fn is_handle(&self) -> bool {
        self.inner.is_handle()
    }
}

/// The kind-specific payload of a [`Type`].
///
/// Mirrors naga 31's `TypeInner` minus `ValuePointer`, `CooperativeMatrix` and
/// `HitObject`. Pointers carry their [`AddressSpace`] (including storage
/// access bits); arrays carry an explicit element stride and an [`ArraySize`];
/// structs carry explicit member layout; images/samplers/binding arrays carry
/// the information needed to validate bindings and sampling.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TypeInner {
    /// A scalar type.
    Scalar(Scalar),
    /// A vector of numeric components.
    Vector {
        /// Number of components.
        size: VectorSize,
        /// Component scalar type.
        scalar: Scalar,
    },
    /// A column-major matrix of numeric components.
    Matrix {
        /// Number of columns.
        columns: VectorSize,
        /// Number of rows.
        rows: VectorSize,
        /// Component scalar type.
        scalar: Scalar,
    },
    /// An atomic scalar.
    Atomic(Scalar),
    /// A pointer to another type in an address space.
    ///
    /// The base type may be an unsized array or a struct ending in an unsized
    /// array (for `AccessIndex` expressions into a runtime-sized array).
    Pointer {
        /// Pointee type.
        base: TypeHandle,
        /// Address space of the pointed-to storage.
        space: AddressSpace,
    },
    /// A homogeneous list of elements.
    Array {
        /// Element type.
        base: TypeHandle,
        /// Element count (constant, override-expression or dynamic).
        size: ArraySize,
        /// Byte stride between consecutive elements.
        stride: u32,
    },
    /// A user-defined structure.
    Struct {
        /// Members in declaration order; at least one in a valid module.
        members: Vec<StructMember>,
        /// Total byte size of the struct (naga's `span` field).
        size: u32,
    },
    /// A possibly multidimensional, arrayed and multisampled image.
    Image {
        /// Number of dimensions.
        dim: ImageDimension,
        /// Whether the image is an array of textures (`texture_2d_array`, ...).
        arrayed: bool,
        /// Sampled / depth / external / storage class.
        class: ImageClass,
    },
    /// A sampler; `comparison` selects `sampler_comparison`.
    Sampler {
        /// Whether this is a comparison sampler (`sampler_comparison`).
        comparison: bool,
    },
    /// An opaque handle to an acceleration structure.
    AccelerationStructure {
        /// Whether vertex-return ray tracing is requested.
        vertex_return: bool,
    },
    /// A locally used ray-query object.
    ///
    /// Only the type is modelled: ray-query expressions and statements are
    /// omitted (see the module-level list of naga differences).
    RayQuery {
        /// Whether vertex-return ray tracing is requested.
        vertex_return: bool,
    },
    /// An array of bindings (`binding_array<T, N>`).
    ///
    /// Each element comes from a separate bound resource; only global
    /// variables may have a binding-array type.
    BindingArray {
        /// Element type (image, sampler or host-shareable type).
        base: TypeHandle,
        /// Number of elements.
        size: ArraySize,
    },
}

impl TypeInner {
    /// Whether this is an opaque handle type (image, sampler, binding array or
    /// acceleration structure).
    pub fn is_handle(&self) -> bool {
        match self {
            TypeInner::Image { .. }
            | TypeInner::Sampler { .. }
            | TypeInner::BindingArray { .. }
            | TypeInner::AccelerationStructure { .. } => true,
            _ => false,
        }
    }

    /// Whether this is a runtime-sized array.
    pub fn is_dynamic_array(&self) -> bool {
        match self {
            TypeInner::Array { size, .. } => size.is_dynamic(),
            _ => false,
        }
    }
}

/// A literal scalar value.
///
/// Mirrors naga 31's `Literal`. `F16` carries the crate's binary16 wrapper
/// (stable Rust at the crate MSRV has no `f16` primitive); `I16`/`U16` and the
/// abstract numeric kinds are included for naga fidelity but WGSL-core
/// lowering will normally produce only concrete `i32`/`u32`/`f32`/`f64`/
/// `bool` values. Abstract literals are allowed only before concretization and
/// are invalid in a validated module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Literal {
    /// 64-bit float; must be finite in a valid module.
    F64(f64),
    /// 32-bit float; must be finite in a valid module.
    F32(f32),
    /// 16-bit float stored as its IEEE-754 binary16 encoding.
    F16(F16),
    /// 16-bit unsigned integer.
    U16(u16),
    /// 16-bit signed integer.
    I16(i16),
    /// 32-bit unsigned integer.
    U32(u32),
    /// 32-bit signed integer.
    I32(i32),
    /// 64-bit unsigned integer.
    U64(u64),
    /// 64-bit signed integer.
    I64(i64),
    /// Boolean.
    Bool(bool),
    /// Abstract integer (front end only, before concretization).
    AbstractInt(i64),
    /// Abstract float (front end only, before concretization).
    AbstractFloat(f64),
}

impl Literal {
    /// The concrete or abstract scalar type of this literal.
    pub fn scalar(&self) -> Scalar {
        match self {
            Literal::F64(_) => Scalar::F64,
            Literal::F32(_) => Scalar::F32,
            Literal::F16(_) => Scalar::F16,
            Literal::U16(_) => Scalar::U16,
            Literal::I16(_) => Scalar::I16,
            Literal::U32(_) => Scalar::U32,
            Literal::I32(_) => Scalar::I32,
            Literal::U64(_) => Scalar::U64,
            Literal::I64(_) => Scalar::I64,
            Literal::Bool(_) => Scalar::BOOL,
            Literal::AbstractInt(_) => Scalar::ABSTRACT_INT,
            Literal::AbstractFloat(_) => Scalar::ABSTRACT_FLOAT,
        }
    }

    /// Whether this is one of the two abstract literal kinds.
    pub fn is_abstract(&self) -> bool {
        match self {
            Literal::AbstractInt(_) | Literal::AbstractFloat(_) => true,
            _ => false,
        }
    }
}

// ===========================================================================
// Bindings and resource bindings
// ===========================================================================

/// Describes how an entry point input/output (or struct member) is bound.
///
/// Mirrors naga 31's `Binding`: either a built-in or an indexed `@location`.
/// The `Location` variant keeps `interpolation`, `sampling` and `blend_src`
/// (naga's mesh-pipeline-only `per_primitive` flag is omitted).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Binding {
    /// A built-in shader variable (`@builtin(...)`).
    BuiltIn(BuiltIn),
    /// An indexed location (`@location(n)`), optionally with interpolation
    /// and/or dual-source blending.
    Location {
        /// `@location(n)` index.
        location: u32,
        /// Interpolation qualifier (`@interpolate(...)`).
        interpolation: Option<Interpolation>,
        /// Sampling qualifier.
        sampling: Option<Sampling>,
        /// `@blend_src(0 | 1)` index for dual-source blending.
        blend_src: Option<u32>,
    },
}

impl Binding {
    /// A `@location(location)` binding with no interpolation or blend index.
    pub fn location(location: u32) -> Binding {
        Binding::Location {
            location,
            interpolation: None,
            sampling: None,
            blend_src: None,
        }
    }

    /// A `@builtin(builtin)` binding.
    pub fn built_in(builtin: BuiltIn) -> Binding {
        Binding::BuiltIn(builtin)
    }
}

/// The `@group(g) @binding(b)` pair of a resource variable.
///
/// Mirrors naga's `ResourceBinding`. Only global variables in the `Uniform`,
/// `Storage` or `Handle` address spaces normally carry one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceBinding {
    /// Bind group index (`@group`).
    pub group: u32,
    /// Binding index within the group (`@binding`).
    pub binding: u32,
}

impl ResourceBinding {
    /// Build a `(group, binding)` pair.
    pub fn new(group: u32, binding: u32) -> ResourceBinding {
        ResourceBinding { group, binding }
    }
}

// ===========================================================================
// Constants, overrides, globals and locals
// ===========================================================================

/// A module-level constant (`const NAME: T = ...;`).
///
/// Mirrors naga 31's `Constant`: the initializer is an [`Expression`] in
/// [`Module::global_expressions`], not a raw literal, so composite constants
/// (vectors, arrays, structs) are representable.
#[derive(Clone, Debug, PartialEq)]
pub struct Constant {
    /// Constant name, if any.
    pub name: Option<String>,
    /// Type of the constant.
    pub ty: TypeHandle,
    /// Initializer expression in [`Module::global_expressions`].
    pub init: ExpressionHandle,
}

impl Constant {
    /// Build a constant.
    pub fn new(name: Option<&str>, ty: TypeHandle, init: ExpressionHandle) -> Constant {
        Constant { name: copy_optional_name(name), ty, init }
    }
}

/// A pipeline-overridable constant (`override NAME: T = ...;`).
///
/// Mirrors naga 31's `Override`: optional name, optional `@id` (the pipeline
/// constant id), type and optional default-value expression in
/// [`Module::global_expressions`]. An override without an initializer must
/// receive a value from the pipeline (or be given its default by the const
/// evaluator).
#[derive(Clone, Debug, PartialEq)]
pub struct Override {
    /// Override name, if any.
    pub name: Option<String>,
    /// Pipeline constant id (`@id(n)`), if any.
    pub id: Option<u16>,
    /// Type of the override.
    pub ty: TypeHandle,
    /// Default value expression in [`Module::global_expressions`].
    pub init: Option<ExpressionHandle>,
}

impl Override {
    /// Build an override with no `@id`.
    pub fn new(name: Option<&str>, ty: TypeHandle, init: Option<ExpressionHandle>) -> Override {
        Override { name: copy_optional_name(name), id: None, ty, init }
    }

    /// Set the pipeline constant id (`@id(n)`).
    pub fn with_id(mut self, id: u16) -> Override {
        self.id = Some(id);
        self
    }
}

/// A variable defined at module level.
///
/// Mirrors naga 31's `GlobalVariable` (`name`, `space`, `binding`, `ty`,
/// `init`, `memory_decorations`). `init` refers to
/// [`Module::global_expressions`].
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalVariable {
    /// Variable name, if any.
    pub name: Option<String>,
    /// Address space (`Function` is not valid for a global variable; a valid
    /// module uses `Private`, `WorkGroup`, `Uniform`, `Storage` or `Handle`).
    pub space: AddressSpace,
    /// Resource binding (`@group` / `@binding`), for resource variables.
    pub binding: Option<ResourceBinding>,
    /// Type of the variable.
    pub ty: TypeHandle,
    /// Initializer expression in [`Module::global_expressions`].
    pub init: Option<ExpressionHandle>,
    /// Memory decorations (`@coherent` / `@volatile`).
    pub memory_decorations: MemoryDecorations,
}

impl GlobalVariable {
    /// Build a global variable with no binding, initializer or decorations.
    pub fn new(name: Option<&str>, space: AddressSpace, ty: TypeHandle) -> GlobalVariable {
        GlobalVariable {
            name: copy_optional_name(name),
            space,
            binding: None,
            ty,
            init: None,
            memory_decorations: MemoryDecorations::NONE,
        }
    }

    /// Attach an `@group(group) @binding(binding)` resource binding.
    pub fn with_binding(mut self, group: u32, binding: u32) -> GlobalVariable {
        self.binding = Some(ResourceBinding::new(group, binding));
        self
    }

    /// Attach an initializer expression from [`Module::global_expressions`].
    pub fn with_init(mut self, init: ExpressionHandle) -> GlobalVariable {
        self.init = Some(init);
        self
    }

    /// Attach memory decorations.
    pub fn with_memory_decorations(mut self, decorations: MemoryDecorations) -> GlobalVariable {
        self.memory_decorations = decorations;
        self
    }
}

/// A variable defined at function level.
///
/// Mirrors naga's `LocalVariable`: an optional `init` expression in the
/// enclosing function's expression arena (a constant expression in a valid
/// module).
#[derive(Clone, Debug, PartialEq)]
pub struct LocalVariable {
    /// Variable name, if any.
    pub name: Option<String>,
    /// Type of the variable.
    pub ty: TypeHandle,
    /// Initializer expression in the enclosing [`Function::expressions`].
    pub init: Option<ExpressionHandle>,
}

impl LocalVariable {
    /// Build a local variable with no initializer.
    pub fn new(name: Option<&str>, ty: TypeHandle) -> LocalVariable {
        LocalVariable { name: copy_optional_name(name), ty, init: None }
    }

    /// Attach an initializer expression.
    pub fn with_init(mut self, init: ExpressionHandle) -> LocalVariable {
        self.init = Some(init);
        self
    }
}

// ===========================================================================
// Functions and entry points
// ===========================================================================

/// A function parameter.
///
/// Mirrors naga's `FunctionArgument`. For entry points, the parameter either
/// has a `binding` or is a struct whose members each have one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FunctionArgument {
    /// Argument name, if any.
    pub name: Option<String>,
    /// Argument type.
    pub ty: TypeHandle,
    /// Entry point IO binding, if any.
    pub binding: Option<Binding>,
}

impl FunctionArgument {
    /// Build an unbound argument.
    pub fn new(name: Option<&str>, ty: TypeHandle) -> FunctionArgument {
        FunctionArgument { name: copy_optional_name(name), ty, binding: None }
    }

    /// Attach an IO binding.
    pub fn with_binding(mut self, binding: Binding) -> FunctionArgument {
        self.binding = Some(binding);
        self
    }
}

/// A function result.
///
/// Mirrors naga's `FunctionResult`: result type plus an optional entry point
/// IO binding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FunctionResult {
    /// Result type.
    pub ty: TypeHandle,
    /// Entry point IO binding, if any.
    pub binding: Option<Binding>,
}

impl FunctionResult {
    /// Build an unbound result.
    pub fn new(ty: TypeHandle) -> FunctionResult {
        FunctionResult { ty, binding: None }
    }

    /// Attach an IO binding.
    pub fn with_binding(mut self, binding: Binding) -> FunctionResult {
        self.binding = Some(binding);
        self
    }
}

/// One named expression of a function (`let name = expr;` in WGSL).
///
/// Mirrors the entries of naga's `Function::named_expressions` map; this model
/// keeps them in insertion order in a `Vec`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NamedExpression {
    /// The expression being named.
    pub handle: ExpressionHandle,
    /// The name given to the expression.
    pub name: String,
}

/// A function defined in a module or owned by an [`EntryPoint`].
///
/// Mirrors naga 31's `Function`: optional name, arguments, optional result,
/// local-variable arena, expression arena, named expressions and a [`Block`]
/// body. The expression arena is flat and ordered; operands always have
/// smaller indexes than their users (there is no naga `Emit` statement in this
/// model).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Function {
    /// Function name, if any (used for diagnostics/naming; handles identify
    /// functions).
    pub name: Option<String>,
    /// Parameters, indexed by `Expression::FunctionArgument`.
    pub arguments: Vec<FunctionArgument>,
    /// Result type and binding, if the function returns a value.
    pub result: Option<FunctionResult>,
    /// Local variables defined and used in the function.
    pub local_variables: Arena<LocalVariable>,
    /// Expressions used inside this function, in evaluation order.
    pub expressions: Arena<Expression>,
    /// Expressions with associated names (`let` bindings), in insertion order.
    pub named_expressions: Vec<NamedExpression>,
    /// Block of statements comprising the function body.
    pub body: Block,
}

impl Function {
    /// Build an empty function with an optional name.
    pub fn new(name: Option<&str>) -> Function {
        Function { name: copy_optional_name(name), ..Function::default() }
    }

    /// Append a parameter and return its index (the index used by
    /// `Expression::FunctionArgument`).
    pub fn add_argument(&mut self, argument: FunctionArgument) -> u32 {
        let index = self.arguments.len() as u32;
        self.arguments.push(argument);
        index
    }

    /// Set the function result.
    pub fn set_result(&mut self, result: FunctionResult) {
        self.result = Some(result);
    }

    /// Append a local variable and return its handle.
    pub fn add_local_variable(&mut self, local: LocalVariable) -> LocalVariableHandle {
        LocalVariableHandle::new(self.local_variables.append(local))
    }

    /// Append an expression and return its handle.
    ///
    /// Callers must append operands first: a valid expression only refers to
    /// expressions with smaller indexes in this arena.
    pub fn add_expression(&mut self, expression: Expression) -> ExpressionHandle {
        ExpressionHandle::new(self.expressions.append(expression))
    }

    /// Associate a name with an expression (`let` binding).
    pub fn add_named_expression(&mut self, handle: ExpressionHandle, name: &str) {
        self.named_expressions.push(NamedExpression {
            handle,
            name: copy_text(name),
        });
    }

    /// Find the handle of the first expression named `name`.
    pub fn lookup_named_expression(&self, name: &str) -> Option<ExpressionHandle> {
        let mut i = 0;
        while i < self.named_expressions.len() {
            if self.named_expressions[i].name.as_str() == name {
                return Some(self.named_expressions[i].handle);
            }
            i += 1;
        }
        None
    }

    /// The name of `handle`, if it has one.
    pub fn expression_name(&self, handle: ExpressionHandle) -> Option<&str> {
        let mut i = 0;
        while i < self.named_expressions.len() {
            if self.named_expressions[i].handle == handle {
                return Some(self.named_expressions[i].name.as_str());
            }
            i += 1;
        }
        None
    }

    /// Append a statement to the function body.
    pub fn push_statement(&mut self, statement: Statement) {
        self.body.push(statement);
    }

    /// Borrow the expression at `handle`.
    pub fn get_expression(&self, handle: ExpressionHandle) -> Option<&Expression> {
        self.expressions.get(handle.index())
    }

    /// Borrow the local variable at `handle`.
    pub fn get_local_variable(&self, handle: LocalVariableHandle) -> Option<&LocalVariable> {
        self.local_variables.get(handle.index())
    }

    /// Borrow the argument at `index`.
    pub fn get_argument(&self, index: u32) -> Option<&FunctionArgument> {
        self.arguments.get(index as usize)
    }

    /// The result type handle, if the function returns a value.
    pub fn result_type(&self) -> Option<TypeHandle> {
        match &self.result {
            Some(result) => Some(result.ty),
            None => None,
        }
    }
}

/// The main function for a pipeline stage.
///
/// Mirrors naga 31's `EntryPoint` for the three stages this crate supports:
/// an externally visible `name`, the `stage`, the compute `workgroup_size`
/// (with optional override-expression handles), and the owned entry function.
/// Naga's `early_depth_test`, `mesh_info`, `task_payload` and
/// `incoming_ray_payload` fields are omitted.
///
/// For `Vertex` and `Fragment` entry points, `workgroup_size` is `[0, 0, 0]`
/// (naga's convention). A `Compute` entry point must have a non-zero
/// `workgroup_size`; its dimensions may instead come from
/// `workgroup_size_overrides` when the `@workgroup_size` arguments are
/// overrides.
#[derive(Clone, Debug, PartialEq)]
pub struct EntryPoint {
    /// Externally visible entry point name.
    pub name: String,
    /// Shader stage.
    pub stage: ShaderStage,
    /// Workgroup size `[x, y, z]` for compute stages; `[0, 0, 0]` otherwise.
    pub workgroup_size: [u32; 3],
    /// If the `@workgroup_size` arguments are override expressions, one
    /// optional expression handle per dimension in
    /// [`Module::global_expressions`].
    pub workgroup_size_overrides: Option<[Option<ExpressionHandle>; 3]>,
    /// The entry function owned by this entry point.
    pub function: Function,
}

impl EntryPoint {
    /// Build an entry point around an owned function, with no workgroup-size
    /// overrides.
    pub fn new(
        name: &str,
        stage: ShaderStage,
        workgroup_size: [u32; 3],
        function: Function,
    ) -> EntryPoint {
        EntryPoint {
            name: copy_text(name),
            stage,
            workgroup_size,
            workgroup_size_overrides: None,
            function,
        }
    }

    /// Attach workgroup-size override expressions (global expression handles).
    pub fn with_workgroup_size_overrides(
        mut self,
        overrides: [Option<ExpressionHandle>; 3],
    ) -> EntryPoint {
        self.workgroup_size_overrides = Some(overrides);
        self
    }
}

// ===========================================================================
// Operators and small expression helpers
// ===========================================================================

/// An operation applied to one value.
///
/// Mirrors naga 31's `UnaryOperator`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnaryOperator {
    /// Arithmetic negation (`-x`).
    Negate,
    /// Logical negation (`!x` on a boolean).
    LogicalNot,
    /// Bitwise complement (`~x` on an integer).
    BitwiseNot,
}

/// An operation applied to two values.
///
/// Mirrors naga 31's `BinaryOperator`; the arithmetic type rules are the same
/// as naga's (numeric scalars/vectors for `Add`..`Modulo`, matrices for `Add`,
/// `Subtract` and matrix multiplication cases, booleans for `LogicalAnd` /
/// `LogicalOr`, integers for the bitwise/shift operators, same-shaped
/// operands for comparisons and bitwise operators).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BinaryOperator {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Subtract,
    /// Multiplication (`*`), including naga's mixed vector/matrix/scalar
    /// cases.
    Multiply,
    /// Division (`/`).
    Divide,
    /// WGSL `%` / SPIR-V `OpFRem` modulo.
    Modulo,
    /// Equality (`==`).
    Equal,
    /// Inequality (`!=`).
    NotEqual,
    /// Less than (`<`).
    Less,
    /// Less than or equal (`<=`).
    LessEqual,
    /// Greater than (`>`).
    Greater,
    /// Greater than or equal (`>=`).
    GreaterEqual,
    /// Bitwise AND (`&`).
    And,
    /// Bitwise XOR (`^`).
    ExclusiveOr,
    /// Bitwise OR (`|`).
    InclusiveOr,
    /// Short-circuit logical AND (`&&`).
    LogicalAnd,
    /// Short-circuit logical OR (`||`).
    LogicalOr,
    /// Shift left (`<<`).
    ShiftLeft,
    /// Arithmetic/logical shift right (`>>`); signed operands keep the sign.
    ShiftRight,
}

/// The operation of an atomic [`Statement::Atomic`].
///
/// Mirrors naga's `AtomicFunction` (load/store use `Expression::Load` /
/// `Statement::Store`). `Exchange { compare: Some(expr) }` is a compare-
/// exchange whose result type is the naga `old_value`/`exchanged` struct;
/// `compare: None` is a plain exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicFunction {
    /// Atomic addition.
    Add,
    /// Atomic subtraction.
    Subtract,
    /// Atomic bitwise AND.
    And,
    /// Atomic bitwise XOR.
    ExclusiveOr,
    /// Atomic bitwise OR.
    InclusiveOr,
    /// Atomic minimum.
    Min,
    /// Atomic maximum.
    Max,
    /// Atomic exchange, optionally compare-exchange when `compare` is `Some`.
    Exchange {
        /// The compare value for `atomicCompareExchangeWeak`, if any.
        compare: Option<ExpressionHandle>,
    },
}

/// Hint at which precision to compute a derivative.
///
/// Mirrors naga's `DerivativeControl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DerivativeControl {
    /// Coarse derivative (`dpdxCoarse`, ...).
    Coarse,
    /// Fine derivative (`dpdxFine`, ...).
    Fine,
    /// Default derivative (`dpdx`, ...).
    None,
}

/// The axis on which to compute a derivative.
///
/// Mirrors naga's `DerivativeAxis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DerivativeAxis {
    /// Screen-space X (`dpdx`).
    X,
    /// Screen-space Y (`dpdy`).
    Y,
    /// Helper-invocation width (`fwidth`).
    Width,
}

/// A built-in relational function.
///
/// Mirrors naga's `RelationalFunction`: `all`, `any`, `isNan`, `isInf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RelationalFunction {
    /// `all(v)`.
    All,
    /// `any(v)`.
    Any,
    /// `isNan(x)`.
    IsNan,
    /// `isInf(x)`.
    IsInf,
}

/// A built-in math function.
///
/// Mirrors naga 31's `MathFunction` (the complete WGSL math/data-packing
/// builtin list). Argument counts are validated by the next layer; the
/// [`Expression::Math`] variant carries up to four optional argument handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MathFunction {
    // comparison
    /// `abs(x)`.
    Abs,
    /// `min(a, b)`.
    Min,
    /// `max(a, b)`.
    Max,
    /// `clamp(x, low, high)`.
    Clamp,
    /// `saturate(x)`.
    Saturate,
    // trigonometry
    /// `cos(x)`.
    Cos,
    /// `cosh(x)`.
    Cosh,
    /// `sin(x)`.
    Sin,
    /// `sinh(x)`.
    Sinh,
    /// `tan(x)`.
    Tan,
    /// `tanh(x)`.
    Tanh,
    /// `acos(x)`.
    Acos,
    /// `asin(x)`.
    Asin,
    /// `atan(x)`.
    Atan,
    /// `atan2(y, x)`.
    Atan2,
    /// `asinh(x)`.
    Asinh,
    /// `acosh(x)`.
    Acosh,
    /// `atanh(x)`.
    Atanh,
    /// `radians(x)`.
    Radians,
    /// `degrees(x)`.
    Degrees,
    // decomposition
    /// `ceil(x)`.
    Ceil,
    /// `floor(x)`.
    Floor,
    /// `round(x)`.
    Round,
    /// `fract(x)`.
    Fract,
    /// `trunc(x)`.
    Trunc,
    /// `modf(x)`.
    Modf,
    /// `frexp(x)`.
    Frexp,
    /// `ldexp(x, exp)`.
    Ldexp,
    // exponent
    /// `exp(x)`.
    Exp,
    /// `exp2(x)`.
    Exp2,
    /// `log(x)`.
    Log,
    /// `log2(x)`.
    Log2,
    /// `pow(x, y)`.
    Pow,
    // geometry
    /// `dot(a, b)`.
    Dot,
    /// `dot4I8Packed(a, b)`.
    Dot4I8Packed,
    /// `dot4U8Packed(a, b)`.
    Dot4U8Packed,
    /// `outer(a, b)`.
    Outer,
    /// `cross(a, b)`.
    Cross,
    /// `distance(a, b)`.
    Distance,
    /// `length(v)`.
    Length,
    /// `normalize(v)`.
    Normalize,
    /// `faceForward(a, b, c)`.
    FaceForward,
    /// `reflect(e, n)`.
    Reflect,
    /// `refract(e, n, eta)`.
    Refract,
    // computational
    /// `sign(x)`.
    Sign,
    /// `fma(a, b, c)`.
    Fma,
    /// `mix(a, b, t)`.
    Mix,
    /// `step(edge, x)`.
    Step,
    /// `smoothstep(low, high, x)`.
    SmoothStep,
    /// `sqrt(x)`.
    Sqrt,
    /// `inverseSqrt(x)`.
    InverseSqrt,
    /// `inverse(x)` (matrix inverse).
    Inverse,
    /// `transpose(m)`.
    Transpose,
    /// `determinant(m)`.
    Determinant,
    /// `quantizeToF16(x)`.
    QuantizeToF16,
    // bits
    /// `countTrailingZeros(x)`.
    CountTrailingZeros,
    /// `countLeadingZeros(x)`.
    CountLeadingZeros,
    /// `countOneBits(x)`.
    CountOneBits,
    /// `reverseBits(x)`.
    ReverseBits,
    /// `extractBits(x, offset, count)`.
    ExtractBits,
    /// `insertBits(x, newbits, offset, count)`.
    InsertBits,
    /// `firstTrailingBit(x)`.
    FirstTrailingBit,
    /// `firstLeadingBit(x)`.
    FirstLeadingBit,
    // data packing
    /// `pack4x8snorm(v)`.
    Pack4x8snorm,
    /// `pack4x8unorm(v)`.
    Pack4x8unorm,
    /// `pack2x16snorm(v)`.
    Pack2x16snorm,
    /// `pack2x16unorm(v)`.
    Pack2x16unorm,
    /// `pack2x16float(v)`.
    Pack2x16float,
    /// `pack4xI8(v)`.
    Pack4xI8,
    /// `pack4xU8(v)`.
    Pack4xU8,
    /// `pack4xI8Clamp(v)`.
    Pack4xI8Clamp,
    /// `pack4xU8Clamp(v)`.
    Pack4xU8Clamp,
    // data unpacking
    /// `unpack4x8snorm(x)`.
    Unpack4x8snorm,
    /// `unpack4x8unorm(x)`.
    Unpack4x8unorm,
    /// `unpack2x16snorm(x)`.
    Unpack2x16snorm,
    /// `unpack2x16unorm(x)`.
    Unpack2x16unorm,
    /// `unpack2x16float(x)`.
    Unpack2x16float,
    /// `unpack4xI8(x)`.
    Unpack4xI8,
    /// `unpack4xU8(x)`.
    Unpack4xU8,
}

/// Sampling modifier controlling the level of detail of an
/// [`Expression::ImageSample`].
///
/// Mirrors naga's `SampleLevel`; the `Handle` payloads are expression handles
/// in the enclosing function.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SampleLevel {
    /// Implicit level of detail (`textureSample`).
    Auto,
    /// Explicit level zero (`textureSampleLevel(..., 0.0)`).
    Zero,
    /// Explicit level of detail (`textureSampleLevel`).
    Exact(ExpressionHandle),
    /// LOD bias (`textureSampleBias`).
    Bias(ExpressionHandle),
    /// Explicit gradients (`textureSampleGrad`).
    Gradient {
        /// `dpdx` gradient handle.
        x: ExpressionHandle,
        /// `dpdy` gradient handle.
        y: ExpressionHandle,
    },
}

/// The type of an image query in [`Expression::ImageQuery`].
///
/// Mirrors naga's `ImageQuery`. `Size` returns a scalar for 1D images and a
/// `vecN<u32>` for 2D/3D/cube images; the others return `u32`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImageQuery {
    /// `textureDimensions(image[, level])`.
    Size {
        /// Mip level expression; `None` means the base level.
        level: Option<ExpressionHandle>,
    },
    /// `textureNumLevels(image)`.
    NumLevels,
    /// `textureNumLayers(image)`.
    NumLayers,
    /// `textureNumSamples(image)`.
    NumSamples,
}

/// One component of a vector swizzle pattern.
///
/// Mirrors naga's `SwizzleComponent` (`X` = 0, `Y` = 1, `Z` = 2, `W` = 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SwizzleComponent {
    /// Component 0.
    X = 0,
    /// Component 1.
    Y = 1,
    /// Component 2.
    Z = 2,
    /// Component 3.
    W = 3,
}

impl SwizzleComponent {
    /// The component index (0..=3).
    pub fn index(self) -> usize {
        self as usize
    }

    /// The component name as a lowercase character (`'x'`..`'w'`).
    pub fn as_char(self) -> char {
        match self {
            SwizzleComponent::X => 'x',
            SwizzleComponent::Y => 'y',
            SwizzleComponent::Z => 'z',
            SwizzleComponent::W => 'w',
        }
    }

    /// Convert a lowercase swizzle character to a component.
    pub fn from_char(c: char) -> Option<SwizzleComponent> {
        match c {
            'x' => Some(SwizzleComponent::X),
            'y' => Some(SwizzleComponent::Y),
            'z' => Some(SwizzleComponent::Z),
            'w' => Some(SwizzleComponent::W),
            _ => None,
        }
    }

    /// Convert a component index (0..=3) to a component.
    pub fn from_index(index: usize) -> Option<SwizzleComponent> {
        match index {
            0 => Some(SwizzleComponent::X),
            1 => Some(SwizzleComponent::Y),
            2 => Some(SwizzleComponent::Z),
            3 => Some(SwizzleComponent::W),
            _ => None,
        }
    }
}

/// The selector value of a [`SwitchCase`].
///
/// Mirrors naga's `SwitchValue`: an `i32` case, a `u32` case or the `default`
/// case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwitchValue {
    /// A signed 32-bit case value.
    I32(i32),
    /// An unsigned 32-bit case value.
    U32(u32),
    /// The `default` case.
    Default,
}

impl SwitchValue {
    /// Whether this is the `default` case.
    pub fn is_default(self) -> bool {
        match self {
            SwitchValue::Default => true,
            _ => false,
        }
    }
}

/// One case of a [`Statement::Switch`].
///
/// Mirrors naga's `SwitchCase`: value, body and `fall_through` flag. A valid
/// switch has distinct case values and exactly one `default`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SwitchCase {
    /// Value that selects this case.
    pub value: SwitchValue,
    /// Body of the case.
    pub body: Block,
    /// Whether control falls through to the next case.
    pub fall_through: bool,
}

impl SwitchCase {
    /// Build a non-fall-through case.
    pub fn new(value: SwitchValue, body: Block) -> SwitchCase {
        SwitchCase { value, body, fall_through: false }
    }
}

// ===========================================================================
// Expressions
// ===========================================================================

/// One expression of a function or of the module's global expression arena.
///
/// This is a naga-style single-static-assignment expression arena: every
/// expression is identified by an [`ExpressionHandle`] and computes a value.
/// Operand handles in one function refer to expressions with smaller indexes
/// in the same function's [`Function::expressions`] arena; operand handles in
/// [`Module::global_expressions`] refer to that arena. A valid module never
/// mixes the two arenas (except for the [`Constant`], [`Override`] and
/// [`GlobalVariable`] handles, which are module-level entities).
///
/// The variant set covers naga 31's WGSL-core expression language. Omitted
/// naga variants are the ray-query, hit-object, subgroup and cooperative
/// matrix expressions listed in the module documentation.
#[derive(Clone, Debug, PartialEq)]
pub enum Expression {
    /// A literal scalar value.
    Literal(Literal),
    /// The value of a module-level [`Constant`].
    Constant(ConstantHandle),
    /// The value of a pipeline-overridable [`Override`].
    Override(OverrideHandle),
    /// The zero value of a type (`ZeroValue(TypeHandle)` in naga).
    ZeroValue(TypeHandle),
    /// Composite construction: `ty` built from `components` in order.
    ///
    /// For vectors, matrices, arrays and structs the components are the
    /// flattened/source-order components; [`Expression::Splat`] is the
    /// single-value vector shortcut.
    Compose {
        /// Composite type being constructed.
        ty: TypeHandle,
        /// Component expressions in order.
        components: Vec<ExpressionHandle>,
    },
    /// Composite access by a computed index (`base[index]`).
    ///
    /// The base may be a vector, matrix, array, a pointer to one of those, or
    /// (for structs) an `AccessIndex`. The index is an integer expression.
    Access {
        /// Composite or pointer-to-composite expression.
        base: ExpressionHandle,
        /// Integer index expression.
        index: ExpressionHandle,
    },
    /// Composite access by a known index (`base[index]` for a struct member,
    /// or a constant vector/matrix/array index).
    AccessIndex {
        /// Composite or pointer-to-composite expression.
        base: ExpressionHandle,
        /// Known zero-based member/element index.
        index: u32,
    },
    /// Splat a scalar into a vector of `size` components.
    Splat {
        /// Vector size.
        size: VectorSize,
        /// Scalar expression.
        value: ExpressionHandle,
    },
    /// Vector swizzle: select/rearrange `size` components from `vector`
    /// according to the first `size` entries of `pattern`.
    Swizzle {
        /// Number of components in the result (2, 3 or 4).
        size: VectorSize,
        /// Source vector expression.
        vector: ExpressionHandle,
        /// Component selections; only the first `size` entries are used.
        pattern: [SwizzleComponent; 4],
    },
    /// Reference a function parameter by its index in `Function::arguments`.
    FunctionArgument(u32),
    /// Reference a global variable.
    ///
    /// For `Handle`-space variables this yields the opaque handle value
    /// directly; for all other spaces it yields a pointer that must be
    /// `Load`ed or used as a `Store` target.
    GlobalVariable(GlobalVariableHandle),
    /// Reference a local variable (always yields a pointer).
    LocalVariable(LocalVariableHandle),
    /// Load a value through a pointer.
    ///
    /// For a pointer to an [`TypeInner::Atomic`] the result is the
    /// corresponding scalar; for other pointees it is the pointee value.
    Load {
        /// Pointer expression.
        pointer: ExpressionHandle,
    },
    /// Sample a point from a sampled or depth image (`textureSample*`).
    ImageSample {
        /// Image expression (a global variable or argument of image type).
        image: ExpressionHandle,
        /// Sampler expression.
        sampler: ExpressionHandle,
        /// `Some(component)` for a gather operation; `None` for a sample.
        gather: Option<SwizzleComponent>,
        /// Coordinate expression.
        coordinate: ExpressionHandle,
        /// Array-layer index.
        array_index: Option<ExpressionHandle>,
        /// Constant texel offset.
        offset: Option<ExpressionHandle>,
        /// Level-of-detail selection.
        level: SampleLevel,
        /// Depth reference for comparison sampling.
        depth_ref: Option<ExpressionHandle>,
        /// Whether to clamp the coordinate to the image edge
        /// (`textureSampleLevel` with clamp-to-edge, naga extension).
        clamp_to_edge: bool,
    },
    /// Load a texel from an image (`textureLoad`).
    ImageLoad {
        /// Image expression.
        image: ExpressionHandle,
        /// Coordinate expression (integer scalar/vector by image dimension).
        coordinate: ExpressionHandle,
        /// Array-layer index.
        array_index: Option<ExpressionHandle>,
        /// Sample index for multisampled images.
        sample: Option<ExpressionHandle>,
        /// Mip level expression.
        level: Option<ExpressionHandle>,
    },
    /// Query information from an image (`textureDimensions`, `textureNumLevels`,
    /// `textureNumLayers`, `textureNumSamples`).
    ImageQuery {
        /// Image expression.
        image: ExpressionHandle,
        /// The query to perform.
        query: ImageQuery,
    },
    /// Apply a unary operator.
    Unary {
        /// Operator.
        op: UnaryOperator,
        /// Operand.
        expr: ExpressionHandle,
    },
    /// Apply a binary operator.
    Binary {
        /// Operator.
        op: BinaryOperator,
        /// Left operand.
        left: ExpressionHandle,
        /// Right operand.
        right: ExpressionHandle,
    },
    /// Select `accept` or `reject` based on a boolean `condition`.
    Select {
        /// Boolean condition.
        condition: ExpressionHandle,
        /// Value used when the condition is true.
        accept: ExpressionHandle,
        /// Value used when the condition is false.
        reject: ExpressionHandle,
    },
    /// Compute a derivative on an axis (`dpdx`, `dpdy`, `fwidth`, ...).
    Derivative {
        /// Axis.
        axis: DerivativeAxis,
        /// Precision hint.
        ctrl: DerivativeControl,
        /// Operand.
        expr: ExpressionHandle,
    },
    /// Call a relational function (`all`, `any`, `isNan`, `isInf`).
    Relational {
        /// Function.
        fun: RelationalFunction,
        /// Operand.
        argument: ExpressionHandle,
    },
    /// Call a math or data-packing function.
    Math {
        /// Function.
        fun: MathFunction,
        /// First argument.
        arg: ExpressionHandle,
        /// Second argument, if the function takes one.
        arg1: Option<ExpressionHandle>,
        /// Third argument, if the function takes one.
        arg2: Option<ExpressionHandle>,
        /// Fourth argument, if the function takes one.
        arg3: Option<ExpressionHandle>,
    },
    /// Convert a scalar/vector/matrix to another scalar type, preserving shape
    /// (`f32(x)`, `vec3<u32>(v)`, ...).
    As {
        /// Source expression (scalar, vector or matrix).
        expr: ExpressionHandle,
        /// Scalar type of the result's components.
        target: Scalar,
    },
    /// Reinterpret the bits of a scalar or vector as another type of the same
    /// byte width (`bitcast<u32>(f)`).
    Bitcast {
        /// Source expression (scalar or vector).
        expr: ExpressionHandle,
        /// Result type.
        ty: TypeHandle,
    },
    /// The result of calling a module helper function.
    ///
    /// Must be paired with exactly one [`Statement::Call`] whose `result` is
    /// this handle and whose `function` is the same [`FunctionHandle`].
    CallResult(FunctionHandle),
    /// The result of an atomic operation.
    ///
    /// `ty` is the scalar type for ordinary atomics, or a two-member
    /// `old_value`/`exchanged` struct when `comparison` is true
    /// (`atomicCompareExchangeWeak`). Must be paired with exactly one
    /// [`Statement::Atomic`].
    AtomicResult {
        /// Type of the result value.
        ty: TypeHandle,
        /// Whether this is a compare-exchange result.
        comparison: bool,
    },
    /// The result of a [`Statement::WorkGroupUniformLoad`].
    WorkGroupUniformLoadResult {
        /// Type of the loaded value.
        ty: TypeHandle,
    },
    /// The length of a runtime-sized array, given a pointer to the array
    /// (`arrayLength(&arr)` in WGSL; operand is a pointer to a dynamic array).
    ArrayLength(ExpressionHandle),
}

impl Expression {
    /// A literal expression.
    pub fn literal(literal: Literal) -> Expression {
        Expression::Literal(literal)
    }

    /// An `i32` literal expression.
    pub fn i32(value: i32) -> Expression {
        Expression::Literal(Literal::I32(value))
    }

    /// A `u32` literal expression.
    pub fn u32(value: u32) -> Expression {
        Expression::Literal(Literal::U32(value))
    }

    /// An `f32` literal expression.
    pub fn f32(value: f32) -> Expression {
        Expression::Literal(Literal::F32(value))
    }

    /// An `f64` literal expression.
    pub fn f64(value: f64) -> Expression {
        Expression::Literal(Literal::F64(value))
    }

    /// A `bool` literal expression.
    pub fn boolean(value: bool) -> Expression {
        Expression::Literal(Literal::Bool(value))
    }

    /// A reference to a module constant.
    pub fn constant(handle: ConstantHandle) -> Expression {
        Expression::Constant(handle)
    }

    /// A reference to a pipeline-overridable constant.
    pub fn override_value(handle: OverrideHandle) -> Expression {
        Expression::Override(handle)
    }

    /// The zero value of a type.
    pub fn zero_value(ty: TypeHandle) -> Expression {
        Expression::ZeroValue(ty)
    }

    /// A composite construction expression.
    pub fn compose(ty: TypeHandle, components: Vec<ExpressionHandle>) -> Expression {
        Expression::Compose { ty, components }
    }

    /// A dynamic composite access expression.
    pub fn access(base: ExpressionHandle, index: ExpressionHandle) -> Expression {
        Expression::Access { base, index }
    }

    /// A known-index composite access expression.
    pub fn access_index(base: ExpressionHandle, index: u32) -> Expression {
        Expression::AccessIndex { base, index }
    }

    /// A vector splat expression.
    pub fn splat(size: VectorSize, value: ExpressionHandle) -> Expression {
        Expression::Splat { size, value }
    }

    /// A vector swizzle expression.
    pub fn swizzle(
        size: VectorSize,
        vector: ExpressionHandle,
        pattern: [SwizzleComponent; 4],
    ) -> Expression {
        Expression::Swizzle { size, vector, pattern }
    }

    /// A reference to a function parameter.
    pub fn function_argument(index: u32) -> Expression {
        Expression::FunctionArgument(index)
    }

    /// A reference to a global variable.
    pub fn global_variable(handle: GlobalVariableHandle) -> Expression {
        Expression::GlobalVariable(handle)
    }

    /// A reference to a local variable.
    pub fn local_variable(handle: LocalVariableHandle) -> Expression {
        Expression::LocalVariable(handle)
    }

    /// A load through a pointer.
    pub fn load(pointer: ExpressionHandle) -> Expression {
        Expression::Load { pointer }
    }

    /// A unary operation.
    pub fn unary(op: UnaryOperator, expr: ExpressionHandle) -> Expression {
        Expression::Unary { op, expr }
    }

    /// A binary operation.
    pub fn binary(
        op: BinaryOperator,
        left: ExpressionHandle,
        right: ExpressionHandle,
    ) -> Expression {
        Expression::Binary { op, left, right }
    }

    /// A select expression.
    pub fn select(
        condition: ExpressionHandle,
        accept: ExpressionHandle,
        reject: ExpressionHandle,
    ) -> Expression {
        Expression::Select { condition, accept, reject }
    }

    /// A derivative expression.
    pub fn derivative(
        axis: DerivativeAxis,
        ctrl: DerivativeControl,
        expr: ExpressionHandle,
    ) -> Expression {
        Expression::Derivative { axis, ctrl, expr }
    }

    /// A relational function call.
    pub fn relational(fun: RelationalFunction, argument: ExpressionHandle) -> Expression {
        Expression::Relational { fun, argument }
    }

    /// A one-argument math call.
    pub fn math(fun: MathFunction, arg: ExpressionHandle) -> Expression {
        Expression::Math { fun, arg, arg1: None, arg2: None, arg3: None }
    }

    /// A two-argument math call.
    pub fn math2(
        fun: MathFunction,
        arg: ExpressionHandle,
        arg1: ExpressionHandle,
    ) -> Expression {
        Expression::Math { fun, arg, arg1: Some(arg1), arg2: None, arg3: None }
    }

    /// A three-argument math call.
    pub fn math3(
        fun: MathFunction,
        arg: ExpressionHandle,
        arg1: ExpressionHandle,
        arg2: ExpressionHandle,
    ) -> Expression {
        Expression::Math {
            fun,
            arg,
            arg1: Some(arg1),
            arg2: Some(arg2),
            arg3: None,
        }
    }

    /// A four-argument math call.
    pub fn math4(
        fun: MathFunction,
        arg: ExpressionHandle,
        arg1: ExpressionHandle,
        arg2: ExpressionHandle,
        arg3: ExpressionHandle,
    ) -> Expression {
        Expression::Math {
            fun,
            arg,
            arg1: Some(arg1),
            arg2: Some(arg2),
            arg3: Some(arg3),
        }
    }

    /// A scalar-type conversion (`As`).
    pub fn cast(expr: ExpressionHandle, target: Scalar) -> Expression {
        Expression::As { expr, target }
    }

    /// A bit reinterpretation.
    pub fn bitcast(expr: ExpressionHandle, ty: TypeHandle) -> Expression {
        Expression::Bitcast { expr, ty }
    }

    /// A call-result expression.
    pub fn call_result(function: FunctionHandle) -> Expression {
        Expression::CallResult(function)
    }

    /// An atomic-result expression.
    pub fn atomic_result(ty: TypeHandle, comparison: bool) -> Expression {
        Expression::AtomicResult { ty, comparison }
    }

    /// A workgroup-uniform-load result expression.
    pub fn workgroup_uniform_load_result(ty: TypeHandle) -> Expression {
        Expression::WorkGroupUniformLoadResult { ty }
    }

    /// An array-length expression.
    pub fn array_length(pointer: ExpressionHandle) -> Expression {
        Expression::ArrayLength(pointer)
    }

    /// An image query expression.
    pub fn image_query(image: ExpressionHandle, query: ImageQuery) -> Expression {
        Expression::ImageQuery { image, query }
    }
}

// ===========================================================================
// Statements and blocks
// ===========================================================================

/// One executable instruction inside a [`Block`].
///
/// Mirrors naga 31's `Statement` for the WGSL-core subset: structured control
/// flow (`Block`, `If`, `Switch`, `Loop`, `Break`, `Continue`, `Return`,
/// `Kill`), memory operations (`Store`, `ImageStore`), atomics, barriers,
/// uniform workgroup loads and function calls.
///
/// The naga `Emit` statement is omitted (see the module documentation);
/// expressions are evaluated where they are used and are ordered by their
/// expression-arena index. `Statement::Atomic` covers atomics on `atomic<T>`
/// pointers; naga's `ImageAtomic`, ray-query, subgroup, cooperative-matrix
/// and debug-printf statements are omitted.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Statement {
    /// A nested block executed sequentially.
    Block(Block),
    /// Conditional execution: run `accept` when `condition` is true, else
    /// `reject`.
    If {
        /// Boolean condition expression.
        condition: ExpressionHandle,
        /// Block executed when the condition is true.
        accept: Block,
        /// Block executed when the condition is false.
        reject: Block,
    },
    /// Multi-way branch on an integer selector.
    Switch {
        /// Integer selector expression.
        selector: ExpressionHandle,
        /// Cases; a valid switch has distinct values and exactly one default.
        cases: Vec<SwitchCase>,
    },
    /// Repeated execution of `body` followed by `continuing`; `break_if`, when
    /// present, must be a boolean expression evaluated after `continuing` that
    /// exits the loop when true (`break if` in WGSL).
    Loop {
        /// Loop body.
        body: Block,
        /// Continuing block executed after `body` (`continue` jumps here).
        continuing: Block,
        /// Optional `break if` condition.
        break_if: Option<ExpressionHandle>,
    },
    /// Exit the innermost enclosing loop or switch.
    Break,
    /// Jump to the continuing block of the innermost enclosing loop.
    Continue,
    /// Return from the function, optionally with a value.
    Return {
        /// Return value expression; `None` for a function without a result.
        value: Option<ExpressionHandle>,
    },
    /// Abort the current shader invocation (WGSL `discard`, naga `Kill`).
    Kill,
    /// Synchronize execution and the memory accesses selected by the flags
    /// (WGSL `workgroupBarrier`, `storageBarrier` and `textureBarrier` map to
    /// `ControlBarrier` with `WORK_GROUP`, `STORAGE` and `TEXTURE`).
    ControlBarrier(Barrier),
    /// Memory-only barrier with the given flags.
    MemoryBarrier(Barrier),
    /// Store a value through a pointer.
    Store {
        /// Pointer expression (the destination).
        pointer: ExpressionHandle,
        /// Value expression.
        value: ExpressionHandle,
    },
    /// Store a texel into an image (`textureStore`).
    ImageStore {
        /// Image expression.
        image: ExpressionHandle,
        /// Coordinate expression.
        coordinate: ExpressionHandle,
        /// Array-layer index.
        array_index: Option<ExpressionHandle>,
        /// Value expression (a vector of the image's texel type).
        value: ExpressionHandle,
    },
    /// Perform an atomic operation on a pointer to an `atomic<T>` value.
    Atomic {
        /// Pointer to the atomic value.
        pointer: ExpressionHandle,
        /// Atomic operation.
        fun: AtomicFunction,
        /// Operand value.
        value: ExpressionHandle,
        /// `AtomicResult` expression receiving the old value, if needed.
        result: Option<ExpressionHandle>,
    },
    /// Uniformly load from a workgroup pointer, with barrier semantics
    /// (`workgroupUniformLoad` in WGSL).
    WorkGroupUniformLoad {
        /// Pointer in the `WorkGroup` address space.
        pointer: ExpressionHandle,
        /// `WorkGroupUniformLoadResult` expression receiving the value.
        result: ExpressionHandle,
    },
    /// Call a module helper function.
    ///
    /// If `result` is `Some`, it must be an `Expression::CallResult(function)`
    /// handle in the caller's expression arena.
    Call {
        /// Callee in [`Module::functions`].
        function: FunctionHandle,
        /// Argument expressions, in parameter order.
        arguments: Vec<ExpressionHandle>,
        /// `CallResult` expression receiving the return value, if any.
        result: Option<ExpressionHandle>,
    },
}

impl Statement {
    /// A nested-block statement.
    pub fn block(block: Block) -> Statement {
        Statement::Block(block)
    }

    /// An `if`/`else` statement.
    pub fn if_else(
        condition: ExpressionHandle,
        accept: Block,
        reject: Block,
    ) -> Statement {
        Statement::If { condition, accept, reject }
    }

    /// A store statement.
    pub fn store(pointer: ExpressionHandle, value: ExpressionHandle) -> Statement {
        Statement::Store { pointer, value }
    }

    /// A call statement.
    pub fn call(
        function: FunctionHandle,
        arguments: Vec<ExpressionHandle>,
        result: Option<ExpressionHandle>,
    ) -> Statement {
        Statement::Call { function, arguments, result }
    }

    /// A `return value;` statement.
    pub fn return_value(value: ExpressionHandle) -> Statement {
        Statement::Return { value: Some(value) }
    }

    /// A `return;` statement for a function without a result.
    pub fn return_void() -> Statement {
        Statement::Return { value: None }
    }
}

/// A sequence of statements.
///
/// Mirrors naga's `Block`, which wraps `Vec<Statement>` and a span side-table.
/// The span side-table is omitted; `body` is a public `Vec<Statement>` and the
/// helper methods mirror the naga operations that are useful for building and
/// walking a block.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Block {
    /// Statements in execution order.
    pub body: Vec<Statement>,
}

impl Block {
    /// An empty block.
    pub fn new() -> Block {
        Block { body: Vec::new() }
    }

    /// A block holding `body`.
    pub fn from_vec(body: Vec<Statement>) -> Block {
        Block { body }
    }

    /// Append a statement.
    pub fn push(&mut self, statement: Statement) {
        self.body.push(statement);
    }

    /// Append a clone of every statement of `other` and leave `other` empty
    /// (naga's `append`).
    pub fn append(&mut self, other: &mut Block) {
        let mut i = 0;
        while i < other.body.len() {
            self.body.push(other.body[i].clone());
            i += 1;
        }
        other.body.clear();
    }

    /// Append a clone of every statement of `other` (naga's `extend_block`).
    pub fn extend_block(&mut self, other: Block) {
        let mut i = 0;
        while i < other.body.len() {
            self.body.push(other.body[i].clone());
            i += 1;
        }
    }

    /// Number of statements.
    pub fn len(&self) -> usize {
        self.body.len()
    }

    /// Whether the block has no statements.
    pub fn is_empty(&self) -> bool {
        self.body.is_empty()
    }

    /// Borrow the statement at `index`, or `None` when out of range.
    pub fn get(&self, index: usize) -> Option<&Statement> {
        if index < self.body.len() {
            Some(&self.body[index])
        } else {
            None
        }
    }

    /// Borrow all statements as a slice.
    pub fn as_slice(&self) -> &[Statement] {
        self.body.as_slice()
    }
}

// ===========================================================================
// Module directives
// ===========================================================================

/// The kind of a module directive carried in the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModuleDirectiveKind {
    /// `enable extension;` — turns on support for an enable-extension.
    Enable,
    /// `requires extension;` — documents the program's use of a language
    /// extension.
    Requires,
    /// `diagnostic(severity, rule);` — a global diagnostic filter. The filter
    /// has no effect on this IR validator; the directive is preserved for
    /// emission.
    Diagnostic,
}

impl ModuleDirectiveKind {
    /// The WGSL keyword spelling (`"enable"`, `"requires"`, `"diagnostic"`).
    pub fn as_str(self) -> &'static str {
        match self {
            ModuleDirectiveKind::Enable => "enable",
            ModuleDirectiveKind::Requires => "requires",
            ModuleDirectiveKind::Diagnostic => "diagnostic",
        }
    }
}

/// The severity of a `diagnostic` module directive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiagnosticSeverity {
    /// `error`.
    Error,
    /// `warning`.
    Warning,
    /// `info`.
    Info,
    /// `off`.
    Off,
}

impl DiagnosticSeverity {
    /// The WGSL spelling (`"error"`, `"warning"`, `"info"`, `"off"`).
    pub fn as_str(self) -> &'static str {
        match self {
            DiagnosticSeverity::Error => "error",
            DiagnosticSeverity::Warning => "warning",
            DiagnosticSeverity::Info => "info",
            DiagnosticSeverity::Off => "off",
        }
    }

    /// Parse a severity control name, returning `None` for an unknown name.
    pub fn from_name(name: &str) -> Option<DiagnosticSeverity> {
        match name {
            "error" => Some(DiagnosticSeverity::Error),
            "warning" => Some(DiagnosticSeverity::Warning),
            "info" => Some(DiagnosticSeverity::Info),
            "off" => Some(DiagnosticSeverity::Off),
            _ => None,
        }
    }
}

/// A module directive carried in the IR, in source order.
///
/// Unlike the parser AST, the IR directive does not carry source spans.
/// `name` is the extension name (`enable` / `requires`) or the diagnostic
/// rule name (`diagnostic`), preserved as written (aliases are not
/// canonicalized so emission round-trips the source spelling). `severity` is
/// set only for `diagnostic` directives.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModuleDirective {
    /// The directive kind.
    pub kind: ModuleDirectiveKind,
    /// Extension name (`enable` / `requires`) or diagnostic rule name.
    pub name: String,
    /// Diagnostic severity; `None` for `enable` / `requires`.
    pub severity: Option<DiagnosticSeverity>,
}

impl ModuleDirective {
    /// An `enable` directive for the given extension name.
    pub fn enable(name: &str) -> ModuleDirective {
        ModuleDirective {
            kind: ModuleDirectiveKind::Enable,
            name: copy_text(name),
            severity: None,
        }
    }

    /// A `requires` directive for the given extension name.
    pub fn requires(name: &str) -> ModuleDirective {
        ModuleDirective {
            kind: ModuleDirectiveKind::Requires,
            name: copy_text(name),
            severity: None,
        }
    }

    /// A `diagnostic(severity, rule);` directive.
    pub fn diagnostic(severity: DiagnosticSeverity, rule: &str) -> ModuleDirective {
        ModuleDirective {
            kind: ModuleDirectiveKind::Diagnostic,
            name: copy_text(rule),
            severity: Some(severity),
        }
    }

    /// Whether this is an `enable` directive.
    pub fn is_enable(&self) -> bool {
        self.kind == ModuleDirectiveKind::Enable
    }

    /// Whether this is a `requires` directive.
    pub fn is_requires(&self) -> bool {
        self.kind == ModuleDirectiveKind::Requires
    }

    /// Whether this is a `diagnostic` directive.
    pub fn is_diagnostic(&self) -> bool {
        self.kind == ModuleDirectiveKind::Diagnostic
    }
}

// ===========================================================================
// Module
// ===========================================================================

/// A shader module: the root of the IR and the owner of every arena.
///
/// Mirrors naga 31's `Module` for the data model described at the top of this
/// file: type, constant, override, global-variable, global-expression and
/// function arenas, plus the module directives and the entry point list.
/// `SpecialTypes`,
/// diagnostic-filter arenas and doc comments are omitted.
///
/// Handles stored in this struct index the corresponding arena. The module is
/// only a container: no handle is validated on insertion.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Module {
    /// Module directives (`enable`, `requires`, `diagnostic`) in source order.
    /// They precede every declaration when the module is emitted as WGSL.
    /// [`Module::new`] starts with no directives.
    pub directives: Vec<ModuleDirective>,
    /// Types declared in the module.
    pub types: Arena<Type>,
    /// Module-level constants (`const`).
    pub constants: Arena<Constant>,
    /// Pipeline-overridable constants (`override`).
    pub overrides: Arena<Override>,
    /// Module-level variables (`var<...>`).
    pub global_variables: Arena<GlobalVariable>,
    /// Constant / override expressions and global initializers.
    pub global_expressions: Arena<Expression>,
    /// Callable helper functions (entry point functions live in
    /// [`Module::entry_points`], not here).
    pub functions: Arena<Function>,
    /// Entry points in declaration order.
    pub entry_points: Vec<EntryPoint>,
}

impl Module {
    /// An empty module.
    pub fn new() -> Module {
        Module::default()
    }

    /// The canonical names of the extensions enabled by `enable` directives,
    /// in directive order (aliases normalized, duplicates removed).
    pub fn enabled_extensions(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut i = 0;
        while i < self.directives.len() {
            if self.directives[i].kind == ModuleDirectiveKind::Enable {
                let name = crate::wgsl_parser::normalize_extension_name(
                    self.directives[i].name.as_str(),
                );
                let mut owned = String::new();
                owned.push_str(name);
                if !out.contains(&owned) {
                    out.push(owned);
                }
            }
            i += 1;
        }
        out
    }

    /// The canonical names of the extensions named by `requires` directives,
    /// in directive order (aliases normalized, duplicates removed).
    pub fn required_extensions(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut i = 0;
        while i < self.directives.len() {
            if self.directives[i].kind == ModuleDirectiveKind::Requires {
                let name = crate::wgsl_parser::normalize_extension_name(
                    self.directives[i].name.as_str(),
                );
                let mut owned = String::new();
                owned.push_str(name);
                if !out.contains(&owned) {
                    out.push(owned);
                }
            }
            i += 1;
        }
        out
    }

    /// Whether an `enable` directive enables `name` (aliases accepted).
    pub fn is_extension_enabled(&self, name: &str) -> bool {
        let wanted = crate::wgsl_parser::normalize_extension_name(name);
        let mut i = 0;
        while i < self.directives.len() {
            if self.directives[i].kind == ModuleDirectiveKind::Enable
                && crate::wgsl_parser::normalize_extension_name(
                    self.directives[i].name.as_str(),
                ) == wanted
            {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Whether a `requires` directive names `name` (aliases accepted).
    pub fn is_extension_required(&self, name: &str) -> bool {
        let wanted = crate::wgsl_parser::normalize_extension_name(name);
        let mut i = 0;
        while i < self.directives.len() {
            if self.directives[i].kind == ModuleDirectiveKind::Requires
                && crate::wgsl_parser::normalize_extension_name(
                    self.directives[i].name.as_str(),
                ) == wanted
            {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Append a type and return its handle.
    pub fn add_type(&mut self, ty: Type) -> TypeHandle {
        TypeHandle::new(self.types.append(ty))
    }

    /// Append an unnamed type with the given inner structure.
    pub fn add_unnamed_type(&mut self, inner: TypeInner) -> TypeHandle {
        self.add_type(Type::new(inner))
    }

    /// Append a named type with the given inner structure.
    pub fn add_named_type(&mut self, name: &str, inner: TypeInner) -> TypeHandle {
        self.add_type(Type::named(name, inner))
    }

    /// Append a constant and return its handle.
    pub fn add_constant(&mut self, constant: Constant) -> ConstantHandle {
        ConstantHandle::new(self.constants.append(constant))
    }

    /// Append an override and return its handle.
    pub fn add_override(&mut self, over: Override) -> OverrideHandle {
        OverrideHandle::new(self.overrides.append(over))
    }

    /// Append a global variable and return its handle.
    pub fn add_global_variable(&mut self, variable: GlobalVariable) -> GlobalVariableHandle {
        GlobalVariableHandle::new(self.global_variables.append(variable))
    }

    /// Append a global expression and return its handle.
    pub fn add_global_expression(&mut self, expression: Expression) -> ExpressionHandle {
        ExpressionHandle::new(self.global_expressions.append(expression))
    }

    /// Append a helper function and return its handle.
    pub fn add_function(&mut self, function: Function) -> FunctionHandle {
        FunctionHandle::new(self.functions.append(function))
    }

    /// Append an entry point and return its handle.
    pub fn add_entry_point(&mut self, entry_point: EntryPoint) -> EntryPointHandle {
        let index = self.entry_points.len() as u32;
        self.entry_points.push(entry_point);
        EntryPointHandle::new(index)
    }

    /// Borrow the type at `handle`.
    pub fn get_type(&self, handle: TypeHandle) -> Option<&Type> {
        self.types.get(handle.index())
    }

    /// Borrow the inner structure of the type at `handle`.
    pub fn type_inner(&self, handle: TypeHandle) -> Option<&TypeInner> {
        match self.get_type(handle) {
            Some(ty) => Some(&ty.inner),
            None => None,
        }
    }

    /// Find the first type with the given name.
    pub fn find_type(&self, name: &str) -> Option<TypeHandle> {
        let mut i = 0;
        while i < self.types.len() {
            match self.types.get(i) {
                Some(ty) => match &ty.name {
                    Some(type_name) => {
                        if type_name.as_str() == name {
                            return Some(TypeHandle::new(i as u32));
                        }
                    }
                    None => {}
                },
                None => {}
            }
            i += 1;
        }
        None
    }

    /// Borrow the constant at `handle`.
    pub fn get_constant(&self, handle: ConstantHandle) -> Option<&Constant> {
        self.constants.get(handle.index())
    }

    /// Borrow the override at `handle`.
    pub fn get_override(&self, handle: OverrideHandle) -> Option<&Override> {
        self.overrides.get(handle.index())
    }

    /// Borrow the global variable at `handle`.
    pub fn get_global_variable(
        &self,
        handle: GlobalVariableHandle,
    ) -> Option<&GlobalVariable> {
        self.global_variables.get(handle.index())
    }

    /// Find the first global variable (or global constant) with the given
    /// name among the global variables.
    pub fn find_global_variable(&self, name: &str) -> Option<GlobalVariableHandle> {
        let mut i = 0;
        while i < self.global_variables.len() {
            match self.global_variables.get(i) {
                Some(variable) => match &variable.name {
                    Some(variable_name) => {
                        if variable_name.as_str() == name {
                            return Some(GlobalVariableHandle::new(i as u32));
                        }
                    }
                    None => {}
                },
                None => {}
            }
            i += 1;
        }
        None
    }

    /// Borrow the global expression at `handle`.
    pub fn get_global_expression(&self, handle: ExpressionHandle) -> Option<&Expression> {
        self.global_expressions.get(handle.index())
    }

    /// Borrow the helper function at `handle`.
    pub fn get_function(&self, handle: FunctionHandle) -> Option<&Function> {
        self.functions.get(handle.index())
    }

    /// Find the first helper function with the given name.
    pub fn find_function(&self, name: &str) -> Option<FunctionHandle> {
        let mut i = 0;
        while i < self.functions.len() {
            match self.functions.get(i) {
                Some(function) => match &function.name {
                    Some(function_name) => {
                        if function_name.as_str() == name {
                            return Some(FunctionHandle::new(i as u32));
                        }
                    }
                    None => {}
                },
                None => {}
            }
            i += 1;
        }
        None
    }

    /// Borrow the entry point at `handle`.
    pub fn get_entry_point(&self, handle: EntryPointHandle) -> Option<&EntryPoint> {
        if handle.index() < self.entry_points.len() {
            Some(&self.entry_points[handle.index()])
        } else {
            None
        }
    }

    /// Find an entry point by its externally visible `(name, stage)` pair.
    ///
    /// As in naga, a module may have several entry points with the same name
    /// as long as their stages differ; the first matching pair is returned.
    pub fn find_entry_point(&self, name: &str, stage: ShaderStage) -> Option<&EntryPoint> {
        let mut i = 0;
        while i < self.entry_points.len() {
            if self.entry_points[i].name.as_str() == name && self.entry_points[i].stage == stage {
                return Some(&self.entry_points[i]);
            }
            i += 1;
        }
        None
    }

    /// Like [`Module::find_entry_point`], but returns the entry point's
    /// handle.
    pub fn find_entry_point_handle(
        &self,
        name: &str,
        stage: ShaderStage,
    ) -> Option<EntryPointHandle> {
        let mut i = 0;
        while i < self.entry_points.len() {
            if self.entry_points[i].name.as_str() == name && self.entry_points[i].stage == stage {
                return Some(EntryPointHandle::new(i as u32));
            }
            i += 1;
        }
        None
    }
}

// ===========================================================================
// Small string helpers (Rattle-friendly: no format!, no String::from)
// ===========================================================================

/// Copy a `&str` into an owned `String` (the crate avoids `String::from` for
/// Rattle compatibility).
fn copy_text(text: &str) -> String {
    let mut owned = String::new();
    owned.push_str(text);
    owned
}

/// Copy an optional name.
fn copy_optional_name(name: Option<&str>) -> Option<String> {
    match name {
        Some(text) => Some(copy_text(text)),
        None => None,
    }
}
