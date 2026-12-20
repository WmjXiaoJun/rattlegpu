//! WGSL entry-point interface and resource-binding validation.
//!
//! This layer sits on top of the syntax-only [`crate::wgsl_parser`] AST. It
//! extracts, for every `@vertex` / `@fragment` / `@compute` function, the
//! stage inputs and outputs (`@location`, `@builtin`, `@interpolate`,
//! `@invariant`, `@blend_src`), the compute `@workgroup_size`, and the module
//! scope resource bindings (`@group` / `@binding`), and validates the
//! stage-interface rules of the WGSL specification that can be checked from a
//! single module without a full type checker or naga IR:
//!
//! * WGSL §13.2 entry point declaration;
//! * WGSL §13.3.1 inter-stage input and output interface (built-ins, user
//!   defined IO, input-output locations, interpolation);
//! * WGSL §13.3.2 resource interface (both `@group` and `@binding` on every
//!   resource variable, unique `(group, binding)` pairs);
//! * WGSL §12.2 / §12.3 / §12.4 / §12.7 / §12.9 / §12.10 / §12.11 / §12.15 /
//!   §12.16 attribute argument and placement rules for the attributes above;
//! * WebGPU device limits that constrain the interface: `max_bind_groups`,
//!   `max_bindings_per_bind_group`, `max_vertex_attributes`,
//!   `max_inter_stage_shader_variables`, `max_color_attachments`,
//!   `max_compute_workgroup_size_{x,y,z}` and
//!   `max_compute_invocations_per_workgroup`.
//!
//! The wgpu-core stage checks in `wgpu-core/src/validation.rs`
//! (`check_stage`, pinned commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`)
//! were used as the reference for the limit semantics: inter-stage locations
//! are bounded by `max_inter_stage_shader_variables` for vertex outputs and
//! fragment inputs, fragment output locations by `max_color_attachments`, and
//! the compute workgroup dimensions are checked per dimension and by total
//! invocations.
//!
//! # Public API
//!
//! * [`validate_shader_interface`] is the entry point: it parses the module
//!   AST into a [`ShaderInterface`] or returns the first [`InterfaceError`].
//! * [`ShaderInterface`] holds the [`EntryPointInterface`] values (in module
//!   item order) and the [`BindingInterface`] values (in module item order).
//! * [`EntryPointInterface`] holds the resolved inputs and outputs as
//!   [`StageIo`] values and the resolved `[x, y, z]` compute workgroup size.
//! * [`validate_inter_stage`] matches a validated vertex entry point against a
//!   validated fragment entry point by `@location`; see also
//!   [`ShaderInterface::validate_vertex_fragment`].
//! * [`InterfaceValidationContext`] carries the device [`Limits`] and an
//!   optional `check_limits` switch (default `true`).
//! * [`InterfaceError`] is `{ kind, message, span }`; `span` is a byte span
//!   into the original source, so [`InterfaceError::position`] gives a 1-based
//!   line/column.
//!
//! # Validation performed
//!
//! ## Entry points and stage attributes
//!
//! * A function with a `@vertex`, `@fragment` or `@compute` attribute is an
//!   entry point. The stage attributes take no arguments and at most one may
//!   be present ([`InterfaceErrorKind::MultipleStageAttributes`],
//!   [`InterfaceErrorKind::InvalidAttribute`]).
//! * Entry point names must be unique across the module
//!   ([`InterfaceErrorKind::DuplicateEntryPointName`]). Non-entry helper
//!   functions are not name-resolved; a helper with a stage-IO attribute on a
//!   parameter or return type is rejected because IO attributes may only be
//!   applied to an entry point parameter/return type or a struct member
//!   ([`InterfaceErrorKind::IoAttributeOnNonEntryPoint`]).
//! * A function that is not an entry point may not carry `@workgroup_size`
//!   ([`InterfaceErrorKind::WorkgroupSizeNotAllowed`]).
//! * A compute entry point must have `@workgroup_size`, may not have a return
//!   type ([`InterfaceErrorKind::ComputeMustNotReturn`]) and may not declare
//!   user-defined (`@location`) inputs ([`InterfaceErrorKind::ComputeUserDefinedIo`]).
//! * A vertex entry point must have a return type
//!   ([`InterfaceErrorKind::MissingVertexReturn`]) and must return a
//!   `@builtin(position)` output ([`InterfaceErrorKind::MissingVertexPosition`]).
//! * A fragment entry point may omit its return type (a fragment shader that
//!   only writes storage or discards is valid).
//!
//! ## Inputs and outputs
//!
//! * A parameter or the return value is either a leaf IO value with exactly
//!   one of `@location` / `@builtin`, or a structure type whose members each
//!   have exactly one of `@location` / `@builtin`. A structure passed as IO
//!   may not carry `@location` / `@builtin` itself, and an IO structure may
//!   not contain another structure member (WGSL: "structures with user-defined
//!   IO cannot be nested") — [`InterfaceErrorKind::NestedIoStruct`].
//! * `@location` must be a non-negative `i32`/`u32` constant expression
//!   (§12.11). The following are evaluated: integer literals, `const` and
//!   `override` identifiers, `-`, `~`, `+`, `-`, `*`, `/`, `%`, `<<`, `>>`,
//!   `&`, `|`, `^`, and parentheses. The declared `i32`/`u32` type of a
//!   `const`/`override` sets the expression's concrete type; an `override`
//!   without an initializer cannot be evaluated. General WGSL const-evaluation
//!   (abstract-numeric materialization rules, casts, constructors, builtin
//!   calls) is out of scope for this layer.
//! * A user-defined value must have a numeric scalar or numeric vector type
//!   (§13.3.1.2): `bool`, matrices, arrays, atomics, pointers and structures
//!   are rejected with [`InterfaceErrorKind::InvalidIoType`]. Type aliases are
//!   expanded (with a depth guard, [`MAX_ALIAS_DEPTH`]).
//! * Built-ins are checked against the WGSL §13.3.1.1 table for the entry
//!   point's stage and direction, including the exact expected type. A
//!   duplicate built-in in the same direction is rejected
//!   ([`InterfaceErrorKind::DuplicateBuiltin`]); the same built-in may appear
//!   once as an input and once as an output (for example `position`).
//! * Extension-gated built-ins — `primitive_index`, `clip_distances`,
//!   `global_invocation_index` / `workgroup_index` (`linear_indexing`) and
//!   the `subgroups` built-ins — are recognised by name and accepted only
//!   when the module has a matching `enable` directive (aliases such as
//!   `primitive-index` are accepted; see
//!   [`crate::wgsl_parser::canonical_extension_name`]). Without it they are
//!   rejected with [`InterfaceErrorKind::BuiltinRequiresExtension`].
//!   `clip_distances` must be declared as a fixed-size `array<f32, N>` with
//!   a positive constant `N`; the validated length is recorded in
//!   [`StageIoType::Array`] (otherwise
//!   [`InterfaceErrorKind::InvalidClipDistancesType`]). `primitive_index` is
//!   a fragment input gated by `enable primitive_index;`. The optional
//!   `depth_mode` second argument of `@builtin(frag_depth, ...)` is not
//!   supported.
//! * `@location` values must be unique among the inputs of one entry point, and
//!   among the outputs of one entry point (input and output location numbering
//!   is distinct). Duplicate `@location` members in *any* structure type are
//!   rejected as well (WGSL §13.3.1.3 applies to every structure type), except
//!   for the dual-source blending pair described below.
//! * Location bounds ([`InterfaceErrorKind::LocationLimitExceeded`]):
//!   * vertex inputs: `location < limits.max_vertex_attributes`;
//!   * vertex outputs and fragment inputs: `location <
//!     limits.max_inter_stage_shader_variables`;
//!   * fragment outputs: `location < limits.max_color_attachments`.
//!   The WebGPU count limit is also checked explicitly: the number of
//!   user-defined vertex outputs and the number of user-defined fragment
//!   inputs must not exceed `max_inter_stage_shader_variables`
//!   ([`InterfaceErrorKind::TooManyInterStageVariables`]). Built-ins are not
//!   counted. This count is checked *before* the per-location index bounds,
//!   so a shader with more locations than the limit reports the count error
//!   even when its highest location is also out of range.
//!
//! ## Interpolation, `@invariant` and `@blend_src`
//!
//! * `@interpolate(type[, sampling])` requires `@location` on the same
//!   declaration. The type is one of `perspective`, `linear`, `flat`; the
//!   sampling is one of `center`, `centroid`, `sample`, `first`, `either`.
//!   `flat` accepts only `first` / `either` sampling (default `first`);
//!   `perspective` and `linear` accept only `center` / `centroid` / `sample`
//!   (default `center`).
//! * Interpolation is *significant* only on user-defined vertex outputs and
//!   fragment inputs (§12.9). On those values the effective interpolation is
//!   recorded in [`StageIo::interpolation`]:
//!   * floating-point scalar/vector: explicit attribute, otherwise
//!     `perspective` + `center`;
//!   * integer scalar/vector: the attribute is required and its type must be
//!     `flat` ([`InterfaceErrorKind::InterpolationMissing`],
//!     [`InterfaceErrorKind::InvalidInterpolation`]).
//!   On vertex inputs and fragment outputs `@interpolate` is parsed and
//!   syntax-checked but has no effect ([`StageIo::interpolation`] is `None`),
//!   as the specification states the attribute is "only significant" there.
//! * `@invariant` takes no arguments and may only be applied to
//!   `@builtin(position)` (§12.10); otherwise
//!   [`InterfaceErrorKind::InvariantNotAllowed`]. It is recorded on the
//!   [`StageIo`] of a vertex output or fragment input position.
//! * `@blend_src(0|1)` is accepted only on a fragment output structure member
//!   that also has `@location` (§12.3, §13.3.1.3). If a structure has any
//!   `@blend_src` member, its `@location` members must be exactly the
//!   dual-source pair: two members at `@location(0)` with `@blend_src(0)` and
//!   `@blend_src(1)` and the same type; otherwise
//!   [`InterfaceErrorKind::DualSourceBlendingMismatch`]. The pair is allowed to
//!   share `@location(0)`.
//!
//! ## Workgroup size
//!
//! `@workgroup_size(x[, y[, z]])` is accepted only on compute entry points,
//! where it is required. Arguments default to `1`; each must evaluate to a
//! positive integer constant expression of the same concrete type (`i32` or
//! `u32`; abstract integers adopt the concrete type, mixing `i32` and `u32`
//! is rejected). With `check_limits` enabled, each dimension is compared to
//! `max_compute_workgroup_size_{x,y,z}` and the saturation-safe product of the
//! three dimensions to `max_compute_invocations_per_workgroup`. The resolved
//! size is exposed as [`EntryPointInterface::workgroup_size`] for compute
//! entry points and `None` for vertex/fragment entry points.
//!
//! ## Resource bindings
//!
//! A module-scope `var` is a resource variable when it is declared in the
//! `uniform` or `storage` address space, has a texture or sampler type, or is
//! a `binding_array`. Every resource variable must have both `@group` and
//! `@binding`, each a non-negative `i32`/`u32` constant expression
//! ([`InterfaceErrorKind::MissingResourceBinding`]). A non-resource module
//! variable (`private`, `workgroup`, ...) may not carry `@group` / `@binding`
//! ([`InterfaceErrorKind::BindingOnNonResource`]). Two resource variables may
//! not share the same `(group, binding)` pair
//! ([`InterfaceErrorKind::DuplicateBinding`]). With `check_limits`, `group <
//! max_bind_groups` and `binding < max_bindings_per_bind_group`. The
//! [`BindingInterface`] result records the name, pair, [`ResourceClass`],
//! address space, access mode and declared type. Static use by a particular
//! entry point and binding-type/pipeline-layout compatibility are not modelled.
//!
//! ## Inter-stage matching
//!
//! [`validate_inter_stage`] checks every user-defined fragment input against
//! the vertex outputs by `@location`: the location must be provided
//! ([`InterfaceErrorKind::MissingVertexOutput`]); the interpolation (kind and
//! sampling) must match
//! ([`InterfaceErrorKind::InterStageInterpolationMismatch`]); and the resolved
//! scalar/vector type must be identical
//! ([`InterfaceErrorKind::InterStageTypeMismatch`]). Extra vertex outputs that
//! the fragment shader does not read are allowed. Built-in matching (`position`,
//! `front_facing`, `sample_index`, `sample_mask`) is fixed by the built-in
//! table and the vertex-position requirement, so it needs no separate check.
//!
//! # Validation order
//!
//! 1. Every `struct` declaration in module order: member attribute syntax,
//!    location types, `@interpolate` syntax, `@invariant`, `@blend_src` and
//!    dual-source shape, and duplicate `@location` members.
//! 2. Entry points in module order: stage-attribute count; duplicate entry
//!    point name; `@workgroup_size`; input parameters left to right (structure
//!    members in declaration order); input duplicate checks; input count and
//!    location bounds; output collection (compute return type rejection,
//!    vertex missing return); output duplicate checks; output count and
//!    location bounds; vertex `position` requirement.
//! 3. Resource bindings in module order. For each module-scope variable:
//!    classify resource / non-resource, check attribute syntax and required
//!    attributes, check the `(group, binding)` pair against earlier bindings,
//!    then the group/binding device limits.
//! 4. [`validate_inter_stage`] is a separate post-validation step.
//!
//! # Deviations and omissions
//!
//! * **Not a full WGSL validator.** Function bodies are not inspected: no
//!   type checking, no control-flow/uniformity analysis, no const-expression
//!   evaluation beyond the small integer subset described above, no duplicate
//!   declaration detection beyond entry point names and IO/binding rules, no
//!   `@must_use`, `@diagnostic`, `@subgroup_size`, `@align`, `@size`, `@id`
//!   validation. The parser is syntax-only, so modules that are semantically
//!   invalid elsewhere may reach this layer.
//! * **Alias resolution** expands `alias` chains (to structures, scalars,
//!   vectors, or built-in types) with [`MAX_ALIAS_DEPTH`]; duplicate
//!   declarations are not diagnosed, the first matching `alias`/`struct` in
//!   module order wins, and alias cycles are reported only when the alias is
//!   used by a checked declaration.
//! * **Const evaluation** covers the integer expression subset listed above.
//!   `override` identifiers use their default initializer; there is no way to
//!   supply pipeline override values, so pipeline-time workgroup-size limits
//!   are not re-evaluated. Shifts/bitwise operators follow simple Rust
//!   `i64`/`u32` semantics rather than the full WGSL abstract-numeric rules.
//! * **Extensions**: `enable` / `requires` / `diagnostic` module directives
//!   are parsed and semantically validated (see [`crate::wgsl_semantics`]);
//!   this layer consults the module's `enable` directives to gate
//!   extension-only built-ins. Extension scalar types (`f16`, `f64`, `i64`,
//!   `u64`) are treated as numeric whether or not the matching extension is
//!   enabled (scalar-type gating is deliberately not enforced). Other
//!   enable-extensions (`dual_source_blending`, `f16`, `f64`, ...) do not
//!   change interface validation in this slice: for example `@blend_src` is
//!   not gated on `enable dual_source_blending;`. The pipeline-level
//!   "previous stage writes primitive index" rule and feature gating are
//!   omitted. `clip_distances` is accepted as a vertex output of type
//!   `array<f32, N>` when enabled, but no `max_clip_distances` limit is
//!   checked. `cull_distance`, `point_coord` and `@subgroup_size` remain out
//!   of this layer's table.
//! * **Vertex input locations** are checked against `max_vertex_attributes`
//!   as a necessary condition. Upstream wgpu-core applies that limit to the
//!   pipeline's vertex-buffer attributes (and counts decoded attributes to the
//!   same limit), which needs the vertex state and is handled by
//!   [`crate::vertex`].
//! * **Inter-stage limit deductions** for point-list topology and
//!   `clip_distances` are not modelled (neither is in this slice); the limits
//!   are the plain device limits.
//! * **Per-entry-point resource usage** is not tracked: all resource variables
//!   in the module are validated and returned in [`ShaderInterface::bindings`].
//!   Binding-type/pipeline-layout compatibility, per-stage resource count
//!   limits, dynamic offsets, `max_bindings_per_bind_group` counting and
//!   `max_non_sampler_bindings` belong to [`crate::pipeline_layout`] /
//!   [`crate::bind_group`].
//! * **Workgroup storage size** (`max_compute_workgroup_storage_size`) needs
//!   type layout sizes and is not computed here. Neither are the mesh/task
//!   stage limits.
//! * **Attribute placement** on non-IO declarations (for example `@location`
//!   on a variable), attributes on statements/blocks, and attributes on
//!   structure declarations themselves are not validated. Attributes other
//!   than the IO / stage / binding / `@workgroup_size` set are ignored on IO
//!   declarations.
//! * **Inter-stage matching** checks user-defined locations only. It does not
//!   check `invariant` (wgpu-core only warns for equal/not-equal depth compare
//!   without `@invariant`), dual-source blending support, depth-attachment
//!   presence for `frag_depth`, or per-primitive / mesh / task / ray-tracing
//!   interfaces.
//! * `@interpolate` on vertex inputs and fragment outputs is accepted and
//!   ignored as "not significant" per §12.9; a stricter reading of some
//!   implementations would reject it.
//! * Error order follows the list above, which is this port's order rather
//!   than an upstream function's order. wgpu-core's combined workgroup
//!   `LimitExceeded` is split into per-dimension and total-invocation errors.
//! * Error messages are diagnostic strings, not `Display` implementations;
//!   like the parser errors this type does not implement `std::error::Error`.
//!
//! # Rattle
//!
//! This file is written for the Rattle Rust dialect: no closures, no iterator
//! adapters, no `unsafe`, no `format!`, no `unwrap`/`expect`/`panic!`, and no
//! `HashMap`/`HashSet` (all lookups are linear scans). `Vec`, `String`,
//! `Option` and recursion with an explicit depth guard are used; all loops are
//! plain `while` loops with explicit indexing.
//!
//! # Example
//!
//! ```
//! use wgpu_rattle::wgsl_interface::{
//!     validate_shader_interface, Builtin, InterfaceValidationContext,
//! };
//! use wgpu_rattle::wgsl_parser::parse_module;
//!
//! let source = r#"
//! struct VertexOut {
//!     @builtin(position) position: vec4<f32>,
//!     @location(0) color: vec4<f32>,
//! }
//! @vertex fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
//!     return VertexOut(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(1.0, 1.0, 1.0, 1.0));
//! }
//! @fragment fn fs(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> {
//!     return color;
//! }
//! "#;
//! let module = parse_module(source).unwrap();
//! let interface = validate_shader_interface(&module, &InterfaceValidationContext::default()).unwrap();
//! assert_eq!(interface.entry_points.len(), 2);
//! assert_eq!(interface.entry_points[0].outputs[0].builtin, Some(Builtin::Position));
//! assert!(interface.validate_vertex_fragment("vs", "fs").is_ok());
//! ```

use crate::limits::Limits;
use crate::wgsl_lexer::{Number, SourcePosition, Span};
use crate::wgsl_parser::{
    find_attribute, AliasDecl, Attribute, BinaryOp, Expr, ExprKind, FunctionDecl, Literal, Module,
    ModuleItem, Scalar, ShaderStage, StructDecl, Type, TypeKind, UnaryOp, VarDecl,
};

/// Maximum number of type-alias expansions followed while resolving one type.
///
/// An alias chain longer than this, or an alias cycle, is reported as
/// [`InterfaceErrorKind::AliasCycle`].
pub const MAX_ALIAS_DEPTH: usize = 32;

/// Maximum depth of `const` / `override` identifier references followed while
/// evaluating a constant integer expression.
pub const MAX_CONST_DEPTH: usize = 32;

/// The IO attributes interpreted by this module.
const IO_ATTRIBUTE_NAMES: [&str; 5] = ["location", "builtin", "interpolate", "invariant", "blend_src"];

// ===========================================================================
// Small value types
// ===========================================================================

/// Direction of an entry-point value: stage input or stage output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IoDirection {
    Input,
    Output,
}

impl IoDirection {
    /// `"input"` or `"output"`.
    pub fn as_str(self) -> &'static str {
        match self {
            IoDirection::Input => "input",
            IoDirection::Output => "output",
        }
    }
}

/// The resolved type of a stage input or output value.
///
/// User-defined IO values are numeric scalars or vectors. Built-ins are
/// scalars/vectors except for `clip_distances`, whose type is
/// `array<f32, N>`; that shape is represented by [`StageIoType::Array`] when
/// the `clip_distances` extension is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StageIoType {
    /// A scalar: `f32`, `i32`, `u32`, `bool`, ...
    Scalar(Scalar),
    /// `vec2<T>`, `vec3<T>` or `vec4<T>`.
    Vector {
        /// Number of components (2, 3 or 4).
        size: u8,
        /// Element scalar type.
        scalar: Scalar,
    },
    /// `array<f32, N>` — only produced for `@builtin(clip_distances)` when the
    /// `clip_distances` extension is enabled. `count` is the evaluated
    /// positive constant array length.
    Array {
        /// Element scalar type (always `f32` for `clip_distances`).
        element: Scalar,
        /// Positive constant number of elements.
        count: u32,
    },
}

impl StageIoType {
    /// The element scalar type.
    pub fn scalar(self) -> Scalar {
        match self {
            StageIoType::Scalar(scalar) => scalar,
            StageIoType::Vector { scalar, .. } => scalar,
            StageIoType::Array { element, .. } => element,
        }
    }

    /// Number of components (1 for a scalar and for an array value).
    pub fn component_count(self) -> u8 {
        match self {
            StageIoType::Scalar(_) => 1,
            StageIoType::Vector { size, .. } => size,
            StageIoType::Array { .. } => 1,
        }
    }

    /// Whether this is a numeric scalar, numeric vector or numeric array type
    /// (`bool` is not numeric).
    pub fn is_numeric(self) -> bool {
        match self.scalar() {
            Scalar::Bool => false,
            _ => true,
        }
    }

    /// Whether the element type is a floating-point scalar.
    pub fn is_float(self) -> bool {
        match self.scalar() {
            Scalar::F32 | Scalar::F16 | Scalar::F64 => true,
            _ => false,
        }
    }

    /// Whether the element type is an integer scalar.
    pub fn is_integer(self) -> bool {
        match self {
            StageIoType::Array { .. } => return false,
            _ => {}
        }
        match self.scalar() {
            Scalar::I32 | Scalar::U32 | Scalar::I64 | Scalar::U64 => true,
            _ => false,
        }
    }

    /// The WGSL spelling of the type, for diagnostics (`f32`, `vec4<f32>`,
    /// `array<f32, 8>`).
    pub fn describe(self) -> String {
        let scalar = self.scalar();
        match self {
            StageIoType::Scalar(_) => copy_text(scalar.as_str()),
            StageIoType::Vector { size, .. } => {
                let mut out = String::new();
                out.push_str("vec");
                push_u64(&mut out, size as u64);
                out.push('<');
                out.push_str(scalar.as_str());
                out.push('>');
                out
            }
            StageIoType::Array { count, .. } => {
                let mut out = String::new();
                out.push_str("array<");
                out.push_str(scalar.as_str());
                out.push_str(", ");
                push_u64(&mut out, count as u64);
                out.push('>');
                out
            }
        }
    }
}

/// The interpolation type of `@interpolate(type[, sampling])`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InterpolationType {
    Perspective,
    Linear,
    Flat,
}

impl InterpolationType {
    /// The WGSL spelling (`perspective`, `linear`, `flat`).
    pub fn as_str(self) -> &'static str {
        match self {
            InterpolationType::Perspective => "perspective",
            InterpolationType::Linear => "linear",
            InterpolationType::Flat => "flat",
        }
    }

    /// Parse an interpolation type name.
    pub fn from_name(name: &str) -> Option<InterpolationType> {
        if name == "perspective" {
            Some(InterpolationType::Perspective)
        } else if name == "linear" {
            Some(InterpolationType::Linear)
        } else if name == "flat" {
            Some(InterpolationType::Flat)
        } else {
            None
        }
    }
}

/// The sampling of `@interpolate(type[, sampling])`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InterpolationSampling {
    Center,
    Centroid,
    Sample,
    First,
    Either,
}

impl InterpolationSampling {
    /// The WGSL spelling (`center`, `centroid`, `sample`, `first`, `either`).
    pub fn as_str(self) -> &'static str {
        match self {
            InterpolationSampling::Center => "center",
            InterpolationSampling::Centroid => "centroid",
            InterpolationSampling::Sample => "sample",
            InterpolationSampling::First => "first",
            InterpolationSampling::Either => "either",
        }
    }

    /// Parse an interpolation sampling name.
    pub fn from_name(name: &str) -> Option<InterpolationSampling> {
        if name == "center" {
            Some(InterpolationSampling::Center)
        } else if name == "centroid" {
            Some(InterpolationSampling::Centroid)
        } else if name == "sample" {
            Some(InterpolationSampling::Sample)
        } else if name == "first" {
            Some(InterpolationSampling::First)
        } else if name == "either" {
            Some(InterpolationSampling::Either)
        } else {
            None
        }
    }
}

/// The effective interpolation of a user-defined varying.
///
/// This is a fully defaulted `(type, sampling)` pair: for example an
/// unannotated `f32` vertex output is `perspective` + `center`, and
/// `@interpolate(flat)` is `flat` + `first`. §13.3.1.4 requires the
/// interpolation properties of a fragment input to equal those of the vertex
/// output at the same location.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Interpolation {
    /// The interpolation type.
    pub kind: InterpolationType,
    /// The interpolation sampling.
    pub sampling: InterpolationSampling,
}

impl Interpolation {
    /// `perspective` + `center`, the default for floating-point varyings.
    pub fn perspective_center() -> Interpolation {
        Interpolation {
            kind: InterpolationType::Perspective,
            sampling: InterpolationSampling::Center,
        }
    }
}

/// The WGSL built-in values recognised by this module.
///
/// The core built-ins of the WGSL §13.3.1.1 table are available with the
/// stage/direction/type returned by [`Builtin::allowed_in`], [`Builtin::ty`]
/// and [`Builtin::required_extension`]. A built-in with a required extension
/// (`primitive_index`, `clip_distances`, the `linear_indexing` pair
/// `global_invocation_index` / `workgroup_index`, and the `subgroups`
/// built-ins) is accepted only when the module has a matching `enable`
/// directive; otherwise [`validate_shader_interface`] reports
/// [`InterfaceErrorKind::BuiltinRequiresExtension`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Builtin {
    /// `vertex_index`: vertex input, `u32`.
    VertexIndex,
    /// `instance_index`: vertex input, `u32`.
    InstanceIndex,
    /// `position`: vertex output and fragment input, `vec4<f32>`.
    Position,
    /// `front_facing`: fragment input, `bool`.
    FrontFacing,
    /// `frag_depth`: fragment output, `f32`.
    FragDepth,
    /// `primitive_index`: fragment input, `u32` (requires `enable primitive_index`).
    PrimitiveIndex,
    /// `sample_index`: fragment input, `u32`.
    SampleIndex,
    /// `sample_mask`: fragment input and fragment output, `u32`.
    SampleMask,
    /// `local_invocation_id`: compute input, `vec3<u32>`.
    LocalInvocationId,
    /// `local_invocation_index`: compute input, `u32`.
    LocalInvocationIndex,
    /// `global_invocation_id`: compute input, `vec3<u32>`.
    GlobalInvocationId,
    /// `workgroup_id`: compute input, `vec3<u32>`.
    WorkgroupId,
    /// `num_workgroups`: compute input, `vec3<u32>`.
    NumWorkgroups,
    /// `clip_distances`: vertex output, `array<f32, N>` (extension only).
    ClipDistances,
    /// `global_invocation_index`: compute input, `u32` (extension only).
    GlobalInvocationIndex,
    /// `workgroup_index`: compute input, `u32` (extension only).
    WorkgroupIndex,
    /// `subgroup_invocation_id`: compute/fragment input, `u32` (extension only).
    SubgroupInvocationId,
    /// `subgroup_size`: compute/fragment input, `u32` (extension only).
    SubgroupSize,
    /// `subgroup_id`: compute input, `u32` (extension only).
    SubgroupId,
    /// `num_subgroups`: compute input, `u32` (extension only).
    NumSubgroups,
}

impl Builtin {
    /// The WGSL spelling of this built-in value name.
    pub fn as_str(self) -> &'static str {
        match self {
            Builtin::VertexIndex => "vertex_index",
            Builtin::InstanceIndex => "instance_index",
            Builtin::Position => "position",
            Builtin::FrontFacing => "front_facing",
            Builtin::FragDepth => "frag_depth",
            Builtin::PrimitiveIndex => "primitive_index",
            Builtin::SampleIndex => "sample_index",
            Builtin::SampleMask => "sample_mask",
            Builtin::LocalInvocationId => "local_invocation_id",
            Builtin::LocalInvocationIndex => "local_invocation_index",
            Builtin::GlobalInvocationId => "global_invocation_id",
            Builtin::WorkgroupId => "workgroup_id",
            Builtin::NumWorkgroups => "num_workgroups",
            Builtin::ClipDistances => "clip_distances",
            Builtin::GlobalInvocationIndex => "global_invocation_index",
            Builtin::WorkgroupIndex => "workgroup_index",
            Builtin::SubgroupInvocationId => "subgroup_invocation_id",
            Builtin::SubgroupSize => "subgroup_size",
            Builtin::SubgroupId => "subgroup_id",
            Builtin::NumSubgroups => "num_subgroups",
        }
    }

    /// Map a built-in value name token to its [`Builtin`], if recognised.
    pub fn from_name(name: &str) -> Option<Builtin> {
        if name == "vertex_index" {
            Some(Builtin::VertexIndex)
        } else if name == "instance_index" {
            Some(Builtin::InstanceIndex)
        } else if name == "position" {
            Some(Builtin::Position)
        } else if name == "front_facing" {
            Some(Builtin::FrontFacing)
        } else if name == "frag_depth" {
            Some(Builtin::FragDepth)
        } else if name == "primitive_index" {
            Some(Builtin::PrimitiveIndex)
        } else if name == "sample_index" {
            Some(Builtin::SampleIndex)
        } else if name == "sample_mask" {
            Some(Builtin::SampleMask)
        } else if name == "local_invocation_id" {
            Some(Builtin::LocalInvocationId)
        } else if name == "local_invocation_index" {
            Some(Builtin::LocalInvocationIndex)
        } else if name == "global_invocation_id" {
            Some(Builtin::GlobalInvocationId)
        } else if name == "workgroup_id" {
            Some(Builtin::WorkgroupId)
        } else if name == "num_workgroups" {
            Some(Builtin::NumWorkgroups)
        } else if name == "clip_distances" {
            Some(Builtin::ClipDistances)
        } else if name == "global_invocation_index" {
            Some(Builtin::GlobalInvocationIndex)
        } else if name == "workgroup_index" {
            Some(Builtin::WorkgroupIndex)
        } else if name == "subgroup_invocation_id" {
            Some(Builtin::SubgroupInvocationId)
        } else if name == "subgroup_size" {
            Some(Builtin::SubgroupSize)
        } else if name == "subgroup_id" {
            Some(Builtin::SubgroupId)
        } else if name == "num_subgroups" {
            Some(Builtin::NumSubgroups)
        } else {
            None
        }
    }

    /// The language extension required by a non-core built-in, if any.
    ///
    /// `None` means the built-in is part of the core WGSL built-in table used
    /// here. A built-in with a required extension is accepted by
    /// [`validate_shader_interface`] only when the module enables that
    /// extension with an `enable` directive (aliases accepted); otherwise the
    /// error is [`InterfaceErrorKind::BuiltinRequiresExtension`].
    ///
    /// The table is shared with the semantic layer through
    /// [`crate::wgsl_parser::builtin_required_extension`].
    pub fn required_extension(self) -> Option<&'static str> {
        crate::wgsl_parser::builtin_required_extension(self.as_str())
    }

    /// Whether this built-in is available without a language extension.
    pub fn is_core(self) -> bool {
        match self.required_extension() {
            Some(_) => false,
            None => true,
        }
    }

    /// Whether this built-in is an input or output of `stage` in the given
    /// `direction`, per the WGSL §13.3.1.1 table.
    ///
    /// This reflects the full table (including extension-gated entries);
    /// [`validate_shader_interface`] additionally requires the matching
    /// `enable` directive for extension entries.
    pub fn allowed_in(self, stage: ShaderStage, direction: IoDirection) -> bool {
        match (self, stage, direction) {
            (Builtin::VertexIndex, ShaderStage::Vertex, IoDirection::Input) => true,
            (Builtin::InstanceIndex, ShaderStage::Vertex, IoDirection::Input) => true,
            (Builtin::Position, ShaderStage::Vertex, IoDirection::Output) => true,
            (Builtin::Position, ShaderStage::Fragment, IoDirection::Input) => true,
            (Builtin::FrontFacing, ShaderStage::Fragment, IoDirection::Input) => true,
            (Builtin::FragDepth, ShaderStage::Fragment, IoDirection::Output) => true,
            (Builtin::PrimitiveIndex, ShaderStage::Fragment, IoDirection::Input) => true,
            (Builtin::SampleIndex, ShaderStage::Fragment, IoDirection::Input) => true,
            (Builtin::SampleMask, ShaderStage::Fragment, IoDirection::Input) => true,
            (Builtin::SampleMask, ShaderStage::Fragment, IoDirection::Output) => true,
            (Builtin::LocalInvocationId, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::LocalInvocationIndex, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::GlobalInvocationId, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::WorkgroupId, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::NumWorkgroups, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::ClipDistances, ShaderStage::Vertex, IoDirection::Output) => true,
            (Builtin::GlobalInvocationIndex, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::WorkgroupIndex, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::SubgroupInvocationId, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::SubgroupInvocationId, ShaderStage::Fragment, IoDirection::Input) => true,
            (Builtin::SubgroupSize, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::SubgroupSize, ShaderStage::Fragment, IoDirection::Input) => true,
            (Builtin::SubgroupId, ShaderStage::Compute, IoDirection::Input) => true,
            (Builtin::NumSubgroups, ShaderStage::Compute, IoDirection::Input) => true,
            _ => false,
        }
    }

    /// The expected WGSL type of this built-in.
    ///
    /// Returns `None` only for `clip_distances`: its `array<f32, N>` type
    /// depends on the declaration's constant array length and is validated
    /// separately (it is accepted only when `enable clip_distances;` is
    /// present and the declared type is a fixed-size `array<f32, N>` with a
    /// positive constant `N`).
    pub fn ty(self) -> Option<StageIoType> {
        match self {
            Builtin::Position => Some(StageIoType::Vector {
                size: 4,
                scalar: Scalar::F32,
            }),
            Builtin::FrontFacing => Some(StageIoType::Scalar(Scalar::Bool)),
            Builtin::FragDepth => Some(StageIoType::Scalar(Scalar::F32)),
            Builtin::VertexIndex
            | Builtin::InstanceIndex
            | Builtin::PrimitiveIndex
            | Builtin::SampleIndex
            | Builtin::SampleMask
            | Builtin::LocalInvocationIndex
            | Builtin::GlobalInvocationIndex
            | Builtin::WorkgroupIndex
            | Builtin::SubgroupInvocationId
            | Builtin::SubgroupSize
            | Builtin::SubgroupId
            | Builtin::NumSubgroups => Some(StageIoType::Scalar(Scalar::U32)),
            Builtin::LocalInvocationId
            | Builtin::GlobalInvocationId
            | Builtin::WorkgroupId
            | Builtin::NumWorkgroups => Some(StageIoType::Vector {
                size: 3,
                scalar: Scalar::U32,
            }),
            Builtin::ClipDistances => None,
        }
    }
}

/// The resource kind of a module-scope variable with a binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceClass {
    /// `var<uniform>`.
    UniformBuffer,
    /// `var<storage>`, `read` or `read_write`.
    StorageBuffer,
    /// A sampled, multisampled, depth or storage texture type (`texture_*`).
    Texture,
    /// `sampler` or `sampler_comparison`.
    Sampler,
    /// `binding_array<T, N>`.
    BindingArray,
    /// A handle-address-space variable whose type is not classified above.
    Other,
}

impl ResourceClass {
    /// Short spelling for diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            ResourceClass::UniformBuffer => "uniform buffer",
            ResourceClass::StorageBuffer => "storage buffer",
            ResourceClass::Texture => "texture",
            ResourceClass::Sampler => "sampler",
            ResourceClass::BindingArray => "binding array",
            ResourceClass::Other => "resource",
        }
    }
}

// ===========================================================================
// Extracted interface model
// ===========================================================================

/// One validated stage input or output value.
///
/// Leaf IO values are flattened out of IO structures and IO structure members
/// are flattened into the entry point's `inputs` / `outputs` list.
#[derive(Clone, Debug, PartialEq)]
pub struct StageIo {
    /// Source-level name path: a parameter name for a direct input, a
    /// `parameter.member` path for an input structure member, `"return"` for a
    /// direct result, and the member name for an output structure member.
    pub name: String,
    /// The `@location` value, if this is user-defined IO. Mutually exclusive
    /// with `builtin`.
    pub location: Option<u32>,
    /// The built-in value, if this is a built-in IO. Mutually exclusive with
    /// `location`.
    pub builtin: Option<Builtin>,
    /// The resolved scalar/vector type.
    pub ty: StageIoType,
    /// The effective interpolation for user-defined vertex outputs and
    /// fragment inputs; `None` for built-ins and for vertex inputs / fragment
    /// outputs (where `@interpolate` has no effect).
    pub interpolation: Option<Interpolation>,
    /// Whether `@invariant` was applied (only valid on `@builtin(position)`).
    pub invariant: bool,
    /// The `@blend_src` index (`0` or `1`) of a fragment output, if present.
    pub blend_src: Option<u32>,
    /// Span of the parameter, result type or structure member declaration.
    pub span: Span,
}

impl StageIo {
    /// Whether this IO is user-defined (`@location`).
    pub fn is_user_defined(&self) -> bool {
        match self.location {
            Some(_) => true,
            None => false,
        }
    }

    /// Whether this IO is a built-in value.
    pub fn is_builtin(&self) -> bool {
        match self.builtin {
            Some(_) => true,
            None => false,
        }
    }
}

/// The validated interface of one `@vertex` / `@fragment` / `@compute` entry
/// point.
#[derive(Clone, Debug, PartialEq)]
pub struct EntryPointInterface {
    /// The function name.
    pub name: String,
    /// The shader stage from the entry point's stage attribute.
    pub stage: ShaderStage,
    /// Resolved `[x, y, z]` workgroup size: `Some` for compute entry points
    /// (which require `@workgroup_size`), `None` for vertex/fragment entries.
    pub workgroup_size: Option<[u32; 3]>,
    /// Flattened stage inputs in parameter / structure-member order.
    pub inputs: Vec<StageIo>,
    /// Flattened stage outputs in result / structure-member order.
    pub outputs: Vec<StageIo>,
    /// Index of the entry point function in [`Module::items`].
    pub function_index: usize,
    /// Span of the whole function declaration.
    pub span: Span,
}

impl EntryPointInterface {
    /// The input at `@location(location)`, if any.
    pub fn input_at_location(&self, location: u32) -> Option<&StageIo> {
        let mut i = 0;
        while i < self.inputs.len() {
            if self.inputs[i].location == Some(location) {
                return Some(&self.inputs[i]);
            }
            i += 1;
        }
        None
    }

    /// The output at `@location(location)`, if any.
    pub fn output_at_location(&self, location: u32) -> Option<&StageIo> {
        let mut i = 0;
        while i < self.outputs.len() {
            if self.outputs[i].location == Some(location) {
                return Some(&self.outputs[i]);
            }
            i += 1;
        }
        None
    }

    /// The input carrying `builtin`, if any.
    pub fn input_builtin(&self, builtin: Builtin) -> Option<&StageIo> {
        let mut i = 0;
        while i < self.inputs.len() {
            if self.inputs[i].builtin == Some(builtin) {
                return Some(&self.inputs[i]);
            }
            i += 1;
        }
        None
    }

    /// The output carrying `builtin`, if any.
    pub fn output_builtin(&self, builtin: Builtin) -> Option<&StageIo> {
        let mut i = 0;
        while i < self.outputs.len() {
            if self.outputs[i].builtin == Some(builtin) {
                return Some(&self.outputs[i]);
            }
            i += 1;
        }
        None
    }
}

/// One validated module-scope resource binding (`@group` + `@binding`).
#[derive(Clone, Debug, PartialEq)]
pub struct BindingInterface {
    /// The variable name.
    pub name: String,
    /// The `@group` value.
    pub group: u32,
    /// The `@binding` value.
    pub binding: u32,
    /// The classified resource kind.
    pub class: ResourceClass,
    /// The declared address space (`uniform`, `storage`, `handle`, ...), if
    /// written as a `var<...>` template argument.
    pub address_space: Option<String>,
    /// The declared access mode (`read`, `read_write`), if written.
    pub access_mode: Option<String>,
    /// The declared WGSL type, if a type annotation is present. The parser
    /// permits a `var` without a type annotation; such a declaration is kept
    /// with `None` (a full type checker would reject it).
    pub ty: Option<Type>,
    /// Span of the `var` declaration.
    pub span: Span,
}

/// The extracted and validated interface of a WGSL module.
#[derive(Clone, Debug, PartialEq)]
pub struct ShaderInterface {
    /// Entry points in module item order.
    pub entry_points: Vec<EntryPointInterface>,
    /// Resource bindings in module item order.
    pub bindings: Vec<BindingInterface>,
    /// Span of the whole module (`0..source.len()`).
    pub span: Span,
}

impl ShaderInterface {
    /// Find an entry point by name and stage.
    pub fn entry_point(&self, name: &str, stage: ShaderStage) -> Option<&EntryPointInterface> {
        let mut i = 0;
        while i < self.entry_points.len() {
            if self.entry_points[i].name.as_str() == name && self.entry_points[i].stage == stage {
                return Some(&self.entry_points[i]);
            }
            i += 1;
        }
        None
    }

    /// All entry points of `stage`, in module item order.
    pub fn entry_points_for_stage(&self, stage: ShaderStage) -> Vec<&EntryPointInterface> {
        let mut out: Vec<&EntryPointInterface> = Vec::new();
        let mut i = 0;
        while i < self.entry_points.len() {
            if self.entry_points[i].stage == stage {
                out.push(&self.entry_points[i]);
            }
            i += 1;
        }
        out
    }

    /// Find the resource binding at `(group, binding)`.
    pub fn binding(&self, group: u32, binding: u32) -> Option<&BindingInterface> {
        let mut i = 0;
        while i < self.bindings.len() {
            if self.bindings[i].group == group && self.bindings[i].binding == binding {
                return Some(&self.bindings[i]);
            }
            i += 1;
        }
        None
    }

    /// Look up a vertex and a fragment entry point by name and run
    /// [`validate_inter_stage`].
    ///
    /// Returns [`InterfaceErrorKind::UnknownEntryPoint`] (with the module span)
    /// when a named entry point does not exist for the required stage.
    pub fn validate_vertex_fragment(
        &self,
        vertex_name: &str,
        fragment_name: &str,
    ) -> Result<(), InterfaceError> {
        let vertex = match self.entry_point(vertex_name, ShaderStage::Vertex) {
            Some(entry) => entry,
            None => {
                let mut message = String::new();
                message.push_str("no vertex entry point named `");
                message.push_str(vertex_name);
                message.push('`');
                return Err(InterfaceError::new(
                    InterfaceErrorKind::UnknownEntryPoint {
                        name: copy_text(vertex_name),
                        stage: ShaderStage::Vertex,
                    },
                    message.as_str(),
                    self.span,
                ));
            }
        };
        let fragment = match self.entry_point(fragment_name, ShaderStage::Fragment) {
            Some(entry) => entry,
            None => {
                let mut message = String::new();
                message.push_str("no fragment entry point named `");
                message.push_str(fragment_name);
                message.push('`');
                return Err(InterfaceError::new(
                    InterfaceErrorKind::UnknownEntryPoint {
                        name: copy_text(fragment_name),
                        stage: ShaderStage::Fragment,
                    },
                    message.as_str(),
                    self.span,
                ));
            }
        };
        validate_inter_stage(vertex, fragment)
    }
}

/// Device inputs for stage-interface validation.
///
/// `limits` supplies the WebGPU interface limits listed in the module
/// documentation. `check_limits` (default `true`) selects whether those device
/// limits are enforced; when `false`, only the WGSL well-formedness rules are
/// checked and the limit-dependent error kinds are unreachable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceValidationContext {
    /// Device limits used for location, binding and workgroup-size checks.
    pub limits: Limits,
    /// Enforce the `limits` fields. Defaults to `true`.
    pub check_limits: bool,
}

impl InterfaceValidationContext {
    /// A context with the given limits and limit checking enabled.
    pub fn new(limits: Limits) -> Self {
        InterfaceValidationContext {
            limits,
            check_limits: true,
        }
    }

    /// A context with the given limits but device-limit checks disabled.
    pub fn without_limit_checks(limits: Limits) -> Self {
        InterfaceValidationContext {
            limits,
            check_limits: false,
        }
    }
}

impl Default for InterfaceValidationContext {
    fn default() -> Self {
        InterfaceValidationContext {
            limits: Limits::defaults(),
            check_limits: true,
        }
    }
}

/// The category of an [`InterfaceError`].
///
/// Payload fields carry the values relevant to the diagnostic so callers can
/// match on them without parsing `message`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum InterfaceErrorKind {
    // ---- entry point structure ------------------------------------------
    /// A function carries more than one shader-stage attribute.
    MultipleStageAttributes,
    /// Two entry points share a name.
    DuplicateEntryPointName {
        /// The duplicated name.
        name: String,
    },
    /// A stage-IO attribute was applied to a non-entry-point function's
    /// parameter or return type.
    IoAttributeOnNonEntryPoint,
    /// A single declaration carries the same IO attribute more than once.
    DuplicateAttribute {
        /// The attribute name (without `@`).
        attribute: &'static str,
    },
    /// An attribute was malformed: wrong arity, non-name argument, negative
    /// or non-integer constant, bad interpolation token, ...
    InvalidAttribute {
        /// The attribute name (without `@`).
        attribute: &'static str,
    },

    // ---- input / output attributes and types ----------------------------
    /// An IO leaf has neither `@location` nor `@builtin`.
    MissingIoAttribute,
    /// An IO leaf has both `@location` and `@builtin`.
    MultipleIoAttributes,
    /// A `@location` value has a type that is not a numeric scalar/vector, or
    /// an IO structure carries `@location` / `@builtin` itself.
    InvalidIoType,
    /// A struct used as entry-point IO contains a structure-typed member.
    NestedIoStruct,
    /// `@builtin` names a value that is not in the built-in table.
    UnknownBuiltin {
        /// The unknown name.
        name: String,
    },
    /// The built-in exists but requires a language extension that the module
    /// does not enable with an `enable` directive.
    BuiltinRequiresExtension {
        /// The built-in.
        builtin: Builtin,
        /// The required extension name.
        extension: &'static str,
    },
    /// `@builtin(clip_distances)` does not have the required fixed-size
    /// `array<f32, N>` type with a positive constant length `N`.
    InvalidClipDistancesType,
    /// The built-in is not available for this stage and direction.
    BuiltinNotAvailable {
        /// The built-in.
        builtin: Builtin,
        /// The entry point stage.
        stage: ShaderStage,
        /// Whether it was declared as an input or an output.
        direction: IoDirection,
    },
    /// The declared type of a built-in does not match the built-in's type.
    InvalidBuiltinType {
        /// The built-in.
        builtin: Builtin,
        /// The type required by the built-in table.
        expected: StageIoType,
        /// The declared type.
        found: StageIoType,
    },

    // ---- interpolation / invariant / blend_src --------------------------
    /// `@interpolate` was used on a declaration without `@location`.
    InterpolateRequiresLocation,
    /// An integer vertex output or fragment input omits `@interpolate(flat)`.
    InterpolationMissing,
    /// An integer vertex output or fragment input uses a non-flat
    /// interpolation type.
    InvalidInterpolation,
    /// `@invariant` was applied to something other than `@builtin(position)`.
    InvariantNotAllowed,
    /// `@blend_src` was applied outside a fragment output structure member
    /// with `@location`.
    BlendSrcNotAllowed,
    /// A structure with `@blend_src` is not a valid dual-source pair.
    DualSourceBlendingMismatch,

    // ---- locations -------------------------------------------------------
    /// Duplicate `@location` in one IO set. `direction` is `None` for the
    /// module-wide structure-declaration check and `Some` for an entry point.
    DuplicateLocation {
        /// The duplicated location value.
        location: u32,
        /// The IO direction at an entry point, or `None` for a structure.
        direction: Option<IoDirection>,
    },
    /// Duplicate built-in in the same IO direction of an entry point.
    DuplicateBuiltin {
        /// The duplicated built-in.
        builtin: Builtin,
        /// The IO direction.
        direction: IoDirection,
    },
    /// A `@location` index is outside the limit for its stage/direction.
    LocationLimitExceeded {
        /// The entry point stage.
        stage: ShaderStage,
        /// The IO direction.
        direction: IoDirection,
        /// The offending location.
        location: u32,
        /// The applicable device limit.
        limit: u32,
    },
    /// The number of user-defined vertex outputs or fragment inputs exceeds
    /// `max_inter_stage_shader_variables`.
    TooManyInterStageVariables {
        /// The entry point stage (vertex or fragment).
        stage: ShaderStage,
        /// The IO direction.
        direction: IoDirection,
        /// The user-defined variable count.
        given: u32,
        /// `limits.max_inter_stage_shader_variables`.
        limit: u32,
    },

    // ---- vertex / compute stage rules ------------------------------------
    /// A vertex entry point has no return type.
    MissingVertexReturn,
    /// A vertex entry point does not return a `@builtin(position)` output.
    MissingVertexPosition,
    /// A compute entry point has a return type.
    ComputeMustNotReturn,
    /// A compute entry point has a `@location` input (user-defined IO).
    ComputeUserDefinedIo,

    // ---- workgroup size --------------------------------------------------
    /// A compute entry point has no `@workgroup_size`.
    MissingWorkgroupSize,
    /// `@workgroup_size` was applied to a non-compute function.
    WorkgroupSizeNotAllowed,
    /// A workgroup-size argument is not a supported positive integer
    /// constant expression, the attribute has the wrong arity, or a value does
    /// not fit in `u32`.
    InvalidWorkgroupSize,
    /// A workgroup-size argument evaluates to zero or a negative value.
    WorkgroupSizeNotPositive,
    /// Workgroup-size arguments mix `i32` and `u32` (or use a non-`i32`/`u32`
    /// integer type).
    WorkgroupSizeTypeMismatch,
    /// One workgroup dimension exceeds its per-dimension device limit.
    WorkgroupSizeTooLarge {
        /// `0` = x, `1` = y, `2` = z.
        dimension: u8,
        /// The evaluated dimension (saturated at `u32::MAX` for diagnostics).
        given: u32,
        /// The corresponding `max_compute_workgroup_size_*` limit.
        limit: u32,
    },
    /// `x * y * z` exceeds `max_compute_invocations_per_workgroup`.
    WorkgroupInvocationsTooLarge {
        /// The evaluated product (saturating `u64`).
        given: u64,
        /// `limits.max_compute_invocations_per_workgroup`.
        limit: u32,
    },

    // ---- resource bindings ----------------------------------------------
    /// A resource variable is missing `@group` or `@binding`.
    MissingResourceBinding {
        /// The variable name.
        name: String,
        /// The missing attribute name (`"group"` or `"binding"`).
        attribute: &'static str,
    },
    /// `@group` or `@binding` was applied to a non-resource module variable.
    BindingOnNonResource,
    /// Two resource variables share a `(group, binding)` pair.
    DuplicateBinding {
        /// The group.
        group: u32,
        /// The binding.
        binding: u32,
    },
    /// `group >= limits.max_bind_groups`.
    BindingGroupTooLarge {
        /// The offending group.
        group: u32,
        /// `limits.max_bind_groups`.
        limit: u32,
    },
    /// `binding >= limits.max_bindings_per_bind_group`.
    BindingIndexTooLarge {
        /// The offending binding.
        binding: u32,
        /// `limits.max_bindings_per_bind_group`.
        limit: u32,
    },

    // ---- types -----------------------------------------------------------
    /// A type-alias expansion cycle or over-deep alias chain.
    AliasCycle {
        /// The alias name where expansion stopped.
        name: String,
    },

    // ---- inter-stage matching -------------------------------------------
    /// [`validate_inter_stage`] was given an entry point of the wrong stage.
    WrongStage {
        /// The stage required by the parameter.
        expected: ShaderStage,
        /// The stage of the supplied entry point.
        found: ShaderStage,
    },
    /// A fragment input location is not provided by any vertex output.
    MissingVertexOutput {
        /// The unmatched fragment input location.
        location: u32,
        /// The fragment input's name.
        name: String,
    },
    /// A fragment input and the vertex output at the same location have
    /// different scalar/vector types.
    InterStageTypeMismatch {
        /// The location.
        location: u32,
        /// The vertex output type.
        vertex: StageIoType,
        /// The fragment input type.
        fragment: StageIoType,
    },
    /// A fragment input and the vertex output at the same location have
    /// different interpolation properties.
    InterStageInterpolationMismatch {
        /// The location.
        location: u32,
        /// The vertex output interpolation.
        vertex: Option<Interpolation>,
        /// The fragment input interpolation.
        fragment: Option<Interpolation>,
    },
    /// [`ShaderInterface::validate_vertex_fragment`] could not find a named
    /// entry point for the requested stage.
    UnknownEntryPoint {
        /// The requested name.
        name: String,
        /// The requested stage.
        stage: ShaderStage,
    },
}

/// A stage-interface validation error: a category, a human-readable message
/// and the source span of the offending declaration.
///
/// Like the parser's error types this does not implement `Display` or
/// `std::error::Error`; use [`InterfaceError::message`] and
/// [`InterfaceError::position`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InterfaceError {
    /// The error category.
    pub kind: InterfaceErrorKind,
    /// A human-readable description (never empty).
    pub message: String,
    /// Byte span of the offending declaration or attribute.
    pub span: Span,
}

impl InterfaceError {
    /// Construct an error from a kind, message and span.
    pub fn new(kind: InterfaceErrorKind, message: &str, span: Span) -> Self {
        InterfaceError {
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
}

// ===========================================================================
// Small string / integer helpers (Rattle-friendly: no format!)
// ===========================================================================

fn copy_text(text: &str) -> String {
    let mut owned = String::new();
    owned.push_str(text);
    owned
}

/// Append the decimal digits of `value` to `out`.
fn push_u64(out: &mut String, value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut digits: [u8; 20] = [0u8; 20];
    let mut count: usize = 0;
    let mut rest = value;
    while rest > 0 {
        let digit = (rest % 10) as u8;
        digits[count] = b'0' + digit;
        count += 1;
        rest /= 10;
    }
    while count > 0 {
        count -= 1;
        out.push(digits[count] as char);
    }
}

/// Append the decimal digits of a signed value to `out` (handles `i64::MIN`).
fn push_i64(out: &mut String, value: i64) {
    if value < 0 {
        out.push('-');
        let magnitude = (-(value + 1)) as u64 + 1;
        push_u64(out, magnitude);
    } else {
        push_u64(out, value as u64);
    }
}

/// Byte-wise `starts_with` helper (`str::starts_with` is not used in this
/// Rattle-dialect source).
fn starts_with_text(text: &str, prefix: &str) -> bool {
    let bytes = text.as_bytes();
    let wanted = prefix.as_bytes();
    if bytes.len() < wanted.len() {
        return false;
    }
    let mut i = 0;
    while i < wanted.len() {
        if bytes[i] != wanted[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn io_role_text(stage: ShaderStage, direction: IoDirection) -> &'static str {
    match (stage, direction) {
        (ShaderStage::Vertex, IoDirection::Input) => "vertex input",
        (ShaderStage::Vertex, IoDirection::Output) => "vertex output",
        (ShaderStage::Fragment, IoDirection::Input) => "fragment input",
        (ShaderStage::Fragment, IoDirection::Output) => "fragment output",
        (ShaderStage::Compute, IoDirection::Input) => "compute input",
        (ShaderStage::Compute, IoDirection::Output) => "compute output",
    }
}

fn location_limit_name(stage: ShaderStage, direction: IoDirection) -> &'static str {
    match (stage, direction) {
        (ShaderStage::Vertex, IoDirection::Input) => "max_vertex_attributes",
        (ShaderStage::Fragment, IoDirection::Output) => "max_color_attachments",
        _ => "max_inter_stage_shader_variables",
    }
}

fn location_limit_value(limits: &Limits, stage: ShaderStage, direction: IoDirection) -> u32 {
    match (stage, direction) {
        (ShaderStage::Vertex, IoDirection::Input) => limits.max_vertex_attributes,
        (ShaderStage::Fragment, IoDirection::Output) => limits.max_color_attachments,
        _ => limits.max_inter_stage_shader_variables,
    }
}

fn invalid_attribute(attribute: &'static str, detail: &str, span: Span) -> InterfaceError {
    let mut message = String::new();
    message.push('@');
    message.push_str(attribute);
    message.push(' ');
    message.push_str(detail);
    InterfaceError::new(InterfaceErrorKind::InvalidAttribute { attribute }, message.as_str(), span)
}

fn unknown_builtin_error(name: &str, span: Span) -> InterfaceError {
    let mut message = String::new();
    message.push_str("unknown builtin `");
    message.push_str(name);
    message.push('`');
    InterfaceError::new(
        InterfaceErrorKind::UnknownBuiltin {
            name: copy_text(name),
        },
        message.as_str(),
        span,
    )
}

fn alias_cycle_error(name: &str, span: Span) -> InterfaceError {
    let mut message = String::new();
    message.push_str("type alias `");
    message.push_str(name);
    message.push_str("` is part of a cycle or exceeds the alias depth limit");
    InterfaceError::new(
        InterfaceErrorKind::AliasCycle {
            name: copy_text(name),
        },
        message.as_str(),
        span,
    )
}

// ===========================================================================
// Integer constant-expression evaluation (small WGSL subset)
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntKind {
    Abstract,
    I32,
    U32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IntValue {
    value: i64,
    kind: IntKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntEvalError {
    NotInteger,
    Unsupported,
    UnknownIdentifier,
    NoValue,
    Cycle,
    Overflow,
    DivisionByZero,
    MixedTypes,
}

fn int_eval_error_text(error: IntEvalError) -> &'static str {
    match error {
        IntEvalError::NotInteger => "is not an integer constant expression",
        IntEvalError::Unsupported => "is not a supported constant expression",
        IntEvalError::UnknownIdentifier => "references an unknown constant or override",
        IntEvalError::NoValue => "references an override without a default initializer",
        IntEvalError::Cycle => "has a cyclic or too-deep constant dependency",
        IntEvalError::Overflow => "overflows its integer type",
        IntEvalError::DivisionByZero => "divides by zero",
        IntEvalError::MixedTypes => "mixes i32 and u32 operands",
    }
}

fn check_int_range(value: i64, kind: IntKind) -> Result<i64, IntEvalError> {
    match kind {
        IntKind::Abstract => Ok(value),
        IntKind::I32 => {
            if value < i32::MIN as i64 || value > i32::MAX as i64 {
                Err(IntEvalError::Overflow)
            } else {
                Ok(value)
            }
        }
        IntKind::U32 => {
            if value < 0 || value > u32::MAX as i64 {
                Err(IntEvalError::Overflow)
            } else {
                Ok(value)
            }
        }
    }
}

fn combine_int_kinds(left: IntKind, right: IntKind) -> Result<IntKind, IntEvalError> {
    match (left, right) {
        (IntKind::Abstract, other) => Ok(other),
        (other, IntKind::Abstract) => Ok(other),
        (a, b) => {
            if a == b {
                Ok(a)
            } else {
                Err(IntEvalError::MixedTypes)
            }
        }
    }
}

fn apply_declared_int_type(
    module: &Module,
    ty: Option<&Type>,
    value: IntValue,
) -> Result<IntValue, IntEvalError> {
    let declared = match ty {
        Some(t) => t,
        None => return Ok(value),
    };
    let resolved = match resolve_alias(module, declared) {
        Ok(t) => t,
        Err(_) => return Err(IntEvalError::Unsupported),
    };
    match &resolved.kind {
        TypeKind::Scalar(Scalar::I32) => Ok(IntValue {
            value: check_int_range(value.value, IntKind::I32)?,
            kind: IntKind::I32,
        }),
        TypeKind::Scalar(Scalar::U32) => Ok(IntValue {
            value: check_int_range(value.value, IntKind::U32)?,
            kind: IntKind::U32,
        }),
        _ => Err(IntEvalError::NotInteger),
    }
}

fn eval_int_binary(op: BinaryOp, lhs: IntValue, rhs: IntValue) -> Result<IntValue, IntEvalError> {
    match op {
        BinaryOp::ShiftLeft | BinaryOp::ShiftRight => {
            if rhs.kind == IntKind::I32 {
                return Err(IntEvalError::MixedTypes);
            }
            if rhs.value < 0 || rhs.value > 63 {
                return Err(IntEvalError::Overflow);
            }
            let shift = rhs.value as u32;
            let shifted = if op == BinaryOp::ShiftLeft {
                lhs.value << shift
            } else {
                lhs.value >> shift
            };
            Ok(IntValue {
                value: check_int_range(shifted, lhs.kind)?,
                kind: lhs.kind,
            })
        }
        _ => {
            let kind = combine_int_kinds(lhs.kind, rhs.kind)?;
            let computed: Option<i64> = match op {
                BinaryOp::Add => lhs.value.checked_add(rhs.value),
                BinaryOp::Subtract => lhs.value.checked_sub(rhs.value),
                BinaryOp::Multiply => lhs.value.checked_mul(rhs.value),
                BinaryOp::Divide => {
                    if rhs.value == 0 {
                        return Err(IntEvalError::DivisionByZero);
                    }
                    if lhs.value == i64::MIN && rhs.value == -1 {
                        return Err(IntEvalError::Overflow);
                    }
                    Some(lhs.value / rhs.value)
                }
                BinaryOp::Remainder => {
                    if rhs.value == 0 {
                        return Err(IntEvalError::DivisionByZero);
                    }
                    if lhs.value == i64::MIN && rhs.value == -1 {
                        Some(0)
                    } else {
                        Some(lhs.value % rhs.value)
                    }
                }
                BinaryOp::BitAnd => Some(lhs.value & rhs.value),
                BinaryOp::BitOr => Some(lhs.value | rhs.value),
                BinaryOp::BitXor => Some(lhs.value ^ rhs.value),
                _ => return Err(IntEvalError::Unsupported),
            };
            let value = match computed {
                Some(v) => v,
                None => return Err(IntEvalError::Overflow),
            };
            Ok(IntValue {
                value: check_int_range(value, kind)?,
                kind,
            })
        }
    }
}

/// Evaluate a small integer constant expression.
///
/// Supported: integer literals, `const` and `override` identifiers (following
/// their initializers; an override uses its default value), parentheses,
/// unary `-` and `~`, binary `+ - * / % << >> & | ^`. Anything else is
/// [`IntEvalError::Unsupported`].
fn eval_int(module: &Module, expr: &Expr, depth: usize) -> Result<IntValue, IntEvalError> {
    if depth > MAX_CONST_DEPTH {
        return Err(IntEvalError::Cycle);
    }
    match &expr.kind {
        ExprKind::Literal(literal) => match literal {
            Literal::Number(number) => match number {
                Number::AbstractInt(value) => Ok(IntValue {
                    value: *value,
                    kind: IntKind::Abstract,
                }),
                Number::I32(value) => Ok(IntValue {
                    value: *value as i64,
                    kind: IntKind::I32,
                }),
                Number::U32(value) => Ok(IntValue {
                    value: *value as i64,
                    kind: IntKind::U32,
                }),
                _ => Err(IntEvalError::NotInteger),
            },
            _ => Err(IntEvalError::NotInteger),
        },
        ExprKind::Paren { inner } => eval_int(module, inner, depth),
        ExprKind::Unary { op, operand } => {
            let operand_value = eval_int(module, operand, depth + 1)?;
            match op {
                UnaryOp::Negate => {
                    if operand_value.kind == IntKind::U32 {
                        return Err(IntEvalError::Unsupported);
                    }
                    if operand_value.value == i64::MIN {
                        return Err(IntEvalError::Overflow);
                    }
                    let negated = -operand_value.value;
                    Ok(IntValue {
                        value: check_int_range(negated, operand_value.kind)?,
                        kind: operand_value.kind,
                    })
                }
                UnaryOp::BitNot => {
                    let inverted = match operand_value.kind {
                        IntKind::U32 => !(operand_value.value as u32) as i64,
                        _ => !operand_value.value,
                    };
                    Ok(IntValue {
                        value: check_int_range(inverted, operand_value.kind)?,
                        kind: operand_value.kind,
                    })
                }
                _ => Err(IntEvalError::Unsupported),
            }
        }
        ExprKind::Binary { op, left, right } => {
            let lhs = eval_int(module, left, depth + 1)?;
            let rhs = eval_int(module, right, depth + 1)?;
            eval_int_binary(*op, lhs, rhs)
        }
        ExprKind::Ident {
            name,
            template_args,
            ..
        } => {
            if !template_args.is_empty() {
                return Err(IntEvalError::Unsupported);
            }
            let mut i = 0;
            while i < module.items.len() {
                match &module.items[i] {
                    ModuleItem::Const(decl) => {
                        if decl.name.as_str() == name.as_str() {
                            let inner = eval_int(module, &decl.init, depth + 1)?;
                            return apply_declared_int_type(module, decl.ty.as_ref(), inner);
                        }
                    }
                    ModuleItem::Override(decl) => {
                        if decl.name.as_str() == name.as_str() {
                            let init = match &decl.init {
                                Some(expr) => expr,
                                None => return Err(IntEvalError::NoValue),
                            };
                            let inner = eval_int(module, init, depth + 1)?;
                            return apply_declared_int_type(module, decl.ty.as_ref(), inner);
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            Err(IntEvalError::UnknownIdentifier)
        }
        _ => Err(IntEvalError::Unsupported),
    }
}

/// Evaluate a non-negative `i32`/`u32` constant argument of `attribute`.
fn eval_non_negative_arg(
    module: &Module,
    expr: &Expr,
    attribute: &'static str,
) -> Result<u32, InterfaceError> {
    let evaluated = match eval_int(module, expr, 0) {
        Ok(value) => value,
        Err(error) => {
            let mut detail = String::new();
            detail.push_str("argument ");
            detail.push_str(int_eval_error_text(error));
            return Err(invalid_attribute(attribute, detail.as_str(), expr.span));
        }
    };
    if evaluated.value < 0 {
        return Err(invalid_attribute(
            attribute,
            "argument must be non-negative",
            expr.span,
        ));
    }
    if evaluated.value > u32::MAX as i64 {
        return Err(invalid_attribute(
            attribute,
            "argument does not fit in u32",
            expr.span,
        ));
    }
    Ok(evaluated.value as u32)
}

fn parse_index_attr(
    module: &Module,
    attr: &Attribute,
    attribute: &'static str,
) -> Result<u32, InterfaceError> {
    if attr.args.len() != 1 {
        return Err(invalid_attribute(
            attribute,
            "requires exactly one argument",
            attr.span,
        ));
    }
    eval_non_negative_arg(module, &attr.args[0], attribute)
}

// ===========================================================================
// Type resolution (aliases + structures)
// ===========================================================================

enum TypeDecl<'a> {
    Alias(&'a AliasDecl),
    Struct(&'a StructDecl),
}

/// Find the first type declaration named `name` in module order.
fn find_type_decl<'a>(module: &'a Module, name: &str) -> Option<TypeDecl<'a>> {
    let mut i = 0;
    while i < module.items.len() {
        match &module.items[i] {
            ModuleItem::Alias(decl) => {
                if decl.name.as_str() == name {
                    return Some(TypeDecl::Alias(decl));
                }
            }
            ModuleItem::Struct(decl) => {
                if decl.name.as_str() == name {
                    return Some(TypeDecl::Struct(decl));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Expand type aliases to the first non-alias type.
///
/// A named structure type is returned as-is (`TypeKind::Named`); use
/// [`resolve_struct`] to follow it to its declaration. Alias cycles and chains
/// deeper than [`MAX_ALIAS_DEPTH`] return [`InterfaceErrorKind::AliasCycle`].
fn resolve_alias<'a>(module: &'a Module, ty: &'a Type) -> Result<&'a Type, InterfaceError> {
    let mut current: &'a Type = ty;
    let mut depth: usize = 0;
    loop {
        match &current.kind {
            TypeKind::Named { name, name_span } => match find_type_decl(module, name.as_str()) {
                Some(TypeDecl::Alias(decl)) => {
                    depth += 1;
                    if depth > MAX_ALIAS_DEPTH {
                        return Err(alias_cycle_error(name.as_str(), *name_span));
                    }
                    current = &decl.ty;
                }
                _ => return Ok(current),
            },
            _ => return Ok(current),
        }
    }
}

/// Resolve a type to a structure declaration, following aliases.
fn resolve_struct<'a>(
    module: &'a Module,
    ty: &'a Type,
) -> Result<Option<&'a StructDecl>, InterfaceError> {
    let resolved = resolve_alias(module, ty)?;
    match &resolved.kind {
        TypeKind::Named { name, .. } => match find_type_decl(module, name.as_str()) {
            Some(TypeDecl::Struct(decl)) => Ok(Some(decl)),
            _ => Ok(None),
        },
        _ => Ok(None),
    }
}

/// Resolve a type to a scalar, following aliases.
fn resolve_scalar<'a>(module: &'a Module, ty: &'a Type) -> Result<Option<Scalar>, InterfaceError> {
    let resolved = resolve_alias(module, ty)?;
    match &resolved.kind {
        TypeKind::Scalar(scalar) => Ok(Some(*scalar)),
        _ => Ok(None),
    }
}

/// Resolve a type to a [`StageIoType`] if it is a scalar or vector.
fn stage_io_type<'a>(
    module: &'a Module,
    ty: &'a Type,
) -> Result<Option<StageIoType>, InterfaceError> {
    let resolved = resolve_alias(module, ty)?;
    match &resolved.kind {
        TypeKind::Scalar(scalar) => Ok(Some(StageIoType::Scalar(*scalar))),
        TypeKind::Vector { size, element } => match resolve_scalar(module, element)? {
            Some(scalar) => Ok(Some(StageIoType::Vector {
                size: *size,
                scalar,
            })),
            None => Ok(None),
        },
        _ => Ok(None),
    }
}

/// Validate the declared type of `@builtin(clip_distances)` and return the
/// constant array length `N`.
///
/// WGSL requires the type to be a fixed-size `array<f32, N>` where `N` is a
/// positive integer constant expression. Anything else is
/// [`InterfaceErrorKind::InvalidClipDistancesType`].
fn clip_distances_count(module: &Module, ty: &Type) -> Result<u32, InterfaceError> {
    let resolved = resolve_alias(module, ty)?;
    let element: &Type;
    let count_expr: &Expr;
    match &resolved.kind {
        TypeKind::Array { element: array_element, count } => {
            element = array_element.as_ref();
            match count {
                Some(expr) => count_expr = expr.as_ref(),
                None => {
                    return Err(clip_distances_type_error(
                        ty.span,
                        "must be a fixed-size `array<f32, N>` (the length is missing)",
                    ))
                }
            }
        }
        _ => {
            return Err(clip_distances_type_error(
                ty.span,
                "must have type `array<f32, N>`",
            ))
        }
    }
    match resolve_scalar(module, element)? {
        Some(Scalar::F32) => {}
        _ => {
            return Err(clip_distances_type_error(
                ty.span,
                "must have element type `f32`",
            ))
        }
    }
    let evaluated = match eval_int(module, count_expr, 0) {
        Ok(value) => value,
        Err(_) => {
            return Err(clip_distances_type_error(
                ty.span,
                "length `N` must be a positive integer constant expression",
            ))
        }
    };
    if evaluated.value <= 0 || evaluated.value > u32::MAX as i64 {
        return Err(clip_distances_type_error(
            ty.span,
            "length `N` must be a positive integer constant expression that fits in u32",
        ));
    }
    Ok(evaluated.value as u32)
}

fn clip_distances_type_error(span: Span, detail: &str) -> InterfaceError {
    let mut message = String::new();
    message.push_str("@builtin(clip_distances) requires a fixed-size `array<f32, N>` with a positive constant length; ");
    message.push_str(detail);
    InterfaceError::new(
        InterfaceErrorKind::InvalidClipDistancesType,
        message.as_str(),
        span,
    )
}

// ===========================================================================
// Attribute parsing
// ===========================================================================

/// The identifier name of an `ExprKind::Ident` without template arguments.
fn ident_name<'a>(expr: &'a Expr) -> Option<&'a str> {
    match &expr.kind {
        ExprKind::Ident {
            name,
            template_args,
            ..
        } => {
            if template_args.is_empty() {
                Some(name.as_str())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Reject duplicate occurrences of the five IO attributes on one declaration.
fn check_io_attribute_duplicates(attributes: &[Attribute]) -> Result<(), InterfaceError> {
    let mut n = 0;
    while n < IO_ATTRIBUTE_NAMES.len() {
        let wanted = IO_ATTRIBUTE_NAMES[n];
        let mut seen: usize = 0;
        let mut i = 0;
        while i < attributes.len() {
            if attributes[i].name.as_str() == wanted {
                seen += 1;
                if seen > 1 {
                    let mut message = String::new();
                    message.push_str("duplicate @");
                    message.push_str(wanted);
                    message.push_str(" attribute");
                    return Err(InterfaceError::new(
                        InterfaceErrorKind::DuplicateAttribute { attribute: wanted },
                        message.as_str(),
                        attributes[i].span,
                    ));
                }
            }
            i += 1;
        }
        n += 1;
    }
    Ok(())
}

/// The first of the five IO attributes present on `attributes`.
fn first_io_attribute<'a>(attributes: &'a [Attribute]) -> Option<&'a Attribute> {
    let mut i = 0;
    while i < attributes.len() {
        let name = attributes[i].name.as_str();
        let mut n = 0;
        while n < IO_ATTRIBUTE_NAMES.len() {
            if name == IO_ATTRIBUTE_NAMES[n] {
                return Some(&attributes[i]);
            }
            n += 1;
        }
        i += 1;
    }
    None
}

fn parse_location_attr(module: &Module, attr: &Attribute) -> Result<u32, InterfaceError> {
    parse_index_attr(module, attr, "location")
}

fn parse_builtin_attr(module: &Module, attr: &Attribute) -> Result<Builtin, InterfaceError> {
    if attr.args.len() != 1 {
        return Err(invalid_attribute(
            "builtin",
            "requires exactly one builtin value name",
            attr.span,
        ));
    }
    let name = match ident_name(&attr.args[0]) {
        Some(name) => name,
        None => {
            return Err(invalid_attribute(
                "builtin",
                "argument must be a builtin value name",
                attr.args[0].span,
            ))
        }
    };
    let builtin = match Builtin::from_name(name) {
        Some(value) => value,
        None => return Err(unknown_builtin_error(name, attr.span)),
    };
    match builtin.required_extension() {
        Some(extension) => {
            if module.is_extension_enabled(extension) {
                Ok(builtin)
            } else {
                let mut message = String::new();
                message.push_str("@builtin(");
                message.push_str(builtin.as_str());
                message.push_str(") requires the `");
                message.push_str(extension);
                message.push_str("` language extension; add `enable ");
                message.push_str(extension);
                message.push_str(";` to the module");
                Err(InterfaceError::new(
                    InterfaceErrorKind::BuiltinRequiresExtension {
                        builtin,
                        extension,
                    },
                    message.as_str(),
                    attr.span,
                ))
            }
        }
        None => Ok(builtin),
    }
}

fn parse_interpolation_attr(attr: &Attribute) -> Result<Interpolation, InterfaceError> {
    let count = attr.args.len();
    if count < 1 || count > 2 {
        return Err(invalid_attribute(
            "interpolate",
            "requires an interpolation type and an optional sampling",
            attr.span,
        ));
    }
    let type_name = match ident_name(&attr.args[0]) {
        Some(name) => name,
        None => {
            return Err(invalid_attribute(
                "interpolate",
                "first argument must be perspective, linear or flat",
                attr.args[0].span,
            ))
        }
    };
    let kind = match InterpolationType::from_name(type_name) {
        Some(value) => value,
        None => {
            let mut detail = String::new();
            detail.push_str("type `");
            detail.push_str(type_name);
            detail.push_str("` is not perspective, linear or flat");
            return Err(invalid_attribute(
                "interpolate",
                detail.as_str(),
                attr.args[0].span,
            ));
        }
    };
    let mut sampling: Option<InterpolationSampling> = None;
    if count == 2 {
        let sampling_name = match ident_name(&attr.args[1]) {
            Some(name) => name,
            None => {
                return Err(invalid_attribute(
                    "interpolate",
                    "second argument must be center, centroid, sample, first or either",
                    attr.args[1].span,
                ))
            }
        };
        match InterpolationSampling::from_name(sampling_name) {
            Some(value) => sampling = Some(value),
            None => {
                let mut detail = String::new();
                detail.push_str("sampling `");
                detail.push_str(sampling_name);
                detail.push_str("` is not center, centroid, sample, first or either");
                return Err(invalid_attribute(
                    "interpolate",
                    detail.as_str(),
                    attr.args[1].span,
                ));
            }
        }
    }
    match kind {
        InterpolationType::Flat => match sampling {
            None => {
                sampling = Some(InterpolationSampling::First);
            }
            Some(value) => {
                if value != InterpolationSampling::First && value != InterpolationSampling::Either {
                    return Err(invalid_attribute(
                        "interpolate",
                        "flat interpolation requires first or either sampling",
                        attr.args[1].span,
                    ));
                }
            }
        },
        _ => match sampling {
            None => {
                sampling = Some(InterpolationSampling::Center);
            }
            Some(value) => {
                if value != InterpolationSampling::Center
                    && value != InterpolationSampling::Centroid
                    && value != InterpolationSampling::Sample
                {
                    return Err(invalid_attribute(
                        "interpolate",
                        "perspective and linear interpolation require center, centroid or sample sampling",
                        attr.args[1].span,
                    ));
                }
            }
        },
    }
    let resolved_sampling = match sampling {
        Some(value) => value,
        None => InterpolationSampling::Center,
    };
    Ok(Interpolation {
        kind,
        sampling: resolved_sampling,
    })
}

fn check_invariant_attr(attr: &Attribute) -> Result<(), InterfaceError> {
    if !attr.args.is_empty() {
        return Err(invalid_attribute(
            "invariant",
            "takes no arguments",
            attr.span,
        ));
    }
    Ok(())
}

fn parse_blend_src_attr(module: &Module, attr: &Attribute) -> Result<u32, InterfaceError> {
    if attr.args.len() != 1 {
        return Err(invalid_attribute(
            "blend_src",
            "requires exactly one argument (0 or 1)",
            attr.span,
        ));
    }
    let evaluated = match eval_int(module, &attr.args[0], 0) {
        Ok(value) => value,
        Err(error) => {
            let mut detail = String::new();
            detail.push_str("argument ");
            detail.push_str(int_eval_error_text(error));
            return Err(invalid_attribute(
                "blend_src",
                detail.as_str(),
                attr.args[0].span,
            ));
        }
    };
    if evaluated.value != 0 && evaluated.value != 1 {
        return Err(invalid_attribute(
            "blend_src",
            "argument must be the constant 0 or 1",
            attr.args[0].span,
        ));
    }
    Ok(evaluated.value as u32)
}

/// Validate the interpolation of a varying (vertex output / fragment input).
fn effective_interpolation(
    ty: StageIoType,
    interpolation_attr: Option<&Attribute>,
    name: &str,
    span: Span,
) -> Result<Interpolation, InterfaceError> {
    match interpolation_attr {
        Some(attr) => {
            let parsed = parse_interpolation_attr(attr)?;
            if ty.is_float() {
                Ok(parsed)
            } else {
                if parsed.kind != InterpolationType::Flat {
                    let mut message = String::new();
                    message.push_str("integer varying `");
                    message.push_str(name);
                    message.push_str("` must use flat interpolation");
                    return Err(InterfaceError::new(
                        InterfaceErrorKind::InvalidInterpolation,
                        message.as_str(),
                        attr.span,
                    ));
                }
                Ok(parsed)
            }
        }
        None => {
            if ty.is_float() {
                Ok(Interpolation::perspective_center())
            } else {
                let mut message = String::new();
                message.push_str("integer varying `");
                message.push_str(name);
                message.push_str("` must specify @interpolate(flat)");
                Err(InterfaceError::new(
                    InterfaceErrorKind::InterpolationMissing,
                    message.as_str(),
                    span,
                ))
            }
        }
    }
}

// ===========================================================================
// Structure declaration checks (WGSL §13.3.1.3 applies to every struct)
// ===========================================================================

struct MemberLocation {
    location: u32,
    blend_src: Option<u32>,
    ty: StageIoType,
    span: Span,
}

fn invalid_io_type_error(name: &str, span: Span) -> InterfaceError {
    let mut message = String::new();
    message.push_str("IO value `");
    message.push_str(name);
    message.push_str("` must have a numeric scalar or vector type");
    InterfaceError::new(InterfaceErrorKind::InvalidIoType, message.as_str(), span)
}

fn validate_struct_declarations(
    module: &Module,
    _context: &InterfaceValidationContext,
) -> Result<(), InterfaceError> {
    let mut i = 0;
    while i < module.items.len() {
        if let ModuleItem::Struct(decl) = &module.items[i] {
            validate_struct_io_declaration(module, decl)?;
        }
        i += 1;
    }
    Ok(())
}

/// Validate the IO attributes of one structure type, even when the structure is
/// not used by an entry point.
fn validate_struct_io_declaration(
    module: &Module,
    decl: &StructDecl,
) -> Result<(), InterfaceError> {
    let mut locations: Vec<MemberLocation> = Vec::new();
    let mut has_blend_src = false;
    let mut first_blend_span: Option<Span> = None;
    let mut m = 0;
    while m < decl.members.len() {
        let member = &decl.members[m];
        check_io_attribute_duplicates(&member.attributes)?;

        let location_attr = find_attribute(&member.attributes, "location");
        let builtin_attr = find_attribute(&member.attributes, "builtin");
        let interpolate_attr = find_attribute(&member.attributes, "interpolate");
        let invariant_attr = find_attribute(&member.attributes, "invariant");
        let blend_attr = find_attribute(&member.attributes, "blend_src");

        if location_attr.is_some() && builtin_attr.is_some() {
            let mut message = String::new();
            message.push_str("IO struct member `");
            message.push_str(&member.name);
            message.push_str("` cannot have both @location and @builtin");
            return Err(InterfaceError::new(
                InterfaceErrorKind::MultipleIoAttributes,
                message.as_str(),
                member.span,
            ));
        }

        if let Some(location_attribute) = location_attr {
            let location = parse_location_attr(module, location_attribute)?;
            let ty = match stage_io_type(module, &member.ty)? {
                Some(value) => value,
                None => {
                    let mut message = String::new();
                    message.push_str("struct member `");
                    message.push_str(&member.name);
                    message.push_str("` with @location must have a numeric scalar or vector type");
                    return Err(InterfaceError::new(
                        InterfaceErrorKind::InvalidIoType,
                        message.as_str(),
                        member.ty.span,
                    ));
                }
            };
            if !ty.is_numeric() {
                return Err(invalid_io_type_error(&member.name, member.ty.span));
            }
            if let Some(interpolation_attribute) = interpolate_attr {
                // Syntax (type/sampling names and their pairing) is validated
                // for every location declaration; the direction-dependent
                // integer-must-be-flat rule is checked while flattening an
                // entry point.
                let _ = parse_interpolation_attr(interpolation_attribute)?;
            }
            if let Some(invariant_attribute) = invariant_attr {
                check_invariant_attr(invariant_attribute)?;
                let mut message = String::new();
                message.push_str("@invariant may only be applied to @builtin(position), not to @location member `");
                message.push_str(&member.name);
                message.push('`');
                return Err(InterfaceError::new(
                    InterfaceErrorKind::InvariantNotAllowed,
                    message.as_str(),
                    invariant_attribute.span,
                ));
            }
            let mut blend_src: Option<u32> = None;
            if let Some(blend_attribute) = blend_attr {
                let value = parse_blend_src_attr(module, blend_attribute)?;
                blend_src = Some(value);
                has_blend_src = true;
                if first_blend_span.is_none() {
                    first_blend_span = Some(blend_attribute.span);
                }
            }
            locations.push(MemberLocation {
                location,
                blend_src,
                ty,
                span: member.span,
            });
        } else if let Some(builtin_attribute) = builtin_attr {
            let builtin = parse_builtin_attr(module, builtin_attribute)?;
            if let Some(interpolation_attribute) = interpolate_attr {
                return Err(InterfaceError::new(
                    InterfaceErrorKind::InterpolateRequiresLocation,
                    "@interpolate requires @location; it cannot be applied to a built-in",
                    interpolation_attribute.span,
                ));
            }
            if let Some(invariant_attribute) = invariant_attr {
                check_invariant_attr(invariant_attribute)?;
                if builtin != Builtin::Position {
                    let mut message = String::new();
                    message.push_str("@invariant may only be applied to @builtin(position), not to @builtin(");
                    message.push_str(builtin.as_str());
                    message.push(')');
                    return Err(InterfaceError::new(
                        InterfaceErrorKind::InvariantNotAllowed,
                        message.as_str(),
                        invariant_attribute.span,
                    ));
                }
            }
            if let Some(blend_attribute) = blend_attr {
                return Err(InterfaceError::new(
                    InterfaceErrorKind::BlendSrcNotAllowed,
                    "@blend_src requires @location and is only allowed on a fragment output struct member",
                    blend_attribute.span,
                ));
            }
        } else {
            // A member without @location / @builtin is a normal structure
            // member. It only becomes an error when the structure is used as
            // entry-point IO (see `collect_declaration_io`).
            if let Some(interpolation_attribute) = interpolate_attr {
                return Err(InterfaceError::new(
                    InterfaceErrorKind::InterpolateRequiresLocation,
                    "@interpolate requires @location",
                    interpolation_attribute.span,
                ));
            }
            if let Some(invariant_attribute) = invariant_attr {
                check_invariant_attr(invariant_attribute)?;
                return Err(InterfaceError::new(
                    InterfaceErrorKind::InvariantNotAllowed,
                    "@invariant may only be applied to @builtin(position)",
                    invariant_attribute.span,
                ));
            }
            if let Some(blend_attribute) = blend_attr {
                return Err(InterfaceError::new(
                    InterfaceErrorKind::BlendSrcNotAllowed,
                    "@blend_src requires @location on the same struct member",
                    blend_attribute.span,
                ));
            }
        }
        m += 1;
    }

    if has_blend_src {
        let mut valid = locations.len() == 2;
        if valid {
            if locations[0].location != 0 || locations[1].location != 0 {
                valid = false;
            }
            if locations[0].ty != locations[1].ty {
                valid = false;
            }
            let mut saw_zero = false;
            let mut saw_one = false;
            let mut k = 0;
            while k < locations.len() {
                match locations[k].blend_src {
                    Some(0) => saw_zero = true,
                    Some(1) => saw_one = true,
                    _ => {}
                }
                k += 1;
            }
            if !saw_zero || !saw_one {
                valid = false;
            }
        }
        if !valid {
            let span = match first_blend_span {
                Some(s) => s,
                None => decl.span,
            };
            let mut message = String::new();
            message.push_str("struct `");
            message.push_str(&decl.name);
            message.push_str("` uses @blend_src, so it must use dual-source blending: its @location members must be exactly @location(0) @blend_src(0) and @location(0) @blend_src(1) with the same type");
            return Err(InterfaceError::new(
                InterfaceErrorKind::DualSourceBlendingMismatch,
                message.as_str(),
                span,
            ));
        }
    } else {
        let mut a = 0;
        while a < locations.len() {
            let mut b = a + 1;
            while b < locations.len() {
                if locations[a].location == locations[b].location {
                    let mut message = String::new();
                    message.push_str("struct `");
                    message.push_str(&decl.name);
                    message.push_str("` has duplicate @location(");
                    push_u64(&mut message, locations[a].location as u64);
                    message.push(')');
                    return Err(InterfaceError::new(
                        InterfaceErrorKind::DuplicateLocation {
                            location: locations[a].location,
                            direction: None,
                        },
                        message.as_str(),
                        locations[b].span,
                    ));
                }
                b += 1;
            }
            a += 1;
        }
    }
    Ok(())
}

// ===========================================================================
// Entry-point IO collection
// ===========================================================================

/// Collect one leaf IO declaration (direct parameter/result or struct member).
fn collect_leaf_io(
    module: &Module,
    stage: ShaderStage,
    direction: IoDirection,
    attributes: &[Attribute],
    ty: &Type,
    name: &str,
    span: Span,
    is_struct_member: bool,
    out: &mut Vec<StageIo>,
) -> Result<(), InterfaceError> {
    check_io_attribute_duplicates(attributes)?;

    let location_attr = find_attribute(attributes, "location");
    let builtin_attr = find_attribute(attributes, "builtin");
    let interpolate_attr = find_attribute(attributes, "interpolate");
    let invariant_attr = find_attribute(attributes, "invariant");
    let blend_attr = find_attribute(attributes, "blend_src");

    if location_attr.is_some() && builtin_attr.is_some() {
        let mut message = String::new();
        message.push_str("IO value `");
        message.push_str(name);
        message.push_str("` cannot have both @location and @builtin");
        return Err(InterfaceError::new(
            InterfaceErrorKind::MultipleIoAttributes,
            message.as_str(),
            span,
        ));
    }
    if location_attr.is_none() && builtin_attr.is_none() {
        let mut message = String::new();
        message.push_str("IO value `");
        message.push_str(name);
        message.push_str("` must have exactly one of @location or @builtin");
        return Err(InterfaceError::new(
            InterfaceErrorKind::MissingIoAttribute,
            message.as_str(),
            span,
        ));
    }

    if let Some(location_attribute) = location_attr {
        if stage == ShaderStage::Compute {
            let mut message = String::new();
            message.push_str("compute entry point IO `");
            message.push_str(name);
            message.push_str("` cannot be user-defined (@location); a compute shader must not have user-defined IO");
            return Err(InterfaceError::new(
                InterfaceErrorKind::ComputeUserDefinedIo,
                message.as_str(),
                location_attribute.span,
            ));
        }
        let location = parse_location_attr(module, location_attribute)?;
        let io_type = match stage_io_type(module, ty)? {
            Some(value) => value,
            None => return Err(invalid_io_type_error(name, ty.span)),
        };
        if !io_type.is_numeric() {
            return Err(invalid_io_type_error(name, ty.span));
        }
        let varying = (stage == ShaderStage::Vertex && direction == IoDirection::Output)
            || (stage == ShaderStage::Fragment && direction == IoDirection::Input);
        let mut interpolation: Option<Interpolation> = None;
        if varying {
            interpolation = Some(effective_interpolation(
                io_type,
                interpolate_attr,
                name,
                span,
            )?);
        } else if let Some(interpolation_attribute) = interpolate_attr {
            // @interpolate is only significant on vertex outputs and fragment
            // inputs; elsewhere it is parsed and syntax-checked but ignored.
            let _ = parse_interpolation_attr(interpolation_attribute)?;
        }
        if let Some(invariant_attribute) = invariant_attr {
            check_invariant_attr(invariant_attribute)?;
            let mut message = String::new();
            message.push_str("@invariant may only be applied to @builtin(position), not to @location value `");
            message.push_str(name);
            message.push('`');
            return Err(InterfaceError::new(
                InterfaceErrorKind::InvariantNotAllowed,
                message.as_str(),
                invariant_attribute.span,
            ));
        }
        let mut blend_src: Option<u32> = None;
        if let Some(blend_attribute) = blend_attr {
            let value = parse_blend_src_attr(module, blend_attribute)?;
            if !is_struct_member || stage != ShaderStage::Fragment || direction != IoDirection::Output
            {
                return Err(InterfaceError::new(
                    InterfaceErrorKind::BlendSrcNotAllowed,
                    "@blend_src is only allowed on a fragment output structure member with @location",
                    blend_attribute.span,
                ));
            }
            blend_src = Some(value);
        }
        out.push(StageIo {
            name: copy_text(name),
            location: Some(location),
            builtin: None,
            ty: io_type,
            interpolation,
            invariant: false,
            blend_src,
            span,
        });
        return Ok(());
    }

    // Built-in IO.
    let builtin_attribute = match builtin_attr {
        Some(attribute) => attribute,
        None => {
            // Unreachable: handled by the presence check above.
            return Err(InterfaceError::new(
                InterfaceErrorKind::MissingIoAttribute,
                "IO value must have exactly one of @location or @builtin",
                span,
            ));
        }
    };
    let builtin = parse_builtin_attr(module, builtin_attribute)?;
    if let Some(interpolation_attribute) = interpolate_attr {
        return Err(InterfaceError::new(
            InterfaceErrorKind::InterpolateRequiresLocation,
            "@interpolate requires @location; it cannot be applied to a built-in",
            interpolation_attribute.span,
        ));
    }
    if let Some(blend_attribute) = blend_attr {
        return Err(InterfaceError::new(
            InterfaceErrorKind::BlendSrcNotAllowed,
            "@blend_src requires @location and is only allowed on a fragment output structure member",
            blend_attribute.span,
        ));
    }
    if !builtin.allowed_in(stage, direction) {
        let mut message = String::new();
        message.push_str("@builtin(");
        message.push_str(builtin.as_str());
        message.push_str(") is not available as a ");
        message.push_str(io_role_text(stage, direction));
        return Err(InterfaceError::new(
            InterfaceErrorKind::BuiltinNotAvailable {
                builtin,
                stage,
                direction,
            },
            message.as_str(),
            builtin_attribute.span,
        ));
    }
    let mut invariant = false;
    if let Some(invariant_attribute) = invariant_attr {
        check_invariant_attr(invariant_attribute)?;
        if builtin != Builtin::Position {
            let mut message = String::new();
            message.push_str("@invariant may only be applied to @builtin(position), not to @builtin(");
            message.push_str(builtin.as_str());
            message.push(')');
            return Err(InterfaceError::new(
                InterfaceErrorKind::InvariantNotAllowed,
                message.as_str(),
                invariant_attribute.span,
            ));
        }
        invariant = true;
    }
    if builtin == Builtin::ClipDistances {
        // `clip_distances` has the declaration-dependent type `array<f32, N>`
        // (N a positive constant expression), so it is validated separately
        // from the scalar/vector built-in table.
        let count = clip_distances_count(module, ty)?;
        out.push(StageIo {
            name: copy_text(name),
            location: None,
            builtin: Some(builtin),
            ty: StageIoType::Array {
                element: Scalar::F32,
                count,
            },
            interpolation: None,
            invariant: false,
            blend_src: None,
            span,
        });
        return Ok(());
    }
    let expected = match builtin.ty() {
        Some(value) => value,
        None => {
            // Every built-in except `clip_distances` (handled above) has a
            // scalar or vector type.
            let mut message = String::new();
            message.push_str("@builtin(");
            message.push_str(builtin.as_str());
            message.push_str(") has no supported scalar/vector type");
            return Err(InterfaceError::new(
                InterfaceErrorKind::InvalidIoType,
                message.as_str(),
                builtin_attribute.span,
            ));
        }
    };
    let io_type = match stage_io_type(module, ty)? {
        Some(value) => value,
        None => {
            let mut message = String::new();
            message.push_str("@builtin(");
            message.push_str(builtin.as_str());
            message.push_str(") requires type ");
            message.push_str(expected.describe().as_str());
            message.push_str(", found a non-scalar/non-vector type");
            return Err(InterfaceError::new(
                InterfaceErrorKind::InvalidIoType,
                message.as_str(),
                ty.span,
            ));
        }
    };
    if io_type != expected {
        let mut message = String::new();
        message.push_str("@builtin(");
        message.push_str(builtin.as_str());
        message.push_str(") requires type ");
        message.push_str(expected.describe().as_str());
        message.push_str(", found ");
        message.push_str(io_type.describe().as_str());
        return Err(InterfaceError::new(
            InterfaceErrorKind::InvalidBuiltinType {
                builtin,
                expected,
                found: io_type,
            },
            message.as_str(),
            ty.span,
        ));
    }
    out.push(StageIo {
        name: copy_text(name),
        location: None,
        builtin: Some(builtin),
        ty: io_type,
        interpolation: None,
        invariant,
        blend_src: None,
        span,
    });
    Ok(())
}

/// Collect a direct parameter/result or an IO structure into `out`.
fn collect_declaration_io(
    module: &Module,
    stage: ShaderStage,
    direction: IoDirection,
    attributes: &[Attribute],
    ty: &Type,
    base_name: &str,
    span: Span,
    out: &mut Vec<StageIo>,
) -> Result<(), InterfaceError> {
    check_io_attribute_duplicates(attributes)?;
    let struct_decl = resolve_struct(module, ty)?;
    if let Some(decl) = struct_decl {
        if let Some(location_attribute) = find_attribute(attributes, "location") {
            let mut message = String::new();
            message.push_str("@location cannot be applied to the structure type `");
            message.push_str(&decl.name);
            message.push_str("`; put @location on its members");
            return Err(InterfaceError::new(
                InterfaceErrorKind::InvalidIoType,
                message.as_str(),
                location_attribute.span,
            ));
        }
        if let Some(builtin_attribute) = find_attribute(attributes, "builtin") {
            let mut message = String::new();
            message.push_str("@builtin cannot be applied to the structure type `");
            message.push_str(&decl.name);
            message.push_str("`; put @builtin on its members");
            return Err(InterfaceError::new(
                InterfaceErrorKind::InvalidIoType,
                message.as_str(),
                builtin_attribute.span,
            ));
        }
        if let Some(interpolation_attribute) = find_attribute(attributes, "interpolate") {
            return Err(InterfaceError::new(
                InterfaceErrorKind::InterpolateRequiresLocation,
                "@interpolate must be applied to a declaration with @location, not to a structure",
                interpolation_attribute.span,
            ));
        }
        if let Some(invariant_attribute) = find_attribute(attributes, "invariant") {
            check_invariant_attr(invariant_attribute)?;
            return Err(InterfaceError::new(
                InterfaceErrorKind::InvariantNotAllowed,
                "@invariant may only be applied to @builtin(position)",
                invariant_attribute.span,
            ));
        }
        if let Some(blend_attribute) = find_attribute(attributes, "blend_src") {
            return Err(InterfaceError::new(
                InterfaceErrorKind::BlendSrcNotAllowed,
                "@blend_src is only allowed on a fragment output structure member with @location",
                blend_attribute.span,
            ));
        }

        let mut m = 0;
        while m < decl.members.len() {
            let member = &decl.members[m];
            if resolve_struct(module, &member.ty)?.is_some() {
                let mut message = String::new();
                message.push_str("IO structure member `");
                message.push_str(&member.name);
                message.push_str("` has structure type; structures with user-defined IO cannot be nested");
                return Err(InterfaceError::new(
                    InterfaceErrorKind::NestedIoStruct,
                    message.as_str(),
                    member.span,
                ));
            }
            let mut member_path = String::new();
            if direction == IoDirection::Input {
                member_path.push_str(base_name);
                member_path.push('.');
                member_path.push_str(&member.name);
            } else {
                member_path.push_str(&member.name);
            }
            collect_leaf_io(
                module,
                stage,
                direction,
                &member.attributes,
                &member.ty,
                member_path.as_str(),
                member.span,
                true,
                out,
            )?;
            m += 1;
        }
        return Ok(());
    }
    collect_leaf_io(
        module,
        stage,
        direction,
        attributes,
        ty,
        base_name,
        span,
        false,
        out,
    )
}

/// Duplicate-value and device-limit checks for one IO set of an entry point.
fn validate_io_set(
    context: &InterfaceValidationContext,
    stage: ShaderStage,
    direction: IoDirection,
    ios: &[StageIo],
    entry_name: &str,
    entry_span: Span,
) -> Result<(), InterfaceError> {
    // Duplicate @location values. The dual-source blending pair legitimately
    // shares @location(0); the module-wide structure check has already
    // validated that shape.
    let mut i = 0;
    while i < ios.len() {
        let mut j = i + 1;
        while j < ios.len() {
            let mut same_location: Option<u32> = None;
            match (ios[i].location, ios[j].location) {
                (Some(a), Some(b)) => {
                    if a == b {
                        same_location = Some(a);
                    }
                }
                _ => {}
            }
            if let Some(location) = same_location {
                let mut allowed_dual_source = false;
                if stage == ShaderStage::Fragment && direction == IoDirection::Output {
                    match (ios[i].blend_src, ios[j].blend_src) {
                        (Some(a), Some(b)) => {
                            if a != b && ios[i].ty == ios[j].ty {
                                allowed_dual_source = true;
                            }
                        }
                        _ => {}
                    }
                }
                if !allowed_dual_source {
                    let mut message = String::new();
                    message.push_str("duplicate @location(");
                    push_u64(&mut message, location as u64);
                    message.push_str(") in ");
                    message.push_str(io_role_text(stage, direction));
                    message.push_str(" of entry point `");
                    message.push_str(entry_name);
                    message.push('`');
                    return Err(InterfaceError::new(
                        InterfaceErrorKind::DuplicateLocation {
                            location,
                            direction: Some(direction),
                        },
                        message.as_str(),
                        ios[j].span,
                    ));
                }
            }
            j += 1;
        }
        i += 1;
    }

    // Duplicate @builtin values in the same direction.
    let mut i = 0;
    while i < ios.len() {
        let mut j = i + 1;
        while j < ios.len() {
            let mut same_builtin: Option<Builtin> = None;
            match (ios[i].builtin, ios[j].builtin) {
                (Some(a), Some(b)) => {
                    if a == b {
                        same_builtin = Some(a);
                    }
                }
                _ => {}
            }
            if let Some(builtin) = same_builtin {
                let mut message = String::new();
                message.push_str("duplicate @builtin(");
                message.push_str(builtin.as_str());
                message.push_str(") in ");
                message.push_str(io_role_text(stage, direction));
                message.push_str(" of entry point `");
                message.push_str(entry_name);
                message.push('`');
                return Err(InterfaceError::new(
                    InterfaceErrorKind::DuplicateBuiltin {
                        builtin,
                        direction,
                    },
                    message.as_str(),
                    ios[j].span,
                ));
            }
            j += 1;
        }
        i += 1;
    }

    if !context.check_limits {
        return Ok(());
    }

    // User-defined variable count for the inter-stage directions. Upstream
    // wgpu-core applies max_inter_stage_shader_variables both to the count of
    // user-defined variables and to the location index.
    let counts_inter_stage = (stage == ShaderStage::Vertex && direction == IoDirection::Output)
        || (stage == ShaderStage::Fragment && direction == IoDirection::Input);
    if counts_inter_stage {
        let mut count: u32 = 0;
        let mut k = 0;
        while k < ios.len() {
            if ios[k].location.is_some() {
                count += 1;
            }
            k += 1;
        }
        let limit = context.limits.max_inter_stage_shader_variables;
        if count > limit {
            let mut message = String::new();
            message.push_str("entry point `");
            message.push_str(entry_name);
            message.push_str("` has ");
            push_u64(&mut message, count as u64);
            message.push_str(" user-defined ");
            message.push_str(io_role_text(stage, direction));
            message.push_str("s, exceeding ");
            message.push_str(location_limit_name(stage, direction));
            message.push_str(" (limit ");
            push_u64(&mut message, limit as u64);
            message.push(')');
            return Err(InterfaceError::new(
                InterfaceErrorKind::TooManyInterStageVariables {
                    stage,
                    direction,
                    given: count,
                    limit,
                },
                message.as_str(),
                entry_span,
            ));
        }
    }

    // Per-location device limits.
    let mut k = 0;
    while k < ios.len() {
        if let Some(location) = ios[k].location {
            let limit = location_limit_value(&context.limits, stage, direction);
            if location >= limit {
                let mut message = String::new();
                message.push_str(io_role_text(stage, direction));
                message.push_str(" @location(");
                push_u64(&mut message, location as u64);
                message.push_str(") exceeds ");
                message.push_str(location_limit_name(stage, direction));
                message.push_str(" (limit ");
                push_u64(&mut message, limit as u64);
                message.push(')');
                return Err(InterfaceError::new(
                    InterfaceErrorKind::LocationLimitExceeded {
                        stage,
                        direction,
                        location,
                        limit,
                    },
                    message.as_str(),
                    ios[k].span,
                ));
            }
        }
        k += 1;
    }
    Ok(())
}

// ===========================================================================
// Workgroup size
// ===========================================================================

fn validate_workgroup_size(
    module: &Module,
    function: &FunctionDecl,
    stage: ShaderStage,
    context: &InterfaceValidationContext,
) -> Result<Option<[u32; 3]>, InterfaceError> {
    let mut attr: Option<&Attribute> = None;
    let mut i = 0;
    while i < function.attributes.len() {
        if function.attributes[i].name.as_str() == "workgroup_size" {
            if attr.is_some() {
                return Err(InterfaceError::new(
                    InterfaceErrorKind::DuplicateAttribute {
                        attribute: "workgroup_size",
                    },
                    "duplicate @workgroup_size attribute",
                    function.attributes[i].span,
                ));
            }
            attr = Some(&function.attributes[i]);
        }
        i += 1;
    }

    if stage != ShaderStage::Compute {
        if let Some(attribute) = attr {
            let mut message = String::new();
            message.push_str("@workgroup_size is only allowed on a compute entry point, not on a ");
            message.push_str(stage.as_str());
            message.push_str(" entry point");
            return Err(InterfaceError::new(
                InterfaceErrorKind::WorkgroupSizeNotAllowed,
                message.as_str(),
                attribute.span,
            ));
        }
        return Ok(None);
    }

    let attribute = match attr {
        Some(value) => value,
        None => {
            let mut message = String::new();
            message.push_str("compute entry point `");
            message.push_str(&function.name);
            message.push_str("` must have a @workgroup_size attribute");
            return Err(InterfaceError::new(
                InterfaceErrorKind::MissingWorkgroupSize,
                message.as_str(),
                function.name_span,
            ));
        }
    };

    if attribute.args.len() < 1 || attribute.args.len() > 3 {
        let mut message = String::new();
        message.push_str("@workgroup_size takes one, two or three arguments, found ");
        push_u64(&mut message, attribute.args.len() as u64);
        return Err(InterfaceError::new(
            InterfaceErrorKind::InvalidWorkgroupSize,
            message.as_str(),
            attribute.span,
        ));
    }

    let mut raw: [i64; 3] = [1, 1, 1];
    let mut concrete: Option<IntKind> = None;
    let mut d = 0;
    while d < attribute.args.len() {
        let arg = &attribute.args[d];
        let evaluated = match eval_int(module, arg, 0) {
            Ok(value) => value,
            Err(error) => {
                let mut message = String::new();
                message.push_str("@workgroup_size argument ");
                push_u64(&mut message, (d + 1) as u64);
                message.push(' ');
                message.push_str(int_eval_error_text(error));
                return Err(InterfaceError::new(
                    InterfaceErrorKind::InvalidWorkgroupSize,
                    message.as_str(),
                    arg.span,
                ));
            }
        };
        match evaluated.kind {
            IntKind::Abstract => {}
            IntKind::I32 | IntKind::U32 => match concrete {
                None => concrete = Some(evaluated.kind),
                Some(previous) => {
                    if previous != evaluated.kind {
                        let mut message = String::new();
                        message.push_str("@workgroup_size argument ");
                        push_u64(&mut message, (d + 1) as u64);
                        message.push_str(" has a different integer type than the earlier arguments (all must be i32 or all u32)");
                        return Err(InterfaceError::new(
                            InterfaceErrorKind::WorkgroupSizeTypeMismatch,
                            message.as_str(),
                            arg.span,
                        ));
                    }
                }
            },
        }
        if evaluated.value <= 0 {
            let mut message = String::new();
            message.push_str("@workgroup_size argument ");
            push_u64(&mut message, (d + 1) as u64);
            message.push_str(" must be positive, found ");
            push_i64(&mut message, evaluated.value);
            return Err(InterfaceError::new(
                InterfaceErrorKind::WorkgroupSizeNotPositive,
                message.as_str(),
                arg.span,
            ));
        }
        raw[d] = evaluated.value;
        d += 1;
    }

    // Bounds are checked while converting so that a huge (abstract) constant
    // is reported as too large instead of silently wrapping.
    let mut dimensions: [u32; 3] = [1, 1, 1];
    let dimension_limits: [u32; 3] = [
        context.limits.max_compute_workgroup_size_x,
        context.limits.max_compute_workgroup_size_y,
        context.limits.max_compute_workgroup_size_z,
    ];
    let mut d = 0;
    while d < 3 {
        let value = raw[d];
        if context.check_limits {
            let limit = dimension_limits[d];
            if value > limit as i64 {
                let given = if value > u32::MAX as i64 {
                    u32::MAX
                } else {
                    value as u32
                };
                let mut message = String::new();
                message.push_str("@workgroup_size dimension ");
                message.push_str(dimension_name(d));
                message.push(' ');
                push_u64(&mut message, given as u64);
                message.push_str(" exceeds ");
                message.push_str(dimension_limit_name(d));
                message.push_str(" (limit ");
                push_u64(&mut message, limit as u64);
                message.push(')');
                return Err(InterfaceError::new(
                    InterfaceErrorKind::WorkgroupSizeTooLarge {
                        dimension: d as u8,
                        given,
                        limit,
                    },
                    message.as_str(),
                    attribute.args[d].span,
                ));
            }
        }
        if value > u32::MAX as i64 {
            let mut message = String::new();
            message.push_str("@workgroup_size dimension ");
            message.push_str(dimension_name(d));
            message.push_str(" does not fit in u32");
            return Err(InterfaceError::new(
                InterfaceErrorKind::InvalidWorkgroupSize,
                message.as_str(),
                attribute.args[d].span,
            ));
        }
        dimensions[d] = value as u32;
        d += 1;
    }

    if context.check_limits {
        let mut total: u64 = dimensions[0] as u64;
        total = total.saturating_mul(dimensions[1] as u64);
        total = total.saturating_mul(dimensions[2] as u64);
        let limit = context.limits.max_compute_invocations_per_workgroup;
        if total > limit as u64 {
            let mut message = String::new();
            message.push_str("@workgroup_size total invocations ");
            push_u64(&mut message, total);
            message.push_str(" exceeds max_compute_invocations_per_workgroup (limit ");
            push_u64(&mut message, limit as u64);
            message.push(')');
            return Err(InterfaceError::new(
                InterfaceErrorKind::WorkgroupInvocationsTooLarge { given: total, limit },
                message.as_str(),
                attribute.span,
            ));
        }
    }

    Ok(Some(dimensions))
}

fn dimension_name(dimension: usize) -> &'static str {
    match dimension {
        0 => "x",
        1 => "y",
        _ => "z",
    }
}

fn dimension_limit_name(dimension: usize) -> &'static str {
    match dimension {
        0 => "max_compute_workgroup_size_x",
        1 => "max_compute_workgroup_size_y",
        _ => "max_compute_workgroup_size_z",
    }
}

// ===========================================================================
// Entry points
// ===========================================================================

/// The stage attribute of a function, if it is an entry point.
///
/// Returns [`InterfaceErrorKind::MultipleStageAttributes`] when more than one
/// of `@vertex` / `@fragment` / `@compute` is present (including duplicates),
/// and [`InterfaceErrorKind::InvalidAttribute`] when a stage attribute carries
/// arguments.
fn function_stage(function: &FunctionDecl) -> Result<Option<ShaderStage>, InterfaceError> {
    let mut found: Option<ShaderStage> = None;
    let mut i = 0;
    while i < function.attributes.len() {
        let attr = &function.attributes[i];
        let mut stage: Option<ShaderStage> = None;
        if attr.name.as_str() == "vertex" {
            stage = Some(ShaderStage::Vertex);
        } else if attr.name.as_str() == "fragment" {
            stage = Some(ShaderStage::Fragment);
        } else if attr.name.as_str() == "compute" {
            stage = Some(ShaderStage::Compute);
        }
        if let Some(value) = stage {
            if !attr.args.is_empty() {
                let mut detail = String::new();
                detail.push_str("takes no arguments, but @");
                detail.push_str(value.as_str());
                detail.push_str(" was given arguments");
                return Err(invalid_attribute(value.as_str(), detail.as_str(), attr.span));
            }
            if found.is_some() {
                return Err(InterfaceError::new(
                    InterfaceErrorKind::MultipleStageAttributes,
                    "a function may have at most one of @vertex, @fragment or @compute",
                    attr.span,
                ));
            }
            found = Some(value);
        }
        i += 1;
    }
    Ok(found)
}

/// Reject IO attributes and `@workgroup_size` on a non-entry-point function.
fn validate_non_entry_point(function: &FunctionDecl) -> Result<(), InterfaceError> {
    let mut i = 0;
    while i < function.attributes.len() {
        if function.attributes[i].name.as_str() == "workgroup_size" {
            return Err(InterfaceError::new(
                InterfaceErrorKind::WorkgroupSizeNotAllowed,
                "@workgroup_size is only allowed on a compute entry point function",
                function.attributes[i].span,
            ));
        }
        i += 1;
    }
    let mut p = 0;
    while p < function.params.len() {
        if let Some(attribute) = first_io_attribute(&function.params[p].attributes) {
            let mut message = String::new();
            message.push_str("@");
            message.push_str(attribute.name.as_str());
            message.push_str(" may only be applied to an entry point parameter, an entry point return type or a struct member");
            return Err(InterfaceError::new(
                InterfaceErrorKind::IoAttributeOnNonEntryPoint,
                message.as_str(),
                attribute.span,
            ));
        }
        p += 1;
    }
    if let Some(result) = &function.result {
        if let Some(attribute) = first_io_attribute(&result.attributes) {
            let mut message = String::new();
            message.push_str("@");
            message.push_str(attribute.name.as_str());
            message.push_str(" may only be applied to an entry point parameter, an entry point return type or a struct member");
            return Err(InterfaceError::new(
                InterfaceErrorKind::IoAttributeOnNonEntryPoint,
                message.as_str(),
                attribute.span,
            ));
        }
    }
    Ok(())
}

fn validate_entry_point(
    module: &Module,
    function: &FunctionDecl,
    stage: ShaderStage,
    function_index: usize,
    context: &InterfaceValidationContext,
) -> Result<EntryPointInterface, InterfaceError> {
    let workgroup_size = validate_workgroup_size(module, function, stage, context)?;

    let mut inputs: Vec<StageIo> = Vec::new();
    let mut p = 0;
    while p < function.params.len() {
        let param = &function.params[p];
        collect_declaration_io(
            module,
            stage,
            IoDirection::Input,
            &param.attributes,
            &param.ty,
            param.name.as_str(),
            param.span,
            &mut inputs,
        )?;
        p += 1;
    }
    validate_io_set(
        context,
        stage,
        IoDirection::Input,
        &inputs,
        function.name.as_str(),
        function.name_span,
    )?;

    let mut outputs: Vec<StageIo> = Vec::new();
    match &function.result {
        Some(result) => {
            if stage == ShaderStage::Compute {
                let mut message = String::new();
                message.push_str("compute entry point `");
                message.push_str(&function.name);
                message.push_str("` must not have a return type");
                return Err(InterfaceError::new(
                    InterfaceErrorKind::ComputeMustNotReturn,
                    message.as_str(),
                    result.span,
                ));
            }
            collect_declaration_io(
                module,
                stage,
                IoDirection::Output,
                &result.attributes,
                &result.ty,
                "return",
                result.span,
                &mut outputs,
            )?;
        }
        None => {
            if stage == ShaderStage::Vertex {
                let mut message = String::new();
                message.push_str("vertex entry point `");
                message.push_str(&function.name);
                message.push_str("` must return a value");
                return Err(InterfaceError::new(
                    InterfaceErrorKind::MissingVertexReturn,
                    message.as_str(),
                    function.name_span,
                ));
            }
        }
    }
    validate_io_set(
        context,
        stage,
        IoDirection::Output,
        &outputs,
        function.name.as_str(),
        function.name_span,
    )?;

    if stage == ShaderStage::Vertex {
        let mut has_position = false;
        let mut k = 0;
        while k < outputs.len() {
            if outputs[k].builtin == Some(Builtin::Position) {
                has_position = true;
                break;
            }
            k += 1;
        }
        if !has_position {
            let mut message = String::new();
            message.push_str("vertex entry point `");
            message.push_str(&function.name);
            message.push_str("` must output @builtin(position)");
            return Err(InterfaceError::new(
                InterfaceErrorKind::MissingVertexPosition,
                message.as_str(),
                function.span,
            ));
        }
    }

    Ok(EntryPointInterface {
        name: copy_text(&function.name),
        stage,
        workgroup_size,
        inputs,
        outputs,
        function_index,
        span: function.span,
    })
}

// ===========================================================================
// Resource bindings
// ===========================================================================

fn resource_class(module: &Module, var: &VarDecl) -> Result<Option<ResourceClass>, InterfaceError> {
    let space = match &var.address_space {
        Some(value) => value.as_str(),
        None => "",
    };
    if space == "uniform" {
        return Ok(Some(ResourceClass::UniformBuffer));
    }
    if space == "storage" {
        return Ok(Some(ResourceClass::StorageBuffer));
    }
    if let Some(ty) = &var.ty {
        let resolved = resolve_alias(module, ty)?;
        let mut type_name: Option<&str> = None;
        match &resolved.kind {
            TypeKind::Named { name, .. } => type_name = Some(name.as_str()),
            TypeKind::Generic { name, .. } => type_name = Some(name.as_str()),
            _ => {}
        }
        if let Some(name) = type_name {
            if name == "sampler" || name == "sampler_comparison" {
                return Ok(Some(ResourceClass::Sampler));
            }
            if name == "binding_array" {
                return Ok(Some(ResourceClass::BindingArray));
            }
            if starts_with_text(name, "texture_") {
                return Ok(Some(ResourceClass::Texture));
            }
        }
    }
    if space == "handle" {
        return Ok(Some(ResourceClass::Other));
    }
    Ok(None)
}

fn validate_global_var_binding(
    module: &Module,
    context: &InterfaceValidationContext,
    var: &VarDecl,
    bindings: &mut Vec<BindingInterface>,
) -> Result<(), InterfaceError> {
    let mut group_attr: Option<&Attribute> = None;
    let mut binding_attr: Option<&Attribute> = None;
    let mut a = 0;
    while a < var.attributes.len() {
        let attribute = &var.attributes[a];
        if attribute.name.as_str() == "group" {
            if group_attr.is_some() {
                return Err(InterfaceError::new(
                    InterfaceErrorKind::DuplicateAttribute { attribute: "group" },
                    "duplicate @group attribute",
                    attribute.span,
                ));
            }
            group_attr = Some(attribute);
        } else if attribute.name.as_str() == "binding" {
            if binding_attr.is_some() {
                return Err(InterfaceError::new(
                    InterfaceErrorKind::DuplicateAttribute {
                        attribute: "binding",
                    },
                    "duplicate @binding attribute",
                    attribute.span,
                ));
            }
            binding_attr = Some(attribute);
        }
        a += 1;
    }

    let class = resource_class(module, var)?;
    if class.is_none() {
        let mut i = 0;
        while i < var.attributes.len() {
            let name = var.attributes[i].name.as_str();
            if name == "group" || name == "binding" {
                let mut message = String::new();
                message.push_str("@");
                message.push_str(name);
                message.push_str(" may only be applied to a resource variable (`");
                message.push_str(&var.name);
                message.push_str("` is not a uniform/storage/texture/sampler/binding_array resource)");
                return Err(InterfaceError::new(
                    InterfaceErrorKind::BindingOnNonResource,
                    message.as_str(),
                    var.attributes[i].span,
                ));
            }
            i += 1;
        }
        return Ok(());
    }
    let resource_class = match class {
        Some(value) => value,
        None => return Ok(()),
    };

    let group_attribute = match group_attr {
        Some(value) => value,
        None => {
            let mut message = String::new();
            message.push_str("resource variable `");
            message.push_str(&var.name);
            message.push_str("` is missing @group");
            return Err(InterfaceError::new(
                InterfaceErrorKind::MissingResourceBinding {
                    name: copy_text(&var.name),
                    attribute: "group",
                },
                message.as_str(),
                var.span,
            ));
        }
    };
    let binding_attribute = match binding_attr {
        Some(value) => value,
        None => {
            let mut message = String::new();
            message.push_str("resource variable `");
            message.push_str(&var.name);
            message.push_str("` is missing @binding");
            return Err(InterfaceError::new(
                InterfaceErrorKind::MissingResourceBinding {
                    name: copy_text(&var.name),
                    attribute: "binding",
                },
                message.as_str(),
                var.span,
            ));
        }
    };

    let group = parse_index_attr(module, group_attribute, "group")?;
    let binding = parse_index_attr(module, binding_attribute, "binding")?;

    let mut k = 0;
    let mut duplicate_name: Option<String> = None;
    while k < bindings.len() {
        if bindings[k].group == group && bindings[k].binding == binding {
            duplicate_name = Some(copy_text(&bindings[k].name));
            break;
        }
        k += 1;
    }
    if let Some(other_name) = duplicate_name {
        let mut message = String::new();
        message.push_str("resource variables `");
        message.push_str(&other_name);
        message.push_str("` and `");
        message.push_str(&var.name);
        message.push_str("` share @group(");
        push_u64(&mut message, group as u64);
        message.push_str(") @binding(");
        push_u64(&mut message, binding as u64);
        message.push(')');
        return Err(InterfaceError::new(
            InterfaceErrorKind::DuplicateBinding { group, binding },
            message.as_str(),
            var.span,
        ));
    }

    if context.check_limits {
        let max_groups = context.limits.max_bind_groups;
        if group >= max_groups {
            let mut message = String::new();
            message.push_str("resource variable `");
            message.push_str(&var.name);
            message.push_str("` uses @group(");
            push_u64(&mut message, group as u64);
            message.push_str(") but max_bind_groups is ");
            push_u64(&mut message, max_groups as u64);
            return Err(InterfaceError::new(
                InterfaceErrorKind::BindingGroupTooLarge {
                    group,
                    limit: max_groups,
                },
                message.as_str(),
                group_attribute.span,
            ));
        }
        let max_bindings = context.limits.max_bindings_per_bind_group;
        if binding >= max_bindings {
            let mut message = String::new();
            message.push_str("resource variable `");
            message.push_str(&var.name);
            message.push_str("` uses @binding(");
            push_u64(&mut message, binding as u64);
            message.push_str(") but max_bindings_per_bind_group is ");
            push_u64(&mut message, max_bindings as u64);
            return Err(InterfaceError::new(
                InterfaceErrorKind::BindingIndexTooLarge {
                    binding,
                    limit: max_bindings,
                },
                message.as_str(),
                binding_attribute.span,
            ));
        }
    }

    bindings.push(BindingInterface {
        name: copy_text(&var.name),
        group,
        binding,
        class: resource_class,
        address_space: var.address_space.clone(),
        access_mode: var.access_mode.clone(),
        ty: var.ty.clone(),
        span: var.span,
    });
    Ok(())
}

fn validate_bindings(
    module: &Module,
    context: &InterfaceValidationContext,
    bindings: &mut Vec<BindingInterface>,
) -> Result<(), InterfaceError> {
    let mut i = 0;
    while i < module.items.len() {
        if let ModuleItem::GlobalVar(var) = &module.items[i] {
            validate_global_var_binding(module, context, var, bindings)?;
        }
        i += 1;
    }
    Ok(())
}

// ===========================================================================
// Top-level validation
// ===========================================================================

/// Validate a WGSL module's entry-point interface and resource bindings and
/// return the extracted [`ShaderInterface`].
///
/// See the module documentation for the full list of rules, the validation
/// order and known deviations.
pub fn validate_shader_interface(
    module: &Module,
    context: &InterfaceValidationContext,
) -> Result<ShaderInterface, InterfaceError> {
    validate_struct_declarations(module, context)?;

    let mut interface = ShaderInterface {
        entry_points: Vec::new(),
        bindings: Vec::new(),
        span: module.span,
    };

    let mut i = 0;
    while i < module.items.len() {
        if let ModuleItem::Function(function) = &module.items[i] {
            match function_stage(function)? {
                Some(stage) => {
                    let mut k = 0;
                    while k < interface.entry_points.len() {
                        if interface.entry_points[k].name.as_str() == function.name.as_str() {
                            let mut message = String::new();
                            message.push_str("duplicate entry point name `");
                            message.push_str(&function.name);
                            message.push('`');
                            return Err(InterfaceError::new(
                                InterfaceErrorKind::DuplicateEntryPointName {
                                    name: copy_text(&function.name),
                                },
                                message.as_str(),
                                function.name_span,
                            ));
                        }
                        k += 1;
                    }
                    let entry = validate_entry_point(module, function, stage, i, context)?;
                    interface.entry_points.push(entry);
                }
                None => validate_non_entry_point(function)?,
            }
        }
        i += 1;
    }

    validate_bindings(module, context, &mut interface.bindings)?;
    Ok(interface)
}

// ===========================================================================
// Inter-stage matching
// ===========================================================================

/// Match a validated vertex entry point's outputs against a validated fragment
/// entry point's inputs by `@location`.
///
/// For every user-defined fragment input:
///
/// 1. the vertex entry point must have an output at the same location
///    ([`InterfaceErrorKind::MissingVertexOutput`]);
/// 2. the effective interpolation (type and sampling) must match
///    ([`InterfaceErrorKind::InterStageInterpolationMismatch`]);
/// 3. the resolved scalar/vector type must be identical
///    ([`InterfaceErrorKind::InterStageTypeMismatch`]).
///
/// Extra vertex outputs are allowed; built-ins are matched by the built-in
/// table and the vertex-position requirement rather than by this function.
/// The function also verifies that `vertex` is a vertex entry point and
/// `fragment` is a fragment entry point
/// ([`InterfaceErrorKind::WrongStage`]).
pub fn validate_inter_stage(
    vertex: &EntryPointInterface,
    fragment: &EntryPointInterface,
) -> Result<(), InterfaceError> {
    if vertex.stage != ShaderStage::Vertex {
        let mut message = String::new();
        message.push_str("expected a vertex entry point for inter-stage matching, found a ");
        message.push_str(vertex.stage.as_str());
        message.push_str(" entry point");
        return Err(InterfaceError::new(
            InterfaceErrorKind::WrongStage {
                expected: ShaderStage::Vertex,
                found: vertex.stage,
            },
            message.as_str(),
            vertex.span,
        ));
    }
    if fragment.stage != ShaderStage::Fragment {
        let mut message = String::new();
        message.push_str("expected a fragment entry point for inter-stage matching, found a ");
        message.push_str(fragment.stage.as_str());
        message.push_str(" entry point");
        return Err(InterfaceError::new(
            InterfaceErrorKind::WrongStage {
                expected: ShaderStage::Fragment,
                found: fragment.stage,
            },
            message.as_str(),
            fragment.span,
        ));
    }

    let mut i = 0;
    while i < fragment.inputs.len() {
        let input = &fragment.inputs[i];
        if let Some(location) = input.location {
            let mut matched: Option<&StageIo> = None;
            let mut k = 0;
            while k < vertex.outputs.len() {
                if vertex.outputs[k].location == Some(location) {
                    matched = Some(&vertex.outputs[k]);
                    break;
                }
                k += 1;
            }
            let output = match matched {
                Some(value) => value,
                None => {
                    let mut message = String::new();
                    message.push_str("fragment input `");
                    message.push_str(&input.name);
                    message.push_str("` at @location(");
                    push_u64(&mut message, location as u64);
                    message.push_str(") is not provided by the vertex entry point `");
                    message.push_str(&vertex.name);
                    message.push('`');
                    return Err(InterfaceError::new(
                        InterfaceErrorKind::MissingVertexOutput {
                            location,
                            name: copy_text(&input.name),
                        },
                        message.as_str(),
                        input.span,
                    ));
                }
            };
            if output.interpolation != input.interpolation {
                let mut message = String::new();
                message.push_str("fragment input `");
                message.push_str(&input.name);
                message.push_str("` at @location(");
                push_u64(&mut message, location as u64);
                message.push_str(") has different interpolation than vertex output `");
                message.push_str(&output.name);
                message.push('`');
                return Err(InterfaceError::new(
                    InterfaceErrorKind::InterStageInterpolationMismatch {
                        location,
                        vertex: output.interpolation,
                        fragment: input.interpolation,
                    },
                    message.as_str(),
                    input.span,
                ));
            }
            if output.ty != input.ty {
                let mut message = String::new();
                message.push_str("fragment input `");
                message.push_str(&input.name);
                message.push_str("` at @location(");
                push_u64(&mut message, location as u64);
                message.push_str(") has type ");
                message.push_str(input.ty.describe().as_str());
                message.push_str(", but vertex output `");
                message.push_str(&output.name);
                message.push_str("` has type ");
                message.push_str(output.ty.describe().as_str());
                return Err(InterfaceError::new(
                    InterfaceErrorKind::InterStageTypeMismatch {
                        location,
                        vertex: output.ty,
                        fragment: input.ty,
                    },
                    message.as_str(),
                    input.span,
                ));
            }
        }
        i += 1;
    }
    Ok(())
}
