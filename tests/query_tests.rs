//! Upstream-derived tests for query-set, query-use, pass-timestamp-write and
//! query-resolve validation in `src/query.rs`.
//!
//! Expected values are hand-written from the pinned upstream sources at
//! commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `wgpu-core/src/device/resource.rs` ~5645-5690:
//!   `Device::create_query_set_inner` (feature gate by query type, `ZeroCount`,
//!   `TooManyQueries`) and `resource::CreateQuerySetError` ~3389-3409;
//! * `wgpu-core/src/command/query.rs` ~127-292: `SimplifiedQueryType`,
//!   `QueryUseError`, `ResolveError` and `QuerySet::validate_query`;
//! * `wgpu-core/src/command/query.rs` ~496-582: the encoder
//!   `write_timestamp` feature gate and the pure checks of
//!   `resolve_query_set` (alignment, usage, overrun, stride, buffer overrun);
//! * `wgpu-core/src/command/mod.rs` ~971-1025 and ~1771-1789:
//!   `validate_pass_timestamp_writes` and `TimestampWritesError`;
//! * `wgpu-types/src/lib.rs`: `QUERY_RESOLVE_BUFFER_ALIGNMENT`,
//!   `QUERY_SET_MAX_QUERIES`, `QUERY_SIZE`, `QuerySetDescriptor`, `QueryType`
//!   and `PipelineStatisticsTypes`.
//!
//! The `wgpu-types` 31.0.1 dev-dependency is the differential oracle for the
//! data model (constants, pipeline-statistics bits, query-type element counts,
//! feature names and the upstream feature bitmask). The validators live in
//! `wgpu-core`, so their expected behaviour is transcribed into independent
//! oracle functions below and additionally pinned by explicit golden cases for
//! check ordering and error payloads.
//!
//! Port-local adaptation covered here: the query features absent from the
//! crate's 32-bit `Features` are supplied by `QueryFeatureToggles`, with
//! `QueryFeature` as the missing-feature error payload. See the table in
//! `src/query.rs`.

mod common;

use common::upstream_buffer_usage;
use wgpu_rattle::copy_command::BufferInfo;
use wgpu_rattle::flags::BufferUsages;
use wgpu_rattle::query::*;
use wgpu_types as up;

// ---------------------------------------------------------------------------
// Toggle masks and translation helpers
// ---------------------------------------------------------------------------

const TS_QUERY: u8 = 1 << 0;
const PS_QUERY: u8 = 1 << 1;
const TS_ENCODERS: u8 = 1 << 2;
const TS_PASSES: u8 = 1 << 3;
const ALL_TOGGLES: u8 = (1 << 4) - 1;
const TOGGLE_COMBINATIONS: u8 = 16;

fn toggles_from_mask(mask: u8) -> QueryFeatureToggles {
    assert!(mask < TOGGLE_COMBINATIONS);
    QueryFeatureToggles {
        timestamp_query: mask & TS_QUERY != 0,
        pipeline_statistics_query: mask & PS_QUERY != 0,
        timestamp_query_inside_encoders: mask & TS_ENCODERS != 0,
        timestamp_query_inside_passes: mask & TS_PASSES != 0,
    }
}

/// The same toggle mask expressed as upstream's feature bitmask.
fn upstream_features_from_mask(mask: u8) -> up::Features {
    let mut features = up::Features::empty();
    if mask & TS_QUERY != 0 {
        features = features.union(up::Features::TIMESTAMP_QUERY);
    }
    if mask & PS_QUERY != 0 {
        features = features.union(up::Features::PIPELINE_STATISTICS_QUERY);
    }
    if mask & TS_ENCODERS != 0 {
        features = features.union(up::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    }
    if mask & TS_PASSES != 0 {
        features = features.union(up::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
    }
    features
}

/// Map the port's bitflags value to the upstream bitflags value by name.
fn upstream_ps(statistics: PipelineStatisticsTypes) -> up::PipelineStatisticsTypes {
    let mut out = up::PipelineStatisticsTypes::empty();
    if statistics.contains(PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS) {
        out = out.union(up::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS);
    }
    if statistics.contains(PipelineStatisticsTypes::CLIPPER_INVOCATIONS) {
        out = out.union(up::PipelineStatisticsTypes::CLIPPER_INVOCATIONS);
    }
    if statistics.contains(PipelineStatisticsTypes::CLIPPER_PRIMITIVES_OUT) {
        out = out.union(up::PipelineStatisticsTypes::CLIPPER_PRIMITIVES_OUT);
    }
    if statistics.contains(PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS) {
        out = out.union(up::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS);
    }
    if statistics.contains(PipelineStatisticsTypes::COMPUTE_SHADER_INVOCATIONS) {
        out = out.union(up::PipelineStatisticsTypes::COMPUTE_SHADER_INVOCATIONS);
    }
    out
}

fn upstream_query_type(query_type: QueryType) -> up::QueryType {
    match query_type {
        QueryType::Occlusion => up::QueryType::Occlusion,
        QueryType::Timestamp => up::QueryType::Timestamp,
        QueryType::PipelineStatistics(statistics) => {
            up::QueryType::PipelineStatistics(upstream_ps(statistics))
        }
    }
}

/// All 32 pipeline-statistics bit combinations (including the empty set).
fn all_ps_types() -> Vec<PipelineStatisticsTypes> {
    let mut out = Vec::new();
    let mut bits = 0u8;
    while bits < 32 {
        out.push(PipelineStatisticsTypes::from_bits(bits).unwrap());
        bits += 1;
    }
    out
}

/// Occlusion, timestamp and every pipeline-statistics bit combination: 34
/// query types.
fn all_query_types() -> Vec<QueryType> {
    let mut out = Vec::new();
    out.push(QueryType::Occlusion);
    out.push(QueryType::Timestamp);
    let ps_types = all_ps_types();
    let mut index = 0;
    while index < ps_types.len() {
        out.push(QueryType::PipelineStatistics(ps_types[index]));
        index += 1;
    }
    out
}

fn representative_query_types() -> Vec<QueryType> {
    vec![
        QueryType::Occlusion,
        QueryType::Timestamp,
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
        QueryType::PipelineStatistics(PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS),
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
    ]
}

fn pst(ty: QueryType, count: u32) -> QuerySetInfo {
    QuerySetInfo::new(ty, count)
}

fn desc(ty: QueryType, count: u32) -> QuerySetDescriptor {
    QuerySetDescriptor { ty, count }
}

fn dest(size: u64) -> BufferInfo {
    BufferInfo::new(size, BufferUsages::QUERY_RESOLVE)
}

// ---------------------------------------------------------------------------
// Independent oracles transcribed from the upstream validators
// ---------------------------------------------------------------------------

/// Transcription of `Device::create_query_set_inner`'s validation part.
fn oracle_validate_query_set(
    ty: QueryType,
    count: u32,
    mask: u8,
) -> Result<QuerySetInfo, CreateQuerySetError> {
    let features = upstream_features_from_mask(mask);

    match ty {
        QueryType::Occlusion => {}
        QueryType::Timestamp => {
            if !features.contains(up::Features::TIMESTAMP_QUERY) {
                return Err(CreateQuerySetError::MissingFeatures(
                    QueryFeature::TimestampQuery,
                ));
            }
        }
        QueryType::PipelineStatistics(_) => {
            if !features.contains(up::Features::PIPELINE_STATISTICS_QUERY) {
                return Err(CreateQuerySetError::MissingFeatures(
                    QueryFeature::PipelineStatisticsQuery,
                ));
            }
        }
    }

    if count == 0 {
        return Err(CreateQuerySetError::ZeroCount);
    }
    let maximum = up::QUERY_SET_MAX_QUERIES;
    if count > maximum {
        return Err(CreateQuerySetError::TooManyQueries { count, maximum });
    }

    // Upstream's resolve step computes the element count from `desc.ty`.
    let elements_per_query = match ty {
        QueryType::Occlusion => 1,
        QueryType::Timestamp => 1,
        QueryType::PipelineStatistics(statistics) => {
            upstream_ps(statistics).bits().count_ones()
        }
    };
    let stride = elements_per_query * up::QUERY_SIZE;
    Ok(QuerySetInfo {
        ty,
        count,
        elements_per_query,
        query_size: up::QUERY_SIZE,
        stride,
    })
}

/// Transcription of `QuerySet::validate_query` including the `QueryResetMap`
/// usage side effect. Returns the result and the expected tracker state after
/// the call (`pre_used` is the state before the call).
fn oracle_validate_query_use(
    query_set: &QuerySetInfo,
    query_type: SimplifiedQueryType,
    query_index: u32,
    pre_used: &[bool],
    tracking: bool,
) -> (Result<(), QueryUseError>, Vec<bool>) {
    let mut state = pre_used.to_vec();

    // "NOTE: Further code assumes the index is good, so do this first."
    if query_index >= query_set.count {
        return (
            Err(QueryUseError::OutOfBounds {
                query_index,
                query_set_size: query_set.count,
            }),
            state,
        );
    }

    if tracking {
        let slot = &mut state[query_index as usize];
        let was_used = *slot;
        *slot = true;
        if was_used {
            return (
                Err(QueryUseError::UsedTwiceInsideRenderpass { query_index }),
                state,
            );
        }
    }

    let set_type = SimplifiedQueryType::from(query_set.ty);
    if set_type != query_type {
        return (
            Err(QueryUseError::IncompatibleType {
                set_type,
                query_type,
            }),
            state,
        );
    }

    (Ok(()), state)
}

/// Transcription of `CommandEncoder::validate_pass_timestamp_writes`.
///
/// `[beginning, end].into_iter().flatten()` checks the beginning index first,
/// then the end index; only then are the equal/missing index rules applied.
fn oracle_validate_pass_timestamp_writes(
    timestamp_writes: &PassTimestampWrites,
    mask: u8,
) -> Result<(), PassTimestampWritesError> {
    let features = upstream_features_from_mask(mask);
    if !features.contains(up::Features::TIMESTAMP_QUERY) {
        return Err(PassTimestampWritesError::MissingFeatures(
            QueryFeature::TimestampQuery,
        ));
    }

    let set = &timestamp_writes.query_set;
    let mut pre_used = Vec::new();
    let mut i = 0;
    while i < set.count {
        pre_used.push(false);
        i += 1;
    }

    let mut indices = [None, None];
    indices[0] = timestamp_writes.beginning_of_pass_write_index;
    indices[1] = timestamp_writes.end_of_pass_write_index;
    let mut index = 0;
    while index < 2 {
        match indices[index] {
            Some(idx) => {
                let (result, _) = oracle_validate_query_use(
                    set,
                    SimplifiedQueryType::Timestamp,
                    idx,
                    &pre_used,
                    false,
                );
                match result {
                    Ok(()) => {}
                    Err(error) => {
                        return Err(PassTimestampWritesError::QueryUse(error));
                    }
                }
            }
            None => {}
        }
        index += 1;
    }

    match (
        timestamp_writes.beginning_of_pass_write_index,
        timestamp_writes.end_of_pass_write_index,
    ) {
        (Some(begin), Some(end)) => {
            if begin == end {
                return Err(PassTimestampWritesError::TimestampWrites(
                    TimestampWritesError::IndicesEqual { idx: begin },
                ));
            }
        }
        _ => {}
    }

    if timestamp_writes.beginning_of_pass_write_index.is_none()
        && timestamp_writes.end_of_pass_write_index.is_none()
    {
        return Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesMissing,
        ));
    }

    Ok(())
}

/// Element count per query, computed from upstream `PipelineStatisticsTypes`.
fn oracle_elements_per_query(ty: QueryType) -> u32 {
    match ty {
        QueryType::Occlusion => 1,
        QueryType::Timestamp => 1,
        QueryType::PipelineStatistics(statistics) => {
            upstream_ps(statistics).bits().count_ones()
        }
    }
}

/// Transcription of the pure part of `resolve_query_set` (~520-582).
fn oracle_validate_query_resolve(
    query_set: &QuerySetInfo,
    start_query: u32,
    query_count: u32,
    destination_offset: u64,
    destination_size: u64,
    destination_usage: BufferUsages,
) -> Result<QueryResolveInfo, ResolveError> {
    // 1. Alignment predicate, using upstream's alignment constant and a plain
    //    remainder (no helper from the port).
    if destination_offset % up::QUERY_RESOLVE_BUFFER_ALIGNMENT != 0 {
        return Err(ResolveError::BufferOffsetAlignment);
    }

    // 2. Buffer usage through the upstream BufferUsages representation.
    let usage = upstream_buffer_usage(destination_usage);
    if !usage.contains(up::BufferUsages::QUERY_RESOLVE) {
        return Err(ResolveError::MissingBufferUsage {
            actual: destination_usage,
            expected: BufferUsages::QUERY_RESOLVE,
        });
    }

    // 3. Query overrun, computed in u64 exactly like upstream.
    let end_query = u64::from(start_query) + u64::from(query_count);
    if end_query > u64::from(query_set.count) {
        return Err(ResolveError::QueryOverrun {
            start_query,
            end_query,
            query_set_size: query_set.count,
        });
    }
    let end_query_u32 = end_query as u32;

    // 4. Stride from the query type and bytes used.
    let elements_per_query = oracle_elements_per_query(query_set.ty);
    let stride = elements_per_query * up::QUERY_SIZE;
    let bytes_used = u64::from(stride) * u64::from(query_count);
    let buffer_start_offset = destination_offset;

    // 5. Buffer end: checked_add and containment in one step, as upstream's
    //    `.filter(|end| *end <= buffer.size)`.
    let buffer_end_offset = match buffer_start_offset.checked_add(bytes_used) {
        Some(end) => {
            if end <= destination_size {
                end
            } else {
                return Err(ResolveError::BufferOverrun {
                    start_query,
                    end_query: end_query_u32,
                    stride,
                    buffer_size: destination_size,
                    buffer_start_offset,
                    bytes_used,
                });
            }
        }
        None => {
            return Err(ResolveError::BufferOverrun {
                start_query,
                end_query: end_query_u32,
                stride,
                buffer_size: destination_size,
                buffer_start_offset,
                bytes_used,
            });
        }
    };

    Ok(QueryResolveInfo {
        start_query,
        end_query: end_query_u32,
        stride,
        bytes_used,
        buffer_start_offset,
        buffer_end_offset,
    })
}

// ---------------------------------------------------------------------------
// Constants and data model
// ---------------------------------------------------------------------------

#[test]
fn query_constants_match_upstream() {
    assert_eq!(
        QUERY_RESOLVE_BUFFER_ALIGNMENT,
        up::QUERY_RESOLVE_BUFFER_ALIGNMENT
    );
    assert_eq!(QUERY_SET_MAX_QUERIES, up::QUERY_SET_MAX_QUERIES);
    assert_eq!(QUERY_SIZE, up::QUERY_SIZE);

    assert_eq!(QUERY_RESOLVE_BUFFER_ALIGNMENT, 256);
    assert_eq!(QUERY_SET_MAX_QUERIES, 4096);
    assert_eq!(QUERY_SIZE, 8);
}

#[test]
fn pipeline_statistics_flags_match_upstream_bits() {
    assert_eq!(
        PipelineStatisticsTypes::empty().bits(),
        up::PipelineStatisticsTypes::empty().bits()
    );
    assert_eq!(
        PipelineStatisticsTypes::all().bits(),
        up::PipelineStatisticsTypes::all().bits()
    );
    assert_eq!(PipelineStatisticsTypes::all().bits(), 0b1_1111);
    assert_eq!(
        PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS.bits(),
        up::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS.bits()
    );
    assert_eq!(
        PipelineStatisticsTypes::CLIPPER_INVOCATIONS.bits(),
        up::PipelineStatisticsTypes::CLIPPER_INVOCATIONS.bits()
    );
    assert_eq!(
        PipelineStatisticsTypes::CLIPPER_PRIMITIVES_OUT.bits(),
        up::PipelineStatisticsTypes::CLIPPER_PRIMITIVES_OUT.bits()
    );
    assert_eq!(
        PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS.bits(),
        up::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS.bits()
    );
    assert_eq!(
        PipelineStatisticsTypes::COMPUTE_SHADER_INVOCATIONS.bits(),
        up::PipelineStatisticsTypes::COMPUTE_SHADER_INVOCATIONS.bits()
    );
    assert_eq!(PipelineStatisticsTypes::KNOWN.bits(), 0b1_1111);

    // All 256 raw bit patterns: `bits`, `count_ones`, `from_bits` acceptance
    // and truncation agree with upstream's bitflags value.
    let mut raw = 0u16;
    while raw < 256 {
        let bits = raw as u8;
        let ours = PipelineStatisticsTypes(bits);
        assert_eq!(ours.bits(), bits);
        assert_eq!(ours.count_ones(), u32::from(bits.count_ones()));

        let up_accepts = up::PipelineStatisticsTypes::from_bits(bits).is_some();
        assert_eq!(PipelineStatisticsTypes::from_bits(bits).is_some(), up_accepts);

        let up_truncated = up::PipelineStatisticsTypes::from_bits_truncate(bits);
        assert_eq!(
            PipelineStatisticsTypes::from_bits_truncate(bits).bits(),
            up_truncated.bits()
        );
        if bits < 32 {
            assert_eq!(
                ours.count_ones(),
                up::PipelineStatisticsTypes::from_bits(bits)
                    .unwrap()
                    .bits()
                    .count_ones()
            );
        }
        raw += 1;
    }
}

#[test]
fn pipeline_statistics_unknown_bits_are_rejected_by_from_bits_but_counted() {
    assert!(PipelineStatisticsTypes::from_bits(32).is_none());
    assert!(PipelineStatisticsTypes::from_bits(0xff).is_none());
    assert!(up::PipelineStatisticsTypes::from_bits(32).is_none());
    assert!(up::PipelineStatisticsTypes::from_bits(0xff).is_none());

    assert_eq!(
        PipelineStatisticsTypes::from_bits_truncate(0xff),
        PipelineStatisticsTypes::all()
    );
    assert_eq!(
        PipelineStatisticsTypes::from_bits_truncate(0xff).bits(),
        up::PipelineStatisticsTypes::from_bits_truncate(0xff).bits()
    );

    // `create_query_set_inner` never rejects unknown bits; the resolve stride
    // is `ps.bits().count_ones()` on the raw value.
    assert_eq!(PipelineStatisticsTypes(0xff).count_ones(), 8);
    assert_eq!(PipelineStatisticsTypes(0xe0).count_ones(), 3);
    assert_eq!(PipelineStatisticsTypes::all().count_ones(), 5);
    assert_eq!(PipelineStatisticsTypes::empty().count_ones(), 0);
}

#[test]
fn pipeline_statistics_boolean_operations_match_upstream() {
    let mut a_bits = 0u8;
    while a_bits < 32 {
        let ours_a = PipelineStatisticsTypes::from_bits(a_bits).unwrap();
        let up_a = up::PipelineStatisticsTypes::from_bits(a_bits).unwrap();
        let mut b_bits = 0u8;
        while b_bits < 32 {
            let ours_b = PipelineStatisticsTypes::from_bits(b_bits).unwrap();
            let up_b = up::PipelineStatisticsTypes::from_bits(b_bits).unwrap();

            assert_eq!(ours_a.contains(ours_b), up_a.contains(up_b));
            assert_eq!(ours_a.intersects(ours_b), up_a.intersects(up_b));
            assert_eq!(ours_a.union(ours_b).bits(), up_a.union(up_b).bits());
            assert_eq!(
                ours_a.intersection(ours_b).bits(),
                up_a.intersection(up_b).bits()
            );
            assert_eq!(
                ours_a.difference(ours_b).bits(),
                up_a.difference(up_b).bits()
            );
            b_bits += 1;
        }
        a_bits += 1;
    }

    assert!(PipelineStatisticsTypes::empty().is_empty());
    assert!(!PipelineStatisticsTypes::all().is_empty());
    assert!(PipelineStatisticsTypes::all().contains(
        PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
            .union(PipelineStatisticsTypes::COMPUTE_SHADER_INVOCATIONS)
    ));
    assert!(!PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
        .intersects(PipelineStatisticsTypes::CLIPPER_INVOCATIONS));
}

#[test]
fn query_type_elements_and_simplified_mapping() {
    assert_eq!(QueryType::Occlusion.elements_per_query(), 1);
    assert_eq!(QueryType::Timestamp.elements_per_query(), 1);
    assert_eq!(
        QueryType::Occlusion.simplified(),
        SimplifiedQueryType::Occlusion
    );
    assert_eq!(
        QueryType::Timestamp.simplified(),
        SimplifiedQueryType::Timestamp
    );
    assert_eq!(
        SimplifiedQueryType::from(QueryType::Occlusion),
        SimplifiedQueryType::Occlusion
    );
    assert_eq!(
        SimplifiedQueryType::from(QueryType::Timestamp),
        SimplifiedQueryType::Timestamp
    );

    let ps_types = all_ps_types();
    let mut index = 0;
    while index < ps_types.len() {
        let statistics = ps_types[index];
        let ty = QueryType::PipelineStatistics(statistics);
        assert_eq!(
            ty.elements_per_query(),
            upstream_ps(statistics).bits().count_ones()
        );
        assert_eq!(ty.simplified(), SimplifiedQueryType::PipelineStatistics);
        assert_eq!(
            SimplifiedQueryType::from(ty),
            SimplifiedQueryType::PipelineStatistics
        );
        index += 1;
    }

    // The simplified type ignores which statistics bits are selected.
    assert_eq!(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()).simplified(),
        SimplifiedQueryType::PipelineStatistics
    );
    assert_eq!(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()).simplified(),
        SimplifiedQueryType::PipelineStatistics
    );
}

#[test]
fn query_set_info_new_computes_elements_size_and_stride() {
    let counts = [0u32, 1, 2, 4096, u32::MAX];
    let mut ci = 0;
    while ci < counts.len() {
        let count = counts[ci];

        let occlusion = QuerySetInfo::new(QueryType::Occlusion, count);
        assert_eq!(occlusion.ty, QueryType::Occlusion);
        assert_eq!(occlusion.count, count);
        assert_eq!(occlusion.elements_per_query, 1);
        assert_eq!(occlusion.query_size, QUERY_SIZE);
        assert_eq!(occlusion.stride, 8);

        let timestamp = QuerySetInfo::new(QueryType::Timestamp, count);
        assert_eq!(timestamp.elements_per_query, 1);
        assert_eq!(timestamp.query_size, 8);
        assert_eq!(timestamp.stride, 8);

        let empty = QuerySetInfo::new(
            QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
            count,
        );
        assert_eq!(empty.elements_per_query, 0);
        assert_eq!(empty.stride, 0);

        let all = QuerySetInfo::new(
            QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
            count,
        );
        assert_eq!(all.elements_per_query, 5);
        assert_eq!(all.stride, 40);
        ci += 1;
    }

    let ps_types = all_ps_types();
    let mut index = 0;
    while index < ps_types.len() {
        let statistics = ps_types[index];
        let count = 7u32;
        let info = QuerySetInfo::new(QueryType::PipelineStatistics(statistics), count);
        let expected_elements = upstream_ps(statistics).bits().count_ones();
        assert_eq!(info.elements_per_query, expected_elements);
        assert_eq!(info.query_size, up::QUERY_SIZE);
        assert_eq!(info.stride, expected_elements * up::QUERY_SIZE);
        assert_eq!(info.count, count);
        index += 1;
    }
}

#[test]
fn query_feature_toggles_map_to_upstream_features() {
    assert_eq!(QueryFeatureToggles::default(), QueryFeatureToggles::NONE);
    assert_eq!(QueryFeatureToggles::none(), QueryFeatureToggles::NONE);
    assert_eq!(QueryFeatureToggles::all(), QueryFeatureToggles::ALL);

    // Every one of the 16 toggle combinations maps by name to the same
    // upstream `Features` membership for all four query features.
    let mut mask = 0u8;
    while mask < TOGGLE_COMBINATIONS {
        let toggles = toggles_from_mask(mask);
        let features = upstream_features_from_mask(mask);

        assert_eq!(
            toggles.contains(QueryFeature::TimestampQuery),
            features.contains(up::Features::TIMESTAMP_QUERY)
        );
        assert_eq!(
            toggles.contains(QueryFeature::PipelineStatisticsQuery),
            features.contains(up::Features::PIPELINE_STATISTICS_QUERY)
        );
        assert_eq!(
            toggles.contains(QueryFeature::TimestampQueryInsideEncoders),
            features.contains(up::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
        );
        assert_eq!(
            toggles.contains(QueryFeature::TimestampQueryInsidePasses),
            features.contains(up::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
        );
        mask += 1;
    }

    assert_eq!(
        QueryFeatureToggles::none().with_timestamp_query(true),
        QueryFeatureToggles {
            timestamp_query: true,
            pipeline_statistics_query: false,
            timestamp_query_inside_encoders: false,
            timestamp_query_inside_passes: false,
        }
    );
    assert_eq!(
        QueryFeatureToggles::none().with_pipeline_statistics_query(true),
        QueryFeatureToggles {
            timestamp_query: false,
            pipeline_statistics_query: true,
            timestamp_query_inside_encoders: false,
            timestamp_query_inside_passes: false,
        }
    );
    assert_eq!(
        QueryFeatureToggles::none()
            .with_timestamp_query_inside_encoders(true)
            .with_timestamp_query_inside_passes(true),
        QueryFeatureToggles {
            timestamp_query: false,
            pipeline_statistics_query: false,
            timestamp_query_inside_encoders: true,
            timestamp_query_inside_passes: true,
        }
    );
    assert_eq!(
        QueryFeatureToggles::none()
            .with_timestamp_query(true)
            .with_pipeline_statistics_query(true)
            .with_timestamp_query_inside_encoders(true)
            .with_timestamp_query_inside_passes(true),
        QueryFeatureToggles::ALL
    );
}

#[test]
fn query_set_descriptor_matches_upstream_shape() {
    let ours = QuerySetDescriptor {
        ty: QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
        count: 7,
    };
    let upstream: up::QuerySetDescriptor<()> = up::QuerySetDescriptor {
        label: (),
        ty: upstream_query_type(ours.ty),
        count: ours.count,
    };
    assert_eq!(upstream.count, 7);
    assert!(matches!(
        upstream.ty,
        up::QueryType::PipelineStatistics(statistics) if statistics == up::PipelineStatisticsTypes::all()
    ));

    let timestamp: up::QuerySetDescriptor<()> = up::QuerySetDescriptor {
        label: (),
        ty: upstream_query_type(QueryType::Timestamp),
        count: 3,
    };
    assert!(matches!(timestamp.ty, up::QueryType::Timestamp));
}

// ---------------------------------------------------------------------------
// validate_query_set_descriptor
// ---------------------------------------------------------------------------

#[test]
fn create_query_set_golden_cases() {
    let all = ALL_TOGGLES;

    // Occlusion needs no feature.
    assert_eq!(
        validate_query_set_descriptor(&desc(QueryType::Occlusion, 1), toggles_from_mask(0)),
        Ok(QuerySetInfo {
            ty: QueryType::Occlusion,
            count: 1,
            elements_per_query: 1,
            query_size: 8,
            stride: 8,
        })
    );
    assert_eq!(
        validate_query_set_descriptor(&desc(QueryType::Occlusion, 0), toggles_from_mask(all)),
        Err(CreateQuerySetError::ZeroCount)
    );
    assert_eq!(
        validate_query_set_descriptor(&desc(QueryType::Occlusion, 4097), toggles_from_mask(0)),
        Err(CreateQuerySetError::TooManyQueries {
            count: 4097,
            maximum: 4096,
        })
    );

    // Timestamp feature gate. It precedes the zero/too-many count checks.
    assert_eq!(
        validate_query_set_descriptor(&desc(QueryType::Timestamp, 1), toggles_from_mask(0)),
        Err(CreateQuerySetError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
    assert_eq!(
        validate_query_set_descriptor(
            &desc(QueryType::Timestamp, 1),
            toggles_from_mask(PS_QUERY | TS_ENCODERS | TS_PASSES)
        ),
        Err(CreateQuerySetError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
    assert_eq!(
        validate_query_set_descriptor(&desc(QueryType::Timestamp, 0), toggles_from_mask(0)),
        Err(CreateQuerySetError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
    assert_eq!(
        validate_query_set_descriptor(&desc(QueryType::Timestamp, 4097), toggles_from_mask(0)),
        Err(CreateQuerySetError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
    assert_eq!(
        validate_query_set_descriptor(&desc(QueryType::Timestamp, 0), toggles_from_mask(TS_QUERY)),
        Err(CreateQuerySetError::ZeroCount)
    );
    assert_eq!(
        validate_query_set_descriptor(
            &desc(QueryType::Timestamp, 4097),
            toggles_from_mask(TS_QUERY)
        ),
        Err(CreateQuerySetError::TooManyQueries {
            count: 4097,
            maximum: 4096,
        })
    );
    assert_eq!(
        validate_query_set_descriptor(
            &desc(QueryType::Timestamp, 4096),
            toggles_from_mask(TS_QUERY)
        ),
        Ok(QuerySetInfo::new(QueryType::Timestamp, 4096))
    );

    // Pipeline-statistics feature gate, also before the count checks.
    let ps_all = QueryType::PipelineStatistics(PipelineStatisticsTypes::all());
    assert_eq!(
        validate_query_set_descriptor(&desc(ps_all, 1), toggles_from_mask(0)),
        Err(CreateQuerySetError::MissingFeatures(
            QueryFeature::PipelineStatisticsQuery
        ))
    );
    assert_eq!(
        validate_query_set_descriptor(
            &desc(ps_all, 1),
            toggles_from_mask(TS_QUERY | TS_ENCODERS | TS_PASSES)
        ),
        Err(CreateQuerySetError::MissingFeatures(
            QueryFeature::PipelineStatisticsQuery
        ))
    );
    assert_eq!(
        validate_query_set_descriptor(&desc(ps_all, 0), toggles_from_mask(0)),
        Err(CreateQuerySetError::MissingFeatures(
            QueryFeature::PipelineStatisticsQuery
        ))
    );
    assert_eq!(
        validate_query_set_descriptor(&desc(ps_all, 0), toggles_from_mask(PS_QUERY)),
        Err(CreateQuerySetError::ZeroCount)
    );
    assert_eq!(
        validate_query_set_descriptor(
            &desc(ps_all, 4096),
            toggles_from_mask(PS_QUERY)
        ),
        Ok(QuerySetInfo::new(ps_all, 4096))
    );
    assert_eq!(
        validate_query_set_descriptor(
            &desc(ps_all, 4097),
            toggles_from_mask(PS_QUERY)
        ),
        Err(CreateQuerySetError::TooManyQueries {
            count: 4097,
            maximum: 4096,
        })
    );

    // All five statistics -> 40 bytes per query.
    let info = validate_query_set_descriptor(&desc(ps_all, 1), toggles_from_mask(PS_QUERY))
        .unwrap();
    assert_eq!(info.elements_per_query, 5);
    assert_eq!(info.query_size, QUERY_SIZE);
    assert_eq!(info.stride, 40);

    // Upstream's create_query_set_inner accepts an empty statistics bit set:
    // count_ones() == 0, so the resolve stride is zero.
    let ps_empty = QueryType::PipelineStatistics(PipelineStatisticsTypes::empty());
    let empty_info =
        validate_query_set_descriptor(&desc(ps_empty, 1), toggles_from_mask(PS_QUERY)).unwrap();
    assert_eq!(empty_info.elements_per_query, 0);
    assert_eq!(empty_info.stride, 0);

    assert_eq!(
        validate_query_set_descriptor(&desc(QueryType::Occlusion, u32::MAX), toggles_from_mask(all)),
        Err(CreateQuerySetError::TooManyQueries {
            count: u32::MAX,
            maximum: 4096,
        })
    );
}

#[test]
fn create_query_set_exhaustive_matrix_against_oracle() {
    let counts = [
        0u32,
        1,
        2,
        3,
        4,
        4095,
        4096,
        4097,
        1_000_000,
        u32::MAX,
    ];
    let types = all_query_types();
    let mut mask = 0u8;
    while mask < TOGGLE_COMBINATIONS {
        let mut ti = 0;
        while ti < types.len() {
            let ty = types[ti];
            let mut ci = 0;
            while ci < counts.len() {
                let count = counts[ci];
                let actual =
                    validate_query_set_descriptor(&desc(ty, count), toggles_from_mask(mask));
                let expected = oracle_validate_query_set(ty, count, mask);
                assert_eq!(actual, expected, "ty={ty:?} count={count} mask={mask:04b}");
                ci += 1;
            }
            ti += 1;
        }
        mask += 1;
    }
}

// ---------------------------------------------------------------------------
// validate_query_use and QueryUseTracker
// ---------------------------------------------------------------------------

#[test]
fn query_use_golden_type_matrix() {
    let set_cases = [
        (QueryType::Occlusion, SimplifiedQueryType::Occlusion),
        (QueryType::Timestamp, SimplifiedQueryType::Timestamp),
        (
            QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
            SimplifiedQueryType::PipelineStatistics,
        ),
        (
            QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
            SimplifiedQueryType::PipelineStatistics,
        ),
    ];
    let requested = [
        SimplifiedQueryType::Occlusion,
        SimplifiedQueryType::Timestamp,
        SimplifiedQueryType::PipelineStatistics,
    ];
    let mut si = 0;
    while si < set_cases.len() {
        let (set_ty, set_type) = set_cases[si];
        let set = pst(set_ty, 4);
        let mut ri = 0;
        while ri < requested.len() {
            let query_type = requested[ri];
            let expected = if set_type == query_type {
                Ok(())
            } else {
                Err(QueryUseError::IncompatibleType {
                    set_type,
                    query_type,
                })
            };
            assert_eq!(
                validate_query_use(&set, query_type, 0, None),
                expected,
                "set={set_ty:?} query={query_type:?}"
            );
            ri += 1;
        }
        si += 1;
    }
}

#[test]
fn query_use_golden_bounds_and_order() {
    let set = pst(QueryType::Occlusion, 4);

    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Occlusion, 0, None),
        Ok(())
    );
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Occlusion, 3, None),
        Ok(())
    );
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Occlusion, 4, None),
        Err(QueryUseError::OutOfBounds {
            query_index: 4,
            query_set_size: 4,
        })
    );
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Occlusion, u32::MAX, None),
        Err(QueryUseError::OutOfBounds {
            query_index: u32::MAX,
            query_set_size: 4,
        })
    );

    // Bounds are checked before type mismatch.
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, 4, None),
        Err(QueryUseError::OutOfBounds {
            query_index: 4,
            query_set_size: 4,
        })
    );
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, u32::MAX, None),
        Err(QueryUseError::OutOfBounds {
            query_index: u32::MAX,
            query_set_size: 4,
        })
    );

    // In-bounds wrong type -> payload orientation (set_type, query_type).
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, 1, None),
        Err(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Occlusion,
            query_type: SimplifiedQueryType::Timestamp,
        })
    );
    let timestamp_set = pst(QueryType::Timestamp, 4);
    assert_eq!(
        validate_query_use(&timestamp_set, SimplifiedQueryType::Occlusion, 1, None),
        Err(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Timestamp,
            query_type: SimplifiedQueryType::Occlusion,
        })
    );
    let ps_set = pst(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS),
        4,
    );
    assert_eq!(
        validate_query_use(&ps_set, SimplifiedQueryType::Timestamp, 1, None),
        Err(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::PipelineStatistics,
            query_type: SimplifiedQueryType::Timestamp,
        })
    );
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::PipelineStatistics, 1, None),
        Err(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Occlusion,
            query_type: SimplifiedQueryType::PipelineStatistics,
        })
    );

    // A zero-length query set rejects even index 0.
    let empty = pst(QueryType::Timestamp, 0);
    assert_eq!(
        validate_query_use(&empty, SimplifiedQueryType::Timestamp, 0, None),
        Err(QueryUseError::OutOfBounds {
            query_index: 0,
            query_set_size: 0,
        })
    );

    // Single-slot boundary.
    let single = pst(QueryType::Timestamp, 1);
    assert_eq!(
        validate_query_use(&single, SimplifiedQueryType::Timestamp, 0, None),
        Ok(())
    );
    assert_eq!(
        validate_query_use(&single, SimplifiedQueryType::Timestamp, 1, None),
        Err(QueryUseError::OutOfBounds {
            query_index: 1,
            query_set_size: 1,
        })
    );
}

#[test]
fn query_use_without_tracker_allows_repeated_use() {
    let set = pst(QueryType::Occlusion, 2);
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Occlusion, 0, None),
        Ok(())
    );
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Occlusion, 0, None),
        Ok(())
    );
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Occlusion, 1, None),
        Ok(())
    );
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Occlusion, 1, None),
        Ok(())
    );
}

#[test]
fn query_set_info_validate_query_method_matches_upstream_named_entry_point() {
    let set = pst(QueryType::Timestamp, 2);

    // Mirrors upstream's `QuerySet::validate_query` method signature and
    // result.
    assert_eq!(
        set.validate_query(SimplifiedQueryType::Timestamp, 0, None),
        Ok(())
    );
    assert_eq!(
        set.validate_query(SimplifiedQueryType::Occlusion, 0, None),
        Err(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Timestamp,
            query_type: SimplifiedQueryType::Occlusion,
        })
    );
    assert_eq!(
        set.validate_query(SimplifiedQueryType::Timestamp, 2, None),
        Err(QueryUseError::OutOfBounds {
            query_index: 2,
            query_set_size: 2,
        })
    );

    let mut tracker = QueryUseTracker::new(2);
    assert_eq!(
        set.validate_query(SimplifiedQueryType::Timestamp, 1, Some(&mut tracker)),
        Ok(())
    );
    assert_eq!(
        set.validate_query(SimplifiedQueryType::Timestamp, 1, Some(&mut tracker)),
        Err(QueryUseError::UsedTwiceInsideRenderpass { query_index: 1 })
    );
}

#[test]
fn query_use_tracker_first_and_repeated_use() {
    let set = pst(QueryType::Timestamp, 4);
    let mut tracker = QueryUseTracker::new(set.count);
    assert_eq!(tracker.len(), 4);
    assert!(!tracker.is_empty());

    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, 2, Some(&mut tracker)),
        Ok(())
    );
    assert!(tracker.is_used(2));
    assert!(!tracker.is_used(0));

    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, 2, Some(&mut tracker)),
        Err(QueryUseError::UsedTwiceInsideRenderpass { query_index: 2 })
    );
    assert!(tracker.is_used(2));

    // Other indices are independent.
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, 3, Some(&mut tracker)),
        Ok(())
    );
    assert!(tracker.is_used(3));
    assert!(!tracker.is_used(0));
    assert!(!tracker.is_used(1));
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, 3, Some(&mut tracker)),
        Err(QueryUseError::UsedTwiceInsideRenderpass { query_index: 3 })
    );
}

#[test]
fn query_use_tracker_order_and_side_effects() {
    // UsedTwice is checked before the type mismatch and keeps the mark.
    let occlusion_set = pst(QueryType::Occlusion, 4);
    let mut tracker = QueryUseTracker::new(4);
    assert_eq!(
        validate_query_use(
            &occlusion_set,
            SimplifiedQueryType::Occlusion,
            0,
            Some(&mut tracker)
        ),
        Ok(())
    );
    assert_eq!(
        validate_query_use(
            &occlusion_set,
            SimplifiedQueryType::Timestamp,
            0,
            Some(&mut tracker)
        ),
        Err(QueryUseError::UsedTwiceInsideRenderpass { query_index: 0 })
    );

    // A type-mismatched use marks the slot even though it returns an error.
    let mut tracker = QueryUseTracker::new(4);
    assert_eq!(
        validate_query_use(
            &occlusion_set,
            SimplifiedQueryType::Timestamp,
            1,
            Some(&mut tracker)
        ),
        Err(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Occlusion,
            query_type: SimplifiedQueryType::Timestamp,
        })
    );
    assert!(tracker.is_used(1));
    assert_eq!(
        validate_query_use(
            &occlusion_set,
            SimplifiedQueryType::Occlusion,
            1,
            Some(&mut tracker)
        ),
        Err(QueryUseError::UsedTwiceInsideRenderpass { query_index: 1 })
    );

    // Out-of-bounds wins over an already-used tracker slot. A larger tracker
    // is used here only to make the ordering observable: a normally-sized
    // tracker cannot have marked the out-of-bounds index.
    let timestamp_set = pst(QueryType::Timestamp, 4);
    let mut big_tracker = QueryUseTracker::new(5);
    assert!(!big_tracker.mark_used(4));
    assert!(big_tracker.is_used(4));
    assert_eq!(
        validate_query_use(
            &timestamp_set,
            SimplifiedQueryType::Timestamp,
            4,
            Some(&mut big_tracker)
        ),
        Err(QueryUseError::OutOfBounds {
            query_index: 4,
            query_set_size: 4,
        })
    );
    assert!(big_tracker.is_used(4));

    // Out-of-bounds does not mark an in-range tracker slot either.
    let mut tracker = QueryUseTracker::new(5);
    assert_eq!(
        validate_query_use(
            &timestamp_set,
            SimplifiedQueryType::Timestamp,
            4,
            Some(&mut tracker)
        ),
        Err(QueryUseError::OutOfBounds {
            query_index: 4,
            query_set_size: 4,
        })
    );
    assert!(!tracker.is_used(4));
}

#[test]
fn query_use_tracker_reset_allows_reuse_in_a_new_pass() {
    let set = pst(QueryType::Timestamp, 2);
    let mut tracker = QueryUseTracker::new(2);
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, 0, Some(&mut tracker)),
        Ok(())
    );
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, 0, Some(&mut tracker)),
        Err(QueryUseError::UsedTwiceInsideRenderpass { query_index: 0 })
    );

    tracker.reset();
    assert!(!tracker.is_used(0));
    assert!(!tracker.is_used(1));
    assert_eq!(
        validate_query_use(&set, SimplifiedQueryType::Timestamp, 0, Some(&mut tracker)),
        Ok(())
    );
    assert!(tracker.is_used(0));
}

#[test]
fn query_use_tracker_unit_boundaries() {
    let mut empty = QueryUseTracker::new(0);
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert!(!empty.is_used(0));
    assert!(!empty.is_used(u32::MAX));
    assert!(!empty.mark_used(0));
    assert!(!empty.mark_used(u32::MAX));
    empty.reset();
    assert!(empty.is_empty());

    let mut tracker = QueryUseTracker::new(4);
    assert_eq!(tracker.len(), 4);
    assert!(!tracker.is_empty());
    assert!(!tracker.mark_used(2));
    assert!(tracker.is_used(2));
    assert!(tracker.mark_used(2));
    assert!(!tracker.mark_used(3));
    assert!(tracker.is_used(3));
    assert!(!tracker.is_used(0));
    assert!(!tracker.is_used(1));

    // Out-of-range indices are ignored without panicking or growing.
    assert!(!tracker.mark_used(4));
    assert!(!tracker.mark_used(u32::MAX));
    assert!(!tracker.is_used(4));
    assert!(!tracker.is_used(u32::MAX));
    assert_eq!(tracker.len(), 4);

    tracker.reset();
    assert!(!tracker.is_used(2));
    assert!(!tracker.is_used(3));
    assert!(!tracker.mark_used(2));

    // Largest valid query set.
    let mut big = QueryUseTracker::new(QUERY_SET_MAX_QUERIES);
    assert_eq!(big.len(), 4096);
    assert!(!big.is_empty());
    assert!(!big.mark_used(0));
    assert!(!big.mark_used(4095));
    assert!(big.is_used(0));
    assert!(big.is_used(4095));
    assert!(!big.is_used(1));
    assert!(!big.mark_used(4096));
    assert!(!big.mark_used(u32::MAX));
    assert!(big.mark_used(4095));
}

#[test]
fn query_use_exhaustive_matrix_against_oracle() {
    let counts = [0u32, 1, 2, 4, 8, 18];
    let indices = [0u32, 1, 2, 3, 4, 7, 8, 17, 18, u32::MAX];
    let query_types = [
        SimplifiedQueryType::Occlusion,
        SimplifiedQueryType::Timestamp,
        SimplifiedQueryType::PipelineStatistics,
    ];
    let set_types = [
        QueryType::Occlusion,
        QueryType::Timestamp,
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
        QueryType::PipelineStatistics(PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS),
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
    ];

    let mut si = 0;
    while si < set_types.len() {
        let set_ty = set_types[si];
        let mut ci = 0;
        while ci < counts.len() {
            let count = counts[ci];
            let set = pst(set_ty, count);
            let mut ii = 0;
            while ii < indices.len() {
                let index = indices[ii];
                let mut qi = 0;
                while qi < query_types.len() {
                    let query_type = query_types[qi];

                    // Mode 0: no tracker. Modes 1..=3: with tracker, either
                    // fresh, already marking `index`, or already marking 0.
                    let mut mode = 0u8;
                    while mode < 4 {
                        let tracking = mode != 0;
                        let mut pre_used = Vec::new();
                        let mut p = 0;
                        while p < count {
                            pre_used.push(false);
                            p += 1;
                        }
                        if mode == 2 && index < count {
                            pre_used[index as usize] = true;
                        }
                        if mode == 3 && count > 0 {
                            pre_used[0] = true;
                        }

                        let (expected, expected_state) = oracle_validate_query_use(
                            &set,
                            query_type,
                            index,
                            &pre_used,
                            tracking,
                        );

                        let actual;
                        let mut tracker = QueryUseTracker::new(count);
                        if tracking {
                            let mut p = 0;
                            while p < count {
                                if pre_used[p as usize] {
                                    tracker.mark_used(p as u32);
                                }
                                p += 1;
                            }
                            actual = validate_query_use(
                                &set,
                                query_type,
                                index,
                                Some(&mut tracker),
                            );
                            assert_eq!(tracker.len(), count);
                            let mut p = 0;
                            while p < count {
                                assert_eq!(
                                    tracker.is_used(p as u32),
                                    expected_state[p as usize],
                                    "state mismatch ty={set_ty:?} count={count} index={index} query={query_type:?} mode={mode} slot={p}"
                                );
                                p += 1;
                            }
                        } else {
                            actual = validate_query_use(&set, query_type, index, None);
                        }

                        assert_eq!(
                            actual, expected,
                            "ty={set_ty:?} count={count} index={index} query={query_type:?} mode={mode}"
                        );
                        mode += 1;
                    }
                    qi += 1;
                }
                ii += 1;
            }
            ci += 1;
        }
        si += 1;
    }
}

#[test]
fn query_use_error_variants_keep_upstream_payloads() {
    // The begin/end state-machine variants are part of upstream's error type
    // even though this host-independent slice does not emit them.
    assert_eq!(
        QueryUseError::AlreadyStarted {
            active_query_index: 2,
            new_query_index: 5,
        },
        QueryUseError::AlreadyStarted {
            active_query_index: 2,
            new_query_index: 5,
        }
    );
    assert_ne!(
        QueryUseError::AlreadyStarted {
            active_query_index: 2,
            new_query_index: 5,
        },
        QueryUseError::AlreadyStarted {
            active_query_index: 5,
            new_query_index: 2,
        }
    );
    assert_eq!(QueryUseError::AlreadyStopped, QueryUseError::AlreadyStopped);
    assert_eq!(
        QueryUseError::MissingEnd {
            query_type: SimplifiedQueryType::Timestamp,
        },
        QueryUseError::MissingEnd {
            query_type: SimplifiedQueryType::Timestamp,
        }
    );
}

// ---------------------------------------------------------------------------
// validate_pass_timestamp_writes
// ---------------------------------------------------------------------------

fn timestamp_writes(
    query_set: QuerySetInfo,
    beginning_of_pass_write_index: Option<u32>,
    end_of_pass_write_index: Option<u32>,
) -> PassTimestampWrites {
    PassTimestampWrites {
        query_set,
        beginning_of_pass_write_index,
        end_of_pass_write_index,
    }
}

fn check_timestamp_writes(
    timestamp_writes: &PassTimestampWrites,
    mask: u8,
) -> Result<(), PassTimestampWritesError> {
    validate_pass_timestamp_writes(timestamp_writes, toggles_from_mask(mask))
}

#[test]
fn pass_timestamp_writes_golden_feature_gate() {
    let set = pst(QueryType::Timestamp, 4);
    let valid = timestamp_writes(set, Some(0), Some(1));

    // `TIMESTAMP_QUERY` is required, and it is the first check.
    assert_eq!(
        check_timestamp_writes(&valid, 0),
        Err(PassTimestampWritesError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
    assert_eq!(
        check_timestamp_writes(&valid, PS_QUERY | TS_ENCODERS | TS_PASSES),
        Err(PassTimestampWritesError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );

    // Only `TIMESTAMP_QUERY` is required here. Neither
    // `TIMESTAMP_QUERY_INSIDE_PASSES` nor `TIMESTAMP_QUERY_INSIDE_ENCODERS`
    // is consulted by upstream's validate_pass_timestamp_writes.
    assert_eq!(check_timestamp_writes(&valid, TS_QUERY), Ok(()));
    assert_eq!(check_timestamp_writes(&valid, ALL_TOGGLES), Ok(()));
    assert_eq!(
        check_timestamp_writes(&valid, TS_QUERY | PS_QUERY),
        Ok(())
    );
    assert_eq!(
        check_timestamp_writes(&valid, TS_QUERY | TS_PASSES),
        Ok(())
    );

    // The feature gate precedes every index and type check.
    let invalid_everything = timestamp_writes(pst(QueryType::Occlusion, 0), Some(u32::MAX), Some(u32::MAX));
    assert_eq!(
        check_timestamp_writes(&invalid_everything, PS_QUERY | TS_ENCODERS | TS_PASSES),
        Err(PassTimestampWritesError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
    let missing = timestamp_writes(set, None, None);
    assert_eq!(
        check_timestamp_writes(&missing, 0),
        Err(PassTimestampWritesError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
}

#[test]
fn pass_timestamp_writes_golden_index_relationships() {
    let set = pst(QueryType::Timestamp, 4);
    let mask = TS_QUERY;

    // Valid shapes: both distinct, only beginning, only end.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(0), Some(1)), mask),
        Ok(())
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(0), None), mask),
        Ok(())
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, None, Some(0)), mask),
        Ok(())
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(3), Some(0)), mask),
        Ok(())
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, None, Some(3)), mask),
        Ok(())
    );

    // Both equal -> IndicesEqual, checked after the per-index validation.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(0), Some(0)), mask),
        Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesEqual { idx: 0 }
        ))
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(3), Some(3)), mask),
        Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesEqual { idx: 3 }
        ))
    );

    // Neither index -> IndicesMissing.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, None, None), mask),
        Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesMissing
        ))
    );

    // Bounds come before the equal-index rule.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(4), Some(4)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 4,
                query_set_size: 4,
            }
        ))
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(4), Some(5)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 4,
                query_set_size: 4,
            }
        ))
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(u32::MAX), Some(u32::MAX)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: u32::MAX,
                query_set_size: 4,
            }
        ))
    );

    // Beginning is validated before end: an out-of-bounds beginning wins.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(9), Some(7)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 9,
                query_set_size: 4,
            }
        ))
    );
    // Beginning valid, end out of bounds.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(0), Some(5)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 5,
                query_set_size: 4,
            }
        ))
    );
    // A single out-of-bounds index is reported before IndicesMissing would be.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(4), None), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 4,
                query_set_size: 4,
            }
        ))
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, None, Some(4)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 4,
                query_set_size: 4,
            }
        ))
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, Some(u32::MAX), None), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: u32::MAX,
                query_set_size: 4,
            }
        ))
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(set, None, Some(u32::MAX)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: u32::MAX,
                query_set_size: 4,
            }
        ))
    );

    // Wrong set type: type mismatch is reported by the per-index validation.
    let occlusion = pst(QueryType::Occlusion, 4);
    let incompatible = || {
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::IncompatibleType {
                set_type: SimplifiedQueryType::Occlusion,
                query_type: SimplifiedQueryType::Timestamp,
            },
        ))
    };
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(occlusion, Some(0), Some(1)), mask),
        incompatible()
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(occlusion, Some(0), Some(0)), mask),
        incompatible()
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(occlusion, Some(0), None), mask),
        incompatible()
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(occlusion, None, Some(0)), mask),
        incompatible()
    );
    // Bounds precede the type check.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(occlusion, Some(4), Some(4)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 4,
                query_set_size: 4,
            }
        ))
    );
    // Beginning type mismatch wins over an out-of-bounds end.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(occlusion, Some(0), Some(9)), mask),
        incompatible()
    );
    // Both indices absent -> no type check at all; IndicesMissing.
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(occlusion, None, None), mask),
        Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesMissing
        ))
    );

    // Pipeline-statistics sets have the same simplified mismatch.
    let ps_set = pst(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
        4,
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(ps_set, Some(0), Some(1)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::IncompatibleType {
                set_type: SimplifiedQueryType::PipelineStatistics,
                query_type: SimplifiedQueryType::Timestamp,
            }
        ))
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(ps_set, None, None), mask),
        Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesMissing
        ))
    );

    // Empty query set: index 0 is out of bounds even if only one index is set.
    let empty = pst(QueryType::Timestamp, 0);
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(empty, Some(0), None), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 0,
                query_set_size: 0,
            }
        ))
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(empty, None, Some(0)), mask),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 0,
                query_set_size: 0,
            }
        ))
    );
    assert_eq!(
        check_timestamp_writes(&timestamp_writes(empty, None, None), mask),
        Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesMissing
        ))
    );
}

#[test]
fn pass_timestamp_writes_exhaustive_matrix_against_oracle() {
    let set_types = [
        QueryType::Occlusion,
        QueryType::Timestamp,
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
    ];
    let counts = [0u32, 1, 2, 4];
    let index_options = [
        None,
        Some(0),
        Some(1),
        Some(3),
        Some(4),
        Some(u32::MAX),
    ];

    let mut mask = 0u8;
    while mask < TOGGLE_COMBINATIONS {
        let mut si = 0;
        while si < set_types.len() {
            let set_ty = set_types[si];
            let mut ci = 0;
            while ci < counts.len() {
                let set = pst(set_ty, counts[ci]);
                let mut bi = 0;
                while bi < index_options.len() {
                    let beginning = index_options[bi];
                    let mut ei = 0;
                    while ei < index_options.len() {
                        let end = index_options[ei];
                        let writes = timestamp_writes(set, beginning, end);
                        let actual = validate_pass_timestamp_writes(
                            &writes,
                            toggles_from_mask(mask),
                        );
                        let expected = oracle_validate_pass_timestamp_writes(&writes, mask);
                        assert_eq!(
                            actual, expected,
                            "ty={set_ty:?} count={} begin={beginning:?} end={end:?} mask={mask:04b}",
                            counts[ci]
                        );
                        ei += 1;
                    }
                    bi += 1;
                }
                ci += 1;
            }
            si += 1;
        }
        mask += 1;
    }
}

// ---------------------------------------------------------------------------
// validate_encoder_timestamp_write (CommandEncoder::write_timestamp gate)
// ---------------------------------------------------------------------------

fn oracle_encoder_timestamp_write(
    set: &QuerySetInfo,
    query_index: u32,
    mask: u8,
) -> Result<(), TimestampWriteError> {
    let features = upstream_features_from_mask(mask);
    if !features.contains(up::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
        return Err(TimestampWriteError::MissingFeatures(
            QueryFeature::TimestampQueryInsideEncoders,
        ));
    }
    let mut pre_used = Vec::new();
    let mut i = 0;
    while i < set.count {
        pre_used.push(false);
        i += 1;
    }
    let (result, _) = oracle_validate_query_use(
        set,
        SimplifiedQueryType::Timestamp,
        query_index,
        &pre_used,
        false,
    );
    match result {
        Ok(()) => Ok(()),
        Err(error) => Err(TimestampWriteError::QueryUse(error)),
    }
}

#[test]
fn encoder_timestamp_write_golden_feature_gate_and_order() {
    let timestamp_set = pst(QueryType::Timestamp, 4);

    // `TIMESTAMP_QUERY_INSIDE_ENCODERS` is required; it is checked first.
    assert_eq!(
        validate_encoder_timestamp_write(&timestamp_set, 0, toggles_from_mask(0)),
        Err(TimestampWriteError::MissingFeatures(
            QueryFeature::TimestampQueryInsideEncoders
        ))
    );
    assert_eq!(
        validate_encoder_timestamp_write(
            &timestamp_set,
            0,
            toggles_from_mask(TS_QUERY | PS_QUERY | TS_PASSES)
        ),
        Err(TimestampWriteError::MissingFeatures(
            QueryFeature::TimestampQueryInsideEncoders
        ))
    );
    let occlusion = pst(QueryType::Occlusion, 4);
    assert_eq!(
        validate_encoder_timestamp_write(
            &occlusion,
            4,
            toggles_from_mask(TS_QUERY | PS_QUERY | TS_PASSES)
        ),
        Err(TimestampWriteError::MissingFeatures(
            QueryFeature::TimestampQueryInsideEncoders
        ))
    );

    // At this call site upstream requires only
    // `TIMESTAMP_QUERY_INSIDE_ENCODERS`; `TIMESTAMP_QUERY` was required when
    // the query set was created and is not re-checked here.
    assert_eq!(
        validate_encoder_timestamp_write(&timestamp_set, 0, toggles_from_mask(TS_ENCODERS)),
        Ok(())
    );
    assert_eq!(
        validate_encoder_timestamp_write(&timestamp_set, 3, toggles_from_mask(TS_ENCODERS)),
        Ok(())
    );
    assert_eq!(
        validate_encoder_timestamp_write(&timestamp_set, 0, toggles_from_mask(ALL_TOGGLES)),
        Ok(())
    );

    // Bounds first, then type.
    assert_eq!(
        validate_encoder_timestamp_write(&timestamp_set, 4, toggles_from_mask(TS_ENCODERS)),
        Err(TimestampWriteError::QueryUse(QueryUseError::OutOfBounds {
            query_index: 4,
            query_set_size: 4,
        }))
    );
    assert_eq!(
        validate_encoder_timestamp_write(
            &timestamp_set,
            u32::MAX,
            toggles_from_mask(TS_ENCODERS)
        ),
        Err(TimestampWriteError::QueryUse(QueryUseError::OutOfBounds {
            query_index: u32::MAX,
            query_set_size: 4,
        }))
    );
    // Out-of-bounds wins over a wrong set type.
    assert_eq!(
        validate_encoder_timestamp_write(&occlusion, 4, toggles_from_mask(TS_ENCODERS)),
        Err(TimestampWriteError::QueryUse(QueryUseError::OutOfBounds {
            query_index: 4,
            query_set_size: 4,
        }))
    );
    assert_eq!(
        validate_encoder_timestamp_write(&occlusion, 0, toggles_from_mask(TS_ENCODERS)),
        Err(TimestampWriteError::QueryUse(
            QueryUseError::IncompatibleType {
                set_type: SimplifiedQueryType::Occlusion,
                query_type: SimplifiedQueryType::Timestamp,
            }
        ))
    );
    let ps_set = pst(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
        4,
    );
    assert_eq!(
        validate_encoder_timestamp_write(&ps_set, 0, toggles_from_mask(TS_ENCODERS)),
        Err(TimestampWriteError::QueryUse(
            QueryUseError::IncompatibleType {
                set_type: SimplifiedQueryType::PipelineStatistics,
                query_type: SimplifiedQueryType::Timestamp,
            }
        ))
    );
    let empty_timestamp = pst(QueryType::Timestamp, 0);
    assert_eq!(
        validate_encoder_timestamp_write(&empty_timestamp, 0, toggles_from_mask(TS_ENCODERS)),
        Err(TimestampWriteError::QueryUse(QueryUseError::OutOfBounds {
            query_index: 0,
            query_set_size: 0,
        }))
    );
}

#[test]
fn encoder_timestamp_write_exhaustive_matrix_against_oracle() {
    let set_types = [
        QueryType::Occlusion,
        QueryType::Timestamp,
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
    ];
    let counts = [0u32, 1, 4];
    let indices = [0u32, 1, 3, 4, u32::MAX];

    let mut mask = 0u8;
    while mask < TOGGLE_COMBINATIONS {
        let mut si = 0;
        while si < set_types.len() {
            let set_ty = set_types[si];
            let mut ci = 0;
            while ci < counts.len() {
                let set = pst(set_ty, counts[ci]);
                let mut ii = 0;
                while ii < indices.len() {
                    let index = indices[ii];
                    let actual = validate_encoder_timestamp_write(
                        &set,
                        index,
                        toggles_from_mask(mask),
                    );
                    let expected = oracle_encoder_timestamp_write(&set, index, mask);
                    assert_eq!(
                        actual, expected,
                        "ty={set_ty:?} count={} index={index} mask={mask:04b}",
                        counts[ci]
                    );
                    ii += 1;
                }
                ci += 1;
            }
            si += 1;
        }
        mask += 1;
    }
}

// ---------------------------------------------------------------------------
// validate_query_resolve
// ---------------------------------------------------------------------------

fn check_resolve(
    query_set: &QuerySetInfo,
    start_query: u32,
    query_count: u32,
    destination_offset: u64,
    destination: &BufferInfo,
) -> Result<QueryResolveInfo, ResolveError> {
    validate_query_resolve(
        query_set,
        start_query,
        query_count,
        destination_offset,
        destination,
    )
}

fn range_pairs(count: u32) -> Vec<(u32, u32)> {
    let mut pairs = Vec::new();
    pairs.push((0, 0));
    pairs.push((0, 1));
    pairs.push((0, count.saturating_sub(1)));
    pairs.push((0, count));
    pairs.push((0, count.saturating_add(1)));
    pairs.push((1, 1));
    pairs.push((count.saturating_sub(1), 1));
    pairs.push((count, 0));
    pairs.push((count, 1));
    pairs.push((count.saturating_add(1), 0));
    pairs
}

#[test]
fn resolve_golden_alignment_is_checked_first() {
    let set = pst(QueryType::Occlusion, 4);
    let valid = dest(1024);

    let unaligned = [1u64, 2, 4, 8, 128, 255, 257, 511, u64::MAX];
    let mut i = 0;
    while i < unaligned.len() {
        let offset = unaligned[i];
        assert_eq!(
            check_resolve(&set, 0, 1, offset, &valid),
            Err(ResolveError::BufferOffsetAlignment),
            "offset {offset} must be rejected for alignment"
        );
        i += 1;
    }

    // The alignment check precedes missing usage, query overrun and buffer
    // overrun: every other input here is invalid too.
    let missing_usage = BufferInfo::new(0, BufferUsages::empty());
    assert_eq!(
        check_resolve(&set, 0, 100, 1, &missing_usage),
        Err(ResolveError::BufferOffsetAlignment)
    );
    assert_eq!(
        check_resolve(&pst(QueryType::Timestamp, 0), 0, 0, 255, &missing_usage),
        Err(ResolveError::BufferOffsetAlignment)
    );
    assert_eq!(
        check_resolve(&set, 0, 1, u64::MAX - 1, &valid),
        Err(ResolveError::BufferOffsetAlignment)
    );

    // Aligned offsets pass the alignment check and reach the later checks.
    let ok = check_resolve(&set, 0, 1, 0, &valid).unwrap();
    assert_eq!(ok.buffer_start_offset, 0);
    let ok = check_resolve(&set, 0, 1, 256, &dest(264)).unwrap();
    assert_eq!(ok.buffer_start_offset, 256);
    assert_eq!(ok.buffer_end_offset, 264);
    assert_eq!(
        check_resolve(&set, 0, 1, 256, &missing_usage),
        Err(ResolveError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: BufferUsages::QUERY_RESOLVE,
        })
    );
}

#[test]
fn resolve_golden_usage_payloads() {
    let set = pst(QueryType::Occlusion, 4);
    let missing_usages = [
        BufferUsages::empty(),
        BufferUsages::COPY_SRC,
        BufferUsages::COPY_DST,
        BufferUsages::MAP_READ,
        BufferUsages::MAP_READ.union(BufferUsages::COPY_DST),
        BufferUsages::INDEX.union(BufferUsages::VERTEX),
        BufferUsages::COPY_SRC
            .union(BufferUsages::COPY_DST)
            .union(BufferUsages::MAP_READ),
    ];
    let mut i = 0;
    while i < missing_usages.len() {
        let actual = missing_usages[i];
        let buffer = BufferInfo::new(1024, actual);
        assert_eq!(
            check_resolve(&set, 0, 1, 0, &buffer),
            Err(ResolveError::MissingBufferUsage {
                actual,
                expected: BufferUsages::QUERY_RESOLVE,
            }),
            "actual {actual:?}"
        );
        i += 1;
    }

    // Usage is checked after alignment but before query overrun and buffer
    // overrun.
    let missing = BufferInfo::new(0, BufferUsages::COPY_DST);
    assert_eq!(
        check_resolve(&set, 0, 5, 0, &missing),
        Err(ResolveError::MissingBufferUsage {
            actual: BufferUsages::COPY_DST,
            expected: BufferUsages::QUERY_RESOLVE,
        })
    );
    assert_eq!(
        check_resolve(&set, 0, 1, 0, &missing),
        Err(ResolveError::MissingBufferUsage {
            actual: BufferUsages::COPY_DST,
            expected: BufferUsages::QUERY_RESOLVE,
        })
    );

    // `QUERY_RESOLVE` combined with other usages is accepted.
    let accepted = [
        BufferUsages::QUERY_RESOLVE,
        BufferUsages::QUERY_RESOLVE.union(BufferUsages::COPY_DST),
        BufferUsages::QUERY_RESOLVE
            .union(BufferUsages::COPY_SRC)
            .union(BufferUsages::MAP_READ),
        BufferUsages::INDEX
            .union(BufferUsages::VERTEX)
            .union(BufferUsages::QUERY_RESOLVE),
        BufferUsages::KNOWN,
    ];
    let mut i = 0;
    while i < accepted.len() {
        let buffer = BufferInfo::new(1024, accepted[i]);
        assert_eq!(
            check_resolve(&set, 0, 1, 0, &buffer),
            Ok(QueryResolveInfo {
                start_query: 0,
                end_query: 1,
                stride: 8,
                bytes_used: 8,
                buffer_start_offset: 0,
                buffer_end_offset: 8,
            }),
            "usage {:?}",
            accepted[i]
        );
        i += 1;
    }
}

#[test]
fn resolve_golden_query_overrun_payloads() {
    let set = pst(QueryType::Occlusion, 4);
    let valid = dest(1024);

    assert_eq!(
        check_resolve(&set, 0, 5, 0, &valid),
        Err(ResolveError::QueryOverrun {
            start_query: 0,
            end_query: 5,
            query_set_size: 4,
        })
    );
    assert_eq!(
        check_resolve(&set, 4, 1, 0, &valid),
        Err(ResolveError::QueryOverrun {
            start_query: 4,
            end_query: 5,
            query_set_size: 4,
        })
    );
    assert_eq!(
        check_resolve(&set, 5, 0, 0, &valid),
        Err(ResolveError::QueryOverrun {
            start_query: 5,
            end_query: 5,
            query_set_size: 4,
        })
    );
    assert_eq!(
        check_resolve(&set, 0, u32::MAX, 0, &valid),
        Err(ResolveError::QueryOverrun {
            start_query: 0,
            end_query: 4_294_967_295,
            query_set_size: 4,
        })
    );
    // `start_query + query_count` is widened to u64: no u32 wrap, and the
    // payload is the exact sum 2^32 and 2^33 - 2.
    assert_eq!(
        check_resolve(&set, u32::MAX, 1, 0, &valid),
        Err(ResolveError::QueryOverrun {
            start_query: u32::MAX,
            end_query: 4_294_967_296,
            query_set_size: 4,
        })
    );
    assert_eq!(
        check_resolve(&set, u32::MAX, u32::MAX, 0, &valid),
        Err(ResolveError::QueryOverrun {
            start_query: u32::MAX,
            end_query: 8_589_934_590,
            query_set_size: 4,
        })
    );

    // Query overrun precedes the buffer overrun check.
    assert_eq!(
        check_resolve(&set, 0, 5, 0, &dest(0)),
        Err(ResolveError::QueryOverrun {
            start_query: 0,
            end_query: 5,
            query_set_size: 4,
        })
    );

    // A zero-length range at `start_query == count` is in bounds.
    assert_eq!(
        check_resolve(&set, 4, 0, 0, &dest(0)),
        Ok(QueryResolveInfo {
            start_query: 4,
            end_query: 4,
            stride: 8,
            bytes_used: 0,
            buffer_start_offset: 0,
            buffer_end_offset: 0,
        })
    );
}

#[test]
fn resolve_golden_stride_per_query_type() {
    // Occlusion and timestamp occupy one 8-byte element.
    let occlusion = check_resolve(&pst(QueryType::Occlusion, 2), 0, 2, 0, &dest(16)).unwrap();
    assert_eq!(occlusion.stride, 8);
    assert_eq!(occlusion.bytes_used, 16);
    assert_eq!(occlusion.end_query, 2);
    let timestamp = check_resolve(&pst(QueryType::Timestamp, 2), 0, 2, 0, &dest(16)).unwrap();
    assert_eq!(timestamp.stride, 8);
    assert_eq!(timestamp.bytes_used, 16);

    // Golden pipeline-statistics strides: one 8-byte element per set bit.
    let vertex = PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS;
    let clipper = PipelineStatisticsTypes::CLIPPER_INVOCATIONS;
    let primitives = PipelineStatisticsTypes::CLIPPER_PRIMITIVES_OUT;
    let fragment = PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS;
    let compute = PipelineStatisticsTypes::COMPUTE_SHADER_INVOCATIONS;
    let cases = [
        (PipelineStatisticsTypes::empty(), 0u32),
        (vertex, 8),
        (clipper, 8),
        (primitives, 8),
        (fragment, 8),
        (compute, 8),
        (vertex.union(compute), 16),
        (clipper.union(fragment), 16),
        (vertex.union(clipper).union(primitives), 24),
        (
            vertex
                .union(clipper)
                .union(primitives)
                .union(fragment)
                .union(compute),
            40,
        ),
    ];
    let mut ci = 0;
    while ci < cases.len() {
        let (statistics, stride) = cases[ci];
        let set = pst(QueryType::PipelineStatistics(statistics), 4);
        let info = check_resolve(&set, 1, 2, 256, &dest(256 + u64::from(stride) * 2)).unwrap();
        assert_eq!(info.stride, stride, "statistics {statistics:?}");
        assert_eq!(info.bytes_used, u64::from(stride) * 2);
        assert_eq!(info.end_query, 3);
        assert_eq!(info.buffer_start_offset, 256);
        assert_eq!(info.buffer_end_offset, 256 + u64::from(stride) * 2);
        ci += 1;
    }

    // All 32 bit combinations: exact fit succeeds, one byte short fails with
    // the full BufferOverrun payload carrying the popcount stride.
    let ps_types = all_ps_types();
    let mut index = 0;
    while index < ps_types.len() {
        let statistics = ps_types[index];
        let expected_stride = upstream_ps(statistics).bits().count_ones() * up::QUERY_SIZE;
        let set = pst(QueryType::PipelineStatistics(statistics), 3);
        let bytes_used = u64::from(expected_stride) * 2;

        let perfect = check_resolve(&set, 1, 2, 0, &dest(bytes_used)).unwrap();
        assert_eq!(perfect.stride, expected_stride);
        assert_eq!(perfect.bytes_used, bytes_used);
        assert_eq!(perfect.buffer_end_offset, bytes_used);

        if expected_stride > 0 {
            assert_eq!(
                check_resolve(&set, 1, 2, 0, &dest(bytes_used - 1)),
                Err(ResolveError::BufferOverrun {
                    start_query: 1,
                    end_query: 3,
                    stride: expected_stride,
                    buffer_size: bytes_used - 1,
                    buffer_start_offset: 0,
                    bytes_used,
                }),
                "statistics {statistics:?}"
            );
        }
        index += 1;
    }
}

#[test]
fn resolve_golden_buffer_overrun_payloads() {
    let set = pst(QueryType::Occlusion, 4);

    // Exact fit: start_query 1, query_count 2, offset 256, 16 bytes.
    assert_eq!(
        check_resolve(&set, 1, 2, 256, &dest(272)),
        Ok(QueryResolveInfo {
            start_query: 1,
            end_query: 3,
            stride: 8,
            bytes_used: 16,
            buffer_start_offset: 256,
            buffer_end_offset: 272,
        })
    );
    // One byte short of the end.
    assert_eq!(
        check_resolve(&set, 1, 2, 256, &dest(271)),
        Err(ResolveError::BufferOverrun {
            start_query: 1,
            end_query: 3,
            stride: 8,
            buffer_size: 271,
            buffer_start_offset: 256,
            bytes_used: 16,
        })
    );
    // Offset itself inside the buffer, data does not fit.
    assert_eq!(
        check_resolve(&set, 0, 1, 256, &dest(256)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 1,
            stride: 8,
            buffer_size: 256,
            buffer_start_offset: 256,
            bytes_used: 8,
        })
    );
    // Empty buffer, one query.
    assert_eq!(
        check_resolve(&set, 0, 1, 0, &dest(0)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 1,
            stride: 8,
            buffer_size: 0,
            buffer_start_offset: 0,
            bytes_used: 8,
        })
    );
    // Buffer smaller than one query.
    assert_eq!(
        check_resolve(&set, 0, 1, 0, &dest(7)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 1,
            stride: 8,
            buffer_size: 7,
            buffer_start_offset: 0,
            bytes_used: 8,
        })
    );

    // Zero queries: the offset may equal buffer_size, but not exceed it.
    assert_eq!(
        check_resolve(&set, 0, 0, 256, &dest(256)),
        Ok(QueryResolveInfo {
            start_query: 0,
            end_query: 0,
            stride: 8,
            bytes_used: 0,
            buffer_start_offset: 256,
            buffer_end_offset: 256,
        })
    );
    assert_eq!(
        check_resolve(&set, 0, 0, 256, &dest(0)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 0,
            stride: 8,
            buffer_size: 0,
            buffer_start_offset: 256,
            bytes_used: 0,
        })
    );
    assert_eq!(
        check_resolve(&set, 0, 0, 512, &dest(256)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 0,
            stride: 8,
            buffer_size: 256,
            buffer_start_offset: 512,
            bytes_used: 0,
        })
    );
    assert_eq!(
        check_resolve(&set, 0, 0, 512, &dest(512)),
        Ok(QueryResolveInfo {
            start_query: 0,
            end_query: 0,
            stride: 8,
            bytes_used: 0,
            buffer_start_offset: 512,
            buffer_end_offset: 512,
        })
    );
}

#[test]
fn resolve_zero_query_count_boundaries() {
    let set = pst(QueryType::Timestamp, 3);

    assert_eq!(
        check_resolve(&set, 0, 0, 0, &dest(0)),
        Ok(QueryResolveInfo {
            start_query: 0,
            end_query: 0,
            stride: 8,
            bytes_used: 0,
            buffer_start_offset: 0,
            buffer_end_offset: 0,
        })
    );
    assert_eq!(
        check_resolve(&set, 3, 0, 0, &dest(0)),
        Ok(QueryResolveInfo {
            start_query: 3,
            end_query: 3,
            stride: 8,
            bytes_used: 0,
            buffer_start_offset: 0,
            buffer_end_offset: 0,
        })
    );
    assert_eq!(
        check_resolve(&set, 4, 0, 0, &dest(0)),
        Err(ResolveError::QueryOverrun {
            start_query: 4,
            end_query: 4,
            query_set_size: 3,
        })
    );
    assert_eq!(
        check_resolve(&set, 0, 0, 1, &dest(0)),
        Err(ResolveError::BufferOffsetAlignment)
    );
    assert_eq!(
        check_resolve(
            &set,
            0,
            0,
            0,
            &BufferInfo::new(0, BufferUsages::COPY_DST)
        ),
        Err(ResolveError::MissingBufferUsage {
            actual: BufferUsages::COPY_DST,
            expected: BufferUsages::QUERY_RESOLVE,
        })
    );

    // Empty pipeline-statistics set: stride 0, so a non-empty range uses no
    // destination bytes, but its offset must still be aligned and <= size.
    let ps_empty = pst(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
        5,
    );
    assert_eq!(
        check_resolve(&ps_empty, 2, 3, 0, &dest(0)),
        Ok(QueryResolveInfo {
            start_query: 2,
            end_query: 5,
            stride: 0,
            bytes_used: 0,
            buffer_start_offset: 0,
            buffer_end_offset: 0,
        })
    );
    assert_eq!(
        check_resolve(&ps_empty, 2, 3, 256, &dest(256)),
        Ok(QueryResolveInfo {
            start_query: 2,
            end_query: 5,
            stride: 0,
            bytes_used: 0,
            buffer_start_offset: 256,
            buffer_end_offset: 256,
        })
    );
    assert_eq!(
        check_resolve(&ps_empty, 2, 3, 256, &dest(0)),
        Err(ResolveError::BufferOverrun {
            start_query: 2,
            end_query: 5,
            stride: 0,
            buffer_size: 0,
            buffer_start_offset: 256,
            bytes_used: 0,
        })
    );
    assert_eq!(
        check_resolve(&ps_empty, 2, 4, 0, &dest(0)),
        Err(ResolveError::QueryOverrun {
            start_query: 2,
            end_query: 6,
            query_set_size: 5,
        })
    );
}

#[test]
fn resolve_overflow_safe_boundaries() {
    let max_aligned = u64::MAX - 255;
    assert_eq!(max_aligned % 256, 0);

    // Zero queries at the largest aligned offset with the largest buffer fit.
    let one = pst(QueryType::Occlusion, 1);
    let ok = check_resolve(&one, 0, 0, max_aligned, &dest(u64::MAX)).unwrap();
    assert_eq!(ok.start_query, 0);
    assert_eq!(ok.end_query, 0);
    assert_eq!(ok.stride, 8);
    assert_eq!(ok.bytes_used, 0);
    assert_eq!(ok.buffer_start_offset, max_aligned);
    assert_eq!(ok.buffer_end_offset, max_aligned);

    // One query at the largest aligned offset still fits: end is
    // `max_aligned + 8 == u64::MAX - 247`.
    let ok = check_resolve(&one, 0, 1, max_aligned, &dest(u64::MAX)).unwrap();
    assert_eq!(ok.end_query, 1);
    assert_eq!(ok.bytes_used, 8);
    assert_eq!(ok.buffer_end_offset, max_aligned + 8);
    assert_eq!(ok.buffer_end_offset, u64::MAX - 247);
    assert_eq!(
        check_resolve(&one, 0, 1, max_aligned, &dest(max_aligned + 7)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 1,
            stride: 8,
            buffer_size: max_aligned + 7,
            buffer_start_offset: max_aligned,
            bytes_used: 8,
        })
    );
    // 31 occlusion queries use 248 bytes and end at `u64::MAX - 7` (the last
    // non-overflowing aligned start).
    let thirty_one = pst(QueryType::Occlusion, 31);
    let ok = check_resolve(&thirty_one, 0, 31, max_aligned, &dest(u64::MAX)).unwrap();
    assert_eq!(ok.bytes_used, 248);
    assert_eq!(ok.buffer_end_offset, u64::MAX - 7);
    assert_eq!(
        check_resolve(&thirty_one, 0, 31, max_aligned, &dest(u64::MAX - 8)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 31,
            stride: 8,
            buffer_size: u64::MAX - 8,
            buffer_start_offset: max_aligned,
            bytes_used: 248,
        })
    );
    // 32 occlusion queries use 256 bytes; at the largest aligned offset the
    // u64 addition overflows. Even with `buffer_size == u64::MAX` this must
    // be a BufferOverrun, not a wrap to a small end offset (upstream's
    // `.filter` on `checked_add`).
    let thirty_two = pst(QueryType::Occlusion, 32);
    assert_eq!(
        check_resolve(&thirty_two, 0, 32, max_aligned, &dest(u64::MAX)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 32,
            stride: 8,
            buffer_size: u64::MAX,
            buffer_start_offset: max_aligned,
            bytes_used: 256,
        })
    );
    // The same overflow with a 40-byte pipeline-statistics stride (7 queries).
    let ps_seven = pst(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
        7,
    );
    assert_eq!(
        check_resolve(&ps_seven, 0, 7, max_aligned, &dest(u64::MAX)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 7,
            stride: 40,
            buffer_size: u64::MAX,
            buffer_start_offset: max_aligned,
            bytes_used: 280,
        })
    );
    // `u64::MAX` itself is not 256-aligned.
    assert_eq!(
        check_resolve(&one, 0, 0, u64::MAX, &dest(u64::MAX)),
        Err(ResolveError::BufferOffsetAlignment)
    );

    // Largest representable query count. `end_query` is `u32::MAX` and
    // `bytes_used = 8 * u32::MAX` needs u64.
    let huge = pst(QueryType::Occlusion, u32::MAX);
    let bytes = 8u64 * u64::from(u32::MAX);
    assert_eq!(bytes, 34_359_738_360);

    let info = check_resolve(&huge, 0, u32::MAX, 0, &dest(u64::MAX)).unwrap();
    assert_eq!(info.start_query, 0);
    assert_eq!(info.end_query, u32::MAX);
    assert_eq!(info.stride, 8);
    assert_eq!(info.bytes_used, bytes);
    assert_eq!(info.buffer_end_offset, bytes);
    assert_eq!(
        check_resolve(&huge, 0, u32::MAX, 0, &dest(bytes)),
        Ok(QueryResolveInfo {
            start_query: 0,
            end_query: u32::MAX,
            stride: 8,
            bytes_used: bytes,
            buffer_start_offset: 0,
            buffer_end_offset: bytes,
        })
    );
    assert_eq!(
        check_resolve(&huge, 0, u32::MAX, 0, &dest(bytes - 1)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: u32::MAX,
            stride: 8,
            buffer_size: bytes - 1,
            buffer_start_offset: 0,
            bytes_used: bytes,
        })
    );

    // The sum of two u32s is checked in u64, so `end_query` can be 2^32 or
    // 2^33 - 2 without wrapping to 0 or 2^32 - 2.
    assert_eq!(
        check_resolve(&huge, u32::MAX, 1, 0, &dest(u64::MAX)),
        Err(ResolveError::QueryOverrun {
            start_query: u32::MAX,
            end_query: 4_294_967_296,
            query_set_size: u32::MAX,
        })
    );
    assert_eq!(
        check_resolve(&huge, u32::MAX, u32::MAX, 0, &dest(u64::MAX)),
        Err(ResolveError::QueryOverrun {
            start_query: u32::MAX,
            end_query: 8_589_934_590,
            query_set_size: u32::MAX,
        })
    );
    // An empty range at the very last valid index is accepted.
    assert_eq!(
        check_resolve(&huge, u32::MAX, 0, 0, &dest(0)),
        Ok(QueryResolveInfo {
            start_query: u32::MAX,
            end_query: u32::MAX,
            stride: 8,
            bytes_used: 0,
            buffer_start_offset: 0,
            buffer_end_offset: 0,
        })
    );

    // Five-element pipeline-statistics stride at the u32 count limit:
    // 40 * u32::MAX fits u64 and is reported exactly.
    let ps_huge = pst(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
        u32::MAX,
    );
    let ps_bytes = 40u64 * u64::from(u32::MAX);
    assert_eq!(ps_bytes, 171_798_691_800);
    let ps_info = check_resolve(&ps_huge, 0, u32::MAX, 0, &dest(u64::MAX)).unwrap();
    assert_eq!(ps_info.stride, 40);
    assert_eq!(ps_info.bytes_used, ps_bytes);
    assert_eq!(ps_info.buffer_end_offset, ps_bytes);
    assert_eq!(
        check_resolve(&ps_huge, 0, u32::MAX, 0, &dest(ps_bytes - 1)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: u32::MAX,
            stride: 40,
            buffer_size: ps_bytes - 1,
            buffer_start_offset: 0,
            bytes_used: ps_bytes,
        })
    );
}

#[test]
fn resolve_return_info_golden() {
    // Pipeline statistics, two queries starting at index 1, 40-byte stride.
    let set = pst(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
        4,
    );
    let info = check_resolve(&set, 1, 2, 256, &dest(336)).unwrap();
    assert_eq!(
        info,
        QueryResolveInfo {
            start_query: 1,
            end_query: 3,
            stride: 40,
            bytes_used: 80,
            buffer_start_offset: 256,
            buffer_end_offset: 336,
        }
    );
    assert_eq!(info.end_query - info.start_query, 2);
    assert_eq!(info.bytes_used, u64::from(info.stride) * 2);
    assert_eq!(info.buffer_end_offset, info.buffer_start_offset + info.bytes_used);

    // Timestamp, four queries from zero.
    let ts_set = pst(QueryType::Timestamp, 4);
    let info = check_resolve(&ts_set, 0, 4, 512, &dest(544)).unwrap();
    assert_eq!(info.end_query, 4);
    assert_eq!(info.stride, 8);
    assert_eq!(info.bytes_used, 32);
    assert_eq!(info.buffer_start_offset, 512);
    assert_eq!(info.buffer_end_offset, 544);
}

#[test]
fn resolve_exhaustive_matrix_against_oracle() {
    let types = all_query_types();
    let counts = [1u32, 2, 4];
    let offsets = [0u64, 256, 512];
    let sizes = [0u64, 8, 16, 32, 40, 64, 80, 256, 512];
    let usages = [BufferUsages::QUERY_RESOLVE, BufferUsages::empty()];

    let mut ti = 0;
    while ti < types.len() {
        let ty = types[ti];
        let mut ci = 0;
        while ci < counts.len() {
            let count = counts[ci];
            let set = pst(ty, count);
            let pairs = range_pairs(count);
            let mut pi = 0;
            while pi < pairs.len() {
                let (start_query, query_count) = pairs[pi];
                let mut oi = 0;
                while oi < offsets.len() {
                    let offset = offsets[oi];
                    let mut si = 0;
                    while si < sizes.len() {
                        let size = sizes[si];
                        let mut ui = 0;
                        while ui < usages.len() {
                            let usage = usages[ui];
                            let buffer = BufferInfo::new(size, usage);
                            let actual =
                                validate_query_resolve(&set, start_query, query_count, offset, &buffer);
                            let expected = oracle_validate_query_resolve(
                                &set,
                                start_query,
                                query_count,
                                offset,
                                size,
                                usage,
                            );
                            assert_eq!(
                                actual, expected,
                                "ty={ty:?} count={count} start={start_query} qcount={query_count} offset={offset} size={size} usage={usage:?}"
                            );
                            ui += 1;
                        }
                        si += 1;
                    }
                    oi += 1;
                }
                pi += 1;
            }
            ci += 1;
        }
        ti += 1;
    }
}

#[test]
fn resolve_alignment_and_usage_matrix_against_oracle() {
    let types = representative_query_types();
    let counts = [0u32, 1, 2];
    let pairs = [(0u32, 0u32), (0, 1), (1, 0), (2, 0)];
    let offsets = [
        0u64,
        1,
        4,
        128,
        255,
        256,
        257,
        511,
        512,
        u64::MAX - 255,
        u64::MAX,
    ];
    let sizes = [0u64, 8, 256, 512, u64::MAX];
    let usages = [
        BufferUsages::empty(),
        BufferUsages::COPY_DST,
        BufferUsages::COPY_SRC,
        BufferUsages::MAP_READ,
        BufferUsages::QUERY_RESOLVE,
        BufferUsages::QUERY_RESOLVE.union(BufferUsages::COPY_DST),
        BufferUsages::QUERY_RESOLVE
            .union(BufferUsages::COPY_SRC)
            .union(BufferUsages::MAP_READ),
        BufferUsages::INDEX
            .union(BufferUsages::VERTEX)
            .union(BufferUsages::QUERY_RESOLVE),
        BufferUsages::KNOWN,
    ];

    let mut ti = 0;
    while ti < types.len() {
        let ty = types[ti];
        let mut ci = 0;
        while ci < counts.len() {
            let count = counts[ci];
            let set = pst(ty, count);
            let mut pi = 0;
            while pi < pairs.len() {
                let (start_query, query_count) = pairs[pi];
                let mut oi = 0;
                while oi < offsets.len() {
                    let offset = offsets[oi];
                    let mut si = 0;
                    while si < sizes.len() {
                        let size = sizes[si];
                        let mut ui = 0;
                        while ui < usages.len() {
                            let usage = usages[ui];
                            let buffer = BufferInfo::new(size, usage);
                            let actual =
                                validate_query_resolve(&set, start_query, query_count, offset, &buffer);
                            let expected = oracle_validate_query_resolve(
                                &set,
                                start_query,
                                query_count,
                                offset,
                                size,
                                usage,
                            );
                            assert_eq!(
                                actual, expected,
                                "ty={ty:?} count={count} start={start_query} qcount={query_count} offset={offset} size={size} usage={usage:?}"
                            );
                            ui += 1;
                        }
                        si += 1;
                    }
                    oi += 1;
                }
                pi += 1;
            }
            ci += 1;
        }
        ti += 1;
    }
}
