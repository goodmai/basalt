import BasaltCore
import MLX

enum UzuRadixTopKSmallMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.atomic, .math, .simdgroup, .templatedLoads, .nanMath],
        extra: """
        inline uint uzu_topk_key_16(ushort bits) {
            return uint(bits ^ (((bits & 0x8000u) != 0u) ? 0xFFFFu : 0x8000u));
        }

        inline uint uzu_topk_key_32(uint bits) {
            return ((bits & 0x80000000u) != 0u) ? ~bits : (bits ^ 0x80000000u);
        }

        inline uint uzu_topk_key(half val) {
            return uzu_topk_key_16(as_type<ushort>(val));
        }

        inline uint uzu_topk_key(bfloat16_t val) {
            return uzu_topk_key_16(as_type<ushort>(val));
        }

        inline uint uzu_topk_key(float val) {
            return uzu_topk_key_32(as_type<uint>(val));
        }

        inline uint2 uzu_tg_prefix_sum(
            uint value,
            threadgroup uint* sg_totals,
            uint sg,
            uint lane
        ) {
            const uint simd_prefix = simd_prefix_exclusive_sum(value);
            if (lane == 31u) {
                sg_totals[sg] = simd_prefix + value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint prev_total = 0u;
            uint total = 0u;
            for (uint s = 0u; s < 16u; ++s) {
                const uint sg_val = sg_totals[s];
                prev_total += (s < sg) ? sg_val : 0u;
                total += sg_val;
            }
            return uint2(simd_prefix + prev_total, total);
        }

        inline ulong uzu_tg_sort_desc(
            ulong value,
            threadgroup uint* exchange_hi,
            threadgroup uint* exchange_lo,
            uint lid
        ) {
            uint offset = 0u;
            for (uint size = 2u; size <= 512u; size <<= 1u) {
                for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
                    ulong other;
                    if (stride < 32u) {
                        const uint o_hi = simd_shuffle_xor(uint(value >> 32u), ushort(stride));
                        const uint o_lo = simd_shuffle_xor(uint(value & 0xFFFFFFFFu), ushort(stride));
                        other = (ulong(o_hi) << 32u) | ulong(o_lo);
                    } else {
                        exchange_hi[offset + lid] = uint(value >> 32u);
                        exchange_lo[offset + lid] = uint(value & 0xFFFFFFFFu);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const uint partner = lid ^ stride;
                        other = (ulong(exchange_hi[offset + partner]) << 32u)
                            | ulong(exchange_lo[offset + partner]);
                        offset ^= 512u;
                    }
                    const bool keep_larger = ((lid & stride) == 0u) == ((lid & size) == 0u);
                    value = keep_larger ? metal::max(value, other) : metal::min(value, other);
                }
            }
            return value;
        }
        """
    )

    static let source = """
        constexpr uint TG = 512u;
        constexpr uint NSG = 16u;
        constexpr uint MAX_K = 512u;
        constexpr uint RADIX_BITS = 8u;
        constexpr uint BUCKETS = 256u;
        constexpr uint REPLICAS = 8u;
        constexpr uint HIST_SIZE = BUCKETS * REPLICAS;
        constexpr uint ITEMS_PER_THREAD = 16u;
        constexpr uint ITEMS_PER_BLOCK = ITEMS_PER_THREAD * TG;

        const uint slice = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint lid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint rows = basalt_load_u32(meta, 0ul);
        const uint columns = basalt_load_u32(meta, 1ul);
        const uint k = basalt_load_u32(meta, 2ul);
        const uint slices = basalt_load_u32(meta, 3ul);
        if (row >= rows || slice >= slices || k == 0u || k > MAX_K || k > columns) { return; }

        const uint slice_start = MULTI_SLICE ? (slice * (columns / slices)) : 0u;
        const uint slice_length = (MULTI_SLICE && (slice + 1u < slices))
            ? (columns / slices)
            : (columns - slice_start);
        const uint out_row = MULTI_SLICE ? (row * slices + slice) : row;
        const ulong row_base = ulong(row) * ulong(columns) + ulong(slice_start);
        const ulong out_base = ulong(out_row) * ulong(k);

        threadgroup atomic_uint histograms[2u * HIST_SIZE];
        threadgroup uint sg_totals[2u * NSG];
        threadgroup uint chosen_bucket;
        threadgroup uint chosen_rank;
        threadgroup uint winner_keys[MAX_K];
        threadgroup uint winner_slots[MAX_K];
        threadgroup uint winner_columns[MAX_K];

        for (uint idx = lid; idx < 2u * HIST_SIZE; idx += TG) {
            atomic_store_explicit(&histograms[idx], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint threshold_key = 0u;
        uint rank = k - 1u;
        for (uint pass = 0u; pass < uint(PASSES); ++pass) {
            const uint shift = RADIX_BITS * (uint(PASSES) - 1u - pass);
            const uint hist_offset = (pass & 1u) * HIST_SIZE;
            if (pass >= 2u) {
                for (uint idx = lid; idx < HIST_SIZE; idx += TG) {
                    atomic_store_explicit(&histograms[hist_offset + idx], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint base_col = lid * ITEMS_PER_THREAD; base_col < slice_length; base_col += ITEMS_PER_BLOCK) {
                for (uint i = 0u; i < ITEMS_PER_THREAD; ++i) {
                    const uint col = base_col + i;
                    if (col < slice_length) {
                        const uint key = uzu_topk_key(input[row_base + ulong(col)]);
                        const bool prefix_match = (shift + RADIX_BITS >= 32u)
                            ? (threshold_key == 0u)
                            : ((key >> (shift + RADIX_BITS)) == threshold_key);
                        if (prefix_match) {
                            const uint replica = lane % REPLICAS;
                            const uint bucket = (key >> shift) & (BUCKETS - 1u);
                            atomic_fetch_add_explicit(
                                &histograms[hist_offset + bucket * REPLICAS + replica],
                                1u,
                                memory_order_relaxed
                            );
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint bucket = BUCKETS - 1u - lid;
            uint count = 0u;
            if (lid < BUCKETS) {
                for (uint rep = 0u; rep < REPLICAS; ++rep) {
                    count += atomic_load_explicit(
                        &histograms[hist_offset + bucket * REPLICAS + rep],
                        memory_order_relaxed
                    );
                }
            }
            const uint larger_keys = uzu_tg_prefix_sum(count, sg_totals, sg, lane).x;
            if (larger_keys <= rank && rank < larger_keys + count) {
                chosen_bucket = bucket;
                chosen_rank = rank - larger_keys;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threshold_key = (threshold_key << RADIX_BITS) | chosen_bucket;
            rank = chosen_rank;
        }

        const uint tie_winner_count = rank + 1u;
        const uint above_threshold_count = k - tie_winner_count;
        uint above_before = 0u;
        uint ties_before = 0u;
        for (uint block = 0u; block * ITEMS_PER_BLOCK < slice_length; ++block) {
            const uint first_col = block * ITEMS_PER_BLOCK + lid * ITEMS_PER_THREAD;
            uint keys[ITEMS_PER_THREAD];
            bool valid[ITEMS_PER_THREAD];
            uint t_above = 0u;
            uint t_ties = 0u;
            for (uint i = 0u; i < ITEMS_PER_THREAD; ++i) {
                const uint col = first_col + i;
                valid[i] = col < slice_length;
                keys[i] = valid[i] ? uzu_topk_key(input[row_base + ulong(col)]) : 0u;
                t_above += uint(valid[i] && keys[i] > threshold_key);
                t_ties += uint(valid[i] && keys[i] == threshold_key);
            }
            const uint2 prefix_total = uzu_tg_prefix_sum(
                t_above | (t_ties << 16u),
                sg_totals + (block & 1u) * NSG,
                sg,
                lane
            );
            uint above_slot = above_before + (prefix_total.x & 0xFFFFu);
            uint tie_rank = ties_before + (prefix_total.x >> 16u);
            for (uint i = 0u; i < ITEMS_PER_THREAD; ++i) {
                const uint col = first_col + i;
                const bool is_above = valid[i] && keys[i] > threshold_key;
                const bool is_tie = valid[i] && keys[i] == threshold_key;
                const uint slot = above_slot + metal::min(tie_rank, tie_winner_count);
                if (is_above || (is_tie && tie_rank < tie_winner_count)) {
                    if (SORTED) {
                        winner_keys[slot] = keys[i];
                        winner_slots[slot] = 0xFFFFFFFFu - slot;
                        winner_columns[slot] = col;
                    } else {
                        const uint emitted_id = MAP_IDS
                            ? basalt_load_u32(input_ids, ulong(row) * ulong(columns) + ulong(col))
                            : (slice_start + col);
                        output_ids[out_base + ulong(slot)] = int(emitted_id);
                        output_values[out_base + ulong(slot)] = input[row_base + ulong(col)];
                    }
                }
                above_slot += uint(is_above);
                tie_rank += uint(is_tie);
            }
            above_before += prefix_total.y & 0xFFFFu;
            ties_before += prefix_total.y >> 16u;
            if (above_before == above_threshold_count && ties_before >= tie_winner_count) {
                break;
            }
        }

        if (SORTED) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup uint* sort_ex_hi = reinterpret_cast<threadgroup uint*>(histograms);
            threadgroup uint* sort_ex_lo = sort_ex_hi + 1024u;
            const ulong packed = (lid < k)
                ? ((ulong(winner_keys[lid]) << 32u) | ulong(winner_slots[lid]))
                : 0ul;
            const ulong sorted_val = uzu_tg_sort_desc(packed, sort_ex_hi, sort_ex_lo, lid);
            if (lid < k) {
                const uint slot = 0xFFFFFFFFu - uint(sorted_val & 0xFFFFFFFFu);
                const uint col = winner_columns[slot];
                const uint emitted_id = MAP_IDS
                    ? basalt_load_u32(input_ids, ulong(row) * ulong(columns) + ulong(col))
                    : (slice_start + col);
                output_ids[out_base + ulong(lid)] = int(emitted_id);
                output_values[out_base + ulong(lid)] = input[row_base + ulong(col)];
            }
        }
        """
}
