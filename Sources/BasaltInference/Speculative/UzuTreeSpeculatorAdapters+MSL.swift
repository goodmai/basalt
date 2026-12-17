import BasaltCore
import MLX

enum UzuTreeSpeculatorMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.math, .simdgroup, .templatedLoads, .nanMath],
        extra: """
        inline uint64_t uzu_prng_derive(uint64_t seed, uint64_t index) {
            uint64_t h = seed + index;
            h ^= h >> 33u;
            h *= 0xFF51AFD7ED558CCDUL;
            h ^= h >> 33u;
            h *= 0xC4CEB9FE1A85EC53UL;
            h ^= h >> 33u;
            return h;
        }

        inline uint2 uzu_linearize_range(
            uint slot,
            uint kept,
            threadgroup const ushort* selected,
            threadgroup const int* parents
        ) {
            uint before = 0u;
            uint descendants = 0u;
            for (uint i = 0u; i < kept; ++i) {
                const uint other = uint(selected[i]);
                uint ax = slot;
                uint ay = other;
                uint cx = slot;
                uint cy = other;
                while (ax != ay) {
                    if (ax < ay) {
                        cy = ay;
                        ay = uint(parents[ay]);
                    } else {
                        cx = ax;
                        ax = uint(parents[ax]);
                    }
                }
                const uint common = ax;
                descendants += uint(common == slot);
                before += uint(common != slot && (common == other || cy < cx));
            }
            return uint2(before, before + descendants - 1u);
        }
        """
    )

    static let linearizeTreeSource = """
        constexpr uint TG = 256u;
        constexpr uint NSG = 8u;
        constexpr uint MAX_SLOTS = 512u;
        constexpr uint SLOTS_PER_THREAD = 2u;
        constexpr uint NONE = 0xFFFFFFFFu;

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint total_slots = metal::min(MAX_SLOTS, basalt_load_u32(meta, 0ul));
        const uint budget = basalt_load_u32(meta, 1ul);
        const uint root_pos = basalt_load_u32(meta, 2ul);
        const uint64_t prng_seed = ulong(basalt_load_u32(seed_in, 0ul))
            | (ulong(basalt_load_u32(seed_in, 1ul)) << 32u);
        if (total_slots == 0u || budget == 0u) { return; }

        threadgroup int parent_slots[MAX_SLOTS];
        threadgroup ushort selected_slots[MAX_SLOTS];
        threadgroup ushort flat_slots[MAX_SLOTS];
        threadgroup uint4 reduction[NSG];
        threadgroup uint tg_selected_slot;
        threadgroup float tg_selected_score;

        const float root_score = basalt_load_f32(slot_edge_logprobs, 0ul);
        int parents[SLOTS_PER_THREAD];
        float scores[SLOTS_PER_THREAD];
        uint open_mask = 0u;
        uint kept_mask = uint(tid == 0u);

        for (uint item = 0u; item < SLOTS_PER_THREAD; ++item) {
            const uint slot = tid + item * TG;
            parents[item] = -1;
            scores[item] = -INFINITY;
            if (slot < total_slots) {
                const bool valid = basalt_load_u32(slot_valid, ulong(slot)) != 0u;
                const int p = valid ? basalt_load_i32(slot_parents, ulong(slot)) : -1;
                parents[item] = p;
                const float edge = basalt_load_f32(slot_edge_logprobs, ulong(slot));
                scores[item] = (p == 0) ? (root_score + edge) : edge;
                parent_slots[slot] = p;
                if (valid && p == 0 && slot != 0u) {
                    open_mask |= (1u << item);
                }
            } else {
                parent_slots[slot] = -1;
            }
        }
        if (tid == 0u) {
            selected_slots[0] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kept = 1u;
        while (kept < budget) {
            float best_lp = -INFINITY;
            uint best = NONE;
            uint first_open = NONE;
            uint first_nan = NONE;
            for (uint item = 0u; item < SLOTS_PER_THREAD; ++item) {
                if ((open_mask & (1u << item)) == 0u) { continue; }
                const uint slot = tid + item * TG;
                const float lp = scores[item];
                first_open = metal::min(first_open, slot);
                first_nan = metal::min(first_nan, basalt_is_nan(lp) ? slot : NONE);
                const bool better = (lp > best_lp) || (lp == best_lp && slot < best);
                best = better ? slot : best;
                best_lp = better ? lp : best_lp;
            }
            const float sg_max_lp = simd_max(best_lp);
            const uint sg_winner = simd_min((best_lp == sg_max_lp) ? best : NONE);
            const uint sg_first = simd_min(first_open);
            const uint sg_nan = simd_min(first_nan);
            if (lane == 0u) {
                reduction[sg] = uint4(as_type<uint>(sg_max_lp), sg_winner, sg_first, sg_nan);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint4 v = (lane < NSG)
                    ? reduction[lane]
                    : uint4(as_type<uint>(-INFINITY), NONE, NONE, NONE);
                const float g_lp = as_type<float>(v.x);
                const float top_lp = simd_max(g_lp);
                const uint top_slot = simd_min((g_lp == top_lp) ? v.y : NONE);
                const uint f_open = simd_min(v.z);
                const uint f_nan = simd_min(v.w);
                if (lane == 0u) {
                    const bool keep_nan = (f_open != NONE) && (f_open == f_nan);
                    tg_selected_slot = keep_nan ? f_open : top_slot;
                    tg_selected_score = keep_nan ? NAN : top_lp;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint picked = tg_selected_slot;
            if (picked == NONE) { break; }
            const float picked_score = tg_selected_score;
            if (tid == 0u) {
                selected_slots[kept] = ushort(picked);
            }
            uint children = 0u;
            for (uint item = 0u; item < SLOTS_PER_THREAD; ++item) {
                const uint slot = tid + item * TG;
                if (slot < total_slots) {
                    kept_mask |= uint(slot == picked) << item;
                    const bool is_child = (parents[item] == int(picked));
                    children |= uint(is_child) << item;
                    if (is_child) {
                        scores[item] = picked_score + scores[item];
                    }
                }
            }
            open_mask = (open_mask | children) & ~kept_mask;
            kept += 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint item = 0u; item < SLOTS_PER_THREAD; ++item) {
            const uint slot = tid + item * TG;
            if (slot >= total_slots || ((kept_mask & (1u << item)) == 0u)) { continue; }
            const uint2 range = uzu_linearize_range(slot, kept, selected_slots, parent_slots);
            const uint tok = basalt_load_u32(slot_tokens, ulong(slot));
            const uint depth = basalt_load_u32(slot_depths, ulong(slot));
            const ulong out_base = ulong(range.x) * 4ul;
            out_nodes[out_base + 0ul] = int(range.x);
            out_nodes[out_base + 1ul] = int(range.y);
            out_nodes[out_base + 2ul] = int(depth);
            out_nodes[out_base + 3ul] = -1;
            out_tokens[range.x] = tok;
            const uint64_t derived = WITH_SEEDS ? uzu_prng_derive(prng_seed, ulong(root_pos) + ulong(depth)) : 0ul;
            out_seeds_lo[range.x] = uint(derived & 0xFFFFFFFFUL);
            out_seeds_hi[range.x] = uint(derived >> 32u);
            flat_slots[slot] = ushort(range.x);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint item = 0u; item < SLOTS_PER_THREAD; ++item) {
            const uint slot = tid + item * TG;
            if (slot >= total_slots || ((kept_mask & (1u << item)) == 0u)) { continue; }
            const int parent = parents[item];
            const int flat_parent = (parent < 0) ? -1 : int(flat_slots[parent]);
            out_nodes[ulong(flat_slots[slot]) * 4ul + 3ul] = flat_parent;
        }
        for (uint flat = kept + tid; flat < budget; flat += TG) {
            const ulong out_base = ulong(flat) * 4ul;
            out_nodes[out_base + 0ul] = -1;
            out_nodes[out_base + 1ul] = 0;
            out_nodes[out_base + 2ul] = 0;
            out_nodes[out_base + 3ul] = -1;
            out_tokens[flat] = 0u;
            out_seeds_lo[flat] = 0u;
            out_seeds_hi[flat] = 0u;
        }
        """
}
