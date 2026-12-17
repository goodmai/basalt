import BasaltCore
import Foundation
import MLX

enum UzuGPUContextRingMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.math, .templatedLoads, .softcapMath],
        extra: ""
    )

    static let updateSource = """
        constexpr uint TG = 256u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint capacity = basalt_load_u32(meta, 0ul);
        const uint input_length = basalt_load_u32(meta, 1ul);
        if (capacity == 0u) { return; }

        const uint ring_offset = basalt_load_u32(ring_in, 0ul);
        const uint ring_length = basalt_load_u32(ring_in, 1ul);

        for (uint idx = tid; idx < capacity; idx += TG) {
            ring_out[2u + idx] = basalt_load_u32(ring_in, ulong(2u + idx));
        }
        threadgroup_barrier(mem_flags::mem_device);

        const uint write_start = input_length > capacity ? (input_length - capacity) : 0u;
        for (uint i = write_start + tid; i < input_length; i += TG) {
            const uint slot = (ring_offset + ring_length + i) % capacity;
            ring_out[2u + slot] = basalt_load_u32(input_tokens, ulong(i));
        }

        if (tid == 0u) {
            const uint total_length = ring_length + input_length;
            const uint next_length = metal::min(total_length, capacity);
            uint next_offset = ring_offset;
            if (total_length > capacity) {
                next_offset = (ring_offset + total_length - capacity) % capacity;
            }
            ring_out[0] = next_offset;
            ring_out[1] = next_length;
        }
        """

    static let penaltySource = """
        constexpr uint TG = 256u;
        const uint sample_index = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;

        const uint capacity = basalt_load_u32(meta, 0ul);
        const uint vocab_size = basalt_load_u32(meta, 1ul);
        const uint sampling_start = basalt_load_u32(meta, 2ul);
        const uint sampling_length = basalt_load_u32(meta, 3ul);
        const uint token_count = basalt_load_u32(meta, 4ul);
        const float penalty = basalt_load_f32(params, 0ul);

        if (sample_index >= sampling_length) {
            if (vocab_size == 0u) { return; }
            const ulong row_base = ulong(sample_index) * ulong(vocab_size);
            for (uint col = tid; col < vocab_size; col += TG) {
                logits_out[row_base + ulong(col)] = original_logits[row_base + ulong(col)];
            }
            return;
        }
        if (vocab_size == 0u) { return; }

        const ulong row_base = ulong(sample_index) * ulong(vocab_size);
        for (uint col = tid; col < vocab_size; col += TG) {
            logits_out[row_base + ulong(col)] = original_logits[row_base + ulong(col)];
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (capacity == 0u || penalty == 1.0f || penalty <= 0.0f) { return; }

        const uint ring_offset = basalt_load_u32(ring, 0ul);
        const uint ring_length = metal::min(basalt_load_u32(ring, 1ul), capacity);
        const uint batch_index = sampling_start + sample_index;
        const uint batch_height = (IS_TRIE && batch_index < token_count)
            ? basalt_load_u32(trie_heights, ulong(batch_index))
            : batch_index;
        const uint batch_prefix_len = (token_count == 0u) ? 0u : (batch_height + 1u);
        const uint total_length = ring_length + batch_prefix_len;
        const uint window_length = metal::min(total_length, capacity);

        for (uint w = tid; w < window_length; w += TG) {
            const uint source_index = total_length - window_length + w;
            uint token_id = vocab_size;
            if (source_index < ring_length) {
                const uint slot = (ring_offset + source_index) % capacity;
                token_id = basalt_load_u32(ring, ulong(2u + slot));
            } else {
                const uint target_height = source_index - ring_length;
                if (IS_TRIE) {
                    int cur = int(batch_index);
                    uint steps = batch_height >= target_height ? (batch_height - target_height) : 0u;
                    while (steps > 0u && cur >= 0 && uint(cur) < token_count) {
                        cur = basalt_load_i32(trie_parents, ulong(cur));
                        steps -= 1u;
                    }
                    if (cur >= 0 && uint(cur) < token_count) {
                        token_id = basalt_load_u32(token_ids, ulong(cur));
                    }
                } else if (target_height < token_count) {
                    token_id = basalt_load_u32(token_ids, ulong(target_height));
                }
            }
            if (token_id < vocab_size) {
                const float raw = float(original_logits[row_base + ulong(token_id)]);
                if (isfinite(raw)) {
                    const float penalized = (raw > 0.0f) ? basalt_safe_div(raw, penalty) : (raw * penalty);
                    logits_out[row_base + ulong(token_id)] = static_cast<T>(penalized);
                }
            }
        }
        """
}

public struct UzuGPUContextRingState {
    public let capacity: Int
    public private(set) var packedRing: MLXArray

    public init(capacity: Int) {
        let safeCapacity = max(1, capacity)
        self.capacity = safeCapacity
        self.packedRing = MLXArray.zeros([safeCapacity + 2], type: UInt32.self)
    }

    public init(capacity: Int, packedRing: MLXArray) {
        self.capacity = max(1, capacity)
        self.packedRing = packedRing
    }

    public mutating func append(_ tokens: MLXArray, useMetal: Bool = true) {
        let flat = tokens.asType(.uint32).reshaped(-1)
        guard flat.size > 0 else { return }
        packedRing = UzuGPUContextRingKernel.updateRing(
            ring: packedRing,
            capacity: capacity,
            tokens: flat,
            useMetal: useMetal
        )
    }

    public func snapshotTokens() -> [UInt32] {
        eval(packedRing)
        let raw = packedRing.asArray(UInt32.self)
        guard raw.count >= capacity + 2 else { return [] }
        let offset = Int(raw[0])
        let length = min(capacity, Int(raw[1]))
        return (0 ..< length).map { idx in
            raw[2 + ((offset + idx) % capacity)]
        }
    }
}

public struct UzuTrieWindowContext {
    public var parents: MLXArray
    public var heights: MLXArray

    public init(parents: MLXArray, heights: MLXArray) {
        self.parents = parents
        self.heights = heights
    }
}

public struct UzuRepetitionWindowRequest {
    public var ring: MLXArray
    public var capacity: Int
    public var tokenIDs: MLXArray
    public var samplingStart: Int
    public var samplingLength: Int
    public var repetitionPenalty: Float
    public var trie: UzuTrieWindowContext?

    public init(
        ring: MLXArray,
        capacity: Int,
        tokenIDs: MLXArray,
        repetitionPenalty: Float = 1.0,
        samplingStart: Int = 0,
        trie: UzuTrieWindowContext? = nil
    ) {
        self.ring = ring
        self.capacity = max(1, capacity)
        self.tokenIDs = tokenIDs
        self.samplingStart = max(0, samplingStart)
        self.samplingLength = max(1, tokenIDs.size - max(0, samplingStart))
        self.repetitionPenalty = repetitionPenalty
        self.trie = trie
    }
}

public enum UzuGPUContextRingKernel {
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let updateKernel = MLXFast.metalKernel(
        name: "basalt_uzu_context_ring_update",
        inputNames: ["ring_in", "input_tokens", "meta"],
        outputNames: ["ring_out"],
        source: UzuGPUContextRingMSL.updateSource,
        header: UzuGPUContextRingMSL.header,
        ensureRowContiguous: true
    )

    private static let penaltyKernel = MLXFast.metalKernel(
        name: "basalt_uzu_repetition_penalty",
        inputNames: ["original_logits", "ring", "token_ids", "trie_parents", "trie_heights", "params", "meta"],
        outputNames: ["logits_out"],
        source: UzuGPUContextRingMSL.penaltySource,
        header: UzuGPUContextRingMSL.header,
        ensureRowContiguous: true
    )

    public static func updateRing(
        ring: MLXArray,
        capacity: Int,
        tokens: MLXArray,
        useMetal: Bool = true
    ) -> MLXArray {
        let cap = max(1, capacity)
        let flat = contiguous(tokens.dtype == .uint32 ? tokens : tokens.asType(.uint32)).reshaped(-1)
        let count = flat.size
        guard count > 0 else { return ring }
        if useMetal, Device.defaultDevice() == .gpu {
            let ringArg = padU32(ring, minCount: cap + 2)
            let tokensArg = padMin8U32(flat)
            let meta = MLXArray([UInt32(cap), UInt32(count), 0, 0, 0, 0, 0, 0])
            return updateKernel(
                [ringArg, tokensArg, meta],
                grid: (256, 1, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[cap + 2]],
                outputDTypes: [.uint32]
            )[0]
        }
        return cpuUpdateRing(ring: ring, capacity: cap, tokens: flat)
    }

    public static func applyRepetitionPenalty(
        logits: MLXArray,
        request: UzuRepetitionWindowRequest,
        useMetal: Bool = true
    ) -> MLXArray {
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        let leading = Array(logits.shape.dropLast())
        guard rows > 0,
              vocab > 0,
              request.repetitionPenalty > 0,
              request.repetitionPenalty != 1.0
        else { return logits }
        let sampleRows = min(rows, max(1, request.samplingLength))
        if useMetal, Device.defaultDevice() == .gpu, supportedDTypes.contains(logits.dtype) {
            let isTrie = request.trie != nil
            let flatTokens = request.tokenIDs.asType(.uint32).reshaped(-1)
            let meta = MLXArray([
                UInt32(request.capacity),
                UInt32(vocab),
                UInt32(request.samplingStart),
                UInt32(sampleRows),
                UInt32(flatTokens.size),
                0, 0, 0,
            ])
            let params = MLXArray([request.repetitionPenalty, 0, 0, 0, 0, 0, 0, 0])
            let trieLen = max(8, max(flatTokens.size, request.samplingStart + sampleRows))
            let parentsArg = padI32(request.trie?.parents, minCount: trieLen)
            let heightsArg = padU32(request.trie?.heights, minCount: trieLen)
            let out = penaltyKernel(
                [
                    contiguous(logits.reshaped(rows, vocab)),
                    padU32(request.ring, minCount: max(8, request.capacity + 2)),
                    padMin8U32(flatTokens),
                    parentsArg,
                    heightsArg,
                    params,
                    meta,
                ],
                template: [("T", logits.dtype), ("IS_TRIE", isTrie)],
                grid: (256, rows, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[rows, vocab]],
                outputDTypes: [logits.dtype]
            )[0]
            return out.reshaped(leading + [vocab])
        }
        return cpuApplyPenalty(logits: logits, request: request).reshaped(leading + [vocab])
    }
}

extension UzuGPUContextRingKernel {
    private static func padMin8U32(_ array: MLXArray?) -> MLXArray {
        padU32(array, minCount: 8)
    }

    private static func padU32(_ array: MLXArray?, minCount: Int) -> MLXArray {
        let floorCount = max(8, minCount)
        guard let array else { return MLXArray.zeros([floorCount], type: UInt32.self) }
        let flat = contiguous(array.dtype == .uint32 ? array : array.asType(.uint32)).reshaped(-1)
        guard flat.size < floorCount else { return flat }
        let pad = MLXArray.zeros([floorCount - flat.size], type: UInt32.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    private static func padI32(_ array: MLXArray?, minCount: Int) -> MLXArray {
        let floorCount = max(8, minCount)
        guard let array else { return MLXArray.zeros([floorCount], type: Int32.self) }
        let flat = contiguous(array.dtype == .int32 ? array : array.asType(.int32)).reshaped(-1)
        guard flat.size < floorCount else { return flat }
        let pad = MLXArray.zeros([floorCount - flat.size], type: Int32.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    private static func cpuUpdateRing(ring: MLXArray, capacity: Int, tokens: MLXArray) -> MLXArray {
        eval(ring, tokens)
        var raw = ring.asArray(UInt32.self)
        if raw.count < capacity + 2 {
            raw = [UInt32](repeating: 0, count: capacity + 2)
        }
        var offset = Int(raw[0])
        var length = Int(raw[1])
        let incoming = tokens.asArray(UInt32.self)
        let writeStart = max(0, incoming.count - capacity)
        for i in writeStart ..< incoming.count {
            let slot = (offset + length + i) % capacity
            raw[2 + slot] = incoming[i]
        }
        let total = length + incoming.count
        length = min(total, capacity)
        if total > capacity {
            offset = (offset + total - capacity) % capacity
        }
        raw[0] = UInt32(offset)
        raw[1] = UInt32(length)
        return MLXArray(raw, [capacity + 2])
    }

    private static func cpuApplyPenalty(logits: MLXArray, request: UzuRepetitionWindowRequest) -> MLXArray {
        let vocab = logits.dim(-1)
        let rows = logits.size / vocab
        let f32 = logits.dtype == .float32 ? logits : logits.asType(.float32)
        let tokensU32 = request.tokenIDs.asType(.uint32).reshaped(-1)
        eval(f32, request.ring, tokensU32)
        var hostLogits = f32.asArray(Float.self)
        let ringArr = request.ring.asArray(UInt32.self)
        let tokenArr = tokensU32.asArray(UInt32.self)
        let parents = request.trie.map { ctx -> [Int32] in eval(ctx.parents); return ctx.parents.asType(.int32).asArray(Int32.self) }
        let heights = request.trie.map { ctx -> [UInt32] in eval(ctx.heights); return ctx.heights.asType(.uint32).asArray(UInt32.self) }
        let sampleRows = min(rows, max(1, request.samplingLength))
        for sampleIdx in 0 ..< sampleRows {
            let windowTokens = cpuWindowTokens(
                sampleIdx: sampleIdx, request: request, ringArr: ringArr,
                tokenArr: tokenArr, parents: parents, heights: heights
            )
            let rowBase = sampleIdx * vocab
            for tok in Set(windowTokens) where tok < vocab {
                let raw = hostLogits[rowBase + tok]
                if raw.isFinite {
                    hostLogits[rowBase + tok] = raw > 0 ? (raw / request.repetitionPenalty) : (raw * request.repetitionPenalty)
                }
            }
        }
        return MLXArray(hostLogits, [rows, vocab]).asType(logits.dtype)
    }

    private static func cpuWindowTokens(
        sampleIdx: Int,
        request: UzuRepetitionWindowRequest,
        ringArr: [UInt32],
        tokenArr: [UInt32],
        parents: [Int32]?,
        heights: [UInt32]?
    ) -> [Int] {
        let ringOffset = Int(ringArr[0])
        let ringLen = Int(ringArr[1])
        let batchIdx = request.samplingStart + sampleIdx
        let batchHeight = heights.map { Int($0[batchIdx]) } ?? batchIdx
        let batchPrefix = tokenArr.isEmpty ? 0 : (batchHeight + 1)
        let totalLen = ringLen + batchPrefix
        let winLen = min(totalLen, request.capacity)
        var out: [Int] = []
        out.reserveCapacity(winLen)
        for w in 0 ..< winLen {
            let src = totalLen - winLen + w
            if src < ringLen {
                let slot = (ringOffset + src) % request.capacity
                out.append(Int(ringArr[2 + slot]))
            } else {
                let targetH = src - ringLen
                if let parents {
                    var cur = batchIdx
                    var steps = max(0, batchHeight - targetH)
                    while steps > 0, cur >= 0, cur < tokenArr.count {
                        cur = Int(parents[cur])
                        steps -= 1
                    }
                    if cur >= 0, cur < tokenArr.count { out.append(Int(tokenArr[cur])) }
                } else if targetH < tokenArr.count {
                    out.append(Int(tokenArr[targetH]))
                }
            }
        }
        return out
    }
}
