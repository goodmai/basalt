import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct UzuUnifiedSamplingConfig: Sendable, Equatable {
    public var temperature: Float
    public var topK: Int
    public var topP: Float
    public var minP: Float
    public var requestSeed: UInt64
    public var domain: SelectionDomain

    public init(
        temperature: Float = 1.0,
        topK: Int = 0,
        topP: Float = 1.0,
        minP: Float = 0.0,
        requestSeed: UInt64 = 0,
        domain: SelectionDomain = .target
    ) {
        self.temperature = temperature
        self.topK = max(0, topK)
        self.topP = topP
        self.minP = max(0.0, minP)
        self.requestSeed = requestSeed
        self.domain = domain
    }
}

public struct UzuUnifiedSamplingInputs {
    public var seeds: MLXArray?
    public var positions: MLXArray?
    public var bitmask: MLXArray?
    public var vocabIDs: MLXArray?

    public init(
        seeds: MLXArray? = nil,
        positions: MLXArray? = nil,
        bitmask: MLXArray? = nil,
        vocabIDs: MLXArray? = nil
    ) {
        self.seeds = seeds
        self.positions = positions
        self.bitmask = bitmask
        self.vocabIDs = vocabIDs
    }
}

public enum UzuUnifiedSamplingKernel {
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let kernel = MLXFast.metalKernel(
        name: "basalt_uzu_unified_sampling",
        inputNames: [
            "logits", "seed_lo", "seed_hi", "positions",
            "bitmask", "vocab_ids", "params", "meta",
        ],
        outputNames: ["tokens", "invalid"],
        source: UzuUnifiedSamplingMSL.source,
        header: UzuUnifiedSamplingMSL.header,
        ensureRowContiguous: true
    )

    public static func sample(
        logits: MLXArray,
        config: UzuUnifiedSamplingConfig = UzuUnifiedSamplingConfig(),
        inputs: UzuUnifiedSamplingInputs = UzuUnifiedSamplingInputs(),
        useMetal: Bool = true
    ) throws(BasaltError) -> MLXArray {
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        let leading = Array(logits.shape.dropLast())
        guard rows > 0, vocab > 0 else {
            return MLXArray.zeros(leading, type: Int32.self)
        }
        let flatSeeds = resolvedSeeds(inputs.seeds, rows: rows, defaultSeed: config.requestSeed)
        let flatPositions = resolvedPositions(inputs.positions, rows: rows)
        try validateShapes(rows: rows, vocab: vocab, bitmask: inputs.bitmask, vocabIDs: inputs.vocabIDs)
        if useMetal, Device.defaultDevice() == .gpu, supportedDTypes.contains(logits.dtype) {
            let out = try dispatchMetal(
                logits: contiguous(logits.reshaped(rows, vocab)),
                seeds: flatSeeds,
                positions: flatPositions,
                bitmask: inputs.bitmask,
                vocabIDs: inputs.vocabIDs,
                config: config
            )
            NativeKernelStatus.recordMetalHit(.fusedSampler)
            return out.reshaped(leading)
        }
        let reason = Device.defaultDevice() == .gpu ? "unsupported_dtype" : "cpu_device"
        NativeKernelStatus.recordFallback(.fusedSampler, reason: reason)
        return try cpuSampleBatch(
            logits: logits.reshaped(rows, vocab),
            seeds: flatSeeds,
            positions: flatPositions,
            bitmask: inputs.bitmask,
            vocabIDs: inputs.vocabIDs,
            config: config
        ).reshaped(leading)
    }
}

extension UzuUnifiedSamplingKernel {
    private static func resolvedSeeds(_ seeds: MLXArray?, rows: Int, defaultSeed: UInt64) -> MLXArray {
        guard let seeds else {
            return MLXArray([UInt64](repeating: defaultSeed, count: rows))
        }
        return seeds.asType(.uint64).reshaped(rows)
    }

    private static func resolvedPositions(_ positions: MLXArray?, rows: Int) -> MLXArray {
        guard let positions else {
            return MLXArray.zeros([rows], type: UInt32.self)
        }
        return positions.asType(.uint32).reshaped(rows)
    }

    private static func validateShapes(
        rows: Int,
        vocab: Int,
        bitmask: MLXArray?,
        vocabIDs: MLXArray?
    ) throws(BasaltError) {
        if let vocabIDs, vocabIDs.size != vocab {
            throw .inferenceError("UzuUnifiedSamplingKernel vocabIDs count \(vocabIDs.size) != vocab \(vocab)")
        }
        if let bitmask {
            let expectedWords = (vocab + 31) / 32
            let expectedTotal = rows * expectedWords
            if bitmask.size != expectedTotal {
                throw .inferenceError("UzuUnifiedSamplingKernel bitmask size \(bitmask.size) != expected \(expectedTotal)")
            }
        }
    }

    private static func padMin8U32(_ array: MLXArray) -> MLXArray {
        let flat = contiguous(array.dtype == .uint32 ? array : array.asType(.uint32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], type: UInt32.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    private static func dispatchMetal(
        logits: MLXArray,
        seeds: MLXArray,
        positions: MLXArray,
        bitmask: MLXArray?,
        vocabIDs: MLXArray?,
        config: UzuUnifiedSamplingConfig
    ) throws(BasaltError) -> MLXArray {
        let (rows, vocab) = (logits.dim(0), logits.dim(1))
        let isStochastic = config.temperature.isFinite && config.temperature > 0
        let hasTemp = isStochastic && config.temperature != 1.0
        let hasTopK = isStochastic && config.topK > 0 && config.topK < vocab
        let hasTopP = isStochastic && config.topP > 0 && config.topP < 1
        let hasMinP = isStochastic && config.minP > 0
        let hasBitmask = bitmask != nil
        let hasVocabIDs = vocabIDs != nil
        let bitmaskStride = (vocab + 31) / 32

        let seedLo = padMin8U32((seeds & UInt64(0xFFFF_FFFF)).asType(.uint32))
        let seedHi = padMin8U32((seeds >> UInt64(32)).asType(.uint32))
        let posArg = padMin8U32(positions)
        let maskArg = bitmask.map(padMin8U32) ?? MLXArray.zeros([8], type: UInt32.self)
        let idsArg = vocabIDs.map(padMin8U32) ?? MLXArray.zeros([8], type: UInt32.self)
        let params = MLXArray([config.temperature, config.topP, config.minP, 0, 0, 0, 0, 0])
        let meta = MLXArray([
            UInt32(rows), UInt32(vocab), config.domain.rawValue,
            UInt32(config.topK), UInt32(bitmaskStride), 0, 0, 0,
        ])
        let outputs = kernel(
            [logits, seedLo, seedHi, posArg, maskArg, idsArg, params, meta],
            template: [
                ("T", logits.dtype),
                ("STOCHASTIC", isStochastic),
                ("HAS_BITMASK", hasBitmask),
                ("HAS_TEMP", hasTemp),
                ("HAS_TOP_K", hasTopK),
                ("HAS_TOP_P", hasTopP),
                ("HAS_MIN_P", hasMinP),
                ("HAS_VIDS", hasVocabIDs),
            ],
            grid: (256, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows], [rows]],
            outputDTypes: [.int32, .uint32]
        )
        let invalidFlags = outputs[1].asArray(UInt32.self)
        if invalidFlags.contains(where: { $0 == 1 }) {
            throw .inferenceError("non-finite or all-masked logits in UzuUnifiedSamplingKernel")
        }
        guard invalidFlags.contains(where: { $0 == 2 }) else { return outputs[0] }
        let cpuTokens = try cpuSampleBatch(
            logits: logits, seeds: seeds, positions: positions,
            bitmask: bitmask, vocabIDs: vocabIDs, config: config
        )
        return mergeRejectedRows(gpu: outputs[0], cpu: cpuTokens, flags: invalidFlags, rows: rows)
    }

    private static func mergeRejectedRows(gpu: MLXArray, cpu: MLXArray, flags: [UInt32], rows: Int) -> MLXArray {
        var merged = gpu.asArray(Int32.self)
        let cpuArr = cpu.asArray(Int32.self)
        for idx in flags.indices where flags[idx] == 2 {
            merged[idx] = cpuArr[idx]
        }
        return MLXArray(merged, [rows])
    }
}

extension UzuUnifiedSamplingKernel {
    private static func cpuSampleBatch(
        logits: MLXArray,
        seeds: MLXArray,
        positions: MLXArray,
        bitmask: MLXArray?,
        vocabIDs: MLXArray?,
        config: UzuUnifiedSamplingConfig
    ) throws(BasaltError) -> MLXArray {
        let (rows, vocab) = (logits.dim(0), logits.dim(1))
        let f32 = logits.dtype == .float32 ? logits : logits.asType(.float32)
        let maskU32 = bitmask?.asType(.uint32).reshaped(-1)
        let idsU32 = vocabIDs?.asType(.uint32).reshaped(vocab)
        if let maskU32, let idsU32 {
            eval(f32, seeds, positions, maskU32, idsU32)
        } else if let maskU32 {
            eval(f32, seeds, positions, maskU32)
        } else if let idsU32 {
            eval(f32, seeds, positions, idsU32)
        } else {
            eval(f32, seeds, positions)
        }
        let hostLogits = f32.asArray(Float.self)
        let hostSeeds = seeds.asArray(UInt64.self)
        let hostPos = positions.asArray(UInt32.self)
        let hostMask = maskU32?.asArray(UInt32.self)
        let hostIDs = idsU32?.asArray(UInt32.self)
        let maskStride = (vocab + 31) / 32
        var picked = [Int32](repeating: 0, count: rows)
        for row in 0 ..< rows {
            let start = row * vocab
            var rowSlice = Array(hostLogits[start ..< (start + vocab)])
            if let hostMask {
                let maskStart = row * maskStride
                for col in 0 ..< vocab {
                    let word = hostMask[maskStart + (col >> 5)]
                    if ((word >> (col & 31)) & 1) == 0 {
                        rowSlice[col] = -Float.infinity
                    }
                }
            }
            picked[row] = Int32(try cpuSampleRow(
                logits: rowSlice,
                vocabIDs: hostIDs,
                seed: hostSeeds[row],
                position: hostPos[row],
                config: config
            ))
        }
        return MLXArray(picked, [rows])
    }

    private static func cpuSampleRow(
        logits: [Float],
        vocabIDs: [UInt32]?,
        seed: UInt64,
        position: UInt32,
        config: UzuUnifiedSamplingConfig
    ) throws(BasaltError) -> Int {
        try Philox4x32_10.validateRow(logits)
        let isStochastic = config.temperature.isFinite && config.temperature > 0
        guard isStochastic else {
            return try Philox4x32_10.gumbelArgmax(
                logits: logits,
                vocabIDs: vocabIDs,
                requestSeed: seed,
                position: position,
                domain: config.domain,
                temperature: 0
            )
        }
        let filtered = filterStochasticRow(logits: logits, config: config)
        return try Philox4x32_10.gumbelArgmax(
            logits: filtered,
            vocabIDs: vocabIDs,
            requestSeed: seed,
            position: position,
            domain: config.domain,
            temperature: 1.0
        )
    }

    private static func filterStochasticRow(
        logits: [Float],
        config: UzuUnifiedSamplingConfig
    ) -> [Float] {
        let vocab = logits.count
        let scaled = logits.map { $0 == -Float.infinity ? -Float.infinity : ($0 / config.temperature) }
        let maxPre = scaled.filter { $0 != -Float.infinity }.max() ?? -Float.infinity
        let expVals = scaled.map { $0 == -Float.infinity ? 0.0 : Foundation.exp($0 - maxPre) }
        let norm = max(expVals.reduce(Float(0), +), Float.leastNormalMagnitude)
        let topKLimit = (config.topK > 0 && config.topK < vocab) ? config.topK : Int.max
        let topPLimit = (config.topP > 0 && config.topP < 1) ? config.topP : Float.infinity
        let minPThreshold = config.minP > 0 ? (maxPre + Foundation.log(config.minP)) : -Float.infinity
        let sorted = (0 ..< vocab).filter { scaled[$0] != -Float.infinity }.sorted {
            scaled[$0] != scaled[$1] ? scaled[$0] > scaled[$1] : $0 < $1
        }
        var filtered = [Float](repeating: -Float.infinity, count: vocab)
        var cumProb: Float = 0
        for (rank, idx) in sorted.enumerated() {
            if rank < topKLimit && cumProb < topPLimit && scaled[idx] >= minPThreshold {
                filtered[idx] = scaled[idx]
            }
            cumProb += expVals[idx] / norm
        }
        return filtered
    }
}

extension PhiloxGumbelSampler {
    public func sampleUnified(
        logits: MLXArray,
        position: UInt32? = nil,
        domain: SelectionDomain? = nil,
        bitmask: MLXArray? = nil,
        vocabIDs: MLXArray? = nil,
        useMetal: Bool = true
    ) throws(BasaltError) -> MLXArray {
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        let pos = position ?? consumePosition()
        let seeds = MLXArray([UInt64](repeating: requestSeed, count: max(1, rows)))
        let positions = MLXArray([UInt32](repeating: pos, count: max(1, rows)))
        let config = UzuUnifiedSamplingConfig(
            temperature: temperature,
            topK: topK,
            topP: topP,
            minP: minP,
            requestSeed: requestSeed,
            domain: domain ?? self.domain
        )
        return try UzuUnifiedSamplingKernel.sample(
            logits: logits,
            config: config,
            inputs: UzuUnifiedSamplingInputs(
                seeds: rows > 0 ? seeds : nil,
                positions: rows > 0 ? positions : nil,
                bitmask: bitmask,
                vocabIDs: vocabIDs
            ),
            useMetal: useMetal
        )
    }
}
