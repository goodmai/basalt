import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class PHOTONEngramStepCache: KVCache {
    package static let maxSupportedOrder = 16
    package static let maxSupportedHistoryCapacity = 1_048_576
    package static let maxSupportedOffset = Int(Int32.max)
    package static let validTokenDTypes: Set<DType> = [
        .int8, .int16, .int32, .int64, .uint8, .uint16, .uint32, .uint64
    ]

    public let maxOrder: Int
    public let historyCapacity: Int
    public private(set) var trailingTokens: MLXArray?
    public private(set) var offset = 0
    public private(set) var isInvalidated = false

    package static func isValidOffset(_ value: Int) -> Bool {
        (0 ... maxSupportedOffset).contains(value)
    }

    package static func isValidTrailingTokens(
        _ trailing: MLXArray?,
        offset: Int,
        maxOrder: Int,
        historyCapacity: Int,
        expectedBatch: Int? = nil
    ) -> Bool {
        guard isValidOffset(offset), (1 ... maxSupportedOrder).contains(maxOrder) else { return false }
        let minRequired = Swift.min(offset, Swift.max(0, maxOrder - 1))
        let maxAllowed = Swift.min(offset, Swift.max(minRequired, historyCapacity))
        guard let trailing else { return minRequired == 0 }
        guard trailing.ndim == 2,
              trailing.dim(0) > 0,
              validTokenDTypes.contains(trailing.dtype)
        else { return false }
        if let expectedBatch, trailing.dim(0) != expectedBatch { return false }
        let length = trailing.dim(1)
        return length >= minRequired && length <= maxAllowed
    }

    package static func validatedHistoryCapacity(
        maxOrder: Int,
        chunkFactor: Int,
        explicit: Int? = nil
    ) -> Int? {
        guard (1 ... maxSupportedOrder).contains(maxOrder), chunkFactor >= 1 else { return nil }
        let (sum, sumOverflow) = chunkFactor.addingReportingOverflow(maxOrder - 2)
        guard !sumOverflow else { return nil }
        let defaultCap = Swift.max(maxOrder - 1, sum)
        let resolved = explicit ?? defaultCap
        guard (maxOrder - 1 ... maxSupportedHistoryCapacity).contains(resolved) else { return nil }
        return resolved
    }

    public init(maxOrder: Int, historyCapacity: Int? = nil) {
        let clampedOrder = Swift.min(Swift.max(1, maxOrder), Self.maxSupportedOrder)
        self.maxOrder = clampedOrder
        let minCap = Swift.max(0, clampedOrder - 1)
        self.historyCapacity = Swift.min(Swift.max(minCap, historyCapacity ?? 0), Self.maxSupportedHistoryCapacity)
    }

    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { false }
    public func isTrimmable(after positions: Int) -> Bool { false }

    public func innerState() -> [MLXArray] {
        trailingTokens.map { [$0] } ?? []
    }

    public var state: [MLXArray] {
        get { innerState() }
        set { trailingTokens = newValue.first }
    }

    public var metaState: [String] {
        get { [String(offset)] }
        set {
            if let first = newValue.first, let stored = Int(first), Self.isValidOffset(stored) {
                offset = stored
            }
        }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    @discardableResult
    public func trim(_ n: Int) -> Int { 0 }

    public func makeMask(
        n: Int,
        windowSize: Int?,
        returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .none
    }

    public func copy() -> any KVCache {
        let cloned = PHOTONEngramStepCache(maxOrder: maxOrder, historyCapacity: historyCapacity)
        cloned.trailingTokens = trailingTokens.map { $0 + MLXArray(Int32(0)).asType($0.dtype) }
        cloned.offset = offset
        cloned.isInvalidated = isInvalidated
        return cloned
    }

    public func reset() {
        trailingTokens = nil
        offset = 0
        isInvalidated = false
    }

    public func appendTokens(_ tokens: MLXArray) -> (windowTokens: MLXArray, startPosition: Int) {
        let normalized = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        let startPosition = offset
        let queryLen = normalized.dim(1)
        guard queryLen > 0 else {
            return (normalized, startPosition)
        }
        let (nextOffset, overflow) = offset.addingReportingOverflow(queryLen)
        guard !overflow && nextOffset <= Self.maxSupportedOffset else {
            isInvalidated = true
            trailingTokens = nil
            offset = 0
            return (normalized, 0)
        }
        if let existing = trailingTokens, existing.ndim != 2 || existing.dim(0) != normalized.dim(0) {
            isInvalidated = true
            trailingTokens = nil
            offset = 0
            return (normalized, 0)
        }
        let contextLen = Swift.max(0, maxOrder - 1)
        let retainLen = Swift.max(contextLen, historyCapacity)
        let joined: MLXArray
        if retainLen > 0 {
            let fullJoined = trailingTokens.map { concatenated([$0, normalized], axis: 1) } ?? normalized
            if contextLen > 0 {
                let winStart = Swift.max(0, fullJoined.dim(1) - (queryLen + contextLen))
                joined = contiguous(fullJoined[0..., winStart...])
            } else {
                joined = normalized
            }
            let keepStart = Swift.max(0, fullJoined.dim(1) - retainLen)
            trailingTokens = contiguous(fullJoined[0..., keepStart...])
        } else {
            joined = normalized
            trailingTokens = nil
        }
        offset = nextOffset
        return (joined, startPosition)
    }

    package func canRewind(to targetOffset: Int) -> Bool {
        if isInvalidated && targetOffset > 0 { return false }
        if targetOffset <= 0 || targetOffset == offset { return true }
        guard targetOffset < offset else { return false }
        let dropCount = offset - targetOffset
        let required = Swift.min(targetOffset, Swift.max(0, maxOrder - 1))
        if required == 0 { return true }
        guard let trailing = trailingTokens else { return false }
        return (trailing.dim(1) - dropCount) >= required
    }

    @discardableResult
    package func rewind(to targetOffset: Int) -> Bool {
        if targetOffset <= 0 {
            reset()
            return true
        }
        if targetOffset == offset { return true }
        guard canRewind(to: targetOffset) else { return false }
        let dropCount = offset - targetOffset
        if let trailing = trailingTokens {
            let keep = trailing.dim(1) - dropCount
            guard keep >= 0 else { return false }
            trailingTokens = keep == 0 ? nil : contiguous(trailing[0..., ..<keep])
        } else if Swift.min(targetOffset, Swift.max(0, maxOrder - 1)) > 0 {
            return false
        }
        offset = targetOffset
        return true
    }
}

public final class PHOTONTokenEngramTable: Module {
    public static let engramSeed: UInt32 = 0x9E3779B9
    public static let engramPrime: UInt32 = 0x01000193

    public let spec: PHOTONEngramSpec
    @ParameterInfo(key: "embedding") public var embedding: MLXArray

    public init(_ spec: PHOTONEngramSpec) {
        self.spec = spec
        self._embedding.wrappedValue = MLXRandom.normal(
            [spec.tableCount, spec.tableSlots, spec.subDim],
            dtype: .float32
        ) * 0.02
        super.init()
        if spec.frozenAtOneX {
            freeze()
        }
    }

    public func hashIndices(tokens: MLXArray) -> MLXArray {
        let normalized = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        let u = normalized.asType(.uint32)
        let prime = MLXArray(Self.engramPrime)
        let slotMod = MLXArray(UInt32(Swift.max(1, spec.tableSlots)))
        let shift15 = MLXArray(UInt32(15))
        var columns: [MLXArray] = []
        columns.reserveCapacity(spec.tableCount)
        for (orderIdx, order) in spec.ngramOrders.enumerated() {
            for head in 0 ..< spec.hashHeadCount {
                let seed = Self.engramSeed &* UInt32(orderIdx * spec.hashHeadCount + head + 1)
                var acc = MLXArray.full(u.shape, values: MLXArray(seed), dtype: .uint32)
                for offset in 0 ..< order {
                    acc = (acc ^ Self.shiftRight(u, offset: offset)) * prime
                }
                acc = acc ^ (acc >> shift15)
                columns.append((acc % slotMod).asType(.int32))
            }
        }
        return stopGradient(stacked(columns, axis: -1))
    }

    public func callAsFunction(_ tokenIds: MLXArray, cache: PHOTONEngramStepCache? = nil) -> MLXArray {
        let normalized = tokenIds.ndim == 1 ? tokenIds.reshaped(1, -1) : tokenIds
        let batchSize = normalized.dim(0)
        let queryLen = normalized.dim(1)
        guard queryLen > 0 else {
            return MLXArray.zeros([batchSize, 0, spec.totalEmbeddingDim], dtype: embedding.dtype)
        }
        let (windowTokens, startPosition) = cache?.appendTokens(normalized) ?? (normalized, 0)
        let indices = hashIndices(tokens: windowTokens)
        let numTables = spec.tableCount
        let slots = spec.tableSlots
        let subDim = spec.subDim
        let offsets = MLXArray((0 ..< numTables).map { Int32($0 * slots) })
        let flatIndices = (indices + offsets).reshaped(-1)
        let fetchedAll = embedding.reshaped(numTables * slots, subDim)
            .take(flatIndices, axis: 0)
            .reshaped(indices.dim(0), indices.dim(1), numTables, subDim)
        let drop = fetchedAll.dim(1) - queryLen
        let fetched = drop > 0 ? fetchedAll[0..., drop..., 0..., 0...] : fetchedAll
        let pos = MLXArray(Int32(startPosition) ..< Int32(startPosition + queryLen))
            .reshaped(1, queryLen, 1, 1)
        let minPos = MLXArray(spec.ngramOrders.flatMap { order in
            Array(repeating: Int32(order - 1), count: spec.hashHeadCount)
        }).reshaped(1, 1, numTables, 1)
        let mask = stopGradient((pos .>= minPos).asType(fetched.dtype))
        let output = (fetched * mask).reshaped(batchSize, queryLen, spec.totalEmbeddingDim)
        return spec.frozenAtOneX ? stopGradient(output) : output
    }

    private static func shiftRight(_ x: MLXArray, offset: Int) -> MLXArray {
        guard offset > 0 else { return x }
        let seqLen = x.dim(1)
        var widths = Array(repeating: IntOrPair(0), count: x.ndim)
        widths[1] = IntOrPair((offset, 0))
        return padded(x, widths: widths)[0..., ..<seqLen]
    }
}

public final class PHOTONQwen4BridgeAdapter: Module {
    public struct ForwardOutput {
        public let encoderStates: MLXArray?
        public let decoderStates: MLXArray?
        public let trunkStates: MLXArray
        public let oneXEngramFeatures: MLXArray
    }

    public let engramSpec: PHOTONEngramSpec
    public let bridgeSpec: PHOTONQwen4MoEBridgeSpec
    public let photonEncoderDim: Int
    public let photonHiddenDim: Int

    @ModuleInfo(key: "engram_table") public var engramTable: PHOTONTokenEngramTable
    @ModuleInfo(key: "encoder_engram_norm") public var encoderEngramNorm: RMSNorm?
    @ModuleInfo(key: "encoder_engram_proj") public var encoderEngramProj: Linear?
    @ParameterInfo(key: "encoder_engram_gate") public var encoderEngramGate: MLXArray?
    @ModuleInfo(key: "decoder_engram_norm") public var decoderEngramNorm: RMSNorm?
    @ModuleInfo(key: "decoder_engram_proj") public var decoderEngramProj: Linear?
    @ParameterInfo(key: "decoder_engram_gate") public var decoderEngramGate: MLXArray?
    @ModuleInfo(key: "hc_trunk_norm") public var hcTrunkNorm: RMSNorm
    @ModuleInfo(key: "hc_trunk_proj") public var hcTrunkProj: Linear
    @ModuleInfo(key: "trunk_moe") package var trunkMoE: PHOTONSparseMoEBlock?

    public init(
        engramSpec: PHOTONEngramSpec,
        bridgeSpec: PHOTONQwen4MoEBridgeSpec = PHOTONQwen4MoEBridgeSpec(),
        photonEncoderDim: Int,
        photonHiddenDim: Int,
        rmsNormEps: Float = 1e-6,
        trunkMoESpec: PHOTONSparseMoELevelSpec? = nil
    ) {
        self.engramSpec = engramSpec
        self.bridgeSpec = bridgeSpec
        self.photonEncoderDim = photonEncoderDim
        self.photonHiddenDim = photonHiddenDim
        self._engramTable.wrappedValue = PHOTONTokenEngramTable(engramSpec)

        if engramSpec.attachToEncoder {
            self._encoderEngramNorm.wrappedValue = RMSNorm(dimensions: engramSpec.totalEmbeddingDim, eps: rmsNormEps)
            self._encoderEngramProj.wrappedValue = Linear(engramSpec.totalEmbeddingDim, photonEncoderDim, bias: false)
            self._encoderEngramGate.wrappedValue = MLXArray.full(
                [1, 1, photonEncoderDim],
                values: MLXArray(Float(0.1)),
                dtype: .float32
            )
        } else {
            self._encoderEngramNorm.wrappedValue = nil
            self._encoderEngramProj.wrappedValue = nil
            self._encoderEngramGate.wrappedValue = nil
        }

        if engramSpec.attachToLocalDecoder {
            self._decoderEngramNorm.wrappedValue = RMSNorm(dimensions: engramSpec.totalEmbeddingDim, eps: rmsNormEps)
            self._decoderEngramProj.wrappedValue = Linear(engramSpec.totalEmbeddingDim, photonHiddenDim, bias: false)
            self._decoderEngramGate.wrappedValue = MLXArray.full(
                [1, 1, photonHiddenDim],
                values: MLXArray(Float(0.1)),
                dtype: .float32
            )
        } else {
            self._decoderEngramNorm.wrappedValue = nil
            self._decoderEngramProj.wrappedValue = nil
            self._decoderEngramGate.wrappedValue = nil
        }

        let hcFlatDim = bridgeSpec.hcFlattenedDim
        self._hcTrunkNorm.wrappedValue = RMSNorm(dimensions: hcFlatDim, eps: rmsNormEps)
        self._hcTrunkProj.wrappedValue = Linear(hcFlatDim, photonHiddenDim, bias: false)
        self._trunkMoE.wrappedValue = trunkMoESpec.map {
            PHOTONSparseMoEBlock(hiddenDim: photonHiddenDim, spec: $0)
        }
        super.init()
        if bridgeSpec.freezeRoutedExperts {
            trunkMoE?.switchMLP.freeze()
        }
    }

    public var trainableParameterKeys: [String] {
        trainableParameterKeys(in: self)
    }

    public func trainableParameterKeys(in module: Module) -> [String] {
        module.trainableParameters()
            .flattened()
            .map(\.0)
            .filter {
                !PHOTONQwen4MoEBridgeSpec.isFrozenParameterKey(
                    $0,
                    freezeRoutedExperts: bridgeSpec.freezeRoutedExperts,
                    freezeEngram: engramSpec.frozenAtOneX
                )
            }
            .sorted()
    }

    public func lookupOneXEngram(_ tokenIds: MLXArray, cache: PHOTONEngramStepCache? = nil) -> MLXArray {
        engramTable(tokenIds, cache: cache)
    }

    public func projectEncoderEngram(
        _ engramFeatures: MLXArray,
        encoderHidden: MLXArray? = nil
    ) -> MLXArray? {
        guard let norm = encoderEngramNorm,
              let proj = encoderEngramProj,
              let gate = encoderEngramGate else {
            return encoderHidden
        }
        let mapped = proj(norm(engramFeatures))
        let gated = mapped * gate.asType(mapped.dtype)
        guard let encoderHidden else { return gated }
        return encoderHidden + gated.asType(encoderHidden.dtype)
    }

    public func projectLocalDecoderEngram(
        _ engramFeatures: MLXArray,
        decoderHidden: MLXArray? = nil
    ) -> MLXArray? {
        guard let norm = decoderEngramNorm,
              let proj = decoderEngramProj,
              let gate = decoderEngramGate else {
            return decoderHidden
        }
        let mapped = proj(norm(engramFeatures))
        let gated = mapped * gate.asType(mapped.dtype)
        guard let decoderHidden else { return gated }
        return decoderHidden + gated.asType(decoderHidden.dtype)
    }

    public func projectTrunkStates(_ qwen4States: MLXArray) -> MLXArray {
        let flat: MLXArray
        if qwen4States.ndim == 4 {
            precondition(
                qwen4States.dim(2) == bridgeSpec.hcStreamCount && qwen4States.dim(3) == bridgeSpec.sourceHiddenDim,
                "Expected Qwen4 4D HC state [B, T, \(bridgeSpec.hcStreamCount), \(bridgeSpec.sourceHiddenDim)]"
            )
            flat = qwen4States.reshaped(
                qwen4States.dim(0),
                qwen4States.dim(1),
                qwen4States.dim(2) * qwen4States.dim(3)
            )
        } else {
            flat = qwen4States
        }
        precondition(
            flat.dim(-1) == bridgeSpec.hcFlattenedDim,
            "Expected Qwen4 HC flattened dim \(bridgeSpec.hcFlattenedDim), got \(flat.dim(-1))"
        )
        let projected = hcTrunkProj(hcTrunkNorm(flat))
        if let trunkMoE {
            return projected + trunkMoE(projected)
        }
        return projected
    }

    public func callAsFunction(
        tokenIds: MLXArray,
        qwen4TrunkStates: MLXArray,
        cache: PHOTONEngramStepCache? = nil
    ) -> ForwardOutput {
        let features = lookupOneXEngram(tokenIds, cache: cache)
        return ForwardOutput(
            encoderStates: projectEncoderEngram(features),
            decoderStates: projectLocalDecoderEngram(features),
            trunkStates: projectTrunkStates(qwen4TrunkStates),
            oneXEngramFeatures: features
        )
    }
}
