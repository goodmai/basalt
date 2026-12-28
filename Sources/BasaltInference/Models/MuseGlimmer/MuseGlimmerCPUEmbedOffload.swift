import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization

public struct MuseGlimmerCPUEmbedTelemetrySnapshot: Sendable, Codable, Equatable {
    public let cpuDenseGatherHits: Int
    public let cpuAffineGatherHits: Int
    public let gpuFallbackHits: Int

    public var totalCPUHits: Int {
        Int(clamping: Int128(max(0, cpuDenseGatherHits)) + Int128(max(0, cpuAffineGatherHits)))
    }

    public var totalLookups: Int {
        Int(
            clamping: Int128(max(0, cpuDenseGatherHits))
                + Int128(max(0, cpuAffineGatherHits))
                + Int128(max(0, gpuFallbackHits))
        )
    }

    public init(
        cpuDenseGatherHits: Int = 0,
        cpuAffineGatherHits: Int = 0,
        gpuFallbackHits: Int = 0
    ) {
        self.cpuDenseGatherHits = max(0, cpuDenseGatherHits)
        self.cpuAffineGatherHits = max(0, cpuAffineGatherHits)
        self.gpuFallbackHits = max(0, gpuFallbackHits)
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let dense = try container.decode(Int.self, forKey: .cpuDenseGatherHits)
        let affine = try container.decode(Int.self, forKey: .cpuAffineGatherHits)
        let fallback = try container.decode(Int.self, forKey: .gpuFallbackHits)
        guard dense >= 0, affine >= 0, fallback >= 0 else {
            throw DecodingError.dataCorrupted(
                DecodingError.Context(
                    codingPath: container.codingPath,
                    debugDescription: "MuseGlimmerCPUEmbedTelemetrySnapshot counters must be non-negative"
                )
            )
        }
        self.cpuDenseGatherHits = dense
        self.cpuAffineGatherHits = affine
        self.gpuFallbackHits = fallback
    }

    enum CodingKeys: String, CodingKey {
        case cpuDenseGatherHits = "cpu_dense_gather_hits"
        case cpuAffineGatherHits = "cpu_affine_gather_hits"
        case gpuFallbackHits = "gpu_fallback_hits"
    }
}

public enum MuseGlimmerCPUEmbedOffload {
    public static let kernelStatusName = "muse_glimmer_cpu_embed_offload"
    public static let kernelCategory = "muse_glimmer_embed"
    public static let supportedDenseDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    public static let supportedAffineBits: Set<Int> = [2, 3, 4, 6, 8]
    public static let supportedAffineGroupSizes: Set<Int> = [32, 64, 128]

    public static var cpuStream: StreamOrDevice {
        .stream(Stream.cpu)
    }

    private final class AtomicTelemetryBox: Sendable {
        let cpuDenseGatherHits = Synchronization::Atomic<Int>(0)
        let cpuAffineGatherHits = Synchronization::Atomic<Int>(0)
        let gpuFallbackHits = Synchronization::Atomic<Int>(0)
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }

        func recordDenseHit() {
            _ = cpuDenseGatherHits.wrappingAdd(1, ordering: .relaxed)
            registry.recordKernelHit(
                MuseGlimmerCPUEmbedOffload.kernelStatusName,
                category: MuseGlimmerCPUEmbedOffload.kernelCategory,
                uses64BitOffsets: true
            )
        }

        func recordAffineHit() {
            _ = cpuAffineGatherHits.wrappingAdd(1, ordering: .relaxed)
            registry.recordKernelHit(
                MuseGlimmerCPUEmbedOffload.kernelStatusName,
                category: MuseGlimmerCPUEmbedOffload.kernelCategory,
                uses64BitOffsets: true
            )
        }

        func recordGPUFallback(unexpectedReason: String?) {
            _ = gpuFallbackHits.wrappingAdd(1, ordering: .relaxed)
            if let unexpectedReason {
                registry.recordKernelFallback(
                    MuseGlimmerCPUEmbedOffload.kernelStatusName,
                    category: MuseGlimmerCPUEmbedOffload.kernelCategory,
                    reason: unexpectedReason
                )
            }
        }

        func snapshot() -> MuseGlimmerCPUEmbedTelemetrySnapshot {
            MuseGlimmerCPUEmbedTelemetrySnapshot(
                cpuDenseGatherHits: cpuDenseGatherHits.load(ordering: .relaxed),
                cpuAffineGatherHits: cpuAffineGatherHits.load(ordering: .relaxed),
                gpuFallbackHits: gpuFallbackHits.load(ordering: .relaxed)
            )
        }

        func reset() {
            cpuDenseGatherHits.store(0, ordering: .relaxed)
            cpuAffineGatherHits.store(0, ordering: .relaxed)
            gpuFallbackHits.store(0, ordering: .relaxed)
        }
    }

    private static let globalTelemetry = AtomicTelemetryBox(registry: .shared)
    @TaskLocal private static var scopedTelemetry: AtomicTelemetryBox?

    public static func telemetrySnapshot() -> MuseGlimmerCPUEmbedTelemetrySnapshot {
        (scopedTelemetry ?? globalTelemetry).snapshot()
    }

    public static func resetTelemetry() {
        (scopedTelemetry ?? globalTelemetry).reset()
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> R
    ) rethrows -> (result: R, telemetry: MuseGlimmerCPUEmbedTelemetrySnapshot) {
        let local = AtomicTelemetryBox(registry: registry)
        let result = try $scopedTelemetry.withValue(local) { try body() }
        return (result, local.snapshot())
    }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> R
    ) async rethrows -> (result: R, telemetry: MuseGlimmerCPUEmbedTelemetrySnapshot) {
        let local = AtomicTelemetryBox(registry: registry)
        let result = try await $scopedTelemetry.withValue(local) { try await body() }
        return (result, local.snapshot())
    }

    fileprivate static func recordDenseHit() {
        (scopedTelemetry ?? globalTelemetry).recordDenseHit()
    }

    fileprivate static func recordAffineHit() {
        (scopedTelemetry ?? globalTelemetry).recordAffineHit()
    }

    fileprivate static func recordGPUFallback(unexpectedReason: String?) {
        (scopedTelemetry ?? globalTelemetry).recordGPUFallback(unexpectedReason: unexpectedReason)
    }
}

extension MuseGlimmerCPUEmbedOffload {
    public static func tableSpec(
        for embedding: Embedding,
        tieWordEmbeddings: Bool
    ) -> CPUEmbeddingTableSpec? {
        if type(of: embedding) == Embedding.self {
            return denseTableSpec(embedding, tieWordEmbeddings: tieWordEmbeddings)
        }
        if let qEmb = embedding as? QuantizedEmbedding, type(of: qEmb) == QuantizedEmbedding.self {
            return quantizedTableSpec(qEmb, tieWordEmbeddings: tieWordEmbeddings)
        }
        return nil
    }

    public static func evaluatePolicy(
        for embedding: Embedding,
        tieWordEmbeddings: Bool,
        memory: CPUEmbeddingMemorySnapshot,
        thresholds: CPUEmbeddingOffloadThresholds = .standard
    ) -> CPUEmbeddingOffloadDecision {
        guard let spec = tableSpec(for: embedding, tieWordEmbeddings: tieWordEmbeddings) else {
            return .keepOnGPU(reason: .invalidTableGeometry)
        }
        return CPUEmbeddingOffloadPolicy.evaluate(
            table: spec,
            memory: memory,
            thresholds: thresholds
        )
    }

    public static func evaluatePolicy(
        for model: MuseGlimmerTextModel,
        memory: CPUEmbeddingMemorySnapshot,
        thresholds: CPUEmbeddingOffloadThresholds = .standard
    ) -> CPUEmbeddingOffloadDecision {
        return evaluatePolicy(
            for: model.model.embedTokens,
            tieWordEmbeddings: model.configuration.tieWordEmbeddings,
            memory: memory,
            thresholds: thresholds
        )
    }

    public static func canGatherOnCPU(_ embedding: Embedding) -> Bool {
        if type(of: embedding) == Embedding.self {
            return canGatherDense(embedding)
        }
        guard let qEmb = embedding as? QuantizedEmbedding else { return false }
        return canGatherQuantized(qEmb)
    }

    private static func denseTableSpec(
        _ embedding: Embedding,
        tieWordEmbeddings: Bool
    ) -> CPUEmbeddingTableSpec? {
        guard embedding.weight.ndim == 2 else { return nil }
        let format: CPUEmbeddingFormat
        switch embedding.weight.dtype {
        case .bfloat16: format = .bf16
        case .float16: format = .f16
        default: return nil
        }
        let (vocab, hidden) = embedding.shape
        return CPUEmbeddingTableSpec(
            vocabSize: vocab,
            hiddenSize: hidden,
            format: format,
            tieWordEmbeddings: tieWordEmbeddings
        )
    }

    private static func quantizedTableSpec(
        _ qEmb: QuantizedEmbedding,
        tieWordEmbeddings: Bool
    ) -> CPUEmbeddingTableSpec? {
        guard qEmb.groupSize == 64, canGatherQuantized(qEmb) else { return nil }
        let format: CPUEmbeddingFormat
        switch qEmb.bits {
        case 4: format = .affine4g64
        case 3: format = .affine3g64
        default: return nil
        }
        let (vocab, hidden) = qEmb.shape
        return CPUEmbeddingTableSpec(
            vocabSize: vocab,
            hiddenSize: hidden,
            format: format,
            tieWordEmbeddings: tieWordEmbeddings
        )
    }

    private static func canGatherDense(_ embedding: Embedding) -> Bool {
        guard embedding.weight.ndim == 2,
              supportedDenseDTypes.contains(embedding.weight.dtype)
        else { return false }
        let (vocab, hidden) = embedding.shape
        return vocab > 0 && hidden > 0
    }

    private static func canGatherQuantized(_ qEmb: QuantizedEmbedding) -> Bool {
        guard type(of: qEmb) == QuantizedEmbedding.self,
              qEmb.mode == .affine,
              qEmb.globalScale == nil,
              let biases = qEmb.biases
        else { return false }
        return affineWidth(
            weight: qEmb.weight, scales: qEmb.scales, biases: biases, groupSize: qEmb.groupSize, bits: qEmb.bits
        ) != nil
    }

    private static func affineWidth(
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        groupSize: Int,
        bits: Int
    ) -> Int? {
        guard supportedAffineBits.contains(bits),
              supportedAffineGroupSizes.contains(groupSize),
              weight.ndim == 2, weight.dtype == .uint32, weight.dim(0) > 0,
              scales.ndim == 2, scales.dim(0) == weight.dim(0),
              supportedDenseDTypes.contains(scales.dtype),
              biases.dtype == scales.dtype, biases.shape == scales.shape
        else { return nil }
        let packedBits = weight.dim(1) * 32
        let width = packedBits / bits
        guard packedBits.isMultiple(of: bits), Int32(exactly: width) != nil,
              width >= groupSize, width.isMultiple(of: groupSize),
              scales.dim(1) == width / groupSize
        else { return nil }
        return width
    }
}

extension MuseGlimmerCPUEmbedOffload {
    public static func gatherDenseOnCPU(tokenIds: MLXArray, weight: MLXArray) -> MLXArray {
        let stream = cpuStream
        let hidden = weight.ndim == 2 ? weight.dim(-1) : 0
        recordDenseHit()
        if tokenIds.size == 0 || hidden == 0 {
            return MLXArray.zeros(tokenIds.shape + [hidden], dtype: weight.dtype, stream: stream)
        }
        let flat = tokenIds.reshaped([-1], stream: stream)
        let rows = MLX.take(weight, flat, axis: 0, stream: stream)
        return rows.reshaped(tokenIds.shape + [hidden], stream: stream)
    }

    public static func gatherAffineOnCPU(
        tokenIds: MLXArray,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        groupSize: Int,
        bits: Int
    ) -> MLXArray {
        let stream = cpuStream
        guard tokenIds.dtype.isInteger,
              let hidden = affineWidth(
                  weight: weight, scales: scales, biases: biases, groupSize: groupSize, bits: bits
              )
        else {
            recordGPUFallback(unexpectedReason: "invalid_affine_embedding")
            return MLXArray.zeros(tokenIds.shape + [0], dtype: scales.dtype, stream: stream)
        }
        recordAffineHit()
        if tokenIds.size == 0 {
            return MLXArray.zeros(tokenIds.shape + [hidden], dtype: scales.dtype, stream: stream)
        }
        let flat = tokenIds.reshaped([-1], stream: stream)
        let packedRows = MLX.take(weight, flat, axis: 0, stream: stream)
        let scaleRows = MLX.take(scales, flat, axis: 0, stream: stream)
        let biasRows = MLX.take(biases, flat, axis: 0, stream: stream)
        let dequant = MLX.dequantized(
            packedRows,
            scales: scaleRows,
            biases: biasRows,
            groupSize: groupSize,
            bits: bits,
            mode: .affine,
            stream: stream
        )
        return dequant.reshaped(tokenIds.shape + [hidden], stream: stream)
    }

    public static func gather(
        _ tokenIds: MLXArray,
        from embedding: Embedding,
        decision: CPUEmbeddingOffloadDecision? = nil
    ) -> MLXArray {
        if let decision, !decision.shouldOffload {
            recordGPUFallback(unexpectedReason: nil)
            return embedding(tokenIds)
        }
        if type(of: embedding) == Embedding.self && canGatherOnCPU(embedding) {
            return gatherDenseOnCPU(tokenIds: tokenIds, weight: embedding.weight)
        }
        if let qEmb = embedding as? QuantizedEmbedding,
           canGatherOnCPU(qEmb),
           let biases = qEmb.biases {
            return gatherAffineOnCPU(
                tokenIds: tokenIds,
                weight: qEmb.weight,
                scales: qEmb.scales,
                biases: biases,
                groupSize: qEmb.groupSize,
                bits: qEmb.bits
            )
        }
        recordGPUFallback(unexpectedReason: "ineligible_embedding")
        return embedding(tokenIds)
    }

    public static func forward(
        _ tokenIds: MLXArray,
        model: MuseGlimmerTextModel,
        cache: [KVCache]? = nil,
        decision: CPUEmbeddingOffloadDecision
    ) -> MLXArray {
        guard decision.shouldOffload else {
            recordGPUFallback(unexpectedReason: nil)
            return model(tokenIds, cache: cache)
        }
        let was1D = tokenIds.ndim == 1
        let ids = was1D ? tokenIds[.newAxis] : tokenIds
        let embedded = gather(ids, from: model.model.embedTokens, decision: decision)
        let normed = model.model.embedNorm(embedded)
        let logits = model.forward(inputs: nil, cache: cache, inputEmbedding: normed)
        return was1D ? logits.squeezed(axis: 0) : logits
    }
}

extension MuseGlimmerCPUEmbedOffload {
    public static func shouldOffload(
        for embedding: Embedding,
        tieWordEmbeddings: Bool,
        memory: CPUEmbeddingMemorySnapshot,
        thresholds: CPUEmbeddingOffloadThresholds = .standard
    ) -> Bool {
        guard canGatherOnCPU(embedding) else { return false }
        return evaluatePolicy(
            for: embedding,
            tieWordEmbeddings: tieWordEmbeddings,
            memory: memory,
            thresholds: thresholds
        ).shouldOffload
    }

    public static func shouldOffload(
        for model: MuseGlimmerTextModel,
        memory: CPUEmbeddingMemorySnapshot,
        thresholds: CPUEmbeddingOffloadThresholds = .standard
    ) -> Bool {
        shouldOffload(
            for: model.model.embedTokens,
            tieWordEmbeddings: model.configuration.tieWordEmbeddings,
            memory: memory,
            thresholds: thresholds
        )
    }

    public static func liveMemorySnapshot(
        for model: MuseGlimmerTextModel,
        drafterBytes: Int64 = 0,
        kvAndScratchBytes: Int64 = 0,
        workingSetBytes: Int64? = nil
    ) -> CPUEmbeddingMemorySnapshot {
        let workingSet = workingSetBytes ?? Int64(PromptCacheBudget.gpuWorkingSet().rawValue)
        let resident = model.parameters().flattened().reduce(Int64(0)) { acc, item in
            let (next, overflow) = acc.addingReportingOverflow(Int64(item.1.nbytes))
            return overflow ? Int64.max : next
        }
        return CPUEmbeddingMemorySnapshot(
            recommendedWorkingSetBytes: workingSet,
            residentModelBytes: resident,
            drafterBytes: max(0, drafterBytes),
            kvAndScratchBytes: max(0, kvAndScratchBytes)
        )
    }
}

extension MuseGlimmerTextModel {
    public var cpuEmbedOffloadDecision: CPUEmbeddingOffloadDecision? { model.cpuEmbedOffloadDecision }
    public var isCPUEmbedOffloadEnabled: Bool { model.usesCPUEmbedOffload }

    @discardableResult
    public func configureCPUEmbedOffload(
        memory: CPUEmbeddingMemorySnapshot? = nil,
        thresholds: CPUEmbeddingOffloadThresholds = .standard
    ) -> CPUEmbeddingOffloadDecision {
        let snapshot = memory ?? MuseGlimmerCPUEmbedOffload.liveMemorySnapshot(for: self)
        let decision = MuseGlimmerCPUEmbedOffload.evaluatePolicy(for: self, memory: snapshot, thresholds: thresholds)
        let active = MuseGlimmerCPUEmbedOffload.shouldOffload(for: self, memory: snapshot, thresholds: thresholds)
        if active {
            model.setCPUEmbedOffloadDecision(decision)
        } else {
            let reason: CPUEmbeddingOffloadRefusalReason
            if case .keepOnGPU(let refusal) = decision {
                reason = refusal
            } else {
                reason = .invalidTableGeometry
            }
            model.setCPUEmbedOffloadDecision(.keepOnGPU(reason: reason))
        }
        invalidateCompiledTraces()
        return model.cpuEmbedOffloadDecision ?? decision
    }

    public func setCPUEmbedOffload(_ decision: CPUEmbeddingOffloadDecision?) {
        model.setCPUEmbedOffloadDecision(decision)
        invalidateCompiledTraces()
    }
}
