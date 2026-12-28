import BasaltCore
import Foundation
import MLX
import Synchronization

public enum NeutrinoFV51MetalKernelKind: String, CaseIterable, Sendable, Equatable {
    case vqMoEGemv = "neutrino_fv51_vq_moe_gemv"
    case attnNFGemv = "neutrino_fv51_attn_nf_gemv"
    case tieredEmbed = "neutrino_fv51_tiered_embed"
    case tieredLMHead = "neutrino_fv51_tiered_lm_head"
}

public struct NeutrinoFV51KernelCounterSnapshot: Sendable, Equatable {
    public let hits: UInt64, fallbacks: UInt64
    public var total: UInt64 { hits &+ fallbacks }
    public var hitRate: Double { total > 0 ? Double(hits) / Double(total) : 0.0 }
    public init(hits: UInt64 = 0, fallbacks: UInt64 = 0) { (self.hits, self.fallbacks) = (hits, fallbacks) }
}

public struct NeutrinoFV51MetalTelemetrySnapshot: Sendable, Equatable {
    public let vqMoEGemv: NeutrinoFV51KernelCounterSnapshot, attnNFGemv: NeutrinoFV51KernelCounterSnapshot
    public let tieredEmbed: NeutrinoFV51KernelCounterSnapshot, tieredLMHead: NeutrinoFV51KernelCounterSnapshot
    public var totalHits: UInt64 { vqMoEGemv.hits &+ attnNFGemv.hits &+ tieredEmbed.hits &+ tieredLMHead.hits }
    public var totalFallbacks: UInt64 { vqMoEGemv.fallbacks &+ attnNFGemv.fallbacks &+ tieredEmbed.fallbacks &+ tieredLMHead.fallbacks }

    public func counter(for kind: NeutrinoFV51MetalKernelKind) -> NeutrinoFV51KernelCounterSnapshot {
        switch kind {
        case .vqMoEGemv: vqMoEGemv
        case .attnNFGemv: attnNFGemv
        case .tieredEmbed: tieredEmbed
        case .tieredLMHead: tieredLMHead
        }
    }
}

public enum NeutrinoFV51CodebookKind: UInt32, Sendable, Equatable { case lutI8 = 0, cb128k = 1 }
public struct NeutrinoFV51MoEGeometry: Sendable, Equatable {
    public let outFeatures: Int, inFeatures: Int
    public init(outFeatures: Int, inFeatures: Int) { (self.outFeatures, self.inFeatures) = (outFeatures, inFeatures) }
}
public struct NeutrinoFV51VQMoELayer {
    public let payload: MLXArray, meta: MLXArray, codebook: MLXArray
    public let codebookKind: NeutrinoFV51CodebookKind, scales: MLXArray, geometry: NeutrinoFV51MoEGeometry
    public init(payload: MLXArray, meta: MLXArray, codebook: MLXArray, codebookKind: NeutrinoFV51CodebookKind, scales: MLXArray, geometry: NeutrinoFV51MoEGeometry) {
        (self.payload, self.meta, self.codebook, self.codebookKind, self.scales, self.geometry) = (payload, meta, codebook, codebookKind, scales, geometry)
    }
}
public struct NeutrinoFV51AttnNFLayer {
    public let packed: MLXArray, scales: MLXArray, centroids: MLXArray, spec: NeutrinoFV51LinearSpec, bias: MLXArray?, eora: NeutrinoFV51EoRAAdapter?
    public init(packed: MLXArray, scales: MLXArray, centroids: MLXArray, spec: NeutrinoFV51LinearSpec, bias: MLXArray? = nil, eora: NeutrinoFV51EoRAAdapter? = nil) {
        (self.packed, self.scales, self.centroids, self.spec, self.bias, self.eora) = (packed, scales, centroids, spec, bias, eora)
    }
}
public struct NeutrinoFV51TierNFWeights {
    public let packed: MLXArray, scales: MLXArray, centroids: MLXArray?, bits: Int, groupSize: Int
    public init(packed: MLXArray, scales: MLXArray, centroids: MLXArray? = nil, bits: Int, groupSize: Int) {
        (self.packed, self.scales, self.centroids, self.bits, self.groupSize) = (packed, scales, centroids, bits, groupSize)
    }
}
public struct NeutrinoFV51TierTrellisWeights {
    public let packed: MLXArray, scales: MLXArray, lutI8: MLXArray, stepBits: Int
    public init(packed: MLXArray, scales: MLXArray, lutI8: MLXArray, stepBits: Int) {
        (self.packed, self.scales, self.lutI8, self.stepBits) = (packed, scales, lutI8, stepBits)
    }
}
public struct NeutrinoFV51TierPayloads {
    public let t0: MLXArray?, t1: NeutrinoFV51TierNFWeights?, t2: NeutrinoFV51TierNFWeights?, t3: NeutrinoFV51TierTrellisWeights?
    public init(t0: MLXArray? = nil, t1: NeutrinoFV51TierNFWeights? = nil, t2: NeutrinoFV51TierNFWeights? = nil, t3: NeutrinoFV51TierTrellisWeights? = nil) {
        (self.t0, self.t1, self.t2, self.t3) = (t0, t1, t2, t3)
    }
}
public struct NeutrinoFV51TieredVocabLayer {
    public let counts: NeutrinoFV51TierCounts, hiddenSize: Int, invPerm: MLXArray, tiers: NeutrinoFV51TierPayloads
    public init(counts: NeutrinoFV51TierCounts, hiddenSize: Int, invPerm: MLXArray, tiers: NeutrinoFV51TierPayloads) {
        (self.counts, self.hiddenSize, self.invPerm, self.tiers) = (counts, hiddenSize, invPerm, tiers)
    }
}

private final class NeutrinoFV51AtomicTelemetry: Sendable {
    let vqH = Synchronization::Atomic<UInt64>(0), vqF = Synchronization::Atomic<UInt64>(0)
    let attnH = Synchronization::Atomic<UInt64>(0), attnF = Synchronization::Atomic<UInt64>(0)
    let embH = Synchronization::Atomic<UInt64>(0), embF = Synchronization::Atomic<UInt64>(0)
    let headH = Synchronization::Atomic<UInt64>(0), headF = Synchronization::Atomic<UInt64>(0)
    let registry: NativeKernelStatusRegistry
    init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) { self.registry = registry }

    func record(_ kind: NeutrinoFV51MetalKernelKind, fallbackReason: String? = nil) {
        let isHit = fallbackReason == nil
        switch kind {
        case .vqMoEGemv: _ = (isHit ? vqH.wrappingAdd(1, ordering: .relaxed) : vqF.wrappingAdd(1, ordering: .relaxed))
        case .attnNFGemv: _ = (isHit ? attnH.wrappingAdd(1, ordering: .relaxed) : attnF.wrappingAdd(1, ordering: .relaxed))
        case .tieredEmbed: _ = (isHit ? embH.wrappingAdd(1, ordering: .relaxed) : embF.wrappingAdd(1, ordering: .relaxed))
        case .tieredLMHead: _ = (isHit ? headH.wrappingAdd(1, ordering: .relaxed) : headF.wrappingAdd(1, ordering: .relaxed))
        }
        if let reason = fallbackReason {
            registry.recordKernelFallback(kind.rawValue, category: NeutrinoFV51MetalKernels.kernelStatusCategory, reason: reason)
        } else {
            registry.recordKernelHit(kind.rawValue, category: NeutrinoFV51MetalKernels.kernelStatusCategory, uses64BitOffsets: true)
        }
    }

    func snapshot() -> NeutrinoFV51MetalTelemetrySnapshot {
        NeutrinoFV51MetalTelemetrySnapshot(
            vqMoEGemv: .init(hits: vqH.load(ordering: .relaxed), fallbacks: vqF.load(ordering: .relaxed)),
            attnNFGemv: .init(hits: attnH.load(ordering: .relaxed), fallbacks: attnF.load(ordering: .relaxed)),
            tieredEmbed: .init(hits: embH.load(ordering: .relaxed), fallbacks: embF.load(ordering: .relaxed)),
            tieredLMHead: .init(hits: headH.load(ordering: .relaxed), fallbacks: headF.load(ordering: .relaxed))
        )
    }

    func reset() {
        vqH.store(0, ordering: .relaxed); vqF.store(0, ordering: .relaxed)
        attnH.store(0, ordering: .relaxed); attnF.store(0, ordering: .relaxed)
        embH.store(0, ordering: .relaxed); embF.store(0, ordering: .relaxed)
        headH.store(0, ordering: .relaxed); headF.store(0, ordering: .relaxed)
    }
}

public enum NeutrinoFV51MetalKernels {
    public static let kernelStatusCategory = "neutrino_fv51"
    public static let maxFusedEoRARank = 64
    public static let supportedFloatDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let globalTelemetry = NeutrinoFV51AtomicTelemetry(registry: .shared)
    @TaskLocal private static var scopedTelemetry: NeutrinoFV51AtomicTelemetry?

    public static func telemetrySnapshot() -> NeutrinoFV51MetalTelemetrySnapshot { (scopedTelemetry ?? globalTelemetry).snapshot() }
    public static func resetTelemetry() { (scopedTelemetry ?? globalTelemetry).reset() }

    public static func withTelemetryScope<R>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(), _ body: () throws -> R
    ) rethrows -> (result: R, telemetry: NeutrinoFV51MetalTelemetrySnapshot) {
        let local = NeutrinoFV51AtomicTelemetry(registry: registry)
        let result = try $scopedTelemetry.withValue(local) { try body() }
        return (result, local.snapshot())
    }

    static func recordHit(_ kind: NeutrinoFV51MetalKernelKind) { (scopedTelemetry ?? globalTelemetry).record(kind) }
    static func recordFallback(_ kind: NeutrinoFV51MetalKernelKind, reason: String) { (scopedTelemetry ?? globalTelemetry).record(kind, fallbackReason: reason) }
    static func splitU64(_ value: UInt64) -> (UInt32, UInt32) { (UInt32(truncatingIfNeeded: value), UInt32(truncatingIfNeeded: value >> 32)) }
    static func isRealFloat(_ dtype: DType) -> Bool { supportedFloatDTypes.contains(dtype) }
    static func isIndexDType(_ dtype: DType) -> Bool { dtype == .int32 || dtype == .uint32 }
    static func evalI8(_ arr: MLXArray) -> [Int8] { let c = contiguous(arr); eval(c); return c.asArray(Int8.self) }
    static func evalU8(_ arr: MLXArray) -> [UInt8] { let c = contiguous(arr); eval(c); return c.asArray(UInt8.self) }
    static func evalU32(_ arr: MLXArray) -> [UInt32] { let c = contiguous(arr); eval(c); return c.asArray(UInt32.self) }
    static func evalI64(_ arr: MLXArray) -> [Int64] { let c = contiguous(arr.asType(.int64)); eval(c); return c.asArray(Int64.self) }
    static func evalF32(_ arr: MLXArray) -> [Float] { let c = contiguous(arr.asType(.float32)); eval(c); return c.asArray(Float.self) }

    static func checkedMul(_ a: Int, _ b: Int, label: String) throws(NeutrinoFV51Error) -> Int {
        guard a >= 0, b >= 0 else { throw .invalidDimensions(name: label, shape: [a, b]) }
        let (prod, overflow) = a.multipliedReportingOverflow(by: b)
        guard !overflow else { throw .invalidDimensions(name: label, shape: [a, b]) }
        return prod
    }

    static func checkedGridGroups(_ count: Int, perGroup: Int, label: String) throws(NeutrinoFV51Error) -> Int {
        let groups = (count + perGroup - 1) / perGroup
        guard count > 0, groups <= Int(Int32.max) / 128 else { throw .invalidDimensions(name: label, shape: [count]) }
        return groups
    }
}

private struct ValidatedVQMoE { let tokens: Int, topK: Int, numExperts: Int, cbEntries: Int, xPerSlot: Bool }
private struct VQExpertSlice { let x: [Float], payload: [UInt8], scales: [Float], bpr: Int, stepBits: Int }
private struct ValidatedAttnNF { let tokens: Int, bits: Int, groupSize: Int, bpr: Int, rank: Int }
private struct ValidatedTiered { let vocab: Int, g4: Int, g3: Int, bpr4: Int, bpr3: Int, bprt: Int, stepBits: Int, nfCB: MLXArray }

extension NeutrinoFV51MetalKernels {
    public static func validateVQMoEMeta(
        _ metaWords: [UInt32], numExperts: Int, geometry: NeutrinoFV51MoEGeometry, payloadBytes: UInt64
    ) throws(NeutrinoFV51Error) {
        guard numExperts > 0, numExperts <= Int32.max, metaWords.count == numExperts * 4,
              geometry.outFeatures > 0, geometry.outFeatures <= Int32.max else {
            throw .invalidDimensions(name: "vq_moe.meta", shape: [metaWords.count, numExperts, geometry.outFeatures])
        }
        for e in 0 ..< numExperts {
            let b = e * 4
            let (offset, bpr, stepBits) = (UInt64(metaWords[b]) | (UInt64(metaWords[b + 1]) << 32), Int(metaWords[b + 2]), Int(metaWords[b + 3]))
            let expectedBpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: geometry.inFeatures, stepBits: stepBits)
            guard bpr == expectedBpr else { throw .invalidMetadata("expert \(e) bpr \(bpr) != \(expectedBpr)") }
            let rowBytes = UInt64(try checkedMul(geometry.outFeatures, bpr, label: "vq_moe.row_bytes"))
            let (end, overflow) = offset.addingReportingOverflow(rowBytes)
            guard !overflow, end <= payloadBytes else { throw .tensorOutOfBounds(name: "vq_moe.expert_\(e)", offset: offset, end: end, limit: payloadBytes) }
        }
    }

    public static func vqMoEGemv(
        x: MLXArray, layer: NeutrinoFV51VQMoELayer, expertIndices: MLXArray, useMetal: Bool = true
    ) throws(NeutrinoFV51Error) -> MLXArray {
        let info = try validateVQMoE(x: x, layer: layer, expertIndices: expertIndices)
        guard useMetal, Device.defaultDevice() == .gpu else {
            recordFallback(.vqMoEGemv, reason: useMetal ? "cpu_device" : "metal_disabled")
            let ref = try cpuReferenceVQMoEGemv(x: x, layer: layer, expertIndices: expertIndices)
            return MLXArray(ref, [info.tokens, info.topK, layer.geometry.outFeatures]).asType(x.dtype)
        }
        let rowGroups = try checkedGridGroups(layer.geometry.outFeatures, perGroup: 4, label: "vq_moe.grid")
        recordHit(.vqMoEGemv)
        let ((payLo, payHi), (scLo, scHi)) = (splitU64(UInt64(layer.payload.size)), splitU64(UInt64(layer.scales.size)))
        let dims = MLXArray([
            UInt32(info.tokens), UInt32(info.topK), UInt32(layer.geometry.outFeatures), UInt32(layer.geometry.inFeatures),
            UInt32(info.numExperts), payLo, payHi, UInt32(info.cbEntries),
            info.xPerSlot ? UInt32(1) : UInt32(0), scLo, scHi, UInt32(info.numExperts),
        ])
        return NeutrinoFV51MetalMSL.vqMoEGemvKernel(
            [contiguous(x), contiguous(layer.payload), contiguous(layer.meta),
             contiguous(layer.codebook), contiguous(layer.scales), contiguous(expertIndices), dims],
            template: [("OutT", x.dtype), ("CB_MODE", Int(layer.codebookKind.rawValue))],
            grid: (rowGroups * 128, info.tokens * info.topK, 1), threadGroup: (128, 1, 1),
            outputShapes: [[info.tokens, info.topK, layer.geometry.outFeatures]], outputDTypes: [x.dtype]
        )[0]
    }

    public static func vqMoEGemvWeighted(
        x: MLXArray, layer: NeutrinoFV51VQMoELayer, expertIndices: MLXArray,
        routingWeights: MLXArray, useMetal: Bool = true
    ) throws(NeutrinoFV51Error) -> MLXArray {
        guard isRealFloat(routingWeights.dtype), routingWeights.shape == expertIndices.shape else {
            throw .invalidDimensions(name: "vq_moe.routing_weights", shape: routingWeights.shape)
        }
        let perSlot = try vqMoEGemv(x: x, layer: layer, expertIndices: expertIndices, useMetal: useMetal)
        let combined = (perSlot.asType(.float32) * routingWeights.asType(.float32).expandedDimensions(axis: -1)).sum(axis: 1)
        return x.dtype == .float32 ? combined : combined.asType(x.dtype)
    }

    public static func cpuReferenceVQMoEGemv(
        x: MLXArray, layer: NeutrinoFV51VQMoELayer, expertIndices: MLXArray
    ) throws(NeutrinoFV51Error) -> [Float] {
        let info = try validateVQMoE(x: x, layer: layer, expertIndices: expertIndices)
        let (xF, payU, metaU, scF, idxI) = (evalF32(x), evalU8(layer.payload), evalU32(layer.meta), evalF32(layer.scales), evalI64(expertIndices))
        let cbI8 = layer.codebookKind == .lutI8 ? evalI8(layer.codebook) : nil
        let cbF = layer.codebookKind == .cb128k ? evalF32(layer.codebook) : []
        let (outF, inF) = (layer.geometry.outFeatures, layer.geometry.inFeatures)
        var out = [Float](repeating: 0, count: info.tokens * info.topK * outF)
        for slot in 0 ..< (info.tokens * info.topK) {
            let eid = Int(idxI[slot])
            guard eid >= 0, eid < info.numExperts else { continue }
            let b = eid * 4
            let expOff = UInt64(metaU[b]) | (UInt64(metaU[b + 1]) << 32)
            let (bpr, stepBits) = (Int(metaU[b + 2]), Int(metaU[b + 3]))
            let (endOff, ov) = expOff.addingReportingOverflow(UInt64(outF) * UInt64(bpr))
            guard stepBits >= 4, stepBits <= 8, bpr > 0, !ov, endOff <= UInt64(payU.count),
                  let start = Int(exactly: expOff), let end = Int(exactly: endOff) else { continue }
            let xRow = info.xPerSlot ? slot : (slot / info.topK)
            let slice = VQExpertSlice(
                x: Array(xF[(xRow * inF) ..< ((xRow + 1) * inF)]), payload: Array(payU[start ..< end]),
                scales: Array(scF[(eid * outF) ..< ((eid + 1) * outF)]), bpr: bpr, stepBits: stepBits
            )
            let rowOut = try cpuEvalVQExpert(slice, lutI8: cbI8, cb128k: cbF, geometry: layer.geometry, cbEntries: info.cbEntries)
            out.replaceSubrange((slot * outF) ..< ((slot + 1) * outF), with: rowOut)
        }
        return out
    }
}

extension NeutrinoFV51MetalKernels {
    private static func validateVQMoE(
        x: MLXArray, layer: NeutrinoFV51VQMoELayer, expertIndices: MLXArray
    ) throws(NeutrinoFV51Error) -> ValidatedVQMoE {
        let (outF, inF) = (layer.geometry.outFeatures, layer.geometry.inFeatures)
        guard outF > 0, outF <= Int32.max, inF > 0, inF <= Int32.max, inF.isMultiple(of: 4),
              layer.payload.dtype == .uint8, layer.payload.size > 0,
              layer.meta.dtype == .uint32, layer.meta.ndim == 2, layer.meta.dim(1) == 4, layer.meta.dim(0) > 0 else {
            throw .invalidDimensions(name: "vq_moe.layer", shape: [outF, inF])
        }
        let numExperts = layer.meta.dim(0)
        guard isRealFloat(layer.scales.dtype), layer.scales.shape == [numExperts, outF] else {
            throw .invalidDimensions(name: "vq_moe.scales", shape: layer.scales.shape)
        }
        let cbEntries = try validateVQCodebook(layer.codebook, kind: layer.codebookKind)
        guard isIndexDType(expertIndices.dtype), expertIndices.ndim == 2, expertIndices.dim(0) > 0, expertIndices.dim(1) > 0,
              isRealFloat(x.dtype) else { throw .invalidDimensions(name: "vq_moe.inputs", shape: x.shape) }
        let (tokens, topK) = (expertIndices.dim(0), expertIndices.dim(1))
        let xPerSlot = (x.ndim == 3 && x.shape == [tokens, topK, inF])
        guard xPerSlot || (x.ndim == 2 && x.shape == [tokens, inF]) else { throw .invalidDimensions(name: "vq_moe.x", shape: x.shape) }
        _ = try checkedMul(try checkedMul(tokens, topK, label: "vq_moe.slots"), outF, label: "vq_moe.output")
        return ValidatedVQMoE(tokens: tokens, topK: topK, numExperts: numExperts, cbEntries: cbEntries, xPerSlot: xPerSlot)
    }

    private static func validateVQCodebook(_ cb: MLXArray, kind: NeutrinoFV51CodebookKind) throws(NeutrinoFV51Error) -> Int {
        guard cb.ndim == 2, cb.dim(1) == NeutrinoFV51Constants.trellisVectorDim else {
            throw .invalidCodebook("vq_moe codebook expected [N, 4], got \(cb.shape)")
        }
        let n = cb.dim(0)
        if kind == .lutI8 {
            guard cb.dtype == .int8, n == NeutrinoFV51Constants.trellisLUTEntries else { throw .invalidCodebook("exp_lut_i8 expected int8 [1024, 4]") }
        } else {
            guard (cb.dtype == .int8 || isRealFloat(cb.dtype)), n >= 4, n <= NeutrinoFV51Constants.trellisCB128KEntries, (n & (n - 1)) == 0 else {
                throw .invalidCodebook("exp_cb128k expected power-of-two <= 16384 rows")
            }
        }
        return n
    }

    private static func cpuEvalVQExpert(
        _ s: VQExpertSlice, lutI8: [Int8]?, cb128k: [Float], geometry: NeutrinoFV51MoEGeometry, cbEntries: Int
    ) throws(NeutrinoFV51Error) -> [Float] {
        let (outF, inF) = (geometry.outFeatures, geometry.inFeatures)
        if let lutI8 {
            let spec = NeutrinoFV51LinearSpec(outFeatures: outF, inFeatures: inF, scheme: .trellis(stepBits: s.stepBits))
            let dense = try NeutrinoFV51Decoder.cpuDequantizeTrellis(packed: s.payload, scales: s.scales, lutI8: lutI8, spec: spec)
            return try NeutrinoFV51Decoder.cpuReferenceMatmul(x: s.x, weight: dense, tokens: 1, spec: spec)
        }
        var out = [Float](repeating: 0, count: outF)
        let (quartets, mask) = (inF / 4, cbEntries - 1)
        for row in 0 ..< outF {
            let rowBase = row * s.bpr
            var acc: Float = 0
            for q in 0 ..< quartets {
                let (byteIdx, shift) = ((q * s.stepBits) >> 3, (q * s.stepBits) & 7)
                let b0 = UInt32(s.payload[rowBase + byteIdx])
                let b1 = (byteIdx + 1 < s.bpr) ? UInt32(s.payload[rowBase + byteIdx + 1]) : 0
                let b2 = (byteIdx + 2 < s.bpr) ? UInt32(s.payload[rowBase + byteIdx + 2]) : 0
                let mixed = NeutrinoFV51Decoder.mixTrellisCode16(UInt16(((b0 | (b1 << 8) | (b2 << 16)) >> shift) & 0xFFFF))
                let (entryBase, rot) = ((Int(mixed) & mask) * 4, Int((mixed >> 15) & 1) << 1)
                let sign: Float = ((mixed >> 14) & 1) != 0 ? -1.0 : 1.0
                for lane in 0 ..< 4 { acc += sign * cb128k[entryBase + ((lane + rot) & 3)] * s.x[q * 4 + lane] }
            }
            out[row] = acc * s.scales[row]
        }
        return out
    }
}

extension NeutrinoFV51MetalKernels {
    public static func attnNFGemv(
        x: MLXArray, layer: NeutrinoFV51AttnNFLayer, useMetal: Bool = true
    ) throws(NeutrinoFV51Error) -> MLXArray {
        let info = try validateAttnNF(x: x, layer: layer)
        let outShape = Array(x.shape.dropLast()) + [layer.spec.outFeatures]
        guard useMetal, Device.defaultDevice() == .gpu, info.rank <= maxFusedEoRARank else {
            let reason = !useMetal ? "metal_disabled" : (Device.defaultDevice() != .gpu ? "cpu_device" : "eora_rank_exceeds_limit")
            recordFallback(.attnNFGemv, reason: reason)
            return stockAttnNFFallback(x: x, layer: layer)
        }
        let rowGroups = try checkedGridGroups(layer.spec.outFeatures, perGroup: 4, label: "attn_nf.grid")
        recordHit(.attnNFGemv)
        let dummy = MLXArray.zeros([8], dtype: x.dtype)
        let ((payLo, payHi), (scLo, scHi)) = (splitU64(UInt64(layer.packed.size)), splitU64(UInt64(layer.scales.size)))
        let ((aLo, aHi), (bLo, bHi)) = (splitU64(UInt64(layer.eora?.a.size ?? 0)), splitU64(UInt64(layer.eora?.b.size ?? 0)))
        let dims = MLXArray([
            UInt32(info.tokens), UInt32(layer.spec.outFeatures), UInt32(layer.spec.inFeatures), UInt32(info.groupSize),
            UInt32(info.bpr), payLo, payHi, UInt32(info.rank), scLo, scHi, aLo, aHi, bLo, bHi, UInt32(layer.bias?.size ?? 0), 0,
        ])
        let out2d = NeutrinoFV51MetalMSL.attnNFGemvKernel(
            [contiguous(x.reshaped([info.tokens, layer.spec.inFeatures])), contiguous(layer.packed),
             contiguous(layer.scales), contiguous(layer.centroids),
             layer.eora.map { contiguous($0.a) } ?? dummy, layer.eora.map { contiguous($0.b) } ?? dummy,
             layer.bias.map { contiguous($0) } ?? dummy, dims],
            template: [("OutT", x.dtype), ("BITS", info.bits), ("HAS_EORA", layer.eora != nil), ("HAS_BIAS", layer.bias != nil)],
            grid: (rowGroups * 128, info.tokens, 1), threadGroup: (128, 1, 1),
            outputShapes: [[info.tokens, layer.spec.outFeatures]], outputDTypes: [x.dtype]
        )[0]
        return out2d.reshaped(outShape)
    }

    public static func cpuReferenceAttnNFGemv(x: MLXArray, layer: NeutrinoFV51AttnNFLayer) throws(NeutrinoFV51Error) -> [Float] {
        let info = try validateAttnNF(x: x, layer: layer)
        let xHost = evalF32(x)
        let denseW = try NeutrinoFV51Decoder.cpuDequantizeNormalFloat(
            packed: evalU8(layer.packed), scales: evalF32(layer.scales), centroids: evalF32(layer.centroids), spec: layer.spec
        )
        var y = try NeutrinoFV51Decoder.cpuReferenceMatmul(x: xHost, weight: denseW, tokens: info.tokens, spec: layer.spec, bias: layer.bias.map(evalF32))
        if let eora = layer.eora {
            let bSpec = NeutrinoFV51LinearSpec(outFeatures: info.rank, inFeatures: layer.spec.inFeatures, scheme: layer.spec.scheme)
            let aSpec = NeutrinoFV51LinearSpec(outFeatures: layer.spec.outFeatures, inFeatures: info.rank, scheme: layer.spec.scheme)
            let h = try NeutrinoFV51Decoder.cpuReferenceMatmul(x: xHost, weight: evalF32(eora.b), tokens: info.tokens, spec: bSpec)
            let delta = try NeutrinoFV51Decoder.cpuReferenceMatmul(x: h, weight: evalF32(eora.a), tokens: info.tokens, spec: aSpec)
            for idx in y.indices { y[idx] += delta[idx] }
        }
        return y
    }

    private static func stockAttnNFFallback(x: MLXArray, layer: NeutrinoFV51AttnNFLayer) -> MLXArray {
        let xF = x.asType(.float32)
        let denseW = NeutrinoFV51Decoder.dequantizeNormalFloatUnchecked(
            packed: layer.packed, scales: layer.scales, centroids: layer.centroids, spec: layer.spec, dtype: .float32
        )
        var y = matmul(xF, denseW.T)
        if let eora = layer.eora { y = y + matmul(matmul(xF, eora.b.asType(.float32).T), eora.a.asType(.float32).T) }
        if let bias = layer.bias { y = y + bias.asType(.float32) }
        return x.dtype == .float32 ? y : y.asType(x.dtype)
    }

    private static func validateAttnNF(x: MLXArray, layer: NeutrinoFV51AttnNFLayer) throws(NeutrinoFV51Error) -> ValidatedAttnNF {
        guard case .normalFloat(let bits, let groupSize) = layer.spec.scheme, (bits == 4 || bits == 5),
              layer.spec.hasValidDimensions else { throw .invalidMetadata("attnNFGemv requires 4-bit or 5-bit normalFloat") }
        let bpr = try NeutrinoFV51Decoder.normalFloatBytesPerRow(inFeatures: layer.spec.inFeatures, bits: bits, groupSize: groupSize)
        guard isRealFloat(x.dtype), x.ndim >= 1, x.size > 0, x.dim(-1) == layer.spec.inFeatures,
              layer.packed.dtype == .uint8, layer.packed.shape == [layer.spec.outFeatures, bpr],
              isRealFloat(layer.scales.dtype), layer.scales.shape == [layer.spec.outFeatures, layer.spec.inFeatures / groupSize],
              isRealFloat(layer.centroids.dtype), layer.centroids.size == (1 << bits) else {
            throw .invalidDimensions(name: "attn_nf", shape: layer.packed.shape)
        }
        if let bias = layer.bias, (!isRealFloat(bias.dtype) || bias.shape != [layer.spec.outFeatures]) {
            throw .invalidDimensions(name: "attn_nf.bias", shape: bias.shape)
        }
        var rank = 0
        if let eora = layer.eora {
            rank = eora.a.ndim == 2 ? eora.a.dim(1) : 0
            guard isRealFloat(eora.a.dtype), isRealFloat(eora.b.dtype), rank > 0,
                  eora.a.shape == [layer.spec.outFeatures, rank], eora.b.shape == [rank, layer.spec.inFeatures] else {
                throw .invalidDimensions(name: "attn_nf.eora", shape: eora.a.shape)
            }
        }
        return ValidatedAttnNF(tokens: x.size / layer.spec.inFeatures, bits: bits, groupSize: groupSize, bpr: bpr, rank: rank)
    }
}

extension NeutrinoFV51MetalKernels {
    public static func validateTieredPermutation(_ invPerm: [Int32], counts: NeutrinoFV51TierCounts) throws(NeutrinoFV51Error) {
        try counts.validate(label: "tiered_vocab")
        let vocab = try checkedTierSum(counts)
        guard invPerm.count == vocab else { throw .invalidDimensions(name: "inv_perm", shape: [invPerm.count, vocab]) }
        for idx in invPerm where idx < 0 || Int(idx) >= vocab {
            throw .tensorOutOfBounds(name: "inv_perm", offset: UInt64(Swift.max(0, Int64(idx))), end: UInt64(vocab), limit: UInt64(vocab))
        }
    }

    public static func tieredEmbed(
        tokenIDs: MLXArray, layer: NeutrinoFV51TieredVocabLayer, outputDType: DType = .float32, useMetal: Bool = true
    ) throws(NeutrinoFV51Error) -> MLXArray {
        guard isRealFloat(outputDType), isIndexDType(tokenIDs.dtype), tokenIDs.ndim >= 1, tokenIDs.size > 0 else {
            throw .invalidDimensions(name: "tiered_embed.tokens", shape: tokenIDs.shape)
        }
        let info = try validateTieredLayer(layer)
        let (tokens, outShape) = (tokenIDs.size, tokenIDs.shape + [layer.hiddenSize])
        guard useMetal, Device.defaultDevice() == .gpu else {
            recordFallback(.tieredEmbed, reason: useMetal ? "cpu_device" : "metal_disabled")
            return MLXArray(try cpuReferenceTieredEmbed(tokenIDs: tokenIDs, layer: layer), outShape).asType(outputDType)
        }
        let colGroups = try checkedGridGroups(layer.hiddenSize, perGroup: 128, label: "tiered_embed.grid")
        recordHit(.tieredEmbed)
        let inputs = packTieredInputs(first: contiguous(tokenIDs.reshaped([tokens])), layer: layer, info: info, tokens: tokens, dtype: outputDType)
        return NeutrinoFV51MetalMSL.tieredEmbedKernel(
            inputs, template: [("OutT", outputDType)], grid: (colGroups * 128, tokens, 1), threadGroup: (128, 1, 1),
            outputShapes: [[tokens, layer.hiddenSize]], outputDTypes: [outputDType]
        )[0].reshaped(outShape)
    }

    public static func tieredLMHead(
        x: MLXArray, layer: NeutrinoFV51TieredVocabLayer, useMetal: Bool = true
    ) throws(NeutrinoFV51Error) -> MLXArray {
        guard isRealFloat(x.dtype), x.ndim >= 1, x.size > 0, x.dim(-1) == layer.hiddenSize else {
            throw .invalidDimensions(name: "tiered_lm_head.x", shape: x.shape)
        }
        let info = try validateTieredLayer(layer)
        let (tokens, outShape) = (x.size / layer.hiddenSize, Array(x.shape.dropLast()) + [info.vocab])
        guard useMetal, Device.defaultDevice() == .gpu else {
            recordFallback(.tieredLMHead, reason: useMetal ? "cpu_device" : "metal_disabled")
            return MLXArray(try cpuReferenceTieredLMHead(x: x, layer: layer), outShape).asType(x.dtype)
        }
        let vocabGroups = try checkedGridGroups(info.vocab, perGroup: 4, label: "tiered_lm_head.grid")
        recordHit(.tieredLMHead)
        let inputs = packTieredInputs(first: contiguous(x.reshaped([tokens, layer.hiddenSize])), layer: layer, info: info, tokens: tokens, dtype: x.dtype)
        return NeutrinoFV51MetalMSL.tieredLMHeadKernel(
            inputs, template: [("OutT", x.dtype)], grid: (vocabGroups * 128, tokens, 1), threadGroup: (128, 1, 1),
            outputShapes: [[tokens, info.vocab]], outputDTypes: [x.dtype]
        )[0].reshaped(outShape)
    }

    public static func cpuReferenceTieredEmbed(tokenIDs: MLXArray, layer: NeutrinoFV51TieredVocabLayer) throws(NeutrinoFV51Error) -> [Float] {
        guard isIndexDType(tokenIDs.dtype), tokenIDs.ndim >= 1, tokenIDs.size > 0 else {
            throw .invalidDimensions(name: "tiered_embed.tokens", shape: tokenIDs.shape)
        }
        let (info, table, perm) = try decodeTieredTableCPU(layer)
        let (ids, h) = (evalI64(tokenIDs.reshaped(-1)), layer.hiddenSize)
        var out = [Float](repeating: 0, count: ids.count * h)
        for t in 0 ..< ids.count {
            let tok = Int(ids[t])
            guard tok >= 0, tok < info.vocab else { continue }
            let p = Int(perm[tok])
            guard p >= 0, p < info.vocab else { continue }
            out.replaceSubrange((t * h) ..< ((t + 1) * h), with: table[(p * h) ..< ((p + 1) * h)])
        }
        return out
    }

    public static func cpuReferenceTieredLMHead(x: MLXArray, layer: NeutrinoFV51TieredVocabLayer) throws(NeutrinoFV51Error) -> [Float] {
        guard isRealFloat(x.dtype), x.ndim >= 1, x.size > 0, x.dim(-1) == layer.hiddenSize else {
            throw .invalidDimensions(name: "tiered_lm_head.x", shape: x.shape)
        }
        let (info, table, perm) = try decodeTieredTableCPU(layer)
        let (xHost, tokens, h, v) = (evalF32(x), x.size / layer.hiddenSize, layer.hiddenSize, info.vocab)
        var out = [Float](repeating: 0, count: tokens * v)
        for t in 0 ..< tokens {
            for tok in 0 ..< v {
                let p = Int(perm[tok])
                guard p >= 0, p < v else { continue }
                var acc: Float = 0
                for c in 0 ..< h { acc += xHost[t * h + c] * table[p * h + c] }
                out[t * v + tok] = acc
            }
        }
        return out
    }
}

extension NeutrinoFV51MetalKernels {
    private static func checkedTierSum(_ c: NeutrinoFV51TierCounts) throws(NeutrinoFV51Error) -> Int {
        let ((s1, o1), (s2, o2)) = (c.n0.addingReportingOverflow(c.n4), c.n3.addingReportingOverflow(c.nt))
        let (total, o3) = s1.addingReportingOverflow(s2)
        guard !o1, !o2, !o3, total > 0, total <= Int32.max else { throw .invalidDimensions(name: "tiered_vocab.counts", shape: [c.n0, c.n4, c.n3, c.nt]) }
        return total
    }

    private static func validateTieredLayer(_ layer: NeutrinoFV51TieredVocabLayer) throws(NeutrinoFV51Error) -> ValidatedTiered {
        try layer.counts.validate(label: "tiered_vocab")
        let (vocab, h) = (try checkedTierSum(layer.counts), layer.hiddenSize)
        guard h > 0, h <= Int32.max, isIndexDType(layer.invPerm.dtype), layer.invPerm.shape == [vocab] else {
            throw .invalidDimensions(name: "tiered_vocab.inv_perm", shape: layer.invPerm.shape)
        }
        _ = try checkedMul(vocab, h, label: "tiered_vocab.elements")
        if layer.counts.n0 > 0, !(layer.tiers.t0.map { isRealFloat($0.dtype) && $0.shape == [layer.counts.n0, h] } ?? false) {
            throw .invalidDimensions(name: "tiered_vocab.t0", shape: layer.tiers.t0?.shape ?? [])
        }
        let (g4, bpr4, cb4) = try validateNFTier(layer.tiers.t1, rows: layer.counts.n4, hidden: h, expectedBits: 4)
        let (g3, bpr3, cb3) = try validateNFTier(layer.tiers.t2, rows: layer.counts.n3, hidden: h, expectedBits: 3)
        let (bprt, stepBits) = try validateTrellisTier(layer.tiers.t3, rows: layer.counts.nt, hidden: h)
        let nfCB = concatenated([cb4.asType(.float32).reshaped([16]), cb3.asType(.float32).reshaped([8])], axis: 0)
        return ValidatedTiered(vocab: vocab, g4: g4, g3: g3, bpr4: bpr4, bpr3: bpr3, bprt: bprt, stepBits: stepBits, nfCB: nfCB)
    }

    private static func validateNFTier(
        _ tier: NeutrinoFV51TierNFWeights?, rows: Int, hidden: Int, expectedBits: Int
    ) throws(NeutrinoFV51Error) -> (Int, Int, MLXArray) {
        let cbCount = 1 << expectedBits
        guard rows > 0 else { return (1, 0, MLXArray(try NeutrinoFV51Decoder.defaultNormalFloatCentroids(bits: expectedBits), [cbCount])) }
        guard let tier, tier.bits == expectedBits else { throw .invalidMetadata("missing NF\(expectedBits) tier") }
        let bpr = try NeutrinoFV51Decoder.normalFloatBytesPerRow(inFeatures: hidden, bits: expectedBits, groupSize: tier.groupSize)
        guard tier.packed.dtype == .uint8, tier.packed.shape == [rows, bpr], isRealFloat(tier.scales.dtype), tier.scales.shape == [rows, hidden / tier.groupSize] else {
            throw .invalidDimensions(name: "tiered_vocab.nf\(expectedBits)", shape: tier.packed.shape)
        }
        guard let custom = tier.centroids else { return (tier.groupSize, bpr, MLXArray(try NeutrinoFV51Decoder.defaultNormalFloatCentroids(bits: expectedBits), [cbCount])) }
        guard isRealFloat(custom.dtype), custom.size == cbCount else { throw .invalidCodebook("NF\(expectedBits) centroids mismatch") }
        return (tier.groupSize, bpr, custom)
    }

    private static func validateTrellisTier(_ tier: NeutrinoFV51TierTrellisWeights?, rows: Int, hidden: Int) throws(NeutrinoFV51Error) -> (Int, Int) {
        guard rows > 0 else { return (0, 6) }
        guard let tier else { throw .invalidMetadata("missing trellis tier t3") }
        let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: hidden, stepBits: tier.stepBits)
        guard tier.packed.dtype == .uint8, tier.packed.shape == [rows, bpr], isRealFloat(tier.scales.dtype), tier.scales.size == rows,
              tier.lutI8.dtype == .int8, tier.lutI8.shape == [NeutrinoFV51Constants.trellisLUTEntries, 4] else {
            throw .invalidDimensions(name: "tiered_vocab.t3", shape: tier.packed.shape)
        }
        return (bpr, tier.stepBits)
    }

    private static func pickTier(_ active: Bool, _ array: MLXArray?, fallback: MLXArray) -> MLXArray { active ? contiguous(array ?? fallback) : fallback }

    private static func packTieredInputs(
        first: MLXArray, layer: NeutrinoFV51TieredVocabLayer, info: ValidatedTiered, tokens: Int, dtype: DType
    ) -> [MLXArray] {
        let (dU8, dI8, dF) = (MLXArray.zeros([8], dtype: .uint8), MLXArray.zeros([8], dtype: .int8), MLXArray.zeros([8], dtype: dtype))
        let c = layer.counts
        let (t0, t1P, t1S) = (pickTier(c.n0 > 0, layer.tiers.t0, fallback: dF), pickTier(c.n4 > 0, layer.tiers.t1?.packed, fallback: dU8), pickTier(c.n4 > 0, layer.tiers.t1?.scales, fallback: dF))
        let (t2P, t2S, t3P) = (pickTier(c.n3 > 0, layer.tiers.t2?.packed, fallback: dU8), pickTier(c.n3 > 0, layer.tiers.t2?.scales, fallback: dF), pickTier(c.nt > 0, layer.tiers.t3?.packed, fallback: dU8))
        let (t3S, lut) = (pickTier(c.nt > 0, layer.tiers.t3?.scales, fallback: dF), pickTier(c.nt > 0, layer.tiers.t3?.lutI8, fallback: dI8))
        let ((b1L, b1H), (b2L, b2H)) = (splitU64(UInt64(c.n4 > 0 ? t1P.size : 0)), splitU64(UInt64(c.n3 > 0 ? t2P.size : 0)))
        let ((b3L, b3H), (e0L, e0H)) = (splitU64(UInt64(c.nt > 0 ? t3P.size : 0)), splitU64(UInt64(c.n0 > 0 ? t0.size : 0)))
        let dims = MLXArray([
            UInt32(tokens), UInt32(layer.hiddenSize), UInt32(info.vocab), UInt32(c.n0), UInt32(c.n4), UInt32(c.n3), UInt32(c.nt),
            UInt32(info.g4), UInt32(info.g3), UInt32(info.bpr4), UInt32(info.bpr3), UInt32(info.bprt),
            UInt32(info.stepBits), UInt32(c.nt > 0 ? NeutrinoFV51Constants.trellisLUTEntries : 0), b1L, b1H, b2L, b2H, b3L, b3H, e0L, e0H,
        ])
        return [first, contiguous(layer.invPerm), t0, t1P, t1S, t2P, t2S, t3P, t3S, contiguous(info.nfCB), lut, dims]
    }

    private static func decodeTieredTableCPU(_ layer: NeutrinoFV51TieredVocabLayer) throws(NeutrinoFV51Error) -> (ValidatedTiered, [Float], [Int64]) {
        let info = try validateTieredLayer(layer)
        let (perm, cbAll) = (evalI64(layer.invPerm), evalF32(info.nfCB))
        var table: [Float] = []
        table.reserveCapacity(info.vocab * layer.hiddenSize)
        if layer.counts.n0 > 0, let t0 = layer.tiers.t0 { table.append(contentsOf: evalF32(t0)) }
        if layer.counts.n4 > 0, let t1 = layer.tiers.t1 {
            let spec = NeutrinoFV51LinearSpec(outFeatures: layer.counts.n4, inFeatures: layer.hiddenSize, scheme: .normalFloat(bits: 4, groupSize: t1.groupSize))
            table.append(contentsOf: try NeutrinoFV51Decoder.cpuDequantizeNormalFloat(packed: evalU8(t1.packed), scales: evalF32(t1.scales), centroids: Array(cbAll[0 ..< 16]), spec: spec))
        }
        if layer.counts.n3 > 0, let t2 = layer.tiers.t2 {
            let spec = NeutrinoFV51LinearSpec(outFeatures: layer.counts.n3, inFeatures: layer.hiddenSize, scheme: .normalFloat(bits: 3, groupSize: t2.groupSize))
            table.append(contentsOf: try NeutrinoFV51Decoder.cpuDequantizeNormalFloat(packed: evalU8(t2.packed), scales: evalF32(t2.scales), centroids: Array(cbAll[16 ..< 24]), spec: spec))
        }
        if layer.counts.nt > 0, let t3 = layer.tiers.t3 {
            let spec = NeutrinoFV51LinearSpec(outFeatures: layer.counts.nt, inFeatures: layer.hiddenSize, scheme: .trellis(stepBits: t3.stepBits))
            table.append(contentsOf: try NeutrinoFV51Decoder.cpuDequantizeTrellis(packed: evalU8(t3.packed), scales: evalF32(t3.scales), lutI8: evalI8(t3.lutI8), spec: spec))
        }
        return (info, table, perm)
    }
}
