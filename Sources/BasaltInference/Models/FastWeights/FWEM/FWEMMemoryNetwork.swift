import BasaltCore
import Foundation
import MLX
import MLXNN

public enum FWEMMath {
    public static func unitRMSNormalize(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let xf = x.asType(.float32)
        let variance = mean(xf * xf, axis: -1, keepDims: true)
        let normalized = xf * rsqrt(variance + MLXArray(eps, dtype: .float32))
        return normalized.asType(x.dtype)
    }

    public static func rescaleToRMS(_ x: MLXArray, targetRMS: Float, eps: Float = 1e-6) -> MLXArray {
        let normalized = unitRMSNormalize(x, eps: eps)
        let scale = targetRMS.isFinite && targetRMS > 0 ? targetRMS : 1.0
        return normalized * MLXArray(scale, dtype: x.dtype)
    }

    public static func swiglu(gate: MLXArray, up: MLXArray) -> MLXArray {
        MLXNN.silu(gate) * up
    }
}

public struct FWEMMemoryDiagnostics: Sendable, Equatable {
    public let w1FrobeniusNorm: Double
    public let w2FrobeniusNorm: Double
    public let allFinite: Bool
    public let writeCount: Int
    public let evictedTokens: Int
    public let memoryBytes: Int
}

public struct FWEMMemoryState {
    public var w1: MLXArray
    public var w2: MLXArray
    public let geometry: FWEMValidatedGeometry
    public let precision: FWEMStatePrecision
    public private(set) var writeCount: Int
    public private(set) var evictedTokens: Int
    public var committedChunks: [FWEMChunkFingerprint] = []

    public init(
        w1: MLXArray,
        w2: MLXArray,
        geometry: FWEMValidatedGeometry,
        precision: FWEMStatePrecision,
        writeCount: Int = 0,
        evictedTokens: Int = 0
    ) {
        self.w1 = w1
        self.w2 = w2
        self.geometry = geometry
        self.precision = precision
        self.writeCount = writeCount
        self.evictedTokens = evictedTokens
    }

    public static func empty(
        geometry: FWEMValidatedGeometry,
        precision: FWEMStatePrecision = .bfloat16,
        seed: UInt64 = 0
    ) -> FWEMMemoryState {
        let dtype: DType = precision == .float32 ? .float32 : .bfloat16
        let scale = Float(1.0 / sqrt(Double(geometry.hiddenSize)))
        let w1 = withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.normal([geometry.neuronCount, geometry.hiddenSize], scale: scale).asType(dtype)
        }
        let w2 = MLXArray.zeros([geometry.hiddenSize, geometry.neuronCount], dtype: dtype)
        eval(w1, w2)
        return FWEMMemoryState(w1: w1, w2: w2, geometry: geometry, precision: precision)
    }

    public func applyResidualMLP(_ x: MLXArray) -> MLXArray {
        let normalized = FWEMMath.unitRMSNormalize(x)
        let hidden = MLXNN.gelu(matmul(normalized.asType(w1.dtype), w1.T))
        let delta = matmul(hidden, w2.T)
        return x + delta.asType(x.dtype)
    }

    public func concatenatedNeuronWeights() -> MLXArray {
        concatenated([w1, w2.T], axis: -1)
    }

    public mutating func applyResidualUpdate(
        _ deltaW: MLXArray,
        evictedTokens: Int = 0,
        chunkFingerprint: FWEMChunkFingerprint? = nil
    ) {
        let flat = deltaW.ndim == 3 ? deltaW[0] : deltaW
        let d = geometry.hiddenSize
        let invSqrtD = Float(1.0 / sqrt(Double(d)))
        let scale = MLXArray(invSqrtD, dtype: w1.dtype)
        let delta1 = flat[0..., 0 ..< d].asType(w1.dtype) * scale
        let delta2 = flat[0..., d ..< (2 * d)].asType(w2.dtype).T * scale
        w1 = w1 + delta1
        w2 = w2 + delta2
        eval(w1, w2)
        writeCount = writeCount < Int.max ? writeCount + 1 : Int.max
        let added = max(0, evictedTokens)
        let (nextEvicted, overflow) = self.evictedTokens.addingReportingOverflow(added)
        self.evictedTokens = overflow ? Int.max : nextEvicted
        if let chunkFingerprint {
            committedChunks.append(chunkFingerprint)
        }
    }

    public func diagnostics() -> FWEMMemoryDiagnostics {
        let w1f = w1.asType(.float32)
        let w2f = w2.asType(.float32)
        let norm1 = sqrt(sum(w1f * w1f))
        let norm2 = sqrt(sum(w2f * w2f))
        let finite1 = all(logicalNot(isNaN(w1f)) .&& logicalNot(isInf(w1f)))
        let finite2 = all(logicalNot(isNaN(w2f)) .&& logicalNot(isInf(w2f)))
        eval(norm1, norm2, finite1, finite2)
        let n1 = Double(norm1.item(Float.self))
        let n2 = Double(norm2.item(Float.self))
        let finite = finite1.item(Bool.self) && finite2.item(Bool.self) && n1.isFinite && n2.isFinite
        return FWEMMemoryDiagnostics(
            w1FrobeniusNorm: n1,
            w2FrobeniusNorm: n2,
            allFinite: finite,
            writeCount: writeCount,
            evictedTokens: evictedTokens,
            memoryBytes: geometry.memoryBytes(for: precision)
        )
    }
}

public final class FWEMSessionStore {
    public let geometry: FWEMValidatedGeometry
    public let precision: FWEMStatePrecision
    public let maxSessions: Int
    private var states: [String: FWEMMemoryState] = [:]
    private var lruOrder: [String] = []

    public init(geometry: FWEMValidatedGeometry, precision: FWEMStatePrecision, maxSessions: Int) {
        self.geometry = geometry
        self.precision = precision
        self.maxSessions = max(1, maxSessions)
    }

    public var activeSessionCount: Int { states.count }

    public var totalMemoryBytes: Int {
        states.count * geometry.memoryBytes(for: precision)
    }

    public func readState(for namespace: String?, allowStore: Bool) -> FWEMMemoryState {
        guard allowStore, let key = normalizedKey(namespace), let existing = states[key] else {
            return FWEMMemoryState.empty(geometry: geometry, precision: precision)
        }
        touch(key)
        return existing
    }

    public func stateForWrite(namespace: String) -> FWEMMemoryState {
        if let existing = states[namespace] {
            touch(namespace)
            return existing
        }
        return FWEMMemoryState.empty(geometry: geometry, precision: precision)
    }

    public func update(_ state: FWEMMemoryState, for namespace: String) {
        states[namespace] = state
        touch(namespace)
        while lruOrder.count > maxSessions {
            let evicted = lruOrder.removeFirst()
            states.removeValue(forKey: evicted)
        }
    }

    public func reset(namespace: String) {
        states.removeValue(forKey: namespace)
        lruOrder.removeAll { $0 == namespace }
    }

    public func clearAll() {
        states.removeAll()
        lruOrder.removeAll()
    }

    public func summaryMetrics() -> (maxNorm: Double, allFinite: Bool) {
        var maxNorm = 0.0
        var allFinite = true
        for state in states.values {
            let diag = state.diagnostics()
            maxNorm = max(maxNorm, max(diag.w1FrobeniusNorm, diag.w2FrobeniusNorm))
            if !diag.allFinite { allFinite = false }
        }
        return (maxNorm, allFinite)
    }

    private func normalizedKey(_ namespace: String?) -> String? {
        guard let namespace else { return nil }
        let trimmed = namespace.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private func touch(_ key: String) {
        lruOrder.removeAll { $0 == key }
        lruOrder.append(key)
    }
}
