import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct SharedALoRALayerBasis {
    public let kA: MLXArray?
    public let vA: MLXArray?

    public init(kA: MLXArray? = nil, vA: MLXArray? = nil) {
        self.kA = kA
        self.vA = vA
    }
}

public struct SharedALoRASharedBasis {
    public let layers: [Int: SharedALoRALayerBasis]
    public let sharedAFingerprint: String

    public init(layers: [Int: SharedALoRALayerBasis]) {
        self.layers = layers
        self.sharedAFingerprint = Self.computeFingerprint(layers: layers)
    }

    public static func computeFingerprint(layers: [Int: SharedALoRALayerBasis]) -> String {
        var payload = Data()
        for layerIndex in layers.keys.sorted() {
            guard let basis = layers[layerIndex] else { continue }
            appendTensor("layer:\(layerIndex):kA", basis.kA, to: &payload)
            appendTensor("layer:\(layerIndex):vA", basis.vA, to: &payload)
        }
        return PEFTKVCoDesignDigest.sha256Hex(payload)
    }

    private static func appendTensor(_ label: String, _ tensor: MLXArray?, to data: inout Data) {
        data.append(contentsOf: label.utf8)
        guard let tensor else {
            data.append(0)
            return
        }
        data.append(1)
        let f32 = tensor.asType(.float32)
        eval(f32)
        for dim in f32.shape {
            var value = Int64(dim)
            data.append(Data(bytes: &value, count: MemoryLayout<Int64>.size))
        }
        data.append(f32.asData().data)
    }
}

public struct SharedALoRATenantLayerHead {
    public let kB: MLXArray?
    public let vB: MLXArray?
    public let scale: Float

    public init(kB: MLXArray? = nil, vB: MLXArray? = nil, scale: Float = 1.0) {
        self.kB = kB
        self.vB = vB
        self.scale = scale
    }
}

public struct SharedALoRATenantAdapter {
    public let tenantID: String
    public let sharedAFingerprint: String
    public let layers: [Int: SharedALoRATenantLayerHead]

    public init(tenantID: String, sharedAFingerprint: String, layers: [Int: SharedALoRATenantLayerHead]) {
        self.tenantID = tenantID
        self.sharedAFingerprint = sharedAFingerprint
        self.layers = layers
    }

    public func tenantKey(baseNamespace: String) -> SharedALoRATenantKey {
        SharedALoRATenantKey(baseNamespace: baseNamespace, sharedAFingerprint: sharedAFingerprint, tenantID: tenantID)
    }

    public func applyIndependent(to model: any LanguageModel, basis: SharedALoRASharedBasis) -> [CoDesignRestorableWeight] {
        guard let graph = CoDesignModelGraph(model) else { return [] }
        var applied: [CoDesignRestorableWeight] = []
        for idx in layers.keys.sorted() {
            guard graph.layers.indices.contains(idx),
                  let head = layers[idx],
                  let shared = basis.layers[idx] else {
                continue
            }
            if let kA = shared.kA, let kB = head.kB, let kLinear = graph.layers[idx].k as? Linear {
                let deltaK = (head.scale * matmul(kA.asType(.float32), kB.asType(.float32))).transposed()
                applied.append(CoDesignRestorableWeight.apply(deltaWeight: deltaK, to: kLinear))
            }
            if let vA = shared.vA, let vB = head.vB, let vLinear = graph.layers[idx].v as? Linear {
                let deltaV = (head.scale * matmul(vA.asType(.float32), vB.asType(.float32))).transposed()
                applied.append(CoDesignRestorableWeight.apply(deltaWeight: deltaV, to: vLinear))
            }
        }
        return applied
    }
}

public struct SharedALoRALayerPrefill {
    public let layerIndex: Int
    public let preNormK0: MLXArray
    public let v0: MLXArray
    public let uK: MLXArray?
    public let uV: MLXArray?

    public var byteCount: Int {
        preNormK0.nbytes + v0.nbytes + (uK?.nbytes ?? 0) + (uV?.nbytes ?? 0)
    }

    public var baseKVBytes: Int {
        preNormK0.nbytes + v0.nbytes
    }
}

public struct SharedALoRAPrefillState {
    public let prefixTokens: [Int]
    public let layers: [SharedALoRALayerPrefill]

    public var byteCount: Int { layers.reduce(0) { $0 + $1.byteCount } }
    public var baseKVBytes: Int { layers.reduce(0) { $0 + $1.baseKVBytes } }
}

public struct SharedALoRAKVSlice {
    public let keys: MLXArray
    public let values: MLXArray

    public init(keys: MLXArray, values: MLXArray) {
        self.keys = keys
        self.values = values
    }
}

public struct SharedALoRASuffixQuery {
    public let baseNamespace: String
    public let prefixTokens: [Int]
    public let suffixTokens: [Int]
    public let sharedBasis: SharedALoRASharedBasis
    public let tenant: SharedALoRATenantAdapter

    public init(
        baseNamespace: String,
        prefixTokens: [Int],
        suffixTokens: [Int],
        sharedBasis: SharedALoRASharedBasis,
        tenant: SharedALoRATenantAdapter
    ) {
        self.baseNamespace = baseNamespace
        self.prefixTokens = prefixTokens
        self.suffixTokens = suffixTokens
        self.sharedBasis = sharedBasis
        self.tenant = tenant
    }
}

public struct SharedALoRACacheStore {
    public private(set) var policy: SharedALoRACachePolicy
    private var sharedEntries: [SharedALoRASharedKey: SharedALoRAPrefillState] = [:]
    private var tenantSuffixStates: [SharedALoRATenantKey: [SharedALoRAKVSlice]] = [:]

    public init(byteBudget: Int = 512 << 20) {
        self.policy = SharedALoRACachePolicy(byteBudget: byteBudget)
    }

    public var metrics: SharedALoRACacheMetrics { policy.metrics }

    public func isolatedSuffixStates(for tenantKey: SharedALoRATenantKey) -> [SharedALoRAKVSlice]? {
        tenantSuffixStates[tenantKey]
    }

    public mutating func storeSharedPrefix(
        baseNamespace: String,
        model: any LanguageModel,
        tokens: [Int],
        sharedBasis: SharedALoRASharedBasis
    ) throws(BasaltError) {
        guard !tokens.isEmpty, let graph = CoDesignModelGraph(model) else {
            throw .invalidRequestStructure(details: "shared-a kv: empty prefix or unsupported model architecture")
        }
        var hidden = graph.embed(MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count))
        var layerStates: [SharedALoRALayerPrefill] = []
        for layer in graph.layers {
            let step = layer.prefillSnapshot(hidden: hidden, seqLen: tokens.count)
            let basis = sharedBasis.layers[layer.index]
            let uK = basis?.kA.map { matmul(step.xNorm.asType(.float32), $0.asType(.float32)).asType(step.xNorm.dtype) }
            let uV = basis?.vA.map { matmul(step.xNorm.asType(.float32), $0.asType(.float32)).asType(step.xNorm.dtype) }
            hidden = step.hiddenOut
            let evalList: [MLXArray] = [step.preNormK, step.values, hidden] + [uK, uV].compactMap { $0 }
            eval(evalList)
            layerStates.append(SharedALoRALayerPrefill(
                layerIndex: layer.index, preNormK0: step.preNormK, v0: step.values, uK: uK, uV: uV))
        }
        let state = SharedALoRAPrefillState(prefixTokens: tokens, layers: layerStates)
        let key = SharedALoRASharedKey(baseNamespace: baseNamespace, sharedAFingerprint: sharedBasis.sharedAFingerprint, tokens: tokens)
        let evicted = policy.registerShared(key: key, byteCost: state.byteCount, baseKVBytes: state.baseKVBytes)
        if policy.byteBudget >= state.byteCount {
            sharedEntries[key] = state
        }
        for dropped in evicted {
            sharedEntries.removeValue(forKey: dropped)
        }
    }

    public mutating func materializePrefixKV(
        baseNamespace: String,
        tokens: [Int],
        tenant: SharedALoRATenantAdapter,
        model: any LanguageModel
    ) throws(BasaltError) -> [SharedALoRAKVSlice] {
        let key = SharedALoRASharedKey(baseNamespace: baseNamespace, sharedAFingerprint: tenant.sharedAFingerprint, tokens: tokens)
        guard try policy.lookup(sharedKey: key, tenant: tenant.tenantKey(baseNamespace: baseNamespace)),
              let entry = sharedEntries[key],
              let graph = CoDesignModelGraph(model),
              graph.layers.count == entry.layers.count else {
            throw .invalidRequestStructure(details: "shared-a kv: shared prefix entry missing or mismatched for tenant \(tenant.tenantID)")
        }
        return entry.layers.indices.map { idx in
            materializeLayer(prefill: entry.layers[idx], head: tenant.layers[idx], layer: graph.layers[idx], seqLen: tokens.count)
        }
    }

    public mutating func forwardWithSharedKV(
        model: any LanguageModel, query: SharedALoRASuffixQuery
    ) throws(BasaltError) -> (logits: MLXArray, prefixKV: [SharedALoRAKVSlice]) {
        guard !query.suffixTokens.isEmpty, let graph = CoDesignModelGraph(model) else {
            throw .invalidRequestStructure(details: "shared-a kv: empty suffix or unsupported model")
        }
        guard query.tenant.sharedAFingerprint == query.sharedBasis.sharedAFingerprint else {
            _ = try? policy.lookup(
                sharedKey: SharedALoRASharedKey(
                    baseNamespace: query.baseNamespace,
                    sharedAFingerprint: query.sharedBasis.sharedAFingerprint,
                    tokens: query.prefixTokens),
                tenant: query.tenant.tenantKey(baseNamespace: query.baseNamespace))
            throw .invalidRequestStructure(details: "shared-a kv: tenant sharedAFingerprint does not match sharedBasis")
        }
        let prefixKV = try materializePrefixKV(
            baseNamespace: query.baseNamespace, tokens: query.prefixTokens, tenant: query.tenant, model: model)
        let prefixLen = query.prefixTokens.count
        var hidden = graph.embed(MLXArray(query.suffixTokens.map(Int32.init)).reshaped(1, query.suffixTokens.count))
        var suffixStates: [SharedALoRAKVSlice] = []
        for layer in graph.layers {
            let (out, slice) = forwardSuffixLayer(
                layer: layer, hidden: hidden, prefixKV: prefixKV[layer.index], offset: prefixLen,
                basis: query.sharedBasis.layers[layer.index], head: query.tenant.layers[layer.index])
            hidden = out
            suffixStates.append(slice)
        }
        tenantSuffixStates[query.tenant.tenantKey(baseNamespace: query.baseNamespace)] = suffixStates
        let logits = graph.projectLogits(hidden)
        eval(logits)
        return (logits, prefixKV)
    }

    private func materializeLayer(
        prefill: SharedALoRALayerPrefill, head: SharedALoRATenantLayerHead?, layer: CoDesignAttentionLayer, seqLen: Int
    ) -> SharedALoRAKVSlice {
        var rawK = prefill.preNormK0
        if let uK = prefill.uK, let kB = head?.kB, let scale = head?.scale {
            let dk = (scale * matmul(uK.asType(.float32), kB.asType(.float32)))
                .asType(rawK.dtype)
                .reshaped(1, seqLen, layer.kvHeads, layer.headDim)
                .transposed(0, 2, 1, 3)
            rawK = rawK + dk
        }
        if let kNorm = layer.kNorm { rawK = kNorm(rawK.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3) }
        let keys = layer.rope(rawK, offset: 0)
        var values = prefill.v0
        if let uV = prefill.uV, let vB = head?.vB, let scale = head?.scale {
            let dv = (scale * matmul(uV.asType(.float32), vB.asType(.float32)))
                .asType(values.dtype)
                .reshaped(1, seqLen, layer.kvHeads, layer.headDim)
                .transposed(0, 2, 1, 3)
            values = values + dv
        }
        return SharedALoRAKVSlice(keys: keys, values: values)
    }

    private func forwardSuffixLayer(
        layer: CoDesignAttentionLayer, hidden: MLXArray, prefixKV: SharedALoRAKVSlice,
        offset: Int, basis: SharedALoRALayerBasis?, head: SharedALoRATenantLayerHead?
    ) -> (hiddenOut: MLXArray, suffixSlice: SharedALoRAKVSlice) {
        let suffixLen = hidden.dim(1)
        let xNorm = layer.inputNorm(hidden)
        var rawK = layer.k(xNorm)
        if let kA = basis?.kA, let kB = head?.kB, let scale = head?.scale {
            rawK = rawK + (scale * matmul(matmul(xNorm.asType(.float32), kA.asType(.float32)), kB.asType(.float32))).asType(rawK.dtype)
        }
        var keys = rawK.reshaped(1, suffixLen, layer.kvHeads, layer.headDim)
        if let kNorm = layer.kNorm { keys = kNorm(keys) }
        keys = layer.rope(keys.transposed(0, 2, 1, 3), offset: offset)
        var rawV = layer.v(xNorm)
        if let vA = basis?.vA, let vB = head?.vB, let scale = head?.scale {
            rawV = rawV + (scale * matmul(matmul(xNorm.asType(.float32), vA.asType(.float32)), vB.asType(.float32))).asType(rawV.dtype)
        }
        let values = rawV.reshaped(1, suffixLen, layer.kvHeads, layer.headDim).transposed(0, 2, 1, 3)
        var queries = layer.q(xNorm).reshaped(1, suffixLen, layer.attentionHeads, layer.headDim)
        if let qNorm = layer.qNorm { queries = qNorm(queries) }
        queries = layer.rope(queries.transposed(0, 2, 1, 3), offset: offset)
        let allK = concatenated([prefixKV.keys, keys], axis: 2)
        let allV = concatenated([prefixKV.values, values], axis: 2)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = suffixLen == 1 ? .none : .causal
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: allK, values: allV, scale: pow(Float(layer.headDim), -0.5), mask: mask)
        let mid = hidden + layer.o(attended.transposed(0, 2, 1, 3).reshaped(1, suffixLen, -1))
        return (mid + layer.mlp(layer.postNorm(mid)), SharedALoRAKVSlice(keys: keys, values: values))
    }
}
