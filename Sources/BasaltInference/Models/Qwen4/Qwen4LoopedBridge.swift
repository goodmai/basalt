import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Qwen4LoopBridgeConfig: Sendable, Equatable, Codable {
    public let coreStart: Int
    public let coreEnd: Int
    public let numPasses: Int
    public var maxPasses: Int = 8
    public var maxTrainedPasses: Int = 3
    public var hcCount: Int = 4
    public var hiddenSize: Int
    public var mixerLayers: [Int]
    public var mixerSource: String = "core_exit"
    public var sHatMode: String = "rms_match"
    public var deltaRMSMatch: Bool = true
    public var sushiCompat: Bool = false
    public var loopCDOmega: Float = 0.0
    public var loopCDRef: String = "first"
    public var loopCDRmsMode: String = "per_stream"
    public var loopCDRmsMatch: Bool = true
    public var loopCDThinking: Bool = false
    public var isDualCoda: Bool = false
    public var codaSelection: String = "universal"
    public var loraRank: Int = 0
    public var codaLoraRank: Int = 0
    public var gateLoraRank: Int = 0
    public var codaGateLoraRank: Int = 0
    public var shareQSAMode: Int = 0
    public var shareQSAIds: Bool = false
    public var prefillTailTokens: Int = 0
    public var adaptiveThinkDepth: Bool = false
    public var thinkStartTokenId: Int32? = nil
    public var thinkEndTokenId: Int32? = nil

    public static let recommendedLoopCDOmega: Float = 0.15

    public init(
        coreStart: Int,
        coreEnd: Int,
        numPasses: Int,
        hiddenSize: Int,
        mixerLayers: [Int],
        hcCount: Int = 4
    ) {
        self.coreStart = coreStart
        self.coreEnd = coreEnd
        self.numPasses = numPasses
        self.hiddenSize = hiddenSize
        self.mixerLayers = mixerLayers
        self.hcCount = hcCount
        self.maxPasses = max(numPasses, 8)
        self.maxTrainedPasses = numPasses
    }

    public func passIndices(pass passIdx: Int, slotCount: Int) -> (pEff: Int, rEff: Int) {
        let cap = min(max(0, slotCount - 1), max(0, maxTrainedPasses - 2))
        let pRaw = max(0, passIdx - 1)
        let rRaw = max(0, numPasses - 1 - passIdx)
        return (min(pRaw, cap), min(rRaw, cap))
    }

    public func validated(
        numLayers: Int,
        modelHCCount: Int,
        modelHiddenSize: Int,
        pleLayerIndices: [Int]
    ) throws(BasaltError) {
        guard coreStart > 0, coreStart < coreEnd, coreEnd <= numLayers else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: invalid core range \(coreStart)..<\(coreEnd) for \(numLayers)-layer model"
            )
        }
        guard numPasses >= 1 else {
            throw .invalidRequestStructure(details: "looped_qwen4: num_passes must be >= 1, got \(numPasses)")
        }
        guard hcCount == modelHCCount, hiddenSize == modelHiddenSize else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: expects hc_count=\(hcCount) hidden_size=\(hiddenSize), model has \(modelHCCount)x\(modelHiddenSize)"
            )
        }
        guard mixerLayers.allSatisfy({ $0 >= coreStart && $0 < coreEnd }) else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: mixer_layers \(mixerLayers) must fall within \(coreStart)..<\(coreEnd)"
            )
        }
        guard pleLayerIndices.allSatisfy({ $0 < coreStart }) else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: PLE layers \(pleLayerIndices) must reside in prelude 0..<\(coreStart)"
            )
        }
        guard (0 ... 2).contains(shareQSAMode) else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: shareQSAMode must be 0, 1, or 2, got \(shareQSAMode)"
            )
        }
        guard prefillTailTokens >= 0 else {
            throw .invalidRequestStructure(
                details: "looped_qwen4: prefillTailTokens must be >= 0, got \(prefillTailTokens)"
            )
        }
    }
}

public struct Qwen4LoopBridge: Sendable {
    public struct WorkspacePass: Sendable {
        public let gsTanh: MaterializedArray
        public let gmEff: MaterializedArray
    }

    public struct MixerPass: Sendable {
        public let onePlusDKappa: MaterializedArray
        public let gammaEff: MaterializedArray
    }

    public struct MixerLayer: Sendable {
        public let normWeight: MaterializedArray
        public let mixAT: MaterializedArray
        public let mixBT: MaterializedArray
        public let passes: [Int: MixerPass]
    }

    public struct DualCodaMixer: Sendable {
        public let normWeight: MaterializedArray
        public let mixAT: MaterializedArray
        public let mixBT: MaterializedArray
        public let gateSig: MaterializedArray
    }

    public enum LoRATarget: Int, Sendable, Hashable {
        case gdnQKV = 0
        case gdnZ = 1
        case gdnA = 2
        case gdnB = 3
        case gdnOut = 4
        case qsaQ = 5
        case qsaK = 6
        case qsaV = 7
        case qsaO = 8
        case moeGate = 9
        case shGate = 10
        case shUp = 11
        case shDown = 12
        case dualAttn = 13
        case dualMLP = 14
    }

    public struct LoRAHookKey: Sendable, Hashable {
        public let pass: Int
        public let layer: Int
        public let target: LoRATarget

        public init(pass: Int, layer: Int, target: LoRATarget) {
            self.pass = pass
            self.layer = layer
            self.target = target
        }
    }

    public struct LoRAHook: Sendable {
        public let a: MaterializedArray
        public let bEff: MaterializedArray
        public let codaOmega: Float?

        public init(a: MaterializedArray, bEff: MaterializedArray, codaOmega: Float? = nil) {
            self.a = a
            self.bEff = bEff
            self.codaOmega = codaOmega
        }
    }

    public let config: Qwen4LoopBridgeConfig
    public let normSWeight: MaterializedArray
    public let normAWeight: MaterializedArray
    public let entryAT: MaterializedArray
    public let entryBT: MaterializedArray
    public let workspacePasses: [Int: WorkspacePass]
    public let mixers: [Int: MixerLayer]
    public internal(set) var isDualCoda: Bool = false
    public internal(set) var dualMixers: [Int: DualCodaMixer] = [:]
    public internal(set) var loraHooks: [LoRAHookKey: LoRAHook] = [:]

    public struct WorkspaceEntryWeights {
        public let normSWeight: MaterializedArray
        public let normAWeight: MaterializedArray
        public let entryAT: MaterializedArray
        public let entryBT: MaterializedArray

        public init(
            normSWeight: MaterializedArray,
            normAWeight: MaterializedArray,
            entryAT: MaterializedArray,
            entryBT: MaterializedArray
        ) {
            self.normSWeight = normSWeight
            self.normAWeight = normAWeight
            self.entryAT = entryAT
            self.entryBT = entryBT
        }
    }

    public init(
        config: Qwen4LoopBridgeConfig,
        entry: WorkspaceEntryWeights,
        workspacePasses: [Int: WorkspacePass],
        mixers: [Int: MixerLayer]
    ) {
        self.config = config
        self.normSWeight = entry.normSWeight
        self.normAWeight = entry.normAWeight
        self.entryAT = entry.entryAT
        self.entryBT = entry.entryBT
        self.workspacePasses = workspacePasses
        self.mixers = mixers
    }

    public init(
        config: Qwen4LoopBridgeConfig,
        dualMixers: [Int: DualCodaMixer],
        loraHooks: [LoRAHookKey: LoRAHook]
    ) {
        let empty = MLX.materialize(MLXArray.zeros([1], dtype: .float32))
        self.config = config
        self.normSWeight = empty
        self.normAWeight = empty
        self.entryAT = empty
        self.entryBT = empty
        self.workspacePasses = [:]
        self.mixers = [:]
        self.isDualCoda = true
        self.dualMixers = dualMixers
        self.loraHooks = loraHooks
    }

    public var isLayerTapMixer: Bool { config.mixerSource == "layer_tap" }
}

extension Qwen4LoopBridge {
    public func hasBlockLoRA(pass: Int, layer: Int) -> Bool {
        loraHooks[LoRAHookKey(pass: pass, layer: layer, target: .dualAttn)] != nil
            || loraHooks[LoRAHookKey(pass: pass, layer: layer, target: .dualMLP)] != nil
    }

    public func applyBlockLoRA(
        pass: Int,
        layer: Int,
        target: LoRATarget,
        input: MLXArray,
        output: MLXArray,
        afterCloseFlags: MLXArray? = nil
    ) -> MLXArray {
        guard let hook = loraHooks[LoRAHookKey(pass: pass, layer: layer, target: target)] else {
            return output
        }
        let flags: MLXArray? = hook.codaOmega != nil ? afterCloseFlags : nil
        if let fused = Qwen4LoopMetalKernels.loraAddGPU(
            x: input, hook: hook, y: output, gateFlags: flags
        ) {
            return fused
        }
        let hidden = matmul(input.asType(.float32), hook.a.asType(.float32).transposed())
        let delta = matmul(hidden, hook.bEff.asType(.float32).transposed())
        let scaled: MLXArray
        if let flags, let omega = hook.codaOmega {
            let weights = MLX.where(flags.reshaped(-1, 1) .> 0.5, MLXArray(omega), MLXArray(Float(1.0)))
            scaled = delta.reshaped(-1, delta.dim(-1)) * weights
            return (output.asType(.float32) + scaled.reshaped(output.shape)).asType(output.dtype)
        }
        return (output.asType(.float32) + delta).asType(output.dtype)
    }

    public func applyWorkspaceEntry(pass: Int, anchor: MLXArray, previous: MLXArray) -> MLXArray {
        if isDualCoda { return anchor }
        guard let gates = workspacePasses[pass] else { return anchor }
        if !config.sushiCompat {
            let rmsMode = (config.sHatMode == "mul_ref_rms" ? 0 : 1) | (config.deltaRMSMatch ? 2 : 0)
            if let fused = Qwen4LoopMetalKernels.workspaceEntryV4GPU(
                bridge: self, anchor: anchor, previous: previous, gates: gates, rmsMode: rmsMode
            ) {
                return fused
            }
        }
        return applyWorkspaceEntryReference(pass: pass, anchor: anchor, previous: previous, gates: gates)
    }
}

extension Qwen4LoopBridge {
    func applyWorkspaceEntryReference(pass: Int, anchor: MLXArray, previous: MLXArray, gates: WorkspacePass) -> MLXArray {
        let prefix = Array(anchor.shape.dropLast())
        let streamShape = prefix + [config.hcCount, config.hiddenSize]
        let af = anchor.asType(.float32).reshaped(streamShape)
        let sf = previous.asType(.float32).reshaped(streamShape)
        let ns = Self.rmsNormOnePlus(sf, weight: normSWeight.asType(.float32))
        let na = Self.rmsNormOnePlus(af, weight: normAWeight.asType(.float32))
        let sHat: MLXArray
        if config.sHatMode == "mul_ref_rms" {
            let refRMS = sqrt((af * af).mean(axis: -1, keepDims: true) + Float(1e-6))
            sHat = ns * refRMS
        } else {
            sHat = Self.rmsMatch(ns, ref: af)
        }
        let flatDim = config.hcCount * config.hiddenSize
        let catIn = concatenated([ns.reshaped(prefix + [flatDim]), na.reshaped(prefix + [flatDim])], axis: -1)
            .asType(entryAT.dtype)
        let deltaFlat = matmul(matmul(catIn, entryAT.reshaped(entryAT.shape)), entryBT.reshaped(entryBT.shape))
        var delta4 = deltaFlat.asType(.float32).reshaped(streamShape)
        if config.deltaRMSMatch {
            delta4 = Self.rmsMatch(delta4, ref: af)
        }
        let gs = gates.gsTanh.asType(.float32)
        let gm = gates.gmEff.asType(.float32)
        let out4 = af + gs * (sHat - af) + gm * delta4
        return out4.reshaped(anchor.shape).asType(anchor.dtype)
    }

    public func applyMixer(pass: Int, layerIdx: Int, current: MLXArray, source: MLXArray) -> MLXArray {
        if isDualCoda, let dual = dualMixers[layerIdx] {
            if let fused = Qwen4LoopMetalKernels.dualCodaMixerGPU(
                current: current, source: source, dual: dual,
                hcCount: config.hcCount, hiddenSize: config.hiddenSize
            ) {
                return fused
            }
            return Self.applyDualCodaReference(current: current, source: source, dual: dual)
        }
        guard let mixer = mixers[layerIdx], let gates = mixer.passes[pass] else { return current }
        if !config.sushiCompat,
           let fused = Qwen4LoopMetalKernels.mixerV4GPU(
               bridge: self, current: current, source: source, mixer: mixer, gates: gates
           ) {
            return fused
        }
        return applyMixerReference(current: current, source: source, mixer: mixer, gates: gates)
    }

    static func applyDualCodaReference(current: MLXArray, source: MLXArray, dual: DualCodaMixer, eps: Float = 1e-6) -> MLXArray {
        let hcDim = dual.normWeight.size
        let reshapeBack = current.ndim >= 2 && dual.normWeight.ndim == 1 && current.dim(-1) * current.dim(-2) == hcDim
        let flatShape = Array(current.shape.dropLast(2)) + [hcDim]
        let cur = (reshapeBack ? current.reshaped(flatShape) : current).asType(.float32)
        let src = (reshapeBack ? source.reshaped(flatShape) : source).asType(.float32)
        let diff = src - cur
        let inv = rsqrt((diff * diff).mean(axis: -1, keepDims: true) + eps)
        let dn = diff * inv * (Float(1.0) + dual.normWeight.asType(.float32))
        let delta = matmul(silu(matmul(dn, dual.mixAT.asType(.float32))), dual.mixBT.asType(.float32))
        let out = cur + dual.gateSig.asType(.float32) * delta
        return (reshapeBack ? out.reshaped(current.shape) : out).asType(current.dtype)
    }

    func applyMixerReference(current: MLXArray, source: MLXArray, mixer: MixerLayer, gates: MixerPass) -> MLXArray {
        let prefix = Array(current.shape.dropLast())
        let streamShape = prefix + [config.hcCount, config.hiddenSize]
        let flatDim = config.hcCount * config.hiddenSize
        let m4 = source.asType(.float32).reshaped(streamShape)
        let uFlat = Self.rmsNormOnePlus(m4, weight: mixer.normWeight.asType(.float32))
            .reshaped(prefix + [flatDim])
            .asType(mixer.mixAT.dtype)
        let deltaFlat = matmul(
            matmul(uFlat, mixer.mixAT.reshaped(mixer.mixAT.shape)),
            mixer.mixBT.reshaped(mixer.mixBT.shape)
        )
        var delta4 = deltaFlat.asType(.float32).reshaped(streamShape)
        let x4 = current.asType(.float32).reshaped(streamShape)
        if config.deltaRMSMatch {
            delta4 = Self.rmsMatch(delta4, ref: x4)
        }
        let out4 = gates.onePlusDKappa.asType(.float32) * x4 + gates.gammaEff.asType(.float32) * delta4
        return out4.reshaped(current.shape).asType(current.dtype)
    }

    public func applyLoopCD(
        finalState: MLXArray,
        firstPass: MLXArray,
        penultimatePass: MLXArray,
        omegaPerToken: [Float]? = nil,
        omegaOverride: Float? = nil
    ) -> MLXArray {
        let omega = omegaOverride ?? config.loopCDOmega
        let hasPerTok = omegaPerToken?.contains(where: { $0 != 0.0 }) == true
        guard (omega != 0.0 || hasPerTok), config.numPasses >= 2 else { return finalState }
        let ref = config.loopCDRef == "first" ? firstPass : penultimatePass
        let flatDim = config.hcCount * config.hiddenSize
        let nTok = finalState.size / max(1, flatDim)
        if config.loopCDRmsMode != "global", config.loopCDRmsMatch, nTok > 0, nTok * flatDim == finalState.size {
            let weights = omegaPerToken ?? [Float](repeating: omega, count: nTok)
            if weights.count == nTok,
               let fused = Qwen4LoopMetalKernels.loopCDHiddenPerTokGPU(
                   current: finalState, reference: ref,
                   omegaPerToken: MLXArray(weights),
                   hcCount: config.hcCount, hiddenSize: config.hiddenSize
               ) {
                return fused
            }
        }
        return applyLoopCDReference(
            finalState: finalState, ref: ref, omega: omega, omegaPerToken: omegaPerToken
        )
    }
}

extension Qwen4LoopBridge {
    func applyLoopCDReference(
        finalState: MLXArray,
        ref: MLXArray,
        omega: Float,
        omegaPerToken: [Float]? = nil
    ) -> MLXArray {
        let omegaArray: MLXArray
        if let omegaPerToken, omegaPerToken.count == finalState.dim(1) {
            omegaArray = MLXArray(omegaPerToken).reshaped(1, omegaPerToken.count, 1)
        } else {
            omegaArray = MLXArray(omega)
        }
        if config.loopCDRmsMode == "global" {
            let mf = finalState.asType(.float32)
            let rf = ref.asType(.float32)
            let shifted = mf + omegaArray * (mf - rf)
            let res = config.loopCDRmsMatch ? Self.rmsMatch(shifted, ref: mf) : shifted
            return res.asType(finalState.dtype)
        }
        let streamShape = Array(finalState.shape.dropLast()) + [config.hcCount, config.hiddenSize]
        let mf4 = finalState.asType(.float32).reshaped(streamShape)
        let rf4 = ref.asType(.float32).reshaped(streamShape)
        let streamOmega = omegaPerToken != nil ? omegaArray.expandedDimensions(axis: -1) : omegaArray
        let shifted4 = mf4 + streamOmega * (mf4 - rf4)
        let res4 = config.loopCDRmsMatch ? Self.rmsMatch(shifted4, ref: mf4) : shifted4
        return res4.reshaped(finalState.shape).asType(finalState.dtype)
    }

    private static func rmsNormOnePlus(_ x4: MLXArray, weight: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let inv = rsqrt((x4 * x4).mean(axis: -1, keepDims: true) + eps)
        return x4 * inv * (Float(1.0) + weight)
    }

    private static func rmsMatch(_ src: MLXArray, ref: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let sRMS = sqrt((src * src).mean(axis: -1, keepDims: true) + eps)
        let rRMS = sqrt((ref * ref).mean(axis: -1, keepDims: true) + eps)
        return src * (rRMS / sRMS)
    }
}

package protocol Qwen4LoopedBridgeHost: AnyObject {
    var loopBaseConfiguration: Qwen4ExpConfiguration { get }
    func setLoopBridge(_ bridge: Qwen4LoopBridge?) throws(BasaltError)
}

extension Qwen4ExpTextModel {
    func firstPassCacheIndex(forLayer layerIdx: Int) -> Int {
        guard let bridge = loopBridge, bridge.config.numPasses > 1 else { return layerIdx }
        let coreCount = bridge.config.coreEnd - bridge.config.coreStart
        return layerIdx < bridge.config.coreEnd
            ? layerIdx
            : layerIdx + (bridge.config.numPasses - 1) * coreCount
    }

    func loopedLayerCaches(bridge: Qwen4LoopBridge) -> [any KVCache] {
        let coreStart = bridge.config.coreStart
        let coreEnd = bridge.config.coreEnd
        let shareMode = bridge.config.shareQSAMode
        func makeCache(_ idx: Int) -> any KVCache {
            layers[idx].isLinear
                ? Qwen4GDNCache()
                : Qwen4QSACache(compressRatio: configuration.base.indexerCompressRatio)
        }
        var caches: [any KVCache] = (0 ..< coreStart).map(makeCache)
        var pass0QSA: [Int: any KVCache] = [:]
        var pass1QSA: [Int: any KVCache] = [:]
        for pass in 0 ..< bridge.config.numPasses {
            for idx in coreStart ..< coreEnd {
                if !layers[idx].isLinear {
                    if shareMode == 1, pass >= 1, let shared = pass0QSA[idx] {
                        caches.append(shared)
                        continue
                    }
                    if shareMode == 2, pass >= 2, let shared = pass1QSA[idx] {
                        caches.append(shared)
                        continue
                    }
                }
                let created = makeCache(idx)
                if !layers[idx].isLinear {
                    if pass == 0 { pass0QSA[idx] = created }
                    if pass == 1 { pass1QSA[idx] = created }
                }
                caches.append(created)
            }
        }
        caches.append(contentsOf: (coreEnd ..< layers.count).map(makeCache))
        return caches
    }

    struct LoopedForwardInputs {
        let cos: MLXArray
        let sin: MLXArray
        let tokenIds: MLXArray?
        let dtype: DType
        let cache: [KVCache]?
        let probe: (any ForwardProbe)?
        var loopRequest: LoopedRequestConfig? = nil
        var prefillPassOverride: Int? = nil
    }

    func forwardLooped(
        _ bridge: Qwen4LoopBridge,
        initialHyper: MLXArray,
        inputs: LoopedForwardInputs
    ) -> MLXArray {
        if bridge.config.usesWave8LoopFeatures || bridge.isDualCoda || !bridge.loraHooks.isEmpty
            || inputs.loopRequest != nil || Qwen4LoopRequestContext.current != nil || inputs.prefillPassOverride != nil {
            return forwardLoopedWave8(bridge, initialHyper: initialHyper, inputs: inputs)
        }
        let cfg = bridge.config
        let coreCount = cfg.coreEnd - cfg.coreStart
        var hyper = runRange(0 ..< cfg.coreStart, slotOffset: 0, hyper: initialHyper, inputs: inputs, useTokens: true)
        let anchor = hyper
        var prevTaps: [Int: MLXArray] = [:]
        for offset in 0 ..< coreCount {
            let lid = cfg.coreStart + offset
            if bridge.isLayerTapMixer { prevTaps[lid] = hyper }
            hyper = stepLoopedLayer(lid, slot: lid, hyper: hyper, inputs: inputs, useTokens: false)
        }
        let s0 = hyper
        var (sPrev, sPenultimate) = (hyper, hyper)
        for pass in 1 ..< cfg.numPasses {
            sPenultimate = sPrev
            (hyper, prevTaps) = runLoopPass(
                pass,
                bridge: bridge,
                anchor: anchor,
                sPrev: sPrev,
                prevTaps: prevTaps,
                inputs: inputs
            )
            sPrev = hyper
        }
        hyper = bridge.applyLoopCD(finalState: sPrev, firstPass: s0, penultimatePass: sPenultimate)
        let codaBase = cfg.coreStart + cfg.numPasses * coreCount
        return runRange(cfg.coreEnd ..< layers.count, slotOffset: codaBase - cfg.coreEnd, hyper: hyper, inputs: inputs, useTokens: false)
    }

    private func runLoopPass(
        _ pass: Int,
        bridge: Qwen4LoopBridge,
        anchor: MLXArray,
        sPrev: MLXArray,
        prevTaps: [Int: MLXArray],
        inputs: LoopedForwardInputs
    ) -> (MLXArray, [Int: MLXArray]) {
        let cfg = bridge.config
        let coreCount = cfg.coreEnd - cfg.coreStart
        var hyper = bridge.applyWorkspaceEntry(pass: pass, anchor: anchor, previous: sPrev)
        var nextTaps: [Int: MLXArray] = [:]
        let passBase = cfg.coreStart + pass * coreCount
        for offset in 0 ..< coreCount {
            let lid = cfg.coreStart + offset
            if bridge.isLayerTapMixer { nextTaps[lid] = hyper }
            let mSource = (bridge.isLayerTapMixer ? prevTaps[lid] : nil) ?? sPrev
            hyper = bridge.applyMixer(pass: pass, layerIdx: lid, current: hyper, source: mSource)
            hyper = stepLoopedLayer(lid, slot: passBase + offset, hyper: hyper, inputs: inputs, useTokens: false)
        }
        return (hyper, nextTaps)
    }

    private func runRange(
        _ range: Range<Int>,
        slotOffset: Int,
        hyper: MLXArray,
        inputs: LoopedForwardInputs,
        useTokens: Bool
    ) -> MLXArray {
        var state = hyper
        for lid in range {
            state = stepLoopedLayer(lid, slot: lid + slotOffset, hyper: state, inputs: inputs, useTokens: useTokens)
        }
        return state
    }

    private func stepLoopedLayer(
        _ layerIdx: Int,
        slot: Int,
        hyper: MLXArray,
        inputs: LoopedForwardInputs,
        useTokens: Bool
    ) -> MLXArray {
        let layerCache = inputs.cache.flatMap { slot < $0.count ? $0[slot] : nil }
        let out = layers[layerIdx](
            hyper,
            cos: inputs.cos,
            sin: inputs.sin,
            tokenIds: useTokens ? inputs.tokenIds : nil,
            cache: layerCache,
            probe: inputs.probe
        )
        return inputs.probe?.residual(layer: layerIdx, out) ?? out
    }
}
