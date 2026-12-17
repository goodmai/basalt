import BasaltCore
import Foundation
import MLX

struct Qwen4LoopVHeadTileSpec: Sendable, Equatable {
    let keyHeads: Int
    let valueHeads: Int
    let headDim: Int

    static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Qwen4LoopVHeadTileSpec? {
        guard environment["STRATA_METAL_LOOP_VHEAD_TILE"] == "1" else { return nil }
        let hk = Int(environment["STRATA_METAL_GDN_KEY_HEADS"] ?? "") ?? 16
        let hv = Int(environment["STRATA_METAL_GDN_VALUE_HEADS"] ?? "") ?? 32
        let dv = Int(environment["STRATA_METAL_GDN_HEAD_DIM"] ?? "") ?? 128
        guard hk > 0, hv > 0, hv % hk == 0, dv > 0 else { return nil }
        return Qwen4LoopVHeadTileSpec(keyHeads: hk, valueHeads: hv, headDim: dv)
    }
}

enum LoopedQwen4LoRABuilder {
    static func buildDualCodaBridge(
        config: Qwen4LoopBridgeConfig,
        raw: [String: MLXArray]
    ) throws(BasaltError) -> Qwen4LoopBridge {
        var dualMixers: [Int: Qwen4LoopBridge.DualCodaMixer] = [:]
        for lid in config.coreStart ..< config.coreEnd {
            let pfx = "mixers.\(lid)"
            let normW = try requireArray(raw, key: "\(pfx).norm.weight").asType(.float32)
            let mixA = try requireArray(raw, key: "\(pfx).mix_a.weight").asType(.float32).transposed()
            let mixB = try requireArray(raw, key: "\(pfx).mix_b.weight").asType(.float32).transposed()
            let gateRaw = try requireArray(raw, key: "\(pfx).gate.weight").asType(.float32)
            dualMixers[lid] = Qwen4LoopBridge.DualCodaMixer(
                normWeight: materialized(normW),
                mixAT: materialized(mixA),
                mixBT: materialized(mixB),
                gateSig: materialized(sigmoid(gateRaw))
            )
        }
        var hooks: [Qwen4LoopBridge.LoRAHookKey: Qwen4LoopBridge.LoRAHook] = [:]
        for pass in 1 ..< max(1, config.numPasses) {
            for lid in config.coreStart ..< config.coreEnd {
                let attnKey = Qwen4LoopBridge.LoRAHookKey(pass: pass, layer: lid, target: .dualAttn)
                let mlpKey = Qwen4LoopBridge.LoRAHookKey(pass: pass, layer: lid, target: .dualMLP)
                try appendDualPair(raw: raw, base: "core_lora.pass_\(pass).\(lid).attn", key: attnKey, codaOmega: nil, into: &hooks)
                try appendDualPair(raw: raw, base: "core_lora.pass_\(pass).\(lid).mlp", key: mlpKey, codaOmega: nil, into: &hooks)
            }
        }
        let cdVec = try requireArray(raw, key: "meta.cd_omega").asType(.float32)
        eval(cdVec)
        let cdValues = cdVec.asArray(Float.self).map { min(1.0, max(0.0, $0)) }
        for (offset, omega) in cdValues.enumerated() {
            let lid = config.coreEnd + offset
            let sel = config.codaSelection
            let attnKey = Qwen4LoopBridge.LoRAHookKey(pass: 0, layer: lid, target: .dualAttn)
            let mlpKey = Qwen4LoopBridge.LoRAHookKey(pass: 0, layer: lid, target: .dualMLP)
            try appendDualPair(raw: raw, base: "coda_lora.\(sel).\(lid).attn", key: attnKey, codaOmega: omega, into: &hooks)
            try appendDualPair(raw: raw, base: "coda_lora.\(sel).\(lid).mlp", key: mlpKey, codaOmega: omega, into: &hooks)
        }
        var resolvedConfig = config
        resolvedConfig.isDualCoda = true
        return Qwen4LoopBridge(
            config: resolvedConfig,
            dualMixers: dualMixers,
            loraHooks: hooks
        )
    }

    static func extractLoRAHooks(
        raw: [String: MLXArray],
        config: Qwen4LoopBridgeConfig,
        vheadTile: Qwen4LoopVHeadTileSpec? = Qwen4LoopVHeadTileSpec.fromEnvironment()
    ) throws(BasaltError) -> [Qwen4LoopBridge.LoRAHookKey: Qwen4LoopBridge.LoRAHook] {
        var hooks: [Qwen4LoopBridge.LoRAHookKey: Qwen4LoopBridge.LoRAHook] = [:]
        for key in raw.keys.sorted() {
            let pairInfo: (base: String, isTransposed: Bool)?
            if key.hasSuffix(".lora_b") {
                pairInfo = (String(key.dropLast(".lora_b".count)), false)
            } else if key.hasSuffix(".b_eff_t") {
                pairInfo = (String(key.dropLast(".b_eff_t".count)), true)
            } else {
                pairInfo = nil
            }
            guard let info = pairInfo else { continue }
            let aKey = info.isTransposed ? "\(info.base).a_t" : "\(info.base).lora_a"
            guard let aRaw = raw[aKey], let bRaw = raw[key] else {
                throw .invalidRequestStructure(details: "looped_qwen4: missing LoRA partner tensor '\(aKey)' for '\(key)'")
            }
            guard let parsed = parseLayerAndTarget(baseKey: info.base) else { continue }
            let aMat = info.isTransposed ? aRaw.transposed() : aRaw
            var bMat = info.isTransposed ? bRaw.transposed() : bRaw
            guard aMat.ndim == 2, bMat.ndim == 2, aMat.dim(0) == bMat.dim(1), aMat.dim(0) > 0 else {
                throw .invalidRequestStructure(details: "looped_qwen4: mismatched LoRA shapes for '\(info.base)'")
            }
            if let vheadTile, let tiled = applyVHeadTileIfNeeded(bMat, target: parsed.target, spec: vheadTile) {
                bMat = tiled
            }
            let passes = parsed.pass.map { [$0] } ?? Array(1 ..< max(2, config.numPasses))
            for pass in passes {
                hooks[Qwen4LoopBridge.LoRAHookKey(pass: pass, layer: parsed.layer, target: parsed.target)] = Qwen4LoopBridge.LoRAHook(
                    a: materialized(aMat),
                    bEff: materialized(bMat),
                    codaOmega: nil
                )
            }
        }
        return hooks
    }

    private static func appendDualPair(
        raw: [String: MLXArray],
        base: String,
        key: Qwen4LoopBridge.LoRAHookKey,
        codaOmega: Float?,
        into hooks: inout [Qwen4LoopBridge.LoRAHookKey: Qwen4LoopBridge.LoRAHook]
    ) throws(BasaltError) {
        let aKey = "\(base)_a.weight"
        let bKey = "\(base)_b.weight"
        guard let aRaw = raw[aKey], let bRaw = raw[bKey] else { return }
        guard aRaw.ndim == 2, bRaw.ndim == 2, aRaw.dim(0) == bRaw.dim(1), aRaw.dim(0) > 0 else {
            throw .invalidRequestStructure(details: "looped_qwen4: bad dual-coda LoRA shape for '\(base)'")
        }
        let bScaled = bRaw.asType(.float32) * Float(0.25)
        hooks[key] = Qwen4LoopBridge.LoRAHook(
            a: materialized(aRaw),
            bEff: materialized(bScaled),
            codaOmega: codaOmega
        )
    }

    private static func applyVHeadTileIfNeeded(
        _ bMat: MLXArray,
        target: Qwen4LoopBridge.LoRATarget,
        spec: Qwen4LoopVHeadTileSpec
    ) -> MLXArray? {
        let geom = Qwen4LoopVHeadTile.Geometry(keyHeads: spec.keyHeads, valueHeads: spec.valueHeads, headDim: spec.headDim)
        switch target {
        case .gdnZ:
            return Qwen4LoopVHeadTile.tileArray(bMat, byRows: true, row0: 0, geometry: geom)
        case .gdnA, .gdnB:
            return Qwen4LoopVHeadTile.tileArray(bMat, byRows: true, row0: 0, geometry: .init(keyHeads: spec.keyHeads, valueHeads: spec.valueHeads, headDim: 1))
        case .gdnQKV:
            let qkRows = bMat.dim(0) - spec.valueHeads * spec.headDim
            guard qkRows >= 0 else { return nil }
            return Qwen4LoopVHeadTile.tileArray(bMat, byRows: true, row0: qkRows, geometry: geom)
        default:
            return nil
        }
    }

    private static func parseLayerAndTarget(baseKey: String) -> (pass: Int?, layer: Int, target: Qwen4LoopBridge.LoRATarget)? {
        let targets: [(String, Qwen4LoopBridge.LoRATarget)] = [
            ("linear_attn.in_proj_qkv", .gdnQKV),
            ("linear_attn.in_proj_z", .gdnZ),
            ("linear_attn.in_proj_a", .gdnA),
            ("linear_attn.in_proj_b", .gdnB),
            ("linear_attn.out_proj", .gdnOut),
            ("self_attn.q_proj", .qsaQ),
            ("self_attn.k_proj", .qsaK),
            ("self_attn.v_proj", .qsaV),
            ("self_attn.o_proj", .qsaO),
            ("mlp.gate", .moeGate),
            ("mlp.gate_proj", .dualMLP),
            ("mlp.shared_expert.gate_proj", .shGate),
            ("mlp.shared_expert.up_proj", .shUp),
            ("mlp.shared_expert.down_proj", .shDown),
        ]
        guard let matched = targets.first(where: { baseKey.hasSuffix($0.0) }) else { return nil }
        let parts = baseKey.split(separator: ".")
        var passVal: Int?
        var layerVal: Int?
        for (idx, part) in parts.enumerated() {
            if part == "pass", idx + 1 < parts.count, let p = Int(parts[idx + 1]) {
                passVal = p
            } else if part == "layers", idx + 1 < parts.count, let l = Int(parts[idx + 1]) {
                layerVal = l
            }
        }
        guard let layerVal else { return nil }
        return (passVal, layerVal, matched.1)
    }

    private static func requireArray(_ raw: [String: MLXArray], key: String) throws(BasaltError) -> MLXArray {
        guard let arr = raw[key] else {
            throw .invalidRequestStructure(details: "looped_qwen4: missing tensor '\(key)'")
        }
        return arr
    }

    private static func materialized(_ array: MLXArray) -> MaterializedArray {
        let contiguousArr = contiguous(array)
        eval(contiguousArr)
        return MLX.materialize(contiguousArr)
    }
}
