import Foundation
import MLX

private struct Raon1QuantSpec {
    let groupSize: Int
    let bits: Int
    let mode: QuantizationMode
}

private struct Raon1ExpertProjection {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray?
    let globalScale: MLXArray?
}

extension Raon1Configuration {
    package func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = canonicalizeAndFilter(weights)
        let denseDType = Self.preferredFloatDType(in: out)
        for layerIdx in 0 ..< numHiddenLayers {
            let prefix = "model.layers.\(layerIdx)"
            if isRDALayer(layerIdx) {
                sanitizeRDAConv(&out, prefix: "\(prefix).self_attn")
            }
            if isMLALayer(layerIdx) {
                sanitizeMLAKVBProj(&out, prefix: "\(prefix).self_attn", denseDType: denseDType)
            }
            if isMoELayer(layerIdx) {
                remapSwitchMLP(&out, prefix: "\(prefix).moe")
                stackMoEExperts(&out, prefix: "\(prefix).moe.experts", denseDType: denseDType)
                mergeMoEGateUp(&out, prefix: "\(prefix).moe.experts")
            }
        }
        dequantizeRemainingMXFP8(&out, dtype: denseDType)
        return out
    }

    private func canonicalizeAndFilter(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, rawValue) in weights {
            guard !shouldDrop(rawKey) else { continue }
            let key = Self.canonicalKey(rawKey)
            if let idx = Self.layerIndex(from: key), key == "model.layers.\(idx).moe.reasoning_effort_steering" {
                guard isSteeringLayer(idx) else { continue }
                out[key] = rawValue.dtype == .float32 ? rawValue : rawValue.asType(.float32)
            } else if key.hasSuffix(".res.eta") {
                out[key] = rawValue.dtype == .float32 ? rawValue : rawValue.asType(.float32)
            } else {
                out[key] = rawValue
            }
        }
        return out
    }

    private func shouldDrop(_ key: String) -> Bool {
        if tieWordEmbeddings && key.hasPrefix("lm_head.") {
            return true
        }
        if key.contains("rotary_emb.inv_freq") || Self.isMTPKey(key) {
            return true
        }
        if let idx = Self.layerIndex(from: key), idx >= numHiddenLayers {
            return true
        }
        return false
    }

    private static func isMTPKey(_ key: String) -> Bool {
        key.hasPrefix("mtp.")
            || key.contains(".mtp.")
            || key.hasPrefix("mtp_")
            || key.contains(".mtp_")
            || key.contains("nextn_predict")
    }

    private static func layerIndex(from key: String) -> Int? {
        let parts = key.split(separator: ".", maxSplits: 3)
        guard parts.count >= 3, parts[0] == "model", parts[1] == "layers" else { return nil }
        return Int(parts[2])
    }

    private static func canonicalKey(_ key: String) -> String {
        var mapped = key
            .replacingOccurrences(of: ".self_attn_mhc.", with: ".self_attn_raon_mhc.")
            .replacingOccurrences(of: ".mlp_mhc.", with: ".mlp_raon_mhc.")
            .replacingOccurrences(of: ".block_sparse_moe.reasoning_effort_steering", with: ".moe.reasoning_effort_steering")
        let bareSuffixes = [
            "per_layer_inputs.table",
            "per_layer_inputs.embedding_projection",
            "per_layer_input_gate.gate",
            "per_layer_input_gate.projection",
        ]
        if bareSuffixes.contains(where: { mapped.hasSuffix($0) }) {
            mapped += ".weight"
        }
        return mapped
    }
}

extension Raon1Configuration {
    private func sanitizeRDAConv(_ out: inout [String: MLXArray], prefix: String) {
        let convKeys = ["q", "k", "v"].map { "\(prefix).\($0)_conv1d.weight" }
        if convKeys.allSatisfy({ out[$0] != nil }) {
            let parts = convKeys.compactMap { out.removeValue(forKey: $0) }.map {
                normalizeConvWeight($0, kernelSize: rdaConfig.convKernelSize)
            }
            out["\(prefix).qkv_conv1d.weight"] = concatenated(parts, axis: 0)
        }
        let mergedKey = "\(prefix).qkv_conv1d.weight"
        if let weight = out[mergedKey] {
            out[mergedKey] = normalizeConvWeight(weight, kernelSize: rdaConfig.convKernelSize)
        }
    }

    private func normalizeConvWeight(_ weight: MLXArray, kernelSize: Int) -> MLXArray {
        if weight.ndim == 2 {
            return weight.expandedDimensions(axis: -1)
        }
        if weight.ndim == 3 && weight.dim(1) == 1 && weight.dim(2) == kernelSize && kernelSize != 1 {
            return weight.swappedAxes(1, 2)
        }
        return weight
    }

    private func sanitizeMLAKVBProj(_ out: inout [String: MLXArray], prefix: String, denseDType: DType) {
        let kvbPath = "\(prefix).kv_b_proj"
        guard let rawWeight = out.removeValue(forKey: "\(kvbPath).weight") else { return }
        let scales = out.removeValue(forKey: "\(kvbPath).scales")
        let biases = out.removeValue(forKey: "\(kvbPath).biases")
        let globalScale = out.removeValue(forKey: "\(kvbPath).global_scale")
        let scaleInv = out.removeValue(forKey: "\(kvbPath).weight_scale_inv")
        let quant = scales.map {
            inferQuantSpec(packedWeight: rawWeight, scales: $0, hasBiases: biases != nil, inDim: kvLoraRank)
        }
        var dense = rawWeight
        if let scaleInv,
           let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(
               rawWeight, scaleInv: scaleInv, blockSize: hfMXFP8BlockSize, dtype: denseDType
           ) {
            dense = decoded
        } else if let scales, let quant {
            let deqDType: DType = scales.dtype.isFloatingPoint ? scales.dtype : .float32
            dense = dequantized(
                rawWeight, scales: scales, biases: biases,
                groupSize: quant.groupSize, bits: quant.bits, mode: quant.mode, dtype: deqDType
            )
            if let globalScale {
                let rawGS = (globalScale.ndim == 1 && globalScale.dim(0) == dense.dim(0) && dense.dim(0) > 1)
                    ? globalScale.asType(.float32).expandedDimensions(axis: -1)
                    : globalScale.asType(.float32)
                let factor = isDirectGlobalScaled(kvbPath) ? rawGS : (rawGS / Float(448 * 6))
                dense = (dense.asType(.float32) * factor).asType(dense.dtype)
            }
        }
        let reshaped = dense.reshaped(numAttentionHeads, qkNopeHeadDim + vHeadDim, kvLoraRank)
        let wk = contiguous(reshaped[0..., ..<qkNopeHeadDim, 0...].swappedAxes(-1, -2))
        let wv = contiguous(reshaped[0..., qkNopeHeadDim..., 0...])
        storeProjectedMLAPair(&out, prefix: prefix, wk: wk, wv: wv, quant: quant)
    }

    private func storeProjectedMLAPair(
        _ out: inout [String: MLXArray],
        prefix: String,
        wk: MLXArray,
        wv: MLXArray,
        quant: Raon1QuantSpec?
    ) {
        guard let quant else {
            out["\(prefix).embed_q.weight"] = wk
            out["\(prefix).unembed_out.weight"] = wv
            return
        }
        if quant.mode == .nvfp4 {
            let (qWk, sWk, gWk) = WeightConverter.quantizedNVFP4(wk)
            let (qWv, sWv, gWv) = WeightConverter.quantizedNVFP4(wv)
            out["\(prefix).embed_q.weight"] = qWk
            out["\(prefix).embed_q.scales"] = sWk
            out["\(prefix).embed_q.global_scale"] = gWk
            out["\(prefix).unembed_out.weight"] = qWv
            out["\(prefix).unembed_out.scales"] = sWv
            out["\(prefix).unembed_out.global_scale"] = gWv
            return
        }
        let (qWk, sWk, bWk) = MLX.quantized(wk, groupSize: quant.groupSize, bits: quant.bits, mode: quant.mode)
        let (qWv, sWv, bWv) = MLX.quantized(wv, groupSize: quant.groupSize, bits: quant.bits, mode: quant.mode)
        out["\(prefix).embed_q.weight"] = qWk
        out["\(prefix).embed_q.scales"] = sWk
        if let bWk { out["\(prefix).embed_q.biases"] = bWk }
        out["\(prefix).unembed_out.weight"] = qWv
        out["\(prefix).unembed_out.scales"] = sWv
        if let bWv { out["\(prefix).unembed_out.biases"] = bWv }
    }

    private func isDirectGlobalScaled(_ path: String) -> Bool {
        let stripped = path.hasPrefix("model.") ? String(path.dropFirst("model.".count)) : "model.\(path)"
        return raonGlobalScaledLinears.contains(path) || raonGlobalScaledLinears.contains(stripped)
    }

    private func inferQuantSpec(
        packedWeight: MLXArray, scales: MLXArray, hasBiases: Bool, inDim: Int
    ) -> Raon1QuantSpec {
        let bits = max(1, (packedWeight.dim(-1) * 32) / max(inDim, 1))
        let groupSize = max(1, inDim / max(scales.dim(-1), 1))
        let mode: QuantizationMode
        if hasBiases {
            mode = .affine
        } else if bits == 4 && groupSize == 16 {
            mode = .nvfp4
        } else if bits == 4 {
            mode = .mxfp4
        } else {
            mode = .mxfp8
        }
        return Raon1QuantSpec(groupSize: groupSize, bits: bits, mode: mode)
    }
}

extension Raon1Configuration {
    private static func preferredFloatDType(in weights: [String: MLXArray]) -> DType {
        if let embed = weights["model.embed_tokens.weight"], embed.dtype.isFloatingPoint {
            return embed.dtype
        }
        for value in weights.values where value.dtype.isFloatingPoint {
            return value.dtype
        }
        return .bfloat16
    }

    private func dequantizeRemainingMXFP8(_ out: inout [String: MLXArray], dtype: DType) {
        for key in Array(out.keys) where key.hasSuffix(".weight_scale_inv") {
            guard let scaleInv = out.removeValue(forKey: key) else { continue }
            let weightKey = String(key.dropLast(".weight_scale_inv".count)) + ".weight"
            if let weight = out[weightKey],
               let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(
                   weight, scaleInv: scaleInv, blockSize: hfMXFP8BlockSize, dtype: dtype
               ) {
                out[weightKey] = decoded
            }
        }
    }

    private func remapSwitchMLP(_ out: inout [String: MLXArray], prefix: String) {
        let switchPrefix = "\(prefix).switch_mlp."
        let expertsPrefix = "\(prefix).experts."
        for key in Array(out.keys) where key.hasPrefix(switchPrefix) {
            let suffix = String(key.dropFirst(switchPrefix.count))
            if let value = out.removeValue(forKey: key), out["\(expertsPrefix)\(suffix)"] == nil {
                out["\(expertsPrefix)\(suffix)"] = value
            }
        }
    }

    private func stackMoEExperts(_ out: inout [String: MLXArray], prefix: String, denseDType: DType) {
        guard let count = numExperts, count > 0 else { return }
        for proj in ["gate_proj", "up_proj", "down_proj", "gate_up"] {
            if out["\(prefix).0.\(proj).weight_scale_inv"] != nil {
                stackHFMXFP8Expert(&out, prefix: prefix, proj: proj, count: count, denseDType: denseDType)
                continue
            }
            for part in ["weight", "scales", "biases", "global_scale"] {
                guard out["\(prefix).0.\(proj).\(part)"] != nil else { continue }
                let keys = (0 ..< count).map { "\(prefix).\($0).\(proj).\(part)" }
                guard keys.allSatisfy({ out[$0] != nil }) else { continue }
                let rawSlices = keys.compactMap { out.removeValue(forKey: $0) }
                let slices = part == "global_scale"
                    ? rawSlices.map { $0.ndim == 1 && $0.dim(0) == 1 ? $0.squeezed(axis: 0) : $0 }
                    : rawSlices
                out["\(prefix).\(proj).\(part)"] = MLX.stacked(slices)
            }
        }
    }

    private func stackHFMXFP8Expert(
        _ out: inout [String: MLXArray],
        prefix: String,
        proj: String,
        count: Int,
        denseDType: DType
    ) {
        let wKeys = (0 ..< count).map { "\(prefix).\($0).\(proj).weight" }
        let sKeys = (0 ..< count).map { "\(prefix).\($0).\(proj).weight_scale_inv" }
        guard wKeys.allSatisfy({ out[$0] != nil }), sKeys.allSatisfy({ out[$0] != nil }) else { return }
        var slices: [MLXArray] = []
        slices.reserveCapacity(count)
        for idx in 0 ..< count {
            guard let w = out[wKeys[idx]],
                  let sInv = out[sKeys[idx]],
                  let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(
                      w, scaleInv: sInv, blockSize: hfMXFP8BlockSize, dtype: denseDType
                  )
            else {
                return
            }
            out.removeValue(forKey: wKeys[idx])
            out.removeValue(forKey: sKeys[idx])
            slices.append(decoded)
        }
        out["\(prefix).\(proj).weight"] = MLX.stacked(slices)
    }

    private func mergeMoEGateUp(_ out: inout [String: MLXArray], prefix: String) {
        guard out["\(prefix).gate_up.weight"] == nil,
              out["\(prefix).up_proj.weight"] != nil,
              out["\(prefix).gate_proj.weight"] != nil,
              let upW = out.removeValue(forKey: "\(prefix).up_proj.weight"),
              let gateW = out.removeValue(forKey: "\(prefix).gate_proj.weight")
        else {
            return
        }
        let upS = out.removeValue(forKey: "\(prefix).up_proj.scales")
        let gateS = out.removeValue(forKey: "\(prefix).gate_proj.scales")
        let upB = out.removeValue(forKey: "\(prefix).up_proj.biases")
        let gateB = out.removeValue(forKey: "\(prefix).gate_proj.biases")
        let upGS = out.removeValue(forKey: "\(prefix).up_proj.global_scale")
        let gateGS = out.removeValue(forKey: "\(prefix).gate_proj.global_scale")
        guard let upS, let gateS else {
            let denseUp = upS.map {
                dequantizeExpert(upW, scales: $0, biases: upB, globalScale: upGS).asType(gateW.dtype)
            } ?? upW
            let denseGate = gateS.map {
                dequantizeExpert(gateW, scales: $0, biases: gateB, globalScale: gateGS).asType(upW.dtype)
            } ?? gateW
            out["\(prefix).gate_up.weight"] = concatenated([denseUp, denseGate], axis: 1)
            return
        }
        if (upGS == nil) == (gateGS == nil),
           (upGS.flatMap { gsU in gateGS.map { Self.arraysEqual(gsU, $0) } } ?? true),
           (upB == nil) == (gateB == nil)
        {
            out["\(prefix).gate_up.weight"] = concatenated([upW, gateW], axis: 1)
            out["\(prefix).gate_up.scales"] = concatenated([upS, gateS], axis: 1)
            if let upB, let gateB { out["\(prefix).gate_up.biases"] = concatenated([upB, gateB], axis: 1) }
            if let upGS { out["\(prefix).gate_up.global_scale"] = upGS }
            return
        }
        reconcileMismatchedGateUp(
            &out,
            prefix: prefix,
            up: Raon1ExpertProjection(weight: upW, scales: upS, biases: upB, globalScale: upGS),
            gate: Raon1ExpertProjection(weight: gateW, scales: gateS, biases: gateB, globalScale: gateGS)
        )
    }
}

extension Raon1Configuration {
    private func reconcileMismatchedGateUp(
        _ out: inout [String: MLXArray],
        prefix: String,
        up: Raon1ExpertProjection,
        gate: Raon1ExpertProjection
    ) {
        let spec = inferQuantSpec(
            packedWeight: up.weight, scales: up.scales, hasBiases: up.biases != nil, inDim: hiddenSize
        )
        let denseUp = dequantizeExpert(up.weight, scales: up.scales, biases: up.biases, globalScale: up.globalScale)
        let denseGate = dequantizeExpert(gate.weight, scales: gate.scales, biases: gate.biases, globalScale: gate.globalScale)
        let merged = concatenated([denseUp, denseGate], axis: 1)
        if spec.mode == .nvfp4 || up.globalScale != nil || gate.globalScale != nil {
            let (qW, qS, qGS) = WeightConverter.quantizedNVFP4(merged)
            out["\(prefix).gate_up.weight"] = qW
            out["\(prefix).gate_up.scales"] = qS
            out["\(prefix).gate_up.global_scale"] = qGS
            return
        }
        let (qW, qS, qB) = MLX.quantized(merged, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
        out["\(prefix).gate_up.weight"] = qW
        out["\(prefix).gate_up.scales"] = qS
        if let qB { out["\(prefix).gate_up.biases"] = qB }
    }

    private func dequantizeExpert(
        _ weight: MLXArray, scales: MLXArray, biases: MLXArray?, globalScale: MLXArray?
    ) -> MLXArray {
        let spec = inferQuantSpec(packedWeight: weight, scales: scales, hasBiases: biases != nil, inDim: hiddenSize)
        let outDType: DType = scales.dtype.isFloatingPoint ? scales.dtype : .float32
        let deq = dequantized(
            weight, scales: scales, biases: biases,
            groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode, dtype: outDType
        )
        guard let globalScale else { return deq }
        let scaled = globalScale.asType(.float32) / Float(448 * 6)
        let factor = (scaled.ndim == 1 && scaled.dim(0) == deq.dim(0))
            ? scaled.reshaped([-1, 1, 1])
            : scaled
        return (deq.asType(.float32) * factor).asType(deq.dtype)
    }

    private static func arraysEqual(_ lhs: MLXArray, _ rhs: MLXArray) -> Bool {
        guard lhs.shape == rhs.shape else { return false }
        return MLX.arrayEqual(lhs.asType(.float32), rhs.asType(.float32)).item(Bool.self)
    }
}
