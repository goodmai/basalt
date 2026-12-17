import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

extension Qwen4ExpMTPDraftModel {
    public func draftChainWithConfidence(
        target: any LanguageModel,
        input: MTPDraftInput,
        state: inout MTPDrafterState,
        sampler: any LogitSampler,
        minP: Float? = nil
    ) -> (tokens: [Int], probabilities: [Float]) {
        guard let qwen = target as? Qwen4ExpModel else { return ([], []) }
        for c in state.cache {
            (c as? Qwen4QSACache)?.resetCheckpoints(savingCurrent: true)
        }
        let maxSteps = max(1, input.blockSize - 1)
        let threshold = minP ?? draftMinP
        let (tokTensor, probTensor) = runCompiledOrChainedSteps(
            qwen: qwen,
            input: input,
            state: &state,
            maxSteps: maxSteps,
            sampler: sampler
        )
        eval(tokTensor, probTensor)
        let allTokens = tokTensor.asArray(Int32.self).map { Int($0) }
        let allProbs = probTensor.asArray(Float.self)
        var keptTokens: [Int] = []
        var keptProbs: [Float] = []
        keptTokens.reserveCapacity(maxSteps)
        keptProbs.reserveCapacity(maxSteps)
        for j in 0 ..< min(allTokens.count, allProbs.count) {
            keptTokens.append(allTokens[j])
            keptProbs.append(allProbs[j])
            if threshold > 0, allProbs[j] < threshold { break }
        }
        let dropped = maxSteps - keptTokens.count
        if dropped > 0, state.proposalAppended >= dropped {
            for layerCache in state.cache {
                _ = layerCache.trim(dropped)
            }
            state.proposalAppended -= dropped
            state.nextPosition -= dropped
        }
        return (keptTokens, keptProbs)
    }

    func runCompiledOrChainedSteps(
        qwen: Qwen4ExpModel,
        input: MTPDraftInput,
        state: inout MTPDrafterState,
        maxSteps: Int,
        sampler: any LogitSampler
    ) -> (tokens: MLXArray, probs: MLXArray) {
        var tokens: [MLXArray] = []
        var probs: [MLXArray] = []
        tokens.reserveCapacity(maxSteps)
        probs.reserveCapacity(maxSteps)
        var hidden = input.lastHidden
        if let seed = state.seedToken, let seedHidden = state.seedHidden {
            tokens.append(seed.reshaped(1))
            probs.append(MLXArray([Float(1.0)], [1]))
            hidden = seedHidden
            state.seedToken = nil
            state.seedHidden = nil
            state.proposalAppended = 0
        }
        var lastToken = tokens.last?.reshaped(1, 1) ?? input.lastToken.reshaped(1, 1)
        while tokens.count < maxSteps {
            let embeds = qwen.model.embedTokens(lastToken)
            let stepOut = forwardPredictor(inputsEmbeds: embeds, hiddenStates: hidden, cache: state.cache)
            state.proposalAppended += 1
            state.nextPosition += 1
            let tail = stepOut.normedHidden[0..., (-1)..., 0...]
            let picked = pickWithProb(tail, qwen: qwen, sampler: sampler)
            tokens.append(picked.token.reshaped(1))
            probs.append(picked.prob.reshaped(1))
            lastToken = picked.token.reshaped(1, 1)
            hidden = stepOut.nextHyper[0..., (-1)..., 0...]
        }
        let tokCat = tokens.count == 1 ? tokens[0] : concatenated(tokens, axis: 0)
        let probCat = probs.count == 1 ? probs[0] : concatenated(probs, axis: 0)
        return (tokCat, probCat)
    }

    func pickWithProb(
        _ hidden: MLXArray,
        qwen: Qwen4ExpModel,
        sampler: any LogitSampler
    ) -> (token: MLXArray, prob: MLXArray) {
        let logits: MLXArray
        let vocabMap: MLXArray?
        if let shortlist {
            logits = shortlist.shortlistLogits(hidden)[0..., -1, 0...]
            vocabMap = shortlist.shortlistToGlobalArray
        } else {
            logits = qwen.projectLogits(hidden)[0..., -1, 0...]
            vocabMap = nil
        }
        if sampler is ArgMaxSampler,
           let gpuPick = Qwen4ExpMTPChainKernels.pickTokenAndProb(logits: logits, vocabMap: vocabMap) {
            return gpuPick
        }
        let f32 = logits.asType(.float32)
        let localTok = sampler.sample(logits: f32).reshaped(1)
        let maxL = MLX.max(f32, axis: -1, keepDims: true)
        let exps = MLX.exp(f32 - maxL)
        let denom = MLX.sum(exps, axis: -1, keepDims: true)
        let localProb = takeAlong(exps / denom, localTok.reshaped(1, 1), axis: -1).reshaped(1)
        let globalTok = vocabMap.map { $0.take(localTok, axis: 0) } ?? localTok
        return (globalTok, localProb)
    }
}

extension Qwen4ExpMTPDraftModel {
    func sanitizeHyperWeights(_ rawWeights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(rawWeights.count)
        let hc = configuration.base.hcCount
        let lr = configuration.base.hcLowrank
        for (rawKey, value) in rawWeights {
            let key = rawKey.hasPrefix("mtp.") ? rawKey : "mtp.\(rawKey)"
            if key == "mtp.nextn.eh_proj.weight" || key == "mtp.eh_proj.weight" {
                let split = Qwen4ExpMTPSidecarNormalizer.splitNextnEHProj(value)
                out["mtp.fc_embedding.weight"] = split.fcEmbedding
                out["mtp.fc_hidden.weight"] = split.fcHidden
            } else if key == "mtp.nextn.eh_proj.scales" || key == "mtp.eh_proj.scales" {
                let split = Qwen4ExpMTPSidecarNormalizer.splitNextnEHProj(value)
                out["mtp.fc_embedding.scales"] = split.fcEmbedding
                out["mtp.fc_hidden.scales"] = split.fcHidden
            } else if key == "mtp.nextn.eh_proj.biases" || key == "mtp.eh_proj.biases" {
                let split = Qwen4ExpMTPSidecarNormalizer.splitNextnEHProj(value)
                out["mtp.fc_embedding.biases"] = split.fcEmbedding
                out["mtp.fc_hidden.biases"] = split.fcHidden
            } else if let remapped = remapHyperKey(key, value: value, hcCount: hc, hcLowrank: lr, into: &out) {
                if remapped { continue }
            } else {
                out[key] = value
            }
        }
        return stackExpertSlices(out)
    }

    private func remapHyperKey(
        _ key: String,
        value: MLXArray,
        hcCount: Int,
        hcLowrank: Int,
        into out: inout [String: MLXArray]
    ) -> Bool? {
        if key == "mtp.nextn.enorm.weight" { out["mtp.pre_fc_norm_embedding.weight"] = value; return true }
        if key == "mtp.nextn.hnorm.weight" { out["mtp.pre_fc_norm_hidden.weight"] = value; return true }
        if key == "mtp.nextn.shared_head_norm.weight" { out["mtp.norm.weight"] = value; return true }
        if key.hasPrefix("mtp.nextn.hc_head_") {
            let tail = String(key.dropFirst("mtp.nextn.hc_head_".count))
            out["mtp.hyper_connection_mixer.\(tail)"] = value
            return true
        }
        if key.hasPrefix("mtp.layers.0.hc_attn_") || key.hasPrefix("mtp.layers.0.hc_ffn_") {
            let isAttn = key.hasPrefix("mtp.layers.0.hc_attn_")
            let sub = isAttn ? "attn_hyper_connection" : "mlp_hyper_connection"
            let rawTail = String(key.dropFirst((isAttn ? "mtp.layers.0.hc_attn_" : "mtp.layers.0.hc_ffn_").count))
            if rawTail.hasPrefix("down_inject.") {
                let suffix = String(rawTail.dropFirst("down_inject.".count))
                let split = Qwen4ExpMTPSidecarNormalizer.splitDownInject(value, hcLowrank: hcLowrank, hcCount: hcCount)
                out["mtp.layers.0.\(sub).input_mix_weight_down.\(suffix)"] = split.down
                out["mtp.layers.0.\(sub).block_inject_weight.\(suffix)"] = split.inject
                return true
            }
            out["mtp.layers.0.\(sub).\(rawTail)"] = value
            return true
        }
        if let shexp = remapSharedExpertKey(key) {
            out[shexp] = value
            return true
        }
        return nil
    }

    private func remapSharedExpertKey(_ key: String) -> String? {
        let prefix = "mtp.layers.0."
        guard key.hasPrefix(prefix) else { return nil }
        let tail = String(key.dropFirst(prefix.count))
        if tail.hasPrefix("ffn_gate_inp_shexp.") {
            return prefix + "mlp.shared_expert_gate." + tail.dropFirst("ffn_gate_inp_shexp.".count)
        }
        if tail.hasPrefix("ffn_gate_shexp.") {
            return prefix + "mlp.shared_expert.gate_proj." + tail.dropFirst("ffn_gate_shexp.".count)
        }
        if tail.hasPrefix("ffn_up_shexp.") {
            return prefix + "mlp.shared_expert.up_proj." + tail.dropFirst("ffn_up_shexp.".count)
        }
        if tail.hasPrefix("ffn_down_shexp.") {
            return prefix + "mlp.shared_expert.down_proj." + tail.dropFirst("ffn_down_shexp.".count)
        }
        return nil
    }
}
