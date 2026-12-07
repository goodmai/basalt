import BasaltCore
import Foundation
import Metal
import MLXLMCommon

struct PrefillAttentionScratch: Sendable, Equatable {
    static let budgetBytes = 256 << 20
    static let minimumStep = 64
    static let blockedD512HeadDim = 512
    static let blockedD512MinQuery = 1_024
    static let blockedD512BlockRows = 256
    static let maxBlockedD512SlidingWindow = 2_048
    static let fusedHeadDims: Set<Int> = [64, 72, 80, 96, 128, 192, 256]

    let heads: Int
    let blockedD512: Bool

    init(heads: Int, blockedD512: Bool = false) {
        self.heads = heads
        self.blockedD512 = blockedD512
    }

    func stepCap(keys: Int) -> Int? {
        let cap = max(Self.minimumStep, Self.budgetBytes / MemoryLayout<Float>.size / max(heads, 1) / max(keys, 1))
        return cap < PrefillParameters.defaultStepSize ? cap : nil
    }

    func blockedD512MaxKeys() -> Int {
        Self.budgetBytes / (MemoryLayout<UInt16>.size * Self.blockedD512BlockRows * max(heads, 1))
    }

    func usesBlockedD512(keys: Int, newTokens: Int) -> Bool {
        blockedD512
            && newTokens > Self.blockedD512MinQuery
            && keys > Self.blockedD512MinQuery
            && keys <= blockedD512MaxKeys()
    }

    func applying(
        to prefill: PrefillParameters,
        keys: Int,
        newTokens: Int,
        allowBlockedD512: Bool
    ) -> PrefillParameters {
        if allowBlockedD512,
           prefill.stepSize == nil,
           prefill.chunking != .unchunked,
           usesBlockedD512(keys: keys, newTokens: newTokens)
        {
            var blocked = prefill
            blocked.stepSize = Self.blockedD512MinQuery
            blocked.chunking = .remainder
            return blocked
        }
        guard let cap = stepCap(keys: keys) else { return prefill }
        var capped = prefill
        capped.stepSize = min(prefill.stepSize ?? PrefillParameters.defaultStepSize, cap)
        return capped
    }

    static func allowsBlockedD512(
        options: LaunchOptions,
        prompt: CachedPrompt,
        carriesMedia: Bool,
        hasProbe: Bool
    ) -> Bool {
        guard !carriesMedia, !hasProbe,
              hasStockKVOptions(options),
              hasStockExecutionOptions(options, prompt: prompt)
        else {
            return false
        }
        if case .stock = FreshCache.plan(options: options) { return true }
        return false
    }

    private static func hasStockKVOptions(_ options: LaunchOptions) -> Bool {
        options.params.kvBits == nil
            && options.params.kvScheme == nil
            && options.kEqVRow == nil
    }

    private static func hasStockExecutionOptions(_ options: LaunchOptions, prompt: CachedPrompt) -> Bool {
        !options.mtp
            && options.ringShards == nil
            && options.diffusion == nil
            && options.patchResiduals.isEmpty
            && options.servedAdapterWeights == nil
            && prompt.blend == nil
            && prompt.sharedACapture == nil
    }

    static func mlaDims(
        config: [String: Any]?,
        text: [String: Any],
        raonFusedPrefill: Bool = !Raon1MLAKernel.isDisabled
    ) -> (dims: [Int], unfused: Bool) {
        let modelType = (text["model_type"] as? String ?? config?["model_type"] as? String)?.lowercased() ?? ""
        guard let rank = text["kv_lora_rank"] as? Int, let rope = text["qk_rope_head_dim"] as? Int,
              [BailingHybridModel.modelType, Raon1NanoModel.modelType, Raon1MiniModel.modelType].contains(modelType)
                  || text["layer_group_size"] is Int
        else {
            return ([], false)
        }
        let isRaon1 = modelType == Raon1NanoModel.modelType || modelType == Raon1MiniModel.modelType
        if isRaon1 && raonFusedPrefill && Raon1MLAKernel.supportsDims(dk: rank, dr: rope) {
            return ([], false)
        }
        if rope > 0 && !(rank + rope == 192 && rank == 128) {
            return ([rank + rope], true)
        }
        return ([rank + rope], false)
    }

    private static func supportsBlockedD512(
        dims: [Int],
        fused: Set<Int>,
        text: [String: Any],
        nax: Bool
    ) -> Bool {
        guard !nax, dims.contains(blockedD512HeadDim) else { return false }
        let slidingWindow = (text["sliding_window"] as? Int) ?? 1_024
        return slidingWindow > 0
            && slidingWindow <= maxBlockedD512SlidingWindow
            && dims.allSatisfy { $0 == blockedD512HeadDim || fused.contains($0) }
    }

    static func unfused(
        config: [String: Any]?,
        nax: Bool,
        raonFusedPrefill: Bool = !Raon1MLAKernel.isDisabled
    ) -> Self? {
        let text = config?["text_config"] as? [String: Any] ?? config ?? [:]
        guard let heads = text["num_attention_heads"] as? Int, heads > 0 else { return nil }
        let fused = nax ? fusedHeadDims.union([blockedD512HeadDim]) : fusedHeadDims
        var dims = ["head_dim", "global_head_dim"].compactMap { text[$0] as? Int }
        let mla = mlaDims(config: config, text: text, raonFusedPrefill: raonFusedPrefill)
        if mla.unfused { return Self(heads: heads) }
        dims.append(contentsOf: mla.dims)
        guard dims.contains(where: { !fused.contains($0) }) else { return nil }
        let blocked = supportsBlockedD512(dims: dims, fused: fused, text: text, nax: nax)
        return Self(heads: heads, blockedD512: blocked)
    }

    static func naxAvailable(architecture: String) -> Bool {
        guard let match = architecture.firstMatch(of: /g(\d+)([a-z])$/), let generation = Int(match.1) else { return false }
        return generation >= (match.2 == "p" ? 18 : 17)
    }

    static var deviceHasNAX: Bool {
        MTLCreateSystemDefaultDevice().map { naxAvailable(architecture: $0.architecture.name) } ?? false
    }
}

extension MLXInferenceEngine {
    func prefillScratch(at directory: URL) -> PrefillAttentionScratch? {
        let scratch = PrefillAttentionScratch.unfused(config: ModelCache.config(at: directory), nax: PrefillAttentionScratch.deviceHasNAX)
        if let scratch {
            let blockedDetail = scratch.blockedD512
                ? "; text-only prompts up to \(scratch.blockedD512MaxKeys()) tokens use \(PrefillAttentionScratch.blockedD512MinQuery)-row blocked D=512 chunks (#997)"
                : ""
            logger.info("Prefill attention runs unfused on this GPU (a head dim outside the fused kernel's set): long prompts prefill in chunks that keep \(scratch.heads)-head scores under \(PrefillAttentionScratch.budgetBytes >> 20) MB (#741)\(blockedDetail)")
        }
        return scratch
    }
}
