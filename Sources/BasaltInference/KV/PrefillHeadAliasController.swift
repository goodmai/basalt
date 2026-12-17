import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct PrefillHeadAliasPolicy: Sendable, Equatable {
    public var enabled: Bool
    public var minFreshTokens: Int
    public var forceWhenTight: Bool

    public init(enabled: Bool = false, minFreshTokens: Int = 512, forceWhenTight: Bool = false) {
        self.enabled = enabled
        self.minFreshTokens = max(0, minFreshTokens)
        self.forceWhenTight = forceWhenTight
    }

    public func shouldAlias(freshTokens: Int, headBytes: Int64, availableHeadroomBytes: Int64? = nil) -> Bool {
        guard enabled, freshTokens > minFreshTokens, headBytes > 0 else { return false }
        if forceWhenTight { return true }
        guard let available = availableHeadroomBytes else { return true }
        return available < headBytes * 2
    }
}

public struct PrefillHeadBackup {
    public let shape: [Int]
    public let dtype: DType
    public let data: Data
    public let scalesBackup: (shape: [Int], dtype: DType, data: Data)?
    public let biasesBackup: (shape: [Int], dtype: DType, data: Data)?

    public static func capture(from linear: Linear) -> PrefillHeadBackup {
        let w = linear.weight
        eval(w)
        let wData = w.asData(access: .copy).data
        var scales: (shape: [Int], dtype: DType, data: Data)?
        var biases: (shape: [Int], dtype: DType, data: Data)?
        if let q = linear as? QuantizedLinear {
            eval(q.scales)
            scales = (q.scales.shape, q.scales.dtype, q.scales.asData(access: .copy).data)
            if let b = q.biases {
                eval(b)
                biases = (b.shape, b.dtype, b.asData(access: .copy).data)
            }
        }
        return PrefillHeadBackup(
            shape: w.shape,
            dtype: w.dtype,
            data: wData,
            scalesBackup: scales,
            biasesBackup: biases
        )
    }

    public func restore(into linear: Linear) throws(BasaltError) {
        let restoredWeight = MLXArray(data, shape, dtype: dtype)
        guard restoredWeight.shape == shape else {
            throw .inferenceHardwareFailure(reason: "prefill-head-alias: restored weight shape mismatch")
        }
        var pairs: [(String, MLXArray)] = [("weight", restoredWeight)]
        if let s = scalesBackup {
            pairs.append(("scales", MLXArray(s.data, s.shape, dtype: s.dtype)))
        }
        if let b = biasesBackup {
            pairs.append(("biases", MLXArray(b.data, b.shape, dtype: b.dtype)))
        }
        linear.update(parameters: ModuleParameters.unflattened(pairs))
        eval(linear.weight)
    }
}

public protocol PrefillHeadAliasTarget: AnyObject {
    var lmHeadByteSize: Int64 { get }
    var isLMHeadLoaded: Bool { get }
    func unloadLMHeadForPrefill() -> Int64
    func reloadLMHeadAfterPrefill() throws(BasaltError)
}

public final class PrefillHeadAliasController {
    public let policy: PrefillHeadAliasPolicy
    public private(set) var unloadCount = 0
    public private(set) var reloadCount = 0
    public private(set) var skippedShortCount = 0
    public private(set) var reclaimedBytes: Int64 = 0

    public init(policy: PrefillHeadAliasPolicy = PrefillHeadAliasPolicy()) {
        self.policy = policy
    }

    public func runAliasedPrefill<T>(
        target: some PrefillHeadAliasTarget,
        freshTokens: Int,
        availableHeadroomBytes: Int64? = nil,
        body: () throws -> T
    ) throws -> T {
        let headBytes = target.lmHeadByteSize
        guard policy.shouldAlias(freshTokens: freshTokens, headBytes: headBytes, availableHeadroomBytes: availableHeadroomBytes) else {
            if policy.enabled && freshTokens <= policy.minFreshTokens {
                skippedShortCount += 1
            }
            return try body()
        }
        let freed = target.unloadLMHeadForPrefill()
        reclaimedBytes += freed
        unloadCount += 1
        var didReload = false
        defer {
            if !didReload {
                try? target.reloadLMHeadAfterPrefill()
                reloadCount += 1
            }
        }
        let result = try body()
        try target.reloadLMHeadAfterPrefill()
        didReload = true
        reloadCount += 1
        return result
    }

    public static func maybeAliased<T>(
        enabled: Bool,
        model: Any,
        freshTokens: Int,
        body: () throws -> T
    ) throws -> T {
        guard enabled, let target = model as? PrefillHeadAliasTarget else {
            return try body()
        }
        return try PrefillHeadAliasController(policy: PrefillHeadAliasPolicy(enabled: true)).runAliasedPrefill(
            target: target,
            freshTokens: freshTokens,
            body: body
        )
    }
}

final class LMHeadAliasSlot {
    var backup: PrefillHeadBackup?
    var reloader: (() throws(BasaltError) -> MLXArray)?
    var expectedShape: [Int]?
    var expectedDType: DType?

    func unload(_ linear: Linear) -> Int64 {
        let bytes = Int64(linear.weight.nbytes)
        guard bytes > 0 else { return 0 }
        if reloader == nil {
            backup = PrefillHeadBackup.capture(from: linear)
        }
        expectedShape = linear.weight.shape
        expectedDType = linear.weight.dtype
        let empty = MLXArray.zeros([0], dtype: linear.weight.dtype)
        linear.update(parameters: ModuleParameters.unflattened([("weight", empty)]))
        Memory.clearCache()
        return bytes
    }

    func reload(into linear: Linear) throws(BasaltError) {
        if let reloader {
            let weight = try reloader()
            if let expectedShape, weight.shape != expectedShape {
                throw .inferenceHardwareFailure(reason: "prefill-head-alias: shape mismatch on reload")
            }
            if let expectedDType, weight.dtype != expectedDType {
                throw .inferenceHardwareFailure(reason: "prefill-head-alias: dtype mismatch on reload")
            }
            linear.update(parameters: ModuleParameters.unflattened([("weight", weight)]))
            eval(linear.weight)
            return
        }
        guard let backup else {
            throw .inferenceHardwareFailure(reason: "prefill-head-alias: missing backup to reload lm_head")
        }
        try backup.restore(into: linear)
        self.backup = nil
    }
}

struct Wave4PrefillHeadRequest {
    let singlePassRotating: Bool
    let addedTokens: Int?
    let cache: PromptCache
    let prompt: CachedPrompt
    let reused: Int
    let prefill: PrefillParameters
    let prefillHeadAlias: Bool
}

extension GenerationLauncher {
    func resolveWave4PrefillHead(
        _ req: Wave4PrefillHeadRequest
    ) throws -> (anchors: [PromptCache], kept: PromptCache?, start: Int, state: LMOutput.State?) {
        if req.singlePassRotating { return ([], nil, 0, req.cache.state) }
        if let added = req.addedTokens { return ([], req.cache, req.reused + added, req.cache.state) }
        return try PrefillHeadAliasController.maybeAliased(
            enabled: req.prefillHeadAlias,
            model: context.model,
            freshTokens: max(0, req.prompt.boundary - req.reused)
        ) {
            try HybridPrefixSnapshot.prefillHead(
                input.text.tokens, into: req.cache, plan: req.prompt, model: context.model, prefill: req.prefill, media: input)
        }
    }
}
