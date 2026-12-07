import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct RubricPairFilterSummary: Sendable, Equatable {
    public let kept: [PreferencePair]
    public let filteredCount: Int
    public let meanMargin: Float

    public init(kept: [PreferencePair], filteredCount: Int, meanMargin: Float) {
        self.kept = kept
        self.filteredCount = filteredCount
        self.meanMargin = meanMargin
    }
}

public enum AutoRubricSynthesizer {
    public typealias ContextJudgeFn = (RLVRTask, String, RubricCriterion) -> RubricJudgeLogits?

    public static func makeSyncModelJudge(context: ModelContext) -> ContextJudgeFn {
        { task, response, criterion in
            guard case .llmJudge(let question, let yesToken, let noToken) = criterion.spec else { return nil }
            let vocab = MLXInferenceEngine.vocabularySize(context.model)
            guard let yesId = resolveTokenID(yesToken, tokenizer: context.tokenizer, vocab: vocab),
                  let noId = resolveTokenID(noToken, tokenizer: context.tokenizer, vocab: vocab),
                  yesId != noId else {
                return nil
            }
            let promptText = "Criterion: \(question)\nPrompt: \(task.prompt)\nResponse: \(response)\nAnswer \(yesToken) or \(noToken):"
            let promptIds = (try? MLXInferenceEngine.labPrompt(promptText, context))
                ?? context.tokenizer.encode(text: promptText, addSpecialTokens: true)
            guard !promptIds.isEmpty, promptIds.allSatisfy({ $0 >= 0 && $0 < vocab }) else {
                return nil
            }
            let wasTraining = context.model.training
            context.model.train(false)
            defer { context.model.train(wasTraining) }
            guard let cache = try? context.model.newCache(parameters: nil) else { return nil }
            let logits = MLXInferenceEngine.forward(context, probe: nil, promptIds, cache: cache)
            let last = logits[0, -1, 0...].asType(.float32)
            let yesVal = last[yesId]
            let noVal = last[noId]
            eval(yesVal, noVal)
            return RubricJudgeLogits(yes: Double(yesVal.item(Float.self)), no: Double(noVal.item(Float.self)))
        }
    }

    public static func resolveGRPORubric(for config: GRPOConfig) throws(BasaltError) -> RubricDefinition? {
        if let rubric = config.rubric {
            try rubric.validate(prefix: "grpo")
            return rubric
        }
        if let path = config.rubricPath {
            return try RubricDefinition.load(from: path, prefix: "grpo")
        }
        return nil
    }

    static func makeGRPOSyncScorer(
        config: GRPOConfig,
        context: ModelContext?
    ) throws(BasaltError) -> (RLVRTask, String) -> RLVRScore {
        let baseRubric = try resolveGRPORubric(for: config)
        let judge = context.map(makeSyncModelJudge(context:))
        let formatWeight = config.formatRewardWeight
        return { task, response in
            let rubric: RubricDefinition?
            if let raw = task.metadata["rubric"], !raw.isEmpty,
               let perTask = try? RubricDefinition.decodeAndValidate(from: Data(raw.utf8), prefix: "grpo") {
                rubric = perTask
            } else {
                rubric = baseRubric
            }
            guard let rubric else {
                return RLVRScore(scalar: 0, channels: [], passed: false)
            }
            return RubricEvaluator(rubric: rubric, formatWeight: formatWeight)
                .scoreSync(task: task, response: response, judgeOverride: judge)
        }
    }

    public static func makeGRPOAsyncScorer(
        config: GRPOConfig
    ) throws(BasaltError) -> GRPOTrainer.AsyncRLVRScorer {
        let baseRubric = try resolveGRPORubric(for: config)
        let formatWeight = config.formatRewardWeight
        return { task, response in
            let rubric: RubricDefinition?
            if let raw = task.metadata["rubric"], !raw.isEmpty,
               let perTask = try? RubricDefinition.decodeAndValidate(from: Data(raw.utf8), prefix: "grpo") {
                rubric = perTask
            } else {
                rubric = baseRubric
            }
            guard let rubric else {
                return RLVRScore(scalar: 0, channels: [], passed: false)
            }
            return await RubricEvaluator(rubric: rubric, formatWeight: formatWeight)
                .score(task: task, response: response)
        }
    }

    public static func filterAndScorePairsSync(
        _ pairs: [PreferencePair],
        rubric: RubricDefinition,
        minMargin: Float = 0.0,
        judge: ContextJudgeFn? = nil
    ) -> RubricPairFilterSummary {
        guard !pairs.isEmpty else {
            return RubricPairFilterSummary(kept: [], filteredCount: 0, meanMargin: 0)
        }
        let evaluator = RubricEvaluator(rubric: rubric)
        var kept: [PreferencePair] = []
        kept.reserveCapacity(pairs.count)
        var marginSum: Float = 0
        for pair in pairs {
            let task = RLVRTask(prompt: pair.prompt, answer: pair.chosen)
            let chosenScore = evaluator.scoreSync(task: task, response: pair.chosen, judgeOverride: judge)
            let rejectedScore = evaluator.scoreSync(task: task, response: pair.rejected, judgeOverride: judge)
            let margin = chosenScore.scalar - rejectedScore.scalar
            if margin.isFinite {
                marginSum += margin
            }
            if margin.isFinite, margin >= minMargin {
                kept.append(pair)
            }
        }
        let filteredCount = pairs.count - kept.count
        let meanMargin = marginSum / Float(pairs.count)
        return RubricPairFilterSummary(kept: kept, filteredCount: filteredCount, meanMargin: meanMargin)
    }

    private static func resolveTokenID(_ token: String, tokenizer: any Tokenizer, vocab: Int) -> Int? {
        for candidate in [token, " " + token, token.capitalized, " " + token.capitalized] {
            let ids = tokenizer.encode(text: candidate, addSpecialTokens: false)
            if ids.count == 1, let id = ids.first, id >= 0, id < vocab {
                return id
            }
        }
        let fallback = tokenizer.encode(text: token, addSpecialTokens: false)
        if let id = fallback.first, id >= 0, id < vocab {
            return id
        }
        return nil
    }
}

public actor AutoRubricSession {
    public private(set) var rubric: RubricDefinition

    public init(rubric: RubricDefinition) throws(BasaltError) {
        try rubric.validate(prefix: "auto-rubric")
        self.rubric = rubric
    }

    public init(
        pairs: [PreferencePair],
        failures: [RubricFailureTrace] = [],
        name: String = "auto-rubric",
        includeJudgeFallback: Bool = false
    ) throws(BasaltError) {
        self.rubric = try AutoRubricCore.synthesize(
            pairs: pairs,
            failures: failures,
            name: name,
            includeJudgeFallback: includeJudgeFallback
        )
    }

    public func recalibrate(
        against pairs: [PreferencePair],
        regularization: Double = 0.05
    ) throws(BasaltError) -> RubricCalibrationReport {
        let report = try AutoRubricCore.recalibrate(
            rubric: rubric,
            pairs: pairs,
            options: RubricCalibrationOptions(regularization: regularization)
        )
        rubric = report.rubric
        return report
    }

    public func evaluate(task: RLVRTask, response: String) async -> RubricEvaluationResult {
        await RubricEvaluator(rubric: rubric).evaluate(task: task, response: response)
    }
}
