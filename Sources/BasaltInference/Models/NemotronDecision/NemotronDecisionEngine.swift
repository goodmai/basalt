import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public actor NemotronDecisionEngine: DecisionEngine {
    public nonisolated let modelID: String
    public nonisolated let layout: NemotronAttentionLayout
    public nonisolated let acceptsMedia = false

    private let config: NemotronDecisionConfig
    private let manifest: NemotronDecisionManifest
    private let prompt: NemotronDecisionPrompt
    private var model: NemotronDecisionModel?
    private var tokenizer: (any MLXLMCommon.Tokenizer)?
    private var generation: UInt64 = 0

    public static func isBundle(_ directory: URL) -> Bool {
        NemotronDecisionConfig.isBundle(at: directory)
    }

    public init(directory: URL, layout: NemotronAttentionLayout? = nil) async throws(BasaltError) {
        let resolvedDir = directory.resolvingSymlinksInPath()
        let configURL = resolvedDir.appending(component: "config.json")
        let configData = try HubPathContainment.readContainedFile(configURL, under: resolvedDir)
        let loadedConfig = try NemotronDecisionConfig.decode(from: configData, path: configURL.path)
        let loadedManifest = try NemotronDecisionManifest.load(from: resolvedDir)
        prompt = try NemotronDecisionPrompt.load(from: resolvedDir, maskTokenID: loadedConfig.maskTokenId)
        let loadedTokenizer: any MLXLMCommon.Tokenizer
        do {
            loadedTokenizer = try await DefaultTokenizerLoader().load(from: resolvedDir)
        } catch {
            throw .modelConfigurationInvalid(path: resolvedDir.path, reason: "failed to load tokenizer: \(error.localizedDescription)")
        }
        let net = try NemotronDecisionModel(loadedConfig)
        let loaded = try Self.loadSafetensors(in: resolvedDir)
        let sanitized = net.sanitize(weights: loaded.weights)
        try Self.installAndValidateQuantization(in: resolvedDir, configData: configData, model: net, weights: sanitized)
        do {
            try net.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        } catch {
            throw .weightsCorrupted(path: resolvedDir.path, reason: "failed to load Nemotron Decision weights: \(error.localizedDescription)")
        }
        eval(net)
        modelID = resolvedDir.lastPathComponent
        config = loadedConfig
        manifest = loadedManifest
        self.layout = layout ?? loadedManifest.layout
        model = net
        tokenizer = loadedTokenizer
    }

    public init(
        model: NemotronDecisionModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        prompt: NemotronDecisionPrompt,
        manifest: NemotronDecisionManifest = NemotronDecisionManifest(),
        modelID: String = "nemotron-decision",
        layout: NemotronAttentionLayout? = nil
    ) {
        self.modelID = modelID
        config = model.config
        self.manifest = manifest
        self.prompt = prompt
        self.layout = layout ?? manifest.layout
        self.model = model
        self.tokenizer = tokenizer
    }

    public func unload() async {
        generation &+= 1
        model = nil
        tokenizer = nil
        Memory.clearCache()
    }

    public func decide(_ request: SystemOneRequest) async throws(BasaltError) -> SystemOneResponse {
        try SystemOneCore.validate(request)
        let epoch = generation
        guard let model, let tokenizer else { throw .modelNotLoaded }
        let names = request.questions.keys.sorted()
        let questions = names.map { request.questions[$0]! }
        let candidates = questions.reduce(0) { $0 + SystemOneCore.options($1).keys.count }
        guard candidates <= 1_024 else {
            throw .invalidRequestStructure(details: "nemotron decision: single read exceeds 1024 candidates")
        }
        var codes: [[String]] = []
        var labelIDsList: [[Int]] = []
        labelIDsList.reserveCapacity(questions.count)
        for question in questions {
            let labels = try Self.resolveLabelIDs(
                question: question,
                manifest: manifest,
                tokenizer: tokenizer,
                vocabSize: config.vocabSize,
                modelID: modelID
            )
            labelIDsList.append(labels.ids)
            codes.append(labels.codes)
        }
        let packed = try prepareRead(state: request.state, questions: questions, codes: codes, tokenizer: tokenizer)
        let scoreRows = try evaluateReadouts(model: model, packed: packed, labelIDsList: labelIDsList)
        guard generation == epoch, self.model != nil else { throw .modelNotLoaded }
        let calibrated = request.calibrated != false
        var answers: [String: SystemOneAnswer] = [:]
        answers.reserveCapacity(names.count)
        for (index, name) in names.enumerated() {
            let decoded = NemotronDecisionCore.decodeAnswer(
                question: questions[index],
                scores: scoreRows[index],
                manifest: manifest,
                calibrated: calibrated
            )
            answers[name] = SystemOneCore.gated(decoded, abstainBelow: request.abstainBelow, minMargin: request.minMargin)
        }
        let usage = SystemOneUsage(
            prefixTokens: packed.stateRanges.first?.count ?? 0,
            candidateBranches: questions.count,
            prefixEvaluations: packed.stateRanges.count,
            branchForwardCalls: 1,
            suffixTokens: packed.questionRanges.reduce(0) { $0 + $1.count }
        )
        return SystemOneResponse(
            model: modelID,
            answers: answers,
            usage: usage,
            calibrated: calibrated && !manifest.temperatures.isEmpty
        )
    }
}

extension NemotronDecisionEngine {
    private func evaluateReadouts(
        model: NemotronDecisionModel,
        packed: NemotronPackedSequence,
        labelIDsList: [[Int]]
    ) throws(BasaltError) -> [[Double]] {
        let length = packed.tokenIDs.count
        let inputIDs = MLXArray(packed.tokenIDs.map(Int32.init)).reshaped(1, length)
        let mask: MLXArray? = if packed.requiresMask {
            MLXArray(try NemotronDecisionCore.attentionMask(for: packed)).reshaped(1, 1, length, length)
        } else {
            nil
        }
        let positions: MLXArray? = packed.hasSequentialPositions ? nil : MLXArray(packed.positions.map(Int32.init))
        let logits = try model.readoutLogits(inputIDs, marks: packed.marks, attentionMask: mask, positions: positions).asType(.float32)
        var slices: [MLXArray] = []
        slices.reserveCapacity(labelIDsList.count)
        for (row, labelIDs) in labelIDsList.enumerated() {
            let indexArray = MLXArray(labelIDs.map(Int32.init))
            slices.append(logits[row].take(indexArray, axis: 0))
        }
        eval(slices)
        var rows: [[Double]] = []
        rows.reserveCapacity(slices.count)
        for slice in slices {
            let values = slice.asArray(Float.self).map(Double.init)
            guard values.allSatisfy(\.isFinite) else { throw .nonFiniteLogits }
            rows.append(values)
        }
        return rows
    }

    static func resolveLabelIDs(
        question: SystemOneQuestion,
        manifest: NemotronDecisionManifest,
        tokenizer: any MLXLMCommon.Tokenizer,
        vocabSize: Int,
        modelID: String
    ) throws(BasaltError) -> (ids: [Int], codes: [String]) {
        let optionCount = SystemOneCore.options(question).keys.count
        let labels = manifest.labels(for: question.type)
        guard labels.count >= optionCount else {
            throw .invalidRequestStructure(
                details: "nemotron decision '\(modelID)': decision.json defines \(labels.count) \(question.type.rawValue) label(s), need \(optionCount)"
            )
        }
        var codes: [String] = []
        var resolved: [Int] = []
        var seen: Set<Int> = []
        resolved.reserveCapacity(optionCount)
        for entry in labels.prefix(optionCount) {
            let tokenID: Int
            switch entry {
            case .id(let id):
                tokenID = id
            case .text(let text):
                if let direct = tokenizer.convertTokenToId(text) {
                    tokenID = direct
                } else {
                    let encoded = tokenizer.encode(text: text, addSpecialTokens: false)
                    guard encoded.count == 1 else {
                        throw .modelConfigurationInvalid(path: modelID, reason: "decision.json label '\(text)' does not map to a single token")
                    }
                    tokenID = encoded[0]
                }
            }
            guard (0 ..< vocabSize).contains(tokenID) else {
                throw .modelConfigurationInvalid(path: modelID, reason: "decision.json token ID \(tokenID) lies outside 0 ..< \(vocabSize)")
            }
            guard seen.insert(tokenID).inserted else {
                throw .modelConfigurationInvalid(path: modelID, reason: "decision.json contains duplicate label token ID \(tokenID) for \(question.type.rawValue)")
            }
            let code = try labelCode(entry, tokenizer: tokenizer, modelID: modelID)
            guard !codes.contains(code) else {
                throw .modelConfigurationInvalid(path: modelID, reason: "decision.json contains duplicate display codes")
            }
            codes.append(code)
            resolved.append(tokenID)
        }
        return (resolved, codes)
    }

    private static func labelCode(
        _ label: NemotronDecisionLabel, tokenizer: any MLXLMCommon.Tokenizer, modelID: String
    ) throws(BasaltError) -> String {
        let code: String
        switch label {
        case .text(let text):
            code = text
        case .id(let id):
            code = tokenizer.convertIdToToken(id) ?? tokenizer.decode(tokenIds: [id], skipSpecialTokens: false)
        }
        guard !code.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .modelConfigurationInvalid(path: modelID, reason: "decision.json label has no display token")
        }
        return code
    }
}

extension NemotronDecisionEngine {
    private func prepareRead(
        state: String, questions: [SystemOneQuestion], codes: [[String]], tokenizer: any MLXLMCommon.Tokenizer
    ) throws(BasaltError) -> NemotronPackedSequence {
        guard prompt.maskTokenID == config.maskTokenId else {
            throw .modelConfigurationInvalid(path: modelID, reason: "mismatched decision readout token")
        }
        let stateTokens = tokenizer.encode(text: try prompt.state(state), addSpecialTokens: false)
        let limit = NemotronDecisionCore.tokenLimit(config: config, layout: layout, questions: questions.count)
        let copies = layout == .stateSeesOwnQuestion ? questions.count : 1
        guard stateTokens.count < limit, stateTokens.count + 1 <= limit / copies else {
            throw .contextLengthExceeded(maxTokens: limit, requested: max(limit + 1, stateTokens.count))
        }
        var used = (stateTokens.count + 1) * copies
        var questionTokens: [[Int]] = []
        for (question, options) in zip(questions, codes) {
            let text = try prompt.question(question, codes: options)
            let tokens = tokenizer.encode(text: text, addSpecialTokens: false)
            guard tokens.count < limit - used else {
                throw .contextLengthExceeded(maxTokens: limit, requested: max(limit + 1, tokens.count))
            }
            used += tokens.count + 1
            questionTokens.append(tokens)
        }
        return try NemotronDecisionCore.pack(
            stateTokens: stateTokens, questionTokens: questionTokens, config: config, layout: layout
        )
    }
}
