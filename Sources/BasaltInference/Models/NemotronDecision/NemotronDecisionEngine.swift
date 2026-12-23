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
        do {
            let loaded = try Self.loadSafetensors(in: resolvedDir)
            let sanitized = net.sanitize(weights: loaded.weights)
            try Self.installAndValidateQuantization(in: resolvedDir, configData: configData, model: net, weights: sanitized)
            do {
                try net.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
            } catch {
                throw .weightsCorrupted(path: resolvedDir.path, reason: "failed to load Nemotron Decision weights: \(error.localizedDescription)")
            }
        }
        eval(net)
        Memory.clearCache()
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
        defer { Memory.clearCache() }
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
    private struct LabelTable {
        let uniqueIDs: [Int32]
        let rowIndices: [[Int]]
    }

    private static func buildLabelTable(from labelIDsList: [[Int]]) -> LabelTable {
        var uniqueIDs: [Int32] = []
        var lookup: [Int32: Int] = [:]
        var rowIndices: [[Int]] = []
        rowIndices.reserveCapacity(labelIDsList.count)
        for ids in labelIDsList {
            var indices: [Int] = []
            indices.reserveCapacity(ids.count)
            for id in ids {
                let key = Int32(id)
                if let existing = lookup[key] {
                    indices.append(existing)
                } else {
                    let slot = uniqueIDs.count
                    lookup[key] = slot
                    uniqueIDs.append(key)
                    indices.append(slot)
                }
            }
            rowIndices.append(indices)
        }
        return LabelTable(uniqueIDs: uniqueIDs, rowIndices: rowIndices)
    }

    private static func extractScoreRows(
        from subLogits: MLXArray,
        table: LabelTable
    ) throws(BasaltError) -> [[Double]] {
        eval(subLogits)
        let flat = subLogits.asArray(Float.self)
        let stride = table.uniqueIDs.count
        var rows: [[Double]] = []
        rows.reserveCapacity(table.rowIndices.count)
        for (row, localIndices) in table.rowIndices.enumerated() {
            let base = row * stride
            var values: [Double] = []
            values.reserveCapacity(localIndices.count)
            for slot in localIndices {
                let value = Double(flat[base + slot])
                guard value.isFinite else { throw .nonFiniteLogits }
                values.append(value)
            }
            rows.append(values)
        }
        return rows
    }

    package static func canUseBatchedIsolated(
        packed: NemotronPackedSequence,
        maxPaddedTokens: Int = NemotronDecisionCore.maxDenseTokens
    ) -> Bool {
        let batch = packed.questionRanges.count
        guard packed.layout == .stateSeesOwnQuestion,
              batch > 1,
              packed.stateRanges.count == batch,
              maxPaddedTokens > 0
        else { return false }
        let maxLenLimit = maxPaddedTokens / batch
        guard maxLenLimit > 0 else { return false }
        for index in 0 ..< batch {
            let length = packed.questionRanges[index].upperBound - packed.stateRanges[index].lowerBound
            guard length > 0, length <= maxLenLimit else { return false }
        }
        return true
    }

    private func evaluateReadouts(
        model: NemotronDecisionModel,
        packed: NemotronPackedSequence,
        labelIDsList: [[Int]]
    ) throws(BasaltError) -> [[Double]] {
        let table = Self.buildLabelTable(from: labelIDsList)
        let subLogits: MLXArray
        if Self.canUseBatchedIsolated(packed: packed) {
            subLogits = try evaluateBatchedIsolated(model: model, packed: packed, labelTokenIDs: table.uniqueIDs)
        } else {
            let length = packed.tokenIDs.count
            let inputIDs = MLXArray(packed.tokenIDs.map(Int32.init)).reshaped(1, length)
            let mask: MLXArray? = if packed.requiresMask {
                MLXArray(try NemotronDecisionCore.attentionMask(for: packed)).reshaped(1, 1, length, length)
            } else {
                nil
            }
            let positions: MLXArray? = packed.hasSequentialPositions ? nil : MLXArray(packed.positions.map(Int32.init))
            subLogits = try model.readoutLabelLogits(
                inputIDs, marks: packed.marks, labelTokenIDs: table.uniqueIDs,
                attentionMask: mask, positions: positions
            ).asType(.float32)
        }
        return try Self.extractScoreRows(from: subLogits, table: table)
    }

    private func evaluateBatchedIsolated(
        model: NemotronDecisionModel,
        packed: NemotronPackedSequence,
        labelTokenIDs: [Int32]
    ) throws(BasaltError) -> MLXArray {
        let batch = packed.questionRanges.count
        var marks: [Int] = []
        marks.reserveCapacity(batch)
        var maxLen = 0
        for index in 0 ..< batch {
            let length = packed.questionRanges[index].upperBound - packed.stateRanges[index].lowerBound
            marks.append(length)
            if length > maxLen { maxLen = length }
        }
        let needsPad = marks.contains { $0 < maxLen }
        let padID: Int32 = {
            if let eos = config.eosTokenId, (0 ..< config.vocabSize).contains(eos) {
                return Int32(eos)
            }
            return 0
        }()
        var flatIDs: [Int32] = []
        flatIDs.reserveCapacity(batch * maxLen)
        var flatMask: [Bool] = []
        if needsPad { flatMask.reserveCapacity(batch * maxLen) }
        for index in 0 ..< batch {
            let start = packed.stateRanges[index].lowerBound
            let end = packed.questionRanges[index].upperBound
            for pos in start ..< end {
                flatIDs.append(Int32(packed.tokenIDs[pos]))
            }
            let len = end - start
            if needsPad {
                flatMask.append(contentsOf: repeatElement(true, count: len))
                if len < maxLen {
                    flatIDs.append(contentsOf: repeatElement(padID, count: maxLen - len))
                    flatMask.append(contentsOf: repeatElement(false, count: maxLen - len))
                }
            }
        }
        let inputIDs = MLXArray(flatIDs).reshaped(batch, maxLen)
        let mask: MLXArray? = needsPad ? MLXArray(flatMask).reshaped(batch, 1, 1, maxLen) : nil
        return try model.readoutBatchedLabelLogits(
            inputIDs, marks: marks, labelTokenIDs: labelTokenIDs, attentionMask: mask
        ).asType(.float32)
    }
}

extension NemotronDecisionEngine {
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
