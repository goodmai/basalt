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
    private var model: NemotronDecisionModel?
    private var tokenizer: (any MLXLMCommon.Tokenizer)?
    private var generation: UInt64 = 0

    public static func isBundle(_ directory: URL) -> Bool {
        NemotronDecisionConfig.isBundle(at: directory)
    }

    public init(directory: URL, layout: NemotronAttentionLayout? = nil) async throws(BasaltError) {
        let resolvedDir = directory.resolvingSymlinksInPath()
        let configURL = resolvedDir.appending(component: "config.json")
        let configData: Data
        do {
            configData = try Data(contentsOf: configURL)
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "could not read config.json: \(error.localizedDescription)")
        }
        let loadedConfig = try NemotronDecisionConfig.decode(from: configData, path: configURL.path)
        let loadedManifest = try NemotronDecisionManifest.load(from: resolvedDir)
        let loadedTokenizer: any MLXLMCommon.Tokenizer
        do {
            loadedTokenizer = try await DefaultTokenizerLoader().load(from: resolvedDir)
        } catch {
            throw .modelConfigurationInvalid(path: resolvedDir.path, reason: "failed to load tokenizer: \(error.localizedDescription)")
        }
        let net = NemotronDecisionModel(loadedConfig)
        let loaded = try Self.loadSafetensors(in: resolvedDir)
        let quantized = try Self.installQuantizationIfPresent(in: resolvedDir, model: net, shards: loaded.shards)
        let sanitized = net.sanitize(weights: loaded.weights)
        do {
            try net.update(parameters: ModuleParameters.unflattened(sanitized), verify: quantized ? .noUnusedKeys : .all)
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
        manifest: NemotronDecisionManifest = NemotronDecisionManifest(),
        modelID: String = "nemotron-decision",
        layout: NemotronAttentionLayout? = nil
    ) {
        self.modelID = modelID
        config = model.config
        self.manifest = manifest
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
        var labelIDsList: [[Int]] = []
        labelIDsList.reserveCapacity(questions.count)
        for question in questions {
            labelIDsList.append(try Self.resolveLabelIDs(
                question: question,
                manifest: manifest,
                tokenizer: tokenizer,
                vocabSize: config.vocabSize,
                modelID: modelID
            ))
        }
        let stateTokens = tokenizer.encode(text: request.state, addSpecialTokens: false)
        let questionTokens = questions.map {
            tokenizer.encode(text: NemotronDecisionCore.formatQuestion($0), addSpecialTokens: false)
        }
        let packed = NemotronDecisionCore.pack(
            stateTokens: stateTokens,
            questionTokens: questionTokens,
            config: config,
            layout: layout
        )
        try NemotronDecisionCore.validatePacked(packed, maxLength: config.effectiveMaxLength)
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
            prefixTokens: stateTokens.count,
            candidateBranches: questions.count,
            prefixEvaluations: packed.stateRanges.count,
            branchForwardCalls: 1,
            suffixTokens: questionTokens.reduce(0) { $0 + $1.count }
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
    private struct SafetensorsIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    private func evaluateReadouts(
        model: NemotronDecisionModel,
        packed: NemotronPackedSequence,
        labelIDsList: [[Int]]
    ) throws(BasaltError) -> [[Double]] {
        let length = packed.tokenIDs.count
        let inputIDs = MLXArray(packed.tokenIDs.map(Int32.init)).reshaped(1, length)
        let mask = MLXArray(NemotronDecisionCore.attentionMask(for: packed)).reshaped(1, 1, length, length)
        let positions: MLXArray? = packed.hasSequentialPositions ? nil : MLXArray(packed.positions.map(Int32.init))
        let logits = model.readoutLogits(inputIDs, marks: packed.marks, attentionMask: mask, positions: positions).asType(.float32)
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
    ) throws(BasaltError) -> [Int] {
        let optionCount = SystemOneCore.options(question).keys.count
        let labels = manifest.labels(for: question.type)
        guard labels.count >= optionCount else {
            throw .invalidRequestStructure(
                details: "nemotron decision '\(modelID)': decision.json defines \(labels.count) \(question.type.rawValue) label(s), need \(optionCount)"
            )
        }
        var resolved: [Int] = []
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
            resolved.append(tokenID)
        }
        return resolved
    }

    static func loadSafetensors(in directory: URL) throws(BasaltError) -> (shards: [URL], weights: [String: MLXArray]) {
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        let shards: [URL]
        if let data = try? Data(contentsOf: indexURL),
           let index = try? JSONDecoder().decode(SafetensorsIndex.self, from: data),
           !index.weightMap.isEmpty {
            shards = Set(index.weightMap.values).sorted().map { directory.appending(component: $0) }
        } else {
            shards = UniversalBrainBaseLoader.safetensorsFiles(in: directory)
        }
        guard !shards.isEmpty else {
            throw .weightsCorrupted(path: directory.path, reason: "no .safetensors shards found for Nemotron Decision")
        }
        var weights: [String: MLXArray] = [:]
        for shard in shards {
            do {
                let loaded = try MLX.loadArrays(url: shard)
                for (key, value) in loaded { weights[key] = value }
            } catch {
                throw .weightsCorrupted(path: shard.path, reason: "failed to load shard: \(error.localizedDescription)")
            }
        }
        return (shards, weights)
    }

    static func installQuantizationIfPresent(
        in directory: URL,
        model: NemotronDecisionModel,
        shards: [URL]
    ) throws(BasaltError) -> Bool {
        if let manifest = try MACaQNativeLoader.manifest(in: directory) {
            try MACaQNativeLoader.install(manifest.modules, in: model)
            return true
        }
        let cfgURL = directory.appending(component: "config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json["quantization"] != nil || json["quantization_config"] != nil,
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
              let perLayer = base.perLayerQuantization else {
            return false
        }
        let (scaleKeys, globalScaleKeys) = collectQuantKeys(from: shards)
        try MACaQNativeLoader.installUntouchedQuantized(
            perLayer: perLayer,
            scaleKeys: scaleKeys,
            globalScaleKeys: globalScaleKeys,
            in: model
        )
        return true
    }

    private static func collectQuantKeys(from shards: [URL]) -> (scales: Set<String>, globalScales: Set<String>) {
        var scaleKeys: Set<String> = []
        var globalScaleKeys: Set<String> = []
        for shard in shards {
            let resolved = shard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) else { continue }
            for key in header.tensors.keys {
                if key.hasSuffix(".scales") {
                    scaleKeys.insert(key)
                } else if key.hasSuffix(".global_scale") {
                    globalScaleKeys.insert(key)
                }
            }
        }
        return (scaleKeys, globalScaleKeys)
    }
}
