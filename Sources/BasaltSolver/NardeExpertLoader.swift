import BasaltEnvs
import Foundation

public enum NardeExpertError: Error, Sendable, Equatable {
    case invalidConfig(String)
    case invalidSafetensors(String)
    case missingFile(String)
    case missingTensor(String)
    case unexpectedShape(name: String, expected: [Int], actual: [Int])
    case unexpectedDType(name: String, expected: String, actual: String)
    case nonFiniteWeight(String)
    case invalidInputDimension(expected: Int, actual: Int)

    init(from error: SolverSafetensorsError) {
        switch error {
        case .invalidFormat(let msg):
            self = .invalidSafetensors(msg)
        case .missingTensor(let name):
            self = .missingTensor(name)
        case .unexpectedShape(let name, let expected, let actual):
            self = .unexpectedShape(name: name, expected: expected, actual: actual)
        case .unexpectedDType(let name, let expected, let actual):
            self = .unexpectedDType(name: name, expected: expected, actual: actual)
        case .nonFiniteValue(let name):
            self = .nonFiniteWeight(name)
        }
    }
}

public struct NardeDomainAdaptersConfig: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let adapterLayout: String
    public let adapterNames: [String]
    public let embeddingAdapters: [String]
    public let identityBypassAdapters: [String]
    public let rank: Int
    public let alpha: Float
    public let useDoRA: Bool
    public let bucketToAdapter: [String: String]
    public let stochasticEquityHead: String?
    public let metadata: [String: String]?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case adapterLayout = "adapter_layout"
        case adapterNames = "adapter_names"
        case embeddingAdapters = "embedding_adapters"
        case identityBypassAdapters = "identity_bypass_adapters"
        case rank
        case alpha
        case useDoRA = "use_dora"
        case bucketToAdapter = "bucket_to_adapter"
        case stochasticEquityHead = "stochastic_equity_head"
        case metadata
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let version = try container.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        let decodedRank = try container.decode(Int.self, forKey: .rank)
        let decodedAlpha = try container.decode(Float.self, forKey: .alpha)
        let names = try container.decode([String].self, forKey: .adapterNames)
        guard version > 0, decodedRank > 0, decodedAlpha.isFinite, decodedAlpha >= 0, !names.isEmpty else {
            throw DecodingError.dataCorruptedError(
                forKey: .rank, in: container, debugDescription: "Invalid Narde adapter config values")
        }
        self.schemaVersion = version
        self.adapterLayout = try container.decodeIfPresent(String.self, forKey: .adapterLayout) ?? "fine"
        self.adapterNames = names
        self.embeddingAdapters = try container.decodeIfPresent([String].self, forKey: .embeddingAdapters) ?? []
        self.identityBypassAdapters =
            try container.decodeIfPresent([String].self, forKey: .identityBypassAdapters) ?? []
        self.rank = decodedRank
        self.alpha = decodedAlpha
        self.useDoRA = try container.decodeIfPresent(Bool.self, forKey: .useDoRA) ?? true
        self.bucketToAdapter = try container.decodeIfPresent([String: String].self, forKey: .bucketToAdapter) ?? [:]
        self.stochasticEquityHead = try container.decodeIfPresent(String.self, forKey: .stochasticEquityHead)
        self.metadata = try container.decodeIfPresent([String: String].self, forKey: .metadata)
    }

    public static func load(from url: URL) throws -> NardeDomainAdaptersConfig {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw NardeExpertError.missingFile(url.lastPathComponent)
        }
        let data = try Data(contentsOf: url)
        do {
            return try JSONDecoder().decode(NardeDomainAdaptersConfig.self, from: data)
        } catch {
            throw NardeExpertError.invalidConfig("Malformed \(url.lastPathComponent): \(error.localizedDescription)")
        }
    }

    public func resolvedAdapterName(for requested: String) -> String {
        if adapterNames.contains(requested) { return requested }
        if let mapped = bucketToAdapter[requested] { return mapped }
        return requested
    }

    public func adapterName(for variant: BackgammonVariant) -> String {
        let preferred: String = switch variant {
        case .shortBackgammon: "backgammon_short"
        case .longNarde: "narde_long"
        }
        let byRaw = resolvedAdapterName(for: variant.rawValue)
        if adapterNames.contains(byRaw) { return byRaw }
        return resolvedAdapterName(for: preferred)
    }

    public func supportsVariant(_ variant: BackgammonVariant) -> Bool {
        adapterNames.contains(adapterName(for: variant))
    }
}

public struct NardeDenseLayer: Sendable, Equatable {
    public let inFeatures: Int
    public let outFeatures: Int
    public let weight: [Float]
    public let bias: [Float]

    public init(
        inFeatures: Int,
        outFeatures: Int,
        weight: [Float],
        bias: [Float]
    ) throws(NardeExpertError) {
        guard inFeatures > 0, outFeatures > 0 else {
            throw .invalidConfig("Layer dimensions must be positive")
        }
        guard weight.count == outFeatures * inFeatures, bias.count == outFeatures else {
            throw .invalidSafetensors("Dense layer shape mismatch (\(outFeatures)x\(inFeatures))")
        }
        guard weight.allSatisfy(\.isFinite), bias.allSatisfy(\.isFinite) else {
            throw .nonFiniteWeight("dense_\(outFeatures)x\(inFeatures)")
        }
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
        self.weight = weight
        self.bias = bias
    }

    func forward(_ input: [Float], applySiLU: Bool) -> [Float] {
        var out = [Float](repeating: 0, count: outFeatures)
        weight.withUnsafeBufferPointer { wBuf in
            input.withUnsafeBufferPointer { xBuf in
                for row in 0 ..< outFeatures {
                    let rowBase = row * inFeatures
                    var acc: Float = bias[row]
                    for col in 0 ..< inFeatures {
                        acc += wBuf[rowBase + col] * xBuf[col]
                    }
                    if applySiLU {
                        let clamped = max(Float(-80.0), min(Float(80.0), acc))
                        out[row] = acc / (1.0 + exp(-clamped))
                    } else {
                        out[row] = acc
                    }
                }
            }
        }
        return out
    }
}

public struct NardeVariantEquityHead: Sendable, Equatable {
    public static let inputDimensions = 1536
    public static let hidden1Dimensions = 512
    public static let hidden2Dimensions = 256
    public static let outputDimensions = 5
    public static let defaultRMSEps: Float = 1e-5

    public let adapterName: String
    public let normWeight: [Float]
    public let fc1: NardeDenseLayer
    public let fc2: NardeDenseLayer
    public let out: NardeDenseLayer
    public let rmsEps: Float

    public init(
        adapterName: String,
        normWeight: [Float],
        fc1: NardeDenseLayer,
        fc2: NardeDenseLayer,
        out: NardeDenseLayer,
        rmsEps: Float = NardeVariantEquityHead.defaultRMSEps
    ) throws(NardeExpertError) {
        guard rmsEps.isFinite, rmsEps > 0 else {
            throw .invalidConfig("rmsEps must be positive and finite")
        }
        guard normWeight.count == Self.inputDimensions,
              fc1.inFeatures == Self.inputDimensions, fc1.outFeatures == Self.hidden1Dimensions,
              fc2.inFeatures == Self.hidden1Dimensions, fc2.outFeatures == Self.hidden2Dimensions,
              out.inFeatures == Self.hidden2Dimensions, out.outFeatures == Self.outputDimensions else {
            throw .invalidSafetensors("Invalid stochastic equity head dimensions for \(adapterName)")
        }
        guard normWeight.allSatisfy(\.isFinite) else {
            throw .nonFiniteWeight("stochastic_equity_head.\(adapterName).norm.weight")
        }
        self.adapterName = adapterName
        self.normWeight = normWeight
        self.fc1 = fc1
        self.fc2 = fc2
        self.out = out
        self.rmsEps = rmsEps
    }

    public func rawLogits(latentFeatures: [Float]) throws(NardeExpertError) -> [Float] {
        guard latentFeatures.count == Self.inputDimensions else {
            throw .invalidInputDimension(expected: Self.inputDimensions, actual: latentFeatures.count)
        }
        guard latentFeatures.allSatisfy(\.isFinite) else {
            throw .nonFiniteWeight("latentFeatures")
        }
        var sumSq: Float = 0
        for value in latentFeatures { sumSq += value * value }
        let invRms = 1.0 / sqrt(sumSq / Float(Self.inputDimensions) + rmsEps)
        var normalized = [Float](repeating: 0, count: Self.inputDimensions)
        for i in 0 ..< Self.inputDimensions {
            normalized[i] = latentFeatures[i] * invRms * normWeight[i]
        }
        let h1 = fc1.forward(normalized, applySiLU: true)
        let h2 = fc2.forward(h1, applySiLU: true)
        return out.forward(h2, applySiLU: false)
    }

    public func evaluate(latentFeatures: [Float]) throws(NardeExpertError) -> BackgammonEquityEstimate {
        let logits = try rawLogits(latentFeatures: latentFeatures)
        let pWin = Self.sigmoid(Double(logits[0]))
        let pGammon = pWin * Self.sigmoid(Double(logits[1]))
        let pBackgammon = pGammon * Self.sigmoid(Double(logits[2]))
        let pLoseGammon = (1.0 - pWin) * Self.sigmoid(Double(logits[3]))
        let pLoseBackgammon = pLoseGammon * Self.sigmoid(Double(logits[4]))
        return BackgammonEquityEstimate(
            pWin: pWin,
            pGammon: pGammon,
            pBackgammon: pBackgammon,
            pLoseGammon: pLoseGammon,
            pLoseBackgammon: pLoseBackgammon
        )
    }

    private static func sigmoid(_ x: Double) -> Double {
        1.0 / (1.0 + exp(-max(-60.0, min(60.0, x))))
    }
}

public struct NardeStochasticEquityHead: Sendable, Equatable {
    public let shortBackgammon: NardeVariantEquityHead
    public let longNarde: NardeVariantEquityHead

    public init(shortBackgammon: NardeVariantEquityHead, longNarde: NardeVariantEquityHead) {
        self.shortBackgammon = shortBackgammon
        self.longNarde = longNarde
    }

    public func head(for variant: BackgammonVariant) -> NardeVariantEquityHead {
        switch variant {
        case .shortBackgammon: shortBackgammon
        case .longNarde: longNarde
        }
    }

    public static func load(
        from url: URL,
        rmsEps: Float = NardeVariantEquityHead.defaultRMSEps
    ) throws -> NardeStochasticEquityHead {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw NardeExpertError.missingFile(url.lastPathComponent)
        }
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        return try load(fromSafetensorsData: data, rmsEps: rmsEps)
    }

    public static func load(
        fromSafetensorsData data: Data,
        rmsEps: Float = NardeVariantEquityHead.defaultRMSEps
    ) throws(NardeExpertError) -> NardeStochasticEquityHead {
        let header: SolverSafetensorsHeader
        do {
            header = try SolverSafetensorsHeader.parseHeader(data: data)
        } catch {
            throw NardeExpertError(from: error)
        }
        let shortHead = try loadVariantHead(
            adapterName: "backgammon_short", header: header, data: data, rmsEps: rmsEps)
        let longHead = try loadVariantHead(
            adapterName: "narde_long", header: header, data: data, rmsEps: rmsEps)
        return NardeStochasticEquityHead(shortBackgammon: shortHead, longNarde: longHead)
    }

    public func leafEvaluator(
        latentEncoder: @escaping @Sendable (BackgammonNardeEnv) -> [Float]
    ) -> BackgammonNeuralLeafEvaluator {
        BackgammonNeuralLeafEvaluator { env in
            let features = latentEncoder(env)
            return (try? head(for: env.variant).evaluate(latentFeatures: features))
                ?? BackgammonEquityEstimate(pWin: 0.5)
        }
    }

    private static func loadVariantHead(
        adapterName: String,
        header: SolverSafetensorsHeader,
        data: Data,
        rmsEps: Float
    ) throws(NardeExpertError) -> NardeVariantEquityHead {
        let prefix = "stochastic_equity_head.\(adapterName)"
        do {
            let normW = try header.readFloat32Array(
                name: "\(prefix).norm.weight", shape: [NardeVariantEquityHead.inputDimensions], data: data)
            let fc1 = try NardeDenseLayer(
                inFeatures: NardeVariantEquityHead.inputDimensions,
                outFeatures: NardeVariantEquityHead.hidden1Dimensions,
                weight: try header.readFloat32Array(name: "\(prefix).fc1.weight", shape: [512, 1536], data: data),
                bias: try header.readFloat32Array(name: "\(prefix).fc1.bias", shape: [512], data: data)
            )
            let fc2 = try NardeDenseLayer(
                inFeatures: NardeVariantEquityHead.hidden1Dimensions,
                outFeatures: NardeVariantEquityHead.hidden2Dimensions,
                weight: try header.readFloat32Array(name: "\(prefix).fc2.weight", shape: [256, 512], data: data),
                bias: try header.readFloat32Array(name: "\(prefix).fc2.bias", shape: [256], data: data)
            )
            let out = try NardeDenseLayer(
                inFeatures: NardeVariantEquityHead.hidden2Dimensions,
                outFeatures: NardeVariantEquityHead.outputDimensions,
                weight: try header.readFloat32Array(name: "\(prefix).out.weight", shape: [5, 256], data: data),
                bias: try header.readFloat32Array(name: "\(prefix).out.bias", shape: [5], data: data)
            )
            return try NardeVariantEquityHead(
                adapterName: adapterName, normWeight: normW, fc1: fc1, fc2: fc2, out: out, rmsEps: rmsEps)
        } catch let err as NardeExpertError {
            throw err
        } catch let err as SolverSafetensorsError {
            throw NardeExpertError(from: err)
        } catch {
            throw .invalidSafetensors("\(error.localizedDescription)")
        }
    }
}

public struct NardeAdapterHeaderSummary: Sendable, Equatable {
    public let adapterName: String
    public let tensorCount: Int
    public let doraLayerCount: Int
    public let hasEmbeddingDeltas: Bool
    public let hasActionClassifierScaleDelta: Bool
}

public struct NardeExpertBundle: Sendable, Equatable {
    public static let defaultHuggingFaceRepo = "goodmai/basalt-ts-v3-narde-expert"
    public static let configFilename = "domain_adapters_config.json"
    public static let defaultEquityHeadFilename = "stochastic_equity_head.safetensors"

    public let config: NardeDomainAdaptersConfig
    public let equityHead: NardeStochasticEquityHead
    public let shortAdapter: NardeAdapterHeaderSummary?
    public let longAdapter: NardeAdapterHeaderSummary?

    public init(
        config: NardeDomainAdaptersConfig,
        equityHead: NardeStochasticEquityHead,
        shortAdapter: NardeAdapterHeaderSummary?,
        longAdapter: NardeAdapterHeaderSummary?
    ) {
        self.config = config
        self.equityHead = equityHead
        self.shortAdapter = shortAdapter
        self.longAdapter = longAdapter
    }

    public func leafEvaluator(
        latentEncoder: @escaping @Sendable (BackgammonNardeEnv) -> [Float]
    ) -> BackgammonNeuralLeafEvaluator {
        equityHead.leafEvaluator(latentEncoder: latentEncoder)
    }

    public static func load(
        from directory: URL,
        verifyAdapters: Bool = true,
        rmsEps: Float = NardeVariantEquityHead.defaultRMSEps
    ) throws -> NardeExpertBundle {
        let config = try NardeDomainAdaptersConfig.load(from: directory.appending(path: configFilename))
        guard config.supportsVariant(.shortBackgammon), config.supportsVariant(.longNarde) else {
            throw NardeExpertError.invalidConfig("Config must support backgammon_short and narde_long")
        }
        let headFilename = config.stochasticEquityHead ?? defaultEquityHeadFilename
        guard isSafeRelativeFilename(headFilename) else {
            throw NardeExpertError.invalidConfig("Unsafe stochastic_equity_head path \(headFilename)")
        }
        let head = try NardeStochasticEquityHead.load(from: directory.appending(path: headFilename), rmsEps: rmsEps)
        guard verifyAdapters else {
            return NardeExpertBundle(config: config, equityHead: head, shortAdapter: nil, longAdapter: nil)
        }
        let shortName = config.adapterName(for: .shortBackgammon)
        let longName = config.adapterName(for: .longNarde)
        let shortSummary = try inspectAdapterHeader(
            at: directory.appending(path: "adapter_\(shortName).safetensors"),
            adapterName: shortName,
            expectedRank: config.rank
        )
        let longSummary = try inspectAdapterHeader(
            at: directory.appending(path: "adapter_\(longName).safetensors"),
            adapterName: longName,
            expectedRank: config.rank
        )
        return NardeExpertBundle(config: config, equityHead: head, shortAdapter: shortSummary, longAdapter: longSummary)
    }

    public static func inspectAdapterHeader(
        at url: URL,
        adapterName: String,
        expectedRank: Int
    ) throws(NardeExpertError) -> NardeAdapterHeaderSummary {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw .missingFile(url.lastPathComponent)
        }
        let header: SolverSafetensorsHeader
        do {
            header = try SolverSafetensorsHeader.parseHeader(from: url)
        } catch {
            throw NardeExpertError(from: error)
        }
        return try summarizeAdapterHeader(header, adapterName: adapterName, expectedRank: expectedRank)
    }

    static func summarizeAdapterHeader(
        _ header: SolverSafetensorsHeader,
        adapterName: String,
        expectedRank: Int
    ) throws(NardeExpertError) -> NardeAdapterHeaderSummary {
        guard !header.tensors.isEmpty else {
            throw .invalidSafetensors("Adapter \(adapterName) contains zero tensors")
        }
        var doraCount = 0
        var loraACount = 0
        var hasEmbed = false
        var hasScaleDelta = false
        for (key, desc) in header.tensors {
            guard desc.dtype == "F32" else {
                throw .unexpectedDType(name: key, expected: "F32", actual: desc.dtype)
            }
            if key.hasSuffix(".adapters.\(adapterName).lora_a") {
                guard desc.shape.count == 2, desc.shape[0] == expectedRank else {
                    throw .unexpectedShape(name: key, expected: [expectedRank, -1], actual: desc.shape)
                }
                loraACount += 1
            } else if key.hasSuffix(".adapters.\(adapterName).lora_b") {
                guard desc.shape.count == 2, desc.shape[1] == expectedRank else {
                    throw .unexpectedShape(name: key, expected: [-1, expectedRank], actual: desc.shape)
                }
            } else if key.hasSuffix(".adapters.\(adapterName).dora_m") {
                doraCount += 1
            } else if key.hasSuffix(".adapters.\(adapterName).scale_delta") {
                hasScaleDelta = true
            } else if key.hasSuffix(".deltas.\(adapterName)") || key.hasSuffix(".pos_deltas.\(adapterName)") {
                hasEmbed = true
            }
        }
        guard loraACount > 0 else {
            throw .missingTensor("*.adapters.\(adapterName).lora_a")
        }
        return NardeAdapterHeaderSummary(
            adapterName: adapterName,
            tensorCount: header.tensors.count,
            doraLayerCount: doraCount,
            hasEmbeddingDeltas: hasEmbed,
            hasActionClassifierScaleDelta: hasScaleDelta
        )
    }

    private static func isSafeRelativeFilename(_ name: String) -> Bool {
        !name.isEmpty && !name.contains("/") && !name.contains("\\") && !name.contains("..")
    }
}
