import BasaltSolver
import Darwin
import Foundation
import MLX
import MLXNN

public enum TSV4CheckpointError: Error, Sendable, Equatable {
    case missingFile(String)
    case missingTensor(String)
    case invalidManifest(String)
    case shapeMismatch(tensor: String, expected: [Int], actual: [Int])
    case nonFiniteTensor(String)
    case unexpectedExternalAdapters(schemaVersion: Int)
}

public struct TSV4BTXExpertWeights {
    public let family: MacroCognitiveFamily
    public let gateWeight: MLXArray
    public let upWeight: MLXArray
    public let downWeight: MLXArray

    public init(family: MacroCognitiveFamily, gateWeight: MLXArray, upWeight: MLXArray, downWeight: MLXArray) {
        self.family = family
        self.gateWeight = gateWeight
        self.upWeight = upWeight
        self.downWeight = downWeight
    }
}

public struct TSV4BTXExpertPackingSpec: Sendable, Equatable, Codable {
    public let layerIndex: Int
    public let layerPrefix: String
    public let numSharedExperts: Int
    public let numRoutedExperts: Int
    public let hiddenDim: Int
    public let intermediateDim: Int
    public let familySlotAssignments: [MacroCognitiveFamily]

    enum CodingKeys: String, CodingKey {
        case layerIndex = "layer_index"
        case layerPrefix = "layer_prefix"
        case numSharedExperts = "num_shared_experts"
        case numRoutedExperts = "num_routed_experts"
        case hiddenDim = "hidden_dim"
        case intermediateDim = "intermediate_dim"
        case familySlotAssignments = "family_slot_assignments"
    }

    public init(layerIndex: Int, config: TSV4DualRouterConfig, familySlotAssignments: [MacroCognitiveFamily]? = nil) {
        self.layerIndex = layerIndex
        self.layerPrefix = "blocks.\(layerIndex).moe"
        self.numSharedExperts = config.numSharedExperts
        self.numRoutedExperts = config.numRoutedExperts
        self.hiddenDim = config.latentDimensions
        self.intermediateDim = config.moeIntermediateSize
        self.familySlotAssignments = familySlotAssignments ?? config.defaultBTXFamilyAssignments()
    }
}

extension TSV4BTXExpertPackingSpec {
    public static func defaultLayerSpecs(
        config: TSV4DualRouterConfig,
        familyAssignments: [MacroCognitiveFamily]? = nil
    ) -> [TSV4BTXExpertPackingSpec] {
        (0 ..< config.condLayers).map { idx in
            TSV4BTXExpertPackingSpec(layerIndex: idx, config: config, familySlotAssignments: familyAssignments)
        }
    }

    public static func packRoutedExperts(
        _ experts: [TSV4BTXExpertWeights],
        layerPrefix: String
    ) throws(TSV4CheckpointError) -> [String: MLXArray] {
        guard let first = experts.first else {
            throw .invalidManifest("BTX expert packing requires at least one expert")
        }
        guard first.gateWeight.ndim == 2, first.upWeight.ndim == 2, first.downWeight.ndim == 2 else {
            throw .invalidManifest("BTX expert weights must be 2D matrices")
        }
        let inter = first.gateWeight.dim(0)
        let hidden = first.gateWeight.dim(1)
        for (idx, exp) in experts.enumerated() {
            try validateMatrix(exp.gateWeight, expected: [inter, hidden], name: "\(layerPrefix).expert_\(idx).gate_proj")
            try validateMatrix(exp.upWeight, expected: [inter, hidden], name: "\(layerPrefix).expert_\(idx).up_proj")
            try validateMatrix(exp.downWeight, expected: [hidden, inter], name: "\(layerPrefix).expert_\(idx).down_proj")
        }
        return [
            "\(layerPrefix).switch_mlp.gate_proj.weight": MLX.stacked(experts.map { $0.gateWeight.asType(.float32) }, axis: 0),
            "\(layerPrefix).switch_mlp.up_proj.weight": MLX.stacked(experts.map { $0.upWeight.asType(.float32) }, axis: 0),
            "\(layerPrefix).switch_mlp.down_proj.weight": MLX.stacked(experts.map { $0.downWeight.asType(.float32) }, axis: 0),
        ]
    }

    public static func packRoutedModules(
        _ experts: [SolverSwiGLUExpert],
        layerPrefix: String,
        assignments: [MacroCognitiveFamily]
    ) throws(TSV4CheckpointError) -> [String: MLXArray] {
        guard experts.count == assignments.count else {
            throw .invalidManifest("BTX expert module count \(experts.count) != assignments \(assignments.count)")
        }
        let bundles = zip(experts, assignments).map { exp, family in
            TSV4BTXExpertWeights(
                family: family,
                gateWeight: exp.gateProj.weight,
                upWeight: exp.upProj.weight,
                downWeight: exp.downProj.weight
            )
        }
        return try packRoutedExperts(bundles, layerPrefix: layerPrefix)
    }

    public func validatePackedTensors(_ tensors: [String: MLXArray]) throws(TSV4CheckpointError) {
        let gateKey = "\(layerPrefix).gate.weight"
        try requireShapeFinite(tensors, key: gateKey, expected: [numRoutedExperts, hiddenDim])
        try requireShapeFinite(
            tensors,
            key: "\(layerPrefix).switch_mlp.gate_proj.weight",
            expected: [numRoutedExperts, intermediateDim, hiddenDim]
        )
        try requireShapeFinite(
            tensors,
            key: "\(layerPrefix).switch_mlp.up_proj.weight",
            expected: [numRoutedExperts, intermediateDim, hiddenDim]
        )
        try requireShapeFinite(
            tensors,
            key: "\(layerPrefix).switch_mlp.down_proj.weight",
            expected: [numRoutedExperts, hiddenDim, intermediateDim]
        )
        for idx in 0 ..< numSharedExperts {
            let sharedPrefix = "\(layerPrefix).shared_experts.\(idx)"
            try requireShapeFinite(tensors, key: "\(sharedPrefix).gate_proj.weight", expected: [intermediateDim, hiddenDim])
            try requireShapeFinite(tensors, key: "\(sharedPrefix).up_proj.weight", expected: [intermediateDim, hiddenDim])
            try requireShapeFinite(tensors, key: "\(sharedPrefix).down_proj.weight", expected: [hiddenDim, intermediateDim])
        }
    }

    private static func validateMatrix(_ arr: MLXArray, expected: [Int], name: String) throws(TSV4CheckpointError) {
        guard arr.shape == expected else {
            throw .shapeMismatch(tensor: name, expected: expected, actual: arr.shape)
        }
        guard SolverDualRouterV4Loader.isFiniteArray(arr) else {
            throw .nonFiniteTensor(name)
        }
    }

    private func requireShapeFinite(_ tensors: [String: MLXArray], key: String, expected: [Int]) throws(TSV4CheckpointError) {
        guard let arr = tensors[key] else { throw .missingTensor(key) }
        guard arr.shape == expected else { throw .shapeMismatch(tensor: key, expected: expected, actual: arr.shape) }
        guard SolverDualRouterV4Loader.isFiniteArray(arr) else { throw .nonFiniteTensor(key) }
    }
}

public struct TSV4CheckpointManifest: Sendable, Equatable, Codable {
    public let schemaVersion: Int
    public let modelType: String
    public let architecture: String
    public let requiresExternalAdapters: Bool
    public let weightsFilename: String
    public let tensorCount: Int
    public let config: TSV4DualRouterConfig
    public let btxPacking: [TSV4BTXExpertPackingSpec]
    public let perLayerRouterLoadBias: [[Float]]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case modelType = "model_type"
        case architecture
        case requiresExternalAdapters = "requires_external_adapters"
        case weightsFilename = "weights_filename"
        case tensorCount = "tensor_count"
        case config
        case btxPacking = "btx_packing"
        case perLayerRouterLoadBias = "per_layer_router_load_bias"
    }

    public init(
        config: TSV4DualRouterConfig,
        tensorCount: Int,
        perLayerRouterLoadBias: [[Float]],
        btxPacking: [TSV4BTXExpertPackingSpec],
        weightsFilename: String = SolverDualRouterV4Loader.defaultWeightsFilename
    ) {
        self.schemaVersion = config.schemaVersion
        self.modelType = config.modelType
        self.architecture = config.architecture
        self.requiresExternalAdapters = config.schemaVersion < 4
        self.weightsFilename = weightsFilename
        self.tensorCount = tensorCount
        self.config = config
        self.btxPacking = btxPacking
        self.perLayerRouterLoadBias = perLayerRouterLoadBias
    }

    public func validate() throws {
        try config.validate()
        guard schemaVersion >= 4, schemaVersion == config.schemaVersion,
              modelType == config.modelType, architecture == config.architecture else {
            throw TSV4CheckpointError.invalidManifest("manifest metadata disagrees with config")
        }
        guard !weightsFilename.isEmpty, !weightsFilename.contains("/"), !weightsFilename.contains("\\"),
              weightsFilename != ".", weightsFilename != ".." else {
            throw TSV4CheckpointError.invalidManifest("invalid weightsFilename '\(weightsFilename)'")
        }
        guard !requiresExternalAdapters else {
            throw TSV4CheckpointError.unexpectedExternalAdapters(schemaVersion: schemaVersion)
        }
        guard btxPacking.count == config.condLayers, perLayerRouterLoadBias.count == config.condLayers else {
            throw TSV4CheckpointError.invalidManifest("manifest layers must match config.condLayers (\(config.condLayers))")
        }
        for (idx, spec) in btxPacking.enumerated() {
            guard spec.layerIndex == idx,
                  spec.layerPrefix == "blocks.\(idx).moe",
                  spec.hiddenDim == config.latentDimensions,
                  spec.intermediateDim == config.moeIntermediateSize,
                  spec.numSharedExperts == config.numSharedExperts,
                  spec.numRoutedExperts == config.numRoutedExperts,
                  spec.familySlotAssignments.count == config.numRoutedExperts else {
                throw TSV4CheckpointError.invalidManifest("invalid BTX packing spec at layer \(idx)")
            }
            let row = perLayerRouterLoadBias[idx]
            guard row.count == config.numRoutedExperts, row.allSatisfy(\.isFinite) else {
                throw TSV4CheckpointError.invalidManifest("invalid routerLoadBias row at layer \(idx)")
            }
        }
    }
}

public struct LoadedTSV4DualRouterCheckpoint {
    public let manifest: TSV4CheckpointManifest
    public let config: TSV4DualRouterConfig
    public let model: SolverDualRouterV4Model

    public var requiresExternalAdapters: Bool { manifest.requiresExternalAdapters }
}

public enum SolverDualRouterV4Loader {
    public static let manifestFilename = "manifest_v4.json"
    public static let configFilename = "config.json"
    public static let defaultWeightsFilename = "model.safetensors"

    @discardableResult
    public static func save(
        model: SolverDualRouterV4Model,
        to directory: URL,
        familyAssignments: [MacroCognitiveFamily]? = nil
    ) throws -> TSV4CheckpointManifest {
        try model.config.validate()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var tensors: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            tensors[key] = value
        }
        var perLayerBias: [[Float]] = []
        perLayerBias.reserveCapacity(model.blocks.count)
        for (idx, block) in model.blocks.enumerated() {
            perLayerBias.append(block.moe.routerLoadBias)
            tensors["blocks.\(idx).moe.router_load_bias"] = MLXArray(block.moe.routerLoadBias).asType(.float32)
        }
        let packing = TSV4BTXExpertPackingSpec.defaultLayerSpecs(
            config: model.config, familyAssignments: familyAssignments)
        let manifest = TSV4CheckpointManifest(
            config: model.config,
            tensorCount: tensors.count,
            perLayerRouterLoadBias: perLayerBias,
            btxPacking: packing
        )
        try manifest.validate()
        let metadata: [String: String] = [
            "schema_version": String(manifest.schemaVersion),
            "architecture": manifest.architecture,
            "requires_external_adapters": "false",
        ]
        try MLX.save(arrays: tensors, metadata: metadata, url: directory.appending(path: defaultWeightsFilename))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: directory.appending(path: manifestFilename), options: .atomic)
        try model.config.encodeConfigJSON(prettyPrinted: true).write(
            to: directory.appending(path: configFilename), options: .atomic)
        return manifest
    }

    private static let maxMetadataBytes = 16 * 1024 * 1024
    private static let maxWeightsBytes = 512 * 1024 * 1024

    private static func readRegularFileNoFollow(at url: URL, maxBytes: Int) throws -> Data {
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw TSV4CheckpointError.missingFile(url.path)
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0,
              (st.st_mode & S_IFMT) == S_IFREG,
              st.st_size >= 0,
              st.st_size <= Int64(maxBytes) else {
            throw TSV4CheckpointError.invalidManifest("Unsafe or oversized checkpoint file: \(url.lastPathComponent)")
        }
        let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
        guard data.count <= maxBytes else {
            throw TSV4CheckpointError.invalidManifest("Oversized checkpoint file: \(url.lastPathComponent)")
        }
        return data
    }

    public static func loadManifest(from directory: URL) throws -> TSV4CheckpointManifest {
        let dirFD = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        guard dirFD >= 0 else {
            throw TSV4CheckpointError.missingFile(directory.path)
        }
        defer { _ = Darwin.close(dirFD) }
        let manifestURL = directory.appending(path: manifestFilename)
        var st = stat()
        if Darwin.fstatat(dirFD, manifestFilename, &st, AT_SYMLINK_NOFOLLOW) == 0 {
            let raw = try readRegularFileNoFollow(at: manifestURL, maxBytes: maxMetadataBytes)
            let manifest = try JSONDecoder().decode(TSV4CheckpointManifest.self, from: raw)
            try manifest.validate()
            return manifest
        }
        let cfgURL = directory.appending(path: configFilename)
        guard Darwin.fstatat(dirFD, configFilename, &st, AT_SYMLINK_NOFOLLOW) == 0 else {
            throw TSV4CheckpointError.missingFile(manifestURL.path)
        }
        let config = try TSV4DualRouterConfig.decodeConfigJSON(readRegularFileNoFollow(at: cfgURL, maxBytes: maxMetadataBytes))
        try config.validate()
        let model = SolverDualRouterV4Model(config: config)
        let paramCount = model.parameters().flattened().count + config.condLayers
        let fallback = TSV4CheckpointManifest(
            config: config,
            tensorCount: paramCount,
            perLayerRouterLoadBias: [[Float]](repeating: config.routerLoadBias, count: config.condLayers),
            btxPacking: TSV4BTXExpertPackingSpec.defaultLayerSpecs(config: config)
        )
        try fallback.validate()
        return fallback
    }

    public static func load(from directory: URL) throws -> LoadedTSV4DualRouterCheckpoint {
        let manifest = try loadManifest(from: directory)
        let weightsURL = directory.appending(path: manifest.weightsFilename)
        let weightsBytes = try readRegularFileNoFollow(at: weightsURL, maxBytes: maxWeightsBytes)
        let tempURL = FileManager.default.temporaryDirectory.appending(path: "tsv4-load-\(UUID().uuidString).safetensors")
        let fd = Darwin.open(tempURL.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw TSV4CheckpointError.missingFile(weightsURL.path)
        }
        do {
            try weightsBytes.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                var offset = 0
                while offset < raw.count {
                    let n = Darwin.write(fd, base.advanced(by: offset), raw.count - offset)
                    if n < 0 {
                        if errno == EINTR { continue }
                        throw TSV4CheckpointError.invalidManifest("Failed staging checkpoint weights")
                    }
                    offset += n
                }
            }
            _ = Darwin.close(fd)
        } catch {
            _ = Darwin.close(fd)
            _ = Darwin.unlink(tempURL.path)
            throw error
        }
        defer { _ = Darwin.unlink(tempURL.path) }
        let loaded = try MLX.loadArrays(url: tempURL)
        let model = SolverDualRouterV4Model(config: manifest.config)
        try validateTensors(loaded, against: model, manifest: manifest)
        let modelParams = loaded.filter { !$0.key.hasSuffix(".router_load_bias") }
        try model.update(parameters: ModuleParameters.unflattened(modelParams), verify: .all)
        for (idx, block) in model.blocks.enumerated() {
            let biasKey = "blocks.\(idx).moe.router_load_bias"
            if let biasArr = loaded[biasKey] {
                block.moe.setLoadBias(biasArr.asType(.float32).asArray(Float.self))
            } else if idx < manifest.perLayerRouterLoadBias.count {
                block.moe.setLoadBias(manifest.perLayerRouterLoadBias[idx])
            }
        }
        eval(model)
        return LoadedTSV4DualRouterCheckpoint(manifest: manifest, config: manifest.config, model: model)
    }

    public static func validateSafetensors(at weightsURL: URL, manifest: TSV4CheckpointManifest) throws -> [String: [Int]] {
        try manifest.validate()
        guard FileManager.default.fileExists(atPath: weightsURL.path) else {
            throw TSV4CheckpointError.missingFile(weightsURL.path)
        }
        let loaded = try MLX.loadArrays(url: weightsURL)
        let templateModel = SolverDualRouterV4Model(config: manifest.config)
        try validateTensors(loaded, against: templateModel, manifest: manifest)
        return loaded.mapValues(\.shape)
    }

    static func isFiniteArray(_ array: MLXArray) -> Bool {
        array.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
    }

    private static func validateTensors(
        _ loaded: [String: MLXArray],
        against model: SolverDualRouterV4Model,
        manifest: TSV4CheckpointManifest
    ) throws {
        for (key, expectedArr) in model.parameters().flattened() {
            guard let actualArr = loaded[key] else {
                throw TSV4CheckpointError.missingTensor(key)
            }
            guard actualArr.shape == expectedArr.shape else {
                throw TSV4CheckpointError.shapeMismatch(tensor: key, expected: expectedArr.shape, actual: actualArr.shape)
            }
            guard isFiniteArray(actualArr) else {
                throw TSV4CheckpointError.nonFiniteTensor(key)
            }
        }
        guard loaded.count == manifest.tensorCount else {
            throw TSV4CheckpointError.invalidManifest("tensor count mismatch: expected \(manifest.tensorCount), got \(loaded.count)")
        }
        for idx in 0 ..< manifest.config.condLayers {
            let biasKey = "blocks.\(idx).moe.router_load_bias"
            if let biasArr = loaded[biasKey] {
                guard biasArr.shape == [manifest.config.numRoutedExperts] else {
                    throw TSV4CheckpointError.shapeMismatch(
                        tensor: biasKey, expected: [manifest.config.numRoutedExperts], actual: biasArr.shape
                    )
                }
                guard isFiniteArray(biasArr) else { throw TSV4CheckpointError.nonFiniteTensor(biasKey) }
            }
        }
        for spec in manifest.btxPacking {
            try spec.validatePackedTensors(loaded)
        }
    }
}
