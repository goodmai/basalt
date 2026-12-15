import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum DFlashDSpineBridgeDirection: String, Codable, Equatable, Sendable { case dflashToDSpine, dspineToDFlash }

public enum DFlashDSpineBridgeError: Error, Equatable, Sendable, LocalizedError {
    case invalidConfig(String), invalidWeights(String), nonZeroTerminalProjection
    case unsupportedVersionFlag(name: String, value: String), pathTraversalRejected(String), ioFailed(String)
    case ownerMismatch(directory: String, existingRoot: String, requestedRoot: String)
    case invalidSample(String), nonFiniteFeatureStates(sampleId: String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfig(let reason): "Invalid bridge configuration: \(reason)"
        case .invalidWeights(let reason): "Invalid bridge weights: \(reason)"
        case .nonZeroTerminalProjection: "Terminal projection selected_prefix_bridge.out.weight must be zero."
        case .unsupportedVersionFlag(let name, let value): "Unsupported version flag \(name)=\(value); only version 1 is supported."
        case .pathTraversalRejected(let path): "Rejected unsafe path outside target directory: \(path)"
        case .ioFailed(let reason): "Bridge I/O failed: \(reason)"
        case .ownerMismatch(let dir, let existing, let req): "Feature directory '\(dir)' belongs to '\(existing)', not '\(req)'."
        case .invalidSample(let reason): "Invalid feature extraction sample: \(reason)"
        case .nonFiniteFeatureStates(let sampleId): "Extracted feature states contain NaN or Inf for sample '\(sampleId)'."
        }
    }
}

public struct DFlashDSpineConversionSummary: Equatable, Sendable {
    public let tensorCount, parameterCount: Int
    public let direction: DFlashDSpineBridgeDirection
    public init(tensorCount: Int, parameterCount: Int, direction: DFlashDSpineBridgeDirection) {
        (self.tensorCount, self.parameterCount, self.direction) = (tensorCount, parameterCount, direction)
    }
}

public enum DFlashDSpineBridgeConverter: Sendable {
    static let bridgePrefix = "selected_prefix_bridge."
    static let injectionPrefix = "injection."
    static let transferCodesKey = "transfer_codes"
    static let convertedFromBanner = "Tencent DSpine export (selected_prefix_bridge.*), by convert_dspine.py"
    static let versionFlags = [
        "draft_block_causal_version", "last_write_refine_version",
        "selected_prefix_bridge.independent_write_version", "selected_prefix_bridge.terminal_disabled_version",
    ]

    public static func dflashConfigToDSpine(
        _ config: [String: TopologyConfigValue]
    ) throws(DFlashDSpineBridgeError) -> [String: TopologyConfigValue] {
        let numLayers = try requirePositiveInt(config["num_hidden_layers"], key: "num_hidden_layers")
        let dflash = try requireObject(config["dflash_config"], key: "dflash_config")
        try validateDFlashInvariants(dflash, numLayers: numLayers)
        let (codeBridge, refine) = (
            try requireObject(dflash["selected_prefix_code_bridge"], key: "dflash_config.selected_prefix_code_bridge"),
            try requireObject(dflash["selected_prefix_last_write_refine"], key: "dflash_config.selected_prefix_last_write_refine")
        )
        let codeSize = try requirePositiveInt(codeBridge["code_size"], key: "selected_prefix_code_bridge.code_size")
        let rank = try requirePositiveInt(codeBridge["rank"], key: "selected_prefix_code_bridge.rank")
        let headTopK = try requirePositiveInt(refine["head_topk"], key: "selected_prefix_last_write_refine.head_topk")
        var output = config
        output["architectures"] = .array([.string("DSpineDraftModel")])
        output["is_causal"] = .bool(true)
        output["dspine_config"] = .object(["transfer_rank": .int(codeSize), "message_size": .int(rank), "top_k": .int(headTopK)])
        output["converted_from"] = .string(convertedFromBanner)
        return output
    }

    public static func dspineConfigToDFlash(
        _ config: [String: TopologyConfigValue]
    ) throws(DFlashDSpineBridgeError) -> [String: TopologyConfigValue] {
        let numLayers = try requirePositiveInt(config["num_hidden_layers"], key: "num_hidden_layers")
        guard config["is_causal"]?.boolValue == true else { throw .invalidConfig("is_causal must be true for DSpineDraftModel") }
        if let architectures = config["architectures"]?.arrayValue, !architectures.contains(.string("DSpineDraftModel")) {
            throw .invalidConfig("architectures must contain DSpineDraftModel")
        }
        let dspine = try requireObject(config["dspine_config"], key: "dspine_config")
        let transferRank = try requirePositiveInt(dspine["transfer_rank"], key: "dspine_config.transfer_rank")
        let messageSize = try requirePositiveInt(dspine["message_size"], key: "dspine_config.message_size")
        let topK = try requirePositiveInt(dspine["top_k"], key: "dspine_config.top_k")
        var output = config
        output["architectures"] = .array([.string("DFlashDraftModel")])
        output["is_causal"] = .bool(true)
        output["dflash_config"] = .object(
            mergedDFlashConfig(existing: config["dflash_config"]?.objectValue ?? [:], numLayers: numLayers, params: (transferRank, messageSize, topK))
        )
        output.removeValue(forKey: "dspine_config")
        output.removeValue(forKey: "converted_from")
        return output
    }

    public static func dflashWeightsToDSpine(_ weights: [String: MLXArray], numLayers: Int) throws(DFlashDSpineBridgeError) -> [String: MLXArray] {
        guard numLayers >= 1 else { throw .invalidWeights("numLayers must be >= 1") }
        let normalized = try stripModelPrefix(weights)
        try validateVersionFlags(in: normalized)
        let bridge = try parseDFlashBridgeTensors(normalized, numLayers: numLayers)
        try validateZeroTerminalProjection(bridge.outWeight)
        var output = normalized.filter { key, _ in !key.hasPrefix(bridgePrefix) && !versionFlags.contains(key) }
        for index in 0 ..< numLayers {
            output["injection.readouts.\(index).weight"] = index < numLayers - 1 ? bridge.earlyReadWeights![index] : bridge.readWeight
            output["injection.writes.\(index).weight"] = bridge.featureWriteWeights[index]
        }
        output["injection.message.weight"] = bridge.prevWeight
        output["injection.receiver_gate.weight"] = bridge.gateWeight
        output["injection.bias"] = bridge.gateBias
        output["injection.predecessor_gate.weight"] = bridge.predecessorGateWeight
        output[transferCodesKey] = bridge.codebook
        return output
    }

    public static func dspineWeightsToDFlash(_ weights: [String: MLXArray], numLayers: Int) throws(DFlashDSpineBridgeError) -> [String: MLXArray] {
        guard numLayers >= 1 else { throw .invalidWeights("numLayers must be >= 1") }
        let normalized = try stripModelPrefix(weights)
        try validateVersionFlags(in: normalized)
        let dspine = try parseDSpineTensors(normalized, numLayers: numLayers)
        var output = normalized.filter { key, _ in !key.hasPrefix(injectionPrefix) && key != transferCodesKey && !versionFlags.contains(key) }
        let earlyCount = numLayers - 1
        output[bridgePrefix + "early_read_weights"] = earlyCount > 0
            ? stacked(Array(dspine.readouts.prefix(earlyCount)), axis: 0)
            : MLXArray.zeros([0, dspine.codeSize, dspine.hiddenSize], dtype: dspine.readouts[0].dtype)
        output[bridgePrefix + "read_weight"] = dspine.readouts[numLayers - 1]
        output[bridgePrefix + "feature_write_weights"] = stacked(dspine.writes, axis: 0)
        output[bridgePrefix + "prev.weight"] = dspine.messageWeight
        output[bridgePrefix + "gate.weight"] = dspine.receiverGateWeight
        output[bridgePrefix + "gate.bias"] = dspine.bias
        output[bridgePrefix + "predecessor_gate.weight"] = dspine.predecessorGateWeight
        output[bridgePrefix + "codebook"] = dspine.transferCodes
        output[bridgePrefix + "out.weight"] = MLXArray.zeros([dspine.codeSize, dspine.rank], dtype: dspine.messageWeight.dtype)
        for flag in versionFlags { output[flag] = MLXArray(Int64(1)) }
        return output
    }

    public static func convertDirectory(
        from sourceDirectory: URL, to destinationDirectory: URL, direction: DFlashDSpineBridgeDirection
    ) throws(DFlashDSpineBridgeError) -> DFlashDSpineConversionSummary {
        try verifyDirectoryWithoutSymlink(sourceDirectory)
        let config = try loadContainedConfig(from: sourceDirectory)
        let isDFlash = direction == .dflashToDSpine
        let convertedConfig = isDFlash ? try dflashConfigToDSpine(config) : try dspineConfigToDFlash(config)
        let numLayers = try requirePositiveInt(convertedConfig["num_hidden_layers"], key: "num_hidden_layers")
        let sourceWeights = try loadContainedSafetensors(from: sourceDirectory)
        let convertedWeights = isDFlash ? try dflashWeightsToDSpine(sourceWeights, numLayers: numLayers) : try dspineWeightsToDFlash(sourceWeights, numLayers: numLayers)
        try writeConvertedDirectory(config: convertedConfig, weights: convertedWeights, to: destinationDirectory)
        return DFlashDSpineConversionSummary(tensorCount: convertedWeights.count, parameterCount: convertedWeights.values.reduce(0) { $0 + $1.size }, direction: direction)
    }
}

extension DFlashDSpineBridgeConverter {
    private static func requirePositiveInt(_ value: TopologyConfigValue?, key: String) throws(DFlashDSpineBridgeError) -> Int {
        guard let intValue = value?.intValue, intValue > 0 else { throw .invalidConfig("\(key) must be a positive integer") }
        return intValue
    }

    private static func requireObject(_ value: TopologyConfigValue?, key: String) throws(DFlashDSpineBridgeError) -> [String: TopologyConfigValue] {
        guard let object = value?.objectValue else { throw .invalidConfig("\(key) must be a JSON object") }
        return object
    }

    private static func validateDFlashInvariants(_ dflash: [String: TopologyConfigValue], numLayers: Int) throws(DFlashDSpineBridgeError) {
        let required: [(String, TopologyConfigValue)] = [
            ("selected_prefix_terminal", .bool(false)), ("selected_prefix_decode_mode", .string("serial")),
            ("selected_prefix_feature_writes", .bool(true)), ("selected_prefix_feature_write_mode", .string("independent")),
            ("draft_block_causal", .bool(true)),
        ]
        for (key, expected) in required where dflash[key] != expected { throw .invalidConfig("dflash_config.\(key) must equal \(expected)") }
        guard let rawLayers = dflash["selected_prefix_feature_layers"]?.arrayValue else {
            throw .invalidConfig("dflash_config.selected_prefix_feature_layers must be an integer array")
        }
        let parsedLayers = rawLayers.compactMap(\.intValue)
        guard parsedLayers.count == rawLayers.count, parsedLayers == Array(1 ... numLayers) else {
            throw .invalidConfig("dflash_config.selected_prefix_feature_layers must equal 1...\(numLayers)")
        }
    }

    private static func mergedDFlashConfig(
        existing: [String: TopologyConfigValue], numLayers: Int, params: (transferRank: Int, messageSize: Int, topK: Int)
    ) -> [String: TopologyConfigValue] {
        var out = existing
        out["selected_prefix_terminal"] = .bool(false)
        out["selected_prefix_decode_mode"] = .string("serial")
        out["selected_prefix_feature_writes"] = .bool(true)
        out["selected_prefix_feature_write_mode"] = .string("independent")
        out["draft_block_causal"] = .bool(true)
        out["selected_prefix_feature_layers"] = .array((1 ... numLayers).map { .int($0) })
        var codeBridge = existing["selected_prefix_code_bridge"]?.objectValue ?? [:]
        codeBridge["code_size"] = .int(params.transferRank)
        codeBridge["rank"] = .int(params.messageSize)
        out["selected_prefix_code_bridge"] = .object(codeBridge)
        var refine = existing["selected_prefix_last_write_refine"]?.objectValue ?? [:]
        refine["head_topk"] = .int(params.topK)
        out["selected_prefix_last_write_refine"] = .object(refine)
        return out
    }
}

extension DFlashDSpineBridgeConverter {
    private struct ParsedDFlashBridge {
        let earlyReadWeights: MLXArray?
        let readWeight, featureWriteWeights, prevWeight, gateWeight, gateBias, predecessorGateWeight, codebook, outWeight: MLXArray
    }

    private struct ParsedDSpineTensors {
        let readouts, writes: [MLXArray]
        let messageWeight, receiverGateWeight, bias, predecessorGateWeight, transferCodes: MLXArray
        let codeSize, hiddenSize, rank: Int
    }

    private static func stripModelPrefix(_ weights: [String: MLXArray]) throws(DFlashDSpineBridgeError) -> [String: MLXArray] {
        var result: [String: MLXArray] = [:]
        result.reserveCapacity(weights.count)
        for (key, value) in weights {
            let normalized = key.hasPrefix("model.") ? String(key.dropFirst("model.".count)) : key
            guard result[normalized] == nil else { throw .invalidWeights("Duplicate tensor key after stripping prefix: \(normalized)") }
            result[normalized] = value
        }
        return result
    }

    private static func validateVersionFlags(in weights: [String: MLXArray]) throws(DFlashDSpineBridgeError) {
        for flag in versionFlags {
            guard let tensor = weights[flag] else { continue }
            guard tensor.size == 1 else { throw .unsupportedVersionFlag(name: flag, value: "shape \(tensor.shape)") }
            eval(tensor)
            let (ok, raw) = Device.withDefaultDevice(.cpu) {
                if tensor.dtype.isFloatingPoint {
                    let v = tensor.asType(.float64).item(Double.self); return (v == 1.0, String(v))
                }
                let v = tensor.asType(.int64).item(Int64.self); return (v == 1, String(v))
            }
            if !ok { throw .unsupportedVersionFlag(name: flag, value: raw) }
        }
    }

    private static func validateZeroTerminalProjection(_ outWeight: MLXArray) throws(DFlashDSpineBridgeError) {
        let bad = (isNaN(outWeight) .|| isInf(outWeight) .|| (outWeight.asType(.float32) .!= Float(0))).any()
        eval(bad)
        if bad.item(Bool.self) { throw .nonZeroTerminalProjection }
    }

    private static func requireTensor(_ weights: [String: MLXArray], key: String) throws(DFlashDSpineBridgeError) -> MLXArray {
        guard let tensor = weights[key] else { throw .invalidWeights("Missing required tensor '\(key)'") }
        return tensor
    }

    private static func parseDFlashBridgeTensors(_ weights: [String: MLXArray], numLayers: Int) throws(DFlashDSpineBridgeError) -> ParsedDFlashBridge {
        let readWeight = try requireTensor(weights, key: bridgePrefix + "read_weight")
        let writes = try requireTensor(weights, key: bridgePrefix + "feature_write_weights")
        let prev = try requireTensor(weights, key: bridgePrefix + "prev.weight")
        let gateW = try requireTensor(weights, key: bridgePrefix + "gate.weight")
        let gateB = try requireTensor(weights, key: bridgePrefix + "gate.bias")
        let predGateW = try requireTensor(weights, key: bridgePrefix + "predecessor_gate.weight")
        let codebook = try requireTensor(weights, key: bridgePrefix + "codebook")
        let outWeight = try requireTensor(weights, key: bridgePrefix + "out.weight")
        guard readWeight.ndim == 2, writes.ndim == 3, writes.dim(0) == numLayers, prev.ndim == 2 else {
            throw .invalidWeights("Unexpected tensor rank or layer count in DFlash bridge tensors")
        }
        let (codeSize, hiddenSize, rank) = (readWeight.dim(0), readWeight.dim(1), prev.dim(0))
        guard codeSize > 0, hiddenSize > 0, rank > 0, codebook.dim(0) > 0,
              prev.dim(1) == codeSize, writes.dim(1) == hiddenSize, writes.dim(2) == rank,
              gateW.shape == [rank, codeSize], gateB.shape == [rank], predGateW.shape == [rank, codeSize],
              codebook.ndim == 2, codebook.dim(1) == codeSize, outWeight.shape == [codeSize, rank] else {
            throw .invalidWeights("Inconsistent DFlash bridge tensor dimensions")
        }
        let early = weights[bridgePrefix + "early_read_weights"]
        let expectedEarlyShape = [numLayers - 1, codeSize, hiddenSize]
        if numLayers > 1 {
            guard early?.shape == expectedEarlyShape else { throw .invalidWeights("selected_prefix_bridge.early_read_weights shape mismatch") }
        } else if let early, early.shape != expectedEarlyShape {
            throw .invalidWeights("selected_prefix_bridge.early_read_weights must be empty for 1 layer")
        }
        return ParsedDFlashBridge(
            earlyReadWeights: early, readWeight: readWeight, featureWriteWeights: writes,
            prevWeight: prev, gateWeight: gateW, gateBias: gateB, predecessorGateWeight: predGateW, codebook: codebook, outWeight: outWeight
        )
    }

    private static func parseDSpineTensors(_ weights: [String: MLXArray], numLayers: Int) throws(DFlashDSpineBridgeError) -> ParsedDSpineTensors {
        let messageWeight = try requireTensor(weights, key: injectionPrefix + "message.weight")
        let receiverGateWeight = try requireTensor(weights, key: injectionPrefix + "receiver_gate.weight")
        let bias = try requireTensor(weights, key: injectionPrefix + "bias")
        let predecessorGateWeight = try requireTensor(weights, key: injectionPrefix + "predecessor_gate.weight")
        let transferCodes = try requireTensor(weights, key: transferCodesKey)
        guard messageWeight.ndim == 2, transferCodes.ndim == 2 else { throw .invalidWeights("injection.message.weight and transfer_codes must be 2D") }
        let (rank, codeSize) = (messageWeight.dim(0), messageWeight.dim(1))
        guard rank > 0, codeSize > 0, transferCodes.dim(0) > 0,
              receiverGateWeight.shape == [rank, codeSize], bias.shape == [rank],
              predecessorGateWeight.shape == [rank, codeSize], transferCodes.dim(1) == codeSize else {
            throw .invalidWeights("Inconsistent DSpine injection tensor dimensions")
        }
        var readouts: [MLXArray] = []
        var writes: [MLXArray] = []
        for index in 0 ..< numLayers {
            let readout = try requireTensor(weights, key: "injection.readouts.\(index).weight")
            let write = try requireTensor(weights, key: "injection.writes.\(index).weight")
            guard readout.ndim == 2, readout.dim(0) == codeSize, readout.dim(1) > 0, write.shape == [readout.dim(1), rank],
                  readouts.first == nil || readout.shape == readouts[0].shape else {
                throw .invalidWeights("Layer \(index) injection readout/write shape mismatch")
            }
            readouts.append(readout)
            writes.append(write)
        }
        return ParsedDSpineTensors(
            readouts: readouts, writes: writes, messageWeight: messageWeight, receiverGateWeight: receiverGateWeight,
            bias: bias, predecessorGateWeight: predecessorGateWeight, transferCodes: transferCodes,
            codeSize: codeSize, hiddenSize: readouts[0].dim(1), rank: rank
        )
    }
}

extension DFlashDSpineBridgeConverter {
    static func verifyDirectoryWithoutSymlink(_ directory: URL) throws(DFlashDSpineBridgeError) {
        var st = stat()
        guard Darwin.lstat(directory.path, &st) == 0 else { throw .ioFailed("Directory does not exist: \(directory.path)") }
        guard (st.st_mode & S_IFMT) == S_IFDIR else { throw .pathTraversalRejected(directory.path) }
    }

    private static func loadContainedConfig(from directory: URL) throws(DFlashDSpineBridgeError) -> [String: TopologyConfigValue] {
        do {
            let data = try HubPathContainment.readContainedFile(directory.appending(component: "config.json"), under: directory, maxBytes: 16_777_216)
            return try JSONDecoder().decode([String: TopologyConfigValue].self, from: data)
        } catch let error as BasaltError { throw .ioFailed(error.localizedDescription) }
        catch { throw .invalidConfig("Failed to decode config.json: \(error.localizedDescription)") }
    }

    private static func loadContainedSafetensors(from directory: URL) throws(DFlashDSpineBridgeError) -> [String: MLXArray] {
        let shards: [URL]
        do {
            shards = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil, options: [.skipsSubdirectoryDescendants])
                .filter { $0.pathExtension == "safetensors" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
        } catch { throw .ioFailed("Cannot list safetensors in \(directory.path): \(error.localizedDescription)") }
        guard !shards.isEmpty else { throw .ioFailed("No .safetensors files found in \(directory.path)") }
        var weights: [String: MLXArray] = [:]
        for shard in shards {
            try verifyContainedRegularFile(shard, under: directory)
            let loaded: [String: MLXArray]
            do { loaded = try MLX.loadArrays(url: shard) }
            catch { throw .ioFailed("Failed to load \(shard.lastPathComponent): \(error.localizedDescription)") }
            for (key, value) in loaded {
                guard weights[key] == nil else { throw .invalidWeights("Duplicate tensor '\(key)' across safetensors shards") }
                weights[key] = value
            }
        }
        return weights
    }

    static func verifyContainedRegularFile(_ fileURL: URL, under directory: URL) throws(DFlashDSpineBridgeError) {
        guard HubPathContainment.isContainedOrHubBlob(fileURL, under: directory),
              let resolved = HubPathContainment.canonicalPath(fileURL.path) else { throw .pathTraversalRejected(fileURL.path) }
        let fd = Darwin.open(resolved, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw .ioFailed("Cannot open regular file \(fileURL.lastPathComponent): \(String(cString: strerror(errno)))") }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { throw .pathTraversalRejected(fileURL.path) }
    }

    private static func writeConvertedDirectory(
        config: [String: TopologyConfigValue], weights: [String: MLXArray], to destinationDirectory: URL
    ) throws(DFlashDSpineBridgeError) {
        do {
            try withTaskCancellationShield {
                try FileManager.default.createDirectory(at: destinationDirectory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                try verifyDirectoryWithoutSymlink(destinationDirectory)
                try writeSafetensorsAtomically(weights, to: destinationDirectory.appending(component: "model.safetensors"), directory: destinationDirectory)
                try writeJSONAtomically(config, to: destinationDirectory.appending(component: "config.json"), directory: destinationDirectory)
            }
        } catch let error as DFlashDSpineBridgeError { throw error }
        catch { throw .ioFailed("Failed writing converted directory: \(error.localizedDescription)") }
    }

    private static func verifyWritableDestination(_ destination: URL, directory: URL) throws {
        guard HubPathContainment.hasRealIntermediateDirectories(destination, under: directory) else { throw DFlashDSpineBridgeError.pathTraversalRejected(destination.path) }
        var st = stat()
        if Darwin.lstat(destination.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK { throw DFlashDSpineBridgeError.pathTraversalRejected(destination.path) }
    }

    static func writeJSONAtomically<T: Encodable>(_ value: T, to destination: URL, directory: URL) throws {
        try verifyWritableDestination(destination, directory: directory)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        let tempURL = directory.appending(component: ".\(destination.lastPathComponent).\(UUID().uuidString).part")
        let fd = Darwin.open(tempURL.path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw DFlashDSpineBridgeError.ioFailed("Cannot open staging file \(tempURL.lastPathComponent)") }
        var committed = false
        defer { if !committed { try? FileManager.default.removeItem(at: tempURL) } }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        try handle.write(contentsOf: data)
        try handle.synchronize()
        try handle.close()
        guard Darwin.rename(tempURL.path, destination.path) == 0 else { throw DFlashDSpineBridgeError.ioFailed("Atomic rename failed for \(destination.lastPathComponent)") }
        committed = true
    }

    static func writeSafetensorsAtomically(_ arrays: [String: MLXArray], to destination: URL, directory: URL) throws {
        try verifyWritableDestination(destination, directory: directory)
        eval(Array(arrays.values))
        let stagingDir = directory.appending(component: ".\(destination.lastPathComponent).\(UUID().uuidString).part")
        try FileManager.default.createDirectory(at: stagingDir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? FileManager.default.removeItem(at: stagingDir) }
        let stagedFile = stagingDir.appending(component: destination.lastPathComponent)
        try MLX.save(arrays: arrays, url: stagedFile)
        guard Darwin.chmod(stagedFile.path, 0o600) == 0, Darwin.rename(stagedFile.path, destination.path) == 0 else {
            throw DFlashDSpineBridgeError.ioFailed("Atomic safetensors rename failed for \(destination.lastPathComponent)")
        }
    }
}

public struct HiddenFeatureSample: Equatable, Sendable {
    public let id: String
    public let inputIds: [Int]
    public let promptLen: Int
    public init(id: String, inputIds: [Int], promptLen: Int) { (self.id, self.inputIds, self.promptLen) = (id, inputIds, promptLen) }
}

public struct HiddenFeatureExtractionConfig: Equatable, Sendable {
    public let hiddenSize, maxLength: Int
    public let targetLayerIds: [Int]
    public let ownerRoot: String
    public let skipExisting: Bool
    public init(hiddenSize: Int, targetLayerIds: [Int], maxLength: Int = 2048, ownerRoot: String = ".", skipExisting: Bool = true) {
        (self.hiddenSize, self.targetLayerIds, self.maxLength, self.ownerRoot, self.skipExisting) = (hiddenSize, targetLayerIds, maxLength, ownerRoot, skipExisting)
    }
}

public struct HiddenFeatureRecord {
    public let id: String
    public let inputIds, lossMask, hiddenStates, targetLastHiddenStates: MLXArray
    public func safetensorsArrays() -> [String: MLXArray] {
        ["input_ids": inputIds, "loss_mask": lossMask, "hidden_states": hiddenStates, "target_last_hidden_states": targetLastHiddenStates]
    }
}

public struct HiddenFeatureBatchSummary: Equatable, Sendable {
    public let totalCount, leftOutCount, writtenCount, tokenCount: Int
    public init(totalCount: Int, leftOutCount: Int, writtenCount: Int, tokenCount: Int) {
        (self.totalCount, self.leftOutCount, self.writtenCount, self.tokenCount) = (totalCount, leftOutCount, writtenCount, tokenCount)
    }
}

public struct HiddenFeatureOwnerMetadata: Codable, Equatable, Sendable {
    public let root: String
    public init(root: String) { self.root = root }
}

public enum HiddenFeatureExtractor: Sendable {
    public static func extractSampleRecord(
        sample: HiddenFeatureSample, model: any LanguageModel, hiddenSize: Int,
        targetLayerIds: [Int], maxLength: Int = 2048, dtype: DType = .bfloat16
    ) throws(DFlashDSpineBridgeError) -> HiddenFeatureRecord {
        let length = try validatedSampleLength(sample: sample, maxLength: maxLength)
        guard hiddenSize > 0, !targetLayerIds.isEmpty else { throw .invalidSample("hiddenSize must be > 0 and targetLayerIds non-empty") }
        let tokens = MLXArray(sample.inputIds.prefix(length).map(Int32.init)).reshaped(1, length)
        let probe = DFlash2AuxHiddenProbe(targetLayerIds: targetLayerIds, targetHiddenSize: hiddenSize)
        _ = withForwardProbe(probe) { withBasaltForwardProbe(probe) { model(LMInput.Text(tokens: tokens), cache: nil, state: nil) } }
        for layerId in targetLayerIds where probe.capturedByLayer[layerId] == nil {
            throw .invalidSample("Target layer \(layerId) did not emit hidden states")
        }
        guard let lastResidual = probe.lastResidual else { throw .invalidSample("Target model emitted no residual hidden states") }
        let fused = probe.fusedAuxHidden(fallbackHiddenSize: hiddenSize, batch: 1, seqLen: length)
        let lastHidden = finalNormModule(in: model)?(lastResidual) ?? lastResidual
        return try extractSampleRecord(sample: sample, hiddenStates: fused, targetLastHiddenStates: lastHidden, maxLength: maxLength, dtype: dtype)
    }

    public static func extractSampleRecord(
        sample: HiddenFeatureSample, hiddenStates: MLXArray, targetLastHiddenStates: MLXArray,
        maxLength: Int = 2048, dtype: DType = .bfloat16
    ) throws(DFlashDSpineBridgeError) -> HiddenFeatureRecord {
        let length = try validatedSampleLength(sample: sample, maxLength: maxLength)
        let states2D = try normalizeSequenceTensor(hiddenStates, expectedLength: length, label: "hiddenStates")
        let last2D = try normalizeSequenceTensor(targetLastHiddenStates, expectedLength: length, label: "targetLastHiddenStates")
        let (typedStates, typedLast) = (states2D[0 ..< length, 0...].asType(dtype), last2D[0 ..< length, 0...].asType(dtype))
        try validateFinite(typedStates, sampleId: sample.id)
        try validateFinite(typedLast, sampleId: sample.id)
        let idsArray = MLXArray(sample.inputIds.prefix(length).map(Int64.init))
        let maskArray = MLXArray((0 ..< length).map { $0 >= sample.promptLen ? Int64(1) : Int64(0) })
        eval(idsArray, maskArray, typedStates, typedLast)
        return HiddenFeatureRecord(id: sample.id, inputIds: idsArray, lossMask: maskArray, hiddenStates: typedStates, targetLastHiddenStates: typedLast)
    }

    public static func saveSampleRecord(_ record: HiddenFeatureRecord, to outputDirectory: URL, ownerRoot: String) throws(DFlashDSpineBridgeError) -> URL {
        try validateSafeSampleId(record.id)
        try ensureOwnerMetadata(in: outputDirectory, ownerRoot: ownerRoot)
        try validateFinite(record.hiddenStates, sampleId: record.id)
        try validateFinite(record.targetLastHiddenStates, sampleId: record.id)
        let destination = outputDirectory.appending(component: "\(record.id).safetensors")
        do {
            try withTaskCancellationShield { try DFlashDSpineBridgeConverter.writeSafetensorsAtomically(record.safetensorsArrays(), to: destination, directory: outputDirectory) }
        } catch let error as DFlashDSpineBridgeError { throw error }
        catch { throw .ioFailed("Failed to save feature record '\(record.id)': \(error.localizedDescription)") }
        return destination
    }

    public static func extractBatch(
        samples: [HiddenFeatureSample], model: any LanguageModel, config: HiddenFeatureExtractionConfig, outputDirectory: URL
    ) throws(DFlashDSpineBridgeError) -> HiddenFeatureBatchSummary {
        guard config.hiddenSize > 0, !config.targetLayerIds.isEmpty else {
            throw .invalidSample("hiddenSize must be > 0 and targetLayerIds non-empty")
        }
        try ensureOwnerMetadata(in: outputDirectory, ownerRoot: config.ownerRoot)
        var leftOut = 0
        var todo: [(sample: HiddenFeatureSample, length: Int)] = []
        for sample in samples {
            try validateSafeSampleId(sample.id)
            guard sample.promptLen >= 0, config.maxLength > 0 else { throw .invalidSample("Invalid promptLen/maxLength for '\(sample.id)'") }
            let length = min(sample.inputIds.count, config.maxLength)
            if length - sample.promptLen < 2 { leftOut += 1; continue }
            let targetURL = outputDirectory.appending(component: "\(sample.id).safetensors")
            if config.skipExisting, try regularFileExistsSafely(targetURL, under: outputDirectory) { continue }
            todo.append((sample, length))
        }
        todo.sort { $0.length > $1.length }
        var (writtenCount, tokenCount) = (0, 0)
        for item in todo {
            let record = try extractSampleRecord(sample: item.sample, model: model, hiddenSize: config.hiddenSize, targetLayerIds: config.targetLayerIds, maxLength: config.maxLength)
            _ = try saveSampleRecord(record, to: outputDirectory, ownerRoot: config.ownerRoot)
            writtenCount += 1
            tokenCount += item.length
        }
        return HiddenFeatureBatchSummary(totalCount: samples.count - leftOut, leftOutCount: leftOut, writtenCount: writtenCount, tokenCount: tokenCount)
    }
}

extension HiddenFeatureExtractor {
    private static func validateSafeSampleId(_ id: String) throws(DFlashDSpineBridgeError) {
        guard !id.isEmpty, id != ".", id != "..", !id.hasPrefix("."),
              !id.contains("/"), !id.contains("\\"), !id.contains("\0"), id.utf8.count <= 200 else {
            throw .pathTraversalRejected(id)
        }
    }

    private static func validatedSampleLength(sample: HiddenFeatureSample, maxLength: Int) throws(DFlashDSpineBridgeError) -> Int {
        try validateSafeSampleId(sample.id)
        guard maxLength > 0, sample.promptLen >= 0 else { throw .invalidSample("Invalid maxLength or negative promptLen for '\(sample.id)'") }
        let length = min(sample.inputIds.count, maxLength)
        guard length - sample.promptLen >= 2 else { throw .invalidSample("Sample '\(sample.id)' has fewer than 2 response tokens") }
        return length
    }

    private static func normalizeSequenceTensor(_ tensor: MLXArray, expectedLength: Int, label: String) throws(DFlashDSpineBridgeError) -> MLXArray {
        let reduced: MLXArray
        if tensor.ndim == 3 {
            guard tensor.dim(0) == 1 else { throw .invalidSample("\(label) batch dimension must be 1, got \(tensor.dim(0))") }
            reduced = tensor[0, 0..., 0...]
        } else if tensor.ndim == 2 { reduced = tensor }
        else { throw .invalidSample("\(label) must be 2D or 3D, got \(tensor.ndim)D") }
        guard reduced.dim(0) >= expectedLength, reduced.dim(1) > 0 else { throw .invalidSample("\(label) shape \(reduced.shape) shorter than \(expectedLength)") }
        return reduced
    }

    private static func validateFinite(_ tensor: MLXArray, sampleId: String) throws(DFlashDSpineBridgeError) {
        let bad = (isNaN(tensor) .|| isInf(tensor)).any()
        eval(bad)
        if bad.item(Bool.self) { throw .nonFiniteFeatureStates(sampleId: sampleId) }
    }

    private static func finalNormModule(in model: any LanguageModel) -> (any UnaryLayer)? {
        let names: Set<String> = ["model.norm", "language_model.model.norm", "norm"]
        for (name, module) in model.namedModules() where names.contains(name) {
            if let unary = module as? any UnaryLayer { return unary }
        }
        return nil
    }

    private static func regularFileExistsSafely(_ fileURL: URL, under directory: URL) throws(DFlashDSpineBridgeError) -> Bool {
        var st = stat()
        guard Darwin.lstat(fileURL.path, &st) == 0 else {
            if errno == ENOENT { return false }
            throw .ioFailed("Cannot stat \(fileURL.lastPathComponent)")
        }
        guard (st.st_mode & S_IFMT) == S_IFREG, HubPathContainment.isContainedOrHubBlob(fileURL, under: directory) else {
            throw .pathTraversalRejected(fileURL.path)
        }
        return true
    }

    private static func ensureOwnerMetadata(in directory: URL, ownerRoot: String) throws(DFlashDSpineBridgeError) {
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try DFlashDSpineBridgeConverter.verifyDirectoryWithoutSymlink(directory)
            let ownerURL = directory.appending(component: "owner.json")
            if try regularFileExistsSafely(ownerURL, under: directory) {
                let data = try HubPathContainment.readContainedFile(ownerURL, under: directory, maxBytes: 1_048_576)
                let existing = try JSONDecoder().decode(HiddenFeatureOwnerMetadata.self, from: data)
                guard existing.root == ownerRoot else {
                    throw DFlashDSpineBridgeError.ownerMismatch(directory: directory.path, existingRoot: existing.root, requestedRoot: ownerRoot)
                }
                return
            }
            try withTaskCancellationShield {
                try DFlashDSpineBridgeConverter.writeJSONAtomically(HiddenFeatureOwnerMetadata(root: ownerRoot), to: ownerURL, directory: directory)
            }
        } catch let error as DFlashDSpineBridgeError { throw error }
        catch { throw .ioFailed("Owner metadata check failed for \(directory.path): \(error.localizedDescription)") }
    }
}
