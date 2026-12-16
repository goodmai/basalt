import BasaltSolver
import Foundation
import MLX
import MLXNN

public struct MultiGameCheckpointInspection: Sendable, Codable, Equatable {
    public let id: String
    public let ecosystem: MultiGameEcosystem
    public let architecture: MultiGameArchitectureKind
    public let variantName: String
    public let geometry: BoardGeometry
    public let safetensorsFile: String
    public let tensorCount: Int
    public let dtypes: [String]
    public let metadata: [String: String]
}

public enum MultiGameCheckpointLoader {
    public static func resolveArchitecture(_ raw: String) -> MultiGameArchitectureKind? {
        let key = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch key {
        case "fairy_stockfish", "fairy_stockfish_nnue", "fairystockfish":
            return .fairyStockfishNNUE
        case "crazyara_risev2", "risev2":
            return .crazyAraRISEv2
        case "crazyara_alphavile", "alphavile":
            return .crazyAraAlphaVile
        case "polygames_resnet", "polygames":
            return .polygamesResNet
        case "ludii_spatial", "ludii_spatial_pattern", "ludii":
            return .ludiiSpatialPattern
        default:
            return MultiGameArchitectureKind(rawValue: key)
        }
    }

    public static func inspect(directory: URL) throws(MultiGameModelError) -> MultiGameCheckpointInspection {
        let (manifest, safetensorsURL, header) = try readManifestAndHeader(directory: directory)
        let dtypes = Array(Set(header.tensors.values.map(\.dtype))).sorted()
        return MultiGameCheckpointInspection(
            id: manifest.id,
            ecosystem: manifest.ecosystem,
            architecture: manifest.architecture,
            variantName: manifest.variantName,
            geometry: manifest.geometry,
            safetensorsFile: safetensorsURL.lastPathComponent,
            tensorCount: header.tensors.count,
            dtypes: dtypes,
            metadata: header.metadata
        )
    }

    public static func loadEvaluator(
        from directory: URL
    ) throws(MultiGameModelError) -> (manifest: MultiGameModelManifest, instance: MultiGameEvaluatorInstance) {
        let (manifest, safetensorsURL, header) = try readManifestAndHeader(directory: directory)
        if manifest.architecture == .fairyStockfishNNUE {
            let network = try FairyStockfishSafetensorsReader.load(manifest: manifest, url: safetensorsURL, header: header)
            return (manifest, .fairyStockfish(network))
        }
        let instance = try MultiGameEvaluatorRegistry.default.buildEvaluator(for: manifest)
        let loaded = try loadMLXArrays(url: safetensorsURL)
        try updateModule(instance: instance, arrays: loaded)
        return (manifest, instance)
    }
}

extension MultiGameCheckpointLoader {
    private static func readManifestAndHeader(
        directory: URL
    ) throws(MultiGameModelError) -> (MultiGameModelManifest, URL, SolverSafetensorsHeader) {
        let manifestURL = directory.appending(path: "manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw .unknownManifest("Missing manifest.json at \(directory.path)")
        }
        let manifest: MultiGameModelManifest
        do {
            let data = try Data(contentsOf: manifestURL)
            manifest = try JSONDecoder().decode(MultiGameModelManifest.self, from: data)
        } catch {
            throw .invalidSpecification("Invalid manifest.json: \(error.localizedDescription)")
        }
        guard manifest.architecture.ecosystem == manifest.ecosystem else {
            throw .invalidSpecification(
                "Manifest ecosystem '\(manifest.ecosystem.rawValue)' mismatches architecture '\(manifest.architecture.rawValue)'"
            )
        }
        guard (1 ... 64).contains(manifest.geometry.width),
              (1 ... 64).contains(manifest.geometry.height),
              (0 ... 32).contains(manifest.geometry.pocketPieceTypes),
              (1 ... 1024).contains(manifest.inputChannels),
              (1 ... 262_144).contains(manifest.policyDim),
              (1 ... 4096).contains(manifest.hiddenDim),
              (1 ... 128).contains(manifest.layerCount) else {
            throw .invalidSpecification(
                "Out-of-bounds manifest spec (board \(manifest.geometry.width)x\(manifest.geometry.height), hid \(manifest.hiddenDim), pol \(manifest.policyDim))"
            )
        }
        let safetensorsURL = try resolveSafetensorsURL(in: directory)
        let header: SolverSafetensorsHeader
        do {
            header = try SolverSafetensorsHeader.parseHeader(from: safetensorsURL)
        } catch {
            throw .invalidTensorShape("Invalid safetensors header: \(error)")
        }
        guard !header.tensors.isEmpty else {
            throw .invalidTensorShape("Safetensors file contains zero tensors")
        }
        try validateHeaderMetadata(header.metadata, manifest: manifest)
        return (manifest, safetensorsURL, header)
    }

    private static func resolveSafetensorsURL(in directory: URL) throws(MultiGameModelError) -> URL {
        let preferred = directory.appending(path: "model.safetensors")
        if FileManager.default.fileExists(atPath: preferred.path) {
            return preferred
        }
        let items: [URL]
        do {
            items = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        } catch {
            throw .invalidSpecification("Cannot read directory \(directory.path): \(error.localizedDescription)")
        }
        let candidates = items.filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard let first = candidates.first else {
            throw .invalidTensorShape("No .safetensors file found in \(directory.path)")
        }
        return first
    }

    private static func validateHeaderMetadata(
        _ metadata: [String: String],
        manifest: MultiGameModelManifest
    ) throws(MultiGameModelError) {
        if let rawArch = metadata["architecture"] {
            guard resolveArchitecture(rawArch) == manifest.architecture else {
                throw .invalidSpecification("Safetensors architecture '\(rawArch)' mismatches '\(manifest.architecture.rawValue)'")
            }
        }
        if let rawW = metadata["board_width"], let w = Int(rawW), w != manifest.geometry.width {
            throw .invalidSpecification("Safetensors board_width \(w) mismatches manifest \(manifest.geometry.width)")
        }
        if let rawH = metadata["board_height"], let h = Int(rawH), h != manifest.geometry.height {
            throw .invalidSpecification("Safetensors board_height \(h) mismatches manifest \(manifest.geometry.height)")
        }
    }

    private static func loadMLXArrays(url: URL) throws(MultiGameModelError) -> [String: MLXArray] {
        do {
            return try MLX.loadArrays(url: url)
        } catch {
            throw .invalidTensorShape("Failed to load MLX safetensors: \(error.localizedDescription)")
        }
    }

    private static func updateModule(
        instance: MultiGameEvaluatorInstance,
        arrays: [String: MLXArray]
    ) throws(MultiGameModelError) {
        let module: Module
        switch instance {
        case .fairyStockfish:
            return
        case .crazyAraRISEv2(let m):
            module = m
        case .crazyAraAlphaVile(let m):
            module = m
        case .polygames(let m):
            module = m
        case .ludii(let m):
            module = m
        }
        for (key, expected) in module.parameters().flattened() {
            guard let actual = arrays[key] else {
                throw .invalidTensorShape("Missing tensor '\(key)'")
            }
            guard actual.shape == expected.shape else {
                throw .invalidTensorShape("Tensor '\(key)' expected shape \(expected.shape), got \(actual.shape)")
            }
            guard actual.dtype == expected.dtype else {
                throw .invalidTensorShape("Tensor '\(key)' expected dtype \(expected.dtype), got \(actual.dtype)")
            }
            let finite = MLX.isFinite(actual).all()
            eval(finite)
            guard finite.item(Bool.self) else {
                throw .invalidTensorShape("Tensor '\(key)' contains non-finite values")
            }
        }
        do {
            try module.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
        } catch {
            throw .invalidTensorShape("Failed to bind weights: \(error.localizedDescription)")
        }
        MLX.eval(module)
    }
}

enum FairyStockfishSafetensorsReader {
    static func load(
        manifest: MultiGameModelManifest,
        url: URL,
        header: SolverSafetensorsHeader
    ) throws(MultiGameModelError) -> FairyStockfishVariantNNUENetwork {
        let spec = manifest.nnueSpec ?? VariantNNUESpec(
            geometry: manifest.geometry,
            halfKADim: max(8, (manifest.hiddenDim / 8) * 8)
        )
        try validateNNUESpecBounds(spec)
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw .invalidTensorShape("Failed to read NNUE safetensors: \(error.localizedDescription)")
        }
        let ftCount = spec.totalFeatureCount
        let fc0Count = try checkedProduct(spec.l2Dim, spec.l1Dim, label: "fc0_weights")
        let fc1Count = try checkedProduct(spec.l3Dim, spec.l2Dim, label: "fc1_weights")
        let ftWeightCount = try checkedProduct(ftCount, spec.halfKADim, label: "ft_weights")
        let stack = VariantNNUELayerStack(
            fc0Weights: try readInt8(name: "fc0_weights", count: fc0Count, header: header, data: data),
            fc0Biases: try readInt32(name: "fc0_biases", count: spec.l2Dim, header: header, data: data),
            fc1Weights: try readInt8(name: "fc1_weights", count: fc1Count, header: header, data: data),
            fc1Biases: try readInt32(name: "fc1_biases", count: spec.l3Dim, header: header, data: data),
            fc2Weights: try readInt8(name: "fc2_weights", count: spec.l3Dim, header: header, data: data),
            fc2Bias: try readInt32(name: "fc2_bias", count: 1, header: header, data: data)[0]
        )
        let weights = FairyStockfishVariantNNUEWeights(
            spec: spec,
            ftBiases: try readInt16(name: "ft_biases", count: spec.halfKADim, header: header, data: data),
            ftWeights: try readInt16(name: "ft_weights", count: ftWeightCount, header: header, data: data),
            ftPsqtWeights: try readInt32(name: "ft_psqt_weights", count: ftCount, header: header, data: data),
            stack: stack
        )
        return try FairyStockfishVariantNNUENetwork(weights: weights)
    }

    private static func validateNNUESpecBounds(_ spec: VariantNNUESpec) throws(MultiGameModelError) {
        guard (1 ... 64).contains(spec.boardWidth),
              (1 ... 64).contains(spec.boardHeight),
              (0 ... 32).contains(spec.pocketPieceTypes),
              (8 ... 4096).contains(spec.halfKADim),
              spec.halfKADim.isMultiple(of: 8),
              (1 ... 128).contains(spec.kingBucketCount),
              (1 ... 64).contains(spec.pieceTypeCount),
              (1 ... 64).contains(spec.maxPocketCount),
              spec.l1Dim == spec.halfKADim * 2,
              (1 ... 1024).contains(spec.l2Dim),
              (1 ... 1024).contains(spec.l3Dim) else {
            throw .invalidSpecification("Out-of-bounds NNUE spec dimensions")
        }
    }

    private static func checkedProduct(_ lhs: Int, _ rhs: Int, label: String) throws(MultiGameModelError) -> Int {
        guard lhs >= 0, rhs >= 0 else {
            throw .invalidTensorShape("Negative dimension on \(label)")
        }
        let (prod, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw .invalidTensorShape("Dimension overflow on \(label)")
        }
        return prod
    }

    private static func readInt8(
        name: String, count: Int, header: SolverSafetensorsHeader, data: Data
    ) throws(MultiGameModelError) -> [Int8] {
        let desc = try checkedDescriptor(name: name, dtype: "I8", count: count, stride: 1, header: header)
        return (0 ..< count).map { Int8(bitPattern: data[desc.startOffset + $0]) }
    }

    private static func readInt16(
        name: String, count: Int, header: SolverSafetensorsHeader, data: Data
    ) throws(MultiGameModelError) -> [Int16] {
        let desc = try checkedDescriptor(name: name, dtype: "I16", count: count, stride: 2, header: header)
        return data.withUnsafeBytes { raw in
            (0 ..< count).map { idx in
                Int16(littleEndian: raw.loadUnaligned(fromByteOffset: desc.startOffset + idx * 2, as: Int16.self))
            }
        }
    }

    private static func readInt32(
        name: String, count: Int, header: SolverSafetensorsHeader, data: Data
    ) throws(MultiGameModelError) -> [Int32] {
        let desc = try checkedDescriptor(name: name, dtype: "I32", count: count, stride: 4, header: header)
        return data.withUnsafeBytes { raw in
            (0 ..< count).map { idx in
                Int32(littleEndian: raw.loadUnaligned(fromByteOffset: desc.startOffset + idx * 4, as: Int32.self))
            }
        }
    }

    private static func checkedDescriptor(
        name: String, dtype: String, count: Int, stride: Int, header: SolverSafetensorsHeader
    ) throws(MultiGameModelError) -> SolverTensorDescriptor {
        guard let desc = header.tensors[name] else {
            throw .invalidTensorShape("Missing tensor '\(name)'")
        }
        guard desc.dtype == dtype else {
            throw .invalidTensorShape("Tensor '\(name)' expected dtype \(dtype), got \(desc.dtype)")
        }
        var shapeCount = 1
        for dim in desc.shape {
            let (next, overflow) = shapeCount.multipliedReportingOverflow(by: dim)
            guard !overflow, dim >= 0 else {
                throw .invalidTensorShape("Tensor '\(name)' shape overflow \(desc.shape)")
            }
            shapeCount = next
        }
        let (byteCount, byteOverflow) = count.multipliedReportingOverflow(by: stride)
        guard !byteOverflow, shapeCount == count, desc.endOffset - desc.startOffset == byteCount else {
            throw .invalidTensorShape("Tensor '\(name)' expected \(count) elements, got shape \(desc.shape)")
        }
        return desc
    }
}
