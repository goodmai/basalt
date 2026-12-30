import Foundation

extension ModelInspector {
    struct StandaloneContainer {
        let name: String
        let bytes: Int64
        let bits: Int
        let description: String
        let labels: String
    }

    static func inspectContainers(
        at url: URL, direct: Bool, weights: [URL], modelId: String, hub: HuggingFaceHub?
    ) async -> Report? {
        let root = direct ? url.deletingLastPathComponent() : url
        let (mode, format) = standaloneFormat(weights)
        do throws(BasaltError) {
            var containers: [StandaloneContainer] = []
            if mode == "strata-sk" {
                guard weights.count == 1, let file = weights.first else {
                    throw .modelConfigurationInvalid(path: url.path, reason: "Ambiguous standalone .strata checkpoint")
                }
                containers.append(try strataContainer(at: file, under: root))
            } else if weights.isEmpty {
                guard let file = direct ? url : try GGUFCheckpointFiles.singlePrimary(in: root) else { return nil }
                containers.append(try ggufContainer(at: file, under: root))
            } else {
                for file in weights {
                    containers.append(try neutrinoContainer(at: file, under: root))
                }
                if !direct, !containers.contains(where: { $0.labels == Neutrino2ContainerKind.fv51Mac1.rawValue }) {
                    throw .modelConfigurationInvalid(path: url.path, reason: "missing FV51MAC1 target weights")
                }
            }
            var files: [HubFileVerdict]?
            if let hub {
                let snapshot = HubSnapshot(directory: root)
                files = direct
                    ? await snapshot.verify(hub: hub, names: [url.lastPathComponent])
                    : await snapshot.verify(hub: hub)
            }
            return try standaloneReport(containers, at: url, modelId: modelId, mode: mode, files: files)
        } catch {
            return Report(
                modelId: modelId, path: url.path, intact: false, totalShards: 0,
                totalSizeBytes: 0, totalSizeFormatted: formatBytes(0), detectedBitWidth: 0,
                bitWidthDescription: "Invalid \(format) checkpoint",
                quantizationMode: mode, groupSize: nil,
                tensorDtype: "unknown", shardFiles: [], errors: [error.localizedDescription]
            )
        }
    }

    private static func standaloneFormat(_ weights: [URL]) -> (mode: String, name: String) {
        if weights.isEmpty { return ("gguf", "GGUF") }
        if weights.contains(where: { $0.pathExtension.lowercased() == "strata" }) { return ("strata-sk", "Strata-SK") }
        return ("neutrino2", "Neutrino-2")
    }

    private static func standaloneReport(
        _ containers: [StandaloneContainer], at url: URL, modelId: String, mode: String, files: [HubFileVerdict]?
    ) throws(BasaltError) -> Report {
        let mismatches = (files ?? []).filter { $0.verified == .mismatch }.map(\.name)
        let failed = Set(mismatches)
        var shards: [ShardInfo] = []
        var total: Int64 = 0
        for item in containers {
            let (next, overflow) = total.addingReportingOverflow(item.bytes)
            guard !overflow else { throw .weightsCorrupted(path: url.path, reason: "container size overflow") }
            total = next
            shards.append(ShardInfo(
                name: item.name, sizeBytes: item.bytes, sizeFormatted: formatBytes(item.bytes),
                valid: !failed.contains(item.name)
            ))
        }
        return Report(
            modelId: modelId, path: url.path, intact: failed.isEmpty, totalShards: shards.count,
            totalSizeBytes: total, totalSizeFormatted: formatBytes(total),
            detectedBitWidth: containers.map(\.bits).max() ?? 0,
            bitWidthDescription: containers.map(\.description).joined(separator: ", "),
            quantizationMode: mode, groupSize: nil,
            tensorDtype: Set(containers.map(\.labels)).sorted().joined(separator: ", "),
            shardFiles: shards, errors: mismatches.map { "Digest mismatch: \($0)" }, files: files
        )
    }

    private static func neutrinoContainer(
        at file: URL, under root: URL
    ) throws(BasaltError) -> StandaloneContainer {
        let header: Neutrino2ContainerHeader
        do {
            header = try Neutrino2ContainerReader.readHeader(at: file, under: root)
        } catch {
            throw .weightsCorrupted(path: file.path, reason: String(describing: error))
        }
        let width = validateNeutrino2Header(header)
        guard width != .invalid, let bytes = Int64(exactly: header.fileSize) else {
            throw .weightsCorrupted(path: file.path, reason: "invalid Neutrino-2 tensor directory or byte span")
        }
        return StandaloneContainer(
            name: file.lastPathComponent, bytes: bytes, bits: width.bits,
            description: width.description, labels: header.kind.rawValue
        )
    }
}
