import Foundation

extension ModelInspector {
    static func strataContainer(at file: URL, under root: URL) throws(BasaltError) -> StandaloneContainer {
        let data = try StrataSKContainerIndex.mappedFile(file, under: root)
        let index = try StrataSKContainerIndex.read(data: data, url: file)
        guard index.expertDirectory.isEmpty, index.sections[4].byteLength == 0 else {
            throw .modelConfigurationInvalid(path: file.path, reason: "Cannot verify .strata expert bodies")
        }
        return try strataTrunk(index.manifest, file: file, bytes: data.count)
    }

    static func strataTrunk(
        _ manifest: StrataSKManifest, file: URL, bytes: Int
    ) throws(BasaltError) -> StandaloneContainer {
        var packedBits = 0
        var denseBits = 0
        var payload = 0
        var params = 0
        var formats = Set<String>()
        for item in manifest.trunkTensors {
            let count = try item.validatedCount(limit: bytes)
            guard count <= Int.max - params, item.bytes <= bytes - payload else {
                throw .weightsCorrupted(path: item.name, reason: "Invalid total .strata size")
            }
            payload += item.bytes
            params += count
            if let packed = item.packedFormat {
                packedBits = max(packedBits, packed.nominalBits)
                formats.insert(packed.rawValue)
            } else {
                denseBits = max(denseBits, item.bytes / count * 8)
                formats.insert(item.format.uppercased())
            }
        }
        guard params > 0 else {
            throw .weightsCorrupted(path: file.path, reason: "Missing .strata trunk tensors")
        }
        let rate = String(format: "%.4f", locale: Locale(identifier: "en_US_POSIX"), Double(payload) * 8 / Double(params))
        let labels = formats.sorted().joined(separator: ", ")
        return StandaloneContainer(
            name: file.lastPathComponent, bytes: Int64(bytes), bits: packedBits > 0 ? packedBits : denseBits,
            description: "Strata-SK \(labels) (\(rate) bpw payload)", labels: labels
        )
    }
}
