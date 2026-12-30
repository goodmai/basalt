import Foundation

extension ModelInspector {
    static func ggufContainer(at file: URL, under root: URL) throws(BasaltError) -> StandaloneContainer {
        guard HubPathContainment.isSafePathComponent(file.lastPathComponent),
              HubPathContainment.isContainedOrHubBlob(file, under: root),
              let path = HubPathContainment.canonicalPath(file.path)
        else { throw .modelConfigurationInvalid(path: file.path, reason: "GGUF file escapes checkpoint root") }
        let (header, bytes) = try GGUFHeaderValidator.readValidatedHeader(resolvedPath: path, displayPath: file.path)
        let width = try standaloneWidth(header, file: file)
        return StandaloneContainer(
            name: file.lastPathComponent, bytes: bytes, bits: width.bits,
            description: width.description, labels: width.labels
        )
    }

    private static func standaloneWidth(
        _ header: GGUFHeaderInfo, file: URL
    ) throws(BasaltError) -> (bits: Int, description: String, labels: String) {
        let name = file.lastPathComponent.lowercased()
        if name.range(of: #"-[0-9]{5}-of-[0-9]{5}\.gguf$"#, options: .regularExpression) != nil,
           !name.hasSuffix("-00001-of-00001.gguf") {
            throw .modelConfigurationInvalid(path: file.path, reason: "expected a single GGUF, found split shard")
        }
        switch header.metadata["split.count"] {
        case nil, .uint(1), .int(1): break
        default: throw .modelConfigurationInvalid(path: file.path, reason: "expected a single GGUF part")
        }
        let breakdown = header.quantBreakdown()
        guard let dominant = breakdown.dominantQuantType, let type = GGMLType(name: dominant),
              header.tensors.allSatisfy({ $0.ggmlType != nil })
        else { throw .modelConfigurationInvalid(path: file.path, reason: "unsupported GGUF quantization") }
        let bits = ModelFitAnalyzer.nominalBitWidth(for: type)
        let labels = breakdown.entries.map { entry in
            (ModelFacetExtractor.ggufFormat(entry.typeName)?.quant ?? entry.typeName).uppercased()
        }.sorted().joined(separator: ", ")
        let prefix = breakdown.isMixedQuant ? "mixed " : ""
        let bpw = String(format: "%.3f", breakdown.effectiveBitsPerWeight)
        return (bits, "\(prefix)\(bits)-bit nominal (GGUF \(labels), \(bpw) bpw)", labels)
    }
}
