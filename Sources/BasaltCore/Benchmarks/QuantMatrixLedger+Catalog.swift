import Foundation

public struct QuantMatrixCanonicalEntry: Sendable, Codable, Equatable, Hashable {
    public let category: QuantMatrixCategory
    public let formatID: String

    public init(category: QuantMatrixCategory, formatID: String) {
        self.category = category
        self.formatID = formatID
    }
}

extension QuantMatrixLedger {
    public static let canonicalPTQRecipeFormatIDs: [String] = [
        "sinq",
        "a-sinq",
        "autoround",
        "omniquant",
        "spinquant",
        "loftq",
        "qpissa",
        "ir-qlora",
    ]

    public static let canonicalExternalImporterFormatIDs: [String] = [
        "hf:bnb:nf4",
        "hf:bnb:fp4",
        "hf:bnb:int8",
        "hf:hqq",
        "hf:bitnet",
        "hf:quark",
        "hf:aqlm",
        "hf:vptq",
        "hf:gptq-marlin",
        "hf:awq-marlin",
        "hf:quanto",
        "exl2",
        "torchao",
        "hf:fp6_llm",
        "hf:eetq",
    ]

    public static var canonicalRecipeAndImporterEntries: [QuantMatrixCanonicalEntry] {
        canonicalExternalImporterFormatIDs.map { QuantMatrixCanonicalEntry(category: .externalImporters, formatID: $0) }
            + canonicalPTQRecipeFormatIDs.map { QuantMatrixCanonicalEntry(category: .ptqRecipes, formatID: $0) }
    }

    public static func pendingRecipeAndImporterRows(modelRepo: String = "TBD") -> [QuantMatrixRow] {
        let provenance = QuantMatrixProvenance(modelRepo: modelRepo, commitSHA: "", runDateISO8601: "", logPath: nil)
        let measurements = QuantMatrixMeasurements(probeStatus: .notMeasured, fallbackCount: 0, notes: "Pending real-model Gate C")
        return canonicalRecipeAndImporterEntries.map { entry in
            QuantMatrixRow(
                formatID: entry.formatID,
                category: entry.category,
                status: .pending,
                provenance: provenance,
                measurements: measurements
            )
        }
    }
}
