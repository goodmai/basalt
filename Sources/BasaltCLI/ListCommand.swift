import ArgumentParser
import BasaltCore
import Foundation

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
struct ListCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "list",
        abstract: "List locally downloaded models",
        aliases: ["ls"]
    )

    @Option(name: .shortAndLong, help: "Filter by repo ID substring")
    var search: String?

    @Flag(name: .long, help: "Output in machine-readable JSON format")
    var json: Bool = false

    @OptionGroup var filter: ModelFilterOptions

    mutating func run() async throws {
        try await Self.runListing(search: search, filter: filter, json: json)
    }

    static func runListing(
        search: String?,
        json: Bool,
        root: URL = ModelCache.root
    ) throws {
        var query = ModelFilterQuery()
        if let trimmed = search?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty {
            query.search = trimmed
        }
        try renderListing(
            models: ModelCache.localModels(in: root, filter: query),
            query: query,
            json: json,
            root: root
        )
    }

    static func runListing(
        search: String?,
        filter: ModelFilterOptions,
        json: Bool,
        root: URL = ModelCache.root
    ) async throws {
        let query = try filter.toQuery(search: search)
        let ramBudget = await ModelFilterPicker.currentRAMBudgetBytes(whenNeeded: query.fitsRAM)
        let models = ModelCache.localModels(in: root, filter: query, ramBudgetBytes: ramBudget)
        try renderListing(models: models, query: query, json: json, root: root)
    }

    private static func renderListing(
        models: [LocalCachedModel],
        query: ModelFilterQuery,
        json: Bool,
        root: URL
    ) throws {
        if json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.dateEncodingStrategy = .iso8601
            print(String(decoding: try encoder.encode(models), as: UTF8.self))
            return
        }

        if models.isEmpty {
            if query.hasActiveFilters {
                print("No locally downloaded models matching the requested filters.")
            } else {
                print("No locally downloaded models found.")
            }
            print(dim("Cache: \(root.path)"))
            print(dim("Download one with: basalt models download <repo-id>"))
            return
        }

        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd HH:mm"

        let idWidth = max(48, min(72, models.map(\.id.count).max() ?? 48))
        print(bold("\nDownloaded models:\n"))
        print("  \(padded("MODEL", idWidth))  \(padded("QUANT", 8))  \(padded("BITS", 5))  \(padded("SIZE", 10))  MODIFIED")
        print("  " + String(repeating: "─", count: idWidth + 46))

        var totalBytes: Int64 = 0
        for model in models {
            totalBytes += model.sizeBytes
            let quant = model.quantization ?? "—"
            let bits = model.bitWidth.map { ModelDescriptorFacets.trimDecimal($0) } ?? "—"
            let modified = model.modifiedAt.map { formatter.string(from: $0) } ?? "—"
            print("  \(padded(model.id, idWidth))  \(padded(quant, 8))  \(padded(bits, 5))  \(padded(formatBytes(model.sizeBytes), 10))  \(dim(modified))")
        }

        print()
        let noun = models.count == 1 ? "model" : "models"
        print("  \(models.count) \(noun), \(formatBytes(totalBytes)) total")
        print(dim("  Cache: \(root.path)"))
    }
}
