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

        print(bold("\nDownloaded models:\n"))
        print(ModelListTable.local(models, numbered: false))
        print()
        let totalBytes = models.reduce(Int128.zero) { $0 + Int128($1.sizeBytes) }
        let total = Int64(exactly: totalBytes).map(formatBytes) ?? "\(totalBytes) B"
        let noun = models.count == 1 ? "model" : "models"
        print("  \(models.count) \(noun), \(total) total")
        print(dim("  Cache: \(root.path)"))
    }
}
