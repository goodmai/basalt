import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation
import Yams

@available(macOS 10.15, macCatalyst 13, iOS 13, tvOS 13, watchOS 6, *)
public struct DatasetsCommand: AsyncParsableCommand {
    public init() {}

    public static let configuration = CommandConfiguration(
        commandName: "datasets",
        abstract: "Inspect curated 10-language scientific & GitHub corpus catalog, validate mixes, and export provenance",
        subcommands: [List.self, Validate.self, Inspect.self],
        defaultSubcommand: List.self
    )

    public static let maxMixFileBytes = 2 * 1024 * 1024

    public static func loadMixRequest(
        fromFile path: String,
        commercialOnlyOverride: Bool
    ) throws(BasaltError) -> CorpusMixRequest {
        let expanded = (path as NSString).expandingTildeInPath
        let data = try PosixIO.readRegularFile(path: expanded, maxBytes: maxMixFileBytes)
        let lower = expanded.lowercased()
        var decoded: CorpusMixRequest
        do {
            if lower.hasSuffix(".yaml") || lower.hasSuffix(".yml") {
                decoded = try YAMLDecoder().decode(CorpusMixRequest.self, from: data)
            } else if let jsonDecoded = try? JSONDecoder().decode(CorpusMixRequest.self, from: data) {
                decoded = jsonDecoded
            } else {
                decoded = try YAMLDecoder().decode(CorpusMixRequest.self, from: data)
            }
        } catch {
            throw .invalidRequestStructure(details: "datasets: invalid mix file \(path): \(error.localizedDescription)")
        }
        if commercialOnlyOverride {
            decoded.compliance.commercialOnly = true
            decoded.compliance.perRecordRightsPolicy = .failClosedCommercial
        }
        return decoded
    }

    public static func writeProvenanceManifest(
        _ manifest: EUAIActProvenanceManifest,
        to path: String
    ) throws(BasaltError) {
        let expanded = (path as NSString).expandingTildeInPath
        let data = try manifest.canonicalJSONData()
        try PosixIO.writeAtomic(data: data, to: URL(fileURLWithPath: expanded))
    }
}

extension DatasetsCommand {
    public struct List: AsyncParsableCommand {
        public init() {}

        public static let configuration = CommandConfiguration(
            commandName: "list",
            abstract: "List curated corpus catalog entries with license & adapter availability metadata"
        )

        @Option(name: .long, help: "Filter by language code (en, fr, es, ru, zh, ar, de, ja, ko, pt, multilingual)")
        public var lang: String?

        @Option(name: .long, help: "Filter by domain (science, code, math, general, agent, biomedical, qa)")
        public var domain: String?

        @Option(name: .long, help: "Filter by stage (pretrain, midtrain, sft, cot, rl)")
        public var stage: String?

        @Option(name: .long, help: "Filter by platform")
        public var platform: String?

        @Flag(name: .long, help: "Show only commercial-metadata-eligible sources")
        public var commercialOnly: Bool = false

        @Flag(name: .long, help: "Show only sources with bundled available adapters")
        public var availableOnly: Bool = false

        @Option(name: .shortAndLong, help: "Substring filter over ID, repo, or license")
        public var search: String?

        @Flag(name: .long, help: "Output JSON")
        public var json: Bool = false

        public mutating func run() async throws {
            var query = CorpusCatalogQuery(commercialOnly: commercialOnly, searchText: search)
            query.availableOnly = availableOnly
            if let lang {
                guard let parsed = CorpusLanguage(rawValue: lang.lowercased()) else {
                    throw ValidationError("Unknown language '\(lang)'")
                }
                query.language = parsed
            }
            if let domain {
                guard let parsed = CorpusDomain(rawValue: domain.lowercased()) else {
                    throw ValidationError("Unknown domain '\(domain)'")
                }
                query.domain = parsed
            }
            if let stage {
                guard let parsed = CorpusStage(rawValue: stage.lowercased()) else {
                    throw ValidationError("Unknown stage '\(stage)'")
                }
                query.stage = parsed
            }
            if let platform {
                guard let parsed = CorpusPlatform.allCases.first(where: { $0.rawValue.lowercased() == platform.lowercased() }) else {
                    throw ValidationError("Unknown platform '\(platform)'")
                }
                query.platform = parsed
            }
            let filtered = GlobalCorpusCatalog.filter(query)
            if json {
                let data = try CanonicalManifestDigest.canonicalJSONData(filtered)
                print(String(decoding: data, as: UTF8.self))
                return
            }
            for entry in filtered {
                let status = entry.available ? "available" : "unavailable(\(entry.unavailableReason ?? "unbundled"))"
                print("\(entry.id)\t\(entry.repoID)\t\(entry.catalogMetadataLicenseSPDX)\t\(entry.licenseClass.rawValue)\t\(status)")
            }
        }
    }

    public struct Validate: AsyncParsableCommand {
        public init() {}

        public static let configuration = CommandConfiguration(
            commandName: "validate",
            abstract: "Validate a weighted corpus mix YAML/JSON file and emit deterministic manifest SHA-256"
        )

        @Option(name: .long, help: "Path to corpus mix YAML or JSON specification")
        public var corpusMix: String

        @Flag(name: .long, help: "Enforce fail-closed commercial-only license gate")
        public var commercialOnly: Bool = false

        @Option(name: .long, help: "Optional output path for EU AI Act provenance manifest JSON")
        public var provenanceOut: String?

        @Flag(name: .long, help: "Output JSON")
        public var json: Bool = false

        public mutating func run() async throws {
            let request = try DatasetsCommand.loadMixRequest(
                fromFile: corpusMix,
                commercialOnlyOverride: commercialOnly
            )
            let validated = try CorpusMixValidator.validate(request)
            if let provenanceOut {
                try DatasetsCommand.writeProvenanceManifest(validated.provenance, to: provenanceOut)
            }
            if json {
                let data = try CanonicalManifestDigest.canonicalJSONData(validated)
                print(String(decoding: data, as: UTF8.self))
                return
            }
            print("mixID=\(validated.mixID) manifestSHA256=\(validated.manifestSHA256) sources=\(validated.resolvedSources.count)")
        }
    }

    public struct Inspect: AsyncParsableCommand {
        public init() {}

        public static let configuration = CommandConfiguration(
            commandName: "inspect",
            abstract: "Run bounded sample inspection & histogram preview for a validated corpus mix"
        )

        @Option(name: .long, help: "Path to corpus mix YAML or JSON specification")
        public var corpusMix: String

        @Flag(name: .long, help: "Enforce fail-closed commercial-only license gate")
        public var commercialOnly: Bool = false

        @Option(name: .long, help: "Contained local root directory for local-contained-jsonl sources")
        public var localRoot: String = FileManager.default.currentDirectoryPath

        @Option(name: .long, help: "Maximum preview rows to include (1...64)")
        public var maxPreviewRows: Int = 8

        @Option(name: .long, help: "Optional output path for EU AI Act provenance manifest JSON")
        public var provenanceOut: String?

        @Flag(name: .long, help: "Output JSON")
        public var json: Bool = false

        public mutating func run() async throws {
            let request = try DatasetsCommand.loadMixRequest(
                fromFile: corpusMix,
                commercialOnlyOverride: commercialOnly
            )
            let validated = try CorpusMixValidator.validate(request)
            let rootURL = URL(fileURLWithPath: (localRoot as NSString).expandingTildeInPath)
            let host = LiveCorpusExecutionHost(localRoot: rootURL)
            let result = try await host.inspectMix(validated, maxPreviewRows: maxPreviewRows)
            if let provenanceOut {
                try DatasetsCommand.writeProvenanceManifest(result.provenance, to: provenanceOut)
            }
            if json {
                let data = try CanonicalManifestDigest.canonicalJSONData(result)
                print(String(decoding: data, as: UTF8.self))
                return
            }
            print("mixID=\(result.mixID) rows=\(result.totalRows) tokens=\(result.totalTokens) fingerprint=\(result.selectedRowsFingerprintSHA256)")
        }
    }
}
