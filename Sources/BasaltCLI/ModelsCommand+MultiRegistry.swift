import ArgumentParser
import BasaltCore
import Foundation

struct SearchSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "search",
        abstract: "Search Hugging Face or ModelScope registries (supports custom mirrors)"
    )

    @Option(name: .long, help: "Registry source: hf | ms (default: hf)")
    var source: String = "hf"

    @Option(name: .customLong("mirror"), help: "Custom HF or ModelScope mirror base URL")
    var mirror: String?

    @Option(name: .shortAndLong, help: "Maximum number of results")
    var limit: Int = 20

    @Flag(name: .long, help: "Output JSON")
    var json: Bool = false

    @OptionGroup var filter: ModelFilterOptions

    @Argument(help: "Search query (optional when filter flags are set)")
    var query: String?

    func validate() throws {
        guard let parsed = ModelRegistrySource(parsing: source), parsed != .local else {
            throw ValidationError("--source must be 'hf' or 'ms'")
        }
        if let mirror {
            try HubMirrorConfig.validateBaseURL(mirror)
        }
    }

    mutating func run() async throws {
        guard let registry = ModelRegistrySource(parsing: source) else { throw ExitCode.failure }
        let filterQuery = try filter.toQuery(search: query, limit: limit)
        let ramBudget = await ModelFilterPicker.currentRAMBudgetBytes(whenNeeded: filterQuery.fitsRAM)
        switch registry {
        case .huggingFace:
            let config = try HubMirrorConfig.resolved(hfOverride: mirror)
            let hub = HuggingFaceHub(endpoint: config.effectiveHFEndpoint)
            let models = try await hub.searchCatalog(filter: filterQuery, ramBudgetBytes: ramBudget)
            if json { try printJSON(models) } else { print(ModelListTable.hub(models)) }
        case .modelScope:
            let config = try HubMirrorConfig.resolved(msOverride: mirror)
            let client = ModelScopeHubClient(config: config, token: BasaltEnvironment.live.msToken)
            let localIDs = Set(ModelCache.localModels().map(\.id))
            let models = try await client.searchModels(
                filter: filterQuery,
                localInventory: localIDs,
                ramBudgetBytes: ramBudget
            )
            if json {
                try printJSON(models)
            } else {
                for item in models {
                    let mark = item.alreadyDownloaded ? "★" : " "
                    print("  \(mark) \(item.id)  downloads=\(item.downloads)  likes=\(item.likes)")
                }
            }
        case .local:
            throw ExitCode.failure
        }
    }
}

struct PullSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "pull",
        abstract: "Enqueue or download a model from Hugging Face or ModelScope with custom mirror & selective file support"
    )

    @Option(name: .long, help: "Registry source: hf | ms (default: hf)")
    var source: String = "hf"

    @Option(name: .customLong("mirror"), help: "Custom HF or ModelScope mirror base URL")
    var mirror: String?

    @Option(name: .long, parsing: .upToNextOption, help: "Selective files to pull (e.g. model.gguf mmproj.gguf)")
    var files: [String] = []

    @Flag(name: .customLong("queue-only"), help: "Persist to ~/.basalt/download-queue.json without blocking")
    var queueOnly: Bool = false

    @Flag(name: .customLong("require-verified"), help: "Require SHA-256 verification")
    var requireVerified: Bool = false

    @OptionGroup var filter: ModelFilterOptions

    @Argument(help: "Repository ID (org/name; optional when filter flags or --pick are set)")
    var repo: String?

    func validate() throws {
        guard let parsed = ModelRegistrySource(parsing: source), parsed != .local else {
            throw ValidationError("--source must be 'hf' or 'ms'")
        }
        if let repo {
            try HubMirrorConfig.validateRepoId(repo)
        } else if !filter.hasSelectionTrigger {
            throw ValidationError("Pass a repository ID (org/name) or filter flags / --pick to choose a model.")
        }
        if let mirror {
            try HubMirrorConfig.validateBaseURL(mirror)
        }
    }

    mutating func run() async throws {
        guard let registry = ModelRegistrySource(parsing: source) else { throw ExitCode.failure }
        let config = try HubMirrorConfig.resolved(
            hfOverride: registry == .huggingFace ? mirror : nil,
            msOverride: registry == .modelScope ? mirror : nil
        )
        let resolvedRepo: String
        if let explicit = filter.explicitID(repo) {
            resolvedRepo = explicit
        } else {
            guard let picked = try await pickRepository(registry: registry, config: config) else {
                print("Cancelled.")
                return
            }
            resolvedRepo = picked
        }
        let queue = DownloadQueueStore()
        let dest = ModelCache.cacheDir(for: resolvedRepo)
        let job = try await queue.enqueue(DownloadJobItem(
            source: registry,
            repoId: resolvedRepo,
            destinationPath: dest.path,
            mirrorURL: registry == .huggingFace ? config.hfMirrorURL : config.msMirrorURL,
            selectedFiles: files
        ))
        if queueOnly || registry == .modelScope {
            let path = await queue.fileURL.path
            printSuccess("Enqueued \(resolvedRepo) (\(registry.rawValue)) as job \(job.id) → \(path)")
            return
        }
        let hub = HuggingFaceHub(endpoint: config.effectiveHFEndpoint, requireVerified: requireVerified)
        let saved = try await hub.download(repoId: resolvedRepo, onFile: DownloadProgressReporter().callAsFunction)
        _ = try await queue.markCompleted(id: job.id)
        printSuccess("Pulled \(resolvedRepo) to \(saved.path)")
    }

    private func pickRepository(registry: ModelRegistrySource, config: HubMirrorConfig) async throws -> String? {
        let query = try filter.toQuery(limit: 20)
        let showFit = registry == .huggingFace && !filter.first
        let ramBudget = await ModelFilterPicker.currentRAMBudgetBytes(whenNeeded: query.fitsRAM || showFit)
        switch registry {
        case .huggingFace:
            let hub = HuggingFaceHub(endpoint: config.effectiveHFEndpoint)
            let models = try await hub.searchCatalog(filter: query, ramBudgetBytes: ramBudget)
            switch ModelFilterPicker.planSelection(ids: models.map(\.id), filter: filter, autoSelectSingle: true) {
            case .empty:
                printError("No Hugging Face models match the requested filters.")
                throw ExitCode.failure
            case .selected(let id):
                return id
            case .needsInteractive:
                print(ModelListTable.hub(models, numbered: true, ramBudgetBytes: ramBudget))
                print()
                guard let idx = ModelFilterPicker.promptNumberedChoice(count: models.count) else { return nil }
                return models[idx].id
            }
        case .modelScope:
            let client = ModelScopeHubClient(config: config, token: BasaltEnvironment.live.msToken)
            let localIDs = Set(ModelCache.localModels().map(\.id))
            let models = try await client.searchModels(filter: query, localInventory: localIDs, ramBudgetBytes: ramBudget)
            switch ModelFilterPicker.planSelection(ids: models.map(\.id), filter: filter, autoSelectSingle: true) {
            case .empty:
                printError("No ModelScope models match the requested filters.")
                throw ExitCode.failure
            case .selected(let id):
                return id
            case .needsInteractive:
                for (idx, item) in models.enumerated() {
                    print("  \(padded("\(idx + 1)", 3))  \(item.id)  downloads=\(item.downloads)  likes=\(item.likes)")
                }
                print()
                guard let idx = ModelFilterPicker.promptNumberedChoice(count: models.count) else { return nil }
                return models[idx].id
            }
        case .local:
            throw ExitCode.failure
        }
    }
}

struct DiscoverSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "discover",
        abstract: "Zero-copy read-only discovery of local MLX/GGUF dirs, Ollama, and LM Studio model stores"
    )

    @Option(name: .customLong("model-dir"), help: "Additional local model directory to scan (repeatable)")
    var modelDirs: [String] = []

    @Flag(name: .customLong("include-ollama"), help: "Include zero-copy scan of ~/.ollama/models")
    var includeOllama: Bool = false

    @Flag(name: .customLong("include-lmstudio"), help: "Include zero-copy scan of ~/.lmstudio/models")
    var includeLMStudio: Bool = false

    @Flag(name: .long, help: "Output JSON")
    var json: Bool = false

    @OptionGroup var filter: ModelFilterOptions

    mutating func run() async throws {
        let envDirs = BasaltEnvironment.live.modelDirectories
        let dirs = (modelDirs + envDirs).map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let rawReport = LocalLibraryScanner.scanAll(
            modelDirs: dirs,
            includeOllama: includeOllama,
            includeLMStudio: includeLMStudio
        )
        let query = try filter.toQuery()
        let ramBudget = await ModelFilterPicker.currentRAMBudgetBytes(whenNeeded: query.fitsRAM)
        let models = query.hasAnyCriteria
            ? ModelFilterMatcher.filterAndSort(rawReport.models, by: query, ramBudgetBytes: ramBudget) { item in
                let dirURL = URL(fileURLWithPath: item.directoryPath)
                let modified = (try? dirURL.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate)
                let config = ModelCache.inspectConfig(at: dirURL)
                return ModelFacetExtractor.extract(
                    id: item.id,
                    tags: [item.format.rawValue],
                    config: config,
                    metadata: ModelFacetMetadata(sizeBytes: item.sizeBytes, modifiedAt: modified)
                )
            }
            : rawReport.models
        if json {
            if query.hasAnyCriteria {
                struct FilteredScanReport: Encodable {
                    let models: [DiscoveredLocalModel]
                    let warnings: [String]
                    let scannedRoots: [String]
                }
                try printJSON(FilteredScanReport(
                    models: models,
                    warnings: rawReport.warnings,
                    scannedRoots: rawReport.scannedRoots
                ))
            } else {
                try printJSON(rawReport)
            }
            return
        }
        if models.isEmpty {
            print("No local models discovered.")
        } else {
            for model in models {
                let vision = model.mmprojPath != nil ? " +vision" : ""
                print("  [\(model.source.rawValue)/\(model.format.rawValue)\(vision)] \(model.id)  \(model.sizeHuman)  \(model.primaryPath)")
            }
        }
    }
}
