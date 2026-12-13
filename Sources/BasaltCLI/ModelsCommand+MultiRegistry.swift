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

    @Argument(help: "Search query")
    var query: String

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
        switch registry {
        case .huggingFace:
            let config = try HubMirrorConfig.resolved(hfOverride: mirror)
            let hub = HuggingFaceHub(endpoint: config.effectiveHFEndpoint)
            let models = try await hub.listModels(search: query, limit: limit)
            if json { try printJSON(models) } else { printModelTable(models) }
        case .modelScope:
            let config = try HubMirrorConfig.resolved(msOverride: mirror)
            let client = ModelScopeHubClient(config: config, token: BasaltEnvironment.live.msToken)
            let localIDs = Set(ModelCache.localModels().map(\.id))
            let models = try await client.searchModels(query: query, limit: limit, localInventory: localIDs)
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

    @Argument(help: "Repository ID (org/name)")
    var repo: String

    func validate() throws {
        guard let parsed = ModelRegistrySource(parsing: source), parsed != .local else {
            throw ValidationError("--source must be 'hf' or 'ms'")
        }
        try HubMirrorConfig.validateRepoId(repo)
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
        let queue = DownloadQueueStore()
        let dest = ModelCache.cacheDir(for: repo)
        let job = try await queue.enqueue(DownloadJobItem(
            source: registry,
            repoId: repo,
            destinationPath: dest.path,
            mirrorURL: registry == .huggingFace ? config.hfMirrorURL : config.msMirrorURL,
            selectedFiles: files
        ))
        if queueOnly || registry == .modelScope {
            let path = await queue.fileURL.path
            printSuccess("Enqueued \(repo) (\(registry.rawValue)) as job \(job.id) → \(path)")
            return
        }
        let hub = HuggingFaceHub(endpoint: config.effectiveHFEndpoint, requireVerified: requireVerified)
        let saved = try await hub.download(repoId: repo, onFile: DownloadProgressReporter().callAsFunction)
        _ = try await queue.markCompleted(id: job.id)
        printSuccess("Pulled \(repo) to \(saved.path)")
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

    mutating func run() async throws {
        let envDirs = BasaltEnvironment.live.modelDirectories
        let dirs = (modelDirs + envDirs).map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let report = LocalLibraryScanner.scanAll(
            modelDirs: dirs,
            includeOllama: includeOllama,
            includeLMStudio: includeLMStudio
        )
        if json {
            try printJSON(report)
            return
        }
        if report.models.isEmpty {
            print("No local models discovered.")
        } else {
            for model in report.models {
                let vision = model.mmprojPath != nil ? " +vision" : ""
                print("  [\(model.source.rawValue)/\(model.format.rawValue)\(vision)] \(model.id)  \(model.sizeHuman)  \(model.primaryPath)")
            }
        }
    }
}
