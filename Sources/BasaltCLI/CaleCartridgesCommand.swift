import ArgumentParser
import BasaltCore
import BasaltInference
import BasaltServer
import Foundation

public struct CaleCartridgesHTTPResponse: Sendable, Equatable {
    public let statusCode: Int
    public let body: Data

    public init(statusCode: Int, body: Data) {
        (self.statusCode, self.body) = (statusCode, body)
    }
}

public protocol CaleCartridgesHTTPTransport: Sendable {
    func send(method: String, url: URL, headers: [String: String], body: Data?) async throws -> CaleCartridgesHTTPResponse
}

public struct URLSessionCaleCartridgesTransport: CaleCartridgesHTTPTransport {
    public let timeoutSeconds: TimeInterval

    public init(timeoutSeconds: TimeInterval = 30) {
        self.timeoutSeconds = timeoutSeconds
    }

    static func configuration() -> URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.httpCookieStorage = nil
        config.urlCredentialStorage = nil
        config.urlCache = nil
        return config
    }

    public func send(
        method: String, url: URL, headers: [String: String], body: Data?
    ) async throws -> CaleCartridgesHTTPResponse {
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.timeoutInterval = timeoutSeconds
        request.httpBody = body
        for (name, value) in headers { request.setValue(value, forHTTPHeaderField: name) }
        let session = URLSession(configuration: Self.configuration())
        defer { session.finishTasksAndInvalidate() }
        let (data, response) = try await session.data(for: request, delegate: NoRedirects())
        return CaleCartridgesHTTPResponse(statusCode: (response as? HTTPURLResponse)?.statusCode ?? 0, body: data)
    }
}

public enum CaleCartridgesRESTBridge: Sendable {
    public static func listResponse(from snapshot: CaleCartridgeInventorySnapshot) -> CaleCartridgeListRESTResponse {
        let epochs = CaleCartridgeEpochMetadata(
            generationID: snapshot.generationID, swapEpoch: snapshot.swapEpoch,
            promptCacheEpoch: snapshot.promptCacheEpoch, kvCacheFenceKey: snapshot.kvCacheFenceKey,
            isSwapping: snapshot.isSwapping
        )
        return CaleCartridgeListRESTResponse(
            backbone: snapshot.backbone, cartridges: snapshot.cartridges,
            activeAlias: snapshot.activeAlias, defaultAlias: snapshot.defaultAlias, epochs: epochs
        )
    }

    public static func swapResponse(from receipt: CaleCartridgeSwapReceipt) -> CaleCartridgeSwapRESTResponse {
        let epochs = CaleCartridgeEpochMetadata(
            generationID: receipt.generationID, swapEpoch: receipt.swapEpoch,
            promptCacheEpoch: receipt.promptCacheEpoch, kvCacheFenceKey: receipt.kvCacheFenceKey
        )
        let metrics = CaleCartridgeSwapMetrics(
            durationMs: receipt.durationMs, traceInvalidated: receipt.traceInvalidated,
            memoryCacheCleared: receipt.memoryCacheCleared
        )
        return CaleCartridgeSwapRESTResponse(
            previousAlias: receipt.previousAlias, activeAlias: receipt.activeAlias,
            sha256: receipt.sha256, budgetCheck: receipt.budgetCheck, epochs: epochs, metrics: metrics
        )
    }

    public static func composeResponse(from receipt: CaleCartridgeComposeReceipt) -> CaleCartridgeComposeRESTResponse {
        let counts = CaleCartridgeTensorCounts(tensors: receipt.tensorCount, elements: receipt.elementCount)
        let artifact = CaleCartridgeArtifactSummary(
            weightsPath: receipt.weightsPath, weightsSHA256: receipt.weightsSHA256, weightsBytes: receipt.weightsBytes,
            manifestPath: receipt.manifestPath, manifestSHA256: receipt.manifestSHA256, counts: counts
        )
        return CaleCartridgeComposeRESTResponse(
            lhsAlias: receipt.lhsAlias, rhsAlias: receipt.rhsAlias, composedAlias: receipt.composedAlias,
            operation: receipt.operation.rawValue, artifact: artifact
        )
    }

    public static func makeControl(
        manager: CaleCartridgeManager,
        allowedRoots: [URL],
        defaultUMABytes: @escaping @Sendable () -> Int64 = { IOGPUMemoryGuard.live().hardCeilingBytes },
        loader: @escaping CaleCartridgeManager.Loader = { _, _ in }
    ) -> CaleCartridgesControl {
        CaleCartridgesControl(
            list: { listResponse(from: await manager.listCartridges()) },
            swap: { req throws(BasaltError) in
                let receipt = try await manager.swap(
                    alias: req.alias, availableUMABytes: req.availableUMABytes ?? defaultUMABytes(),
                    expectedGenerationID: req.expectedGenerationID, loader: loader
                )
                return swapResponse(from: receipt)
            },
            compose: { req throws(BasaltError) in
                let (op, options) = try parseComposeOptions(req)
                let expandedOut = (req.outputDirectory as NSString).expandingTildeInPath
                let receipt = try await manager.compose(
                    lhsAlias: req.lhsAlias, rhsAlias: req.rhsAlias, operation: op,
                    outputDirectory: URL(fileURLWithPath: expandedOut), allowedRoots: allowedRoots, options: options
                )
                return composeResponse(from: receipt)
            }
        )
    }

    public static func makeLiveControl(
        session: CaleLiveCartridgeSession,
        allowedRoots: [URL],
        defaultUMABytes: @escaping @Sendable () -> Int64 = { IOGPUMemoryGuard.live().hardCeilingBytes }
    ) -> CaleCartridgesControl {
        CaleCartridgesControl(
            list: { listResponse(from: await session.listCartridges()) },
            swap: { req throws(BasaltError) in
                let receipt = try await session.swap(
                    alias: req.alias,
                    availableUMABytes: req.availableUMABytes ?? defaultUMABytes(),
                    expectedGenerationID: req.expectedGenerationID
                )
                return swapResponse(from: receipt)
            },
            compose: { req throws(BasaltError) in
                let (op, options) = try parseComposeOptions(req)
                let expandedOut = (req.outputDirectory as NSString).expandingTildeInPath
                let receipt = try await session.compose(
                    lhsAlias: req.lhsAlias, rhsAlias: req.rhsAlias, operation: op,
                    outputDirectory: URL(fileURLWithPath: expandedOut), allowedRoots: allowedRoots, options: options
                )
                return composeResponse(from: receipt)
            }
        )
    }

    private static func parseComposeOptions(
        _ req: CaleCartridgeComposeRESTRequest
    ) throws(BasaltError) -> (CaleTensorComposeOperation, CaleCartridgeComposeOptions) {
        guard let op = CaleTensorComposeOperation.parse(req.operation) else {
            throw .invalidRequestStructure(details: "cale: unsupported compose operation '\(req.operation)'")
        }
        var options = CaleCartridgeComposeOptions(
            tiesDensity: req.tiesDensity ?? 0.2, dareDropRate: req.dareDropRate ?? 0.5,
            slerpT: req.slerpT ?? 0.5, seed: req.seed ?? 42, outputAlias: req.outputAlias
        )
        options.lhsWeight = req.lhsWeight ?? 1.0
        options.rhsWeight = req.rhsWeight ?? 1.0
        options.scalingLambda = req.scalingLambda ?? 1.0
        return (op, options)
    }
}

public struct CaleCartridgesCommand: AsyncParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "cartridges",
        abstract: "List, hot-swap, and algebraically compose CALE specialist and Micro-Jev cartridges (#1817)",
        subcommands: [List.self, Swap.self, Compose.self],
        defaultSubcommand: List.self
    )

    public init() {}

    public struct List: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "list",
            abstract: "List cartridges from a local manifest directory or a running Basalt server"
        )

        @Option(name: .long, help: "Optional local directory or cached Hugging Face repo ID")
        public var repo: String?

        @Option(name: .long, help: "Running Basalt server port when querying live state (default 8080)")
        public var port: Int = CaleCommandCore.defaultPort

        @Flag(name: .long, help: "Emit JSON output")
        public var json = false

        public init() {}

        public mutating func run() async throws {
            var args = ["list"]
            if let repo { args += ["--repo", repo] }
            print(try await CaleCartridgesCommand.execute(arguments: args, json: json, listPort: port))
        }
    }

    public struct Swap: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "swap",
            abstract: "Hot-swap the active CALE cartridge on a running Basalt server"
        )

        @Option(name: .long, help: "Registered cartridge alias to activate")
        public var alias: String

        @Option(name: .long, help: "Running Basalt server port (default 8080)")
        public var port: Int = CaleCommandCore.defaultPort

        @Option(name: .customLong("expected-generation-id"), help: "Optional optimistic concurrency generation ID")
        public var expectedGenerationID: UInt64?

        @Option(name: .customLong("available-uma-bytes"), help: "Optional UMA memory ceiling override in bytes")
        public var availableUMABytes: Int64?

        @Flag(name: .long, help: "Emit JSON output")
        public var json = false

        public init() {}

        public mutating func run() async throws {
            let args = ["swap", "--alias", alias, "--port", String(port)]
            let output = try await CaleCartridgesCommand.execute(
                arguments: args, json: json,
                expectedGenerationID: expectedGenerationID, availableUMABytes: availableUMABytes
            )
            print(output)
        }
    }

    public struct Compose: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "compose",
            abstract: "Compose two CALE cartridges algebraically and write verified safetensors + manifest"
        )

        @Option(name: .long, help: "Left-hand cartridge file or directory")
        public var lhs: String

        @Option(name: .long, help: "Right-hand cartridge file or directory")
        public var rhs: String

        @Option(name: .long, help: "Algebraic operation: add, subtract, average, ties, slerp, orthogonal, dare-ties")
        public var operation: String

        @Option(name: .customLong("out-dir"), help: "Output directory for composed safetensors and manifest")
        public var outDir: String

        @Option(name: .customLong("output-alias"), help: "Optional alias for the composed cartridge")
        public var outputAlias: String?

        @Flag(name: .long, help: "Emit JSON output")
        public var json = false

        public init() {}

        public mutating func run() async throws {
            let args = ["compose", "--lhs", lhs, "--rhs", rhs, "--operation", operation, "--out-dir", outDir]
            let options = CaleCartridgeComposeOptions(outputAlias: outputAlias)
            print(try await CaleCartridgesCommand.execute(arguments: args, json: json, composeOptions: options))
        }
    }
}

extension CaleCartridgesCommand {
    public struct ExecutionConfig: Sendable {
        public var allowedRoots: [URL]
        public var requireExistingInputs: Bool
        public var listPort: Int
        public var expectedGenerationID: UInt64?
        public var availableUMABytes: Int64?
        public var composeOptions: CaleCartridgeComposeOptions
        public var apiKey: String?

        public init(
            allowedRoots: [URL] = CaleCommandCore.defaultAllowedRoots(),
            requireExistingInputs: Bool = false,
            listPort: Int = CaleCommandCore.defaultPort,
            composeOptions: CaleCartridgeComposeOptions = CaleCartridgeComposeOptions(),
            apiKey: String? = BasaltEnvironment().apiKey
        ) {
            (self.allowedRoots, self.requireExistingInputs, self.listPort) = (allowedRoots, requireExistingInputs, listPort)
            (self.composeOptions, self.apiKey) = (composeOptions, apiKey)
        }
    }

    public static func execute(
        arguments: [String],
        json: Bool = false,
        listPort: Int = CaleCommandCore.defaultPort,
        expectedGenerationID: UInt64? = nil,
        availableUMABytes: Int64? = nil,
        composeOptions: CaleCartridgeComposeOptions = CaleCartridgeComposeOptions()
    ) async throws -> String {
        var config = ExecutionConfig(listPort: listPort, composeOptions: composeOptions)
        config.expectedGenerationID = expectedGenerationID
        config.availableUMABytes = availableUMABytes
        return try await execute(arguments: arguments, json: json, config: config, transport: URLSessionCaleCartridgesTransport())
    }

    public static func execute(
        arguments: [String],
        json: Bool,
        config: ExecutionConfig,
        transport: any CaleCartridgesHTTPTransport
    ) async throws -> String {
        let (filteredArgs, flagJSON) = stripJSONFlag(arguments)
        let emitJSON = json || flagJSON
        let action: CaleCartridgesAction
        do {
            action = try CaleCommandCore.parseCartridges(
                filteredArgs, allowedRoots: config.allowedRoots, requireExistingInputs: config.requireExistingInputs
            )
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        switch action {
        case .list(let repo):
            return try await runList(repo: repo, json: emitJSON, config: config, transport: transport)
        case .swap(let alias, let port):
            return try await runSwap(alias: alias, port: port, json: emitJSON, config: config, transport: transport)
        case .compose(let lhs, let rhs, let operation, let outDir):
            return try runCompose(lhs: lhs, rhs: rhs, operation: operation, outDir: outDir, json: emitJSON, config: config)
        }
    }

    private static func runList(
        repo: String?, json: Bool, config: ExecutionConfig, transport: any CaleCartridgesHTTPTransport
    ) async throws -> String {
        if let repo {
            let directoryURL = try resolveRepoDirectory(repo)
            let manifestURL = directoryURL.appending(component: CaleCartridgeCatalog.manifestFileName)
            let data = try HubPathContainment.readContainedFile(manifestURL, under: directoryURL, maxBytes: CaleCartridgeCatalog.maxManifestBytes)
            let catalog = try CaleCartridgeCatalog.load(manifestData: data, under: directoryURL)
            let epochs = CaleCartridgeEpochMetadata(
                generationID: 0, swapEpoch: 0, promptCacheEpoch: 0,
                kvCacheFenceKey: "\(catalog.defaultAlias ?? "backbone"):0"
            )
            let response = CaleCartridgeListRESTResponse(
                backbone: catalog.backbone, cartridges: catalog.cartridges,
                activeAlias: catalog.defaultAlias, defaultAlias: catalog.defaultAlias, epochs: epochs
            )
            return try formatList(response, json: json)
        }
        let spec = HTTPRequestSpec(method: "GET", path: CaleCartridgesController.listPath, port: config.listPort, body: nil)
        let response = try await requestJSON(spec, apiKey: config.apiKey, transport: transport, decode: CaleCartridgeListRESTResponse.self)
        return try formatList(response, json: json)
    }

    private static func runSwap(
        alias: String, port: Int, json: Bool, config: ExecutionConfig, transport: any CaleCartridgesHTTPTransport
    ) async throws -> String {
        let payload = CaleCartridgeSwapRESTRequest(
            alias: alias, expectedGenerationID: config.expectedGenerationID, availableUMABytes: config.availableUMABytes
        )
        try payload.validate()
        let spec = HTTPRequestSpec(
            method: "POST", path: CaleCartridgesController.swapPath, port: port, body: try encodeJSON(payload, pretty: false)
        )
        let response = try await requestJSON(spec, apiKey: config.apiKey, transport: transport, decode: CaleCartridgeSwapRESTResponse.self)
        if json { return String(decoding: try encodeJSON(response, pretty: true), as: UTF8.self) }
        return "swapped \(response.previousAlias ?? "none") -> \(response.activeAlias) (gen=\(response.generationID), epoch=\(response.swapEpoch), cache=\(response.kvCacheFenceKey))"
    }

    private static func runCompose(
        lhs: String, rhs: String, operation: CaleCartridgeComposeOperation, outDir: String, json: Bool, config: ExecutionConfig
    ) throws -> String {
        guard let tensorOp = CaleTensorComposeOperation.parse(operation.rawValue) else {
            throw ValidationError("Unsupported compose operation '\(operation.rawValue)'")
        }
        let receipt = try CaleCartridgeManager.composeFiles(
            lhsPath: lhs, rhsPath: rhs, operation: tensorOp,
            outputDirectory: URL(fileURLWithPath: outDir), allowedRoots: config.allowedRoots, options: config.composeOptions
        )
        if json { return String(decoding: try encodeJSON(receipt, pretty: true), as: UTF8.self) }
        return "composed \(receipt.composedAlias) (\(receipt.operation.rawValue)): \(receipt.weightsPath) sha256=\(receipt.weightsSHA256)"
    }
}

private extension CaleCartridgesCommand {
    struct HTTPRequestSpec: Sendable {
        let method, path: String
        let port: Int
        let body: Data?
    }

    static func stripJSONFlag(_ arguments: [String]) -> (arguments: [String], json: Bool) {
        var out: [String] = []
        var foundJSON = false
        for arg in arguments {
            if arg == "--json" { foundJSON = true } else { out.append(arg) }
        }
        return (out, foundJSON)
    }

    static func resolveRepoDirectory(_ repo: String) throws -> URL {
        if PosixIO.isDirectory(path: repo) { return URL(fileURLWithPath: repo, isDirectory: true) }
        if let cached = ModelCache.resolve(repoId: repo) { return cached }
        throw BasaltError.modelNotCached(identifier: repo)
    }

    static func requestJSON<T: Decodable>(
        _ spec: HTTPRequestSpec, apiKey: String?, transport: any CaleCartridgesHTTPTransport, decode type: T.Type
    ) async throws -> T {
        guard (1 ... 65_535).contains(spec.port), let url = URL(string: "http://127.0.0.1:\(spec.port)\(spec.path)") else {
            throw ValidationError("Invalid loopback server port \(spec.port)")
        }
        var headers: [String: String] = ["Accept": "application/json"]
        if spec.body != nil { headers["Content-Type"] = "application/json" }
        if let apiKey, !apiKey.isEmpty { headers["Authorization"] = "Bearer \(apiKey)" }
        let reply = try await transport.send(method: spec.method, url: url, headers: headers, body: spec.body)
        guard (200 ..< 300).contains(reply.statusCode) else {
            throw ValidationError("Server returned HTTP \(reply.statusCode) for \(spec.path): \(extractErrorMessage(reply.body))")
        }
        return try JSONDecoder().decode(type, from: reply.body)
    }

    static func extractErrorMessage(_ data: Data) -> String {
        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let err = obj["error"] as? [String: Any], let msg = err["message"] as? String {
            let clean = SecretRedactor.redact(msg).trimmingCharacters(in: .whitespacesAndNewlines)
            return clean.isEmpty ? "request rejected" : String(clean.prefix(256))
        }
        return data.isEmpty ? "empty response body" : "unexpected error response"
    }

    static func formatList(_ response: CaleCartridgeListRESTResponse, json: Bool) throws -> String {
        if json { return String(decoding: try encodeJSON(response, pretty: true), as: UTF8.self) }
        var lines = ["backbone: \(response.backbone.modelID) active=\(response.activeAlias ?? "none") gen=\(response.generationID)"]
        for entry in response.cartridges {
            let marker = entry.alias == response.activeAlias ? "*" : " "
            lines.append("\(marker) \(entry.alias) [\(entry.kind.rawValue)] \(entry.sizeBytes)B \(entry.relativePath)")
        }
        return lines.joined(separator: "\n")
    }

    static func encodeJSON<T: Encodable>(_ value: T, pretty: Bool) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return try encoder.encode(value)
    }
}
