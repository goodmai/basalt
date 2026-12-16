import BasaltCore
import Foundation

package enum FormalVerificationMCPTool: String, CaseIterable, Sendable {
    case rustVerifyOnline = "rust_verify_online"
    case formalVerifyLean = "formal_verify_lean"
    case formalVerifyStainless = "formal_verify_stainless"
    case auditVerifyContract = "audit_verify_contract"

    public var summary: String {
        switch self {
        case .rustVerifyOnline:
            "Verify Rust code inside a Seatbelt network-denied O_NOFOLLOW sandbox using rustc/clippy, Verus, or Kani with fail-closed cheat guard."
        case .formalVerifyLean:
            "Verify Lean 4 proofs inside a Seatbelt network-denied O_NOFOLLOW sandbox with fail-closed sorry/axiom cheat guard."
        case .formalVerifyStainless:
            "Verify Scala/Stainless contracts inside a Seatbelt network-denied O_NOFOLLOW sandbox with counterexample extraction."
        case .auditVerifyContract:
            "Audit a formal contract across supported backends (Rust/Verus/Kani/Lean4/Stainless/Coq/Quint/Foundry/DAML) with cheat-guard and sandboxed verification."
        }
    }

    var inputSchema: AnyCodable {
        switch self {
        case .rustVerifyOnline:
            return ResearchTool.object(Self.commonProperties(
                backendEnum: ["rustc_clippy", "verus", "kani"],
                defaultBackend: "rustc_clippy",
                includeUnsafeFlag: true
            ), required: ["source"])
        case .formalVerifyLean:
            return ResearchTool.object(Self.commonProperties(
                backendEnum: nil,
                defaultBackend: nil,
                includeUnsafeFlag: false
            ), required: ["source"])
        case .formalVerifyStainless:
            return ResearchTool.object(Self.commonProperties(
                backendEnum: nil,
                defaultBackend: nil,
                includeUnsafeFlag: false
            ), required: ["source"])
        case .auditVerifyContract:
            var props = Self.commonProperties(
                backendEnum: FormalVerifierBackend.allCases.map(\.rawValue),
                defaultBackend: nil,
                includeUnsafeFlag: true
            )
            props["contractName"] = ["type": "string", "description": "Optional contract or lemma identifier"]
            props["cheatGuardOnly"] = ["type": "boolean", "description": "Run static cheat-guard audit only without invoking backend binary (default false)"]
            return ResearchTool.object(props, required: ["backend", "source"])
        }
    }

    private static func commonProperties(
        backendEnum: [String]?,
        defaultBackend: String?,
        includeUnsafeFlag: Bool
    ) -> [String: Any] {
        var props: [String: Any] = [
            "source": ["type": "string", "description": "Primary source code or formal specification to verify"],
            "tier": ["type": "string", "enum": FormalVerificationTier.allCases.map(\.rawValue), "description": "Verification tier"],
            "additionalFiles": ["type": "object", "additionalProperties": ["type": "string"], "description": "Optional relative file map inside sandbox"],
            "entryFileName": ["type": "string", "description": "Optional entry relative filename"],
            "timeoutSeconds": ["type": "number", "minimum": FormalVerificationLimits.timeoutRange.lowerBound, "maximum": FormalVerificationLimits.timeoutRange.upperBound, "description": "Wall-clock timeout in seconds"],
            "maxOutputBytes": ["type": "integer", "minimum": FormalVerificationLimits.outputBytesRange.lowerBound, "maximum": FormalVerificationLimits.outputBytesRange.upperBound, "description": "Stdout/stderr byte cap"],
            "extraArguments": ["type": "array", "items": ["type": "string"], "description": "Optional backend CLI flags"],
        ]
        if let backendEnum {
            let suffix = defaultBackend.map { " (default \($0))" } ?? ""
            props["backend"] = ["type": "string", "enum": backendEnum, "description": "Verification backend\(suffix)"]
        }
        if includeUnsafeFlag {
            props["allowUnsafeCode"] = ["type": "boolean", "description": "Allow unsafe keyword when explicitly intended (default false)"]
        }
        return props
    }
}

struct FormalVerificationToolResponse: Encodable, Sendable {
    let tool: String
    let verified: Bool
    let status: String
    let backend: FormalVerifierBackend
    let tier: FormalVerificationTier
    let summary: String
    let durationMs: Int
    let exitCode: Int32?
    let cheatViolations: [CheatGuardViolation]
    let counterexamples: [VerificationCounterexample]
    let stdout: String
    let stderr: String
    let truncated: Bool
    let contractName: String?

    init(tool: String, result: VerificationResult, contractName: String?) {
        let details = result.details
        self.tool = tool
        self.verified = result.isVerified
        self.status = result.statusLabel
        self.backend = details.backend
        self.tier = details.tier
        self.summary = result.summaryMessage
        self.durationMs = details.durationMs
        self.exitCode = details.exitCode
        self.stdout = details.stdout
        self.stderr = details.stderr
        self.truncated = details.truncated
        self.contractName = contractName
        switch result {
        case .verified:
            self.cheatViolations = []
            self.counterexamples = []
        case .counterexample(let report):
            self.cheatViolations = []
            self.counterexamples = report.counterexamples
        case .compileError(let diag), .timeout(let diag), .unavailable(let diag):
            self.cheatViolations = diag.cheatViolations
            self.counterexamples = []
        }
    }
}

package enum MCPFormalVerificationTools {
    static let definitions: [MCPToolDescriptor] = FormalVerificationMCPTool.allCases.map {
        MCPToolDescriptor(name: $0.rawValue, description: $0.summary, inputSchema: $0.inputSchema)
    }

    package static let toolDefinitions: [ToolDefinition] = definitions.map { descriptor in
        let json = (try? MCPWire.encoder.encode(descriptor.inputSchema)).map { String(decoding: $0, as: UTF8.self) }
        return ToolDefinition(name: descriptor.name, description: descriptor.description, parametersJSON: json)
    }

    package static func isTool(_ name: String) -> Bool {
        FormalVerificationMCPTool(rawValue: name) != nil
    }

    static func handle(
        name: String,
        arguments: [String: Any]?,
        verifier: SandboxedFormalVerifierActor = .shared
    ) async throws(MCPFailure) -> ToolResult {
        guard let tool = FormalVerificationMCPTool(rawValue: name) else {
            throw .methodNotFound("Unknown formal verification tool: \(name)")
        }
        return try await handle(tool: tool, arguments: arguments, verifier: verifier)
    }

    static func handle(
        tool: FormalVerificationMCPTool,
        arguments: [String: Any]?,
        verifier: SandboxedFormalVerifierActor = .shared
    ) async throws(MCPFailure) -> ToolResult {
        let (request, cheatGuardOnly) = try parseRequest(for: tool, arguments: arguments)
        let result: VerificationResult
        if cheatGuardOnly {
            result = runStaticCheatAudit(request: request)
        } else {
            do {
                result = try await verifier.verify(request)
            } catch let error as FormalVerificationError {
                throw mapVerificationError(error)
            } catch is CancellationError {
                throw .internalError("Verification cancelled")
            } catch {
                throw .internalError("Verification failed: \(error.localizedDescription)")
            }
        }
        let response = FormalVerificationToolResponse(tool: tool.rawValue, result: result, contractName: request.contractName)
        return .json(response, isError: !response.verified)
    }
}

private extension MCPFormalVerificationTools {
    static func parseRequest(
        for tool: FormalVerificationMCPTool,
        arguments args: [String: Any]?
    ) throws(MCPFailure) -> (request: VerificationRequest, cheatGuardOnly: Bool) {
        let source = try MCPArguments.required("source", MCPArguments.string("source", in: args))
        let backend = try resolveBackend(for: tool, args: args)
        let tier = try parseTier(args)
        let additionalFiles = try parseAdditionalFiles(args)
        let extraArguments = try parseExtraArguments(args)
        let entryFileName = try MCPArguments.string("entryFileName", in: args)
        let contractName = tool == .auditVerifyContract ? try MCPArguments.string("contractName", in: args) : nil
        let timeoutSeconds = try MCPArguments.double("timeoutSeconds", in: args)
        let maxOutputBytes = try MCPArguments.integer("maxOutputBytes", in: args, FormalVerificationLimits.outputBytesRange) ?? 131_072
        let allowUnsafeCode = (tool == .rustVerifyOnline || tool == .auditVerifyContract)
            ? (try MCPArguments.optionalBoolean("allowUnsafeCode", in: args) ?? false)
            : false
        let cheatGuardOnly = tool == .auditVerifyContract
            ? (try MCPArguments.optionalBoolean("cheatGuardOnly", in: args) ?? false)
            : false
        let options = VerificationExecutionOptions(
            entryFileName: entryFileName,
            contractName: contractName,
            timeoutSeconds: timeoutSeconds,
            maxOutputBytes: maxOutputBytes,
            allowUnsafeCode: allowUnsafeCode,
            extraArguments: extraArguments
        )
        let rawRequest = VerificationRequest(
            backend: backend, tier: tier, source: source, additionalFiles: additionalFiles, options: options
        )
        do throws(FormalVerificationError) {
            return (try rawRequest.validated(), cheatGuardOnly)
        } catch {
            throw mapVerificationError(error)
        }
    }

    static func resolveBackend(for tool: FormalVerificationMCPTool, args: [String: Any]?) throws(MCPFailure) -> FormalVerifierBackend {
        switch tool {
        case .rustVerifyOnline:
            guard let raw = try MCPArguments.string("backend", in: args) else { return .rustcClippy }
            guard let backend = FormalVerifierBackend(rawValue: raw),
                  [.rustcClippy, .verus, .kani].contains(backend) else {
                throw .invalidParams("rust_verify_online backend must be one of: rustc_clippy, verus, kani")
            }
            return backend
        case .formalVerifyLean:
            return .lean4
        case .formalVerifyStainless:
            return .stainless
        case .auditVerifyContract:
            let raw = try MCPArguments.required("backend", MCPArguments.string("backend", in: args))
            guard let backend = FormalVerifierBackend(rawValue: raw) else {
                let allowed = FormalVerifierBackend.allCases.map(\.rawValue).joined(separator: ", ")
                throw .invalidParams("backend must be one of: \(allowed)")
            }
            return backend
        }
    }

    static func parseTier(_ args: [String: Any]?) throws(MCPFailure) -> FormalVerificationTier? {
        guard let raw = try MCPArguments.string("tier", in: args) else { return nil }
        guard let tier = FormalVerificationTier(rawValue: raw) else {
            let allowed = FormalVerificationTier.allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidParams("tier must be one of: \(allowed)")
        }
        return tier
    }

    static func parseAdditionalFiles(_ args: [String: Any]?) throws(MCPFailure) -> [String: String] {
        guard let raw = MCPArguments.present("additionalFiles", in: args) else { return [:] }
        guard let object = raw as? [String: Any] else {
            throw .invalidParams("additionalFiles must be a JSON object mapping relative paths to file contents")
        }
        var out: [String: String] = [:]
        out.reserveCapacity(object.count)
        for (path, value) in object {
            guard let text = value as? String else {
                throw .invalidParams("additionalFiles['\(path)'] must be a string")
            }
            out[path] = text
        }
        return out
    }

    static func parseExtraArguments(_ args: [String: Any]?) throws(MCPFailure) -> [String] {
        guard let raw = MCPArguments.present("extraArguments", in: args) else { return [] }
        guard let list = raw as? [Any] else {
            throw .invalidParams("extraArguments must be an array of strings")
        }
        var out: [String] = []
        out.reserveCapacity(list.count)
        for item in list {
            guard let s = item as? String else {
                throw .invalidParams("extraArguments entries must be strings")
            }
            out.append(s)
        }
        return out
    }

    static func runStaticCheatAudit(request: VerificationRequest) -> VerificationResult {
        var violations = FormalProofCheatGuard.inspect(source: request.source, backend: request.backend, allowUnsafeCode: request.allowUnsafeCode)
        violations.append(contentsOf: FormalProofCheatGuard.inspectFiles(request.additionalFiles, backend: request.backend, allowUnsafeCode: request.allowUnsafeCode))
        let details = VerificationReportDetails(backend: request.backend, tier: request.tier, durationMs: 0, exitCode: 0)
        if violations.isEmpty {
            return .verified(details)
        }
        let rules = violations.map { "\($0.rule)@line \($0.line)" }.joined(separator: ", ")
        return .compileError(VerificationDiagnostic(details: details, message: "Cheat guard rejected contract: \(rules)", cheatViolations: violations))
    }

    static func mapVerificationError(_ error: FormalVerificationError) -> MCPFailure {
        switch error {
        case .invalidRequest, .cheatGuardRejected, .sandboxViolation:
            .invalidParams(error.localizedDescription)
        case .ioFailure:
            .internalError(error.localizedDescription)
        }
    }
}

extension MCPToolCatalog {
    static var formalVerificationDescriptors: [MCPToolDescriptor] {
        MCPFormalVerificationTools.definitions
    }

    package static var formalVerificationToolDefinitions: [ToolDefinition] {
        MCPFormalVerificationTools.toolDefinitions
    }
}

extension MCPServer {
    func runFormalVerificationTool(_ tool: FormalVerificationMCPTool, args: [String: Any]?) async throws(MCPFailure) -> ToolResult {
        try await MCPFormalVerificationTools.handle(tool: tool, arguments: args)
    }
}
