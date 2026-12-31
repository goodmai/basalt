import ArgumentParser
import BasaltCore
import BasaltInference
import Darwin
import Foundation

struct GuardrailCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "guardrail",
        abstract: "Run Alderson v3 streaming security guardrail scoring and Stage-1 ALPF prefiltering",
        subcommands: [
            Score.self,
            Prefilter.self,
        ]
    )
}

extension GuardrailCommand {
    struct Score: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "score",
            abstract: "Score raw text or a JSONL event stream with Alderson v3"
        )

        @Option(name: .long, help: "Local Alderson model directory or cached Hugging Face repo ID")
        var model: String

        @Argument(help: "Raw event text to score (omit when using --jsonl)")
        var text: String?

        @Option(name: .long, help: "Path to a JSONL file of events to score in per-entity order")
        var jsonl: String?

        @Option(name: .long, help: "Default entity ID for stateful scoring")
        var entityId: String = "anon"

        @Option(name: .long, help: "Surface hint: auto, http_waf, cloud_iam, host_ebpf, or mcp_agent")
        var surface: String = "auto"

        @Option(name: .long, help: "Output format: json or ocsf")
        var format: String = AldersonOutputFormat.json.rawValue

        @Flag(name: .long, help: "Allow safe Stage-1 ALPF prefilter bypass without neural evaluation")
        var allowPrefilterBypass: Bool = false

        func validate() throws {
            guard !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--model cannot be empty")
            }
            try GuardrailCLISupport.validateInputExclusivity(text: text, jsonl: jsonl)
            guard !entityId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--entity-id cannot be empty")
            }
            guard AldersonGuardrailInputCore.validSurfaceHints.contains(surface) else {
                throw ValidationError(
                    "Invalid --surface '\(surface)'; expected auto, http_waf, cloud_iam, host_ebpf, or mcp_agent"
                )
            }
            guard AldersonOutputFormat(rawValue: format) != nil else {
                throw ValidationError("Invalid --format '\(format)'; expected json or ocsf")
            }
        }

        mutating func run() async throws {
            let outputFormat = try AldersonGuardrailInputCore.parseFormat(format)
            let events = try Self.loadEvents(
                text: text,
                jsonlPath: jsonl,
                entityId: entityId,
                surface: surface,
                allowPrefilterBypass: allowPrefilterBypass
            )
            let directory = try GuardrailCLISupport.resolveModelDirectory(model)
            let session = try await AldersonSessionActor.load(from: directory, requireTokenizer: true)
            let lines = try await Self.runScore(session: session, events: events, format: outputFormat)
            for line in lines {
                print(line)
            }
        }

        static func loadEvents(
            text: String?,
            jsonlPath: String?,
            entityId: String,
            surface: String,
            allowPrefilterBypass: Bool
        ) throws(BasaltError) -> [AldersonValidatedEvent] {
            if let text {
                var raw = AldersonRawEventInput(text: text, entityId: entityId, surface: surface)
                raw.allowPrefilterBypass = allowPrefilterBypass
                return [try AldersonGuardrailInputCore.validateEvent(raw)]
            }
            guard let jsonlPath else {
                throw .invalidRequestStructure(details: "guardrail: provide either text or --jsonl")
            }
            return try GuardrailCLISupport.loadJSONLEvents(
                at: jsonlPath,
                defaultEntityId: entityId,
                defaultSurface: surface,
                defaultAllowPrefilterBypass: allowPrefilterBypass
            )
        }

        static func runScore(
            session: AldersonSessionActor,
            events: [AldersonValidatedEvent],
            format: AldersonOutputFormat
        ) async throws(BasaltError) -> [String] {
            let planItems = events.enumerated().map { idx, event in
                AldersonBatchItem(originalIndex: idx, entityId: event.meta.entityId, timestamp: event.meta.timestamp)
            }
            let plan = try AldersonBatchPlanCore.plan(planItems, maxBatchSize: nil)
            var orderedResults: [AldersonScoreResult] = []
            orderedResults.reserveCapacity(plan.executionOrder.count)
            for idx in plan.executionOrder {
                let event = events[idx]
                let scored = try await session.scoreText(
                    event.text,
                    meta: event.meta,
                    allowPrefilterBypass: event.allowPrefilterBypass
                )
                orderedResults.append(scored)
            }
            let restored = try plan.restoreOriginalOrder(orderedResults)
            var lines: [String] = []
            lines.reserveCapacity(restored.count)
            for (idx, result) in restored.enumerated() {
                lines.append(try GuardrailCLISupport.formatScore(
                    result,
                    format: format,
                    timestampSeconds: events[idx].meta.timestamp
                ))
            }
            return lines
        }
    }
}

extension GuardrailCommand {
    struct PrefilterOutput: Codable, Sendable, Equatable {
        let entityId: String
        let surface: String
        let score: Float
        let safeThreshold: Float
        let safeBypass: Bool

        enum CodingKeys: String, CodingKey {
            case entityId = "entity_id"
            case surface
            case score
            case safeThreshold = "safe_threshold"
            case safeBypass = "safe_bypass"
        }
    }

    struct Prefilter: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "prefilter",
            abstract: "Run fast Stage-1 ALPF prefiltering without loading Alderson neural weights"
        )

        @Option(name: .long, help: "Path to stage1_prefilter.bin or an Alderson model directory")
        var model: String

        @Argument(help: "Raw event text to prefilter (omit when using --jsonl)")
        var text: String?

        @Option(name: .long, help: "Path to a JSONL file of events to prefilter")
        var jsonl: String?

        @Option(name: .long, help: "Surface hint: auto, http_waf, cloud_iam, host_ebpf, or mcp_agent")
        var surface: String = "auto"

        @Option(name: .long, help: "Optional override for Stage-1 safe bypass threshold")
        var safeThreshold: Float?

        func validate() throws {
            guard !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--model cannot be empty")
            }
            try GuardrailCLISupport.validateInputExclusivity(text: text, jsonl: jsonl)
            guard AldersonGuardrailInputCore.validSurfaceHints.contains(surface) else {
                throw ValidationError(
                    "Invalid --surface '\(surface)'; expected auto, http_waf, cloud_iam, host_ebpf, or mcp_agent"
                )
            }
            if let threshold = safeThreshold, !threshold.isFinite {
                throw ValidationError("--safe-threshold must be finite")
            }
        }

        mutating func run() async throws {
            let events = try GuardrailCommand.Score.loadEvents(
                text: text,
                jsonlPath: jsonl,
                entityId: "anon",
                surface: surface,
                allowPrefilterBypass: true
            )
            let prefilter = try Self.loadPrefilter(modelSpec: model, safeThresholdOverride: safeThreshold)
            let lines = try Self.runPrefilter(prefilter: prefilter, events: events)
            for line in lines {
                print(line)
            }
        }

        static func loadPrefilter(
            modelSpec: String,
            safeThresholdOverride: Float?
        ) throws(BasaltError) -> AldersonStage1PrefilterCore {
            let expanded = (modelSpec as NSString).expandingTildeInPath
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir), !isDir.boolValue {
                let resolved = PosixIO.realpath(expanded) ?? expanded
                return try AldersonStage1PrefilterCore.load(
                    from: URL(fileURLWithPath: resolved),
                    overrideSafeThreshold: safeThresholdOverride
                )
            }
            let directory = try GuardrailCLISupport.resolveModelDirectory(modelSpec)
            guard let prefilterURL = try AldersonLoader.verifiedPrefilterURL(in: directory) else {
                throw .modelConfigurationInvalid(
                    path: directory.path,
                    reason: "missing stage1_prefilter.bin in Alderson model directory"
                )
            }
            let thresholdOverride: Float?
            if let safeThresholdOverride {
                thresholdOverride = safeThresholdOverride
            } else if AldersonConfiguration.hasMetadataFile(in: directory) {
                thresholdOverride = try AldersonConfiguration.load(from: directory).prefilterSafeThreshold
            } else {
                thresholdOverride = nil
            }
            return try AldersonStage1PrefilterCore.load(
                from: prefilterURL,
                overrideSafeThreshold: thresholdOverride
            )
        }

        static func runPrefilter(
            prefilter: AldersonStage1PrefilterCore,
            events: [AldersonValidatedEvent]
        ) throws(BasaltError) -> [String] {
            var lines: [String] = []
            lines.reserveCapacity(events.count)
            for event in events {
                let score = prefilter.score(event.text)
                guard score.isFinite, prefilter.safeThreshold.isFinite else {
                    throw .nonFiniteLogits
                }
                let detectedSurface = AldersonEntityFeaturesCore.detectSurface(event.text, hint: event.meta.surface)
                let output = PrefilterOutput(
                    entityId: event.meta.entityId,
                    surface: detectedSurface,
                    score: score,
                    safeThreshold: prefilter.safeThreshold,
                    safeBypass: prefilter.isSafeBypass(score)
                )
                lines.append(try GuardrailCLISupport.encodeJSONLine(output))
            }
            return lines
        }
    }
}

private enum GuardrailCLISupport {
    static let maxJSONLBytes = 16 * 1024 * 1024

    struct JSONLLine: Decodable {
        let text: String
        let entityId: String?
        let surface: String?
        let timestamp: Double?
        let httpStatus: Int?
        let assetCriticality: Float?
        let routeExpectedProse: Bool?
        let allowPrefilterBypass: Bool?

        enum CodingKeys: String, CodingKey {
            case text
            case entityId = "entity_id"
            case surface
            case timestamp
            case httpStatus = "http_status"
            case assetCriticality = "asset_criticality"
            case routeExpectedProse = "route_expected_prose"
            case allowPrefilterBypass = "allow_prefilter_bypass"
        }
    }

    static func validateInputExclusivity(text: String?, jsonl: String?) throws {
        if text != nil && jsonl != nil {
            throw ValidationError("Specify either positional event text or --jsonl, not both")
        }
        if let text {
            guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("Event text cannot be empty")
            }
            return
        }
        if let jsonl {
            guard !jsonl.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--jsonl path cannot be empty")
            }
            return
        }
        throw ValidationError("Provide either positional event text or --jsonl <path>")
    }

    static func resolveModelDirectory(_ spec: String) throws(BasaltError) -> URL {
        let expanded = (spec as NSString).expandingTildeInPath
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
            return URL(fileURLWithPath: expanded)
        }
        if let cached = ModelCache.resolve(repoId: spec) {
            return cached
        }
        throw .modelNotFound(identifier: spec)
    }

    static func loadJSONLEvents(
        at path: String,
        defaultEntityId: String,
        defaultSurface: String,
        defaultAllowPrefilterBypass: Bool
    ) throws(BasaltError) -> [AldersonValidatedEvent] {
        let rawText = try readRegularFileUTF8(at: path, maxBytes: maxJSONLBytes)
        let decoder = JSONDecoder()
        var events: [AldersonValidatedEvent] = []
        let rawLines = rawText.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        for (offset, lineSlice) in rawLines.enumerated() {
            let trimmed = lineSlice.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let decoded: JSONLLine
            do {
                decoded = try decoder.decode(JSONLLine.self, from: Data(trimmed.utf8))
            } catch {
                throw .invalidRequestStructure(
                    details: "guardrail: invalid JSONL on line \(offset + 1): \(error.localizedDescription)"
                )
            }
            var input = AldersonRawEventInput(
                text: decoded.text,
                entityId: decoded.entityId ?? defaultEntityId,
                surface: decoded.surface ?? defaultSurface,
                timestamp: decoded.timestamp
            )
            input.httpStatus = decoded.httpStatus
            input.assetCriticality = decoded.assetCriticality
            input.routeExpectedProse = decoded.routeExpectedProse
            input.allowPrefilterBypass = decoded.allowPrefilterBypass ?? defaultAllowPrefilterBypass
            events.append(try AldersonGuardrailInputCore.validateEvent(input))
        }
        guard !events.isEmpty else {
            throw .invalidRequestStructure(details: "guardrail: JSONL file '\(path)' contains no events")
        }
        return events
    }

    static func readRegularFileUTF8(at path: String, maxBytes: Int) throws(BasaltError) -> String {
        let expanded = (path as NSString).expandingTildeInPath
        let fd = Darwin.open(expanded, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .invalidRequestStructure(details: "guardrail: cannot open '\(path)' (errno=\(errno))")
        }
        defer { _ = Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0 else {
            throw .invalidRequestStructure(details: "guardrail: cannot stat '\(path)' (errno=\(errno))")
        }
        guard (st.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "guardrail: '\(path)' must be a regular file")
        }
        guard st.st_size >= 0, st.st_size <= Int64(maxBytes) else {
            throw .invalidRequestStructure(details: "guardrail: '\(path)' exceeds \(maxBytes) byte limit")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        let data: Data
        do {
            data = try handle.read(upToCount: maxBytes + 1) ?? Data()
        } catch {
            throw .invalidRequestStructure(
                details: "guardrail: failed reading '\(path)': \(error.localizedDescription)"
            )
        }
        guard data.count <= maxBytes else {
            throw .invalidRequestStructure(details: "guardrail: '\(path)' grew past \(maxBytes) byte limit")
        }
        guard let text = String(data: data, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "guardrail: '\(path)' is not valid UTF-8")
        }
        return text
    }

    static func formatScore(
        _ result: AldersonScoreResult,
        format: AldersonOutputFormat,
        timestampSeconds: Double
    ) throws(BasaltError) -> String {
        switch format {
        case .json:
            return try encodeJSONLine(result)
        case .ocsf:
            let finding = AldersonOCSFDetectionFinding.from(
                result: result,
                timestampSeconds: timestampSeconds
            )
            return try encodeJSONLine(finding)
        }
    }

    static func encodeJSONLine(_ value: some Encodable) throws(BasaltError) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        do {
            let data = try encoder.encode(value)
            return String(decoding: data, as: UTF8.self)
        } catch {
            throw .inferenceError("guardrail: failed to encode JSON output: \(error.localizedDescription)")
        }
    }
}
