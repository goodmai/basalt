import ArgumentParser
import BasaltCore
import Foundation

public struct OpenFrontierCommand: AsyncParsableCommand {
    public init() {}

    public static let configuration = CommandConfiguration(
        commandName: "openfrontier",
        abstract: "OpenFrontier-10K v1.1.1 long-context DAG probe generation and loop-preference scoring",
        subcommands: [GenerateDAG.self, ScorePreferences.self]
    )

    public static let maxInputFileBytes = 32 * 1024 * 1024
}

extension OpenFrontierCommand {
    public struct GenerateDAG: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "generate-dag",
            abstract: "Generate a deterministic OpenFrontier-10K v1.1.1 DAG probe or metadata receipt as JSON"
        )

        @Option(name: .customLong("target-tokens"), help: "Target token length (256...68186; OpenFrontier-10K span 46774...68186)")
        public var targetTokens: Int = OpenFrontierDAGProbeConfig.openFrontierMinTokens

        @Option(name: .long, help: "DAG depth (1...16)")
        public var depth: Int = 4

        @Option(name: .customLong("branching-factor"), help: "Nodes per layer / branching factor (1...8)")
        public var branchingFactor: Int = 2

        @Option(name: .customLong("distractor-ratio"), help: "Fraction of filler allocated to decoy records (0.0...0.95)")
        public var distractorRatio: Double = 0.75

        @Option(name: .long, help: "Deterministic SplitMix64 seed (0...UInt64.max)")
        public var seed: UInt64 = 42

        @Flag(name: .customLong("metadata-only"), help: "Emit deterministic budget and provenance metadata without prompt text")
        public var metadataOnly: Bool = false

        @Option(name: .long, help: "Optional output file path for JSON artifact")
        public var output: String?

        public init() {}

        public func makeConfig() -> OpenFrontierDAGProbeConfig {
            OpenFrontierDAGProbeConfig(
                targetTokenCount: targetTokens,
                depth: depth,
                branchingFactor: branchingFactor,
                distractorRatio: distractorRatio,
                seed: seed
            )
        }

        public mutating func validate() throws {
            let config = makeConfig()
            do throws(OpenFrontierDAGProbeError) {
                _ = try OpenFrontierDAGGenerator.estimateBudget(config: config)
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            if let output, output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--output cannot be empty")
            }
        }

        public func renderJSONData() throws -> Data {
            let config = makeConfig()
            if metadataOnly {
                let metadata = try OpenFrontierDAGGenerator.generateMetadata(config: config)
                return try metadata.canonicalJSONData()
            }
            let artifact = try OpenFrontierDAGGenerator.generate(config: config)
            return try artifact.canonicalJSONData()
        }

        public mutating func run() async throws {
            let data = try renderJSONData()
            if let output {
                let expanded = (output as NSString).expandingTildeInPath
                try PosixIO.writeAtomic(data: data, to: URL(fileURLWithPath: expanded))
            }
            print(String(decoding: data, as: UTF8.self))
        }
    }
}

extension OpenFrontierCommand {
    public struct ScorePreferences: AsyncParsableCommand {
        public static let configuration = CommandConfiguration(
            commandName: "score-preferences",
            abstract: "Score paired distillation records, filter loops and contamination fail-closed, and emit a JSON receipt"
        )

        @Option(name: .long, help: "Input JSON array or JSONL file of OpenFrontierPairedDistillRecord entries")
        public var input: String

        @Option(name: .customLong("quarantine-prompts"), help: "Optional JSON file containing contaminated prompt IDs or an OpenFrontierQuarantineReport")
        public var quarantinePrompts: String?

        @Option(name: .customLong("trigram-threshold"), help: "Minimum 3-gram repetitions to flag a loop (>= 2)")
        public var trigramThreshold: Int = 3

        @Option(name: .customLong("fourgram-threshold"), help: "Minimum 4-gram repetitions to flag a loop (>= 2)")
        public var fourgramThreshold: Int = 3

        @Option(name: .customLong("max-repeat-ratio"), help: "Maximum tolerated n-gram repeat ratio in (0, 1]")
        public var maxRepeatRatio: Double = 0.25

        @Option(name: .customLong("dpo-beta"), help: "DPO inverse temperature beta (> 0)")
        public var dpoBeta: Double = 1.0

        @Option(name: .customLong("min-margin"), help: "Minimum preference margin required to accept a pair (>= 0)")
        public var minMargin: Double = 0.0

        @Option(name: .long, help: "Optional output file path for JSON receipt")
        public var output: String?

        public init() {}

        public func makeConfig() -> OpenFrontierLoopPreferenceConfig {
            let weights = OpenFrontierLoopPreferenceWeights(
                dpoBeta: dpoBeta,
                minPreferenceMargin: minMargin
            )
            return OpenFrontierLoopPreferenceConfig(
                trigramRepeatThreshold: trigramThreshold,
                fourgramRepeatThreshold: fourgramThreshold,
                maxRepeatRatio: maxRepeatRatio,
                weights: weights
            )
        }

        public mutating func validate() throws {
            guard !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("--input cannot be empty")
            }
            if let quarantinePrompts, quarantinePrompts.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--quarantine-prompts cannot be empty")
            }
            if let output, output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--output cannot be empty")
            }
            do throws(OpenFrontierPreferenceError) {
                try makeConfig().validate()
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }

        public func executeReceipt() throws -> OpenFrontierPreferenceReceipt {
            let records = try OpenFrontierCommandLoader.loadRecords(from: input)
            let contaminatedIDs: Set<String>
            if let quarantinePrompts {
                contaminatedIDs = try OpenFrontierCommandLoader.loadContaminatedPromptIDs(from: quarantinePrompts)
            } else {
                contaminatedIDs = []
            }
            let scorer = OpenFrontierLoopPreferenceScorer(config: makeConfig())
            return try scorer.score(records: records, contaminatedPromptIDs: contaminatedIDs)
        }

        public mutating func run() async throws {
            let receipt = try executeReceipt()
            let data = try receipt.canonicalJSONData()
            if let output {
                let expanded = (output as NSString).expandingTildeInPath
                try PosixIO.writeAtomic(data: data, to: URL(fileURLWithPath: expanded))
            }
            print(String(decoding: data, as: UTF8.self))
        }
    }
}

private enum OpenFrontierCommandLoader {
    static func loadRecords(from path: String) throws -> [OpenFrontierPairedDistillRecord] {
        let expanded = (path as NSString).expandingTildeInPath
        let data = try PosixIO.readRegularFile(path: expanded, maxBytes: OpenFrontierCommand.maxInputFileBytes)
        let text = String(decoding: data, as: UTF8.self)
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw ValidationError("Input preference file '\(path)' is empty")
        }
        let decoder = JSONDecoder()
        if trimmed.hasPrefix("[") {
            return try decoder.decode([OpenFrontierPairedDistillRecord].self, from: data)
        }
        var records: [OpenFrontierPairedDistillRecord] = []
        for (idx, lineSub) in text.split(whereSeparator: \.isNewline).enumerated() {
            let line = lineSub.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty else { continue }
            guard let lineData = line.data(using: .utf8) else {
                throw ValidationError("Invalid UTF-8 on line \(idx + 1) of '\(path)'")
            }
            do {
                records.append(try decoder.decode(OpenFrontierPairedDistillRecord.self, from: lineData))
            } catch {
                throw ValidationError("Invalid preference record on line \(idx + 1) of '\(path)': \(error.localizedDescription)")
            }
        }
        return records
    }

    static func loadContaminatedPromptIDs(from path: String) throws -> Set<String> {
        let expanded = (path as NSString).expandingTildeInPath
        let data = try PosixIO.readRegularFile(path: expanded, maxBytes: OpenFrontierCommand.maxInputFileBytes)
        let decoder = JSONDecoder()
        if let rawIDs = try? decoder.decode([String].self, from: data) {
            return Set(rawIDs)
        }
        if let report = try? decoder.decode(OpenFrontierQuarantineReport.self, from: data) {
            return Set(report.quarantinedProbeIDs)
        }
        throw ValidationError("Quarantine file '\(path)' must be a JSON string array or OpenFrontierQuarantineReport")
    }
}
