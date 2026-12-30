import ArgumentParser
import BasaltSolver
import Darwin
import Foundation

struct DraughtsSPRTCLIOutput: Sendable, Codable, Equatable {
    let mode: String
    let tier: String?
    let result: DraughtsSPRTResult
    let fairness: DraughtsBallotFairnessReport?
}

extension SolverCommand {
    struct DraughtsCorpusSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "draughts-corpus",
            abstract: "Validate, deduplicate, filter, and ply-balance 5-tier Draughts JSONL corpora"
        )

        @Option(name: .long, help: "Local path to Draughts corpus JSONL file.")
        var input: String

        @Option(name: .long, help: "Optional output JSONL path.")
        var output: String?

        @Option(name: .long, help: "Ply bucket width for balancing.")
        var bucketWidth: Int = 10

        @Option(name: .long, help: "Maximum records kept per ply bucket.")
        var maxPerBucket: Int = 500

        @Option(name: .long, help: "Optional quiet fraction cap per bucket within 0...1.")
        var quietFractionCap: Double?

        @Flag(name: .long, help: "Keep only quiet positions.")
        var quietOnly: Bool = false

        @Flag(name: .long, help: "Keep only tactical positions.")
        var tacticalOnly: Bool = false

        @Flag(name: .long, help: "Extract only multi-capture positions and re-tag as D3.")
        var hardTailOnly: Bool = false

        @Flag(name: .long, help: "Balance ply buckets independently for draughts100 and checkers.")
        var stratifyVariant: Bool = false

        @Option(name: .long, help: "Deterministic seed for bucket balancing.")
        var seed: UInt64 = 2026

        @Flag(name: .long, help: "Validate and print JSON stats without writing output.")
        var dryRun: Bool = false

        mutating func validate() throws {
            try DraughtsCorpusCLIHelpers.validatePath(input, flagName: "--input")
            if let output {
                try DraughtsCorpusCLIHelpers.validatePath(output, flagName: "--output")
            }
            let mode = try resolveMode()
            let cfg = DraughtsCorpusBalanceConfig(
                bucketWidthPlies: bucketWidth,
                maxPerBucket: maxPerBucket,
                quietFractionCap: quietFractionCap,
                mode: mode,
                seed: seed
            )
            try cfg.validate()
        }

        mutating func run() async throws {
            let mode = try resolveMode()
            let cfg = DraughtsCorpusBalanceConfig(
                bucketWidthPlies: bucketWidth,
                maxPerBucket: maxPerBucket,
                quietFractionCap: quietFractionCap,
                mode: mode,
                seed: seed
            )
            let result = try Self.execute(
                inputPath: input,
                outputPath: output,
                config: cfg,
                dryRun: dryRun,
                stratifyByVariant: stratifyVariant
            )
            try DraughtsCorpusCLIHelpers.printJSON(result.stats)
        }

        static func execute(
            inputPath: String,
            outputPath: String? = nil,
            config: DraughtsCorpusBalanceConfig = DraughtsCorpusBalanceConfig(),
            dryRun: Bool = false,
            stratifyByVariant: Bool = false
        ) throws -> DraughtsCorpusBatchResult {
            try config.validate()
            let rawData = try DraughtsCorpusCLIHelpers.readRegularFile(
                at: inputPath,
                maxBytes: DraughtsCorpusPipeline.defaultMaxBytes
            )
            let records = try DraughtsCorpusPipeline.decodeNDJSON(rawData)
            let result = if stratifyByVariant {
                try DraughtsCorpusPipeline.processStratifiedByVariant(records, config: config)
            } else {
                try DraughtsCorpusPipeline.process(records, config: config)
            }
            if !dryRun, let outputPath, !outputPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let encoded = try DraughtsCorpusPipeline.encodeNDJSON(result.records)
                try DraughtsCorpusCLIHelpers.writeAtomic(encoded, to: outputPath)
            }
            return result
        }

        private func resolveMode() throws -> DraughtsCorpusFilterMode {
            let enabled = [quietOnly, tacticalOnly, hardTailOnly].filter { $0 }.count
            guard enabled <= 1 else {
                throw ValidationError("Choose at most one of --quiet-only, --tactical-only, or --hard-tail-only")
            }
            if quietOnly { return .quietOnly }
            if tacticalOnly { return .tacticalOnly }
            if hardTailOnly { return .multiCaptureOnly }
            return .all
        }
    }
}

extension SolverCommand {
    struct DraughtsSPRTSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "draughts-sprt",
            abstract: "Evaluate Draughts trinomial, pentanomial, or paired-ballot SPRT decisions"
        )

        @Option(name: .long, help: "Optional ladder tier: tier1_smoke | tier2_standard | tier3_promotion.")
        var tier: String?

        @Option(name: .long, help: "Trinomial wins count.")
        var wins: Int?

        @Option(name: .long, help: "Trinomial draws count.")
        var draws: Int?

        @Option(name: .long, help: "Trinomial losses count.")
        var losses: Int?

        @Option(name: .long, help: "Pentanomial counts as WW,WD,DDWL,LD,LL.")
        var pentanomial: String?

        @Option(name: .long, help: "JSON file path containing opening ballot pairs.")
        var ballotsPath: String?

        @Option(name: .long, help: "Null hypothesis Elo bound.")
        var elo0: Double?

        @Option(name: .long, help: "Alternative hypothesis Elo bound.")
        var elo1: Double?

        @Option(name: .long, help: "Type-I error rate alpha within (0, 0.5).")
        var alpha: Double?

        @Option(name: .long, help: "Type-II error rate beta within (0, 0.5).")
        var beta: Double?

        mutating func validate() throws {
            _ = try resolvedTierAndBounds()
            let hasTri = wins != nil || draws != nil || losses != nil
            let hasPenta = pentanomial != nil
            let hasBallots = ballotsPath != nil
            let activeModes = [hasTri, hasPenta, hasBallots].filter { $0 }.count
            guard activeModes == 1 else {
                throw ValidationError("Specify exactly one of (--wins --draws --losses), --pentanomial, or --ballots-path")
            }
            if hasTri {
                guard wins != nil, draws != nil, losses != nil else {
                    throw ValidationError("Trinomial mode requires --wins, --draws, and --losses together")
                }
            }
            if let pentanomial {
                _ = try DraughtsCorpusCLIHelpers.parsePentanomial(pentanomial)
            }
            if let ballotsPath {
                try DraughtsCorpusCLIHelpers.validatePath(ballotsPath, flagName: "--ballots-path")
            }
        }

        mutating func run() async throws {
            let config = try resolvedTierAndBounds()
            let output: DraughtsSPRTCLIOutput
            if let wins, let draws, let losses {
                output = try Self.executeTrinomial(
                    wins: wins, draws: draws, losses: losses, bounds: config.bounds, tier: config.tier
                )
            } else if let pentanomial {
                let counts = try DraughtsCorpusCLIHelpers.parsePentanomial(pentanomial)
                output = try Self.executePentanomial(counts: counts, bounds: config.bounds, tier: config.tier)
            } else if let ballotsPath {
                output = try Self.executeBallots(path: ballotsPath, bounds: config.bounds, tier: config.tier)
            } else {
                throw ValidationError("Missing SPRT input mode")
            }
            try DraughtsCorpusCLIHelpers.printJSON(output)
        }

        static func executeTrinomial(
            wins: Int,
            draws: Int,
            losses: Int,
            bounds: DraughtsSPRTBoundsConfig,
            tier: DraughtsSPRTTier? = nil
        ) throws -> DraughtsSPRTCLIOutput {
            let res = try DraughtsSPRTLadder.evaluateTrinomial(wins: wins, draws: draws, losses: losses, config: bounds)
            return DraughtsSPRTCLIOutput(mode: "trinomial", tier: tier?.rawValue, result: res, fairness: nil)
        }

        static func executePentanomial(
            counts: DraughtsPentanomialCounts,
            bounds: DraughtsSPRTBoundsConfig,
            tier: DraughtsSPRTTier? = nil
        ) throws -> DraughtsSPRTCLIOutput {
            let res = try DraughtsSPRTLadder.evaluatePentanomial(counts, config: bounds)
            return DraughtsSPRTCLIOutput(mode: "pentanomial", tier: tier?.rawValue, result: res, fairness: nil)
        }

        static func executeBallots(
            path: String,
            bounds: DraughtsSPRTBoundsConfig,
            tier: DraughtsSPRTTier? = nil
        ) throws -> DraughtsSPRTCLIOutput {
            let data = try DraughtsCorpusCLIHelpers.readRegularFile(
                at: path, maxBytes: 16 * 1024 * 1024, flagName: "--ballots-path"
            )
            let pairs = try JSONDecoder().decode([DraughtsOpeningBallotPair].self, from: data)
            let evaluated = try DraughtsSPRTLadder.evaluatePairs(pairs, config: bounds)
            return DraughtsSPRTCLIOutput(
                mode: "ballots",
                tier: tier?.rawValue,
                result: evaluated.result,
                fairness: evaluated.fairness
            )
        }

        private func resolvedTierAndBounds() throws -> (tier: DraughtsSPRTTier?, bounds: DraughtsSPRTBoundsConfig) {
            let parsedTier: DraughtsSPRTTier?
            if let tier {
                guard let resolved = DraughtsSPRTTier.parse(tier) else {
                    throw ValidationError("Invalid --tier '\(tier)'; expected tier1_smoke | tier2_standard | tier3_promotion")
                }
                parsedTier = resolved
            } else {
                parsedTier = nil
            }
            let base = DraughtsSPRTLadderConfig.defaultThreeTier.stage(for: parsedTier ?? .tier2Standard)?.bounds
                ?? DraughtsSPRTBoundsConfig()
            let bounds = DraughtsSPRTBoundsConfig(
                elo0: elo0 ?? base.elo0,
                elo1: elo1 ?? base.elo1,
                alpha: alpha ?? base.alpha,
                beta: beta ?? base.beta,
                usePentanomial: pentanomial != nil || ballotsPath != nil
            )
            try bounds.validate()
            return (parsedTier, bounds)
        }
    }
}

private enum DraughtsCorpusCLIHelpers {
    static func validatePath(_ raw: String, flagName: String) throws {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw ValidationError("\(flagName) must be a non-empty file path")
        }
        guard !trimmed.split(separator: "/").contains("..") else {
            throw ValidationError("\(flagName) cannot contain '..' path traversal")
        }
    }

    static func parsePentanomial(_ raw: String) throws -> DraughtsPentanomialCounts {
        let parts = raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        guard parts.count == 5 else {
            throw ValidationError("--pentanomial requires 5 comma-separated counts: WW,WD,DDWL,LD,LL")
        }
        var ints: [Int] = []
        ints.reserveCapacity(5)
        for part in parts {
            guard let value = Int(part), value >= 0 else {
                throw ValidationError("Invalid non-negative count '\(part)' in --pentanomial")
            }
            ints.append(value)
        }
        return try DraughtsPentanomialCounts(descendingBuckets: ints)
    }

    static func readRegularFile(at rawPath: String, maxBytes: Int, flagName: String = "--input") throws -> Data {
        try validatePath(rawPath, flagName: flagName)
        let expanded = (rawPath as NSString).expandingTildeInPath
        let path = URL(fileURLWithPath: expanded).standardizedFileURL.path
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw ValidationError("Unable to open regular file '\(rawPath)'")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0, (statBuf.st_mode & S_IFMT) == S_IFREG else {
            throw ValidationError("Input '\(rawPath)' is not a regular file")
        }
        guard statBuf.st_size <= Int64(maxBytes) else {
            throw DraughtsCorpusError.inputTooLarge(bytes: Int(clamping: statBuf.st_size), limit: maxBytes)
        }
        let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
        guard data.count <= maxBytes else {
            throw DraughtsCorpusError.inputTooLarge(bytes: data.count, limit: maxBytes)
        }
        return data
    }

    static func writeAtomic(_ data: Data, to rawPath: String) throws {
        try validatePath(rawPath, flagName: "--output")
        let url = URL(fileURLWithPath: (rawPath as NSString).expandingTildeInPath).standardizedFileURL
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: [.atomic])
    }

    static func printJSON<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        print(String(decoding: data, as: UTF8.self))
    }
}
