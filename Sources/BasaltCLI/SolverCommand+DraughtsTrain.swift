import ArgumentParser
import BasaltSolver
import BasaltSolverMLX
import Darwin
import Foundation

extension SolverCommand {
    struct DraughtsTrainNNUESubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "draughts-train-nnue",
            abstract: "Train dual 10x10 and 8x8 Draughts NNUE evaluators with MLX and export safetensors"
        )

        @Option(name: .long, help: "Combined NDJSON corpus path containing draughts100 and checkers records.")
        var corpus: String?

        @Option(name: .long, help: "Separate draughts100 NDJSON corpus path.")
        var draughts100Corpus: String?

        @Option(name: .long, help: "Separate checkers NDJSON corpus path.")
        var checkersCorpus: String?

        @Option(name: .long, help: "Output path for draughts_nnue.safetensors.")
        var output: String

        @Option(name: .long, help: "Number of training epochs.")
        var epochs: Int = 10

        @Option(name: .long, help: "Mini-batch size.")
        var batchSize: Int = 32

        @Option(name: .long, help: "AdamW learning rate.")
        var learningRate: Float = 0.01

        @Option(name: .long, help: "Shared hidden dimension (multiple of 8 in 8...512).")
        var hiddenDim: Int = 128

        @Option(name: .long, help: "Shared phase bucket count in 1...16.")
        var phaseBuckets: Int = 4

        @Option(name: .long, help: "Optional draughts100 hidden dimension override (8...512, multiple of 8).")
        var draughts100HiddenDim: Int?

        @Option(name: .long, help: "Optional draughts100 phase bucket override (1...16).")
        var draughts100PhaseBuckets: Int?

        @Option(name: .long, help: "Optional checkers hidden dimension override (8...512, multiple of 8).")
        var checkersHiddenDim: Int?

        @Option(name: .long, help: "Optional checkers phase bucket override (1...16).")
        var checkersPhaseBuckets: Int?

        @Flag(name: .long, help: "Use wide v2 512x8 architecture defaults for both draughts100 and checkers.")
        var v2Preset: Bool = false

        @Option(name: .long, help: "Centipawn logistic scale for draughts100 loss.")
        var cpScale: Float = 410.0

        @Option(name: .long, help: "Centipawn logistic scale for 8x8 checkers loss.")
        var checkersCpScale: Float = 240.0

        @Flag(name: .long, help: "Disable quantization-aware straight-through rounding during training.")
        var noQat: Bool = false

        @Flag(name: .long, help: "Use uniform 1.0 weights across D1-D5 tiers instead of #1358 tier weights.")
        var uniformTierWeights: Bool = false

        @Option(name: .long, help: "Deterministic training seed.")
        var seed: UInt64 = 2026

        @Option(name: .long, help: "Feature accumulator quantization scale QA.")
        var qa: Int32 = 255

        @Option(name: .long, help: "Output weight quantization scale QB.")
        var qb: Int32 = 64

        @Option(name: .long, help: "Centipawn output scale.")
        var scale: Int32 = 400

        @Flag(name: .long, help: "Emit structured JSON output.")
        var json: Bool = false

        mutating func validate() throws {
            let hasCombined = corpus != nil
            let hasSplit = draughts100Corpus != nil || checkersCorpus != nil
            guard hasCombined != hasSplit else {
                throw ValidationError("Provide either --corpus or both --draughts100-corpus and --checkers-corpus")
            }
            if hasSplit {
                guard let d100 = draughts100Corpus, let chk = checkersCorpus else {
                    throw ValidationError("Both --draughts100-corpus and --checkers-corpus are required together")
                }
                try DraughtsTrainCLIHelpers.validatePath(d100, flagName: "--draughts100-corpus")
                try DraughtsTrainCLIHelpers.validatePath(chk, flagName: "--checkers-corpus")
            } else if let corpus {
                try DraughtsTrainCLIHelpers.validatePath(corpus, flagName: "--corpus")
            }
            try DraughtsTrainCLIHelpers.validatePath(output, flagName: "--output")
            _ = try buildConfig()
        }

        mutating func run() async throws {
            let config = try buildConfig()
            let samples = try loadSamples(config: config)
            let outURL = try DraughtsTrainCLIHelpers.prepareOutputURL(output)
            let trained = try DraughtsNNUETrainer.train(
                draughts100Samples: samples.draughts100,
                checkersSamples: samples.checkers,
                config: config,
                exportURL: outURL
            )
            if json {
                try DraughtsTrainCLIHelpers.printJSON(trained.result)
                return
            }
            let dLast = trained.result.draughts100Metrics.last?.totalLoss ?? 0
            let cLast = trained.result.checkersMetrics.last?.totalLoss ?? 0
            let shaShort = String((trained.result.exportedSHA256 ?? "").prefix(16))
            let safe = trained.result.verification?.isSafe == true ? "true" : "false"
            print(
                String(
                    format: "DRAUGHTS_TRAIN_NNUE arch=%@ d100_n=%d d100_loss=%.4f chk_n=%d chk_loss=%.4f sha256=%@ safe=%@ out=%@",
                    trained.result.architecture,
                    trained.result.draughts100SampleCount, dLast,
                    trained.result.checkersSampleCount, cLast,
                    shaShort, safe, outURL.path
                )
            )
        }
    }
}

extension SolverCommand.DraughtsTrainNNUESubcommand {
    func buildConfig() throws -> DraughtsNNUETrainConfig {
        guard cpScale.isFinite, cpScale > 0 else {
            throw ValidationError("--cp-scale must be finite and positive")
        }
        var config = DraughtsNNUETrainConfig()
        config.epochs = epochs
        config.batchSize = batchSize
        config.learningRate = learningRate
        config.seed = seed
        config.qa = qa
        config.qb = qb
        config.scale = scale
        config.lossConfig.cpScale = cpScale
        config.checkersCpScale = checkersCpScale
        config.quantizationAwareRounding = !noQat
        config.tierWeights = uniformTierWeights ? .uniform : .default
        let fallbackHidden = v2Preset ? 512 : hiddenDim
        let fallbackBuckets = v2Preset ? 8 : phaseBuckets
        let d100Hidden = draughts100HiddenDim ?? fallbackHidden
        let d100Buckets = draughts100PhaseBuckets ?? fallbackBuckets
        let chkHidden = checkersHiddenDim ?? fallbackHidden
        let chkBuckets = checkersPhaseBuckets ?? fallbackBuckets
        config.draughts100Spec = DraughtsVariantSpec.draughts100.withArchitecture(
            hiddenDims: d100Hidden, phaseBucketCount: d100Buckets
        )
        config.checkersSpec = DraughtsVariantSpec.checkers.withArchitecture(
            hiddenDims: chkHidden, phaseBucketCount: chkBuckets
        )
        do {
            try config.validate()
        } catch {
            throw ValidationError(error.description)
        }
        return config
    }

    func loadSamples(
        config: DraughtsNNUETrainConfig
    ) throws -> (draughts100: [DraughtsNNUETrainSample], checkers: [DraughtsNNUETrainSample]) {
        if let corpus {
            let raw = try DraughtsTrainCLIHelpers.readRegularFile(
                at: corpus, maxBytes: DraughtsCorpusPipeline.defaultMaxBytes, flagName: "--corpus"
            )
            let records = try DraughtsCorpusPipeline.decodeNDJSON(raw)
            return try DraughtsNNUETrainer.samplesFromCorpusRecords(
                records, cpScale: config.lossConfig.cpScale,
                checkersCpScale: config.checkersCpScale, tierWeights: config.tierWeights
            )
        }
        guard let dPath = draughts100Corpus, let cPath = checkersCorpus else {
            throw ValidationError("Missing corpus path")
        }
        let dRaw = try DraughtsTrainCLIHelpers.readRegularFile(
            at: dPath, maxBytes: DraughtsCorpusPipeline.defaultMaxBytes, flagName: "--draughts100-corpus"
        )
        let cRaw = try DraughtsTrainCLIHelpers.readRegularFile(
            at: cPath, maxBytes: DraughtsCorpusPipeline.defaultMaxBytes, flagName: "--checkers-corpus"
        )
        let dSplit = try DraughtsNNUETrainer.samplesFromCorpusRecords(
            try DraughtsCorpusPipeline.decodeNDJSON(dRaw),
            cpScale: config.lossConfig.cpScale, checkersCpScale: config.checkersCpScale, tierWeights: config.tierWeights
        )
        let cSplit = try DraughtsNNUETrainer.samplesFromCorpusRecords(
            try DraughtsCorpusPipeline.decodeNDJSON(cRaw),
            cpScale: config.lossConfig.cpScale, checkersCpScale: config.checkersCpScale, tierWeights: config.tierWeights
        )
        guard dSplit.checkers.isEmpty else {
            throw ValidationError("--draughts100-corpus contains \(dSplit.checkers.count) checkers record(s)")
        }
        guard cSplit.draughts100.isEmpty else {
            throw ValidationError("--checkers-corpus contains \(cSplit.draughts100.count) draughts100 record(s)")
        }
        return (dSplit.draughts100, cSplit.checkers)
    }
}

extension SolverCommand {
    struct DraughtsSPRTRunSubcommand: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "draughts-sprt-run",
            abstract: "Run deterministic paired opening-ballot Draughts SPRT matches with pentanomial early stopping"
        )

        @Option(name: .long, help: "Variant: draughts100 | checkers.")
        var variant: String = "draughts100"

        @Option(name: .long, help: "SPRT tier: tier1_smoke | tier2_standard | tier3_promotion.")
        var tier: String = "tier1_smoke"

        @Option(name: .long, help: "Optional path to candidate draughts_nnue.safetensors.")
        var candidateNnue: String?

        @Option(name: .long, help: "Optional path to baseline draughts_nnue.safetensors.")
        var baselineNnue: String?

        @Option(name: .long, help: "Optional expected SHA-256 hex digest for --candidate-nnue.")
        var candidateSha256: String?

        @Option(name: .long, help: "Optional expected SHA-256 hex digest for --baseline-nnue.")
        var baselineSha256: String?

        @Option(name: .long, help: "Maximum number of paired opening ballots.")
        var pairs: Int = 10

        @Option(name: .long, help: "Minimum pairs played before early stopping (defaults to tier minimum).")
        var minPairs: Int?

        @Option(name: .long, help: "Maximum search depth.")
        var maxDepth: Int = 6

        @Option(name: .long, help: "Deterministic maximum search nodes per move.")
        var maxNodes: Int = 20_000

        @Option(name: .long, help: "Move time limit in milliseconds.")
        var movetimeMs: Int = 5_000

        @Option(name: .long, help: "Maximum turn plies per game.")
        var maxPlies: Int = 160

        @Option(name: .long, help: "Opening ballot depth in plies (0...16).")
        var ballotPlies: Int = 3

        @Option(name: .long, help: "Deterministic match seed.")
        var seed: UInt64 = 2026

        @Flag(name: .long, help: "Enable DraughtsOpeningBook.standard.")
        var useBook: Bool = false

        @Option(name: .long, help: "Optional path to binary BDBB endgame bitbase.")
        var bitbase: String?

        @Flag(name: .long, help: "Disable early stopping when H0/H1 bounds are crossed.")
        var noEarlyStop: Bool = false

        @Option(name: .long, help: "Optional override for H0 Elo.")
        var elo0: Double?

        @Option(name: .long, help: "Optional override for H1 Elo.")
        var elo1: Double?

        @Option(name: .long, help: "Optional override for alpha within (0, 0.5).")
        var alpha: Double?

        @Option(name: .long, help: "Optional override for beta within (0, 0.5).")
        var beta: Double?

        @Option(name: .long, help: "Optional minimum Elo gain target (e.g. 250) recorded in evidence.")
        var targetElo: Double?

        @Option(name: .long, help: "Optional output path to atomically write full JSON SPRT evidence.")
        var evidenceOut: String?

        @Flag(name: .long, help: "Emit structured JSON output.")
        var json: Bool = false

        mutating func validate() throws {
            _ = try buildMatchConfig()
            guard maxDepth >= 1, maxDepth <= 30 else { throw ValidationError("--max-depth must be in 1...30") }
            guard maxNodes >= 1 else { throw ValidationError("--max-nodes must be at least 1") }
            guard movetimeMs >= 5 else { throw ValidationError("--movetime-ms must be at least 5") }
            if let candidateNnue { try DraughtsTrainCLIHelpers.validatePath(candidateNnue, flagName: "--candidate-nnue") }
            if let baselineNnue { try DraughtsTrainCLIHelpers.validatePath(baselineNnue, flagName: "--baseline-nnue") }
            if let bitbase { try DraughtsTrainCLIHelpers.validatePath(bitbase, flagName: "--bitbase") }
            if let evidenceOut { try DraughtsTrainCLIHelpers.validatePath(evidenceOut, flagName: "--evidence-out") }
            if let candidateSha256 {
                guard candidateNnue != nil else { throw ValidationError("--candidate-sha256 requires --candidate-nnue") }
                try DraughtsTrainCLIHelpers.validateSHA256(candidateSha256, flagName: "--candidate-sha256")
            }
            if let baselineSha256 {
                guard baselineNnue != nil else { throw ValidationError("--baseline-sha256 requires --baseline-nnue") }
                try DraughtsTrainCLIHelpers.validateSHA256(baselineSha256, flagName: "--baseline-sha256")
            }
        }

        mutating func run() async throws {
            let config = try buildMatchConfig()
            let search = DraughtsSearchConfig(maxDepth: maxDepth, minDepth: 1, timeLimit: .milliseconds(movetimeMs), maxNodes: maxNodes)
            let book = useBook ? DraughtsOpeningBook.standard : nil
            let loadedBitbase = try loadBitbase(expectedVariant: config.variant)
            let candLoaded = try loadOptionalNNUE(path: candidateNnue, expectedSHA256: candidateSha256, flagName: "--candidate-nnue")
            let baseLoaded = try loadOptionalNNUE(path: baselineNnue, expectedSHA256: baselineSha256, flagName: "--baseline-nnue")
            let candidate = DraughtsPlayerSpec(
                name: candLoaded != nil ? "candidate_nnue" : "candidate_eval",
                searchConfig: search, nnue: candLoaded?.nnue, book: book,
                bitbase: loadedBitbase, nnueSHA256: candLoaded?.sha256
            )
            let baseline = DraughtsPlayerSpec(
                name: baseLoaded != nil ? "baseline_nnue" : "baseline_eval",
                searchConfig: search, nnue: baseLoaded?.nnue, book: book,
                bitbase: loadedBitbase, nnueSHA256: baseLoaded?.sha256
            )
            let report = try DraughtsSPRTMatchRunner.run(config: config, candidate: candidate, baseline: baseline)
            if let evidenceOut {
                let encoded = try report.encodeEvidenceJSON()
                try DraughtsTrainCLIHelpers.writeAtomicFile(encoded, to: evidenceOut, flagName: "--evidence-out")
            }
            if json {
                try DraughtsTrainCLIHelpers.printJSON(report)
                return
            }
            print(formatSummaryLine(report))
        }
    }
}

extension SolverCommand.DraughtsSPRTRunSubcommand {
    func buildMatchConfig() throws -> DraughtsSPRTMatchConfig {
        guard let parsedVariant = DraughtsBoardVariant.parse(variant) else {
            throw ValidationError("Invalid --variant '\(variant)'; expected draughts100 | checkers")
        }
        guard let parsedTier = DraughtsSPRTTier.parse(tier) else {
            throw ValidationError("Invalid --tier '\(tier)'; expected tier1_smoke | tier2_standard | tier3_promotion")
        }
        var config = DraughtsSPRTMatchConfig(variant: parsedVariant, tier: parsedTier, maxPairs: pairs, seed: seed)
        let base = config.bounds
        config.bounds = DraughtsSPRTBoundsConfig(
            elo0: elo0 ?? base.elo0, elo1: elo1 ?? base.elo1,
            alpha: alpha ?? base.alpha, beta: beta ?? base.beta, usePentanomial: true
        )
        if let minPairs { config.minPairs = minPairs }
        config.maxPlies = maxPlies
        config.ballotPlies = ballotPlies
        config.earlyStop = !noEarlyStop
        config.targetElo = targetElo
        do {
            try config.validate()
        } catch {
            throw ValidationError(error.description)
        }
        return config
    }

    private func loadOptionalNNUE(
        path: String?,
        expectedSHA256: String?,
        flagName: String
    ) throws -> (nnue: DraughtsNNUE, sha256: String)? {
        guard let path else { return nil }
        let data = try DraughtsTrainCLIHelpers.readRegularFile(at: path, maxBytes: 128 * 1024 * 1024, flagName: flagName)
        let verified = try DraughtsNNUE.verifySafetensorsData(data, expectedSHA256: expectedSHA256)
        return (verified.nnue, verified.report.sha256)
    }

    private func loadBitbase(expectedVariant: DraughtsBoardVariant) throws -> DraughtsEndgameBitbase? {
        guard let bitbase else { return nil }
        let data = try DraughtsTrainCLIHelpers.readRegularFile(at: bitbase, maxBytes: 256 * 1024 * 1024, flagName: "--bitbase")
        return try DraughtsEndgameBitbase.decodeBinary(data, expectedVariant: expectedVariant)
    }

    func formatSummaryLine(_ report: DraughtsSPRTMatchReport) -> String {
        let p = report.pentanomial
        var line = String(
            format: "DRAUGHTS_SPRT_RUN variant=%@ tier=%@ pairs=%d/%d early=%@ penta=%d,%d,%d,%d,%d decision=%@ llr=%.3f elo=%+.1f",
            report.variant.rawValue, report.tier.rawValue, report.pairsPlayed, report.maxPairs,
            report.stoppedEarly ? "true" : "false", p.ww, p.wd, p.ddOrWL, p.ld, p.ll,
            report.sprt.decision.rawValue, report.sprt.llr, report.sprt.eloDelta
        )
        if let target = report.targetElo, let meets = report.meetsTargetElo {
            line += String(format: " target_elo=%+.1f meets_target=%@", target, meets ? "true" : "false")
        }
        return line
    }
}

private enum DraughtsTrainCLIHelpers {
    @discardableResult
    static func validatePath(_ raw: String, flagName: String) throws -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else {
            throw ValidationError("\(flagName) must be a non-empty file path")
        }
        guard !trimmed.split(separator: "/").contains("..") else {
            throw ValidationError("\(flagName) cannot contain '..' path traversal")
        }
        return trimmed
    }

    static func validateSHA256(_ raw: String, flagName: String) throws {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard trimmed.count == 64, trimmed.utf8.allSatisfy({ b in
            (b >= 48 && b <= 57) || (b >= 97 && b <= 102)
        }) else {
            throw ValidationError("\(flagName) must be 64 hexadecimal characters")
        }
    }

    static func readRegularFile(at rawPath: String, maxBytes: Int, flagName: String) throws -> Data {
        let trimmed = try validatePath(rawPath, flagName: flagName)
        let expanded = (trimmed as NSString).expandingTildeInPath
        let path = URL(fileURLWithPath: expanded).standardizedFileURL.path
        let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw ValidationError("Unable to open regular file '\(trimmed)'") }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0,
              (statBuf.st_mode & S_IFMT) == S_IFREG,
              statBuf.st_nlink == 1 else {
            throw ValidationError("Input '\(trimmed)' is not a single-link regular file")
        }
        guard statBuf.st_size <= Int64(maxBytes) else {
            throw ValidationError("Input '\(trimmed)' exceeds maximum size of \(maxBytes) bytes")
        }
        let data = try handle.read(upToCount: maxBytes + 1) ?? Data()
        guard data.count <= maxBytes else {
            throw ValidationError("Input '\(trimmed)' exceeds maximum size of \(maxBytes) bytes")
        }
        return data
    }

    static func prepareOutputURL(_ rawPath: String) throws -> URL {
        let trimmed = try validatePath(rawPath, flagName: "--output")
        let url = URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath).standardizedFileURL
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        return url
    }

    static func writeAtomicFile(_ data: Data, to rawPath: String, flagName: String) throws {
        let trimmed = try validatePath(rawPath, flagName: flagName)
        let url = URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath).standardizedFileURL
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var targetStat = stat()
        if Darwin.lstat(url.path, &targetStat) == 0 {
            let mode = targetStat.st_mode & S_IFMT
            if mode == S_IFLNK { throw ValidationError("\(flagName) cannot target a symlink") }
            if mode == S_IFDIR { throw ValidationError("\(flagName) cannot target a directory") }
        }
        let tempURL = url.deletingLastPathComponent().appending(path: ".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = Darwin.open(tempURL.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw ValidationError("Unable to create temporary file for \(flagName)") }
        var closed = false
        defer { if !closed { _ = Darwin.close(fd) } }
        let wroteAll = data.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return true }
            var offset = 0
            while offset < raw.count {
                let n = Darwin.write(fd, base.advanced(by: offset), raw.count - offset)
                if n < 0 { if errno == EINTR { continue }; return false }
                offset += n
            }
            return true
        }
        guard wroteAll, Darwin.fsync(fd) == 0 else {
            _ = Darwin.unlink(tempURL.path)
            throw ValidationError("Failed writing \(flagName)")
        }
        closed = true
        _ = Darwin.close(fd)
        guard Darwin.rename(tempURL.path, url.path) == 0 else {
            _ = Darwin.unlink(tempURL.path)
            throw ValidationError("Failed renaming \(flagName)")
        }
    }

    static func printJSON<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        let data = try encoder.encode(value)
        print(String(decoding: data, as: UTF8.self))
    }
}
