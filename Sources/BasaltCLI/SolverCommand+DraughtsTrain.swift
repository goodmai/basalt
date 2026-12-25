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

        @Option(name: .long, help: "Hidden dimension (multiple of 8 in 8...512).")
        var hiddenDim: Int = 128

        @Option(name: .long, help: "Phase bucket count in 1...16.")
        var phaseBuckets: Int = 4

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
            let samples = try loadSamples(cpScale: config.lossConfig.cpScale)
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
            print(
                String(
                    format: "DRAUGHTS_TRAIN_NNUE arch=%@ d100_n=%d d100_loss=%.4f chk_n=%d chk_loss=%.4f out=%@",
                    trained.result.architecture,
                    trained.result.draughts100SampleCount, dLast,
                    trained.result.checkersSampleCount, cLast,
                    outURL.path
                )
            )
        }

        private func buildConfig() throws -> DraughtsNNUETrainConfig {
            var config = DraughtsNNUETrainConfig()
            config.epochs = epochs
            config.batchSize = batchSize
            config.learningRate = learningRate
            config.seed = seed
            config.qa = qa
            config.qb = qb
            config.scale = scale
            config.draughts100Spec = DraughtsVariantSpec.draughts100.withArchitecture(hiddenDims: hiddenDim, phaseBucketCount: phaseBuckets)
            config.checkersSpec = DraughtsVariantSpec.checkers.withArchitecture(hiddenDims: hiddenDim, phaseBucketCount: phaseBuckets)
            do {
                try config.validate()
            } catch {
                throw ValidationError(error.description)
            }
            return config
        }

        private func loadSamples(cpScale: Float) throws -> (draughts100: [DraughtsNNUETrainSample], checkers: [DraughtsNNUETrainSample]) {
            if let corpus {
                let raw = try DraughtsTrainCLIHelpers.readRegularFile(at: corpus, maxBytes: DraughtsCorpusPipeline.defaultMaxBytes, flagName: "--corpus")
                let records = try DraughtsCorpusPipeline.decodeNDJSON(raw)
                return try DraughtsNNUETrainer.samplesFromCorpusRecords(records, cpScale: cpScale)
            }
            guard let dPath = draughts100Corpus, let cPath = checkersCorpus else {
                throw ValidationError("Missing corpus path")
            }
            let dRaw = try DraughtsTrainCLIHelpers.readRegularFile(at: dPath, maxBytes: DraughtsCorpusPipeline.defaultMaxBytes, flagName: "--draughts100-corpus")
            let cRaw = try DraughtsTrainCLIHelpers.readRegularFile(at: cPath, maxBytes: DraughtsCorpusPipeline.defaultMaxBytes, flagName: "--checkers-corpus")
            let dSplit = try DraughtsNNUETrainer.samplesFromCorpusRecords(try DraughtsCorpusPipeline.decodeNDJSON(dRaw), cpScale: cpScale)
            let cSplit = try DraughtsNNUETrainer.samplesFromCorpusRecords(try DraughtsCorpusPipeline.decodeNDJSON(cRaw), cpScale: cpScale)
            guard dSplit.checkers.isEmpty else {
                throw ValidationError("--draughts100-corpus contains \(dSplit.checkers.count) checkers record(s)")
            }
            guard cSplit.draughts100.isEmpty else {
                throw ValidationError("--checkers-corpus contains \(cSplit.draughts100.count) draughts100 record(s)")
            }
            return (dSplit.draughts100, cSplit.checkers)
        }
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

        @Option(name: .long, help: "Maximum number of paired opening ballots.")
        var pairs: Int = 10

        @Option(name: .long, help: "Minimum pairs played before early stopping.")
        var minPairs: Int = 1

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
        }

        mutating func run() async throws {
            let config = try buildMatchConfig()
            let search = DraughtsSearchConfig(maxDepth: maxDepth, minDepth: 1, timeLimit: .milliseconds(movetimeMs), maxNodes: maxNodes)
            let book = useBook ? DraughtsOpeningBook.standard : nil
            let loadedBitbase = try loadBitbase(expectedVariant: config.variant)
            let candNNUE = try loadOptionalNNUE(path: candidateNnue, flagName: "--candidate-nnue")
            let baseNNUE = try loadOptionalNNUE(path: baselineNnue, flagName: "--baseline-nnue")
            let candidate = DraughtsPlayerSpec(name: candNNUE != nil ? "candidate_nnue" : "candidate_eval", searchConfig: search, nnue: candNNUE, book: book, bitbase: loadedBitbase)
            let baseline = DraughtsPlayerSpec(name: baseNNUE != nil ? "baseline_nnue" : "baseline_eval", searchConfig: search, nnue: baseNNUE, book: book, bitbase: loadedBitbase)
            let report = try DraughtsSPRTMatchRunner.run(config: config, candidate: candidate, baseline: baseline)
            if json {
                try DraughtsTrainCLIHelpers.printJSON(report)
                return
            }
            let p = report.pentanomial
            print(
                String(
                    format: "DRAUGHTS_SPRT_RUN variant=%@ tier=%@ pairs=%d/%d early=%@ penta=%d,%d,%d,%d,%d decision=%@ llr=%.3f elo=%+.1f",
                    report.variant.rawValue, report.tier.rawValue, report.pairsPlayed, report.maxPairs,
                    report.stoppedEarly ? "true" : "false", p.ww, p.wd, p.ddOrWL, p.ld, p.ll,
                    report.sprt.decision.rawValue, report.sprt.llr, report.sprt.eloDelta
                )
            )
        }

        private func buildMatchConfig() throws -> DraughtsSPRTMatchConfig {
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
            config.minPairs = minPairs
            config.maxPlies = maxPlies
            config.ballotPlies = ballotPlies
            config.earlyStop = !noEarlyStop
            do {
                try config.validate()
            } catch {
                throw ValidationError(error.description)
            }
            return config
        }

        private func loadOptionalNNUE(path: String?, flagName: String) throws -> DraughtsNNUE? {
            guard let path else { return nil }
            let data = try DraughtsTrainCLIHelpers.readRegularFile(at: path, maxBytes: 128 * 1024 * 1024, flagName: flagName)
            return try DraughtsNNUE.load(fromSafetensorsData: data)
        }

        private func loadBitbase(expectedVariant: DraughtsBoardVariant) throws -> DraughtsEndgameBitbase? {
            guard let bitbase else { return nil }
            let data = try DraughtsTrainCLIHelpers.readRegularFile(at: bitbase, maxBytes: 256 * 1024 * 1024, flagName: "--bitbase")
            return try DraughtsEndgameBitbase.decodeBinary(data, expectedVariant: expectedVariant)
        }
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
