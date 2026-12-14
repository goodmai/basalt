import ArgumentParser
import BasaltSolver
import Darwin
import Foundation

extension SolverCommand {
    struct Replay: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "replay-prep",
            abstract: "Parse offline PGN/PDN/FIBS replay files and prepare DoRA batches"
        )

        @Option(name: .long, help: "Game kind: chess | draughts | narde.")
        var game: String

        @Option(name: .long, help: "Local path to PGN, PDN, or FIBS replay file.")
        var input: String

        @Option(name: .long, help: "DoRA training batch size.")
        var batchSize: Int = 64

        @Option(name: .long, help: "Optional JSONL output path for prepared samples.")
        var output: String?

        @Flag(name: .long, help: "Parse and report dataset metrics JSON without writing output.")
        var dryRun: Bool = false

        mutating func validate() throws {
            guard SolverReplayGameKind(rawValue: game.lowercased()) != nil else {
                throw ValidationError("Invalid --game '\(game)'; expected chess | draughts | narde")
            }
            if batchSize < 1 {
                throw ValidationError("--batch-size must be at least 1")
            }
            let trimmed = input.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !trimmed.contains("\0") else {
                throw ValidationError("--input must be a non-empty file path")
            }
            if trimmed.split(separator: "/").contains("..") {
                throw ValidationError("--input cannot contain '..' path traversal")
            }
        }

        mutating func run() async throws {
            guard let kind = SolverReplayGameKind(rawValue: game.lowercased()) else {
                throw ValidationError("Invalid --game '\(game)'")
            }
            let result = try Self.execute(
                game: kind,
                inputPath: input,
                batchSize: batchSize,
                outputPath: output,
                dryRun: dryRun
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(result.metrics)
            print(String(decoding: data, as: UTF8.self))
        }

        static func execute(
            game: SolverReplayGameKind,
            inputPath: String,
            batchSize: Int = 64,
            outputPath: String? = nil,
            dryRun: Bool = false
        ) throws -> SolverReplayPrepResult {
            let text = try readRegularFile(at: inputPath, maxBytes: SolverReplayDoRACore.maxInputBytes)
            let result = try SolverReplayDoRACore.prepareReplay(
                game: game,
                text: text,
                batchSize: batchSize,
                dryRun: dryRun
            )
            if !dryRun, let outputPath, !outputPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                try writeSamplesJSONL(result.samples, to: outputPath)
            }
            return result
        }

        private static func readRegularFile(at rawPath: String, maxBytes: Int) throws -> String {
            let expanded = (rawPath as NSString).expandingTildeInPath
            let resolved = URL(fileURLWithPath: expanded).standardizedFileURL.resolvingSymlinksInPath().path
            let fd = Darwin.open(resolved, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
            guard fd >= 0 else {
                throw ValidationError("Unable to open replay file '\(rawPath)'")
            }
            let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
            var statBuf = stat()
            guard Darwin.fstat(fd, &statBuf) == 0, (statBuf.st_mode & S_IFMT) == S_IFREG else {
                throw ValidationError("Replay input '\(rawPath)' is not a regular file")
            }
            let fileSize = Int(statBuf.st_size)
            guard fileSize <= maxBytes else {
                throw SolverReplayError.inputTooLarge(fileSize, limit: maxBytes)
            }
            let data = try handle.readToEnd() ?? Data()
            guard data.count <= maxBytes else {
                throw SolverReplayError.inputTooLarge(data.count, limit: maxBytes)
            }
            guard let text = String(data: data, encoding: .utf8) else {
                throw SolverReplayError.malformedPGN("Replay input is not valid UTF-8")
            }
            return text
        }

        private static func writeSamplesJSONL(_ samples: [SolverReplaySample], to outputPath: String) throws {
            let trimmed = outputPath.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.contains("\0"), !trimmed.split(separator: "/").contains("..") else {
                throw ValidationError("--output path contains invalid characters or traversal")
            }
            let url = URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath).standardizedFileURL
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            var data = Data()
            for sample in samples {
                data.append(try encoder.encode(sample))
                data.append(0x0A)
            }
            try data.write(to: url, options: [.atomic])
        }
    }
}
