import ArgumentParser
import BasaltBench
import BasaltCore
import Foundation

enum LeanCorpusTrackOption: String, Sendable, CaseIterable, ExpressibleByArgument {
    case sft
    case rlvr
    case all

    var tracks: Set<LeanCorpusTrack> {
        switch self {
        case .sft: [.verifiedProofSFT]
        case .rlvr: [.conjectureRLVR]
        case .all: [.verifiedProofSFT, .conjectureRLVR]
        }
    }
}

enum LeanCorpusOutputFormat: String, Sendable, CaseIterable, ExpressibleByArgument {
    case json
    case markdown
}

extension BenchCommand {
    struct LeanCorpus: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "lean-corpus",
            abstract: "Build a hygiene-filtered Lean 4 SFT/RLVR JSONL corpus from local frontier math repositories (#1666)"
        )

        @Option(name: .customLong("repo-dir"), help: "Path to local frontier math repository directory")
        var repoDir: String

        @Option(name: .customLong("repo-id"), help: "FrontierMathRepoCatalog ID or owner/repo slug")
        var repoID: String?

        @Option(name: .customLong("output"), help: "Destination path for output JSONL corpus (written atomically with 0600 mode)")
        var output: String?

        @Option(name: .customLong("track"), help: "Corpus track selection: sft | rlvr | all (default: all)")
        var track: LeanCorpusTrackOption = .all

        @Flag(name: .customLong("allow-sorry"), help: "Include sorry-bearing conjectures in RLVR track (never admitted into SFT)")
        var allowSorry = false

        @Option(name: .customLong("format"), help: "Summary output format: markdown | json (default: markdown)")
        var format: LeanCorpusOutputFormat = .markdown

        mutating func validate() throws {
            if repoDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--repo-dir must not be empty")
            }
            if let repoID, repoID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--repo-id must not be empty")
            }
            if let output, output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw ValidationError("--output must not be empty")
            }
        }

        func run() async throws {
            let result = try executeBuild()
            if let output {
                let expanded = (output as NSString).expandingTildeInPath
                try FrontierMathLeanCorpusBuilder.writeJSONL(result, to: URL(fileURLWithPath: expanded))
            }
            print(try renderOutput(result))
        }

        func executeBuild() throws -> LeanCorpusBuildResult {
            let expanded = (repoDir as NSString).expandingTildeInPath
            let repoURL = URL(fileURLWithPath: expanded).standardizedFileURL
            let includeConjectures = (track == .rlvr) || (track == .all && allowSorry)
            let policy = LeanHygienePolicy(allowSorry: allowSorry)
            let options = LeanCorpusBuildOptions(
                repoID: repoID,
                policy: policy,
                includeConjectures: includeConjectures,
                selectedTracks: track.tracks,
                emitVerificationManifest: true
            )
            return try FrontierMathLeanCorpusBuilder.build(at: repoURL, options: options)
        }

        func renderOutput(_ result: LeanCorpusBuildResult) throws -> String {
            switch format {
            case .json:
                return String(decoding: try result.renderSummaryJSON(), as: UTF8.self)
            case .markdown:
                return result.renderSummaryMarkdown()
            }
        }
    }
}
