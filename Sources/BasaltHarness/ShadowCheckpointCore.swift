import BasaltCore
import Foundation

public enum ShadowFileState: Codable, Sendable, Equatable {
    case present(sha256: String, byteCount: Int, permissions: Int)
    case absent
}

public struct ShadowTurnFileRecord: Codable, Sendable, Equatable {
    public let relativePath: String
    public let preTurnState: ShadowFileState

    public init(relativePath: String, preTurnState: ShadowFileState) {
        self.relativePath = relativePath
        self.preTurnState = preTurnState
    }
}

public struct ShadowCheckpointTurn: Codable, Sendable, Equatable {
    public let turnIndex: Int
    public let turnID: String
    public let timestampEpochSeconds: Double
    public let markerHMS: String
    public let files: [ShadowTurnFileRecord]

    public init(
        turnIndex: Int,
        turnID: String,
        timestampEpochSeconds: Double,
        markerHMS: String,
        files: [ShadowTurnFileRecord]
    ) {
        self.turnIndex = turnIndex
        self.turnID = turnID
        self.timestampEpochSeconds = timestampEpochSeconds
        self.markerHMS = markerHMS
        self.files = files
    }
}

public struct ShadowCheckpointManifest: Codable, Sendable, Equatable {
    public let sessionID: String
    public var nextTurnIndex: Int
    public var turns: [ShadowCheckpointTurn]

    public init(sessionID: String, nextTurnIndex: Int = 0, turns: [ShadowCheckpointTurn] = []) {
        self.sessionID = sessionID
        self.nextTurnIndex = nextTurnIndex
        self.turns = turns
    }
}

public enum ShadowRollbackSince: Sendable, Equatable {
    case turnIndex(Int)
    case turnID(String)
    case timestamp(Date)
    case hmsMarker(String)
}

public struct ShadowRollbackPlan: Sendable, Equatable {
    public let targetByPath: [String: ShadowFileState]
    public let orderedPaths: [String]
    public let revertedTurnIDs: [String]
    public let remainingTurns: [ShadowCheckpointTurn]
}

public struct ShadowRollbackReport: Sendable, Equatable {
    public let restoredPaths: [String]
    public let deletedPaths: [String]
    public let skippedPaths: [String]
    public let revertedTurnIDs: [String]
}

public enum ShadowCheckpointError: Error, Sendable, Equatable, LocalizedError {
    case invalidSessionID(String)
    case invalidPath(String)
    case protectedVCSPath(String)
    case unknownRollbackTarget(String)
    case missingSnapshotBlob(String)
    case ioFailure(SessionFileError)

    public var errorDescription: String? {
        switch self {
        case .invalidSessionID(let id): "Invalid checkpoint session ID: '\(id)'"
        case .invalidPath(let path): "Invalid checkpoint file path: '\(path)'"
        case .protectedVCSPath(let path): "Protected VCS path cannot be snapshotted or overwritten: '\(path)'"
        case .unknownRollbackTarget(let target): "Unknown rollback target: '\(target)'"
        case .missingSnapshotBlob(let sha): "Missing checkpoint snapshot blob: \(sha)"
        case .ioFailure(let err): err.localizedDescription
        }
    }
}

public enum ShadowGlobMatcher {
    public static func matches(pattern: String, path: String) -> Bool {
        let patSegments = pattern.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        let pathSegments = path.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        return matchSegments(patSegments, pathSegments)
    }

    private static func matchSegments(_ pat: [String], _ path: [String]) -> Bool {
        guard !pat.isEmpty else { return path.isEmpty }
        var dp = Array(repeating: Array(repeating: false, count: path.count + 1), count: pat.count + 1)
        dp[0][0] = true
        for i in 1 ... pat.count where pat[i - 1] == "**" {
            dp[i][0] = dp[i - 1][0]
        }
        for i in 1 ... pat.count {
            let pSeg = pat[i - 1]
            for j in 1 ... path.count {
                if pSeg == "**" {
                    dp[i][j] = dp[i - 1][j] || dp[i][j - 1]
                } else if dp[i - 1][j - 1], matchSegmentWildcard(pSeg, path[j - 1]) {
                    dp[i][j] = true
                }
            }
        }
        return dp[pat.count][path.count]
    }

    private static func matchSegmentWildcard(_ pattern: String, _ text: String) -> Bool {
        let p = Array(pattern)
        let t = Array(text)
        guard !p.isEmpty else { return t.isEmpty }
        var dp = Array(repeating: Array(repeating: false, count: t.count + 1), count: p.count + 1)
        dp[0][0] = true
        for i in 1 ... p.count where p[i - 1] == "*" {
            dp[i][0] = dp[i - 1][0]
        }
        for i in 1 ... p.count {
            for j in 1 ... t.count {
                if p[i - 1] == "*" {
                    dp[i][j] = dp[i - 1][j] || dp[i][j - 1]
                } else if p[i - 1] == "?" || p[i - 1] == t[j - 1] {
                    dp[i][j] = dp[i - 1][j - 1]
                }
            }
        }
        return dp[p.count][t.count]
    }
}

public enum ShadowCheckpointCore {
    public static func isProtectedVCSPath(_ relativePath: String) -> Bool {
        relativePath.split(separator: "/").contains { segment in
            let lowered = segment.lowercased()
            return lowered == ".git" || lowered == ".jj"
        }
    }

    public static func formatHMS(
        _ date: Date,
        timeZone: TimeZone = TimeZone(secondsFromGMT: 0) ?? .current
    ) -> String {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = timeZone
        let comps = calendar.dateComponents([.hour, .minute, .second], from: date)
        let h = comps.hour ?? 0
        let m = comps.minute ?? 0
        let s = comps.second ?? 0
        return String(format: "%02d:%02d:%02d", h, m, s)
    }

    public static func planRollback(
        manifest: ShadowCheckpointManifest,
        since: ShadowRollbackSince,
        glob: String?
    ) throws(ShadowCheckpointError) -> ShadowRollbackPlan {
        guard let cutoff = try resolveCutoffIndex(turns: manifest.turns, since: since) else {
            return ShadowRollbackPlan(
                targetByPath: [:],
                orderedPaths: [],
                revertedTurnIDs: [],
                remainingTurns: manifest.turns
            )
        }
        var targetByPath: [String: ShadowFileState] = [:]
        var revertedTurnIDs: [String] = []
        var remainingTurns = Array(manifest.turns[..<cutoff])
        for turn in manifest.turns[cutoff...] {
            var keptFiles: [ShadowTurnFileRecord] = []
            var touchedTurn = false
            for record in turn.files {
                let matches = glob.map { ShadowGlobMatcher.matches(pattern: $0, path: record.relativePath) } ?? true
                if matches {
                    touchedTurn = true
                    if targetByPath[record.relativePath] == nil {
                        targetByPath[record.relativePath] = record.preTurnState
                    }
                } else {
                    keptFiles.append(record)
                }
            }
            if touchedTurn { revertedTurnIDs.append(turn.turnID) }
            if !keptFiles.isEmpty {
                remainingTurns.append(ShadowCheckpointTurn(
                    turnIndex: turn.turnIndex,
                    turnID: turn.turnID,
                    timestampEpochSeconds: turn.timestampEpochSeconds,
                    markerHMS: turn.markerHMS,
                    files: keptFiles
                ))
            }
        }
        return ShadowRollbackPlan(
            targetByPath: targetByPath,
            orderedPaths: targetByPath.keys.sorted(),
            revertedTurnIDs: revertedTurnIDs,
            remainingTurns: remainingTurns
        )
    }

    private static func resolveCutoffIndex(
        turns: [ShadowCheckpointTurn],
        since: ShadowRollbackSince
    ) throws(ShadowCheckpointError) -> Int? {
        switch since {
        case .turnIndex(let target):
            guard let idx = turns.firstIndex(where: { $0.turnIndex >= target }) else {
                throw .unknownRollbackTarget("turnIndex \(target)")
            }
            return idx
        case .turnID(let id):
            guard let idx = turns.firstIndex(where: { $0.turnID == id }) else {
                throw .unknownRollbackTarget("turnID \(id)")
            }
            return idx
        case .timestamp(let date):
            let epoch = date.timeIntervalSince1970
            return turns.firstIndex(where: { $0.timestampEpochSeconds >= epoch })
        case .hmsMarker(let hms):
            return turns.firstIndex(where: { $0.markerHMS >= hms })
        }
    }
}
