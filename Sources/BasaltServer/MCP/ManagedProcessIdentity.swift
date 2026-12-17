import BasaltCore
import Darwin
import Foundation

public struct ManagedProcessIdentity: Codable, Sendable, Equatable {
    public let pid: Int32
    public let startTimeEpochMicros: UInt64
    public let configPath: String

    public init(pid: Int32, startTimeEpochMicros: UInt64, configPath: String) {
        self.pid = pid
        self.startTimeEpochMicros = startTimeEpochMicros
        self.configPath = configPath
    }

    public static func startTimeMicros(for pid: Int32) -> UInt64? {
        guard pid > 0 else { return nil }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        let read = proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size)
        guard read == size else { return nil }
        return UInt64(info.pbi_start_tvsec) &* 1_000_000 &+ UInt64(info.pbi_start_tvusec)
    }

    public static func captureCurrent(configPath: String) -> ManagedProcessIdentity? {
        let pid = ProcessInfo.processInfo.processIdentifier
        guard let started = startTimeMicros(for: pid) else { return nil }
        return ManagedProcessIdentity(pid: pid, startTimeEpochMicros: started, configPath: configPath)
    }

    public func matchesLiveProcess() -> Bool {
        guard let currentStart = Self.startTimeMicros(for: pid) else { return false }
        return currentStart == startTimeEpochMicros
    }

    public func verifiedTerminate(signal: Int32 = SIGTERM) -> Bool {
        guard matchesLiveProcess() else { return false }
        return Darwin.kill(pid, signal) == 0
    }

    public static func save(_ identity: ManagedProcessIdentity, to url: URL) throws {
        let dir = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: dir,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(identity)
        try ServerConfig.writeOwnerOnly(data, to: url)
    }

    public static func load(from url: URL) throws -> ManagedProcessIdentity? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(ManagedProcessIdentity.self, from: data)
    }
}
