import Foundation

public struct BoundedStopLookbehindFilter: Sendable {
    public enum StopSource: Sendable, Equatable {
        case user
        case template
    }

    public struct StopHit: Sendable, Equatable {
        public let stop: String
        public let source: StopSource

        public init(stop: String, source: StopSource) {
            self.stop = stop
            self.source = source
        }
    }

    private struct Entry: Sendable {
        let stop: String
        let source: StopSource
        let bytes: [UInt8]
    }

    private let entries: [Entry]
    public let maxStopByteLength: Int
    private var pendingBytes: [UInt8] = []
    public private(set) var isStopped = false
    public private(set) var lastHit: StopHit?

    public var bufferedByteCount: Int { pendingBytes.count }

    public init?(userStops: [String] = [], templateStops: [String] = []) {
        var seen: Set<String> = []
        var built: [Entry] = []
        for stop in userStops where !stop.isEmpty {
            if seen.insert(stop).inserted {
                built.append(Entry(stop: stop, source: .user, bytes: Array(stop.utf8)))
            }
        }
        for stop in templateStops where !stop.isEmpty {
            if seen.insert(stop).inserted {
                built.append(Entry(stop: stop, source: .template, bytes: Array(stop.utf8)))
            }
        }
        guard !built.isEmpty else { return nil }
        self.entries = built
        self.maxStopByteLength = built.map(\.bytes.count).max() ?? 0
    }

    public mutating func feed(_ chunk: String) -> (text: String, hit: StopHit?) {
        guard !isStopped, !chunk.isEmpty else { return ("", nil) }
        pendingBytes.append(contentsOf: chunk.utf8)
        if let match = earliestMatch(in: pendingBytes) {
            let emitted = match.start == 0 ? "" : String(decoding: pendingBytes[..<match.start], as: UTF8.self)
            pendingBytes.removeAll(keepingCapacity: false)
            isStopped = true
            let hit = StopHit(stop: match.entry.stop, source: match.entry.source)
            lastHit = hit
            return (emitted, hit)
        }
        let holdback = holdbackBytes(in: pendingBytes)
        var emitCount = pendingBytes.count - holdback
        while emitCount > 0 && emitCount < pendingBytes.count && (pendingBytes[emitCount] & 0xC0) == 0x80 {
            emitCount -= 1
        }
        let emitted = emitCount == 0 ? "" : String(decoding: pendingBytes[..<emitCount], as: UTF8.self)
        if emitCount > 0 {
            pendingBytes.removeFirst(emitCount)
        }
        return (emitted, nil)
    }

    public mutating func finish() -> String {
        guard !isStopped, !pendingBytes.isEmpty else {
            pendingBytes.removeAll(keepingCapacity: false)
            return ""
        }
        let tail = String(decoding: pendingBytes, as: UTF8.self)
        pendingBytes.removeAll(keepingCapacity: false)
        return tail
    }
}

extension BoundedStopLookbehindFilter {
    private func earliestMatch(in bytes: [UInt8]) -> (start: Int, entry: Entry)? {
        var best: (start: Int, entry: Entry)?
        for entry in entries {
            let pattern = entry.bytes
            guard bytes.count >= pattern.count else { continue }
            let searchLimit = bytes.count - pattern.count
            for start in 0 ... searchLimit {
                if let currentBest = best, start > currentBest.start { break }
                if matches(bytes, at: start, pattern: pattern) {
                    if let currentBest = best {
                        if start < currentBest.start
                            || (start == currentBest.start && entry.source == .user && currentBest.entry.source == .template)
                        {
                            best = (start, entry)
                        }
                    } else {
                        best = (start, entry)
                    }
                    break
                }
            }
        }
        return best
    }

    private func matches(_ bytes: [UInt8], at start: Int, pattern: [UInt8]) -> Bool {
        for offset in 0 ..< pattern.count {
            if bytes[start + offset] != pattern[offset] { return false }
        }
        return true
    }

    private func holdbackBytes(in bytes: [UInt8]) -> Int {
        var best = 0
        for entry in entries {
            let pattern = entry.bytes
            let maxPrefix = min(bytes.count, pattern.count - 1)
            guard maxPrefix > best else { continue }
            for length in stride(from: maxPrefix, through: best + 1, by: -1) {
                let start = bytes.count - length
                if matches(bytes, at: start, patternPrefix: pattern, length: length) {
                    best = length
                    break
                }
            }
        }
        return best
    }

    private func matches(_ bytes: [UInt8], at start: Int, patternPrefix: [UInt8], length: Int) -> Bool {
        for offset in 0 ..< length {
            if bytes[start + offset] != patternPrefix[offset] { return false }
        }
        return true
    }
}
