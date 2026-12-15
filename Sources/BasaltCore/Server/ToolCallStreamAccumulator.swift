import Foundation

public struct ToolCallStreamDelta: Sendable, Equatable {
    public let index: Int
    public let id: String?
    public let name: String?
    public let argumentsDelta: String
    public let isInitial: Bool

    public init(
        index: Int,
        id: String?,
        name: String?,
        argumentsDelta: String,
        isInitial: Bool
    ) {
        self.index = index
        self.id = id
        self.name = name
        self.argumentsDelta = argumentsDelta
        self.isInitial = isInitial
    }
}

public struct ToolCallStreamAccumulator: Sendable {
    private struct Entry: Sendable {
        let index: Int
        let id: String
        var name: String
        var accumulatedArguments: String
        var isClosed: Bool
    }

    private var entries: [Entry] = []
    private var indexByID: [String: Int] = [:]

    public var count: Int { entries.count }

    public init() {}

    public mutating func appendDelta(
        id: String,
        name: String? = nil,
        argumentsDelta: String,
        isClosed: Bool = false
    ) -> ToolCallStreamDelta? {
        if let idx = indexByID[id] {
            if let name, !name.isEmpty, entries[idx].name.isEmpty {
                entries[idx].name = name
            }
            if isClosed { entries[idx].isClosed = true }
            guard !argumentsDelta.isEmpty else { return nil }
            entries[idx].accumulatedArguments += argumentsDelta
            return ToolCallStreamDelta(
                index: entries[idx].index,
                id: nil,
                name: nil,
                argumentsDelta: argumentsDelta,
                isInitial: false
            )
        }
        let idx = entries.count
        let resolvedName = name ?? ""
        entries.append(Entry(
            index: idx,
            id: id,
            name: resolvedName,
            accumulatedArguments: argumentsDelta,
            isClosed: isClosed
        ))
        indexByID[id] = idx
        return ToolCallStreamDelta(
            index: idx,
            id: id,
            name: resolvedName,
            argumentsDelta: argumentsDelta,
            isInitial: true
        )
    }

    public mutating func updateCumulative(
        id: String,
        name: String? = nil,
        cumulativeArguments: String,
        isClosed: Bool = false
    ) -> ToolCallStreamDelta? {
        guard let idx = indexByID[id] else {
            return appendDelta(id: id, name: name, argumentsDelta: cumulativeArguments, isClosed: isClosed)
        }
        let previous = entries[idx].accumulatedArguments
        guard cumulativeArguments.hasPrefix(previous) else {
            if isClosed { entries[idx].isClosed = true }
            return nil
        }
        let suffix = String(cumulativeArguments.dropFirst(previous.count))
        return appendDelta(id: id, name: name, argumentsDelta: suffix, isClosed: isClosed)
    }

    public mutating func markClosed(id: String) {
        guard let idx = indexByID[id] else { return }
        entries[idx].isClosed = true
    }

    public mutating func emitCompleted(
        _ call: ToolCallOutput,
        maxDeltaUTF8Bytes: Int = 256
    ) -> [ToolCallStreamDelta] {
        let limit = max(1, maxDeltaUTF8Bytes)
        let slices = Self.sliceUTF8(call.arguments, maxBytes: limit)
        if slices.isEmpty {
            return appendDelta(id: call.id, name: call.name, argumentsDelta: "", isClosed: true).map { [$0] } ?? []
        }
        var out: [ToolCallStreamDelta] = []
        for (offset, slice) in slices.enumerated() {
            let closed = offset == slices.count - 1
            if let delta = appendDelta(id: call.id, name: offset == 0 ? call.name : nil, argumentsDelta: slice, isClosed: closed) {
                out.append(delta)
            }
        }
        return out
    }

    public func completedCalls(truncated: Bool) -> [ToolCallOutput] {
        entries.compactMap { entry in
            if truncated && !entry.isClosed { return nil }
            guard !entry.name.isEmpty else { return nil }
            if !entry.isClosed {
                guard let data = entry.accumulatedArguments.data(using: .utf8),
                      (try? JSONSerialization.jsonObject(with: data)) != nil else {
                    return nil
                }
            }
            return ToolCallOutput(id: entry.id, name: entry.name, arguments: entry.accumulatedArguments)
        }
    }

    public static func sliceUTF8(_ text: String, maxBytes: Int) -> [String] {
        guard !text.isEmpty else { return [] }
        let limit = max(1, maxBytes)
        guard text.utf8.count > limit else { return [text] }
        let scalars = text.unicodeScalars
        var slices: [String] = []
        var sliceStart = scalars.startIndex
        var cursor = sliceStart
        var bytesInSlice = 0
        while cursor < scalars.endIndex {
            let scalarBytes = scalars[cursor].utf8.count
            if bytesInSlice > 0 && bytesInSlice + scalarBytes > limit {
                slices.append(String(scalars[sliceStart ..< cursor]))
                sliceStart = cursor
                bytesInSlice = 0
            }
            bytesInSlice += scalarBytes
            cursor = scalars.index(after: cursor)
        }
        if sliceStart < scalars.endIndex {
            slices.append(String(scalars[sliceStart ..< scalars.endIndex]))
        }
        return slices
    }
}
