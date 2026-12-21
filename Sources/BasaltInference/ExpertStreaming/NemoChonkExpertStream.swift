import BasaltCore
import Foundation

public struct NemoChonkExpertStream: ~Copyable, Sendable {
    public enum Layer: Hashable, Sendable {
        case decoder(Int)
        case mtp

        var path: String {
            switch self {
            case .decoder(let index): "layers.\(index)"
            case .mtp: "mtp_layers.0"
            }
        }
    }

    public struct Expert: Equatable, Sendable {
        public let id: Int
        public let tensors: [LazyTensorSlice]

        var size: Int { tensors.reduce(0) { $0 + $1.data.count } }
    }

    private struct Key: Hashable {
        let layer: Layer
        let id: Int
    }

    private var source: NemoChonkExpertSource?
    private let layout: NemoChonkExpertLayout
    private let cacheBytes: Int
    private var entries: [Key: Expert] = [:]
    private var order: [Key] = []
    public private(set) var residentBytes = 0
    public private(set) var bytesRead = 0

    public var encoding: String { layout.rawValue }

    public init(directory: URL, cacheBytes: Int = 64 << 20) throws(BasaltError) {
        guard cacheBytes >= 0 else {
            throw .invalidRequestStructure(details: "Nano expert cache size must be nonnegative")
        }
        let source = try NemoChonkExpertSource(directory: directory)
        self.init(source: source, cacheBytes: cacheBytes)
    }

    init(source: NemoChonkExpertSource, cacheBytes: Int) {
        self.source = source
        self.layout = source.layout
        self.cacheBytes = cacheBytes
    }

    public mutating func close() {
        clear()
        source = nil
    }

    public mutating func clear() {
        entries.removeAll()
        order.removeAll()
        bytesRead = 0
        residentBytes = 0
    }

    package static func validate(_ layer: Layer, ids: [Int]) throws(BasaltError) {
        guard NemoChonkExpertLayout.groups.contains(layer.path), (1...10).contains(ids.count),
              ids.allSatisfy({ (0..<512).contains($0) }) else {
            throw .invalidRequestStructure(details: "Expected a routed Nano layer and 1...10 IDs in 0..<512")
        }
    }

    public mutating func select(_ layer: Layer, ids: [Int]) async throws(BasaltError) -> [Expert] {
        guard let source else { throw .modelNotLoaded }
        try Self.validate(layer, ids: ids)
        if Task.isCancelled { throw .cancelled }
        let keys = ids.map { Key(layer: layer, id: $0) }
        let missing = Set(keys.compactMap { entries[$0] == nil ? $0.id : nil })
        let loaded = try await source.load(layer, ids: Set(ids), missing: missing)
        if Task.isCancelled { throw .cancelled }
        var result: [Expert] = []
        result.reserveCapacity(keys.count)
        for key in keys {
            guard let expert = entries[key] ?? loaded[key.id] else { throw .modelNotLoaded }
            result.append(expert)
        }
        bytesRead = loaded.values.reduce(0) { $0 + $1.size }
        retain(keys, experts: result)
        return result
    }

    private mutating func retain(_ keys: [Key], experts: [Expert]) {
        let requested = Set(keys)
        order.removeAll { requested.contains($0) }
        var latest: Set<Key> = []
        var recent: [Key] = []
        for index in keys.indices.reversed() where latest.insert(keys[index]).inserted {
            let key = keys[index]
            let expert = experts[index]
            if entries.updateValue(expert, forKey: key) == nil { residentBytes += expert.size }
            recent.append(key)
        }
        order.append(contentsOf: recent.reversed())
        var expired = 0
        while residentBytes > cacheBytes && expired < order.count {
            if let expert = entries.removeValue(forKey: order[expired]) { residentBytes -= expert.size }
            expired += 1
        }
        if expired > 0 { order.removeFirst(expired) }
    }
}
