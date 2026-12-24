import Foundation

public struct WorldVec3: Sendable, Codable, Equatable {
    public let x: Double
    public let y: Double
    public let z: Double

    public init(x: Double, y: Double, z: Double) {
        self.x = x
        self.y = y
        self.z = z
    }

    public var isFinite: Bool { x.isFinite && y.isFinite && z.isFinite }

    public var norm: Double {
        Foundation.sqrt(x * x + y * y + z * z)
    }

    public func dot(_ other: WorldVec3) -> Double {
        x * other.x + y * other.y + z * other.z
    }

    public func cross(_ other: WorldVec3) -> WorldVec3 {
        WorldVec3(
            x: y * other.z - z * other.y,
            y: z * other.x - x * other.z,
            z: x * other.y - y * other.x
        )
    }

    public func adding(_ other: WorldVec3) -> WorldVec3 {
        WorldVec3(x: x + other.x, y: y + other.y, z: z + other.z)
    }

    public func subtracting(_ other: WorldVec3) -> WorldVec3 {
        WorldVec3(x: x - other.x, y: y - other.y, z: z - other.z)
    }

    public func scaled(by factor: Double) -> WorldVec3 {
        WorldVec3(x: x * factor, y: y * factor, z: z * factor)
    }

    public func normalized() throws(BasaltError) -> WorldVec3 {
        guard isFinite else {
            throw .invalidRequestStructure(details: "world vector contains non-finite components")
        }
        let length = norm
        guard length.isFinite, length > 1e-12 else {
            throw .invalidRequestStructure(details: "world vector norm must exceed 1e-12")
        }
        return WorldVec3(x: x / length, y: y / length, z: z / length)
    }
}

public struct CameraRayPose: Sendable, Codable, Equatable {
    public let origin: WorldVec3
    public let direction: WorldVec3

    public init(origin: WorldVec3, direction: WorldVec3) throws(BasaltError) {
        guard origin.isFinite else {
            throw .invalidRequestStructure(details: "camera ray origin must be finite")
        }
        self.origin = origin
        self.direction = try direction.normalized()
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(origin: try c.decode(WorldVec3.self, forKey: .origin), direction: try c.decode(WorldVec3.self, forKey: .direction))
    }

    public var pluckerMoment: WorldVec3 {
        origin.cross(direction)
    }

    public var pluckerCoordinates: [Double] {
        let moment = pluckerMoment
        return [direction.x, direction.y, direction.z, moment.x, moment.y, moment.z]
    }
}

public struct MemoryRoPEConfig: Sendable, Codable, Equatable {
    public let temporalDim: Int
    public let rayDim: Int
    public let spatialDim: Int
    public let ropeTheta: Float
    public let maxSeqLen: Int

    public var headDim: Int { temporalDim + rayDim + spatialDim }
    public var isSpatial2DOnly: Bool { temporalDim == 0 && rayDim == 0 }

    public init(
        temporalDim: Int = 0,
        rayDim: Int = 0,
        spatialDim: Int,
        ropeTheta: Float = 10_000.0,
        maxSeqLen: Int = MemoryRoPECore.hardMaxSeqLen
    ) throws(BasaltError) {
        guard temporalDim >= 0, temporalDim.isMultiple(of: 2),
              rayDim >= 0, rayDim.isMultiple(of: 2),
              spatialDim >= 0, spatialDim.isMultiple(of: 2)
        else {
            throw .invalidRequestStructure(details: "memory_rope dims must be non-negative even integers")
        }
        let (t1, ov1) = temporalDim.addingReportingOverflow(rayDim)
        let (total, ov2) = t1.addingReportingOverflow(spatialDim)
        guard !ov1, !ov2, total >= 4, total <= 4_096 else {
            throw .invalidRequestStructure(details: "memory_rope headDim must be in 4...4096")
        }
        guard ropeTheta.isFinite, ropeTheta > 0.0 else {
            throw .invalidRequestStructure(details: "memory_rope ropeTheta must be finite and > 0")
        }
        guard maxSeqLen > 0, maxSeqLen <= MemoryRoPECore.hardMaxSeqLen else {
            throw .invalidRequestStructure(details: "memory_rope maxSeqLen must be in 1...\(MemoryRoPECore.hardMaxSeqLen)")
        }
        self.temporalDim = temporalDim
        self.rayDim = rayDim
        self.spatialDim = spatialDim
        self.ropeTheta = ropeTheta
        self.maxSeqLen = maxSeqLen
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let tDim = try c.decodeIfPresent(Int.self, forKey: .temporalDim) ?? 0
        let rDim = try c.decodeIfPresent(Int.self, forKey: .rayDim) ?? 0
        let sDim = try c.decode(Int.self, forKey: .spatialDim)
        let theta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000.0
        let maxLen = try c.decodeIfPresent(Int.self, forKey: .maxSeqLen) ?? MemoryRoPECore.hardMaxSeqLen
        try self.init(temporalDim: tDim, rayDim: rDim, spatialDim: sDim, ropeTheta: theta, maxSeqLen: maxLen)
    }
}

public struct MemoryRoPEPosition: Sendable, Codable, Equatable {
    public let temporal: Double
    public let row: Double
    public let col: Double
    public let ray: CameraRayPose?

    public init(temporal: Double = 0.0, row: Double = 0.0, col: Double = 0.0, ray: CameraRayPose? = nil) {
        self.temporal = temporal
        self.row = row
        self.col = col
        self.ray = ray
    }

    public static func grid2D(
        height: Int,
        width: Int,
        temporal: Double = 0.0,
        ray: CameraRayPose? = nil
    ) throws(BasaltError) -> [MemoryRoPEPosition] {
        guard height > 0, width > 0, height <= MemoryRoPECore.hardMaxSeqLen / width else {
            throw .invalidRequestStructure(details: "memory_rope grid2D shape \(height)x\(width) exceeds \(MemoryRoPECore.hardMaxSeqLen)")
        }
        guard temporal.isFinite else {
            throw .invalidRequestStructure(details: "memory_rope temporal coordinate must be finite")
        }
        var positions: [MemoryRoPEPosition] = []
        positions.reserveCapacity(height * width)
        for r in 0 ..< height {
            for c in 0 ..< width {
                positions.append(MemoryRoPEPosition(temporal: temporal, row: Double(r), col: Double(c), ray: ray))
            }
        }
        return positions
    }
}

public struct MemoryRoPESinCos: Sendable, Equatable {
    public let seqLen: Int
    public let headDim: Int
    public let cos: [Float]
    public let sin: [Float]

    public init(seqLen: Int, headDim: Int, cos: [Float], sin: [Float]) throws(BasaltError) {
        guard seqLen >= 0, headDim >= 4, headDim.isMultiple(of: 2) else {
            throw .invalidRequestStructure(details: "memory_rope sinCos shape invalid")
        }
        let (expected, mulOv) = seqLen.multipliedReportingOverflow(by: headDim)
        guard !mulOv, seqLen <= MemoryRoPECore.hardMaxSeqLen, cos.count == expected, sin.count == expected else {
            throw .invalidRequestStructure(details: "memory_rope sinCos buffer size mismatch")
        }
        self.seqLen = seqLen
        self.headDim = headDim
        self.cos = cos
        self.sin = sin
    }
}

public enum MemoryRoPECore: Sendable {
    public static let hardMaxSeqLen: Int = 65_536

    public static func excludeTrailing(seqLen: Int, excludeCount: Int) throws(BasaltError) -> Int {
        guard seqLen >= 0, excludeCount >= 0, excludeCount <= seqLen else {
            throw .invalidRequestStructure(details: "memory_rope excludeCount \(excludeCount) invalid for seqLen \(seqLen)")
        }
        return seqLen - excludeCount
    }

    public static func computeSinCos(
        positions: [MemoryRoPEPosition],
        config: MemoryRoPEConfig
    ) throws(BasaltError) -> MemoryRoPESinCos {
        guard !positions.isEmpty else {
            throw .invalidRequestStructure(details: "memory_rope positions must not be empty")
        }
        guard positions.count <= config.maxSeqLen, positions.count <= hardMaxSeqLen else {
            throw .contextLengthExceeded(maxTokens: min(config.maxSeqLen, hardMaxSeqLen), requested: positions.count)
        }
        let headDim = config.headDim
        let halfDim = headDim / 2
        let sPairs = config.spatialDim / 2
        let hPairs = (sPairs + 1) / 2
        let wPairs = sPairs - hPairs
        let freqs = RoPEFrequencyBands(
            t: inverseFrequencies(pairs: config.temporalDim / 2, axisDim: config.temporalDim, theta: Double(config.ropeTheta)),
            r: inverseFrequencies(pairs: config.rayDim / 2, axisDim: config.rayDim, theta: Double(config.ropeTheta)),
            h: inverseFrequencies(pairs: hPairs, axisDim: max(2, hPairs * 2), theta: Double(config.ropeTheta)),
            w: inverseFrequencies(pairs: wPairs, axisDim: max(2, wPairs * 2), theta: Double(config.ropeTheta))
        )

        var cosOut = Array(repeating: Float(0), count: positions.count * headDim)
        var sinOut = Array(repeating: Float(0), count: positions.count * headDim)
        var angles = Array(repeating: 0.0, count: halfDim)

        for (seqIndex, pos) in positions.enumerated() {
            try fillAngles(
                into: &angles,
                position: pos,
                needsRay: config.rayDim > 0,
                freqs: freqs
            )
            let base = seqIndex * headDim
            for j in 0 ..< halfDim {
                let c = Float(Foundation.cos(angles[j]))
                let s = Float(Foundation.sin(angles[j]))
                guard c.isFinite, s.isFinite else {
                    throw .invalidRequestStructure(details: "memory_rope produced non-finite trig value at index \(seqIndex)")
                }
                cosOut[base + j] = c
                cosOut[base + halfDim + j] = c
                sinOut[base + j] = s
                sinOut[base + halfDim + j] = s
            }
        }
        return try MemoryRoPESinCos(seqLen: positions.count, headDim: headDim, cos: cosOut, sin: sinOut)
    }

    public static func applyCPU(
        tensor: [Float],
        shape: [Int],
        sinCos: MemoryRoPESinCos,
        excludeTrailing count: Int = 0
    ) throws(BasaltError) -> [Float] {
        guard shape.count == 4 else {
            throw .invalidRequestStructure(details: "memory_rope expected 4D tensor [B, H, S, D]")
        }
        let (batch, heads, seqLen, headDim) = (shape[0], shape[1], shape[2], shape[3])
        guard batch > 0, heads > 0, seqLen > 0, headDim == sinCos.headDim else {
            throw .invalidRequestStructure(details: "memory_rope tensor shape \(shape) incompatible with headDim \(sinCos.headDim)")
        }
        let total = try checkedProduct(shape)
        guard tensor.count == total else {
            throw .invalidRequestStructure(details: "memory_rope element count \(tensor.count) != \(total)")
        }
        let activeLen = try excludeTrailing(seqLen: seqLen, excludeCount: count)
        if activeLen == 0 {
            return tensor
        }
        guard sinCos.seqLen == activeLen else {
            throw .invalidRequestStructure(details: "memory_rope sinCos seqLen \(sinCos.seqLen) != activeLen \(activeLen)")
        }
        let half = headDim / 2
        var output = tensor
        for b in 0 ..< batch {
            for h in 0 ..< heads {
                let bhBase = (b * heads + h) * seqLen
                for s in 0 ..< activeLen {
                    let row = (bhBase + s) * headDim
                    let trig = s * headDim
                    for j in 0 ..< half {
                        let x0 = Double(tensor[row + j])
                        let x1 = Double(tensor[row + j + half])
                        guard x0.isFinite, x1.isFinite else {
                            throw .invalidRequestStructure(details: "memory_rope input contains non-finite value")
                        }
                        let c0 = Double(sinCos.cos[trig + j])
                        let s0 = Double(sinCos.sin[trig + j])
                        let c1 = Double(sinCos.cos[trig + j + half])
                        let s1 = Double(sinCos.sin[trig + j + half])
                        output[row + j] = Float(x0 * c0 - x1 * s0)
                        output[row + j + half] = Float(x1 * c1 + x0 * s1)
                    }
                }
            }
        }
        return output
    }
}

private struct RoPEFrequencyBands {
    let t: [Double]
    let r: [Double]
    let h: [Double]
    let w: [Double]
}

private extension MemoryRoPECore {
    static func inverseFrequencies(pairs: Int, axisDim: Int, theta: Double) -> [Double] {
        guard pairs > 0 else { return [] }
        let denom = Double(max(2, axisDim))
        var result: [Double] = []
        result.reserveCapacity(pairs)
        for i in 0 ..< pairs {
            result.append(1.0 / Foundation.pow(theta, Double(2 * i) / denom))
        }
        return result
    }

    static func fillAngles(
        into angles: inout [Double],
        position: MemoryRoPEPosition,
        needsRay: Bool,
        freqs: RoPEFrequencyBands
    ) throws(BasaltError) {
        guard position.temporal.isFinite, position.row.isFinite, position.col.isFinite else {
            throw .invalidRequestStructure(details: "memory_rope position contains non-finite coordinate")
        }
        var cursor = 0
        for f in freqs.t {
            angles[cursor] = position.temporal * f
            cursor += 1
        }
        if needsRay {
            guard let ray = position.ray else {
                throw .invalidRequestStructure(details: "memory_rope rayDim > 0 requires CameraRayPose")
            }
            let plucker = ray.pluckerCoordinates
            for (idx, f) in freqs.r.enumerated() {
                let value = plucker[idx % 6] * f
                guard value.isFinite else {
                    throw .invalidRequestStructure(details: "memory_rope non-finite Plucker angle")
                }
                angles[cursor] = value
                cursor += 1
            }
        }
        for f in freqs.h {
            angles[cursor] = position.row * f
            cursor += 1
        }
        for f in freqs.w {
            angles[cursor] = position.col * f
            cursor += 1
        }
    }

    static func checkedProduct(_ shape: [Int]) throws(BasaltError) -> Int {
        var total = 1
        for dim in shape {
            guard dim > 0 else {
                throw .invalidRequestStructure(details: "memory_rope shape dimension must be > 0")
            }
            let (next, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw .invalidRequestStructure(details: "memory_rope shape element count overflows Int")
            }
            total = next
        }
        return total
    }
}

public struct W4MemConfig: Sendable, Codable, Equatable {
    public static let hardMaxCapacity: Int = 16_384

    public let capacity: Int
    public let minReliability: Double
    public let relevanceWeight: Double
    public let reliabilityWeight: Double
    public let temporalWeight: Double
    public let temporalHalfLife: Double

    public init(
        capacity: Int = 1024,
        minReliability: Double = 0.25,
        relevanceWeight: Double = 0.5,
        reliabilityWeight: Double = 0.3,
        temporalWeight: Double = 0.2,
        temporalHalfLife: Double = 60.0
    ) throws(BasaltError) {
        guard capacity > 0, capacity <= Self.hardMaxCapacity else {
            throw .invalidRequestStructure(details: "w4mem capacity must be in 1...\(Self.hardMaxCapacity)")
        }
        guard minReliability.isFinite, minReliability >= 0.0, minReliability <= 1.0 else {
            throw .invalidRequestStructure(details: "w4mem minReliability must be finite in [0, 1]")
        }
        guard relevanceWeight.isFinite, relevanceWeight >= 0.0,
              reliabilityWeight.isFinite, reliabilityWeight >= 0.0,
              temporalWeight.isFinite, temporalWeight >= 0.0,
              (relevanceWeight + reliabilityWeight + temporalWeight) > 0.0
        else {
            throw .invalidRequestStructure(details: "w4mem RRT weights must be finite, non-negative, with positive sum")
        }
        guard temporalHalfLife.isFinite, temporalHalfLife > 0.0 else {
            throw .invalidRequestStructure(details: "w4mem temporalHalfLife must be finite and > 0")
        }
        self.capacity = capacity
        self.minReliability = minReliability
        self.relevanceWeight = relevanceWeight
        self.reliabilityWeight = reliabilityWeight
        self.temporalWeight = temporalWeight
        self.temporalHalfLife = temporalHalfLife
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            capacity: try c.decodeIfPresent(Int.self, forKey: .capacity) ?? 1024,
            minReliability: try c.decodeIfPresent(Double.self, forKey: .minReliability) ?? 0.25,
            relevanceWeight: try c.decodeIfPresent(Double.self, forKey: .relevanceWeight) ?? 0.5,
            reliabilityWeight: try c.decodeIfPresent(Double.self, forKey: .reliabilityWeight) ?? 0.3,
            temporalWeight: try c.decodeIfPresent(Double.self, forKey: .temporalWeight) ?? 0.2,
            temporalHalfLife: try c.decodeIfPresent(Double.self, forKey: .temporalHalfLife) ?? 60.0
        )
    }
}

public struct W4MemObservation: Sendable, Codable, Equatable {
    public let id: String
    public let timestamp: Double
    public let reliability: Double
    public let embedding: [Double]
    public let position: WorldVec3
    public let summary: String

    public init(
        id: String,
        timestamp: Double,
        reliability: Double,
        embedding: [Double],
        position: WorldVec3,
        summary: String = ""
    ) throws(BasaltError) {
        guard FrontierVectorMath.isValidIdentifier(id) else {
            throw .invalidRequestStructure(details: "w4mem observation id must be non-blank without control chars")
        }
        guard timestamp.isFinite, timestamp >= 0.0 else {
            throw .invalidRequestStructure(details: "w4mem observation timestamp must be finite and >= 0")
        }
        guard reliability.isFinite, reliability >= 0.0, reliability <= 1.0 else {
            throw .invalidRequestStructure(details: "w4mem observation reliability must be finite in [0, 1]")
        }
        guard !embedding.isEmpty, embedding.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "w4mem observation embedding must be non-empty and finite")
        }
        guard position.isFinite else {
            throw .invalidRequestStructure(details: "w4mem observation position must be finite")
        }
        self.id = id
        self.timestamp = timestamp
        self.reliability = reliability
        self.embedding = embedding
        self.position = position
        self.summary = summary
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let id = try c.decode(String.self, forKey: .id)
        let ts = try c.decode(Double.self, forKey: .timestamp)
        let rel = try c.decode(Double.self, forKey: .reliability)
        let emb = try c.decode([Double].self, forKey: .embedding)
        let pos = try c.decode(WorldVec3.self, forKey: .position)
        let summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        try self.init(id: id, timestamp: ts, reliability: rel, embedding: emb, position: pos, summary: summary)
    }
}

public struct W4MemRetrievalHit: Sendable, Codable, Equatable {
    public let observationID: String
    public let relevance: Double
    public let reliability: Double
    public let temporalScore: Double
    public let rrtScore: Double
}

public struct W4MemBank: Sendable, Equatable {
    public let config: W4MemConfig
    public private(set) var observations: [W4MemObservation]
    public private(set) var evictedCount: Int
    private var seenIDs: Set<String>

    public var count: Int { observations.count }

    public init(config: W4MemConfig) {
        self.config = config
        self.observations = []
        self.evictedCount = 0
        self.seenIDs = []
    }

    public mutating func insert(_ observation: W4MemObservation) throws(BasaltError) {
        guard FrontierVectorMath.isValidIdentifier(observation.id) else {
            throw .invalidRequestStructure(details: "w4mem observation id invalid")
        }
        guard !seenIDs.contains(observation.id) else {
            throw .invalidRequestStructure(details: "w4mem duplicate observation id '\(observation.id)'")
        }
        guard observation.reliability.isFinite, observation.reliability >= config.minReliability else {
            throw .invalidRequestStructure(details: "w4mem reliability \(observation.reliability) below minimum \(config.minReliability)")
        }
        guard !observation.embedding.isEmpty, observation.embedding.allSatisfy(\.isFinite),
              observation.timestamp.isFinite, observation.timestamp >= 0.0, observation.position.isFinite
        else {
            throw .invalidRequestStructure(details: "w4mem observation fields invalid or non-finite")
        }
        if let first = observations.first, first.embedding.count != observation.embedding.count {
            throw .invalidRequestStructure(details: "w4mem embedding dim \(observation.embedding.count) != \(first.embedding.count)")
        }
        if observations.count >= config.capacity {
            let dropIdx = lowestPriorityIndex()
            let dropped = observations.remove(at: dropIdx)
            seenIDs.remove(dropped.id)
            evictedCount += 1
        }
        observations.append(observation)
        seenIDs.insert(observation.id)
    }

    public func retrieve(
        queryEmbedding: [Double],
        currentTime: Double,
        topK: Int
    ) throws(BasaltError) -> [W4MemRetrievalHit] {
        guard currentTime.isFinite, currentTime >= 0.0, topK > 0 else {
            throw .invalidRequestStructure(details: "w4mem retrieve requires finite currentTime >= 0 and topK > 0")
        }
        guard !queryEmbedding.isEmpty, queryEmbedding.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "w4mem queryEmbedding must be non-empty and finite")
        }
        let totalWeight = config.relevanceWeight + config.reliabilityWeight + config.temporalWeight
        var hits: [W4MemRetrievalHit] = []
        hits.reserveCapacity(observations.count)
        for obs in observations {
            guard obs.embedding.count == queryEmbedding.count,
                  let cosine = FrontierVectorMath.safeCosine(queryEmbedding, obs.embedding)
            else {
                throw .invalidRequestStructure(details: "w4mem embedding mismatch or non-finite vector for '\(obs.id)'")
            }
            let relevance = cosine.nonZeroPair ? (cosine.similarity + 1.0) * 0.5 : 0.0
            let age = max(0.0, currentTime - obs.timestamp)
            let temporal = Foundation.pow(2.0, -age / config.temporalHalfLife)
            let rrt = (config.relevanceWeight * relevance + config.reliabilityWeight * obs.reliability + config.temporalWeight * temporal) / totalWeight
            guard rrt.isFinite else {
                throw .invalidRequestStructure(details: "w4mem non-finite RRT score for '\(obs.id)'")
            }
            hits.append(W4MemRetrievalHit(observationID: obs.id, relevance: relevance, reliability: obs.reliability, temporalScore: temporal, rrtScore: rrt))
        }
        hits.sort { $0.rrtScore != $1.rrtScore ? $0.rrtScore > $1.rrtScore : $0.observationID < $1.observationID }
        return Array(hits.prefix(topK))
    }

    private func lowestPriorityIndex() -> Int {
        var worst = 0
        for idx in 1 ..< observations.count {
            let lhs = observations[idx]
            let rhs = observations[worst]
            if lhs.reliability != rhs.reliability {
                if lhs.reliability < rhs.reliability { worst = idx }
            } else if lhs.timestamp != rhs.timestamp {
                if lhs.timestamp < rhs.timestamp { worst = idx }
            } else if lhs.id < rhs.id {
                worst = idx
            }
        }
        return worst
    }
}
