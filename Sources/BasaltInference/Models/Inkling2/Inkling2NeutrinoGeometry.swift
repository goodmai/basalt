public struct Inkling2NeutrinoGeometry: Sendable, Codable, Equatable {
    public let numLayers: Int, hiddenSize: Int, loopCoreStart: Int, loopCoreEnd: Int, loopPasses: Int, numExperts: Int

    public init(numLayers: Int, hiddenSize: Int, loopCoreStart: Int, loopCoreEnd: Int, loopPasses: Int, numExperts: Int) {
        (self.numLayers, self.hiddenSize, self.loopCoreStart) = (numLayers, hiddenSize, loopCoreStart)
        (self.loopCoreEnd, self.loopPasses, self.numExperts) = (loopCoreEnd, loopPasses, numExperts)
    }

    init(configuration: Inkling2Configuration) {
        self.init(
            numLayers: configuration.layers, hiddenSize: configuration.hiddenSize,
            loopCoreStart: configuration.loop?.coreStart ?? 0, loopCoreEnd: configuration.loop?.coreEnd ?? 0,
            loopPasses: configuration.loop?.numPasses ?? 1, numExperts: configuration.experts
        )
    }

    public init(model: Inkling2Model) { self.init(configuration: model.config) }

    public static let neutrino2 = Inkling2NeutrinoGeometry(
        numLayers: 24, hiddenSize: 2304, loopCoreStart: 6, loopCoreEnd: 18, loopPasses: 3, numExperts: 128
    )

    private static let maximumTapCount = 1 << 16

    public var totalVisits: Int {
        guard numLayers > 0, numLayers <= Int32.max,
              loopCoreStart >= 0, loopCoreStart < loopCoreEnd, loopCoreEnd <= numLayers,
              (1 ... Self.maximumTapCount).contains(loopPasses) else { return 0 }
        let visits = numLayers + (loopPasses - 1) * (loopCoreEnd - loopCoreStart)
        return visits <= Int32.max ? visits : 0
    }

    public var coreRange: Range<Int> {
        totalVisits > 0 ? loopCoreStart ..< loopCoreEnd : 0 ..< 0
    }

    public var coreExitLayer: Int { totalVisits > 0 ? loopCoreEnd - 1 : -1 }

    public var coreExitTapVisits: [Int] {
        guard totalVisits > 0 else { return [] }
        let length = loopCoreEnd - loopCoreStart
        return (1 ... loopPasses).map { loopCoreStart + $0 * length - 1 }
    }

    public var fourTapVisitIds: [Int] {
        let visits = totalVisits
        return visits > 0 ? coreExitTapVisits + [visits] : []
    }

    public func validated() throws(Inkling2NeutrinoRuntimeError) -> Inkling2NeutrinoGeometry {
        guard hiddenSize > 0, hiddenSize <= Int32.max, numExperts >= 0, numExperts <= Int32.max else {
            throw .invalidGeometry("hidden=\(hiddenSize), experts=\(numExperts)")
        }
        guard totalVisits > 0 else {
            throw .invalidGeometry("loop core \(loopCoreStart)..<\(loopCoreEnd) x \(loopPasses) invalid for \(numLayers) layers")
        }
        return self
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            numLayers: c.decode(Int.self, forKey: .numLayers),
            hiddenSize: c.decode(Int.self, forKey: .hiddenSize),
            loopCoreStart: c.decode(Int.self, forKey: .loopCoreStart),
            loopCoreEnd: c.decode(Int.self, forKey: .loopCoreEnd),
            loopPasses: c.decode(Int.self, forKey: .loopPasses),
            numExperts: c.decode(Int.self, forKey: .numExperts)
        )
        do {
            _ = try validated()
        } catch {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: error.description))
        }
    }
}
