import Foundation

public struct ExpertRouteSteering: Sendable, Codable, Equatable {
    public var routePrior: Double
    public var routeMargin: Double?
    public var prefetchSteeredRouting: Bool
    public var tailSkipThreshold: Double?
    public var prefetchDepth: Int

    public init(
        routePrior: Double = 0,
        routeMargin: Double? = nil,
        prefetchSteeredRouting: Bool = false,
        tailSkipThreshold: Double? = nil,
        prefetchDepth: Int = 1
    ) {
        self.routePrior = routePrior
        self.routeMargin = routeMargin
        self.prefetchSteeredRouting = prefetchSteeredRouting
        self.tailSkipThreshold = tailSkipThreshold
        self.prefetchDepth = prefetchDepth
    }

    public var isActive: Bool {
        routePrior > 0 || prefetchSteeredRouting || (tailSkipThreshold ?? 0) > 0
    }

    public var effectiveBonus: Float {
        guard routePrior > 0 else { return 0 }
        let clamped = routeMargin.map { min(routePrior, $0) } ?? routePrior
        return Float(max(0, clamped))
    }

    public func validate() throws(BasaltError) {
        guard routePrior.isFinite, routePrior >= 0, routePrior <= 100 else {
            throw .invalidRequestStructure(
                details: "expert route_prior must be in [0, 100], got \(routePrior)"
            )
        }
        if let routeMargin {
            guard routeMargin.isFinite, routeMargin >= 0, routeMargin <= 100 else {
                throw .invalidRequestStructure(
                    details: "expert route_margin must be in [0, 100], got \(routeMargin)"
                )
            }
            guard routePrior > 0 else {
                throw .invalidRequestStructure(
                    details: "expert route_margin requires route_prior > 0"
                )
            }
        }
        if let tailSkipThreshold {
            guard tailSkipThreshold.isFinite, tailSkipThreshold > 0, tailSkipThreshold < 0.5 else {
                throw .invalidRequestStructure(
                    details: "expert tail_skip must be in (0, 0.5), got \(tailSkipThreshold)"
                )
            }
        }
        guard (1 ... 4).contains(prefetchDepth) else {
            throw .invalidRequestStructure(
                details: "expert prefetch_depth must be in 1...4, got \(prefetchDepth)"
            )
        }
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        routePrior = try c.decodeIfPresent(Double.self, forKey: .routePrior) ?? 0
        routeMargin = try c.decodeIfPresent(Double.self, forKey: .routeMargin)
        prefetchSteeredRouting = try c.decodeIfPresent(Bool.self, forKey: .prefetchSteeredRouting) ?? false
        tailSkipThreshold = try c.decodeIfPresent(Double.self, forKey: .tailSkipThreshold)
        prefetchDepth = try c.decodeIfPresent(Int.self, forKey: .prefetchDepth) ?? 1
    }

    enum CodingKeys: String, CodingKey {
        case routePrior = "route_prior"
        case routeMargin = "route_margin"
        case prefetchSteeredRouting = "prefetch_steered_routing"
        case tailSkipThreshold = "tail_skip_threshold"
        case prefetchDepth = "prefetch_depth"
    }
}
