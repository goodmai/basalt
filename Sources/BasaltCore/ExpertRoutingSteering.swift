import Foundation

public struct ExpertRouteSteering: Sendable, Codable, Equatable {
    public var routePrior: Double
    public var routeMargin: Double?
    public var prefetchSteeredRouting: Bool
    public var tailSkipThreshold: Double?

    public init(
        routePrior: Double = 0,
        routeMargin: Double? = nil,
        prefetchSteeredRouting: Bool = false,
        tailSkipThreshold: Double? = nil
    ) {
        self.routePrior = routePrior
        self.routeMargin = routeMargin
        self.prefetchSteeredRouting = prefetchSteeredRouting
        self.tailSkipThreshold = tailSkipThreshold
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
    }

    enum CodingKeys: String, CodingKey {
        case routePrior = "route_prior"
        case routeMargin = "route_margin"
        case prefetchSteeredRouting = "prefetch_steered_routing"
        case tailSkipThreshold = "tail_skip_threshold"
    }
}
