import Foundation

package enum SimpleSelectionProblem: Error, Sendable, Equatable {
    case http(Int)
    case offline
    case attachments

    package static let access = Self.http(401)
    package static let changed = Self.http(409)
    package static let unavailable = Self.http(422)
    package static let invalid = Self.http(400)

    package init(_ error: any Error) {
        self = error as? Self ?? .offline
    }

    package var messageKey: String {
        switch self {
        case .offline: "simple.offline"
        case .attachments: "simple.textOnly"
        case .http(let status): Self.key(for: status)
        }
    }

    private static func key(for status: Int) -> String {
        switch status {
        case 300...399: "simple.redirect"
        case 400: "simple.invalid"
        case 401, 403: "simple.access"
        case 404, 422: "simple.unavailable"
        case 409: "simple.changed"
        case 413: "simple.size"
        case 415: "simple.format"
        case 429: "simple.rateLimit"
        case 503: "simple.busy"
        default: "simple.serverError"
        }
    }

    var engineError: EngineError {
        let message = NSLocalizedString(messageKey, comment: "")
        switch self {
        case .http(let status): return .refused(status: status, message: message)
        case .attachments: return .refused(status: 422, message: message)
        case .offline: return .transport(message)
        }
    }
}
