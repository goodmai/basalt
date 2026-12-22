import BasaltCore
import Foundation

package enum AuditInventoryFailure: Error, Sendable, Equatable {
    case access, incompatible, unavailable
}

package typealias AuditInventoryReply = Result<AuditCapabilityInventory, AuditInventoryFailure>

extension EngineSupervisor {
    package func auditInventory(for scope: LocalStudioScope) async -> AuditInventoryReply {
        guard localStudio?.scope == scope, let endpoint, !Task.isCancelled else { return .failure(.access) }
        let reply = await AuditInventoryClient.fetch(endpoint)
        guard localStudio?.scope == scope, self.endpoint == endpoint, !Task.isCancelled else { return .failure(.access) }
        return reply
    }
}

enum AuditInventoryClient {
    static let limit = 128 * 1024

    static func request(_ endpoint: EngineEndpoint) throws(AuditInventoryFailure) -> URLRequest {
        guard endpoint.localAdminToken != nil else { throw .access }
        var request = endpoint.request("admin/api/audit/methods")
        request.timeoutInterval = 15
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        return request
    }

    static func check(_ response: URLResponse, for request: URLRequest) throws(AuditInventoryFailure) {
        guard let http = response as? HTTPURLResponse, http.url == request.url else { throw .incompatible }
        switch http.statusCode {
        case 401, 403: throw .access
        case 404, 409: throw .incompatible
        case 200: break
        default: throw .unavailable
        }
        guard http.mimeType == "application/json", http.expectedContentLength <= Int64(limit),
              http.value(forHTTPHeaderField: "Cache-Control") == "no-store" else { throw .incompatible }
    }

    static func decode(_ data: Data) -> AuditInventoryReply {
        guard data.count <= limit,
              let value = OrderedJSON.decodeExact(AuditCapabilityInventory.self, from: data),
              value == .current else { return .failure(.incompatible) }
        return .success(value)
    }

    fileprivate static func fetch(_ endpoint: EngineEndpoint) async -> AuditInventoryReply {
        do {
            let request = try Self.request(endpoint)
            let (bytes, response) = try await URLSession.engine.bytes(for: request, delegate: NoRedirects())
            let task = bytes.task
            defer { task.cancel() }
            try check(response, for: request)
            return try await withTaskCancellationHandler {
                var body = Data()
                for try await byte in bytes {
                    guard body.count < limit else { return .failure(.incompatible) }
                    body.append(byte)
                }
                try Task.checkCancellation()
                return decode(body)
            } onCancel: { task.cancel() }
        } catch let failure as AuditInventoryFailure {
            return .failure(failure)
        } catch {
            return .failure(.unavailable)
        }
    }
}

package struct AuditInventoryDisplay: Sendable {
    package struct Request: Equatable, Sendable {
        package let session: LocalStudioScope
        let model: String
        let loaded: LibraryModel?
        let refresh: UInt64

        package init(session: LocalStudioScope, model: String, loaded: LibraryModel?, refresh: UInt64) {
            (self.session, self.model, self.loaded, self.refresh) = (session, model, loaded, refresh)
        }
    }

    private var generation: UInt64 = 0
    private var owner: Request?
    private var reply: AuditInventoryReply?

    package init() {}

    @discardableResult
    package mutating func begin(_ request: Request?) -> UInt64 {
        generation &+= 1
        owner = request
        reply = nil
        return generation
    }

    package mutating func finish(_ result: AuditInventoryReply, generation: UInt64, current: Request?) {
        guard self.generation == generation else { return }
        self.generation &+= 1
        guard owner != nil, owner == current else {
            owner = nil
            reply = nil
            return
        }
        reply = result
    }

    package func visible(for request: Request) -> AuditInventoryReply? {
        owner == request ? reply : nil
    }
}
