import Foundation
import Hummingbird
import HTTPTypes
import Synchronization

final class RESTListenerPort: Sendable {
    private let value: Atomic<Int>

    init(_ configured: Int) { value = Atomic(configured) }

    func assign(_ port: Int) {
        guard (1...65535).contains(port) else { return }
        _ = value.compareExchange(expected: 0, desired: port, ordering: .relaxed)
    }

    func matches(_ port: Int) -> Bool {
        port > 0 && value.load(ordering: .relaxed) == port
    }
}

public struct RequestGuardMiddleware: RouterMiddleware {
    public typealias Context = BasicRequestContext

    static let loopbackHosts: Set<String> = ["localhost", "127.0.0.1", "[::1]"]
    static let wildcardBinds: Set<String> = ["0.0.0.0", "::", "[::]"]
    private static let hostField = HTTPField.Name("Host")!
    private static let secFetchSiteField = HTTPField.Name("Sec-Fetch-Site")!

    private static let privilegedLocalPrefixes: [String] = [
        "/admin", "/mcp", "/v1/mcp", "/api/v1/mcp",
        "/v1/audio/duplex", "/api/v1/audio/duplex", "/v1/audio/live",
        "/v1/xray", "/api/v1/xray",
        "/v1/graphql", "/api/v1/graphql",
        "/v1/models/load", "/v1/models/download", "/v1/models/publish",
        "/v1/models/convert", "/api/v1/models/convert",
        "/v1/models/compose", "/api/v1/models/compose",
        "/v1/models/sleep", "/v1/models/wake",
        "/v1/memory/cap", "/v1/vram", "/v1/memory/elastic",
        "/v1/cale/cartridges", "/api/v1/cale/cartridges", "/v1/cartridges", "/api/v1/cartridges",
        "/v1/compose", "/api/v1/compose", "/v1/containers", "/api/v1/containers",
        "/v1/solver/chess", "/v1/world/simready/inspect",
        "/api/v1/datasets", "/api/v1/publish/postiz", "/api/v1/adapters/vikado", "/api/v1/adapters/cutstorm",
    ]

    static func isPrivilegedLocalPath(_ path: String) -> Bool {
        let normalized = APIKeyAuthenticator<BasicRequestContext>.normalizedPath(path)
        return privilegedLocalPrefixes.contains { prefix in
            normalized == prefix || normalized.hasPrefix("\(prefix)/")
        }
    }

    let allowedHosts: Set<String>?
    let allowedOrigins: Set<String>
    let listener: RESTListenerPort

    public init(bindHost: String, bindPort: Int, allowedOrigins: [String] = []) {
        self.init(bindHost: bindHost, listener: RESTListenerPort(bindPort), allowedOrigins: allowedOrigins)
    }

    init(bindHost: String, listener: RESTListenerPort, allowedOrigins: [String]) {
        self.allowedHosts = Self.hostAllowlist(bindHost: bindHost)
        self.listener = listener
        self.allowedOrigins = Set(allowedOrigins.compactMap { Self.parseOrigin($0)?.origin })
    }

    static func hostAllowlist(bindHost: String) -> Set<String>? {
        let host = bindHost.trimmingCharacters(in: .whitespaces).lowercased()
        if wildcardBinds.contains(host) { return nil }
        return loopbackHosts.union([bracketed(host)])
    }

    private static func bracketed(_ host: String) -> String {
        host.contains(":") && !host.hasPrefix("[") ? "[\(host)]" : host
    }

    static func hostName(ofAuthority authority: String) -> String {
        let lower = authority.lowercased()
        if lower.hasPrefix("["), let end = lower.firstIndex(of: "]") {
            return String(lower[...end])
        }
        return String(lower.prefix { $0 != ":" })
    }

    package static func parseOrigin(_ raw: String) -> (origin: String, host: String, port: Int)? {
        guard !raw.contains("*"), let components = URLComponents(string: raw.trimmingCharacters(in: .whitespaces)),
              let scheme = components.scheme?.lowercased(), scheme == "http" || scheme == "https",
              let rawHost = components.host, !rawHost.isEmpty,
              components.path.isEmpty, components.query == nil, components.fragment == nil,
              components.user == nil, components.password == nil
        else { return nil }
        let host = bracketed(rawHost.lowercased())
        let port = components.port ?? (scheme == "https" ? 443 : 80)
        return ("\(scheme)://\(host):\(port)", host, port)
    }

    func allowsHost(_ request: Request) -> Bool {
        guard let allowedHosts else { return true }
        let authorities = [request.head.authority].compactMap { $0 } + request.headers[values: Self.hostField]
        return authorities.allSatisfy { allowedHosts.contains(Self.hostName(ofAuthority: $0)) }
    }

    func allowsOrigin(_ request: Request) -> Bool {
        let values = request.headers[values: .origin]
        let isPrivileged = Self.isPrivilegedLocalPath(request.uri.path)
        if isPrivileged,
           request.headers[values: Self.secFetchSiteField].contains(where: {
               $0.trimmingCharacters(in: .whitespaces).lowercased() == "cross-site"
           }) {
            return false
        }
        guard !values.isEmpty else { return true }
        guard values.count == 1, let parsed = Self.parseOrigin(values[0]) else { return false }
        if isPrivileged && allowedOrigins.contains(parsed.origin) { return true }
        return (Self.loopbackHosts.contains(parsed.host) && listener.matches(parsed.port)) || allowedOrigins.contains(parsed.origin)
    }

    static func allowsBrowser(_ request: Request) -> Bool {
        let sites = request.headers[values: Self.secFetchSiteField]
        return sites.isEmpty || (sites.count == 1 && sites[0].trimmingCharacters(in: .whitespaces).lowercased() == "same-origin")
    }

    static func has(_ mediaType: MediaType, _ request: Request) -> Bool {
        guard let header = request.headers[.contentType], let type = MediaType(from: header) else { return false }
        return type.isType(mediaType)
    }

    private static let noStorePrefixes: [String] = [
        "/admin/api", "/api/v1/datasets", "/api/v1/publish/postiz", "/api/v1/adapters/vikado", "/api/v1/adapters/cutstorm",
    ]

    static func requiresNoStore(_ path: String) -> Bool {
        noStorePrefixes.contains { prefix in
            path == prefix || path.hasPrefix("\(prefix)/")
        }
    }

    public func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        let path = APIKeyAuthenticator<Context>.normalizedPath(request.uri.path)
        guard Self.requiresNoStore(path) else {
            return try await validate(request, context: context, next: next)
        }
        var response: Response
        do {
            response = try await validate(request, context: context, next: next)
        } catch let error as any HTTPResponseError {
            response = try error.response(from: request, context: context)
        }
        response.headers[.cacheControl] = "no-store"
        return response
    }

    private func validate(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        guard allowsHost(request) else {
            return Self.reject(.forbidden, "Forbidden: Host header is not allowed for this server.", path: request.uri.path)
        }
        guard allowsOrigin(request) else {
            return Self.reject(.forbidden, "Forbidden: cross-origin requests are not allowed (see allowed_origins).", path: request.uri.path)
        }
        if let mediaFailure = Self.validatePostMediaType(request) {
            return mediaFailure
        }
        let sanitized = APIKeyAuthenticator<BasicRequestContext>.request(request, budgetKey: nil, rateKey: nil)
        return try await next(sanitized, context)
    }

    private static func validatePostMediaType(_ request: Request) -> Response? {
        guard request.method == .post else { return nil }
        let path = APIKeyAuthenticator<BasicRequestContext>.normalizedPath(request.uri.path)
        if path == TranscriptionsController.path {
            return has(.multipartForm, request)
                ? nil
                : reject(.unsupportedMediaType, "Content-Type must be multipart/form-data.", path: path)
        }
        if path == ImagesController.editsPath {
            return (has(.applicationJson, request) || has(.multipartForm, request))
                ? nil
                : reject(.unsupportedMediaType, "Content-Type must be application/json or multipart/form-data.", path: path)
        }
        return has(.applicationJson, request)
            ? nil
            : reject(.unsupportedMediaType, "Content-Type must be application/json.", path: path)
    }

    private static func reject(_ status: HTTPResponse.Status, _ message: String, path: String) -> Response {
        ProviderErrorResponse.response(status: status, message: message, path: path)
    }
}
