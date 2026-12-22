import Foundation
import Hummingbird
import HTTPTypes
import BasaltCore

public struct WebAdminGuardMiddleware<Context: RequestContext>: RouterMiddleware {
    public static var contentSecurityPolicy: String {
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    }

    private static var secFetchSiteField: HTTPField.Name { HTTPField.Name("Sec-Fetch-Site")! }
    private static var cspField: HTTPField.Name { HTTPField.Name("Content-Security-Policy")! }
    private static var xContentTypeOptionsField: HTTPField.Name { HTTPField.Name("X-Content-Type-Options")! }
    private static var xFrameOptionsField: HTTPField.Name { HTTPField.Name("X-Frame-Options")! }
    private static var referrerPolicyField: HTTPField.Name { HTTPField.Name("Referrer-Policy")! }
    private static var corpField: HTTPField.Name { HTTPField.Name("Cross-Origin-Resource-Policy")! }

    let listener: RESTListenerPort
    let allowedOrigins: Set<String>

    public init(bindPort: Int, allowedOrigins: [String] = []) {
        self.init(listener: RESTListenerPort(bindPort), allowedOrigins: allowedOrigins)
    }

    init(listener: RESTListenerPort, allowedOrigins: [String]) {
        self.listener = listener
        self.allowedOrigins = Set(allowedOrigins.compactMap { RequestGuardMiddleware.parseOrigin($0)?.origin })
    }

    public func handle(
        _ request: Request,
        context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        if isVirtualKeyRequest(request) {
            return withSecurityHeaders(ProviderErrorResponse.response(
                status: .forbidden,
                message: "Forbidden: virtual keys cannot access admin or control routes.",
                path: request.uri.path
            ))
        }
        guard allowsOrigin(request) else {
            return withSecurityHeaders(ProviderErrorResponse.response(
                status: .forbidden,
                message: "Forbidden: cross-origin admin requests are blocked.",
                path: request.uri.path
            ))
        }
        guard allowsFetchSite(request) else {
            return withSecurityHeaders(ProviderErrorResponse.response(
                status: .forbidden,
                message: "Forbidden: cross-site browser requests to admin routes are blocked.",
                path: request.uri.path
            ))
        }
        guard allowsMutatingReferer(request) else {
            return withSecurityHeaders(ProviderErrorResponse.response(
                status: .forbidden,
                message: "Forbidden: cross-origin Referer on mutating admin request.",
                path: request.uri.path
            ))
        }
        let response = try await next(request, context)
        return withSecurityHeaders(response)
    }

    private func isVirtualKeyRequest(_ request: Request) -> Bool {
        if request.headers[APIKeyAuthenticator<BasicRequestContext>.budgetKeyHeader] != nil {
            return true
        }
        if let rateKey = request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader],
           rateKey.hasPrefix("vk:") {
            return true
        }
        return false
    }

    private func allowsOrigin(_ request: Request) -> Bool {
        let values = request.headers[values: .origin]
        guard !values.isEmpty else { return true }
        guard values.count == 1, let parsed = RequestGuardMiddleware.parseOrigin(values[0]) else { return false }
        return isAllowedOrigin(parsed)
    }

    private func allowsFetchSite(_ request: Request) -> Bool {
        let values = request.headers[values: Self.secFetchSiteField]
        guard !values.isEmpty else { return true }
        return values.allSatisfy { $0.trimmingCharacters(in: .whitespaces).lowercased() != "cross-site" }
    }

    private func allowsMutatingReferer(_ request: Request) -> Bool {
        guard request.method == .post || request.method == .put || request.method == .delete || request.method == .patch else {
            return true
        }
        let values = request.headers[values: .referer]
        guard !values.isEmpty else { return true }
        guard values.count == 1, let origin = Self.originFromURL(values[0]),
              let parsed = RequestGuardMiddleware.parseOrigin(origin) else {
            return false
        }
        return isAllowedOrigin(parsed)
    }

    private func isAllowedOrigin(_ parsed: (origin: String, host: String, port: Int)) -> Bool {
        (RequestGuardMiddleware.loopbackHosts.contains(parsed.host) && listener.matches(parsed.port))
            || allowedOrigins.contains(parsed.origin)
    }

    private static func originFromURL(_ raw: String) -> String? {
        guard let components = URLComponents(string: raw.trimmingCharacters(in: .whitespaces)),
              let scheme = components.scheme?.lowercased(), scheme == "http" || scheme == "https",
              let host = components.host, !host.isEmpty else {
            return nil
        }
        let bracketed = host.contains(":") && !host.hasPrefix("[") ? "[\(host)]" : host
        if let port = components.port {
            return "\(scheme)://\(bracketed):\(port)"
        }
        return "\(scheme)://\(bracketed)"
    }

    private func withSecurityHeaders(_ response: Response) -> Response {
        var headers = response.headers
        if response.status.code >= 400 { headers[.cacheControl] = "no-store" }
        headers[Self.cspField] = Self.contentSecurityPolicy
        headers[Self.xContentTypeOptionsField] = "nosniff"
        headers[Self.xFrameOptionsField] = "DENY"
        headers[Self.referrerPolicyField] = "no-referrer"
        headers[Self.corpField] = "same-origin"
        return Response(status: response.status, headers: headers, body: response.body)
    }
}
