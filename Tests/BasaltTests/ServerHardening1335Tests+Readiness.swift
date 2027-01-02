import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltServer

extension ServerHardening1335Tests {
    @Test("The readiness probe rejects unrepresentable or nonpositive timeouts before connecting",
          arguments: [Double.nan, .infinity, -.infinity, .greatestFiniteMagnitude, Double(Int32.max) / 500 + 1, 0, -1])
    func invalidProbeTimeout(seconds: Double) async {
        let result = await ServerReadinessProbe.probe(host: "127.0.0.1", port: 1, timeoutSeconds: seconds)
        #expect(result == .invalidEndpoint("127.0.0.1:1"))
    }

    @Test("The readiness probe rejects a bound port until it listens, then accepts both IPv6 spellings")
    func readinessRequiresListener() async throws {
        let fd = Darwin.socket(AF_INET6, SOCK_STREAM, 0)
        guard fd >= 0 else { throw POSIXError(.EIO) }
        defer { _ = Darwin.close(fd) }
        let addr = try SocketAddress(ipAddress: "::1", port: 0)
        let bound = addr.withSockAddr { Darwin.bind(fd, $0, socklen_t($1)) }
        guard bound == 0 else { throw POSIXError(.EADDRINUSE) }
        var assigned = sockaddr_in6()
        var len = socklen_t(MemoryLayout<sockaddr_in6>.size)
        let got = withUnsafeMutablePointer(to: &assigned) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(fd, $0, &len)
            }
        }
        guard got == 0 else { throw POSIXError(.EIO) }
        let port = Int(UInt16(bigEndian: assigned.sin6_port))
        try #require(port > 0)
        let result = await ServerReadinessProbe.probe(host: "::1", port: port, timeoutSeconds: 0.4)
        guard case .tcpRefused = result else {
            Issue.record("Expected a TCP refusal, got \(result)")
            return
        }
        try #require(Darwin.listen(fd, 4) == 0)
        for host in ["::1", "[::1]"] {
            #expect(ServerReadinessProbe.tcpAccepts(host: host, port: port))
            let endpoint = LauncherEndpointConfig(host: host, port: port, useTLS: true)
            #expect(endpoint.healthURL?.absoluteString == "https://[::1]:\(port)/api/v1/health")
            #expect(endpoint.openAIBaseURL == "https://[::1]:\(port)/v1")
        }
    }

    @Test("The readiness probe checks the HTTP status on /api/v1/health", arguments: [HTTPResponse.Status.ok, .serviceUnavailable])
    func liveTCPAndHTTPReadinessProbe(status: HTTPResponse.Status) async throws {
        let router = Router()
        router.get("/api/v1/health") { _, _ in Response(status: status) }
        try await Application(router: router, server: BasaltHTTPServer.http1()).test(.live) { client in
            let port = try #require(client.port)
            for timeout in [Int.min, -1, 0, Int(Int32.max) + 1, Int.max] {
                #expect(!ServerReadinessProbe.tcpAccepts(host: "localhost", port: port, timeoutMs: timeout))
            }
            let session = URLSession.isolated
            defer { session.invalidateAndCancel() }
            let result = await ServerReadinessProbe.probe(host: "localhost", port: port, session: session)
            switch (status, result) {
            case (.ok, .ready(let code, _)):
                #expect(code == 200)
            case (.serviceUnavailable, .httpUnhealthy(let code)):
                #expect(code == 503)
            default:
                Issue.record("Unexpected readiness result \(result) for \(status)")
            }
        }
    }
}
