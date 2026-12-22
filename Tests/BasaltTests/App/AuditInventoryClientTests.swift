import BasaltCore
import Foundation
import Testing
@testable import BasaltAppCore

@Suite("Pro Audit Center inventory admission and lifetime #1676")
struct AuditInventoryClientTests {
    private let endpoint = EngineEndpoint.loopback(port: 8080, token: UUID().uuidString)

    @Test("Exact field admission covers large reordered dictionaries and escaped duplicate keys")
    func dynamicKeys() throws {
        let pairs = (0 ..< 4096).map { "\"k\($0)\":\($0)" }.reversed().joined(separator: ",")
        let data = Data("{\(pairs)}".utf8)
        let map = try #require(OrderedJSON.decodeExact([String: Int].self, from: data))
        #expect(map.count == 4096 && map["k4095"] == 4095)
        let duplicate = Data("{\(pairs),\"k\\u0030\":1}".utf8)
        #expect(OrderedJSON.decodeExact([String: Int].self, from: duplicate) == nil)
    }

    @Test("The read is a single local GET without payload, query or caches")
    func request() throws {
        let request = try AuditInventoryClient.request(endpoint)
        #expect(request.url?.absoluteString == "http://127.0.0.1:8080/admin/api/audit/methods")
        #expect(request.httpMethod == "GET")
        #expect(request.httpBody == nil)
        #expect(request.cachePolicy == .reloadIgnoringLocalCacheData)
        #expect(request.value(forHTTPHeaderField: "Cache-Control") == "no-store")
        let token = try #require(endpoint.token)
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer " + token)
        let host = try #require(URL(string: "http://localhost:8080"))
        let local = try AuditInventoryClient.request(.init(base: host, token: token))
        #expect(local.url == host.appending(path: "admin/api/audit/methods"))
        let other = try #require(URL(string: "https://outside.invalid"))
        for candidate in [EngineEndpoint(base: other, token: token), .loopback(port: 8080, token: nil)] {
            #expect(throws: AuditInventoryFailure.access) { _ = try AuditInventoryClient.request(candidate) }
        }
    }

    @Test("Expired credentials cannot return an inventory", arguments: [401, 403])
    func refused(_ code: Int) throws {
        let request = try AuditInventoryClient.request(endpoint)
        let url = try #require(request.url)
        let response = try #require(HTTPURLResponse(url: url, statusCode: code, httpVersion: nil, headerFields: nil))
        #expect(throws: AuditInventoryFailure.access) { try AuditInventoryClient.check(response, for: request) }
    }

    @Test("Reject a redirected, cacheable or incompatible catalog")
    func response() throws {
        let request = try AuditInventoryClient.request(endpoint)
        let url = try #require(request.url)
        let fields = ["Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store"]
        let valid = try #require(HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: fields))
        try AuditInventoryClient.check(valid, for: request)
        for code in [404, 409, 500] {
            let other = try #require(HTTPURLResponse(url: url, statusCode: code, httpVersion: nil, headerFields: fields))
            let failure: AuditInventoryFailure = code == 500 ? .unavailable : .incompatible
            #expect(throws: failure) { try AuditInventoryClient.check(other, for: request) }
        }
        #expect(AuditInventoryClient.decode(Data("{".utf8)) == .failure(.incompatible))
        for (target, headers) in [(url.appending(component: "other"), fields), (url, ["Content-Type": "application/json"])] {
            let other = try #require(HTTPURLResponse(url: target, statusCode: 200, httpVersion: nil, headerFields: headers))
            #expect(throws: AuditInventoryFailure.incompatible) { try AuditInventoryClient.check(other, for: request) }
        }
        let current = try JSONEncoder().encode(AuditCapabilityInventory.current)
        #expect(AuditInventoryClient.decode(current) == .success(.current))
        let object = try JSONSerialization.jsonObject(with: current)
        var json = try #require(object as? [String: Any])
        let changes: [String: Any] = [
            "schema": 2, "conformanceStatus": "passed", "allowsNetwork": true, "verdict": "passed", "results": NSNull()
        ]
        for (field, changed) in changes {
            var copy = json
            copy[field] = changed
            let data = try JSONSerialization.data(withJSONObject: copy)
            #expect(AuditInventoryClient.decode(data) == .failure(.incompatible))
        }
        var methods = try #require(json["methods"] as? [[String: Any]])
        try #require(!methods.isEmpty)
        methods[0]["results"] = ["passed": true]
        json["methods"] = methods
        let altered = try JSONSerialization.data(withJSONObject: json)
        #expect(AuditInventoryClient.decode(altered) == .failure(.incompatible))
        let duplicate = Data(#"{"schema":1,"#.utf8) + current.dropFirst()
        #expect(AuditInventoryClient.decode(duplicate) == .failure(.incompatible))
        json["methods"] = [String]()
        let partial = try JSONSerialization.data(withJSONObject: json)
        #expect(AuditInventoryClient.decode(partial) == .failure(.incompatible))
        #expect(AuditInventoryClient.decode(Data(count: AuditInventoryClient.limit + 1)) == .failure(.incompatible))
    }

    @Test("A delayed success cannot repopulate another model, user, engine epoch or denied view")
    func staleReply() {
        typealias Request = AuditInventoryDisplay.Request
        let first = LocalStudioScope(base: endpoint.base, epoch: 1, account: "first")
        let other = LocalStudioScope(base: endpoint.base, epoch: 1, account: "other")
        let restarted = LocalStudioScope(base: endpoint.base, epoch: 2, account: "first")
        let initial = Request(session: first, model: "a", loaded: nil, refresh: 0)
        let loaded = LibraryModel(id: "a", sizeBytes: 512, isLoaded: true)
        let changes = [
            Request(session: other, model: "a", loaded: nil, refresh: 0),
            Request(session: restarted, model: "a", loaded: nil, refresh: 0),
            Request(session: first, model: "b", loaded: nil, refresh: 0),
            Request(session: first, model: "a", loaded: loaded, refresh: 0),
            Request(session: first, model: "a", loaded: nil, refresh: 1),
        ]
        var display = AuditInventoryDisplay()
        for changed in changes {
            let stale = display.begin(initial)
            display.finish(.success(.current), generation: stale, current: changed)
            display.finish(.success(.current), generation: stale, current: initial)
            #expect(display.visible(for: initial) == nil)
        }
        let accepted = display.begin(initial)
        display.finish(.success(.current), generation: accepted, current: initial)
        #expect(display.visible(for: initial) == .success(.current))
        for changed in changes { #expect(display.visible(for: changed) == nil) }
        let pending = display.begin(initial)
        #expect(display.visible(for: initial) == nil)
        let latest = display.begin(initial)
        display.finish(.failure(.access), generation: latest, current: initial)
        display.finish(.success(.current), generation: latest, current: initial)
        display.finish(.success(.current), generation: pending, current: initial)
        #expect(display.visible(for: initial) == .failure(.access))
        display.begin(nil)
        display.finish(.success(.current), generation: latest, current: initial)
        #expect(display.visible(for: initial) == nil)
    }
}
