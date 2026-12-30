@testable import BasaltCore
import Foundation
import Testing

@Suite("CALE request admission")
struct W50CaleRequestFenceTests {
    @Test("An alias and its epoch must both match")
    func staleFences() throws {
        let alpha = CaleSwapState(activeAlias: "alpha", promptCacheEpoch: 4)
        let expected = CaleRequestFence(alpha.kvCacheFenceKey)
        try expected.validate(current: alpha.kvCacheFenceKey)
        for key in ["beta:4", "alpha:6", "", nil] {
            #expect(throws: BasaltError.self) { try expected.validate(current: key) }
        }
        try CaleRequestFence(CaleSwapState().kvCacheFenceKey).validate(current: nil)
        #expect(throws: BasaltError.self) { try CaleRequestFence("").validate(current: "") }
    }

    @Test("Scope is internal to the serving path and independent of a user cache key")
    func requestScope() throws {
        var request = GenerationRequest(prompt: "short", maxTokens: 2, temperature: 0)
        request.cacheKey = "tenant|cale:alpha:4"
        #expect(request.requiredCaleFence == nil)
        request.requiredCaleFence = CaleRequestFence("beta:5")
        let routed = try request.withCacheKey("other").withRouting(sessionId: nil, budgetKey: nil).validated()
        #expect(routed.requiredCaleFence == request.requiredCaleFence)
        let data = try JSONEncoder().encode(routed)
        let raw = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(raw["requiredCaleFence"] == nil)
        var spoofed = raw
        spoofed["requiredCaleFence"] = ["key": "alpha:4"]
        let decoded = try JSONDecoder().decode(GenerationRequest.self, from: JSONSerialization.data(withJSONObject: spoofed))
        #expect(decoded.requiredCaleFence == nil)
    }
}
