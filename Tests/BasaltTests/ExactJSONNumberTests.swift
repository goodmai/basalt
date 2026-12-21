import BasaltInference
import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltServer

@Suite("Exact model and graph numbers")
struct ExactJSONNumberTests {
    @Test
    func dimensionsAtFloatingLimits() throws {
        let limit = Double(Int.max)
        #expect(TopologyConfigValue.double(limit.nextDown).intValue == Int(exactly: limit.nextDown))
        #expect(TopologyConfigValue.double(Double(Int.min)).intValue == Int.min)
        for value in [limit, limit.nextUp, Double(Int.min).nextDown, .infinity, -.infinity, .nan, 2.5] {
            #expect(TopologyConfigValue.double(value).intValue == nil)
        }
        let raw = try JSONSerialization.jsonObject(with: Data(#"{"hidden_size":9223372036854775808,"num_hidden_layers":48}"#.utf8))
        guard case .object(let fields) = try TopologyConfigValue.fromJSONObject(raw) else {
            Issue.record("Expected an object")
            return
        }
        let config = ConfigSnapshot(rawFields: fields)
        #expect(config.hiddenSize == nil)
        #expect(config.numHiddenLayers == 48)
    }

    @Test
    func graphPreservesTypes() throws {
        let bytes = Data(#"{"ids":[0,1,true,false,1.0,0.5,-1,9007199254740993,9223372036854775807,-9223372036854775808]}"#.utf8)
        let raw = try JSONSerialization.jsonObject(with: bytes)
        let expected: GraphValue = .object(["ids": .array([
            .int(0), .int(1), .bool(true), .bool(false), .int(1), .double(0.5),
            .int(-1), .int(9_007_199_254_740_993), .int(.max), .int(.min)
        ])])
        #expect(GraphValue.fromJSON(raw) == expected)
        #expect(GraphValue.fromJSON(expected.jsonObject) == expected)
        #expect(try JSONDecoder().decode(GraphValue.self, from: bytes) == expected)
    }

    @Test
    func foundationNumberDomains() throws {
        let over = UInt64(Int.max) + 1
        for num in [NSNumber(value: over), NSNumber(value: UInt64.max), NSNumber(value: Double(Int.max))] {
            #expect(GraphValue.fromJSON(num) == .double(num.doubleValue))
            #expect(try TopologyConfigValue.fromJSONObject(num).intValue == nil)
        }
        let decimal = NSDecimalNumber(string: "-9223372036854775809")
        #expect(throws: BasaltError.self) { try TopologyConfigValue.fromJSONObject(decimal) }
        #expect(try TopologyConfigValue.fromJSONObject(NSNumber(value: Int.max)) == .int(Int.max))
        #expect(try TopologyConfigValue.fromJSONObject(NSNumber(value: true)) == .bool(true))
        #expect(try TopologyConfigValue.fromJSONObject(NSNumber(value: 1)) == .int(1))
        #expect(try TopologyConfigValue.fromJSONObject(NSDecimalNumber(string: "42.0")) == .int(42))
    }
}

@Suite("Elastic memory arithmetic")
struct ElasticReserveBoundaryTests {
    private func parse(_ text: String) throws -> ElasticVRAMRequest {
        try MemoryCapController.validateElasticVRAMRequest(Data(text.utf8))
    }

    @Test
    func requestLimits() throws {
        let limit = ElasticVRAMConfig.maxReserveMiB
        #expect(try parse(#"{"reserve_mib":null}"#) == ElasticVRAMRequest(reserveMiB: nil, device: nil))
        #expect(try parse(#"{"reserve_mib":0,"device":0.0}"#) == ElasticVRAMRequest(reserveMiB: 0, device: 0))
        #expect(try parse("{\"reserve_mib\":\(limit)}").reserveMiB == limit)
        #expect(ElasticVRAMConfig.byteCount(mib: limit) == Int64.max - 1_048_575)
        #expect(ElasticVRAMConfig.byteCount(mib: .max) == ElasticVRAMConfig.byteCount(mib: limit))
        #expect(ElasticVRAMConfig.byteCount(mib: -1) == 0)
        #expect(ElasticVRAMConfig.byteCount(mib: 8) == 8_388_608)
    }

    @Test(arguments: [
        #"{"reserve_mib":-1}"#, #"{"reserve_mib":true}"#, #"{"reserve_mib":0.5}"#,
        #"{"reserve_mib":null,"device":1}"#, #"{"reserve_mib":0,"device":false}"#,
        #"{"reserve_mib":8796093022208}"#, #"{"reserve_mib":-9223372036854775809}"#,
        #"{"reserve_mib":1,"device":9.223372036854776e18}"#, #"{"reserve_mib":1,"device":-1}"#
    ])
    func invalidReservations(_ text: String) {
        #expect(throws: BasaltError.self) { try parse(text) }
    }

    @Test
    func segmentBoundaryReference() {
        let cases: [Int64] = [.min, -1, 0, 1, 2, 9, 10, 11, 1024, 1 << 35, .max - 1, .max]
        for size in cases where size > 0 {
            for free in cases {
                for reserve in cases {
                    for active in [1, 4, 8] {
                        let balance = Int128(max(0, free)) - Int128(max(0, reserve))
                        let width = Int128(size)
                        let delta = balance >= 0 ? balance / width : -((-balance + width - 1) / width)
                        let expected = min(8, max(1, Int128(active) + delta))
                        let actual = ElasticSegmentPlanner.targetSegments(
                            currentActive: active, totalSegments: 8, segmentBytes: size,
                            minFloorSegments: 1, freeBytes: free, reserveBytes: reserve
                        )
                        #expect(Int128(actual) == expected)
                    }
                }
            }
        }
    }
}

@Suite("Elastic reserve admission on an unloaded engine")
struct ElasticReserveActorTests {
    @Test
    func invalidUpdatesPreserveState() async throws {
        let engine = MLXInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        defer { await withTaskCancellationShield { await orchestrator.shutdown() } }
        let status = try await orchestrator.setElasticVRAM(reserveMiB: 256)
        #expect(status.reserveMiB == 256)
        for value in [-1, ElasticVRAMConfig.maxReserveMiB + 1, Int.max] {
            await #expect(throws: BasaltError.self) {
                try await orchestrator.setElasticVRAM(reserveMiB: value)
            }
        }
        await #expect(throws: BasaltError.self) {
            try await orchestrator.setElasticVRAM(reserveMiB: 0, device: -1)
        }
        await #expect(throws: BasaltError.self) {
            try await orchestrator.setElasticVRAM(reserveMiB: nil, device: 1)
        }
        let retained = await orchestrator.state.elasticReserveMiB
        #expect(retained == 256)
        let cleared = try await orchestrator.setElasticVRAM(reserveMiB: nil)
        #expect(cleared.reserveMiB == nil)
    }
}
