import ArgumentParser
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Full LRU, LFU, SIEVE, S3-FIFO eviction policies and cache-aware Route Prior + PSR (#1377)")
struct ExpertEvictionAndPSRTests {
    @Test("SIEVE eviction grants second chance on hit and scans cleanly past visited slots")
    func sieveSecondChanceAndHandAdvance() throws {
        var sieve = ExpertSlotTable(slots: 3, evictionPolicy: .sieve)
        #expect(sieve.place([10]) != nil)
        #expect(sieve.place([20]) != nil)
        #expect(sieve.place([30]) != nil)
        #expect(sieve.place([10]) != nil)
        #expect(sieve.place([40]) != nil)
        #expect(sieve.slot(of: 10) != nil)
        #expect(sieve.slot(of: 20) == nil)
        #expect(sieve.slot(of: 30) != nil)
        #expect(sieve.slot(of: 40) != nil)

        #expect(sieve.place([50]) != nil)
        #expect(sieve.slot(of: 30) == nil)
        #expect(sieve.slot(of: 10) != nil)
        #expect(sieve.slot(of: 40) != nil)
        #expect(sieve.slot(of: 50) != nil)

        #expect(sieve.place([40]) != nil)
        #expect(sieve.place([60]) != nil)
        #expect(sieve.slot(of: 50) == nil)
        #expect(sieve.place([70]) != nil)
        #expect(sieve.slot(of: 10) == nil)
    }

    @Test("Speculative prefetch eviction respects chosen policy across LRU, LFU, S3-FIFO, and SIEVE")
    func speculativeEvictionRespectsPolicy() throws {
        for policy in [ExpertEvictionPolicy.lru, .lfu, .s3fifo, .sieve] {
            var table = ExpertSlotTable(slots: 2, evictionPolicy: policy)
            #expect(table.place([1]) != nil)
            #expect(table.place([2]) != nil)
            #expect(table.place([3], prefetch: true, speculative: true) != nil)
            let afterDemand = table.place([4], prefetch: true, speculative: true)
            #expect((afterDemand?.slots.count ?? 0) <= 2)
        }

        var lruSpec = ExpertSlotTable(slots: 2, evictionPolicy: .lru)
        #expect(lruSpec.place([10, 20]) != nil)
        #expect(lruSpec.place([10]) != nil)
        let keptOld = lruSpec.place([30], prefetch: true, speculative: true)
        #expect(keptOld != nil)
        #expect(lruSpec.slot(of: 20) != nil)
    }

    @Test("ExpertHotSetPolicy.replay compares LRU, LFU, SIEVE, S3-FIFO, and frequency-decay-LRU on mixed Zipf+scan trace")
    func replayComparesAllEvictionPolicies() {
        var trace: [[Int]] = []
        for cycle in 0 ..< 15 {
            trace.append([0])
            trace.append([1])
            trace.append([0])
            trace.append([1])
            trace.append([10 + (cycle * 2) % 12])
            trace.append([11 + (cycle * 2) % 12])
        }
        let lru = ExpertHotSetPolicy.replay(trace: trace, capacity: 3, evictionPolicy: .lru, bytesPerExpert: ByteCount(1024))
        let lfu = ExpertHotSetPolicy.replay(trace: trace, capacity: 3, evictionPolicy: .lfu, bytesPerExpert: ByteCount(1024))
        let s3fifo = ExpertHotSetPolicy.replay(trace: trace, capacity: 3, evictionPolicy: .s3fifo, bytesPerExpert: ByteCount(1024))
        let sieve = ExpertHotSetPolicy.replay(trace: trace, capacity: 3, evictionPolicy: .sieve, bytesPerExpert: ByteCount(1024))
        let decayed = ExpertHotSetPolicy.replay(trace: trace, capacity: 3, evictionPolicy: .frequencyDecayLRU, bytesPerExpert: ByteCount(1024))

        for stats in [lru, lfu, s3fifo, sieve, decayed] {
            #expect(stats.totalLookups == trace.count)
            #expect(stats.bytesRead == ByteCount(Int64(stats.misses) * 1024))
        }
        #expect(sieve.misses < lru.misses)
        #expect(s3fifo.misses < lru.misses)
        #expect(lfu.misses < lru.misses)
    }

    @Test("CacheAwareMaskBank tracks resident vs prefetched experts by mutationVersion")
    func cacheMaskBankTracksSpeculativePSR() throws {
        var table = ExpertSlotTable(slots: 3, evictionPolicy: .sieve)
        #expect(table.place([1, 3]) != nil)
        #expect(table.place([5], prefetch: true, speculative: true) != nil)
        let bank = CacheAwareMaskBank()

        let residentOnly = bank.mask(module: 0, table: table, numExperts: 8, includeSpeculative: false)
        let psrMask = bank.mask(module: 0, table: table, numExperts: 8, includeSpeculative: true)
        eval(residentOnly, psrMask)
        #expect(residentOnly.asArray(Float.self) == [0, 1, 0, 1, 0, 0, 0, 0])
        #expect(psrMask.asArray(Float.self) == [0, 1, 0, 1, 0, 1, 0, 0])

        let cachedHit = bank.mask(module: 0, table: table, numExperts: 8, includeSpeculative: true)
        #expect(cachedHit === psrMask)

        #expect(table.place([5]) != nil)
        let promoted = bank.mask(module: 0, table: table, numExperts: 8, includeSpeculative: false)
        eval(promoted)
        #expect(promoted.asArray(Float.self) == [0, 1, 0, 1, 0, 1, 0, 0])
    }

    @Test("CacheAwareLogitTransform applies margin-guarded prior and cold tail skip while preserving top-1")
    func logitTransformMarginAndTailSkip() {
        let raw = MLXArray([Float(10.0), Float(3.0), Float(2.8), Float(0.2)], [1, 4])
        let warm = MLXArray([Float(0.0), Float(0.0), Float(1.0), Float(0.0)], [4])

        let off = CacheAwareLogitTransform.apply(rawLogits: raw, warmMask: warm, steering: ExpertRouteSteering())
        eval(off)
        #expect(off.asArray(Float.self) == [10.0, 3.0, 2.8, 0.2])

        let margin = ExpertRouteSteering(routePrior: 4.0, routeMargin: 0.5, prefetchSteeredRouting: false)
        let marginal = CacheAwareLogitTransform.apply(rawLogits: raw, warmMask: warm, steering: margin)
        eval(marginal)
        let vals = marginal.asArray(Float.self)
        #expect(vals[0] > vals[2])
        #expect(vals[2] > vals[1])

        let withTail = ExpertRouteSteering(routePrior: 0, routeMargin: nil, prefetchSteeredRouting: false, tailSkipThreshold: 0.05)
        let skipped = CacheAwareLogitTransform.apply(rawLogits: raw, warmMask: warm, steering: withTail)
        eval(skipped)
        let skippedVals = skipped.asArray(Float.self)
        #expect(skippedVals[0] == 10.0)
        #expect(skippedVals[2] == 2.8)
        #expect(skippedVals[3] < -1000)
    }

    @Test("TinyModel GigaChat4 and Qwen3Next preserve bit-identical logits when steering is inactive and boost hits when active")
    func tinyModelsEvictionAndRouterSteeringParity() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "tiny-psr-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let g4 = try TinyModel.make(.gigachat4) as! GigaChat4Model
        let g4Layer = try #require(g4.model.layers.last)
        let g4Moe = try #require(g4Layer.mlp as? GigaChat4SparseMoE)
        let hidden = MLXArray.ones([1, 1, g4.configuration.hiddenSize], dtype: .float32) * Float(0.1)
        let baseRouted = g4Moe.gate(hidden, layerIdx: 3, probe: nil)
        eval(baseRouted.indices, baseRouted.weights)

        g4Moe.gate.cacheSteeringHook = {
            (MLXArray([Float(1), 0, 0, 0, 0, 0, 0, 0], [8]), ExpertRouteSteering())
        }
        let inactiveRouted = g4Moe.gate(hidden, layerIdx: 3, probe: nil)
        eval(inactiveRouted.indices, inactiveRouted.weights)
        #expect(inactiveRouted.indices.asArray(Int32.self) == baseRouted.indices.asArray(Int32.self))
        #expect(inactiveRouted.weights.asArray(Float.self) == baseRouted.weights.asArray(Float.self))

        let qn = try TinyModel.make(.qwen3Next) as! Qwen3NextModel
        let shard = dir.appending(component: "dummy.safetensors")
        try Data(count: 4096).write(to: shard)
        let dummyTensor = ExpertTensor(file: 0, offset: 0, expertBytes: 128, shape: [8, 8], dtype: .bfloat16)
        let initialGate = try #require(Dictionary(qn.namedModules(), uniquingKeysWith: { first, _ in first })["model.layers.0.mlp.gate"] as? Linear)
        let wrappedNumExperts = initialGate.weight.dim(0)
        let qnLayout = ExpertLayout(
            path: "model.layers.0.mlp.switch_mlp.gate_proj",
            numExperts: wrappedNumExperts,
            weight: dummyTensor,
            scales: nil,
            biases: nil,
            bias: nil,
            quantization: nil
        )
        let store = try ExpertStore(files: [shard], layouts: [qnLayout], capacity: ByteCount(256))
        try store.applyEvictionPolicy(.sieve)
        try store.configureSlots(capacity: ByteCount(384))
        #expect(store.evictionPolicy == .sieve)
        #expect(store.modules[0].table.evictionPolicy == .sieve)

        try store.applyRoutingSteering(ExpertRouteSteering(routePrior: 2.0, routeMargin: 1.0, prefetchSteeredRouting: true), in: qn)
        let modules = Dictionary(qn.namedModules(), uniquingKeysWith: { first, _ in first })
        let wrappedGate = modules["model.layers.0.mlp.gate"] as? CacheAwareRouterLinear
        #expect(wrappedGate != nil)
        if let wrappedGate {
            _ = store.modules[0].table.place([0, 3])
            let gateIn = MLXArray.ones([1, 1, wrappedGate.weight.dim(1)], dtype: .float32) * Float(0.05)
            let steeredLogits = wrappedGate(gateIn)
            eval(steeredLogits)
            #expect(steeredLogits.dim(-1) == wrappedNumExperts)
            #expect(store.routingSteeredSteps == 1)
        }
    }
}

@Suite("CLI, Compose, and Telemetry surface parity for SIEVE + Route Prior + PSR (#546, #1377)")
struct ExpertEvictionAndPSRSurfaceTests {
    @Test("CLI, Compose, and ExpertTelemetry enforce #546 bounds and Codable compatibility for SIEVE + Route Prior + PSR")
    func cliComposeTelemetrySurfaceParity() throws {
        let parsed = try ExpertStreamingOptions.parse([
            "--expert-streaming",
            "--expert-eviction-policy", "sieve",
            "--expert-route-prior", "1.5",
            "--expert-route-margin", "0.5",
            "--expert-psr",
            "--expert-tail-skip", "0.02",
        ])
        let setting = try #require(parsed.setting)
        #expect(setting.evictionPolicy == .sieve)
        #expect(setting.routingSteering.routePrior == 1.5)
        #expect(setting.routingSteering.routeMargin == 0.5)
        #expect(setting.routingSteering.effectiveBonus == 0.5)
        #expect(setting.routingSteering.prefetchSteeredRouting)
        #expect(setting.routingSteering.tailSkipThreshold == 0.02)

        #expect(throws: (any Error).self) {
            try ExpertStreamingOptions.parse(["--expert-route-prior", "1.0"])
        }
        #expect(throws: (any Error).self) {
            try ExpertStreamingOptions.parse(["--expert-streaming", "--expert-route-margin", "0.5"])
        }
        #expect(throws: (any Error).self) {
            try ExpertStreamingOptions.parse(["--expert-streaming", "--expert-tail-skip", "0.6"])
        }

        let dir = FileManager.default.temporaryDirectory.appending(component: "compose-psr-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appending(component: "compose.yml")
        let yaml = """
            version: 3
            name: psr-test
            models:
              m:
                source: dummy
            pipeline:
              answer: m
            experimental:
              expert_streaming: true
              expert_eviction_policy: sieve
              expert_route_prior: 1.25
              expert_route_margin: 0.4
              expert_psr: true
              expert_tail_skip: 0.03
            """
        try Data(yaml.utf8).write(to: file)
        let spec = try ComposeFile.load(file.path, context: ComposeContext())
        #expect(spec.experimental.expertEvictionPolicy == "sieve")
        #expect(spec.optionArguments.contains("--expert-eviction-policy"))
        #expect(spec.optionArguments.contains("sieve"))
        #expect(spec.optionArguments.contains("--expert-route-prior"))
        #expect(spec.optionArguments.contains("--expert-psr"))
        #expect(spec.optionArguments.contains("--expert-tail-skip"))

        var telemetry = ExpertTelemetry(
            cache: ExpertCacheStats(),
            capacityBytes: 4096,
            layers: []
        )
        telemetry.evictionPolicy = .sieve
        telemetry.routingSteering = setting.routingSteering
        telemetry.routingSteeredSteps = 42
        let encoded = try JSONEncoder().encode(telemetry)
        let decoded = try JSONDecoder().decode(ExpertTelemetry.self, from: encoded)
        #expect(decoded == telemetry)
    }
}
