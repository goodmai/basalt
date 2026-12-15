import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Heavy MoE streaming anti-thrash, overlap, hybrid system anchor, and fused router parity (#642)", .serialized)
struct HeavyStreamingOptimizationsTests {
    @Test("warmPrefill fills cold slots without eviction and avoids thrashing an already-full cache")
    func warmPrefillAvoidsThrashingFullCache() throws {
        var table = ExpertSlotTable(slots: 4)
        let cold = table.warmPrefill([10, 20, 30, 40, 50], hot: [10, 20])
        #expect(cold.loads.map(\.expert) == [10, 20, 30, 40] && cold.evictions == 0)

        let noHot = table.warmPrefill([60, 70, 80, 90], hot: [])
        #expect(noHot.loads.isEmpty && noHot.evictions == 0)
        for id in [10, 20, 30, 40] { #expect(table.slot(of: id) != nil) }

        let bounded = table.warmPrefill([60, 70, 80, 90], hot: [60])
        #expect(bounded.loads.map(\.expert) == [60] && bounded.evictions == 1)
        #expect(table.slot(of: 60) != nil && table.slot(of: 40) == nil)
        #expect(table.slot(of: 10) != nil && table.slot(of: 20) != nil && table.slot(of: 30) != nil)
    }

    @Test("warmPrefill fills partially empty cache slots in hottest-first LRU order with zero evictions")
    func warmPrefillPartialCacheZeroEvictions() throws {
        var table = ExpertSlotTable(slots: 4)
        let seed = table.place([5, 6])
        _ = try #require(seed)
        let partial = table.warmPrefill([10, 5, 20, 30], hot: [])
        #expect(Set(partial.loads.map(\.expert)) == [10, 20] && partial.evictions == 0)
        let evictRaw = table.place([99])
        let evictOne = try #require(evictRaw)
        #expect(evictOne.evictions == 1 && table.slot(of: 10) != nil)
    }

    @Test("ExpertReader.read handles a single coalesced multi-target span directly with exact bytes")
    func singleCoalescedSpanDirectPread() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "single-span-pread-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let payload = Data((0 ..< 16_384).map { UInt8(($0 * 29 + 7) & 0xFF) })
        let url = dir.appending(path: "weights.bin")
        try payload.write(to: url)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let a = UnsafeMutableRawPointer.allocate(byteCount: 1024, alignment: 16)
        let b = UnsafeMutableRawPointer.allocate(byteCount: 1024, alignment: 16)
        defer { a.deallocate(); b.deallocate() }
        ExpertReader.read([
            ExpertReader.Request(descriptor: handle.fileDescriptor, offset: 512, destination: a, count: 1024),
            ExpertReader.Request(descriptor: handle.fileDescriptor, offset: 2048, destination: b, count: 1024),
        ])
        #expect(Data(bytes: a, count: 1024) == payload.subdata(in: 512 ..< 1536))
        #expect(Data(bytes: b, count: 1024) == payload.subdata(in: 2048 ..< 3072))
    }

    @Test("Hybrid system-prompt anchor hits immediately on the second request for tiny qwen3_next and matches cold decode")
    func hybridSystemPromptAnchorHitsOnSecondRequest() async throws {
        let systemText = AgentTrace.text(42, 220)
        let turn1 = [
            ChatMessageInput(role: .system, text: systemText),
            ChatMessageInput(role: .user, text: "Question 1: count experts."),
        ]
        let turn2 = [
            ChatMessageInput(role: .system, text: systemText),
            ChatMessageInput(role: .user, text: "Question 2: report top-k."),
        ]
        #expect(HybridPrefixSnapshot.systemAnchorProbe(turn1, hasTools: false)?.count == 2)
        #expect(HybridPrefixSnapshot.systemAnchorProbe([turn1[1]], hasTools: true)?.count == 1)
        #expect(HybridPrefixSnapshot.systemAnchorProbe([turn1[1]], hasTools: false) == nil)
        #expect(HybridPrefixSnapshot.systemAnchorProbe(AgentTrace.messages(thinking: false), hasTools: true) == nil)

        let engine = try await TinyModel.engine(.qwen3Next, promptCacheBytes: 1 << 30)
        let fresh = try await TinyModel.engine(.qwen3Next, promptCacheBytes: 0)
        let first = try await engine.generate(request: AgentTrace.request(turn1, key: "sys-ns"))
        #expect(first.cachedPromptTokens == 0)
        #expect(await engine.hybridAnchorUsage?.count == 1)

        let second = try await engine.generate(request: AgentTrace.request(turn2, key: "sys-ns"))
        let cold = try await fresh.generate(request: AgentTrace.request(turn2, key: nil))
        #expect(second.cachedPromptTokens == systemText.count)
        #expect(second.generatedText == cold.generatedText)
        #expect(await engine.checkInvariants(idle: true) == [])

        let unanchored = try await TinyHybrid.engine(promptCacheBytes: 1 << 30, hybridAnchors: 0)
        _ = try await unanchored.generate(request: AgentTrace.request(turn1, key: "sys-off"))
        #expect(await unanchored.readPromptCaches(AgentTrace.snapshots).anchors.isEmpty)
        let missed = try await unanchored.generate(request: AgentTrace.request(turn2, key: "sys-off"))
        #expect(missed.cachedPromptTokens == 0)
    }

    @Test("GigaChat4Router and DeepseekV4Router fused softmax fast path matches reference indices exactly and weights within 1e-5",
          arguments: [true, false], [Float(1.0), Float(2.5)])
    func fusedHeavyRoutersMatchReference(normTopk: Bool, scale: Float) throws {
        let logits = withRandomState(MLXRandom.RandomState(seed: 642)) {
            MLXRandom.normal([4, 192], dtype: .float32)
        }
        let allNegInf = MLXArray([Float](repeating: -Float.infinity, count: 192), [1, 192])
        let ref = FusedMoERouterKernel.reference(
            logits, k: 8, normTopkProb: normTopk, softmaxBeforeTopK: true, weightDType: .float32
        )
        let refWeights = scale == 1.0 ? ref.weights : (ref.weights * scale)

        let g4JSON = GigaChat4Model.tinyFixtureConfig
            .replacingOccurrences(of: "\"n_routed_experts\": 8", with: "\"n_routed_experts\": 192")
            .replacingOccurrences(of: "\"num_experts_per_tok\": 2", with: "\"num_experts_per_tok\": 8")
            .replacingOccurrences(of: "\"norm_topk_prob\": true", with: "\"norm_topk_prob\": \(normTopk)")
            .replacingOccurrences(of: "\"routed_scaling_factor\": 1.0", with: "\"routed_scaling_factor\": \(scale)")
        var g4Cfg = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: Data(g4JSON.utf8))
        g4Cfg.normTopkProb = normTopk
        g4Cfg.routedScalingFactor = scale
        let g4 = GigaChat4Router.route(logits: logits, expertBias: nil, config: GigaChat4Router.Config(g4Cfg))
        let g4Inf = GigaChat4Router.route(logits: allNegInf, expertBias: nil, config: GigaChat4Router.Config(g4Cfg))

        var dsCfg = DeepseekV4Configuration.defaults(modelType: "deepseek_v4")
        dsCfg.nRoutedExperts = 192
        dsCfg.numExpertsPerTok = 8
        dsCfg.scoringFunc = "softmax"
        dsCfg.nGroup = 1
        dsCfg.topkGroup = 1
        dsCfg.normTopkProb = normTopk
        dsCfg.routedScalingFactor = scale
        let ds = DeepseekV4Router.route(logits: logits, expertBias: nil, config: dsCfg)
        let dsInf = DeepseekV4Router.route(logits: allNegInf, expertBias: nil, config: dsCfg)

        eval(ref.indices, refWeights, g4.indices, g4.weights, ds.indices, ds.weights, g4Inf.weights, dsInf.weights)
        #expect(g4.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
        #expect(ds.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
        #expect(abs(g4.weights - refWeights).max().item(Float.self) < 1e-5)
        #expect(abs(ds.weights - refWeights).max().item(Float.self) < 1e-5)
        #expect(g4Inf.weights.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(dsInf.weights.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("GGMLType.mxfp4 (type 39) CPU dequant matches Metal dequant, small-M matvec, large-M matmul, odd rows/cols, and dtypes",
          arguments: [(7, 32, 3, DType.bfloat16), (17, 64, 9, DType.float16), (8, 128, 1, DType.float32)])
    func ggmlMXFP4CPUAndMetalParity(rows: Int, cols: Int, batchM: Int, dtype: DType) throws {
        #expect(GGMLType(rawValue: 39) == .mxfp4)
        #expect(GGMLType.mxfp4.block == (32, 17))
        let blocksPerRow = cols / 32
        var raw = [UInt8](repeating: 0, count: rows * blocksPerRow * 17)
        let exponents: [UInt8] = [0, 1, 2, 120, 125, 127, 128, 130]
        for r in 0 ..< rows {
            for b in 0 ..< blocksPerRow {
                let base = (r * blocksPerRow + b) * 17
                raw[base] = exponents[(r + b) % exponents.count]
                for j in 0 ..< 16 {
                    let lo = UInt8((j + r) & 15)
                    let hi = UInt8((15 - j + b) & 15)
                    raw[base + 1 + j] = lo | (hi << 4)
                }
            }
        }
        let cpuFloats = GGUFDequant.floats(Data(raw), type: .mxfp4, count: rows * cols)
        let packed = MLXArray(raw, [rows, blocksPerRow * 17])
        let gpuDequant = GGUFKernels.dequantize(packed, type: .mxfp4, columns: cols, dtype: .float32)
        let cpuArray = MLXArray(cpuFloats, [rows, cols])
        let x = withRandomState(MLXRandom.RandomState(seed: UInt64(rows + cols + batchM))) {
            (MLXRandom.normal([batchM, cols], dtype: .float32) * Float(4.0)).asType(dtype)
        }
        let gpuOut = GGUFKernels.matvec(x, packed, type: .mxfp4)
        let cpuOut = Device.withDefaultDevice(.cpu) { GGUFKernels.matvec(x, packed, type: .mxfp4) }
        let refMV = matmul(x.asType(.float32), cpuArray.T).asType(dtype)
        eval(gpuDequant, gpuOut, cpuOut, refMV)
        #expect(abs(gpuDequant - cpuArray).max().item(Float.self) < 1e-36)
        let tol: Float = dtype == .float32 ? 1e-3 : 5e-1
        #expect(abs(gpuOut.asType(.float32) - refMV.asType(.float32)).max().item(Float.self) < tol)
        #expect(abs(cpuOut.asType(.float32) - refMV.asType(.float32)).max().item(Float.self) < tol)
        #expect(abs(gpuOut.asType(.float32) - cpuOut.asType(.float32)).max().item(Float.self) < tol)
    }
}
