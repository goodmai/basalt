import BasaltCore
import Foundation
import Metal
import MLX
import MLXLMCommon
import MLXNN
import Synchronization
import Testing
@testable import BasaltInference

private final class MockMemoryPressure: MemoryPressureSource, Sendable {
    private let state: Mutex<MemoryPressure>

    init(_ initial: MemoryPressure = .normal) {
        self.state = Mutex(initial)
    }

    func updatePressure(_ pressure: MemoryPressure) {
        state.withLock { $0 = pressure }
    }

    func sample() -> MemorySample {
        let p = state.withLock { $0 }
        return MemorySample(pressure: p, availableBytes: p == .normal ? 16_000_000_000 : 128_000_000)
    }
}

private final class MockClock: Sendable {
    private let state: Mutex<ContinuousClock.Instant>

    init(_ initial: ContinuousClock.Instant = ContinuousClock.now) {
        self.state = Mutex(initial)
    }

    func now() -> ContinuousClock.Instant {
        state.withLock { $0 }
    }

    func advance(by duration: Duration) {
        state.withLock { $0 = $0 + duration }
    }
}

@Suite("Strata-Metal Wave 2 (F11..F20)", .serialized)
struct StrataWave2Tests {
    @Test("F11: basalt_hsat saturation and isfinite MoE combine prevent inf * 0 = NaN")
    func f11SaturateAndIsFiniteCombine() {
        let raw = MLXArray([Float(100_000), Float(-90_000), Float(42.5), Float(-0.25), Float.infinity, -Float.infinity])
        let sat = BasaltMetalSubstrate.saturateFP16(raw)
        eval(sat)
        #expect(sat.dtype == .float16)
        let vals = sat.asArray(Float16.self)
        #expect(vals.allSatisfy { $0.isFinite })
        #expect(vals[0] == Float16(65504))
        #expect(vals[1] == Float16(-65504))
        #expect(vals[2] == Float16(42.5))
        #expect(vals[3] == Float16(-0.25))
        #expect(vals[4] == Float16(65504))
        #expect(vals[5] == Float16(-65504))

        let experts = MLXArray([
            Float.infinity, 2.0, 3.0, 4.0,
            Float(10.0), 20.0, 30.0, 40.0,
        ]).reshaped(1, 2, 4)
        let weights = MLXArray([Float(0.0), Float(0.5)]).reshaped(1, 2)
        let combined = MoEWeightedSumKernel.combine(expertOutputs: experts, weights: weights)
        let ref = MoEWeightedSumKernel.referenceCombine(expertOutputs: experts, weights: weights)
        eval(combined, ref)
        let cArr = combined.asArray(Float.self)
        let rArr = ref.asArray(Float.self)
        #expect(cArr.allSatisfy { $0.isFinite })
        #expect(abs(cArr[0] - 5.0) < 1e-5)
        #expect(abs(cArr[1] - 10.0) < 1e-5)
        #expect(cArr == rArr)

        let table = MLXArray([
            Float.nan, 1.0, 2.0, 3.0,
            4.0, 8.0, 12.0, 16.0,
        ]).reshaped(2, 4)
        let idx = MLXArray([Int32(0), Int32(1)]).reshaped(1, 2)
        let idxW = MLXArray([Float(0.0), Float(0.25)]).reshaped(1, 2)
        let idxCombined = MoEWeightedSumKernel.combineIndexed(expertTable: table, indices: idx, weights: idxW)
        eval(idxCombined)
        let iArr = idxCombined.asArray(Float.self)
        #expect(iArr.allSatisfy { $0.isFinite })
        #expect(abs(iArr[0] - 1.0) < 1e-5)
    }

    @Test("F11: UzuStagedMoEKernel FP16 SwiGLU saturates instead of producing inf * 0 = NaN")
    func f11UzuStagedMoEFP16Saturation() {
        let modelDim = 32
        let hiddenDim = 32
        let x = MLXArray.full([1, modelDim], values: MLXArray(Float16(256)))
        let gateW = MLXArray.full([1, hiddenDim, modelDim], values: MLXArray(Float16(2)))
        let upW = MLXArray.full([1, hiddenDim, modelDim], values: MLXArray(Float16(2)))
        let downW = MLXArray.zeros([1, modelDim, hiddenDim], dtype: .float16)
        let weights = UzuMoeDenseWeights(gateWeight: gateW, upWeight: upW, downWeight: downW)
        let routerLogits = MLXArray([Float(4.0)]).reshaped(1, 1)
        let cfg = UzuMoeRouterConfig(topK: 1, routingMode: .softmax, normTopkProb: true, weightScale: 1.0, chunkSize: 16)
        let plan = UzuStagedMoEKernel.bucketTokens(logits: routerLogits, config: cfg)
        let out = UzuStagedMoEKernel.stagedForwardDense(x, plan: plan, weights: weights)
        eval(out)
        #expect(out.dtype == .float16)
        let outArr = out.asArray(Float16.self)
        #expect(outArr.allSatisfy { $0.isFinite })
    }

    @Test("F12: Raon1MHCKernel fusedDownNormCombine (BF16 prefetch + MoE combine) and hy4FlashHCMixNorm parity",
          arguments: [false, true])
    func f12HyperConnectionFusedParity(combineMoE: Bool) {
        let (tCount, hc, hcLr, n, topK) = (2, 4, 4, 64, 2)
        let wDown = (MLXRandom.normal([hcLr, hc * n], key: MLXRandom.key(1201)) * 0.1).asType(.bfloat16)
        let wInject = (MLXRandom.normal([hc, hc * n], key: MLXRandom.key(1202)) * 0.1).asType(.bfloat16)
        let rIn = MLXRandom.normal([tCount, hc, n], key: MLXRandom.key(1203)).asType(.float32)
        let bo = MLXRandom.normal([tCount, n], key: MLXRandom.key(1204)).asType(.float32)
        let dPrev = MLXRandom.normal([tCount, hcLr + hc, hc], key: MLXRandom.key(1205)).asType(.float32)
        let normW = MLXRandom.uniform(0.5 ..< 1.5, [hc, n], key: MLXRandom.key(1206)).asType(.float32)
        let ye = MLXRandom.normal([tCount * topK, n], key: MLXRandom.key(1207)).asType(.float32)
        let plan = MLXArray((0 ..< (tCount * topK)).map { Int32(($0 * 3) % (tCount * topK)) }).reshaped(tCount, topK)
        let ysh = MLXRandom.normal([tCount, n], key: MLXRandom.key(1208)).asType(.float32)
        let sgv = MLXRandom.normal([tCount], key: MLXRandom.key(1209)).asType(.float32)

        let moeInputs = combineMoE
            ? Raon1HCMoECombineInputs(
                expertOutputs: ye, expertPlan: plan, sharedOutput: ysh, sharedGate: sgv, topK: topK)
            : nil
        let req = Raon1HCFusedDownRequest(
            weights: Raon1HCProjectionWeights(wDown: wDown, wInject: wInject, normW: normW),
            rIn: rIn, bo: bo, dPrev: dPrev, moeCombine: moeInputs)
        let got = Raon1MHCKernel.fusedDownNormCombine(req)
        let ref = Raon1MHCKernel.referenceFusedDownNormCombine(req)
        eval(got.d, got.rOut, got.rsOut, ref.d, ref.rOut, ref.rsOut)
        #expect(abs(got.rOut - ref.rOut).max().item(Float.self) < 1e-4)
        #expect(abs(got.rsOut - ref.rsOut).max().item(Float.self) < 1e-4)
        #expect(abs(got.d - ref.d).max().item(Float.self) < 1e-3)

        let mixes = MLXRandom.normal([tCount, 2 * hc], key: MLXRandom.key(1210)).asType(.float32)
        let scale = MLXArray([Float(0.25), Float(0.5)]).asType(.float32)
        let base = MLXRandom.normal([2 * hc], key: MLXRandom.key(1211)).asType(.float32)
        let nwMix = MLXRandom.uniform(0.5 ..< 1.5, [n], key: MLXRandom.key(1212)).asType(.float32)
        let mixReq = Raon1Hy4FlashMixNormRequest(
            x: rIn, mixes: mixes, scale: scale, base: base, normW: nwMix,
            config: Raon1Hy4FlashMixConfig(hcEps: 0.01, hcMag: 2.0, normEps: 1e-6, postGate: !combineMoE))
        let gotMix = Raon1MHCKernel.hy4FlashHCMixNorm(mixReq)
        let refMix = Raon1MHCKernel.referenceHy4FlashHCMixNorm(mixReq)
        eval(gotMix.preGates, gotMix.postGates, gotMix.cur, gotMix.normed, refMix.preGates, refMix.postGates, refMix.cur, refMix.normed)
        #expect(abs(gotMix.preGates - refMix.preGates).max().item(Float.self) < 1e-5)
        #expect(abs(gotMix.postGates - refMix.postGates).max().item(Float.self) < 1e-5)
        #expect(abs(gotMix.cur - refMix.cur).max().item(Float.self) < 1e-4)
        #expect(abs(gotMix.normed - refMix.normed).max().item(Float.self) < 1e-4)
    }

    @Test("F13: IQMetalKernels popcount sign-table elimination, half2 IQ4 LUT, and USE_CTAB toggle parity",
          arguments: [GGMLType.iq4NL, .iq4XS, .iq3S, .iq3XXS, .iq2S, .iq2XS, .iq2XXS, .iq1S, .iq1M], [false, true])
    func f13IQPopcountHalf2AndCtabParity(type: GGMLType, useConstantLUT: Bool) {
        let (outputs, inputs) = (24, 512)
        let blockCount = outputs * inputs / type.block.elements
        let bytes = GGUFKernelTests.blocks(type, count: blockCount, seed: UInt64(type.rawValue) &+ 713, scale: 0.005)
        let packed = GGUFKernelTests.packed(bytes, rows: outputs)
        let cpuWeight = GGUFKernelTests.dense(bytes, type, rows: outputs, columns: inputs)
        let x1 = (MLXRandom.normal([1, inputs], key: MLXRandom.key(1301)) * 0.25).asType(.float16)
        let x4 = (MLXRandom.normal([4, inputs], key: MLXRandom.key(1304)) * 0.25).asType(.float16)
        let ref1 = matmul(x1.asType(.float32), cpuWeight.T)
        let ref4 = matmul(x4.asType(.float32), cpuWeight.T)
        let got1 = IQMetalKernels.matvec(x1, packed, type: type, useConstantLUT: useConstantLUT)
        let got4 = IQMetalKernels.smallM(x4, packed, type: type, useConstantLUT: useConstantLUT)
        eval(got1, got4, ref1, ref4)
        #expect(GGUFKernelTests.relativeError(got1, ref1) <= 2e-3)
        #expect(GGUFKernelTests.relativeError(got4, ref4) <= 2e-3)
    }

    @Test("F13: TinyModel qwen3 parity with IQ4_NL and IQ2_XS (#228)")
    func f13TinyQwen3IQAdmission() throws {
        let model = try TinyModel.make(.qwen3)
        var entries: [String: GGUFNativeLoader.Entry] = [:]
        var packedWeights: [(String, MLXArray)] = []
        var denseWeights: [(String, MLXArray)] = []
        for (idx, (path, module)) in model.leafModules().flattened().enumerated() {
            guard let lin = module as? Linear else { continue }
            let (rows, cols) = (lin.weight.dim(0), lin.weight.dim(1))
            let type: GGMLType = (cols % 256 == 0) ? .iq2XS : .iq4NL
            guard cols % type.block.elements == 0 else { continue }
            let bytes = GGUFKernelTests.blocks(type, count: rows * cols / type.block.elements, seed: UInt64(idx + 90), scale: 0.002)
            entries[path] = GGUFNativeLoader.Entry(type: type.name, dtype: "\(lin.weight.dtype)")
            packedWeights.append((path + ".weight", GGUFKernelTests.packed(bytes, rows: rows)))
            denseWeights.append((path + ".weight", GGUFKernelTests.dense(bytes, type, rows: rows, columns: cols).asType(lin.weight.dtype)))
        }
        model.update(parameters: ModuleParameters.unflattened(denseWeights))
        eval(model)
        let prompt = MLXArray([Int32(1), Int32(4), Int32(7), Int32(11)]).reshaped(1, 4)
        let refLogits = model(prompt, cache: nil).asType(.float32)
        eval(refLogits)

        try GGUFNativeLoader.install(entries, in: model)
        try model.update(parameters: ModuleParameters.unflattened(packedWeights), verify: [.noUnusedKeys, .shapeMismatch])
        eval(model)
        let iqLogits = model(prompt, cache: nil).asType(.float32)
        eval(iqLogits)
        #expect(abs(iqLogits - refLogits).max().item(Float.self) <= 1.5e-2)
    }
}

extension StrataWave2Tests {
    @Test("F14: 4-elem/lane FWHT-128 and mixed-code S_K (S1.5..S8_K, E8P) MoE dispatch parity")
    func f14SKSuperblockAndFWHT128Parity() {
        let x = MLXRandom.normal([3, 256], key: MLXRandom.key(1401)).asType(.float32)
        let yGPU = BasaltMetalSubstrate.fwht128(x)
        let yCPU = BasaltMetalSubstrate.fwht128(x, useMetal: false)
        let yRoundTrip = BasaltMetalSubstrate.fwht128(yGPU)
        eval(yGPU, yCPU, yRoundTrip)
        #expect(abs(yGPU - yCPU).max().item(Float.self) < 1e-5)
        #expect(abs(yRoundTrip - x).max().item(Float.self) < 1e-5)

        let (modelDim, hiddenDim, numExperts, tokens, topK) = (256, 256, 4, 2, 2)
        let codePairs: [(SKCode, SKCode)] = [(.s1_5, .s4K), (.s2E8P, .s8K), (.s3K, .s6K), (.s2K, .s5K)]
        var expertData: [SKExpertWeightsInput] = []
        for e in 0 ..< numExperts {
            let gArr = (MLXRandom.normal([hiddenDim * modelDim], key: MLXRandom.key(UInt64(1410 + e))) * 0.1).asType(.float32)
            let uArr = (MLXRandom.normal([hiddenDim * modelDim], key: MLXRandom.key(UInt64(1420 + e))) * 0.1).asType(.float32)
            let dArr = (MLXRandom.normal([modelDim * hiddenDim], key: MLXRandom.key(UInt64(1430 + e))) * 0.1).asType(.float32)
            let sxd = MLXRandom.uniform(0.5 ..< 1.5, [hiddenDim], key: MLXRandom.key(UInt64(1440 + e))).asType(.float32)
            eval(gArr, uArr, dArr, sxd)
            expertData.append(SKExpertWeightsInput(
                gate: gArr.asArray(Float.self), up: uArr.asArray(Float.self), down: dArr.asArray(Float.self),
                sxd: sxd.asArray(Float.self), guCode: codePairs[e].0, dnCode: codePairs[e].1
            ))
        }
        let pack = SKMoEWeightsPack.pack(experts: expertData, modelDim: modelDim, hiddenDim: hiddenDim, hasSxd: true)
        let xIn = (MLXRandom.normal([tokens, modelDim], key: MLXRandom.key(1450)) * 0.25).asType(.float32)
        let eids = MLXArray([Int32(0), Int32(1), Int32(2), Int32(3)]).reshaped(tokens, topK)
        let ew = MLXArray([Float(0.6), Float(0.4), Float(0.3), Float(0.7)]).reshaped(tokens, topK)
        let req = SKMoERequest(
            x: xIn, expertIDs: eids, expertWeights: ew,
            weightsBlob: MLXArray(pack.blob), descriptors: pack.descriptors,
            geometry: SKMoEGeometry(modelDim: modelDim, hiddenDim: hiddenDim, hasSxd: true, applyFWHT128: true))
        let got = BasaltSKSuperblockMoEKernel.forward(req)
        let ref = BasaltSKSuperblockMoEKernel.referenceForward(req)
        eval(got, ref)
        #expect(abs(got - ref).max().item(Float.self) < 1e-4)
    }

    @Test("F15: Bitwise T-invariance across T=1 vs T=2..8 and REV_BUTTERFLY negative-control probe")
    func f15TInvarianceAndNegativeControlProbe() {
        let logitsAll = MLXRandom.normal([8, 64], key: MLXRandom.key(1501)).asType(.float32)
        let out8 = FusedMoERouterKernel.routeDeterministic(logitsAll, k: 4, deterministic: true)
        eval(out8.indices, out8.weights)
        let w8 = out8.weights.asArray(Float.self)
        let i8 = out8.indices.asArray(Int32.self)
        for row in 0 ..< 8 {
            let out1 = FusedMoERouterKernel.routeDeterministic(logitsAll[row ..< (row + 1)], k: 4, deterministic: true)
            eval(out1.indices, out1.weights)
            let w1 = out1.weights.asArray(Float.self)
            let i1 = out1.indices.asArray(Int32.self)
            for k in 0 ..< 4 {
                #expect(i1[k] == i8[row * 4 + k])
                #expect(w1[k].bitPattern == w8[row * 4 + k].bitPattern)
            }
        }

        let x = MLXRandom.normal([8, 256], key: MLXRandom.key(1502)).asType(.float32)
        let w = (MLXRandom.normal([32, 256], key: MLXRandom.key(1503)) * 0.1).asType(.float32)
        let (wq, sc, bi) = quantized(w, groupSize: 64, bits: 4)
        let aw = AffineQuantizedWeights(weight: wq, scales: sc, biases: bi, groupSize: 64, bits: 4)
        let q8 = VerifyGemmKernel.matmulQuantizedDeterministic(x, weights: aw, deterministic: true)
        let q1 = VerifyGemmKernel.matmulQuantizedDeterministic(x[0 ..< 1], weights: aw, deterministic: true)
        let d8 = VerifyGemmKernel.matmulDenseDeterministic(x, weight: w, deterministic: true)
        let d1 = VerifyGemmKernel.matmulDenseDeterministic(x[0 ..< 1], weight: w, deterministic: true)
        eval(q8, q1, d8, d1)
        let q1Bits = q1.asArray(Float.self).map(\.bitPattern)
        let q8Row0Bits = Array(q8.asArray(Float.self).prefix(32)).map(\.bitPattern)
        #expect(q1Bits == q8Row0Bits)
        let d1Bits = d1.asArray(Float.self).map(\.bitPattern)
        let d8Row0Bits = Array(d8.asArray(Float.self).prefix(32)).map(\.bitPattern)
        #expect(d1Bits == d8Row0Bits)

        let negVals = (0 ..< 256).map { i -> Float in
            let sign: Float = (i % 3 == 0) ? -1.0 : 1.0
            let scale: Float = (i % 32 == 0) ? 1000.0 : Float(i + 1) * 0.00137
            return sign * scale
        }
        let negX = MLXArray(negVals, [1, 256])
        let negW = MLXArray([Float](repeating: 1.0, count: 8 * 256), [8, 256])
        let fwd = VerifyGemmKernel.matmulDenseDeterministic(negX, weight: negW, deterministic: true, reverseButterflyProbe: false)
        let rev = VerifyGemmKernel.matmulDenseDeterministic(negX, weight: negW, deterministic: true, reverseButterflyProbe: true)
        eval(fwd, rev)
        let fwdBits = fwd.asArray(Float.self).map(\.bitPattern)
        let revBits = rev.asArray(Float.self).map(\.bitPattern)
        #expect(fwdBits != revBits)
    }

    @Test("F16: MetalResidencyKeepAlive pulses during idle window, pauses on VM pressure, and stops cleanly")
    func f16KeepAliveAndPressureAutoPause() async {
        let clock = MockClock()
        let pressure = MockMemoryPressure(.normal)
        let keepAlive = MetalResidencyKeepAlive(
            config: MetalKeepAliveConfig(pulseInterval: .milliseconds(250), windowDuration: .seconds(120)),
            pressureSource: pressure,
            now: { clock.now() }
        )
        let tracked = await keepAlive.trackNewBuffer(byteCount: 4096)
        #expect(tracked)

        #expect(await keepAlive.stepOnce() == false)
        clock.advance(by: .milliseconds(300))
        #expect(await keepAlive.stepOnce() == true)

        pressure.updatePressure(.warning)
        clock.advance(by: .milliseconds(300))
        #expect(await keepAlive.stepOnce() == false)

        pressure.updatePressure(.normal)
        clock.advance(by: .milliseconds(300))
        #expect(await keepAlive.stepOnce() == true)

        clock.advance(by: .seconds(125))
        #expect(await keepAlive.stepOnce() == false)

        let stats = await keepAlive.telemetry()
        #expect(stats.pulseCount == 2)
        #expect(stats.pausedByPressureCount == 1)
        #expect(stats.trackedBufferCount == 1)
        await keepAlive.stop()
    }
}

extension StrataWave2Tests {
    @Test("F17: Dual-MTLSharedEvent segmented graph executor with mid-graph cut and opt-in seg_fill")
    func f17DualEventSegmentedGraphAndFiller() async throws {
        let executor = try BasaltSegmentedMetalExecutor()
        let addSrc = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void add_one(device uint* buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
                if (gid < 4u) { buf[gid] += 1u; }
            }
            """
        let pso = try await executor.compilePipeline(source: addSrc, functionName: "add_one", threadsPerThreadgroup: 4)
        let buf = try await executor.makeBuffer(length: 16)
        let dispatches = (0 ..< 4).map { _ in
            SegmentedDispatchItem(
                pipeline: pso,
                buffers: [SegmentedBufferBinding(buffer: buf, index: 0)],
                grid: SIMD3(1, 1, 1),
                threadgroup: SIMD3(4, 1, 1),
                barrierBefore: true
            )
        }
        let observedCuts = Mutex<[Int]>([])
        let statsNoFill = try await executor.runSegmented(
            dispatches: dispatches, cuts: [1, 3], enableDVFSFiller: false
        ) { cutIdx in
            observedCuts.withLock { $0.append(cutIdx) }
        }
        #expect(observedCuts.withLock { $0 } == [0, 1])
        #expect(statsNoFill.cutCount == 2)
        #expect(statsNoFill.fillerSubmissions == 0)

        let raw1 = await executor.readBuffer(buf)!
        let ints1 = raw1.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        #expect(ints1 == [4, 4, 4, 4])

        let statsWithFill = try await executor.runSegmented(
            dispatches: dispatches, cuts: [2], enableDVFSFiller: true, fillerIterations: 200
        ) { _ in
            for _ in 0 ..< 8 { await Task.yield() }
        }
        #expect(statsWithFill.cutCount == 1)
        let raw2 = await executor.readBuffer(buf)!
        let ints2 = raw2.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        #expect(ints2 == [8, 8, 8, 8])
        let events = await executor.sharedEventCounters()
        #expect(events.gpuSignaled == 3 && events.cpuSignaled == 3)
        await executor.releaseAll()
    }
}

extension StrataWave2Tests {
    @Test("F18: BasaltIndirectMetalBridge indirect dispatch, MTLResidencySet untracked buffers, and ICB replay")
    func f18IndirectDispatchResidencyAndICB() async throws {
        let bridge = try BasaltIndirectMetalBridge()
        let enabled = try await bridge.enableResidencySet()
        #expect(enabled)

        let fillSrc = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void write_tg(device uint* out [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]]) {
                const uint idx = tg.x + tg.y;
                out[idx] = idx + 100u;
            }
            """
        let pso = try await bridge.compilePipeline(source: fillSrc, functionName: "write_tg", threadsPerThreadgroup: 1, supportICB: true)
        let descData = withUnsafeBytes(of: UInt32(3)) { Data($0) } + Data(count: 12)
        let descBuf = try await bridge.allocateBuffer(length: 16, untracked: true, initialData: descData)
        let indBuf = try await bridge.allocateBuffer(length: 16, untracked: true)
        let outBuf = try await bridge.allocateBuffer(length: 32, untracked: true)

        _ = try await bridge.writeMoEIndirectArgs(planDescBuffer: descBuf, indirectArgsBuffer: indBuf, blocksX: 1, maxUnits: 8)
        _ = try await bridge.dispatchIndirect([
            IndirectDispatchSpec(
                pipeline: pso,
                buffers: [IndirectBufferBinding(buffer: outBuf, index: 0)],
                indirectBuffer: indBuf,
                threadsPerThreadgroup: SIMD3(1, 1, 1)
            ),
        ])
        let outBytes = await bridge.readBuffer(outBuf)!
        let outWords = outBytes.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        #expect(Array(outWords.prefix(5)) == [100, 101, 102, 0, 0])

        let icbBuf = try await bridge.allocateBuffer(length: 32, untracked: true)
        let icb = try await bridge.buildICB(commands: [
            ICBCommandSpec(
                pipeline: pso,
                buffers: [IndirectBufferBinding(buffer: icbBuf, index: 0)],
                threadgroupsPerGrid: SIMD3(4, 1, 1),
                threadsPerThreadgroup: SIMD3(1, 1, 1),
                barrierAfter: true
            ),
        ])
        _ = try await bridge.replayICB(icb, repetitions: 2)
        let icbBytes = await bridge.readBuffer(icbBuf)!
        let icbWords = icbBytes.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        #expect(Array(icbWords.prefix(4)) == [100, 101, 102, 103])
        let status = await bridge.status()
        #expect(status.residencySetEnabled)
        #expect(status.untrackedAllocationCount == 4)
        await bridge.disableResidencySet()
    }

    @Test("F19: OverlappingMetalBufferSet mmap chunk wrapping and PagedExpertArena 4-chunk MoE dispatch")
    func f19OverlappingBufferSetAndPagedExpertArena() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let totalBytes = 163_840
        let tmpURL = FileManager.default.temporaryDirectory.appending(path: "strata_w2_overlap_\(UUID().uuidString).bin")
        var pattern = [UInt8](repeating: 0, count: totalBytes)
        for i in 0 ..< totalBytes { pattern[i] = UInt8((i / 4096) & 0xFF) }
        try Data(pattern).write(to: tmpURL)
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let overlapSet = try OverlappingMetalBufferSet(
            device: device, mappingFileAt: tmpURL, maxTensorSpanBytes: 16_384, chunkLimitBytes: 65_536)
        #expect(overlapSet.layout.chunks.count >= 3)
        let maybeLoc = overlapSet.resolve(offset: 49_152, byteLength: 16_384)
        let loc = try #require(maybeLoc)
        let ptr = loc.buffer.contents().advanced(by: loc.offset).bindMemory(to: UInt8.self, capacity: 16_384)
        #expect(ptr[0] == UInt8((49_152 / 4096) & 0xFF))
        #expect(ptr[16_383] == UInt8(((49_152 + 16_383) / 4096) & 0xFF))

        let (numExperts, outF, inF, gs) = (4, 32, 32, 16)
        let wFloat = (MLXRandom.normal([numExperts * outF, inF], key: MLXRandom.key(1901)) * 0.25).asType(.float32)
        let (codes2D, scales2D) = LAMQMetal4DenseAndMoEKernels.packU4B8(wFloat, groupSize: gs)
        eval(codes2D, scales2D)
        let codeWordsPerExpert = outF * (inF / 8)
        let scaleCountPerExpert = outF * (inF / gs)

        let arena = try PagedExpertArena(device: device, expertCount: numExperts, pagesPerChunk: 2, chunkCount: 4)
        let codesHost = codes2D.reshaped(-1).asArray(UInt32.self)
        for e in 0 ..< numExperts {
            let slice = Array(codesHost[(e * codeWordsPerExpert) ..< ((e + 1) * codeWordsPerExpert)])
            let bytes = slice.withUnsafeBytes { Array($0) }
            arena.writeExpertBytes(expert: e, chunk: e % 4, page16k: e / 4, bytes: bytes)
        }
        let x = (MLXRandom.normal([2, inF], key: MLXRandom.key(1902)) * 0.5).asType(.float16)
        let eids = MLXArray([Int32(0), Int32(3)])
        let kf = MLXArray([UInt32](repeating: LAMQStageFormat.u4b8.rawValue, count: numExperts))
        let co = MLXArray((0 ..< numExperts).map { UInt64($0 * codeWordsPerExpert) })
        let so = MLXArray((0 ..< numExperts).map { UInt64($0 * scaleCountPerExpert) })
        let lo = MLXArray([UInt64](repeating: 0, count: numExperts))
        let weights = LAMQDenseWeights(codes: codes2D.reshaped(-1), scales: scales2D.reshaped(-1), luts: MLXArray.zeros([8], dtype: .float16), groupSize: gs)
        let req = LAMQUnifiedMoERequest(
            x: x, expertIndices: eids, weights: weights,
            expertMap: LAMQMoEExpertMap(formatIDs: kf, codeOffsets: co, scaleOffsets: so, lutOffsets: lo),
            geometry: LAMQMoEGeometry(outFeatures: outF, inFeatures: inF))

        let pagedOut = LAMQMetal4DenseAndMoEKernels.unifiedMoEForwardPagedArena(
            req, arenaChunks: arena.chunkMLXArrays(), smap: arena.smapMLXArray(), pagedArena: true)
        let refOut = LAMQMetal4DenseAndMoEKernels.referenceUnifiedMoE(req)
        eval(pagedOut, refOut)
        #expect(abs(pagedOut - refOut).max().item(Float.self) < 1e-2)
    }

    @Test("F20: BasaltMetalSafety assertFits (#2323), spinThenWait, slc_touch, and PROBE_RANGE telemetry")
    func f20DispatchSafetySpinWaitSLCTouchAndRangeProbe() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let lib = try BasaltMetalSafety.compileSafeLibrary(device: device, source: BasaltSLCTouch.mslSource)
        let fn = try #require(lib.makeFunction(name: "basalt_slc_touch"))
        let pso = try device.makeComputePipelineState(function: fn)
        try BasaltMetalSafety.assertFits(pso: pso, threads: 256, context: "valid")
        let tooMany = pso.maxTotalThreadsPerThreadgroup + 1
        #expect(throws: BasaltMetalDispatchError.self) {
            try BasaltMetalSafety.assertFits(pso: pso, threads: tooMany, context: "oversized")
        }

        let gpuSec = MetalKernelBenchRunner.runSpinWaitNoOpBench(iterations: 2)
        #expect(gpuSec != nil && (gpuSec ?? -1) >= 0)

        let arr = MLXRandom.normal([64, 64], key: MLXRandom.key(2001)).asType(.float32)
        let sink = BasaltSLCTouch.warm(arr)
        eval(sink)
        #expect(sink.dtype == .uint32)

        let (outF, inF, gs) = (32, 64, 16)
        let w = (MLXRandom.normal([outF, inF], key: MLXRandom.key(2002)) * 0.5).asType(.float32)
        let (codes, scales) = LAMQMetal4DenseAndMoEKernels.packU4B8(w, groupSize: gs)
        let x = (MLXRandom.normal([2, inF], key: MLXRandom.key(2003)) * 1.5).asType(.float16)
        let req = LAMQDenseStageRequest(
            x: x,
            weights: LAMQDenseWeights(codes: codes, scales: scales, luts: MLXArray.zeros([8], dtype: .float16), groupSize: gs),
            slices: [LAMQDenseStageSlice(format: .u4b8, rows: outF)],
            inFeatures: inF, totalOut: outF)
        let probed = LAMQMetal4DenseAndMoEKernels.denseStageWithRangeProbe(req, probeRange: true)
        let ref = LAMQMetal4DenseAndMoEKernels.referenceDenseStage(req)
        eval(probed.output, ref, x)
        #expect(abs(probed.output - ref).max().item(Float.self) < 2e-2)
        let trueMaxX = abs(x.asType(.float32)).max().item(Float.self)
        #expect(abs(probed.maxAbsActivation - trueMaxX) < 1e-2)
        #expect(probed.maxAbsWeight > 0)
    }
}
