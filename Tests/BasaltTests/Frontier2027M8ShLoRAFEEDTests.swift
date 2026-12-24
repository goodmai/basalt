import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private func makeDeterministicFloats(count: Int, seed: Int, scale: Float = 0.25) -> [Float] {
    (0 ..< count).map { idx in
        let raw = ((idx * 37 + seed * 17 + 11) % 53) - 26
        return Float(raw) * (scale / 13.0)
    }
}

private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
    zip(lhs, rhs).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
}

private func maxAbsDiffDouble(_ lhs: [Float], _ rhs: [Double]) -> Double {
    zip(lhs, rhs).reduce(0.0) { max($0, abs(Double($1.0) - $1.1)) }
}

@Suite("Frontier 2027 M8 ShLoRA and FEED Pure Core Tests")
struct Frontier2027M8ShLoRAFEEDCoreTests {
    @Test("ShLoRACore checkedMul, effectiveScale, and resolveLayout enforce overflow and dimension guards")
    func shLoRALayoutOverflowAndScale() throws {
        #expect(try ShLoRACore.checkedMul(6, 7, label: "ok") == 42)
        #expect(throws: ShLoRAFEEDError.dimensionOverflow(label: "boom")) {
            _ = try ShLoRACore.checkedMul(Int.max, 2, label: "boom")
        }
        #expect(throws: ShLoRAFEEDError.invalidDimensions(label: "neg", values: [-1, 4])) {
            _ = try ShLoRACore.checkedMul(-1, 4, label: "neg")
        }
        #expect(abs(try ShLoRACore.effectiveScale(alpha: 12.0, rank: 8) - 1.5) < 1e-12)
        #expect(abs(try ShLoRACore.effectiveScale(alpha: 12.0, rank: 8, overrideScale: 0.75) - 0.75) < 1e-12)
        #expect(throws: ShLoRAFEEDError.nonFiniteInput(label: "alpha", index: 0)) {
            _ = try ShLoRACore.effectiveScale(alpha: .infinity, rank: 4)
        }
        #expect(throws: ShLoRAFEEDError.nonFiniteInput(label: "overrideScale", index: 0)) {
            _ = try ShLoRACore.effectiveScale(alpha: 1.0, rank: 4, overrideScale: .nan)
        }
        let bad = ShLoRAConfig(numAdapters: -1, rank: 4, inDim: 8, outDim: 8)
        #expect(throws: ShLoRAFEEDError.invalidDimensions(label: "ShLoRAConfig", values: [-1, 4, 8, 8])) {
            _ = try ShLoRACore.resolveLayout(config: bad, tokenCount: 2)
        }
        let overflowCfg = ShLoRAConfig(numAdapters: Int.max, rank: 2, inDim: 2, outDim: 2)
        #expect(throws: ShLoRAFEEDError.dimensionOverflow(label: "a")) {
            _ = try ShLoRACore.resolveLayout(config: overflowCfg, tokenCount: 1)
        }
    }

    @Test("ShLoRACore validateForward, FP64 referenceForward, -1 zero delta, and adapter consolidation")
    func shLoRAReferenceValidationAndConsolidation() throws {
        let cfg = ShLoRAConfig(numAdapters: 3, rank: 2, inDim: 4, outDim: 3, alpha: 4.0)
        let x = makeDeterministicFloats(count: 4 * 4, seed: 3, scale: 0.5)
        let a = makeDeterministicFloats(count: 3 * 2 * 4, seed: 5, scale: 0.4)
        let b = makeDeterministicFloats(count: 3 * 3 * 2, seed: 7, scale: 0.4)
        let base = makeDeterministicFloats(count: 4 * 3, seed: 11, scale: 1.0)
        let tenants: [Int32] = [2, -1, 0, 2]

        var input = ShLoRAForwardInput(config: cfg, x: x, a: a, b: b, tenantIndices: tenants)
        let deltaOnly = try ShLoRACore.referenceForward(input)
        #expect(deltaOnly[3 ..< 6].allSatisfy { $0 == 0.0 })

        input.base = base
        let withBase = try ShLoRACore.referenceForward(input)
        for o in 0 ..< 3 {
            #expect(withBase[3 + o] == Double(base[3 + o]))
        }
        for i in 0 ..< withBase.count {
            #expect(abs(withBase[i] - (Double(base[i]) + deltaOnly[i])) < 1e-12)
        }

        input.adapterScales = [0.25, 0.5, 3.0]
        let customScaled = try ShLoRACore.referenceForward(input)
        #expect(abs(customScaled[0] - (Double(base[0]) + deltaOnly[0] * 1.5)) < 1e-12)

        let groups = try ShLoRACore.planAdapterConsolidation(tenantIndices: tenants, numAdapters: 3)
        #expect(groups == [
            ShLoRAAdapterGroup(adapterIndex: 0, tokenPositions: [2]),
            ShLoRAAdapterGroup(adapterIndex: 2, tokenPositions: [0, 3]),
        ])

        var badTenant = ShLoRAForwardInput(config: cfg, x: x, a: a, b: b, tenantIndices: [0, 3, -1, 0])
        #expect(throws: ShLoRAFEEDError.invalidTenantIndex(position: 1, tenant: 3, numAdapters: 3)) {
            _ = try ShLoRACore.validateForward(badTenant)
        }
        badTenant.tenantIndices = [0, -2, -1, 0]
        #expect(throws: ShLoRAFEEDError.invalidTenantIndex(position: 1, tenant: -2, numAdapters: 3)) {
            _ = try ShLoRACore.validateForward(badTenant)
        }
        var nanInput = ShLoRAForwardInput(config: cfg, x: x, a: a, b: b, tenantIndices: tenants)
        nanInput.x[2] = .nan
        #expect(throws: ShLoRAFEEDError.nonFiniteInput(label: "x", index: 2)) {
            _ = try ShLoRACore.validateForward(nanInput)
        }
        var badCount = ShLoRAForwardInput(config: cfg, x: Array(x.dropLast()), a: a, b: b, tenantIndices: tenants)
        #expect(throws: ShLoRAFEEDError.countMismatch(label: "x", expected: 16, actual: 15)) {
            _ = try ShLoRACore.validateForward(badCount)
        }
        badCount.x = x
        badCount.adapterScales = [1.0, .infinity, 1.0]
        #expect(throws: ShLoRAFEEDError.nonFiniteInput(label: "adapterScales", index: 1)) {
            _ = try ShLoRACore.validateForward(badCount)
        }
    }

    @Test("FEEDCalibrationCore smooth shrinkage is strictly monotonic and rejects invalid inputs")
    func feedShrinkagePriorAndNormalization() throws {
        let cfg = FEEDCalibrationConfig(minRoutedTokens: 4, priorStrength: 1.5, damping: 0.02, bits: 3, groupSize: 32)
        let zero = try FEEDCalibrationCore.blendRatio(routedCount: 0, config: cfg)
        #expect(zero.observedWeight == 0.0 && zero.priorWeight == 1.0 && zero.usedRouterFallback)

        var prevObs = zero.observedWeight
        for count in [1, 3, 4, 12, 32, 128] {
            let blend = try FEEDCalibrationCore.blendRatio(routedCount: count, config: cfg)
            let expected = Double(count) / (Double(count) + 1.5 * 4.0)
            #expect(abs(blend.observedWeight - expected) < 1e-12)
            #expect(abs((blend.observedWeight + blend.priorWeight) - 1.0) < 1e-12)
            #expect(blend.observedWeight > prevObs && !blend.usedRouterFallback)
            prevObs = blend.observedWeight
        }

        let noPrior = FEEDCalibrationConfig(minRoutedTokens: 4, priorStrength: 0.0)
        #expect(try FEEDCalibrationCore.blendRatio(routedCount: 1, config: noPrior).observedWeight == 1.0)

        #expect(throws: ShLoRAFEEDError.invalidDimensions(label: "routedCount", values: [-1])) {
            _ = try FEEDCalibrationCore.blendRatio(routedCount: -1, config: cfg)
        }
        #expect(throws: ShLoRAFEEDError.invalidConfig(reason: "priorStrength must be finite and >= 0")) {
            _ = try FEEDCalibrationCore.blendRatio(routedCount: 2, config: FEEDCalibrationConfig(priorStrength: -0.1))
        }
        #expect(throws: ShLoRAFEEDError.invalidQuantization(bits: 5, groupSize: 32, columns: 64)) {
            try FEEDCalibrationConfig(bits: 5, groupSize: 32).validate(columns: 64)
        }
        #expect(throws: ShLoRAFEEDError.invalidQuantization(bits: 3, groupSize: 32, columns: 48)) {
            try FEEDCalibrationConfig(bits: 3, groupSize: 32).validate(columns: 48)
        }

        let extracted = try FEEDCalibrationCore.routerPriorWeights(
            probabilities: [0.1, 0.9, 0.4, 0.6, 0.7, 0.3],
            numExperts: 2,
            expertIndex: 1
        )
        #expect(extracted == [0.9, 0.6, 0.3])
        #expect(throws: ShLoRAFEEDError.negativeValue(label: "probabilities", index: 1)) {
            _ = try FEEDCalibrationCore.routerPriorWeights(probabilities: [0.5, -0.1], numExperts: 2, expertIndex: 1)
        }
        #expect(throws: ShLoRAFEEDError.nonFiniteInput(label: "probabilities", index: 0)) {
            _ = try FEEDCalibrationCore.routerPriorWeights(probabilities: [.nan, 0.2], numExperts: 2, expertIndex: 0)
        }

        let norm = try FEEDCalibrationCore.normalizeGatingWeights([1.0, 3.0])
        #expect(abs(norm[0] - 0.25) < 1e-12 && abs(norm[1] - 0.75) < 1e-12)
        let uniform = try FEEDCalibrationCore.normalizeGatingWeights([0.0, 0.0])
        #expect(uniform == [0.5, 0.5])
        #expect(try FEEDCalibrationCore.normalizeGatingWeights([]).isEmpty)
        #expect(throws: ShLoRAFEEDError.negativeValue(label: "gatingWeights", index: 0)) {
            _ = try FEEDCalibrationCore.normalizeGatingWeights([-0.5, 1.0])
        }
    }
}

@Suite("Frontier 2027 M8 ShLoRA Metal Kernel Parity Tests", .serialized)
struct Frontier2027M8ShLoRAMetalTests {
    @Test("ShLoRA fused Metal matches stock MLX and FP64 CPU across T, M, r, D_out, base, and -1")
    func fusedMetalSweepMatchesStockAndFP64() throws {
        let dIn = 24
        for t in [1, 7] {
            for m in [3, 10] {
                for r in [1, 8, 16, 64] {
                    let dOut = [19, 32, 64][(t + m + r) % 3]
                    let xHost = makeDeterministicFloats(count: t * dIn, seed: t + m, scale: 0.3)
                    let aHost = makeDeterministicFloats(count: m * r * dIn, seed: r + 1, scale: 0.2)
                    let bHost = makeDeterministicFloats(count: m * dOut * r, seed: dOut + 2, scale: 0.2)
                    let baseHost = makeDeterministicFloats(count: t * dOut, seed: m + dOut, scale: 0.4)
                    let tenants: [Int32] = (0 ..< t).map { idx in
                        idx == (t - 1) ? ShLoRACore.noAdapterIndex : Int32(idx % m)
                    }
                    let cfg = ShLoRAConfig(numAdapters: m, rank: r, inDim: dIn, outDim: dOut, alpha: 4.0)
                    let fp64 = try ShLoRACore.referenceForward(
                        ShLoRAForwardInput(config: cfg, x: xHost, a: aHost, b: bHost, tenantIndices: tenants, base: baseHost)
                    )
                    let fp64NoBase = try ShLoRACore.referenceForward(
                        ShLoRAForwardInput(config: cfg, x: xHost, a: aHost, b: bHost, tenantIndices: tenants)
                    )
                    let req = ShLoRAForwardRequest(
                        x: MLXArray(xHost, [t, dIn]),
                        weights: ShLoRAWeights(a: MLXArray(aHost, [m, r, dIn]), b: MLXArray(bHost, [m, dOut, r]), alpha: 4.0),
                        tenantIndices: MLXArray(tenants),
                        base: MLXArray(baseHost, [t, dOut]),
                        useMetal: true
                    )
                    let fused = try ShLoRAMetalKernel.forward(req)
                    let stock = try ShLoRAMetalKernel.referenceForward(req)
                    let reqNoBase = ShLoRAForwardRequest(
                        x: req.x, weights: req.weights, tenantIndices: req.tenantIndices, base: nil, useMetal: true
                    )
                    let fusedNoBase = try ShLoRAMetalKernel.forward(reqNoBase)
                    eval(fused, stock, fusedNoBase)
                    let fArr = fused.asArray(Float.self)
                    let sArr = stock.asArray(Float.self)
                    let nbArr = fusedNoBase.asArray(Float.self)
                    #expect(maxAbsDiff(fArr, sArr) <= 1e-5)
                    #expect(maxAbsDiffDouble(fArr, fp64) <= 1e-5)
                    #expect(maxAbsDiffDouble(nbArr, fp64NoBase) <= 1e-5)
                    let tailStart = (t - 1) * dOut
                    #expect(nbArr[tailStart ..< (tailStart + dOut)].allSatisfy { $0 == 0.0 })
                }
            }
        }
    }

    @Test("ShLoRA handles r=72 fallback and <8-element constant address space buffers")
    func fallbackAndConstantSpaceBuffers() throws {
        let (t, m, r, dIn, dOut) = (5, 3, 72, 16, 19)
        let xHost = makeDeterministicFloats(count: t * dIn, seed: 21, scale: 0.25)
        let aHost = makeDeterministicFloats(count: m * r * dIn, seed: 23, scale: 0.15)
        let bHost = makeDeterministicFloats(count: m * dOut * r, seed: 29, scale: 0.15)
        let tenants: [Int32] = [0, -1, 2, 1, 2]
        let cfg = ShLoRAConfig(numAdapters: m, rank: r, inDim: dIn, outDim: dOut, alpha: 8.0)
        let fp64Fallback = try ShLoRACore.referenceForward(
            ShLoRAForwardInput(config: cfg, x: xHost, a: aHost, b: bHost, tenantIndices: tenants)
        )
        let req72 = ShLoRAForwardRequest(
            x: MLXArray(xHost, [t, dIn]),
            weights: ShLoRAWeights(a: MLXArray(aHost, [m, r, dIn]), b: MLXArray(bHost, [m, dOut, r]), alpha: 8.0),
            tenantIndices: MLXArray(tenants)
        )
        let out72 = try ShLoRAMetalKernel.forward(req72)
        eval(out72)
        #expect(maxAbsDiffDouble(out72.asArray(Float.self), fp64Fallback) <= 1e-5)

        let tinyX = makeDeterministicFloats(count: 4, seed: 31, scale: 0.4)
        let tinyA = makeDeterministicFloats(count: 2 * 2 * 4, seed: 37, scale: 0.3)
        let tinyB = makeDeterministicFloats(count: 2 * 3 * 2, seed: 41, scale: 0.3)
        let tinyScales: [Float] = [0.75, 1.25]
        let tinyReq = ShLoRAForwardRequest(
            x: MLXArray(tinyX, [1, 4]),
            weights: ShLoRAWeights(a: MLXArray(tinyA, [2, 2, 4]), b: MLXArray(tinyB, [2, 3, 2]), scales: MLXArray(tinyScales)),
            tenantIndices: MLXArray([Int32(1)])
        )
        let tinyOut = try ShLoRAMetalKernel.forward(tinyReq)
        let tinyStock = try ShLoRAMetalKernel.referenceForward(tinyReq)
        eval(tinyOut, tinyStock)
        #expect(maxAbsDiff(tinyOut.asArray(Float.self), tinyStock.asArray(Float.self)) <= 1e-5)
    }

    @Test("ShLoRA matches stock MLX on non-contiguous slices, useMetal=false, and FP32/FP16/BF16 dtypes")
    func nonContiguousSlicesAndDTypeMatrix() throws {
        let (t, m, dIn, dOut) = (5, 3, 16, 19)
        let xHost = makeDeterministicFloats(count: t * dIn, seed: 21, scale: 0.25)
        let aHost = makeDeterministicFloats(count: m * 72 * dIn, seed: 23, scale: 0.15)
        let bHost = makeDeterministicFloats(count: m * dOut * 72, seed: 29, scale: 0.15)
        let xT = MLXArray(xHost, [dIn, t]).transposed(1, 0)
        let aT = MLXArray(aHost, [m, dIn, 72]).transposed(0, 2, 1)[0..., 0 ..< 8, 0...]
        let bT = MLXArray(bHost, [m, 72, dOut]).transposed(0, 2, 1)[0..., 0 ..< dOut, 0 ..< 8]
        let baseT = MLXArray(makeDeterministicFloats(count: dOut * t, seed: 43, scale: 0.3), [dOut, t]).transposed(1, 0)
        let strideIdx = MLXArray([Int32(0), 99, -1, 99, 2, 99, 1, 99, 0, 99])[.stride(by: 2)]
        let stridedWeights = ShLoRAWeights(a: aT, b: bT, alpha: 4.0)
        let stridedReq = ShLoRAForwardRequest(x: xT, weights: stridedWeights, tenantIndices: strideIdx, base: baseT)
        let stridedMetal = try ShLoRAMetalKernel.forward(stridedReq)
        let stridedCPU = try ShLoRAMetalKernel.forward(
            ShLoRAForwardRequest(x: xT, weights: stridedWeights, tenantIndices: strideIdx, base: baseT, useMetal: false)
        )
        eval(stridedMetal, stridedCPU)
        #expect(maxAbsDiff(stridedMetal.asArray(Float.self), stridedCPU.asArray(Float.self)) <= 1e-5)

        for (dtype, tol): (DType, Float) in [(.float32, 1e-5), (.float16, 1e-2), (.bfloat16, 2e-2)] {
            let dReq = ShLoRAForwardRequest(
                x: xT.asType(dtype),
                weights: ShLoRAWeights(a: aT.asType(dtype), b: bT.asType(dtype), alpha: 4.0),
                tenantIndices: strideIdx,
                base: nil
            )
            let dMetal = try ShLoRAMetalKernel.forward(dReq)
            let dRef = try ShLoRAMetalKernel.referenceForward(dReq)
            eval(dMetal, dRef)
            #expect(dMetal.dtype == dtype)
            let got = dMetal.asType(.float32).asArray(Float.self)
            let exp = dRef.asType(.float32).asArray(Float.self)
            #expect(maxAbsDiff(got, exp) <= tol)
            #expect(got[dOut ..< (2 * dOut)].allSatisfy { $0 == 0.0 })
        }
    }
}

@Suite("Frontier 2027 M8 ShLoRA TinyModel Parity and TenantPlan Tests", .serialized)
struct Frontier2027M8ShLoRATinyModelTests {
    private final class ShLoRARouterTapProbe: ForwardProbe {
        private(set) var routerLogitsByLayer: [Int: MLXArray] = [:]
        func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
        func attentionWeights(layer: Int, _ weights: MLXArray) {}
        func wantsAttention(layer: Int) -> Bool { false }
        func headMask(layer: Int) -> MLXArray? { nil }
        func routerLogits(layer: Int, _ logits: MLXArray) { routerLogitsByLayer[layer] = logits }
        func expertMask(layer: Int) -> MLXArray? { nil }
    }

    private final class ShLoRAAdaptedLinear: Linear {
        let shWeights: ShLoRAWeights
        let tenants: [Int32]
        let useStock: Bool
        private(set) var lastOutput: MLXArray?
        private(set) var lastError: ShLoRAFEEDError?

        init(base: Linear, shWeights: ShLoRAWeights, tenants: [Int32], useStock: Bool) {
            self.shWeights = shWeights
            self.tenants = tenants
            self.useStock = useStock
            super.init(weight: base.weight, bias: base.bias)
        }

        override func callAsFunction(_ x: MLXArray) -> MLXArray {
            let baseOut = super.callAsFunction(x)
            let flatX = x.reshaped(-1, x.dim(-1))
            let flatBase = baseOut.reshaped(-1, baseOut.dim(-1))
            let idx = MLXArray((0 ..< flatX.dim(0)).map { tenants[$0 % tenants.count] })
            let req = ShLoRAForwardRequest(
                x: flatX, weights: shWeights, tenantIndices: idx, base: flatBase,
                useMetal: !useStock, requireMetal: !useStock
            )
            do {
                let adapted = try useStock ? ShLoRAMetalKernel.referenceForward(req) : ShLoRAMetalKernel.forward(req)
                let shaped = adapted.reshaped(baseOut.shape)
                lastOutput = shaped
                return shaped
            } catch {
                lastError = error
                return baseOut
            }
        }
    }

    private struct AdaptedRunSpec {
        let model: any LanguageModel
        let module: Module
        let path: String
        let base: Linear
        let weights: ShLoRAWeights
        let tenants: [Int32]
        let tokens: MLXArray
    }

    private func runAdaptedForward(
        _ spec: AdaptedRunSpec,
        useStock: Bool
    ) throws -> (logits: MLXArray, layerOut: MLXArray, routerLogits: [Int: MLXArray]) {
        let wrap = ShLoRAAdaptedLinear(base: spec.base, shWeights: spec.weights, tenants: spec.tenants, useStock: useStock)
        PALNGSupport.applyUpdates(in: spec.module, updates: [(spec.path, wrap)])
        let probe = ShLoRARouterTapProbe()
        let logits = (spec.model as? LLaDA2MoEModel)?.forwardWithProbe(spec.tokens, cache: nil, probe: probe)
            ?? spec.model(LMInput.Text(tokens: spec.tokens), cache: nil, state: nil).logits
        let layerOut = try #require(wrap.lastOutput)
        eval(logits, layerOut)
        #expect(wrap.lastError == nil)
        PALNGSupport.applyUpdates(in: spec.module, updates: [(spec.path, spec.base)])
        return (logits, layerOut, probe.routerLogitsByLayer)
    }

    private static func topKExpertIDs(_ logits: MLXArray, k: Int = 2) -> [[Int]] {
        let rows = logits.dim(0) * (logits.ndim == 3 ? logits.dim(1) : 1)
        let cols = logits.dim(-1)
        let flat = logits.asType(.float32).asArray(Float.self)
        let take = min(k, cols)
        return (0 ..< rows).map { row in
            let base = row * cols
            return Array((0 ..< cols).sorted { l, r in
                flat[base + l] != flat[base + r] ? flat[base + l] > flat[base + r] : l < r
            }.prefix(take))
        }
    }

    private struct ParityCheckContext {
        let family: TinyModel.Family
        let isGate: Bool
        let baseline: MLXArray
        let fused: (logits: MLXArray, layerOut: MLXArray, routerLogits: [Int: MLXArray])
        let stock: (logits: MLXArray, layerOut: MLXArray, routerLogits: [Int: MLXArray])
        let dtype: DType
    }

    private func assertParityMatch(_ ctx: ParityCheckContext) throws {
        #expect(maxAbsDiff(ctx.stock.logits.asType(.float32).asArray(Float.self), ctx.baseline.asType(.float32).asArray(Float.self)) > 1e-4)
        if ctx.isGate { #expect(Self.topKExpertIDs(ctx.fused.layerOut) == Self.topKExpertIDs(ctx.stock.layerOut)) }
        if ctx.family == .llada2Moe {
            #expect(!ctx.fused.routerLogits.isEmpty)
            for (layer, fRouter) in ctx.fused.routerLogits {
                let sRouter = try #require(ctx.stock.routerLogits[layer])
                eval(fRouter, sRouter)
                #expect(Self.topKExpertIDs(fRouter) == Self.topKExpertIDs(sRouter))
            }
        }
        #expect(ctx.fused.logits.argMax(axis: -1).asArray(Int32.self) == ctx.stock.logits.argMax(axis: -1).asArray(Int32.self))
        let tol: Float = ctx.dtype == .float32 ? 1e-4 : 2e-2
        #expect(maxAbsDiff(ctx.fused.logits.asType(.float32).asArray(Float.self), ctx.stock.logits.asType(.float32).asArray(Float.self)) <= tol)
    }

    private func assertFamilyParity(_ family: TinyModel.Family, heldOut: MLXArray) throws {
        let model = try TinyModel.make(family)
        let module = model as Module
        module.train(false)
        let baseline = model(LMInput.Text(tokens: heldOut), cache: nil, state: nil).logits
        eval(baseline)
        let named = module.namedModules()
        let gateMatch = named.first { $0.0.hasSuffix(".mlp.gate") && $0.1 is Linear }
        let fallbackMatch = named.first { $0.1 is Linear && !($0.1 is any Quantized) }
        let picked = try #require(gateMatch ?? fallbackMatch)
        let isGate = picked.0.hasSuffix(".mlp.gate")
        if family == .qwen35Moe || family == .qwen3Moe { #expect(isGate) }
        let baseLinear = try #require(picked.1 as? Linear)
        let (dOut, dIn) = baseLinear.shape; let m = 4; let r = min(4, min(dIn, dOut))
        let shWeights = ShLoRAWeights(
            a: MLXRandom.normal([m, r, dIn], scale: 0.15, key: MLXRandom.key(17222)).asType(baseLinear.weight.dtype),
            b: MLXRandom.normal([m, dOut, r], scale: 0.15, key: MLXRandom.key(17223)).asType(baseLinear.weight.dtype),
            alpha: 4.0
        )
        let spec = AdaptedRunSpec(model: model, module: module, path: picked.0, base: baseLinear, weights: shWeights, tenants: [0, -1, Int32(m - 1), 1], tokens: heldOut)
        let fused = try runAdaptedForward(spec, useStock: false)
        let stock = try runAdaptedForward(spec, useStock: true)
        try assertParityMatch(ParityCheckContext(family: family, isGate: isGate, baseline: baseline, fused: fused, stock: stock, dtype: baseLinear.weight.dtype))
    }

    @Test("ShLoRA matches stock MLX in adapted TinyModels: top-2 router IDs on qwen35Moe/qwen3Moe/llada2Moe, logits and tokens on deepseekV3")
    func tinyModelMoEParityAndBoundaryGuards() throws {
        let heldOut = MLXArray([Int32(7), 19, 43, 88], [1, 4])
        for family in [TinyModel.Family.qwen35Moe, .qwen3Moe, .llada2Moe, .deepseekV3] {
            try assertFamilyParity(family, heldOut: heldOut)
        }
    }
}

@Suite("Frontier 2027 M8 ShLoRA TenantPlan and Boundary Guard Tests", .serialized)
struct Frontier2027M8ShLoRATenantPlanTests {
    @Test("ShLoRA enforces requireMetal, reuses ShLoRATenantPlan via ShLoRAPlannedForwardRequest, and validates empty and Int64 bounds")
    func requireMetalAndTenantPlanGuards() throws {
        let validX = MLXArray.zeros([2, 8], dtype: .float32)
        let validA = MLXArray.zeros([2, 2, 8], dtype: .float32)
        let validB = MLXArray.zeros([2, 4, 2], dtype: .float32)
        #expect(throws: ShLoRAFEEDError.self) {
            _ = try ShLoRAMetalKernel.forward(
                ShLoRAForwardRequest(x: validX, weights: ShLoRAWeights(a: validA, b: validB), tenantIndices: MLXArray([Int32(0), 1]), useMetal: false, requireMetal: true)
            )
        }
        let callerIdx = MLXArray([Int32(0), 1])
        let plan = try ShLoRAMetalKernel.prepareTenantPlan(tenantIndices: callerIdx, numAdapters: 2)
        callerIdx[0] = MLXArray(Int32(99))
        eval(callerIdx)
        let planX = MLXRandom.normal([2, 8], key: MLXRandom.key(77))
        let planW = ShLoRAWeights(a: MLXRandom.normal([2, 2, 8], key: MLXRandom.key(78)), b: MLXRandom.normal([2, 4, 2], key: MLXRandom.key(79)))
        let plannedReq = ShLoRAPlannedForwardRequest(x: planX, weights: planW, tenantPlan: plan, requireMetal: true)
        let directReq = ShLoRAForwardRequest(x: planX, weights: planW, tenantIndices: MLXArray([Int32(0), 1]), requireMetal: true)
        let planOut1 = try ShLoRAMetalKernel.forward(plannedReq)
        let planOut2 = try ShLoRAMetalKernel.forward(plannedReq)
        let directOut = try ShLoRAMetalKernel.forward(directReq)
        let planRef = try ShLoRAMetalKernel.referenceForward(plannedReq)
        let directRef = try ShLoRAMetalKernel.referenceForward(directReq)
        eval(planOut1, planOut2, directOut, planRef, directRef)
        #expect(maxAbsDiff(planOut1.asArray(Float.self), planOut2.asArray(Float.self)) == 0.0)
        #expect(maxAbsDiff(planOut1.asArray(Float.self), directOut.asArray(Float.self)) == 0.0)
        #expect(maxAbsDiff(planRef.asArray(Float.self), directRef.asArray(Float.self)) == 0.0)
        #expect(maxAbsDiff(planOut1.asArray(Float.self), planRef.asArray(Float.self)) <= 1e-5)
        let badTokPlan = try ShLoRAMetalKernel.prepareTenantPlan(tenantIndices: MLXArray([Int32(0)]), numAdapters: 2)
        #expect(throws: ShLoRAFEEDError.countMismatch(label: "tenantPlan.tokenCount", expected: 2, actual: 1)) {
            _ = try ShLoRAMetalKernel.forward(ShLoRAPlannedForwardRequest(x: planX, weights: planW, tenantPlan: badTokPlan))
        }
        let badAdapterPlan = try ShLoRAMetalKernel.prepareTenantPlan(tenantIndices: MLXArray([Int32(0), 0]), numAdapters: 1)
        #expect(throws: ShLoRAFEEDError.countMismatch(label: "tenantPlan.numAdapters", expected: 2, actual: 1)) {
            _ = try ShLoRAMetalKernel.forward(ShLoRAPlannedForwardRequest(x: planX, weights: planW, tenantPlan: badAdapterPlan))
        }
        let badIdx64 = MLXArray([Int64(0), Int64(Int32.max) + 1])
        #expect(throws: ShLoRAFEEDError.invalidDimensions(label: "numAdapters", values: [Int(Int32.max) + 2])) {
            _ = try ShLoRAMetalKernel.prepareTenantPlan(tenantIndices: MLXArray([Int64(Int32.max) + 1]), numAdapters: Int(Int32.max) + 2)
        }
        #expect(throws: ShLoRAFEEDError.self) {
            _ = try ShLoRAMetalKernel.prepareTenantPlan(tenantIndices: badIdx64, numAdapters: 2)
        }
        #expect(throws: ShLoRAFEEDError.self) {
            _ = try ShLoRAMetalKernel.forward(
                ShLoRAForwardRequest(x: validX, weights: ShLoRAWeights(a: validA, b: validB), tenantIndices: badIdx64)
            )
        }
        #expect(throws: ShLoRAFEEDError.invalidDimensions(label: "base", values: [2, 3])) {
            _ = try ShLoRAMetalKernel.forward(
                ShLoRAForwardRequest(
                    x: validX,
                    weights: ShLoRAWeights(a: validA, b: validB),
                    tenantIndices: MLXArray([Int32(0), 1]),
                    base: MLXArray.zeros([2, 3], dtype: .float32)
                )
            )
        }
        #expect(throws: ShLoRAFEEDError.nonFiniteInput(label: "scales", index: -1)) {
            _ = try ShLoRAMetalKernel.forward(
                ShLoRAForwardRequest(
                    x: validX,
                    weights: ShLoRAWeights(a: validA, b: validB, scales: MLXArray([Float(1.0), Float.nan])),
                    tenantIndices: MLXArray([Int32(0), 1])
                )
            )
        }
        let zeroAdapters = ShLoRAForwardRequest(
            x: validX,
            weights: ShLoRAWeights(a: MLXArray.zeros([0, 2, 8]), b: MLXArray.zeros([0, 4, 2])),
            tenantIndices: MLXArray([Int32(-1), -1])
        )
        let zOut = try ShLoRAMetalKernel.forward(zeroAdapters)
        eval(zOut)
        #expect(zOut.shape == [2, 4] && zOut.asArray(Float.self).allSatisfy { $0 == 0.0 })
        let emptyOut = try ShLoRAMetalKernel.forward(
            ShLoRAForwardRequest(x: MLXArray.zeros([0, 8]), weights: ShLoRAWeights(a: validA, b: validB), tenantIndices: MLXArray.zeros([0], dtype: .int32))
        )
        #expect(emptyOut.shape == [0, 4])
    }
}

@Suite("Frontier 2027 M8 FEED Router-Calibrated W3 Parity Tests", .serialized)
struct Frontier2027M8FEEDTests {
    @Test("FEEDCalibratorMLX matches FP64 CPU Hessian parity, symmetry, and PSD for quadratic and linear modes")
    func feedHessianMatchesFP64ParitySymmetryAndPSD() throws {
        let (cols, experts, priorRows, obsRows) = (32, 4, 10, 6)
        let obsX = makeDeterministicFloats(count: obsRows * cols, seed: 51, scale: 0.4)
        let obsW: [Float] = [0.85, 0.40, 0.72, 0.18, 0.91, 0.55]
        let priorX = makeDeterministicFloats(count: priorRows * cols, seed: 59, scale: 0.35)
        let logits = makeDeterministicFloats(count: priorRows * experts, seed: 61, scale: 1.5)
        let cfg = FEEDCalibrationConfig(minRoutedTokens: 4, priorStrength: 1.0, damping: 0.03, bits: 3, groupSize: 32)
        #expect(throws: ShLoRAFEEDError.self) {
            try FEEDCalibrationConfig(minRoutedTokens: 4, priorStrength: 1.0, damping: 0.03, bits: 3, groupSize: 16).validate(columns: 32)
        }

        for mode in [GatingWeightMode.quadratic, .linear] {
            for usesSigmoid in [false, true] {
                let req = FEEDExpertHessianRequest(
                    expertIndex: 2,
                    observed: FEEDObservedTokens(activations: MLXArray(obsX, [obsRows, cols]), gatingWeights: MLXArray(obsW, [obsRows])),
                    prior: FEEDRouterPrior(activations: MLXArray(priorX, [priorRows, cols]), routerLogits: MLXArray(logits, [priorRows, experts]), usesSigmoid: usesSigmoid),
                    mode: mode,
                    config: cfg
                )
                let (hMat, blend) = try FEEDCalibratorMLX.computeHessian(req)
                eval(hMat)
                let got = hMat.asArray(Float.self)
                let ref = Self.cpuReferenceHessian(
                    ReferenceHessianSpec(
                        obsX: obsX, obsW: obsW, priorX: priorX, priorLogits: logits,
                        cols: cols, numExperts: experts, expertIndex: 2,
                        blend: blend, mode: mode, damping: cfg.damping, usesSigmoid: usesSigmoid
                    )
                )
                #expect(maxAbsDiffDouble(got, ref) <= 1e-4)
                for i in 0 ..< cols {
                    #expect(got[i * cols + i] > 0.0)
                    for j in 0 ..< cols {
                        #expect(abs(got[i * cols + j] - got[j * cols + i]) <= 1e-5)
                    }
                }
                let probe = makeDeterministicFloats(count: cols, seed: 67, scale: 0.6)
                var quadForm = 0.0
                for i in 0 ..< cols {
                    for j in 0 ..< cols {
                        quadForm += Double(probe[i]) * Double(got[i * cols + j]) * Double(probe[j])
                    }
                }
                #expect(quadForm >= 0.0)
            }
        }
    }

    @Test("FEED handles zero routed tokens, empty allActivations, boundary sweep, and invalid guards")
    func feedFallbackBoundarySweepAndGuards() throws {
        let (cols, experts, priorRows) = (32, 4, 12)
        let priorX = makeDeterministicFloats(count: priorRows * cols, seed: 71, scale: 0.3)
        let logits = makeDeterministicFloats(count: priorRows * experts, seed: 73, scale: 1.2)
        let cfg = FEEDCalibrationConfig(minRoutedTokens: 4, priorStrength: 1.0, damping: 0.02, bits: 3, groupSize: 32)
        let prior = FEEDRouterPrior(activations: MLXArray(priorX, [priorRows, cols]), routerLogits: MLXArray(logits, [priorRows, experts]))

        let nilObs = try FEEDCalibratorMLX.computeHessian(FEEDExpertHessianRequest(expertIndex: 1, observed: nil, prior: prior, config: cfg))
        let zeroObs = try FEEDCalibratorMLX.computeHessian(
            FEEDExpertHessianRequest(
                expertIndex: 1,
                observed: FEEDObservedTokens(activations: MLXArray.zeros([0, cols]), gatingWeights: MLXArray.zeros([0])),
                prior: prior,
                config: cfg
            )
        )
        eval(nilObs.hessian, zeroObs.hessian)
        #expect(nilObs.blend.usedRouterFallback && zeroObs.blend.usedRouterFallback)
        #expect(maxAbsDiff(nilObs.hessian.asArray(Float.self), zeroObs.hessian.asArray(Float.self)) == 0.0)

        let emptyAll = FEEDRouterPrior(activations: MLXArray.zeros([0, cols]), routerLogits: MLXArray.zeros([0, experts]))
        let eyeRes = try FEEDCalibratorMLX.computeHessian(FEEDExpertHessianRequest(expertIndex: 0, observed: nil, prior: emptyAll, config: cfg))
        eval(eyeRes.hessian)
        let eyeVals = eyeRes.hessian.asArray(Float.self)
        #expect(eyeRes.blend.usedRouterFallback)
        #expect(abs(eyeVals[0] - cfg.damping) <= 1e-6 && abs(eyeVals[1]) <= 1e-6)

        var lastObs = -1.0
        for routedCount in [0, 3, 4, 32] {
            let obs: FEEDObservedTokens? = routedCount == 0
                ? nil
                : FEEDObservedTokens(
                    activations: MLXArray(makeDeterministicFloats(count: routedCount * cols, seed: 79 + routedCount, scale: 0.35), [routedCount, cols]),
                    gatingWeights: MLXArray([Float](repeating: 0.65, count: routedCount))
                )
            let res = try FEEDCalibratorMLX.computeHessian(FEEDExpertHessianRequest(expertIndex: 0, observed: obs, prior: prior, config: cfg))
            eval(res.hessian)
            #expect(res.blend.observedWeight > lastObs)
            #expect(res.blend.usedRouterFallback == (routedCount == 0))
            #expect(res.hessian.asArray(Float.self).allSatisfy { $0.isFinite })
            lastObs = res.blend.observedWeight
        }

        let badWeight = MLXArray.zeros([2, 3, 32])
        #expect(throws: ShLoRAFEEDError.invalidDimensions(label: "weight", values: [2, 3, 32])) {
            _ = try FEEDCalibratorMLX.quantizeExpert(weight: badWeight, request: FEEDExpertHessianRequest(expertIndex: 0, observed: nil, prior: prior, config: cfg))
        }
        let nonAlignedW = MLXArray.zeros([8, 24])
        #expect(throws: ShLoRAFEEDError.invalidQuantization(bits: 3, groupSize: 32, columns: 24)) {
            _ = try FEEDCalibratorMLX.quantizeExpert(weight: nonAlignedW, request: FEEDExpertHessianRequest(expertIndex: 0, observed: nil, prior: prior, config: cfg))
        }
        var badGateHost = [Float](repeating: 0.5, count: 4)
        badGateHost[2] = -0.2
        let negGateObs = FEEDObservedTokens(activations: MLXArray.zeros([4, cols]), gatingWeights: MLXArray(badGateHost))
        #expect(throws: ShLoRAFEEDError.negativeValue(label: "observedGatingWeights", index: -1)) {
            _ = try FEEDCalibratorMLX.computeHessian(FEEDExpertHessianRequest(expertIndex: 0, observed: negGateObs, prior: prior, config: cfg))
        }
    }

    @Test("FEED calibrates TinyModel qwen35Moe expert W3 cleanly including zero-routed fallback")
    func tinyModelQwen35MoeFEEDW3Calibration() throws {
        let model = try TinyModel.make(.qwen35Moe)
        model.train(false)
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let downW = try #require(params["model.layers.0.mlp.switch_mlp.down_proj.weight"]).asType(.float32)
        let gateW = try #require(params["model.layers.0.mlp.gate.weight"]).asType(.float32)
        let experts = downW.dim(0)
        let outF = downW.dim(1)
        let inF = downW.dim(2)
        let priorX = MLXRandom.normal([16, inF], scale: 0.4, key: MLXRandom.key(17224)).asType(.float32)
        let priorLogits = MLXRandom.normal([16, experts], scale: 1.0, key: MLXRandom.key(17225)).asType(.float32)
        let obsX = MLXRandom.normal([6, inF], scale: 0.4, key: MLXRandom.key(17226)).asType(.float32)
        let obsW = MLXArray([Float](repeating: 0.7, count: 6))
        let cfg = FEEDCalibrationConfig(minRoutedTokens: 4, priorStrength: 1.0, damping: 0.02, bits: 3, groupSize: 32, maxFlipIterations: 16)
        let prior = FEEDRouterPrior(activations: priorX, routerLogits: priorLogits)

        let blended = try FEEDCalibratorMLX.quantizeExpert(
            weight: downW[0],
            request: FEEDExpertHessianRequest(
                expertIndex: 0,
                observed: FEEDObservedTokens(activations: obsX, gatingWeights: obsW),
                prior: prior,
                config: cfg
            )
        )
        let fallback = try FEEDCalibratorMLX.quantizeExpert(
            weight: downW[1],
            request: FEEDExpertHessianRequest(expertIndex: 1, observed: nil, prior: prior, config: cfg)
        )
        #expect(!blended.usedRouterFallback && fallback.usedRouterFallback)
        #expect(blended.quantized.dequantized.shape == [outF, inF])
        #expect(fallback.quantized.dequantized.shape == [outF, inF])
        #expect(blended.quantized.dequantized.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(fallback.quantized.dequantized.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(gateW.dim(0) == experts)

        let tokens = MLXArray([Int32(3), 11, 29, 47], [1, 4])
        let logits = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        eval(logits)
        #expect(logits.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
    }
}

extension Frontier2027M8FEEDTests {
    private struct ReferenceHessianSpec {
        let obsX: [Float]
        let obsW: [Float]
        let priorX: [Float]
        let priorLogits: [Float]
        let cols: Int
        let numExperts: Int
        let expertIndex: Int
        let blend: FEEDExpertBlend
        let mode: GatingWeightMode
        let damping: Float
        let usesSigmoid: Bool
    }

    private static func accumulateRow(
        _ h: inout [Double],
        row: ArraySlice<Float>,
        gate: Double,
        scale: Double,
        mode: GatingWeightMode
    ) {
        let cols = row.count
        let factor = mode == .quadratic ? (2.0 * scale * gate * gate) : (2.0 * scale * max(0.0, gate))
        for i in 0 ..< cols {
            let xi = Double(row[row.startIndex + i])
            for j in 0 ..< cols {
                h[i * cols + j] += factor * xi * Double(row[row.startIndex + j])
            }
        }
    }

    private static func routerScoresFP64(logits: ArraySlice<Float>, usesSigmoid: Bool) -> [Double] {
        if usesSigmoid {
            let raw = logits.map { 1.0 / (1.0 + Foundation.exp(-Double($0))) }
            let sumRaw = max(raw.reduce(0.0, +), 1e-12)
            return raw.map { $0 / sumRaw }
        }
        let maxVal = Double(logits.max() ?? 0.0)
        let ex = logits.map { Foundation.exp(Double($0) - maxVal) }
        let sumEx = max(ex.reduce(0.0, +), 1e-12)
        return ex.map { $0 / sumEx }
    }

    private static func cpuReferenceHessian(_ spec: ReferenceHessianSpec) -> [Double] {
        var h = [Double](repeating: 0.0, count: spec.cols * spec.cols)
        let obsRows = spec.obsX.count / spec.cols
        for r in 0 ..< obsRows {
            let slice = spec.obsX[(r * spec.cols) ..< ((r + 1) * spec.cols)]
            accumulateRow(&h, row: slice, gate: Double(spec.obsW[r]), scale: spec.blend.observedWeight, mode: spec.mode)
        }
        let priorRows = spec.priorX.count / spec.cols
        for r in 0 ..< priorRows {
            let logits = spec.priorLogits[(r * spec.numExperts) ..< ((r + 1) * spec.numExperts)]
            let scores = routerScoresFP64(logits: logits, usesSigmoid: spec.usesSigmoid)
            let slice = spec.priorX[(r * spec.cols) ..< ((r + 1) * spec.cols)]
            accumulateRow(&h, row: slice, gate: scores[spec.expertIndex], scale: spec.blend.priorWeight, mode: spec.mode)
        }
        let diagMean = (0 ..< spec.cols).reduce(0.0) { $0 + h[$1 * spec.cols + $1] } / Double(spec.cols)
        let reg = spec.mode == .quadratic ? (Double(spec.damping) * max(diagMean, 1e-12)) : Double(spec.damping)
        for i in 0 ..< spec.cols {
            h[i * spec.cols + i] += reg
        }
        return h
    }
}
