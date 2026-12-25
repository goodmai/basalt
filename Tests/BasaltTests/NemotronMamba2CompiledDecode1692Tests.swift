import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Nemotron Mamba-2 fused decode kernels and compiled backbone (#1692)", .serialized)
struct NemotronMamba2CompiledDecode1692Tests {
    @Test("Conv1d SiLU and head-parallel SSM gated kernels match reference across dtypes and shapes", arguments: [DType.float32, .float16, .bfloat16])
    func fusedMamba2KernelsParity(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let shapes: [(h: Int, g: Int, dh: Int, ds: Int, k: Int, bias: Bool)] = [
            (4, 2, 16, 16, 4, true),
            (64, 8, 64, 128, 4, false),
            (4, 2, 17, 33, 2, true),
        ]
        for s in shapes {
            let inter = s.h * s.dh
            let convDim = inter + 2 * s.g * s.ds
            let projDim = inter + convDim + s.h
            let projected = (MLXRandom.normal([1, 1, projDim], key: MLXRandom.key(16921)) * 0.2).asType(dtype)
            let convState = (MLXRandom.normal([1, s.k - 1, convDim], key: MLXRandom.key(16922)) * 0.2).asType(dtype)
            let convWeight = (MLXRandom.normal([convDim, s.k, 1], key: MLXRandom.key(16923)) * 0.2).asType(dtype)
            let convBias: MLXArray? = s.bias
                ? (MLXRandom.normal([convDim], key: MLXRandom.key(16924)) * 0.05).asType(dtype)
                : nil
            let convReq = Mamba2ConvSiluRequest(
                projected: projected, convState: convState, convWeight: convWeight,
                convBias: convBias, convOffset: inter
            )
            let convGPU = FusedMamba2DecodeKernel.convSiluStep(convReq, useMetal: true)
            let convRef = FusedMamba2DecodeKernel.referenceConvSiluStep(convReq)

            let aLog = MLXRandom.uniform(low: -1.0, high: 1.0, [s.h], key: MLXRandom.key(16925)).asType(.float32)
            let dtBias = MLXRandom.uniform(low: -0.5, high: 0.5, [s.h], key: MLXRandom.key(16926)).asType(.float32)
            let dParam = MLXRandom.uniform(low: 0.5, high: 1.5, [s.h], key: MLXRandom.key(16927)).asType(.float32)
            let stateIn = (MLXRandom.normal([1, s.h, s.dh, s.ds], key: MLXRandom.key(16928)) * 0.1).asType(.float32)
            let dtLimits = FusedMamba2DecodeKernel.makeDTLimits(min: 0.001, max: 10.0)
            let ssmReq = Mamba2SSMGatedRequest(
                convOut: convGPU.convOut,
                projected: projected,
                stateIn: stateIn,
                params: Mamba2SSMParameters(aLog: aLog, dtBias: dtBias, dParam: dParam, dtLimits: dtLimits),
                geometry: Mamba2SSMGeometry(
                    numHeads: s.h, numGroups: s.g, headDim: s.dh,
                    ssmStateSize: s.ds, dtOffset: inter + convDim
                )
            )
            let ssmGPU = FusedMamba2DecodeKernel.ssmGatedStep(ssmReq, useMetal: true)
            let ssmRef = FusedMamba2DecodeKernel.referenceSSMGatedStep(ssmReq)
            eval(convGPU.convOut, convGPU.nextConvState, convRef.convOut, convRef.nextConvState,
                 ssmGPU.gatedY, ssmGPU.nextState, ssmRef.gatedY, ssmRef.nextState)

            let tol: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 5e-3 : 2e-2)
            #expect(MLX.abs(convGPU.convOut.asType(.float32) - convRef.convOut.asType(.float32)).max().item(Float.self) <= tol)
            #expect(MLX.abs(convGPU.nextConvState.asType(.float32) - convRef.nextConvState.asType(.float32)).max().item(Float.self) <= tol)
            #expect(MLX.abs(ssmGPU.gatedY - ssmRef.gatedY).max().item(Float.self) <= tol)
            #expect(MLX.abs(ssmGPU.nextState - ssmRef.nextState).max().item(Float.self) <= tol)
        }
        #expect(FusedMamba2DecodeKernel.ssmThreadGroupY(numHeads: 64, headDim: 64) == 8)
        #expect(FusedMamba2DecodeKernel.ssmThreadGroupY(numHeads: 4, headDim: 16) == 1)
    }

    @Test("SSM gated kernel handles DJ-12 small buffers, odd dims, FP16 extremes without NaN or Inf, and CPU fallback")
    func edgeCasesExtremesAndCPUFallback() throws {
        let h = 2, g = 1, dh = 3, ds = 5, k = 3
        let inter = h * dh
        let convDim = inter + 2 * g * ds
        let projDim = inter + convDim + h
        let dtLimits = FusedMamba2DecodeKernel.makeDTLimits(min: 0.0, max: .infinity)
        #expect(dtLimits.size < 8)
        let extremes = MLXArray([Float](repeating: 1e4, count: projDim)).reshaped(1, 1, projDim).asType(.float16)
        let negConvState = MLXArray([Float](repeating: -1e4, count: (k - 1) * convDim)).reshaped(1, k - 1, convDim).asType(.float16)
        let convWeight = MLXArray([Float](repeating: 1.0, count: convDim * k)).reshaped(convDim, k, 1).asType(.float16)
        let convBias = MLXArray([Float](repeating: 0.0, count: convDim)).asType(.float16)
        let convReq = Mamba2ConvSiluRequest(
            projected: extremes, convState: negConvState, convWeight: convWeight,
            convBias: convBias, convOffset: inter
        )
        let convOut = FusedMamba2DecodeKernel.convSiluStep(convReq, useMetal: true)
        let aLog = MLXArray([Float(100.0), -100.0])
        let dtBias = MLXArray([Float(1e4), -1e4])
        let dParam = MLXArray([Float(1.0), 0.0])
        let stateIn = MLXArray.zeros([1, h, dh, ds], dtype: .float16)
        #expect(aLog.size < 8 && dtBias.size < 8 && dParam.size < 8)
        let ssmReq = Mamba2SSMGatedRequest(
            convOut: convOut.convOut,
            projected: extremes,
            stateIn: stateIn,
            params: Mamba2SSMParameters(aLog: aLog, dtBias: dtBias, dParam: dParam, dtLimits: dtLimits),
            geometry: Mamba2SSMGeometry(
                numHeads: h, numGroups: g, headDim: dh,
                ssmStateSize: ds, dtOffset: inter + convDim
            )
        )
        let ssmOut = FusedMamba2DecodeKernel.ssmGatedStep(ssmReq, useMetal: true)
        eval(convOut.convOut, convOut.nextConvState, ssmOut.gatedY, ssmOut.nextState)
        #expect(MLX.all(isFinite(convOut.convOut.asType(.float32))).item(Bool.self))
        #expect(MLX.all(isFinite(ssmOut.gatedY)).item(Bool.self))
        #expect(MLX.all(isFinite(ssmOut.nextState.asType(.float32))).item(Bool.self))

        let cpuConv = Device.withDefaultDevice(.cpu) { FusedMamba2DecodeKernel.convSiluStep(convReq, useMetal: true) }
        let cpuSSM = Device.withDefaultDevice(.cpu) { FusedMamba2DecodeKernel.ssmGatedStep(ssmReq, useMetal: true) }
        let refConv = FusedMamba2DecodeKernel.referenceConvSiluStep(convReq)
        eval(cpuConv.convOut, refConv.convOut, cpuSSM.gatedY)
        #expect(MLX.all(isFinite(cpuSSM.gatedY)).item(Bool.self))
        #expect(MLX.abs(cpuConv.convOut.asType(.float32) - refConv.convOut.asType(.float32)).max().item(Float.self) == 0.0)

        let badConv = Mamba2ConvSiluRequest(
            projected: MLXArray.zeros([1, 2, projDim]), convState: negConvState,
            convWeight: convWeight, convBias: nil, convOffset: inter
        )
        #expect(!FusedMamba2DecodeKernel.supportsConvSilu(badConv))
    }
}

@Suite("Nemotron Mamba-2 compiled decode parity and routing (#1692)", .serialized)
struct NemotronMamba2CompiledDecodeParity1692Tests {
    @Test("Compiled single-token decode matches stock NemotronHModel across prefill, autoregressive steps, and automatic invalidation (#228)")
    func tinyNemotronHCompiledDecodeParityAndInvalidation() throws {
        let cfg = TinyModel.Family.nemotronH.config
        let compiledModel = try withRandomState(MLXRandom.RandomState(seed: 16920)) {
            try NemotronLightningModel(configurationData: Data(cfg.utf8))
        }
        let stockModel = NemotronHModel(compiledModel.configuration)
        try stockModel.update(parameters: compiledModel.parameters(), verify: [.all])
        compiledModel.train(false); stockModel.train(false)
        eval(compiledModel, stockModel)

        let compiledCache = try compiledModel.newCache(parameters: nil)
        let stockCache = try stockModel.newCache(parameters: nil)
        let prompt = MLXArray([Int32(3), 7, 15, 29]).reshaped(1, 4)
        var cLogits = compiledModel(prompt, cache: compiledCache)
        var sLogits = stockModel(prompt, cache: stockCache)
        eval(cLogits, sLogits)
        #expect(MLX.abs(cLogits.asType(.float32) - sLogits.asType(.float32)).max().item(Float.self) <= 1e-5)

        var nextTok = cLogits[0, -1].argMax().item(Int32.self)
        #expect(nextTok == sLogits[0, -1].argMax().item(Int32.self))
        let execBefore = compiledModel.compiledDecode.compiledSegmentExecutions
        for step in 0 ..< 6 {
            let inp = MLXArray([nextTok]).reshaped(1, 1)
            cLogits = compiledModel(inp, cache: compiledCache); sLogits = stockModel(inp, cache: stockCache)
            eval(cLogits, sLogits)
            let maxDiff = MLX.abs(cLogits.asType(.float32) - sLogits.asType(.float32)).max().item(Float.self)
            #expect(maxDiff <= 1e-4, "step \(step) maxDiff \(maxDiff)")
            let cTok = cLogits[0, -1].argMax().item(Int32.self)
            #expect(cTok == sLogits[0, -1].argMax().item(Int32.self))
            nextTok = cTok
        }
        if Device.defaultDevice() == .gpu {
            #expect(compiledModel.compiledDecode.hasResolvedPlan && compiledModel.compiledDecode.nonEmptySegmentCount > 0)
            #expect(compiledModel.compiledDecode.compiledSegmentExecutions - execBefore == 6 * compiledModel.compiledDecode.nonEmptySegmentCount)
        }
        try verifyAutomaticInvalidation(compiledModel: compiledModel, stockModel: stockModel)
    }

    private func verifyAutomaticInvalidation(compiledModel: NemotronLightningModel, stockModel: NemotronHModel) throws {
        let probeTok = MLXArray([Int32(12)]).reshaped(1, 1)
        let before = compiledModel(probeTok, cache: try compiledModel.newCache(parameters: nil))
        eval(before)
        let invBefore = compiledModel.compiledDecode.invalidationCount
        let execBeforeReload = compiledModel.compiledDecode.compiledSegmentExecutions
        let scaled = compiledModel.parameters().mapValues { $0 * 1.5 }
        try compiledModel.update(parameters: scaled, verify: [.all])
        try stockModel.update(parameters: compiledModel.parameters(), verify: [.all])
        if Device.defaultDevice() == .gpu {
            #expect(compiledModel.compiledDecode.invalidationCount > invBefore && !compiledModel.compiledDecode.hasResolvedPlan)
        }
        eval(compiledModel, stockModel)
        let afterC = compiledModel(probeTok, cache: try compiledModel.newCache(parameters: nil))
        let afterS = stockModel(probeTok, cache: try stockModel.newCache(parameters: nil))
        eval(afterC, afterS)
        if Device.defaultDevice() == .gpu {
            #expect(compiledModel.compiledDecode.hasResolvedPlan && compiledModel.compiledDecode.compiledSegmentExecutions > execBeforeReload)
        }
        #expect(MLX.abs(afterC.asType(.float32) - before.asType(.float32)).max().item(Float.self) > 1e-4)
        #expect(MLX.abs(afterC.asType(.float32) - afterS.asType(.float32)).max().item(Float.self) <= 1e-4)
    }

    @Test("Quantized MoE compiled decode matches stock NemotronHModel and PromptLookupTokenIterator.routesExperts distinguishes MoE vs dense")
    func quantizedMoEParityAndRoutesExperts() throws {
        let denseNemotron = try TinyModel.make(.nemotronH)
        let denseLightning = try NemotronLightningModel(configurationData: Data(TinyModel.Family.nemotronH.config.utf8))
        let moeStock = try TinyModel.make(.sigmoidMoe)
        let moeLightning = try TinyModel.makeNemotronCascade3(seed: 16929, pattern: "ME*E", nRoutedExperts: 8, expertWidth: 64)
        #expect(!PromptLookupTokenIterator.routesExperts(denseNemotron) && !PromptLookupTokenIterator.routesExperts(denseLightning))
        #expect(PromptLookupTokenIterator.routesExperts(moeStock) && PromptLookupTokenIterator.routesExperts(moeLightning))

        let stockCascade = NemotronHModel(moeLightning.configuration)
        try stockCascade.update(parameters: moeLightning.parameters(), verify: [.all])
        quantize(model: moeLightning, groupSize: 64, bits: 4, mode: .affine)
        quantize(model: stockCascade, groupSize: 64, bits: 4, mode: .affine)
        try stockCascade.update(parameters: moeLightning.parameters(), verify: [.all])
        moeLightning.train(false); stockCascade.train(false)
        eval(moeLightning, stockCascade)

        let cCache = try moeLightning.newCache(parameters: nil)
        let sCache = try stockCascade.newCache(parameters: nil)
        let prompt = MLXArray([Int32(2), 5, 9]).reshaped(1, 3)
        let preC = moeLightning(prompt, cache: cCache); let preS = stockCascade(prompt, cache: sCache)
        eval(preC, preS)
        let tok = MLXArray([preC[0, -1].argMax().item(Int32.self)]).reshaped(1, 1)
        let execBefore = moeLightning.compiledDecode.compiledSegmentExecutions
        let decC = moeLightning(tok, cache: cCache); let decS = stockCascade(tok, cache: sCache)
        eval(decC, decS)
        if Device.defaultDevice() == .gpu {
            #expect(moeLightning.compiledDecode.hasResolvedPlan && moeLightning.compiledDecode.nonEmptySegmentCount > 0)
            #expect(moeLightning.compiledDecode.compiledSegmentExecutions - execBefore == moeLightning.compiledDecode.nonEmptySegmentCount)
        }
        #expect(MLX.abs(decC.asType(.float32) - decS.asType(.float32)).max().item(Float.self) <= 5e-3)
        #expect(decC[0, -1].argMax().item(Int32.self) == decS[0, -1].argMax().item(Int32.self))
        expectExactRouterParity(model: moeLightning)
    }

    private func expectExactRouterParity(model: NemotronLightningModel) {
        let gateProbe = MLXRandom.normal([1, 1, model.configuration.hiddenSize], key: MLXRandom.key(16930))
        guard case .array(let layers)? = model.backbone.children()["layers"],
              case .value(let layer1) = layers[1],
              let mixer = layer1.children()[unwrapping: "mixer"],
              let gate = mixer.children()[unwrapping: "gate"],
              case .value(let gateWeight)? = gate.parameters()["weight"],
              case .value(let gateBias)? = gate.parameters()["e_score_correction_bias"] else {
            Issue.record("Expected MoE gate parameters at layer 1")
            return
        }
        let logits = matmul(gateProbe.asType(gateWeight.dtype), gateWeight.T)
        let routerCfg = NemotronFastRouter.Config(
            topK: model.configuration.numExpertsPerTok, nGroup: model.configuration.nGroup,
            topkGroup: model.configuration.topkGroup, normTopkProb: model.configuration.normTopkProb,
            routedScalingFactor: model.configuration.routedScalingFactor
        )
        let fast = NemotronFastRouter.route(logits, expertBias: gateBias, config: routerCfg, training: false)
        let scores = MLX.sigmoid(logits.asType(.float32))
        let biased = scores + gateBias.asType(.float32)
        let refIndices = MLX.argPartition(-biased, kth: routerCfg.topK - 1, axis: -1)[0..., 0..., ..<routerCfg.topK]
        let refGathered = MLX.takeAlong(scores, refIndices, axis: -1)
        let refWeights = (refGathered / MLX.maximum(MLX.sum(refGathered, axis: -1, keepDims: true), MLXArray(Float(1e-20)))) * MLXArray(routerCfg.routedScalingFactor)
        eval(fast.indices, fast.weights, refIndices, refWeights)
        let fastIDs = fast.indices.asArray(Int32.self)
        let refIDs = refIndices.asArray(Int32.self)
        let fastW = fast.weights.asType(.float32).asArray(Float.self)
        let refW = refWeights.asType(.float32).asArray(Float.self)
        #expect(fastIDs.count == routerCfg.topK && refIDs.count == routerCfg.topK)
        #expect(Set(fastIDs).count == routerCfg.topK && Set(refIDs).count == routerCfg.topK)
        let fastPairs = zip(fastIDs, fastW).sorted { $0.0 < $1.0 }
        let refPairs = zip(refIDs, refW).sorted { $0.0 < $1.0 }
        for (got, expected) in zip(fastPairs, refPairs) {
            #expect(got.0 == expected.0)
            #expect(abs(got.1 - expected.1) <= 1e-4)
        }
    }
}
