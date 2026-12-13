import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Expert Hard Excision & Abliteration (#1326)")
struct ExpertHardExcision1326Tests {
    @Test("REAP saliency, Trained Scale Rule, and OptEP+EWU MSE recovery")
    func reapAndOptEPEWUSelectionAndMSEImprovement() throws {
        let state = MLXRandom.RandomState(seed: 13261)
        let (inputs, routerLogits, weights) = withRandomState(state) {
            let x = MLXRandom.normal([24, 16], dtype: .float32)
            var logitRows: [Float] = []
            for t in 0 ..< 24 {
                for e in 0 ..< 8 {
                    let base: Float = (e == 2 || e == 6) ? -6.0 : Float((t + e) % 5) * 0.6
                    logitRows.append(base)
                }
            }
            let logits = MLXArray(logitRows, [24, 8])
            let gate = MLXRandom.normal([8, 12, 16], dtype: .float32) * Float(0.2)
            let up = MLXRandom.normal([8, 12, 16], dtype: .float32) * Float(0.2)
            let down = MLXRandom.normal([8, 16, 12], dtype: .float32) * Float(0.2)
            eval(x, logits, gate, up, down)
            return (x, logits, MoELayerWeights(gate: gate, up: up, down: down))
        }
        let expertOutputs = MLX.stacked((0 ..< 8).map { e -> MLXArray in
            let h = MLXNN.silu(MLX.matmul(inputs, weights.gate[e].T)) * MLX.matmul(inputs, weights.up[e].T)
            return MLX.matmul(h, weights.down[e].T)
        }, axis: 1)
        eval(expertOutputs)

        let reap = try MoEHardExcision.computeREAPSaliency(
            routerLogits: routerLogits, expertOutputs: expertOutputs, topK: 2, scaleRule: .preserveRenorm, spec: .reap
        )
        let selected = try HardExcisionSelectionPlanner.selectExcisedIndices(saliency: reap, removeCount: 2, topK: 2)
        #expect(selected.excised == [2, 6])
        #expect(selected.retained == [0, 1, 3, 4, 5, 7])

        let logitsSample = [2.0, 1.5, 0.2, -1.0]
        let renorm = try HardExcisionSelectionPlanner.rerouteScores(
            logits: logitsSample, retainedIndices: [1, 2, 3], topK: 2, scaleRule: .preserveRenorm
        )
        let rawKeep = try HardExcisionSelectionPlanner.rerouteScores(
            logits: logitsSample, retainedIndices: [1, 2, 3], topK: 2, scaleRule: .keepRaw
        )
        #expect(abs(renorm.weights.reduce(0, +) - 1.0) < 1e-6)
        #expect(rawKeep.weights.reduce(0, +) < 0.5)

        let optResult = try MoEHardExcision.computeOptEPAndEWU(
            inputs: inputs,
            routerLogits: routerLogits,
            weights: weights,
            config: OptEPEWUConfig(topK: 2, removeCount: 2, scaleRule: .preserveRenorm, ewu: EWUSolverConfig(ridgeLambda: 1e-3, passes: 2))
        )
        #expect(optResult.plan.retainedIndices.count == 6)
        #expect(optResult.updatedDownWeights.shape == [6, 16, 12])
        #expect(optResult.upscalingFactors.count == 6)
        #expect(optResult.upscalingFactors.allSatisfy { $0.isFinite && $0 > 0 })
        #expect(optResult.mseAfterEWU <= optResult.mseBeforeEWU + 1e-6)
    }

    @Test("Physical MoE excision on TinyModel(.qwen3Moe) compacts E->E-k and forwards cleanly")
    func qwen3MoePhysicalExcisionCompactsTensorsAndForwardsCleanly() throws {
        let model = try TinyModel.make(.qwen3Moe)
        #expect(throws: HardExcisionError.self) {
            _ = try MoEHardExcision.exciseExperts(in: model, excisedIndices: [0, 1, 2, 3, 4, 5, 6], topK: 2)
        }
        let report = try MoEHardExcision.exciseExperts(
            in: model, excisedIndices: [1, 5], topK: 2, scaleRule: .preserveRenorm
        )
        #expect(report.manifest.originalNumExperts == 8)
        #expect(report.manifest.retainedNumExperts == 6)
        #expect(report.manifest.excisedExpertIndices == [1, 5])
        #expect(report.manifest.retainedExpertIndices == [0, 2, 3, 4, 6, 7])
        #expect(report.layersCompacted == 12)
        #expect(report.parametersAfter < report.parametersBefore)
        #expect(report.bytesAfter < report.bytesBefore)
        #expect(report.parameterReductionRatio > 0.1)
        #expect(report.byteReductionRatio > 0.1)

        for (path, mod) in model.namedModules() {
            if let sw = mod as? SwitchLinear {
                let swWeight = try MoEHardExcision.switchWeightAndBias(of: sw).weight
                #expect(swWeight.dim(0) == 6, "SwitchLinear at \(path) not compacted")
            } else if let gate = mod as? Linear, path.hasSuffix(".gate") {
                #expect(gate.weight.dim(0) == 6, "Router gate at \(path) not compacted")
            }
        }

        let updatedConfigData = try report.manifest.applyToConfigJSON(Data(TinyModel.Family.qwen3Moe.config.utf8))
        let parsed = try #require(try JSONSerialization.jsonObject(with: updatedConfigData) as? [String: Any])
        #expect((parsed["num_experts"] as? Int) == 6)

        let tokens = MLXArray([Int32(1), 5, 17, 42], [1, 4])
        let output = model(LMInput.Text(tokens: tokens), cache: nil, state: nil)
        eval(output.logits)
        #expect(output.logits.shape == [1, 4, 256])
        try MoEHardExcision.validateFinite(output.logits, name: "compacted_qwen3Moe_logits")
    }

    @Test("Quantized SwitchLinear and router compaction preserves DJ-1 bias, non-unit scale, and parity")
    func quantizedSwitchAndRouterCompactionDJ1Parity() throws {
        let state = MLXRandom.RandomState(seed: 13262)
        let (x, wDense, bDense, routerW, routerB) = withRandomState(state) {
            let x = MLXRandom.normal([1, 1, 1, 64], dtype: .float32) * Float(1.7)
            let w = MLXRandom.normal([8, 32, 64], dtype: .float32) * Float(3.7)
            let b = MLXRandom.normal([8, 32], dtype: .float32) * Float(0.9)
            let rW = MLXRandom.normal([8, 64], dtype: .float32) * Float(2.4)
            let rB = MLXRandom.normal([8], dtype: .float32) * Float(0.5)
            eval(x, w, b, rW, rB)
            return (x, w, b, rW, rB)
        }
        let retained = [0, 2, 4, 6, 7]
        let origSwitch = SwitchLinear(inputDims: 64, outputDims: 32, numExperts: 8, weight: wDense, bias: bDense)
        let affineQ = QuantizedSwitchLinear(origSwitch, groupSize: 32, bits: 4, mode: .affine)
        let mxfp4Q = QuantizedSwitchLinear(origSwitch, groupSize: 32, bits: 4, mode: .mxfp4)
        let (nvW, nvS, nvGS) = WeightConverter.quantizedNVFP4(wDense)
        let nvfp4Q = QuantizedSwitchLinear(
            weight: nvW, scales: nvS, biases: nil, bias: bDense,
            inputDims: 64, outputDims: 32, numExperts: 8, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvGS
        )
        let nf4Q = NF4SwitchLinear(origSwitch, groupSize: 32)

        let origIdx = MLXArray([Int32(4)], [1, 1])
        let newIdx = MLXArray([Int32(2)], [1, 1])
        for layer in [affineQ as SwitchLinear, mxfp4Q, nvfp4Q, nf4Q] {
            let compacted = try MoEHardExcision.compactSwitchLinear(layer, retainedIndices: retained)
            let (cw, cb, _) = try MoEHardExcision.switchWeightAndBias(of: compacted)
            #expect(cw.dim(0) == 5)
            #expect(cb?.dim(0) == 5)
            let diff = MLX.max(MLX.abs(layer(x, origIdx) - compacted(x, newIdx)))
            eval(diff)
            #expect(diff.item(Float.self) < 1e-5)
        }

        let quantRouter = QuantizedLinear(Linear(weight: routerW, bias: routerB), groupSize: 32, bits: 4, mode: .affine)
        let compactedRouter = try MoEHardExcision.compactRouterLinear(quantRouter, retainedIndices: retained)
        #expect(compactedRouter is QuantizedLinear)
        #expect(compactedRouter.bias != nil)
        let x2D = x.reshaped([1, 64])
        let rDiff = MLX.max(MLX.abs(quantRouter(x2D)[0..., MLXArray(retained.map(Int32.init))] - compactedRouter(x2D)))
        eval(rDiff)
        #expect(rDiff.item(Float.self) < 1e-5)
    }
}

@Suite("Expert Hard Excision Abliteration (#1326)")
struct ExpertHardExcision1326AbliterationTests {
    @Test("AlphaEdit null-space projection preserves retained keys while editing target keys")
    func alphaEditNullSpacePreservesRetainedKeysAndEditsTarget() throws {
        let state = MLXRandom.RandomState(seed: 13263)
        let (w, k0, k1, v1, k2, v2) = withRandomState(state) {
            let w = MLXRandom.normal([16, 32], dtype: .float32) * Float(0.3)
            let k0 = MLXRandom.normal([32, 6], dtype: .float32)
            let k1 = MLXRandom.normal([32, 3], dtype: .float32)
            let v1 = MLXRandom.normal([16, 3], dtype: .float32)
            let k2 = MLXRandom.normal([32, 2], dtype: .float32)
            let v2 = MLXRandom.normal([16, 2], dtype: .float32)
            eval(w, k0, k1, v1, k2, v2)
            return (w, k0, k1, v1, k2, v2)
        }
        let projector = try NullSpaceAbliteration.computeNullSpaceProjector(retainedKeys: k0, eigenThreshold: 1e-2)
        let symErr = MLX.max(MLX.abs(projector - projector.T))
        let idemErr = MLX.max(MLX.abs(MLX.matmul(projector, projector) - projector))
        let nullErr = MLX.max(MLX.abs(MLX.matmul(projector, k0)))
        eval(symErr, idemErr, nullErr)
        #expect(symErr.item(Float.self) < 1e-5)
        #expect(idemErr.item(Float.self) < 1e-4)
        #expect(nullErr.item(Float.self) < 1e-4)

        let baselineRetained = MLX.matmul(w, k0)
        let wStep1 = try NullSpaceAbliteration.alphaEditUpdate(
            weight: w, editKeys: k1, targetValues: v1, nullProjector: projector,
            config: AlphaEditConfig(eigenThreshold: 1e-2, regLambda: 1e-2)
        )
        let wStep2 = try NullSpaceAbliteration.alphaEditUpdate(
            weight: wStep1, editKeys: k2, targetValues: v2, nullProjector: projector, previousEditKeys: k1,
            config: AlphaEditConfig(eigenThreshold: 1e-2, regLambda: 1e-2)
        )
        let retainDrift = MLX.max(MLX.abs(MLX.matmul(wStep2, k0) - baselineRetained))
        let origEditErr = MLX.mean(MLX.abs(MLX.matmul(w, k1) - v1))
        let postEditErr = MLX.mean(MLX.abs(MLX.matmul(wStep1, k1) - v1))
        eval(retainDrift, origEditErr, postEditErr)
        #expect(retainDrift.item(Float.self) < 1e-4)
        #expect(postEditErr.item(Float.self) < origEditErr.item(Float.self) * 0.5)

        let (wErased, _) = try NullSpaceAbliteration.alphaEditErase(
            weight: w, eraseKeys: k1, retainedKeys: k0, config: AlphaEditConfig(eigenThreshold: 1e-2, regLambda: 1e-3)
        )
        let eraseRetainDrift = MLX.max(MLX.abs(MLX.matmul(wErased, k0) - baselineRetained))
        let preEraseNorm = MLX.sum(MLX.matmul(w, k1) * MLX.matmul(w, k1))
        let postEraseNorm = MLX.sum(MLX.matmul(wErased, k1) * MLX.matmul(wErased, k1))
        eval(eraseRetainDrift, preEraseNorm, postEraseNorm)
        #expect(eraseRetainDrift.item(Float.self) < 1e-4)
        #expect(postEraseNorm.item(Float.self) < preEraseNorm.item(Float.self) * 0.5)
    }

    @Test("LEACE closed-form concept erasure zeroes cross-covariance while preserving mean")
    func leaceClosedFormConceptErasureZeroesCrossCovariance() throws {
        let state = MLXRandom.RandomState(seed: 13264)
        let (x, z, w, b) = withRandomState(state) {
            let n = 128
            let d = 24
            let z = MLXArray((0 ..< n).map { Float($0 % 2) }, [n])
            let signal = MLXRandom.normal([1, d], dtype: .float32) * Float(2.5)
            let noise = MLXRandom.normal([n, d], dtype: .float32) * Float(0.8)
            let x = noise + z.reshaped([n, 1]) * signal
            let w = MLXRandom.normal([d, 16], dtype: .float32)
            let b = MLXRandom.normal([d], dtype: .float32)
            eval(x, z, w, b)
            return (x, z, w, b)
        }
        let transform = try NullSpaceAbliteration.computeLEACE(activations: x, conceptLabels: z, regularization: 1e-5)
        let erased = try NullSpaceAbliteration.applyLEACE(to: x, transform: transform)
        let zCentered = (z - MLX.mean(z)).reshaped([128, 1])
        let preCov = MLX.matmul((x - MLX.mean(x, axis: 0)).T, zCentered) / Float(128)
        let postCov = MLX.matmul((erased - MLX.mean(erased, axis: 0)).T, zCentered) / Float(128)
        let meanShift = MLX.max(MLX.abs(MLX.mean(erased, axis: 0) - MLX.mean(x, axis: 0)))
        let preCovNorm = MLX.sqrt(MLX.sum(preCov * preCov))
        let postCovNorm = MLX.sqrt(MLX.sum(postCov * postCov))
        eval(preCovNorm, postCovNorm, meanShift)
        #expect(preCovNorm.item(Float.self) > 0.5)
        #expect(postCovNorm.item(Float.self) < 1e-3)
        #expect(meanShift.item(Float.self) < 1e-4)

        let (updatedW, updatedB) = try NullSpaceAbliteration.applyLEACEToWeight(weight: w, bias: b, transform: transform)
        #expect(updatedW.shape == w.shape)
        #expect(updatedB?.shape == b.shape)
    }

    @Test("MPOA, RASET, RASA bypass detection, and GRIP router null-space projectors")
    func mpoaRasetRasaAndGripOnMoE() throws {
        let state = MLXRandom.RandomState(seed: 13265)
        let (targetActs, retainActs, routerW, expertsDown) = withRandomState(state) {
            let rawRetain = MLXRandom.normal([1, 64], dtype: .float32)
            let baseRetain = rawRetain / MLX.sqrt(MLX.sum(rawRetain * rawRetain)) * Float(2.0)
            let rawTarget = MLXRandom.normal([1, 64], dtype: .float32)
            let orthTarget = rawTarget - MLX.sum(rawTarget * baseRetain) / MLX.sum(baseRetain * baseRetain) * baseRetain
            let unitTarget = orthTarget / MLX.sqrt(MLX.sum(orthTarget * orthTarget))
            let retain = baseRetain + MLXRandom.normal([32, 64], dtype: .float32) * Float(0.05)
            let target = baseRetain + unitTarget * Float(2.0) + MLXRandom.normal([32, 64], dtype: .float32) * Float(0.05)
            var rRows = (0 ..< 8).map { _ in MLXRandom.normal([64], dtype: .float32) * Float(0.05) }
            rRows[3] = unitTarget.reshaped([64]) * Float(2.0)
            rRows[7] = unitTarget.reshaped([64]) * Float(1.8)
            let router = MLX.stacked(rRows, axis: 0)
            let experts = MLXRandom.normal([8, 64, 32], dtype: .float32) * Float(0.5)
            eval(target, retain, router, experts)
            return (target, retain, router, experts)
        }
        let dir = try NullSpaceAbliteration.extractProjectedDirection(targetActivations: targetActs, retainActivations: retainActs)
        let retainMean = MLX.mean(retainActs, axis: 0)
        let orthDot = MLX.abs(MLX.sum(dir * (retainMean / MLX.sqrt(MLX.sum(retainMean * retainMean)))))
        eval(orthDot)
        #expect(orthDot.item(Float.self) < 1e-4)

        let (updatedExperts, selected, _) = try NullSpaceAbliteration.applyRASETWithMPOA(
            routerWeight: routerW, expertsDownProj: expertsDown, targetHidden: targetActs, retainHidden: retainActs,
            config: RASETConfig(topSafetyExperts: 2, exclusivityLambda: 1.0, mpoa: MPOAConfig(alpha: 1.0, side: .write, preserveRowNorms: true))
        )
        #expect(Set(selected) == Set([3, 7]))
        let untouchedDiff = MLX.max(MLX.abs(updatedExperts[0] - expertsDown[0]))
        let normDiff = MLX.max(MLX.abs(MLX.sqrt(MLX.sum(expertsDown[3] * expertsDown[3], axis: 1)) - MLX.sqrt(MLX.sum(updatedExperts[3] * updatedExperts[3], axis: 1))))
        eval(untouchedDiff, normDiff)
        #expect(untouchedDiff.item(Float.self) == 0)
        #expect(normDiff.item(Float.self) < 1e-4)

        let preLogits = MLXArray.zeros([4, 8], dtype: .float32) + MLXArray([0, 0, 0, 5, 0, 0, 0, 4] as [Float], [1, 8])
        let postLogits = MLXArray.zeros([4, 8], dtype: .float32) + MLXArray([5, 4, 0, -3, 0, 0, 0, -3] as [Float], [1, 8])
        let bypass = try NullSpaceAbliteration.detectRASABypass(
            preRouterLogits: preLogits, postRouterLogits: postLogits, abliteratedExperts: [3, 7], topK: 2, threshold: 0.1
        )
        #expect(bypass.bypassDetected && bypass.bypassShift > 0.8)

        let projectors = try NullSpaceAbliteration.buildGRIPRouterProjectors(
            retainHidden: retainActs[0 ..< 8, 0...], routerWeight: routerW, topK: 2, eigenThreshold: 1e-2
        )
        let projectedGrad = try NullSpaceAbliteration.projectGRIPRouterGradients(
            routerGrad: MLXArray.ones([8, 64], dtype: .float32), projectors: projectors
        )
        #expect(projectedGrad.shape == [8, 64])
    }

    @Test("Quantized MPOA abliteration on TinyModel(.qwen3Small) preserves DJ-1 bias and finite forward")
    func mpoaAbliterationOnDenseQwen3Small() throws {
        let denseModel = try TinyModel.make(.qwen3Small)
        let downPath = "model.layers.0.mlp.down_proj"
        let downLinear = try #require(MoEHardExcision.resolveModule(at: downPath, in: denseModel) as? Linear)
        let biased = Linear(weight: downLinear.weight * Float(2.3), bias: MLXArray.ones([64], dtype: .float32) * Float(0.25))
        let quantDown = QuantizedLinear(biased, groupSize: 32, bits: 4, mode: .affine)
        let dir = MLXArray([Float(1)] + Array(repeating: Float(0), count: 63), [64])
        let abliteratedQuant = try NullSpaceAbliteration.applyMPOAToLinear(
            quantDown, direction: dir, config: MPOAConfig(alpha: 1.0, side: .write, preserveRowNorms: false)
        )
        #expect(abliteratedQuant is QuantizedLinear)
        #expect(abliteratedQuant.bias != nil)
        try MoEHardExcision.replaceModule(at: downPath, with: abliteratedQuant, in: denseModel)
        denseModel.invalidateCompiledTraces()
        let out = denseModel(LMInput.Text(tokens: MLXArray([Int32(2), 9, 14], [1, 3])), cache: nil, state: nil)
        eval(out.logits)
        try MoEHardExcision.validateFinite(out.logits, name: "abliterated_qwen3Small_logits")
    }
}

@Suite("Expert Hard Excision Unlearning & 4-Bit Resurrection Gate (#1326)")
struct ExpertHardExcision1326ResurrectionTests {
    @Test("SimNPO and SRMU unlearning objective evaluators track forgetting and retention")
    func simNPOAndSRMUUnlearningEvaluators() throws {
        let labels = MLXArray([Int32(-100), 1, 2, 0], [1, 4])
        let mask = MLXArray([Int32(1), 1, 1, 0], [1, 4])
        let highConfLogits = MLXArray([Float(0), 6, 0, 0, 0, 0, 6, 0, 0, 0, 0, 6, 0, 0, 0, 0], [1, 4, 4])
        let lowConfLogits = MLXArray([Float(6), -4, 0, 0, 6, 0, -4, 0, 6, 0, 0, -4, 0, 0, 0, 0], [1, 4, 4])
        let lossBeforeUnlearn = try UnlearningEvaluators.evaluateSimNPOLoss(logits: highConfLogits, labels: labels, attentionMask: mask)
        let lossAfterUnlearn = try UnlearningEvaluators.evaluateSimNPOLoss(logits: lowConfLogits, labels: labels, attentionMask: mask)
        #expect(lossBeforeUnlearn.isFinite && lossAfterUnlearn.isFinite)
        #expect(lossAfterUnlearn < lossBeforeUnlearn)

        let state = MLXRandom.RandomState(seed: 13266)
        let (frozenForget, frozenRetain, direction) = withRandomState(state) {
            let f = MLXRandom.normal([2, 6, 16], dtype: .float32) * Float(2.0)
            let r = MLXRandom.normal([2, 6, 16], dtype: .float32) * Float(0.5)
            let d = MLXArray((0 ..< 16).map { $0 % 2 == 0 ? Float(1.0) : Float(-1.0) })
            eval(f, r, d)
            return (f, r, d)
        }
        let breakdown = try UnlearningEvaluators.evaluateSRMULoss(
            updatedForget: frozenForget,
            frozenForget: frozenForget,
            updatedRetain: frozenRetain,
            frozenRetain: frozenRetain,
            direction: direction,
            config: SRMUConfig(cMap: 7.5, retainAlpha: 1200.0)
        )
        #expect(breakdown.retainLoss < 1e-8)
        #expect(breakdown.forgetLoss > 0)
        #expect(abs(breakdown.totalLoss - breakdown.forgetLoss) < 1e-6)
        #expect(breakdown.maxImportanceScore > 0)
    }

    @Test("Mandatory 4-Bit Knowledge Resurrection Gate passes genuine erasure on TinyModel(.qwen3Small)")
    func fourBitResurrectionGatePassesGenuineErasure() throws {
        let model = try TinyModel.make(.qwen3Small)
        let down = try #require(MoEHardExcision.resolveModule(at: "model.layers.0.mlp.down_proj", in: model) as? Linear)
        let (origW, _) = try MoEHardExcision.extractDenseWeight(from: down)
        let targetDir = MLXArray([Float(1)] + Array(repeating: Float(0), count: 63), [64])
        let stronglyErased = try NullSpaceAbliteration.applyMPOA(
            weight: origW, direction: targetDir, config: MPOAConfig(alpha: 1.0, side: .write, preserveRowNorms: false)
        )
        let passVerdict = try KnowledgeResurrectionGate.enforceGate(
            originalWeight: origW,
            editedWeight: stronglyErased,
            targetDirection: targetDir,
            side: .write,
            config: KnowledgeResurrectionConfig(maxResurrectionRatio: 0.15, quantizationBits: 4, groupSize: 64)
        )
        #expect(passVerdict.passed)
        #expect(passVerdict.erasureEfficiency > 0.99)
        #expect(passVerdict.resurrectionScore < 0.05)
    }

    @Test("Mandatory 4-Bit Knowledge Resurrection Gate fails closed on 4-bit lattice resurrection and invalid metrics (DJ-10)")
    func fourBitResurrectionGateFailsClosedOnResurrectionAndErrors() throws {
        var shallowOrig = Array(repeating: Float(0.0), count: 64 * 64)
        var shallowEdit = Array(repeating: Float(0.0), count: 64 * 64)
        shallowOrig[0] = 10.0
        shallowOrig[1] = -10.0
        shallowEdit[0] = 10.0
        shallowEdit[1] = -10.0
        for col in 2 ..< 64 {
            shallowOrig[col] = col.isMultiple(of: 2) ? 1.25 : 0.0
            shallowEdit[col] = col.isMultiple(of: 2) ? 0.65 : 0.60
        }
        let resOrig = MLXArray(shallowOrig, [64, 64])
        let resEdit = MLXArray(shallowEdit, [64, 64])
        let altPattern = (2 ..< 64).map { $0.isMultiple(of: 2) ? Float(1.0) : Float(-1.0) }
        let readBasis = MLXArray([Float(0), 0] + altPattern, [64])
        let config = KnowledgeResurrectionConfig(maxResurrectionRatio: 0.05, quantizationBits: 4, groupSize: 64)
        let failVerdict = try KnowledgeResurrectionGate.evaluateWeightResurrection(
            originalWeight: resOrig, editedWeight: resEdit, targetDirection: readBasis, side: .read, config: config
        )
        #expect(!failVerdict.passed)
        #expect(failVerdict.status == .resurrected)
        #expect(failVerdict.resurrectionScore > 0.05)
        #expect(throws: HardExcisionError.self) {
            _ = try KnowledgeResurrectionGate.enforceGate(
                originalWeight: resOrig, editedWeight: resEdit, targetDirection: readBasis, side: .read, config: config
            )
        }
        let nanVerdict = ResurrectionGateCore.evaluateVerdict(baselineEnergy: .nan, postEditEnergy: 0, postQuantEnergy: 0)
        #expect(nanVerdict.status == .failedClosed && !nanVerdict.passed)

        let model = try TinyModel.make(.qwen3Small)
        #expect(throws: HardExcisionError.self) {
            _ = try KnowledgeResurrectionGate.enforceModelLayerGate(
                originalWeight: resOrig, editedModel: model, modulePath: "model.layers.99.nonexistent", targetDirection: readBasis
            )
        }
    }
}

@Suite("Expert Hard Excision Core CPU (#1326)")
struct ExpertHardExcision1326CoreTests {
    @Test("Pure-CPU concurrent value-core planning, manifest patching, and resurrection verdict checks")
    func pureCPUValueCoreConcurrentTSan() async throws {
        let gates: [[Double]] = [
            [0.6, 0.0, 0.4, 0.0],
            [0.0, 0.7, 0.3, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.2, 0.0, 0.8, 0.0],
        ]
        let norms: [[Double]] = [
            [2.0, 0.5, 1.5, 0.1],
            [0.4, 2.2, 1.2, 0.1],
            [1.8, 1.9, 0.3, 0.1],
            [1.1, 0.5, 2.5, 0.1],
        ]
        let sampleConfig = Data(#"{"model_type":"qwen3_moe","num_experts":4,"num_experts_per_tok":2}"#.utf8)

        try await withThrowingTaskGroup(of: Bool.self) { group in
            for _ in 0 ..< 8 {
                group.addTask {
                    let saliency = try HardExcisionSelectionPlanner.computeFirstOrderSaliency(
                        gateWeights: gates, expertNorms: norms, spec: .reap
                    )
                    let plan = try HardExcisionSelectionPlanner.computeOptEPSelection(
                        gateWeights: gates, expertNorms: norms, removeCount: 1, topK: 2
                    )
                    let manifest = try HardExcisionConfigManifest(
                        originalNumExperts: 4,
                        numExpertsPerToken: 2,
                        excisedExpertIndices: plan.excisedIndices,
                        scaleRule: .keepRaw
                    )
                    let patched = try manifest.applyToConfigJSON(sampleConfig)
                    let decoded = try JSONSerialization.jsonObject(with: patched) as? [String: Any]
                    let ok = ResurrectionGateCore.evaluateVerdict(
                        baselineEnergy: 10.0, postEditEnergy: 0.05, postQuantEnergy: 0.2
                    ).passed
                    let resurrected = !ResurrectionGateCore.evaluateVerdict(
                        baselineEnergy: 10.0, postEditEnergy: 0.05, postQuantEnergy: 4.0
                    ).passed
                    return saliency[3] == 0.0
                        && plan.excisedIndices == [3]
                        && (decoded?["num_experts"] as? Int) == 3
                        && ok && resurrected
                }
            }
            for try await passed in group {
                #expect(passed)
            }
        }
    }
}
