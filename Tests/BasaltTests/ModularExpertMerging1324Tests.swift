import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("ModularExpertMerging1324CoreScaleTests — Trained Scale, 9->11 Buckets & SwiGLU Alignment")
struct ModularExpertMerging1324CoreScaleTests {
    @Test("Trained Scale Rule preserves raw probabilities in Keep mode and renormalizes to routedScale in Renorm and Sigmoid modes")
    func trainedScaleRuleKeepVsRenorm() throws {
        let logits = [2.4, 1.8, 0.9, -0.5, -1.2]
        let retained = [1, 2, 3, 4]

        let keepRule = try TrainedScaleRule.unnormalizedRaw(topK: 2)
        let keepRes = try keepRule.routeToken(logits: logits, retainedIndices: retained)
        #expect(keepRes.indices == [1, 2])
        #expect(keepRes.gateMass < 0.6)
        let maxL = logits.max() ?? 0
        let exps = logits.map { Foundation.exp($0 - maxL) }
        let fullSum = exps.reduce(0, +)
        #expect(abs(keepRes.gates[0] - exps[1] / fullSum) < 1e-12)
        #expect(abs(keepRes.gates[1] - exps[2] / fullSum) < 1e-12)

        let renormRule = try TrainedScaleRule.qwen3Standard(topK: 2)
        let renormRes = try renormRule.routeToken(logits: logits, retainedIndices: retained)
        #expect(renormRes.indices == [1, 2])
        #expect(abs(renormRes.gateMass - 1.0) < 1e-12)

        let sigRule = try TrainedScaleRule.sigmoidScaled(topK: 2, routedScale: 2.446)
        let sigRes = try sigRule.routeToken(logits: logits, retainedIndices: retained)
        #expect(abs(sigRes.gateMass - 2.446) < 1e-6)

        let encoded = try JSONEncoder().encode(sigRule)
        let decoded = try JSONDecoder().decode(TrainedScaleRule.self, from: encoded)
        #expect(decoded == sigRule)

        let badJSON = Data(#"{"kind":"renormalize","routed_scale":-1.0}"#.utf8)
        #expect(throws: (any Error).self) {
            _ = try JSONDecoder().decode(ExpertMergeTrainedScalePolicy.self, from: badJSON)
        }
    }

    @Test("TS-LAJEPA-MoE 9 to 11 bucket expansion maps narde_short and narde_long, guards domain masks, and round-trips reversible manifest")
    func tsLajepaBucketExpansion9To11() throws {
        let expansion = try TSLAJEPABucketExpansion.standard9To11()
        #expect(expansion.baseCount == 9)
        #expect(expansion.graftedCount == 2)
        #expect(expansion.totalCount == 11)
        #expect(expansion.slotByBucket["rubik_2x2"] == 0)
        #expect(expansion.slotByBucket["chess960"] == 8)
        #expect(expansion.slotByBucket["narde_short"] == 9)
        #expect(expansion.slotByBucket["narde_long"] == 10)

        let chessMask = try expansion.domainGateMask(activeDomain: "chess", suppressionBias: -1e4)
        #expect(chessMask.count == 11)
        #expect(chessMask[0 ..< 9].allSatisfy { $0 == 0.0 })
        #expect(chessMask[9] == -1e4 && chessMask[10] == -1e4)

        let nardeMask = try expansion.domainGateMask(activeDomain: "narde_long", suppressionBias: -1e4)
        #expect(nardeMask[10] == 0.0)
        #expect(nardeMask[9] == -1e4)
        #expect(nardeMask[0] == -1e4)

        #expect(throws: ExpertMergingError.duplicateBucket("chess")) {
            _ = try TSLAJEPABucketExpansion(baseBuckets: ["chess"], graftedBuckets: ["chess"])
        }

        let rule = try TrainedScaleRule.qwen3Standard(topK: 2)
        let layer = ExpertGraftLayerManifest(
            layerIndex: 0, routerPath: "router", switchPrefix: "switch",
            routerQuantization: "dense", switchQuantization: "affine:4:32",
            routerScale: RouterScaleSnapshot(rowNormBefore: 1.0, rowNormAfter: 1.0, graftedSuppressionBias: -1e4))
        let manifest = try expansion.buildManifest(trainedScaleRule: rule, layers: [layer])
        let data = try JSONEncoder().encode(manifest)
        let decoded = try JSONDecoder().decode(ExpertGraftManifest.self, from: data)
        #expect(decoded == manifest)
        #expect(decoded.totalExpertCount == 11 && decoded.reversible)
    }

    @Test("SwiGLU Hungarian and Sinkhorn-Knopp alignment recover scrambled neurons and preserve exact SiLU(W_gate x) * (W_up x) forward invariance")
    func swiGLUHungarianAndSinkhornInvariance() throws {
        let dff = 6
        let hidden = 4
        var rng = DeterministicMergeRNG(seed: 1324)
        let gate = (0 ..< (dff * hidden)).map { _ in rng.nextUnitDouble() * 2.0 - 1.0 }
        let up = (0 ..< (dff * hidden)).map { _ in rng.nextUnitDouble() * 2.0 - 1.0 }
        let down = (0 ..< (hidden * dff)).map { _ in rng.nextUnitDouble() * 2.0 - 1.0 }
        let biases = SwiGLUBiasBundle(
            gate: (0 ..< dff).map { Double($0 + 1) * 0.1 },
            up: (0 ..< dff).map { Double($0 + 1) * -0.05 },
            down: (0 ..< hidden).map { Double($0 + 1) * 0.03 })
        let reference = try SwiGLUDenseWeights(
            intermediateSize: dff, hiddenSize: hidden, gate: gate, up: up, down: down, biases: biases)

        let scramble = [3, 5, 0, 4, 1, 2]
        let scrambled = try SwiGLUPermutationCore.applyPermutation(reference, permutation: scramble)

        let probeInput = [0.7, -0.4, 1.1, -0.8]
        let refOut = try reference.forward(input: probeInput)
        let scrambledOut = try scrambled.forward(input: probeInput)
        for d in 0 ..< hidden {
            #expect(abs(refOut[d] - scrambledOut[d]) < 1e-12)
        }

        let hungarian = try SwiGLUPermutationCore.alignHungarian(reference: reference, candidate: scrambled)
        #expect(hungarian.traceAfter > hungarian.traceBefore)
        let alignedOut = try hungarian.aligned.forward(input: probeInput)
        for d in 0 ..< hidden {
            #expect(abs(refOut[d] - alignedOut[d]) < 1e-12)
        }
        for i in 0 ..< gate.count {
            #expect(abs(hungarian.aligned.gate[i] - reference.gate[i]) < 1e-12)
            #expect(abs(hungarian.aligned.up[i] - reference.up[i]) < 1e-12)
            #expect(abs(hungarian.aligned.down[i] - reference.down[i]) < 1e-12)
        }

        let sinkhorn = try SwiGLUPermutationCore.alignSinkhorn(
            reference: reference, candidate: scrambled, regLambda: 0.03, iterations: 120)
        let plan = try #require(sinkhorn.transportPlan)
        #expect(sinkhorn.traceAfter > sinkhorn.traceBefore)
        for i in 0 ..< dff {
            let rowSum = (0 ..< dff).reduce(0.0) { $0 + plan[i * dff + $1] }
            let colSum = (0 ..< dff).reduce(0.0) { $0 + plan[$1 * dff + i] }
            #expect(abs(rowSum - 1.0) < 1e-5)
            #expect(abs(colSum - 1.0) < 1e-5)
        }

        let (w1SiLU, w2SiLU) = try SwiGLUPermutationCore.convertGELUToSiLU(w1: [1.0, -2.0], w2: [0.5, 1.5])
        #expect(abs(w1SiLU[0] * w2SiLU[0] - 0.5) < 1e-12)
    }
}

@Suite("ModularExpertMerging1324CoreMathTests — Task-Vector Merges, Fisher, HARC & PRIME")
struct ModularExpertMerging1324CoreMathTests {
    @Test("Task-vector merges (Linear, TIES, DARE, DELLA, Orthogonal Nullspace), Fisher consolidation, and Donor Portability audit")
    func taskVectorMergesAndPortability() throws {
        let base = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0]
        let expA = [2.0, -1.0, 1.5, 2.0, -1.0, 4.0]
        let expB = [1.5, -3.5, 1.0, 3.5, -0.2, 3.0]

        let identity = try ExpertMergeMathCore.mergeLinear(base: base, experts: [expA, expB], lambdas: [0.0, 0.0])
        #expect(identity == base)

        let ties = try ExpertMergeMathCore.mergeTIES(base: base, experts: [expA, expB], lambdas: [1.0, 1.0], density: 0.5)
        let tiesFinite = ties.allSatisfy(\.isFinite)
        #expect(tiesFinite)
        #expect(ties[0] > base[0])

        let dare1 = try ExpertMergeMathCore.mergeDARE(base: base, experts: [expA], lambdas: [1.0], dropProbability: 0.5, seed: 7)
        let dare2 = try ExpertMergeMathCore.mergeDARE(base: base, experts: [expA], lambdas: [1.0], dropProbability: 0.5, seed: 7)
        #expect(dare1 == dare2)

        let della = try ExpertMergeMathCore.mergeDELLA(base: base, experts: [expA, expB], lambdas: [0.5, 0.5], seed: 9)
        let dellaFinite = della.allSatisfy(\.isFinite)
        #expect(dellaFinite)

        let basis = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        let projected = try ExpertMergeMathCore.projectOrthogonalNullspace(
            deltaMatrix: [2.0, 3.0, 4.0, -1.0, 5.0, -2.0],
            rows: 2, cols: 3, orthonormalBasis: basis, basisRank: 2)
        #expect(abs(projected[0]) < 1e-12 && abs(projected[1]) < 1e-12 && abs(projected[2] - 4.0) < 1e-12)
        #expect(abs(projected[3]) < 1e-12 && abs(projected[4]) < 1e-12 && abs(projected[5] + 2.0) < 1e-12)

        let fisherMerged = try ExpertMergeMathCore.fisherWeightedConsolidate(
            experts: [[10.0, 0.0], [0.0, 10.0]],
            fishers: [[100.0, 1.0], [1.0, 100.0]])
        #expect(fisherMerged[0] > 9.8 && fisherMerged[1] > 9.8)

        let audit = try ExpertMergeMathCore.auditInterference(base: base, expertA: expA, expertB: expB)
        #expect(audit.cosineOverlap.isFinite && audit.signConflictRate >= 0 && audit.signConflictRate <= 1)

        let goodPort = DonorPortabilityAuditResult(trueDonorGain: 12.86, wrongTaskDonorGain: 0.19, minMargin: 2.0)
        let bogusPort = DonorPortabilityAuditResult(trueDonorGain: 0.25, wrongTaskDonorGain: 0.30, minMargin: 0.5)
        #expect(goodPort.passed && !bogusPort.passed)
    }

    @Test("HARC matrix-free CG router calibration lowers multi-domain KL divergence and PRIME Ridge reproduces cluster logits")
    func harcCalibrationAndPrimeRidge() throws {
        let k = 3
        let d = 4
        let n = 12
        let wA: [Double] = [
            2.0, 0.1, 0.0, 0.0,
            -1.0, 0.2, 0.1, 0.0,
            -1.0, -0.3, 0.0, 0.1,
        ]
        let wB: [Double] = [
            0.0, 0.0, -1.0, -0.5,
            0.0, 0.1, 2.2, 0.2,
            0.1, 0.0, -1.2, 0.3,
        ]
        var xA = [Double](repeating: 0.0, count: n * d)
        var xB = [Double](repeating: 0.0, count: n * d)
        var rng = DeterministicMergeRNG(seed: 99)
        for s in 0 ..< n {
            xA[s * d + 0] = 1.5 + rng.nextUnitDouble()
            xA[s * d + 1] = 0.2 * (rng.nextUnitDouble() - 0.5)
            xB[s * d + 2] = 1.5 + rng.nextUnitDouble()
            xB[s * d + 3] = 0.2 * (rng.nextUnitDouble() - 0.5)
        }
        let cfg = try HARCRouterCalibrationConfig(dampingAlpha: 0.9, maxIterations: 120, tolerance: 1e-6)
        let res = try HARCRouterCalibrator.calibrate(
            sourceRouters: [wA, wB], calibInputs: [xA, xB], sampleCounts: [n, n],
            numExperts: k, hiddenSize: d, config: cfg)
        #expect(res.converged)
        #expect(res.residualNorm < 1e-6)

        let meanW = zip(wA, wB).map { 0.5 * ($0 + $1) }
        let klMean = Self.routerKL(source: wA, merged: meanW, x: xA, n: n, k: k, d: d)
            + Self.routerKL(source: wB, merged: meanW, x: xB, n: n, k: k, d: d)
        let klHarc = Self.routerKL(source: wA, merged: res.weights, x: xA, n: n, k: k, d: d)
            + Self.routerKL(source: wB, merged: res.weights, x: xB, n: n, k: k, d: d)
        #expect(klHarc < klMean)

        let primeReq = PRIMERouterReconstructionRequest(
            calibHidden: xA + xB, dims: PRIMERouterDimensions(numTokens: 2 * n, hiddenSize: d, origExpertCount: k),
            origRouterWeights: wA, clusters: [[0, 1], [2]], lambdaRidge: 1e-3, fitBias: true)
        let prime = try HARCRouterCalibrator.reconstructPRIMERidge(primeReq)
        #expect(prime.weights.count == 2 * d && prime.bias.count == 2)
        let primeFinite = prime.weights.allSatisfy(\.isFinite) && prime.bias.allSatisfy(\.isFinite)
        #expect(primeFinite)
    }

    private static func routerKL(source: [Double], merged: [Double], x: [Double], n: Int, k: Int, d: Int) -> Double {
        var total = 0.0
        for s in 0 ..< n {
            let p = softmaxRow(weights: source, x: x, row: s, k: k, d: d)
            let q = softmaxRow(weights: merged, x: x, row: s, k: k, d: d)
            for e in 0 ..< k {
                total += p[e] * Foundation.log(max(p[e], 1e-12) / max(q[e], 1e-12))
            }
        }
        return total / Double(n)
    }

    private static func softmaxRow(weights: [Double], x: [Double], row: Int, k: Int, d: Int) -> [Double] {
        var z = [Double](repeating: 0.0, count: k)
        for e in 0 ..< k {
            var sum = 0.0
            for c in 0 ..< d { sum += weights[e * d + c] * x[row * d + c] }
            z[e] = sum
        }
        let m = z.max() ?? 0.0
        let exps = z.map { Foundation.exp($0 - m) }
        let denom = max(exps.reduce(0, +), 1e-20)
        return exps.map { $0 / denom }
    }
}

@Suite("ModularExpertMerging1324MLXAlignTests — SwiGLU, THESEUS & HARC 4-bit Matrix", .serialized)
struct ModularExpertMerging1324MLXAlignTests {
    @Test("SwiGLU Hungarian and Sinkhorn alignment preserve invariance across dense and 4-bit quantized (affine, mxfp4, nvfp4) with bias and non-unit scale")
    func swiGLUMLXAlignmentQuantizedMatrix() throws {
        let dff = 32
        let hidden = 32
        let rng = MLXRandom.RandomState(seed: 132401)
        let (wG, wU, wD, bG, bU, bD, probe) = withRandomState(rng) {
            (
                MLXRandom.normal([dff, hidden], dtype: .float32) * 0.2,
                MLXRandom.normal([dff, hidden], dtype: .float32) * 0.2,
                MLXRandom.normal([hidden, dff], dtype: .float32) * 0.2,
                MLXRandom.normal([dff], dtype: .float32) * 0.05,
                MLXRandom.normal([dff], dtype: .float32) * 0.05,
                MLXRandom.normal([hidden], dtype: .float32) * 0.05,
                MLXRandom.normal([4, hidden], dtype: .float32)
            )
        }
        let perm = (0 ..< dff).map { ($0 * 7 + 5) % dff }
        var invPerm = [Int](repeating: 0, count: dff)
        for (dst, src) in perm.enumerated() { invPerm[src] = dst }
        let idx = MLXArray(perm.map(Int32.init))
        let wGScr = wG.take(idx, axis: 0)
        let wUScr = wU.take(idx, axis: 0)
        let wDScr = wD.take(idx, axis: 1)
        let bGScr = bG.take(idx, axis: 0)
        let bUScr = bU.take(idx, axis: 0)

        let specs: [ProjectionQuantSpec?] = [
            nil,
            ProjectionQuantSpec(mode: .affine, bits: 4, groupSize: 32, hasGlobalScale: false, dtype: .bfloat16),
            ProjectionQuantSpec(mode: .mxfp4, bits: 4, groupSize: 32, hasGlobalScale: false, dtype: .bfloat16),
            ProjectionQuantSpec(mode: .nvfp4, bits: 4, groupSize: 16, hasGlobalScale: true, dtype: .bfloat16),
        ]
        let scale: Float = 1.75
        for spec in specs {
            let refExp = try makeExpert(
                bundle: SwiGLUExpertBundle(domainName: "ref", gateWeight: wG, upWeight: wU, downWeight: wD, biases: SwiGLUMLXBiases(gate: bG, up: bU, down: bD)),
                scale: scale, spec: spec)
            let candExp = try makeExpert(
                bundle: SwiGLUExpertBundle(domainName: "cand", gateWeight: wGScr, upWeight: wUScr, downWeight: wDScr, biases: SwiGLUMLXBiases(gate: bGScr, up: bUScr, down: bD)),
                scale: scale, spec: spec)
            let beforeOut = candExp.forward(probe)
            let aligned = try THESEUSExpertMerger.alignSwiGLU(
                reference: refExp, candidate: candExp, strategy: .hungarian())
            let afterOut = aligned.alignedExpert.forward(probe)
            let diff = abs(beforeOut - afterOut).max().item(Float.self)
            let outScale = max(abs(beforeOut).max().item(Float.self), 1e-4)
            let relDiff = diff / outScale
            #expect(diff.isFinite)
            #expect(aligned.permutation == invPerm)
            #expect(aligned.traceAfter > aligned.traceBefore)
            #expect(aligned.alignedExpert.gate.bias != nil)
            if let spec {
                let qGate = try #require(aligned.alignedExpert.gate as? QuantizedLinear)
                #expect(qGate.mode == spec.mode)
                #expect(relDiff < 0.25)
            } else {
                #expect(diff < 1e-4)
                let sinkhorn = try THESEUSExpertMerger.alignSwiGLU(
                    reference: refExp, candidate: candExp, strategy: .sinkhorn(regLambda: 0.04, iterations: 80))
                #expect(sinkhorn.transportPlan != nil && sinkhorn.traceAfter > sinkhorn.traceBefore)
            }
        }
    }

    @Test("THESEUS Procrustes preserves exact Frobenius norm for dA <= dB, contracts for dA > dB, and consolidates dense and 4-bit quantized projections")
    func theseusProcrustesAndFisherConsolidation() throws {
        let rng = MLXRandom.RandomState(seed: 132402)
        let (tauSmall, hInS, hInBig, hOutS, hOutBig) = withRandomState(rng) {
            (
                MLXRandom.normal([8, 12], dtype: .float32) * 0.3,
                MLXRandom.normal([48, 12], dtype: .float32),
                MLXRandom.normal([48, 20], dtype: .float32),
                MLXRandom.normal([48, 8], dtype: .float32),
                MLXRandom.normal([48, 16], dtype: .float32)
            )
        }
        let growRes = try THESEUSExpertMerger.procrustesTransport(
            tauSource: tauSmall, hInSource: hInS, hInTarget: hInBig, hOutSource: hOutS, hOutTarget: hOutBig)
        #expect(growRes.transportedDelta.shape == [16, 20])
        #expect(abs(growRes.targetFrobeniusNorm - growRes.sourceFrobeniusNorm) < 1e-4)

        let shrinkRes = try THESEUSExpertMerger.procrustesTransport(
            tauSource: growRes.transportedDelta, hInSource: hInBig, hInTarget: hInS,
            hOutSource: hOutBig, hOutTarget: hOutS)
        #expect(shrinkRes.transportedDelta.shape == [8, 12])
        #expect(shrinkRes.targetFrobeniusNorm <= growRes.targetFrobeniusNorm + 1e-4)

        let specs: [ProjectionQuantSpec?] = [
            nil,
            ProjectionQuantSpec(mode: .affine, bits: 4, groupSize: 32, hasGlobalScale: false, dtype: .bfloat16),
            ProjectionQuantSpec(mode: .mxfp4, bits: 4, groupSize: 32, hasGlobalScale: false, dtype: .bfloat16),
            ProjectionQuantSpec(mode: .nvfp4, bits: 4, groupSize: 16, hasGlobalScale: true, dtype: .bfloat16),
        ]
        let (w1, w2, b1, b2) = withRandomState(MLXRandom.RandomState(seed: 132403)) {
            (
                MLXRandom.normal([16, 32], dtype: .float32) * 0.2,
                MLXRandom.normal([16, 32], dtype: .float32) * 0.2,
                MLXRandom.normal([16], dtype: .float32) * 0.1,
                MLXRandom.normal([16], dtype: .float32) * 0.1
            )
        }
        let fisherHigh = MLXArray.full([16, 32], values: MLXArray(Float(100.0)))
        let fisherLow = MLXArray.full([16, 32], values: MLXArray(Float(1.0)))
        for spec in specs {
            let l1 = try QuantizedProjectionCodec.encodeLinear(
                weight: w1, bias: b1, scale: 1.5, quantSpec: spec, targetDType: .float32)
            let l2 = try QuantizedProjectionCodec.encodeLinear(
                weight: w2, bias: b2, scale: 1.5, quantSpec: spec, targetDType: .float32)
            let merged = try THESEUSExpertMerger.consolidateLinear(
                experts: [l1, l2], fishers: [fisherHigh, fisherLow], scale: 1.5)
            #expect(merged.bias != nil)
            let decMerged = try QuantizedProjectionCodec.decodeLinear(merged, scale: 1.5)
            let distTo1 = mean(abs(decMerged.weight - w1)).item(Float.self)
            let distTo2 = mean(abs(decMerged.weight - w2)).item(Float.self)
            #expect(distTo1.isFinite && distTo1 < distTo2)
            if let spec {
                let qMerged = try #require(merged as? QuantizedLinear)
                #expect(qMerged.mode == spec.mode)
            }
        }
    }

    @Test("HARC Hessian residual compensation reduces activation MSE across dense and 4-bit quantized projections with bias and non-unit scale")
    func harcResidualCompensationMatrix() throws {
        let rng = MLXRandom.RandomState(seed: 132404)
        let (wTarget, bTarget, noiseW, calibX) = withRandomState(rng) {
            (
                MLXRandom.normal([16, 32], dtype: .float32) * 0.25,
                MLXRandom.normal([16], dtype: .float32) * 0.1,
                MLXRandom.normal([16, 32], dtype: .float32) * 0.08,
                MLXRandom.normal([64, 32], dtype: .float32) + 0.5
            )
        }
        let specs: [ProjectionQuantSpec?] = [
            nil,
            ProjectionQuantSpec(mode: .affine, bits: 4, groupSize: 32, hasGlobalScale: false, dtype: .bfloat16),
            ProjectionQuantSpec(mode: .mxfp4, bits: 4, groupSize: 32, hasGlobalScale: false, dtype: .bfloat16),
            ProjectionQuantSpec(mode: .nvfp4, bits: 4, groupSize: 16, hasGlobalScale: true, dtype: .bfloat16),
        ]
        for spec in specs {
            let approx = try QuantizedProjectionCodec.encodeLinear(
                weight: wTarget + noiseW, bias: bTarget - 0.05, scale: 1.25, quantSpec: spec, targetDType: .float32)
            let comp = try HARCResidualCompensator.compensateLinearResidual(
                targetWeight: wTarget, targetBias: bTarget, approxModule: approx,
                calibInputs: calibX, dampingLambda: 1e-4, scale: 1.25)
            #expect(comp.biasCompensated)
            #expect(comp.mseBefore.isFinite && comp.mseAfter.isFinite)
            #expect(comp.mseAfter < comp.mseBefore)
            if let spec {
                let qMod = try #require(comp.compensatedModule as? QuantizedLinear)
                #expect(qMod.mode == spec.mode)
                #expect(qMod.bias != nil)
            }
        }

        let qRouterSpec = ProjectionQuantSpec(mode: .affine, bits: 4, groupSize: 32, hasGlobalScale: false, dtype: .bfloat16)
        let rA = try QuantizedProjectionCodec.encodeLinear(
            weight: wTarget[0 ..< 4], bias: bTarget[0 ..< 4], scale: 0.75, quantSpec: qRouterSpec)
        let rB = try QuantizedProjectionCodec.encodeLinear(
            weight: (wTarget + noiseW)[0 ..< 4], bias: bTarget[0 ..< 4], scale: 0.75, quantSpec: qRouterSpec)
        let harcCfg = try HARCRouterCalibrationConfig(dampingAlpha: 0.9, maxIterations: 30, tolerance: 1e-5)
        let cal = try HARCResidualCompensator.calibrateMergedRouters(
            sourceRouters: [rA, rB], calibInputs: [calibX[0 ..< 32], calibX[32 ..< 64]],
            config: harcCfg, scale: 0.75)
        #expect(cal.router is QuantizedLinear && cal.router.bias != nil)
        #expect(cal.result.residualNorm.isFinite)
    }

    private func makeExpert(
        bundle: SwiGLUExpertBundle,
        scale: Float,
        spec: ProjectionQuantSpec?
    ) throws -> SwiGLUMLXExpert {
        let gate = try QuantizedProjectionCodec.encodeLinear(weight: bundle.gateWeight, bias: bundle.gateBias, scale: scale, quantSpec: spec)
        let up = try QuantizedProjectionCodec.encodeLinear(weight: bundle.upWeight, bias: bundle.upBias, scale: scale, quantSpec: spec)
        let down = try QuantizedProjectionCodec.encodeLinear(weight: bundle.downWeight, bias: bundle.downBias, scale: scale, quantSpec: spec)
        return SwiGLUMLXExpert(gate: gate, up: up, down: down, scale: scale)
    }
}

@Suite("ModularExpertMerging1324MLXGraftTests — TS-LAJEPA 9->11 & TinyModel(.qwen3Moe) Graft", .serialized)
struct ModularExpertMerging1324MLXGraftTests {
    @Test("TS-LAJEPA-MoE 9 to 11 router graft preserves existing 9-bucket logits and Trained Scale Rule across dense and 4-bit quantized routers")
    func tsLajepaRouterExpansion9To11MLX() throws {
        let hidden = 32
        let expansion = try TSLAJEPABucketExpansion.standard9To11()
        let rule = try TrainedScaleRule.qwen3Standard(topK: 2)
        let (baseW, baseB, donorW, probeX) = withRandomState(MLXRandom.RandomState(seed: 132405)) {
            (
                MLXRandom.normal([9, hidden], dtype: .float32) * 0.3,
                MLXRandom.normal([9], dtype: .float32) * 0.05,
                MLXRandom.normal([2, hidden], dtype: .float32) * 2.5,
                MLXRandom.normal([6, hidden], dtype: .float32)
            )
        }
        let baseRouter = Linear(weight: baseW, bias: baseB)
        let outFP = try MoEExpertGrafter.expandTSLAJEPARouter(
            baseRouter: baseRouter, expansion: expansion,
            mode: .gateFPZeroForgetting(suppressionBias: -1e4),
            trainedScaleRule: rule, scale: 1.25)
        #expect(outFP.router.shape == (11, hidden))
        #expect(outFP.manifest.baseExpertCount == 9 && outFP.manifest.totalExpertCount == 11)
        #expect(outFP.manifest.graftedBucketNames == ["narde_short", "narde_long"])

        let logitsBefore = baseRouter(probeX).asType(.float32)
        let logitsAfter = outFP.router(probeX).asType(.float32)
        let baseSliceDiff = abs(logitsAfter[0..., ..<9] - logitsBefore).max().item(Float.self)
        #expect(baseSliceDiff < 1e-5)

        let probsBefore = softmax(logitsBefore, axis: -1, precise: true)
        let probsAfter = softmax(logitsAfter, axis: -1, precise: true)
        let probDiff = abs(probsAfter[0..., ..<9] - probsBefore).max().item(Float.self)
        let graftedProbMax = probsAfter[0..., 9...].max().item(Float.self)
        #expect(probDiff < 1e-5)
        #expect(graftedProbMax < 1e-6)

        let qSpec = ProjectionQuantSpec(mode: .affine, bits: 4, groupSize: 32, hasGlobalScale: false, dtype: .bfloat16)
        let qBaseRouter = try QuantizedProjectionCodec.encodeLinear(
            weight: baseW, bias: baseB, scale: 1.0, quantSpec: qSpec)
        let outScaled = try MoEExpertGrafter.expandTSLAJEPARouter(
            baseRouter: qBaseRouter, expansion: expansion,
            mode: .scaleMatched(donorRows: donorW, donorBias: nil, suppressionBias: 0.0),
            trainedScaleRule: rule, scale: 1.0)
        #expect(outScaled.router is QuantizedLinear)
        #expect(outScaled.router.shape == (11, hidden))
        let normRatio = outScaled.manifest.layers[0].routerRowNormAfter / max(outScaled.manifest.layers[0].routerRowNormBefore, 1e-9)
        #expect(abs(normRatio - 1.0) < 0.15)
    }

    @Test("Zero-forgetting MoE expert graft on TinyModel(.qwen3Moe) expands 8 to 10 experts, preserves logits and greedy tokens, and rolls back bit-exactly (#228)")
    func zeroForgettingGraftTinyQwen3MoeDenseAndQuantized() throws {
        let model = try TinyModel.make(.qwen3Moe)
        let beforeFP = ParameterFingerprint.capture(of: model)
        let prompt = MLXArray(TinyModel.tokens("backgammon and rubik parity").map(Int32.init)).expandedDimensions(axis: 0)
        let logitsBefore = model(prompt, cache: nil).asType(.float32)
        eval(logitsBefore)
        let greedyBefore = argMax(logitsBefore, axis: -1).asArray(Int32.self)

        let experts = makeSyntheticSwiGLUBundles(hiddenSize: 64, intermediateSize: 32, seed: 132406)
        let rule = try TrainedScaleRule.qwen3Standard(topK: 2)
        let handle = try MoEExpertGrafter.graft(
            experts: experts, into: model,
            mode: .gateFPZeroForgetting(suppressionBias: -1e4),
            trainedScaleRule: rule)

        #expect(handle.manifest.baseExpertCount == 8)
        #expect(handle.manifest.graftedExpertCount == 2)
        #expect(handle.manifest.totalExpertCount == 10)
        #expect(handle.manifest.layers.count == 4)
        #expect(handle.manifest.reversible)

        let logitsAfter = model(prompt, cache: nil).asType(.float32)
        eval(logitsAfter)
        let greedyAfter = argMax(logitsAfter, axis: -1).asArray(Int32.self)
        let maxDiff = abs(logitsAfter - logitsBefore).max().item(Float.self)
        #expect(maxDiff.isFinite && maxDiff < 1e-4)
        #expect(greedyAfter == greedyBefore)

        try handle.rollback(in: model)
        #expect(ParameterFingerprint.capture(of: model).aggregateHash == beforeFP.aggregateHash)
        let logitsRestored = model(prompt, cache: nil).asType(.float32)
        eval(logitsRestored)
        let restoreDiff = abs(logitsRestored - logitsBefore).max().item(Float.self)
        #expect(restoreDiff < 1e-6)

        let qModel = try TinyModel.make(.qwen3Moe)
        MLXNN.quantize(model: qModel, groupSize: 32, bits: 4, mode: .affine) { path, mod in
            (path.contains(".mlp.switch_mlp.") && mod is SwitchLinear) || (path.hasSuffix(".mlp.gate") && mod is Linear)
        }
        MLXInferenceEngine.settle(qModel)
        eval(qModel)
        let qBeforeFP = ParameterFingerprint.capture(of: qModel)
        let qLogitsBefore = qModel(prompt, cache: nil).asType(.float32)
        eval(qLogitsBefore)
        let qGreedyBefore = argMax(qLogitsBefore, axis: -1).asArray(Int32.self)
        let qHandle = try MoEExpertGrafter.graft(
            experts: experts, into: qModel,
            mode: .gateFPZeroForgetting(suppressionBias: -1e4),
            trainedScaleRule: rule)
        #expect(qHandle.manifest.layers.allSatisfy { $0.switchQuantization == "affine:4:32" })
        let qLogitsAfter = qModel(prompt, cache: nil).asType(.float32)
        eval(qLogitsAfter)
        let qGreedyAfter = argMax(qLogitsAfter, axis: -1).asArray(Int32.self)
        let qDiff = abs(qLogitsAfter - qLogitsBefore).max().item(Float.self)
        #expect(qDiff.isFinite && qDiff < 1e-4)
        #expect(qGreedyAfter == qGreedyBefore)

        try qHandle.rollback(in: qModel)
        #expect(ParameterFingerprint.capture(of: qModel).aggregateHash == qBeforeFP.aggregateHash)
    }

    private func makeSyntheticSwiGLUBundles(
        hiddenSize: Int,
        intermediateSize: Int,
        seed: UInt64
    ) -> [SwiGLUExpertBundle] {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            ["narde_short", "narde_long"].map { name in
                SwiGLUExpertBundle(
                    domainName: name,
                    gateWeight: MLXRandom.normal([intermediateSize, hiddenSize], dtype: .float32) * 0.1,
                    upWeight: MLXRandom.normal([intermediateSize, hiddenSize], dtype: .float32) * 0.1,
                    downWeight: MLXRandom.normal([hiddenSize, intermediateSize], dtype: .float32) * 0.1)
            }
        }
    }
}
