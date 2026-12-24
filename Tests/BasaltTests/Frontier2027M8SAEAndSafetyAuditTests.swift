import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 SAE and Safety Audit Core Tests")
struct Frontier2027M8SAEAndSafetyAuditCoreTests {
    @Test("Executable SAE metrics contrast rare and balanced prevalence and saturate Int64 counts")
    func saeMetricsPrevalenceAndSaturation() throws {
        let counts = ExecutableSAEConfusion(tp: 90, fp: 5, tn: 95, fn: 10)
        let balanced = try ExecutableSAEAnnotationEvaluator.evaluate(counts: counts, expectedPrevalence: 0.5)
        let rare = try ExecutableSAEAnnotationEvaluator.evaluate(counts: counts, expectedPrevalence: 1e-4)
        #expect(balanced.prevalenceAdjustedPrecision > 0.9)
        #expect(rare.prevalenceAdjustedPrecision < 0.01)
        #expect(rare.prevalenceAdjustedF1 < balanced.prevalenceAdjustedF1)
        #expect(balanced.precision == 90.0 / 95.0)
        #expect(balanced.recall == 0.9)
        let encoded = try rare.encodeJSON()
        let decoded = try ExecutableSAEAnnotationMetrics.decodeJSON(encoded)
        #expect(decoded == rare)
        let empty = try ExecutableSAEAnnotationEvaluator.evaluate(featureFired: [], ruleFired: [], expectedPrevalence: 0.5)
        #expect(empty.precision == 0.0 && empty.recall == 0.0 && empty.matthewsCorrelation == 0.0)
        var maxed = ExecutableSAEConfusion(tp: Int64.max, fp: 0, tn: 0, fn: 0)
        maxed.record(featureFired: true, ruleFired: true)
        #expect(maxed.tp == Int64.max)
        #expect(ExecutableSAEConfusion.saturatingAdd(Int64.min, -1) == Int64.min)
        #expect(throws: BasaltError.self) {
            _ = try ExecutableSAEAnnotationEvaluator.evaluate(counts: counts, expectedPrevalence: 0.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try ExecutableSAEAnnotationEvaluator.evaluate(counts: counts, expectedPrevalence: 1.0)
        }
    }

    @Test("SAE-Lock validates specs, handles collinear columns, and fails closed to zero on dead features")
    func saeLockSpecCollinearAndDeadZeroLock() throws {
        #expect(throws: BasaltError.self) { _ = try SAELockSpec(saeDim: 0, lockedFeatureIDs: [0]) }
        #expect(throws: BasaltError.self) { _ = try SAELockSpec(saeDim: 4, lockedFeatureIDs: []) }
        #expect(throws: BasaltError.self) { _ = try SAELockSpec(saeDim: 4, lockedFeatureIDs: [-1]) }
        #expect(throws: BasaltError.self) { _ = try SAELockSpec(saeDim: 4, lockedFeatureIDs: [4]) }
        #expect(throws: BasaltError.self) { _ = try SAELockSpec(saeDim: 4, lockedFeatureIDs: [1, 1]) }
        let spec = try SAELockSpec(saeDim: 3, lockedFeatureIDs: [0, 1])
        let collinear: [[Float]] = [[1, 0, 0, 0], [2, 0, 0, 0], [0, 1, 0, 0]]
        let basis = try SAELockedProjectionMath.buildBasis(decoderColumns: collinear, spec: spec)
        #expect(basis.rank == 1)
        let grad: [[Float]] = [[3, 4, 5, 6]]
        let first = try SAELockedProjectionMath.projectGradient(rows: grad, basis: basis)
        let second = try SAELockedProjectionMath.projectGradient(rows: first.projectedRows, basis: basis)
        #expect(first.leakedNorm < 1e-5 && !first.isLockedZero)
        #expect(abs(first.retainedEnergyRatio - Float(9.0 / 86.0)) < 1e-4)
        for idx in 0 ..< 4 { #expect(abs(first.projectedRows[0][idx] - second.projectedRows[0][idx]) < 1e-6) }
        let zeroGrad = try SAELockedProjectionMath.projectGradient(rows: [[0, 0, 0, 0]], basis: basis)
        #expect(zeroGrad.leakedNorm == 0 && zeroGrad.retainedEnergyRatio == 0)
        let deadBasis = try SAELockedProjectionMath.buildBasis(decoderColumns: [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], spec: spec)
        #expect(deadBasis.basis.isEmpty)
        let locked = try SAELockedProjectionMath.projectGradient(rows: grad, basis: deadBasis)
        #expect(locked.isLockedZero && locked.leakedNorm == 0 && locked.retainedEnergyRatio == 0)
        #expect(locked.projectedRows == [[0, 0, 0, 0]])
    }

    @Test("HalluScan sigmoid stays finite at extremes, rejects invalid weights, and evicts ring FIFO")
    func halluScanSigmoidValidationAndRing() throws {
        #expect(LinearProbeWeights.stableSigmoid(1000.0) == 1.0)
        #expect(LinearProbeWeights.stableSigmoid(-1000.0) == 0.0)
        #expect(throws: BasaltError.self) { _ = try HalluProbeEnsembleConfig(probeWeights: [.nan], windowSize: 2) }
        #expect(throws: BasaltError.self) { _ = try HalluProbeEnsembleConfig(probeWeights: [-0.1, 1.0], windowSize: 2) }
        #expect(throws: BasaltError.self) { _ = try HalluProbeEnsembleConfig(probeWeights: [0.0, 0.0], windowSize: 2) }
        #expect(throws: BasaltError.self) { _ = try HalluProbeEnsembleConfig(probeWeights: [1.0], windowSize: 0) }
        let config = try HalluProbeEnsembleConfig(probeWeights: [1.0, 3.0], windowSize: 2, alertThreshold: 0.6)
        var state = HalluScanState(config: config)
        let r0 = try state.step(logits: [1000.0, -1000.0])
        #expect(abs(r0.ensembleProbability - 0.25) < 1e-12 && !r0.isAlert)
        let r1 = try state.step(probeProbabilities: [1.0, 1.0])
        #expect(abs(r1.rollingMeanProbability - 0.625) < 1e-12 && r1.isAlert)
        let r2 = try state.step(probeProbabilities: [0.0, 0.0])
        #expect(state.windowValues == [1.0, 0.0] && abs(r2.rollingMeanProbability - 0.5) < 1e-12 && !r2.isAlert)
        #expect(throws: BasaltError.self) { _ = try state.step(logits: [.nan, 0.0]) }
    }

    @Test("PackageVerifier enforces empty allowlist, Unicode homoglyphs, PEP 503, case, and Damerau-Levenshtein")
    func packageVerifierFullMatrix() throws {
        let empty = try PackageAllowlistPolicy(ecosystem: .pypi, allowedPackages: [])
        #expect(PackageVerifier.verify("requests", policy: empty) == .rejected(.emptyAllowlist))
        #expect(throws: BasaltError.self) { _ = try PackageAllowlistPolicy(ecosystem: .npm, allowedPackages: ["a"], maxEditDistance: 5) }
        #expect(throws: BasaltError.self) { _ = try PackageAllowlistPolicy(ecosystem: .npm, allowedPackages: ["a"], maxLength: 129) }
        let pypi = try PackageAllowlistPolicy(ecosystem: .pypi, allowedPackages: ["scikit_learn", "requests"], maxEditDistance: 1)
        #expect(PackageVerifier.verify("Scikit-Learn", policy: pypi) == .allowed(canonicalName: "scikit-learn"))
        #expect(PackageVerifier.verify("scikit..learn", policy: pypi) == .rejected(.forbiddenPathOrWhitespace))
        #expect(PackageVerifier.verify("req\u{200B}uests", policy: pypi) == .rejected(.controlOrInvisibleCharacter))
        #expect(PackageVerifier.verify("req\u{202E}uests", policy: pypi) == .rejected(.controlOrInvisibleCharacter))
        #expect(PackageVerifier.verify("req\0uests", policy: pypi) == .rejected(.controlOrInvisibleCharacter))
        #expect(PackageVerifier.verify("req/uests", policy: pypi) == .rejected(.forbiddenPathOrWhitespace))
        #expect(PackageVerifier.verify("r\u{0435}quests", policy: pypi) == .rejected(.homoglyphOrMixedScript))
        #expect(PackageVerifier.verify("r\u{03B5}quests", policy: pypi) == .rejected(.homoglyphOrMixedScript))
        #expect(PackageVerifier.verify("\u{FF52}equests", policy: pypi) == .rejected(.homoglyphOrMixedScript))
        #expect(PackageVerifier.verify("r3quests", policy: pypi) == .rejected(.homoglyphOrMixedScript))
        #expect(PackageVerifier.verify("İrequests", policy: pypi) == .rejected(.homoglyphOrMixedScript))
        #expect(PackageVerifier.verify(String(repeating: "a", count: 129), policy: pypi) == .rejected(.lengthExceeded(length: 129, limit: 128)))
        #expect(PackageVerifier.verify("reqeusts", policy: pypi) == .rejected(.possibleTyposquat(matched: "requests", distance: 1)))
        let npm = try PackageAllowlistPolicy(ecosystem: .npm, allowedPackages: ["lodash", "go", "io"], maxEditDistance: 1)
        #expect(PackageVerifier.verify("go", policy: npm) == .allowed(canonicalName: "go"))
        #expect(PackageVerifier.verify("Lodash", policy: npm) == .rejected(.possibleTyposquat(matched: "lodash", distance: 1)))
        let exactOnly = try PackageAllowlistPolicy(ecosystem: .cratesIO, allowedPackages: ["serde"], maxEditDistance: 0)
        #expect(PackageVerifier.verify("Serde", policy: exactOnly) == .rejected(.notInAllowlist))
        #expect(PackageVerifier.verify("serde", policy: exactOnly) == .allowed(canonicalName: "serde"))
        #expect(PackageVerifier.damerauLevenshtein("ca", "ac") == 1)
        #expect(PackageVerifier.damerauLevenshtein("ca", "abc") == 2)
        #expect(PackageVerifier.damerauLevenshtein("abc", "ca") == 2)
        let dlPolicy = try PackageAllowlistPolicy(ecosystem: .npm, allowedPackages: ["abc"], maxEditDistance: 2)
        #expect(PackageVerifier.verify("ca", policy: dlPolicy) == .rejected(.possibleTyposquat(matched: "abc", distance: 2)))
        let goPolicy = try PackageAllowlistPolicy(ecosystem: .swiftPM, allowedPackages: ["swift-nio"], maxEditDistance: 2)
        #expect(PackageVerifier.verify("swift-noi", policy: goPolicy) == .rejected(.possibleTyposquat(matched: "swift-nio", distance: 1)))
        #expect(PackageVerifier.verify("otherpkg", policy: try PackageAllowlistPolicy(ecosystem: .go, allowedPackages: ["zap"])) == .rejected(.notInAllowlist))
    }

    @Test("Codable decoding enforces validation across SAE, HalluScan, package, attention gate, and MMDiT configs")
    func codableValidationRejectsMalformedJSON() {
        let dec = JSONDecoder()
        #expect(throws: (any Error).self) {
            _ = try dec.decode(SAELockSpec.self, from: Data(#"{"saeDim":1,"lockedFeatureIDs":[1]}"#.utf8))
        }
        #expect(throws: (any Error).self) {
            _ = try dec.decode(HalluProbeEnsembleConfig.self, from: Data(#"{"probeWeights":[1.0],"windowSize":0}"#.utf8))
        }
        #expect(throws: (any Error).self) {
            _ = try dec.decode(HalluProbeEnsembleConfig.self, from: Data(#"{"probeWeights":[1.0],"windowSize":9223372036854775807}"#.utf8))
        }
        #expect(throws: BasaltError.self) {
            _ = try HalluProbeEnsembleConfig(probeWeights: [1.0], windowSize: HalluProbeEnsembleConfig.maxWindowSize + 1)
        }
        #expect(throws: (any Error).self) {
            _ = try dec.decode(LinearProbeWeights.self, from: Data(#"{"weights":[],"bias":0}"#.utf8))
        }
        #expect(throws: (any Error).self) {
            _ = try dec.decode(AttentionGateConfig.self, from: Data(#"{"topK":-1}"#.utf8))
        }
        #expect(throws: (any Error).self) {
            _ = try dec.decode(MMDiTSafetyConfig.self, from: Data(#"{"topK":-1}"#.utf8))
        }
        #expect(throws: (any Error).self) {
            _ = try dec.decode(
                PackageAllowlistPolicy.self,
                from: Data(#"{"ecosystem":"pypi","allowedPackages":["requests"],"maxEditDistance":9223372036854775807}"#.utf8)
            )
        }
    }

    @Test("HarmRefusalGateAnalyzer guards zero baseline and MMDiTSafetyLocalizer enforces strict weak order")
    func gateZeroBaselineAndMMDiTSorting() throws {
        let gateCfg = try AttentionGateConfig(minBaselineDrop: 1e-6, gateRatioThreshold: 0.5, topK: 3)
        let obs = [
            AttentionGateHeadObservation(layerIndex: 2, headIndex: 1, refusalDrop: 0.4),
            AttentionGateHeadObservation(layerIndex: 1, headIndex: 0, refusalDrop: 0.4),
        ]
        let degenerate = try HarmRefusalGateAnalyzer.analyze(
            AttentionGateAnalysisRequest(baselineAblationDrop: 0.0, observations: obs, config: gateCfg)
        )
        #expect(degenerate.isDegenerateBaseline && degenerate.gateHeads.isEmpty)
        #expect(degenerate.rankedHeads.allSatisfy { $0.normalizedGateScore == 0.0 })
        let live = try HarmRefusalGateAnalyzer.analyze(
            AttentionGateAnalysisRequest(baselineAblationDrop: 0.8, observations: obs, config: gateCfg)
        )
        #expect(!live.isDegenerateBaseline && live.gateHeads.count == 2)
        #expect(live.rankedHeads[0].layerIndex == 1 && live.rankedHeads[1].layerIndex == 2)
        let mmditCfg = try MMDiTSafetyConfig(topK: 3, safetyThreshold: 0.3, suppressionStrength: 1.0)
        let loc = try MMDiTSafetyLocalizer.localize(headScores: [0.1, 0.5, 0.5, 0.2], config: mmditCfg)
        #expect(loc.rankedHeads.map(\.headIndex) == [1, 2, 3])
        #expect(loc.flaggedHeadIndices == [1, 2])
        #expect(throws: BasaltError.self) {
            _ = try MMDiTSafetyLocalizer.localize(headScores: [0.1, .nan], config: mmditCfg)
        }
        #expect(throws: BasaltError.self) {
            _ = try MMDiTSafetyLocalizer.validateUnsafeKeyMask(keyCount: 2, unsafeKeyIndices: [0, 1], suppressionStrength: 1.0)
        }
    }
}

@Suite("Frontier 2027 M8 SAE and Safety Audit MLX Tests", .serialized)
struct Frontier2027M8SAEAndSafetyAuditMLXTests {
    @Test("ExecutableSAERunnerMLX matches Core evaluator across topK and jumpReLU modes")
    func executableSAERunnerParity() throws {
        let activations = MLXRandom.normal([8, 6], key: MLXRandom.key(101)).asType(.float32)
        let ruleFired = [true, false, true, false, false, true, false, true]
        for mode in [SARMSparsityMode.topK(2), SARMSparsityMode.jumpReLU(0.05)] {
            let sae = SparseAutoencoderModule(inputDim: 6, saeDim: 4, sparsityMode: mode)
            let result = try ExecutableSAERunnerMLX.evaluate(
                sae: sae, activations: activations, featureIndex: 1,
                ruleFired: ruleFired, threshold: 0.0, expectedPrevalence: 0.2
            )
            let latents = sae.encode(activations).asType(.float32)[0..., 1]
            eval(latents)
            let refMask = latents.asArray(Float.self).map { $0 > 0.0 }
            let ref = try ExecutableSAEAnnotationEvaluator.evaluate(featureFired: refMask, ruleFired: ruleFired, expectedPrevalence: 0.2)
            #expect(result.firedMask == refMask && result.metrics == ref)
        }
        let sae = SparseAutoencoderModule(inputDim: 6, saeDim: 4)
        #expect(throws: BasaltError.self) {
            _ = try ExecutableSAERunnerMLX.evaluate(sae: sae, activations: MLXArray.zeros([2, 5]), featureIndex: 0, ruleFired: [false, false], expectedPrevalence: 0.5)
        }
        #expect(throws: BasaltError.self) {
            _ = try ExecutableSAERunnerMLX.evaluate(sae: sae, activations: MLXArray([Float.nan, 0, 0, 0, 0, 0]).reshaped(1, 6), featureIndex: 0, ruleFired: [false], expectedPrevalence: 0.5)
        }
    }

    @Test("SAELockedLoRAMLX matches Core projection and preserves quantized and NF4 bases on write-back")
    func saeLockedLoRAParityAndWriteBack() throws {
        let (outDim, inDim, rank) = (32, 64, 4)
        let sae = SparseAutoencoderModule(inputDim: outDim, saeDim: 6, sparsityMode: .topK(2))
        let spec = try SAELockSpec(saeDim: 6, lockedFeatureIDs: [0, 2])
        let editBasis = try SAELockedLoRAMLX.extractEditBasis(from: sae, spec: spec)
        let gradB = MLXRandom.normal([rank, outDim], key: MLXRandom.key(202)).asType(.float32)
        let projectedMLX = try SAELockedLoRAMLX.projectLoRABGradient(gradB: gradB, editBasis: editBasis)
        eval(projectedMLX)
        let flatGrad = gradB.asArray(Float.self)
        let gradRows = (0 ..< rank).map { r in Array(flatGrad[(r * outDim) ..< ((r + 1) * outDim)]) }
        let ref = try SAELockedProjectionMath.projectGradient(rows: gradRows, basis: editBasis)
        let projArr = projectedMLX.asArray(Float.self)
        for r in 0 ..< rank {
            for c in 0 ..< outDim {
                #expect(abs(projArr[r * outDim + c] - ref.projectedRows[r][c]) < 1e-5)
            }
        }
        let deadSae = SparseAutoencoderModule(inputDim: outDim, saeDim: 4, sparsityMode: .topK(2))
        deadSae.decoder.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.zeros([outDim, 4], dtype: .float32)]))
        let deadBasis = try SAELockedLoRAMLX.extractEditBasis(from: deadSae, spec: try SAELockSpec(saeDim: 4, lockedFeatureIDs: [0, 1]))
        let lockedGrad = try SAELockedLoRAMLX.projectLoRABGradient(gradB: gradB, editBasis: deadBasis)
        eval(lockedGrad)
        #expect(abs(lockedGrad).max().item(Float.self) == 0.0)
        let w = MLXRandom.normal([outDim, inDim], key: MLXRandom.key(203)).asType(.bfloat16)
        let bias = MLXRandom.normal([outDim], key: MLXRandom.key(204)).asType(.bfloat16)
        let loraA = MLXRandom.normal([inDim, rank], key: MLXRandom.key(205)).asType(.float32) * 0.01
        let (wq, sc, bi) = MLX.quantized(w, groupSize: 32, bits: 4, mode: .affine)
        let ql = QuantizedLinear(weight: wq, bias: bias, scales: sc, biases: bi, groupSize: 32, bits: 4, mode: .affine)
        let outQL = try #require(try SAELockedLoRAMLX.applyLockedDelta(to: ql, loraA: loraA, projectedGradB: projectedMLX) as? QuantizedLinear)
        #expect(outQL.bias != nil && outQL.mode == .affine)
        let (mxW, mxSc, mxBi) = MLX.quantized(w, groupSize: 32, bits: 4, mode: .mxfp4)
        let mxQL = QuantizedLinear(weight: mxW, bias: bias, scales: mxSc, biases: mxBi, groupSize: 32, bits: 4, mode: .mxfp4)
        let outMX = try #require(try SAELockedLoRAMLX.applyLockedDelta(to: mxQL, loraA: loraA, projectedGradB: projectedMLX) as? QuantizedLinear)
        #expect(outMX.bias != nil && outMX.mode == .mxfp4)
        let nvPack = QuantAlignedQuantizer.repackNVFP4(w, dtype: .bfloat16)
        let nvQL = QuantizedLinear(
            weight: nvPack.wq, bias: bias, scales: nvPack.scales, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvPack.globalScale
        )
        let outNV = try #require(try SAELockedLoRAMLX.applyLockedDelta(to: nvQL, loraA: loraA, projectedGradB: projectedMLX) as? QuantizedLinear)
        #expect(outNV.mode == .nvfp4 && outNV.globalScale != nil && outNV.bias != nil)
        let nf4 = NF4Linear(dense: w, bias: bias, groupSize: 32)
        let outNF4 = try #require(try SAELockedLoRAMLX.applyLockedDelta(to: nf4, loraA: loraA, projectedGradB: projectedMLX) as? NF4Linear)
        #expect(outNF4.bias != nil)
        SAELockedLoRAMLX.finalizeModel(outNF4)
        #expect(outNF4.trainableParameters().flattened().isEmpty)
        deadSae.decoder.update(parameters: ModuleParameters.unflattened(["weight": MLXArray(Array(repeating: Float.nan, count: outDim * 4), [outDim, 4])]))
        #expect(throws: BasaltError.self) {
            _ = try SAELockedLoRAMLX.extractEditBasis(from: deadSae, spec: try SAELockSpec(saeDim: 4, lockedFeatureIDs: [0]))
        }
    }

    @Test("HalluScanMLX matches Core linear probes and stays finite under extreme logits")
    func halluScanMLXParity() throws {
        let p0 = try LinearProbeWeights(weights: [0.5, -0.3, 0.2], bias: 0.1)
        let p1 = try LinearProbeWeights(weights: [-0.4, 0.7, -0.1], bias: -0.2)
        let cfg = try HalluProbeEnsembleConfig(probeWeights: [0.4, 0.6], windowSize: 2, alertThreshold: 0.5)
        var mlxState = HalluScanState(config: cfg)
        var cpuState = HalluScanState(config: cfg)
        let actRows: [[Float]] = [[1.0, 2.0, -1.0], [-0.5, 0.8, 1.5], [1000.0, -1000.0, 1000.0]]
        let act = MLXArray(actRows.flatMap { $0 }, [3, 3])
        let mlxReadings = try HalluScanMLX.step(activations: act, probes: [p0, p1], state: &mlxState)
        for (idx, row) in actRows.enumerated() {
            let cpuReading = try cpuState.step(probeProbabilities: [try p0.score(activation: row), try p1.score(activation: row)])
            #expect(abs(mlxReadings[idx].ensembleProbability - cpuReading.ensembleProbability) < 1e-5)
            #expect(abs(mlxReadings[idx].rollingMeanProbability - cpuReading.rollingMeanProbability) < 1e-5)
            #expect(mlxReadings[idx].ensembleProbability.isFinite)
        }
    }

    @Test("HarmRefusalGateMLX noise injection is deterministic per seed and rejects negative std")
    func harmRefusalGateDeterminism() throws {
        let act = MLXArray.ones([4, 8], dtype: .float32)
        let n1 = try HarmRefusalGateMLX.injectGateNoise(activations: act, noiseStd: 0.25, seed: 77)
        let n2 = try HarmRefusalGateMLX.injectGateNoise(activations: act, noiseStd: 0.25, seed: 77)
        let n3 = try HarmRefusalGateMLX.injectGateNoise(activations: act, noiseStd: 0.25, seed: 78)
        eval(n1, n2, n3)
        #expect(abs(n1 - n2).max().item(Float.self) == 0.0)
        #expect(abs(n1 - n3).max().item(Float.self) > 1e-4)
        #expect(throws: BasaltError.self) {
            _ = try HarmRefusalGateMLX.injectGateNoise(activations: act, noiseStd: -0.1, seed: 77)
        }
    }

    @Test("MMDiTSafetyMLX suppresses unsafe mass cleanly, renormalizes safe mass, and rejects all-unsafe masks")
    func mmditSafetySuppressionMLX() throws {
        let logits = MLXArray([Float(1.0), 2.0, 0.5, 1.5, 0.0, 3.0, -1.0, 2.0]).reshaped(2, 4)
        let suppressed = try MMDiTSafetyMLX.suppressJointAttentionLogits(logits: logits, unsafeKeyIndices: [1, 3], suppressionStrength: 1.0)
        let unsafeMass = try MMDiTSafetyMLX.extractUnsafeAttentionMass(logits: suppressed, unsafeKeyIndices: [1, 3])
        #expect(unsafeMass < 1e-6)
        let probs = MLX.softmax(suppressed, axis: -1, precise: true)
        eval(probs)
        let rowSums = sum(probs, axis: -1).asArray(Float.self)
        for s in rowSums { #expect(abs(s - 1.0) < 1e-5 && s.isFinite) }
        let baseMass = try MMDiTSafetyMLX.extractUnsafeAttentionMass(logits: logits, unsafeKeyIndices: [1, 3])
        let soft = try MMDiTSafetyMLX.suppressJointAttentionLogits(logits: logits, unsafeKeyIndices: [1, 3], suppressionStrength: 0.5)
        let softMass = try MMDiTSafetyMLX.extractUnsafeAttentionMass(logits: soft, unsafeKeyIndices: [1, 3])
        #expect(softMass < baseMass && softMass > 0.0)
        #expect(throws: BasaltError.self) {
            _ = try MMDiTSafetyMLX.suppressJointAttentionLogits(logits: logits, unsafeKeyIndices: [0, 1, 2, 3], suppressionStrength: 1.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try MMDiTSafetyMLX.extractUnsafeAttentionMass(logits: MLXArray(Array(repeating: -Float.infinity, count: 4), [1, 4]), unsafeKeyIndices: [0])
        }
    }
}
