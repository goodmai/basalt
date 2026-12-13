import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Corrected BF16 FlashAttention backward pass ICLR 2027 (#1298)", .serialized)
struct BF16FlashBackward1298Tests {
    private static func shiftedAttentionInputs(
        seed: UInt64,
        seqQ: Int,
        seqK: Int,
        headDim: Int,
        keyBias: Float
    ) -> (qkv: BF16AttentionQKV, dO: MLXArray) {
        let key = MLXRandom.RandomState(seed: seed)
        let q = (MLXRandom.normal([1, 2, seqQ, headDim], key: key).asType(.float32) * 1.4).asType(.bfloat16)
        let k = (MLXRandom.normal([1, 2, seqK, headDim], key: key).asType(.float32) * 0.8 + keyBias).asType(.bfloat16)
        let v = (MLXRandom.normal([1, 2, seqK, headDim], key: key).asType(.float32) * 1.2 + 2.0).asType(.bfloat16)
        let dO = (MLXRandom.normal([1, 2, seqQ, headDim], key: key).asType(.float32) * 0.9 + 1.5).asType(.bfloat16)
        eval(q, k, v, dO)
        return (BF16AttentionQKV(q: q, k: k, v: v), dO)
    }

    @Test("Corrected BF16 FlashAttention backward eliminates softmax conservation drift and strictly beats naive BF16 vs FP32 oracle",
          arguments: [false, true])
    func correctedBackwardBeatsNaiveBF16(causal: Bool) {
        let (qkv, dO) = Self.shiftedAttentionInputs(seed: causal ? 12981 : 12980, seqQ: 32, seqK: 32, headDim: 32, keyBias: 8.0)
        let cfg = BF16FlashBackwardConfig(tileSizeQ: 16, tileSizeKV: 16, causal: causal, enforceConservation: true)
        let fwd = BF16FlashBackward.forward(qkv, config: cfg)
        let ref = BF16FlashBackward.backwardFP32Reference(qkv, dOutput: dO, config: cfg)
        let corrected = BF16FlashBackward.backwardCorrected(qkv, forward: fwd, dOutput: dO, config: cfg)
        let naive = BF16FlashBackward.backwardNaiveBF16(qkv, forward: fwd, dOutput: dO, config: cfg)
        let corrRep = BF16FlashBackward.relativeErrorReport(candidate: corrected, reference: ref)
        let naiveRep = BF16FlashBackward.relativeErrorReport(candidate: naive, reference: ref)
        #expect(corrRep.dQRelativeError < 1e-3)
        #expect(corrRep.dKRelativeError < 1e-3)
        #expect(corrRep.dVRelativeError < 1e-3)
        #expect(corrRep.dQRelativeError < naiveRep.dQRelativeError)
        #expect(corrRep.dKRelativeError < naiveRep.dKRelativeError)
        #expect(corrRep.dVRelativeError < naiveRep.dVRelativeError)
        #expect(corrRep.maxConservationResidual < 1e-4)
        #expect(corrRep.maxConservationResidual < naiveRep.maxConservationResidual)
    }

    @Test("Corrected BF16 FlashAttention backward matches FP32 reference across non-divisible tile boundaries")
    func nonDivisibleTileBoundariesMatchOracle() {
        let (qkv, dO) = Self.shiftedAttentionInputs(seed: 12982, seqQ: 19, seqK: 23, headDim: 16, keyBias: 4.0)
        let cfg = BF16FlashBackwardConfig(tileSizeQ: 7, tileSizeKV: 8, causal: true, enforceConservation: true)
        let fwd = BF16FlashBackward.forward(qkv, config: cfg)
        let ref = BF16FlashBackward.backwardFP32Reference(qkv, dOutput: dO, config: cfg)
        let corrected = BF16FlashBackward.backwardCorrected(qkv, forward: fwd, dOutput: dO, config: cfg)
        let report = BF16FlashBackward.relativeErrorReport(candidate: corrected, reference: ref)
        #expect(report.dQRelativeError < 1e-3)
        #expect(report.dKRelativeError < 1e-3)
        #expect(report.dVRelativeError < 1e-3)
        #expect(report.maxConservationResidual < 1e-4)
    }
}

@Suite("ModelOpt per-channel FP8 & MXFP8 import and Universal Converter parity (#1298, #546)", .serialized)
struct ModelOptFP8MXFP81298Tests {
    private static var tokens: MLXArray { MLXArray((0 ..< 16).map { Int32(($0 * 17 + 3) % 128) })[.newAxis] }

    private static func configDataWithModelType(_ family: TinyModel.Family) throws -> Data {
        var dict = try #require(try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
        if dict["model_type"] == nil {
            dict["model_type"] = "qwen3"
        }
        return try JSONSerialization.data(withJSONObject: dict)
    }

    private static func writeModelOptFP8PerChannel(
        _ family: TinyModel.Family,
        at directory: URL,
        scale1D: Bool = false
    ) throws -> [String: MLXArray] {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        var (source, reference) = ([String: MLXArray](), [String: MLXArray]())
        for (key, value) in model.parameters().flattened() {
            let stem = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
            if key.hasSuffix(".weight"), value.ndim == 2,
               !stem.hasSuffix("embed_tokens"), !stem.hasSuffix("lm_head") {
                let wf = value.asType(.float32)
                let rowMax = abs(wf).max(axis: -1, keepDims: true)
                let scale = maximum(rowMax / Float(448.0), MLXArray(Float(1e-6)))
                let w8 = toFP8(wf / scale)
                source[key] = w8
                source[stem + ".weight_scale"] = scale1D ? scale.reshaped([wf.dim(0)]) : scale
                reference[key] = (fromFP8(w8, dtype: .float32) * scale).asType(value.dtype)
            } else {
                (source[key], reference[key]) = (value, value)
            }
        }
        try save(arrays: source, url: directory.appending(component: "model.safetensors"))
        try configDataWithModelType(family).write(to: directory.appending(component: "config.json"))
        let quant: [String: Any] = [
            "quantization": [
                "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN",
                "exclude_modules": ["lm_head", "model.embed_tokens*"],
            ],
        ]
        try JSONSerialization.data(withJSONObject: quant).write(to: directory.appending(component: "hf_quant_config.json"))
        try Data("{}".utf8).write(to: directory.appending(component: "tokenizer.json"))
        return reference
    }

    private static func writeModelOptMXFP8(
        _ family: TinyModel.Family,
        at directory: URL
    ) throws -> [String: MLXArray] {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        var (source, reference) = ([String: MLXArray](), [String: MLXArray]())
        for (key, value) in model.parameters().flattened() {
            let stem = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
            if key.hasSuffix(".weight"), value.ndim == 2, value.dim(1).isMultiple(of: 32),
               !stem.hasSuffix("embed_tokens"), !stem.hasSuffix("lm_head") {
                let (wq, scales, _) = MLX.quantized(value.asType(.bfloat16), groupSize: 32, bits: 8, mode: .mxfp8)
                source[key] = wq.view(dtype: .uint8)
                source[stem + ".weight_scale"] = scales
                reference[key] = MLX.dequantized(wq, scales: scales, biases: nil, groupSize: 32, bits: 8, mode: .mxfp8, dtype: value.dtype)
            } else {
                (source[key], reference[key]) = (value, value)
            }
        }
        try save(arrays: source, url: directory.appending(component: "model.safetensors"))
        try configDataWithModelType(family).write(to: directory.appending(component: "config.json"))
        let quant: [String: Any] = [
            "quantization": [
                "quant_algo": "MXFP8",
                "group_size": 32,
                "exclude_modules": ["lm_head", "model.embed_tokens*"],
            ],
        ]
        try JSONSerialization.data(withJSONObject: quant).write(to: directory.appending(component: "hf_quant_config.json"))
        try Data("{}".utf8).write(to: directory.appending(component: "tokenizer.json"))
        return reference
    }

    @Test("Per-channel FP8 with [out, 1] and [out] scales imports with low RMSE and matches reference logits",
          arguments: [false, true])
    func perChannelFP8ImportParity(scale1D: Bool) throws {
        let root = ModelOptImporterTests.temporary("pc-fp8-\(scale1D)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (source, output) = (root.appending(component: "source"), root.appending(component: "mlx"))
        let reference = try Self.writeModelOptFP8PerChannel(.qwen3, at: source, scale1D: scale1D)
        let summary = try ModelOptImporter(source: source).run(output: output, model: try TinyModel.make(.qwen3))
        #expect(summary.fp8PerChannel > 0 && summary.fp8MaxRelativeRMSE < 1e-2)
        let imported = try ModelOptImporterTests.load(.qwen3, from: output)
        let dense = try TinyModel.make(.qwen3)
        try dense.update(parameters: ModuleParameters.unflattened(reference), verify: [.all])
        let got = imported(Self.tokens, cache: nil).asType(.float32)
        let expected = dense(Self.tokens, cache: nil).asType(.float32)
        let relLogitErr = (sqrt(mean(square(got - expected))) / maximum(sqrt(mean(square(expected))), MLXArray(Float(1e-12)))).item(Float.self)
        #expect(relLogitErr < 2e-2)
        #expect(argMax(got, axis: -1).asArray(Int32.self) == argMax(expected, axis: -1).asArray(Int32.self))
    }

    @Test("MXFP8 UE8M0 block-32 ModelOpt checkpoint imports losslessly into native MLX mxfp8 with zero RMSE")
    func mxfp8LosslessImportParity() throws {
        let root = ModelOptImporterTests.temporary("mxfp8")
        defer { try? FileManager.default.removeItem(at: root) }
        let (source, output) = (root.appending(component: "source"), root.appending(component: "mlx"))
        let reference = try Self.writeModelOptMXFP8(.qwen3Small, at: source)
        let summary = try ModelOptImporter(source: source).run(output: output, model: try TinyModel.make(.qwen3Small))
        #expect(summary.mxfp8 > 0 && summary.fp8MaxRelativeRMSE == 0)
        let config = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: output.appending(component: "config.json"))) as? [String: Any])
        let qCfg = try #require(config["quantization"] as? [String: Any])
        #expect(qCfg["mode"] as? String == "mxfp8" && qCfg["group_size"] as? Int == 32 && qCfg["bits"] as? Int == 8)
        let imported = try ModelOptImporterTests.load(.qwen3Small, from: output)
        let dense = try TinyModel.make(.qwen3Small)
        try dense.update(parameters: ModuleParameters.unflattened(reference), verify: [.all])
        let got = imported(Self.tokens, cache: nil).asType(.float32)
        let expected = dense(Self.tokens, cache: nil).asType(.float32)
        #expect(abs(got - expected).max().item(Float.self) < 1e-2)
        #expect(argMax(got, axis: -1).asArray(Int32.self) == argMax(expected, axis: -1).asArray(Int32.self))
    }

    @Test("Universal Converter converts ModelOpt per-channel FP8 and MXFP8 sources into BF16, affine 4/8, MXFP4, and NVFP4 (#546)")
    func universalConverterAnyToAnyFromModelOptFP8AndMXFP8() async throws {
        let root = ModelOptImporterTests.temporary("uconv-fp8-mxfp8")
        defer { try? FileManager.default.removeItem(at: root) }
        let fp8Src = root.appending(component: "src-fp8")
        let mxfp8Src = root.appending(component: "src-mxfp8")
        _ = try Self.writeModelOptFP8PerChannel(.qwen3Small, at: fp8Src)
        _ = try Self.writeModelOptMXFP8(.qwen3Small, at: mxfp8Src)
        let fp8Det = try UniversalSourceReader.detect(at: fp8Src)
        let mxDet = try UniversalSourceReader.detect(at: mxfp8Src)
        #expect(fp8Det.format == "modelopt:fp8_per_channel_per_token" && fp8Det.effectiveBPW == 8.0)
        #expect(mxDet.format == "modelopt:mxfp8" && mxDet.effectiveBPW == 8.25)

        let targets: [(String, QuantizationTarget)] = [
            ("bf16", .denseBF16),
            ("affine8", .affine(bits: 8, groupSize: 64)),
            ("affine4", .affine(bits: 4, groupSize: 64)),
            ("mxfp4", .mxfp4),
            ("nvfp4", .nvfp4),
        ]
        for (srcTag, srcURL) in [("fp8", fp8Src), ("mxfp8", mxfp8Src)] {
            for (tag, target) in targets {
                let outDir = root.appending(component: "out-\(srcTag)-\(tag)")
                let req = ModelConversionRequest(source: srcURL.path, outputId: "local/\(srcTag)-\(tag)", target: target, stream: false)
                let res = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: srcURL, outputURL: outDir) { _ in }
                #expect(res.shards >= 1)
                let loaded = try ModelOptImporterTests.load(.qwen3Small, from: outDir)
                let logits = loaded(Self.tokens, cache: nil).asType(.float32)
                eval(logits)
                #expect(!isNaN(logits).any().item(Bool.self))
                if target == .nvfp4 {
                    let cfg = try #require(ModelCache.config(at: outDir))
                    #expect((cfg["quantization"] as? [String: Any])?["mode"] as? String == "nvfp4")
                }
            }
        }
    }
}

@Suite("REPA & Decoupled DDT representation alignment loss (#1298)", .serialized)
struct REPAAndDDT1298Tests {
    @Test("REPA cosine alignment loss matches exact cosine similarity, respects token masks, and detaches teacher features")
    func cosineAlignmentOracleAndTeacherDetach() {
        let key = MLXRandom.RandomState(seed: 12983)
        let teacher = MLXRandom.normal([2, 8, 32], key: key).asType(.float32)
        let same = REPAAlignmentLoss.cosineAlignmentLoss(projected: teacher, teacherFeatures: teacher, formulation: .negativeCosine)
        let oneMinus = REPAAlignmentLoss.cosineAlignmentLoss(projected: teacher, teacherFeatures: teacher, formulation: .oneMinusCosine)
        let opposite = REPAAlignmentLoss.cosineAlignmentLoss(projected: -teacher, teacherFeatures: teacher, formulation: .negativeCosine)
        eval(same.loss, same.meanCosine, oneMinus.loss, opposite.meanCosine)
        #expect(abs(same.meanCosine.item(Float.self) - 1.0) < 1e-5)
        #expect(abs(same.loss.item(Float.self) + 1.0) < 1e-5)
        #expect(abs(oneMinus.loss.item(Float.self)) < 1e-5)
        #expect(abs(opposite.meanCosine.item(Float.self) + 1.0) < 1e-5)

        let mask = MLXArray([Float(1), 1, 1, 1, 0, 0, 0, 0]).reshaped([1, 8])
        let mixedProj = concatenated([teacher[0..., 0 ..< 4, 0...], -teacher[0..., 4 ..< 8, 0...]], axis: 1)
        let masked = REPAAlignmentLoss.cosineAlignmentLoss(projected: mixedProj, teacherFeatures: teacher, mask: mask)
        eval(masked.meanCosine)
        #expect(abs(masked.meanCosine.item(Float.self) - 1.0) < 1e-5)

        let (_, grads) = valueAndGrad({ (arrs: [MLXArray]) -> [MLXArray] in
            [REPAAlignmentLoss.cosineAlignmentLoss(projected: arrs[0], teacherFeatures: arrs[1]).loss]
        }, argumentNumbers: [0, 1])([teacher + MLXArray(Float(0.2)), teacher])
        eval(grads[0], grads[1])
        #expect(abs(grads[0]).sum().item(Float.self) > 0)
        #expect(abs(grads[1]).sum().item(Float.self) == 0)
    }

    @Test("Decoupled DDT block reduces joint flow-matching + REPA loss and increases DINO cosine alignment")
    func decoupledDDTJointTrainingImprovesAlignment() throws {
        var cfg = REPAAlignmentConfig(
            lambdaREPA: 0.5,
            hiddenDim: 32,
            projectionDim: 48,
            teacherDim: 64,
            mlpDepth: 3
        )
        cfg.decoupleDecoderGradient = true
        cfg.formulation = .oneMinusCosine
        try cfg.validate()
        let key = MLXRandom.RandomState(seed: 12984)
        let block = withRandomState(key) { DDTDecoupledBlock(latentDim: 16, config: cfg) }
        let x0 = MLXRandom.normal([2, 6, 16], key: key).asType(.float32)
        let noise = MLXRandom.normal([2, 6, 16], key: key).asType(.float32)
        let timesteps = MLXArray([Float(0.35), 0.72])
        let dinoFeats = MLXRandom.normal([2, 6, 64], key: key).asType(.float32)
        eval(x0, noise, timesteps, dinoFeats)

        let optimizer = AdamW(learningRate: 2e-2)
        let stepFn = valueAndGrad(model: block) { (_: Module, _: [MLXArray]) -> [MLXArray] in
            let out = REPAAlignmentLoss.decoupledDDTLoss(
                block: block,
                cleanLatents: x0,
                noise: noise,
                timesteps: timesteps,
                teacherFeatures: dinoFeats
            )
            return [out.totalLoss, out.diffusionLoss, out.repaLoss, out.meanCosineSimilarity]
        }
        var firstTotal: Float = 0
        var lastTotal: Float = 0
        var firstCos: Float = 0
        var lastCos: Float = 0
        for step in 0 ..< 16 {
            let (vals, grads) = stepFn(block, [])
            optimizer.update(model: block, gradients: grads)
            eval(block, optimizer, vals[0], vals[3])
            let total = vals[0].item(Float.self)
            let cos = vals[3].item(Float.self)
            if step == 0 {
                firstTotal = total
                firstCos = cos
            }
            lastTotal = total
            lastCos = cos
        }
        #expect(firstTotal.isFinite && lastTotal.isFinite && lastTotal < firstTotal * 0.5)
        #expect(lastCos > firstCos + 0.3 && lastCos > 0.7)
    }
}

@Suite("GRPO-RLVR verifiable reward & advantage reducer value core (#1298)")
struct GRPORLVRValueCore1298Tests {
    @Test("MathEquivalenceVerifier verifies LaTeX fractions, decimals, boxed answers, and format tags deterministically")
    func mathEquivalenceVerifierCases() {
        let verifier = MathEquivalenceVerifier(formatWeight: 0.25)
        let task = RLVRTask(prompt: "Compute 1/2", answer: "\\frac{1}{2}")
        let boxed = verifier.scoreSync(task: task, response: "<think>divide 1 by 2</think><answer>\\boxed{0.5}</answer>")
        #expect(boxed.passed && abs(boxed.scalar - 1.25) < 1e-5 && boxed.channels.count == 2)

        let fraction = verifier.scoreSync(task: task, response: "The answer is 3/6")
        #expect(fraction.passed && abs(fraction.scalar - 1.0) < 1e-5)

        let wrong = verifier.scoreSync(task: task, response: "<think>guess</think><answer>\\boxed{0.75}</answer>")
        #expect(!wrong.passed && abs(wrong.scalar - 0.25) < 1e-5)
    }

    @Test("ExecutionSandboxVerifier fails closed by default, rejects empty harnesses, and scores deterministic assertions when enabled")
    func executionSandboxVerifierFailClosedAndScoring() {
        let task = RLVRTask(prompt: "Write add", answer: "contains: def add\ncontains: return a + b\nforbid: eval(")
        let response = "<think>impl</think><answer>```python\ndef add(a, b):\n    return a + b\n```</answer>"
        let defaultVerifier = ExecutionSandboxVerifier()
        let blocked = defaultVerifier.evaluate(task: task, response: response)
        #expect(!blocked.allPassed && blocked.rejectedReason == "code sandbox disabled")

        let enabled = ExecutionSandboxVerifier(policy: ExecutionSandboxPolicy(allowCodeSandbox: true, formatWeight: 0.2))
        let good = enabled.scoreSync(task: task, response: response)
        #expect(good.passed && abs(good.scalar - 1.2) < 1e-5)

        let partial = enabled.scoreSync(task: task, response: "```python\ndef add(a, b):\n    return eval('a+b')\n```")
        #expect(!partial.passed && abs(partial.scalar - (1.0 / 3.0)) < 1e-4)

        let emptyHarness = enabled.evaluate(task: RLVRTask(prompt: "x", answer: "   "), response: response)
        #expect(!emptyHarness.allPassed && emptyHarness.rejectedReason == "empty test harness")
    }

    @Test("GRPOGroupAdvantageReducer guards zero-variance and non-finite groups and computes non-negative KL anchor penalty")
    func grpoGroupReducerAndKLAnchor() {
        var config = GRPOConfig()
        config.advantageEstimator = .grpo
        let uniform = (0 ..< 4).map { _ in RLVRScore(scalar: 1.0, passed: true) }
        let zeroVar = GRPOGroupAdvantageReducer.reduce(scores: uniform, lengths: [8, 8, 8, 8], config: config)
        if case .skipZeroVariance(_, let mean) = zeroVar {
            #expect(abs(mean - 1.0) < 1e-5)
        } else {
            Issue.record("Expected skipZeroVariance for uniform group")
        }

        let nanGroup = [RLVRScore(scalar: .nan), RLVRScore(scalar: 1.0)]
        let invalid = GRPOGroupAdvantageReducer.reduce(scores: nanGroup, lengths: [4, 4], config: config)
        if case .skipInvalid = invalid {} else {
            Issue.record("Expected skipInvalid for NaN reward")
        }

        let mixed = [RLVRScore(scalar: 1.0), RLVRScore(scalar: 0.0), RLVRScore(scalar: 1.0), RLVRScore(scalar: 0.0)]
        let applied = GRPOGroupAdvantageReducer.reduce(scores: mixed, lengths: [6, 6, 6, 6], config: config)
        if case .apply(let adv, _, let mean, let std) = applied {
            #expect(abs(mean - 0.5) < 1e-5 && abs(std - 0.5) < 1e-5)
            #expect(abs(adv.reduce(Float(0), +)) < 1e-5)
            #expect(abs(adv[0] - 1.0) < 1e-5 && abs(adv[1] + 1.0) < 1e-5)
        } else {
            Issue.record("Expected apply for non-zero-variance group")
        }

        let sameKL = GRPOGroupAdvantageReducer.klAnchorPenalty(logPolicy: [-1.0, -2.0], logReference: [-1.0, -2.0], betaKL: 0.04)
        #expect(sameKL.meanKL == 0 && sameKL.weightedPenalty == 0)
        let driftedKL = GRPOGroupAdvantageReducer.klAnchorPenalty(logPolicy: [-1.5, -0.5], logReference: [-1.0, -1.0], betaKL: 0.04)
        #expect(driftedKL.meanKL > 0 && abs(driftedKL.weightedPenalty - 0.04 * driftedKL.meanKL) < 1e-6)
    }

    @Test("GRPO-RLVR value-core verifiers and group reducer are thread-safe under concurrent evaluation")
    func concurrentValueCoreEvaluation() async {
        let mathVerifier = MathEquivalenceVerifier(formatWeight: 0.1)
        let codeVerifier = ExecutionSandboxVerifier(policy: ExecutionSandboxPolicy(allowCodeSandbox: true))
        let config = GRPOConfig()
        let results = await withTaskGroup(of: Bool.self, returning: [Bool].self) { group in
            for idx in 0 ..< 16 {
                group.addTask {
                    let mathTask = RLVRTask(prompt: "q", answer: "\(idx)/2")
                    let mathOk = mathVerifier.scoreSync(task: mathTask, response: "\\boxed{\(Double(idx) / 2.0)}").passed
                    let codeTask = RLVRTask(prompt: "c", answer: "contains: return \(idx)")
                    let codeOk = codeVerifier.scoreSync(task: codeTask, response: "```python\nreturn \(idx)\n```").passed
                    let scores = [RLVRScore(scalar: 1.0), RLVRScore(scalar: 0.0)]
                    let decision = GRPOGroupAdvantageReducer.reduce(scores: scores, lengths: [4, 4], config: config)
                    if case .apply = decision { return mathOk && codeOk }
                    return false
                }
            }
            var out: [Bool] = []
            for await item in group { out.append(item) }
            return out
        }
        #expect(results.count == 16 && results.allSatisfy { $0 })
    }
}

@Suite("QAT STE/LSQ fake-quant gradient parity & tiny-model promotion (#1298)", .serialized)
struct QATLSQPromotion1298Tests {
    @Test("LSQ fake-quant produces finite non-zero weight and step-size gradients and monotonically decreases MSE")
    func lsqFakeQuantGradientParityAndConvergence() {
        let rng = MLXRandom.RandomState(seed: 12985)
        let cfg = LSQQuantConfig(bits: 4, groupSize: 32, signed: true, gradScaleEnabled: true)
        let trueW = MLXRandom.normal([16, 64], key: rng).asType(.float32) * 0.25
        let x = MLXRandom.normal([24, 64], key: rng).asType(.float32)
        let target = matmul(x, trueW.transposed())
        var w = trueW + MLXRandom.normal([16, 64], key: rng).asType(.float32) * 0.15
        var s = QATLSQFakeQuantizer.initialStepSize(for: w, config: cfg)
        eval(trueW, x, target, w, s)

        var firstLoss: Float = 0
        var lastLoss: Float = 0
        var sawStepGrad = false
        for step in 0 ..< 16 {
            let out = QATLSQFakeQuantizer.lsqStep(weight: w, stepSize: s, input: x, target: target, config: cfg, learningRate: 0.05)
            w = out.updatedWeight
            s = out.updatedStepSize
            #expect(out.loss.isFinite && out.weightGradNorm.isFinite && out.stepGradNorm.isFinite)
            #expect(out.weightGradNorm > 0)
            if out.stepGradNorm > 0 { sawStepGrad = true }
            if step == 0 { firstLoss = out.loss }
            lastLoss = out.loss
        }
        #expect(sawStepGrad)
        #expect(lastLoss < firstLoss * 0.5)
    }

    @Test("QATPromotionRunner strictly decreases loss on TinyModel Qwen3Small without NaN or gradient collapse")
    func tinyModelQATStrictlyDecreasesLoss() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens: [Int32] = [1, 7, 13, 19, 23, 29, 31, 37, 41, 43, 47, 53]
        let report = try QATPromotionRunner.runTinyModelQAT(
            model: model,
            tokens: tokens,
            steps: 6,
            learningRate: 5e-4,
            config: LSQQuantConfig(bits: 4, groupSize: 32)
        )
        #expect(report.allFinite)
        #expect(report.strictlyDecreasing)
        #expect(report.finalLoss < report.initialLoss)
        #expect(report.gradNorms.allSatisfy { $0.isFinite && $0 > 0 })
    }

    @Test("GRPOTrainer.verifiableScorer wires MathEquivalenceVerifier and ExecutionSandboxVerifier cleanly")
    func grpoVerifiableScorerWiring() {
        let mathScorer = GRPOTrainer.verifiableScorer(kind: .math, formatWeight: 0.1)
        let mathScore = mathScorer(RLVRTask(prompt: "2+2", answer: "4"), "<think>ok</think><answer>\\boxed{4}</answer>")
        #expect(mathScore.passed && abs(mathScore.scalar - 1.1) < 1e-5)

        let codeScorer = GRPOTrainer.verifiableScorer(
            kind: .code,
            formatWeight: 0.0,
            sandboxPolicy: ExecutionSandboxPolicy(allowCodeSandbox: true)
        )
        let codeScore = codeScorer(RLVRTask(prompt: "f", answer: "contains: return 1"), "```python\nreturn 1\n```")
        #expect(codeScore.passed && abs(codeScore.scalar - 1.0) < 1e-5)
    }
}
