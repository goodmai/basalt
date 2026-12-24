import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Frontier 2027 M8 SP-LoRA, STAGE, STA and WitnessPlay Core Tests")
struct Frontier2027M8STAWitnessSPLoRACoreTests {
    @Test("SPLoRACore clamps rank above min(m,n), handles Int.max sum, and keeps subspaces orthogonal")
    func spLoRASubspaceSplitAndClamp() throws {
        let cfg = SPLoRAConfig(stableRank: 10, plasticRank: Int.max)
        let split = try SPLoRACore.splitSubspaces(
            candidates: [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
            ],
            rows: 3,
            cols: 4,
            config: cfg
        )
        #expect(split.maxSubspaceRank == 3)
        #expect(split.wasClamped)
        #expect(split.stableBasis.count == 3)
        #expect(split.plasticBasis.isEmpty)

        let balanced = try SPLoRACore.splitSubspaces(
            candidates: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
            ],
            rows: 3,
            cols: 4,
            config: SPLoRAConfig(stableRank: 2, plasticRank: 5)
        )
        #expect(balanced.wasClamped)
        #expect(balanced.stableBasis.count == 2)
        #expect(balanced.plasticBasis.count == 1)
        for sVec in balanced.stableBasis {
            for pVec in balanced.plasticBasis {
                var dot = 0.0
                for col in 0 ..< 4 { dot += sVec[col] * pVec[col] }
                #expect(abs(dot) < 1e-12)
            }
        }
    }

    @Test("SPLoRACore projects updates with near-zero leak and rejects singular or asymmetric Fisher")
    func spLoRAProjectionAndSolverGuards() throws {
        let stable: [[Double]] = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
        let proj = try SPLoRACore.projectUpdate(update: [3.0, -4.0, 5.0], stableBasis: stable)
        #expect(proj.stableLeakNorm < 1e-12)
        #expect(abs(proj.projected[0]) < 1e-12)
        #expect(abs(proj.projected[1]) < 1e-12)
        #expect(abs(proj.projected[2] - 5.0) < 1e-12)

        let cfg = SPLoRAConfig(stableRank: 1, plasticRank: 2, solver: NGLoRASolverConfig(damping: 0.2))
        let step = try SPLoRACore.solveStabilizedPlasticStep(
            fisher: [[2.0, 0.5, 0.1], [0.5, 3.0, 0.2], [0.1, 0.2, 1.5]],
            gradient: [1.0, 2.0, -1.0],
            stableBasis: [[1.0, 0.0, 0.0]],
            stepCount: 1,
            config: cfg
        )
        #expect(step.stableLeakNorm < 1e-12)
        #expect(!step.solve.bypassedZeroFisher)
        #expect(abs(step.projectedUpdate[0]) < 1e-12)

        #expect(throws: AdapterNumericsError.singularFisherMatrix) {
            try SPLoRACore.solveStabilizedPlasticStep(
                fisher: [[-2.0, 0.0], [0.0, 2.0]],
                gradient: [1.0, 1.0],
                stableBasis: [[1.0, 0.0]],
                stepCount: 1,
                config: cfg
            )
        }
        #expect(throws: AdapterNumericsError.asymmetricFisherMatrix) {
            try SPLoRACore.solveStabilizedPlasticStep(
                fisher: [[2.0, 0.8], [0.0, 2.0]],
                gradient: [1.0, 1.0],
                stableBasis: [[1.0, 0.0]],
                stepCount: 1,
                config: cfg
            )
        }
    }

    @Test("STAGECore returns explicit zero fallback for empty or zero support and solves duplicate support")
    func stageZeroSupportAndDuplicates() throws {
        let empty = try STAGECore.synthesizeWeights(query: [1.0, 2.0], support: [])
        #expect(empty.zeroSupportFallback)
        #expect(empty.coefficients.isEmpty)
        #expect(empty.synthesizedDelta.isEmpty)

        let zeroSupport = [
            STAGESupportExample(embedding: [0.0, 0.0], adapterDelta: [1.0, 2.0]),
            STAGESupportExample(embedding: [1e-18, -1e-18], adapterDelta: [3.0, 4.0])
        ]
        let zeroOut = try STAGECore.synthesizeWeights(query: [1.0, 1.0], support: zeroSupport)
        #expect(zeroOut.zeroSupportFallback)
        #expect(zeroOut.coefficients == [0.0, 0.0])
        #expect(zeroOut.synthesizedDelta == [0.0, 0.0])

        #expect(throws: AdapterNumericsError.nonFiniteInput) {
            try STAGECore.synthesizeWeights(
                query: [1.0, 1.0],
                support: [STAGESupportExample(embedding: [0.0, 0.0], adapterDelta: [.nan, 1.0])]
            )
        }

        let dupSupport = [
            STAGESupportExample(embedding: [1.0, 2.0], adapterDelta: [2.0, -4.0]),
            STAGESupportExample(embedding: [1.0, 2.0], adapterDelta: [2.0, -4.0])
        ]
        let cfg = STAGEConfig(damping: 0.5)
        let dup = try STAGECore.synthesizeWeights(query: [1.0, 2.0], support: dupSupport, config: cfg)
        #expect(!dup.zeroSupportFallback)
        let expectedCoeff = 5.0 / 10.5
        #expect(abs(dup.coefficients[0] - expectedCoeff) < 1e-12)
        #expect(abs(dup.coefficients[1] - expectedCoeff) < 1e-12)
        #expect(abs(dup.synthesizedDelta[0] - (4.0 * expectedCoeff)) < 1e-12)
        #expect(abs(dup.synthesizedDelta[1] - (-8.0 * expectedCoeff)) < 1e-12)

        #expect(throws: AdapterNumericsError.dimensionMismatch) {
            try STAGECore.combineAdapterDeltas(deltas: [[1.0, 2.0]], coefficients: [1.0, 2.0])
        }
        #expect(throws: AdapterNumericsError.nonFiniteInput) {
            try STAGECore.combineAdapterDeltas(deltas: [[1.0, .infinity]], coefficients: [1.0])
        }
    }

    @Test("STAScheduleCore skips zero-length turns, rejects overflow spans, and emits monotone anchors")
    func staScheduleEdgeCases() throws {
        let cfg = try STAScheduleConfig(totalSteps: 8, fewStepCount: 4, backgroundWeight: 0.25)
        #expect(try STAScheduleCore.stageProgress(step: 0, config: cfg) == 0.0)
        #expect(try STAScheduleCore.stageProgress(step: 4, config: cfg) == 0.5)
        #expect(try STAScheduleCore.stageProgress(step: 20, config: cfg) == 1.0)
        #expect(STAScheduleCore.fewStepAnchors(config: cfg) == [0, 2, 4, 7])
        #expect(STAScheduleCore.fewStepAnchors(config: try STAScheduleConfig(totalSteps: 1, fewStepCount: 5)) == [0])

        let weights = try STAScheduleCore.turnTokenWeights(
            sequenceLength: 6,
            turns: [
                STATurnSpan(start: 0, length: 0, weight: 9.0),
                STATurnSpan(start: 1, length: 2, weight: 2.0),
                STATurnSpan(start: 6, length: 0, weight: 1.0)
            ],
            config: cfg
        )
        #expect(weights == [0.25, 2.0, 2.0, 0.25, 0.25, 0.25])
        #expect(try STAScheduleCore.turnTokenWeights(sequenceLength: 0, turns: [STATurnSpan(start: 0, length: 0)], config: cfg).isEmpty)

        #expect(throws: DistillationMathError.shapeMismatch(expected: "span within 0..<6", actual: "start=\(Int.max), length=1")) {
            try STAScheduleCore.turnTokenWeights(
                sequenceLength: 6,
                turns: [STATurnSpan(start: Int.max, length: 1, weight: 1.0)],
                config: cfg
            )
        }
        #expect(throws: DistillationMathError.negativeMaskWeight(index: 0, value: -1.0)) {
            try STAScheduleCore.turnTokenWeights(
                sequenceLength: 4,
                turns: [STATurnSpan(start: 0, length: 1, weight: -1.0)],
                config: cfg
            )
        }
    }

    @Test("WitnessPlayCore fails closed on empty or invalid pools, validates invalid non-finites, and breaks ties exactly")
    func witnessPlayCoreGuardsAndTieBreaks() throws {
        let empty = try WitnessPlayCore.evaluate(candidates: [])
        #expect(empty.verdict == .inconclusive)
        #expect(empty.winningWitness == nil)

        let onlyInvalid = try WitnessPlayCore.evaluate(candidates: [
            WitnessCandidate(id: "bad", claimScore: 0.9, severity: 0.9, isValid: false)
        ])
        #expect(onlyInvalid.verdict == .inconclusive)

        #expect(throws: RLTrajectoryMathError.nonFiniteInput("candidate.claimScore")) {
            try WitnessPlayCore.evaluate(candidates: [
                WitnessCandidate(id: "nan-claim", claimScore: .nan, severity: 0.1, isValid: false)
            ])
        }
        #expect(throws: RLTrajectoryMathError.nonFiniteInput("candidate.severity")) {
            try WitnessPlayCore.evaluate(candidates: [
                WitnessCandidate(id: "inf-sev", claimScore: 0.2, severity: .infinity, isValid: false)
            ])
        }

        let tied = try WitnessPlayCore.evaluate(candidates: [
            WitnessCandidate(id: "b", claimScore: 0.5, severity: 0.8, isValid: true),
            WitnessCandidate(id: "a", claimScore: 0.4, severity: 0.8, isValid: true),
            WitnessCandidate(id: "invalid-top", claimScore: 1.0, severity: 1.0, isValid: false)
        ])
        #expect(tied.verdict == .refuted)
        #expect(tied.winningWitness?.id == "a")

        let strictOrder = try WitnessPlayCore.evaluate(candidates: [
            WitnessCandidate(id: "a", claimScore: 0.5, severity: 0.8, isValid: true),
            WitnessCandidate(id: "z", claimScore: 0.5, severity: 0.8 + 1e-12, isValid: true)
        ])
        #expect(strictOrder.winningWitness?.id == "z")

        let upheld = try WitnessPlayCore.evaluate(candidates: [
            WitnessCandidate(id: "weak", claimScore: 0.2, severity: 0.1, isValid: true)
        ])
        #expect(upheld.verdict == .upheld)
        #expect(upheld.winningWitness == nil)

        let zeroVar = try WitnessPlayCore.groupRewards([3.0, 3.0, 3.0])
        #expect(zeroVar.skipped)
        #expect(zeroVar.normalized == [0.0, 0.0, 0.0])
    }
}

@Suite("Frontier 2027 M8 SP-LoRA, STAGE, STA and WitnessPlay MLX Tests", .serialized)
struct Frontier2027M8STAWitnessSPLoRAMLXTests {
    @Test("SPLoRAMLX keeps stable leak below 1e-5 and zero-pads rank above min(m,n)")
    func spLoRAMLXLeakAndRankPadding() throws {
        let delta = MLXRandom.normal([4, 6], dtype: .float32, key: MLXRandom.key(1725)) * 0.25
        let stableBasis = MLXArray([
            Float(1), 0, 0, 0, 0, 0,
            Float(1), 1, 0, 0, 0, 0
        ], [2, 6])
        let res = try SPLoRAMLX.projectAndFactorize(
            SPLoRAFactorizeRequest(deltaWeight: delta, stableBasis: stableBasis, rank: 7, seed: 11)
        )
        #expect(res.stableLeakNorm < 1e-5)
        #expect(res.loraA.shape == [6, 7])
        #expect(res.loraB.shape == [7, 4])
        let padA = res.loraA[0..., 4...]
        let padB = res.loraB[4..., 0...]
        let recon = SpectralLoRAMath.factorProduct(a: res.loraA, b: res.loraB, scale: 1.0)
        eval(padA, padB, recon, res.projectedDeltaWeight)
        #expect(abs(padA).max().item(Float.self) == 0.0)
        #expect(abs(padB).max().item(Float.self) == 0.0)
        #expect(abs(recon - res.projectedDeltaWeight).max().item(Float.self) < 1e-5)
    }

    @Test("SPLoRAMLX satisfies TinyModel qwen3Small and photon parity and reverts cleanly via PALNGSupport")
    func spLoRATinyModelParityAndRevert() throws {
        let tokens = MLXArray([Int32(1), 2, 3, 4], [1, 4])
        for family in [TinyModel.Family.qwen3Small, .photon] {
            try assertTinyModelSPLoRA(family: family, tokens: tokens)
        }
    }

    private func assertTinyModelSPLoRA(family: TinyModel.Family, tokens: MLXArray) throws {
        let model = try TinyModel.make(family)
        let module = model as Module
        module.train(false)
        let baseline = model(tokens, cache: nil)
        eval(baseline)
        let target = try #require(module.namedModules().first { $0.1 is Linear && !($0.1 is any Quantized) })
        let baseLinear = try #require(target.1 as? Linear)
        let (outDim, inDim) = baseLinear.shape
        let delta = MLXRandom.normal([outDim, inDim], dtype: .float32, key: MLXRandom.key(1726)) * 0.02
        var basisRow = Array(repeating: Float(0), count: inDim)
        basisRow[0] = 1.0
        let basis = MLXArray(basisRow, [1, inDim])
        let fact = try SPLoRAMLX.projectAndFactorize(
            SPLoRAFactorizeRequest(deltaWeight: delta, stableBasis: basis, rank: min(outDim, inDim), seed: 7)
        )
        #expect(fact.stableLeakNorm < 1e-5)
        let recon = SpectralLoRAMath.factorProduct(a: fact.loraA, b: fact.loraB, scale: 1.0)
        eval(recon, fact.projectedDeltaWeight)
        #expect(abs(recon - fact.projectedDeltaWeight).max().item(Float.self) < 1e-5)
        let x = MLXRandom.normal([2, inDim], dtype: baseLinear.weight.dtype, key: MLXRandom.key(1727))
        let expected = baseLinear(x) + (MLX.matmul(x.asType(.float32), fact.projectedDeltaWeight.T) * Float(1.5)).asType(baseLinear.weight.dtype)
        let adapter = try SPLoRAMLX.applyToLayer(
            SPLoRAApplyRequest(linear: baseLinear, loraA: fact.loraA, loraB: fact.loraB, scale: 1.5, seed: 7)
        )
        let actual = adapter(x)
        eval(expected, actual)
        let tol: Float = baseLinear.weight.dtype == .float32 ? 1e-5 : 2e-2
        #expect(abs(expected.asType(.float32) - actual.asType(.float32)).max().item(Float.self) < tol)
        PALNGSupport.applyUpdates(in: module, updates: [(target.0, adapter)])
        let adaptedModelOut = model(tokens, cache: nil)
        eval(adaptedModelOut)
        #expect(abs(baseline.asType(.float32) - adaptedModelOut.asType(.float32)).max().item(Float.self) > 0.0)
        #expect(PALNGSupport.revert(in: module) == [target.0])
        let afterRevert = model(tokens, cache: nil)
        eval(afterRevert)
        #expect(abs(baseline.asType(.float32) - afterRevert.asType(.float32)).max().item(Float.self) < 1e-5)
        try assertZeroSPLoRAParity(model: model, targetPath: target.0, linear: baseLinear, basis: basis, tokens: tokens, baseline: baseline)
    }

    private func assertZeroSPLoRAParity(
        model: any LanguageModel,
        targetPath: String,
        linear: Linear,
        basis: MLXArray,
        tokens: MLXArray,
        baseline: MLXArray
    ) throws {
        let module = model as Module
        let (outDim, inDim) = linear.shape
        let zeroFact = try SPLoRAMLX.projectAndFactorize(
            SPLoRAFactorizeRequest(deltaWeight: MLXArray.zeros([outDim, inDim], dtype: .float32), stableBasis: basis, rank: 2, seed: 7)
        )
        let zeroAdapter = try SPLoRAMLX.applyToLayer(
            SPLoRAApplyRequest(linear: linear, loraA: zeroFact.loraA, loraB: zeroFact.loraB, scale: 1.5, seed: 7)
        )
        PALNGSupport.applyUpdates(in: module, updates: [(targetPath, zeroAdapter)])
        let wrapped = model(tokens, cache: nil)
        eval(wrapped)
        #expect(abs(baseline.asType(.float32) - wrapped.asType(.float32)).max().item(Float.self) < 1e-5)
        #expect(PALNGSupport.revert(in: module) == [targetPath])
    }

    @Test("SPLoRAMLX DJ-1 matrix preserves forward, dtype, bias, scale, fuse and revert across 9 formats")
    func spLoRADJ1FormatMatrix() throws {
        let wBase = MLXRandom.normal([16, 64], dtype: .float32, key: MLXRandom.key(1730)) * 0.2
        let bBase = MLXRandom.normal([16], dtype: .float32, key: MLXRandom.key(1731)) * 0.1
        let xBase = MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(1732)) * 0.5
        let nvPack = QuantAlignedQuantizer.repackNVFP4(wBase.asType(.bfloat16), dtype: .bfloat16, directGlobalScale: false)
        let rgsPack = QuantAlignedQuantizer.repackNVFP4(wBase.asType(.bfloat16), dtype: .bfloat16, directGlobalScale: true)
        let delta = MLXRandom.normal([16, 64], dtype: .float32, key: MLXRandom.key(1733)) * 0.05
        var basisRow = Array(repeating: Float(0), count: 64)
        basisRow[0] = 1.0
        let fact = try SPLoRAMLX.projectAndFactorize(
            SPLoRAFactorizeRequest(deltaWeight: delta, stableBasis: MLXArray(basisRow, [1, 64]), rank: 16, seed: 5)
        )
        #expect(fact.stableLeakNorm < 1e-5)

        let cases: [(name: String, layer: Linear, inputDType: DType, fuseTol: Float)] = [
            ("dense-fp32", Linear(weight: wBase, bias: bBase), .float32, 1e-4),
            ("dense-bf16", Linear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16)), .bfloat16, 2e-2),
            ("affine-f16", QuantizedLinear(weight: wBase.asType(.float16), bias: bBase.asType(.float16), groupSize: 64, bits: 4, mode: .affine), .float16, 0.25),
            ("affine-bf16", QuantizedLinear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16), groupSize: 64, bits: 4, mode: .affine), .bfloat16, 0.35),
            ("mxfp4", QuantizedLinear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16), groupSize: 32, bits: 4, mode: .mxfp4), .bfloat16, 0.35),
            ("mxfp8", QuantizedLinear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16), groupSize: 32, bits: 8, mode: .mxfp8), .bfloat16, 0.08),
            ("nvfp4", QuantizedLinear(weight: nvPack.wq, bias: bBase.asType(.bfloat16), scales: nvPack.scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvPack.globalScale), .bfloat16, 0.35),
            ("nf4", NF4Linear(dense: wBase, bias: bBase, groupSize: 32), .float32, 0.35),
            ("raon1", Raon1GlobalScaledLinear(weight: rgsPack.wq, scales: rgsPack.scales, globalScale: rgsPack.globalScale, bias: bBase.asType(.bfloat16)), .bfloat16, 0.35)
        ]

        for entry in cases {
            let x = xBase.asType(entry.inputDType)
            let baseline = entry.layer(x)
            let adapter = try SPLoRAMLX.applyToLayer(
                SPLoRAApplyRequest(linear: entry.layer, loraA: fact.loraA, loraB: fact.loraB, scale: 2.5, seed: 5)
            )
            let adaptedOut = adapter(x)
            let fused = try #require(adapter.fused() as? Linear)
            let fusedOut = fused(x)
            let reverted = try #require(adapter.reverted() as? Linear)
            let revertedOut = reverted(x)
            eval(baseline, adaptedOut, fusedOut, revertedOut)
            #expect(adaptedOut.dtype == baseline.dtype, "SPLoRA dtype mismatch for \(entry.name)")
            if entry.name == "dense-fp32" {
                let expected = baseline + MLX.matmul(x, fact.projectedDeltaWeight.T) * Float(2.5)
                eval(expected)
                #expect(abs(adaptedOut - expected).max().item(Float.self) < 1e-5)
            }
            #expect(abs(adaptedOut.asType(.float32) - fusedOut.asType(.float32)).max().item(Float.self) < entry.fuseTol, "SPLoRA fuse mismatch for \(entry.name)")
            #expect(abs(baseline.asType(.float32) - revertedOut.asType(.float32)).max().item(Float.self) < 1e-5, "SPLoRA revert mismatch for \(entry.name)")
            if entry.layer is any Quantized {
                #expect(fused.trainableParameters().flattened().isEmpty, "fused \(entry.name) must be frozen")
            }
            assertQuantizedMetadata(name: entry.name, original: entry.layer, fused: fused)
        }
    }

    private func assertQuantizedMetadata(name: String, original: Linear, fused: Linear) {
        if let origBias = original.bias {
            #expect(fused.bias != nil, "fused \(name) dropped bias")
            if let fusedBias = fused.bias {
                eval(origBias, fusedBias)
                #expect(abs(origBias.asType(.float32) - fusedBias.asType(.float32)).max().item(Float.self) < 1e-5, "fused \(name) bias drifted")
            }
        } else {
            #expect(fused.bias == nil, "fused \(name) invented bias")
        }
        guard let origQL = original as? QuantizedLinear, let fusedQL = fused as? QuantizedLinear else { return }
        if origQL.mode == .affine {
            #expect(fusedQL.scales.dtype == origQL.scales.dtype, "fused \(name) scales dtype drifted")
            #expect(fusedQL.biases?.dtype == origQL.biases?.dtype, "fused \(name) biases dtype drifted")
        } else if origQL.mode == .nvfp4 {
            #expect(fusedQL.globalScale != nil, "fused \(name) dropped globalScale")
            #expect(fusedQL.biases == nil, "fused \(name) invented biases")
        } else {
            #expect(fusedQL.biases == nil, "fused \(name) invented biases")
            #expect(fusedQL.globalScale == nil, "fused \(name) invented globalScale")
        }
    }
}

extension Frontier2027M8STAWitnessSPLoRAMLXTests {
    @Test("STAGEMLX matches CPU Double synthesis within 1e-4 and returns exact zeros on empty support")
    func stageMLXParityAndZeroSupport() throws {
        let target = STAGELoRATarget(outDim: 4, inDim: 6, rank: 4, seed: 9)
        let empty = try STAGEMLX.synthesizeLoRA(
            STAGESynthesisRequest(queryEmbedding: [1.0, 0.5, -0.5], support: [], target: target)
        )
        #expect(empty.coreResult.zeroSupportFallback)
        eval(empty.loraA, empty.loraB, empty.deltaWeight)
        #expect(abs(empty.loraA).max().item(Float.self) == 0.0)
        #expect(abs(empty.loraB).max().item(Float.self) == 0.0)
        #expect(abs(empty.deltaWeight).max().item(Float.self) == 0.0)

        for badTarget in [
            STAGELoRATarget(outDim: 2, inDim: 2, rank: Int.max, seed: 9),
            STAGELoRATarget(outDim: Int.max, inDim: 2, rank: 2, seed: 9),
            STAGELoRATarget(outDim: 2, inDim: Int.max, rank: 2, seed: 9),
            STAGELoRATarget(outDim: 10_000, inDim: 10_000, rank: 4, seed: 9),
        ] {
            #expect(throws: BasaltError.self) {
                _ = try STAGEMLX.synthesizeLoRA(
                    STAGESynthesisRequest(queryEmbedding: [1.0, 0.5, -0.5], support: [], target: badTarget)
                )
            }
        }

        let delta0 = (0 ..< 24).map { Double($0 + 1) * 0.03 }
        let delta1 = (0 ..< 24).map { Double($0 % 5) * 0.05 - 0.1 }
        let support = [
            STAGESupportExample(embedding: [1.0, 0.0, 0.5], adapterDelta: delta0),
            STAGESupportExample(embedding: [0.0, 1.0, -0.5], adapterDelta: delta1)
        ]
        let query = [0.7, -0.3, 0.4]
        let cfg = STAGEConfig(damping: 0.1)
        let cpu = try STAGECore.synthesizeWeights(query: query, support: support, config: cfg)
        let mlx = try STAGEMLX.synthesizeLoRA(
            STAGESynthesisRequest(queryEmbedding: query, support: support, target: target, config: cfg)
        )
        #expect(!mlx.coreResult.zeroSupportFallback)
        let cpuMatrix = MLXArray(cpu.synthesizedDelta.map { Float($0) }, [4, 6])
        let recon = SpectralLoRAMath.factorProduct(a: mlx.loraA, b: mlx.loraB, scale: 1.0)
        eval(mlx.deltaWeight, recon, cpuMatrix)
        #expect(abs(mlx.deltaWeight - cpuMatrix).max().item(Float.self) < 1e-5)
        #expect(abs(recon - cpuMatrix).max().item(Float.self) < 1e-4)
    }

    @Test("STADistillMLX matches distillationStep on qwen3Small, pads photon, restores mode, and rejects empty seqLen")
    func staDistillMLXParityAndPadding() throws {
        let schedule = try STAScheduleConfig(totalSteps: 4, fewStepCount: 2, backgroundWeight: 0.0)
        let turns = [
            STATurnSpan(start: 0, length: 0, weight: 5.0),
            STATurnSpan(start: 1, length: 2, weight: 1.0),
            STATurnSpan(start: 3, length: 2, weight: 2.0)
        ]
        #expect(throws: DistillationMathError.emptyInput(context: "STA turn weights")) {
            _ = try STADistillMLX.buildTurnWeights(batchSize: 1, seqLen: 0, turns: turns, schedule: schedule)
        }

        let qwen = try TinyModel.make(.qwen3Small)
        let qwenModule = qwen as Module
        qwenModule.train(false)
        #expect(throws: DistillationMathError.emptyInput(context: "STA distillation inputs")) {
            _ = try STADistillMLX.step(
                model: qwen,
                request: STADistillStepRequest(
                    inputs: MLXArray.zeros([1, 0], dtype: .int32),
                    teacherLogits: MLXArray.zeros([1, 0, 256], dtype: .float32),
                    turns: [],
                    schedule: schedule
                )
            )
        }
        let qTokens = MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8], [1, 8])
        let qTeacher = MLXRandom.normal([1, 8, 256], dtype: .float32, key: MLXRandom.key(1740))
        eval(qTeacher)
        let staQwen = try STADistillMLX.step(
            model: qwen,
            request: STADistillStepRequest(inputs: qTokens, teacherLogits: qTeacher, turns: turns, schedule: schedule)
        )
        let rawWeights = MLXArray([Float(0), 1, 1, 2, 2, 0, 0, 0], [1, 8])
        let refQwen = try Frontier2027DistillationMLX.distillationStep(
            model: qwen,
            batch: Frontier2027DistillationBatch(inputs: qTokens, teacherLogits: qTeacher, rawWeights: rawWeights)
        )
        #expect(abs(staQwen.lossValue - refQwen.lossValue) < 1e-5)
        #expect(staQwen.hasFiniteGradients)
        #expect(!qwenModule.training)

        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        photon.train(false)
        let pTokens = MLXArray([Int32(1), 2, 3, 4, 5], [1, 5])
        let pTeacher = MLXRandom.normal([1, 5, photon.vocabularySize], dtype: .float32, key: MLXRandom.key(1741))
        eval(pTeacher)
        let staPhoton = try STADistillMLX.step(
            model: photon,
            request: STADistillStepRequest(inputs: pTokens, teacherLogits: pTeacher, turns: turns, schedule: schedule)
        )
        #expect(staPhoton.paddedWidth >= max(8, photon.compressionRatio))
        #expect(staPhoton.paddedWidth.isMultiple(of: 8))
        #expect(staPhoton.paddedWidth.isMultiple(of: photon.compressionRatio))
        #expect(staPhoton.lossValue.isFinite)
        #expect(staPhoton.hasFiniteGradients)
        #expect(!photon.training)
    }

    @Test("WitnessPlayMLX matches CPU Double reward normalization and fails closed on non-finite input")
    func witnessPlayMLXParityAndGuards() throws {
        let rewards = MLXArray([Float(1.0), 3.0, 5.0, 7.0])
        let mlx = try WitnessPlayMLX.normalizeRewards(rewards)
        let cpu = try WitnessPlayCore.groupRewards([1.0, 3.0, 5.0, 7.0])
        eval(mlx.normalized)
        let actual = mlx.normalized.asArray(Float.self)
        #expect(!mlx.skipped)
        #expect(abs(mlx.mean - cpu.mean) < 1e-12)
        for idx in actual.indices {
            #expect(abs(actual[idx] - Float(cpu.normalized[idx])) < 1e-5)
        }

        let flat = try WitnessPlayMLX.normalizeRewards(MLXArray([Float(4.0), 4.0]))
        eval(flat.normalized)
        #expect(flat.skipped)
        #expect(flat.normalized.asArray(Float.self) == [0.0, 0.0])

        #expect(throws: RLTrajectoryMathError.nonFiniteInput("values")) {
            _ = try WitnessPlayMLX.normalizeRewards(MLXArray([Float(1.0), .nan]))
        }
    }
}
