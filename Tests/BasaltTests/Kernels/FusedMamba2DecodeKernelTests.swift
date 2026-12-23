@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("FusedMamba2DecodeKernel", .serialized)
struct FusedMamba2DecodeKernelTests {
    @Test("Matches stock MLX reference across float32, float16, and bfloat16 dtypes")
    func parityAcrossFloatingDTypes() {
        let cases: [(DType, Float, Float, Float)] = [
            (.float32, 1e-4, 1e-5, 1e-5),
            (.float16, 1e-2, 5e-3, 1e-3),
            (.bfloat16, 3e-2, 1e-2, 1e-2),
        ]
        for (index, entry) in cases.enumerated() {
            let cfg = FusedMamba2DecodeConfig(
                numHeads: 8, headDim: 32, numGroups: 2, ssmStateSize: 64, convKernelSize: 4
            ).withTimingAndNorm(timeStepMin: 0.001, timeStepMax: 100.0, normEps: 1e-5)
            let inputs = makeInputs(batch: 2, config: cfg, dtype: entry.0, seed: 169210 + UInt64(index))
            assertParity(inputs, outputTol: entry.1, stateTol: entry.2, convTol: entry.3)
        }
    }

    @Test("Matches reference on odd non-power-of-two geometry and kernel size 1 or 2")
    func parityOnOddGeometryAndKernelSizes() {
        let configs: [FusedMamba2DecodeConfig] = [
            FusedMamba2DecodeConfig(numHeads: 6, headDim: 17, numGroups: 3, ssmStateSize: 33, convKernelSize: 3),
            FusedMamba2DecodeConfig(numHeads: 5, headDim: 13, numGroups: 5, ssmStateSize: 19, convKernelSize: 4),
            FusedMamba2DecodeConfig(numHeads: 4, headDim: 16, numGroups: 2, ssmStateSize: 17, convKernelSize: 1),
            FusedMamba2DecodeConfig(numHeads: 4, headDim: 16, numGroups: 2, ssmStateSize: 65, convKernelSize: 2),
        ]
        for (index, cfg) in configs.enumerated() {
            let inputs = makeInputs(batch: 1, config: cfg, dtype: .float32, seed: 169220 + UInt64(index))
            assertParity(inputs, outputTol: 1e-4, stateTol: 1e-5, convTol: 1e-5)
        }
    }

    @Test("Handles small buffers below 8 elements for DJ-12 constant address space safety")
    func smallBufferConstantAddressSpaceParity() {
        let configs = [
            FusedMamba2DecodeConfig(numHeads: 1, headDim: 3, numGroups: 1, ssmStateSize: 5, convKernelSize: 2),
            FusedMamba2DecodeConfig(numHeads: 1, headDim: 1, numGroups: 1, ssmStateSize: 1, convKernelSize: 1),
        ]
        for (index, cfg) in configs.enumerated() {
            let timed = cfg.withTimingAndNorm(timeStepMin: 0.0, timeStepMax: .infinity, normEps: 1e-5)
            let inputs = makeInputs(batch: 1, config: timed, dtype: .float32, seed: 169230 + UInt64(index))
            assertParity(inputs, outputTol: 1e-4, stateTol: 1e-5, convTol: 1e-5)
        }
    }

    @Test("Handles absent bias, absent gate, absent norm, and split norm group sizes")
    func optionalInputsAndSplitNormParity() {
        let baseCfg = FusedMamba2DecodeConfig(
            numHeads: 4, headDim: 16, numGroups: 2, ssmStateSize: 16, convKernelSize: 4
        )
        let noOptional = makeInputs(
            batch: 2, config: baseCfg, dtype: .float32,
            options: InputOptions(includeBias: false, includeGateAndNorm: false), seed: 169240
        )
        assertParity(noOptional, outputTol: 1e-4, stateTol: 1e-5, convTol: 1e-5)

        let splitCfg = baseCfg.withTimingAndNorm(normGroupSize: baseCfg.intermediateSize, normEps: 1e-5)
        let splitInputs = makeInputs(batch: 2, config: splitCfg, dtype: .float32, seed: 169241)
        assertParity(splitInputs, outputTol: 1e-4, stateTol: 1e-5, convTol: 1e-5)
    }

    @Test("Falls back cleanly to stock reference when sequence length exceeds 1")
    func prefillSequenceLengthFallsBackCleanly() {
        let cfg = FusedMamba2DecodeConfig(
            numHeads: 4, headDim: 16, numGroups: 2, ssmStateSize: 16, convKernelSize: 4
        )
        let convIn = MLXRandom.normal([1, 5, cfg.convDim], key: MLXRandom.key(169250)) * 0.2
        let convState = MLXRandom.normal([1, 3, cfg.convDim], key: MLXRandom.key(169251)) * 0.2
        let convWeight = MLXRandom.normal([cfg.convDim, 4, 1], key: MLXRandom.key(169252)) * 0.2
        let dt = MLXRandom.normal([1, 5, cfg.numHeads], key: MLXRandom.key(169253)) * 0.2
        let dtBias = MLXArray.zeros([cfg.numHeads], dtype: .float32)
        let aLog = MLXArray.zeros([cfg.numHeads], dtype: .float32)
        let dSkip = MLXArray.ones([cfg.numHeads], dtype: .float32)
        let conv = FusedMamba2ConvInputs(input: convIn, state: convState, weight: convWeight)
        let ssm = FusedMamba2SSMInputs(dt: dt, dtBias: dtBias, aLog: aLog, dSkip: dSkip)
        let out = FusedMamba2DecodeKernel.step(config: cfg, conv: conv, ssm: ssm)
        eval(out.output, out.nextConvState, out.nextSSMState)
        #expect(!out.usedMetal)
        #expect(out.output.shape == [1, 5, cfg.intermediateSize])
        #expect(out.nextConvState.shape == [1, 3, cfg.convDim])
        #expect(out.nextSSMState.shape == [1, cfg.numHeads, cfg.headDim, cfg.ssmStateSize])
    }

    @Test("Produces zero NaNs or Infs on zero rows and extreme parameter values")
    func numericalSafetyOnZeroAndExtremeValues() {
        let cfg = FusedMamba2DecodeConfig(
            numHeads: 4, headDim: 8, numGroups: 2, ssmStateSize: 16, convKernelSize: 4
        ).withTimingAndNorm(timeStepMin: 0.0, timeStepMax: 100.0, normEps: 1e-6)
        let conv = FusedMamba2ConvInputs(
            input: MLXArray.zeros([1, 1, cfg.convDim], dtype: .float16),
            state: MLXArray.zeros([1, 3, cfg.convDim], dtype: .float16),
            weight: MLXArray.zeros([cfg.convDim, 4, 1], dtype: .float16)
        )
        let ssm = FusedMamba2SSMInputs(
            dt: MLXArray([Float(-100.0), Float(100.0), Float(-500.0), Float(0.0)]).reshaped([1, 1, 4]).asType(.float16),
            dtBias: MLXArray.zeros([4], dtype: .float32),
            aLog: MLXArray([Float(100.0), Float(-100.0), Float(0.0), Float(10.0)]),
            dSkip: MLXArray.ones([4], dtype: .float32),
            state: MLXArray.zeros([1, 4, 8, 16], dtype: .float32)
        )
        let norm = FusedMamba2NormInputs(
            gate: MLXArray.zeros([1, 1, cfg.intermediateSize], dtype: .float16),
            weight: MLXArray.ones([cfg.intermediateSize], dtype: .float32)
        )
        let out = FusedMamba2DecodeKernel.step(config: cfg, conv: conv, ssm: ssm, norm: norm)
        eval(out.output, out.nextConvState, out.nextSSMState)
        #expect(isFinite(out.output).all().item(Bool.self))
        #expect(isFinite(out.nextConvState).all().item(Bool.self))
        #expect(isFinite(out.nextSSMState).all().item(Bool.self))
        #expect(abs(out.output.asType(.float32)).max().item(Float.self) == 0.0)
    }

    @Test("Matches Nemotron Cascade 3 tiny fixture geometry across multiple decode steps")
    func multiStepCascade3GeometryParity() throws {
        let model = try TinyModel.makeNemotronCascade3()
        let mc = model.configuration
        let cfg = FusedMamba2DecodeConfig(
            numHeads: mc.mambaNumHeads,
            headDim: mc.mambaHeadDim,
            numGroups: mc.nGroups,
            ssmStateSize: mc.ssmStateSize,
            convKernelSize: mc.convKernel
        ).withTimingAndNorm(
            timeStepMin: mc.timeStepLimitMin,
            timeStepMax: mc.timeStepLimitMax,
            normEps: mc.layerNormEpsilon
        )
        let base = makeInputs(batch: 1, config: cfg, dtype: .bfloat16, seed: 169260)
        var fusedConvState = base.conv.state
        var fusedSSMState = base.ssm.state
        var refConvState = base.conv.state
        var refSSMState = base.ssm.state
        for step in 0 ..< 4 {
            let stepIn = makeInputs(batch: 1, config: cfg, dtype: .bfloat16, seed: 169270 + UInt64(step))
            let fOut = FusedMamba2DecodeKernel.step(
                config: cfg,
                conv: FusedMamba2ConvInputs(
                    input: stepIn.conv.input, state: fusedConvState,
                    weight: base.conv.weight, bias: base.conv.bias
                ),
                ssm: FusedMamba2SSMInputs(
                    dt: stepIn.ssm.dt, dtBias: base.ssm.dtBias,
                    aLog: base.ssm.aLog, dSkip: base.ssm.dSkip, state: fusedSSMState
                ),
                norm: FusedMamba2NormInputs(gate: stepIn.norm.gate, weight: base.norm.weight)
            )
            let rOut = FusedMamba2DecodeKernel.referenceStep(
                config: cfg,
                conv: FusedMamba2ConvInputs(
                    input: stepIn.conv.input, state: refConvState,
                    weight: base.conv.weight, bias: base.conv.bias
                ),
                ssm: FusedMamba2SSMInputs(
                    dt: stepIn.ssm.dt, dtBias: base.ssm.dtBias,
                    aLog: base.ssm.aLog, dSkip: base.ssm.dSkip, state: refSSMState
                ),
                norm: FusedMamba2NormInputs(gate: stepIn.norm.gate, weight: base.norm.weight)
            )
            eval(fOut.output, fOut.nextConvState, fOut.nextSSMState, rOut.output, rOut.nextConvState, rOut.nextSSMState)
            fusedConvState = fOut.nextConvState
            fusedSSMState = fOut.nextSSMState
            refConvState = rOut.nextConvState
            refSSMState = rOut.nextSSMState
            let yDiff = abs(fOut.output.asType(.float32) - rOut.output.asType(.float32)).max().item(Float.self)
            let sDiff = abs(fOut.nextSSMState.asType(.float32) - rOut.nextSSMState.asType(.float32)).max().item(Float.self)
            #expect(yDiff <= 4e-2)
            #expect(sDiff <= 2e-2)
        }
    }
}

private extension FusedMamba2DecodeKernelTests {
    struct CaseInputs {
        let config: FusedMamba2DecodeConfig
        let conv: FusedMamba2ConvInputs
        let ssm: FusedMamba2SSMInputs
        let norm: FusedMamba2NormInputs
    }

    struct InputOptions {
        var stateDType: DType = .float32
        var includeBias = true
        var includeGateAndNorm = true
    }

    func makeInputs(
        batch: Int,
        config: FusedMamba2DecodeConfig,
        dtype: DType,
        options: InputOptions = InputOptions(),
        seed: UInt64 = 169201
    ) -> CaseInputs {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 11)
        let scale: Float = 0.25
        let convIn = (MLXRandom.normal([batch, 1, config.convDim], key: keys[0]) * scale).asType(dtype)
        let keep = max(config.convKernelSize - 1, 0)
        let convState = keep > 0
            ? (MLXRandom.normal([batch, keep, config.convDim], key: keys[1]) * scale).asType(dtype)
            : MLXArray.zeros([batch, 0, config.convDim], dtype: dtype)
        let convWeight = (MLXRandom.normal([config.convDim, config.convKernelSize, 1], key: keys[2]) * scale)
            .asType(dtype)
        let convBias = options.includeBias
            ? (MLXRandom.normal([config.convDim], key: keys[3]) * scale).asType(dtype)
            : nil
        let gate = options.includeGateAndNorm
            ? (MLXRandom.normal([batch, 1, config.intermediateSize], key: keys[4]) * scale).asType(dtype)
            : nil
        let dt = (MLXRandom.normal([batch, 1, config.numHeads], key: keys[5]) * scale).asType(dtype)
        let dtBias = (MLXRandom.normal([config.numHeads], key: keys[6]) * scale).asType(.float32)
        let aLog = (MLXRandom.uniform(low: -1.0, high: 1.0, [config.numHeads], key: keys[7])).asType(.float32)
        let dSkip = (MLXRandom.normal([config.numHeads], key: keys[8]) * scale).asType(.float32)
        let ssmState = (MLXRandom.normal(
            [batch, config.numHeads, config.headDim, config.ssmStateSize], key: keys[9]
        ) * scale).asType(options.stateDType)
        let normWeight = options.includeGateAndNorm
            ? (MLXRandom.uniform(low: 0.5, high: 1.5, [config.intermediateSize], key: keys[10])).asType(.float32)
            : nil
        return CaseInputs(
            config: config,
            conv: FusedMamba2ConvInputs(input: convIn, state: convState, weight: convWeight, bias: convBias),
            ssm: FusedMamba2SSMInputs(dt: dt, dtBias: dtBias, aLog: aLog, dSkip: dSkip, state: ssmState),
            norm: FusedMamba2NormInputs(gate: gate, weight: normWeight)
        )
    }

    func assertParity(
        _ inputs: CaseInputs,
        outputTol: Float,
        stateTol: Float,
        convTol: Float,
        expectMetal: Bool = true
    ) {
        let fused = FusedMamba2DecodeKernel.step(
            config: inputs.config, conv: inputs.conv, ssm: inputs.ssm, norm: inputs.norm, useMetal: true
        )
        let ref = FusedMamba2DecodeKernel.referenceStep(
            config: inputs.config, conv: inputs.conv, ssm: inputs.ssm, norm: inputs.norm
        )
        eval(fused.output, fused.nextConvState, fused.nextSSMState, ref.output, ref.nextConvState, ref.nextSSMState)

        if Device.defaultDevice() == .gpu { #expect(fused.usedMetal == expectMetal) }
        #expect(fused.output.shape == ref.output.shape)
        #expect(fused.output.dtype == ref.output.dtype)
        #expect(fused.nextConvState.shape == ref.nextConvState.shape)
        #expect(fused.nextConvState.dtype == ref.nextConvState.dtype)
        #expect(fused.nextSSMState.shape == ref.nextSSMState.shape)
        #expect(fused.nextSSMState.dtype == ref.nextSSMState.dtype)

        let yDiff = abs(fused.output.asType(.float32) - ref.output.asType(.float32)).max().item(Float.self)
        let sDiff = abs(fused.nextSSMState.asType(.float32) - ref.nextSSMState.asType(.float32)).max().item(Float.self)
        #expect(yDiff.isFinite && yDiff <= outputTol)
        #expect(sDiff.isFinite && sDiff <= stateTol)
        if fused.nextConvState.size > 0 {
            let cDiff = abs(fused.nextConvState.asType(.float32) - ref.nextConvState.asType(.float32))
                .max().item(Float.self)
            #expect(cDiff.isFinite && cDiff <= convTol)
        }
    }
}
