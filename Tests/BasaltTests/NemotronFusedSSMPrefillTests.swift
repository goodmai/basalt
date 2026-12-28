import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private struct PrefillConvCase {
    let batch: Int
    let seqLen: Int
    let convDim: Int
    let kernelSize: Int
    let withPriorState: Bool
    let withBias: Bool
    let inputOffset: Int
    let dtype: DType
    let tol: Float
    let seed: UInt64
}

private struct PrefillDTDecayCase {
    let batch: Int
    let seqLen: Int
    let numHeads: Int
    let dtOffset: Int
    let limit: NemotronDTLimits
    let dtype: DType
    let tol: Float
    let seed: UInt64
}

@Suite("Nemotron Mamba-2 fused prefill Conv1d+SiLU and dt-softplus Metal kernels (#1692)", .serialized)
struct NemotronFusedSSMPrefillTests {
    @Test(
        "Fused Conv1d+SiLU+state prefill matches stock MLX across T, kernelSize, batch, prior state, and dtypes",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func convSiluPrefillParityMatrix(dtype: DType) {
        let seqLengths = [1, 3, 4, 17, 64]
        let kernelSizes = [2, 4]
        let batches = [1, 2]
        let tol: Float = dtype == .float32 ? 1e-4 : 2e-3
        var seed: UInt64 = 169201
        for batch in batches {
            for k in kernelSizes {
                for seqLen in seqLengths {
                    seed &+= 1
                    verifyConvCase(PrefillConvCase(
                        batch: batch, seqLen: seqLen, convDim: 48, kernelSize: k,
                        withPriorState: true, withBias: true, inputOffset: 0,
                        dtype: dtype, tol: tol, seed: seed
                    ))
                    verifyConvCase(PrefillConvCase(
                        batch: batch, seqLen: seqLen, convDim: 33, kernelSize: k,
                        withPriorState: false, withBias: false, inputOffset: 16,
                        dtype: dtype, tol: tol, seed: seed &+ 97
                    ))
                }
            }
        }
    }

    @Test(
        "Fused dt softplus and dA decay prefill matches stock MLX across T, batch, limits, and dtypes",
        arguments: [DType.float32, .float16, .bfloat16]
    )
    func dtDecayPrefillParityMatrix(dtype: DType) {
        let seqLengths = [1, 3, 4, 17, 64]
        let batches = [1, 2]
        let headCounts = [4, 17, 64]
        let tol: Float = dtype == .float32 ? 1e-4 : 2e-3
        var seed: UInt64 = 169301
        for batch in batches {
            for seqLen in seqLengths {
                for heads in headCounts {
                    seed &+= 1
                    let bounded = (seqLen % 2 == 0)
                    let limit = bounded ? NemotronDTLimits(min: 0.001, max: 10.0) : .unbounded
                    let dtOffset = bounded ? 24 : 0
                    verifyDTDecayCase(PrefillDTDecayCase(
                        batch: batch, seqLen: seqLen, numHeads: heads, dtOffset: dtOffset,
                        limit: limit, dtype: dtype, tol: tol, seed: seed
                    ))
                }
            }
        }
    }

    @Test(
        "Multi-chunk prefill convState carry matches single-shot prefill across kernel sizes",
        arguments: [2, 4]
    )
    func multiChunkConvStateContinuity(kernelSize: Int) {
        let batch = 2
        let convDim = 40
        let totalT = 21
        let xAll = (MLXRandom.normal([batch, totalT, convDim], key: MLXRandom.key(169401)) * 0.15).asType(.float32)
        let initState = (MLXRandom.normal([batch, kernelSize - 1, convDim], key: MLXRandom.key(169402)) * 0.15).asType(.float32)
        let weight = (MLXRandom.normal([convDim, kernelSize, 1], key: MLXRandom.key(169403)) * 0.15).asType(.float32)
        let bias = (MLXRandom.normal([convDim], key: MLXRandom.key(169404)) * 0.02).asType(.float32)

        let full = NemotronFusedSSMPrefillKernel.convSiluPrefill(
            NemotronPrefillConvSiluRequest(x: xAll, convState: initState, convWeight: weight, convBias: bias)
        )
        let c1 = NemotronFusedSSMPrefillKernel.convSiluPrefill(
            NemotronPrefillConvSiluRequest(x: xAll[0..., 0 ..< 1, 0...], convState: initState, convWeight: weight, convBias: bias)
        )
        let c2 = NemotronFusedSSMPrefillKernel.convSiluPrefill(
            NemotronPrefillConvSiluRequest(x: xAll[0..., 1 ..< 4, 0...], convState: c1.newConvState, convWeight: weight, convBias: bias)
        )
        let c3 = NemotronFusedSSMPrefillKernel.convSiluPrefill(
            NemotronPrefillConvSiluRequest(x: xAll[0..., 4 ..< totalT, 0...], convState: c2.newConvState, convWeight: weight, convBias: bias)
        )
        let stitched = concatenated([c1.convOut, c2.convOut, c3.convOut], axis: 1)
        eval(full.convOut, full.newConvState, stitched, c3.newConvState)

        let outDiff = MLX.abs(full.convOut - stitched).max().item(Float.self)
        let stateDiff = MLX.abs(full.newConvState - c3.newConvState).max().item(Float.self)
        #expect(outDiff <= 1e-4)
        #expect(stateDiff <= 1e-5)
    }

    @Test("Fused prefill kernels match stock MLX on TinyModel NemotronCascade3 Mamba-2 layer weights (#228)")
    func tinyNemotronCascade3LayerParity() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 169501, pattern: "ME*E")
        model.train(false)
        let cfg = model.configuration
        let inter = cfg.mambaNumHeads * cfg.mambaHeadDim
        let convDim = inter + 2 * cfg.nGroups * cfg.ssmStateSize
        guard case .array(let layers)? = model.backbone.children()["layers"],
              case .value(let layer0) = layers[0],
              let mixer = layer0.children()[unwrapping: "mixer"],
              let inProj = mixer.children()[unwrapping: "in_proj"] as? Linear,
              let conv1d = mixer.children()[unwrapping: "conv1d"] as? Conv1d,
              case .value(let aLog)? = mixer.parameters()["A_log"],
              case .value(let dtBias)? = mixer.parameters()["dt_bias"] else {
            Issue.record("Expected Mamba-2 mixer at layer 0 of TinyModel NemotronCascade3")
            return
        }
        let hidden = (MLXRandom.normal([2, 17, cfg.hiddenSize], key: MLXRandom.key(169502)) * 0.2).asType(.float32)
        let projected = inProj(hidden)
        let priorState = (MLXRandom.normal([2, cfg.convKernel - 1, convDim], key: MLXRandom.key(169503)) * 0.1).asType(.float32)

        let convReq = NemotronPrefillConvSiluRequest(
            x: projected, convState: priorState, convWeight: conv1d.weight,
            convBias: conv1d.bias, inputOffset: inter
        )
        let dtReq = NemotronPrefillDTDecayRequest(
            dt: projected, dtBias: dtBias, aLog: aLog,
            timeStepLimit: NemotronDTLimits(min: cfg.timeStepLimitMin, max: cfg.timeStepLimitMax),
            dtOffset: inter + convDim
        )
        let convGPU = NemotronFusedSSMPrefillKernel.convSiluPrefill(convReq, useMetal: true)
        let convRef = NemotronFusedSSMPrefillKernel.referenceConvSiluPrefill(convReq)
        let dtGPU = NemotronFusedSSMPrefillKernel.dtDecayPrefill(dtReq, useMetal: true)
        let dtRef = NemotronFusedSSMPrefillKernel.referenceDTDecayPrefill(dtReq)
        eval(convGPU.convOut, convGPU.newConvState, convRef.convOut, convRef.newConvState,
             dtGPU.dt, dtGPU.dA, dtRef.dt, dtRef.dA)

        #expect(MLX.abs(convGPU.convOut - convRef.convOut).max().item(Float.self) <= 1e-4)
        #expect(MLX.abs(convGPU.newConvState - convRef.newConvState).max().item(Float.self) <= 1e-4)
        #expect(MLX.abs(dtGPU.dt - dtRef.dt).max().item(Float.self) <= 1e-4)
        #expect(MLX.abs(dtGPU.dA - dtRef.dA).max().item(Float.self) <= 1e-4)
    }

    @Test("Fused prefill kernels handle DJ-12 small buffers, FP16 extremes, non-contiguous inputs, CPU fallback, and atomic telemetry")
    func edgeCasesExtremesFallbackAndTelemetry() {
        NemotronFusedSSMPrefillKernel.resetTelemetry()
        let zeroSnap = NemotronFusedSSMPrefillKernel.telemetrySnapshot()
        #expect(zeroSnap.totalHits == 0 && zeroSnap.totalFallbacks == 0)

        verifyDJ12SmallBuffersAndExtremes()
        verifyNonContiguousAndCPUFallback()
        verifyAdmissionGuardsAndEmptyFallbacks()
    }
}

extension NemotronFusedSSMPrefillTests {
    private func verifyConvCase(_ c: PrefillConvCase) {
        let inStride = c.inputOffset + c.convDim + (c.inputOffset > 0 ? 7 : 0)
        let x = (MLXRandom.normal([c.batch, c.seqLen, inStride], key: MLXRandom.key(c.seed)) * 0.15).asType(c.dtype)
        let priorState: MLXArray? = c.withPriorState
            ? (MLXRandom.normal([c.batch, c.kernelSize - 1, c.convDim], key: MLXRandom.key(c.seed &+ 1)) * 0.15).asType(c.dtype)
            : nil
        let weight = (MLXRandom.normal([c.convDim, c.kernelSize, 1], key: MLXRandom.key(c.seed &+ 2)) * 0.15).asType(c.dtype)
        let bias: MLXArray? = c.withBias
            ? (MLXRandom.normal([c.convDim], key: MLXRandom.key(c.seed &+ 3)) * 0.02).asType(c.dtype)
            : nil
        let req = NemotronPrefillConvSiluRequest(
            x: x, convState: priorState, convWeight: weight, convBias: bias, inputOffset: c.inputOffset
        )
        let before = NemotronFusedSSMPrefillKernel.telemetrySnapshot()
        let fused = NemotronFusedSSMPrefillKernel.convSiluPrefill(req, useMetal: true)
        let after = NemotronFusedSSMPrefillKernel.telemetrySnapshot()
        let ref = NemotronFusedSSMPrefillKernel.referenceConvSiluPrefill(req)
        eval(fused.convOut, fused.newConvState, ref.convOut, ref.newConvState)

        #expect(fused.convOut.shape == [c.batch, c.seqLen, c.convDim])
        #expect(fused.newConvState.shape == [c.batch, c.kernelSize - 1, c.convDim])
        #expect(fused.convOut.dtype == c.dtype && fused.newConvState.dtype == c.dtype)
        let outDiff = MLX.abs(fused.convOut.asType(.float32) - ref.convOut.asType(.float32)).max().item(Float.self)
        let stateDiff = MLX.abs(fused.newConvState.asType(.float32) - ref.newConvState.asType(.float32)).max().item(Float.self)
        #expect(outDiff <= c.tol, "convOut maxAbs \(outDiff) > \(c.tol) for B=\(c.batch) T=\(c.seqLen) K=\(c.kernelSize) dtype=\(c.dtype)")
        #expect(stateDiff <= c.tol, "newConvState maxAbs \(stateDiff) > \(c.tol) for B=\(c.batch) T=\(c.seqLen) K=\(c.kernelSize) dtype=\(c.dtype)")
        if Device.defaultDevice() == .gpu {
            #expect(after.convSiluHits - before.convSiluHits == 1)
            #expect(after.convSiluFallbacks == before.convSiluFallbacks)
        }
    }

    private func verifyDTDecayCase(_ c: PrefillDTDecayCase) {
        let inStride = c.dtOffset + c.numHeads + (c.dtOffset > 0 ? 5 : 0)
        let dt = (MLXRandom.normal([c.batch, c.seqLen, inStride], key: MLXRandom.key(c.seed)) * 0.5).asType(c.dtype)
        let dtBias = MLXRandom.uniform(low: -0.5, high: 0.5, [c.numHeads], key: MLXRandom.key(c.seed &+ 1)).asType(.float32)
        let aLog = MLXRandom.uniform(low: -1.5, high: 1.5, [c.numHeads], key: MLXRandom.key(c.seed &+ 2)).asType(.float32)
        let req = NemotronPrefillDTDecayRequest(
            dt: dt, dtBias: dtBias, aLog: aLog, timeStepLimit: c.limit, dtOffset: c.dtOffset
        )
        let before = NemotronFusedSSMPrefillKernel.telemetrySnapshot()
        let fused = NemotronFusedSSMPrefillKernel.dtDecayPrefill(req, useMetal: true)
        let after = NemotronFusedSSMPrefillKernel.telemetrySnapshot()
        let ref = NemotronFusedSSMPrefillKernel.referenceDTDecayPrefill(req)
        eval(fused.dt, fused.dA, ref.dt, ref.dA)

        #expect(fused.dt.shape == [c.batch, c.seqLen, c.numHeads] && fused.dA.shape == [c.batch, c.seqLen, c.numHeads])
        #expect(fused.dt.dtype == .float32 && fused.dA.dtype == .float32)
        let dtDiff = MLX.abs(fused.dt - ref.dt).max().item(Float.self)
        let daDiff = MLX.abs(fused.dA - ref.dA).max().item(Float.self)
        #expect(dtDiff <= c.tol, "dt maxAbs \(dtDiff) > \(c.tol) for B=\(c.batch) T=\(c.seqLen) H=\(c.numHeads) dtype=\(c.dtype)")
        #expect(daDiff <= c.tol, "dA maxAbs \(daDiff) > \(c.tol) for B=\(c.batch) T=\(c.seqLen) H=\(c.numHeads) dtype=\(c.dtype)")
        if Device.defaultDevice() == .gpu {
            #expect(after.dtDecayHits - before.dtDecayHits == 1)
            #expect(after.dtDecayFallbacks == before.dtDecayFallbacks)
        }
    }
}

extension NemotronFusedSSMPrefillTests {
    private func verifyDJ12SmallBuffersAndExtremes() {
        let convDim = 3
        let kernelSize = 2
        let xExt = MLXArray([Float(1e4), -1e4, 0.0]).reshaped(1, 1, convDim).asType(.float16)
        let stateExt = MLXArray([Float(-1e4), 1e4, 0.0]).reshaped(1, 1, convDim).asType(.float16)
        let weightExt = MLXArray([Float](repeating: 4.0, count: convDim * kernelSize)).reshaped(convDim, kernelSize, 1).asType(.float16)
        let biasExt = MLXArray([Float(1e4), -1e4, 0.0]).asType(.float16)
        #expect(xExt.size < 8 && stateExt.size < 8 && weightExt.size < 8 && biasExt.size < 8)
        let convReq = NemotronPrefillConvSiluRequest(x: xExt, convState: stateExt, convWeight: weightExt, convBias: biasExt)
        let convOut = NemotronFusedSSMPrefillKernel.convSiluPrefill(convReq, useMetal: true)

        let dtExt = MLXArray([Float(1e4), -1e4, 0.0, 100.0]).reshaped(1, 2, 2).asType(.float16)
        let dtBiasExt = MLXArray([Float(1e4), -1e4])
        let aLogExt = MLXArray([Float(100.0), -100.0])
        #expect(dtExt.size < 8 && dtBiasExt.size < 8 && aLogExt.size < 8)
        let dtReq = NemotronPrefillDTDecayRequest(dt: dtExt, dtBias: dtBiasExt, aLog: aLogExt)
        let dtOut = NemotronFusedSSMPrefillKernel.dtDecayPrefill(dtReq, useMetal: true)

        eval(convOut.convOut, convOut.newConvState, dtOut.dt, dtOut.dA)
        #expect(MLX.all(MLX.isFinite(convOut.convOut.asType(.float32))).item(Bool.self))
        #expect(MLX.all(MLX.isFinite(convOut.newConvState.asType(.float32))).item(Bool.self))
        #expect(MLX.all(MLX.isFinite(dtOut.dt)).item(Bool.self))
        #expect(MLX.all(MLX.isFinite(dtOut.dA)).item(Bool.self))
        #expect(MLX.all(dtOut.dA .>= Float(0.0)).item(Bool.self))
        #expect(MLX.all(dtOut.dA .<= Float(1.0)).item(Bool.self))
    }

    private func verifyNonContiguousAndCPUFallback() {
        let transposed = (MLXRandom.normal([5, 2, 17], key: MLXRandom.key(169601)) * 0.15).swappedAxes(0, 1)
        let state = MLXRandom.normal([2, 3, 17], key: MLXRandom.key(169602)) * 0.15
        let weight = MLXRandom.normal([17, 4, 1], key: MLXRandom.key(169603)) * 0.15
        let convReq = NemotronPrefillConvSiluRequest(x: transposed, convState: state, convWeight: weight)
        let fusedConv = NemotronFusedSSMPrefillKernel.convSiluPrefill(convReq, useMetal: true)
        let cpuBefore = NemotronFusedSSMPrefillKernel.telemetrySnapshot()
        let cpuConv = Device.withDefaultDevice(.cpu) { NemotronFusedSSMPrefillKernel.convSiluPrefill(convReq, useMetal: true) }
        let cpuAfter = NemotronFusedSSMPrefillKernel.telemetrySnapshot()
        eval(fusedConv.convOut, fusedConv.newConvState, cpuConv.convOut, cpuConv.newConvState)
        #expect(MLX.abs(fusedConv.convOut - cpuConv.convOut).max().item(Float.self) <= 1e-4)
        #expect(MLX.abs(fusedConv.newConvState - cpuConv.newConvState).max().item(Float.self) <= 1e-5)
        #expect(cpuAfter.convSiluFallbacks - cpuBefore.convSiluFallbacks == 1)

        let dtReq = NemotronPrefillDTDecayRequest(
            dt: MLXRandom.normal([2, 5, 4], key: MLXRandom.key(169604)),
            dtBias: MLXRandom.normal([4], key: MLXRandom.key(169605)),
            aLog: MLXRandom.uniform(low: -1.0, high: 1.0, [4], key: MLXRandom.key(169606))
        )
        let dtBefore = NemotronFusedSSMPrefillKernel.telemetrySnapshot()
        let dtFallback = NemotronFusedSSMPrefillKernel.dtDecayPrefill(dtReq, useMetal: false)
        let dtCPU = Device.withDefaultDevice(.cpu) { NemotronFusedSSMPrefillKernel.dtDecayPrefill(dtReq, useMetal: true) }
        let dtAfter = NemotronFusedSSMPrefillKernel.telemetrySnapshot()
        eval(dtFallback.dt, dtFallback.dA, dtCPU.dt, dtCPU.dA)
        #expect(MLX.abs(dtFallback.dt - dtCPU.dt).max().item(Float.self) <= 1e-6)
        #expect(MLX.abs(dtFallback.dA - dtCPU.dA).max().item(Float.self) <= 1e-6)
        #expect(dtAfter.dtDecayFallbacks - dtBefore.dtDecayFallbacks == 2)
    }

    private func verifyAdmissionGuardsAndEmptyFallbacks() {
        let badK1 = NemotronPrefillConvSiluRequest(x: MLXArray.zeros([1, 4, 8]), convWeight: MLXArray.zeros([8, 1, 1]))
        let badK9 = NemotronPrefillConvSiluRequest(x: MLXArray.zeros([1, 4, 8]), convWeight: MLXArray.zeros([8, 9, 1]))
        let badOffset = NemotronPrefillConvSiluRequest(x: MLXArray.zeros([1, 4, 8]), convWeight: MLXArray.zeros([8, 4, 1]), inputOffset: 2)
        let badState = NemotronPrefillConvSiluRequest(x: MLXArray.zeros([1, 4, 8]), convState: MLXArray.zeros([1, 2, 8]), convWeight: MLXArray.zeros([8, 4, 1]))
        let badEmptyConv = NemotronPrefillConvSiluRequest(x: MLXArray.zeros([1, 0, 8]), convWeight: MLXArray.zeros([8, 4, 1]))
        let badF64 = Device.withDefaultDevice(.cpu) {
            NemotronPrefillConvSiluRequest(
                x: MLXArray.zeros([1, 4, 8], dtype: .float64),
                convWeight: MLXArray.zeros([8, 4, 1], dtype: .float64)
            )
        }
        let badDT = NemotronPrefillDTDecayRequest(dt: MLXArray.zeros([1, 4, 4]), dtBias: MLXArray.zeros([4]), aLog: MLXArray.zeros([4]), dtOffset: 2)
        let badEmptyDT = NemotronPrefillDTDecayRequest(dt: MLXArray.zeros([1, 0, 4]), dtBias: MLXArray.zeros([4]), aLog: MLXArray.zeros([4]))
        let badF64DT = Device.withDefaultDevice(.cpu) {
            NemotronPrefillDTDecayRequest(
                dt: MLXArray.zeros([1, 4, 4], dtype: .float64),
                dtBias: MLXArray.zeros([4], dtype: .float64),
                aLog: MLXArray.zeros([4], dtype: .float64)
            )
        }
        #expect(!NemotronFusedSSMPrefillKernel.supportsConvSilu(badK1))
        #expect(!NemotronFusedSSMPrefillKernel.supportsConvSilu(badK9))
        #expect(!NemotronFusedSSMPrefillKernel.supportsConvSilu(badOffset))
        #expect(!NemotronFusedSSMPrefillKernel.supportsConvSilu(badState))
        #expect(!NemotronFusedSSMPrefillKernel.supportsConvSilu(badEmptyConv))
        #expect(!NemotronFusedSSMPrefillKernel.supportsConvSilu(badF64))
        #expect(!NemotronFusedSSMPrefillKernel.supportsDTDecay(badDT))
        #expect(!NemotronFusedSSMPrefillKernel.supportsDTDecay(badEmptyDT))
        #expect(!NemotronFusedSSMPrefillKernel.supportsDTDecay(badF64DT))

        let k1Out = NemotronFusedSSMPrefillKernel.convSiluPrefill(badK1, useMetal: true)
        let emptyConvOut = NemotronFusedSSMPrefillKernel.convSiluPrefill(badEmptyConv, useMetal: true)
        let emptyDTOut = NemotronFusedSSMPrefillKernel.dtDecayPrefill(badEmptyDT, useMetal: true)
        eval(k1Out.convOut, k1Out.newConvState, emptyConvOut.convOut, emptyDTOut.dt, emptyDTOut.dA)
        #expect(k1Out.convOut.shape == [1, 4, 8] && k1Out.newConvState.shape == [1, 0, 8])
        #expect(emptyConvOut.convOut.shape == [1, 0, 8] && emptyConvOut.newConvState.shape == [1, 3, 8])
        #expect(emptyDTOut.dt.shape == [1, 0, 4] && emptyDTOut.dA.shape == [1, 0, 4])

        let sanitizedNaN = NemotronFusedSSMPrefillKernel.sanitizedDTLimits(NemotronDTLimits(min: Float.nan, max: Float.nan))
        let sanitizedNeg = NemotronFusedSSMPrefillKernel.sanitizedDTLimits(NemotronDTLimits(min: 5.0, max: -Float.infinity))
        #expect(sanitizedNaN.min == 0.0 && sanitizedNaN.max == Float.greatestFiniteMagnitude)
        #expect(sanitizedNeg.min == 5.0 && sanitizedNeg.max == 5.0)
    }
}

extension NemotronFusedSSMPrefillTests {
    @Test("The first BF16 convolution step preserves MLX sigmoid rounding on both signs")
    func bf16SigmoidRounding() {
        guard Device.defaultDevice() == .gpu else { return }
        let x = MLXArray([Float(-4), 0.5], [1, 1, 2]).asType(.bfloat16)
        let request = NemotronPrefillConvSiluRequest(x: x, convWeight: .ones([2, 4, 1], dtype: .bfloat16))
        let reference = NemotronFusedSSMPrefillKernel.referenceConvSiluPrefill(request).convOut
        let (actual, telemetry) = NemotronFusedSSMPrefillKernel.withTelemetryScope {
            NemotronFusedSSMPrefillKernel.convSiluPrefill(request).convOut
        }
        let widened = x * sigmoid(x.asType(.float32)).asType(.bfloat16)
        eval(actual, reference, widened)
        #expect(telemetry.convSiluHits == 1 && telemetry.totalFallbacks == 0)
        #expect(actual.dtype == .bfloat16 && actual.shape == reference.shape)
        #expect((reference .!= widened).all().item(Bool.self))
        #expect((actual .== reference).all().item(Bool.self))
    }
}
