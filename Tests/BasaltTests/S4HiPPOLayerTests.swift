import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("S4 and HiPPO matrix construction, discretization, and parallel-vs-recurrent parity (#816)", .serialized)
struct S4HiPPOLayerTests {
    @Test("HiPPO LegS matrix is lower triangular with exact diagonal and strictly lower entries")
    func hippoLegSStructure() {
        let stateDim = 6
        let (a, b) = HiPPOMatrixBuilder.make(measure: .legS, stateDim: stateDim)
        #expect(a.count == stateDim * stateDim)
        #expect(b.count == stateDim)

        for n in 0 ..< stateDim {
            let expectedB = Float(Foundation.sqrt(Double(2 * n + 1)))
            #expect(abs(b[n] - expectedB) < 1e-5)
            for k in 0 ..< stateDim {
                let entry = a[n * stateDim + k]
                if n < k {
                    #expect(entry == 0)
                } else if n == k {
                    #expect(abs(entry - Float(-(n + 1))) < 1e-5)
                } else {
                    let expected = -Float(
                        Foundation.sqrt(Double(2 * n + 1)) * Foundation.sqrt(Double(2 * k + 1))
                    )
                    #expect(abs(entry - expected) < 1e-5)
                }
            }
        }

        let empty = HiPPOMatrixBuilder.make(measure: .legS, stateDim: 0)
        #expect(empty.a.isEmpty)
        #expect(empty.b.isEmpty)
    }

    @Test("HiPPO LegT matrix matches translated Legendre formula with negative diagonal")
    func hippoLegTStructure() {
        let stateDim = 5
        let (a, b) = HiPPOMatrixBuilder.make(measure: .legT, stateDim: stateDim)
        #expect(a.count == stateDim * stateDim)
        #expect(b.count == stateDim)

        for n in 0 ..< stateDim {
            let rn = Foundation.sqrt(Double(2 * n + 1))
            #expect(abs(b[n] - Float(rn)) < 1e-5)
            for k in 0 ..< stateDim {
                let rk = Foundation.sqrt(Double(2 * k + 1))
                let entry = a[n * stateDim + k]
                let expected: Float
                if n >= k {
                    expected = Float(-(rn * rk))
                } else {
                    let sign = (k - n).isMultiple(of: 2) ? -1.0 : 1.0
                    expected = Float(sign * rn * rk)
                }
                #expect(abs(entry - expected) < 1e-5)
            }
            #expect(a[n * stateDim + n] < 0)
        }
    }

    @Test("HiPPO LagT matrix is lower triangular with negative unit entries and unit B")
    func hippoLagTStructure() {
        let stateDim = 5
        let (a, b) = HiPPOMatrixBuilder.make(measure: .lagT, stateDim: stateDim)
        #expect(a.count == stateDim * stateDim)
        #expect(b == Array(repeating: Float(1), count: stateDim))

        for n in 0 ..< stateDim {
            for k in 0 ..< stateDim {
                let expected: Float = n >= k ? -1 : 0
                #expect(a[n * stateDim + k] == expected)
            }
        }
    }

    @Test("ZOH and bilinear discretization stay strictly stable and match MLX layer parameters",
          arguments: HiPPOMeasure.allCases)
    func discretizationStabilityAndParity(measure: HiPPOMeasure) throws {
        let config = S4Configuration(modelDim: 4, stateDim: 6, stepSize: 0.08, measure: measure)
        let layer = try S4HiPPOLayer(config)
        let (aDiag, bBase) = HiPPOMatrixBuilder.diagonal(measure: measure, stateDim: config.stateDim)

        let zohCPU = HiPPOS4Reference.discretizeDiagonal(
            aDiag: aDiag,
            b: bBase,
            stepSize: config.stepSize,
            method: .zoh
        )
        let bilinearCPU = HiPPOS4Reference.discretizeDiagonal(
            aDiag: aDiag,
            b: bBase,
            stepSize: config.stepSize,
            method: .bilinear
        )
        #expect(zohCPU.aBar.allSatisfy { $0.isFinite && $0 > 0 && $0 < 1 })
        #expect(bilinearCPU.aBar.allSatisfy { $0.isFinite && abs($0) < 1 })

        let (aBarMLX, bBarMLX) = layer.discretizedParameters()
        eval(aBarMLX, bBarMLX)
        let aBarFlat = aBarMLX.asArray(Float.self)
        let bBarFlat = bBarMLX.asArray(Float.self)
        #expect(aBarFlat.allSatisfy { $0.isFinite && abs($0) < 1 })

        for d in 0 ..< config.modelDim {
            let offset = d * config.stateDim
            let aSlice = Array(aBarFlat[offset ..< (offset + config.stateDim)])
            let bSlice = Array(bBarFlat[offset ..< (offset + config.stateDim)])
            #expect(Self.maxAbsDiff(aSlice, zohCPU.aBar) < 1e-5)
            #expect(Self.maxAbsDiff(bSlice, zohCPU.bBar) < 1e-5)
        }

        let tinyDt: Float = 1e-8
        let tinyZOH = HiPPOS4Reference.discretizeDiagonal(
            aDiag: aDiag,
            b: bBase,
            stepSize: tinyDt,
            method: .zoh
        )
        for index in 0 ..< config.stateDim {
            #expect(tinyZOH.aBar[index] > 0 && tinyZOH.aBar[index] <= 1)
            #expect(abs(tinyZOH.bBar[index] - tinyDt * bBase[index]) < 1e-11)
        }
    }

    @Test("Parallel FFT convolution forward matches token-by-token O(1) step recurrence",
          arguments: HiPPOMeasure.allCases)
    func parallelMatchesRecurrentStep(measure: HiPPOMeasure) throws {
        let config = S4Configuration(modelDim: 6, stateDim: 8, stepSize: 0.05, measure: measure)
        let layer = try S4HiPPOLayer(config)
        let batch = 2
        let seqLen = 19
        let input = Self.makeInput(batch: batch, seqLen: seqLen, modelDim: config.modelDim)

        let parallelOut = layer(input)
        var state: MLXArray? = nil
        var stepOutputs: [MLXArray] = []
        stepOutputs.reserveCapacity(seqLen)
        for t in 0 ..< seqLen {
            let result = layer.step(input[0..., t, 0...], state: state)
            state = result.state
            stepOutputs.append(result.output)
        }
        let recurrentOut = MLX.stacked(stepOutputs, axis: 1)
        eval(parallelOut, recurrentOut)

        let diff = Self.maxAbsDiff(
            parallelOut.asArray(Float.self),
            recurrentOut.asArray(Float.self)
        )
        #expect(diff < 1e-4)

        let emptyOut = layer(MLXArray.zeros([batch, 0, config.modelDim], dtype: .float32))
        let emptyKernel = layer.causalKernel(length: 0)
        #expect(emptyOut.shape == [batch, 0, config.modelDim])
        #expect(emptyKernel.shape == [config.modelDim, 0])
    }
}

extension S4HiPPOLayerTests {
    @Test("MLX parallel convolution, step recurrence, and kernel match CPU Double reference")
    func mlxMatchesCPUReferenceRecurrence() throws {
        let config = S4Configuration(modelDim: 4, stateDim: 6, stepSize: 0.07, measure: .legS)
        let layer = try S4HiPPOLayer(config)
        let batch = 2
        let seqLen = 15
        let input = Self.makeInput(batch: batch, seqLen: seqLen, modelDim: config.modelDim)

        let parallelOut = layer(input)
        let kernelMLX = layer.causalKernel(length: seqLen)
        let (aBarMLX, bBarMLX) = layer.discretizedParameters()

        var state: MLXArray? = nil
        var stepOutputs: [MLXArray] = []
        for t in 0 ..< seqLen {
            let result = layer.step(input[0..., t ..< (t + 1), 0...], state: state)
            state = result.state
            stepOutputs.append(result.output.squeezed(axis: 1))
        }
        let finalStateMLX = try #require(state)
        let recurrentOut = MLX.stacked(stepOutputs, axis: 1)
        eval(parallelOut, recurrentOut, finalStateMLX, kernelMLX, aBarMLX, bBarMLX, layer.cParam, layer.dSkip)

        let comparison = Self.compareAgainstCPU(
            run: Self.RunSnapshot(
                input: input.asArray(Float.self),
                parallel: parallelOut.asArray(Float.self),
                recurrent: recurrentOut.asArray(Float.self),
                finalState: finalStateMLX.asArray(Float.self),
                batch: batch,
                seqLen: seqLen,
                modelDim: config.modelDim,
                stateDim: config.stateDim
            ),
            layer: Self.LayerSnapshot(
                aBar: aBarMLX.asArray(Float.self),
                bBar: bBarMLX.asArray(Float.self),
                c: layer.cParam.asArray(Float.self),
                dSkip: layer.dSkip.asArray(Float.self),
                kernel: kernelMLX.asArray(Float.self)
            )
        )
        #expect(comparison.maxKernelDiff < 1e-5)
        #expect(comparison.maxParallelDiff < 1e-4)
        #expect(comparison.maxRecurrentDiff < 1e-4)
        #expect(comparison.maxStateDiff < 1e-4)
    }

    @Test("Unbatched 2D forward and 1D step match batched path and parameters do not alias")
    func unbatchedShapesAndParameterIndependence() throws {
        let config = S4Configuration(modelDim: 4, stateDim: 5, stepSize: 0.06, measure: .legT)
        let layer = try S4HiPPOLayer(config)
        let seqLen = 9
        let x2d = Self.makeInput(batch: 1, seqLen: seqLen, modelDim: config.modelDim).squeezed(axis: 0)
        let parallel2d = layer(x2d)

        var state1d: MLXArray? = nil
        var outputs1d: [MLXArray] = []
        for t in 0 ..< seqLen {
            let res = layer.step(x2d[t, 0...], state: state1d)
            state1d = res.state
            outputs1d.append(res.output)
        }
        let recurrent2d = MLX.stacked(outputs1d, axis: 0)
        eval(parallel2d, recurrent2d)
        #expect(parallel2d.shape == [seqLen, config.modelDim])
        #expect(Self.maxAbsDiff(parallel2d.asArray(Float.self), recurrent2d.asArray(Float.self)) < 1e-4)

        eval(layer.logNegA, layer.bParam, layer.cParam, layer.dSkip)
        let originalC = layer.cParam.asArray(Float.self)
        let originalA = layer.logNegA.asArray(Float.self)
        let updatedB = MLXArray.zeros([config.modelDim, config.stateDim], dtype: .float32)
        layer.update(parameters: ModuleParameters.unflattened(["b_param": updatedB]))
        eval(layer.logNegA, layer.bParam, layer.cParam)
        #expect(layer.bParam.asArray(Float.self).allSatisfy { $0 == 0 })
        #expect(layer.cParam.asArray(Float.self) == originalC)
        #expect(layer.logNegA.asArray(Float.self) == originalA)
    }

    @Test("Invalid S4 configurations are refused at validation and layer initialization",
          arguments: [
              S4Configuration(modelDim: 0, stateDim: 4, stepSize: 0.05),
              S4Configuration(modelDim: -2, stateDim: 4, stepSize: 0.05),
              S4Configuration(modelDim: 4, stateDim: 0, stepSize: 0.05),
              S4Configuration(modelDim: 4, stateDim: -3, stepSize: 0.05),
              S4Configuration(modelDim: 4, stateDim: 4, stepSize: 0),
              S4Configuration(modelDim: 4, stateDim: 4, stepSize: -0.1),
              S4Configuration(modelDim: 4, stateDim: 4, stepSize: .nan),
              S4Configuration(modelDim: 4, stateDim: 4, stepSize: .infinity),
          ])
    func invalidConfigurationsAreRefused(config: S4Configuration) {
        #expect(throws: BasaltError.self) {
            _ = try config.validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try S4HiPPOLayer(config)
        }
    }
}

extension S4HiPPOLayerTests {
    struct RunSnapshot {
        let input: [Float]
        let parallel: [Float]
        let recurrent: [Float]
        let finalState: [Float]
        let batch: Int
        let seqLen: Int
        let modelDim: Int
        let stateDim: Int
    }

    struct LayerSnapshot {
        let aBar: [Float]
        let bBar: [Float]
        let c: [Float]
        let dSkip: [Float]
        let kernel: [Float]
    }

    struct CPUComparisonResult {
        let maxKernelDiff: Float
        let maxParallelDiff: Float
        let maxRecurrentDiff: Float
        let maxStateDiff: Float
    }

    static func makeInput(batch: Int, seqLen: Int, modelDim: Int) -> MLXArray {
        let count = batch * seqLen * modelDim
        var values: [Float] = []
        values.reserveCapacity(count)
        for index in 0 ..< count {
            let phase = Double(index + 1) * 0.29
            values.append(Float(Foundation.sin(phase) * 0.75 + Foundation.cos(phase * 0.5) * 0.25))
        }
        return MLXArray(values, [batch, seqLen, modelDim])
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        guard lhs.count == rhs.count else { return .infinity }
        var best: Float = 0
        for index in 0 ..< lhs.count {
            let diff = abs(lhs[index] - rhs[index])
            if diff > best {
                best = diff
            }
        }
        return best
    }

    static func compareAgainstCPU(
        run: RunSnapshot,
        layer: LayerSnapshot
    ) -> CPUComparisonResult {
        var maxKernelDiff: Float = 0
        var maxParallelDiff: Float = 0
        var maxRecurrentDiff: Float = 0
        var maxStateDiff: Float = 0

        for d in 0 ..< run.modelDim {
            let pStart = d * run.stateDim
            let pEnd = pStart + run.stateDim
            let aBar = Array(layer.aBar[pStart ..< pEnd])
            let bBar = Array(layer.bBar[pStart ..< pEnd])
            let c = Array(layer.c[pStart ..< pEnd])
            let cpuKernel = HiPPOS4Reference.causalKernel(aBar: aBar, bBar: bBar, c: c, length: run.seqLen)
            let kStart = d * run.seqLen
            let mlxKernel = Array(layer.kernel[kStart ..< (kStart + run.seqLen)])
            maxKernelDiff = max(maxKernelDiff, maxAbsDiff(mlxKernel, cpuKernel))

            for b in 0 ..< run.batch {
                let channelInput = (0 ..< run.seqLen).map { t in
                    run.input[(b * run.seqLen + t) * run.modelDim + d]
                }
                let cpu = HiPPOS4Reference.scalarRecurrence(
                    input: channelInput,
                    aBar: aBar,
                    bBar: bBar,
                    c: c,
                    dSkip: layer.dSkip[d]
                )
                let mlxPar = (0 ..< run.seqLen).map { t in
                    run.parallel[(b * run.seqLen + t) * run.modelDim + d]
                }
                let mlxRec = (0 ..< run.seqLen).map { t in
                    run.recurrent[(b * run.seqLen + t) * run.modelDim + d]
                }
                let sStart = (b * run.modelDim + d) * run.stateDim
                let mlxState = Array(run.finalState[sStart ..< (sStart + run.stateDim)])
                maxParallelDiff = max(maxParallelDiff, maxAbsDiff(mlxPar, cpu.output))
                maxRecurrentDiff = max(maxRecurrentDiff, maxAbsDiff(mlxRec, cpu.output))
                maxStateDiff = max(maxStateDiff, maxAbsDiff(mlxState, cpu.finalState))
            }
        }
        return CPUComparisonResult(
            maxKernelDiff: maxKernelDiff,
            maxParallelDiff: maxParallelDiff,
            maxRecurrentDiff: maxRecurrentDiff,
            maxStateDiff: maxStateDiff
        )
    }
}
