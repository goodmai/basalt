import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LSTM and GRU MLX layers parity against CPU reference and incremental step mode (#816)", .serialized)
struct GatedRecurrentLayerTests {
    private static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        guard lhs.count == rhs.count, !lhs.isEmpty else { return .infinity }
        return zip(lhs, rhs).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
    }

    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        eval(lhs, rhs)
        return maxAbsDiff(lhs.asType(.float32).asArray(Float.self), rhs.asType(.float32).asArray(Float.self))
    }

    @Test("LSTMCell matches the Float32 CPU reference stepper with and without bias from zero and carried state", arguments: [true, false])
    func lstmCellMatchesCPUReference(useBias: Bool) throws {
        let (batch, inputSize, hiddenSize) = (3, 5, 7)
        let config = try GatedRecurrentConfiguration(inputSize: inputSize, hiddenSize: hiddenSize, bias: useBias).validated()
        let (cell, x0, x1, hInit, cInit) = try withRandomState(MLXRandom.RandomState(seed: useBias ? 8161 : 8162)) {
            let layer = try LSTMCell(configuration: config)
            layer.train(false)
            let t0 = MLXRandom.normal([batch, inputSize])
            let t1 = MLXRandom.normal([batch, inputSize])
            let h0 = MLXRandom.normal([batch, hiddenSize])
            let c0 = MLXRandom.normal([batch, hiddenSize])
            eval(layer, t0, t1, h0, c0)
            return (layer, t0, t1, h0, c0)
        }
        let weights = GatedRecurrentWeights(
            inputWeight: cell.inputProjection.weight.asType(.float32).asArray(Float.self),
            hiddenWeight: cell.hiddenProjection.weight.asType(.float32).asArray(Float.self),
            inputBias: cell.inputProjection.bias?.asType(.float32).asArray(Float.self),
            hiddenBias: cell.hiddenProjection.bias?.asType(.float32).asArray(Float.self)
        )
        let firstMLX = cell(x0, state: nil)
        eval(firstMLX.hidden, firstMLX.cell)
        let firstRef = GatedRecurrentReference.lstmStep(
            input: x0.asArray(Float.self),
            state: nil,
            weights: weights,
            inputSize: inputSize,
            hiddenSize: hiddenSize
        )
        #expect(firstMLX.hidden.shape == [batch, hiddenSize])
        #expect(firstMLX.cell.shape == [batch, hiddenSize])
        #expect(Self.maxAbsDiff(firstMLX.hidden.asArray(Float.self), firstRef.hidden) < 1e-4)
        #expect(Self.maxAbsDiff(firstMLX.cell.asArray(Float.self), firstRef.cell) < 1e-4)

        let secondMLX = cell(x1, state: LSTMState(hidden: hInit, cell: cInit))
        eval(secondMLX.hidden, secondMLX.cell)
        let secondRef = GatedRecurrentReference.lstmStep(
            input: x1.asArray(Float.self),
            state: LSTMReferenceState(hidden: hInit.asArray(Float.self), cell: cInit.asArray(Float.self)),
            weights: weights,
            inputSize: inputSize,
            hiddenSize: hiddenSize
        )
        #expect(Self.maxAbsDiff(secondMLX.hidden.asArray(Float.self), secondRef.hidden) < 1e-4)
        #expect(Self.maxAbsDiff(secondMLX.cell.asArray(Float.self), secondRef.cell) < 1e-4)
    }

    @Test("GRUCell matches the Float32 CPU reference stepper with and without bias from zero and carried state", arguments: [true, false])
    func gruCellMatchesCPUReference(useBias: Bool) throws {
        let (batch, inputSize, hiddenSize) = (3, 6, 8)
        let config = try GatedRecurrentConfiguration(inputSize: inputSize, hiddenSize: hiddenSize, bias: useBias).validated()
        let (cell, x0, x1, hInit) = try withRandomState(MLXRandom.RandomState(seed: useBias ? 8163 : 8164)) {
            let layer = try GRUCell(configuration: config)
            layer.train(false)
            let t0 = MLXRandom.normal([batch, inputSize])
            let t1 = MLXRandom.normal([batch, inputSize])
            let h0 = MLXRandom.normal([batch, hiddenSize])
            eval(layer, t0, t1, h0)
            return (layer, t0, t1, h0)
        }
        let weights = GatedRecurrentWeights(
            inputWeight: cell.inputProjection.weight.asType(.float32).asArray(Float.self),
            hiddenWeight: cell.hiddenProjection.weight.asType(.float32).asArray(Float.self),
            inputBias: cell.inputProjection.bias?.asType(.float32).asArray(Float.self),
            hiddenBias: cell.hiddenProjection.bias?.asType(.float32).asArray(Float.self)
        )
        let firstMLX = cell(x0, hidden: nil)
        eval(firstMLX)
        let firstRef = GatedRecurrentReference.gruStep(
            input: x0.asArray(Float.self),
            hidden: nil,
            weights: weights,
            inputSize: inputSize,
            hiddenSize: hiddenSize
        )
        #expect(firstMLX.shape == [batch, hiddenSize])
        #expect(Self.maxAbsDiff(firstMLX.asArray(Float.self), firstRef) < 1e-4)

        let secondMLX = cell(x1, hidden: hInit)
        eval(secondMLX)
        let secondRef = GatedRecurrentReference.gruStep(
            input: x1.asArray(Float.self),
            hidden: hInit.asArray(Float.self),
            weights: weights,
            inputSize: inputSize,
            hiddenSize: hiddenSize
        )
        #expect(Self.maxAbsDiff(secondMLX.asArray(Float.self), secondRef) < 1e-4)
    }

    @Test("LSTM full sequence forward matches token-by-token step mode and CPU reference with and without bias", arguments: [true, false])
    func lstmSequenceMatchesIncrementalStepAndReference(useBias: Bool) throws {
        let (batch, seqLen, inputSize, hiddenSize) = (2, 5, 4, 6)
        let config = try GatedRecurrentConfiguration(inputSize: inputSize, hiddenSize: hiddenSize, bias: useBias).validated()
        let (layer, sequence, initHidden, initCell) = try withRandomState(MLXRandom.RandomState(seed: useBias ? 8165 : 8166)) {
            let lstm = try GatedLSTM(configuration: config)
            lstm.train(false)
            let x = MLXRandom.normal([batch, seqLen, inputSize])
            let h0 = MLXRandom.normal([batch, hiddenSize])
            let c0 = MLXRandom.normal([batch, hiddenSize])
            eval(lstm, x, h0, c0)
            return (lstm, x, h0, c0)
        }
        let initialState = LSTMState(hidden: initHidden, cell: initCell)
        let (seqOut, finalState) = layer(sequence, state: initialState)
        let (rawHidden, rawCell) = layer(sequence, hidden: initHidden, cell: initCell)
        #expect(seqOut.shape == [batch, seqLen, hiddenSize])
        #expect(rawCell.shape == [batch, seqLen, hiddenSize])
        #expect(Self.maxAbsDiff(seqOut, rawHidden) < 1e-6)

        var carried: LSTMState? = initialState
        var steppedOutputs: [MLXArray] = []
        var refState = LSTMReferenceState(hidden: initHidden.asArray(Float.self), cell: initCell.asArray(Float.self))
        let weights = GatedRecurrentWeights(
            inputWeight: layer.wx.asType(.float32).asArray(Float.self),
            hiddenWeight: layer.wh.asType(.float32).asArray(Float.self),
            inputBias: layer.bias?.asType(.float32).asArray(Float.self),
            hiddenBias: nil
        )
        for t in 0 ..< seqLen {
            let stepInput = sequence[0..., t, 0...]
            let next = layer.step(stepInput, state: carried)
            eval(next.hidden, next.cell)
            carried = next
            steppedOutputs.append(next.hidden)
            refState = GatedRecurrentReference.lstmStep(
                input: stepInput.asArray(Float.self),
                state: refState,
                weights: weights,
                inputSize: inputSize,
                hiddenSize: hiddenSize
            )
            #expect(Self.maxAbsDiff(next.hidden.asArray(Float.self), refState.hidden) < 1e-4)
            #expect(Self.maxAbsDiff(next.cell.asArray(Float.self), refState.cell) < 1e-4)
        }
        let stackedSteps = MLX.stacked(steppedOutputs, axis: 1)
        let lastStep = try #require(carried)
        #expect(Self.maxAbsDiff(seqOut, stackedSteps) < 1e-4)
        #expect(Self.maxAbsDiff(finalState.hidden, lastStep.hidden) < 1e-4)
        #expect(Self.maxAbsDiff(finalState.cell, lastStep.cell) < 1e-4)
    }
}

extension GatedRecurrentLayerTests {
    @Test("GRU full sequence forward matches token-by-token step mode with and without bias", arguments: [true, false])
    func gruSequenceMatchesIncrementalStep(useBias: Bool) throws {
        let (batch, seqLen, inputSize, hiddenSize) = (2, 5, 4, 6)
        let config = try GatedRecurrentConfiguration(inputSize: inputSize, hiddenSize: hiddenSize, bias: useBias).validated()
        let (layer, sequence, initHidden) = try withRandomState(MLXRandom.RandomState(seed: useBias ? 8167 : 8168)) {
            let gru = try GatedGRU(configuration: config)
            gru.train(false)
            let x = MLXRandom.normal([batch, seqLen, inputSize])
            let h0 = MLXRandom.normal([batch, hiddenSize])
            eval(gru, x, h0)
            return (gru, x, h0)
        }
        let (seqOut, finalHidden) = layer(sequence, hidden: initHidden)
        let (zeroInitOut, zeroInitFinal) = layer(sequence, hidden: nil)
        #expect(seqOut.shape == [batch, seqLen, hiddenSize])
        #expect(finalHidden.shape == [batch, hiddenSize])

        var carried: MLXArray? = initHidden
        var stepped: [MLXArray] = []
        var zeroCarried: MLXArray? = nil
        var zeroStepped: [MLXArray] = []
        for t in 0 ..< seqLen {
            let xStep = sequence[0..., t, 0...]
            let hNext = layer.step(xStep, hidden: carried)
            let hZeroNext = layer.step(xStep, hidden: zeroCarried)
            carried = hNext
            zeroCarried = hZeroNext
            stepped.append(hNext)
            zeroStepped.append(hZeroNext)
        }
        #expect(Self.maxAbsDiff(seqOut, MLX.stacked(stepped, axis: 1)) < 1e-4)
        #expect(Self.maxAbsDiff(finalHidden, try #require(carried)) < 1e-4)
        #expect(Self.maxAbsDiff(zeroInitOut, MLX.stacked(zeroStepped, axis: 1)) < 1e-4)
        #expect(Self.maxAbsDiff(zeroInitFinal, try #require(zeroCarried)) < 1e-4)
    }

    @Test("Empty sequence lengths return zero-length outputs and preserve carried states for LSTM and GRU")
    func emptySequencePreservesState() throws {
        let lstm = try GatedLSTM(configuration: GatedRecurrentConfiguration(inputSize: 3, hiddenSize: 4))
        let gru = try GatedGRU(configuration: GatedRecurrentConfiguration(inputSize: 3, hiddenSize: 4))
        let empty = MLXArray.zeros([2, 0, 3], dtype: .float32)
        let (lstmOut, lstmState) = lstm(empty, state: nil)
        let (gruOut, gruHidden) = gru(empty, hidden: nil)
        #expect(lstmOut.shape == [2, 0, 4])
        #expect(lstmState.hidden.shape == [2, 4])
        #expect(lstmState.cell.shape == [2, 4])
        #expect(gruOut.shape == [2, 0, 4])
        #expect(gruHidden.shape == [2, 4])
    }

    @Test("Invalid GatedRecurrentConfiguration dimensions are refused by validated() and layer initializers")
    func invalidConfigurationRefused() throws {
        let valid = try GatedRecurrentConfiguration(inputSize: 8, hiddenSize: 16, bias: false).validated()
        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(GatedRecurrentConfiguration.self, from: encoded)
        #expect(decoded == valid)

        let badInputs = [
            GatedRecurrentConfiguration(inputSize: 0, hiddenSize: 4),
            GatedRecurrentConfiguration(inputSize: -2, hiddenSize: 4),
            GatedRecurrentConfiguration(inputSize: 4, hiddenSize: 0),
            GatedRecurrentConfiguration(inputSize: 4, hiddenSize: -3),
        ]
        for bad in badInputs {
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
            #expect(throws: BasaltError.self) { _ = try LSTMCell(configuration: bad) }
            #expect(throws: BasaltError.self) { _ = try GatedLSTM(configuration: bad) }
            #expect(throws: BasaltError.self) { _ = try GRUCell(configuration: bad) }
            #expect(throws: BasaltError.self) { _ = try GatedGRU(configuration: bad) }
        }

        let emptyWeights = GatedRecurrentWeights(inputWeight: [], hiddenWeight: [])
        #expect(GatedRecurrentReference.lstmStep(input: [], state: nil, weights: emptyWeights, inputSize: 2, hiddenSize: 2).hidden.isEmpty)
        #expect(GatedRecurrentReference.gruStep(input: [1], hidden: nil, weights: emptyWeights, inputSize: 2, hiddenSize: 2).isEmpty)
    }
}
