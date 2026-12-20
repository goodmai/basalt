import BasaltCore
import Foundation
import MLX
import MLXNN

public struct LSTMState {
    public let hidden: MLXArray
    public let cell: MLXArray

    public init(hidden: MLXArray, cell: MLXArray) {
        self.hidden = hidden
        self.cell = cell
    }
}

public final class LSTMCell: Module {
    public let inputSize: Int
    public let hiddenSize: Int
    public let hasBias: Bool

    @ModuleInfo(key: "input_projection") public var inputProjection: Linear
    @ModuleInfo(key: "hidden_projection") public var hiddenProjection: Linear

    public init(inputSize: Int, hiddenSize: Int, bias: Bool = true) {
        self.inputSize = inputSize
        self.hiddenSize = hiddenSize
        self.hasBias = bias
        self._inputProjection.wrappedValue = Linear(inputSize, 4 * hiddenSize, bias: bias)
        self._hiddenProjection.wrappedValue = Linear(hiddenSize, 4 * hiddenSize, bias: bias)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, state: LSTMState? = nil) -> LSTMState {
        let stateShape = Array(x.shape.dropLast()) + [hiddenSize]
        let prevHidden = state?.hidden ?? MLXArray.zeros(stateShape, dtype: x.dtype)
        let prevCell = state?.cell ?? MLXArray.zeros(stateShape, dtype: x.dtype)
        let gates = inputProjection(x) + hiddenProjection(prevHidden)
        let chunks = MLX.split(gates, parts: 4, axis: -1)
        let iGate = MLX.sigmoid(chunks[0])
        let fGate = MLX.sigmoid(chunks[1])
        let gGate = MLX.tanh(chunks[2])
        let oGate = MLX.sigmoid(chunks[3])
        let nextCell = fGate * prevCell + iGate * gGate
        let nextHidden = oGate * MLX.tanh(nextCell)
        return LSTMState(hidden: nextHidden, cell: nextCell)
    }

    public convenience init(configuration: GatedRecurrentConfiguration) throws(BasaltError) {
        let valid = try configuration.validated()
        self.init(inputSize: valid.inputSize, hiddenSize: valid.hiddenSize, bias: valid.bias)
    }
}

public final class GatedLSTM: Module {
    public let inputSize: Int
    public let hiddenSize: Int

    @ParameterInfo(key: "Wx") public var wx: MLXArray
    @ParameterInfo(key: "Wh") public var wh: MLXArray
    @ParameterInfo(key: "bias") public var bias: MLXArray?

    public init(inputSize: Int, hiddenSize: Int, bias: Bool = true) {
        self.inputSize = inputSize
        self.hiddenSize = hiddenSize
        let scale = 1 / Float(max(hiddenSize, 1)).squareRoot()
        self._wx.wrappedValue = MLXRandom.uniform(low: -scale, high: scale, [4 * hiddenSize, inputSize])
        self._wh.wrappedValue = MLXRandom.uniform(low: -scale, high: scale, [4 * hiddenSize, hiddenSize])
        self._bias.wrappedValue = bias ? MLXRandom.uniform(low: -scale, high: scale, [4 * hiddenSize]) : nil
        super.init()
    }

    public func step(_ x: MLXArray, state: LSTMState? = nil) -> LSTMState {
        advanceStep(projected: projectInput(x), hidden: state?.hidden, cell: state?.cell)
    }

    public func callAsFunction(
        _ x: MLXArray,
        hidden: MLXArray? = nil,
        cell: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        let seqLen = x.dim(-2)
        guard seqLen > 0 else {
            let emptyShape = Array(x.shape.dropLast()) + [hiddenSize]
            return (MLXArray.zeros(emptyShape, dtype: x.dtype), MLXArray.zeros(emptyShape, dtype: x.dtype))
        }
        let projected = projectInput(x)
        var currentHidden = hidden
        var currentCell = cell
        var allHidden: [MLXArray] = []
        var allCell: [MLXArray] = []
        allHidden.reserveCapacity(seqLen)
        allCell.reserveCapacity(seqLen)
        for index in 0 ..< seqLen {
            let next = advanceStep(
                projected: projected[.ellipsis, index, 0...],
                hidden: currentHidden,
                cell: currentCell
            )
            currentHidden = next.hidden
            currentCell = next.cell
            allHidden.append(next.hidden)
            allCell.append(next.cell)
        }
        return (MLX.stacked(allHidden, axis: -2), MLX.stacked(allCell, axis: -2))
    }

    public func callAsFunction(
        _ x: MLXArray,
        state: LSTMState?
    ) -> (output: MLXArray, state: LSTMState) {
        let (allHidden, allCell) = callAsFunction(x, hidden: state?.hidden, cell: state?.cell)
        guard x.dim(-2) > 0 else {
            let stateShape = Array(x.shape.dropLast(2)) + [hiddenSize]
            let fallback = state ?? LSTMState(
                hidden: MLXArray.zeros(stateShape, dtype: x.dtype),
                cell: MLXArray.zeros(stateShape, dtype: x.dtype)
            )
            return (allHidden, fallback)
        }
        let finalState = LSTMState(
            hidden: allHidden[.ellipsis, -1, 0...],
            cell: allCell[.ellipsis, -1, 0...]
        )
        return (allHidden, finalState)
    }

    private func projectInput(_ x: MLXArray) -> MLXArray {
        if let bias {
            return MLX.addMM(bias, x, wx.T)
        }
        return MLX.matmul(x, wx.T)
    }

    private func advanceStep(projected: MLXArray, hidden: MLXArray?, cell: MLXArray?) -> LSTMState {
        let gates = hidden.map { MLX.addMM(projected, $0, wh.T) } ?? projected
        let chunks = MLX.split(gates, parts: 4, axis: -1)
        let iGate = MLX.sigmoid(chunks[0])
        let fGate = MLX.sigmoid(chunks[1])
        let gGate = MLX.tanh(chunks[2])
        let oGate = MLX.sigmoid(chunks[3])
        let nextCell = cell.map { fGate * $0 + iGate * gGate } ?? (iGate * gGate)
        let nextHidden = oGate * MLX.tanh(nextCell)
        return LSTMState(hidden: nextHidden, cell: nextCell)
    }

    public convenience init(configuration: GatedRecurrentConfiguration) throws(BasaltError) {
        let valid = try configuration.validated()
        self.init(inputSize: valid.inputSize, hiddenSize: valid.hiddenSize, bias: valid.bias)
    }
}

public final class GRUCell: Module {
    public let inputSize: Int
    public let hiddenSize: Int
    public let hasBias: Bool

    @ModuleInfo(key: "input_projection") public var inputProjection: Linear
    @ModuleInfo(key: "hidden_projection") public var hiddenProjection: Linear

    public init(inputSize: Int, hiddenSize: Int, bias: Bool = true) {
        self.inputSize = inputSize
        self.hiddenSize = hiddenSize
        self.hasBias = bias
        self._inputProjection.wrappedValue = Linear(inputSize, 3 * hiddenSize, bias: bias)
        self._hiddenProjection.wrappedValue = Linear(hiddenSize, 3 * hiddenSize, bias: bias)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, hidden: MLXArray? = nil) -> MLXArray {
        stepFromProjectedInput(inputProjection(x), hidden: hidden)
    }

    func stepFromProjectedInput(_ projectedInput: MLXArray, hidden: MLXArray?) -> MLXArray {
        let stateShape = Array(projectedInput.shape.dropLast()) + [hiddenSize]
        let prevHidden = hidden ?? MLXArray.zeros(stateShape, dtype: projectedInput.dtype)
        let xChunks = MLX.split(projectedInput, parts: 3, axis: -1)
        let hChunks = MLX.split(hiddenProjection(prevHidden), parts: 3, axis: -1)
        let reset = MLX.sigmoid(xChunks[0] + hChunks[0])
        let update = MLX.sigmoid(xChunks[1] + hChunks[1])
        let candidate = MLX.tanh(xChunks[2] + reset * hChunks[2])
        return (1 - update) * candidate + update * prevHidden
    }

    public convenience init(configuration: GatedRecurrentConfiguration) throws(BasaltError) {
        let valid = try configuration.validated()
        self.init(inputSize: valid.inputSize, hiddenSize: valid.hiddenSize, bias: valid.bias)
    }
}

public final class GatedGRU: Module {
    public let inputSize: Int
    public let hiddenSize: Int

    @ModuleInfo(key: "cell") public var cell: GRUCell

    public init(inputSize: Int, hiddenSize: Int, bias: Bool = true) {
        self.inputSize = inputSize
        self.hiddenSize = hiddenSize
        self._cell.wrappedValue = GRUCell(inputSize: inputSize, hiddenSize: hiddenSize, bias: bias)
        super.init()
    }

    public func step(_ x: MLXArray, hidden: MLXArray? = nil) -> MLXArray {
        cell(x, hidden: hidden)
    }

    public func callAsFunction(
        _ x: MLXArray,
        hidden: MLXArray? = nil
    ) -> (output: MLXArray, hidden: MLXArray) {
        let seqLen = x.dim(-2)
        guard seqLen > 0 else {
            let emptyShape = Array(x.shape.dropLast()) + [hiddenSize]
            let stateShape = Array(x.shape.dropLast(2)) + [hiddenSize]
            let fallback = hidden ?? MLXArray.zeros(stateShape, dtype: x.dtype)
            return (MLXArray.zeros(emptyShape, dtype: x.dtype), fallback)
        }
        let projected = cell.inputProjection(x)
        var currentHidden = hidden
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(seqLen)
        for index in 0 ..< seqLen {
            let nextHidden = cell.stepFromProjectedInput(
                projected[.ellipsis, index, 0...],
                hidden: currentHidden
            )
            currentHidden = nextHidden
            outputs.append(nextHidden)
        }
        return (MLX.stacked(outputs, axis: -2), outputs[seqLen - 1])
    }

    public convenience init(configuration: GatedRecurrentConfiguration) throws(BasaltError) {
        let valid = try configuration.validated()
        self.init(inputSize: valid.inputSize, hiddenSize: valid.hiddenSize, bias: valid.bias)
    }
}
