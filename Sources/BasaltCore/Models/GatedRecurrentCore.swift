import Foundation

public struct GatedRecurrentConfiguration: Sendable, Codable, Equatable {
    public let inputSize: Int
    public let hiddenSize: Int
    public let bias: Bool

    public init(inputSize: Int, hiddenSize: Int, bias: Bool = true) {
        self.inputSize = inputSize
        self.hiddenSize = hiddenSize
        self.bias = bias
    }

    public func validated() throws(BasaltError) -> GatedRecurrentConfiguration {
        guard inputSize > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: "gated_recurrent",
                reason: "inputSize must be positive, got \(inputSize)"
            )
        }
        guard hiddenSize > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: "gated_recurrent",
                reason: "hiddenSize must be positive, got \(hiddenSize)"
            )
        }
        return self
    }
}

public struct GatedRecurrentWeights: Sendable, Equatable {
    public let inputWeight: [Float]
    public let hiddenWeight: [Float]
    public let inputBias: [Float]?
    public let hiddenBias: [Float]?

    public init(
        inputWeight: [Float],
        hiddenWeight: [Float],
        inputBias: [Float]? = nil,
        hiddenBias: [Float]? = nil
    ) {
        self.inputWeight = inputWeight
        self.hiddenWeight = hiddenWeight
        self.inputBias = inputBias
        self.hiddenBias = hiddenBias
    }
}

public struct LSTMReferenceState: Sendable, Equatable {
    public let hidden: [Float]
    public let cell: [Float]

    public init(hidden: [Float], cell: [Float]) {
        self.hidden = hidden
        self.cell = cell
    }
}

public enum GatedRecurrentReference: Sendable {
    public static func lstmStep(
        input: [Float],
        state: LSTMReferenceState?,
        weights: GatedRecurrentWeights,
        inputSize: Int,
        hiddenSize: Int
    ) -> LSTMReferenceState {
        guard inputSize > 0, hiddenSize > 0, !input.isEmpty, input.count % inputSize == 0 else {
            return LSTMReferenceState(hidden: [], cell: [])
        }
        let batch = input.count / inputSize
        let gateCount = 4 * hiddenSize
        let prevHidden = state?.hidden ?? [Float](repeating: 0, count: batch * hiddenSize)
        let prevCell = state?.cell ?? [Float](repeating: 0, count: batch * hiddenSize)
        guard
            validWeights(weights, gateCount: gateCount, inputSize: inputSize, hiddenSize: hiddenSize),
            prevHidden.count == batch * hiddenSize,
            prevCell.count == batch * hiddenSize
        else {
            return LSTMReferenceState(hidden: [], cell: [])
        }
        var outHidden = [Float](repeating: 0, count: batch * hiddenSize)
        var outCell = [Float](repeating: 0, count: batch * hiddenSize)
        for batchIndex in 0 ..< batch {
            let xSlice = input[(batchIndex * inputSize) ..< ((batchIndex + 1) * inputSize)]
            let hSlice = prevHidden[(batchIndex * hiddenSize) ..< ((batchIndex + 1) * hiddenSize)]
            let xProj = linearProjection(vector: xSlice, weight: weights.inputWeight, bias: weights.inputBias, outputDim: gateCount)
            let hProj = linearProjection(vector: hSlice, weight: weights.hiddenWeight, bias: weights.hiddenBias, outputDim: gateCount)
            let base = batchIndex * hiddenSize
            for j in 0 ..< hiddenSize {
                let iGate = sigmoid(xProj[j] + hProj[j])
                let fGate = sigmoid(xProj[hiddenSize + j] + hProj[hiddenSize + j])
                let gGate = Foundation.tanh(xProj[2 * hiddenSize + j] + hProj[2 * hiddenSize + j])
                let oGate = sigmoid(xProj[3 * hiddenSize + j] + hProj[3 * hiddenSize + j])
                let nextC = fGate * Double(prevCell[base + j]) + iGate * gGate
                outCell[base + j] = Float(nextC)
                outHidden[base + j] = Float(oGate * Foundation.tanh(nextC))
            }
        }
        return LSTMReferenceState(hidden: outHidden, cell: outCell)
    }

    public static func gruStep(
        input: [Float],
        hidden: [Float]?,
        weights: GatedRecurrentWeights,
        inputSize: Int,
        hiddenSize: Int
    ) -> [Float] {
        guard inputSize > 0, hiddenSize > 0, !input.isEmpty, input.count % inputSize == 0 else {
            return []
        }
        let batch = input.count / inputSize
        let gateCount = 3 * hiddenSize
        let prevHidden = hidden ?? [Float](repeating: 0, count: batch * hiddenSize)
        guard
            validWeights(weights, gateCount: gateCount, inputSize: inputSize, hiddenSize: hiddenSize),
            prevHidden.count == batch * hiddenSize
        else {
            return []
        }
        var outHidden = [Float](repeating: 0, count: batch * hiddenSize)
        for batchIndex in 0 ..< batch {
            let xSlice = input[(batchIndex * inputSize) ..< ((batchIndex + 1) * inputSize)]
            let hSlice = prevHidden[(batchIndex * hiddenSize) ..< ((batchIndex + 1) * hiddenSize)]
            let xProj = linearProjection(vector: xSlice, weight: weights.inputWeight, bias: weights.inputBias, outputDim: gateCount)
            let hProj = linearProjection(vector: hSlice, weight: weights.hiddenWeight, bias: weights.hiddenBias, outputDim: gateCount)
            let base = batchIndex * hiddenSize
            for j in 0 ..< hiddenSize {
                let rGate = sigmoid(xProj[j] + hProj[j])
                let zGate = sigmoid(xProj[hiddenSize + j] + hProj[hiddenSize + j])
                let nGate = Foundation.tanh(xProj[2 * hiddenSize + j] + rGate * hProj[2 * hiddenSize + j])
                outHidden[base + j] = Float((1.0 - zGate) * nGate + zGate * Double(prevHidden[base + j]))
            }
        }
        return outHidden
    }

    private static func validWeights(
        _ weights: GatedRecurrentWeights,
        gateCount: Int,
        inputSize: Int,
        hiddenSize: Int
    ) -> Bool {
        guard weights.inputWeight.count == gateCount * inputSize else { return false }
        guard weights.hiddenWeight.count == gateCount * hiddenSize else { return false }
        if let inputBias = weights.inputBias, inputBias.count != gateCount { return false }
        if let hiddenBias = weights.hiddenBias, hiddenBias.count != gateCount { return false }
        return true
    }

    private static func linearProjection(
        vector: ArraySlice<Float>,
        weight: [Float],
        bias: [Float]?,
        outputDim: Int
    ) -> [Double] {
        let inputDim = vector.count
        let start = vector.startIndex
        var out = [Double](repeating: 0, count: outputDim)
        for row in 0 ..< outputDim {
            var acc = Double(bias?[row] ?? 0)
            let weightBase = row * inputDim
            for col in 0 ..< inputDim {
                acc += Double(vector[start + col]) * Double(weight[weightBase + col])
            }
            out[row] = acc
        }
        return out
    }

    private static func sigmoid(_ x: Double) -> Double {
        if x >= 0 {
            return 1.0 / (1.0 + Foundation.exp(-x))
        }
        let expX = Foundation.exp(x)
        return expX / (1.0 + expX)
    }
}
