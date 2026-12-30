import BasaltCore
import MLX
import MLXNN

final class CaleDenseBranch: Module, UnaryLayer {
    let gate: MLXArray
    let up: MLXArray
    let down: MLXArray

    init(gate: MLXArray, up: MLXArray, down: MLXArray) {
        self.gate = gate
        self.up = up
        self.down = down
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let activated = silu(matmul(x, gate.T).asType(.float32)) * matmul(x, up.T).asType(.float32)
        return matmul(activated.asType(down.dtype), down.T)
    }
}

final class CaleHybridMoE: Module, UnaryLayer {
    let topK: Int
    let originalToLocal: MLXArray
    let gateUp: MLXArray
    let down: MLXArray
    let router: MLXArray
    let shared: CaleDenseBranch
    let residual: CaleFactorizedLinear

    @ModuleInfo(key: "shared_expert") var external: Qwen4MLP?
    @ModuleInfo(key: "shared_expert_gate") var externalGate: Linear?

    init(
        _ weights: inout CaleRawTensorStore, index: Int, manifest: CaleRawManifest,
        config: Qwen4ExpConfiguration, replacing donor: Qwen4ExpSparseMoeBlock
    ) throws(BasaltError) {
        let prefix = "core_ops.\(manifest.layerKey(index))."
        let hidden = config.base.hiddenSize
        let experts = config.numExperts
        topK = config.numExpertsPerToken
        let stored = try weights.dimension(prefix + "down", at: 0)
        let width = try weights.dimension(prefix + "down", at: 2)
        guard topK > 0, topK <= experts, width <= Int32.max / 2 else {
            throw weights.corrupt("invalid \(prefix)routing dimensions")
        }
        originalToLocal = try weights.localMap(prefix, original: experts, stored: stored)
        gateUp = try weights.take(prefix + "gate_up", [stored, 2 * width, hidden])
        down = try weights.take(prefix + "down", [stored, hidden, width])
        router = try weights.take("model.layers.\(index).mlp.gate.weight", [experts, hidden])
        let dense = try weights.dimension(prefix + "sh_gate", at: 0)
        shared = CaleDenseBranch(
            gate: try weights.take(prefix + "sh_gate", [dense, hidden]),
            up: try weights.take(prefix + "sh_up", [dense, hidden]),
            down: try weights.take(prefix + "sh_down", [hidden, dense])
        )
        let rank = try weights.dimension(prefix + "w0_A", at: 0)
        residual = CaleFactorizedLinear(
            input: try weights.take(prefix + "w0_A", [rank, hidden]),
            output: try weights.take(prefix + "w0_B", [hidden, rank])
        )
        let hasShared = manifest.shScales[String(manifest.textConfig.keptOrigLayers[index])] != 0
        if hasShared {
            guard let block = donor.sharedExpert, let gate = donor.sharedExpertGate else {
                throw weights.corrupt("missing donor shared expert at layer \(index)")
            }
            _external.wrappedValue = block
            _externalGate.wrappedValue = gate
        }
        super.init()
    }

    func route(_ x: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
        let logits = matmul(x.asType(.float32), router.asType(.float32).T)
        let selected = argPartition(-logits, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        let scores = softmax(takeAlong(logits, selected, axis: -1), axis: -1)
        let local = originalToLocal[selected]
        let weights = MLX.where(local .>= 0, scores, MLXArray(Float(0)))
        return (maximum(local, 0).asType(.uint32), weights)
    }

    private static func projectExperts(_ x: MLXArray, _ weights: MLXArray, indices: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .cpu, weights.dtype != .float32 {
            return MLX.gatherMM(
                x.asType(.float32), weights.asType(.float32).swappedAxes(-1, -2), rhsIndices: indices
            ).asType(weights.dtype)
        }
        return MLX.gatherMM(x, weights.swappedAxes(-1, -2), rhsIndices: indices)
    }

    static func expertOutputs(
        _ x: MLXArray, indices: MLXArray, gateUp: MLXArray, down: MLXArray
    ) -> MLXArray {
        let projected = projectExperts(x.reshaped(-1, 1, 1, x.dim(-1)), gateUp, indices: indices)
        let (gate, up) = projected.split(axis: -1)
        let activation = silu(gate.asType(.float32)) * up.asType(.float32)
        return projectExperts(activation.asType(down.dtype), down, indices: indices).squeezed(axis: 2)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.size > 0 else { return x }
        let flat = x.reshaped(-1, x.dim(-1))
        let routing = route(flat)
        let values = flat.asType(gateUp.dtype)
        let output = Self.expertOutputs(values, indices: routing.indices, gateUp: gateUp, down: down)
        let selected = (output.asType(.float32) * routing.weights.expandedDimensions(axis: -1)).sum(axis: 1)
        let sum = selected + shared(values).asType(.float32) + residual(values).asType(.float32)
        let core = sum.asType(x.dtype)
        guard let external, let externalGate else { return core.reshaped(x.shape) }
        let scale = sigmoid(externalGate(flat).asType(.float32))
        let extra = (scale * external(flat).asType(.float32)).asType(x.dtype)
        return (core.asType(.float32) + extra.asType(.float32)).asType(x.dtype).reshaped(x.shape)
    }
}
