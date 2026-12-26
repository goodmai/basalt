import Foundation
import MLX

package enum Qwen4DecodeKernels {
    private static let supported: Set<DType> = [.bfloat16, .float16, .float32]

    package static func hcNormAndWHT(
        _ hyperInput: MLXArray,
        normWeight: MLXArray,
        preScale: MLXArray,
        hcCount: Int,
        hiddenSize: Int,
        eps: Float
    ) -> (normed: MLXArray, rotated: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(hyperInput.dtype),
              supported.contains(normWeight.dtype),
              supported.contains(preScale.dtype),
              hyperInput.ndim == 3,
              hyperInput.dim(0) == 1,
              hyperInput.dim(1) == 1,
              hiddenSize >= 64,
              hiddenSize.isMultiple(of: 64),
              hyperInput.dim(2) == hcCount * hiddenSize,
              normWeight.size == hcCount * hiddenSize,
              preScale.size == hcCount * hiddenSize
        else { return nil }
        let total = hcCount * hiddenSize
        let outputs = qwen4HCNormWHTKernel(
            [hyperInput.reshaped(hcCount, hiddenSize), normWeight.reshaped(total), preScale.reshaped(total)],
            template: [
                ("T", hyperInput.dtype),
                ("TW", normWeight.dtype),
                ("TS", preScale.dtype),
                ("EPS_BITS", Int(eps.bitPattern)),
            ],
            grid: (256, hcCount, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[1, 1, total], [1, 1, total]],
            outputDTypes: [hyperInput.dtype, hyperInput.dtype]
        )
        return (outputs[0], outputs[1])
    }

    package static func siluScaleAndWHT(
        _ downIn: MLXArray,
        preScale: MLXArray,
        scale: Float
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(downIn.dtype),
              supported.contains(preScale.dtype),
              downIn.size > 0,
              downIn.size == downIn.dim(-1)
        else { return nil }
        let width = downIn.dim(-1)
        guard width >= 64, width.isMultiple(of: 64), preScale.size == width else { return nil }
        let blocks = width / 64
        let simdPerTG = blocks.isMultiple(of: 4) ? 4 : (blocks.isMultiple(of: 2) ? 2 : 1)
        let out = qwen4SiluScaleWHTKernel(
            [downIn.reshaped(width), preScale.reshaped(width)],
            template: [
                ("T", downIn.dtype),
                ("TS", preScale.dtype),
                ("SCALE_BITS", Int(scale.bitPattern)),
            ],
            grid: (32, blocks, 1),
            threadGroup: (32, simdPerTG, 1),
            outputShapes: [[width]],
            outputDTypes: [downIn.dtype]
        )[0]
        return out.reshaped(downIn.shape)
    }

    package static func siluMulWHTQMV4(
        gate: MLXArray,
        up: MLXArray,
        preScale: MLXArray,
        packed: MACaQPackedWeights
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(gate.dtype),
              gate.dtype == up.dtype,
              let biases = packed.biases,
              gate.shape == up.shape,
              gate.size == gate.dim(-1)
        else { return nil }
        let k = gate.dim(-1)
        let n = packed.weight.dim(0)
        guard k >= 64, k <= 1024, k.isMultiple(of: 64),
              packed.weight.dim(1) == k / 8, packed.scales.dim(1) == k / 64 else { return nil }
        let numTGs = (n + 15) / 16
        let out = qwen4SiluWHTQMV4512Kernel(
            [gate.reshaped(k), up.reshaped(k), preScale.reshaped(k), packed.weight, packed.scales, biases],
            template: [("T", gate.dtype), ("TS", packed.scales.dtype), ("TP", preScale.dtype)],
            grid: (128, numTGs, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[n]],
            outputDTypes: [gate.dtype]
        )[0]
        return out.reshaped(Array(gate.shape.dropLast()) + [n])
    }

    package struct MoERoutingInputs {
        package let slotIndices: MLXArray
        package let preScaleIndices: MLXArray
        package let routerWeights: MLXArray

        package init(slotIndices: MLXArray, preScaleIndices: MLXArray, routerWeights: MLXArray) {
            self.slotIndices = slotIndices
            self.preScaleIndices = preScaleIndices
            self.routerWeights = routerWeights
        }
    }

    package struct MoESharedInputs {
        package let output: MLXArray
        package let gate: MLXArray?

        package init(output: MLXArray, gate: MLXArray? = nil) {
            self.output = output
            self.gate = gate
        }
    }

    package struct MoEDownReduceInputs {
        package let xGate: MLXArray
        package let xUp: MLXArray
        package let routing: MoERoutingInputs
        package let preScale: MLXArray
        package let packed: MACaQPackedWeights
        package let shared: MoESharedInputs?

        package init(
            xGate: MLXArray,
            xUp: MLXArray,
            routing: MoERoutingInputs,
            preScale: MLXArray,
            packed: MACaQPackedWeights,
            shared: MoESharedInputs? = nil
        ) {
            self.xGate = xGate
            self.xUp = xUp
            self.routing = routing
            self.preScale = preScale
            self.packed = packed
            self.shared = shared
        }
    }

    package static func moeDownQ3Reduce(_ inp: MoEDownReduceInputs) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.xGate.dtype),
              inp.xGate.dtype == inp.xUp.dtype,
              let biases = inp.packed.biases,
              inp.packed.weight.ndim == 3
        else { return nil }
        let topK = inp.routing.slotIndices.size
        let k = inp.xGate.dim(-1)
        let n = inp.packed.weight.dim(1)
        guard k >= 64, k <= 1024, k.isMultiple(of: 64),
              topK > 0, inp.xGate.size == topK * k, inp.xUp.size == topK * k,
              inp.packed.weight.dim(2) == (k * 3) / 32, inp.packed.scales.dim(2) == k / 64
        else { return nil }
        let hasShared = inp.shared != nil && inp.shared!.output.size == n
        let hasGate = hasShared && inp.shared?.gate != nil && inp.shared!.gate!.size == 1
        let dummy = inp.routing.routerWeights
        let shArr = hasShared ? inp.shared!.output.reshaped(n) : dummy.reshaped(topK)
        let sgArr = hasGate ? inp.shared!.gate!.reshaped(1) : dummy.reshaped(topK)
        let numTGs = (n + 15) / 16
        return qwen4MoEDownQ3ReduceKernel(
            [
                inp.xGate.reshaped(topK, k),
                inp.xUp.reshaped(topK, k),
                inp.routing.slotIndices.reshaped(topK),
                inp.routing.preScaleIndices.reshaped(topK),
                inp.routing.routerWeights.reshaped(topK),
                inp.preScale,
                inp.packed.weight,
                inp.packed.scales,
                biases,
                shArr,
                sgArr,
            ],
            template: [
                ("T", inp.xGate.dtype),
                ("TW", inp.routing.routerWeights.dtype),
                ("TS", inp.packed.scales.dtype),
                ("TP", inp.preScale.dtype),
                ("TI", inp.routing.slotIndices.dtype),
                ("TPI", inp.routing.preScaleIndices.dtype),
                ("TSH", shArr.dtype),
                ("TSG", sgArr.dtype),
                ("PER_EXPERT_PRE", inp.preScale.ndim == 2),
                ("HAS_SHARED", hasShared),
                ("HAS_GATE", hasGate),
            ],
            grid: (128, numTGs, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, 1, n]],
            outputDTypes: [inp.xGate.dtype]
        )[0]
    }
}

extension Qwen4ExpSparseMoeBlock {
    func fusedDecodeForward(_ x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray? {
        guard !training, Device.defaultDevice() == .gpu,
              x.ndim == 3, x.dim(0) == 1, x.dim(1) == 1, indices.size < 64
        else { return nil }
        let kids = switchMLP.children()
        guard case .value(let upMod)? = kids["up_proj"],
              case .value(let gateMod)? = kids["gate_proj"],
              case .value(let downMod)? = kids["down_proj"]
        else { return nil }
        guard let upProj = upMod as? MACaQStreamedSwitchLinear,
              let gateProj = gateMod as? MACaQStreamedSwitchLinear,
              let downProj = downMod as? MACaQStreamedSwitchLinear,
              downProj.supportsFusedDownReduce(topK: indices.size)
        else {
            return residentFusedDecodeForward(x, indices: indices, weights: weights)
        }
        let sharedOut: MLXArray?
        let sharedGateLogit: MLXArray?
        if let sharedExpert, let fused = sharedExpert.fusedDecodeWithSharedGate(x, sharedGate: sharedExpertGate) {
            (sharedOut, sharedGateLogit) = (fused.output, fused.gateLogit)
        } else {
            sharedOut = sharedExpert?(x)
            sharedGateLogit = sharedOut != nil ? sharedExpertGate?(x) : nil
        }
        if let fusedAll = fusedSyncUpGateDown(
            x: x, indices: indices, weights: weights,
            shared: sharedOut.map { Qwen4DecodeKernels.MoESharedInputs(output: $0, gate: sharedGateLogit) }
        ) {
            return fusedAll
        }
        let xExp = MLX.expandedDimensions(x, axes: [-2, -3])
        let xUp = upProj(xExp, indices, sortedIndices: false)
        let xGate = gateProj(xExp, indices, sortedIndices: false)
        return downProj.fusedDownReduce(
            xGate: xGate, xUp: xUp, indices: indices,
            routerWeights: weights, sharedOut: sharedOut, sharedGate: sharedGateLogit
        )
    }
}
