import Foundation
import MLX
import MLXNN

package struct Qwen4ExpertProjView {
    package let slotMap: MLXArray
    package let preScale: MLXArray
    package let packed: MACaQPackedWeights

    package init(slotMap: MLXArray, preScale: MLXArray, packed: MACaQPackedWeights) {
        self.slotMap = slotMap
        self.preScale = preScale
        self.packed = packed
    }
}

package struct Qwen4DenseProjView {
    package let preScale: MLXArray
    package let packed: MACaQPackedWeights

    package init(preScale: MLXArray, packed: MACaQPackedWeights) {
        self.preScale = preScale
        self.packed = packed
    }
}

package struct Qwen4MoEUpGateInputs {
    package let x: MLXArray
    package let expertIndices: MLXArray
    package let up: Qwen4ExpertProjView
    package let gate: Qwen4ExpertProjView

    package init(x: MLXArray, expertIndices: MLXArray, up: Qwen4ExpertProjView, gate: Qwen4ExpertProjView) {
        self.x = x
        self.expertIndices = expertIndices
        self.up = up
        self.gate = gate
    }
}

package struct Qwen4MoEDownActInputs {
    package let act: MLXArray
    package let expertIndices: MLXArray
    package let routerWeights: MLXArray
    package let down: Qwen4ExpertProjView
    package let shared: Qwen4DecodeKernels.MoESharedInputs?

    package init(
        act: MLXArray,
        expertIndices: MLXArray,
        routerWeights: MLXArray,
        down: Qwen4ExpertProjView,
        shared: Qwen4DecodeKernels.MoESharedInputs? = nil
    ) {
        self.act = act
        self.expertIndices = expertIndices
        self.routerWeights = routerWeights
        self.down = down
        self.shared = shared
    }
}

package struct Qwen4HCUpMixInputs {
    package let downIn: MLXArray
    package let up: Qwen4DenseProjView
    package let normed: MLXArray
    package let hcCount: Int
    package let hiddenSize: Int

    package init(
        downIn: MLXArray,
        up: Qwen4DenseProjView,
        normed: MLXArray,
        hcCount: Int,
        hiddenSize: Int
    ) {
        self.downIn = downIn
        self.up = up
        self.normed = normed
        self.hcCount = hcCount
        self.hiddenSize = hiddenSize
    }
}

package struct Qwen4GDNPreInputs {
    package let x: MLXArray
    package let preQKV: MLXArray
    package let preZ: MLXArray
    package let weightA: MLXArray
    package let weightB: MLXArray

    package init(x: MLXArray, preQKV: MLXArray, preZ: MLXArray, weightA: MLXArray, weightB: MLXArray) {
        self.x = x
        self.preQKV = preQKV
        self.preZ = preZ
        self.weightA = weightA
        self.weightB = weightB
    }
}

package enum Qwen4TierB2Kernels {
    static let supported: Set<DType> = [.bfloat16, .float16, .float32]

    package static func moeDualWHT64(
        x: MLXArray,
        expertIndices: MLXArray,
        upPreScale: MLXArray,
        gatePreScale: MLXArray
    ) -> (rotUp: MLXArray, rotGate: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(x.dtype),
              upPreScale.ndim == gatePreScale.ndim,
              upPreScale.dtype == gatePreScale.dtype
        else { return nil }
        let k = x.dim(-1)
        let topK = expertIndices.size
        guard x.size == k, topK > 0, k >= 64, k.isMultiple(of: 64) else { return nil }
        let blocks = k / 64
        let simdPerTG = blocks.isMultiple(of: 4) ? 4 : (blocks.isMultiple(of: 2) ? 2 : 1)
        let expFlat = expertIndices.reshaped(topK)
        let rotated = qwen4MoEDualWHT64Kernel(
            [x.reshaped(k), expFlat, upPreScale, gatePreScale],
            template: [
                ("T", x.dtype),
                ("TP", upPreScale.dtype),
                ("TI", expFlat.dtype),
                ("PER_EXPERT_PRE", upPreScale.ndim == 2),
            ],
            grid: (32, blocks, topK),
            threadGroup: (32, simdPerTG, 1),
            outputShapes: [[topK, k], [topK, k]],
            outputDTypes: [x.dtype, x.dtype]
        )
        return (rotated[0], rotated[1])
    }

    package static func moeUpGateQ3Silu(_ inp: Qwen4MoEUpGateInputs) -> (act: MLXArray, missed: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.x.dtype),
              let upBiases = inp.up.packed.biases,
              let gateBiases = inp.gate.packed.biases,
              inp.up.packed.weight.ndim == 3,
              inp.up.packed.weight.shape == inp.gate.packed.weight.shape,
              inp.up.preScale.ndim == inp.gate.preScale.ndim,
              inp.up.preScale.dtype == inp.gate.preScale.dtype,
              inp.up.packed.scales.dtype == inp.gate.packed.scales.dtype
        else { return nil }
        let k = inp.x.dim(-1)
        let topK = inp.expertIndices.size
        let n = inp.up.packed.weight.dim(1)
        guard inp.x.size == k, topK > 0, n > 0, k >= 64, k.isMultiple(of: 64),
              inp.up.packed.weight.dim(2) == (k * 3) / 32,
              inp.up.packed.scales.dim(2) == k / 64,
              inp.up.slotMap.ndim == 1, inp.gate.slotMap.ndim == 1,
              inp.up.slotMap.dim(0) == inp.gate.slotMap.dim(0), inp.up.slotMap.dim(0) >= 8,
              let rotated = moeDualWHT64(
                  x: inp.x, expertIndices: inp.expertIndices,
                  upPreScale: inp.up.preScale, gatePreScale: inp.gate.preScale
              )
        else { return nil }
        let expFlat = inp.expertIndices.reshaped(topK)
        let numTGs = (n + 15) / 16
        let outputs = qwen4MoEUpGateQ3QMVKernel(
            [
                rotated.rotUp, rotated.rotGate, expFlat,
                inp.up.slotMap, inp.gate.slotMap,
                inp.up.packed.weight, inp.up.packed.scales, upBiases,
                inp.gate.packed.weight, inp.gate.packed.scales, gateBiases,
            ],
            template: [
                ("T", inp.x.dtype),
                ("TS", inp.up.packed.scales.dtype),
                ("TI", expFlat.dtype),
            ],
            grid: (32, numTGs * 4, topK),
            threadGroup: (32, 4, 1),
            outputShapes: [[topK, n], [topK]],
            outputDTypes: [inp.x.dtype, .int32]
        )
        return (outputs[0], outputs[1])
    }

    package static func moeDownQ3ReduceAct(_ inp: Qwen4MoEDownActInputs) -> (out: MLXArray, missed: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.act.dtype),
              let biases = inp.down.packed.biases,
              inp.down.packed.weight.ndim == 3,
              inp.down.slotMap.ndim == 1, inp.down.slotMap.dim(0) >= 8
        else { return nil }
        let topK = inp.expertIndices.size
        let k = inp.act.dim(-1)
        let n = inp.down.packed.weight.dim(1)
        guard k == 512, topK > 0, inp.act.size == topK * k,
              inp.down.packed.weight.dim(2) == 48, inp.down.packed.scales.dim(2) == 8
        else { return nil }
        let hasShared = inp.shared != nil && inp.shared!.output.size == n
        let hasGate = hasShared && inp.shared?.gate != nil && inp.shared!.gate!.size == 1
        let dummy = inp.routerWeights
        let shArr = hasShared ? inp.shared!.output.reshaped(n) : dummy.reshaped(topK)
        let sgArr = hasGate ? inp.shared!.gate!.reshaped(1) : dummy.reshaped(topK)
        let outputs = qwen4MoEDownQ3ReduceActKernel(
            [
                inp.act.reshaped(topK, k), inp.expertIndices.reshaped(topK),
                inp.down.slotMap, inp.routerWeights.reshaped(topK),
                inp.down.preScale,
                inp.down.packed.weight, inp.down.packed.scales, biases,
                shArr, sgArr,
            ],
            template: [
                ("T", inp.act.dtype),
                ("TW", inp.routerWeights.dtype),
                ("TS", inp.down.packed.scales.dtype),
                ("TP", inp.down.preScale.dtype),
                ("TI", inp.expertIndices.dtype),
                ("TSH", shArr.dtype),
                ("TSG", sgArr.dtype),
                ("PER_EXPERT_PRE", inp.down.preScale.ndim == 2),
                ("HAS_SHARED", hasShared),
                ("HAS_GATE", hasGate),
            ],
            grid: (128, (n + 15) / 16, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, 1, n], [topK]],
            outputDTypes: [inp.act.dtype, .int32]
        )
        return (outputs[0], outputs[1])
    }
}

extension Qwen4TierB2Kernels {
    package static func hcUpMixQ4(_ inp: Qwen4HCUpMixInputs) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.downIn.dtype),
              supported.contains(inp.up.preScale.dtype),
              supported.contains(inp.normed.dtype),
              let biases = inp.up.packed.biases,
              inp.downIn.size == inp.downIn.dim(-1),
              inp.normed.size == inp.hcCount * inp.hiddenSize
        else { return nil }
        let k = inp.downIn.dim(-1)
        let total = inp.hcCount * inp.hiddenSize
        guard k >= 64, k <= 512, k.isMultiple(of: 64),
              inp.up.preScale.size == k,
              inp.up.packed.weight.shape == [total, k / 8],
              inp.up.packed.scales.shape == [total, k / 64],
              biases.shape == [total, k / 64]
        else { return nil }
        let scale = 1.0 / Float(inp.hcCount)
        return qwen4HCUpMixQ4Kernel(
            [
                inp.downIn.reshaped(k), inp.up.preScale.reshaped(k),
                inp.up.packed.weight, inp.up.packed.scales, biases,
                inp.normed.reshaped(inp.hcCount, inp.hiddenSize),
            ],
            template: [
                ("T", inp.downIn.dtype),
                ("TP", inp.up.preScale.dtype),
                ("TS", inp.up.packed.scales.dtype),
                ("TN", inp.normed.dtype),
                ("SCALE_BITS", Int(scale.bitPattern)),
            ],
            grid: (128, (inp.hiddenSize + 31) / 32, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, 1, inp.hiddenSize]],
            outputDTypes: [inp.downIn.dtype]
        )[0]
    }

    package static func gdnPreWHTAB(
        _ inp: Qwen4GDNPreInputs
    ) -> (rotQKV: MLXArray, rotZ: MLXArray, a: MLXArray, b: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.x.dtype),
              supported.contains(inp.preQKV.dtype),
              inp.preQKV.dtype == inp.preZ.dtype,
              supported.contains(inp.weightA.dtype),
              inp.weightA.dtype == inp.weightB.dtype,
              inp.x.size == inp.x.dim(-1),
              inp.weightA.ndim == 2, inp.weightB.ndim == 2
        else { return nil }
        let k = inp.x.dim(-1)
        let na = inp.weightA.dim(0)
        let nb = inp.weightB.dim(0)
        guard k >= 64, k.isMultiple(of: 64),
              inp.preQKV.size == k, inp.preZ.size == k,
              inp.weightA.dim(1) == k, inp.weightB.dim(1) == k,
              na > 0, nb > 0
        else { return nil }
        let blocks = k / 64
        let outputs = qwen4GDNPreWHTABKernel(
            [inp.x.reshaped(k), inp.preQKV.reshaped(k), inp.preZ.reshaped(k), inp.weightA, inp.weightB],
            template: [("T", inp.x.dtype), ("TP", inp.preQKV.dtype), ("TW", inp.weightA.dtype)],
            grid: (32, blocks + na + nb, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[k], [k], [na], [nb]],
            outputDTypes: [inp.x.dtype, inp.x.dtype, inp.x.dtype, inp.x.dtype]
        )
        let prefix = Array(inp.x.shape.dropLast())
        return (
            outputs[0].reshaped(inp.x.shape),
            outputs[1].reshaped(inp.x.shape),
            outputs[2].reshaped(prefix + [na]),
            outputs[3].reshaped(prefix + [nb])
        )
    }
}

extension Qwen4TierB2Kernels {
    package static func dualWHT64Gate(
        _ x: MLXArray,
        preA: MLXArray,
        preB: MLXArray,
        gateWeight: MLXArray? = nil
    ) -> (rotA: MLXArray, rotB: MLXArray, gate: MLXArray?)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(x.dtype),
              supported.contains(preA.dtype),
              preA.dtype == preB.dtype,
              x.size == x.dim(-1)
        else { return nil }
        let k = x.dim(-1)
        guard k >= 64, k.isMultiple(of: 64), preA.size == k, preB.size == k else { return nil }
        let hasGate = gateWeight != nil && gateWeight!.shape == [1, k] && supported.contains(gateWeight!.dtype)
        let gw = hasGate ? gateWeight!.reshaped(k) : preA.reshaped(k)
        let blocks = k / 64
        let outputs = qwen4DualWHT64GateKernel(
            [x.reshaped(k), preA.reshaped(k), preB.reshaped(k), gw],
            template: [
                ("T", x.dtype),
                ("TP", preA.dtype),
                ("TGW", gw.dtype),
                ("HAS_GATE", hasGate),
            ],
            grid: (32, blocks + (hasGate ? 1 : 0), 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[k], [k], [1]],
            outputDTypes: [x.dtype, x.dtype, x.dtype]
        )
        let prefix = Array(x.shape.dropLast())
        return (
            outputs[0].reshaped(x.shape),
            outputs[1].reshaped(x.shape),
            hasGate ? outputs[2].reshaped(prefix + [1]) : nil
        )
    }

    package static func quadWHT64(
        _ x: MLXArray,
        preQ: MLXArray,
        preK: MLXArray,
        preV: MLXArray,
        preI: MLXArray
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, i: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(x.dtype),
              supported.contains(preQ.dtype),
              preQ.dtype == preK.dtype, preQ.dtype == preV.dtype, preQ.dtype == preI.dtype,
              x.size == x.dim(-1)
        else { return nil }
        let k = x.dim(-1)
        guard k >= 64, k.isMultiple(of: 64),
              preQ.size == k, preK.size == k, preV.size == k, preI.size == k
        else { return nil }
        let blocks = k / 64
        let simdPerTG = blocks.isMultiple(of: 4) ? 4 : (blocks.isMultiple(of: 2) ? 2 : 1)
        let outputs = qwen4QuadWHT64Kernel(
            [x.reshaped(k), preQ.reshaped(k), preK.reshaped(k), preV.reshaped(k), preI.reshaped(k)],
            template: [("T", x.dtype), ("TP", preQ.dtype)],
            grid: (32, blocks, 1),
            threadGroup: (32, simdPerTG, 1),
            outputShapes: [[k], [k], [k], [k]],
            outputDTypes: [x.dtype, x.dtype, x.dtype, x.dtype]
        )
        return (
            outputs[0].reshaped(x.shape),
            outputs[1].reshaped(x.shape),
            outputs[2].reshaped(x.shape),
            outputs[3].reshaped(x.shape)
        )
    }

    package static func dualDenseMatvec(
        _ x: MLXArray,
        weightA: MLXArray,
        weightB: MLXArray
    ) -> (a: MLXArray, b: MLXArray)? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(x.dtype),
              supported.contains(weightA.dtype),
              weightA.dtype == weightB.dtype,
              x.size == x.dim(-1),
              weightA.ndim == 2, weightB.ndim == 2
        else { return nil }
        let k = x.dim(-1)
        let na = weightA.dim(0)
        let nb = weightB.dim(0)
        guard k > 0, na > 0, nb > 0, weightA.dim(1) == k, weightB.dim(1) == k else { return nil }
        let outputs = qwen4DualDenseMatvecKernel(
            [x.reshaped(k), weightA, weightB],
            template: [("T", x.dtype), ("TW", weightA.dtype)],
            grid: (32, na + nb, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[na], [nb]],
            outputDTypes: [x.dtype, x.dtype]
        )
        let prefix = Array(x.shape.dropLast())
        return (outputs[0].reshaped(prefix + [na]), outputs[1].reshaped(prefix + [nb]))
    }
}
