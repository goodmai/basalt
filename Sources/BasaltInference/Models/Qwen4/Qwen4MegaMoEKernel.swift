import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct Qwen4MegaMoEDenseInputs {
    package let x: MLXArray
    package let routerWeight: MLXArray
    package let upWeight: MLXArray
    package let gateWeight: MLXArray
    package let downWeight: MLXArray
    package let topK: Int
    package let normTopkProb: Bool
    package var sharedUpWeight: MLXArray? = nil
    package var sharedGateWeight: MLXArray? = nil
    package var sharedDownWeight: MLXArray? = nil
    package var sharedRouterWeight: MLXArray? = nil
}

package struct Qwen4MegaMoEQAffineInputs {
    package let x: MLXArray
    package let routerWeight: MLXArray
    package let up: QuantizedSwitchLinear
    package let gate: QuantizedSwitchLinear
    package let down: QuantizedSwitchLinear
    package let topK: Int
    package let normTopkProb: Bool
    package var sharedOut: MLXArray? = nil
    package var sharedGate: MLXArray? = nil
}

package enum Qwen4MegaMoEKernel {
    private static let supported: Set<DType> = [.float32, .float16, .bfloat16]
    package static let maxBatch = 8
    package static let maxModelDim = 2048
    package static let maxHiddenDim = 2048
    package static let maxExperts = 512
    package static let maxTopK = 16
    package static let threadsPerGroup = 256

    package static func fitsThreadgroupLimits(
        batch: Int,
        modelDim: Int,
        hiddenDim: Int,
        numExperts: Int,
        topK: Int
    ) -> Bool {
        batch >= 1 && batch <= maxBatch && batch <= 65_535
            && modelDim >= 1 && modelDim <= maxModelDim
            && hiddenDim >= 1 && hiddenDim <= maxHiddenDim
            && numExperts >= 1 && numExperts <= maxExperts
            && topK >= 1 && topK <= min(maxTopK, numExperts)
    }

    package static func forward(x: MLXArray, block: Qwen4ExpSparseMoeBlock) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(x.dtype),
              x.ndim == 3,
              x.dim(1) == 1,
              type(of: block.gate) == Linear.self,
              block.gate.bias == nil,
              supported.contains(block.gate.weight.dtype)
        else { return nil }
        let kids = block.switchMLP.children()
        guard case .value(let upMod)? = kids["up_proj"],
              case .value(let gateMod)? = kids["gate_proj"],
              case .value(let downMod)? = kids["down_proj"]
        else { return nil }
        if type(of: upMod) == SwitchLinear.self,
           type(of: gateMod) == SwitchLinear.self,
           type(of: downMod) == SwitchLinear.self,
           let upS = upMod as? SwitchLinear,
           let gateS = gateMod as? SwitchLinear,
           let downS = downMod as? SwitchLinear
        {
            return forwardDense(x: x, block: block, up: upS, gate: gateS, down: downS)
        }
        if let upQ = upMod as? QuantizedSwitchLinear,
           let gateQ = gateMod as? QuantizedSwitchLinear,
           let downQ = downMod as? QuantizedSwitchLinear
        {
            return forwardQAffine(x: x, block: block, up: upQ, gate: gateQ, down: downQ)
        }
        return nil
    }

    package static func switchParams(_ module: Module) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: module.parameters().flattened())
    }

    private static func forwardDense(
        x: MLXArray,
        block: Qwen4ExpSparseMoeBlock,
        up: SwitchLinear,
        gate: SwitchLinear,
        down: SwitchLinear
    ) -> MLXArray? {
        let upP = switchParams(up)
        let gateP = switchParams(gate)
        let downP = switchParams(down)
        guard upP["bias"] == nil, gateP["bias"] == nil, downP["bias"] == nil,
              let upW = upP["weight"], let gateW = gateP["weight"], let downW = downP["weight"]
        else { return nil }
        if let sh = block.sharedExpert {
            guard type(of: sh.upProj) == Linear.self,
                  type(of: sh.gateProj) == Linear.self,
                  type(of: sh.downProj) == Linear.self,
                  sh.upProj.bias == nil, sh.gateProj.bias == nil, sh.downProj.bias == nil,
                  sh.upProj.weight.dtype == x.dtype,
                  sh.gateProj.weight.dtype == x.dtype,
                  sh.downProj.weight.dtype == x.dtype
            else { return nil }
            if let shGate = block.sharedExpertGate {
                guard type(of: shGate) == Linear.self, shGate.bias == nil, shGate.weight.dtype == x.dtype else {
                    return nil
                }
            }
        }
        let sh = block.sharedExpert
        return runDense(Qwen4MegaMoEDenseInputs(
            x: x,
            routerWeight: block.gate.weight,
            upWeight: upW,
            gateWeight: gateW,
            downWeight: downW,
            topK: block.topK,
            normTopkProb: block.normTopkProb,
            sharedUpWeight: sh?.upProj.weight,
            sharedGateWeight: sh?.gateProj.weight,
            sharedDownWeight: sh?.downProj.weight,
            sharedRouterWeight: block.sharedExpertGate?.weight
        ))
    }

    private static func forwardQAffine(
        x: MLXArray,
        block: Qwen4ExpSparseMoeBlock,
        up: QuantizedSwitchLinear,
        gate: QuantizedSwitchLinear,
        down: QuantizedSwitchLinear
    ) -> MLXArray? {
        let probeInputs = Qwen4MegaMoEQAffineInputs(
            x: x,
            routerWeight: block.gate.weight,
            up: up,
            gate: gate,
            down: down,
            topK: block.topK,
            normTopkProb: block.normTopkProb,
            sharedOut: nil,
            sharedGate: nil
        )
        guard resolvedQAffine(probeInputs) != nil else { return nil }
        let sharedOut = block.sharedExpert?(x)
        let sharedGate = sharedOut != nil ? block.sharedExpertGate?(x) : nil
        return runQAffine(Qwen4MegaMoEQAffineInputs(
            x: x,
            routerWeight: block.gate.weight,
            up: up,
            gate: gate,
            down: down,
            topK: block.topK,
            normTopkProb: block.normTopkProb,
            sharedOut: sharedOut,
            sharedGate: sharedGate
        ))
    }
}

extension Qwen4MegaMoEKernel {
    private static func validatedDenseShapes(_ inp: Qwen4MegaMoEDenseInputs) -> (
        batch: Int, modelDim: Int, hiddenDim: Int, numExperts: Int, shHidden: Int, hasShGate: Bool
    )? {
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.x.dtype),
              supported.contains(inp.routerWeight.dtype), inp.x.dtype == inp.upWeight.dtype,
              inp.x.dtype == inp.gateWeight.dtype, inp.x.dtype == inp.downWeight.dtype,
              inp.x.ndim >= 2, inp.routerWeight.ndim == 2,
              inp.upWeight.ndim == 3, inp.gateWeight.ndim == 3, inp.downWeight.ndim == 3
        else { return nil }
        let modelDim = inp.x.dim(-1)
        let batch = inp.x.size / max(1, modelDim)
        let numExperts = inp.routerWeight.dim(0)
        let hiddenDim = inp.upWeight.dim(1)
        guard fitsThreadgroupLimits(
            batch: batch, modelDim: modelDim, hiddenDim: hiddenDim, numExperts: numExperts, topK: inp.topK
        ),
              inp.routerWeight.shape == [numExperts, modelDim],
              inp.upWeight.shape == [numExperts, hiddenDim, modelDim],
              inp.gateWeight.shape == [numExperts, hiddenDim, modelDim],
              inp.downWeight.shape == [numExperts, modelDim, hiddenDim]
        else { return nil }
        guard let sh = validatedDenseShared(inp, modelDim: modelDim) else { return nil }
        return (batch, modelDim, hiddenDim, numExperts, sh.shHidden, sh.hasShGate)
    }

    private static func validatedDenseShared(
        _ inp: Qwen4MegaMoEDenseInputs,
        modelDim: Int
    ) -> (shHidden: Int, hasShGate: Bool)? {
        let hasShared = inp.sharedUpWeight != nil && inp.sharedGateWeight != nil && inp.sharedDownWeight != nil
        guard hasShared else { return (0, false) }
        let shHidden = inp.sharedUpWeight!.dim(0)
        guard shHidden > 0, shHidden <= maxHiddenDim,
              inp.sharedUpWeight!.shape == [shHidden, modelDim],
              inp.sharedGateWeight!.shape == [shHidden, modelDim],
              inp.sharedDownWeight!.shape == [modelDim, shHidden],
              inp.sharedUpWeight!.dtype == inp.x.dtype,
              inp.sharedGateWeight!.dtype == inp.x.dtype,
              inp.sharedDownWeight!.dtype == inp.x.dtype
        else { return nil }
        if let sr = inp.sharedRouterWeight {
            guard sr.shape == [1, modelDim], sr.dtype == inp.x.dtype else { return nil }
            return (shHidden, true)
        }
        return (shHidden, false)
    }

    package static func runDense(_ inp: Qwen4MegaMoEDenseInputs) -> MLXArray? {
        guard let s = validatedDenseShapes(inp) else { return nil }
        let hasShared = s.shHidden > 0
        let dummy = MLXArray.zeros([8], dtype: inp.x.dtype)
        let params = MLXArray([
            UInt32(s.batch), UInt32(s.modelDim), UInt32(s.hiddenDim), UInt32(s.numExperts),
            UInt32(inp.topK), UInt32(inp.normTopkProb ? 1 : 0),
            UInt32(hasShared ? 1 : 0), UInt32(s.shHidden), UInt32(s.hasShGate ? 1 : 0),
            0, 0, 0,
        ])
        let out = qwen4UzuMegaMoEDenseKernel(
            [
                contiguous(inp.x.reshaped(s.batch, s.modelDim)),
                contiguous(inp.routerWeight),
                contiguous(inp.upWeight),
                contiguous(inp.gateWeight),
                contiguous(inp.downWeight),
                hasShared ? contiguous(inp.sharedUpWeight!) : dummy,
                hasShared ? contiguous(inp.sharedGateWeight!) : dummy,
                hasShared ? contiguous(inp.sharedDownWeight!) : dummy,
                s.hasShGate ? contiguous(inp.sharedRouterWeight!.reshaped(s.modelDim)) : dummy,
                params,
            ],
            template: [("T", inp.x.dtype)],
            grid: (32, 8, s.batch),
            threadGroup: (32, 8, 1),
            outputShapes: [[s.batch, s.modelDim]],
            outputDTypes: [inp.x.dtype]
        )[0]
        return out.reshaped(inp.x.shape)
    }
}

private struct Qwen4QAffineResolved {
    let batch: Int
    let modelDim: Int
    let hiddenDim: Int
    let numExperts: Int
    let upW: MLXArray
    let upS: MLXArray
    let upB: MLXArray
    let gateW: MLXArray
    let gateS: MLXArray
    let gateB: MLXArray
    let downW: MLXArray
    let downS: MLXArray
    let downB: MLXArray
}

extension Qwen4MegaMoEKernel {
    private static func resolvedQAffine(_ inp: Qwen4MegaMoEQAffineInputs) -> Qwen4QAffineResolved? {
        let uP = switchParams(inp.up)
        let gP = switchParams(inp.gate)
        let dP = switchParams(inp.down)
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.x.dtype), supported.contains(inp.routerWeight.dtype), inp.x.ndim >= 2,
              uP["bias"] == nil, gP["bias"] == nil, dP["bias"] == nil,
              inp.up.mode == .affine, inp.gate.mode == .affine, inp.down.mode == .affine,
              inp.up.bits == inp.gate.bits, inp.up.bits == inp.down.bits,
              inp.up.groupSize == inp.gate.groupSize, inp.up.groupSize == inp.down.groupSize,
              inp.up.bits == 4 || inp.up.bits == 8,
              inp.up.groupSize == 32 || inp.up.groupSize == 64,
              let upW = uP["weight"], let upS = uP["scales"], let upB = uP["biases"],
              let gateW = gP["weight"], let gateS = gP["scales"], let gateB = gP["biases"],
              let downW = dP["weight"], let downS = dP["scales"], let downB = dP["biases"],
              upS.dtype == gateS.dtype, upS.dtype == downS.dtype, supported.contains(upS.dtype),
              upB.dtype == upS.dtype, gateB.dtype == upS.dtype, downB.dtype == upS.dtype
        else { return nil }
        let modelDim = inp.x.dim(-1)
        let batch = inp.x.size / max(1, modelDim)
        let numExperts = inp.routerWeight.dim(0)
        let hiddenDim = upS.dim(1)
        let elemsPerWord = 32 / inp.up.bits
        guard fitsThreadgroupLimits(
            batch: batch, modelDim: modelDim, hiddenDim: hiddenDim, numExperts: numExperts, topK: inp.topK
        ),
              modelDim.isMultiple(of: inp.up.groupSize), hiddenDim.isMultiple(of: inp.up.groupSize),
              inp.routerWeight.shape == [numExperts, modelDim],
              upW.shape == [numExperts, hiddenDim, modelDim / elemsPerWord],
              gateW.shape == [numExperts, hiddenDim, modelDim / elemsPerWord],
              downW.shape == [numExperts, modelDim, hiddenDim / elemsPerWord]
        else { return nil }
        return Qwen4QAffineResolved(
            batch: batch, modelDim: modelDim, hiddenDim: hiddenDim, numExperts: numExperts,
            upW: upW, upS: upS, upB: upB,
            gateW: gateW, gateS: gateS, gateB: gateB,
            downW: downW, downS: downS, downB: downB
        )
    }

    package static func runQAffine(_ inp: Qwen4MegaMoEQAffineInputs) -> MLXArray? {
        guard let r = resolvedQAffine(inp) else { return nil }
        let hasShared = inp.sharedOut != nil
        if let so = inp.sharedOut {
            guard so.size == r.batch * r.modelDim, supported.contains(so.dtype) else { return nil }
        }
        let hasShGate = hasShared && inp.sharedGate != nil
        if hasShGate, let sg = inp.sharedGate {
            guard sg.size == r.batch, supported.contains(sg.dtype) else { return nil }
        }
        let dummyT = MLXArray.zeros([8], dtype: inp.x.dtype)
        let params = MLXArray([
            UInt32(r.batch), UInt32(r.modelDim), UInt32(r.hiddenDim), UInt32(r.numExperts),
            UInt32(inp.topK), UInt32(inp.normTopkProb ? 1 : 0),
            UInt32(hasShared ? 1 : 0), UInt32(hasShGate ? 1 : 0),
            0, 0, 0, 0,
        ])
        let out = qwen4UzuMegaMoEQAffineKernel(
            [
                contiguous(inp.x.reshaped(r.batch, r.modelDim)),
                contiguous(inp.routerWeight),
                contiguous(r.upW), contiguous(r.upS), contiguous(r.upB),
                contiguous(r.gateW), contiguous(r.gateS), contiguous(r.gateB),
                contiguous(r.downW), contiguous(r.downS), contiguous(r.downB),
                hasShared ? contiguous(inp.sharedOut!.reshaped(r.batch, r.modelDim)) : dummyT,
                hasShGate ? contiguous(inp.sharedGate!.reshaped(r.batch)) : dummyT,
                params,
            ],
            template: [
                ("T", inp.x.dtype),
                ("TS", r.upS.dtype),
                ("TSG", hasShGate ? inp.sharedGate!.dtype : inp.x.dtype),
                ("BITS", inp.up.bits),
                ("GS", inp.up.groupSize),
            ],
            grid: (32, 8, r.batch),
            threadGroup: (32, 8, 1),
            outputShapes: [[r.batch, r.modelDim]],
            outputDTypes: [inp.x.dtype]
        )[0]
        return out.reshaped(inp.x.shape)
    }
}

private let qwen4UzuMegaMoEDenseKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_mega_moe_dense",
    inputNames: [
        "x", "router_w", "up_w", "gate_w", "down_w",
        "sh_up_w", "sh_gate_w", "sh_down_w", "sh_router_w", "params",
    ],
    outputNames: ["out"],
    source: Qwen4MegaMoEMSL.megaDenseSource,
    header: Qwen4MegaMoEMSL.header
)

private let qwen4UzuMegaMoEQAffineKernel = MLXFast.metalKernel(
    name: "qwen4_uzu_mega_moe_qaffine",
    inputNames: [
        "x", "router_w",
        "up_w", "up_s", "up_b",
        "gate_w", "gate_s", "gate_b",
        "down_w", "down_s", "down_b",
        "sh_out", "sh_gate", "params",
    ],
    outputNames: ["out"],
    source: Qwen4MegaMoEMSL.megaQAffineSource,
    header: Qwen4MegaMoEMSL.header
)
