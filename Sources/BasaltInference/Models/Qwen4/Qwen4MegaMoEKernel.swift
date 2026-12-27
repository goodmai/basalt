import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization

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

package struct Qwen4MegaMoEKernelStatus: Sendable, Equatable {
    package let gpuAvailable: Bool
    package let denseHits: UInt64
    package let qAffineHits: UInt64
    package let fallbackHits: UInt64
    package let lastFallbackReason: String?
}

package enum Qwen4MegaMoEKernel {
    private struct CounterState: Sendable {
        var denseHits: UInt64 = 0
        var qAffineHits: UInt64 = 0
        var fallbackHits: UInt64 = 0
        var lastFallbackReason: String?
    }

    static let supported: Set<DType> = [.float32, .float16, .bfloat16]
    private static let counters = Mutex<CounterState>(CounterState())
    package static let maxBatch = 8
    package static let maxModelDim = 2048
    package static let maxHiddenDim = 2048
    package static let maxExperts = 512
    package static let maxTopK = 16
    package static let threadsPerGroup = 128

    package static func nativeKernelStatus() -> Qwen4MegaMoEKernelStatus {
        let gpu = Device.defaultDevice() == .gpu
        return counters.withLock { box in
            Qwen4MegaMoEKernelStatus(
                gpuAvailable: gpu, denseHits: box.denseHits, qAffineHits: box.qAffineHits,
                fallbackHits: box.fallbackHits, lastFallbackReason: box.lastFallbackReason
            )
        }
    }

    package static func resetKernelStatus() {
        counters.withLock { $0 = CounterState() }
    }

    static func recordDenseHit() { counters.withLock { $0.denseHits &+= 1 } }
    static func recordQAffineHit() { counters.withLock { $0.qAffineHits &+= 1 } }
    static func recordFallback(_ reason: String) {
        counters.withLock { $0.fallbackHits &+= 1; $0.lastFallbackReason = reason }
    }

    package static func fitsThreadgroupLimits(
        batch: Int, modelDim: Int, hiddenDim: Int, numExperts: Int, topK: Int
    ) -> Bool {
        batch >= 1 && batch <= maxBatch && batch <= 65_535
            && modelDim >= 1 && modelDim <= maxModelDim
            && hiddenDim >= 1 && hiddenDim <= maxHiddenDim
            && numExperts >= 1 && numExperts <= maxExperts
            && topK >= 1 && topK <= min(maxTopK, numExperts)
    }

    package static func switchParams(_ module: Module) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: module.parameters().flattened())
    }

    static func routeExperts(
        x2d: MLXArray, routerWeight: MLXArray, topK: Int, normTopkProb: Bool
    ) -> FusedMoERouterOutput {
        let logits = x2d.dtype == routerWeight.dtype
            ? matmul(x2d, routerWeight.T)
            : matmul(x2d.asType(.float32), routerWeight.asType(.float32).T)
        return FusedMoERouterKernel.route(
            logits, k: topK, normTopkProb: normTopkProb, softmaxBeforeTopK: true, weightDType: .float32
        )
    }
}

extension Qwen4MegaMoEKernel {
    package static func forward(x: MLXArray, block: Qwen4ExpSparseMoeBlock) -> MLXArray? {
        guard Device.defaultDevice() == .gpu else {
            recordFallback("cpu_device")
            return nil
        }
        guard supported.contains(x.dtype), x.ndim == 3, x.dim(1) == 1,
              type(of: block.gate) == Linear.self, block.gate.bias == nil,
              supported.contains(block.gate.weight.dtype)
        else {
            recordFallback("unsupported_block_or_shape")
            return nil
        }
        let kids = block.switchMLP.children()
        guard case .value(let upMod)? = kids["up_proj"],
              case .value(let gateMod)? = kids["gate_proj"],
              case .value(let downMod)? = kids["down_proj"]
        else {
            recordFallback("missing_switch_children")
            return nil
        }
        if type(of: upMod) == SwitchLinear.self, type(of: gateMod) == SwitchLinear.self,
           type(of: downMod) == SwitchLinear.self,
           let upS = upMod as? SwitchLinear, let gateS = gateMod as? SwitchLinear, let downS = downMod as? SwitchLinear
        {
            return forwardDense(x: x, block: block, up: upS, gate: gateS, down: downS)
        }
        if let upQ = upMod as? QuantizedSwitchLinear,
           let gateQ = gateMod as? QuantizedSwitchLinear,
           let downQ = downMod as? QuantizedSwitchLinear
        {
            return forwardQAffine(x: x, block: block, up: upQ, gate: gateQ, down: downQ)
        }
        recordFallback("unsupported_switch_linear_type")
        return nil
    }

    private static func denseSharedSupported(block: Qwen4ExpSparseMoeBlock, dtype: DType) -> Bool {
        guard let sh = block.sharedExpert else { return true }
        guard type(of: sh.upProj) == Linear.self, type(of: sh.gateProj) == Linear.self, type(of: sh.downProj) == Linear.self,
              sh.upProj.bias == nil, sh.gateProj.bias == nil, sh.downProj.bias == nil,
              sh.upProj.weight.dtype == dtype, sh.gateProj.weight.dtype == dtype, sh.downProj.weight.dtype == dtype
        else { return false }
        if let shGate = block.sharedExpertGate {
            return type(of: shGate) == Linear.self && shGate.bias == nil && shGate.weight.dtype == dtype
        }
        return true
    }

    private static func forwardDense(
        x: MLXArray, block: Qwen4ExpSparseMoeBlock, up: SwitchLinear, gate: SwitchLinear, down: SwitchLinear
    ) -> MLXArray? {
        let (upP, gateP, downP) = (switchParams(up), switchParams(gate), switchParams(down))
        guard upP["bias"] == nil, gateP["bias"] == nil, downP["bias"] == nil,
              let upW = upP["weight"], let gateW = gateP["weight"], let downW = downP["weight"]
        else {
            recordFallback("dense_bias_or_weight_missing")
            return nil
        }
        guard denseSharedSupported(block: block, dtype: x.dtype) else {
            recordFallback("dense_shared_unsupported")
            return nil
        }
        let sh = block.sharedExpert
        return runDense(Qwen4MegaMoEDenseInputs(
            x: x, routerWeight: block.gate.weight, upWeight: upW, gateWeight: gateW, downWeight: downW,
            topK: block.topK, normTopkProb: block.normTopkProb,
            sharedUpWeight: sh?.upProj.weight, sharedGateWeight: sh?.gateProj.weight,
            sharedDownWeight: sh?.downProj.weight, sharedRouterWeight: block.sharedExpertGate?.weight
        ))
    }

    private static func forwardQAffine(
        x: MLXArray, block: Qwen4ExpSparseMoeBlock,
        up: QuantizedSwitchLinear, gate: QuantizedSwitchLinear, down: QuantizedSwitchLinear
    ) -> MLXArray? {
        let probe = Qwen4MegaMoEQAffineInputs(
            x: x, routerWeight: block.gate.weight, up: up, gate: gate, down: down,
            topK: block.topK, normTopkProb: block.normTopkProb, sharedOut: nil, sharedGate: nil
        )
        guard resolvedQAffine(probe) != nil else {
            recordFallback("qaffine_probe_rejected")
            return nil
        }
        let sharedOut = block.sharedExpert?(x)
        let sharedGate = sharedOut != nil ? block.sharedExpertGate?(x) : nil
        return runQAffine(Qwen4MegaMoEQAffineInputs(
            x: x, routerWeight: block.gate.weight, up: up, gate: gate, down: down,
            topK: block.topK, normTopkProb: block.normTopkProb, sharedOut: sharedOut, sharedGate: sharedGate
        ))
    }
}

extension Qwen4MegaMoEKernel {
    private static func validatedDenseShapes(_ inp: Qwen4MegaMoEDenseInputs) -> (
        batch: Int, modelDim: Int, hiddenDim: Int, numExperts: Int, shHidden: Int, hasShGate: Bool
    )? {
        guard Device.defaultDevice() == .gpu, supported.contains(inp.x.dtype),
              supported.contains(inp.routerWeight.dtype), inp.x.dtype == inp.upWeight.dtype,
              inp.x.dtype == inp.gateWeight.dtype, inp.x.dtype == inp.downWeight.dtype,
              inp.x.ndim >= 2, inp.routerWeight.ndim == 2,
              inp.upWeight.ndim == 3, inp.gateWeight.ndim == 3, inp.downWeight.ndim == 3
        else { return nil }
        let modelDim = inp.x.dim(-1)
        let batch = inp.x.size / max(1, modelDim)
        let (numExperts, hiddenDim) = (inp.routerWeight.dim(0), inp.upWeight.dim(1))
        guard fitsThreadgroupLimits(batch: batch, modelDim: modelDim, hiddenDim: hiddenDim, numExperts: numExperts, topK: inp.topK),
              inp.routerWeight.shape == [numExperts, modelDim],
              inp.upWeight.shape == [numExperts, hiddenDim, modelDim],
              inp.gateWeight.shape == [numExperts, hiddenDim, modelDim],
              inp.downWeight.shape == [numExperts, modelDim, hiddenDim],
              let sh = validatedDenseShared(inp, modelDim: modelDim)
        else { return nil }
        return (batch, modelDim, hiddenDim, numExperts, sh.shHidden, sh.hasShGate)
    }

    private static func validatedDenseShared(
        _ inp: Qwen4MegaMoEDenseInputs, modelDim: Int
    ) -> (shHidden: Int, hasShGate: Bool)? {
        let hasAny = inp.sharedUpWeight != nil || inp.sharedGateWeight != nil
            || inp.sharedDownWeight != nil || inp.sharedRouterWeight != nil
        guard let upW = inp.sharedUpWeight, let gateW = inp.sharedGateWeight, let downW = inp.sharedDownWeight else {
            return hasAny ? nil : (0, false)
        }
        guard upW.ndim == 2, gateW.ndim == 2, downW.ndim == 2 else { return nil }
        let shHidden = upW.dim(0)
        guard shHidden > 0, shHidden <= maxHiddenDim,
              upW.shape == [shHidden, modelDim], gateW.shape == [shHidden, modelDim], downW.shape == [modelDim, shHidden],
              upW.dtype == inp.x.dtype, gateW.dtype == inp.x.dtype, downW.dtype == inp.x.dtype
        else { return nil }
        if let sr = inp.sharedRouterWeight {
            guard sr.ndim == 2, sr.shape == [1, modelDim], sr.dtype == inp.x.dtype else { return nil }
            return (shHidden, true)
        }
        return (shHidden, false)
    }

    private static func computeDenseShared(
        x2d: MLXArray, inp: Qwen4MegaMoEDenseInputs, hasShGate: Bool
    ) -> (sharedOut: MLXArray, sharedGate: MLXArray?)? {
        guard let shUp = inp.sharedUpWeight, let shGate = inp.sharedGateWeight, let shDown = inp.sharedDownWeight else {
            return nil
        }
        let g = matmul(x2d, shGate.T)
        let u = matmul(x2d, shUp.T)
        let act = (silu(g.asType(.float32)) * u.asType(.float32)).asType(inp.x.dtype)
        let out = matmul(act, shDown.T)
        let gateLogit = (hasShGate ? inp.sharedRouterWeight : nil).map { matmul(x2d, $0.T) }
        return (out, gateLogit)
    }

    package static func runDense(_ inp: Qwen4MegaMoEDenseInputs) -> MLXArray? {
        guard let s = validatedDenseShapes(inp) else {
            recordFallback(Device.defaultDevice() == .gpu ? "invalid_dense_shapes" : "cpu_device")
            return nil
        }
        let x2d = contiguous(inp.x.reshaped(s.batch, s.modelDim))
        let routed = routeExperts(x2d: x2d, routerWeight: inp.routerWeight, topK: inp.topK, normTopkProb: inp.normTopkProb)
        let pairs = s.batch * inp.topK
        let idsFlat = contiguous(routed.indices.reshaped(pairs))
        let scoresFlat = contiguous(routed.weights.reshaped(pairs))
        let shared = s.shHidden > 0 ? computeDenseShared(x2d: x2d, inp: inp, hasShGate: s.hasShGate) : nil
        let dummy = MLXArray.zeros([8], dtype: inp.x.dtype)
        let params = MLXArray([
            UInt32(s.batch), UInt32(s.modelDim), UInt32(s.hiddenDim), UInt32(s.numExperts),
            UInt32(inp.topK), UInt32(shared != nil ? 1 : 0), UInt32(shared?.sharedGate != nil ? 1 : 0), 0,
        ])
        let act = qwen4MegaMoEDenseGateUpActKernel(
            [x2d, idsFlat, contiguous(inp.upWeight), contiguous(inp.gateWeight), params],
            template: [("T", inp.x.dtype)],
            grid: (32, ((s.hiddenDim + 7) / 8) * 4, pairs), threadGroup: (32, 4, 1),
            outputShapes: [[pairs, s.hiddenDim]], outputDTypes: [inp.x.dtype]
        )[0]
        let out = qwen4MegaMoEDenseDownCombineKernel(
            [
                act, idsFlat, scoresFlat, contiguous(inp.downWeight),
                shared.map { contiguous($0.sharedOut.reshaped(s.batch, s.modelDim)) } ?? dummy,
                shared?.sharedGate.map { contiguous($0.reshaped(s.batch)) } ?? dummy,
                params,
            ],
            template: [("T", inp.x.dtype)],
            grid: (32, ((s.modelDim + 7) / 8) * 4, s.batch), threadGroup: (32, 4, 1),
            outputShapes: [[s.batch, s.modelDim]], outputDTypes: [inp.x.dtype]
        )[0]
        recordDenseHit()
        return out.reshaped(inp.x.shape)
    }
}

private struct Qwen4QAffineResolved {
    let batch, modelDim, hiddenDim, numExperts: Int
    let upW, upS, upB: MLXArray
    let gateW, gateS, gateB: MLXArray
    let downW, downS, downB: MLXArray
}

extension Qwen4MegaMoEKernel {
    private static func resolvedQAffine(_ inp: Qwen4MegaMoEQAffineInputs) -> Qwen4QAffineResolved? {
        let (uP, gP, dP) = (switchParams(inp.up), switchParams(inp.gate), switchParams(inp.down))
        guard Device.defaultDevice() == .gpu,
              supported.contains(inp.x.dtype), supported.contains(inp.routerWeight.dtype),
              inp.x.ndim >= 2, inp.routerWeight.ndim == 2,
              uP["bias"] == nil, gP["bias"] == nil, dP["bias"] == nil,
              inp.up.mode == .affine, inp.gate.mode == .affine, inp.down.mode == .affine,
              inp.up.bits == inp.gate.bits, inp.up.bits == inp.down.bits,
              inp.up.groupSize == inp.gate.groupSize, inp.up.groupSize == inp.down.groupSize,
              inp.up.bits == 4 || inp.up.bits == 8, inp.up.groupSize == 32 || inp.up.groupSize == 64,
              let upW = uP["weight"], let upS = uP["scales"], let upB = uP["biases"],
              let gateW = gP["weight"], let gateS = gP["scales"], let gateB = gP["biases"],
              let downW = dP["weight"], let downS = dP["scales"], let downB = dP["biases"],
              [upW, gateW, downW].allSatisfy({ $0.ndim == 3 && $0.dtype == .uint32 }),
              [upS, gateS, downS, upB, gateB, downB].allSatisfy({ $0.ndim == 3 && $0.dtype == upS.dtype }),
              supported.contains(upS.dtype)
        else { return nil }
        let modelDim = inp.x.dim(-1)
        let batch = inp.x.size / max(1, modelDim)
        let (numExperts, hiddenDim, elemsPerWord) = (inp.routerWeight.dim(0), upS.dim(1), 32 / inp.up.bits)
        let gs = inp.up.groupSize
        guard fitsThreadgroupLimits(batch: batch, modelDim: modelDim, hiddenDim: hiddenDim, numExperts: numExperts, topK: inp.topK),
              modelDim.isMultiple(of: gs), hiddenDim.isMultiple(of: gs),
              inp.routerWeight.shape == [numExperts, modelDim],
              upW.shape == [numExperts, hiddenDim, modelDim / elemsPerWord],
              gateW.shape == [numExperts, hiddenDim, modelDim / elemsPerWord],
              downW.shape == [numExperts, modelDim, hiddenDim / elemsPerWord],
              [upS, gateS, upB, gateB].allSatisfy({ $0.shape == [numExperts, hiddenDim, modelDim / gs] }),
              [downS, downB].allSatisfy({ $0.shape == [numExperts, modelDim, hiddenDim / gs] })
        else { return nil }
        return Qwen4QAffineResolved(
            batch: batch, modelDim: modelDim, hiddenDim: hiddenDim, numExperts: numExperts,
            upW: upW, upS: upS, upB: upB, gateW: gateW, gateS: gateS, gateB: gateB,
            downW: downW, downS: downS, downB: downB
        )
    }

    private static func validateQAffineShared(_ inp: Qwen4MegaMoEQAffineInputs, resolved r: Qwen4QAffineResolved) -> (hasShared: Bool, hasShGate: Bool)? {
        guard let so = inp.sharedOut else {
            if inp.sharedGate != nil {
                recordFallback("invalid_shared_gate")
                return nil
            }
            return (false, false)
        }
        guard so.ndim >= 2, so.dim(-1) == r.modelDim, so.size == r.batch * r.modelDim, supported.contains(so.dtype) else {
            recordFallback("invalid_shared_out")
            return nil
        }
        guard let sg = inp.sharedGate else { return (true, false) }
        guard sg.ndim >= 1, sg.size == r.batch, supported.contains(sg.dtype) else {
            recordFallback("invalid_shared_gate")
            return nil
        }
        return (true, true)
    }

    package static func runQAffine(_ inp: Qwen4MegaMoEQAffineInputs) -> MLXArray? {
        guard let r = resolvedQAffine(inp) else {
            recordFallback(Device.defaultDevice() == .gpu ? "invalid_qaffine_shapes" : "cpu_device")
            return nil
        }
        guard let sh = validateQAffineShared(inp, resolved: r) else { return nil }
        let out = dispatchQAffineStages(inp, resolved: r, hasShared: sh.hasShared, hasShGate: sh.hasShGate)
        recordQAffineHit()
        return out.reshaped(inp.x.shape)
    }

    private static func dispatchQAffineStages(
        _ inp: Qwen4MegaMoEQAffineInputs, resolved r: Qwen4QAffineResolved, hasShared: Bool, hasShGate: Bool
    ) -> MLXArray {
        let x2d = contiguous(inp.x.reshaped(r.batch, r.modelDim))
        let routed = routeExperts(x2d: x2d, routerWeight: inp.routerWeight, topK: inp.topK, normTopkProb: inp.normTopkProb)
        let pairs = r.batch * inp.topK
        let idsFlat = contiguous(routed.indices.reshaped(pairs))
        let scoresFlat = contiguous(routed.weights.reshaped(pairs))
        let dummyT = MLXArray.zeros([8], dtype: inp.x.dtype)
        let params = MLXArray([
            UInt32(r.batch), UInt32(r.modelDim), UInt32(r.hiddenDim), UInt32(r.numExperts),
            UInt32(inp.topK), UInt32(hasShared ? 1 : 0), UInt32(hasShGate ? 1 : 0), 0,
        ])
        let act = qwen4MegaMoEQAffineGateUpActKernel(
            [
                x2d, idsFlat,
                contiguous(r.upW), contiguous(r.upS), contiguous(r.upB),
                contiguous(r.gateW), contiguous(r.gateS), contiguous(r.gateB), params,
            ],
            template: [("T", inp.x.dtype), ("BITS", inp.up.bits), ("GS", inp.up.groupSize)],
            grid: (32, ((r.hiddenDim + 7) / 8) * 4, pairs), threadGroup: (32, 4, 1),
            outputShapes: [[pairs, r.hiddenDim]], outputDTypes: [inp.x.dtype]
        )[0]
        return qwen4MegaMoEQAffineDownCombineKernel(
            [
                act, idsFlat, scoresFlat,
                contiguous(r.downW), contiguous(r.downS), contiguous(r.downB),
                hasShared ? contiguous(inp.sharedOut!.reshaped(r.batch, r.modelDim)) : dummyT,
                hasShGate ? contiguous(inp.sharedGate!.reshaped(r.batch)) : dummyT, params,
            ],
            template: [("T", inp.x.dtype), ("BITS", inp.up.bits), ("GS", inp.up.groupSize)],
            grid: (32, ((r.modelDim + 7) / 8) * 4, r.batch), threadGroup: (32, 4, 1),
            outputShapes: [[r.batch, r.modelDim]], outputDTypes: [inp.x.dtype]
        )[0]
    }
}

private let qwen4MegaMoEDenseGateUpActKernel = MLXFast.metalKernel(
    name: "qwen4_mega_moe_dense_gate_up_act",
    inputNames: ["x", "expert_ids", "up_w", "gate_w", "params"],
    outputNames: ["act"],
    source: Qwen4MegaMoEMSL.denseGateUpActSource,
    header: Qwen4MegaMoEMSL.header
)

private let qwen4MegaMoEDenseDownCombineKernel = MLXFast.metalKernel(
    name: "qwen4_mega_moe_dense_down_combine",
    inputNames: ["act", "expert_ids", "expert_scores", "down_w", "sh_out", "sh_gate", "params"],
    outputNames: ["out"],
    source: Qwen4MegaMoEMSL.denseDownCombineSource,
    header: Qwen4MegaMoEMSL.header
)

private let qwen4MegaMoEQAffineGateUpActKernel = MLXFast.metalKernel(
    name: "qwen4_mega_moe_qaffine_gate_up_act",
    inputNames: ["x", "expert_ids", "up_w", "up_s", "up_b", "gate_w", "gate_s", "gate_b", "params"],
    outputNames: ["act"],
    source: Qwen4MegaMoEMSL.qAffineGateUpActSource,
    header: Qwen4MegaMoEMSL.header
)

private let qwen4MegaMoEQAffineDownCombineKernel = MLXFast.metalKernel(
    name: "qwen4_mega_moe_qaffine_down_combine",
    inputNames: ["act", "expert_ids", "expert_scores", "down_w", "down_s", "down_b", "sh_out", "sh_gate", "params"],
    outputNames: ["out"],
    source: Qwen4MegaMoEMSL.qAffineDownCombineSource,
    header: Qwen4MegaMoEMSL.header
)
