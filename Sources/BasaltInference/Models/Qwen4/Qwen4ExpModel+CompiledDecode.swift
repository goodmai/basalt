import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class Qwen4CompiledDecodeTrace: CompiledTraceInvalidating {
    private var gdnStep: (([MLXArray]) -> [MLXArray])?
    private var qsaPostStep: (([MLXArray]) -> [MLXArray])?
    weak var nextVerifyGate: Linear?

    package init() {}

    package func invalidate() {
        gdnStep = nil
        qsaPostStep = nil
    }

    func gdnCompiled(build: () -> (([MLXArray]) -> [MLXArray])?) -> (([MLXArray]) -> [MLXArray])? {
        if let gdnStep { return gdnStep }
        guard let built = build() else { return nil }
        gdnStep = built
        return built
    }

    func qsaPostCompiled(build: () -> (([MLXArray]) -> [MLXArray])?) -> (([MLXArray]) -> [MLXArray])? {
        if let qsaPostStep { return qsaPostStep }
        guard let built = build() else { return nil }
        qsaPostStep = built
        return built
    }
}

package struct Qwen4ExpertViewsTriple {
    let up: Qwen4ExpertProjView
    let gate: Qwen4ExpertProjView
    let down: Qwen4ExpertProjView

    func appendArgs(into out: inout [MLXArray]) -> Bool {
        guard let upB = up.packed.biases,
              let gateB = gate.packed.biases,
              let downB = down.packed.biases
        else { return false }
        out.append(contentsOf: [
            up.slotMap, up.preScale, up.packed.weight, up.packed.scales, upB,
            gate.slotMap, gate.preScale, gate.packed.weight, gate.packed.scales, gateB,
            down.slotMap, down.preScale, down.packed.weight, down.packed.scales, downB,
        ])
        return true
    }

    static func unpack(from args: [MLXArray], start: Int) -> Qwen4ExpertViewsTriple {
        let up = Qwen4ExpertProjView(
            slotMap: args[start],
            preScale: args[start + 1],
            packed: MACaQPackedWeights(weight: args[start + 2], scales: args[start + 3], biases: args[start + 4])
        )
        let gate = Qwen4ExpertProjView(
            slotMap: args[start + 5],
            preScale: args[start + 6],
            packed: MACaQPackedWeights(weight: args[start + 7], scales: args[start + 8], biases: args[start + 9])
        )
        let down = Qwen4ExpertProjView(
            slotMap: args[start + 10],
            preScale: args[start + 11],
            packed: MACaQPackedWeights(weight: args[start + 12], scales: args[start + 13], biases: args[start + 14])
        )
        return Qwen4ExpertViewsTriple(up: up, gate: gate, down: down)
    }
}

extension Qwen4ExpDecoderLayer {
    func runCompiledGDNStep(
        current: MLXArray,
        gdnCache: Qwen4GDNCache,
        moe: Qwen4ExpSparseMoeBlock,
        views: Qwen4ExpertViewsTriple
    ) -> (hyper: MLXArray, routed: MLXArray, missed: MLXArray)? {
        guard let linearAttn,
              let convState = gdnCache[0],
              let recState = gdnCache[1]
        else { return nil }
        guard let step = compiledDecode.gdnCompiled(build: {
            buildCompiledGDNStep(linearAttn: linearAttn, moe: moe)
        }) else { return nil }
        var args: [MLXArray] = [current, convState, recState]
        args.reserveCapacity(18)
        guard views.appendArgs(into: &args) else { return nil }
        let out = step(args)
        guard out.count == 5 else { return nil }
        if !gdnCache.hasCheckpoints {
            gdnCache.resetCheckpoints(savingCurrent: true)
        }
        gdnCache[0] = out[1]
        gdnCache[1] = out[2]
        gdnCache.advance(1)
        gdnCache.pushCheckpoint()
        return (out[0], out[3], out[4])
    }

    func runCompiledQSAPostStep(
        current: MLXArray,
        attnOut: MLXArray,
        rawInjection: MLXArray,
        moe: Qwen4ExpSparseMoeBlock,
        views: Qwen4ExpertViewsTriple
    ) -> (hyper: MLXArray, routed: MLXArray, missed: MLXArray)? {
        guard let step = compiledDecode.qsaPostCompiled(build: {
            buildCompiledQSAPostStep(moe: moe)
        }) else { return nil }
        var args: [MLXArray] = [current, attnOut, rawInjection]
        args.reserveCapacity(18)
        guard views.appendArgs(into: &args) else { return nil }
        let out = step(args)
        guard out.count == 3 else { return nil }
        return (out[0], out[1], out[2])
    }

    private func buildCompiledGDNStep(
        linearAttn: Qwen4GatedDeltaNet,
        moe: Qwen4ExpSparseMoeBlock
    ) -> (([MLXArray]) -> [MLXArray])? {
        var mods: [Module] = [attnHyperConnection, linearAttn, mlpHyperConnection, moe.gate]
        if let sh = moe.sharedExpert { mods.append(sh) }
        if let shg = moe.sharedExpertGate { mods.append(shg) }
        guard !Self.hasUntraced(mods) else { return nil }
        let weights = mods.flatMap { $0.innerState() }
        return MLX.compile(inputs: [weights]) { [unowned self, unowned linearAttn, unowned moe] args in
            let current = args[0]
            let attnMix = self.attnHyperConnection.mixRawInjection(current)
            guard let gdn = linearAttn.compiledSingleTokenStep(attnMix.mixed, convState: args[1], recState: args[2]),
                  let rawAttnInj = attnMix.rawInjection
            else { return [] }
            let afterAttn = Qwen4GatedResidual.combineRaw(
                hyperInput: current, sublayerOutput: gdn.out, rawInjection: rawAttnInj, hcCount: self.hcCount
            )
            let mlpMix = self.mlpHyperConnection.mixRawInjection(afterAttn)
            let views = Qwen4ExpertViewsTriple.unpack(from: args, start: 3)
            guard let rawMlpInj = mlpMix.rawInjection,
                  let moeOut = moe.optimisticMoEPure(mlpMix.mixed, views: views)
            else { return [] }
            let nextHyper = Qwen4GatedResidual.combineRaw(
                hyperInput: afterAttn, sublayerOutput: moeOut.out, rawInjection: rawMlpInj, hcCount: self.hcCount
            )
            return [nextHyper, gdn.nextConv, gdn.nextRec, moeOut.routed, moeOut.missed]
        }
    }

    private func buildCompiledQSAPostStep(
        moe: Qwen4ExpSparseMoeBlock
    ) -> (([MLXArray]) -> [MLXArray])? {
        var mods: [Module] = [mlpHyperConnection, moe.gate]
        if let sh = moe.sharedExpert { mods.append(sh) }
        if let shg = moe.sharedExpertGate { mods.append(shg) }
        guard !Self.hasUntraced(mods) else { return nil }
        let weights = mods.flatMap { $0.innerState() }
        return MLX.compile(inputs: [weights]) { [unowned self, unowned moe] args in
            let afterAttn = Qwen4GatedResidual.combineRaw(
                hyperInput: args[0], sublayerOutput: args[1], rawInjection: args[2], hcCount: self.hcCount
            )
            let mlpMix = self.mlpHyperConnection.mixRawInjection(afterAttn)
            let views = Qwen4ExpertViewsTriple.unpack(from: args, start: 3)
            guard let rawMlpInj = mlpMix.rawInjection,
                  let moeOut = moe.optimisticMoEPure(mlpMix.mixed, views: views)
            else { return [] }
            let nextHyper = Qwen4GatedResidual.combineRaw(
                hyperInput: afterAttn, sublayerOutput: moeOut.out, rawInjection: rawMlpInj, hcCount: self.hcCount
            )
            return [nextHyper, moeOut.routed, moeOut.missed]
        }
    }

    private static func hasUntraced(_ modules: [Module]) -> Bool {
        modules.contains { mod in
            mod.namedModules().contains { $0.1 is UntracedModule }
        }
    }
}
