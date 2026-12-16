import BasaltCore
import Foundation
import MLX
import MLXNN

final class CacheAwareMaskBank {
    private struct Entry {
        let version: UInt64
        let numExperts: Int
        let includeSpeculative: Bool
        let array: MLXArray
    }

    private var entries: [Int: Entry] = [:]

    func invalidateAll() {
        entries.removeAll(keepingCapacity: true)
    }

    func mask(module: Int, table: ExpertSlotTable, numExperts: Int, includeSpeculative: Bool) -> MLXArray {
        let ver = table.mutationVersion
        if let existing = entries[module],
           existing.version == ver,
           existing.numExperts == numExperts,
           existing.includeSpeculative == includeSpeculative {
            return existing.array
        }
        var host = [Float](repeating: 0, count: max(1, numExperts))
        for expert in 0 ..< numExperts where table.contains(expert) {
            if includeSpeculative || !table.isSpeculative(expert) {
                host[expert] = 1.0
            }
        }
        let array = MLXArray(host, [host.count])
        entries[module] = Entry(
            version: ver,
            numExperts: numExperts,
            includeSpeculative: includeSpeculative,
            array: array
        )
        return array
    }
}

package enum CacheAwareLogitTransform {
    private static let tailMaskFloor: Float = -1e4

    package static func apply(
        rawLogits: MLXArray,
        warmMask: MLXArray,
        steering: ExpertRouteSteering
    ) -> MLXArray {
        guard steering.isActive, rawLogits.ndim >= 1 else { return rawLogits }
        let expectedExperts = rawLogits.dim(-1)
        let maskSlice = warmMask.dim(0) == expectedExperts ? warmMask : warmMask[0 ..< min(expectedExperts, warmMask.dim(0))]
        guard maskSlice.dim(0) == expectedExperts else { return rawLogits }

        var logits = rawLogits.asType(.float32)
        if let tailThreshold = steering.tailSkipThreshold, tailThreshold > 0 {
            let probs = MLX.softmax(logits, axis: -1, precise: true)
            let pMax = MLX.max(probs, axis: -1, keepDims: true)
            let keep = (maskSlice .> Float(0.5)) .|| (probs .>= Float(tailThreshold)) .|| (probs .>= pMax)
            logits = MLX.where(keep, logits, MLXArray(tailMaskFloor, dtype: .float32))
        }
        let bonus = steering.effectiveBonus
        if bonus > 0 {
            logits = logits + maskSlice * bonus
        }
        return logits.asType(rawLogits.dtype)
    }
}

final class CacheAwareRouterLinear: Linear, BasaltUntracedModuleMarker {
    let store: ExpertStore
    let group: Int

    init(wrapping original: Linear, store: ExpertStore, group: Int) {
        self.store = store
        self.group = group
        super.init(weight: original.weight, bias: original.bias)
        train(original.training)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let raw = super.callAsFunction(x)
        return store.applyCacheSteering(logits: raw, group: group)
    }
}

extension ExpertStore {
    func cacheSteeringState(group: Int) -> (mask: MLXArray, steering: ExpertRouteSteering)? {
        guard routingSteering.isActive, groups.indices.contains(group) else { return nil }
        let entry = groups[group].entry
        let numExperts = layouts[entry].numExperts
        let table = modules[entry].table
        guard table.capacity > 0, table.capacity < numExperts else { return nil }
        let mask = cacheMaskBank.mask(
            module: entry,
            table: table,
            numExperts: numExperts,
            includeSpeculative: routingSteering.prefetchSteeredRouting
        )
        routingSteeredSteps += 1
        return (mask, routingSteering)
    }

    func applyCacheSteering(logits: MLXArray, group: Int) -> MLXArray {
        guard let state = cacheSteeringState(group: group) else { return logits }
        return CacheAwareLogitTransform.apply(
            rawLogits: logits,
            warmMask: state.mask,
            steering: state.steering
        )
    }

    func applyRoutingSteering(_ steering: ExpertRouteSteering, in model: Module) throws(BasaltError) {
        routingSteering = steering
        routingSteeredSteps = 0
        cacheMaskBank.invalidateAll()
        if steering.prefetchSteeredRouting {
            nextLayerPrefetch = true
        }
        guard steering.isActive else { return }
        let moduleMap = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        var updates: [(String, Module)] = []
        for state in groups {
            let parts = state.parent.split(separator: ".")
            guard parts.count >= 2 else { continue }
            let moePath = parts.dropLast().joined(separator: ".")
            if let g4Gate = moduleMap["\(moePath).gate"] as? GigaChat4MoEGate {
                let groupIdx = state.group
                g4Gate.cacheSteeringHook = { [weak self] in
                    self?.cacheSteeringState(group: groupIdx)
                }
                continue
            }
            for suffix in ["\(moePath).gate", "\(moePath).gate.linear", "\(moePath).router.gate"] {
                guard let gate = moduleMap[suffix] else { continue }
                if let q = gate as? QuantizedLinear, !(q is CacheAwareQuantizedRouterLinear) {
                    updates.append((suffix, CacheAwareQuantizedRouterLinear(wrapping: q, store: self, group: state.group)))
                    break
                } else if let linear = gate as? Linear, !(linear is CacheAwareRouterLinear) {
                    updates.append((suffix, CacheAwareRouterLinear(wrapping: linear, store: self, group: state.group)))
                    break
                }
            }
        }
        if !updates.isEmpty {
            try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
        }
    }
}

final class CacheAwareQuantizedRouterLinear: QuantizedLinear, BasaltUntracedModuleMarker {
    let store: ExpertStore
    let group: Int

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let raw = super.callAsFunction(x)
        return store.applyCacheSteering(logits: raw, group: group)
    }

    init(wrapping original: QuantizedLinear, store: ExpertStore, group: Int) {
        self.store = store
        self.group = group
        super.init(
            weight: original.weight, bias: original.bias, scales: original.scales, biases: original.biases,
            groupSize: original.groupSize, bits: original.bits, mode: original.mode, globalScale: original.globalScale
        )
        train(original.training)
    }
}
