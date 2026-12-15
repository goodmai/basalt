import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct PVReallocationEntry: Sendable, Equatable {
    package var path: String
    package var layerIndex: Int
    package var currentBits: Int
    package var rows: Int
    package var cols: Int
    package var rawSensitivity: Double
    package var groupSize: Int = 64
    package var hasBiases: Bool = true

    package init(
        path: String,
        layerIndex: Int,
        currentBits: Int,
        rows: Int,
        cols: Int,
        rawSensitivity: Double
    ) {
        self.path = path
        self.layerIndex = layerIndex
        self.currentBits = currentBits
        self.rows = rows
        self.cols = cols
        self.rawSensitivity = rawSensitivity
    }
}

package struct PVReallocationConfig: Sendable, Equatable {
    package var reallocStep: Int?
    package var maxDeltaBits: Int = 1
    package var minBits: Int = 2
    package var maxBits: Int = 4
    package var evalBatchCount: Int = 4
    package var includeInputSigns: Bool = false

    package init(
        reallocStep: Int? = nil,
        maxDeltaBits: Int = 1,
        minBits: Int = 2,
        maxBits: Int = 4,
        evalBatchCount: Int = 4,
        includeInputSigns: Bool = false
    ) {
        self.reallocStep = reallocStep
        self.maxDeltaBits = max(0, maxDeltaBits)
        self.minBits = max(1, min(4, minBits))
        self.maxBits = max(self.minBits, min(4, maxBits))
        self.evalBatchCount = max(1, evalBatchCount)
        self.includeInputSigns = includeInputSigns
    }
}

package struct PVReallocationResult: Sendable, Equatable {
    package var updatedBitsByPath: [String: Int]
    package var baseBytes: Int64
    package var newBytes: Int64
    package var entriesChanged: Int
    package var totalEntries: Int
    package var layerProximalKLGaps: [Int: Double]
    package var layerAverageBitsBefore: [Int: Double]
    package var layerAverageBitsAfter: [Int: Double]
}

private struct ReallocatableModule {
    let path: String
    let layerIndex: Int
    let module: Module
    let bits: Int
    let groupSize: Int
    let rows: Int
    let cols: Int
    let hasBiases: Bool
    let isMACaQ: Bool
}

extension PVTuner {
    private struct ReallocCandidate {
        let density: Double
        let stepK: Int
        let entryIndex: Int
        let deltaBytes: Int
    }

    package static func trellisMSE(bits: Int) -> Double {
        switch bits {
        case 1: 0.255057
        case 2: 0.066477
        case 3: 0.017222
        case 4: 0.004469
        default: Foundation.pow(0.25, Double(max(1, bits)))
        }
    }

    package static func packedBytesForEntry(
        _ entry: PVReallocationEntry, bits: Int, includeInputSigns: Bool = false
    ) -> Int {
        let format: AccuracyFirstFormat = switch bits {
        case 1: .rtr1
        case 2: .rtr2
        case 3: .rtr3
        case 4: .rtr4
        default: .rtr4
        }
        var layout = AccuracyFirstPackingLayout(
            scaleBytesPerRow: 2, groupSize: entry.groupSize, hasBiases: entry.hasBiases,
            headerBytesPerMatrix: 0, rowAlignmentBytes: 4, tensorAlignmentBytes: 1)
        layout.includeInputSigns = includeInputSigns
        return layout.packedBytes(rows: entry.rows, cols: entry.cols, format: format)
    }

    package static func solveEqualByteReallocation(
        entries: [PVReallocationEntry],
        proximalKLGaps: [Int: Double],
        maxDeltaBits: Int = 1,
        minBits: Int = 1,
        maxBits: Int = 4,
        includeInputSigns: Bool = false
    ) -> (bitsByPath: [String: Int], baseBytes: Int64, newBytes: Int64, changedCount: Int) {
        guard !entries.isEmpty else { return ([:], 0, 0, 0) }
        let clampedGaps = normalizedProximalGaps(entries: entries, proximalKLGaps: proximalKLGaps)
        let normScores = layerNormalizedScores(entries: entries, clampedGaps: clampedGaps)
        let baseBytes = entries.reduce(Int64(0)) {
            $0 + Int64(packedBytesForEntry($1, bits: $1.currentBits, includeInputSigns: includeInputSigns))
        }
        var bounds: [(lo: Int, hi: Int)] = []
        var newBits: [Int] = []
        var usedBytes: Int64 = 0
        for entry in entries {
            let lo = max(minBits, maxDeltaBits > 0 ? entry.currentBits - maxDeltaBits : minBits)
            let hi = min(maxBits, maxDeltaBits > 0 ? entry.currentBits + maxDeltaBits : maxBits)
            let clampedLo = min(lo, hi)
            bounds.append((clampedLo, max(clampedLo, hi)))
            newBits.append(clampedLo)
            usedBytes += Int64(packedBytesForEntry(entry, bits: clampedLo, includeInputSigns: includeInputSigns))
        }
        let candidates = buildReallocCandidates(
            entries: entries, normScores: normScores, bounds: bounds, includeInputSigns: includeInputSigns)
        for cand in candidates where newBits[cand.entryIndex] == cand.stepK {
            let nextBytes = usedBytes + Int64(cand.deltaBytes)
            if nextBytes <= baseBytes {
                newBits[cand.entryIndex] += 1
                usedBytes = nextBytes
            }
        }
        var bitsByPath: [String: Int] = [:]
        var changed = 0
        for idx in 0 ..< entries.count {
            bitsByPath[entries[idx].path] = newBits[idx]
            if newBits[idx] != entries[idx].currentBits { changed += 1 }
        }
        return (bitsByPath, baseBytes, usedBytes, changed)
    }

    private static func normalizedProximalGaps(entries: [PVReallocationEntry], proximalKLGaps: [Int: Double]) -> [Int: Double] {
        let layers = Set(entries.map(\.layerIndex)).sorted()
        let posVals = layers.map { max(proximalKLGaps[$0] ?? 0.0, 0.0) }
        let meanGap = posVals.reduce(0.0, +) / Double(max(1, posVals.count))
        let floorVal = max(0.05 * meanGap, 1e-8)
        return Dictionary(uniqueKeysWithValues: layers.map { ($0, max(proximalKLGaps[$0] ?? 0.0, floorVal)) })
    }

    private static func layerNormalizedScores(entries: [PVReallocationEntry], clampedGaps: [Int: Double]) -> [Double] {
        var layerEst: [Int: Double] = [:]
        for entry in entries {
            layerEst[entry.layerIndex, default: 0.0] += max(0.0, entry.rawSensitivity) * trellisMSE(bits: entry.currentBits)
        }
        return entries.map { entry in
            let est = max(layerEst[entry.layerIndex] ?? 0.0, 1e-30)
            let gap = clampedGaps[entry.layerIndex] ?? 1e-8
            return max(0.0, entry.rawSensitivity) * (gap / est)
        }
    }

    private static func buildReallocCandidates(
        entries: [PVReallocationEntry], normScores: [Double], bounds: [(lo: Int, hi: Int)], includeInputSigns: Bool
    ) -> [ReallocCandidate] {
        var candidates: [ReallocCandidate] = []
        for idx in 0 ..< entries.count {
            let (lo, hi) = bounds[idx]
            guard lo < hi else { continue }
            for stepK in lo ..< hi {
                let b0 = packedBytesForEntry(entries[idx], bits: stepK, includeInputSigns: includeInputSigns)
                let b1 = packedBytesForEntry(entries[idx], bits: stepK + 1, includeInputSigns: includeInputSigns)
                let delta = b1 - b0
                let gain = normScores[idx] * (trellisMSE(bits: stepK) - trellisMSE(bits: stepK + 1))
                let density = delta > 0 ? gain / Double(delta) : Double.greatestFiniteMagnitude
                candidates.append(ReallocCandidate(density: density, stepK: stepK, entryIndex: idx, deltaBytes: delta))
            }
        }
        return candidates.sorted {
            if $0.density != $1.density { return $0.density > $1.density }
            if $0.stepK != $1.stepK { return $0.stepK < $1.stepK }
            return $0.entryIndex < $1.entryIndex
        }
    }
}

extension PVTuner {
    package static func measureProximalKLGaps(
        _ model: any LanguageModel,
        continuousWeightsByPath: [String: MLXArray],
        evalBatches: [PVTeacherBatch]
    ) throws -> (klAllStored: Double, layerGaps: [Int: Double]) {
        guard !evalBatches.isEmpty else { return (0, [:]) }
        let root = model as Module
        let modules = collectReallocatableModules(root).filter { continuousWeightsByPath[$0.path] != nil }
        let klAllStored = Double(meanKL(model, evalBatches))
        var layerGaps: [Int: Double] = [:]
        let byLayer = Dictionary(grouping: modules, by: \.layerIndex)
        for layerIdx in byLayer.keys.sorted() {
            let layerMods = byLayer[layerIdx] ?? []
            defer {
                for item in layerMods { try? swapModule(item.path, with: item.module, in: root) }
                root.invalidateCompiledTraces()
            }
            for item in layerMods {
                guard let wCont = continuousWeightsByPath[item.path] else { continue }
                let probe = makeContinuousProbe(for: item, denseWeight: wCont)
                try swapModule(item.path, with: probe, in: root)
            }
            root.invalidateCompiledTraces()
            let klCont = Double(meanKL(model, evalBatches))
            layerGaps[layerIdx] = klAllStored - klCont
        }
        return (klAllStored, layerGaps)
    }

    package static func reallocateModelEqualBytes(
        _ model: any LanguageModel,
        continuousWeightsByPath: [String: MLXArray]? = nil,
        train: [PVTeacherBatch],
        val: [PVTeacherBatch],
        config: PVReallocationConfig = PVReallocationConfig(),
        step: Int = 0
    ) throws -> PVReallocationResult {
        let root = model as Module
        let mods = collectReallocatableModules(root)
        guard !mods.isEmpty else {
            return PVReallocationResult(
                updatedBitsByPath: [:], baseBytes: 0, newBytes: 0, entriesChanged: 0, totalEntries: 0,
                layerProximalKLGaps: [:], layerAverageBitsBefore: [:], layerAverageBitsAfter: [:])
        }
        let contWeights = snapshotContinuousWeights(modules: mods, override: continuousWeightsByPath)
        let evalSlice = val.isEmpty ? Array(train.prefix(config.evalBatchCount)) : Array(val.prefix(config.evalBatchCount))
        let (_, gaps) = try measureProximalKLGaps(model, continuousWeightsByPath: contWeights, evalBatches: evalSlice)
        let sensitivities = try computeMatrixSensitivities(model, modules: mods, continuousWeights: contWeights, train: train, config: config)
        let entries = mods.map { m in
            var entry = PVReallocationEntry(
                path: m.path, layerIndex: m.layerIndex, currentBits: m.bits,
                rows: m.rows, cols: m.cols, rawSensitivity: sensitivities[m.path] ?? 1.0)
            entry.groupSize = m.groupSize
            entry.hasBiases = m.hasBiases
            return entry
        }
        let solved = solveEqualByteReallocation(
            entries: entries, proximalKLGaps: gaps, maxDeltaBits: config.maxDeltaBits,
            minBits: max(2, config.minBits), maxBits: min(4, config.maxBits), includeInputSigns: config.includeInputSigns)
        for item in mods {
            guard let targetBits = solved.bitsByPath[item.path], targetBits != item.bits,
                  let dense = contWeights[item.path] else { continue }
            if let repacked = requantizeModule(item, denseWeight: dense, targetBits: targetBits) {
                eval(repacked)
                try swapModule(item.path, with: repacked, in: root)
            }
        }
        root.invalidateCompiledTraces()
        Memory.clearCache()
        let beforeAvg = layerAverageBits(entries: entries, bitsLookup: { $0.currentBits })
        let afterAvg = layerAverageBits(entries: entries, bitsLookup: { solved.bitsByPath[$0.path] ?? $0.currentBits })
        return PVReallocationResult(
            updatedBitsByPath: solved.bitsByPath, baseBytes: solved.baseBytes, newBytes: solved.newBytes,
            entriesChanged: solved.changedCount, totalEntries: entries.count,
            layerProximalKLGaps: gaps, layerAverageBitsBefore: beforeAvg, layerAverageBitsAfter: afterAvg)
    }

    package static func tuneWithReallocation(
        _ model: any LanguageModel,
        continuousWeightsByPath: [String: MLXArray]? = nil,
        train: [PVTeacherBatch],
        val: [PVTeacherBatch],
        config: PVTuneConfig,
        reallocConfig: PVReallocationConfig
    ) throws -> (summary: PVTuneSummary, reallocation: PVReallocationResult?) {
        let state = ReallocTuneInput(
            train: train, val: val, config: config, reallocConfig: reallocConfig,
            continuousWeights: continuousWeightsByPath, startClock: ContinuousClock.now)
        let root = model as Module
        let reversed = Array(Set(root.namedModules().compactMap { textBlockIndex($0.0) }).sorted().reversed())
        let stepSize = max(1, config.groupSizeBlocks)
        var groups = stride(from: 0, to: reversed.count, by: stepSize).map {
            Array(reversed[$0 ..< min(reversed.count, $0 + stepSize)])
        }
        if let cap = config.maxLayerGroups { groups = Array(groups.prefix(cap)) }
        var progress = ReallocTuneProgress(
            trainBefore: meanKL(model, Array(train.prefix(4))), valBefore: meanKL(model, val),
            totalUpdated: 0, completed: 0, reallocResult: nil)
        var processedBlocks: Set<Int> = []
        var blocksToRetune: Set<Int> = []
        defer { root.freeze(); root.train(false); MLXInferenceEngine.settle(root) }
        for (groupIdx, blockGroup) in groups.enumerated() {
            try Task.checkCancellation()
            let blockSet = Set(blockGroup)
            progress.totalUpdated += try runDiscreteGroup(model, blocks: blockSet, train: train, val: val, stepSeed: groupIdx + 1, config: config)
            try runContinuousGroup(model, blocks: blockSet, train: train, val: val, stepSeed: groupIdx + 1, config: config)
            processedBlocks.formUnion(blockSet)
            progress.completed += 1
            if let trigger = reallocConfig.reallocStep, trigger == groupIdx + 1, progress.reallocResult == nil {
                progress.reallocResult = try reallocateModelEqualBytes(
                    model, continuousWeightsByPath: continuousWeightsByPath,
                    train: train, val: val, config: reallocConfig, step: trigger)
                blocksToRetune = processedBlocks
            }
            Memory.clearCache()
        }
        if let trigger = reallocConfig.reallocStep, progress.reallocResult == nil, trigger > 0 {
            progress.reallocResult = try reallocateModelEqualBytes(
                model, continuousWeightsByPath: continuousWeightsByPath,
                train: train, val: val, config: reallocConfig, step: trigger)
            blocksToRetune = processedBlocks
        }
        progress.totalUpdated += try polishAfterReallocation(
            model, allBlocks: Set(reversed), retuneBlocks: blocksToRetune, completed: progress.completed, input: state)
        return (buildReallocTuneSummary(model: model, input: state, progress: progress), progress.reallocResult)
    }
}

extension PVTuner {
    private struct ReallocTuneInput {
        let train: [PVTeacherBatch]
        let val: [PVTeacherBatch]
        let config: PVTuneConfig
        let reallocConfig: PVReallocationConfig
        let continuousWeights: [String: MLXArray]?
        let startClock: ContinuousClock.Instant
    }

    private struct ReallocTuneProgress {
        let trainBefore: Float
        let valBefore: Float
        var totalUpdated: Int
        var completed: Int
        var reallocResult: PVReallocationResult?
    }

    private static func polishAfterReallocation(
        _ model: any LanguageModel, allBlocks: Set<Int>, retuneBlocks: Set<Int>,
        completed: Int, input: ReallocTuneInput
    ) throws -> Int {
        var extraUpdated = 0
        if !retuneBlocks.isEmpty {
            extraUpdated += try runDiscreteGroup(
                model, blocks: retuneBlocks, train: input.train, val: input.val, stepSeed: completed + 1, config: input.config)
            try runContinuousGroup(
                model, blocks: retuneBlocks, train: input.train, val: input.val, stepSeed: completed + 1, config: input.config)
        }
        if input.config.globalContinuousSteps > 0, !allBlocks.isEmpty {
            try runContinuousGroup(
                model, blocks: allBlocks, train: input.train, val: input.val, stepSeed: completed + 2, config: input.config)
        }
        return extraUpdated
    }

    private static func buildReallocTuneSummary(
        model: any LanguageModel, input: ReallocTuneInput, progress: ReallocTuneProgress
    ) -> PVTuneSummary {
        let trainAfter = meanKL(model, Array(input.train.prefix(4)))
        let valAfter = meanKL(model, input.val)
        let elapsed = ContinuousClock.now - input.startClock
        let secs = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        return PVTuneSummary(
            trainKLBefore: progress.trainBefore, trainKLAfter: trainAfter.isFinite ? trainAfter : progress.trainBefore,
            valKLBefore: progress.valBefore, valKLAfter: valAfter.isFinite ? valAfter : progress.valBefore,
            totalUpdatedCodes: progress.totalUpdated, completedGroups: progress.completed, wallSeconds: secs,
            teacherTokens: (input.train.count + input.val.count) * (input.train.first?.seqLen ?? 0))
    }
}

extension PVTuner {
    private static func collectReallocatableModules(_ root: Module) -> [ReallocatableModule] {
        var items: [ReallocatableModule] = []
        for (path, mod) in root.namedModules() {
            guard let layerIdx = textBlockIndex(path), !MACaQRefiner.isExcludedTargetPath(path) else { continue }
            if let mac = mod as? MACaQQuantizedLinear, mac.levels == nil, mac.codebook == nil,
               mac.mode == .affine, (2 ... 4).contains(mac.bits) {
                let cols = mac.weight.dim(1) * 32 / mac.bits
                guard cols.isMultiple(of: mac.groupSize), cols.isMultiple(of: mac.hadamardBlock) else { continue }
                items.append(ReallocatableModule(
                    path: path, layerIndex: layerIdx, module: mac, bits: mac.bits,
                    groupSize: mac.groupSize, rows: mac.weight.dim(0), cols: cols, hasBiases: mac.biases != nil, isMACaQ: true))
            } else if let ql = mod as? QuantizedLinear, type(of: ql) == QuantizedLinear.self,
                      ql.globalScale == nil, ql.mode == .affine, (2 ... 4).contains(ql.bits) {
                let cols = ql.weight.dim(1) * 32 / ql.bits
                guard cols.isMultiple(of: ql.groupSize) else { continue }
                items.append(ReallocatableModule(
                    path: path, layerIndex: layerIdx, module: ql, bits: ql.bits,
                    groupSize: ql.groupSize, rows: ql.weight.dim(0), cols: cols, hasBiases: ql.biases != nil, isMACaQ: false))
            }
        }
        return items
    }

    private static func snapshotContinuousWeights(
        modules: [ReallocatableModule], override: [String: MLXArray]?
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for item in modules {
            if let given = override?[item.path] {
                let cloned = (given + MLXArray(0, dtype: given.dtype)).asType(.float32)
                eval(cloned)
                out[item.path] = cloned
            } else if let ql = item.module as? QuantizedLinear {
                let dense = dequantized(
                    ql.weight, scales: ql.scales, biases: ql.biases,
                    groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode, dtype: .float32)
                eval(dense)
                out[item.path] = dense
            }
        }
        return out
    }

    private static func makeContinuousProbe(for item: ReallocatableModule, denseWeight: MLXArray) -> Module {
        if let mac = item.module as? MACaQQuantizedLinear {
            return PVMACaQDenseLinear(
                denseRot: denseWeight, bias: mac.bias, preScale: mac.preScale,
                hadamardBlock: mac.hadamardBlock, rowScale: mac.rowScale)
        }
        let bias = (item.module as? QuantizedLinear)?.bias
        return Linear(weight: denseWeight, bias: bias)
    }

    private static func computeMatrixSensitivities(
        _ model: any LanguageModel, modules: [ReallocatableModule],
        continuousWeights: [String: MLXArray], train: [PVTeacherBatch], config: PVReallocationConfig
    ) throws -> [String: Double] {
        guard !train.isEmpty else {
            return Dictionary(uniqueKeysWithValues: modules.map { ($0.path, Double($0.rows * $0.cols)) })
        }
        let targets = modules.compactMap { item -> PVQuantTarget? in
            guard let ql = item.module as? QuantizedLinear else { return nil }
            return PVQuantTarget(
                path: item.path, module: item.module, packedWeight: ql.weight, scales: ql.scales,
                biases: ql.biases, bias: ql.bias, spec: PVCodeGrid.Spec(groupSize: item.groupSize, bits: item.bits, mode: .affine),
                isSwitch: false, elementCount: item.rows * item.cols,
                macaqPreScale: (item.module as? MACaQQuantizedLinear)?.preScale,
                macaqBlock: (item.module as? MACaQQuantizedLinear)?.hadamardBlock)
        }
        let slice = Array(train.prefix(config.evalBatchCount))
        let chunks = chunkTargets(targets, budget: 100_000_000)
        var scores: [String: Double] = [:]
        for chunk in chunks {
            let minBlock = chunk.map { textBlockIndex($0.path) ?? 0 }.min() ?? 0
            let grads = try denseGradients(model, chunk: chunk, minBlock: minBlock, batches: slice)
            for t in chunk {
                guard let g = grads[t.path], let w = continuousWeights[t.path] else { continue }
                let energy = (g * w).square().sum()
                eval(energy)
                scores[t.path] = max(1e-12, Double(energy.item(Float.self)))
            }
        }
        return scores
    }

    private static func requantizeModule(_ item: ReallocatableModule, denseWeight: MLXArray, targetBits: Int) -> Module? {
        guard item.cols.isMultiple(of: item.groupSize) else { return nil }
        if let mac = item.module as? MACaQQuantizedLinear {
            guard item.cols.isMultiple(of: mac.hadamardBlock) else { return nil }
            let scaleDT = mac.scales.dtype.isFloatingPoint ? mac.scales.dtype : .bfloat16
            let q = MLX.quantized(denseWeight.asType(scaleDT), groupSize: item.groupSize, bits: targetBits, mode: .affine)
            var spec = MACaQLayerSpec(bits: targetBits, groupSize: item.groupSize, mode: .affine, hadamardBlock: mac.hadamardBlock)
            spec.scaleDType = "\(q.scales.dtype)"
            spec.hasBias = mac.bias != nil
            return MACaQQuantizedLinear(
                packed: MACaQPackedWeights(weight: q.wq, scales: q.scales, biases: q.biases),
                bias: mac.bias, preScale: mac.preScale + MLXArray(0, dtype: mac.preScale.dtype),
                spec: spec, rowScale: mac.rowScale.map { $0 + MLXArray(0, dtype: $0.dtype) })
        }
        guard let ql = item.module as? QuantizedLinear else { return nil }
        let scaleDT = ql.scales.dtype.isFloatingPoint ? ql.scales.dtype : .bfloat16
        return QuantizedLinear(weight: denseWeight.asType(scaleDT), bias: ql.bias, groupSize: item.groupSize, bits: targetBits, mode: .affine)
    }

    private static func layerAverageBits(entries: [PVReallocationEntry], bitsLookup: (PVReallocationEntry) -> Int) -> [Int: Double] {
        var weightedSum: [Int: Double] = [:]
        var weightCount: [Int: Double] = [:]
        for entry in entries {
            let w = Double(entry.rows * entry.cols)
            weightedSum[entry.layerIndex, default: 0.0] += Double(bitsLookup(entry)) * w
            weightCount[entry.layerIndex, default: 0.0] += w
        }
        return Dictionary(uniqueKeysWithValues: weightedSum.keys.map { li in
            (li, (weightedSum[li] ?? 0.0) / max(1.0, weightCount[li] ?? 1.0))
        })
    }
}
