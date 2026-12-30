import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct MuseGlimmerQKVGateLinears {
    package let query: Linear
    package let key: Linear
    package let value: Linear
    package let gate: Linear

    package var asArray: [Linear] { [query, key, value, gate] }
}

package final class MuseGlimmerFusedLinearGroup: CompiledTraceInvalidating {
    private enum Mode {
        case unprepared
        case preparing
        case quantized(module: QuantizedLinear, splits: [Int])
        case gguf(module: GGUFLinear, splits: [Int])
        case dense(module: Linear, splits: [Int])
        case sharedWHT(anchor: Int, sharedMask: [Bool])
        case polymorphic
    }

    package static let defaultMaxStackedBytes = 8 * 1024 * 1024
    package static let defaultMaxFusedRows = 16

    private var mode: Mode = .unprepared

    package init() {}

    private var fusedProjection: (module: Linear, splits: [Int])? {
        switch mode {
        case .quantized(let module, let splits): (module, splits)
        case .gguf(let module, let splits): (module, splits)
        case .dense(let module, let splits): (module, splits)
        case .unprepared, .preparing, .sharedWHT, .polymorphic: nil
        }
    }

    package var traceState: [Module] {
        fusedProjection.map { [$0.module] } ?? []
    }

    package func invalidateFusedCache() {
        if case .preparing = mode { return }
        mode = .unprepared
    }

    package func invalidate() { invalidateFusedCache() }

    @discardableResult
    package func prepare(
        _ linears: [Linear],
        maxStackedBytes: Int = defaultMaxStackedBytes,
        installViews: (([Linear]) -> Void)? = nil
    ) -> Bool {
        guard case .unprepared = mode else { return false }
        guard linears.count >= 2 else {
            mode = .polymorphic
            return false
        }
        if let shared = Self.detectSharedWHT(linears) {
            mode = .sharedWHT(anchor: shared.anchor, sharedMask: shared.mask)
            return false
        }
        let shareViews = installViews != nil
        if let packed = Self.tryBuildQuantized(linears, maxStackedBytes: maxStackedBytes, allowViewSharing: shareViews) {
            return commitPacked(.quantized(module: packed.fused, splits: packed.splits), views: packed.views, installViews: installViews)
        }
        if let packed = Self.tryBuildGGUF(linears, maxStackedBytes: maxStackedBytes, allowViewSharing: shareViews) {
            return commitPacked(.gguf(module: packed.fused, splits: packed.splits), views: packed.views, installViews: installViews)
        }
        if let packed = Self.tryBuildDense(linears, maxStackedBytes: maxStackedBytes, allowViewSharing: shareViews) {
            return commitPacked(.dense(module: packed.fused, splits: packed.splits), views: packed.views, installViews: installViews)
        }
        mode = .polymorphic
        return false
    }

    package func project(
        _ x: MLXArray,
        linears: [Linear],
        training: Bool,
        maxFusedRows: Int = defaultMaxFusedRows
    ) -> [MLXArray] {
        guard !training else { return linears.map { $0(x) } }
        if case .unprepared = mode { _ = prepare(linears) }
        guard x.ndim > 0, x.dim(-1) > 0, x.size > 0 else { return linears.map { $0(x) } }
        if let fused = fusedProjection {
            let rows = x.size / x.dim(-1)
            guard rows >= 1, rows <= maxFusedRows else { return linears.map { $0(x) } }
            return split(fused.module(x), indices: fused.splits, axis: -1)
        }
        if case .sharedWHT(let anchor, let sharedMask) = mode {
            return projectSharedWHT(x, linears: linears, anchor: anchor, sharedMask: sharedMask)
        }
        return linears.map { $0(x) }
    }

    private func commitPacked(_ newMode: Mode, views: [Linear]?, installViews: (([Linear]) -> Void)?) -> Bool {
        if let views, let installViews {
            mode = .preparing
            installViews(views)
            mode = newMode
            return true
        }
        mode = newMode
        return false
    }

    private func projectSharedWHT(
        _ x: MLXArray,
        linears: [Linear],
        anchor: Int,
        sharedMask: [Bool]
    ) -> [MLXArray] {
        guard anchor < linears.count,
              sharedMask.count == linears.count,
              let rotated = MuseGlimmerMACaQSupport.sharedWHTInput(x, like: linears[anchor])
        else { return linears.map { $0(x) } }
        return linears.indices.map { idx in
            sharedMask[idx]
                ? MuseGlimmerMACaQSupport.projectRotated(rotated, using: linears[idx])
                : linears[idx](x)
        }
    }
}

extension MuseGlimmerFusedLinearGroup {
    private static func detectSharedWHT(_ linears: [Linear]) -> (anchor: Int, mask: [Bool])? {
        for i in 0 ..< (linears.count - 1) {
            var mask = Array(repeating: false, count: linears.count)
            mask[i] = true
            var count = 1
            for j in (i + 1) ..< linears.count where MuseGlimmerMACaQSupport.canShareWHT(linears[i], linears[j]) {
                mask[j] = true
                count += 1
            }
            if count >= 2 { return (i, mask) }
        }
        return nil
    }

    private static func tryBuildQuantized(
        _ linears: [Linear],
        maxStackedBytes: Int,
        allowViewSharing: Bool
    ) -> (fused: QuantizedLinear, splits: [Int], views: [Linear]?)? {
        let qlType = ObjectIdentifier(QuantizedLinear.self)
        guard linears.allSatisfy({ ObjectIdentifier(type(of: $0)) == qlType && $0.bias == nil }) else { return nil }
        let items = linears.compactMap { $0 as? QuantizedLinear }
        guard items.count == linears.count, isHomogeneousQuantized(items) else { return nil }
        let first = items[0]
        if !allowViewSharing {
            let bytes = items.reduce(0) { $0 + $1.weight.nbytes + $1.scales.nbytes + ($1.biases?.nbytes ?? 0) }
            guard bytes <= maxStackedBytes else { return nil }
        }
        let weight = concatenated(items.map(\.weight), axis: 0)
        let scales = concatenated(items.map(\.scales), axis: 0)
        let biases = first.biases != nil ? concatenated(items.compactMap(\.biases), axis: 0) : nil
        if let biases { eval(weight, scales, biases) } else { eval(weight, scales) }
        let fused = QuantizedLinear(
            weight: weight, bias: nil, scales: scales, biases: biases,
            groupSize: first.groupSize, bits: first.bits, mode: first.mode
        )
        fused.freeze()
        fused.train(false)
        let views: [Linear]? = allowViewSharing
            ? buildQuantizedViews(items: items, weight: weight, scales: scales, biases: biases)
            : nil
        return (fused, cumulativeSplits(items.map { $0.weight.dim(0) }), views)
    }

    private static func isHomogeneousQuantized(_ items: [QuantizedLinear]) -> Bool {
        guard let first = items.first, first.globalScale == nil, first.weight.ndim == 2 else { return false }
        let hasBiases = first.biases != nil
        return items.allSatisfy {
            $0.globalScale == nil && $0.weight.ndim == 2
                && $0.groupSize == first.groupSize && $0.bits == first.bits && $0.mode == first.mode
                && $0.weight.dim(1) == first.weight.dim(1) && $0.scales.dtype == first.scales.dtype
                && ($0.biases != nil) == hasBiases && $0.biases?.dtype == first.biases?.dtype
        }
    }

    private static func buildQuantizedViews(
        items: [QuantizedLinear],
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?
    ) -> [Linear] {
        var views: [Linear] = []
        views.reserveCapacity(items.count)
        var slices: [MLXArray] = []
        slices.reserveCapacity(items.count * (biases != nil ? 3 : 2))
        var cursor = 0
        for item in items {
            let end = cursor + item.weight.dim(0)
            let viewWeight = weight[cursor ..< end, 0...]
            let viewScales = scales[cursor ..< end, 0...]
            let viewBiases = biases.map { $0[cursor ..< end, 0...] }
            let view = QuantizedLinear(
                weight: viewWeight, bias: nil,
                scales: viewScales, biases: viewBiases,
                groupSize: item.groupSize, bits: item.bits, mode: item.mode
            )
            view.freeze()
            view.train(item.training)
            views.append(view)
            slices.append(viewWeight)
            slices.append(viewScales)
            if let viewBiases { slices.append(viewBiases) }
            cursor = end
        }
        eval(slices)
        return views
    }

    private static func tryBuildDense(
        _ linears: [Linear],
        maxStackedBytes: Int,
        allowViewSharing: Bool
    ) -> (fused: Linear, splits: [Int], views: [Linear]?)? {
        let linType = ObjectIdentifier(Linear.self)
        guard let first = linears.first, first.weight.ndim == 2 else { return nil }
        guard linears.allSatisfy({
            ObjectIdentifier(type(of: $0)) == linType && $0.bias == nil
                && $0.weight.ndim == 2 && $0.weight.dtype == first.weight.dtype
                && $0.weight.dim(1) == first.weight.dim(1)
        }) else { return nil }
        if !allowViewSharing {
            guard linears.reduce(0, { $0 + $1.weight.nbytes }) <= maxStackedBytes else { return nil }
        }
        let weight = concatenated(linears.map(\.weight), axis: 0)
        eval(weight)
        let fused = Linear(weight: weight, bias: nil)
        fused.freeze()
        fused.train(false)
        let views: [Linear]? = allowViewSharing ? buildDenseViews(linears: linears, weight: weight) : nil
        return (fused, cumulativeSplits(linears.map { $0.weight.dim(0) }), views)
    }

    private static func buildDenseViews(linears: [Linear], weight: MLXArray) -> [Linear] {
        var views: [Linear] = []
        views.reserveCapacity(linears.count)
        var slices: [MLXArray] = []
        slices.reserveCapacity(linears.count)
        var cursor = 0
        for item in linears {
            let end = cursor + item.weight.dim(0)
            let slice = weight[cursor ..< end, 0...]
            let view = Linear(weight: slice, bias: nil)
            view.train(item.training)
            views.append(view)
            slices.append(slice)
            cursor = end
        }
        eval(slices)
        return views
    }

    private static func cumulativeSplits(_ widths: [Int]) -> [Int] {
        var splits: [Int] = []
        splits.reserveCapacity(max(0, widths.count - 1))
        var running = 0
        for width in widths.dropLast() {
            running += width
            splits.append(running)
        }
        return splits
    }
}

extension MuseGlimmerFusedLinearGroup {
    private struct ValidatedGGUFGroup {
        let type: GGMLType
        let inputs: Int
        let totalBytes: Int
    }

    private static func tryBuildGGUF(
        _ linears: [Linear],
        maxStackedBytes: Int,
        allowViewSharing: Bool
    ) -> (fused: GGUFLinear, splits: [Int], views: [Linear]?)? {
        let ggufType = ObjectIdentifier(GGUFLinear.self)
        guard linears.allSatisfy({ ObjectIdentifier(type(of: $0)) == ggufType }) else { return nil }
        let items = linears.compactMap { $0 as? GGUFLinear }
        guard items.count == linears.count,
              let validated = validateHomogeneousGGUF(items)
        else { return nil }
        if !allowViewSharing {
            guard validated.totalBytes <= maxStackedBytes else { return nil }
        }
        let weight = concatenated(items.map(\.weight), axis: 0)
        eval(weight)
        let fused = GGUFLinear(type: validated.type, inputs: validated.inputs, weight: weight)
        let views: [Linear]? = allowViewSharing ? buildGGUFViews(items: items, weight: weight) : nil
        return (fused, cumulativeSplits(items.map { $0.weight.dim(0) }), views)
    }

    private static func expectedGGUFRowBytes(for item: GGUFLinear) -> Int? {
        let (blockElements, blockBytes) = item.type.block
        guard item.inputs > 0, blockElements > 0, blockBytes > 0, item.inputs.isMultiple(of: blockElements) else {
            return nil
        }
        let (expected, overflow) = (item.inputs / blockElements).multipliedReportingOverflow(by: blockBytes)
        return !overflow && expected > 0 ? expected : nil
    }

    private static func validateHomogeneousGGUF(_ items: [GGUFLinear]) -> ValidatedGGUFGroup? {
        guard items.count >= 2, let first = items.first,
              let expectedRowBytes = expectedGGUFRowBytes(for: first)
        else { return nil }
        var totalOutputs = 0
        var totalBytes = 0
        for item in items {
            guard isCompatibleGGUFItem(item, type: first.type, inputs: first.inputs, expectedRowBytes: expectedRowBytes) else {
                return nil
            }
            let (nextOutputs, outOv) = totalOutputs.addingReportingOverflow(item.weight.dim(0))
            let (nextBytes, byteOv) = totalBytes.addingReportingOverflow(item.weight.nbytes)
            guard !outOv, !byteOv else { return nil }
            totalOutputs = nextOutputs
            totalBytes = nextBytes
        }
        let (_, spanOv) = totalOutputs.multipliedReportingOverflow(by: expectedRowBytes)
        guard !spanOv, totalOutputs <= Int(Int32.max) else { return nil }
        return ValidatedGGUFGroup(type: first.type, inputs: first.inputs, totalBytes: totalBytes)
    }

    private static func isCompatibleGGUFItem(
        _ item: GGUFLinear,
        type: GGMLType,
        inputs: Int,
        expectedRowBytes: Int
    ) -> Bool {
        item.bias == nil
            && item.inputOrder == nil
            && item.preScale == nil
            && item.hadamardBlock == nil
            && item.type == type
            && item.inputs == inputs
            && item.weight.ndim == 2
            && item.weight.dtype == .uint8
            && item.weight.dim(0) > 0
            && item.weight.dim(1) == expectedRowBytes
    }

    private static func buildGGUFViews(items: [GGUFLinear], weight: MLXArray) -> [Linear] {
        var views: [Linear] = []
        views.reserveCapacity(items.count)
        var slices: [MLXArray] = []
        slices.reserveCapacity(items.count)
        var cursor = 0
        for item in items {
            let end = cursor + item.weight.dim(0)
            let slice = weight[cursor ..< end, 0...]
            let view = GGUFLinear(type: item.type, inputs: item.inputs, weight: slice)
            view.train(item.training)
            views.append(view)
            slices.append(slice)
            cursor = end
        }
        eval(slices)
        return views
    }
}

package enum MuseGlimmerFusedProjections {
    package static func projectQKVAndGate(
        _ x: MLXArray,
        linears: MuseGlimmerQKVGateLinears,
        cache: MuseGlimmerFusedLinearGroup,
        training: Bool
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, gate: MLXArray) {
        let outputs = cache.project(x, linears: linears.asArray, training: training)
        return (outputs[0], outputs[1], outputs[2], outputs[3])
    }

    package static func projectGateUpSwiGLU(
        _ x: MLXArray,
        gate: Linear,
        up: Linear,
        cache: MuseGlimmerFusedLinearGroup,
        training: Bool
    ) -> MLXArray {
        let outputs = cache.project(x, linears: [gate, up], training: training)
        return silu(outputs[0]) * outputs[1]
    }
}

extension MuseGlimmerTextModel {
    func applyGGUFProjectionBudget(_ memory: CPUEmbeddingMemorySnapshot) {
        typealias Group = (cache: MuseGlimmerFusedLinearGroup, projections: [Linear])
        let groups: [Group] = model.layers.flatMap { layer -> [Group] in
            let attention = layer.selfAttention
            let mlp = layer.mlp
            return [
                (attention.fusedQKVGate, [attention.queryProj, attention.keyProj, attention.valueProj, attention.gateProj]),
                (mlp.fusedGateUp, [mlp.gateProj, mlp.upProj]),
            ]
        }.filter { $0.projections.allSatisfy { $0 is GGUFLinear } }
        var available = max(0, memory.currentHeadroomBytes ?? 0)
        for projection in groups.lazy.flatMap(\.projections) {
            let bytes = Int64(projection.weight.nbytes)
            guard bytes >= 0, bytes <= available else {
                for group in groups {
                    group.cache.prepare(group.projections, maxStackedBytes: 0)
                }
                return
            }
            available -= bytes
        }
    }
}
