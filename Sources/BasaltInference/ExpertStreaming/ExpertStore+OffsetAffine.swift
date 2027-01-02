import MLX

extension ExpertStore {
    func forwardOffsetAffine(
        _ input: StreamedForwardInput, routed: [Int], ids: [Int], project: (StreamedProjectCall) -> MLXArray
    ) -> MLXArray {
        let module = input.module
        let sorted = StreamedSwitchLinear.residentKernel(
            sorted: input.sortedIndices, assignments: routed.count, experts: layouts[module].numExperts, quantized: true
        )
        let cut = 64
        if input.sortedIndices, input.indices.ndim == 1, input.x.dim(0) == routed.count, ids.count > cut {
            var outputs: [MLXArray] = []
            var start = 0
            for first in stride(from: 0, to: ids.count, by: cut) {
                let batch = Array(ids[first..<min(first + cut, ids.count)])
                var end = start
                while end < routed.count, routed[end] <= batch[batch.count - 1] { end += 1 }
                let ranks = mapRouted(module: module, Array(routed[start..<end]), ids: batch, slots: nil)
                let result = project(StreamedProjectCall(
                    x: input.x[start..<end], experts: read(module: module, batch), slotIndices: MLXArray(ranks),
                    expertIndices: nil, sorted: sorted
                ))
                eval(result)
                outputs.append(result)
                start = end
            }
            return concatenated(outputs, axis: 0)
        }
        let ranks = mapRouted(module: module, routed, ids: ids, slots: nil)
        func run(_ arrays: ExpertArrays) -> MLXArray {
            project(StreamedProjectCall(
                x: input.x, experts: arrays, slotIndices: MLXArray(ranks, input.indices.shape), expertIndices: nil, sorted: sorted
            ))
        }
        guard let pinned = slots(module: module, ids), let slots = slotArrays(module: module) else {
            let output = run(read(module: module, ids))
            eval(output)
            return output
        }
        let output = run(slots.taking(pinned))
        asyncEval(output)
        pendingSlotReads[module] = output
        advanceLayerFenceHandshake(module: module, pinnedSlots: pinned)
        return output
    }
}
