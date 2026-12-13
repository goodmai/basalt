import Foundation
import MLX

private let basaltSigmoidRouterTopKSource = """
    uint row = threadgroup_position_in_grid.y;
    uint t = thread_position_in_threadgroup.x;

    threadgroup ulong sk[E_];
    threadgroup float top_v[K_];

    float v = static_cast<float>(selection[row * E_ + t]);
    uint b = (v == 0.0f) ? 0u : as_type<uint>(v);
    uint mono = isnan(v) ? 0xFFFFFFFFu : (b ^ ((uint)(((int)b) >> 31) | 0x80000000u));
    uint tie = DESCENDING_ ? (0xFFFFFFFFu - t) : t;
    ulong key = (((ulong)mono) << 32) | (ulong)tie;
    sk[t] = key;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int above = 0;
    for (uint j = 0; j < E_; ++j) {
        above += (sk[j] > key) ? 1 : 0;
    }
    if (above < K_) {
        uint slot = DESCENDING_ ? (uint)above : (uint)(K_ - 1 - above);
        top_v[slot] = static_cast<float>(values[row * E_ + t]);
        inds[row * K_ + slot] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t == 0) {
        T acc = static_cast<T>(0);
        for (int q = 0; q < K_; ++q) {
            acc = static_cast<T>(top_v[q]) + acc;
        }
        for (int q = 0; q < K_; ++q) {
            T s = static_cast<T>(top_v[q]);
            scores[row * K_ + q] = NORMALIZE_ == 2 ? (s / (acc + static_cast<T>(1e-6f))) : NORMALIZE_ ? (s / acc) : s;
        }
    }
    """

private let basaltSigmoidRouterTopKKernel = MLXFast.metalKernel(
    name: "basalt_router_topk_norm",
    inputNames: ["selection", "values"],
    outputNames: ["inds", "scores"],
    source: basaltSigmoidRouterTopKSource
)

package enum BasaltSigmoidBiasRouter {
    package static let maxFusedExperts = 1024

    package static func route(
        _ gates: MLXArray,
        bias: MLXArray?,
        k: Int,
        normalize: Bool,
        fused: Bool
    ) -> (indices: MLXArray, weights: MLXArray) {
        let routingWeights = MLX.sigmoid(gates.asType(.float32))
        let selection = bias.map { routingWeights + $0.asType(.float32) } ?? routingWeights
        let experts = selection.dim(-1)
        if fused, Device.defaultDevice() == .gpu, selection.size > 0, experts <= maxFusedExperts, k > 0, k <= experts {
            let rows = selection.size / experts
            let shape = Array(selection.shape.dropLast()) + [k]
            let out = basaltSigmoidRouterTopKKernel(
                [selection, routingWeights],
                template: [
                    ("T", routingWeights.dtype),
                    ("E_", experts),
                    ("K_", k),
                    ("NORMALIZE_", normalize ? 2 : 0),
                    ("DESCENDING_", 1),
                ],
                grid: (experts, rows, 1),
                threadGroup: (experts, 1, 1),
                outputShapes: [shape, shape],
                outputDTypes: [.uint32, routingWeights.dtype]
            )
            return (out[0], out[1])
        }
        let indices = stopGradient(argPartition(-selection, kth: k - 1, axis: -1)[.ellipsis, ..<k])
        var weights = takeAlong(routingWeights, indices, axis: -1)
        if normalize {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + 1e-6)
        }
        return (indices, weights)
    }
}
