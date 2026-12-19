import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct PHOTONTreeLayerKVCapture {
    package let layerIndex: Int
    package let treeKeys: MLXArray
    package let treeValues: MLXArray

    package init(layerIndex: Int, treeKeys: MLXArray, treeValues: MLXArray) {
        self.layerIndex = layerIndex
        self.treeKeys = treeKeys
        self.treeValues = treeValues
    }
}

package struct PHOTONTreeDecodeResult {
    package let hidden: MLXArray
    package let captures: [PHOTONTreeLayerKVCapture]

    package init(hidden: MLXArray, captures: [PHOTONTreeLayerKVCapture]) {
        self.hidden = hidden
        self.captures = captures
    }
}

extension PHOTONAttention {
    package func callAsTree(
        _ x: MLXArray,
        offsets: MLXArray,
        mask: MLXArray,
        priorKeys: MLXArray?,
        priorValues: MLXArray?
    ) -> (output: MLXArray, treeKeys: MLXArray, treeValues: MLXArray) {
        let (batch, nodeCount) = (x.dim(0), x.dim(1))
        var rawQueries = wq(x).reshaped(batch, nodeCount, heads, headDim)
        if let qNorm { rawQueries = qNorm(rawQueries) }
        let kRaw = wk(x).reshaped(batch, nodeCount, kvHeads, headDim)
        let rawKeys = kNorm.map { $0(kRaw) } ?? kRaw
        let vRaw = wv.map { $0(x).reshaped(batch, nodeCount, kvHeads, headDim) } ?? kRaw
        let normedV = useVNorm ? MLXFast.rmsNorm(vRaw, weight: MLXArray.mlxNone, eps: rmsNormEps) : vRaw
        let queries = Self.applyTreeRoPE(rope, to: rawQueries.transposed(0, 2, 1, 3), offsets: offsets)
        let keys = Self.applyTreeRoPE(rope, to: rawKeys.transposed(0, 2, 1, 3), offsets: offsets)
        let values = normedV.transposed(0, 2, 1, 3)
        let allK = priorKeys.map { concatenated([$0, keys], axis: 2) } ?? keys
        let allV = priorValues.map { concatenated([$0, values], axis: 2) } ?? values
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: allK,
            values: allV,
            scale: scale,
            mask: .array(mask)
        )
        let output = wo(attended.transposed(0, 2, 1, 3).reshaped(batch, nodeCount, -1))
        return (output, keys, values)
    }

    private static func applyTreeRoPE(_ rope: any RoPELayer, to tensor: MLXArray, offsets: MLXArray) -> MLXArray {
        let perNode = tensor.squeezed(axis: 0).transposed(1, 0, 2).expandedDimensions(axis: 2)
        let rotated = rope(perNode, offset: offsets)
        return rotated.squeezed(axis: 2).transposed(1, 0, 2).expandedDimensions(axis: 0)
    }
}

extension PHOTONTransformerBlock {
    package func callAsTree(
        _ x: MLXArray,
        offsets: MLXArray,
        mask: MLXArray,
        priorKeys: MLXArray?,
        priorValues: MLXArray?
    ) -> (output: MLXArray, treeKeys: MLXArray, treeValues: MLXArray) {
        let (attnOut, treeK, treeV) = selfAttn.callAsTree(
            inputLayerNorm(x),
            offsets: offsets,
            mask: mask,
            priorKeys: priorKeys,
            priorValues: priorValues
        )
        var out: MLXArray
        if let preFF = preFeedforwardLayerNorm, let postFF = postFeedforwardLayerNorm {
            let h = x + postAttentionLayerNorm(attnOut)
            out = h + postFF(mlp(preFF(h)))
        } else {
            let h = x + attnOut
            out = h + mlp(postAttentionLayerNorm(h))
        }
        if let layerScalar {
            out = out * layerScalar.asType(out.dtype)
        }
        return (out, treeK, treeV)
    }
}

extension PHOTONChunkLocalDecoder {
    package func decodeTree(
        _ x: MLXArray,
        topology: DynamicTreeTopology,
        cache: PHOTONLevelCache
    ) -> PHOTONTreeDecodeResult {
        precondition(x.dim(0) == 1, "PHOTON tree decoder expects batch size 1, got \(x.dim(0))")
        precondition(
            x.dim(1) == topology.nodeCount,
            "PHOTON tree decoder sequence \(x.dim(1)) does not match topology nodes \(topology.nodeCount)"
        )
        let baseOffset = cache.decoderWindowPositions
        precondition(
            baseOffset + topology.maxDepth < maxSpan,
            "PHOTON tree depth \(topology.maxDepth) from offset \(baseOffset) exceeds bounded span \(maxSpan)"
        )
        let offsets = MLXArray(topology.positionOffsets(baseOffset: baseOffset).map(Int32.init))
        let flatMask = topology.causalFullAttentionBoolMask(
            prefixLength: baseOffset,
            slidingWindow: maxSpan,
            prefixStartOffset: 0
        )
        let mask = MLXArray(flatMask).reshaped(1, 1, topology.nodeCount, baseOffset + topology.nodeCount)
        var hidden = x
        var captures: [PHOTONTreeLayerKVCapture] = []
        captures.reserveCapacity(layers.count)
        for (idx, layer) in layers.enumerated() {
            let kSlot = 2 * cache.encoderLayers + idx
            let vSlot = kSlot + cache.decoderLayers
            let priorK = idx < cache.decoderLayers ? cache[kSlot] : nil
            let priorV = idx < cache.decoderLayers ? cache[vSlot] : nil
            let (nextHidden, treeK, treeV) = layer.callAsTree(
                hidden,
                offsets: offsets,
                mask: mask,
                priorKeys: priorK,
                priorValues: priorV
            )
            hidden = nextHidden
            captures.append(PHOTONTreeLayerKVCapture(layerIndex: idx, treeKeys: treeK, treeValues: treeV))
        }
        return PHOTONTreeDecodeResult(hidden: norm(hidden), captures: captures)
    }

    package func commitTreeCaptures(
        _ captures: [PHOTONTreeLayerKVCapture],
        acceptedNodePath: [Int],
        into cache: PHOTONLevelCache
    ) {
        guard !acceptedNodePath.isEmpty else { return }
        let gatherIdx = MLXArray(acceptedNodePath.map(Int32.init))
        for capture in captures where capture.layerIndex < cache.decoderLayers {
            let acceptedK = contiguous(capture.treeKeys[0..., 0..., gatherIdx, 0...])
            let acceptedV = contiguous(capture.treeValues[0..., 0..., gatherIdx, 0...])
            _ = cache.appendLayerKV(
                layerIndex: capture.layerIndex,
                isDecoder: true,
                keys: acceptedK,
                values: acceptedV
            )
        }
    }
}
