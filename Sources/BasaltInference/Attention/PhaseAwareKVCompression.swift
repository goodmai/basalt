import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package enum PhaseAwareKVCompression {
    package struct Options: Sendable, Equatable {
        package var chunkSize: Int
        package var startPosition: Int
        package var ropeHeadDim: Int?
        package var ropeTheta: Float
        package var traditional: Bool
        package var source: String

        package init(
            chunkSize: Int,
            startPosition: Int = 0,
            ropeHeadDim: Int? = nil,
            ropeTheta: Float = 10_000.0,
            traditional: Bool = false,
            source: String = "phase_aware_kv"
        ) {
            self.chunkSize = max(1, chunkSize)
            self.startPosition = max(0, startPosition)
            self.ropeHeadDim = ropeHeadDim
            self.ropeTheta = max(1.0001, ropeTheta)
            self.traditional = traditional
            self.source = source
        }
    }

    package struct CompressedChunk {
        package let keys: MLXArray
        package let values: MLXArray?
        package let chunkSize: Int
        package let totalTokens: Int
        package let startPosition: Int
        package let anchorPositions: [Int]
        package let ropeHeadDim: Int
        package let ropeTheta: Float
        package let traditional: Bool
        package let diagnostics: PhaseAlignmentDiagnostics
    }

    package static func rotatePairs(
        _ x: MLXArray,
        deltaPositions: MLXArray,
        ropeHeadDim: Int,
        ropeTheta: Float = 10_000.0,
        traditional: Bool = false
    ) -> MLXArray {
        let dim = x.dim(-1)
        let evenRope = min(max(0, ropeHeadDim - (ropeHeadDim % 2)), dim)
        let length = x.dim(2)
        guard evenRope > 0, length > 0 else { return x }
        let half = evenRope / 2
        let freqs = PhaseAwareKVAnalyzer.frequencies(ropeHeadDim: evenRope, ropeTheta: Double(ropeTheta)).map(Float.init)
        let invFreq = MLXArray(freqs).reshaped(1, 1, 1, half)
        let angles = deltaPositions.asType(.float32).reshaped(1, 1, length, 1) * invFreq
        let cosA = cos(angles)
        let sinA = sin(angles)
        let origType = x.dtype
        let xRope = x[0..., 0..., 0..., 0 ..< evenRope].asType(.float32)
        let rotated = applyRotation(xRope, cosA: cosA, sinA: sinA, traditional: traditional).asType(origType)
        guard evenRope < dim else { return rotated }
        return concatenated([rotated, x[0..., 0..., 0..., evenRope...]], axis: -1)
    }

    package static func compressChunks(
        keys: MLXArray,
        values: MLXArray? = nil,
        options: Options
    ) -> CompressedChunk {
        let length = keys.dim(2)
        let dim = keys.dim(3)
        let chunk = max(1, options.chunkSize)
        let ropeDim = min(max(0, (options.ropeHeadDim ?? dim) - ((options.ropeHeadDim ?? dim) % 2)), dim)
        let diagConfig = PhaseAlignmentConfig(
            ropeHeadDim: max(2, ropeDim > 0 ? ropeDim : dim),
            ropeTheta: Double(options.ropeTheta),
            chunkSize: chunk,
            boundaryOffset: options.startPosition)
        let diagnostics = PhaseAwareKVAnalyzer.analyze(diagConfig, source: options.source)
        guard length > 0 else {
            return CompressedChunk(
                keys: keys,
                values: values,
                chunkSize: chunk,
                totalTokens: 0,
                startPosition: options.startPosition,
                anchorPositions: [],
                ropeHeadDim: ropeDim,
                ropeTheta: options.ropeTheta,
                traditional: options.traditional,
                diagnostics: diagnostics)
        }
        let (anchors, deltas) = chunkAnchorsAndDeltas(
            length: length, chunkSize: chunk, startPosition: options.startPosition)
        let alignedKeys = rotatePairs(
            keys,
            deltaPositions: MLXArray(deltas),
            ropeHeadDim: ropeDim,
            ropeTheta: options.ropeTheta,
            traditional: options.traditional)
        let pooledKeys = poolMeanChunks(alignedKeys, chunkSize: chunk)
        let pooledValues = values.map { poolMeanChunks($0, chunkSize: chunk) }
        return CompressedChunk(
            keys: pooledKeys,
            values: pooledValues,
            chunkSize: chunk,
            totalTokens: length,
            startPosition: options.startPosition,
            anchorPositions: anchors,
            ropeHeadDim: ropeDim,
            ropeTheta: options.ropeTheta,
            traditional: options.traditional,
            diagnostics: diagnostics)
    }

    package static func decompressChunkKeys(_ compressed: CompressedChunk) -> MLXArray {
        let total = compressed.totalTokens
        guard total > 0, compressed.keys.dim(2) > 0 else { return compressed.keys }
        let chunk = max(1, compressed.chunkSize)
        var gatherIdx = [Int32](repeating: 0, count: total)
        var forwardDeltas = [Float](repeating: 0, count: total)
        let maxChunkIdx = compressed.keys.dim(2) - 1
        for pos in 0 ..< total {
            let chunkIdx = min(pos / chunk, maxChunkIdx)
            gatherIdx[pos] = Int32(chunkIdx)
            let anchorLocal = compressed.anchorPositions[chunkIdx] - compressed.startPosition
            forwardDeltas[pos] = Float(pos - anchorLocal)
        }
        let expanded = compressed.keys.take(MLXArray(gatherIdx), axis: 2)
        return rotatePairs(
            expanded,
            deltaPositions: MLXArray(forwardDeltas),
            ropeHeadDim: compressed.ropeHeadDim,
            ropeTheta: compressed.ropeTheta,
            traditional: compressed.traditional)
    }

    package static func naiveCompressChunks(
        keys: MLXArray,
        values: MLXArray? = nil,
        chunkSize: Int
    ) -> (keys: MLXArray, values: MLXArray?) {
        let chunk = max(1, chunkSize)
        return (poolMeanChunks(keys, chunkSize: chunk), values.map { poolMeanChunks($0, chunkSize: chunk) })
    }

    package static func expandNaiveChunks(
        _ pooled: MLXArray,
        chunkSize: Int,
        totalTokens: Int
    ) -> MLXArray {
        guard totalTokens > 0, pooled.dim(2) > 0 else { return pooled }
        let chunk = max(1, chunkSize)
        let maxIdx = pooled.dim(2) - 1
        let gatherIdx = (0 ..< totalTokens).map { Int32(min($0 / chunk, maxIdx)) }
        return pooled.take(MLXArray(gatherIdx), axis: 2)
    }
}

extension PhaseAwareKVCompression {
    private static func applyRotation(
        _ xRope: MLXArray,
        cosA: MLXArray,
        sinA: MLXArray,
        traditional: Bool
    ) -> MLXArray {
        let batch = xRope.dim(0)
        let heads = xRope.dim(1)
        let length = xRope.dim(2)
        let evenRope = xRope.dim(3)
        let half = evenRope / 2
        if traditional {
            let pairs = xRope.reshaped(batch, heads, length, half, 2)
            let x1 = pairs[0..., 0..., 0..., 0..., 0]
            let x2 = pairs[0..., 0..., 0..., 0..., 1]
            let y1 = x1 * cosA - x2 * sinA
            let y2 = x1 * sinA + x2 * cosA
            return stacked([y1, y2], axis: -1).reshaped(batch, heads, length, evenRope)
        }
        let x1 = xRope[0..., 0..., 0..., 0 ..< half]
        let x2 = xRope[0..., 0..., 0..., half ..< evenRope]
        let y1 = x1 * cosA - x2 * sinA
        let y2 = x1 * sinA + x2 * cosA
        return concatenated([y1, y2], axis: -1)
    }

    private static func chunkAnchorsAndDeltas(
        length: Int,
        chunkSize: Int,
        startPosition: Int
    ) -> (anchors: [Int], deltas: [Float]) {
        let chunkCount = (length + chunkSize - 1) / chunkSize
        var anchors: [Int] = []
        anchors.reserveCapacity(chunkCount)
        var deltas = [Float](repeating: 0, count: length)
        for idx in 0 ..< chunkCount {
            let lo = idx * chunkSize
            let hi = min(lo + chunkSize, length)
            let anchorLocal = lo + (hi - lo - 1) / 2
            anchors.append(startPosition + anchorLocal)
            for pos in lo ..< hi {
                deltas[pos] = Float(anchorLocal - pos)
            }
        }
        return (anchors, deltas)
    }

    private static func poolMeanChunks(_ tensor: MLXArray, chunkSize: Int) -> MLXArray {
        let length = tensor.dim(2)
        guard length > 0 else { return tensor }
        let origType = tensor.dtype
        let batch = tensor.dim(0)
        let heads = tensor.dim(1)
        let dim = tensor.dim(3)
        let fullChunks = length / chunkSize
        let remainder = length % chunkSize
        let f32 = tensor.asType(.float32)
        if remainder == 0 {
            return mean(f32.reshaped(batch, heads, fullChunks, chunkSize, dim), axis: 3).asType(origType)
        }
        let tail = mean(f32[0..., 0..., (fullChunks * chunkSize) ..< length, 0...], axis: 2, keepDims: true)
        if fullChunks == 0 {
            return tail.asType(origType)
        }
        let full = mean(
            f32[0..., 0..., 0 ..< (fullChunks * chunkSize), 0...]
                .reshaped(batch, heads, fullChunks, chunkSize, dim),
            axis: 3)
        return concatenated([full, tail], axis: 2).asType(origType)
    }
}

extension ZonedKVCache {
    package static func phaseAlignedZones(
        _ zones: KVZones,
        ropeHeadDim: Int,
        ropeTheta: Double = 10_000.0,
        searchRadius: Int = 8
    ) -> KVZones {
        PhaseAwareKVAnalyzer.alignedMigrationStep(
            for: zones,
            ropeHeadDim: ropeHeadDim,
            ropeTheta: ropeTheta,
            searchRadius: searchRadius)
    }

    package func phaseAlignmentDiagnostics(
        ropeTheta: Double = 10_000.0,
        ropeHeadDim: Int? = nil
    ) -> PhaseAlignmentDiagnostics? {
        let inferredDim = ropeHeadDim ?? state.first.flatMap { $0.ndim == 4 ? $0.dim(3) : nil }
        guard let headDim = inferredDim, headDim >= 2 else { return nil }
        let config = PhaseAlignmentConfig(
            ropeHeadDim: headDim,
            ropeTheta: ropeTheta,
            chunkSize: zones.migrationStep,
            boundaryOffset: sinkCount)
        return PhaseAwareKVAnalyzer.analyze(config, source: "zoned_kv")
    }
}

extension SageMXKVCache {
    package func phaseAlignmentDiagnostics(
        ropeTheta: Double = 10_000.0,
        ropeHeadDim: Int? = nil
    ) -> PhaseAlignmentDiagnostics? {
        let inferredDim = ropeHeadDim ?? (observedHeadDim >= 2 ? observedHeadDim : state.first.flatMap { $0.ndim == 4 ? $0.dim(3) : nil })
        guard let headDim = inferredDim, headDim >= 2 else { return nil }
        let config = PhaseAlignmentConfig(
            ropeHeadDim: headDim,
            ropeTheta: ropeTheta,
            chunkSize: Self.blockTokens,
            boundaryOffset: 0)
        return PhaseAwareKVAnalyzer.analyze(config, source: "nsa")
    }
}
