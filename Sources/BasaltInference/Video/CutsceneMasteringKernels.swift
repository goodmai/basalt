import BasaltCore
import Foundation
import MLX

public struct TileGridPlan: Sendable, Equatable {
    public var tileRows: Int
    public var tileCols: Int
    public var overlap: Int
    public var scaleFactor: Int

    public init(
        tileRows: Int = 2,
        tileCols: Int = 2,
        overlap: Int = 16,
        scaleFactor: Int = 4
    ) {
        self.tileRows = tileRows
        self.tileCols = tileCols
        self.overlap = overlap
        self.scaleFactor = scaleFactor
    }
}

public enum CutsceneMasteringKernels {
    private static let spatialChunkFrames: Int = 16
    private static let lumaGrainMix: Float = 0.90
    private static let chromaGrainMix: Float = 0.4358899

    public static func tiledUpscale(
        _ frame: MLXArray,
        plan: TileGridPlan,
        tileTransform: (MLXArray) throws(BasaltError) -> MLXArray
    ) throws(BasaltError) -> MLXArray {
        try validateTiledUpscale(frame, plan: plan)
        let height = frame.dim(0)
        let width = frame.dim(1)
        let channels = frame.dim(2)
        let source = frame.asType(.float32)
        if plan.tileRows == 1, plan.tileCols == 1 {
            let single = try tileTransform(source)
            try validateUpscaledTile(
                single,
                expectedHeight: height * plan.scaleFactor,
                expectedWidth: width * plan.scaleFactor,
                channels: channels
            )
            return single.asType(.float32)
        }
        let rowSpans = axisSpans(length: height, count: plan.tileRows, overlap: plan.overlap)
        let colSpans = axisSpans(length: width, count: plan.tileCols, overlap: plan.overlap)
        let outHeight = height * plan.scaleFactor
        let outWidth = width * plan.scaleFactor
        var accumulator = MLXArray.zeros([outHeight, outWidth, channels], dtype: .float32)
        var weightMap = MLXArray.zeros([outHeight, outWidth, 1], dtype: .float32)
        for rowSpan in rowSpans {
            for colSpan in colSpans {
                let tileInput = source[rowSpan.range, colSpan.range, 0...]
                let upscaled = try tileTransform(tileInput)
                let tileOutH = rowSpan.range.count * plan.scaleFactor
                let tileOutW = colSpan.range.count * plan.scaleFactor
                try validateUpscaledTile(
                    upscaled,
                    expectedHeight: tileOutH,
                    expectedWidth: tileOutW,
                    channels: channels
                )
                let window = tileWeightWindow(rowSpan: rowSpan, colSpan: colSpan, scaleFactor: plan.scaleFactor)
                let outY = (rowSpan.range.lowerBound * plan.scaleFactor) ..< (rowSpan.range.upperBound * plan.scaleFactor)
                let outX = (colSpan.range.lowerBound * plan.scaleFactor) ..< (colSpan.range.upperBound * plan.scaleFactor)
                accumulator = accumulator.at[outY, outX, 0...].add(upscaled.asType(.float32) * window)
                weightMap = weightMap.at[outY, outX, 0...].add(window)
                eval(accumulator, weightMap)
            }
        }
        return accumulator / MLX.maximum(weightMap, Float(1e-8))
    }

    public static func areaDownsample(
        _ frame: MLXArray,
        targetHeight: Int,
        targetWidth: Int
    ) throws(BasaltError) -> MLXArray {
        try validateAreaDownsample(frame, targetHeight: targetHeight, targetWidth: targetWidth)
        let height = frame.dim(0)
        let width = frame.dim(1)
        let channels = frame.dim(2)
        var current = frame.asType(.float32)
        if height == targetHeight, width == targetWidth {
            return MLX.clip(current, min: Float(0), max: Float(1))
        }
        if height.isMultiple(of: targetHeight), width.isMultiple(of: targetWidth) {
            let factorY = height / targetHeight
            let factorX = width / targetWidth
            let reshaped = current.reshaped([targetHeight, factorY, targetWidth, factorX, channels])
            let averaged = MLX.mean(reshaped, axes: [1, 3])
            return MLX.clip(averaged, min: Float(0), max: Float(1))
        }
        current = downsampleHeight(current, targetHeight: targetHeight)
        current = downsampleWidth(current, targetWidth: targetWidth)
        return MLX.clip(current, min: Float(0), max: Float(1))
    }

    public static func temporalDenoiseHQDN3D(
        _ frames: MLXArray,
        lumaSpatial: Float,
        lumaTemporal: Float
    ) throws(BasaltError) -> MLXArray {
        try validateVideoFrames(frames, caller: "temporalDenoiseHQDN3D")
        guard lumaSpatial.isFinite, lumaSpatial >= 0,
              lumaTemporal.isFinite, lumaTemporal >= 0
        else {
            throw .invalidRequestStructure(
                details: "temporalDenoiseHQDN3D strengths must be finite and >= 0"
            )
        }
        let source = frames.asType(.float32)
        guard lumaSpatial > 0 || lumaTemporal > 0 else {
            return source
        }
        let spatialFiltered = lumaSpatial > 0
            ? applySpatialEdgeAware3x3(source, strength: lumaSpatial)
            : source
        guard lumaTemporal > 0, spatialFiltered.dim(0) >= 2 else {
            return spatialFiltered
        }
        return applyTemporalIIR(spatialFiltered, strength: lumaTemporal)
    }

    public static func applyFilmGrain35mm(
        _ frames: MLXArray,
        strength: Float,
        seed: UInt64
    ) throws(BasaltError) -> MLXArray {
        try validateVideoFrames(frames, caller: "applyFilmGrain35mm")
        guard strength.isFinite, strength >= 0 else {
            throw .invalidRequestStructure(
                details: "applyFilmGrain35mm strength must be finite and >= 0, got \(strength)"
            )
        }
        guard strength > 0 else {
            return frames.dtype == .float32 ? frames : frames.asType(.float32)
        }
        let frameCount = frames.dim(0)
        let height = frames.dim(1)
        let width = frames.dim(2)
        let channels = frames.dim(3)
        let base = MLX.clip(frames.asType(.float32), min: Float(0), max: Float(1))
        let rawNoise = MLXRandom.normal(
            [frameCount, height, width, channels + 1],
            dtype: .float32,
            key: MLXRandom.key(seed)
        )
        let lumaNoise = rawNoise[0..., 0..., 0..., 0 ..< 1]
        let chromaNoise = rawNoise[0..., 0..., 0..., 1 ..< (channels + 1)]
        let combined = lumaGrainMix * lumaNoise + chromaGrainMix * chromaNoise
        let zeroMean = height * width > 1
            ? combined - MLX.mean(combined, axes: [1, 2], keepDims: true)
            : combined
        let luma = computeLuma(base)
        let envelope = Float(0.25) + Float(3.0) * luma * (Float(1.0) - luma)
        let grained = base + zeroMean * envelope * strength
        return MLX.clip(grained, min: Float(0), max: Float(1))
    }
}

private struct TileAxisSpan {
    let range: Range<Int>
    let leadingOverlap: Int
    let trailingOverlap: Int
}

private extension CutsceneMasteringKernels {
    static func validateTiledUpscale(
        _ frame: MLXArray,
        plan: TileGridPlan
    ) throws(BasaltError) {
        guard frame.ndim == 3 else {
            throw .invalidRequestStructure(
                details: "tiledUpscale expects 3D [H, W, C] frame, got \(frame.ndim)D"
            )
        }
        let height = frame.dim(0)
        let width = frame.dim(1)
        let channels = frame.dim(2)
        guard height >= 1, width >= 1, channels >= 1 else {
            throw .invalidRequestStructure(
                details: "tiledUpscale requires non-empty frame dimensions, got [\(height), \(width), \(channels)]"
            )
        }
        let grid = CutsceneMasteringSpec.allowedTileGridRange
        guard grid.contains(plan.tileRows), grid.contains(plan.tileCols),
              plan.tileRows <= height, plan.tileCols <= width, plan.overlap >= 0,
              CutsceneMasteringSpec.supportedUpscaleFactors.contains(plan.scaleFactor) else {
            throw .invalidRequestStructure(
                details: "tiledUpscale invalid TileGridPlan (\(plan.tileRows)x\(plan.tileCols), overlap=\(plan.overlap), scale=\(plan.scaleFactor))"
            )
        }
        let maxPixels = Int(Int32.max) / channels / plan.scaleFactor / plan.scaleFactor
        guard height <= maxPixels / width else {
            throw .invalidRequestStructure(details: "tiledUpscale scaled frame exceeds MLX index capacity")
        }
        try validateRealFinite(frame, caller: "tiledUpscale")
    }

    static func validateUpscaledTile(
        _ tile: MLXArray,
        expectedHeight: Int,
        expectedWidth: Int,
        channels: Int
    ) throws(BasaltError) {
        guard tile.ndim == 3,
              tile.dim(0) == expectedHeight,
              tile.dim(1) == expectedWidth,
              tile.dim(2) == channels
        else {
            throw .invalidRequestStructure(
                details: "tiledUpscale tileTransform returned shape \(tile.shape), expected [\(expectedHeight), \(expectedWidth), \(channels)]"
            )
        }
        try validateRealFinite(tile, caller: "tiledUpscale tileTransform")
    }

    static func fitsAreaWeights(input: Int, output: Int) -> Bool {
        let scale = CutsceneMasteringSpec.supportedUpscaleFactors.max() ?? 1
        let limit = VideoGenerationRequest.maxDimension * scale
        return input.isMultiple(of: output) || output <= (limit * limit) / input
    }

    static func validateAreaDownsample(
        _ frame: MLXArray,
        targetHeight: Int,
        targetWidth: Int
    ) throws(BasaltError) {
        guard frame.ndim == 3 else {
            throw .invalidRequestStructure(
                details: "areaDownsample expects 3D [H, W, C] frame, got \(frame.ndim)D"
            )
        }
        let height = frame.dim(0)
        let width = frame.dim(1)
        let channels = frame.dim(2)
        guard height >= 1, width >= 1, channels >= 1,
              targetHeight >= 1, targetWidth >= 1,
              targetHeight <= height, targetWidth <= width
        else {
            throw .invalidRequestStructure(
                details: "areaDownsample target \(targetHeight)x\(targetWidth) invalid for input \(height)x\(width)x\(channels)"
            )
        }
        guard channels <= Int(Int32.max) / width,
              fitsAreaWeights(input: height, output: targetHeight),
              fitsAreaWeights(input: width, output: targetWidth) else {
            throw .invalidRequestStructure(details: "areaDownsample input exceeds mastering dimensions")
        }
        try validateRealFinite(frame, caller: "areaDownsample")
    }

    static func validateVideoFrames(
        _ frames: MLXArray,
        caller: String
    ) throws(BasaltError) {
        guard frames.ndim == 4 else {
            throw .invalidRequestStructure(
                details: "\(caller) expects 4D [T, H, W, C] frames, got \(frames.ndim)D"
            )
        }
        let frameCount = frames.dim(0)
        let height = frames.dim(1)
        let width = frames.dim(2)
        let channels = frames.dim(3)
        guard frameCount >= 1, height >= 1, width >= 1, channels >= 1 else {
            throw .invalidRequestStructure(
                details: "\(caller) requires non-empty [T, H, W, C], got [\(frameCount), \(height), \(width), \(channels)]"
            )
        }
        try validateRealFinite(frames, caller: caller)
    }
}

extension CutsceneMasteringKernels {
    package static func isRealFloat(_ dtype: DType) -> Bool {
        dtype == .float16 || dtype == .bfloat16 || dtype == .float32
    }

    package static func validateRealFinite(_ tensor: MLXArray, caller: String) throws(BasaltError) {
        guard isRealFloat(tensor.dtype) else {
            throw .invalidRequestStructure(details: "\(caller) requires float16, bfloat16, or float32 frames, got \(tensor.dtype)")
        }
        guard MLX.all(MLX.isFinite(tensor)).item(Bool.self) else {
            throw .invalidRequestStructure(details: "\(caller) received non-finite frame values")
        }
    }
}

private extension CutsceneMasteringKernels {
    static func axisSpans(length: Int, count: Int, overlap: Int) -> [TileAxisSpan] {
        if count <= 1 {
            return [TileAxisSpan(range: 0 ..< length, leadingOverlap: 0, trailingOverlap: 0)]
        }
        var maxOverlap = length
        if count >= 3 {
            var minInterior = length
            for idx in 1 ..< (count - 1) {
                let span = ((idx + 1) * length) / count - (idx * length) / count
                minInterior = Swift.min(minInterior, span)
            }
            maxOverlap = minInterior
        }
        let effOverlap = Swift.min(overlap, maxOverlap)
        let padBefore = effOverlap / 2
        let padAfter = effOverlap - padBefore
        var ranges: [Range<Int>] = []
        ranges.reserveCapacity(count)
        for idx in 0 ..< count {
            let baseStart = (idx * length) / count
            let baseEnd = ((idx + 1) * length) / count
            let start = idx == 0 ? 0 : Swift.max(0, baseStart - padBefore)
            let end = idx == count - 1 ? length : Swift.min(length, baseEnd + padAfter)
            ranges.append(start ..< end)
        }
        var spans: [TileAxisSpan] = []
        spans.reserveCapacity(count)
        for idx in 0 ..< count {
            let lead = idx == 0 ? 0 : Swift.max(0, ranges[idx - 1].upperBound - ranges[idx].lowerBound)
            let trail = idx == count - 1 ? 0 : Swift.max(0, ranges[idx].upperBound - ranges[idx + 1].lowerBound)
            spans.append(TileAxisSpan(range: ranges[idx], leadingOverlap: lead, trailingOverlap: trail))
        }
        return spans
    }

    static func tileWeightWindow(
        rowSpan: TileAxisSpan,
        colSpan: TileAxisSpan,
        scaleFactor: Int
    ) -> MLXArray {
        let outH = rowSpan.range.count * scaleFactor
        let outW = colSpan.range.count * scaleFactor
        let rowWeights = featherAxis(
            length: outH,
            leadingOverlap: rowSpan.leadingOverlap * scaleFactor,
            trailingOverlap: rowSpan.trailingOverlap * scaleFactor,
            scaleFactor: scaleFactor
        )
        let colWeights = featherAxis(
            length: outW,
            leadingOverlap: colSpan.leadingOverlap * scaleFactor,
            trailingOverlap: colSpan.trailingOverlap * scaleFactor,
            scaleFactor: scaleFactor
        )
        let wy = MLXArray(rowWeights).reshaped(outH, 1, 1)
        let wx = MLXArray(colWeights).reshaped(1, outW, 1)
        return wy * wx
    }

    static func featherAxis(
        length: Int,
        leadingOverlap: Int,
        trailingOverlap: Int,
        scaleFactor: Int
    ) -> [Float] {
        var weights = [Float](repeating: 1.0, count: length)
        let lead = Swift.min(Swift.max(0, leadingOverlap), length)
        let trail = Swift.min(Swift.max(0, trailingOverlap), length - lead)
        if lead > 0 {
            applyLeadingFeather(&weights, overlap: lead, scaleFactor: scaleFactor)
        }
        if trail > 0 {
            applyTrailingFeather(&weights, overlap: trail, scaleFactor: scaleFactor)
        }
        return weights
    }

    static func applyLeadingFeather(
        _ weights: inout [Float],
        overlap: Int,
        scaleFactor: Int
    ) {
        let margin = Swift.min(scaleFactor / 2, overlap / 2)
        let rampLength = overlap - 2 * margin
        for idx in 0 ..< margin {
            weights[idx] = 0.0
        }
        for idx in 0 ..< rampLength {
            let progress = (Double(idx) + 0.5) / Double(rampLength)
            let s = Foundation.sin(0.5 * Double.pi * progress)
            weights[margin + idx] = Float(s * s)
        }
        for idx in (overlap - margin) ..< overlap {
            weights[idx] = 1.0
        }
    }

    static func applyTrailingFeather(
        _ weights: inout [Float],
        overlap: Int,
        scaleFactor: Int
    ) {
        let offset = weights.count - overlap
        let margin = Swift.min(scaleFactor / 2, overlap / 2)
        let rampLength = overlap - 2 * margin
        for idx in 0 ..< margin {
            weights[offset + idx] = 1.0
        }
        for idx in 0 ..< rampLength {
            let progress = (Double(idx) + 0.5) / Double(rampLength)
            let c = Foundation.cos(0.5 * Double.pi * progress)
            weights[offset + margin + idx] = Float(c * c)
        }
        for idx in (overlap - margin) ..< overlap {
            weights[offset + idx] = 0.0
        }
    }
}

private extension CutsceneMasteringKernels {
    static func downsampleHeight(_ frame: MLXArray, targetHeight: Int) -> MLXArray {
        let height = frame.dim(0)
        let width = frame.dim(1)
        let channels = frame.dim(2)
        if height == targetHeight {
            return frame
        }
        if height.isMultiple(of: targetHeight) {
            let factor = height / targetHeight
            return MLX.mean(frame.reshaped([targetHeight, factor, width, channels]), axis: 1)
        }
        let weights = areaWeightMatrix(inputLength: height, outputLength: targetHeight)
        return MLX.matmul(weights, frame.reshaped([height, width * channels]))
            .reshaped([targetHeight, width, channels])
    }

    static func downsampleWidth(_ frame: MLXArray, targetWidth: Int) -> MLXArray {
        let height = frame.dim(0)
        let width = frame.dim(1)
        let channels = frame.dim(2)
        if width == targetWidth {
            return frame
        }
        if width.isMultiple(of: targetWidth) {
            let factor = width / targetWidth
            return MLX.mean(frame.reshaped([height, targetWidth, factor, channels]), axis: 2)
        }
        let weights = areaWeightMatrix(inputLength: width, outputLength: targetWidth)
        let transposed = frame.transposed(0, 2, 1)
        return MLX.matmul(transposed, weights.transposed()).transposed(0, 2, 1)
    }

    static func areaWeightMatrix(inputLength: Int, outputLength: Int) -> MLXArray {
        let ratio = Double(inputLength) / Double(outputLength)
        var weights = [Float](repeating: 0.0, count: outputLength * inputLength)
        for outIdx in 0 ..< outputLength {
            let lo = Double(outIdx) * ratio
            let hi = Double(outIdx + 1) * ratio
            let firstIn = Swift.max(0, Int(Foundation.floor(lo)))
            let lastIn = Swift.max(firstIn, Swift.min(inputLength - 1, Int(Foundation.ceil(hi)) - 1))
            let rowBase = outIdx * inputLength
            var rowSum = 0.0
            for inIdx in firstIn ... lastIn {
                let overlap = Swift.max(0.0, Swift.min(hi, Double(inIdx + 1)) - Swift.max(lo, Double(inIdx)))
                let contribution = overlap / ratio
                weights[rowBase + inIdx] = Float(contribution)
                rowSum += contribution
            }
            if rowSum > 0.0 {
                let invSum = Float(1.0 / rowSum)
                for inIdx in firstIn ... lastIn {
                    weights[rowBase + inIdx] *= invSum
                }
            }
        }
        return MLXArray(weights, [outputLength, inputLength])
    }
}

private extension CutsceneMasteringKernels {
    static func applySpatialEdgeAware3x3(_ frames: MLXArray, strength: Float) -> MLXArray {
        let frameCount = frames.dim(0)
        let alphaSpatial = strength / (strength + Float(1.0))
        let sigmaRange = Float(0.05) + Float(0.04) * Swift.min(strength, Float(10.0))
        let negInvTwoSigmaSq = Float(-1.0) / (Float(2.0) * sigmaRange * sigmaRange)
        var chunks: [MLXArray] = []
        var start = 0
        while start < frameCount {
            let end = Swift.min(frameCount, start + spatialChunkFrames)
            let filtered = spatialChunkEdgeAware3x3(
                frames[start ..< end],
                alphaSpatial: alphaSpatial,
                negInvTwoSigmaSq: negInvTwoSigmaSq
            )
            eval(filtered)
            chunks.append(filtered)
            start = end
        }
        return chunks.count == 1 ? chunks[0] : MLX.concatenated(chunks, axis: 0)
    }

    static func spatialChunkEdgeAware3x3(
        _ chunk: MLXArray,
        alphaSpatial: Float,
        negInvTwoSigmaSq: Float
    ) -> MLXArray {
        let height = chunk.dim(1)
        let width = chunk.dim(2)
        let pad = MLX.padded(
            chunk,
            widths: [IntOrPair(0), IntOrPair(1), IntOrPair(1), IntOrPair(0)],
            mode: .edge
        )
        var numerator = chunk
        var denominator = MLXArray.ones([chunk.dim(0), height, width, 1], dtype: .float32)
        let offsets: [(Int, Int, Float)] = [
            (-1, -1, 0.5), (-1, 0, 1.0), (-1, 1, 0.5),
            (0, -1, 1.0), (0, 1, 1.0),
            (1, -1, 0.5), (1, 0, 1.0), (1, 1, 0.5)
        ]
        for (dy, dx, spatialWeight) in offsets {
            let neighbor = pad[0..., (1 + dy) ..< (1 + dy + height), (1 + dx) ..< (1 + dx + width), 0...]
            let diff = neighbor - chunk
            let diffSq = MLX.mean(diff * diff, axis: -1, keepDims: true)
            let weight = (alphaSpatial * spatialWeight) * MLX.exp(diffSq * negInvTwoSigmaSq)
            numerator = numerator + weight * neighbor
            denominator = denominator + weight
        }
        return numerator / denominator
    }

    static func applyTemporalIIR(_ frames: MLXArray, strength: Float) -> MLXArray {
        let frameCount = frames.dim(0)
        let maxMemory = strength / (strength + Float(1.0))
        let sigmaTemporal = Float(0.05) + Float(0.04) * Swift.min(strength, Float(10.0))
        let negInvTwoSigmaSq = Float(-1.0) / (Float(2.0) * sigmaTemporal * sigmaTemporal)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(frameCount)
        var previous = frames[0 ..< 1]
        outputs.append(previous)
        for idx in 1 ..< frameCount {
            let current = frames[idx ..< (idx + 1)]
            let diff = current - previous
            let diffSq = MLX.mean(diff * diff, axis: -1, keepDims: true)
            let blend = maxMemory * MLX.exp(diffSq * negInvTwoSigmaSq)
            let filtered = (Float(1.0) - blend) * current + blend * previous
            previous = filtered
            if idx.isMultiple(of: 8) {
                eval(previous)
            }
            outputs.append(filtered)
        }
        return MLX.concatenated(outputs, axis: 0)
    }

    static func computeLuma(_ frames: MLXArray) -> MLXArray {
        if frames.dim(-1) == 3 {
            let weights = MLXArray([Float(0.299), Float(0.587), Float(0.114)]).reshaped(1, 1, 1, 3)
            return MLX.sum(frames * weights, axis: -1, keepDims: true)
        }
        return MLX.mean(frames, axis: -1, keepDims: true)
    }
}
