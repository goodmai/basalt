import Foundation

public struct NSALearnedConfig: Sendable, Codable, Equatable {
    public var hiddenSize: Int
    public var numHeads: Int
    public var numKVHeads: Int
    public var blockSize: Int
    public var blockStride: Int
    public var topBlocks: Int
    public var slidingWindow: Int
    public var causal: Bool

    public var headDim: Int {
        numHeads > 0 ? hiddenSize / numHeads : 0
    }

    public var gqaGroupSize: Int {
        numKVHeads > 0 ? numHeads / numKVHeads : 0
    }

    public var attentionScale: Float {
        let d = headDim
        return d > 0 ? 1.0 / Float(d).squareRoot() : 1.0
    }

    public init(
        hiddenSize: Int,
        numHeads: Int,
        numKVHeads: Int? = nil,
        blockSize: Int = 16,
        blockStride: Int? = nil,
        causal: Bool = true
    ) {
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.numKVHeads = numKVHeads ?? numHeads
        self.blockSize = blockSize
        self.blockStride = blockStride ?? blockSize
        self.topBlocks = 2
        self.slidingWindow = blockSize
        self.causal = causal
    }

    public init(_ configure: (inout Self) -> Void) {
        self.hiddenSize = 64
        self.numHeads = 4
        self.numKVHeads = 2
        self.blockSize = 16
        self.blockStride = 8
        self.topBlocks = 2
        self.slidingWindow = 16
        self.causal = true
        configure(&self)
    }

    public func withRouting(topBlocks: Int, slidingWindow: Int) -> Self {
        var copy = self
        copy.topBlocks = topBlocks
        copy.slidingWindow = slidingWindow
        return copy
    }

    public func validate() throws(BasaltError) {
        try validateHeadGeometry()
        try validateBlockGeometry()
    }

    private func validateHeadGeometry() throws(BasaltError) {
        guard hiddenSize > 0, numHeads > 0, numKVHeads > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "NSALearnedConfig requires positive hiddenSize, numHeads, and numKVHeads"
            )
        }
        guard hiddenSize.isMultiple(of: numHeads) else {
            throw BasaltError.invalidRequestStructure(
                details: "hiddenSize \(hiddenSize) must be divisible by numHeads \(numHeads)"
            )
        }
        guard numHeads.isMultiple(of: numKVHeads) else {
            throw BasaltError.invalidRequestStructure(
                details: "numHeads \(numHeads) must be divisible by numKVHeads \(numKVHeads)"
            )
        }
        let (_, gateOverflow) = numHeads.multipliedReportingOverflow(by: 3)
        let (_, kvOverflow) = numKVHeads.multipliedReportingOverflow(by: headDim)
        guard !gateOverflow, !kvOverflow else {
            throw BasaltError.invalidRequestStructure(
                details: "NSALearnedConfig head geometry dimensions overflow Int"
            )
        }
    }

    private func validateBlockGeometry() throws(BasaltError) {
        guard blockSize > 0, blockStride > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "NSALearnedConfig requires positive blockSize and blockStride"
            )
        }
        guard blockStride <= blockSize else {
            throw BasaltError.invalidRequestStructure(
                details: "blockStride \(blockStride) must not exceed blockSize \(blockSize)"
            )
        }
        guard topBlocks > 0, slidingWindow > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "NSALearnedConfig requires positive topBlocks and slidingWindow"
            )
        }
        let (blockWidth, widthOverflow) = blockSize.multipliedReportingOverflow(by: headDim)
        let (_, selectedOverflow) = topBlocks.multipliedReportingOverflow(by: blockSize)
        guard !widthOverflow, blockWidth > 0, !selectedOverflow else {
            throw BasaltError.invalidRequestStructure(
                details: "NSALearnedConfig block dimensions overflow Int"
            )
        }
    }
}

public enum NSALearnedCore: Sendable {
    public static func blockCount(seqLen: Int, blockSize: Int, stride: Int) throws(BasaltError) -> Int {
        guard seqLen >= 0 else {
            throw BasaltError.invalidRequestStructure(details: "seqLen must be non-negative, got \(seqLen)")
        }
        guard blockSize > 0, stride > 0, stride <= blockSize else {
            throw BasaltError.invalidRequestStructure(
                details: "blockCount requires 0 < stride <= blockSize, got blockSize=\(blockSize), stride=\(stride)"
            )
        }
        if seqLen == 0 { return 0 }
        if seqLen <= blockSize { return 1 }
        let tail = seqLen - blockSize
        let (quotient, remainder) = tail.quotientAndRemainder(dividingBy: stride)
        let steps = quotient + (remainder > 0 ? 1 : 0)
        let (total, overflow) = steps.addingReportingOverflow(1)
        guard !overflow else {
            throw BasaltError.invalidRequestStructure(details: "blockCount overflowed Int")
        }
        return total
    }

    public static func paddedLength(seqLen: Int, blockSize: Int, stride: Int) throws(BasaltError) -> Int {
        let blocks = try blockCount(seqLen: seqLen, blockSize: blockSize, stride: stride)
        if blocks == 0 { return 0 }
        let (span, o1) = (blocks - 1).multipliedReportingOverflow(by: stride)
        let (padded, o2) = span.addingReportingOverflow(blockSize)
        guard !o1, !o2 else {
            throw BasaltError.invalidRequestStructure(details: "paddedLength overflowed Int")
        }
        return padded
    }

    public static func blockOverlapWeights(seqLen: Int, blockSize: Int, stride: Int) throws(BasaltError) -> [Float] {
        let numComp = try blockCount(seqLen: seqLen, blockSize: blockSize, stride: stride)
        let numSel = try blockCount(seqLen: seqLen, blockSize: blockSize, stride: blockSize)
        if numComp == 0 || numSel == 0 { return [] }
        let (count, overflow) = numComp.multipliedReportingOverflow(by: numSel)
        guard !overflow else {
            throw BasaltError.invalidRequestStructure(details: "blockOverlapWeights size overflowed Int")
        }
        var weights = [Float](repeating: 0, count: count)
        for c in 0 ..< numComp {
            let cStart = c * stride
            let cEnd = min(seqLen, cStart + blockSize)
            let cLen = max(1, cEnd - cStart)
            let firstSel = cStart / blockSize
            let lastSel = min(numSel - 1, max(firstSel, (cEnd - 1) / blockSize))
            for s in firstSel ... lastSel {
                let sStart = s * blockSize
                let sEnd = min(seqLen, sStart + blockSize)
                let overlap = max(0, min(cEnd, sEnd) - max(cStart, sStart))
                if overlap > 0 {
                    weights[c * numSel + s] = Float(overlap) / Float(cLen)
                }
            }
        }
        return weights
    }

    public static func sigmoidGateWeights(logits: [Float]) throws(BasaltError) -> [[Float]] {
        guard logits.count.isMultiple(of: 3) else {
            throw BasaltError.invalidRequestStructure(
                details: "sigmoidGateWeights expects logits count divisible by 3, got \(logits.count)"
            )
        }
        let rows = logits.count / 3
        var result: [[Float]] = []
        result.reserveCapacity(rows)
        for row in 0 ..< rows {
            let base = row * 3
            let l0 = logits[base]
            let l1 = logits[base + 1]
            let l2 = logits[base + 2]
            guard l0.isFinite, l1.isFinite, l2.isFinite else {
                throw BasaltError.invalidRequestStructure(
                    details: "sigmoidGateWeights received non-finite gate logit"
                )
            }
            result.append([stableSigmoid(l0), stableSigmoid(l1), stableSigmoid(l2)])
        }
        return result
    }

    public static func combineThreeBranches(
        compressed: [Float],
        selected: [Float],
        window: [Float],
        gates: [[Float]],
        headDim: Int
    ) throws(BasaltError) -> [Float] {
        guard headDim > 0 else {
            throw BasaltError.invalidRequestStructure(details: "combineThreeBranches requires positive headDim")
        }
        let (expectedCount, overflow) = gates.count.multipliedReportingOverflow(by: headDim)
        guard !overflow else {
            throw BasaltError.invalidRequestStructure(details: "combineThreeBranches element count overflowed Int")
        }
        guard compressed.count == expectedCount, selected.count == expectedCount, window.count == expectedCount else {
            throw BasaltError.invalidRequestStructure(
                details: "combineThreeBranches branch buffers must each have \(expectedCount) elements"
            )
        }
        var output = [Float](repeating: 0, count: expectedCount)
        for row in 0 ..< gates.count {
            let g = gates[row]
            guard g.count == 3, g[0].isFinite, g[1].isFinite, g[2].isFinite else {
                throw BasaltError.invalidRequestStructure(
                    details: "combineThreeBranches requires 3 finite gate weights per row"
                )
            }
            let base = row * headDim
            for d in 0 ..< headDim {
                let idx = base + d
                output[idx] = g[0] * compressed[idx] + g[1] * selected[idx] + g[2] * window[idx]
            }
        }
        return output
    }

    private static func stableSigmoid(_ value: Float) -> Float {
        if value >= 0 {
            let z = exp(-Double(value))
            return Float(1.0 / (1.0 + z))
        }
        let z = exp(Double(value))
        return Float(z / (1.0 + z))
    }
}
