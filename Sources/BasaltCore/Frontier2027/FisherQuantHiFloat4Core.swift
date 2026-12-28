import Foundation

public enum FisherQuantError: Error, Sendable, Equatable, LocalizedError {
    case emptyTensor
    case invalidDimensions(rows: Int, columns: Int)
    case dimensionOverflow
    case countMismatch(expected: Int, actual: Int)
    case nonFiniteWeight(index: Int)
    case nonFiniteFisher(index: Int)
    case negativeFisher(index: Int)
    case zeroTotalFisherSensitivity
    case invalidGroupHierarchy(g1: Int, g2: Int)
    case corruptedPayload(reason: String)

    public var errorDescription: String? {
        switch self {
        case .emptyTensor:
            "HiFloat4: tensor must not be empty"
        case .invalidDimensions(let rows, let columns):
            "HiFloat4: invalid dimensions \(rows)x\(columns)"
        case .dimensionOverflow:
            "HiFloat4: dimension multiplication overflow"
        case .countMismatch(let expected, let actual):
            "HiFloat4: element count mismatch (expected \(expected), got \(actual))"
        case .nonFiniteWeight(let index):
            "HiFloat4: non-finite weight at index \(index)"
        case .nonFiniteFisher(let index):
            "HiFloat4: non-finite Fisher sensitivity at index \(index)"
        case .negativeFisher(let index):
            "HiFloat4: negative Fisher sensitivity at index \(index)"
        case .zeroTotalFisherSensitivity:
            "HiFloat4: total Fisher sensitivity is zero"
        case .invalidGroupHierarchy(let g1, let g2):
            "HiFloat4: invalid group hierarchy g1=\(g1), g2=\(g2)"
        case .corruptedPayload(let reason):
            "HiFloat4: corrupted payload (\(reason))"
        }
    }
}

public struct HiFloat4Config: Sendable, Codable, Equatable {
    public static let defaultGroup1Size = 64
    public static let defaultGroup2Size = 16

    public var group1Size: Int
    public var group2Size: Int

    public init(group1Size: Int = Self.defaultGroup1Size, group2Size: Int = Self.defaultGroup2Size) {
        self.group1Size = group1Size
        self.group2Size = group2Size
    }

    public func validate() throws(FisherQuantError) {
        guard group1Size > 0, group2Size > 0,
              group2Size.isMultiple(of: 2),
              group1Size.isMultiple(of: group2Size) else {
            throw .invalidGroupHierarchy(g1: group1Size, g2: group2Size)
        }
    }
}

public struct HiFloat4Layout: Sendable, Codable, Equatable {
    public let experts: Int
    public let originalRows: Int
    public let originalColumns: Int
    public let paddedColumns: Int
    public let group1Size: Int
    public let group2Size: Int

    public init(
        experts: Int,
        originalRows: Int,
        originalColumns: Int,
        paddedColumns: Int,
        group1Size: Int,
        group2Size: Int
    ) {
        self.experts = experts
        self.originalRows = originalRows
        self.originalColumns = originalColumns
        self.paddedColumns = paddedColumns
        self.group1Size = group1Size
        self.group2Size = group2Size
    }
}

public struct HiFloat4Tensor: Sendable, Equatable {
    public let layout: HiFloat4Layout
    public let packedCodes: [UInt8]
    public let tensorScales: [Float]
    public let group1ScalesE8M0: [UInt8]
    public let group2ScalesFP16: [UInt16]
    public let weightedMSE: Double

    public var experts: Int { layout.experts }
    public var originalRows: Int { layout.originalRows }
    public var originalColumns: Int { layout.originalColumns }
    public var paddedColumns: Int { layout.paddedColumns }
    public var group1Size: Int { layout.group1Size }
    public var group2Size: Int { layout.group2Size }

    public init(
        layout: HiFloat4Layout,
        packedCodes: [UInt8],
        tensorScales: [Float],
        group1ScalesE8M0: [UInt8],
        group2ScalesFP16: [UInt16],
        weightedMSE: Double
    ) {
        self.layout = layout
        self.packedCodes = packedCodes
        self.tensorScales = tensorScales
        self.group1ScalesE8M0 = group1ScalesE8M0
        self.group2ScalesFP16 = group2ScalesFP16
        self.weightedMSE = weightedMSE
    }
}

public enum FisherQuantHiFloat4Core {
    public static let effectiveBitsPerWeight = 5.125

    public static func quantizeE2M1Code(_ value: Float) -> UInt8 {
        CHALICEQuantizerCore.quantizeE2M1Code(value)
    }

    public static func decodeE2M1Code(_ code: UInt8) -> Float {
        CHALICEQuantizerCore.decodeE2M1Code(code)
    }

    public static func paddedColumnCount(columns: Int, group1Size: Int) throws(FisherQuantError) -> Int {
        guard columns > 0 else { throw .invalidDimensions(rows: 1, columns: columns) }
        guard group1Size > 0 else { throw .invalidGroupHierarchy(g1: group1Size, g2: 1) }
        let rem = columns % group1Size
        let pad = rem == 0 ? 0 : (group1Size - rem)
        let (padded, overflow) = columns.addingReportingOverflow(pad)
        guard !overflow else { throw .dimensionOverflow }
        return padded
    }

    public static func quantize2D(
        _ weights: [Float],
        rows: Int,
        columns: Int,
        fisher: [Float]? = nil,
        config: HiFloat4Config = .init()
    ) throws(FisherQuantError) -> HiFloat4Tensor {
        try quantize3D(weights, experts: 1, rows: rows, columns: columns, fisher: fisher, config: config)
    }

    public static func quantize3D(
        _ weights: [Float],
        experts: Int,
        rows: Int,
        columns: Int,
        fisher: [Float]? = nil,
        config: HiFloat4Config = .init()
    ) throws(FisherQuantError) -> HiFloat4Tensor {
        try config.validate()
        let spec = try validateInput(weights, experts: experts, rows: rows, columns: columns, fisher: fisher, config: config)
        var state = QuantizeState(weights: weights, fisher: fisher, spec: spec)
        for expert in 0 ..< experts {
            quantizeExpert(expert: expert, state: &state)
        }
        let finalMSE = state.weightSum > 0.0 ? state.errorSum / state.weightSum : 0.0
        return HiFloat4Tensor(
            layout: spec.layout,
            packedCodes: state.packedCodes,
            tensorScales: state.tensorScales,
            group1ScalesE8M0: state.g1Scales,
            group2ScalesFP16: state.g2Scales,
            weightedMSE: finalMSE
        )
    }

    public static func dequantize(_ tensor: HiFloat4Tensor) throws(FisherQuantError) -> [Float] {
        let spec = try validatePayload(tensor)
        var output = [Float](repeating: 0.0, count: spec.originalElements)
        for expert in 0 ..< tensor.experts {
            try dequantizeExpert(expert: expert, tensor: tensor, spec: spec, into: &output)
        }
        return output
    }
}

extension FisherQuantHiFloat4Core {
    fileprivate struct TensorSpec {
        let layout: HiFloat4Layout
        let g1PerRow: Int
        let g2PerRow: Int
        let g2PerG1: Int
        let originalElements: Int
        let packedBytes: Int
        let totalG1: Int
        let totalG2: Int
    }

    fileprivate struct QuantizeState {
        let weights: [Float]
        let fisher: [Float]?
        let spec: TensorSpec
        var packedCodes: [UInt8]
        var tensorScales: [Float]
        var g1Scales: [UInt8]
        var g2Scales: [UInt16]
        var errorSum = 0.0
        var weightSum = 0.0

        init(weights: [Float], fisher: [Float]?, spec: TensorSpec) {
            self.weights = weights
            self.fisher = fisher
            self.spec = spec
            self.packedCodes = [UInt8](repeating: 0, count: spec.packedBytes)
            self.tensorScales = [Float](repeating: 0, count: spec.layout.experts)
            self.g1Scales = [UInt8](repeating: 0, count: spec.totalG1)
            self.g2Scales = [UInt16](repeating: 0, count: spec.totalG2)
        }
    }

    fileprivate struct RowScaleSlice {
        let dstRowIdx: Int
        let srcRowBase: Int
        let s0: Float
        let s1: Float
        let g2Col: Int
        let g2OutIdx: Int
    }

    fileprivate static func checkedMul(_ a: Int, _ b: Int) throws(FisherQuantError) -> Int {
        let (product, overflow) = a.multipliedReportingOverflow(by: b)
        guard !overflow else { throw .dimensionOverflow }
        return product
    }

    fileprivate static func makeSpec(
        experts: Int,
        rows: Int,
        columns: Int,
        config: HiFloat4Config
    ) throws(FisherQuantError) -> TensorSpec {
        try config.validate()
        guard experts > 0, rows > 0, columns > 0 else {
            throw .invalidDimensions(rows: rows, columns: columns)
        }
        let paddedCols = try paddedColumnCount(columns: columns, group1Size: config.group1Size)
        let rowCount = try checkedMul(experts, rows)
        let origElems = try checkedMul(rowCount, columns)
        let padElems = try checkedMul(rowCount, paddedCols)
        let g1PerRow = paddedCols / config.group1Size
        let g2PerRow = paddedCols / config.group2Size
        let layout = HiFloat4Layout(
            experts: experts,
            originalRows: rows,
            originalColumns: columns,
            paddedColumns: paddedCols,
            group1Size: config.group1Size,
            group2Size: config.group2Size
        )
        return TensorSpec(
            layout: layout,
            g1PerRow: g1PerRow,
            g2PerRow: g2PerRow,
            g2PerG1: config.group1Size / config.group2Size,
            originalElements: origElems,
            packedBytes: padElems / 2,
            totalG1: try checkedMul(rowCount, g1PerRow),
            totalG2: try checkedMul(rowCount, g2PerRow)
        )
    }

    fileprivate static func validateInput(
        _ weights: [Float],
        experts: Int,
        rows: Int,
        columns: Int,
        fisher: [Float]?,
        config: HiFloat4Config
    ) throws(FisherQuantError) -> TensorSpec {
        if weights.isEmpty { throw .emptyTensor }
        let spec = try makeSpec(experts: experts, rows: rows, columns: columns, config: config)
        guard weights.count == spec.originalElements else {
            throw .countMismatch(expected: spec.originalElements, actual: weights.count)
        }
        for i in weights.indices where !weights[i].isFinite {
            throw .nonFiniteWeight(index: i)
        }
        if let fisher {
            try validateFisher(fisher, expectedCount: weights.count)
        }
        return spec
    }

    fileprivate static func validateFisher(_ fisher: [Float], expectedCount: Int) throws(FisherQuantError) {
        guard fisher.count == expectedCount else {
            throw .countMismatch(expected: expectedCount, actual: fisher.count)
        }
        var totalFisher = 0.0
        for i in fisher.indices {
            let val = fisher[i]
            guard val.isFinite else { throw .nonFiniteFisher(index: i) }
            guard val >= 0 else { throw .negativeFisher(index: i) }
            totalFisher += Double(val)
        }
        guard totalFisher > 0 else { throw .zeroTotalFisherSensitivity }
    }
}

extension FisherQuantHiFloat4Core {
    fileprivate static func quantizeExpert(expert: Int, state: inout QuantizeState) {
        let layout = state.spec.layout
        let perExpert = layout.originalRows * layout.originalColumns
        let start = expert * perExpert
        var maxAbs: Float = 0.0
        for i in start ..< (start + perExpert) {
            maxAbs = max(maxAbs, abs(state.weights[i]))
        }
        let s0 = maxAbs > 0.0 ? Float(Double(maxAbs) / 6.0) : 0.0
        guard s0.isFinite, s0 > 0.0 else {
            state.tensorScales[expert] = 0.0
            for row in 0 ..< layout.originalRows {
                let rowBase = start + row * layout.originalColumns
                accumulateSkippedMSE(srcRowBase: rowBase, start: 0, count: layout.originalColumns, state: &state)
            }
            return
        }
        state.tensorScales[expert] = s0
        for row in 0 ..< layout.originalRows {
            quantizeRow(expert: expert, row: row, s0: s0, state: &state)
        }
    }

    fileprivate static func quantizeRow(expert: Int, row: Int, s0: Float, state: inout QuantizeState) {
        let layout = state.spec.layout
        let dstRowIdx = expert * layout.originalRows + row
        let srcRowBase = dstRowIdx * layout.originalColumns
        var uRow = [Float](repeating: 0.0, count: layout.paddedColumns)
        var fRow = state.fisher == nil ? [] : [Float](repeating: 0.0, count: layout.paddedColumns)
        for col in 0 ..< layout.originalColumns {
            uRow[col] = Float(Double(state.weights[srcRowBase + col]) / Double(s0))
            if let fisher = state.fisher { fRow[col] = fisher[srcRowBase + col] }
        }
        for g1Idx in 0 ..< state.spec.g1PerRow {
            let start = g1Idx * layout.group1Size
            let g1Max = blockMaxAbs(uRow, start: start, count: layout.group1Size)
            let (s1Byte, s1Val) = encodeE8M0(Float(Double(g1Max) / 6.0))
            state.g1Scales[dstRowIdx * state.spec.g1PerRow + g1Idx] = s1Byte
            if s1Val == 0.0 {
                accumulateSkippedMSE(srcRowBase: srcRowBase, start: start, count: layout.group1Size, state: &state)
                continue
            }
            for sub in 0 ..< state.spec.g2PerG1 {
                let slice = RowScaleSlice(
                    dstRowIdx: dstRowIdx, srcRowBase: srcRowBase, s0: s0, s1: s1Val,
                    g2Col: start + sub * layout.group2Size,
                    g2OutIdx: dstRowIdx * state.spec.g2PerRow + g1Idx * state.spec.g2PerG1 + sub
                )
                quantizeG2Block(slice: slice, uRow: uRow, fRow: fRow, state: &state)
            }
        }
    }

    fileprivate static func quantizeG2Block(slice: RowScaleSlice, uRow: [Float], fRow: [Float], state: inout QuantizeState) {
        let layout = state.spec.layout
        if layout.group2Size == 16 && state.fisher == nil {
            quantizeUnweighted16(slice, uRow, &state)
            return
        }
        var vSlice = [Float](repeating: 0.0, count: layout.group2Size)
        var fSlice = state.fisher == nil ? [] : [Float](repeating: 0.0, count: layout.group2Size)
        var maxAbsV: Float = 0.0
        for i in 0 ..< layout.group2Size {
            let v = Float(Double(uRow[slice.g2Col + i]) / Double(slice.s1))
            vSlice[i] = v
            if state.fisher != nil { fSlice[i] = fRow[slice.g2Col + i] }
            maxAbsV = max(maxAbsV, abs(v))
        }
        guard maxAbsV > 0.0 else {
            state.g2Scales[slice.g2OutIdx] = 0
            accumulateSkippedMSE(srcRowBase: slice.srcRowBase, start: slice.g2Col, count: layout.group2Size, state: &state)
            return
        }
        let s2Raw = Float(Double(maxAbsV) / 6.0)
        let s2Candidate = selectG2Scale(vSlice: vSlice, fisherSlice: state.fisher == nil ? nil : fSlice, s2Raw: s2Raw)
        let s2FP16 = Float16(s2Candidate)
        guard s2FP16.isFinite, Float(s2FP16) > 0.0 else {
            state.g2Scales[slice.g2OutIdx] = 0
            accumulateSkippedMSE(srcRowBase: slice.srcRowBase, start: slice.g2Col, count: layout.group2Size, state: &state)
            return
        }
        writeG2Codes(slice: slice, vSlice: vSlice.span, s2FP16: s2FP16, state: &state)
    }

    fileprivate static func writeG2Codes(slice: RowScaleSlice, vSlice: Span<Float>, s2FP16: Float16, state: inout QuantizeState) {
        let layout = state.spec.layout
        let s2Val = Float(s2FP16)
        state.g2Scales[slice.g2OutIdx] = s2FP16.bitPattern
        let packedBase = (slice.dstRowIdx * layout.paddedColumns + slice.g2Col) / 2
        for i in 0 ..< layout.group2Size {
            let code = quantizeE2M1Code(Float(Double(vSlice[i]) / Double(s2Val)))
            let byteOffset = packedBase + (i >> 1)
            let prev = state.packedCodes[byteOffset]
            state.packedCodes[byteOffset] = (i & 1) == 0 ? ((prev & 0xF0) | (code & 0x0F)) : ((prev & 0x0F) | ((code & 0x0F) << 4))
            let col = slice.g2Col + i
            if col < layout.originalColumns {
                let recon = ((Double(decodeE2M1Code(code)) * Double(s2Val)) * Double(slice.s1)) * Double(slice.s0)
                let diff = Double(state.weights[slice.srcRowBase + col]) - recon
                let w = Double(state.fisher?[slice.srcRowBase + col] ?? 1.0)
                state.errorSum += w * diff * diff
                state.weightSum += w
            }
        }
    }

    fileprivate static func selectG2Scale(vSlice: [Float], fisherSlice: [Float]?, s2Raw: Float) -> Float {
        if s2Raw < Float(1e-6) { return s2Raw }
        let hasPositiveFisher = fisherSlice?.contains(where: { $0 > 0.0 }) ?? false
        let block = CHALICEQuantizerCore.quantizeBlockCoupled(
            vSlice,
            weights: hasPositiveFisher ? fisherSlice : nil,
            config: CHALICEBlockConfig(format: .nvfp4E4M3, groupSize: vSlice.count)
        )
        let candidate = block.storedScale * block.globalScale
        return candidate.isFinite && candidate > 0.0 ? candidate : s2Raw
    }

    fileprivate static func accumulateSkippedMSE(srcRowBase: Int, start: Int, count: Int, state: inout QuantizeState) {
        let cols = state.spec.layout.originalColumns
        for i in 0 ..< count {
            let col = start + i
            if col >= cols { break }
            let val = Double(state.weights[srcRowBase + col])
            let w = Double(state.fisher?[srcRowBase + col] ?? 1.0)
            state.errorSum += w * val * val
            state.weightSum += w
        }
    }
}

extension FisherQuantHiFloat4Core {
    fileprivate static func quantizeUnweighted16(_ slice: RowScaleSlice, _ uRow: [Float], _ state: inout QuantizeState) {
        var v = SIMD16<Float>(repeating: 0)
        for i in 0 ..< 16 {
            v[i] = uRow[slice.g2Col + i] / slice.s1
        }
        let scale = Float16(CHALICEQuantizerCore.hiFloat4Scale(v))
        guard scale.isFinite, scale > 0 else {
            accumulateSkippedMSE(srcRowBase: slice.srcRowBase, start: slice.g2Col, count: 16, state: &state)
            return
        }
        let values = InlineArray<16, Float> { i in v[i] }
        writeG2Codes(slice: slice, vSlice: values.span, s2FP16: scale, state: &state)
    }

    fileprivate static func validatePayload(_ tensor: HiFloat4Tensor) throws(FisherQuantError) -> TensorSpec {
        let layout = tensor.layout
        let cfg = HiFloat4Config(group1Size: layout.group1Size, group2Size: layout.group2Size)
        let spec = try makeSpec(experts: layout.experts, rows: layout.originalRows, columns: layout.originalColumns, config: cfg)
        guard layout.paddedColumns == spec.layout.paddedColumns else {
            throw .corruptedPayload(reason: "paddedColumns mismatch")
        }
        guard tensor.packedCodes.count == spec.packedBytes,
              tensor.tensorScales.count == layout.experts,
              tensor.group1ScalesE8M0.count == spec.totalG1,
              tensor.group2ScalesFP16.count == spec.totalG2 else {
            throw .corruptedPayload(reason: "buffer length mismatch")
        }
        for s0 in tensor.tensorScales where !s0.isFinite || s0 < 0 {
            throw .corruptedPayload(reason: "invalid tensor scale")
        }
        for byte in tensor.group1ScalesE8M0 where byte == 255 {
            throw .corruptedPayload(reason: "invalid E8M0 NaN sentinel 0xFF")
        }
        for bits in tensor.group2ScalesFP16 {
            let s2 = Float16(bitPattern: bits)
            guard s2.isFinite, s2 >= 0 else {
                throw .corruptedPayload(reason: "invalid group2 scale")
            }
        }
        return spec
    }

    fileprivate static func dequantizeExpert(
        expert: Int,
        tensor: HiFloat4Tensor,
        spec: TensorSpec,
        into output: inout [Float]
    ) throws(FisherQuantError) {
        let s0 = Double(tensor.tensorScales[expert])
        guard s0 > 0.0 else { return }
        let layout = spec.layout
        for row in 0 ..< layout.originalRows {
            let rowIdx = expert * layout.originalRows + row
            let outRowBase = rowIdx * layout.originalColumns
            let packedRowBase = (rowIdx * layout.paddedColumns) / 2
            let g1RowBase = rowIdx * spec.g1PerRow
            let g2RowBase = rowIdx * spec.g2PerRow
            for g1Idx in 0 ..< spec.g1PerRow {
                let s1 = Double(decodeE8M0(tensor.group1ScalesE8M0[g1RowBase + g1Idx]))
                if s1 == 0.0 { continue }
                let g1Start = g1Idx * layout.group1Size
                for sub in 0 ..< spec.g2PerG1 {
                    let s2 = Double(Float16(bitPattern: tensor.group2ScalesFP16[g2RowBase + g1Idx * spec.g2PerG1 + sub]))
                    if s2 == 0.0 { continue }
                    let g2Start = g1Start + sub * layout.group2Size
                    let g2End = min(g2Start + layout.group2Size, layout.originalColumns)
                    if g2Start >= g2End { break }
                    let blockScale = (s2 * s1) * s0
                    for col in g2Start ..< g2End {
                        let byte = tensor.packedCodes[packedRowBase + (col >> 1)]
                        let nibble = (col & 1) == 0 ? (byte & 0x0F) : ((byte >> 4) & 0x0F)
                        let out = Float(Double(decodeE2M1Code(nibble)) * blockScale)
                        guard out.isFinite else {
                            throw .corruptedPayload(reason: "non-finite dequantized value")
                        }
                        output[outRowBase + col] = out
                    }
                }
            }
        }
    }

    fileprivate static func blockMaxAbs(_ values: [Float], start: Int, count: Int) -> Float {
        var peak: Float = 0.0
        for i in start ..< (start + count) {
            peak = max(peak, abs(values[i]))
        }
        return peak
    }

    fileprivate static func encodeE8M0(_ raw: Float) -> (UInt8, Float) {
        guard raw.isFinite, raw > 0.0 else { return (0, 0.0) }
        let exp = Int(floor(log2(Double(raw))))
        if exp < -126 { return (0, 0.0) }
        let clampedExp = min(exp, 127)
        return (UInt8(clampedExp + 127), Float(Foundation::exp2(Double(clampedExp))))
    }

    fileprivate static func decodeE8M0(_ byte: UInt8) -> Float {
        guard byte > 0, byte < 255 else { return 0.0 }
        return Float(Foundation::exp2(Double(Int(byte) - 127)))
    }
}
