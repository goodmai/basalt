import Foundation

public enum D4S4Constants {
    public static let valuesPerCode = 4
    public static let codebookSize = 256
    public static let columnsPerLadderScale = 64
    public static let columnsPerLadderIndexByte = 2 * columnsPerLadderScale
    public static let ladderSize = 16
    public static let hadamardBlockSize = 32
}

public struct D4S4Shape: Sendable, Equatable {
    public let rows: Int
    public let columns: Int

    public init(rows: Int, columns: Int) {
        self.rows = rows
        self.columns = columns
    }
}

public struct D4S4Payload: Sendable, Equatable {
    public let codes: [UInt8]
    public let rowScales: [Float]
    public let ladderIndices: [UInt8]
    public let ladder: [Float]
    public let table: [Int8]
    public let shape: D4S4Shape
    public var rows: Int { shape.rows }
    public var columns: Int { shape.columns }

    public init(
        codes: [UInt8],
        rowScales: [Float],
        ladderIndices: [UInt8],
        ladder: [Float],
        table: [Int8],
        shape: D4S4Shape
    ) {
        self.codes = codes
        self.rowScales = rowScales
        self.ladderIndices = ladderIndices
        self.ladder = ladder
        self.table = table
        self.shape = shape
    }
}

public struct QtipTapeLayout: Sendable, Equatable {
    public let vectorWidth: Int
    public let transitionBits: Int
    public let restartColumns: Int
    public let tape: Int

    public init(vectorWidth: Int, transitionBits: Int, restartColumns: Int, tape: Int = 2) {
        self.vectorWidth = vectorWidth
        self.transitionBits = transitionBits
        self.restartColumns = restartColumns
        self.tape = tape
    }
}

public enum D4S4MathCore {
    private struct QuantizeWorkspace {
        let weights: [Float]
        let columns: Int
        let points: [SIMD4<Float>]
        var searches: [D4S4LadderSearch] = []
        var ladderChoices: [Int] = []
        let ladder: [Float]
        var output: RowBuffer
    }

    public static func canonicalCodebook() -> [Int8] {
        D4S4Codebook.legacy
    }

    public static func hadamardSigns(columns: Int, seedKey: String) -> [Float] {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in seedKey.utf8 {
            hash ^= UInt64(byte)
            hash &*= 0x0000_0100_0000_01b3
        }
        var state = hash == 0 ? 0x9e37_79b9_7f4a_7c15 : hash
        let count = max(0, columns)
        var signs = [Float]()
        signs.reserveCapacity(count)
        for _ in 0 ..< count {
            state &+= 0x9e37_79b9_7f4a_7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
            z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
            z ^= z >> 31
            signs.append((z & 1) == 0 ? 1.0 : -1.0)
        }
        return signs
    }

    public static func canonicalLadder() -> [Float] {
        (0 ..< D4S4Constants.ladderSize).map { idx in
            let expVal = -4.0 + 4.0 * Double(idx) / Double(D4S4Constants.ladderSize - 1)
            return Float(Float16(pow(2.0, expVal)))
        }
    }

    public static func validate(_ payload: D4S4Payload) throws(BasaltError) {
        let (rows, columns) = (payload.rows, payload.columns)
        guard rows > 0, columns > 0, columns.isMultiple(of: D4S4Constants.columnsPerLadderIndexByte) else {
            throw .modelConfigurationInvalid(
                path: "d4s4",
                reason: "D4S4 requires positive rows and columns divisible by \(D4S4Constants.columnsPerLadderIndexByte), got \(rows)x\(columns)")
        }
        let (expectedCodes, codesOv) = rows.multipliedReportingOverflow(by: columns / D4S4Constants.valuesPerCode)
        let (expectedLadderIdx, ladderOv) = rows.multipliedReportingOverflow(by: columns / D4S4Constants.columnsPerLadderIndexByte)
        guard !codesOv, !ladderOv, rows <= Int.max / columns else {
            throw .modelConfigurationInvalid(path: "d4s4", reason: "D4S4 tensor dimensions overflow Int for \(rows)x\(columns)")
        }
        let expectedTable = D4S4Constants.codebookSize * D4S4Constants.valuesPerCode
        guard payload.codes.count == expectedCodes,
              payload.rowScales.count == rows,
              payload.ladderIndices.count == expectedLadderIdx,
              payload.ladder.count == D4S4Constants.ladderSize,
              payload.table.count == expectedTable else {
            throw .modelConfigurationInvalid(
                path: "d4s4",
                reason: "D4S4 tensor sizes mismatch for \(rows)x\(columns)")
        }
        _ = try maximumScale(rows: payload.rowScales, ladder: payload.ladder)
    }

    package static func maximumScale(rows: [Float], ladder: [Float]) throws(BasaltError) -> Float {
        func peak(_ values: [Float]) throws(BasaltError) -> Float {
            var magnitude: Float = 0
            for value in values {
                guard value.isFinite else {
                    throw .modelConfigurationInvalid(path: "d4s4", reason: "Non-finite D4S4 scale")
                }
                magnitude = max(magnitude, value.magnitude)
            }
            return magnitude
        }
        return try peak(rows) * peak(ladder)
    }

    public static func dequantizeRows(_ payload: D4S4Payload) throws(BasaltError) -> [Float] {
        try validate(payload)
        let (rows, columns) = (payload.rows, payload.columns)
        var output = [Float](repeating: 0, count: rows * columns)
        let groupsPerRow = columns / D4S4Constants.columnsPerLadderScale
        let codesPerGroup = D4S4Constants.columnsPerLadderScale / D4S4Constants.valuesPerCode
        let codesPerRow = columns / D4S4Constants.valuesPerCode
        let ladderBytesPerRow = groupsPerRow / 2
        for row in 0 ..< rows {
            let rowScale = payload.rowScales[row]
            let codeBase = row * codesPerRow
            let ladderBase = row * ladderBytesPerRow
            let outBase = row * columns
            for group in 0 ..< groupsPerRow {
                let packed = payload.ladderIndices[ladderBase + (group >> 1)]
                let ladderIndex = Int((packed >> ((group & 1) * 4)) & 0x0F)
                let scale = rowScale * payload.ladder[ladderIndex]
                for sub in 0 ..< codesPerGroup {
                    let code = Int(payload.codes[codeBase + group * codesPerGroup + sub])
                    let tBase = code * D4S4Constants.valuesPerCode
                    let dst = outBase + group * D4S4Constants.columnsPerLadderScale + sub * D4S4Constants.valuesPerCode
                    for lane in 0 ..< D4S4Constants.valuesPerCode {
                        output[dst + lane] = scale * Float(payload.table[tBase + lane])
                    }
                }
            }
        }
        guard output.allSatisfy({ $0.isFinite }) else {
            throw .modelConfigurationInvalid(path: "d4s4", reason: "D4S4 weight overflow")
        }
        return output
    }

    public static func quantizeRows(
        _ weights: [Float],
        rows: Int,
        columns: Int
    ) throws(BasaltError) -> D4S4Payload {
        try validateWeights(weights, rows: rows, columns: columns)
        return encodeRows(weights, rows: 0 ..< rows, columns: columns)
    }
}

extension D4S4MathCore {
    package static func quantizeRowBlocks(_ weights: [Float], rows: Int, columns: Int) async throws -> D4S4Payload {
        try Task.checkCancellation()
        try validateWeights(weights, rows: rows, columns: columns)
        let height = max(1, 32_768 / columns)
        if rows <= height { return encodeRows(weights, rows: 0 ..< rows, columns: columns) }
        let parallelism = min(8, max(1, ProcessInfo.processInfo.activeProcessorCount))
        return try await withThrowingTaskGroup(of: (Int, D4S4Payload).self) { group in
            var output = RowBuffer(rows: rows, columns: columns)
            for start in stride(from: 0, to: rows, by: height) {
                if start / height >= parallelism, let (row, block) = try await group.next() {
                    output.store(block, at: row)
                }
                try Task.checkCancellation()
                let range = start ..< min(start + height, rows)
                group.addTask {
                    try Task.checkCancellation()
                    return (start, encodeRows(weights, rows: range, columns: columns))
                }
            }
            for try await (row, block) in group {
                try Task.checkCancellation()
                output.store(block, at: row)
            }
            return output.payload(columns: columns, ladder: canonicalLadder())
        }
    }

    private struct RowBuffer {
        var codes: [UInt8]
        var rowScales: [Float]
        var ladderIndices: [UInt8]

        init(rows: Int, columns: Int) {
            codes = .init(repeating: 0, count: rows * (columns / D4S4Constants.valuesPerCode))
            rowScales = .init(repeating: 1, count: rows)
            ladderIndices = .init(repeating: 0, count: rows * (columns / D4S4Constants.columnsPerLadderIndexByte))
        }

        mutating func store(_ block: D4S4Payload, at start: Int) {
            let code = start * (block.columns / D4S4Constants.valuesPerCode)
            let byte = start * (block.columns / D4S4Constants.columnsPerLadderIndexByte)
            codes.replaceSubrange(code ..< code + block.codes.count, with: block.codes)
            rowScales.replaceSubrange(start ..< start + block.rows, with: block.rowScales)
            ladderIndices.replaceSubrange(byte ..< byte + block.ladderIndices.count, with: block.ladderIndices)
        }

        func payload(columns: Int, ladder: [Float]) -> D4S4Payload {
            D4S4Payload(
                codes: codes, rowScales: rowScales, ladderIndices: ladderIndices, ladder: ladder,
                table: D4S4Codebook.centered, shape: D4S4Shape(rows: rowScales.count, columns: columns))
        }
    }

    private static func validateWeights(_ weights: [Float], rows: Int, columns: Int) throws(BasaltError) {
        let (totalWeights, weightOv) = rows.multipliedReportingOverflow(by: columns)
        guard rows > 0, columns > 0, !weightOv,
              columns.isMultiple(of: D4S4Constants.columnsPerLadderIndexByte),
              weights.count == totalWeights else {
            throw .modelConfigurationInvalid(
                path: "d4s4",
                reason: "D4S4 quantization requires \(rows)x\(columns) with columns divisible by \(D4S4Constants.columnsPerLadderIndexByte)")
        }
        guard weights.allSatisfy(\.isFinite) else {
            throw .modelConfigurationInvalid(
                path: "d4s4",
                reason: "D4S4 quantization rejects non-finite (NaN/Inf) weights")
        }
    }

    private static func encodeRows(_ weights: [Float], rows: Range<Int>, columns: Int) -> D4S4Payload {
        let table = D4S4Codebook.centered
        let ladder = canonicalLadder()
        var ws = QuantizeWorkspace(
            weights: weights,
            columns: columns,
            points: stride(from: 0, to: table.count, by: 4).map { offset in
                SIMD4<Float>(
                    Float(table[offset]), Float(table[offset + 1]),
                    Float(table[offset + 2]), Float(table[offset + 3]))
            },
            ladder: ladder,
            output: RowBuffer(rows: rows.count, columns: columns))
        for row in rows {
            quantizeSingleRow(row: row - rows.lowerBound, start: row * columns, workspace: &ws)
        }
        return ws.output.payload(columns: columns, ladder: ladder)
    }
}

extension D4S4MathCore {
    private struct RowSearchState {
        let peak: Float
        let upper: Float
        var scale: Float
        var gain: Double
        var choices: [Int]
    }

    private static func quantizeSingleRow(row: Int, start: Int, workspace ws: inout QuantizeWorkspace) {
        let stats = rowScaleCandidates(ws.weights[start ..< start + ws.columns])
        let groups = ws.columns / D4S4Constants.columnsPerLadderScale
        ws.searches.removeAll(keepingCapacity: true)
        for group in 0 ..< groups {
            ws.searches.append(D4S4LadderSearch(
                weights: ws.weights,
                offset: start + group * D4S4Constants.columnsPerLadderScale,
                peak: stats.peak,
                points: ws.points))
        }
        var state = RowSearchState(
            peak: stats.peak, upper: stats.upper, scale: stats.candidates[0],
            gain: 0.0, choices: [Int](repeating: 0, count: groups))
        for candidate in stats.candidates {
            let total = evaluateRowGain(scale: candidate, peak: stats.peak, workspace: &ws)
            if total > state.gain {
                state.gain = total
                state.scale = candidate
                state.choices = ws.ladderChoices
            }
        }
        refineRowScale(state: &state, workspace: &ws)
        ws.output.rowScales[row] = state.scale
        for group in 0 ..< groups {
            let index = state.choices[group]
            let codes = ws.searches[group].codes(scale: state.scale, ladder: ws.ladder, peak: stats.peak, index: index)
            let byte = (row * groups + group) / 2
            ws.output.ladderIndices[byte] |= UInt8(index) << ((group & 1) * 4)
            let offset = (row * groups + group) * 16
            for lane in 0 ..< 16 {
                ws.output.codes[offset + lane] = codes[lane]
            }
        }
    }

    private static func evaluateRowGain(
        scale: Float, peak: Float, workspace ws: inout QuantizeWorkspace
    ) -> Double {
        ws.ladderChoices.removeAll(keepingCapacity: true)
        var total = 0.0
        for group in ws.searches.indices {
            let choice = ws.searches[group].bestLadderChoice(scale: scale, ladder: ws.ladder, peak: peak)
            ws.ladderChoices.append(choice.index)
            total += Double(choice.gain)
        }
        return total
    }

    private static func refineRowScale(state: inout RowSearchState, workspace ws: inout QuantizeWorkspace) {
        let minScale = Double(Float.leastNormalMagnitude)
        let maxScale = Double(state.upper)
        for _ in 0 ..< 2 {
            guard state.gain > 0 else { return }
            var dotTotal = 0.0
            var normSqTotal = 0.0
            for group in ws.searches.indices {
                let moment = ws.searches[group].moments(
                    scale: state.scale, ladder: ws.ladder, peak: state.peak, index: state.choices[group])
                dotTotal += moment.dotSum
                normSqTotal += moment.normSqSum
            }
            guard normSqTotal > 0, dotTotal > 0 else { return }
            let raw = Double(state.peak) * (dotTotal / normSqTotal)
            guard raw.isFinite, raw > 0 else { return }
            let refined = Float(min(maxScale, max(minScale, raw)))
            guard refined != state.scale else { return }
            let candidateGain = evaluateRowGain(scale: refined, peak: state.peak, workspace: &ws)
            guard candidateGain > state.gain else { return }
            state.gain = candidateGain
            state.scale = refined
            state.choices = ws.ladderChoices
        }
    }

    private static func rowScaleCandidates(
        _ row: ArraySlice<Float>
    ) -> (peak: Float, upper: Float, candidates: [Float]) {
        var peak = Float.leastNormalMagnitude * 16
        var squares = 0.0
        for value in row {
            peak = max(peak, abs(value))
            squares += Double(value) * Double(value)
        }
        let rms = (squares / Double(row.count)).squareRoot()
        let upper = (Float.greatestFiniteMagnitude / 3).nextDown
        let upperDouble = Double(upper)
        var candidates: [Float] = [min(upper, peak * 0.5)]
        let peakThird = min(upper, peak / 3)
        if peakThird > 0, peakThird != candidates[0] {
            candidates.append(peakThird)
        }
        if rms > 0 {
            let multipliers = [0.6, 1.0, 1.5, 2.4, 3.8]
            for mult in multipliers {
                let value = Float(min(upperDouble, rms * mult))
                if value > 0, value.isFinite, !candidates.contains(value) {
                    candidates.append(value)
                }
            }
        }
        return (peak, upper, candidates)
    }
}

public enum QtipGaussianMathCore {
    public static let stateBits = 16
    public static let columnClasses = 4

    public static func validate(
        _ layout: QtipTapeLayout,
        allowExpertRange: Bool = false
    ) throws(BasaltError) {
        guard layout.tape == 2 else {
            throw .modelConfigurationInvalid(path: "qtip_gaussian.tape", reason: "QtipGaussian requires tape == 2, got \(layout.tape)")
        }
        if allowExpertRange {
            guard layout.vectorWidth == 2, (3 ... 10).contains(layout.transitionBits), layout.restartColumns == 0 else {
                throw .modelConfigurationInvalid(
                    path: "qtip_gaussian",
                    reason: "QtipGaussianExperts requires vector_width=2, transition_bits in 3...10, restart_columns=0")
            }
            return
        }
        let valid: Bool = switch (layout.vectorWidth, layout.transitionBits, layout.restartColumns) {
        case (2, 4, 0), (2, 6, 0), (2, 8, 0), (4, 8, 0),
             (4, 6, 64), (4, 7, 64), (4, 8, 64),
             (4, 6, 128), (4, 7, 128), (4, 8, 128):
            true
        default:
            false
        }
        guard valid else {
            throw .modelConfigurationInvalid(
                path: "qtip_gaussian",
                reason: "Unsupported QtipGaussian layout (\(layout.vectorWidth), \(layout.transitionBits), \(layout.restartColumns))")
        }
    }

    public static func codeRowBytes(_ layout: QtipTapeLayout, columns: Int) throws(BasaltError) -> Int {
        let blockColumns = layout.restartColumns == 0 ? columns : layout.restartColumns
        guard columns > 0, blockColumns > 0, columns.isMultiple(of: blockColumns), blockColumns.isMultiple(of: layout.vectorWidth) else {
            throw .modelConfigurationInvalid(
                path: "qtip_gaussian",
                reason: "Invalid QtipGaussian column count \(columns) for blockColumns \(blockColumns) and vectorWidth \(layout.vectorWidth)")
        }
        let steps = columns / layout.vectorWidth
        let blocks = columns / blockColumns
        let bits = steps * layout.transitionBits + blocks * (stateBits - layout.transitionBits)
        let bytes = (bits + 7) / 8
        return layout.restartColumns != 0 ? ((bytes + 15) / 16) * 16 : bytes
    }

    public static func statesToLevels(_ states: [UInt16], vectorWidth: Int) -> [Int8] {
        var levels = [Int8]()
        levels.reserveCapacity(states.count * vectorWidth)
        for state in states {
            var h = UInt32(state) &* 3_486_300_223 &+ 1_481_329_315
            h ^= h >> 16
            h &*= 0x85EB_CA6B
            h ^= h >> 16
            var pairs = (h & 0x3333_3333) &+ ((h >> 2) & 0x3333_3333)
            pairs = (pairs & 0x0F0F_0F0F) &+ ((pairs >> 4) & 0x0F0F_0F0F)
            let dither = (3 &* (h & 0x0F0F_0F0F)) & 0x0F0F_0F0F
            let packed = ((pairs << 3) &+ dither &+ 0x4A4A_4A4A) ^ 0x8080_8080
            for lane in 0 ..< vectorWidth {
                let byte = UInt8(truncatingIfNeeded: packed >> (lane * 8))
                levels.append(Int8(bitPattern: byte))
            }
        }
        return levels
    }

    private static func validateAnyLayout(_ layout: QtipTapeLayout) throws(BasaltError) {
        if (try? validate(layout, allowExpertRange: true)) != nil { return }
        try validate(layout, allowExpertRange: false)
    }

    public static func extractStates(
        codes: [UInt8],
        rows: Int,
        rowBytes: Int,
        columns: Int,
        layout: QtipTapeLayout
    ) -> [UInt16] {
        guard (try? validateAnyLayout(layout)) != nil,
              rows > 0, rowBytes > 0, columns > 0,
              codes.count >= rows * rowBytes else {
            return []
        }
        let blockColumns = layout.restartColumns == 0 ? columns : layout.restartColumns
        guard columns.isMultiple(of: blockColumns), blockColumns.isMultiple(of: layout.vectorWidth) else {
            return []
        }
        let stepsPerRow = columns / layout.vectorWidth
        let stepsPerBlock = blockColumns / layout.vectorWidth
        let blockBits = stateBits + (stepsPerBlock - 1) * layout.transitionBits
        var result = [UInt16](repeating: 0, count: rows * stepsPerRow)
        for row in 0 ..< rows {
            let rowStart = row * rowBytes
            let outStart = row * stepsPerRow
            for step in 0 ..< stepsPerRow {
                let blockIndex = step / stepsPerBlock
                let stepInBlock = step % stepsPerBlock
                let bitOffset = (blockIndex + 1) * blockBits - stateBits - stepInBlock * layout.transitionBits
                let byteIdx = bitOffset >> 3
                let shift = bitOffset & 7
                let b0 = byteIdx < rowBytes ? UInt32(codes[rowStart + byteIdx]) : 0
                let b1 = (byteIdx + 1) < rowBytes ? UInt32(codes[rowStart + byteIdx + 1]) : 0
                let b2 = (byteIdx + 2) < rowBytes ? UInt32(codes[rowStart + byteIdx + 2]) : 0
                let word = b0 | (b1 << 8) | (b2 << 16)
                result[outStart + step] = UInt16((word >> shift) & 0xFFFF)
            }
        }
        return result
    }

    public static func dequantizeRows(
        codes: [UInt8],
        rowScales: [Float],
        rows: Int,
        columns: Int,
        layout: QtipTapeLayout,
        codebook: UzuTrellisCodebook
    ) throws(BasaltError) -> [Float] {
        try validateAnyLayout(layout)
        let rowBytes = try codeRowBytes(layout, columns: columns)
        let (expectedCodes, ov) = rows.multipliedReportingOverflow(by: rowBytes)
        guard rows > 0, !ov, codes.count == expectedCodes, rowScales.count == rows else {
            throw .modelConfigurationInvalid(
                path: "qtip_gaussian",
                reason: "Expected \(rows * rowBytes) code bytes and \(rows) scales, got \(codes.count) and \(rowScales.count)")
        }
        let states = extractStates(codes: codes, rows: rows, rowBytes: rowBytes, columns: columns, layout: layout)
        let levels = statesToLevels(states, vectorWidth: layout.vectorWidth)
        guard levels.count == rows * columns else {
            throw .modelConfigurationInvalid(path: "qtip_gaussian", reason: "QTIP state decoding produced unexpected length \(levels.count)")
        }
        var output = [Float](repeating: 0, count: rows * columns)
        for row in 0 ..< rows {
            let rowScale = rowScales[row]
            let base = row * columns
            for col in 0 ..< columns {
                let val = codebook.scale * Float(levels[base + col]) + codebook.offsets[col % columnClasses]
                output[base + col] = val * rowScale
            }
        }
        return output
    }

    public static func packTapeRow(
        states: [UInt16],
        layout: QtipTapeLayout,
        columns: Int
    ) throws(BasaltError) -> [UInt8] {
        try validateAnyLayout(layout)
        let rowBytes = try codeRowBytes(layout, columns: columns)
        let stepsPerRow = columns / layout.vectorWidth
        guard states.count == stepsPerRow else {
            throw .modelConfigurationInvalid(
                path: "qtip_gaussian",
                reason: "Expected \(stepsPerRow) QTIP tape states for \(columns) columns, got \(states.count)")
        }
        let blockColumns = layout.restartColumns == 0 ? columns : layout.restartColumns
        let stepsPerBlock = blockColumns / layout.vectorWidth
        let blockBits = stateBits + (stepsPerBlock - 1) * layout.transitionBits
        var bytes = [UInt8](repeating: 0, count: rowBytes)
        let symMask = (1 << layout.transitionBits) - 1
        for blockIdx in 0 ..< (columns / blockColumns) {
            let firstStep = blockIdx * stepsPerBlock
            let blockStartBit = blockIdx * blockBits
            var bits = [UInt8]()
            bits.reserveCapacity(blockBits)
            let initState = Int(states[firstStep])
            for b in stride(from: stateBits - 1, through: 0, by: -1) {
                bits.append(UInt8((initState >> b) & 1))
            }
            for s in 1 ..< stepsPerBlock {
                let sym = Int(states[firstStep + s]) & symMask
                for b in stride(from: layout.transitionBits - 1, through: 0, by: -1) {
                    bits.append(UInt8((sym >> b) & 1))
                }
            }
            for (pos, bit) in bits.reversed().enumerated() where bit == 1 {
                let absBit = blockStartBit + pos
                bytes[absBit >> 3] |= UInt8(1 << (absBit & 7))
            }
        }
        return bytes
    }
}
