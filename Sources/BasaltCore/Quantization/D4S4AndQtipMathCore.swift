import Foundation

public enum D4S4Constants {
    public static let valuesPerCode = 4
    public static let codebookSize = 256
    public static let columnsPerLadderScale = 64
    public static let columnsPerLadderIndexByte = 2 * columnsPerLadderScale
    public static let ladderSize = 16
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
        let tableFloats: [Float]
        let ladder: [Float]
        var codes: [UInt8]
        var rowScales: [Float]
        var ladderIndices: [UInt8]
    }

    public static func canonicalCodebook() -> [Int8] {
        var candidates: [(normSq: Int, v: (Int8, Int8, Int8, Int8))] = []
        candidates.reserveCapacity(320)
        for a in -3 ... 3 {
            for b in -3 ... 3 {
                for c in -3 ... 3 {
                    for d in -3 ... 3 {
                        let sum = a + b + c + d
                        let normSq = a * a + b * b + c * c + d * d
                        if (sum & 1) == 0, normSq <= 10 {
                            candidates.append((normSq, (Int8(a), Int8(b), Int8(c), Int8(d))))
                        }
                    }
                }
            }
        }
        candidates.sort { lhs, rhs in
            if lhs.normSq != rhs.normSq { return lhs.normSq < rhs.normSq }
            return lhs.v < rhs.v
        }
        var flat = [Int8]()
        flat.reserveCapacity(D4S4Constants.codebookSize * D4S4Constants.valuesPerCode)
        for item in candidates.prefix(D4S4Constants.codebookSize) {
            flat.append(item.v.0)
            flat.append(item.v.1)
            flat.append(item.v.2)
            flat.append(item.v.3)
        }
        return flat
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
        guard !codesOv, !ladderOv else {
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
        return output
    }

    public static func quantizeRows(
        _ weights: [Float],
        rows: Int,
        columns: Int
    ) throws(BasaltError) -> D4S4Payload {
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
        let table = canonicalCodebook()
        let ladder = canonicalLadder()
        let groupsPerRow = columns / D4S4Constants.columnsPerLadderScale
        let codesPerRow = columns / D4S4Constants.valuesPerCode
        var ws = QuantizeWorkspace(
            weights: weights,
            columns: columns,
            tableFloats: table.map(Float.init),
            ladder: ladder,
            codes: [UInt8](repeating: 0, count: rows * codesPerRow),
            rowScales: [Float](repeating: 1, count: rows),
            ladderIndices: [UInt8](repeating: 0, count: rows * (groupsPerRow / 2)))
        for row in 0 ..< rows {
            quantizeSingleRow(row: row, workspace: &ws)
        }
        return D4S4Payload(
            codes: ws.codes,
            rowScales: ws.rowScales,
            ladderIndices: ws.ladderIndices,
            ladder: ladder,
            table: table,
            shape: D4S4Shape(rows: rows, columns: columns))
    }
}

extension D4S4MathCore {
    private static func quantizeSingleRow(row: Int, workspace ws: inout QuantizeWorkspace) {
        let columns = ws.columns
        let groupsPerRow = columns / D4S4Constants.columnsPerLadderScale
        let codesPerGroup = D4S4Constants.columnsPerLadderScale / D4S4Constants.valuesPerCode
        let rowStart = row * columns
        var groupMax = [Float](repeating: 0, count: groupsPerRow)
        var rowAbsMax: Float = 0
        for g in 0 ..< groupsPerRow {
            let gStart = rowStart + g * D4S4Constants.columnsPerLadderScale
            var localMax: Float = 0
            for idx in 0 ..< D4S4Constants.columnsPerLadderScale {
                localMax = max(localMax, abs(ws.weights[gStart + idx]))
            }
            groupMax[g] = localMax
            rowAbsMax = max(rowAbsMax, localMax)
        }
        let rowScale = max(rowAbsMax / 2.0, 1e-6)
        ws.rowScales[row] = rowScale
        let codeRowStart = row * (columns / D4S4Constants.valuesPerCode)
        let ladderRowStart = row * (groupsPerRow / 2)
        for g in 0 ..< groupsPerRow {
            let targetRatio = groupMax[g] / (2.0 * rowScale)
            let ladderIdx = bestLadderIndex(targetRatio: targetRatio, ladder: ws.ladder)
            if (g & 1) == 0 {
                ws.ladderIndices[ladderRowStart + (g >> 1)] = UInt8(ladderIdx & 0x0F)
            } else {
                ws.ladderIndices[ladderRowStart + (g >> 1)] |= UInt8((ladderIdx & 0x0F) << 4)
            }
            let invStep = 1.0 / max(rowScale * ws.ladder[ladderIdx], 1e-12)
            let gStart = rowStart + g * D4S4Constants.columnsPerLadderScale
            for sub in 0 ..< codesPerGroup {
                let cStart = gStart + sub * D4S4Constants.valuesPerCode
                ws.codes[codeRowStart + g * codesPerGroup + sub] = nearestD4Code(
                    v0: ws.weights[cStart] * invStep,
                    v1: ws.weights[cStart + 1] * invStep,
                    v2: ws.weights[cStart + 2] * invStep,
                    v3: ws.weights[cStart + 3] * invStep,
                    table: ws.tableFloats)
            }
        }
    }

    private static func bestLadderIndex(targetRatio: Float, ladder: [Float]) -> Int {
        var bestIdx = ladder.count - 1
        var bestErr = Float.greatestFiniteMagnitude
        for (idx, val) in ladder.enumerated() {
            let err = abs(val - targetRatio)
            if err < bestErr {
                bestErr = err
                bestIdx = idx
            }
        }
        return bestIdx
    }

    private static func nearestD4Code(
        v0: Float,
        v1: Float,
        v2: Float,
        v3: Float,
        table: [Float]
    ) -> UInt8 {
        var bestCode = 0
        var bestErr = Float.greatestFiniteMagnitude
        for code in 0 ..< D4S4Constants.codebookSize {
            let base = code * D4S4Constants.valuesPerCode
            let d0 = v0 - table[base]
            let d1 = v1 - table[base + 1]
            let d2 = v2 - table[base + 2]
            let d3 = v3 - table[base + 3]
            let err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
            if err < bestErr {
                bestErr = err
                bestCode = code
            }
        }
        return UInt8(bestCode)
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
