import Foundation

public enum MidmaxMicroFormat: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case mxfp4 = "mxfp4", nvfp4 = "nvfp4"

    public var groupSize: Int { self == .mxfp4 ? 32 : 16 }
    public var effectiveBitsPerWeight: Double { 4.0 + 8.0 / Double(groupSize) }
}

public enum MidmaxScaleStrategy: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case absmax = "absmax", midmax = "midmax", zeroBlock = "zero_block"
}

public struct MidmaxHadamardQuantConfig: Sendable, Codable, Equatable {
    public let format: MidmaxMicroFormat
    public let blockSize: Int
    public let hadamardSeed: UInt64?
    public let globalScale: Float
    public let useMidmax, applyHadamard: Bool

    public init(
        format: MidmaxMicroFormat = .mxfp4, blockSize: Int? = nil, hadamardSeed: UInt64? = nil,
        globalScale: Float = 1.0, useMidmax: Bool = true, applyHadamard: Bool = true
    ) throws(BasaltError) {
        let resolvedBlockSize = blockSize ?? format.groupSize
        guard resolvedBlockSize == 16 || resolvedBlockSize == 32 else {
            throw .invalidRequestStructure(details: "Midmax Hadamard blockSize must be 16 or 32, got \(resolvedBlockSize)")
        }
        guard globalScale.isFinite, globalScale > 0 else {
            throw .invalidRequestStructure(details: "Midmax Hadamard globalScale must be finite and positive")
        }
        self.format = format
        self.blockSize = resolvedBlockSize
        self.hadamardSeed = hadamardSeed
        self.globalScale = globalScale
        self.useMidmax = useMidmax
        self.applyHadamard = applyHadamard
    }

    public static func mxfp4(
        hadamardSeed: UInt64? = nil, globalScale: Float = 1.0, useMidmax: Bool = true, applyHadamard: Bool = true
    ) throws(BasaltError) -> MidmaxHadamardQuantConfig {
        try MidmaxHadamardQuantConfig(
            format: .mxfp4, blockSize: 32, hadamardSeed: hadamardSeed,
            globalScale: globalScale, useMidmax: useMidmax, applyHadamard: applyHadamard)
    }

    public static func nvfp4(
        hadamardSeed: UInt64? = nil, globalScale: Float = 1.0, useMidmax: Bool = true, applyHadamard: Bool = true
    ) throws(BasaltError) -> MidmaxHadamardQuantConfig {
        try MidmaxHadamardQuantConfig(
            format: .nvfp4, blockSize: 16, hadamardSeed: hadamardSeed,
            globalScale: globalScale, useMidmax: useMidmax, applyHadamard: applyHadamard)
    }
}

public struct MidmaxQuantMetrics: Sendable, Codable, Equatable {
    public let selectedMSE, standardAbsmaxMSE: Double
    public let midmaxSelectedBlocks, totalBlocks: Int

    public init(selectedMSE: Double, standardAbsmaxMSE: Double, midmaxSelectedBlocks: Int, totalBlocks: Int) {
        self.selectedMSE = selectedMSE
        self.standardAbsmaxMSE = standardAbsmaxMSE
        self.midmaxSelectedBlocks = midmaxSelectedBlocks
        self.totalBlocks = totalBlocks
    }
}

public struct MidmaxBlockSelection: Sendable, Codable, Equatable {
    public let e8m0Byte: UInt8
    public let strategy: MidmaxScaleStrategy
    public let selectedMSE, standardAbsmaxMSE: Double
    public let codes: [UInt8]

    public var exponent: Int { Int(e8m0Byte) - 127 }
    public var scale: Double { MidmaxScaleSelector.e8m0ScaleDouble(forByte: e8m0Byte) }

    public init(
        e8m0Byte: UInt8, strategy: MidmaxScaleStrategy,
        selectedMSE: Double, standardAbsmaxMSE: Double, codes: [UInt8]
    ) {
        self.e8m0Byte = e8m0Byte
        self.strategy = strategy
        self.selectedMSE = selectedMSE
        self.standardAbsmaxMSE = standardAbsmaxMSE
        self.codes = codes
    }
}

public struct MidmaxQuantizedMatrix: Sendable, Codable, Equatable {
    public let format: MidmaxMicroFormat
    public let rows, cols: Int
    public let packedCodes, scalesE8M0: [UInt8]
    public let metrics: MidmaxQuantMetrics

    public init(
        format: MidmaxMicroFormat, rows: Int, cols: Int,
        packedCodes: [UInt8], scalesE8M0: [UInt8], metrics: MidmaxQuantMetrics
    ) {
        self.format = format
        self.rows = rows
        self.cols = cols
        self.packedCodes = packedCodes
        self.scalesE8M0 = scalesE8M0
        self.metrics = metrics
    }
}

public enum MidmaxScaleSelector {
    public static let e2m1MaxMagnitude: Double = 6.0
    public static let e2m1SecondMagnitude: Double = 4.0
    public static let midmaxBoundary: Double = (6.0 * 4.0).squareRoot()
    public static let e2m1Midpoints: [Double] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    public static let e2m1ValuesDouble: [Double] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]
    public static let e2m1Values: [Float] = e2m1ValuesDouble.map { Float($0) }
    public static let e8m0LUT: [Float] = (0 ..< 256).map { e8m0ScaleFloat(forByte: UInt8($0)) }

    public static func clampedExponent(_ exponent: Int) -> Int { min(max(exponent, -127), 127) }
    public static func e8m0Byte(forExponent exponent: Int) -> UInt8 { UInt8(clampedExponent(exponent) + 127) }
    public static func e8m0ScaleDouble(forExponent exponent: Int) -> Double { scalbn(1.0, clampedExponent(exponent)) }
    public static func e8m0ScaleDouble(forByte byte: UInt8) -> Double { byte == 0xFF ? .nan : scalbn(1.0, Int(byte) - 127) }
    public static func e8m0ScaleFloat(forByte byte: UInt8) -> Float { Float(e8m0ScaleDouble(forByte: byte)) }
    public static func quantizeE2M1Code(_ value: Float) -> UInt8 { quantizeE2M1Code(Double(value)) }
    public static func decodeE2M1Code(_ code: UInt8) -> Double { e2m1ValuesDouble[Int(code & 0x0F)] }

    public static func quantizeE2M1Code(_ value: Double) -> UInt8 {
        if value.isNaN { return 0 }
        let signBit: UInt8 = value < 0 ? 8 : 0
        if value.isInfinite { return signBit | 7 }
        return signBit | quantizeE2M1Magnitude(abs(value))
    }

    public static func standardAbsmaxExponent(maxAbs: Double) -> Int {
        clampedExponent(Int(Foundation.ceil(Foundation.log2(maxAbs / e2m1MaxMagnitude))))
    }

    public static func geometricMidmaxExponent(maxAbs: Double) -> Int {
        clampedExponent(Int(Foundation.floor(Foundation.log2(maxAbs / midmaxBoundary))))
    }

    public static func selectScale(
        for block: [Float], format: MidmaxMicroFormat = .mxfp4, useMidmax: Bool = true
    ) throws(BasaltError) -> MidmaxBlockSelection {
        try selectScale(for: block[...], format: format, useMidmax: useMidmax)
    }

    public static func selectScale(
        for block: ArraySlice<Float>, format: MidmaxMicroFormat = .mxfp4, useMidmax: Bool = true
    ) throws(BasaltError) -> MidmaxBlockSelection {
        guard block.count == format.groupSize else {
            throw .invalidRequestStructure(
                details: "Midmax block count \(block.count) does not match \(format.rawValue) groupSize \(format.groupSize)")
        }
        var maxAbs = 0.0
        for value in block {
            guard value.isFinite else {
                throw .invalidRequestStructure(details: "Midmax block contains non-finite value")
            }
            maxAbs = max(maxAbs, abs(Double(value)))
        }
        if maxAbs == 0.0 {
            return MidmaxBlockSelection(
                e8m0Byte: 127, strategy: .zeroBlock, selectedMSE: 0.0,
                standardAbsmaxMSE: 0.0, codes: [UInt8](repeating: 0, count: block.count))
        }
        let absmaxExp = standardAbsmaxExponent(maxAbs: maxAbs)
        let absmaxEval = evaluateBlock(block, exponent: absmaxExp)
        guard useMidmax else {
            return MidmaxBlockSelection(
                e8m0Byte: e8m0Byte(forExponent: absmaxExp), strategy: .absmax,
                selectedMSE: absmaxEval.mse, standardAbsmaxMSE: absmaxEval.mse, codes: absmaxEval.codes)
        }
        var bestExp = absmaxExp
        var bestEval = absmaxEval
        for candidateExp in midmaxCandidateExponents(maxAbs: maxAbs, absmaxExp: absmaxExp) {
            let candidateEval = evaluateBlock(block, exponent: candidateExp)
            if candidateEval.mse < bestEval.mse {
                bestExp = candidateExp
                bestEval = candidateEval
            }
        }
        return MidmaxBlockSelection(
            e8m0Byte: e8m0Byte(forExponent: bestExp), strategy: bestExp == absmaxExp ? .absmax : .midmax,
            selectedMSE: bestEval.mse, standardAbsmaxMSE: absmaxEval.mse, codes: bestEval.codes)
    }

    private static func quantizeE2M1Magnitude(_ mag: Double) -> UInt8 {
        if mag <= 0.25 { return 0 }
        if mag < 0.75 { return 1 }
        if mag <= 1.25 { return 2 }
        if mag < 1.75 { return 3 }
        if mag <= 2.5 { return 4 }
        return mag < 3.5 ? 5 : (mag <= 5.0 ? 6 : 7)
    }

    private static func midmaxCandidateExponents(maxAbs: Double, absmaxExp: Int) -> [Int] {
        let raw = [
            geometricMidmaxExponent(maxAbs: maxAbs),
            clampedExponent(Int(Foundation.ceil(Foundation.log2(maxAbs / midmaxBoundary)))),
            clampedExponent(absmaxExp - 1),
        ]
        var unique: [Int] = []
        for candidate in raw where candidate != absmaxExp && !unique.contains(candidate) { unique.append(candidate) }
        return unique
    }

    private static func evaluateBlock(_ block: ArraySlice<Float>, exponent: Int) -> (mse: Double, codes: [UInt8]) {
        let scale = e8m0ScaleDouble(forExponent: exponent)
        var codes: [UInt8] = []
        codes.reserveCapacity(block.count)
        var squaredError = 0.0
        for raw in block {
            let value = Double(raw)
            let code = quantizeE2M1Code(value / scale)
            codes.append(code)
            let delta = value - decodeE2M1Code(code) * scale
            squaredError += delta * delta
        }
        return (squaredError / Double(block.count), codes)
    }
}

extension MidmaxScaleSelector {
    public static func packE2M1Nibbles(_ codes: [UInt8]) throws(BasaltError) -> [UInt8] {
        guard codes.count.isMultiple(of: 2) else {
            throw .invalidRequestStructure(details: "E2M1 code count \(codes.count) must be even for nibble packing")
        }
        var packed: [UInt8] = []
        packed.reserveCapacity(codes.count / 2)
        var index = 0
        while index < codes.count {
            packed.append((codes[index] & 0x0F) | ((codes[index + 1] & 0x0F) << 4))
            index += 2
        }
        return packed
    }

    public static func unpackE2M1Nibbles(_ packed: [UInt8], count: Int) throws(BasaltError) -> [UInt8] {
        guard count >= 0, count.isMultiple(of: 2), packed.count == count / 2 else {
            throw .invalidRequestStructure(details: "Packed E2M1 buffer length \(packed.count) mismatches count \(count)")
        }
        var codes: [UInt8] = []
        codes.reserveCapacity(count)
        for byte in packed {
            codes.append(byte & 0x0F)
            codes.append((byte >> 4) & 0x0F)
        }
        return codes
    }

    public static func quantizeMatrix(
        _ values: [Float], rows: Int, cols: Int,
        format: MidmaxMicroFormat = .mxfp4, useMidmax: Bool = true
    ) throws(BasaltError) -> MidmaxQuantizedMatrix {
        let groupSize = format.groupSize
        guard rows > 0, cols > 0, cols.isMultiple(of: groupSize), values.count == rows * cols else {
            throw .invalidRequestStructure(details: "Midmax matrix dimensions [\(rows), \(cols)] invalid for \(format.rawValue)")
        }
        let totalBlocks = rows * (cols / groupSize)
        var packedCodes: [UInt8] = [], scalesE8M0: [UInt8] = []
        packedCodes.reserveCapacity(rows * (cols / 2))
        scalesE8M0.reserveCapacity(totalBlocks)
        var selectedMSESum = 0.0, absmaxMSESum = 0.0, midmaxBlocks = 0
        for blockIndex in 0 ..< totalBlocks {
            let start = blockIndex * groupSize
            let sel = try selectScale(for: values[start ..< (start + groupSize)], format: format, useMidmax: useMidmax)
            scalesE8M0.append(sel.e8m0Byte)
            packedCodes.append(contentsOf: try packE2M1Nibbles(sel.codes))
            selectedMSESum += sel.selectedMSE
            absmaxMSESum += sel.standardAbsmaxMSE
            if sel.strategy == .midmax { midmaxBlocks += 1 }
        }
        let metrics = MidmaxQuantMetrics(
            selectedMSE: selectedMSESum / Double(totalBlocks), standardAbsmaxMSE: absmaxMSESum / Double(totalBlocks),
            midmaxSelectedBlocks: midmaxBlocks, totalBlocks: totalBlocks)
        return MidmaxQuantizedMatrix(
            format: format, rows: rows, cols: cols, packedCodes: packedCodes, scalesE8M0: scalesE8M0, metrics: metrics)
    }

    public static func dequantizeMatrix(_ matrix: MidmaxQuantizedMatrix) throws(BasaltError) -> [Float] {
        let groupSize = matrix.format.groupSize
        guard matrix.rows > 0, matrix.cols > 0, matrix.cols.isMultiple(of: groupSize) else {
            throw .invalidRequestStructure(details: "Invalid quantized matrix dimensions [\(matrix.rows), \(matrix.cols)]")
        }
        let expectedBlocks = matrix.rows * (matrix.cols / groupSize)
        guard matrix.scalesE8M0.count == expectedBlocks else {
            throw .invalidRequestStructure(details: "Expected \(expectedBlocks) E8M0 scale bytes, got \(matrix.scalesE8M0.count)")
        }
        let codes = try unpackE2M1Nibbles(matrix.packedCodes, count: matrix.rows * matrix.cols)
        var output: [Float] = []
        output.reserveCapacity(codes.count)
        for blockIndex in 0 ..< expectedBlocks {
            let scaleByte = matrix.scalesE8M0[blockIndex]
            guard scaleByte != 0xFF else {
                throw .weightsCorrupted(path: "midmax", reason: "NaN E8M0 scale byte 0xFF at block \(blockIndex)")
            }
            let scale = e8m0ScaleDouble(forByte: scaleByte)
            let start = blockIndex * groupSize
            for offset in 0 ..< groupSize { output.append(Float(decodeE2M1Code(codes[start + offset]) * scale)) }
        }
        return output
    }

    public static func kurtosis(_ values: [Float]) throws(BasaltError) -> Double {
        guard !values.isEmpty else {
            throw .invalidRequestStructure(details: "Kurtosis requires non-empty input")
        }
        var sum = 0.0
        for value in values {
            guard value.isFinite else { throw .invalidRequestStructure(details: "Kurtosis input contains non-finite value") }
            sum += Double(value)
        }
        let count = Double(values.count), mean = sum / count
        var m2 = 0.0, m4 = 0.0
        for value in values {
            let diff = Double(value) - mean
            let sq = diff * diff
            m2 += sq
            m4 += sq * sq
        }
        let variance = m2 / count
        return variance > 0 ? (m4 / count) / (variance * variance) : 0.0
    }

    public static func excessKurtosis(_ values: [Float]) throws(BasaltError) -> Double {
        let raw = try kurtosis(values)
        return raw == 0.0 ? 0.0 : raw - 3.0
    }
}

public enum OPQSpecDrafterFamily: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case dflash2 = "DFlash-2", eagle3 = "EAGLE-3", dfly21 = "DFly-2.1"

    public var klAcceptScale: Double {
        switch self {
        case .dflash2: 1.0
        case .eagle3: 0.85
        case .dfly21: 0.95
        }
    }
}

public enum OPQSpecPrecision: String, Sendable, Codable, Equatable, Hashable, CaseIterable, Comparable {
    case mxfp4Midmax = "mxfp4_midmax", nvfp4Midmax = "nvfp4_midmax", int6 = "int6", fp8 = "fp8", bf16 = "bf16"

    private var profile: (rank: Int, bpw: Double, distortion: Double) {
        switch self {
        case .mxfp4Midmax: (0, 4.25, 1.00)
        case .nvfp4Midmax: (1, 4.50, 0.72)
        case .int6: (2, 6.25, 0.22)
        case .fp8: (3, 8.25, 0.04)
        case .bf16: (4, 16.0, 0.0)
        }
    }

    public var rank: Int { profile.rank }
    public var effectiveBitsPerWeight: Double { profile.bpw }
    public var distortionFactor: Double { profile.distortion }
    public static func < (lhs: OPQSpecPrecision, rhs: OPQSpecPrecision) -> Bool { lhs.rank < rhs.rank }

    public func storageBytes(parameterCount: Int64, biasParameterCount: Int64 = 0) -> Int64 {
        Int64(Foundation.ceil(Double(parameterCount) * effectiveBitsPerWeight / 8.0)) + biasParameterCount * 2
    }
}

public struct OPQSpecLayerProfile: Sendable, Codable, Equatable {
    public let name: String
    public let parameterCount, biasParameterCount: Int64
    public let klSensitivity: Double
    public let forceProtected: Bool

    public var isProtectedHead: Bool { forceProtected || OPQSpecPlanner.isProtectedLayerName(name) }

    public init(
        name: String, parameterCount: Int64, klSensitivity: Double,
        biasParameterCount: Int64 = 0, forceProtected: Bool = false
    ) throws(BasaltError) {
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "OPQSpec layer name must be non-empty")
        }
        guard parameterCount > 0, biasParameterCount >= 0 else {
            throw .invalidRequestStructure(details: "OPQSpec layer '\(name)' must have positive parameterCount")
        }
        guard klSensitivity.isFinite, klSensitivity >= 0 else {
            throw .invalidRequestStructure(details: "OPQSpec layer '\(name)' klSensitivity must be finite and non-negative")
        }
        self.name = name
        self.parameterCount = parameterCount
        self.biasParameterCount = biasParameterCount
        self.klSensitivity = klSensitivity
        self.forceProtected = forceProtected
    }
}

public struct OPQSpecPlannerConfig: Sendable, Codable, Equatable {
    public let family: OPQSpecDrafterFamily
    public let memoryBudgetBytes: Int64
    public let minAcceptRate, baselineAcceptRate: Double
    public let protectedPrecision: OPQSpecPrecision
    public let strictAcceptRateFloor: Bool

    public init(
        family: OPQSpecDrafterFamily, memoryBudgetBytes: Int64, minAcceptRate: Double,
        baselineAcceptRate: Double = 0.85, protectedPrecision: OPQSpecPrecision = .bf16,
        strictAcceptRateFloor: Bool = false
    ) throws(BasaltError) {
        guard memoryBudgetBytes > 0 else {
            throw .invalidRequestStructure(details: "OPQSpec memoryBudgetBytes must be positive")
        }
        guard minAcceptRate.isFinite, minAcceptRate >= 0, minAcceptRate <= 1,
              baselineAcceptRate.isFinite, baselineAcceptRate >= 0, baselineAcceptRate <= 1
        else {
            throw .invalidRequestStructure(details: "OPQSpec accept rates must be finite values in [0, 1]")
        }
        guard protectedPrecision >= .fp8 else {
            throw .invalidRequestStructure(details: "OPQSpec protectedPrecision must be at least fp8")
        }
        self.family = family
        self.memoryBudgetBytes = memoryBudgetBytes
        self.minAcceptRate = minAcceptRate
        self.baselineAcceptRate = baselineAcceptRate
        self.protectedPrecision = protectedPrecision
        self.strictAcceptRateFloor = strictAcceptRateFloor
    }
}

public struct OPQSpecLayerAllocation: Sendable, Codable, Equatable {
    public let layerName: String
    public let precision: OPQSpecPrecision
    public let isProtected: Bool
    public let allocatedBytes: Int64
    public let estimatedKLDivergence: Double

    public init(
        layerName: String, precision: OPQSpecPrecision, isProtected: Bool,
        allocatedBytes: Int64, estimatedKLDivergence: Double
    ) {
        self.layerName = layerName
        self.precision = precision
        self.isProtected = isProtected
        self.allocatedBytes = allocatedBytes
        self.estimatedKLDivergence = estimatedKLDivergence
    }
}

public struct OPQSpecAllocationPlan: Sendable, Codable, Equatable {
    public let family: OPQSpecDrafterFamily
    public let allocations: [OPQSpecLayerAllocation]
    public let totalBytes, memoryBudgetBytes: Int64
    public let totalEstimatedKLDivergence, estimatedAcceptRate, minAcceptRate: Double
    public let meetsAcceptRateFloor: Bool

    public func precision(for layerName: String) -> OPQSpecPrecision? {
        allocations.first { $0.layerName == layerName }?.precision
    }
}

public enum OPQSpecPlanner {
    public static let protectedTokens: [String] = [
        "lm_head", "lmhead", "output_head", "logit_correction", "logitcorrection",
        "logit_head", "confidence_head", "confidencehead", "accept_head",
    ]

    public static func isProtectedLayerName(_ name: String) -> Bool {
        let lower = name.lowercased()
        for token in protectedTokens where lower.contains(token) { return true }
        return false
    }

    public static func estimatedAcceptRate(
        family: OPQSpecDrafterFamily, baselineAcceptRate: Double, totalKL: Double
    ) -> Double {
        let drop = family.klAcceptScale * (0.5 * max(0.0, totalKL)).squareRoot()
        return min(1.0, max(0.0, baselineAcceptRate - drop))
    }

    public static func plan(
        layers: [OPQSpecLayerProfile], config: OPQSpecPlannerConfig
    ) throws(BasaltError) -> OPQSpecAllocationPlan {
        try validateLayers(layers)
        var assigned: [OPQSpecPrecision] = []
        assigned.reserveCapacity(layers.count)
        var usedBytes: Int64 = 0
        for layer in layers {
            let initial: OPQSpecPrecision = layer.isProtectedHead ? config.protectedPrecision : .mxfp4Midmax
            assigned.append(initial)
            usedBytes += initial.storageBytes(parameterCount: layer.parameterCount, biasParameterCount: layer.biasParameterCount)
        }
        guard usedBytes <= config.memoryBudgetBytes else {
            throw .invalidRequestStructure(
                details: "OPQSpec memoryBudgetBytes \(config.memoryBudgetBytes) is below protected minimum \(usedBytes)")
        }
        for _ in 0 ..< (layers.count * OPQSpecPrecision.allCases.count) {
            guard let move = bestUpgrade(layers: layers, assigned: assigned, remainingBytes: config.memoryBudgetBytes - usedBytes) else {
                break
            }
            assigned[move.index] = move.target
            usedBytes += move.deltaBytes
        }
        return try finalizePlan(layers: layers, assigned: assigned, usedBytes: usedBytes, config: config)
    }

    private struct UpgradeMove {
        let index: Int
        let target: OPQSpecPrecision
        let deltaBytes: Int64
        let efficiency, sensitivity: Double
        let layerName: String
    }

    private static func validateLayers(_ layers: [OPQSpecLayerProfile]) throws(BasaltError) {
        guard !layers.isEmpty else {
            throw .invalidRequestStructure(details: "OPQSpec requires at least one drafter layer")
        }
        var seen: Set<String> = []
        for layer in layers {
            guard seen.insert(layer.name).inserted else {
                throw .invalidRequestStructure(details: "Duplicate OPQSpec drafter layer '\(layer.name)'")
            }
        }
    }

    private static func bestUpgrade(
        layers: [OPQSpecLayerProfile], assigned: [OPQSpecPrecision], remainingBytes: Int64
    ) -> UpgradeMove? {
        guard remainingBytes > 0 else { return nil }
        var best: UpgradeMove?
        for index in layers.indices {
            let layer = layers[index]
            if layer.isProtectedHead || layer.klSensitivity == 0.0 { continue }
            let current = assigned[index]
            let curBytes = current.storageBytes(parameterCount: layer.parameterCount, biasParameterCount: layer.biasParameterCount)
            for candidate in OPQSpecPrecision.allCases where candidate > current {
                let deltaBytes = candidate.storageBytes(parameterCount: layer.parameterCount, biasParameterCount: layer.biasParameterCount) - curBytes
                guard deltaBytes > 0, deltaBytes <= remainingBytes else { continue }
                let deltaKL = layer.klSensitivity * (current.distortionFactor - candidate.distortionFactor)
                guard deltaKL > 0 else { continue }
                let move = UpgradeMove(
                    index: index, target: candidate, deltaBytes: deltaBytes,
                    efficiency: deltaKL / Double(deltaBytes), sensitivity: layer.klSensitivity, layerName: layer.name)
                if best.map({ isBetterUpgrade(move, than: $0) }) ?? true { best = move }
            }
        }
        return best
    }

    private static func isBetterUpgrade(_ lhs: UpgradeMove, than rhs: UpgradeMove) -> Bool {
        if lhs.efficiency != rhs.efficiency { return lhs.efficiency > rhs.efficiency }
        if lhs.sensitivity != rhs.sensitivity { return lhs.sensitivity > rhs.sensitivity }
        if lhs.deltaBytes != rhs.deltaBytes { return lhs.deltaBytes < rhs.deltaBytes }
        return lhs.layerName < rhs.layerName
    }

    private static func finalizePlan(
        layers: [OPQSpecLayerProfile], assigned: [OPQSpecPrecision],
        usedBytes: Int64, config: OPQSpecPlannerConfig
    ) throws(BasaltError) -> OPQSpecAllocationPlan {
        var allocations: [OPQSpecLayerAllocation] = []
        allocations.reserveCapacity(layers.count)
        var totalKL = 0.0
        for index in layers.indices {
            let layer = layers[index]
            let precision = assigned[index]
            let bytes = precision.storageBytes(parameterCount: layer.parameterCount, biasParameterCount: layer.biasParameterCount)
            let layerKL = layer.klSensitivity * precision.distortionFactor
            totalKL += layerKL
            allocations.append(OPQSpecLayerAllocation(
                layerName: layer.name, precision: precision, isProtected: layer.isProtectedHead,
                allocatedBytes: bytes, estimatedKLDivergence: layerKL))
        }
        let estAccept = estimatedAcceptRate(family: config.family, baselineAcceptRate: config.baselineAcceptRate, totalKL: totalKL)
        let meetsFloor = estAccept >= config.minAcceptRate
        if config.strictAcceptRateFloor && !meetsFloor {
            throw .invalidRequestStructure(
                details: "OPQSpec estimated accept rate \(estAccept) is below required floor \(config.minAcceptRate)")
        }
        return OPQSpecAllocationPlan(
            family: config.family, allocations: allocations, totalBytes: usedBytes,
            memoryBudgetBytes: config.memoryBudgetBytes, totalEstimatedKLDivergence: totalKL,
            estimatedAcceptRate: estAccept, minAcceptRate: config.minAcceptRate, meetsAcceptRateFloor: meetsFloor)
    }
}
