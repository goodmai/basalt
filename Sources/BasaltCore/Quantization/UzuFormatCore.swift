import Foundation

public enum UzuMatrixLayout: String, Sendable, Codable, Equatable {
    case outputInput = "output_input"
    case inputOutput = "input_output"

    public func weightShape(leading: [Int] = [], outputDim: Int, inputDim: Int) -> [Int] {
        switch self {
        case .outputInput: leading + [outputDim, inputDim]
        case .inputOutput: leading + [inputDim, outputDim]
        }
    }
}

public enum UzuIncoherenceProcessingMode: String, Sendable, Codable, Equatable {
    case input
    case output
    case inputOutput = "input_output"
}

public enum UzuIncoherenceSpec: Sendable, Equatable, Codable {
    case hadamard(blockSize: Int, processingMode: UzuIncoherenceProcessingMode)
    case kronecker(processingMode: UzuIncoherenceProcessingMode)

    private enum CodingKeys: String, CodingKey {
        case type
        case blockSize = "block_size"
        case processingMode = "processing_mode"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        guard decoder.codingPath.count <= 32 else {
            throw DecodingError.dataCorrupted(DecodingError.Context(
                codingPath: decoder.codingPath,
                debugDescription: "UzuWeightMatrixSpec nesting exceeds limit"))
        }
        let typeName = try c.decode(String.self, forKey: .type)
        let mode = try c.decode(UzuIncoherenceProcessingMode.self, forKey: .processingMode)
        switch typeName {
        case "HadamardSpec":
            let blockSize = try c.decode(Int.self, forKey: .blockSize)
            self = .hadamard(blockSize: blockSize, processingMode: mode)
        case "KroneckerSpec":
            self = .kronecker(processingMode: mode)
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .type, in: c, debugDescription: "Unsupported incoherence spec '\(typeName)'")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .hadamard(let blockSize, let mode):
            try c.encode("HadamardSpec", forKey: .type)
            try c.encode(blockSize, forKey: .blockSize)
            try c.encode(mode, forKey: .processingMode)
        case .kronecker(let mode):
            try c.encode("KroneckerSpec", forKey: .type)
            try c.encode(mode, forKey: .processingMode)
        }
    }
}

public enum UzuMicrofloatScaleMode: String, Sendable, Codable, Equatable {
    case nvfp4
    case mxfp4
}

public enum UzuFloatDType: String, Sendable, Codable, Equatable {
    case float32
    case float16
    case bfloat16

    public var byteWidth: Int {
        switch self {
        case .float32: 4
        case .float16, .bfloat16: 2
        }
    }
}

public struct UzuTrellisCodebook: Sendable, Codable, Equatable {
    public let scale: Float
    public let offsets: [Float]

    public init(scale: Float, offsets: [Float]) throws(BasaltError) {
        guard offsets.count == 4 else {
            throw .modelConfigurationInvalid(path: "codebook.offsets", reason: "TrellisCodebook requires 4 offsets, got \(offsets.count)")
        }
        self.scale = scale
        self.offsets = offsets
    }

    private enum CodingKeys: String, CodingKey {
        case scale, offsets
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let scale = try c.decode(Float.self, forKey: .scale)
        let offsets = try c.decode([Float].self, forKey: .offsets)
        guard offsets.count == 4 else {
            throw DecodingError.dataCorruptedError(
                forKey: .offsets, in: c, debugDescription: "TrellisCodebook requires 4 offsets")
        }
        self.scale = scale
        self.offsets = offsets
    }
}

public struct UzuOutputStackPart: Sendable, Equatable, Codable {
    public let rows: Int
    public let spec: UzuWeightMatrixSpec

    public init(rows: Int, spec: UzuWeightMatrixSpec) {
        self.rows = rows
        self.spec = spec
    }
}

public indirect enum UzuWeightMatrixSpec: Sendable, Equatable {
    case fullPrecision(layout: UzuMatrixLayout)
    case d4s4(layout: UzuMatrixLayout)
    case lattice(kind: String, layout: UzuMatrixLayout)
    case int(bits: Int, groupSize: Int, isSymmetric: Bool, layout: UzuMatrixLayout)
    case mlx(bits: Int, groupSize: Int, layout: UzuMatrixLayout)
    case microfloat(bits: Int, groupSize: Int, scaleMode: UzuMicrofloatScaleMode, layout: UzuMatrixLayout)
    case qtipGaussian(
        vectorWidth: Int, transitionBits: Int, restartColumns: Int,
        codebook: UzuTrellisCodebook, layout: UzuMatrixLayout, tape: Int)
    case qtipGaussianExperts(
        vectorWidth: Int, transitionBits: [Int], restartColumns: Int,
        codebook: UzuTrellisCodebook, layout: UzuMatrixLayout, tape: Int)
    case hybrid(quantizationSpec: UzuWeightMatrixSpec, adapterSpec: UzuWeightMatrixSpec?, incoherenceSpec: UzuIncoherenceSpec?)
    case interleavedRows(quantizationSpec: UzuWeightMatrixSpec?, floatDType: UzuFloatDType)
    case outputStack(parts: [UzuOutputStackPart], hasRowPositions: Bool)
}

extension UzuWeightMatrixSpec: Decodable {
    private enum CodingKeys: String, CodingKey {
        case type, layout, kind, bits, codebook, tape, parts
        case groupSize = "group_size"
        case isSymmetric = "is_symmetric"
        case scaleMode = "scale_mode"
        case vectorWidth = "vector_width"
        case transitionBits = "transition_bits"
        case restartColumns = "restart_columns"
        case quantizationSpec = "quantization_spec"
        case adapterSpec = "adapter_spec"
        case incoherenceSpec = "incoherence_spec"
        case floatDType = "float_dtype"
        case hasRowPositions = "has_row_positions"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        guard decoder.codingPath.count <= 32 else {
            throw DecodingError.dataCorrupted(DecodingError.Context(
                codingPath: decoder.codingPath,
                debugDescription: "UzuWeightMatrixSpec nesting exceeds limit"))
        }
        let typeName = try c.decode(String.self, forKey: .type)
        if let scalar = try Self.decodeScalarSpec(typeName: typeName, from: c) {
            self = scalar
            return
        }
        if let composite = try Self.decodeCompositeSpec(typeName: typeName, from: c) {
            self = composite
            return
        }
        throw DecodingError.dataCorruptedError(
            forKey: .type, in: c, debugDescription: "Unsupported Uzu WeightMatrixSpec '\(typeName)'")
    }

    private static func decodeScalarSpec(
        typeName: String,
        from c: KeyedDecodingContainer<CodingKeys>
    ) throws -> UzuWeightMatrixSpec? {
        switch typeName {
        case "FullPrecisionSpec":
            return .fullPrecision(layout: try c.decode(UzuMatrixLayout.self, forKey: .layout))
        case "D4S4Spec":
            return .d4s4(layout: try c.decode(UzuMatrixLayout.self, forKey: .layout))
        case "LatticeSpec":
            let kind = try c.decode(String.self, forKey: .kind)
            guard kind == "d4" else {
                throw DecodingError.dataCorruptedError(forKey: .kind, in: c, debugDescription: "Unsupported LatticeSpec kind '\(kind)'")
            }
            return .lattice(kind: kind, layout: try c.decode(UzuMatrixLayout.self, forKey: .layout))
        case "IntSpec":
            return .int(
                bits: try c.decode(Int.self, forKey: .bits),
                groupSize: try c.decode(Int.self, forKey: .groupSize),
                isSymmetric: try c.decode(Bool.self, forKey: .isSymmetric),
                layout: try c.decode(UzuMatrixLayout.self, forKey: .layout))
        case "MLXSpec":
            return .mlx(
                bits: try c.decode(Int.self, forKey: .bits),
                groupSize: try c.decode(Int.self, forKey: .groupSize),
                layout: try c.decode(UzuMatrixLayout.self, forKey: .layout))
        case "MicrofloatSpec":
            return .microfloat(
                bits: try c.decode(Int.self, forKey: .bits),
                groupSize: try c.decode(Int.self, forKey: .groupSize),
                scaleMode: try c.decode(UzuMicrofloatScaleMode.self, forKey: .scaleMode),
                layout: try c.decode(UzuMatrixLayout.self, forKey: .layout))
        default:
            return nil
        }
    }

    private static func decodeCompositeSpec(
        typeName: String,
        from c: KeyedDecodingContainer<CodingKeys>
    ) throws -> UzuWeightMatrixSpec? {
        switch typeName {
        case "QtipGaussianSpec":
            return .qtipGaussian(
                vectorWidth: try c.decode(Int.self, forKey: .vectorWidth),
                transitionBits: try c.decode(Int.self, forKey: .transitionBits),
                restartColumns: try c.decode(Int.self, forKey: .restartColumns),
                codebook: try c.decode(UzuTrellisCodebook.self, forKey: .codebook),
                layout: try c.decode(UzuMatrixLayout.self, forKey: .layout),
                tape: try c.decode(Int.self, forKey: .tape))
        case "QtipGaussianExpertsSpec":
            return .qtipGaussianExperts(
                vectorWidth: try c.decode(Int.self, forKey: .vectorWidth),
                transitionBits: try c.decode([Int].self, forKey: .transitionBits),
                restartColumns: try c.decode(Int.self, forKey: .restartColumns),
                codebook: try c.decode(UzuTrellisCodebook.self, forKey: .codebook),
                layout: try c.decode(UzuMatrixLayout.self, forKey: .layout),
                tape: try c.decode(Int.self, forKey: .tape))
        case "HybridSpec":
            return .hybrid(
                quantizationSpec: try c.decode(UzuWeightMatrixSpec.self, forKey: .quantizationSpec),
                adapterSpec: try c.decodeIfPresent(UzuWeightMatrixSpec.self, forKey: .adapterSpec),
                incoherenceSpec: try c.decodeIfPresent(UzuIncoherenceSpec.self, forKey: .incoherenceSpec))
        case "InterleavedRowsSpec":
            return .interleavedRows(
                quantizationSpec: try c.decodeIfPresent(UzuWeightMatrixSpec.self, forKey: .quantizationSpec),
                floatDType: try c.decode(UzuFloatDType.self, forKey: .floatDType))
        case "OutputStackSpec":
            return .outputStack(
                parts: try c.decode([UzuOutputStackPart].self, forKey: .parts),
                hasRowPositions: try c.decode(Bool.self, forKey: .hasRowPositions))
        default:
            return nil
        }
    }
}

extension UzuWeightMatrixSpec: Encodable {
    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        if try encodeScalarSpec(to: &c) { return }
        try encodeCompositeSpec(to: &c)
    }

    private func encodeScalarSpec(to c: inout KeyedEncodingContainer<CodingKeys>) throws -> Bool {
        switch self {
        case .fullPrecision(let layout):
            try c.encode("FullPrecisionSpec", forKey: .type)
            try c.encode(layout, forKey: .layout)
        case .d4s4(let layout):
            try c.encode("D4S4Spec", forKey: .type)
            try c.encode(layout, forKey: .layout)
        case .lattice(let kind, let layout):
            try c.encode("LatticeSpec", forKey: .type)
            try c.encode(kind, forKey: .kind)
            try c.encode(layout, forKey: .layout)
        case .int(let bits, let groupSize, let isSymmetric, let layout):
            try c.encode("IntSpec", forKey: .type)
            try c.encode(bits, forKey: .bits)
            try c.encode(groupSize, forKey: .groupSize)
            try c.encode(isSymmetric, forKey: .isSymmetric)
            try c.encode(layout, forKey: .layout)
        case .mlx(let bits, let groupSize, let layout):
            try c.encode("MLXSpec", forKey: .type)
            try c.encode(bits, forKey: .bits)
            try c.encode(groupSize, forKey: .groupSize)
            try c.encode(layout, forKey: .layout)
        case .microfloat(let bits, let groupSize, let scaleMode, let layout):
            try c.encode("MicrofloatSpec", forKey: .type)
            try c.encode(bits, forKey: .bits)
            try c.encode(groupSize, forKey: .groupSize)
            try c.encode(scaleMode, forKey: .scaleMode)
            try c.encode(layout, forKey: .layout)
        default:
            return false
        }
        return true
    }

    private func encodeCompositeSpec(to c: inout KeyedEncodingContainer<CodingKeys>) throws {
        switch self {
        case .qtipGaussian(let vw, let tb, let rc, let cb, let layout, let tape):
            try c.encode("QtipGaussianSpec", forKey: .type)
            try c.encode(vw, forKey: .vectorWidth)
            try c.encode(tb, forKey: .transitionBits)
            try c.encode(rc, forKey: .restartColumns)
            try c.encode(cb, forKey: .codebook)
            try c.encode(layout, forKey: .layout)
            try c.encode(tape, forKey: .tape)
        case .qtipGaussianExperts(let vw, let tb, let rc, let cb, let layout, let tape):
            try c.encode("QtipGaussianExpertsSpec", forKey: .type)
            try c.encode(vw, forKey: .vectorWidth)
            try c.encode(tb, forKey: .transitionBits)
            try c.encode(rc, forKey: .restartColumns)
            try c.encode(cb, forKey: .codebook)
            try c.encode(layout, forKey: .layout)
            try c.encode(tape, forKey: .tape)
        case .hybrid(let q, let adapter, let inc):
            try c.encode("HybridSpec", forKey: .type)
            try c.encode(q, forKey: .quantizationSpec)
            try c.encode(adapter, forKey: .adapterSpec)
            try c.encode(inc, forKey: .incoherenceSpec)
        case .interleavedRows(let q, let floatDType):
            try c.encode("InterleavedRowsSpec", forKey: .type)
            try c.encode(q, forKey: .quantizationSpec)
            try c.encode(floatDType, forKey: .floatDType)
        case .outputStack(let parts, let hasRowPositions):
            try c.encode("OutputStackSpec", forKey: .type)
            try c.encode(parts, forKey: .parts)
            try c.encode(hasRowPositions, forKey: .hasRowPositions)
        default:
            break
        }
    }
}

extension UzuWeightMatrixSpec {
    public var layout: UzuMatrixLayout {
        switch self {
        case .fullPrecision(let l), .d4s4(let l), .lattice(_, let l),
             .int(_, _, _, let l), .mlx(_, _, let l), .microfloat(_, _, _, let l),
             .qtipGaussian(_, _, _, _, let l, _), .qtipGaussianExperts(_, _, _, _, let l, _):
            l
        case .hybrid(let q, _, _):
            q.layout
        case .interleavedRows:
            .inputOutput
        case .outputStack(let parts, _):
            parts.first?.spec.layout ?? .outputInput
        }
    }

    public var isD4S4: Bool {
        switch self {
        case .d4s4, .lattice(kind: "d4", _): true
        case .hybrid(let q, _, _): q.isD4S4
        default: false
        }
    }

    public var estimatedBPW: Double {
        switch self {
        case .fullPrecision: 16.0
        case .d4s4, .lattice: 2.125
        case .int(let b, let g, _, _): Double(b) + 16.0 / Double(max(1, g))
        case .mlx(let b, let g, _): Double(b) + 32.0 / Double(max(1, g))
        case .microfloat(let b, let g, _, _): Double(b) + 8.0 / Double(max(1, g))
        case .qtipGaussian(let vw, let tb, _, _, _, _): Double(tb) / Double(max(1, vw))
        case .qtipGaussianExperts(let vw, let tb, _, _, _, _):
            tb.isEmpty ? 2.0 : Double(tb.reduce(0, +)) / Double(tb.count * max(1, vw))
        case .hybrid(let q, _, _): q.estimatedBPW
        case .interleavedRows(let q, let dt): q?.estimatedBPW ?? Double(dt.byteWidth * 8)
        case .outputStack(let parts, _): Self.outputStackBPW(parts)
        }
    }

    private static func outputStackBPW(_ parts: [UzuOutputStackPart]) -> Double {
        let total = parts.reduce(0) { $0 + max(1, $1.rows) }
        let weighted = parts.reduce(0.0) { $0 + Double(max(1, $1.rows)) * $1.spec.estimatedBPW }
        return total > 0 ? weighted / Double(total) : 4.0
    }
}
