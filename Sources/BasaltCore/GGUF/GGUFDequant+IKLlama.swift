import Foundation

public enum GGUFIKLlamaType: UInt32, Sendable, Equatable, CaseIterable {
    case q8_1 = 9
    case q8_K = 15
    case i2_S = 36

    public var block: (elements: Int, bytes: Int) {
        switch self {
        case .q8_1:
            (GGUFIKLlamaDecoderCore.q8_1BlockElements, GGUFIKLlamaDecoderCore.q8_1BlockBytes)
        case .q8_K:
            (GGUFIKLlamaDecoderCore.q8_KBlockElements, GGUFIKLlamaDecoderCore.q8_KBlockBytes)
        case .i2_S:
            (GGUFIKLlamaDecoderCore.i2_SBlockElements, GGUFIKLlamaDecoderCore.i2_SPackedBlockBytes)
        }
    }

    public var trailingBytes: Int {
        self == .i2_S ? GGUFIKLlamaDecoderCore.i2_STrailingScaleBytes : 0
    }

    public var bitsPerWeight: Double {
        Double(block.bytes * 8) / Double(block.elements)
    }

    public var name: String {
        switch self {
        case .q8_1: "Q8_1"
        case .q8_K: "Q8_K"
        case .i2_S: "I2_S"
        }
    }

    public init?(name: String) {
        let upper = name.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        guard let match = Self.allCases.first(where: {
            $0.name == upper || String(describing: $0).uppercased() == upper
        }) else {
            return nil
        }
        self = match
    }

    public func byteCount(elementCount: Int) -> Int? {
        guard elementCount > 0, elementCount.isMultiple(of: block.elements) else { return nil }
        if self == .i2_S {
            let total = GGUFIKLlamaDecoderCore.i2_STensorBytes(elementCount: elementCount)
            return total >= 0 ? total : nil
        }
        let blocks = elementCount / block.elements
        let (bytes, overflow) = blocks.multipliedReportingOverflow(by: block.bytes)
        return overflow ? nil : bytes
    }
}

public struct GGUFIKLlamaTensor: Sendable, Equatable {
    public let name: String
    public let type: GGUFIKLlamaType
    public let dims: [Int]
    public let offset: Int

    public init(name: String, type: GGUFIKLlamaType, dims: [Int], offset: Int) {
        self.name = name
        self.type = type
        self.dims = dims
        self.offset = offset
    }

    public var count: Int { dims.reduce(1, *) }
    public var rowLength: Int { dims.first ?? 0 }

    public var byteCount: Int {
        type.byteCount(elementCount: count) ?? 0
    }

    func validatedEnd(in fileBytes: Int) -> Int? {
        GGUFTensor.validatedEnd(
            dims: dims,
            offset: offset,
            block: type.block,
            trailingBytes: type.trailingBytes,
            in: fileBytes
        )
    }
}

extension GGUFDequant {
    package static func floats(_ raw: RawSpan, ikLlama type: GGUFIKLlamaType, count: Int) throws(BasaltError) -> [Float] {
        switch type {
        case .q8_1: try GGUFIKLlamaDecoderCore.decodeQ8_1(raw, count: count)
        case .q8_K: try GGUFIKLlamaDecoderCore.decodeQ8_K(raw, count: count)
        case .i2_S: try GGUFIKLlamaDecoderCore.decodeI2_S(raw, count: count)
        }
    }

    package static func floats(_ data: Data, ikLlama type: GGUFIKLlamaType, count: Int) throws(BasaltError) -> [Float] {
        try floats(data.bytes, ikLlama: type, count: count)
    }
}

extension GGUFFile {
    public func ikLlamaTensor(_ name: String) -> GGUFIKLlamaTensor? {
        ikLlamaTensors.first { $0.name == name }
    }

    public func ikLlamaPayload(_ tensor: GGUFIKLlamaTensor) -> Data {
        data.subdata(in: tensor.offset ..< tensor.offset + tensor.byteCount)
    }

    public func ikLlamaFloats(_ tensor: GGUFIKLlamaTensor) throws(BasaltError) -> [Float] {
        try GGUFDequant.floats(
            data.bytes.extracting(tensor.offset ..< tensor.offset + tensor.byteCount),
            ikLlama: tensor.type,
            count: tensor.count
        )
    }
}
