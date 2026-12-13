import CryptoKit
import Foundation

public enum SealKVQuantMode: UInt8, Sendable, Equatable {
    case losslessFP32 = 0
    case trellis4Bit = 4
    case trellis2Bit = 2
}

public enum SealKVError: Error, Sendable, Equatable {
    case invalidDimensions
    case nonFiniteInput
    case emptyKeyMaterial
    case tamperDetected
    case digestMismatch
    case payloadLengthMismatch
}

public struct SealKVBlockHeader: Sendable, Equatable {
    public let layerIndex: Int
    public let blockIndex: Int
    public let tokenCount: Int
    public let channelDim: Int
    public let epoch: UInt64
    public let mode: SealKVQuantMode

    public init(
        layerIndex: Int,
        blockIndex: Int,
        tokenCount: Int,
        channelDim: Int,
        epoch: UInt64,
        mode: SealKVQuantMode
    ) {
        self.layerIndex = layerIndex
        self.blockIndex = blockIndex
        self.tokenCount = tokenCount
        self.channelDim = channelDim
        self.epoch = epoch
        self.mode = mode
    }
}

public struct SealKVBlock: Sendable, Equatable {
    public let header: SealKVBlockHeader
    public let channelOffsets: [Float]
    public let channelScales: [Float]
    public let payload: Data
    public let contentDigestSHA256: Data
    public let hmacTagSHA256: Data

    public init(
        header: SealKVBlockHeader,
        channelOffsets: [Float],
        channelScales: [Float],
        payload: Data,
        contentDigestSHA256: Data,
        hmacTagSHA256: Data
    ) {
        self.header = header
        self.channelOffsets = channelOffsets
        self.channelScales = channelScales
        self.payload = payload
        self.contentDigestSHA256 = contentDigestSHA256
        self.hmacTagSHA256 = hmacTagSHA256
    }

    public var compressionRatio: Double {
        let rawBytes = max(1, header.tokenCount * header.channelDim * 4)
        let storedBytes = max(1, payload.count + (channelOffsets.count + channelScales.count) * 4)
        return Double(rawBytes) / Double(storedBytes)
    }
}

public enum SealKVSealer {
    private static let domainSeparator = Data("basalt.sealkv.v1".utf8)

    public static func seal(
        values: [Float],
        header: SealKVBlockHeader,
        keyBytes: Data
    ) throws(SealKVError) -> SealKVBlock {
        guard !keyBytes.isEmpty else { throw .emptyKeyMaterial }
        guard header.tokenCount > 0, header.channelDim > 0,
              values.count == header.tokenCount * header.channelDim
        else { throw .invalidDimensions }
        guard values.allSatisfy(\.isFinite) else { throw .nonFiniteInput }

        let (offsets, scales) = computeChannelStats(
            values: values,
            tokenCount: header.tokenCount,
            channelDim: header.channelDim
        )
        let payload = encodePayload(
            values: values,
            offsets: offsets,
            scales: scales,
            header: header
        )
        let canonical = canonicalTranscript(
            header: header,
            offsets: offsets,
            scales: scales,
            payload: payload
        )
        let digest = Data(SHA256.hash(data: canonical))
        let key = SymmetricKey(data: keyBytes)
        let tag = Data(HMAC<SHA256>.authenticationCode(for: canonical, using: key))
        return SealKVBlock(
            header: header,
            channelOffsets: offsets,
            channelScales: scales,
            payload: payload,
            contentDigestSHA256: digest,
            hmacTagSHA256: tag
        )
    }

    public static func unseal(
        _ block: SealKVBlock,
        keyBytes: Data
    ) throws(SealKVError) -> [Float] {
        guard !keyBytes.isEmpty else { throw .emptyKeyMaterial }
        guard block.header.tokenCount > 0, block.header.channelDim > 0,
              block.channelOffsets.count == block.header.channelDim,
              block.channelScales.count == block.header.channelDim
        else { throw .invalidDimensions }

        let canonical = canonicalTranscript(
            header: block.header,
            offsets: block.channelOffsets,
            scales: block.channelScales,
            payload: block.payload
        )
        let key = SymmetricKey(data: keyBytes)
        guard HMAC<SHA256>.isValidAuthenticationCode(block.hmacTagSHA256, authenticating: canonical, using: key) else {
            throw .tamperDetected
        }
        let expectedDigest = Data(SHA256.hash(data: canonical))
        guard constantTimeEqual(expectedDigest, block.contentDigestSHA256) else {
            throw .digestMismatch
        }
        return try decodePayload(block)
    }
}

extension SealKVSealer {
    private static func computeChannelStats(
        values: [Float],
        tokenCount: Int,
        channelDim: Int
    ) -> (offsets: [Float], scales: [Float]) {
        var offsets = Array(repeating: Float(0), count: channelDim)
        var scales = Array(repeating: Float(1), count: channelDim)
        for ch in 0 ..< channelDim {
            var sum = 0.0
            for t in 0 ..< tokenCount {
                sum += Double(values[t * channelDim + ch])
            }
            let mean = Float(sum / Double(tokenCount))
            offsets[ch] = mean
            var maxAbs: Float = 0
            for t in 0 ..< tokenCount {
                maxAbs = max(maxAbs, abs(values[t * channelDim + ch] - mean))
            }
            scales[ch] = max(maxAbs, 1e-6)
        }
        return (offsets, scales)
    }

    private static func encodePayload(
        values: [Float],
        offsets: [Float],
        scales: [Float],
        header: SealKVBlockHeader
    ) -> Data {
        switch header.mode {
        case .losslessFP32:
            var bytes = Data()
            bytes.reserveCapacity(values.count * 4)
            for index in values.indices {
                let centered = values[index] - offsets[index % header.channelDim]
                appendLittleEndian(centered.bitPattern, to: &bytes)
            }
            return bytes
        case .trellis4Bit:
            return packQuantized(values: values, offsets: offsets, scales: scales, channelDim: header.channelDim, bits: 4)
        case .trellis2Bit:
            return packQuantized(values: values, offsets: offsets, scales: scales, channelDim: header.channelDim, bits: 2)
        }
    }

    private static func packQuantized(
        values: [Float],
        offsets: [Float],
        scales: [Float],
        channelDim: Int,
        bits: Int
    ) -> Data {
        let levels = Float((1 << bits) - 1)
        let perByte = 8 / bits
        var out = Data(count: (values.count + perByte - 1) / perByte)
        for index in values.indices {
            let ch = index % channelDim
            let norm = (values[index] - offsets[ch]) / scales[ch]
            let clamped = min(max(norm, -1.0), 1.0)
            let code = UInt8(round((clamped + 1.0) * 0.5 * levels))
            let byteIndex = index / perByte
            let shift = (index % perByte) * bits
            out[byteIndex] |= code << shift
        }
        return out
    }

    private static func decodePayload(_ block: SealKVBlock) throws(SealKVError) -> [Float] {
        let total = block.header.tokenCount * block.header.channelDim
        let chDim = block.header.channelDim
        switch block.header.mode {
        case .losslessFP32:
            guard block.payload.count == total * 4 else { throw .payloadLengthMismatch }
            var out = Array(repeating: Float(0), count: total)
            let bytes = [UInt8](block.payload)
            for index in 0 ..< total {
                let base = index * 4
                let bits = UInt32(bytes[base])
                    | (UInt32(bytes[base + 1]) << 8)
                    | (UInt32(bytes[base + 2]) << 16)
                    | (UInt32(bytes[base + 3]) << 24)
                out[index] = Float(bitPattern: bits) + block.channelOffsets[index % chDim]
            }
            return out
        case .trellis4Bit:
            return try unpackQuantized(block: block, total: total, bits: 4)
        case .trellis2Bit:
            return try unpackQuantized(block: block, total: total, bits: 2)
        }
    }

    private static func unpackQuantized(block: SealKVBlock, total: Int, bits: Int) throws(SealKVError) -> [Float] {
        let perByte = 8 / bits
        let expectedBytes = (total + perByte - 1) / perByte
        guard block.payload.count == expectedBytes else { throw .payloadLengthMismatch }
        let mask = UInt8((1 << bits) - 1)
        let levels = Float((1 << bits) - 1)
        let bytes = [UInt8](block.payload)
        var out = Array(repeating: Float(0), count: total)
        let chDim = block.header.channelDim
        for index in 0 ..< total {
            let byte = bytes[index / perByte]
            let shift = (index % perByte) * bits
            let code = (byte >> shift) & mask
            let norm = (Float(code) / levels) * 2.0 - 1.0
            let ch = index % chDim
            out[index] = norm * block.channelScales[ch] + block.channelOffsets[ch]
        }
        return out
    }
}

extension SealKVSealer {
    private static func canonicalTranscript(
        header: SealKVBlockHeader,
        offsets: [Float],
        scales: [Float],
        payload: Data
    ) -> Data {
        var data = Data()
        data.append(domainSeparator)
        appendLittleEndian(UInt64(bitPattern: Int64(header.layerIndex)), to: &data)
        appendLittleEndian(UInt64(bitPattern: Int64(header.blockIndex)), to: &data)
        appendLittleEndian(UInt64(bitPattern: Int64(header.tokenCount)), to: &data)
        appendLittleEndian(UInt64(bitPattern: Int64(header.channelDim)), to: &data)
        appendLittleEndian(header.epoch, to: &data)
        data.append(header.mode.rawValue)
        for value in offsets { appendLittleEndian(value.bitPattern, to: &data) }
        for value in scales { appendLittleEndian(value.bitPattern, to: &data) }
        appendLittleEndian(UInt64(payload.count), to: &data)
        data.append(payload)
        return data
    }

    private static func appendLittleEndian(_ value: UInt32, to data: inout Data) {
        data.append(UInt8(truncatingIfNeeded: value))
        data.append(UInt8(truncatingIfNeeded: value >> 8))
        data.append(UInt8(truncatingIfNeeded: value >> 16))
        data.append(UInt8(truncatingIfNeeded: value >> 24))
    }

    private static func appendLittleEndian(_ value: UInt64, to data: inout Data) {
        for shift in stride(from: 0, to: 64, by: 8) {
            data.append(UInt8(truncatingIfNeeded: value >> shift))
        }
    }

    private static func constantTimeEqual(_ lhs: Data, _ rhs: Data) -> Bool {
        guard lhs.count == rhs.count else { return false }
        var diff: UInt8 = 0
        for (a, b) in zip(lhs, rhs) {
            diff |= a ^ b
        }
        return diff == 0
    }
}
