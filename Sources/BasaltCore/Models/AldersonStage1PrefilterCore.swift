import Foundation

public struct AldersonStage1PrefilterCore: Sendable, Equatable {
    private static let magic: [UInt8] = [0x41, 0x4C, 0x50, 0x46]
    private static let headerBytes = 16
    private static let maxDim = 1 << 24
    private static let maxInputBytes = 1024
    private static let fnvOffset: UInt32 = 2_166_136_261
    private static let fnvPrime: UInt32 = 16_777_619

    public let dim: Int
    public let bias: Float
    public let safeThreshold: Float
    public let weights: [Float]

    public init(dim: Int, bias: Float, safeThreshold: Float, weights: [Float]) throws(BasaltError) {
        guard dim > 0, (dim & (dim - 1)) == 0, dim <= Self.maxDim else {
            throw .modelConfigurationInvalid(
                path: "stage1_prefilter",
                reason: "invalid ALPF dim=\(dim); expected power of two <= \(Self.maxDim)")
        }
        guard weights.count == dim else {
            throw .modelConfigurationInvalid(
                path: "stage1_prefilter",
                reason: "ALPF weight count \(weights.count) does not match dim \(dim)")
        }
        guard bias.isFinite, safeThreshold.isFinite, weights.allSatisfy(\.isFinite) else {
            throw .modelConfigurationInvalid(
                path: "stage1_prefilter",
                reason: "ALPF bias, threshold and weights must be finite")
        }
        self.dim = dim
        self.bias = bias
        self.safeThreshold = safeThreshold
        self.weights = weights
    }

    public static func load(
        from url: URL,
        overrideSafeThreshold: Float? = nil
    ) throws(BasaltError) -> AldersonStage1PrefilterCore {
        guard url.isFileURL else {
            throw .modelConfigurationInvalid(path: url.path, reason: "ALPF requires a local file")
        }
        let data: Data
        do {
            data = try PosixIO.readRegularFile(
                path: url.resolvingSymlinksInPath().path,
                maxBytes: headerBytes + maxDim * 2)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: error.localizedDescription)
        }
        return try parse(data, path: url.path, overrideSafeThreshold: overrideSafeThreshold)
    }

    public static func parse(
        _ data: Data,
        path: String = "stage1_prefilter.bin",
        overrideSafeThreshold: Float? = nil
    ) throws(BasaltError) -> AldersonStage1PrefilterCore {
        guard data.count >= headerBytes, data.starts(with: magic) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid ALPF prefilter header")
        }
        let dim = Int(readUInt32LE(data, offset: data.startIndex + 4))
        guard dim > 0, (dim & (dim - 1)) == 0, dim <= maxDim else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid ALPF dim=\(dim)")
        }
        let expectedBytes = headerBytes + dim * 2
        guard data.count == expectedBytes else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "ALPF byte length \(data.count) does not match expected \(expectedBytes)")
        }
        let bias = Float(bitPattern: readUInt32LE(data, offset: data.startIndex + 8))
        let fileThreshold = Float(bitPattern: readUInt32LE(data, offset: data.startIndex + 12))
        guard fileThreshold.isFinite else {
            throw .modelConfigurationInvalid(path: path, reason: "ALPF file threshold must be finite")
        }
        let resolvedThreshold = overrideSafeThreshold ?? fileThreshold
        var weights = [Float]()
        weights.reserveCapacity(dim)
        var offset = data.startIndex + headerBytes
        for _ in 0 ..< dim {
            let bits = UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
            weights.append(Float(Float16(bitPattern: bits)))
            offset += 2
        }
        return try AldersonStage1PrefilterCore(
            dim: dim,
            bias: bias,
            safeThreshold: resolvedThreshold,
            weights: weights)
    }

    public func score(_ text: String) -> Float {
        let bytes = lowercasedUTF8Prefix(text)
        let n = bytes.count
        guard n > 0 else { return bias }
        let mask = UInt32(dim - 1)
        var counts: [Int: Double] = [:]
        counts.reserveCapacity(min(n * 4, 2048))
        accumulateNGrams(bytes: bytes, mask: mask, into: &counts)
        accumulateTokens(bytes: bytes, mask: mask, into: &counts)
        guard !counts.isEmpty else { return bias }
        var dot = 0.0
        var normSq = 0.0
        for (idx, val) in counts {
            dot += val * Double(weights[idx])
            normSq += val * val
        }
        guard normSq > 1e-16 else { return bias }
        return Float(Double(bias) + dot / normSq.squareRoot())
    }

    public func isSafeBypass(_ score: Float) -> Bool {
        score.isFinite && score <= safeThreshold
    }
}

private extension AldersonStage1PrefilterCore {
    static func readUInt32LE(_ data: Data, offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }

    func lowercasedUTF8Prefix(_ text: String) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(min(text.utf8.count, Self.maxInputBytes))
        for byte in text.utf8.prefix(Self.maxInputBytes) {
            out.append((byte >= 65 && byte <= 90) ? (byte &+ 32) : byte)
        }
        return out
    }

    func accumulateNGrams(bytes: [UInt8], mask: UInt32, into counts: inout [Int: Double]) {
        let n = bytes.count
        for ng in 3 ... 5 {
            guard n >= ng else { continue }
            let seed = (Self.fnvOffset ^ UInt32(ng)) &* Self.fnvPrime
            for i in 0 ... (n - ng) {
                var h = seed
                for j in i ..< (i + ng) {
                    h = (h ^ UInt32(bytes[j])) &* Self.fnvPrime
                }
                let idx = Int(h & mask)
                let sign: Double = ((h >> 16) & 1) == 0 ? 1.0 : -1.0
                counts[idx, default: 0.0] += sign
            }
        }
    }

    func accumulateTokens(bytes: [UInt8], mask: UInt32, into counts: inout [Int: Double]) {
        let n = bytes.count
        let seed = (Self.fnvOffset ^ 1) &* Self.fnvPrime
        var start = -1
        for i in 0 ... n {
            let isTok = i < n && Self.isTokenByte(bytes[i])
            if isTok && start == -1 {
                start = i
            } else if !isTok && start != -1 {
                let len = i - start
                if len >= 2 && len <= 48 {
                    var h = seed
                    for j in start ..< i {
                        h = (h ^ UInt32(bytes[j])) &* Self.fnvPrime
                    }
                    let idx = Int(h & mask)
                    let sign: Double = ((h >> 16) & 1) == 0 ? 1.5 : -1.5
                    counts[idx, default: 0.0] += sign
                }
                start = -1
            }
        }
    }

    static func isTokenByte(_ b: UInt8) -> Bool {
        (b >= 48 && b <= 57) || (b >= 97 && b <= 122) || b == 95 || b == 45 || b == 46 || b == 47
    }
}
