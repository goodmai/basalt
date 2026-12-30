import BasaltEnvs
import CryptoKit
import Darwin
import Foundation

extension DraughtsVariantSpec {
    public var maxPieces: Int { prefix == "draughts100" ? 40 : 24 }

    public static let draughts100V2 = DraughtsVariantSpec.draughts100.withArchitecture(
        hiddenDims: 512,
        phaseBucketCount: 8,
        piecesPerBucketDivisor: 5
    )

    public static let checkersV2 = DraughtsVariantSpec.checkers.withArchitecture(
        hiddenDims: 512,
        phaseBucketCount: 8,
        piecesPerBucketDivisor: 3
    )
}

public struct DraughtsVariantBoundsReport: Sendable, Codable, Equatable {
    public let prefix: String
    public let hiddenDims: Int
    public let phaseBucketCount: Int
    public let piecesPerBucketDivisor: Int
    public let worstCasePositiveAcc: Int
    public let worstCaseNegativeAcc: Int
    public let int16AccumulatorSafe: Bool
    public let startActiveNeurons: Int
    public let nonZeroFeatureWeights: Int
    public let nonZeroOutputWeights: Int
    public let startEvalCp: Int

    enum CodingKeys: String, CodingKey {
        case prefix
        case hiddenDims = "hidden_dims"
        case phaseBucketCount = "phase_bucket_count"
        case piecesPerBucketDivisor = "pieces_per_bucket_divisor"
        case worstCasePositiveAcc = "worst_case_positive_acc"
        case worstCaseNegativeAcc = "worst_case_negative_acc"
        case int16AccumulatorSafe = "int16_accumulator_safe"
        case startActiveNeurons = "start_active_neurons"
        case nonZeroFeatureWeights = "non_zero_feature_weights"
        case nonZeroOutputWeights = "non_zero_output_weights"
        case startEvalCp = "start_eval_cp"
    }
}

public struct DraughtsNNUEVerificationReport: Sendable, Codable, Equatable {
    public let sha256: String
    public let byteCount: Int
    public let draughts100: DraughtsVariantBoundsReport
    public let checkers: DraughtsVariantBoundsReport

    public var isSafe: Bool {
        draughts100.int16AccumulatorSafe
            && checkers.int16AccumulatorSafe
            && draughts100.nonZeroFeatureWeights > 0
            && checkers.nonZeroFeatureWeights > 0
            && draughts100.nonZeroOutputWeights > 0
            && checkers.nonZeroOutputWeights > 0
    }

    enum CodingKeys: String, CodingKey {
        case sha256, draughts100, checkers
        case byteCount = "byte_count"
    }
}

extension DraughtsVariantNNUE {
    public func verifyBounds() -> DraughtsVariantBoundsReport {
        let (worstPos, worstNeg) = accumulatorExtrema()
        let activeStats = startPositionStats()
        return DraughtsVariantBoundsReport(
            prefix: spec.prefix,
            hiddenDims: spec.hiddenDims,
            phaseBucketCount: spec.phaseBucketCount,
            piecesPerBucketDivisor: spec.piecesPerBucketDivisor,
            worstCasePositiveAcc: worstPos,
            worstCaseNegativeAcc: worstNeg,
            int16AccumulatorSafe: worstPos <= Int(Int16.max) && worstNeg >= Int(Int16.min),
            startActiveNeurons: activeStats.activeNeurons,
            nonZeroFeatureWeights: countNonZero(featureWeights),
            nonZeroOutputWeights: countNonZero(outputWeights),
            startEvalCp: activeStats.evalCp
        )
    }

    private func accumulatorExtrema() -> (maxPos: Int, minNeg: Int) {
        let vecs = spec.hiddenVecs
        let sqCount = spec.squareCount
        let limit = spec.maxPieces
        var worstPos = 0
        var worstNeg = 0
        var positives: [Int] = []
        var negatives: [Int] = []
        positives.reserveCapacity(sqCount)
        negatives.reserveCapacity(sqCount)
        for h in 0 ..< spec.hiddenDims {
            let v = h / 8
            let lane = h % 8
            let bias = Int(featureBias[v][lane])
            positives.removeAll(keepingCapacity: true)
            negatives.removeAll(keepingCapacity: true)
            for sq in 0 ..< sqCount {
                var sqMax = 0
                var sqMin = 0
                for plane in 0 ..< 4 {
                    let w = Int(featureWeights[(plane * sqCount + sq) * vecs + v][lane])
                    if w > sqMax { sqMax = w }
                    if w < sqMin { sqMin = w }
                }
                if sqMax > 0 { positives.append(sqMax) }
                if sqMin < 0 { negatives.append(sqMin) }
            }
            positives.sort(by: >)
            negatives.sort(by: <)
            var posSum = bias
            for idx in 0 ..< min(limit, positives.count) { posSum += positives[idx] }
            var negSum = bias
            for idx in 0 ..< min(limit, negatives.count) { negSum += negatives[idx] }
            if posSum > worstPos { worstPos = posSum }
            if negSum < worstNeg { worstNeg = negSum }
        }
        return (worstPos, worstNeg)
    }

    private func startPositionStats() -> (activeNeurons: Int, evalCp: Int) {
        let planes = spec.prefix == "draughts100"
            ? DraughtsBoardPlanes(Draughts100())
            : DraughtsBoardPlanes(Checkers())
        let acc = buildAccumulator(
            ownMen: planes.ownMen, ownKings: planes.ownKings,
            oppMen: planes.oppMen, oppKings: planes.oppKings
        )
        var active = 0
        for v in 0 ..< spec.hiddenVecs {
            let vec = acc.stm[v]
            for lane in 0 ..< 8 where Int32(vec[lane]) > 0 && Int32(vec[lane]) < qa {
                active += 1
            }
        }
        return (active, evaluate(accumulator: acc, totalPieces: planes.totalPieces))
    }

    private func countNonZero(_ vecs: [SIMD8<Int16>]) -> Int {
        var count = 0
        for vec in vecs {
            for lane in 0 ..< 8 where vec[lane] != 0 { count += 1 }
        }
        return count
    }
}

extension DraughtsNNUE {
    public static let maxSafetensorsBytes = 128 * 1024 * 1024

    public static func sha256Hex(of data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    public static func sha256Hex(ofFile url: URL) throws(DraughtsNNUEError) -> String {
        let data = try readBoundedRegularFile(at: url, maxBytes: maxSafetensorsBytes)
        return sha256Hex(of: data)
    }

    public static func load(from url: URL, expectedSHA256: String) throws(DraughtsNNUEError) -> DraughtsNNUE {
        try verifySafetensorsFile(at: url, expectedSHA256: expectedSHA256).nnue
    }

    public static func load(
        fromSafetensorsData data: Data,
        expectedSHA256: String
    ) throws(DraughtsNNUEError) -> DraughtsNNUE {
        try verifySafetensorsData(data, expectedSHA256: expectedSHA256).nnue
    }

    public static func verifySafetensorsData(
        _ data: Data,
        expectedSHA256: String? = nil
    ) throws(DraughtsNNUEError) -> (nnue: DraughtsNNUE, report: DraughtsNNUEVerificationReport) {
        let actualSHA = sha256Hex(of: data)
        if let expectedSHA256 {
            let normalized = try normalizeExpectedSHA256(expectedSHA256)
            guard actualSHA == normalized else {
                throw .sha256Mismatch(expected: normalized, actual: actualSHA)
            }
        }
        let nnue = try load(fromSafetensorsData: data)
        let report = DraughtsNNUEVerificationReport(
            sha256: actualSHA,
            byteCount: data.count,
            draughts100: nnue.draughts100.verifyBounds(),
            checkers: nnue.checkers.verifyBounds()
        )
        return (nnue, report)
    }

    public static func verifySafetensorsFile(
        at url: URL,
        expectedSHA256: String? = nil
    ) throws(DraughtsNNUEError) -> (nnue: DraughtsNNUE, report: DraughtsNNUEVerificationReport) {
        let data = try readBoundedRegularFile(at: url, maxBytes: maxSafetensorsBytes)
        return try verifySafetensorsData(data, expectedSHA256: expectedSHA256)
    }

    static func readBoundedRegularFile(at url: URL, maxBytes: Int) throws(DraughtsNNUEError) -> Data {
        guard url.isFileURL else {
            throw .invalidSafetensors("Safetensors URL must be a file URL")
        }
        let resolvedPath = url.resolvingSymlinksInPath().path
        let fd = Darwin.open(resolvedPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .invalidSafetensors("Cannot open \(url.lastPathComponent)")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0, (statBuf.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidSafetensors("Safetensors path \(url.lastPathComponent) is not a regular file")
        }
        guard statBuf.st_size <= Int64(maxBytes) else {
            throw .invalidSafetensors("Safetensors file exceeds \(maxBytes) bytes")
        }
        let data: Data
        do {
            data = try handle.read(upToCount: maxBytes + 1) ?? Data()
        } catch {
            throw .invalidSafetensors("Cannot read \(url.lastPathComponent): \(error.localizedDescription)")
        }
        guard data.count <= maxBytes else {
            throw .invalidSafetensors("Safetensors file exceeds \(maxBytes) bytes")
        }
        return data
    }

    private static func normalizeExpectedSHA256(_ raw: String) throws(DraughtsNNUEError) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard trimmed.count == 64, trimmed.utf8.allSatisfy({ b in
            (b >= 48 && b <= 57) || (b >= 97 && b <= 102)
        }) else {
            throw .invalidSafetensors("Expected SHA-256 must be 64 hexadecimal characters")
        }
        return trimmed
    }
}
