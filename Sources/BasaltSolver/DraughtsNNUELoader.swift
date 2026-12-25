import BasaltEnvs
import Foundation

package enum SolverSafetensorsError: Error, Sendable, Equatable {
    case invalidFormat(String)
    case missingTensor(String)
    case unexpectedShape(name: String, expected: [Int], actual: [Int])
    case unexpectedDType(name: String, expected: String, actual: String)
    case nonFiniteValue(String)
}

package struct SolverTensorDescriptor: Sendable, Equatable {
    package let dtype: String
    package let shape: [Int]
    package let startOffset: Int
    package let endOffset: Int
}

package struct SolverSafetensorsHeader: Sendable, Equatable {
    package let bodyStart: Int
    package let metadata: [String: String]
    package let tensors: [String: SolverTensorDescriptor]

    static let maxHeaderBytes = 16 * 1024 * 1024

    package static func parseHeader(from url: URL) throws(SolverSafetensorsError) -> SolverSafetensorsHeader {
        let handle: FileHandle
        do {
            handle = try FileHandle(forReadingFrom: url)
        } catch {
            throw .invalidFormat("Cannot open \(url.lastPathComponent): \(error.localizedDescription)")
        }
        defer { try? handle.close() }
        let fileSize: UInt64
        let prefixData: Data
        do {
            fileSize = try handle.seekToEnd()
            guard fileSize >= 8 else { throw SolverSafetensorsError.invalidFormat("File smaller than 8 bytes") }
            try handle.seek(toOffset: 0)
            prefixData = try handle.read(upToCount: 8) ?? Data()
        } catch let err as SolverSafetensorsError {
            throw err
        } catch {
            throw .invalidFormat("Cannot read safetensors prefix: \(error.localizedDescription)")
        }
        let headerLen = try parseHeaderLength(prefixData, totalBytes: fileSize)
        let headerData: Data
        do {
            headerData = try handle.read(upToCount: headerLen) ?? Data()
        } catch {
            throw .invalidFormat("Cannot read safetensors header: \(error.localizedDescription)")
        }
        guard headerData.count == headerLen else {
            throw .invalidFormat("Truncated safetensors header")
        }
        return try decodeHeaderJSON(headerData, bodyStart: 8 + headerLen, totalBytes: Int(fileSize))
    }

    package static func parseHeader(data: Data) throws(SolverSafetensorsError) -> SolverSafetensorsHeader {
        let headerLen = try parseHeaderLength(data, totalBytes: UInt64(data.count))
        let bodyStart = 8 + headerLen
        return try decodeHeaderJSON(data.subdata(in: 8 ..< bodyStart), bodyStart: bodyStart, totalBytes: data.count)
    }

    private static func parseHeaderLength(_ data: Data, totalBytes: UInt64) throws(SolverSafetensorsError) -> Int {
        guard data.count >= 8 else {
            throw .invalidFormat("File smaller than 8 bytes")
        }
        let headerLen = data.withUnsafeBytes { raw -> UInt64 in
            raw.loadUnaligned(fromByteOffset: 0, as: UInt64.self).littleEndian
        }
        let (bodyStart64, overflow) = UInt64(8).addingReportingOverflow(headerLen)
        guard !overflow, headerLen <= UInt64(maxHeaderBytes), bodyStart64 <= totalBytes, bodyStart64 <= UInt64(Int.max) else {
            throw .invalidFormat("Invalid safetensors header length \(headerLen)")
        }
        return Int(headerLen)
    }

    private static func decodeHeaderJSON(
        _ headerData: Data,
        bodyStart: Int,
        totalBytes: Int
    ) throws(SolverSafetensorsError) -> SolverSafetensorsHeader {
        guard let root = (try? JSONSerialization.jsonObject(with: headerData)) as? [String: Any] else {
            throw .invalidFormat("Malformed JSON header")
        }
        let metadata = (root["__metadata__"] as? [String: String]) ?? [:]
        var tensors: [String: SolverTensorDescriptor] = [:]
        tensors.reserveCapacity(root.count)
        for (name, value) in root where name != "__metadata__" {
            guard let dict = value as? [String: Any],
                  let dtype = dict["dtype"] as? String,
                  let shape = dict["shape"] as? [Int],
                  shape.allSatisfy({ $0 >= 0 }),
                  let offsets = dict["data_offsets"] as? [Int],
                  offsets.count == 2,
                  offsets[0] >= 0,
                  offsets[1] >= offsets[0],
                  offsets[1] <= totalBytes - bodyStart else {
                throw .invalidFormat("Malformed tensor descriptor for \(name)")
            }
            tensors[name] = SolverTensorDescriptor(
                dtype: dtype,
                shape: shape,
                startOffset: bodyStart + offsets[0],
                endOffset: bodyStart + offsets[1]
            )
        }
        return SolverSafetensorsHeader(bodyStart: bodyStart, metadata: metadata, tensors: tensors)
    }

    func requireTensor(
        name: String,
        expectedDType: String,
        expectedShape: [Int]
    ) throws(SolverSafetensorsError) -> SolverTensorDescriptor {
        guard let info = tensors[name] else {
            throw .missingTensor(name)
        }
        guard info.dtype == expectedDType else {
            throw .unexpectedDType(name: name, expected: expectedDType, actual: info.dtype)
        }
        guard info.shape == expectedShape else {
            throw .unexpectedShape(name: name, expected: expectedShape, actual: info.shape)
        }
        return info
    }

    func readInt16Vecs(name: String, shape: [Int], data: Data) throws(SolverSafetensorsError) -> [SIMD8<Int16>] {
        let info = try requireTensor(name: name, expectedDType: "I16", expectedShape: shape)
        let elementCount = try checkedElementCount(shape, name: name)
        guard info.endOffset - info.startOffset == elementCount * 2, elementCount % 8 == 0 else {
            throw .invalidFormat("Byte length mismatch for \(name)")
        }
        let vecCount = elementCount / 8
        return data.withUnsafeBytes { raw in
            var out = [SIMD8<Int16>](repeating: .zero, count: vecCount)
            for idx in 0 ..< vecCount {
                let base = info.startOffset + idx * 16
                out[idx] = SIMD8<Int16>(
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 0, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 2, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 4, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 6, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 8, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 10, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 12, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 14, as: Int16.self))
                )
            }
            return out
        }
    }

    func readInt32Array(name: String, shape: [Int], data: Data) throws(SolverSafetensorsError) -> [Int32] {
        let info = try requireTensor(name: name, expectedDType: "I32", expectedShape: shape)
        let elementCount = try checkedElementCount(shape, name: name)
        guard info.endOffset - info.startOffset == elementCount * 4 else {
            throw .invalidFormat("Byte length mismatch for \(name)")
        }
        return data.withUnsafeBytes { raw in
            var out = [Int32](repeating: 0, count: elementCount)
            for idx in 0 ..< elementCount {
                let base = info.startOffset + idx * 4
                out[idx] = Int32(littleEndian: raw.loadUnaligned(fromByteOffset: base, as: Int32.self))
            }
            return out
        }
    }

    func readFloat32Array(name: String, shape: [Int], data: Data) throws(SolverSafetensorsError) -> [Float] {
        let info = try requireTensor(name: name, expectedDType: "F32", expectedShape: shape)
        let elementCount = try checkedElementCount(shape, name: name)
        guard info.endOffset - info.startOffset == elementCount * 4 else {
            throw .invalidFormat("Byte length mismatch for \(name)")
        }
        var out = [Float](repeating: 0, count: elementCount)
        var nonFiniteIdx: Int?
        data.withUnsafeBytes { raw in
            for idx in 0 ..< elementCount {
                let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: info.startOffset + idx * 4, as: UInt32.self))
                let val = Float(bitPattern: bits)
                if !val.isFinite && nonFiniteIdx == nil { nonFiniteIdx = idx }
                out[idx] = val
            }
        }
        if let bad = nonFiniteIdx {
            throw .nonFiniteValue("\(name)[\(bad)]")
        }
        return out
    }

    private func checkedElementCount(_ shape: [Int], name: String) throws(SolverSafetensorsError) -> Int {
        var total = 1
        for dim in shape {
            let (next, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw .invalidFormat("Shape overflow for \(name)")
            }
            total = next
        }
        return total
    }
}

public enum DraughtsNNUEError: Error, Sendable, Equatable {
    case invalidSafetensors(String)
    case missingTensor(String)
    case unexpectedShape(name: String, expected: [Int], actual: [Int])
    case unexpectedDType(name: String, expected: String, actual: String)

    init(from error: SolverSafetensorsError) {
        switch error {
        case .invalidFormat(let msg):
            self = .invalidSafetensors(msg)
        case .missingTensor(let name):
            self = .missingTensor(name)
        case .unexpectedShape(let name, let expected, let actual):
            self = .unexpectedShape(name: name, expected: expected, actual: actual)
        case .unexpectedDType(let name, let expected, let actual):
            self = .unexpectedDType(name: name, expected: expected, actual: actual)
        case .nonFiniteValue(let msg):
            self = .invalidSafetensors("Non-finite weight \(msg)")
        }
    }
}

public struct DraughtsVariantSpec: Sendable, Equatable {
    public let prefix: String
    public let squareCount: Int
    public let featureCount: Int
    public let hiddenDims: Int
    public let phaseBucketCount: Int
    public let piecesPerBucketDivisor: Int

    public init(
        prefix: String,
        squareCount: Int,
        featureCount: Int,
        hiddenDims: Int,
        phaseBucketCount: Int,
        piecesPerBucketDivisor: Int
    ) {
        self.prefix = prefix
        self.squareCount = squareCount
        self.featureCount = featureCount
        self.hiddenDims = hiddenDims
        self.phaseBucketCount = phaseBucketCount
        self.piecesPerBucketDivisor = piecesPerBucketDivisor
    }

    public func withArchitecture(
        hiddenDims: Int,
        phaseBucketCount: Int,
        piecesPerBucketDivisor: Int? = nil
    ) -> DraughtsVariantSpec {
        let maxPieces = prefix == "draughts100" ? 40 : 24
        let divisor = piecesPerBucketDivisor ?? max(1, (maxPieces + phaseBucketCount - 1) / phaseBucketCount)
        return DraughtsVariantSpec(
            prefix: prefix,
            squareCount: squareCount,
            featureCount: featureCount,
            hiddenDims: hiddenDims,
            phaseBucketCount: phaseBucketCount,
            piecesPerBucketDivisor: max(1, divisor)
        )
    }

    public static let draughts100 = DraughtsVariantSpec(
        prefix: "draughts100",
        squareCount: 50,
        featureCount: 200,
        hiddenDims: 128,
        phaseBucketCount: 4,
        piecesPerBucketDivisor: 10
    )

    public static let checkers = DraughtsVariantSpec(
        prefix: "checkers",
        squareCount: 32,
        featureCount: 128,
        hiddenDims: 128,
        phaseBucketCount: 4,
        piecesPerBucketDivisor: 6
    )

    public var hiddenVecs: Int { hiddenDims / 8 }
    public var boardMask: UInt64 { (UInt64(1) << UInt64(squareCount)) - 1 }
}

public struct DraughtsNNUEQuantization: Sendable, Equatable {
    public let qa: Int32
    public let qb: Int32
    public let scale: Int32

    public init(qa: Int32 = 255, qb: Int32 = 64, scale: Int32 = 400) throws(DraughtsNNUEError) {
        guard qa > 0, qb > 0, scale > 0 else {
            throw .invalidSafetensors("qa, qb, and scale must be positive")
        }
        self.qa = qa
        self.qb = qb
        self.scale = scale
    }
}

public struct DraughtsVariantNNUE: Sendable, Equatable {
    public let spec: DraughtsVariantSpec
    public let quantization: DraughtsNNUEQuantization
    public let featureWeights: [SIMD8<Int16>]
    public let featureBias: [SIMD8<Int16>]
    public let outputWeights: [SIMD8<Int16>]
    public let outputBias: [Int32]

    public var qa: Int32 { quantization.qa }
    public var qb: Int32 { quantization.qb }
    public var scale: Int32 { quantization.scale }

    public init(
        spec: DraughtsVariantSpec,
        quantization: DraughtsNNUEQuantization,
        featureWeights: [SIMD8<Int16>],
        featureBias: [SIMD8<Int16>],
        outputWeights: [SIMD8<Int16>],
        outputBias: [Int32]
    ) throws(DraughtsNNUEError) {
        guard spec.hiddenDims >= 8,
              spec.hiddenDims <= DraughtsNNUEAccumulator.maxVecs * 8,
              spec.hiddenDims % 8 == 0,
              spec.phaseBucketCount >= 1,
              spec.phaseBucketCount <= 16,
              spec.piecesPerBucketDivisor >= 1,
              spec.featureCount == spec.squareCount * 4,
              featureWeights.count == spec.featureCount * spec.hiddenVecs,
              featureBias.count == spec.hiddenVecs,
              outputWeights.count == spec.phaseBucketCount * spec.hiddenVecs * 2,
              outputBias.count == spec.phaseBucketCount else {
            throw .invalidSafetensors("Invalid tensor lengths for \(spec.prefix)")
        }
        self.spec = spec
        self.quantization = quantization
        self.featureWeights = featureWeights
        self.featureBias = featureBias
        self.outputWeights = outputWeights
        self.outputBias = outputBias
    }

    public func phaseBucket(totalPieces: Int) -> Int {
        let clamped = max(1, totalPieces)
        return max(0, min(spec.phaseBucketCount - 1, (clamped - 1) / spec.piecesPerBucketDivisor))
    }

    public func buildAccumulator(
        ownMen: UInt64,
        ownKings: UInt64,
        oppMen: UInt64,
        oppKings: UInt64
    ) -> DraughtsNNUEAccumulator {
        let mask = spec.boardMask
        var acc = DraughtsNNUEAccumulator(activeVecs: spec.hiddenVecs)
        acc.reset(bias: featureBias)
        featureWeights.withUnsafeBufferPointer { weights in
            addPlane(ownMen & mask, stmPlane: 0, nstmPlane: 2, weights: weights, acc: &acc)
            addPlane(ownKings & mask, stmPlane: 1, nstmPlane: 3, weights: weights, acc: &acc)
            addPlane(oppMen & mask, stmPlane: 2, nstmPlane: 0, weights: weights, acc: &acc)
            addPlane(oppKings & mask, stmPlane: 3, nstmPlane: 1, weights: weights, acc: &acc)
        }
        return acc
    }

    public func evaluate(accumulator: borrowing DraughtsNNUEAccumulator, totalPieces: Int) -> Int {
        guard totalPieces > 0 else { return 0 }
        let bucket = phaseBucket(totalPieces: totalPieces)
        let zero = SIMD8<Int32>(repeating: 0)
        let maxVal = SIMD8<Int32>(repeating: qa)
        var sum = Int64(0)
        let stmRowBase = bucket * (spec.hiddenVecs * 2)
        let nstmRowBase = stmRowBase + spec.hiddenVecs
        for v in 0 ..< spec.hiddenVecs {
            let s = pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: accumulator.stm[v])))
            let sw = outputWeights[stmRowBase + v]
            for lane in 0 ..< 8 {
                let sv = Int64(s[lane])
                sum += sv * sv * Int64(sw[lane])
            }

            let n = pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: accumulator.nstm[v])))
            let nw = outputWeights[nstmRowBase + v]
            for lane in 0 ..< 8 {
                let nv = Int64(n[lane])
                sum += nv * nv * Int64(nw[lane])
            }
        }
        let rawOut = (sum / Int64(qa)) + Int64(outputBias[bucket])
        let cp = (rawOut * Int64(scale)) / (Int64(qa) * Int64(qb))
        return Int(max(-15_000, min(15_000, cp)))
    }

    public func evaluate(
        ownMen: UInt64,
        ownKings: UInt64,
        oppMen: UInt64,
        oppKings: UInt64
    ) -> Int {
        let mask = spec.boardMask
        let total = (ownMen & mask).nonzeroBitCount
            + (ownKings & mask).nonzeroBitCount
            + (oppMen & mask).nonzeroBitCount
            + (oppKings & mask).nonzeroBitCount
        guard total > 0 else { return 0 }
        let acc = buildAccumulator(ownMen: ownMen, ownKings: ownKings, oppMen: oppMen, oppKings: oppKings)
        return evaluate(accumulator: acc, totalPieces: total)
    }

    private func addPlane(
        _ bits: UInt64,
        stmPlane: Int,
        nstmPlane: Int,
        weights: UnsafeBufferPointer<SIMD8<Int16>>,
        acc: inout DraughtsNNUEAccumulator
    ) {
        let sqCount = spec.squareCount
        let stmOffset = stmPlane * sqCount
        let nstmOffset = nstmPlane * sqCount
        var remaining = bits
        while remaining != 0 {
            let sq = remaining.trailingZeroBitCount
            remaining &= remaining - 1
            acc.addFeature(stmOffset + sq, toSTM: true, weights: weights)
            acc.addFeature(nstmOffset + (sqCount - 1 - sq), toSTM: false, weights: weights)
        }
    }
}

public struct DraughtsNNUE: Sendable, Equatable {
    public static let defaultHuggingFaceRepo = "goodmai/basalt-ts-v3-solver"
    public static let defaultHuggingFacePath = "runs/v21_ts21_nnue_dora/draughts_nnue.safetensors"

    public let draughts100: DraughtsVariantNNUE
    public let checkers: DraughtsVariantNNUE

    public init(draughts100: DraughtsVariantNNUE, checkers: DraughtsVariantNNUE) throws(DraughtsNNUEError) {
        guard draughts100.spec.prefix == "draughts100",
              draughts100.spec.squareCount == 50,
              checkers.spec.prefix == "checkers",
              checkers.spec.squareCount == 32 else {
            throw .invalidSafetensors("Variant specs must match draughts100 and checkers")
        }
        self.draughts100 = draughts100
        self.checkers = checkers
    }

    public static func load(from url: URL) throws -> DraughtsNNUE {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        return try load(fromSafetensorsData: data)
    }

    public static func load(fromSafetensorsData data: Data) throws(DraughtsNNUEError) -> DraughtsNNUE {
        let header: SolverSafetensorsHeader
        do {
            header = try SolverSafetensorsHeader.parseHeader(data: data)
        } catch {
            throw DraughtsNNUEError(from: error)
        }
        try validateMetadata(header.metadata)
        let quantization = try DraughtsNNUEQuantization(
            qa: try parseMetaInt32("qa", defaultValue: 255, in: header.metadata),
            qb: try parseMetaInt32("qb", defaultValue: 64, in: header.metadata),
            scale: try parseMetaInt32("scale", defaultValue: 400, in: header.metadata)
        )
        let d100Spec = try resolveVariantSpec(base: .draughts100, in: header.metadata)
        let chkSpec = try resolveVariantSpec(base: .checkers, in: header.metadata)
        let d100 = try loadVariant(spec: d100Spec, quantization: quantization, header: header, data: data)
        let chk = try loadVariant(spec: chkSpec, quantization: quantization, header: header, data: data)
        return try DraughtsNNUE(draughts100: d100, checkers: chk)
    }

    public func evaluate(_ position: Draughts100) -> Int {
        draughts100.evaluate(
            ownMen: position.ownMen,
            ownKings: position.ownKings,
            oppMen: position.opponentMen & ~position.capturedMask,
            oppKings: position.opponentKings & ~position.capturedMask
        )
    }

    public func evaluate(_ position: Checkers) -> Int {
        checkers.evaluate(
            ownMen: UInt64(position.ownMen),
            ownKings: UInt64(position.ownKings),
            oppMen: UInt64(position.opponentMen),
            oppKings: UInt64(position.opponentKings)
        )
    }
}

extension DraughtsNNUE {
    private static func validateMetadata(_ meta: [String: String]) throws(DraughtsNNUEError) {
        if let arch = meta["architecture"],
           arch != "DualBitboardNNUE-SCReLU-INT16",
           arch != "DualBitboardNNUE-v2-SCReLU-INT16" {
            throw .invalidSafetensors("Unsupported architecture \(arch)")
        }
        if let act = meta["activation"], act != "screlu" {
            throw .invalidSafetensors("Unsupported activation \(act)")
        }
    }

    private static func resolveVariantSpec(
        base: DraughtsVariantSpec,
        in meta: [String: String]
    ) throws(DraughtsNNUEError) -> DraughtsVariantSpec {
        if let raw = meta["\(base.prefix)_features"], Int(raw) != base.featureCount {
            throw .invalidSafetensors("Metadata \(base.prefix)_features=\(raw) does not match expected \(base.featureCount)")
        }
        let hiddenDims = try parseMetaBoundedInt(
            "\(base.prefix)_hidden_dim", defaultValue: base.hiddenDims, range: 8 ... 512, in: meta
        )
        guard hiddenDims % 8 == 0 else {
            throw .invalidSafetensors("Metadata \(base.prefix)_hidden_dim=\(hiddenDims) must be a multiple of 8")
        }
        let buckets = try parseMetaBoundedInt(
            "\(base.prefix)_phase_buckets", defaultValue: base.phaseBucketCount, range: 1 ... 16, in: meta
        )
        let divisor: Int? = if meta["\(base.prefix)_pieces_per_bucket"] != nil {
            try parseMetaBoundedInt("\(base.prefix)_pieces_per_bucket", defaultValue: base.piecesPerBucketDivisor, range: 1 ... 40, in: meta)
        } else {
            nil
        }
        return base.withArchitecture(hiddenDims: hiddenDims, phaseBucketCount: buckets, piecesPerBucketDivisor: divisor)
    }

    private static func parseMetaBoundedInt(
        _ key: String,
        defaultValue: Int,
        range: ClosedRange<Int>,
        in meta: [String: String]
    ) throws(DraughtsNNUEError) -> Int {
        guard let raw = meta[key] else { return defaultValue }
        guard let parsed = Int(raw), range.contains(parsed) else {
            throw .invalidSafetensors("Invalid metadata \(key)=\(raw)")
        }
        return parsed
    }

    private static func parseMetaInt32(
        _ key: String,
        defaultValue: Int32,
        in meta: [String: String]
    ) throws(DraughtsNNUEError) -> Int32 {
        guard let raw = meta[key] else { return defaultValue }
        guard let parsed = Int32(raw), parsed > 0 else {
            throw .invalidSafetensors("Invalid metadata \(key)=\(raw)")
        }
        return parsed
    }

    private static func loadVariant(
        spec: DraughtsVariantSpec,
        quantization: DraughtsNNUEQuantization,
        header: SolverSafetensorsHeader,
        data: Data
    ) throws(DraughtsNNUEError) -> DraughtsVariantNNUE {
        do {
            let ftW = try header.readInt16Vecs(
                name: "\(spec.prefix).ft.weight", shape: [spec.featureCount, spec.hiddenDims], data: data)
            let ftB = try header.readInt16Vecs(
                name: "\(spec.prefix).ft.bias", shape: [spec.hiddenDims], data: data)
            let outW = try header.readInt16Vecs(
                name: "\(spec.prefix).out.weight", shape: [spec.phaseBucketCount, spec.hiddenDims * 2], data: data)
            let outB = try header.readInt32Array(
                name: "\(spec.prefix).out.bias", shape: [spec.phaseBucketCount], data: data)
            return try DraughtsVariantNNUE(
                spec: spec, quantization: quantization,
                featureWeights: ftW, featureBias: ftB, outputWeights: outW, outputBias: outB
            )
        } catch let err as DraughtsNNUEError {
            throw err
        } catch let err as SolverSafetensorsError {
            throw DraughtsNNUEError(from: err)
        } catch {
            throw .invalidSafetensors("\(error.localizedDescription)")
        }
    }
}
