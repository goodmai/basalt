import BasaltCore
import CryptoKit
import Darwin
import Foundation
import MLX

public struct LAMQPackedCodes: Sendable, Equatable {
    public let words: [UInt32]
    public let rows: Int
    public let columns: Int
    public let bits: Int
    public let wordsPerRow: Int

    public init(words: [UInt32], rows: Int, columns: Int, bits: Int, wordsPerRow: Int) {
        self.words = words
        self.rows = rows
        self.columns = columns
        self.bits = bits
        self.wordsPerRow = wordsPerRow
    }
}

public enum LAMQBitStreamCodec {
    public static func pack(_ codes: [UInt32], rows: Int, columns: Int, bits: Int) throws(BasaltError) -> LAMQPackedCodes {
        guard rows >= 0, columns >= 0, (1 ... 8).contains(bits), codes.count == rows * columns else {
            throw .modelConfigurationInvalid(path: "pack", reason: "invalid bit-stream shape (\(rows)x\(columns)) or bits \(bits)")
        }
        let blocks = (columns + 31) / 32
        let wordsPerRow = blocks * bits
        let limit = UInt32(1 << bits)
        var words = [UInt32](repeating: 0, count: rows * wordsPerRow)
        for r in 0 ..< rows {
            for g in 0 ..< blocks {
                let dst = r * wordsPerRow + g * bits
                for k in 0 ..< 32 {
                    let col = g * 32 + k
                    let raw = col < columns ? codes[r * columns + col] : 0
                    guard raw < limit else {
                        throw .modelConfigurationInvalid(path: "pack", reason: "code \(raw) exceeds \(bits)-bit range")
                    }
                    let bit = k * bits
                    let wordIdx = bit >> 5
                    let shift = bit & 31
                    let shifted = UInt64(raw) << UInt64(shift)
                    words[dst + wordIdx] |= UInt32(truncatingIfNeeded: shifted)
                    if shift + bits > 32 {
                        words[dst + wordIdx + 1] |= UInt32(truncatingIfNeeded: shifted >> 32)
                    }
                }
            }
        }
        return LAMQPackedCodes(words: words, rows: rows, columns: columns, bits: bits, wordsPerRow: wordsPerRow)
    }

    public static func unpack(_ words: [UInt32], rows: Int, columns: Int, bits: Int) throws(BasaltError) -> [UInt32] {
        guard rows >= 0, columns >= 0, (1 ... 8).contains(bits) else {
            throw .modelConfigurationInvalid(path: "unpack", reason: "invalid bit-stream shape (\(rows)x\(columns)) or bits \(bits)")
        }
        let blocks = (columns + 31) / 32
        let wordsPerRow = blocks * bits
        guard words.count == rows * wordsPerRow else {
            throw .modelConfigurationInvalid(path: "unpack", reason: "word count \(words.count) != \(rows)x\(wordsPerRow)")
        }
        let mask = UInt64((1 << bits) - 1)
        var out = [UInt32](repeating: 0, count: rows * columns)
        for r in 0 ..< rows {
            for g in 0 ..< blocks {
                let src = r * wordsPerRow + g * bits
                for k in 0 ..< 32 {
                    let col = g * 32 + k
                    guard col < columns else { break }
                    let bit = k * bits
                    let wordIdx = bit >> 5
                    let shift = bit & 31
                    var value = UInt64(words[src + wordIdx]) >> UInt64(shift)
                    if shift + bits > 32 {
                        value |= UInt64(words[src + wordIdx + 1]) << UInt64(32 - shift)
                    }
                    out[r * columns + col] = UInt32(value & mask)
                }
            }
        }
        return out
    }

    public static func unpackInt32(_ words: [Int32], rows: Int, columns: Int, bits: Int) throws(BasaltError) -> [UInt32] {
        try unpack(words.map { UInt32(bitPattern: $0) }, rows: rows, columns: columns, bits: bits)
    }

    public static func packTrellisStates(
        _ states: [UInt32], rows: Int, columns: Int, bits: Int, stateBits: Int = 12
    ) throws(BasaltError) -> LAMQPackedCodes {
        guard rows >= 0, columns > 0, (1 ... 8).contains(bits), (bits ... 16).contains(stateBits), states.count == rows * columns else {
            throw .modelConfigurationInvalid(path: "trellis", reason: "invalid trellis geometry (\(rows)x\(columns), bits=\(bits))")
        }
        let paddedColumns = ((columns + 31) / 32) * 32
        let symLimit = UInt32(1 << bits)
        let symMask = symLimit - 1
        let keepMask = UInt32((1 << (stateBits - bits)) - 1)
        var reversedSymbols = [UInt32](repeating: 0, count: rows * paddedColumns)
        for r in 0 ..< rows {
            let srcBase = r * columns
            guard states[srcBase] < symLimit else {
                throw .modelConfigurationInvalid(path: "trellis", reason: "trellis path at row \(r) does not start from state 0")
            }
            for c in 0 ..< columns {
                let cur = states[srcBase + c]
                guard cur < UInt32(1 << stateBits), c == 0 || (cur >> bits) == (states[srcBase + c - 1] & keepMask) else {
                    throw .modelConfigurationInvalid(path: "trellis", reason: "invalid trellis transition at row \(r) col \(c)")
                }
                reversedSymbols[r * paddedColumns + (paddedColumns - 1 - c)] = cur & symMask
            }
        }
        let packed = try pack(reversedSymbols, rows: rows, columns: paddedColumns, bits: bits)
        return LAMQPackedCodes(words: packed.words, rows: rows, columns: columns, bits: bits, wordsPerRow: packed.wordsPerRow)
    }

    public static func unpackTrellisStates(
        _ words: [UInt32], rows: Int, columns: Int, bits: Int, stateBits: Int = 12
    ) throws(BasaltError) -> [UInt32] {
        guard rows >= 0, columns > 0, (1 ... 8).contains(bits), (bits ... 16).contains(stateBits) else {
            throw .modelConfigurationInvalid(path: "trellis", reason: "invalid trellis geometry (\(rows)x\(columns), bits=\(bits))")
        }
        let paddedColumns = ((columns + 31) / 32) * 32
        let reversed = try unpack(words, rows: rows, columns: paddedColumns, bits: bits)
        let stateMask = UInt32((1 << stateBits) - 1)
        var out = [UInt32](repeating: 0, count: rows * columns)
        for r in 0 ..< rows {
            var state: UInt32 = 0
            for c in 0 ..< columns {
                let sym = reversed[r * paddedColumns + (paddedColumns - 1 - c)]
                state = ((state << UInt32(bits)) | sym) & stateMask
                out[r * columns + c] = state
            }
        }
        return out
    }

    public static func unpackTrellisStatesInt32(
        _ words: [Int32], rows: Int, columns: Int, bits: Int, stateBits: Int = 12
    ) throws(BasaltError) -> [UInt32] {
        try unpackTrellisStates(words.map { UInt32(bitPattern: $0) }, rows: rows, columns: columns, bits: bits, stateBits: stateBits)
    }

    public static func gaussianLloydMaxLevels(bits: Int, iterations: Int = 500) throws(BasaltError) -> [Float] {
        guard (1 ... 8).contains(bits), iterations > 0 else {
            throw .modelConfigurationInvalid(path: "lloyd_max", reason: "unsupported bit width \(bits)")
        }
        let count = 1 << bits
        var bounds = [Double](repeating: 0, count: count + 1)
        bounds[0] = -.infinity
        bounds[count] = .infinity
        let sqrt3 = 3.0.squareRoot()
        for i in 1 ..< count { bounds[i] = inverseNormalCDF(Double(i) / Double(count)) * sqrt3 }
        var levels = gaussianCentroids(bounds: bounds)
        for _ in 0 ..< iterations {
            for i in 1 ..< count { bounds[i] = 0.5 * (levels[i - 1] + levels[i]) }
            levels = gaussianCentroids(bounds: bounds)
        }
        return levels.map { Float($0) }
    }

    private static func gaussianCentroids(bounds: [Double]) -> [Double] {
        let invSqrt2Pi = 1.0 / (2.0 * Double.pi).squareRoot()
        let invSqrt2 = 1.0 / 2.0.squareRoot()
        return (0 ..< bounds.count - 1).map { i in
            let (a, b) = (bounds[i], bounds[i + 1])
            let pa = a.isInfinite ? 0.0 : Foundation.exp(-0.5 * a * a) * invSqrt2Pi
            let pb = b.isInfinite ? 0.0 : Foundation.exp(-0.5 * b * b) * invSqrt2Pi
            let cdfA = a.isInfinite ? (a < 0 ? 0.0 : 1.0) : 0.5 * (1.0 + Foundation.erf(a * invSqrt2))
            let cdfB = b.isInfinite ? (b < 0 ? 0.0 : 1.0) : 0.5 * (1.0 + Foundation.erf(b * invSqrt2))
            return (pa - pb) / max(1e-300, cdfB - cdfA)
        }
    }

    private static func inverseNormalCDF(_ p: Double) -> Double {
        let a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239]
        let b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
        let c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
        let d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
        var x: Double
        if p < 0.02425 || p > 0.97575 {
            let tail = p < 0.02425 ? p : 1.0 - p
            let q = (-2.0 * Foundation.log(tail)).squareRoot()
            let num = c.reduce(0.0) { $0 * q + $1 }
            let den = d.reduce(0.0) { $0 * q + $1 } * q + 1.0
            x = p < 0.02425 ? (num / den) : -(num / den)
        } else {
            let q = p - 0.5
            let r = q * q
            let num = a.reduce(0.0) { $0 * r + $1 } * q
            let den = b.reduce(0.0) { $0 * r + $1 } * r + 1.0
            x = num / den
        }
        let invSqrt2Pi = 1.0 / (2.0 * Double.pi).squareRoot()
        let invSqrt2 = 1.0 / 2.0.squareRoot()
        for _ in 0 ..< 2 {
            x -= (0.5 * (1.0 + Foundation.erf(x * invSqrt2)) - p) / max(1e-300, Foundation.exp(-0.5 * x * x) * invSqrt2Pi)
        }
        return x
    }
}

public enum LAMQRHT {
    public static func factor(_ n: Int) throws(BasaltError) -> (sylvesterOrder: Int, paleyOrder: Int) {
        guard n > 0 else {
            throw .modelConfigurationInvalid(path: "rht", reason: "rotation width must be positive, got \(n)")
        }
        let maxShift = Int.bitWidth - 1 - n.leadingZeroBitCount
        for a in stride(from: maxShift, through: 0, by: -1) {
            let sylvester = 1 << a
            guard n.isMultiple(of: sylvester) else { continue }
            let paley = n / sylvester
            if paley == 1 || paley == 2 || ((paley - 1) > 2 && (paley - 1) % 4 == 3 && isPrime(paley - 1)) {
                return (sylvester, paley)
            }
        }
        throw .modelConfigurationInvalid(path: "rht", reason: "no Sylvester/Paley Hadamard construction for width \(n)")
    }

    public static func paleyMatrix(order p: Int) throws(BasaltError) -> [Float] {
        if p == 1 { return [1.0] }
        if p == 2 { return [1.0, 1.0, 1.0, -1.0] }
        let q = p - 1
        guard q > 2, q % 4 == 3, isPrime(q) else {
            throw .modelConfigurationInvalid(path: "rht", reason: "invalid Paley order \(p)")
        }
        var chi = [Float](repeating: -1.0, count: q)
        chi[0] = 0.0
        for i in 1 ..< q where modPow(i, (q - 1) / 2, q) == 1 { chi[i] = 1.0 }
        var matrix = [Float](repeating: 0.0, count: p * p)
        for c in 0 ..< p { matrix[c] = 1.0 }
        for r in 1 ..< p { matrix[r * p] = -1.0 }
        for i in 0 ..< q {
            for j in 0 ..< q {
                matrix[(i + 1) * p + (j + 1)] = i == j ? 1.0 : chi[((j - i) % q + q) % q]
            }
        }
        return matrix
    }

    public static func applyForward(_ x: MLXArray, signs: MLXArray) throws(BasaltError) -> MLXArray {
        try applyRotation(x, signs: signs, transpose: false)
    }

    public static func applyBackward(_ y: MLXArray, signs: MLXArray) throws(BasaltError) -> MLXArray {
        try applyRotation(y, signs: signs, transpose: true)
    }

    private static func applyRotation(_ input: MLXArray, signs: MLXArray, transpose: Bool) throws(BasaltError) -> MLXArray {
        guard input.ndim >= 1 else {
            throw .modelConfigurationInvalid(path: "rht", reason: "rotation input must have rank >= 1")
        }
        let n = input.dim(-1)
        let signsF = signs.asType(.float32)
        guard signsF.dim(-1) == n else {
            throw .modelConfigurationInvalid(path: "rht", reason: "signs width \(signsF.dim(-1)) != input width \(n)")
        }
        let (sylvester, paley) = try factor(n)
        let origShape = input.shape
        let norm = 1.0 / Float(n).squareRoot()
        let current = transpose ? input.asType(.float32) : input.asType(.float32) * signsF
        if paley == 1 {
            let transformed = hadamardTransform(current.reshaped(-1, n), scale: norm).reshaped(origShape)
            return transpose ? transformed * signsF : transformed
        }
        var grid = current.reshaped(-1, sylvester, paley)
        if sylvester > 1 {
            grid = hadamardTransform(grid.transposed(0, 2, 1), scale: 1.0).transposed(0, 2, 1)
        }
        let pMat = MLXArray(try paleyMatrix(order: paley), [paley, paley])
        let mixed = (matmul(grid.reshaped(-1, paley), transpose ? pMat : pMat.T) * norm).reshaped(origShape)
        return transpose ? mixed * signsF : mixed
    }

    private static func isPrime(_ n: Int) -> Bool {
        guard n > 1 else { return false }
        var d = 2
        while d * d <= n {
            if n.isMultiple(of: d) { return false }
            d += 1
        }
        return true
    }

    private static func modPow(_ base: Int, _ exp: Int, _ mod: Int) -> Int {
        var result = 1
        var b = base % mod
        var e = exp
        while e > 0 {
            if (e & 1) != 0 { result = (result * b) % mod }
            b = (b * b) % mod
            e >>= 1
        }
        return result
    }
}

public enum LAMQPackReader {
    public static func reconstructDenseMatrix(
        codes: MLXArray, scales: MLXArray, bits: Int, columns: Int, family: String?, trellisValues: MLXArray?, sIn: MLXArray, sOut: MLXArray?, dtype: DType = .float32
    ) throws(BasaltError) -> MLXArray {
        guard codes.ndim == 2, codes.dim(0) > 0, columns > 0, scales.size == codes.dim(0) else {
            throw .modelConfigurationInvalid(path: "matrix", reason: "invalid packed matrix shape \(codes.shape) or scales \(scales.shape)")
        }
        let rows = codes.dim(0)
        let u32Array = codes.dtype == .uint32 ? codes : codes.view(dtype: .uint32)
        eval(u32Array)
        let words = u32Array.asArray(UInt32.self)
        let isTrellis = family == "tr" || family == "trellis"
        let indices: [UInt32]
        let table: MLXArray
        if isTrellis {
            guard let trellisValues, trellisValues.size >= 4096 else {
                throw .modelConfigurationInvalid(path: "matrix", reason: "missing or undersized trellis.k\(bits) state values")
            }
            indices = try LAMQBitStreamCodec.unpackTrellisStates(words, rows: rows, columns: columns, bits: bits)
            table = trellisValues.asType(.float32).reshaped([-1])
        } else {
            indices = try LAMQBitStreamCodec.unpack(words, rows: rows, columns: columns, bits: bits)
            table = MLXArray(try LAMQBitStreamCodec.gaussianLloydMaxLevels(bits: bits))
        }
        let values = MLX.take(table, MLXArray(indices.map(Int32.init), [rows, columns]), axis: 0)
        var reconstructed = try LAMQRHT.applyBackward(values * scales.asType(.float32).reshaped([rows, 1]), signs: sIn)
        if let sOut {
            reconstructed = try LAMQRHT.applyBackward(reconstructed.transposed(1, 0), signs: sOut).transposed(1, 0)
        }
        return dtype == .float32 ? reconstructed : reconstructed.asType(dtype)
    }

    public static func loadLAMQModelWeights(
        directory: URL, dtype: DType = .float32
    ) throws(BasaltError) -> (manifest: LAMQManifest, weights: [String: MLXArray]) {
        let manifestURL = directory.appending(component: LAMQManifest.manifestFileName)
        let manifest = try LAMQFormatDetector.parseLAMQManifest(
            data: try HubPathContainment.readContainedFile(manifestURL, under: directory), path: manifestURL.path
        )
        let weightsURL = directory.appending(component: "model.safetensors")
        guard HubPathContainment.isContainedOrHubBlob(weightsURL, under: directory),
              let resolvedWeights = HubPathContainment.canonicalPath(weightsURL.path) else {
            throw .weightsCorrupted(path: weightsURL.path, reason: "model.safetensors missing or escapes model directory")
        }
        let rawTensors: [String: MLXArray]
        do { rawTensors = try MLX.loadArrays(url: URL(fileURLWithPath: resolvedWeights)) }
        catch { throw .weightsCorrupted(path: weightsURL.path, reason: error.localizedDescription) }
        return (manifest, try decodeLAMQWeights(manifest: manifest, rawTensors: rawTensors, path: weightsURL.path, dtype: dtype))
    }

    private static func decodeLAMQWeights(
        manifest: LAMQManifest, rawTensors: [String: MLXArray], path: String, dtype: DType
    ) throws(BasaltError) -> [String: MLXArray] {
        var consumed: Set<String> = []
        var weights: [String: MLXArray] = [:]
        for name in manifest.matrices.keys.sorted() {
            guard let spec = manifest.matrices[name] else { continue }
            guard let codes = rawTensors["\(name).codes"], let scales = rawTensors["\(name).scales"], let sIn = rawTensors["\(name).s_in"] else {
                throw .weightsCorrupted(path: path, reason: "missing tensors for matrix '\(name)'")
            }
            let sOut = rawTensors["\(name).s_out"]
            if spec.outRot && sOut == nil { throw .weightsCorrupted(path: path, reason: "missing '\(name).s_out'") }
            let trellisKey = "trellis.k\(spec.bits)"
            weights[name] = try reconstructDenseMatrix(
                codes: codes, scales: scales, bits: spec.bits, columns: spec.columns,
                family: spec.family, trellisValues: spec.isTrellis ? rawTensors[trellisKey] : nil, sIn: sIn, sOut: sOut, dtype: dtype
            )
            consumed.formUnion(["\(name).codes", "\(name).scales", "\(name).s_in", "\(name).s_out"])
            if spec.isTrellis { consumed.insert(trellisKey) }
        }
        for (name, tensor) in rawTensors where !consumed.contains(name) && !name.hasPrefix("trellis.k") {
            weights[name] = tensor.dtype.isFloatingPoint ? tensor.asType(dtype) : tensor
        }
        return weights
    }
}

extension LAMQPackReader {
    public static func loadOpGraphArtifact(
        directory: URL, verifyChecksums: Bool = true, dtype: DType = .float32
    ) throws(BasaltError) -> (manifest: OpGraphPackedManifest, tensors: [String: MLXArray], reconstructedMatrices: [String: MLXArray]) {
        let artifactURL = directory.appending(component: OpGraphPackedManifest.manifestFileName)
        let manifest = try LAMQFormatDetector.parseOpGraphManifest(
            data: try HubPathContainment.readContainedFile(artifactURL, under: directory), path: artifactURL.path
        )
        let owners = try manifest.validateLayout(path: artifactURL.path)
        let blobURL = directory.appending(component: manifest.blob)
        let blobData = try readContainedBlob(blobURL, under: directory, expectedBytes: manifest.blobBytes)
        let tensors = try decodeOpGraphTensors(manifest: manifest, owners: owners, blobData: blobData, verifyChecksums: verifyChecksums, path: blobURL.path)
        var matrices: [String: MLXArray] = [:]
        for (name, spec) in manifest.matrices ?? [:] where spec.kind == "grouped" {
            matrices[name] = try reconstructOpGraphGroupedMatrix(name: name, spec: spec, tensors: tensors, dtype: dtype)
        }
        return (manifest, tensors, matrices)
    }

    private static func readContainedBlob(_ blobURL: URL, under directory: URL, expectedBytes: Int) throws(BasaltError) -> Data {
        guard HubPathContainment.isContainedOrHubBlob(blobURL, under: directory),
              let resolved = HubPathContainment.canonicalPath(blobURL.path) else {
            throw .weightsCorrupted(path: blobURL.path, reason: "weights.bin escapes model directory")
        }
        let fd = Darwin.open(resolved, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else { throw .weightsCorrupted(path: blobURL.path, reason: String(cString: strerror(errno))) }
        defer { _ = Darwin.close(fd) }
        var st = Darwin.stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG, st.st_size == Int64(expectedBytes) else {
            throw .weightsCorrupted(path: blobURL.path, reason: "weights.bin size or file type mismatch")
        }
        do { return try FileHandle(fileDescriptor: fd, closeOnDealloc: false).readToEnd() ?? Data() }
        catch { throw .weightsCorrupted(path: blobURL.path, reason: error.localizedDescription) }
    }
}

extension LAMQPackReader {
    private static func decodeOpGraphTensors(
        manifest: OpGraphPackedManifest, owners: [String: String], blobData: Data, verifyChecksums: Bool, path: String
    ) throws(BasaltError) -> [String: MLXArray] {
        var tensors: [String: MLXArray] = [:]
        for name in manifest.tensors.keys.sorted() {
            guard let spec = manifest.tensors[name] else { continue }
            if let owner = owners[name], owner != name {
                guard let anchor = tensors[owner] else { throw .weightsCorrupted(path: path, reason: "missing alias '\(owner)'") }
                tensors[name] = anchor
                continue
            }
            let start = blobData.startIndex + spec.offset
            let end = start + spec.nbytes
            guard spec.offset >= 0, end <= blobData.endIndex else {
                throw .weightsCorrupted(path: path, reason: "tensor '\(name)' out of bounds")
            }
            let slice = blobData[start ..< end]
            if verifyChecksums && SHA256.hash(data: slice).map({ String(format: "%02x", $0) }).joined() != spec.sha256 {
                throw .weightsCorrupted(path: path, reason: "checksum mismatch for '\(name)'")
            }
            tensors[name] = makeMLXArray(from: slice, spec: spec)
        }
        return tensors
    }

    package static func makeMLXArray(from slice: Data, spec: OpGraphTensorSpec) -> MLXArray {
        let shape = spec.shape
        let raw = slice.bytes
        let count = spec.nbytes / spec.dtype.byteWidth
        switch spec.dtype {
        case .f32: return MLXArray(readValues(raw, count: count, as: UInt32.self).map(Float.init(bitPattern:)), shape)
        case .f16: return MLXArray(readValues(raw, count: count, as: UInt16.self).map(Float16.init(bitPattern:)), shape)
        case .bf16: return MLXArray(readValues(raw, count: count, as: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }, shape).asType(.bfloat16)
        case .u32: return MLXArray(readValues(raw, count: count, as: UInt32.self), shape)
        case .i32: return MLXArray(readValues(raw, count: count, as: Int32.self), shape)
        case .i8: return MLXArray(readValues(raw, count: count, as: Int8.self), shape)
        case .u8: return MLXArray(readValues(raw, count: count, as: UInt8.self), shape)
        case .i16: return MLXArray(readValues(raw, count: count, as: Int16.self), shape)
        case .u16: return MLXArray(readValues(raw, count: count, as: UInt16.self), shape)
        case .i64: return MLXArray(readValues(raw, count: count, as: Int64.self), shape)
        case .f64: return MLXArray(readValues(raw, count: count, as: UInt64.self).map { Float(Double(bitPattern: $0)) }, shape)
        case .bool: return MLXArray(readValues(raw, count: count, as: UInt8.self).map { $0 != 0 }, shape)
        }
    }

    private static func readValues<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, count: Int, as type: T.Type) -> [T] {
        (0 ..< count).map { T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: $0 * MemoryLayout<T>.stride, as: T.self)) }
    }

    private static func reconstructOpGraphGroupedMatrix(
        name: String, spec: OpGraphMatrixSpec, tensors: [String: MLXArray], dtype: DType
    ) throws(BasaltError) -> MLXArray {
        guard spec.shape.count == 2, let signsName = spec.signs, let signs = tensors[signsName], let groups = spec.groups, !groups.isEmpty else {
            throw .modelConfigurationInvalid(path: name, reason: "malformed opgraph grouped matrix")
        }
        let (rows, columns) = (spec.shape[0], spec.shape[1])
        var assembled = [Float](repeating: 0, count: rows * columns)
        for group in groups {
            guard let rowIdsArr = tensors[group.key + ".rows"], let codesArr = tensors[group.key + ".codes"],
                  let scalesArr = tensors[group.key + ".scales"], let tableArr = tensors[group.key + ".table"] else {
                throw .weightsCorrupted(path: group.key, reason: "missing opgraph group tensors")
            }
            eval(rowIdsArr, codesArr, scalesArr, tableArr)
            let (rowIds, words) = (rowIdsArr.asType(.uint32).asArray(UInt32.self), codesArr.asType(.uint32).asArray(UInt32.self))
            let (scales, table) = (scalesArr.asType(.float32).asArray(Float.self), tableArr.asType(.float32).asArray(Float.self))
            let decodedIdx = group.kind == "trellis"
                ? try LAMQBitStreamCodec.unpackTrellisStates(words, rows: group.rows, columns: group.columns, bits: group.bits, stateBits: group.stateBits ?? 12)
                : try LAMQBitStreamCodec.unpack(words, rows: group.rows, columns: group.columns, bits: group.bits)
            guard group.rows > 0, group.columns == columns, rowIds.count == group.rows, scales.count == group.rows,
                  decodedIdx.allSatisfy({ Int($0) < table.count }) else {
                throw .weightsCorrupted(path: group.key, reason: "opgraph group tensor bounds mismatch")
            }
            for r in 0 ..< group.rows {
                let targetRow = Int(rowIds[r])
                guard targetRow >= 0, targetRow < rows else { throw .weightsCorrupted(path: group.key, reason: "row index \(targetRow) out of bounds") }
                for c in 0 ..< group.columns { assembled[targetRow * columns + c] = table[Int(decodedIdx[r * group.columns + c])] * scales[r] }
            }
        }
        let rotated = try LAMQRHT.applyBackward(MLXArray(assembled, [rows, columns]), signs: signs)
        return dtype == .float32 ? rotated : rotated.asType(dtype)
    }
}
