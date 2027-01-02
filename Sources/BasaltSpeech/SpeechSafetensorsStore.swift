import Foundation
import BasaltCore

public enum SpeechTensorDType: String, Sendable, Codable, Equatable {
    case f32 = "F32"
    case f16 = "F16"
    case bf16 = "BF16"
    case i32 = "I32"

    public var byteWidth: Int {
        switch self {
        case .f32, .i32: 4
        case .f16, .bf16: 2
        }
    }
}

public struct SpeechTensor: Sendable, Equatable {
    public let dtype: SpeechTensorDType
    public let shape: [Int]
    public let values: [Float]
    public let intValues: [Int32]

    public var elementCount: Int {
        shape.isEmpty ? 1 : shape.reduce(1, *)
    }

    public init(shape: [Int], values: [Float], dtype: SpeechTensorDType = .f32) {
        self.dtype = dtype
        self.shape = shape
        self.values = values
        self.intValues = []
    }

    public init(shape: [Int], intValues: [Int32]) {
        self.dtype = .i32
        self.shape = shape
        self.values = intValues.map(Float.init)
        self.intValues = intValues
    }

    public func transposed3D(_ a0: Int, _ a1: Int, _ a2: Int) -> SpeechTensor {
        guard shape.count == 3 else { return self }
        let d0 = shape[0]
        let d1 = shape[1]
        let d2 = shape[2]
        let dims = [d0, d1, d2]
        let newShape = [dims[a0], dims[a1], dims[a2]]
        let outStride1 = newShape[2]
        let outStride0 = newShape[1] * outStride1
        var out = Array(repeating: Float(0), count: values.count)
        for i0 in 0 ..< d0 {
            for i1 in 0 ..< d1 {
                for i2 in 0 ..< d2 {
                    let srcIdx = (i0 * d1 + i1) * d2 + i2
                    let coords = [i0, i1, i2]
                    let dstIdx = coords[a0] * outStride0 + coords[a1] * outStride1 + coords[a2]
                    out[dstIdx] = values[srcIdx]
                }
            }
        }
        return SpeechTensor(shape: newShape, values: out, dtype: dtype)
    }
}

public struct StrictWeightLoadReport: Sendable, Equatable, Codable {
    public let family: String
    public let sourcePath: String
    public let checkpointKeyCount: Int
    public let loadedParameterCount: Int
    public let fusedWeightNormCount: Int
    public let emaCodebookCount: Int

    public init(
        family: String,
        sourcePath: String,
        checkpointKeyCount: Int,
        loadedParameterCount: Int,
        fusedWeightNormCount: Int = 0,
        emaCodebookCount: Int = 0
    ) {
        self.family = family
        self.sourcePath = sourcePath
        self.checkpointKeyCount = checkpointKeyCount
        self.loadedParameterCount = loadedParameterCount
        self.fusedWeightNormCount = fusedWeightNormCount
        self.emaCodebookCount = emaCodebookCount
    }
}

public enum SpeechSafetensorsStore {
    public static let maxShardBytes = 512 * 1024 * 1024
    public static let maxHeaderBytes = 64 * 1024 * 1024
    public static let maxElementsPerTensor = 64 * 1024 * 1024

    fileprivate struct TensorEntry {
        let dtype: SpeechTensorDType
        let shape: [Int]
        let begin: Int
        let end: Int
    }

    private struct ShardedIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    public static func isRegularFile(_ url: URL) -> Bool {
        PosixIO.isRegularFile(path: url.path)
    }

    public static func readFile(
        at url: URL,
        family: String
    ) throws(BasaltError) -> [String: SpeechTensor] {
        let data = try readRegularFileData(at: url, family: family)
        return try decodeSafetensors(data, path: url.path, family: family)
    }

    public static func readDirectory(
        at directory: URL,
        preferredFiles: [String],
        allowMultiShardFallback: Bool,
        family: String
    ) throws(BasaltError) -> (tensors: [String: SpeechTensor], sourcePath: String) {
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        if isRegularFile(indexURL) {
            let tensors = try readShardedIndex(at: indexURL, in: directory, family: family)
            return (tensors, indexURL.path)
        }
        for name in preferredFiles {
            let candidate = directory.appending(component: name)
            if isRegularFile(candidate) {
                let tensors = try readFile(at: candidate, family: family)
                return (tensors, candidate.path)
            }
        }
        if allowMultiShardFallback {
            let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
            let shards = entries
                .filter { $0.pathExtension.lowercased() == "safetensors" && isRegularFile($0) }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            if !shards.isEmpty {
                let tensors = try mergeFiles(shards, family: family, sourcePath: directory.path)
                return (tensors, directory.path)
            }
        }
        throw .weightsCorrupted(
            path: directory.path,
            reason: "\(family): missing safetensors checkpoint (refusing random initialization)"
        )
    }

    public static func writeFile(
        _ tensors: [String: SpeechTensor],
        to url: URL
    ) throws(BasaltError) {
        var headerObject: [String: Any] = [:]
        var payload = Data()
        for key in tensors.keys.sorted() {
            guard let tensor = tensors[key] else { continue }
            let start = payload.count
            appendPayload(tensor, to: &payload)
            let end = payload.count
            headerObject[key] = [
                "dtype": tensor.dtype.rawValue,
                "shape": tensor.shape,
                "data_offsets": [start, end],
            ]
        }
        let headerData: Data
        do {
            headerData = try JSONSerialization.data(withJSONObject: headerObject, options: [.sortedKeys])
        } catch {
            throw .weightsCorrupted(path: url.path, reason: "failed to encode safetensors header: \(error.localizedDescription)")
        }
        var headerLen = UInt64(headerData.count).littleEndian
        var fileBytes = Data(capacity: 8 + headerData.count + payload.count)
        withUnsafeBytes(of: &headerLen) { fileBytes.append(contentsOf: $0) }
        fileBytes.append(headerData)
        fileBytes.append(payload)
        do {
            try fileBytes.write(to: url, options: .atomic)
        } catch {
            throw .weightsCorrupted(path: url.path, reason: "failed to write safetensors: \(error.localizedDescription)")
        }
    }
}

extension SpeechSafetensorsStore {
    public static func fuseWeightNorm(
        g: SpeechTensor,
        v: SpeechTensor,
        key: String,
        family: String,
        path: String
    ) throws(BasaltError) -> SpeechTensor {
        let compatible = g.shape.isEmpty || (
            g.shape.count == v.shape.count
                && zip(g.shape, v.shape).allSatisfy { $0 == 1 || $0 == $1 }
        )
        guard compatible, !g.values.isEmpty, !v.values.isEmpty,
              g.values.count == g.elementCount, v.values.count == v.elementCount,
              g.values.allSatisfy(\.isFinite), v.values.allSatisfy(\.isFinite) else {
            throw .weightsCorrupted(
                path: path,
                reason: "\(family): incompatible or non-finite weight_norm tensors for '\(key)': g=\(g.shape), v=\(v.shape)"
            )
        }
        let outer = max(1, v.shape.first ?? 1)
        let inner = max(1, v.values.count / outer)
        var fused = Array(repeating: Float(0), count: v.values.count)
        for row in 0 ..< outer {
            var sumSq = 0.0
            let base = row * inner
            for col in 0 ..< inner {
                let val = Double(v.values[base + col])
                sumSq += val * val
            }
            let norm = max(sumSq.squareRoot(), 1e-12)
            let gVal = g.values.count == 1 ? Double(g.values[0]) : Double(g.values[row % g.values.count])
            let scale = gVal / norm
            for col in 0 ..< inner {
                fused[base + col] = Float(Double(v.values[base + col]) * scale)
            }
        }
        return SpeechTensor(shape: v.shape, values: fused, dtype: .f32)
    }

    public static func alignConv3D(
        _ tensor: SpeechTensor,
        targetShape: [Int],
        isTransposedConv: Bool
    ) -> SpeechTensor {
        guard tensor.shape.count == 3, tensor.shape != targetShape else { return tensor }
        let s = tensor.shape
        if isTransposedConv, [s[1], s[2], s[0]] == targetShape {
            return tensor.transposed3D(1, 2, 0)
        }
        if !isTransposedConv, [s[0], s[2], s[1]] == targetShape {
            return tensor.transposed3D(0, 2, 1)
        }
        return tensor
    }

    public static func verifyStrict(
        expectedShapes: [String: [Int]],
        mapped: [String: SpeechTensor],
        family: String,
        path: String
    ) throws(BasaltError) {
        let expectedKeys = Set(expectedShapes.keys)
        let mappedKeys = Set(mapped.keys)
        let missing = expectedKeys.subtracting(mappedKeys)
        let extra = mappedKeys.subtracting(expectedKeys)
        guard missing.isEmpty && extra.isEmpty else {
            let missingList = missing.sorted().prefix(5).joined(separator: ", ")
            let extraList = extra.sorted().prefix(5).joined(separator: ", ")
            throw .weightsCorrupted(
                path: path,
                reason: "\(family): strict parameter mismatch: missing=\(missing.count) [\(missingList)], extra=\(extra.count) [\(extraList)]"
            )
        }
        for key in expectedKeys.sorted() {
            guard let want = expectedShapes[key], let got = mapped[key] else { continue }
            guard want == got.shape else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "\(family): shape mismatch for '\(key)': expected \(want), got \(got.shape)"
                )
            }
            guard got.values.allSatisfy(\.isFinite) else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "\(family): non-finite values in tensor '\(key)'"
                )
            }
        }
    }
}

private extension SpeechSafetensorsStore {
    static func readRegularFileData(at url: URL, allowedRoot: URL? = nil, family: String) throws(BasaltError) -> Data {
        let openPath = try resolveContainedRegularPath(at: url, allowedRoot: allowedRoot, family: family)
        let fd = open(openPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .weightsCorrupted(path: url.path, reason: "\(family): missing safetensors file '\(url.lastPathComponent)'")
        }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .weightsCorrupted(path: url.path, reason: "\(family): safetensors path is not a regular file")
        }
        guard st.st_size >= 8, st.st_size <= Int64(maxShardBytes) else {
            throw .weightsCorrupted(path: url.path, reason: "\(family): safetensors file size \(st.st_size) is out of bounds")
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        do {
            guard let data = try handle.read(upToCount: Int(st.st_size)), data.count == Int(st.st_size) else {
                throw BasaltError.weightsCorrupted(path: url.path, reason: "\(family): truncated safetensors read")
            }
            return data
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .weightsCorrupted(path: url.path, reason: "\(family): failed to read safetensors: \(error.localizedDescription)")
        }
    }

    static func readShardedIndex(
        at indexURL: URL,
        in directory: URL,
        family: String
    ) throws(BasaltError) -> [String: SpeechTensor] {
        let data = try readRegularFileData(at: indexURL, allowedRoot: directory, family: family)
        let decoded: ShardedIndex
        do {
            decoded = try JSONDecoder().decode(ShardedIndex.self, from: data)
        } catch {
            throw .weightsCorrupted(path: indexURL.path, reason: "\(family): invalid safetensors index: \(error.localizedDescription)")
        }
        let shardNames = Array(Set(decoded.weightMap.values)).sorted()
        guard !shardNames.isEmpty else {
            throw .weightsCorrupted(path: indexURL.path, reason: "\(family): empty safetensors weight_map")
        }
        for name in shardNames {
            guard !name.isEmpty, !name.contains("/"), !name.contains("\\"), !name.contains("..") else {
                throw .weightsCorrupted(path: indexURL.path, reason: "\(family): invalid shard filename '\(name)'")
            }
        }
        let urls = shardNames.map { directory.appending(component: $0) }
        return try mergeFiles(urls, family: family, sourcePath: indexURL.path)
    }

    static func mergeFiles(
        _ files: [URL],
        family: String,
        sourcePath: String
    ) throws(BasaltError) -> [String: SpeechTensor] {
        var combined: [String: SpeechTensor] = [:]
        for file in files {
            let shard = try readFile(at: file, family: family)
            for (key, value) in shard {
                guard combined[key] == nil else {
                    throw .weightsCorrupted(path: sourcePath, reason: "\(family): duplicate tensor key '\(key)' across shards")
                }
                combined[key] = value
            }
        }
        return combined
    }
}

private extension SpeechSafetensorsStore {
    static func decodeSafetensors(
        _ data: Data,
        path: String,
        family: String
    ) throws(BasaltError) -> [String: SpeechTensor] {
        let raw = data.bytes
        guard raw.byteCount >= 8 else {
            throw .weightsCorrupted(path: path, reason: "\(family): safetensors file shorter than 8 bytes")
        }
        let headerLen = UInt64(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 0, as: UInt64.self))
        guard headerLen > 0, headerLen <= UInt64(maxHeaderBytes), headerLen <= UInt64(raw.byteCount - 8) else {
            throw .weightsCorrupted(path: path, reason: "\(family): invalid safetensors header length \(headerLen)")
        }
        let headerEnd = 8 + Int(headerLen)
        let headerSlice = data[data.startIndex + 8 ..< data.startIndex + headerEnd]
        let entries = try parseHeader(headerSlice, payloadBytes: raw.byteCount - headerEnd, path: path, family: family)
        var tensors: [String: SpeechTensor] = [:]
        tensors.reserveCapacity(entries.count)
        for (name, entry) in entries {
            tensors[name] = try decodePayload(raw, baseOffset: headerEnd, entry: entry, name: name, path: path, family: family)
        }
        return tensors
    }

    static func parseHeader(
        _ headerSlice: Data,
        payloadBytes: Int,
        path: String,
        family: String
    ) throws(BasaltError) -> [String: TensorEntry] {
        let obj: Any
        do {
            obj = try JSONSerialization.jsonObject(with: headerSlice)
        } catch {
            throw .weightsCorrupted(path: path, reason: "\(family): invalid safetensors JSON header")
        }
        guard let json = obj as? [String: Any] else {
            throw .weightsCorrupted(path: path, reason: "\(family): safetensors header is not a JSON object")
        }
        if let rawMeta = json["__metadata__"], !(rawMeta is NSNull), !(rawMeta is [String: Any]) {
            throw .weightsCorrupted(path: path, reason: "\(family): safetensors __metadata__ must be an object")
        }
        var entries: [String: TensorEntry] = [:]
        var spans: [(begin: Int, end: Int, name: String)] = []
        for (name, value) in json where name != "__metadata__" {
            let entry = try parseTensorEntry(name: name, value: value, payloadBytes: payloadBytes, path: path, family: family)
            entries[name] = entry
            spans.append((entry.begin, entry.end, name))
        }
        guard !entries.isEmpty else {
            throw .weightsCorrupted(path: path, reason: "\(family): safetensors header has zero tensors")
        }
        try validateContiguousSpans(spans, payloadBytes: payloadBytes, path: path, family: family)
        return entries
    }

    static func parseTensorEntry(
        name: String,
        value: Any,
        payloadBytes: Int,
        path: String,
        family: String
    ) throws(BasaltError) -> TensorEntry {
        guard let dict = value as? [String: Any],
              let dtypeStr = dict["dtype"] as? String,
              let dtype = SpeechTensorDType(rawValue: dtypeStr),
              let shape = dict["shape"] as? [Int],
              let offsets = dict["data_offsets"] as? [Int],
              offsets.count == 2,
              offsets[0] >= 0, offsets[0] <= offsets[1], offsets[1] <= payloadBytes else {
            throw .weightsCorrupted(path: path, reason: "\(family): malformed tensor entry '\(name)'")
        }
        var elements = 1
        for dim in shape {
            guard dim >= 0 else {
                throw .weightsCorrupted(path: path, reason: "\(family): negative dim in '\(name)'")
            }
            let (prod, overflow) = elements.multipliedReportingOverflow(by: dim)
            guard !overflow, prod <= maxElementsPerTensor else {
                throw .weightsCorrupted(path: path, reason: "\(family): tensor '\(name)' exceeds element cap")
            }
            elements = prod
        }
        let expectedBytes = elements * dtype.byteWidth
        guard offsets[1] - offsets[0] == expectedBytes else {
            throw .weightsCorrupted(path: path, reason: "\(family): byte span mismatch for '\(name)'")
        }
        return TensorEntry(dtype: dtype, shape: shape, begin: offsets[0], end: offsets[1])
    }

    static func validateContiguousSpans(
        _ spans: [(begin: Int, end: Int, name: String)],
        payloadBytes: Int,
        path: String,
        family: String
    ) throws(BasaltError) {
        var cursor = 0
        for span in spans.sorted(by: { ($0.begin, $0.end) < ($1.begin, $1.end) }) {
            guard span.begin == cursor else {
                throw .weightsCorrupted(path: path, reason: "\(family): tensor '\(span.name)' offset \(span.begin) != expected \(cursor)")
            }
            cursor = span.end
        }
        guard cursor == payloadBytes else {
            throw .weightsCorrupted(path: path, reason: "\(family): payload size \(payloadBytes) != expected \(cursor)")
        }
    }
}

private extension SpeechSafetensorsStore {
    static func decodePayload(
        _ raw: RawSpan,
        baseOffset: Int,
        entry: TensorEntry,
        name: String,
        path: String,
        family: String
    ) throws(BasaltError) -> SpeechTensor {
        let count = (entry.end - entry.begin) / entry.dtype.byteWidth
        let start = baseOffset + entry.begin
        guard start >= 0, start + count * entry.dtype.byteWidth <= raw.byteCount else {
            throw .weightsCorrupted(path: path, reason: "\(family): tensor '\(name)' out of bounds")
        }
        switch entry.dtype {
        case .f32:
            var values = Array(repeating: Float(0), count: count)
            for i in 0 ..< count {
                let bits = UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: start + i * 4, as: UInt32.self))
                values[i] = Float(bitPattern: bits)
            }
            return SpeechTensor(shape: entry.shape, values: values, dtype: .f32)
        case .f16:
            var values = Array(repeating: Float(0), count: count)
            for i in 0 ..< count {
                let bits = UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: start + i * 2, as: UInt16.self))
                values[i] = Float(Float16(bitPattern: bits))
            }
            return SpeechTensor(shape: entry.shape, values: values, dtype: .f16)
        case .bf16:
            var values = Array(repeating: Float(0), count: count)
            for i in 0 ..< count {
                let bits = UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: start + i * 2, as: UInt16.self))
                values[i] = Float(bitPattern: UInt32(bits) << 16)
            }
            return SpeechTensor(shape: entry.shape, values: values, dtype: .bf16)
        case .i32:
            var ints = Array(repeating: Int32(0), count: count)
            for i in 0 ..< count {
                ints[i] = Int32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: start + i * 4, as: Int32.self))
            }
            return SpeechTensor(shape: entry.shape, intValues: ints)
        }
    }

    static func appendPayload(_ tensor: SpeechTensor, to payload: inout Data) {
        switch tensor.dtype {
        case .f32:
            for v in tensor.values {
                var bits = v.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { payload.append(contentsOf: $0) }
            }
        case .f16:
            for v in tensor.values {
                var bits = Float16(v).bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { payload.append(contentsOf: $0) }
            }
        case .bf16:
            for v in tensor.values {
                var bits = UInt16(truncatingIfNeeded: v.bitPattern >> 16).littleEndian
                withUnsafeBytes(of: &bits) { payload.append(contentsOf: $0) }
            }
        case .i32:
            let src = tensor.intValues.isEmpty ? tensor.values.map { Int32($0) } : tensor.intValues
            for v in src {
                var bits = v.littleEndian
                withUnsafeBytes(of: &bits) { payload.append(contentsOf: $0) }
            }
        }
    }
}

package enum SpeechDenseMath {
    package static func linear(
        _ input: [Float],
        weight: SpeechTensor,
        bias: SpeechTensor? = nil
    ) -> [Float] {
        guard weight.shape.count == 2 else { return [] }
        let outDim = weight.shape[0]
        let inDim = weight.shape[1]
        var out = Array(repeating: Float(0), count: outDim)
        let n = min(inDim, input.count)
        for row in 0 ..< outDim {
            var sum = (bias != nil && row < (bias?.values.count ?? 0)) ? Double(bias?.values[row] ?? 0) : 0.0
            let base = row * inDim
            for col in 0 ..< n {
                sum += Double(weight.values[base + col]) * Double(input[col])
            }
            out[row] = Float(sum)
        }
        return out
    }

    package static func rmsNorm(_ x: [Float], weight: [Float], eps: Float = 1e-5) -> [Float] {
        guard !x.isEmpty else { return [] }
        var sumSq = 0.0
        for v in x { sumSq += Double(v) * Double(v) }
        let inv = 1.0 / (sumSq / Double(x.count) + Double(eps)).squareRoot()
        return x.enumerated().map { idx, val in
            let w = idx < weight.count ? Double(weight[idx]) : 1.0
            return Float(Double(val) * inv * w)
        }
    }

    package static func silu(_ x: Float) -> Float {
        x / (1.0 + exp(-x))
    }

    package static func embeddingRow(_ table: SpeechTensor, index: Int32) -> [Float] {
        guard table.shape.count == 2, table.shape[0] > 0, table.shape[1] > 0 else { return [] }
        let rows = table.shape[0]
        let cols = table.shape[1]
        let clamped = min(rows - 1, max(0, Int(index)))
        let start = clamped * cols
        return Array(table.values[start ..< (start + cols)])
    }
}
