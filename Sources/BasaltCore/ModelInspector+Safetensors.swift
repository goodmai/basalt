import Darwin
import Foundation

extension ModelInspector {
    package struct Tensor: Equatable, Sendable {
        package let dtype: String
        package let shape: [Int]
        package let begin: Int
        package let end: Int

        package init(dtype: String, shape: [Int], begin: Int = 0, end: Int) {
            self.dtype = dtype
            self.shape = shape
            self.begin = begin
            self.end = end
        }

        package var byteSpan: Int {
            max(0, end - begin)
        }
    }

    package struct SafetensorsHeader: Sendable {
        package let tensors: [String: Tensor]
        package let metadata: [String: String]
    }

    package struct ShardProblem: Error {
        package let message: String

        package static let malformedHeader = ShardProblem(message: "Invalid or corrupted safetensors header")
    }

    package static func readSafetensors(at url: URL, fileSize: Int64) -> Result<SafetensorsHeader, ShardProblem> {
        guard fileSize >= 8, let opened = try? TopologyFileGuard.openRegularFileNoFollow(
            at: url, under: nil, allowMissing: false
        ) else { return .failure(.init(message: "Unreadable safetensors file")) }
        defer { _ = Darwin.close(opened.fd) }
        guard opened.fileSize == fileSize, let initial = try? StreamingShardStamp(opened.fd),
              initial.size == fileSize, let header = headerData(fd: opened.fd, fileSize: fileSize) else {
            return .failure(.malformedHeader)
        }
        let parsed = parseSafetensorsHeader(header, fileSize: fileSize)
        guard (try? StreamingShardStamp(opened.fd)) == initial else { return .failure(.malformedHeader) }
        return parsed
    }

    static func headerData(fd: Int32, fileSize: Int64) -> Data? {
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        guard let prefix = try? handle.read(upToCount: 8),
              let length = safetensorsHeaderLength(prefix, fileSize: fileSize),
              let data = try? handle.read(upToCount: length), data.count == length else { return nil }
        return data
    }

    package static func safetensorsHeaderLength(_ prefix: Data, fileSize: Int64) -> Int? {
        guard prefix.count == 8, fileSize >= 8 else { return nil }
        let headerLen = prefix.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
        guard headerLen > 0, headerLen <= UInt64(TensorTopologyScanner.maxHeaderBytes),
              headerLen <= UInt64(fileSize - 8) else { return nil }
        return Int(headerLen)
    }

    private static func nonnegativeIntegers(_ raw: Any?) -> [Int]? {
        guard let values = raw as? [Any] else { return nil }
        var result: [Int] = []
        result.reserveCapacity(values.count)
        for value in values {
            guard let n = SafetensorsHeaderReader.exactNonNegativeInt64(value), let integer = Int(exactly: n) else { return nil }
            result.append(integer)
        }
        return result
    }

    package static func parseSafetensorsHeader(_ headerData: Data, fileSize: Int64) -> Result<SafetensorsHeader, ShardProblem> {
        guard fileSize >= 8, headerData.count <= TensorTopologyScanner.maxHeaderBytes,
              let json = SafetensorsHeaderReader.decodeHeader(headerData) else {
            return .failure(.malformedHeader)
        }

        var tensors: [String: Tensor] = [:]
        var spans: [(name: String, begin: Int, end: Int)] = []
        for (name, value) in json where name != "__metadata__" {
            guard !name.isEmpty, let t = value as? [String: Any], let dtype = t["dtype"] as? String, !dtype.isEmpty,
                  let shape = nonnegativeIntegers(t["shape"]), let offsets = nonnegativeIntegers(t["data_offsets"]),
                  offsets.count == 2, offsets[0] <= offsets[1] else {
                return .failure(.init(message: "Malformed tensor entry '\(name)' in safetensors header"))
            }
            tensors[name] = Tensor(dtype: dtype, shape: shape, begin: offsets[0], end: offsets[1])
            spans.append((name, offsets[0], offsets[1]))
        }
        guard !tensors.isEmpty else {
            return .failure(.init(message: "Safetensors header lists no tensors"))
        }
        var cursor = 0
        for span in spans.sorted(by: { ($0.begin, $0.end) < ($1.begin, $1.end) }) {
            guard span.begin == cursor else {
                return .failure(.init(message: "Tensor data of '\(span.name)' starts at \(span.begin), expected \(cursor) (gap or overlap)"))
            }
            cursor = span.end
        }
        let payloadBytes = fileSize - 8 - Int64(headerData.count)
        guard Int64(cursor) == payloadBytes else {
            return .failure(.init(message: "Truncated or oversized shard (\(fileSize) bytes, header expects payload \(cursor))"))
        }
        return .success(SafetensorsHeader(tensors: tensors, metadata: json["__metadata__"] as? [String: String] ?? [:]))
    }
}
