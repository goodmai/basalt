import Foundation

public final class GGUFStreamingFileWriter {
    private struct TensorEntry {
        let name: String
        let type: GGMLType
        let dims: [Int]
        let relativeOffset: Int
    }

    public let alignment: Int
    private var metadataEntries: [(key: String, value: GGUFValue)] = []
    private var metadataKeys: Set<String> = []
    private var tensorEntries: [TensorEntry] = []
    private var tensorNames: Set<String> = []
    private var relativeOffset = 0
    private let tempURL: URL
    private let handle: FileHandle
    private var closed = false

    public init(alignment: Int = GGUFWriterCore.defaultAlignment, scratchDirectory: URL? = nil) throws(BasaltError) {
        guard alignment > 0, alignment <= GGUFWriterCore.maxAlignment, (alignment & (alignment - 1)) == 0 else {
            throw .invalidRequestStructure(details: "GGUF alignment must be a power of 2 in 1...\(GGUFWriterCore.maxAlignment), got \(alignment)")
        }
        self.alignment = alignment
        let dir = scratchDirectory ?? FileManager.default.temporaryDirectory
        self.tempURL = dir.appending(component: ".basalt-gguf-stream-\(UUID().uuidString).bin")
        guard FileManager.default.createFile(atPath: tempURL.path, contents: nil) else {
            throw .inferenceError("cannot create GGUF streaming payload file at \(tempURL.path)")
        }
        do {
            self.handle = try FileHandle(forWritingTo: tempURL)
        } catch {
            try? FileManager.default.removeItem(at: tempURL)
            throw .inferenceError("cannot open GGUF streaming payload file: \(error.localizedDescription)")
        }
    }

    deinit {
        if !closed { try? handle.close() }
        try? FileManager.default.removeItem(at: tempURL)
    }

    public var emittedTypes: [GGMLType] { tensorEntries.map(\.type) }

    public func setMetadata(_ key: String, _ value: GGUFValue) throws(BasaltError) {
        guard !key.isEmpty else {
            throw .invalidRequestStructure(details: "GGUF metadata key cannot be empty")
        }
        if key == "general.alignment" {
            guard case .uint(let raw) = value, raw == UInt64(alignment) else {
                throw .invalidRequestStructure(details: "GGUF general.alignment must match writer alignment \(alignment)")
            }
        }
        if case .array(let items) = value, items.isEmpty {
            throw .invalidRequestStructure(details: "GGUF metadata array '\(key)' cannot be empty")
        }
        if metadataKeys.contains(key) {
            if let idx = metadataEntries.firstIndex(where: { $0.key == key }) { metadataEntries[idx] = (key, value) }
        } else {
            metadataKeys.insert(key)
            metadataEntries.append((key, value))
        }
    }

    public func appendTensor(_ tensor: GGUFWriterTensor) throws(BasaltError) {
        guard !tensor.name.isEmpty else {
            throw .invalidRequestStructure(details: "GGUF tensor name cannot be empty")
        }
        guard tensorNames.insert(tensor.name).inserted else {
            throw .invalidRequestStructure(details: "Duplicate GGUF tensor name '\(tensor.name)'")
        }
        let expectedBytes = try GGUFWriterCore.validateTensorPayload(dims: tensor.dims, type: tensor.type, payloadCount: tensor.payload.count, name: tensor.name)
        let pad = GGUFWriterCore.paddingCount(for: expectedBytes, alignment: alignment)
        let (end, endOv) = relativeOffset.addingReportingOverflow(expectedBytes)
        let (nextOffset, padOv) = end.addingReportingOverflow(pad)
        guard !endOv, !padOv else {
            throw .invalidRequestStructure(details: "GGUF tensor data offset overflows")
        }
        do {
            try handle.write(contentsOf: tensor.payload)
            if pad > 0 { try handle.write(contentsOf: Data(repeating: 0, count: pad)) }
        } catch {
            throw .inferenceError("GGUF payload write failed: \(error.localizedDescription)")
        }
        tensorEntries.append(TensorEntry(name: tensor.name, type: tensor.type, dims: tensor.dims, relativeOffset: relativeOffset))
        relativeOffset = nextOffset
    }

    public func finalize(to destinationURL: URL) throws(BasaltError) -> Int64 {
        if !closed {
            do { try handle.close() } catch { throw .inferenceError("GGUF payload close failed: \(error.localizedDescription)") }
            closed = true
        }
        let header = try buildHeader()
        let stagingURL = destinationURL.deletingLastPathComponent().appending(component: ".basalt-gguf-final-\(UUID().uuidString).tmp")
        defer { try? FileManager.default.removeItem(at: stagingURL); try? FileManager.default.removeItem(at: tempURL) }
        guard FileManager.default.createFile(atPath: stagingURL.path, contents: nil) else {
            throw .inferenceError("cannot create GGUF staging file at \(stagingURL.path)")
        }
        var totalBytes = Int64(header.count)
        do {
            let out = try FileHandle(forWritingTo: stagingURL)
            try out.write(contentsOf: header)
            let input = try FileHandle(forReadingFrom: tempURL)
            defer { try? input.close(); try? out.close() }
            while let chunk = try input.read(upToCount: 4 << 20), !chunk.isEmpty {
                try out.write(contentsOf: chunk)
                totalBytes += Int64(chunk.count)
            }
            if FileManager.default.fileExists(atPath: destinationURL.path) {
                try FileManager.default.removeItem(at: destinationURL)
            }
            try FileManager.default.moveItem(at: stagingURL, to: destinationURL)
        } catch {
            throw .inferenceError("GGUF finalize failed: \(error.localizedDescription)")
        }
        return totalBytes
    }

    private func buildHeader() throws(BasaltError) -> Data {
        var entries = metadataEntries
        if !metadataKeys.contains("general.alignment") {
            entries.insert(("general.alignment", .uint(UInt64(alignment))), at: 0)
        }
        var out = Data()
        GGUFWriterCore.appendInt(GGUFFile.magic, into: &out)
        GGUFWriterCore.appendInt(GGUFWriterCore.version, into: &out)
        GGUFWriterCore.appendInt(UInt64(tensorEntries.count), into: &out)
        GGUFWriterCore.appendInt(UInt64(entries.count), into: &out)
        for entry in entries {
            GGUFWriterCore.appendString(entry.key, into: &out)
            try GGUFWriterCore.appendValue(entry.value, key: entry.key, depth: 0, into: &out)
        }
        for tensor in tensorEntries {
            GGUFWriterCore.appendString(tensor.name, into: &out)
            GGUFWriterCore.appendInt(UInt32(tensor.dims.count), into: &out)
            for dim in tensor.dims { GGUFWriterCore.appendInt(UInt64(dim), into: &out) }
            GGUFWriterCore.appendInt(tensor.type.rawValue, into: &out)
            GGUFWriterCore.appendInt(UInt64(tensor.relativeOffset), into: &out)
        }
        let headerPad = GGUFWriterCore.paddingCount(for: out.count, alignment: alignment)
        if headerPad > 0 { out.append(contentsOf: [UInt8](repeating: 0, count: headerPad)) }
        return out
    }
}
