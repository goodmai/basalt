import Darwin
import Foundation

package enum GGUFHeaderValidator {
    private static let maxHeaderBytes = 16_777_216

    package static func readValidatedHeader(
        resolvedPath: String,
        displayPath: String
    ) throws(BasaltError) -> (header: GGUFHeaderInfo, fileSize: Int64) {
        let fd = try PosixIO.openRegularReadOnly(path: resolvedPath, allowSymlinks: false)
        let fileSize = Int64(try fd.stat().st_size)
        guard fileSize >= 24 else {
            throw .weightsCorrupted(path: displayPath, reason: "GGUF file is empty or truncated (\(fileSize) bytes)")
        }
        let maxHeader = Int(min(fileSize, Int64(maxHeaderBytes)))
        var limit = min(maxHeader, 65_536)
        while true {
            guard let prefix = preadPrefix(fd: fd.rawValue, count: limit) else {
                throw .weightsCorrupted(path: displayPath, reason: "cannot read GGUF header")
            }
            do throws(BasaltError) {
                let header = try GGUFHeaderInfo.parse(from: prefix, fileSize: fileSize, path: displayPath)
                try validateTensors(header, fileSize: fileSize, path: displayPath)
                return (header, fileSize)
            } catch {
                if case .modelConfigurationInvalid(_, let reason) = error,
                   reason.contains("truncated"), limit < maxHeader {
                    limit = min(maxHeader, limit * 4)
                    continue
                }
                throw error
            }
        }
    }

    private static func preadPrefix(fd: Int32, count: Int) -> Data? {
        var buf = [UInt8](repeating: 0, count: count)
        var offset = 0
        while offset < count {
            let chunk = buf.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pread(fd, base.advanced(by: offset), count - offset, off_t(offset))
            }
            if chunk < 0, errno == EINTR { continue }
            if chunk < 0 { return nil }
            if chunk == 0 { break }
            offset += chunk
        }
        return offset > 0 ? Data(buf.prefix(offset)) : nil
    }

    private static func validateTensors(_ header: GGUFHeaderInfo, fileSize: Int64, path: String) throws(BasaltError) {
        guard !header.tensors.isEmpty else {
            throw .weightsCorrupted(path: path, reason: "GGUF file contains zero tensors")
        }
        var seen = Set<String>()
        var previousEnd = header.dataStartOffset
        for tensor in header.tensors.sorted(by: { $0.byteOffset < $1.byteOffset }) {
            guard !tensor.name.isEmpty, seen.insert(tensor.name).inserted, tensor.byteOffset >= previousEnd else {
                throw .weightsCorrupted(path: path, reason: "invalid, duplicate or overlapping GGUF tensor \(tensor.name)")
            }
            let spec = try tensorSpec(for: tensor, path: path)
            let elements = try validatedElementCount(tensor, path: path)
            guard let width = tensor.dims.first, width.isMultiple(of: spec.elements) else {
                throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) row width is not divisible by block \(spec.elements)")
            }
            let (packedBytes, ov1) = (elements / Int64(spec.elements)).multipliedReportingOverflow(by: Int64(spec.bytes))
            let (byteCount, ov2) = packedBytes.addingReportingOverflow(Int64(spec.trailing))
            let (endOffset, ov3) = tensor.byteOffset.addingReportingOverflow(byteCount)
            guard !ov1, !ov2, !ov3, endOffset <= fileSize else {
                throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) payload exceeds GGUF file size \(fileSize)")
            }
            previousEnd = endOffset
        }
    }

    private static func validatedElementCount(_ tensor: GGUFRawTensorInfo, path: String) throws(BasaltError) -> Int64 {
        guard !tensor.dims.isEmpty else {
            throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) has empty dimensions")
        }
        let fields = tensor.name.split(separator: ".", maxSplits: 2)
        if fields.count == 3, fields[0] == "blk" {
            guard let index = Int(fields[1]), (0 ..< Int.max).contains(index) else {
                throw .weightsCorrupted(path: path, reason: "invalid GGUF block index in \(tensor.name)")
            }
        }
        var elements: Int64 = 1
        for dim in tensor.dims {
            guard dim > 0 else {
                throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) has non-positive dimension \(dim)")
            }
            let (prod, overflow) = elements.multipliedReportingOverflow(by: Int64(dim))
            guard !overflow else {
                throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) element count overflows")
            }
            elements = prod
        }
        return elements
    }

    private static func tensorSpec(
        for tensor: GGUFRawTensorInfo,
        path: String
    ) throws(BasaltError) -> (elements: Int, bytes: Int, trailing: Int) {
        if let type = tensor.ggmlType { return (type.block.elements, type.block.bytes, 0) }
        if let type = tensor.gyroTrellisType { return (type.block.elements, type.block.bytes, 0) }
        if let type = tensor.ikLlamaType { return (type.block.elements, type.block.bytes, type.trailingBytes) }
        throw .modelConfigurationInvalid(path: path, reason: "tensor \(tensor.name) has unsupported GGML type \(tensor.rawType)")
    }

    package static func weightedBPW(for headers: [GGUFHeaderInfo]) -> Double {
        var totalElements = 0.0
        var totalBits = 0.0
        for header in headers {
            for tensor in header.tensors {
                let count = Double(tensor.dims.reduce(1, *))
                let bpw = tensor.ggmlType?.bitsPerWeight
                    ?? tensor.gyroTrellisType?.bitsPerWeight
                    ?? tensor.ikLlamaType?.bitsPerWeight
                    ?? 4.5
                totalElements += count
                totalBits += count * bpw
            }
        }
        return totalElements > 0 ? totalBits / totalElements : 4.5
    }
}
