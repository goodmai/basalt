import BasaltSolver
import Darwin
import Foundation
import MLX

enum DraughtsNNUECodec {
    static func encodeSafetensors(_ nnue: DraughtsNNUE, architecture: String) throws(DraughtsNNUETrainerError) -> Data {
        guard nnue.draughts100.quantization == nnue.checkers.quantization else {
            throw .invalidConfig("draughts100 and checkers quantization parameters must match")
        }
        let (d, c) = (nnue.draughts100, nnue.checkers)
        let metadata: [String: String] = [
            "architecture": architecture, "activation": "screlu", "schema_version": "2",
            "qa": "\(d.qa)", "qb": "\(d.qb)", "scale": "\(d.scale)",
            "draughts100_features": "\(d.spec.featureCount)", "draughts100_hidden_dim": "\(d.spec.hiddenDims)",
            "draughts100_phase_buckets": "\(d.spec.phaseBucketCount)", "draughts100_pieces_per_bucket": "\(d.spec.piecesPerBucketDivisor)",
            "checkers_features": "\(c.spec.featureCount)", "checkers_hidden_dim": "\(c.spec.hiddenDims)",
            "checkers_phase_buckets": "\(c.spec.phaseBucketCount)", "checkers_pieces_per_bucket": "\(c.spec.piecesPerBucketDivisor)",
        ]
        let tensors: [(String, String, [Int], Data)] = [
            ("checkers.ft.bias", "I16", [c.spec.hiddenDims], packInt16Vecs(c.featureBias)),
            ("checkers.ft.weight", "I16", [c.spec.featureCount, c.spec.hiddenDims], packInt16Vecs(c.featureWeights)),
            ("checkers.out.bias", "I32", [c.spec.phaseBucketCount], packInt32(c.outputBias)),
            ("checkers.out.weight", "I16", [c.spec.phaseBucketCount, c.spec.hiddenDims * 2], packInt16Vecs(c.outputWeights)),
            ("draughts100.ft.bias", "I16", [d.spec.hiddenDims], packInt16Vecs(d.featureBias)),
            ("draughts100.ft.weight", "I16", [d.spec.featureCount, d.spec.hiddenDims], packInt16Vecs(d.featureWeights)),
            ("draughts100.out.bias", "I32", [d.spec.phaseBucketCount], packInt32(d.outputBias)),
            ("draughts100.out.weight", "I16", [d.spec.phaseBucketCount, d.spec.hiddenDims * 2], packInt16Vecs(d.outputWeights)),
        ]
        var header: [String: Any] = ["__metadata__": metadata]
        var body = Data()
        for (name, dtype, shape, payload) in tensors {
            let start = body.count
            body.append(payload)
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [start, body.count]]
        }
        let jsonData: Data
        do { jsonData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys]) }
        catch { throw .ioFailure("Failed to serialize safetensors header: \(error.localizedDescription)") }
        var out = Data(capacity: 8 + jsonData.count + body.count)
        var lenLE = UInt64(jsonData.count).littleEndian
        withUnsafeBytes(of: &lenLE) { out.append(contentsOf: $0) }
        out.append(jsonData)
        out.append(body)
        return out
    }

    static func exportSafetensors(
        _ nnue: DraughtsNNUE,
        to url: URL,
        architecture: String
    ) throws(DraughtsNNUETrainerError) -> DraughtsNNUEVerificationReport {
        try validateExportURL(url)
        let bytes = try encodeSafetensors(nnue, architecture: architecture)
        let expectedSHA = DraughtsNNUE.sha256Hex(of: bytes)
        let tempURL = url.deletingLastPathComponent().appending(path: ".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = Darwin.open(tempURL.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw .ioFailure("Failed to create temp file for \(url.lastPathComponent)")
        }
        var closed = false
        defer {
            if !closed { _ = Darwin.close(fd) }
        }
        do {
            try writeAll(bytes, fd: fd, filename: url.lastPathComponent)
            guard Darwin.fsync(fd) == 0 else {
                throw DraughtsNNUETrainerError.ioFailure("fsync failed for \(url.lastPathComponent)")
            }
            closed = true
            _ = Darwin.close(fd)
            guard Darwin.rename(tempURL.path, url.path) == 0 else {
                throw DraughtsNNUETrainerError.ioFailure("rename failed for \(url.lastPathComponent)")
            }
        } catch let failure as DraughtsNNUETrainerError {
            _ = Darwin.unlink(tempURL.path)
            throw failure
        } catch {
            _ = Darwin.unlink(tempURL.path)
            throw .ioFailure("Failed to write safetensors to \(url.lastPathComponent)")
        }
        let verified: (nnue: DraughtsNNUE, report: DraughtsNNUEVerificationReport)
        do {
            verified = try DraughtsNNUE.verifySafetensorsFile(at: url, expectedSHA256: expectedSHA)
        } catch {
            throw .ioFailure("Post-export verification failed for \(url.lastPathComponent): \(error)")
        }
        guard verified.nnue == nnue else {
            throw .ioFailure("Post-export round-trip mismatch for \(url.lastPathComponent)")
        }
        return verified.report
    }

    static func validateExportURL(_ url: URL) throws(DraughtsNNUETrainerError) {
        guard url.isFileURL else { throw .invalidExportPath("Export URL must be a file URL") }
        let path = url.path
        guard !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !path.contains("\0") else {
            throw .invalidExportPath("Export path cannot be empty or contain NUL")
        }
        guard !path.split(separator: "/").contains("..") else {
            throw .invalidExportPath("Export path cannot contain '..' traversal")
        }
        var targetStat = stat()
        if Darwin.lstat(path, &targetStat) == 0 {
            let mode = targetStat.st_mode & S_IFMT
            if mode == S_IFLNK { throw .invalidExportPath("Export path cannot be a symlink") }
            if mode == S_IFDIR { throw .invalidExportPath("Export path points to a directory") }
        }
        var parentIsDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.deletingLastPathComponent().path, isDirectory: &parentIsDir), parentIsDir.boolValue else {
            throw .invalidExportPath("Export parent directory does not exist")
        }
    }

    static func quantizeInt16Vecs(_ array: MLXArray, scale: Double, expectedCount: Int, name: String) throws(DraughtsNNUETrainerError) -> [SIMD8<Int16>] {
        eval(array)
        let values = array.asType(.float32).asArray(Float.self)
        guard values.count == expectedCount, expectedCount % 8 == 0 else {
            throw .featureMismatch(expected: expectedCount, actual: values.count)
        }
        var out = [SIMD8<Int16>](repeating: .zero, count: expectedCount / 8)
        for v in 0 ..< out.count {
            let base = v * 8
            var simd = SIMD8<Int16>.zero
            for lane in 0 ..< 8 {
                let raw = values[base + lane]
                guard raw.isFinite else { throw .nonFiniteValue("\(name)[\(base + lane)]") }
                let scaled = (Double(raw) * scale).rounded(.toNearestOrEven)
                guard scaled >= Double(-Int16.max), scaled <= Double(Int16.max) else {
                    throw .quantizationOverflow("\(name)[\(base + lane)]=\(scaled)")
                }
                simd[lane] = Int16(scaled)
            }
            out[v] = simd
        }
        return out
    }

    static func quantizeInt32(_ array: MLXArray, scale: Double, expectedCount: Int, name: String) throws(DraughtsNNUETrainerError) -> [Int32] {
        eval(array)
        let values = array.asType(.float32).asArray(Float.self)
        guard values.count == expectedCount else { throw .featureMismatch(expected: expectedCount, actual: values.count) }
        var out = [Int32](repeating: 0, count: expectedCount)
        for idx in 0 ..< expectedCount {
            let raw = values[idx]
            guard raw.isFinite else { throw .nonFiniteValue("\(name)[\(idx)]") }
            let scaled = (Double(raw) * scale).rounded(.toNearestOrEven)
            guard scaled >= Double(Int32.min), scaled <= Double(Int32.max) else {
                throw .quantizationOverflow("\(name)[\(idx)]=\(scaled)")
            }
            out[idx] = Int32(scaled)
        }
        return out
    }

    static func dequantize(_ vecs: [SIMD8<Int16>], scale: Double) -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(vecs.count * 8)
        for vec in vecs { for lane in 0 ..< 8 { out.append(Float(Double(vec[lane]) / scale)) } }
        return out
    }

    private static func writeAll(_ bytes: Data, fd: Int32, filename: String) throws(DraughtsNNUETrainerError) {
        let ok = bytes.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return true }
            var offset = 0
            while offset < raw.count {
                let wrote = Darwin.write(fd, base.advanced(by: offset), raw.count - offset)
                if wrote < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                offset += wrote
            }
            return true
        }
        guard ok else {
            throw .ioFailure("Short write to \(filename)")
        }
    }

    private static func packInt16Vecs(_ vecs: [SIMD8<Int16>]) -> Data {
        var data = Data(capacity: vecs.count * 16)
        for vec in vecs { for lane in 0 ..< 8 { var le = vec[lane].littleEndian; withUnsafeBytes(of: &le) { data.append(contentsOf: $0) } } }
        return data
    }

    private static func packInt32(_ values: [Int32]) -> Data {
        var data = Data(capacity: values.count * 4)
        for value in values { var le = value.littleEndian; withUnsafeBytes(of: &le) { data.append(contentsOf: $0) } }
        return data
    }
}
