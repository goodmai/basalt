import BasaltCore
import Darwin
import Foundation
import MLX
import MLXNN

extension Qwen4AuTProjectorLoader {
    static let maxGGUFFileBytes: Int64 = 4 * 1024 * 1024 * 1024
    static let maxAudioTensorElements = 64_000_000

    static func validateAndResolveGGUFURL(_ url: URL) throws(BasaltError) -> URL {
        let path = url.path
        guard !path.isEmpty,
              !path.contains("\0"),
              !path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid GGUF projector path")
        }
        let openPath = try resolveAllowedGGUFPath(url: url, path: path)
        let fd = Darwin.open(openPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "cannot open GGUF projector as regular file")
        }
        defer { Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF projector target must be a regular file")
        }
        guard st.st_size >= 24, st.st_size <= maxGGUFFileBytes else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF projector file size \(st.st_size) is out of bounds")
        }
        return URL(fileURLWithPath: openPath)
    }

    private static func resolveAllowedGGUFPath(url: URL, path: String) throws(BasaltError) -> String {
        var linfo = stat()
        guard Darwin.lstat(path, &linfo) == 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF projector file is not accessible")
        }
        let mode = linfo.st_mode & S_IFMT
        if mode == S_IFLNK {
            let parent = url.deletingLastPathComponent()
            guard let resolved = HubPathContainment.containedPath(url, under: parent) else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF projector symlink escapes allowed checkpoint root")
            }
            return resolved
        }
        guard mode == S_IFREG else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF projector path must be a regular file")
        }
        return path
    }
}

extension Qwen4AuTProjectorLoader {
    static func expectedGGUFAudioShapes(
        config: Qwen3ASRAudioConfig,
        hasPostNorm: Bool,
        path: String = "<gguf>"
    ) throws(BasaltError) -> [String: [Int]] {
        let valid = try config.validated(path: path)
        let ch = valid.downsampleHiddenSize
        let d = valid.dModel
        let ffn = valid.encoderFfnDim
        let out = valid.outputDim
        var shapes: [String: [Int]] = [
            "conv2d1.weight": [ch, 3, 3, 1], "conv2d1.bias": [ch],
            "conv2d2.weight": [ch, 3, 3, ch], "conv2d2.bias": [ch],
            "conv2d3.weight": [ch, 3, 3, ch], "conv2d3.bias": [ch],
            "conv_out.weight": [d, valid.convOutInputDim],
            "projector.linear_1.weight": [d, d], "projector.linear_1.bias": [d],
            "projector.linear_2.weight": [out, d], "projector.linear_2.bias": [out],
        ]
        if hasPostNorm {
            shapes["ln_post.weight"] = [d]
            shapes["ln_post.bias"] = [d]
        }
        for idx in 0 ..< valid.encoderLayers {
            let p = "layers.\(idx)."
            shapes["\(p)self_attn.q_proj.weight"] = [d, d]; shapes["\(p)self_attn.q_proj.bias"] = [d]
            shapes["\(p)self_attn.k_proj.weight"] = [d, d]; shapes["\(p)self_attn.k_proj.bias"] = [d]
            shapes["\(p)self_attn.v_proj.weight"] = [d, d]; shapes["\(p)self_attn.v_proj.bias"] = [d]
            shapes["\(p)self_attn.out_proj.weight"] = [d, d]; shapes["\(p)self_attn.out_proj.bias"] = [d]
            shapes["\(p)self_attn_layer_norm.weight"] = [d]; shapes["\(p)self_attn_layer_norm.bias"] = [d]
            shapes["\(p)fc1.weight"] = [ffn, d]; shapes["\(p)fc1.bias"] = [ffn]
            shapes["\(p)fc2.weight"] = [d, ffn]; shapes["\(p)fc2.bias"] = [d]
            shapes["\(p)final_layer_norm.weight"] = [d]; shapes["\(p)final_layer_norm.bias"] = [d]
        }
        return shapes
    }

    static func validateGGUFLayerCoverage(
        localKeys: [String],
        expectedLayers: Int,
        path: String
    ) throws(BasaltError) {
        var found: Set<Int> = []
        for key in localKeys where key.hasPrefix("layers.") {
            let rest = key.dropFirst("layers.".count)
            if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) {
                found.insert(idx)
            }
        }
        let expected = Set(0 ..< expectedLayers)
        guard found == expected else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "GGUF audio layers \(found.sorted()) do not match expected 0..<\(expectedLayers)"
            )
        }
    }

    static func validatePreDecodeGGUFTensor(
        localKey: String,
        tensor: GGUFTensor,
        expectedShapes: [String: [Int]],
        channels: Int,
        path: String
    ) throws(BasaltError) -> [Int] {
        guard let expected = expectedShapes[localKey] else {
            throw .weightsCorrupted(path: path, reason: "unexpected GGUF audio tensor '\(localKey)'")
        }
        let count = try checkedGGUFTensorElementCount(tensor, path: path)
        let shape = tensor.dims.count == 1 ? [count] : Array(tensor.dims.reversed())
        if Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(localKey) {
            let inputs = localKey == firstConvWeight ? 1 : channels
            let want = [channels, inputs, 3, 3]
            guard shape == want else {
                throw .weightsCorrupted(path: path, reason: "GGUF \(localKey) OIHW shape \(shape) != expected \(want)")
            }
        } else if Qwen4AuTGGUFKeyMapper.isConv2dBiasKey(localKey) {
            let validBias = count == channels
                && (channels == 1 ? shape.allSatisfy({ $0 == 1 }) : shape.filter({ $0 != 1 }) == [channels])
            guard validBias else {
                throw .weightsCorrupted(path: path, reason: "GGUF \(localKey) bias shape \(shape) != [\(channels)]")
            }
        } else {
            guard shape == expected else {
                throw .weightsCorrupted(path: path, reason: "GGUF \(localKey) shape \(shape) != expected \(expected)")
            }
        }
        return shape
    }

    private static func checkedGGUFTensorElementCount(
        _ tensor: GGUFTensor,
        path: String
    ) throws(BasaltError) -> Int {
        guard !tensor.dims.isEmpty else {
            throw .weightsCorrupted(path: path, reason: "GGUF tensor '\(tensor.name)' has empty shape")
        }
        var count = 1
        for dim in tensor.dims {
            guard dim > 0 else {
                throw .weightsCorrupted(path: path, reason: "GGUF tensor '\(tensor.name)' has non-positive dim \(dim)")
            }
            let (prod, overflow) = count.multipliedReportingOverflow(by: dim)
            guard !overflow, prod <= maxAudioTensorElements else {
                throw .weightsCorrupted(path: path, reason: "GGUF tensor '\(tensor.name)' exceeds element cap")
            }
            count = prod
        }
        return count
    }
}
