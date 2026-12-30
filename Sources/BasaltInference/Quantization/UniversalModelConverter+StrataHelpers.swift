import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    static func writeStrataConfigMetadata(from workingSource: URL, to outputURL: URL, bpw: Double) throws {
        let cfgURL = workingSource.appending(component: "config.json")
        let source = FileManager.default.fileExists(atPath: cfgURL.path) ? try Data(contentsOf: cfgURL) : Data("{}".utf8)
        try StrataSKConfigSanitizer.sanitizeConfigData(source, bpw: bpw)
            .write(to: outputURL.appending(component: "config.json"))
    }

    private static func strataBytes(_ arr: MLXArray, code: SKCode) -> [UInt8] {
        let rotated = StrataSKMetalKernels.fwht128(arr.asType(.float32), useMetal: false)
        return SKSuperblockCodec.encodeMatrix(rotated.asArray(Float.self), rows: arr.dim(0), cols: arr.dim(1), code: code)
    }

    static func encodeOrPassThroughStrataTensor(_ arr: MLXArray, key: String, code: SKCode) -> MLXArray {
        guard StrataSKTensorFilter.shouldQuantize(key: key, tensor: arr) else { return arr }
        let bytes = strataBytes(arr, code: code)
        let dequant = SKSuperblockCodec.dequantizeMatrix(bytes, rows: arr.dim(0), cols: arr.dim(1), code: code)
        let unrotated = StrataSKMetalKernels.unrotateDense(MLXArray(dequant, arr.shape), useMetal: false)
        return unrotated.asType(arr.dtype == .float16 ? .float16 : .bfloat16)
    }

    static func packTrunkTensor(
        _ arr: MLXArray,
        key: String,
        target: QuantizationTarget,
        code: SKCode
    ) throws -> (Data, String, Bool) {
        if case .strataSK = target {
            try StrataSKWeightValidator.validateTensor(key: key, tensor: arr)
            if StrataSKTensorFilter.shouldQuantize(key: key, tensor: arr) {
                return (Data(strataBytes(arr, code: code)), StrataSKContainerFile.formatName(for: code), true)
            }
            switch arr.dtype {
            case .bfloat16: return (arr.asData(access: .copy).data, "BF16", false)
            case .float32: return (arr.asData(access: .copy).data, "F32", false)
            case .int64:
                let values = try arr.asArray(Int64.self).map { value in
                    guard let narrowed = Int32(exactly: value) else {
                        throw BasaltError.weightsCorrupted(path: key, reason: "Strata integer buffer exceeds I32 range")
                    }
                    return UInt32(bitPattern: narrowed)
                }
                return (serializeUInt32(values), "I32", false)
            default: break
            }
        }
        if !arr.dtype.isFloatingPoint {
            eval(arr)
            if arr.dtype == .uint32 {
                return (serializeUInt32(arr.asArray(UInt32.self)), "U32", false)
            }
            if arr.dtype == .int32 {
                return (serializeUInt32(arr.asType(.uint32).asArray(UInt32.self)), "I32", false)
            }
            if arr.dtype == .uint16 {
                let vals = arr.asArray(UInt16.self)
                var out = Data(capacity: vals.count * 2)
                for v in vals {
                    out.append(UInt8(v & 0xFF))
                    out.append(UInt8(v >> 8))
                }
                return (out, "U16", false)
            }
            return (Data(arr.asType(.uint8).asArray(UInt8.self)), "U8", false)
        }
        return (arr.asType(.float16).asData(access: .copy).data, "F16", false)
    }

    static func serializeUInt32(_ values: [UInt32]) -> Data {
        var out = Data(capacity: values.count * 4)
        for v in values {
            out.append(UInt8(v & 0xFF))
            out.append(UInt8((v >> 8) & 0xFF))
            out.append(UInt8((v >> 16) & 0xFF))
            out.append(UInt8((v >> 24) & 0xFF))
        }
        return out
    }

    static func collectStrataSidecars(stagedDir: URL, sourceURL: URL) -> [String: String] {
        var out: [String: String] = [:]
        for root in [stagedDir, sourceURL] {
            guard let names = try? FileManager.default.contentsOfDirectory(atPath: root.path) else { continue }
            for name in names where isStrataSidecar(name) {
                guard out[name] == nil else { continue }
                guard let file = UniversalSourceReader.sidecarFile(named: name, in: root) else { continue }
                if let text = try? String(contentsOf: file, encoding: .utf8) {
                    out[name] = text
                }
            }
        }
        return out
    }

    private static func isStrataSidecar(_ name: String) -> Bool {
        name.hasSuffix(".json") || name.hasSuffix(".txt") || name == "tokenizer.model" || name == "chat_template.jinja"
    }

    static func validateStrataOutputDirectory(source: URL, output: URL) throws(BasaltError) {
        try validateEmptyOrNewOutputDirectory(output, sourceURL: source)
    }

    static func prepareStrataDestination(from stagedDir: URL, to outputURL: URL) throws -> URL {
        try validatePackagedOutputDestination(outputURL, container: .strata)
        if outputURL.pathExtension.lowercased() == "strata" {
            return outputURL
        }
        try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
        return outputURL.appending(component: "model.strata")
    }
}
