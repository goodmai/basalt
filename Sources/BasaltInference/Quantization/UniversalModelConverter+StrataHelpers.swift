import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    static func writeStrataConfigMetadata(from workingSource: URL, to outputURL: URL, bpw: Double) throws {
        let cfgURL = workingSource.appending(component: "config.json")
        var json: [String: Any] = [:]
        if FileManager.default.fileExists(atPath: cfgURL.path),
           let data = try? Data(contentsOf: cfgURL),
           let parsed = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
            json = parsed
        }
        let code = StrataSKContainerFile.selectSKCode(forBPW: bpw)
        json["quantization_config"] = [
            "quant_method": "strata-sk",
            "bpw": bpw,
            "sk_code": StrataSKContainerFile.formatName(for: code),
            "fwht_block": 128,
        ]
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: outputURL.appending(component: "config.json"))
    }

    static func encodeOrPassThroughStrataTensor(_ arr: MLXArray, code: SKCode) -> MLXArray {
        guard arr.ndim == 2, arr.dim(1).isMultiple(of: 256), arr.dtype.isFloatingPoint else {
            return arr
        }
        let rotated = StrataSKMetalKernels.fwht128(arr.asType(.float32), useMetal: false)
        eval(rotated)
        let bytes = SKSuperblockCodec.encodeMatrix(rotated.asArray(Float.self), rows: arr.dim(0), cols: arr.dim(1), code: code)
        let dequant = SKSuperblockCodec.dequantizeMatrix(bytes, rows: arr.dim(0), cols: arr.dim(1), code: code)
        let unrotated = StrataSKMetalKernels.unrotateDense(MLXArray(dequant, arr.shape), useMetal: false)
        return unrotated.asType(arr.dtype == .float16 ? .float16 : .bfloat16)
    }

    static func packTrunkTensor(
        _ arr: MLXArray,
        target: QuantizationTarget,
        code: SKCode
    ) -> (Data, String, Bool) {
        let shouldQuantizeSK: Bool = switch target {
        case .strataSK: true
        default: false
        }
        if shouldQuantizeSK, arr.ndim == 2, arr.dim(1).isMultiple(of: 256), arr.dtype.isFloatingPoint {
            let rotated = StrataSKMetalKernels.fwht128(arr.asType(.float32), useMetal: false)
            eval(rotated)
            let bytes = SKSuperblockCodec.encodeMatrix(
                rotated.asArray(Float.self), rows: arr.dim(0), cols: arr.dim(1), code: code)
            return (Data(bytes), StrataSKContainerFile.formatName(for: code), true)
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
        let f16 = arr.asType(.float16)
        eval(f16)
        let floats = f16.asType(.float32).asArray(Float.self)
        var out = Data(capacity: floats.count * 2)
        for v in floats {
            let bits = Float16(v).bitPattern
            out.append(UInt8(bits & 0xFF))
            out.append(UInt8(bits >> 8))
        }
        return (out, "F16", false)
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
            for name in names where name.hasSuffix(".json") || name.hasSuffix(".txt") || name == "tokenizer.model" {
                guard out[name] == nil else { continue }
                let file = root.appending(component: name)
                if let text = try? String(contentsOf: file, encoding: .utf8) {
                    out[name] = text
                }
            }
        }
        return out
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
