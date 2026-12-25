import BasaltCore
import Foundation
import MLX

extension UniversalSourceReader {
    static func detectFP6FP8OrExternalQuant(
        quantMethod: String,
        mode: String,
        quant: [String: Any],
        bytes: Int64
    ) throws(BasaltError) -> DetectedSourceCheckpoint? {
        if quantMethod == "mxfp6_e3m2" || mode == "mxfp6_e3m2" {
            return DetectedSourceCheckpoint(format: "mxfp6:e3m2", effectiveBPW: MXFP6Constants.effectiveBitsPerWeight, totalBytes: bytes, requiresCanonicalDecode: true)
        }
        if quantMethod == "mxfp6_e2m3" || mode == "mxfp6_e2m3" {
            return DetectedSourceCheckpoint(format: "mxfp6:e2m3", effectiveBPW: MXFP6Constants.effectiveBitsPerWeight, totalBytes: bytes, requiresCanonicalDecode: true)
        }
        if quantMethod == "fp8_e4m3" || mode == "fp8_e4m3" || quantMethod == "fp8_e5m2" || mode == "fp8_e5m2" {
            let label = (quantMethod == "fp8_e5m2" || mode == "fp8_e5m2") ? "fp8:e5m2" : "fp8:e4m3"
            return DetectedSourceCheckpoint(format: label, effectiveBPW: 8.0, totalBytes: bytes, requiresCanonicalDecode: true)
        }
        if let external = try HFExternalQuantParser.parse(quantizationConfig: quant) {
            return DetectedSourceCheckpoint(
                format: external.detectedFormatLabel,
                effectiveBPW: external.effectiveBPW,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        return try detectWave25ExternalQuant(quant, bytes: bytes)
    }

    static func detectWave25ExternalQuant(
        _ quant: [String: Any],
        bytes: Int64
    ) throws(BasaltError) -> DetectedSourceCheckpoint? {
        if let quark = try AMDQuarkParser.parse(quantizationConfig: quant) {
            return DetectedSourceCheckpoint(
                format: quark.detectedFormatLabel,
                effectiveBPW: quark.effectiveBPW,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if let quanto = try OptimumQuantoFormatParser.parse(quantizationConfig: quant) {
            return DetectedSourceCheckpoint(
                format: quanto.detectedFormatLabel,
                effectiveBPW: quanto.effectiveBPW,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if let aqlmVptq = try HFAQLMVPTQParser.parse(quantizationConfig: quant) {
            return DetectedSourceCheckpoint(
                format: aqlmVptq.detectedFormatLabel,
                effectiveBPW: aqlmVptq.effectiveBPW,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if let fp6 = try FP6LLMParser.parse(quantizationConfig: quant) {
            return DetectedSourceCheckpoint(
                format: fp6.detectedFormatLabel,
                effectiveBPW: fp6.effectiveBPW,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if let eetq = try EETQParser.parse(quantizationConfig: quant) {
            return DetectedSourceCheckpoint(
                format: eetq.detectedFormatLabel,
                effectiveBPW: eetq.effectiveBPW,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if let svd = try SVDQuantCore.parseConfig(jsonObject: quant) {
            return DetectedSourceCheckpoint(
                format: svd.detectedFormatLabel,
                effectiveBPW: svd.effectiveBPW,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        return nil
    }

    private static let wave25ExternalPrefixes = [
        "hf:quark:",
        "hf:quanto:",
        "hf:aqlm:",
        "hf:vptq:",
        "hf:fp6_llm:",
        "hf:eetq:",
        "comfyui-gguf:",
        "svdquant:",
        "nunchaku:",
        "mxfp6:",
        "fp8:",
    ]

    package static func isWave25ExternalFormat(_ format: String) -> Bool {
        wave25ExternalPrefixes.contains { format.hasPrefix($0) }
    }

    package static func exportWave25CanonicalDense(
        format: String,
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        if format.hasPrefix("hf:quark:") {
            return try HFExternalQuantImporter.exportAMDQuarkCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        }
        if format.hasPrefix("hf:quanto:") {
            return try HFExternalQuantImporter.exportQuantoCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        }
        if format.hasPrefix("hf:aqlm:") || format.hasPrefix("hf:vptq:") {
            return try HFExternalQuantImporter.exportAQLMVPTQCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        }
        if format.hasPrefix("hf:fp6_llm:") {
            return try HFExternalQuantImporter.exportFP6LLMDense(from: source, to: output, dtype: dtype, onStep: onStep)
        }
        if format.hasPrefix("hf:eetq:") {
            return try HFExternalQuantImporter.exportEETQDense(from: source, to: output, dtype: dtype, onStep: onStep)
        }
        if format.hasPrefix("comfyui-gguf:") {
            return try exportComfyUIDiTGGUFDense(from: source, to: output, dtype: dtype, onStep: onStep)
        }
        if format.hasPrefix("svdquant:") || format.hasPrefix("nunchaku:") {
            return try exportSVDQuantCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        }
        if format.hasPrefix("mxfp6:") {
            return try exportMXFP6CanonicalDense(format: format, from: source, to: output, dtype: dtype, onStep: onStep)
        }
        if format.hasPrefix("fp8:") {
            return try exportExplicitFP8CanonicalDense(format: format, from: source, to: output, dtype: dtype, onStep: onStep)
        }
        throw BasaltError.invalidRequestStructure(details: "unsupported Wave 25 external quant format: \(format)")
    }
}
