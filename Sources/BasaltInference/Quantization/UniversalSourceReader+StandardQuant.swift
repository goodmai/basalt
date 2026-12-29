import BasaltCore
import Foundation
import MLX

extension UniversalSourceReader {
    static func detectFloatingOrFourBitQuant(
        quantMethod: String,
        mode: String,
        group: Int,
        quant: [String: Any],
        at directory: URL,
        bytes: Int64
    ) throws(BasaltError) -> DetectedSourceCheckpoint? {
        if isMXFP8Quant(quantMethod: quantMethod, mode: mode, quant: quant, at: directory) {
            let isHF = hasWeightScaleInv(in: directory)
                || ((quantMethod == "mxfp8" || quantMethod == "fp8") && quant["mode"] == nil)
            return DetectedSourceCheckpoint(
                format: isHF ? "hf:mxfp8" : "mxfp8",
                effectiveBPW: 8.25,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if quantMethod == "mxfp4" || mode == "mxfp4" {
            return DetectedSourceCheckpoint(
                format: "mxfp4",
                effectiveBPW: 4.25,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if mode == "nf4" {
            return DetectedSourceCheckpoint(
                format: "nf4:\(group)",
                effectiveBPW: 4.0 + 16.0 / Double(max(1, group)),
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        return try detectStrataNVFP4OrExternal(quantMethod: quantMethod, mode: mode, quant: quant, at: directory, bytes: bytes)
    }

    private static func detectStrataNVFP4OrExternal(
        quantMethod: String,
        mode: String,
        quant: [String: Any],
        at directory: URL,
        bytes: Int64
    ) throws(BasaltError) -> DetectedSourceCheckpoint? {
        if quantMethod == "strata-sk" || mode == "strata-sk" {
            let bpw = (quant["bpw"] as? NSNumber)?.doubleValue ?? 3.0
            return DetectedSourceCheckpoint(
                format: String(format: "strata-sk:%.2f", bpw),
                effectiveBPW: bpw,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if quantMethod == "hifloat4" || mode == "hifloat4" {
            return DetectedSourceCheckpoint(
                format: "hifloat4",
                effectiveBPW: QuantizationTarget.hiFloat4.effectiveBitsPerWeight,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if quantMethod == "tfq6" || quantMethod == "tfp6" || mode == "tfq6" || mode == "tfp6" {
            let rx2 = (quant["rate_x2"] as? NSNumber)?.intValue ?? 6
            return DetectedSourceCheckpoint(
                format: String(format: "tfq:%.1f", Double(rx2) * 0.5),
                effectiveBPW: Double(rx2) * 0.5 + 0.001,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if mode == "nvfp4" {
            let hasGlobal = hasGlobalScale(in: directory, quant: quant)
            return DetectedSourceCheckpoint(
                format: hasGlobal ? "nvfp4+global" : "nvfp4",
                effectiveBPW: 4.5,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        return try detectFP6FP8OrExternalQuant(quantMethod: quantMethod, mode: mode, quant: quant, bytes: bytes)
    }

    static func isMXFP8Quant(quantMethod: String, mode: String, quant: [String: Any] = [:], at directory: URL) -> Bool {
        if quantMethod == "mxfp8" || mode == "mxfp8" { return true }
        guard quantMethod == "fp8" else { return false }
        let fmt = (quant["fmt"] as? String)?.lowercased() ?? ""
        if fmt.contains("e5m2") { return false }
        guard let block = try? HFExternalQuantParser.parseStrictBlockSize(quant["weight_block_size"], path: "config.json"),
              block.rows == 1 && block.cols == FP8CodecCore.mxfp8BlockSize else {
            return false
        }
        return hasWeightScaleInv(in: directory)
    }

    private static let externalHFQuantPrefixes = [
        "hf:fp8:", "hf:bnb:", "hf:hqq:", "hf:awq:", "hf:gptq:",
        "hf:gptq-marlin:", "hf:awq-marlin:", "hf:compressed-tensors:", "hf:autoround:",
        "exl2:", "exl3:", "torchao:", "smoothquant:", "fbgemm_fp8:",
    ]

    package static func isExternalHFQuantFormat(_ format: String) -> Bool {
        if format == "hf:fp8" || format == "hf:bitnet" { return true }
        return externalHFQuantPrefixes.contains { format.hasPrefix($0) }
    }

    package static func exportExternalHFQuantDense(
        format: String = "",
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        if isExtendedQuantFormat(format) {
            return try HFExternalQuantImporter.exportExtendedCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        }
        return try HFExternalQuantImporter.exportCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
    }
}
