import BasaltCore
import Foundation

extension UniversalSourceReader {
    static func detectFrontier2027Checkpoint(
        _ rootJSON: [String: Any],
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        if HNetDetectionCore.detectDirectory(at: directory) || HNetDetectionCore.isHNetConfig(jsonObject: rootJSON) {
            let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
            let hasPyTorchPt = names.contains { $0.lowercased().hasSuffix(".pt") }
            return DetectedSourceCheckpoint(
                format: hasPyTorchPt ? "hnet-pt" : "hnet:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: hasPyTorchPt
            )
        }
        if MatFormerDetectionCore.detectMatFormerConfig(jsonObject: rootJSON) {
            return DetectedSourceCheckpoint(
                format: "matformer:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: false
            )
        }
        if TitansInferenceMemoryWrapper.isWrapperConfig(rootJSON) {
            return DetectedSourceCheckpoint(
                format: "titans-mac-wrapper:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        let architectures = (rootJSON["architectures"] as? [String] ?? []).map { $0.lowercased() }
        let modelType = (rootJSON["model_type"] as? String)?.lowercased() ?? ""
        if modelType == LLaDA2MoEModel.modelType || architectures.contains("llada2moemodellm") {
            return DetectedSourceCheckpoint(
                format: "llada2-moe:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: false
            )
        }
        if modelType == GatedDeltaNetStandaloneModel.modelType || architectures.contains("gateddeltanetforcausallm") {
            return DetectedSourceCheckpoint(
                format: "gated-deltanet:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: false
            )
        }
        return nil
    }
}
