import BasaltCore
import Foundation

extension UniversalSourceReader {
    static func detectFrontier2027Checkpoint(
        _ rootJSON: [String: Any],
        at directory: URL,
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        guard let detected = MLXInferenceEngine.detectFrontier2027ModelType(at: directory, configJSON: rootJSON) else {
            return nil
        }
        switch detected {
        case "hnet":
            let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
            let hasPyTorchPt = names.contains { $0.lowercased().hasSuffix(".pt") }
            return DetectedSourceCheckpoint(
                format: hasPyTorchPt ? "hnet-pt" : "hnet:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: hasPyTorchPt
            )
        case MatFormerModel.modelType:
            return DetectedSourceCheckpoint(
                format: "matformer:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: false
            )
        case "titans_mac":
            return DetectedSourceCheckpoint(
                format: "titans-mac-wrapper:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        case LLaDA2MoEModel.modelType:
            return DetectedSourceCheckpoint(
                format: "llada2-moe:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: false
            )
        case GatedDeltaNetStandaloneModel.modelType:
            return DetectedSourceCheckpoint(
                format: "gated-deltanet:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: bytes,
                requiresCanonicalDecode: false
            )
        default:
            return nil
        }
    }
}
