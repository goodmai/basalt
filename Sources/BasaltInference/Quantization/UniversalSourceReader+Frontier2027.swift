import BasaltCore
import Foundation

extension UniversalSourceReader {
    static func hnetCheckpointBytes(in directory: URL) -> Int64 {
        let fm = FileManager.default
        let names = ((try? fm.contentsOfDirectory(atPath: directory.path)) ?? []).sorted()
        var total: Int64 = 0
        for name in names where HNetDetectionCore.isHNetCheckpointFileName(name) {
            let resolved = directory.appending(component: name).resolvingSymlinksInPath()
            total += (try? fm.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
        }
        return total
    }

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
            let hnetPtBytes = hnetCheckpointBytes(in: directory)
            let isRawPt = hnetPtBytes > 0 && bytes == 0
            return DetectedSourceCheckpoint(
                format: isRawPt ? "hnet-pt" : "hnet:\(detectDenseDType(rootJSON))",
                effectiveBPW: 16.0,
                totalBytes: isRawPt ? hnetPtBytes : bytes,
                requiresCanonicalDecode: isRawPt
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
