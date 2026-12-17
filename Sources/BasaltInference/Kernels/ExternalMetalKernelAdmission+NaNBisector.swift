import BasaltCore
import Foundation
import MLX

extension ExternalMetalKernelAdmission {
    public static func recordMSLIfConfigured(bundle: LoadedExternalKernelBundle) {
        BasaltMetalMSLDumper.dumpIfConfigured(
            kernelName: bundle.manifest.kernelName,
            header: "",
            source: bundle.metalSource
        )
    }

    #if DEBUG
    public static func bisectNaNStages(
        freshInputEmbedding: () -> MLXArray,
        stages: [ForwardNaNBisectorStage],
        resetScratchBuffers: () -> Void = {}
    ) throws -> NaNBisectionReport? {
        try ForwardNaNBisector.bisect(
            freshInputEmbedding: freshInputEmbedding,
            stages: stages,
            resetScratchBuffers: resetScratchBuffers
        )
    }
    #endif
}
