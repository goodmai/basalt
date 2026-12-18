import BasaltCore
import Foundation
import MLX

public struct ForwardNaNBisectorStage: Sendable {
    public let stageIndex: Int
    public let barrierGroup: Int
    public let modulePath: String
    public let kernelName: String
    public let boundWeightTensorNames: [String]
    public let runStage: @Sendable (MLXArray) throws -> MLXArray

    public init(
        stageIndex: Int,
        barrierGroup: Int,
        modulePath: String,
        kernelName: String,
        boundWeightTensorNames: [String],
        runStage: @escaping @Sendable (MLXArray) throws -> MLXArray
    ) {
        self.stageIndex = stageIndex
        self.barrierGroup = barrierGroup
        self.modulePath = modulePath
        self.kernelName = kernelName
        self.boundWeightTensorNames = boundWeightTensorNames
        self.runStage = runStage
    }
}

public struct NaNBisectionReport: Sendable, Equatable {
    public let barrierGroup: Int
    public let stageIndex: Int
    public let modulePath: String
    public let kernelName: String
    public let boundWeightTensorNames: [String]
    public let nonFiniteCount: Int

    public var formattedSummary: String {
        let tensors = boundWeightTensorNames.isEmpty ? "none" : boundWeightTensorNames.joined(separator: ", ")
        return "basalt nanscan: first non-finite at group \(barrierGroup) stage \(stageIndex) (\(modulePath) / \(kernelName)), nonFinite=\(nonFiniteCount), weights=[\(tensors)]"
    }
}

#if DEBUG
public enum ForwardNaNBisector {
    public static func isEnabled(
        environment: [String: String] = BasaltEnvironment.processValues
    ) -> Bool {
        environment["BASALT_METAL_NANSCAN"] == "1" || environment["STRATA_METAL_NANSCAN"] == "1"
    }

    public static func bisect(
        freshInputEmbedding: () -> MLXArray,
        stages: [ForwardNaNBisectorStage],
        resetScratchBuffers: () -> Void = {}
    ) throws -> NaNBisectionReport? {
        let groups = Dictionary(grouping: stages, by: \.barrierGroup)
        let sortedGroupIDs = groups.keys.sorted()
        for groupID in sortedGroupIDs {
            resetScratchBuffers()
            var activation = freshInputEmbedding()
            let prefixStages = stages.filter { $0.barrierGroup <= groupID }
            for stage in prefixStages {
                activation = try stage.runStage(activation)
                eval(activation)
                let badCount = nonFiniteElementCount(in: activation)
                if badCount > 0 {
                    return NaNBisectionReport(
                        barrierGroup: stage.barrierGroup,
                        stageIndex: stage.stageIndex,
                        modulePath: stage.modulePath,
                        kernelName: stage.kernelName,
                        boundWeightTensorNames: stage.boundWeightTensorNames,
                        nonFiniteCount: badCount
                    )
                }
            }
        }
        return nil
    }

    public static func nonFiniteElementCount(in array: MLXArray) -> Int {
        guard array.size > 0 else { return 0 }
        let finiteMask = MLX.isFinite(array)
        eval(finiteMask)
        let flags = finiteMask.asArray(Bool.self)
        return flags.reduce(0) { $0 + ($1 ? 0 : 1) }
    }
}
#endif
