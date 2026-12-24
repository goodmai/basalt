import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct PHOTONLoopRunTelemetry: Sendable, Equatable {
    public let stepsExecuted: Int
    public let haltedEarly: Bool
    public let stoppingResiduals: [Float]
    public let boundariesExecuted: Int

    public init(
        stepsExecuted: Int,
        haltedEarly: Bool,
        stoppingResiduals: [Float],
        boundariesExecuted: Int
    ) {
        self.stepsExecuted = stepsExecuted
        self.haltedEarly = haltedEarly
        self.stoppingResiduals = stoppingResiduals
        self.boundariesExecuted = boundariesExecuted
    }
}

extension PHOTONModel {
    package static func makeLoopedTrunk(_ config: PHOTONConfiguration) -> LoopedPHOTONExecutor? {
        guard let loopSpec = config.loopedConfig else { return nil }
        let loopedConfig = PHOTONLoopedConfiguration(base: config, loopSpec: loopSpec)
        let executor: LoopedPHOTONExecutor
        do {
            executor = try LoopedPHOTONExecutor(configuration: loopedConfig)
        } catch {
            preconditionFailure("Invalid PHOTON looped_config: \(error)")
        }
        zeroInitializeAdaLN(executor.loopAdaLN)
        return executor
    }

    package func applyLoopedTrunkIfPresent(_ topLatent: MLXArray) -> MLXArray {
        guard let loopedTrunk else { return topLatent }
        let result = loopedTrunk.execute(topLatent)
        let previousBoundaries = lastLoopTelemetry?.boundariesExecuted ?? 0
        lastLoopTelemetry = PHOTONLoopRunTelemetry(
            stepsExecuted: result.executedLoops,
            haltedEarly: result.stoppedEarly,
            stoppingResiduals: result.stoppingResiduals,
            boundariesExecuted: previousBoundaries + 1
        )
        return result.hiddenStates
    }

    private static func zeroInitializeAdaLN(_ adaln: PHOTONLoopAdaLN) {
        let hidden = adaln.hiddenDim
        let weightDType = adaln.upProj.weight.dtype
        let zeroWeight = MLXArray.zeros(adaln.upProj.weight.shape, dtype: weightDType)
        let biasDType = adaln.upProj.bias?.dtype ?? weightDType
        let zeroShiftScale = MLXArray.zeros([2 * hidden], dtype: biasDType)
        let closedGateBias = MLXArray.full([hidden], values: MLXArray(Float(-12.0)), dtype: biasDType)
        let zeroBias = concatenated([zeroShiftScale, closedGateBias], axis: 0)
        adaln.upProj.update(
            parameters: ModuleParameters.unflattened([
                "weight": zeroWeight,
                "bias": zeroBias,
            ])
        )
    }
}
