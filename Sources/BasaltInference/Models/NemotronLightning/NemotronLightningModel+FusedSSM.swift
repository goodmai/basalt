import Foundation
import MLX

package struct NemotronMambaSSMWeights {
    package var parameters: Mamba2SSMParameters
    package var geometry: Mamba2SSMGeometryConfig

    package init(parameters: Mamba2SSMParameters, geometry: Mamba2SSMGeometryConfig) {
        self.parameters = parameters
        self.geometry = geometry
    }
}

package typealias NemotronMambaSSMStepInput = Mamba2SSMStep

extension NemotronLightningModel {
    package static func fusedMamba2SSMDecode(
        _ request: Mamba2SSMDecodeRequest,
        useMetal: Bool = true
    ) -> (output: MLXArray, nextState: MLXArray) {
        FusedMamba2SSMDecodeKernel.decode(request, useMetal: useMetal)
    }

    package static func fusedMamba2SSMDecode(
        _ input: NemotronMambaSSMStepInput,
        weights: NemotronMambaSSMWeights,
        useMetal: Bool = true
    ) -> (output: MLXArray, nextState: MLXArray) {
        FusedMamba2SSMDecodeKernel.decode(
            Mamba2SSMDecodeRequest(step: input, parameters: weights.parameters),
            useMetal: useMetal
        )
    }
}
