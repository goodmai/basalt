import MLX
import MLXNN

public typealias PureStatefulStepBody = ([MLXArray], [MLXArray]) -> (outputs: [MLXArray], nextStates: [MLXArray])

public final class PureStatefulProgram {
    let trackedModules: [Module]
    let body: PureStatefulStepBody

    public init(trackedModules: [Module] = [], body: @escaping PureStatefulStepBody) {
        self.trackedModules = trackedModules
        self.body = body
    }
}

extension CompiledStatefulDecodeStep {
    public func executePureStep(
        inputs: [MLXArray],
        options: CompiledStatefulStepOptions,
        trackedModules: [Module] = [],
        stepBody: @escaping PureStatefulStepBody,
        eagerFallback: PureStatefulStepBody? = nil
    ) -> CompiledStatefulStepResult {
        let program = PureStatefulProgram(trackedModules: trackedModules, body: stepBody)
        return executePureStep(inputs: inputs, options: options, program: program, eagerFallback: eagerFallback)
    }
}
